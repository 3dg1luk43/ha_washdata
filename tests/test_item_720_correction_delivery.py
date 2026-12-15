# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Register item 720: a correction (#458 / #527) cannot be muted or lost.

A correction is an entry of the standby-floor or start-threshold pass, or a cascade
on Stop, Start, Power-Off Threshold or the anti-crease ceiling. Those four keys cannot
be muted; Dismiss and the clear after a Settings save keep corrections; a correction
is shown only while it still moves its setting its own way; entries of retired passes
are purged.
"""
from __future__ import annotations

from typing import Any

import pytest

from custom_components.ha_washdata.const import (
    CONF_ANTI_WRINKLE_MAX_POWER,
    CONF_PROFILE_MATCH_MIN_DURATION_RATIO,
    CONF_START_THRESHOLD_W,
    CONF_STOP_THRESHOLD_W,
    CONF_WATCHDOG_INTERVAL,
    DOMAIN,
)
from custom_components.ha_washdata.suggestion_engine import (
    correction_still_applies,
    is_correction_entry,
    is_live_suggestion,
)

FIX_STOP = {"value": 2.75, "owner": "standby_floor", "corrective": True}
FIX_START = {"value": 200.0, "owner": "start_threshold", "corrective": True}


# ---------------------------------------------------------------------------
# The predicates
# ---------------------------------------------------------------------------

def test_what_counts_as_a_correction() -> None:
    assert is_correction_entry(CONF_STOP_THRESHOLD_W, FIX_STOP)
    assert is_correction_entry(CONF_START_THRESHOLD_W, {"value": 3.4, "cascade": True})
    assert is_correction_entry(CONF_ANTI_WRINKLE_MAX_POWER, {"value": 9.0, "cascade": True})
    # Duration-ratio entries carry `corrective` too: not a correction.
    assert not is_correction_entry(
        CONF_PROFILE_MATCH_MIN_DURATION_RATIO, {"value": 0.1, "owner": "model", "corrective": True}
    )
    assert not is_correction_entry(CONF_WATCHDOG_INTERVAL, {"value": 60, "cascade": True})


def test_a_correction_only_while_it_still_corrects() -> None:
    assert correction_still_applies(CONF_STOP_THRESHOLD_W, FIX_STOP, {CONF_STOP_THRESHOLD_W: 1.76})
    # A Stop raised by hand past the floor: the #458 entry would lower it.
    assert not correction_still_applies(CONF_STOP_THRESHOLD_W, FIX_STOP, {CONF_STOP_THRESHOLD_W: 3.0})
    assert correction_still_applies(CONF_START_THRESHOLD_W, FIX_START, {CONF_START_THRESHOLD_W: 454.0})
    assert not correction_still_applies(CONF_START_THRESHOLD_W, FIX_START, {CONF_START_THRESHOLD_W: 150.0})


def test_what_is_live() -> None:
    stored: dict[str, Any] = {}
    assert not is_live_suggestion(CONF_STOP_THRESHOLD_W, {"value": 1.0, "owner": "batch"}, stored, "washing_machine")
    assert not is_live_suggestion(CONF_STOP_THRESHOLD_W, {"value": 1.0}, stored, "washing_machine")
    assert is_live_suggestion(CONF_WATCHDOG_INTERVAL, {"value": 60}, stored, "washing_machine")
    cascade = {"value": 3.4, "cascade": True}
    assert not is_live_suggestion(CONF_START_THRESHOLD_W, cascade, stored, "washing_machine")
    with_fix = {CONF_STOP_THRESHOLD_W: FIX_STOP, CONF_START_THRESHOLD_W: cascade}
    assert is_live_suggestion(CONF_START_THRESHOLD_W, cascade, with_fix, "washing_machine")


# ---------------------------------------------------------------------------
# A real Home Assistant
# ---------------------------------------------------------------------------

def _store(hass, entry):
    return hass.data[DOMAIN][entry.entry_id].profile_store


def _seed(store, key: str, entry: dict[str, Any]) -> None:
    flags = {f: entry.get(f) for f in ("owner", "corrective", "cascade")}
    store.set_suggestion(key, entry["value"], reason="test", flags=flags)


async def _ws(client, payload: dict[str, Any]) -> dict[str, Any]:
    await client.send_json_auto_id(payload)
    return await client.receive_json()


@pytest.mark.asyncio
async def test_the_correction_keys_cannot_be_muted(hass, setup_washdata_entry, hass_ws_client) -> None:
    entry = await setup_washdata_entry()
    client = await hass_ws_client(hass)
    for key in (CONF_STOP_THRESHOLD_W, CONF_START_THRESHOLD_W):
        res = await _ws(client, {"type": f"{DOMAIN}/set_suggestion_lock", "entry_id": entry.entry_id,
                                 "key": key, "locked": True})
        assert not res["success"] and res["error"]["code"] == "not_mutable"
    res = await _ws(client, {"type": f"{DOMAIN}/set_suggestion_lock", "entry_id": entry.entry_id,
                             "key": CONF_WATCHDOG_INTERVAL, "locked": True})
    assert res["success"] and res["result"]["locked_suggestions"] == [CONF_WATCHDOG_INTERVAL]


@pytest.mark.asyncio
async def test_a_stored_mute_on_stop_is_ignored_and_kept(hass, setup_washdata_entry) -> None:
    """A 0.6.2 mute on Stop: no reader sees it, another mute keeps it in the raw list
    (so a downgrade finds it), and the #458 entry is not deleted by it."""
    entry = await setup_washdata_entry()
    store = _store(hass, entry)
    store._data["locked_suggestions"] = [CONF_STOP_THRESHOLD_W]  # noqa: SLF001
    _seed(store, CONF_STOP_THRESHOLD_W, FIX_STOP)
    assert store.get_locked_suggestions() == []
    await store.set_suggestion_locked(CONF_WATCHDOG_INTERVAL, True)
    assert set(store._data["locked_suggestions"]) == {CONF_STOP_THRESHOLD_W, CONF_WATCHDOG_INTERVAL}  # noqa: SLF001
    assert store.get_locked_suggestions() == [CONF_WATCHDOG_INTERVAL]
    assert CONF_STOP_THRESHOLD_W in store.get_suggestions()


@pytest.mark.asyncio
async def test_dismiss_keeps_the_corrections(hass, setup_washdata_entry, hass_ws_client) -> None:
    entry = await setup_washdata_entry()
    store = _store(hass, entry)
    _seed(store, CONF_STOP_THRESHOLD_W, FIX_STOP)
    _seed(store, CONF_WATCHDOG_INTERVAL, {"value": 45, "owner": "operational"})
    client = await hass_ws_client(hass)
    res = await _ws(client, {"type": f"{DOMAIN}/clear_suggestions", "entry_id": entry.entry_id})
    assert res["success"]
    assert set(store.get_suggestions()) == {CONF_STOP_THRESHOLD_W}


@pytest.mark.asyncio
async def test_the_list_flags_a_correction_and_hides_one_that_no_longer_corrects(
    hass, setup_washdata_entry, hass_ws_client,
) -> None:
    entry = await setup_washdata_entry(options={CONF_STOP_THRESHOLD_W: 1.76, CONF_START_THRESHOLD_W: 2.31})
    store = _store(hass, entry)
    _seed(store, CONF_STOP_THRESHOLD_W, FIX_STOP)
    client = await hass_ws_client(hass)
    res = await _ws(client, {"type": f"{DOMAIN}/get_suggestions", "entry_id": entry.entry_id})
    rows = {r["key"]: r for r in res["result"]["suggestions"]}
    assert rows[CONF_STOP_THRESHOLD_W]["correction"] is True

    _seed(store, CONF_STOP_THRESHOLD_W, {**FIX_STOP, "value": 1.5})  # would lower 1.76
    res = await _ws(client, {"type": f"{DOMAIN}/get_suggestions", "entry_id": entry.entry_id})
    assert CONF_STOP_THRESHOLD_W not in {r["key"] for r in res["result"]["suggestions"]}


@pytest.mark.asyncio
async def test_a_correction_whose_fault_is_gone_is_withdrawn_at_write_time(
    hass, setup_washdata_entry, hass_ws_client,
) -> None:
    """No cycle shows the fault, so the pass proposes nothing when Apply all runs it
    again: the stale fix is withdrawn and nothing is written."""
    entry = await setup_washdata_entry(options={CONF_STOP_THRESHOLD_W: 1.76, CONF_START_THRESHOLD_W: 2.31})
    store = _store(hass, entry)
    _seed(store, CONF_STOP_THRESHOLD_W, FIX_STOP)
    client = await hass_ws_client(hass)
    res = await _ws(client, {"type": f"{DOMAIN}/apply_suggestions", "entry_id": entry.entry_id,
                             "keys": [CONF_STOP_THRESHOLD_W], "values": {CONF_STOP_THRESHOLD_W: 2.75}})
    assert res["success"] and res["result"]["success"] is False
    assert entry.options[CONF_STOP_THRESHOLD_W] == 1.76
    assert CONF_STOP_THRESHOLD_W not in store.get_suggestions()


@pytest.mark.asyncio
async def test_the_purge_drops_retired_entries_and_keeps_the_rest(hass, setup_washdata_entry) -> None:
    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    store = manager.profile_store
    _seed(store, CONF_STOP_THRESHOLD_W, {"value": 1.2, "owner": "batch"})
    _seed(store, CONF_START_THRESHOLD_W, {"value": 1.5, "cascade": True})
    _seed(store, CONF_WATCHDOG_INTERVAL, {"value": 45, "owner": "operational"})
    assert manager.learning_manager.purge_stale_suggestions() is True
    assert set(store.get_suggestions()) == {CONF_WATCHDOG_INTERVAL}


@pytest.mark.asyncio
async def test_a_withdrawal_whose_save_fails_is_still_announced(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch,
) -> None:
    """PR #558 review round 20: the withdrawal left memory, its save raised, and the
    error path skipped notify_update, so the Suggested Settings sensor kept the
    old count."""
    entry = await setup_washdata_entry(options={CONF_STOP_THRESHOLD_W: 1.76, CONF_START_THRESHOLD_W: 2.31})
    manager = hass.data[DOMAIN][entry.entry_id]
    store = manager.profile_store
    _seed(store, CONF_STOP_THRESHOLD_W, FIX_STOP)

    async def _fail() -> None:
        raise OSError("disk full")

    monkeypatch.setattr(store, "async_save", _fail)
    announced: list[int] = []
    monkeypatch.setattr(manager, "notify_update", lambda: announced.append(1))
    client = await hass_ws_client(hass)
    res = await _ws(client, {"type": f"{DOMAIN}/apply_suggestions", "entry_id": entry.entry_id,
                             "keys": [CONF_STOP_THRESHOLD_W], "values": {CONF_STOP_THRESHOLD_W: 2.75}})
    assert res["success"] is False
    assert CONF_STOP_THRESHOLD_W not in store.get_suggestions()
    assert announced
