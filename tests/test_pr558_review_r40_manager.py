# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
"""PR #558 review round 40 reproducers (manager group, item 805)."""
from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from homeassistant.util.file import WriteError

from custom_components.ha_washdata import notification_rules as notif_rules
from custom_components.ha_washdata import recorder as rec_mod
from custom_components.ha_washdata.const import (
    STATE_INTERRUPTED,
    STATE_RUNNING,
    STATE_STARTING,
)


# ── Recorder: a failed Stop or Discard write is written at unload (4915667032)


async def _on_disk(hass: HomeAssistant, key: str) -> dict[str, Any]:
    """What the next setup loads: the file, not this store's memory."""
    return await rec_mod.RecorderStore(
        hass, rec_mod.STORAGE_VERSION, f"{rec_mod.STORAGE_KEY_RECORDER}.{key}"
    ).async_load()


@pytest.mark.parametrize("op", ["stop", "discard"])
async def test_a_failed_stop_or_discard_write_is_written_at_unload(
    hass: HomeAssistant, op: str
) -> None:
    """HA logged the WriteError and Stop (or Discard) reported success. The
    recorder was inactive with nothing pending, so the unload flush skipped the
    write, and the reload brought the stopped recording (or the discarded run)
    back."""

    async def _fail(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        raise WriteError("disk full")

    key = f"r40_{op}"
    rec = rec_mod.CycleRecorder(hass, key)
    await rec.start_recording()
    rec.process_reading(500.0)
    if op == "discard":
        await rec.stop_recording()
        assert (await _on_disk(hass, key))["last_run"] is not None
    with patch.object(Store, "_async_write_data", _fail):
        if op == "stop":
            await rec.stop_recording()
        else:
            await rec.clear_last_run()
    assert rec._store.last_write_failed is True  # noqa: SLF001

    await rec.async_flush(retire=True)

    data = await _on_disk(hass, key)
    if op == "stop":
        assert data["is_recording"] is False, "the stopped recording comes back"
    else:
        assert data["last_run"] is None, "the discarded run comes back"
    assert rec._store.last_write_failed is False  # noqa: SLF001


async def test_a_clean_inactive_recorder_writes_nothing_at_unload(
    hass: HomeAssistant,
) -> None:
    rec = rec_mod.CycleRecorder(hass, "r40_clean")
    await rec.start_recording()
    await rec.stop_recording()
    with patch.object(rec._store, "async_save") as save:  # noqa: SLF001
        await rec.async_flush(retire=True)
    save.assert_not_called()


# ── Recorder: a raw filesystem error at retirement is retried (4915667041) ───


async def test_a_retiring_write_that_raises_a_filesystem_error_is_retried(
    hass: HomeAssistant,
) -> None:
    """HA's Store lets ``os.makedirs``'s ``PermissionError`` escape: the first
    failed retirement write left the loop, so the retries never ran."""
    real = Store._async_write_data
    calls = {"n": 0}

    async def _flaky(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("storage not writable")
        return await real(self, *args, **kwargs)

    rec = rec_mod.CycleRecorder(hass, "r40_perm")
    await rec.start_recording()
    for w in (500.0, 510.0):
        rec.process_reading(w)
    with patch.object(Store, "_async_write_data", _flaky), patch.object(
        rec_mod, "_RETIRE_RETRY_DELAY_S", 0.0
    ):
        await rec.async_flush(retire=True)
    assert calls["n"] == 2
    assert len((await _on_disk(hass, "r40_perm"))["buffer"]) == 2

    # Cancellation still ends it, and the retry limit holds.
    async def _cancelled(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        raise asyncio.CancelledError

    rec2 = rec_mod.CycleRecorder(hass, "r40_cancel")
    await rec2.start_recording()
    rec2.process_reading(500.0)
    with patch.object(Store, "_async_write_data", _cancelled), pytest.raises(
        asyncio.CancelledError
    ):
        await rec2.async_flush(retire=True)

    tries = {"n": 0}

    async def _always(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        tries["n"] += 1
        raise PermissionError("storage not writable")

    rec3 = rec_mod.CycleRecorder(hass, "r40_limit")
    await rec3.start_recording()
    rec3.process_reading(500.0)
    with patch.object(Store, "_async_write_data", _always), patch.object(
        rec_mod, "_RETIRE_RETRY_DELAY_S", 0.0
    ):
        await rec3.async_flush(retire=True)
    assert tries["n"] == rec_mod._RETIRE_WRITE_ATTEMPTS  # noqa: SLF001


# ── A restored cycle gets a confirmation token (body manager.py 2698) ────────


@pytest.mark.parametrize("seconds", [30, 300], ids=["starting", "running"])
async def test_a_restored_cycle_has_a_confirmation_token(
    hass: HomeAssistant, freezer, seconds: int
) -> None:
    """A cycle restored straight into Running (or Starting) never took the
    transition that mints its token: Finish and Cancel confirmations carried a
    null token, the same as no cycle, so one opened before a reload matched the
    next restored cycle too."""
    from tests.real_manager import boot, feed, make_entry, record_notify  # noqa: PLC0415

    record_notify(hass)
    entry = make_entry(hass)
    mgr = await boot(hass, entry)
    await feed(hass, freezer, 500, seconds)
    state = mgr.detector.state
    assert state in (STATE_STARTING, STATE_RUNNING)
    await mgr.async_shutdown()
    await hass.async_block_till_done()

    freezer.tick(30)
    mgr2 = await boot(hass, entry)
    assert mgr2.detector.state == state
    token = mgr2.active_cycle_token
    assert token, "a restored cycle has no token"
    if state == STATE_STARTING:
        await feed(hass, freezer, 500, 300)
        assert mgr2.detector.state == STATE_RUNNING
        assert mgr2.active_cycle_token == token, "the probe's token carries on"
    await mgr2.async_shutdown()


# ── Cancel clears the Start card on Start-only phones (body manager.py 8395) ─

PHONE = "notify.mobile_app_phone"  # Start, Finish (pre-completion), Live Progress
OTHER = "notify.mobile_app_b"  # Start only
CLEAR = "clear_notification"


def _record(hass: HomeAssistant) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def _svc(name: str):
        async def _h(call) -> None:  # noqa: ANN001
            calls.append((name, dict(call.data)))
        return _h

    for name in ("mobile_app_phone", "mobile_app_b"):
        hass.services.async_register("notify", name, _svc(name))
    return calls


def _on_tag(calls: list, name: str, tag: str) -> list[dict[str, Any]]:
    return [d for n, d in calls if n == name and (d.get("data") or {}).get("tag") == tag]


async def test_cancel_clears_the_start_card_on_a_start_only_phone(
    hass: HomeAssistant, freezer
) -> None:
    """Start went to A and B, Live Progress and pre-completion to B only. B's
    pre-completion card replaced its start card, which cleared the start card's
    timestamp; Cancel read that as "no start card" and left A's "started"."""
    from tests.real_manager import boot, feed, make_entry  # noqa: PLC0415

    calls = _record(hass)
    mgr = await boot(hass, make_entry(hass, {
        "notify_start_services": [PHONE, OTHER],
        "notify_finish_services": [PHONE],
        "notify_live_services": [PHONE],
    }))
    lifecycle = mgr._lifecycle_tag  # noqa: SLF001
    await feed(hass, freezer, 500, 600)
    assert mgr.detector.state == STATE_RUNNING
    assert [d["message"] for d in _on_tag(calls, "mobile_app_b", lifecycle)] == [
        "Washer started."
    ]
    mgr._dispatch_notification(  # noqa: SLF001 - the pre-completion reminder
        "Washer: 5 minutes left", event_type="pre_complete",
        extra_vars={"tag": lifecycle},
    )
    await hass.async_block_till_done()
    calls.clear()

    assert await mgr.async_cancel_cycle()
    await hass.async_block_till_done()

    assert mgr.profile_store.get_past_cycles()[-1]["status"] == STATE_INTERRUPTED
    assert [d["message"] for d in _on_tag(calls, "mobile_app_b", lifecycle)] == [CLEAR], (
        "the start card stayed on the Start-only phone"
    )
    assert [d["message"] for d in _on_tag(calls, "mobile_app_phone", lifecycle)] == [CLEAR]
    await mgr.async_shutdown()


# ── Shutdown keeps only a live tag that carries a Finish (body manager.py 10765)


async def test_a_reload_during_a_cancelled_cycles_end_clears_the_live_card(
    hass: HomeAssistant, freezer
) -> None:
    """Cancel, then a reload while the final match ran: shutdown cancelled the
    cycle-end before it ended the live notification, and its #555 filter kept the
    live tag on every phone on both the Live Progress and Finish lists. No Finish
    had gone out: the progress card stayed on the phone."""
    from tests.test_issue_555_live_replaces_cards import (  # noqa: PLC0415
        _clears,
        _record as _record_555,
        _with_profile,
    )
    from tests.real_manager import feed  # noqa: PLC0415

    calls = _record_555(hass)
    mgr = await _with_profile(hass, freezer, calls, on=True)
    live = mgr._live_notification_tag  # noqa: SLF001
    await feed(hass, freezer, 500, 900)
    assert mgr._live_activity_started  # noqa: SLF001

    gate = asyncio.Event()

    async def _slow_match(_cycle_data):  # noqa: ANN001
        await gate.wait()

    mgr._run_final_match_from_cycle_data = _slow_match  # noqa: SLF001
    assert await mgr.async_cancel_cycle()
    for _ in range(5):
        await asyncio.sleep(0)
    assert mgr.detector.state == STATE_INTERRUPTED
    assert mgr._cycle_end_task is not None and not mgr._cycle_end_task.done()  # noqa: SLF001
    calls.clear()

    await mgr.async_shutdown()
    await hass.async_block_till_done()

    assert _clears(calls, "mobile_app_phone", live), "the progress card stayed"


# ── Only a mobile_app_ phone is a companion-app target (body rules 78) ──────


def test_only_a_mobile_app_service_is_a_companion_phone() -> None:
    """``notify.mobile_application`` passed the prefix check: on both lists it
    lost its start card to a live message that ``notify.send_message`` cannot
    carry."""
    is_mobile = notif_rules.is_mobile_notify_service
    assert is_mobile("notify.mobile_app_phone")
    assert is_mobile("mobile_app_phone")
    for service in (
        "notify.mobile_application", "mobile_application", "notify.mobile_app",
        "mobile_app", "script.mobile_app_phone", "notify.mobile_app.x",
    ):
        assert not is_mobile(service), service
    assert notif_rules.live_replaced_services(
        ["notify.mobile_application", PHONE],
        ["notify.mobile_application", PHONE],
        enabled=True, live_card=True,
    ) == [PHONE]


# ── Repairs: a templated press on ``entity_id: all`` (body button.py 379) ───


def test_a_templated_press_on_every_button_is_a_press() -> None:
    """``action: "{{ 'button.press' }}"`` with ``entity_id: all`` presses Finish,
    but the ``all`` branch required the literal ``button.press``."""
    from custom_components.ha_washdata.button import _presses_by_scope  # noqa: PLC0415

    scope: dict[str, set[str]] = {"area_id": set(), "floor_id": set(), "label_id": set()}
    needles = {"button.washer_finish"}

    def _step(action: str, where: str = "target") -> dict[str, Any]:
        step: dict[str, Any] = {"action": action}
        if where == "target":
            step["target"] = {"entity_id": "all"}
        else:
            step["entity_id"] = "all"
        return {"actions": [step]}

    for action in ("button.press", "{{ 'button.press' }}", "button.{{ 'press' }}", "{{ a }}"):
        for where in ("target", "step"):
            assert _presses_by_scope(_step(action, where), scope, needles) is True, action
    assert _presses_by_scope(_step("{{ 'light.turn_on' }}"), scope, needles) is False
    # ``all`` in a trigger or a condition only watches.
    watch = {
        "triggers": [{"trigger": "state", "entity_id": "all"}],
        "conditions": [{"condition": "state", "entity_id": "all", "state": "on"}],
        "actions": [{"action": "light.turn_on", "target": {"entity_id": "light.x"}}],
    }
    assert _presses_by_scope(watch, scope, needles) is False
