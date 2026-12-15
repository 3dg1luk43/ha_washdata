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
"""PR #558 review round 42 reproducers (manager group, item 812)."""
from __future__ import annotations

import asyncio
from typing import Any

import pytest
from homeassistant.core import HomeAssistant

from custom_components.ha_washdata import recorder as rec_mod
from custom_components.ha_washdata.const import (
    STATE_INTERRUPTED,
    STATE_RUNNING,
)

# ── Manual recording: a raised save still sets up or clears the card ────────


async def _recording_setup(hass: HomeAssistant, setup_washdata_entry) -> tuple[Any, list]:
    from tests.test_issue_563_recording_notification import _setup  # noqa: PLC0415

    _entry, manager, calls = await _setup(hass, setup_washdata_entry)
    return manager, calls


class _FailingSave:
    """The recorder's Store save raising a filesystem error (HA lets an
    ``os.makedirs`` error out), on the calls numbered in ``fail``; a call in
    ``hold`` first waits for ``release``."""

    def __init__(self, store: Any, fail: set[int], hold: set[int] = frozenset()) -> None:
        self._real = store.async_save
        self.fail, self.hold = fail, hold
        self.n = 0
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, data: Any) -> None:
        self.n += 1
        n = self.n
        if n in self.hold:
            self.waiting.set()
            await self.release.wait()
        if n in self.fail:
            raise PermissionError("storage not writable")
        await self._real(data)


@pytest.mark.parametrize("route", ["stop", "finish", "cancel"])
async def test_a_stop_whose_save_raises_still_clears_the_card(
    hass: HomeAssistant, setup_washdata_entry, freezer, monkeypatch, route: str
) -> None:
    """The recorder clears its flag, then its save raises: the press reported the
    error and skipped the card's clear and the warning timer, and a second Stop
    returned at once (no recording any more), so the card's Stop was dead."""
    from tests.test_issue_563_recording_notification import _clears  # noqa: PLC0415

    manager, calls = await _recording_setup(hass, setup_washdata_entry)
    await manager.async_start_recording()
    await hass.async_block_till_done()
    assert manager._recording_card_services  # noqa: SLF001
    assert manager._remove_recording_timer is not None  # noqa: SLF001
    store = manager.recorder._store  # noqa: SLF001
    monkeypatch.setattr(store, "async_save", _FailingSave(store, fail={1}))

    press = {
        "stop": manager.async_stop_recording,
        "finish": manager.async_terminate_cycle,
        "cancel": manager.async_cancel_cycle,
    }[route]
    with pytest.raises(PermissionError):
        await press()
    await hass.async_block_till_done()

    assert not manager.recorder.is_recording
    assert len(_clears(calls)) == 1, "the card stayed"
    assert manager._recording_card_services == []  # noqa: SLF001
    assert manager._remove_recording_timer is None, "the warning timer kept running"  # noqa: SLF001


async def test_a_stop_whose_save_raises_leaves_a_newer_recordings_card(
    hass: HomeAssistant, setup_washdata_entry, freezer, monkeypatch
) -> None:
    """A Start while the Stop's save waited owns the card: the failed Stop leaves
    it alone."""
    from tests.test_issue_563_recording_notification import _cards, _clears  # noqa: PLC0415

    manager, calls = await _recording_setup(hass, setup_washdata_entry)
    await manager.async_start_recording()
    await hass.async_block_till_done()
    store = manager.recorder._store  # noqa: SLF001
    save = _FailingSave(store, fail={1}, hold={1})
    monkeypatch.setattr(store, "async_save", save)

    stop = asyncio.ensure_future(manager.async_stop_recording())
    await save.waiting.wait()
    await manager.async_start_recording()  # save 2 succeeds
    await hass.async_block_till_done()
    token = manager.recorder.recording_token
    cards, clears = len(_cards(calls)), len(_clears(calls))
    save.release.set()
    with pytest.raises(PermissionError):
        await stop
    await hass.async_block_till_done()

    assert manager.recorder.is_recording and manager.recorder.recording_token == token
    assert len(_clears(calls)) == clears, "the new recording's card was cleared"
    assert len(_cards(calls)) == cards
    assert manager._remove_recording_timer is not None  # noqa: SLF001


async def test_a_start_whose_first_save_raises_still_gets_its_card(
    hass: HomeAssistant, setup_washdata_entry, freezer, monkeypatch
) -> None:
    """The recorder sets its flag and token, then its first save raises: Start
    reported the error and skipped the card and the warning timer, and a second
    Start returned at the "already recording" guard, so neither ever came."""
    from tests.test_issue_563_recording_notification import _cards  # noqa: PLC0415

    manager, calls = await _recording_setup(hass, setup_washdata_entry)
    store = manager.recorder._store  # noqa: SLF001
    monkeypatch.setattr(store, "async_save", _FailingSave(store, fail={1}))

    with pytest.raises(PermissionError):
        await manager.async_start_recording()
    await hass.async_block_till_done()

    assert manager.recorder.is_recording
    cards = _cards(calls)
    assert len(cards) == 1, "the recording has no card"
    token = manager.recorder.recording_token
    assert cards[0].data["data"]["actions"][0]["action"].endswith(token)
    assert manager._remove_recording_timer is not None, "no warning timer"  # noqa: SLF001


@pytest.mark.parametrize("then", ["stopped", "replaced"])
async def test_a_failed_start_leaves_a_recording_another_press_ended(
    hass: HomeAssistant, setup_washdata_entry, freezer, monkeypatch, then: str
) -> None:
    """A Stop (or a Stop and a new Start) while the first save waited: that
    recording is not this Start's to set up any more."""
    from tests.test_issue_563_recording_notification import _cards  # noqa: PLC0415

    manager, calls = await _recording_setup(hass, setup_washdata_entry)
    store = manager.recorder._store  # noqa: SLF001
    save = _FailingSave(store, fail={1}, hold={1})
    monkeypatch.setattr(store, "async_save", save)

    start = asyncio.ensure_future(manager.async_start_recording())
    await save.waiting.wait()
    await manager.async_stop_recording()
    if then == "replaced":
        await manager.async_start_recording()
    await hass.async_block_till_done()
    cards = len(_cards(calls))
    save.release.set()
    with pytest.raises(PermissionError):
        await start
    await hass.async_block_till_done()

    assert len(_cards(calls)) == cards, "a card for a recording this Start no longer owns"
    if then == "stopped":
        assert not manager.recorder.is_recording
        assert manager._remove_recording_timer is None  # noqa: SLF001


# ── Recorder: a Stop cancelled behind an earlier write (body recorder.py 264) ─


async def _on_disk(hass: HomeAssistant, key: str) -> dict[str, Any]:
    """What the next setup loads: the file, not this store's memory."""
    return await rec_mod.RecorderStore(
        hass, rec_mod.STORAGE_VERSION, f"{rec_mod.STORAGE_KEY_RECORDER}.{key}"
    ).async_load()


async def test_a_stop_cancelled_by_a_reload_is_written_at_unload(
    hass: HomeAssistant,
) -> None:
    """A notification Stop's save waited behind an earlier write; the reload
    cancelled it (the shutdown cancels tracked tasks before the flush). Inactive,
    nothing pending, no failure and no save running: the retirement flush wrote
    nothing, and the next setup restored the recording as active."""
    key = "r42_cancelled_stop"
    rec = rec_mod.CycleRecorder(hass, key)
    await rec.start_recording()
    rec.process_reading(500.0)
    lock = rec._store._write_lock  # noqa: SLF001 - an earlier write holds the Store
    await lock.acquire()
    try:
        stop = asyncio.ensure_future(rec.stop_recording())
        for _ in range(5):
            await asyncio.sleep(0)
        assert not stop.done()
        stop.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stop
    finally:
        lock.release()
    assert not rec.is_recording

    await rec.async_flush(retire=True)

    assert (await _on_disk(hass, key))["is_recording"] is False, (
        "the stopped recording comes back"
    )


# ── Cancel clears the Start card after a restart (body manager.py 8466) ──────

PHONE = "notify.mobile_app_phone"  # Start, Finish, Live Progress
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


async def test_cancel_after_a_restart_clears_the_start_card_on_a_start_only_phone(
    hass: HomeAssistant, freezer
) -> None:
    """HA restarted during an announced cycle: the restore kept "start sent" but
    not where the card went, so Cancel's clear skipped the Start-only phone and it
    kept "Washer started"."""
    from tests.real_manager import boot, feed, make_entry  # noqa: PLC0415

    calls = _record(hass)
    entry = make_entry(hass, {
        "notify_start_services": [PHONE, OTHER],
        "notify_finish_services": [PHONE],
        "notify_live_services": [PHONE],
    })
    mgr = await boot(hass, entry)
    lifecycle = mgr._lifecycle_tag  # noqa: SLF001
    await feed(hass, freezer, 500, 600)
    assert mgr.detector.state == STATE_RUNNING
    assert [d["message"] for d in _on_tag(calls, "mobile_app_b", lifecycle)] == [
        "Washer started."
    ]
    # The snapshot an HA stop writes; the unload below writes its own.
    assert "mobile_app_b" in mgr._augment_active_snapshot({})["start_card_phones"]  # noqa: SLF001
    await mgr.async_shutdown()
    await hass.async_block_till_done()

    freezer.tick(30)
    mgr2 = await boot(hass, entry)
    assert mgr2.detector.state == STATE_RUNNING
    calls.clear()

    assert await mgr2.async_cancel_cycle()
    await hass.async_block_till_done()

    assert mgr2.profile_store.get_past_cycles()[-1]["status"] == STATE_INTERRUPTED
    assert [d["message"] for d in _on_tag(calls, "mobile_app_b", lifecycle)] == [CLEAR], (
        "the start card stayed on the Start-only phone"
    )
    await mgr2.async_shutdown()


async def test_cancel_clears_the_start_card_on_a_phone_taken_off_start(
    hass: HomeAssistant, freezer
) -> None:
    """The Start-only phone was taken off Start Services during the cycle: Cancel
    read only the current list, so the card it got stayed."""
    from tests.real_manager import boot, feed, make_entry  # noqa: PLC0415

    calls = _record(hass)
    entry = make_entry(hass, {
        "notify_start_services": [PHONE, OTHER],
        "notify_finish_services": [PHONE],
        "notify_live_services": [PHONE],
    })
    mgr = await boot(hass, entry)
    lifecycle = mgr._lifecycle_tag  # noqa: SLF001
    await feed(hass, freezer, 500, 600)
    assert _on_tag(calls, "mobile_app_b", lifecycle)
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, "notify_start_services": [PHONE]}
    )
    await mgr.async_reload_config(entry)
    await hass.async_block_till_done()
    assert mgr.detector.state == STATE_RUNNING
    calls.clear()

    assert await mgr.async_cancel_cycle()
    await hass.async_block_till_done()

    assert [d["message"] for d in _on_tag(calls, "mobile_app_b", lifecycle)] == [CLEAR]
    await mgr.async_shutdown()


# ── Remind me at home: an arrival marks the held repeat (body manager.py 11459)


async def test_an_arrival_send_is_not_repeated_by_the_presence_flush(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """Anna (not on the presence list) waits to get home; Ben (on it) leaves, so
    the next repeat is held for him. Anna's arrival sends her one reminder
    directly; Ben's arrival then delivered the held repeat to Anna's phone too."""
    from custom_components.ha_washdata.const import CONF_NOTIFY_PEOPLE  # noqa: PLC0415
    from tests.test_item_760_remind_at_home import (  # noqa: PLC0415
        ANNA, BEN, _feed, _home_id, _move, _nags, _reminded, _tap,
    )

    _, manager, calls = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_PEOPLE: [BEN]}
    )
    await _tap(hass, _home_id(manager, ANNA))
    await _move(hass, BEN, "not_home")
    await _feed(hass, freezer, 0, 330)
    assert manager._clean_reminder_held(), "the repeat waits for Ben"  # noqa: SLF001
    assert len(_nags(calls[ANNA])) == 1 and len(_nags(calls[BEN])) == 1

    await _move(hass, ANNA, "home")
    assert len(_nags(calls[ANNA])) == 2, "the arrival reminds her"

    await _move(hass, BEN, "home")
    assert len(_nags(calls[BEN])) == 2, "Ben gets the held repeat"
    assert len(_nags(calls[ANNA])) == 2, "Anna got the same reminder twice"

    # The next repeat is a new reminder: it reaches her again.
    await _feed(hass, freezer, 0, 330)
    assert len(_nags(calls[ANNA])) == 3
