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
"""PR #558 review round 41 reproducers (manager group, item 807)."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
from homeassistant.core import HomeAssistant

from custom_components.ha_washdata import cycle_detector as cd_mod
from custom_components.ha_washdata.const import (
    STATE_FINISHED,
    STATE_INTERRUPTED,
    STATE_RUNNING,
)


class _Conn:
    """A WebSocket connection that keeps the result it was sent."""

    def __init__(self) -> None:
        self.results: list[Any] = []
        self.errors: list[Any] = []

    def send_result(self, _msg_id: int, result: Any) -> None:
        self.results.append(result)

    def send_error(self, _msg_id: int, *args: Any) -> None:
        self.errors.append(args)


async def _ws(hass: HomeAssistant, handler: Any, **msg: Any) -> Any:
    conn = _Conn()
    await handler.__wrapped__(hass, conn, {"id": 1, **msg})
    await hass.async_block_till_done()
    assert not conn.errors, conn.errors
    return conn.results[-1]


# ── A discarded run retires its confirmation token (body manager.py 13601) ───


@pytest.mark.parametrize("command", ["terminate_cycle", "cancel_cycle"])
async def test_a_pump_out_discard_retires_the_confirmation_token(
    hass: HomeAssistant, freezer, monkeypatch, command: str
) -> None:
    """A dishwasher's pump-out shown as a running cycle, Finish (or Cancel) opened
    on it; the pump-out ends and is discarded. The discard kept the run's token,
    so the confirmation passed the token check and got a generic no-op ("No active
    cycle to cancel") instead of ``cycle_changed``."""
    from custom_components.ha_washdata import ws_api  # noqa: PLC0415
    from tests.real_manager import boot, feed, make_entry, record_notify  # noqa: PLC0415

    # The 30 min dishwasher floor keeps a short run open past the pump-out window.
    monkeypatch.setattr(cd_mod, "DISHWASHER_MIN_CYCLE_DURATION_S", 0.0)
    record_notify(hass)
    entry = make_entry(hass, {"device_type": "dishwasher"})
    mgr = await boot(hass, entry)
    await feed(hass, freezer, 1500, 1800)
    await feed(hass, freezer, 0, 300)
    assert mgr.detector.state == STATE_FINISHED
    stored = len(mgr.profile_store.get_past_cycles())
    await feed(hass, freezer, 15, 120)
    assert mgr.detector.state == STATE_RUNNING
    token = mgr.active_cycle_token
    assert token

    await feed(hass, freezer, 0, 600)
    assert len(mgr.profile_store.get_past_cycles()) == stored, "the pump-out was stored"
    assert mgr.detector.state == STATE_INTERRUPTED
    assert mgr.active_cycle_token == "", "the discarded run kept its token"

    handler = getattr(ws_api, f"ws_{command}")
    reply = await _ws(
        hass, handler, type=f"ha_washdata/{command}", entry_id=entry.entry_id,
        cycle_token=token,
    )
    assert reply == {"ok": False, "error": "cycle_changed"}
    await mgr.async_shutdown()


# ── A held unload reminder waits for a start probe's outcome (body ~8841) ────


@pytest.mark.parametrize("commits", [False, True], ids=["probe-aborts", "probe-commits"])
@pytest.mark.parametrize("hold", ["presence", "quiet hours"])
async def test_a_held_reminder_waits_for_a_start_probe(
    hass: HomeAssistant, setup_washdata_entry, freezer, monkeypatch, hold: str, commits: bool
) -> None:
    """The repeat waits for someone home (or for the quiet hours to end); a start
    probe opens; Ben arrives (or the quiet hours end) before it resolves. The
    flush sent the waiting load's reminder into what may be a new one. Held now:
    an abort delivers it, a commit drops it."""
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_NOTIFY_PEOPLE,
        NOTIFY_EVENT_CLEAN,
        STATE_STARTING,
    )
    from tests.test_item_760_remind_at_home import (  # noqa: PLC0415
        ANNA, BEN, _feed, _move, _nags, _reminded,
    )

    extra = {CONF_NOTIFY_PEOPLE: [ANNA, BEN]} if hold == "presence" else {}
    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer, **extra)
    if hold == "presence":
        await _move(hass, BEN, "not_home")
    else:
        monkeypatch.setattr(manager, "_in_quiet_hours", lambda *a, **k: True)
        monkeypatch.setattr(manager, "_seconds_until_quiet_end", lambda *a, **k: 3600.0)
    await _feed(hass, freezer, 0, 330)
    assert manager._clean_reminder_held(), "the repeat waits"  # noqa: SLF001
    assert len(_nags(calls[BEN])) == 1
    await _feed(hass, freezer, 500, 30)
    assert manager.detector.state == STATE_STARTING
    assert manager.is_clean_state

    if hold == "presence":
        await _move(hass, BEN, "home")
    else:
        monkeypatch.setattr(manager, "_in_quiet_hours", lambda *a, **k: False)
        monkeypatch.setattr(manager, "_seconds_until_quiet_end", lambda *a, **k: 0.0)
        manager._flush_quiet_hours_notifications()  # noqa: SLF001 - the window's end
        await hass.async_block_till_done()

    assert len(_nags(calls[BEN])) == 1, "reminded into a start probe"
    if commits:
        await _feed(hass, freezer, 500, 60)
        assert manager.detector.state == STATE_RUNNING
        assert not manager._clean_reminder_held()  # noqa: SLF001
        assert len(_nags(calls[BEN])) == 1
    else:
        await _feed(hass, freezer, 0, 30)
        assert manager.detector.state != STATE_STARTING
        assert manager.is_clean_state
        assert len(_nags(calls[BEN])) == 2, "the abort did not deliver the held reminder"
        assert not any(
            n.get("event_type") == NOTIFY_EVENT_CLEAN
            for n in manager._pending_notifications  # noqa: SLF001
        )


# ── Unload during a Stop or Discard write waits for it (body recorder.py 286) ─


@pytest.mark.parametrize("op", ["stop", "discard"])
async def test_an_unload_during_a_stop_or_discard_write_waits_for_it(
    hass: HomeAssistant, op: str
) -> None:
    """Stop (or Discard) was writing when the entry unloaded: the recorder was
    inactive with nothing pending and no failure yet, so the retirement flush
    returned at once, and the next setup loaded the file from before the write:
    the stopped recording (or the discarded run) came back."""
    import asyncio  # noqa: PLC0415

    from homeassistant.helpers.storage import Store  # noqa: PLC0415

    from custom_components.ha_washdata import recorder as rec_mod  # noqa: PLC0415

    key = f"r41_{op}"
    rec = rec_mod.CycleRecorder(hass, key)
    await rec.start_recording()
    rec.process_reading(500.0)
    if op == "discard":
        await rec.stop_recording()

    real = Store._async_write_data
    writing, gate = asyncio.Event(), asyncio.Event()

    async def _slow(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        if not gate.is_set():
            writing.set()
            await gate.wait()
        return await real(self, *args, **kwargs)

    with patch.object(Store, "_async_write_data", _slow):
        press = asyncio.ensure_future(
            rec.stop_recording() if op == "stop" else rec.clear_last_run()
        )
        await writing.wait()
        flush = asyncio.ensure_future(rec.async_flush(retire=True))
        for _ in range(10):
            await asyncio.sleep(0)
        returned_early = flush.done()
        gate.set()
        await press
        await flush

    assert not returned_early, "the retirement flush returned while the write ran"
    data = await rec_mod.RecorderStore(
        hass, rec_mod.STORAGE_VERSION, f"{rec_mod.STORAGE_KEY_RECORDER}.{key}"
    ).async_load()
    if op == "stop":
        assert data["is_recording"] is False
    else:
        assert data["last_run"] is None


# ── Cancel that only stops a recording says so (body ws_api.py 8210) ────────


@pytest.mark.parametrize("recording", [True, False], ids=["recording", "cycle"])
async def test_cancel_that_only_stops_a_recording_says_so(
    hass: HomeAssistant, freezer, recording: bool
) -> None:
    """Cancel pressed on an idle appliance that is only recording: the recording
    is stopped and kept, but the reply was the same ``ok`` as a cancelled cycle,
    so the panel said "Cycle cancelled". A cancelled cycle still reads as one."""
    from custom_components.ha_washdata import ws_api  # noqa: PLC0415
    from tests.real_manager import boot, feed, make_entry, record_notify  # noqa: PLC0415

    record_notify(hass)
    entry = make_entry(hass)
    mgr = await boot(hass, entry)
    if recording:
        await mgr.async_start_recording()
    else:
        await feed(hass, freezer, 500, 600)
        assert mgr.detector.state == STATE_RUNNING
    await hass.async_block_till_done()

    reply = await _ws(
        hass, ws_api.ws_cancel_cycle, type="ha_washdata/cancel_cycle",
        entry_id=entry.entry_id,
    )

    if recording:
        assert reply == {"ok": True, "outcome": "recording"}
        assert not mgr.recorder.is_recording
        assert mgr.recorder.last_run is not None, "the recording is kept"
    else:
        assert reply == {"ok": True}
        assert mgr.profile_store.get_past_cycles()[-1]["status"] == STATE_INTERRUPTED
    await mgr.async_shutdown()


# ── An obsolete Stop fix no longer holds back Off Delay (body ws_api.py 353) ─

_STOP_FIX = {"value": 4.0, "owner": "standby_floor", "corrective": True}
_OFF = {"value": 75, "owner": "operational"}
_PAUSES = (75, "Sized to outlast real pauses", "suggestion.reason.off_delay_pauses", {})


@pytest.mark.parametrize("stop, shown", [(5.0, True), (2.0, False)], ids=["raised", "still-low"])
def test_an_obsolete_stop_fix_does_not_hide_the_off_delay(stop: float, shown: bool) -> None:
    """A pump's stored 4 W Stop fix, Stop then raised to 5 W by hand: the fix is
    hidden (it no longer raises Stop), but the Off Delay rule still counted it as
    pending and hid an Off Delay suggestion with it. A fix that still applies
    (Stop at 2 W) keeps priority."""
    from unittest.mock import MagicMock  # noqa: PLC0415

    from custom_components.ha_washdata.ws_api import _visible_suggestions  # noqa: PLC0415

    store = MagicMock()
    store.get_suggestions.return_value = {"stop_threshold_w": dict(_STOP_FIX), "off_delay": dict(_OFF)}
    store.get_locked_suggestions.return_value = []
    merged = {"device_type": "pump", "stop_threshold_w": stop, "off_delay": 180}
    keys = [key for key, *_ in _visible_suggestions(store, merged, "pump")]
    assert ("off_delay" in keys) is shown
    assert ("stop_threshold_w" in keys) is not shown


@pytest.mark.parametrize("stop, offered", [(5.0, True), (2.0, False)], ids=["raised", "still-low"])
def test_the_operational_pass_offers_off_delay_beside_an_obsolete_stop_fix(
    monkeypatch, stop: float, offered: bool
) -> None:
    from unittest.mock import MagicMock  # noqa: PLC0415

    from custom_components.ha_washdata.suggestion_engine import (  # noqa: PLC0415
        CorrectionVerdict,
        SuggestionEngine,
    )

    store = MagicMock()
    store.get_past_cycles.return_value = []
    store.get_profiles.return_value = {}
    store.get_suggestions.return_value = {"stop_threshold_w": dict(_STOP_FIX)}
    eng = SuggestionEngine(None, "e", store, device_type="pump").for_job(
        options={"stop_threshold_w": stop}
    )
    monkeypatch.setattr(eng, "_suggest_off_delay_from_pauses", lambda *a, **k: _PAUSES)
    monkeypatch.setattr(eng, "check_correction", lambda values: CorrectionVerdict(True, "ok"))
    assert ("off_delay" in eng.generate_operational_suggestions(10.0, 5.0)) is offered


@pytest.mark.parametrize("stop, kept", [(5.0, True), (2.0, False)], ids=["raised", "still-low"])
async def test_the_purge_keeps_an_off_delay_beside_an_obsolete_stop_fix(
    hass: HomeAssistant, setup_washdata_entry, stop: float, kept: bool
) -> None:
    from custom_components.ha_washdata.const import DOMAIN  # noqa: PLC0415

    entry = await setup_washdata_entry(
        device_type="pump", options={"stop_threshold_w": stop, "start_threshold_w": 10.0}
    )
    lm = hass.data[DOMAIN][entry.entry_id].learning_manager
    stored = lm.profile_store._data.setdefault("suggestions", {})  # noqa: SLF001
    stored["stop_threshold_w"] = dict(_STOP_FIX)
    stored["off_delay"] = dict(_OFF)
    lm.purge_stale_suggestions()
    assert ("off_delay" in (lm.profile_store.get_suggestions() or {})) is kept
