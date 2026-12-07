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
"""Register item 753: Cancel ("I stopped it early").

Stored ``interrupted`` / ``user_cancel``: no finish notification, no Clean state,
not learned from. It acts only on a live cycle, so it never ends an anti-crease
watch. Automations see ``user`` with status ``interrupted``.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import Mock, patch

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    async_capture_events,
    async_fire_time_changed,
    async_mock_service,
)

from custom_components.ha_washdata.button import WashDataCancelCycleButton
from custom_components.ha_washdata.const import (
    CONF_NOTIFY_FINISH_SERVICES,
    DOMAIN,
    EVENT_CYCLE_ENDED,
    STATE_ANTI_WRINKLE,
    STATE_FINISHED,
    STATE_OFF,
    STATE_RUNNING,
    STATE_STARTING,
    EndGate,
    TerminationReason,
)
from custom_components.ha_washdata.cycle_detector import CycleDetector, CycleDetectorConfig

from .real_manager import boot, feed, make_entry, record_notify

T0 = datetime(2026, 9, 1, 10, 0, tzinfo=timezone.utc)
POWER = "sensor.washer_power"


def _detector(**extra) -> tuple[CycleDetector, list[dict]]:
    ends: list[dict] = []
    cfg = CycleDetectorConfig(
        min_power=5.0, off_delay=60, interrupted_min_seconds=150,
        completion_min_seconds=600, start_duration_threshold=0.0,
        start_threshold_w=6.0, stop_threshold_w=4.0, **extra,
    )
    return CycleDetector(cfg, lambda *_: None, ends.append), ends


def _at(s: float) -> datetime:
    return T0 + timedelta(seconds=s)


@pytest.fixture
def clock():
    now = {"t": 0.0}
    with patch("homeassistant.util.dt.now", side_effect=lambda: _at(now["t"])):
        yield now


def _to_state(det: CycleDetector, state: str, clock: dict) -> None:
    """Drive the detector into ``state`` (a 20 min run, then the dip it needs)."""
    det.process_reading(500.0, _at(0))
    if state == "starting":
        clock["t"] = 1
        return
    for t in range(10, 1200, 10):
        det.process_reading(500.0, _at(t))
    if state in ("paused", "ending"):
        t = 1200
        while det.state != state and t < 1800:
            det.process_reading(0.0, _at(t))
            t += 5
    clock["t"] = det._power_readings[-1][0].timestamp() - T0.timestamp() + 1  # noqa: SLF001


@pytest.mark.parametrize("state", ["starting", "running", "paused", "ending"])
def test_cancel_ends_a_live_cycle(clock, state: str) -> None:
    det, ends = _detector()
    _to_state(det, state, clock)
    assert det.state == state, det.state
    assert det.user_cancel() is True
    if state == "starting":
        # A probe that never committed is dropped like any false start.
        assert det.state == STATE_OFF
        return
    assert len(ends) == 1
    end = ends[0]
    assert end["status"] == "interrupted"
    assert end["termination_reason"] == TerminationReason.USER_CANCEL
    assert end["end_gate"] == EndGate.USER_CANCEL


def test_cancel_with_no_cycle_does_nothing(clock) -> None:
    det, ends = _detector()
    assert det.user_cancel() is False
    assert ends == [] and det.state == STATE_OFF


def test_cancel_never_ends_an_anti_crease_watch(clock) -> None:
    det, ends = _detector(device_type="dryer", anti_wrinkle_enabled=True)
    for t in range(0, 900, 10):
        det.process_reading(500.0, _at(t))
    clock["t"] = 900
    det.user_stop()  # Finish: into the anti-wrinkle watch
    assert det.state == STATE_ANTI_WRINKLE
    assert det.user_cancel() is False
    assert det.state == STATE_ANTI_WRINKLE and len(ends) == 1


def test_cancel_on_a_probe_after_the_end_goes_back_to_it(clock) -> None:
    """Item 515: a probe out of Finished that never committed goes back there.
    A Cancel on it did not: it dropped the finished state to off."""
    det, ends = _detector()
    for t in range(0, 1200, 10):
        det.process_reading(500.0, _at(t))
    t = 1200
    while det.state != STATE_FINISHED and t < 4000:
        det.process_reading(0.0, _at(t))
        t += 10
    assert det.state == STATE_FINISHED and len(ends) == 1
    det.process_reading(500.0, _at(t))
    assert det.state == STATE_STARTING
    clock["t"] = t + 1
    assert det.user_cancel() is True
    assert det.state == STATE_FINISHED and len(ends) == 1


def test_cancel_holds_off_a_restart_while_the_drum_still_turns(clock) -> None:
    """Finish's lockout: power still high after the press opens no cycle until it
    has run for STOP_LOCKOUT_RELEASE_SECONDS (180 s, #267)."""
    det, ends = _detector()
    _to_state(det, "running", clock)
    det.user_cancel()
    for t in range(1200, 1350, 10):  # 150 s of the aborted wash's drain
        det.process_reading(500.0, _at(t))
    assert det.state not in (STATE_STARTING, STATE_RUNNING) and len(ends) == 1


OPTS = {
    "min_power": 2.0, "stop_threshold_w": 4.0, "start_threshold_w": 5.0,
    "off_delay": 180, "completion_min_seconds": 300,
    CONF_NOTIFY_FINISH_SERVICES: ["notify.mobile_app_phone"],
}


async def _tick(hass: HomeAssistant, freezer: Any, watts: float) -> None:
    freezer.tick(timedelta(seconds=30))
    hass.states.async_set(POWER, str(watts), {"unit_of_measurement": "W"})
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()


async def _running(hass: HomeAssistant, setup_washdata_entry, freezer) -> tuple[Any, Any, list]:
    calls = async_mock_service(hass, "notify", "mobile_app_phone")
    entry = await setup_washdata_entry(power_sensor=POWER, options=OPTS)
    manager = hass.data[DOMAIN][entry.entry_id]
    for i in range(40):  # 20 min of washing
        await _tick(hass, freezer, 300.0 + 40 * (i % 3))
    assert manager.detector.state == STATE_RUNNING
    return entry, manager, calls


async def test_cancel_sends_no_finish_and_waits_for_no_unload(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    entry, manager, calls = await _running(hass, setup_washdata_entry, freezer)
    events = async_capture_events(hass, EVENT_CYCLE_ENDED)
    before = len(calls)
    await manager.async_cancel_cycle()
    await hass.async_block_till_done()
    for _ in range(4):
        await _tick(hass, freezer, 0.0)

    stored = manager.profile_store.get_past_cycles()
    assert stored[-1]["status"] == "interrupted"
    assert stored[-1]["termination_reason"] == TerminationReason.USER_CANCEL
    assert stored[-1]["end_gate"] == EndGate.USER_CANCEL
    finish = [c for c in calls[before:] if c.data.get("message") != "clear_notification"]
    assert finish == []
    assert manager.is_clean_state is False
    assert len(events) == 1
    data = events[0].data["cycle_data"]
    assert data["termination_reason"] == "user"
    assert data["status"] == "interrupted"
    assert data["end_gate"] == "user_cancel"


@pytest.mark.parametrize(("cancel", "labelled"), [(True, False), (False, True)], ids=["cancel", "finish"])
async def test_a_cancel_is_not_labelled(
    hass: HomeAssistant, setup_washdata_entry, freezer, cancel: bool, labelled: bool
) -> None:
    """Final review of 753: the cycle-end label made a Cancel evidence for its
    program (labelled count, health, trends, pauses, terminal signature), even
    from a hand-picked program; a Finish keeps it."""
    entry, manager, _ = await _running(hass, setup_washdata_entry, freezer)
    await manager.profile_store.create_profile_standalone("Cotton", avg_duration=3600.0)
    assert manager.set_manual_program("Cotton")
    await (manager.async_cancel_cycle() if cancel else manager.async_terminate_cycle())
    await hass.async_block_till_done()
    stored = manager.profile_store.get_past_cycles()[-1]
    assert (stored.get("profile_name") == "Cotton") is labelled


async def test_the_cancel_button(hass: HomeAssistant, setup_washdata_entry, freezer) -> None:
    entry, manager, _ = await _running(hass, setup_washdata_entry, freezer)
    reg = er.async_get(hass)
    entity_id = reg.async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_cancel_cycle")
    assert entity_id is not None
    await hass.services.async_call("button", "press", {"entity_id": entity_id}, blocking=True)
    await hass.async_block_till_done()
    assert manager.profile_store.get_past_cycles()[-1]["termination_reason"] == "user_cancel"


async def test_the_cancel_ws_command(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_ws_client
) -> None:
    # 20 min of washing keeps the test token (30 min) alive for the client.
    entry, manager, _ = await _running(hass, setup_washdata_entry, freezer)
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({"type": f"{DOMAIN}/cancel_cycle", "entry_id": entry.entry_id})
    res = await client.receive_json()
    assert res["success"] is True and res["result"]["ok"] is True
    await hass.async_block_till_done()
    assert manager.profile_store.get_past_cycles()[-1]["termination_reason"] == "user_cancel"
    await client.send_json_auto_id({"type": f"{DOMAIN}/cancel_cycle", "entry_id": entry.entry_id})
    res = await client.receive_json()
    assert res["success"] is True and res["result"]["ok"] is False  # nothing left to cancel


async def test_cancel_stops_a_forgotten_recording(hass, freezer) -> None:
    record_notify(hass)
    entry = make_entry(hass)
    mgr = await boot(hass, entry)
    await mgr.async_start_recording()
    await feed(hass, freezer, 400, 600)
    assert mgr.recorder.is_recording
    await WashDataCancelCycleButton(mgr, entry).async_press()
    await hass.async_block_till_done()
    assert not mgr.recorder.is_recording
    assert mgr.recorder.last_run is not None  # kept for processing, as Finish keeps it
    await mgr.async_shutdown()


def test_the_finish_button_keeps_its_id_and_takes_its_new_icon() -> None:
    from custom_components.ha_washdata.button import WashDataTerminateButton

    entry = Mock(entry_id="abc", title="Washer")
    button = WashDataTerminateButton(Mock(), entry)
    assert button.unique_id == "abc_force_end"
    assert button.translation_key == "force_end_cycle"
    assert button.icon == "mdi:flag-checkered"
    cancel = WashDataCancelCycleButton(Mock(), entry)
    assert cancel.unique_id == "abc_cancel_cycle"
    assert cancel.translation_key == "cancel_cycle"
    assert cancel.icon == "mdi:cancel"
