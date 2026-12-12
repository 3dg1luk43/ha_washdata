# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Register item 611: the standby-band finalise on a silent plug (#518 follow-up).

A change-only plug reports a dishwasher's standby once after the pump-out and then
nothing. The standby-band finalise ran only on readings, and the watchdog injects
one only through its low-power fallback: at or below Min Power, after ``off_delay``
or ``no_update_active_timeout`` of silence. So a standby above Min Power never
closed, and one below waited out that silence before its 10 min window (#518
harness: median 21.3 min). The watchdog tick now asks the detector itself
(``CycleDetector.check_standby_band``), with the last reading's level carried
forward, like the flat-power stop.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from custom_components.ha_washdata.const import DOMAIN, STATE_RUNNING, TerminationReason
from custom_components.ha_washdata.cycle_detector import CycleDetector
from custom_components.ha_washdata.detector_config import build_detector_config

POWER = "sensor.dishwasher_plug_power"
OPTIONS = {
    "min_power": 2.0,  # stop 1.2 W, start 3.0 W
    "off_delay": 1800,
    "watchdog_interval": 30,
    "no_update_active_timeout": 600,
}
DRAIN_W = 15.0
T0 = datetime(2026, 11, 6, 13, 55, tzinfo=timezone.utc)


def _programme(standby: float) -> tuple[tuple[int, float], ...]:
    """Heating, the pump, a 30 min drying at the standby draw, the pump-out, then
    standby. Change-only: one report per level."""
    return ((0, 2000.0), (600, 50.0), (1500, standby), (3300, DRAIN_W), (3360, standby))


def _match(expected: float, quiet: float | None) -> tuple[Any, ...]:
    return ("Eco", 0.85, expected, None, False, False, False, False, None, None, quiet, 0.0, None)


async def _tick(hass: HomeAssistant, freezer: Any, seconds: int, watts: float | None) -> None:
    freezer.tick(timedelta(seconds=seconds))
    if watts is not None:
        hass.states.async_set(POWER, str(watts), {"unit_of_measurement": "W"})
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()


async def _replay(hass: HomeAssistant, setup_washdata_entry, freezer, standby: float):
    entry = await setup_washdata_entry(
        "Dishwasher", power_sensor=POWER, device_type="dishwasher", options=OPTIONS
    )
    manager = hass.data[DOMAIN][entry.entry_id]
    ends: list[dict[str, Any]] = []
    on_end = manager.detector._on_cycle_end

    def _spy(cycle_data: dict[str, Any]) -> None:
        ends.append(cycle_data)
        on_end(cycle_data)

    manager.detector._on_cycle_end = _spy
    t = 0
    for at, watts in _programme(standby):
        while t < at:
            await _tick(hass, freezer, 30, None)
            t += 30
        await _tick(hass, freezer, 30, watts)
        t += 30
        if manager.detector.state == STATE_RUNNING and not manager.detector.matched_profile:
            # No stored profile here: the match the live matcher would hand over.
            manager.detector.update_match(_match(3600.0, 1800.0))
    drain_end = t
    while not ends and t < drain_end + 3600:
        await _tick(hass, freezer, 30, None)
        t += 30
    return ends, t - drain_end, drain_end


@pytest.mark.parametrize("standby", [1.7, 2.5])
async def test_a_silent_standby_closes_one_window_after_the_pump_out(
    hass: HomeAssistant, setup_washdata_entry, freezer, standby: float
) -> None:
    """1.7 W sits under Min Power (2.0 W): the keepalives closed it after 10 min of
    silence plus the window. 2.5 W sits above it: nothing was injected and the
    cycle stayed open until the door opened."""
    ends, after, drain_end = await _replay(hass, setup_washdata_entry, freezer, standby)
    assert [e["status"] for e in ends] == ["completed"]
    assert ends[0]["termination_reason"] == TerminationReason.TIMEOUT
    # The 10 min window after the pump-out, plus a tick.
    assert after <= 11 * 60
    # The standby is trimmed off: the stored cycle ends on the pump-out.
    assert ends[0]["duration"] <= drain_end + 30


def _detector() -> CycleDetector:
    cfg = build_detector_config({"min_power": 2.0}, {}, "dishwasher")
    det = CycleDetector(
        cfg, lambda *_: None, lambda _d: None, profile_matcher=lambda _r: _match(3600.0, 1800.0)
    )
    for at, watts in ((0, 2000.0), (600, 50.0), (1500, 2.5), (3300, DRAIN_W), (3360, 2.5)):
        det.process_reading(watts, T0 + timedelta(seconds=at))
        det.update_match(_match(3600.0, 1800.0))
    return det


def test_the_tick_waits_for_the_window() -> None:
    det = _detector()
    assert not det.check_standby_band(T0 + timedelta(seconds=3360 + 590))
    assert det.check_standby_band(T0 + timedelta(seconds=3360 + 630))


def test_the_tick_does_nothing_in_a_recorded_outage() -> None:
    det = _detector()
    det.mark_sensor_unavailable(T0 + timedelta(seconds=3400))
    assert not det.check_standby_band(T0 + timedelta(seconds=3360 + 900))


def test_the_tick_does_nothing_under_the_stop_threshold() -> None:
    """Below stop the keepalives reach the readings path; the tick stays out."""
    det = _detector()
    det.process_reading(0.5, T0 + timedelta(seconds=3400))
    assert not det.check_standby_band(T0 + timedelta(seconds=3400 + 900))


_REPO = Path(__file__).resolve().parent.parent
_DISHWASHER = _REPO / "cycle_data" / "me" / "washdata_export_01KX67PQ.json"


@pytest.mark.slow
@pytest.mark.skipif(not _DISHWASHER.exists(), reason="export not in cycle_data/")
def test_the_playground_replays_the_tick() -> None:
    """``end_gate_eval --standby-tail 1.25x --standby-cadence silent`` on a stored
    Eco run: 0.125 W on a 0.1 W stop sits above Min Power (0.1 W), so no keepalive
    ever reached it and the replay held it until the door opened (2 h)."""
    sys.path.insert(0, str(_REPO / "devtools"))
    import end_gate_eval  # noqa: E402  # pylint: disable=import-outside-toplevel

    end_gate_eval._setup_replay(False, False)  # noqa: SLF001
    cycles = end_gate_eval._load_doc(_DISHWASHER, True)["data"]["past_cycles"]  # noqa: SLF001
    only = frozenset(
        i for i, c in enumerate(cycles) if str(c.get("id")).startswith("c581978ff26c")
    )
    standby = {"level": "1.25x", "cadence": "silent", "minutes": 120.0, "lift": False,
               "floor": False}
    rows = end_gate_eval._replay_export(  # noqa: SLF001
        _DISHWASHER, False, True, all_formats=True, standby=standby, only=only
    )
    assert len(rows) == 1
    row = rows[0][1]
    assert row["sb_final_s"] is not None
    assert row["finishes_s"][0] - row["prog_end_s"] <= 15 * 60
    assert row["detected_count"] == 1


def test_an_envelope_pause_does_not_hold_the_tick_past_the_pump_out() -> None:
    """Only a match tick releases the envelope's verified pause, and a silent plug
    gets none: past the dishwasher's terminal event the tick closes anyway."""
    det = _detector()
    det.set_verified_pause(True)
    assert det.check_standby_band(T0 + timedelta(seconds=3360 + 630))


def test_a_user_pause_still_holds_the_tick() -> None:
    det = _detector()
    det.set_user_paused(True, T0 + timedelta(seconds=3400))
    det.set_verified_pause(True)
    assert not det.check_standby_band(T0 + timedelta(seconds=3360 + 900))


def test_a_verified_pause_before_the_expected_end_skips_the_event_scan(monkeypatch) -> None:
    """PR #558 review round 8: during a verified pause the terminal-event scan ran
    on every reading, even before the expected end, where the duration gate
    rejects the close anyway. The cheap gate runs first; the answer is the same."""
    det = _detector()
    det.update_match(_match(7200.0, 1800.0))
    det.set_verified_pause(True)
    calls: list[datetime] = []
    real = CycleDetector._terminal_event_seen  # noqa: SLF001

    def _spy(self: CycleDetector, ts: datetime) -> bool:
        calls.append(ts)
        return real(self, ts)

    monkeypatch.setattr(CycleDetector, "_terminal_event_seen", _spy)
    assert not det.check_standby_band(T0 + timedelta(seconds=3360 + 630))
    assert calls == []
