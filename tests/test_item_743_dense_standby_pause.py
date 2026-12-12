# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Register item 743: the envelope pause held a re-reported dishwasher standby.

An envelope (verified) pause ends only on the sustained-quiet release (#375), and a
standby above the Stop Threshold never accrues quiet. Item 611 let the standby-band
finalise pass that pause past the dishwasher's terminal event, but only on the
watchdog tick, so a plug that keeps re-reporting its standby (a reading every
minute) stayed open until the door: 68 of 214 replayed dishwashers standby-closed
on such a plug against 127 on a silent one. The readings path now passes it too.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from custom_components.ha_washdata.cycle_detector import CycleDetector
from custom_components.ha_washdata.detector_config import build_detector_config

DRAIN_W = 15.0
STANDBY_W = 2.5  # stop 1.2 W, start 3.0 W
T0 = datetime(2026, 11, 6, 13, 55, tzinfo=timezone.utc)


def _match(expected: float, quiet: float | None) -> tuple[Any, ...]:
    return ("Eco", 0.85, expected, None, False, False, False, False, None, None, quiet, 0.0, None)


def _detector(quiet: float | None = 1800.0) -> tuple[CycleDetector, list[dict[str, Any]]]:
    """Heating, the pump, a 30 min drying at the standby draw, the pump-out, standby."""
    ended: list[dict[str, Any]] = []
    cfg = build_detector_config({"min_power": 2.0}, {}, "dishwasher")
    det = CycleDetector(
        cfg, lambda *_: None, ended.append, profile_matcher=lambda _r: _match(3600.0, quiet)
    )
    for at, watts in ((0, 2000.0), (600, 50.0), (1500, STANDBY_W), (3300, DRAIN_W), (3360, STANDBY_W)):
        det.process_reading(watts, T0 + timedelta(seconds=at))
        det.update_match(_match(3600.0, quiet))
    return det, ended


def _rereport(
    det: CycleDetector, ended: list[dict[str, Any]], until_s: int, every_s: int = 60
) -> int | None:
    """The plug sends its standby again every minute after the pump-out; the
    offset of the reading that closed the cycle, or None."""
    for at in range(3360 + every_s, until_s + 1, every_s):
        det.process_reading(STANDBY_W, T0 + timedelta(seconds=at))
        if ended:
            return at
    return None


def test_a_re_reported_standby_closes_past_the_pump_out_despite_the_envelope_pause() -> None:
    det, ended = _detector()
    det.set_verified_pause(True)
    closed_at = _rereport(det, ended, 3360 + 1800)
    assert len(ended) == 1
    assert ended[0]["status"] == "completed"
    # One window after the pump-out (and its trailing reading), not at the door.
    assert closed_at is not None and closed_at <= 3360 + 660 + 60
    # The standby is trimmed off: the stored cycle ends on the pump-out.
    assert ended[0]["duration"] <= 3360 + 30


def test_a_re_reported_standby_closes_without_a_pause_as_before() -> None:
    det, ended = _detector()
    assert _rereport(det, ended, 3360 + 1800) is not None


def test_a_user_pause_still_holds_a_re_reported_standby() -> None:
    det, ended = _detector()
    det.set_user_paused(True, T0 + timedelta(seconds=3400))
    det.set_verified_pause(True)
    _rereport(det, ended, 3360 + 1800)
    assert ended == []


def test_the_envelope_pause_holds_without_a_measured_terminal_quiet() -> None:
    """#518 fails closed: with no measured quiet there is no terminal event, and the
    drying plateau is the same level as the standby after it."""
    det, ended = _detector(quiet=None)
    det.set_verified_pause(True)
    _rereport(det, ended, 3360 + 1800)
    assert ended == []
