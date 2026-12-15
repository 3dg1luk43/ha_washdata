# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Register item 741: the anti-crease finalise on the clock path.

With Anti-Wrinkle on and no observed programme end, ``_is_anticrease_tail``
finalises once programme time passes ``anti_crease_finalize_ratio`` x expected and
the 180 s window holds no reading above ``anti_wrinkle_max_power``. Item 607 counted
the reading before the window, so on a strictly periodic plug a washer's 150-350 W
rinse, a washer-dryer drying under a short wash match and a dryer's cool-down past
the #514 release at 1.25 x passed for the tail: 17-23 new early ends per replayed
37-120 s arm with anti-wrinkle forced on.

Fix: on the clock path every anti-wrinkle type must show the tail's rest (half the
window, step-hold median, at or under ``standby_near_stop_ceiling`` of the exit
level), held at most to ``ENDING_HARD_FINALIZE_RATIO`` x expected. The programme-end
path keeps its own test.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Callable
from unittest.mock import patch

import pytest

from custom_components.ha_washdata.const import (
    ANTI_CREASE_CONFIRM_WINDOW_S,
    ANTI_CREASE_PROGRAMME_END_QUIET_S,
    ENDING_HARD_FINALIZE_RATIO,
    STATE_ANTI_WRINKLE,
    STATE_ENDING,
    STATE_PAUSED,
    STATE_RUNNING,
    TerminationReason,
)
from custom_components.ha_washdata.cycle_detector import (
    CycleDetector,
    CycleDetectorConfig,
    MatchContext,
)

T0 = datetime(2026, 12, 3, 8, 0, tzinfo=timezone.utc)


def _config(device_type: str, stop: float = 5.0) -> CycleDetectorConfig:
    return CycleDetectorConfig(
        min_power=2.0,
        off_delay=150,
        device_type=device_type,
        stop_threshold_w=stop,
        start_threshold_w=max(6.0, stop + 1.0),
        anti_wrinkle_enabled=True,
        anti_wrinkle_max_power=400.0,
        anti_wrinkle_max_duration=60.0,
        min_off_gap=480,
    )


def _replay(
    cfg: CycleDetectorConfig,
    power: Callable[[float], float],
    *,
    step: float,
    until: float,
    match: MatchContext,
) -> tuple[list[dict], float | None]:
    """Readings every ``step`` s; returns the finished cycles and when the run
    finalised into anti-wrinkle."""
    ended: list[dict] = []
    clock = {"t": 0.0}
    into_aw: list[float] = []
    det = CycleDetector(
        config=cfg,
        on_state_change=lambda _o, n: into_aw.append(clock["t"]) if n == STATE_ANTI_WRINKLE else None,
        on_cycle_end=ended.append,
    )
    t = 0.0
    while t <= until:
        clock["t"] = t
        det.process_reading(power(t), T0 + timedelta(seconds=t))
        if det.state in (STATE_RUNNING, STATE_PAUSED, STATE_ENDING):
            det.update_match(match)
        t += step
    return ended, (into_aw[0] if into_aw else None)


# -- the fault: a washer's rinse past a shorter match ------------------------

WASH_EXPECTED = 5400.0   # the matched profile; this run's programme is longer
RINSE_END = 7000.0
SPIN_END = 7200.0        # the programme ends with the final spin


def _tail(t: float) -> float:
    """Anti-crease: a 3 W base and a 60 W drum pulse of ~5 s every 53 s (a period
    no tested cadence divides, so the plug catches a pulse now and then)."""
    return 60.0 if int(t) % 53 < 5 else 3.0


def _washer(t: float) -> float:
    if t < 60:
        return 200.0
    if t < 1200:
        return 2100.0                          # heater
    if t < RINSE_END:
        return 150.0 + (int(t) * 37) % 201     # rinse and drum, 150-350 W
    if t < SPIN_END:
        return 800.0                           # final spin, above max power
    return _tail(t)


@pytest.mark.parametrize("step", [30.0, 37.0, 40.0, 50.0])
def test_a_rinse_past_a_shorter_match_is_not_the_tail(step: float) -> None:
    """Before: finalised at 0.98 x 5400 s, 31 min before the programme end, in a
    rinse under ``anti_wrinkle_max_power``. Now the rinse never rests, so the
    finalise waits for the tail after the final spin."""
    ended, at = _replay(
        _config("washing_machine"), _washer, step=step, until=SPIN_END + 1200.0,
        match=MatchContext("Kurz 40", 0.8, WASH_EXPECTED),
    )
    assert at is not None and len(ended) == 1
    assert SPIN_END + ANTI_CREASE_CONFIRM_WINDOW_S <= at <= SPIN_END + 600.0
    assert ended[0]["termination_reason"] == TerminationReason.SMART
    assert ended[0]["duration"] >= SPIN_END - 60.0 - step


def test_a_low_stop_threshold_tail_still_rests() -> None:
    """The clock-path bar is max(2 x, + 3 W) of the exit level: a 3 W anti-crease
    base on a 0.8 W Stop Threshold rests (2 x alone, 1.6 W, would hold it to the
    release)."""
    ended, at = _replay(
        _config("washing_machine", stop=0.8), _washer, step=40.0,
        until=SPIN_END + 1200.0, match=MatchContext("Kurz 40", 0.8, WASH_EXPECTED),
    )
    assert at is not None and at <= SPIN_END + 600.0
    assert len(ended) == 1


# -- a clock-path dryer tail that never rests ---------------------------------

DRY_EXPECTED = 5400.0


def _dryer_no_rest(t: float) -> float:
    """Heating, then the drum turns for good at 150-230 W (no rest at all)."""
    if t < 60:
        return 0.0
    if t < 5000:
        return 2050.0 if int(t) % 600 < 420 else 190.0
    return 150.0 + (int(t) * 37) % 81


def test_a_dryer_drum_that_never_rests_finalises_at_twice_expected() -> None:
    """What closes it: the finalise itself, released at ENDING_HARD_FINALIZE_RATIO x
    expected (before: 1.25 x, inside a cool-down still running). The drum keeps
    the power above Stop, so no quiet end comes first; one cycle, never hung."""
    step = 45.0
    start = step  # the first reading over Start opens the cycle
    release = start + DRY_EXPECTED * ENDING_HARD_FINALIZE_RATIO
    ended, at = _replay(
        _config("dryer", stop=2.0), _dryer_no_rest, step=step, until=release + 900.0,
        match=MatchContext("Schranktrocken", 0.8, DRY_EXPECTED),
    )
    assert at is not None
    assert release <= at < release + 600.0, (at, release)
    assert len(ended) == 1
    assert ended[0]["termination_reason"] == TerminationReason.SMART


# -- the programme-end path is unchanged ---------------------------------------

PE_SPIN_END = 4400.0
PE_TAIL_S = 1800.0
PE_EXPECTED = PE_SPIN_END + PE_TAIL_S


def _drum(t: float) -> float:
    return 3.0 if int(t) % 30 < 3 else 75.0


def _miele(t: float) -> float:
    """The #486 Miele shape: heater, drum, final spin, then its anti-crease tail."""
    if t < 60:
        return 200.0
    if t < 1200:
        return 2100.0
    if t < PE_SPIN_END - 200:
        return _drum(t)
    if t < PE_SPIN_END:
        return 700.0
    return _tail(t)


@pytest.mark.parametrize("step", [3.0, 40.0])
def test_a_programme_end_close_is_unchanged(step: float) -> None:
    """Armed by the profile's tail (element 17), the finalise opens on the observed
    programme end, and the clock path's rest test is not asked: the run finalises
    exactly as with the rest test removed."""
    def run(rest_test: bool) -> tuple[list[dict], float | None]:
        match = MatchContext(
            profile_name="Pflegeleicht 40", confidence=0.7,
            expected_duration=PE_EXPECTED, programme_tail_s=PE_TAIL_S,
        )
        if rest_test:
            return _replay(
                _config("washing_machine"), _miele, step=step,
                until=PE_EXPECTED + 120.0, match=match,
            )
        with patch.object(CycleDetector, "_anticrease_rest_pending", return_value=False):
            return _replay(
                _config("washing_machine"), _miele, step=step,
                until=PE_EXPECTED + 120.0, match=match,
            )

    ended, at = run(True)
    assert at is not None and len(ended) == 1
    assert PE_SPIN_END + ANTI_CREASE_PROGRAMME_END_QUIET_S <= at <= PE_SPIN_END + 420.0 + step
    assert (ended, at) == run(False)
