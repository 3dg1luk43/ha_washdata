# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Register item 607: the anti-crease window on a plug with a steady 37-90 s cadence.

`_is_anticrease_tail` accepted the ANTI_CREASE_CONFIRM_WINDOW_S (180 s) window only
when a reading inside it was at least 90% of the window old (162 s). On a plug that
reports every 37, 40, 50 or 70-90 s the oldest reading inside sits 148, 160, 150 or
140-160 s back, so the finalise never fired and the cycle waited for another path.

Fix: the reading just before the window is the level at its start (step-hold), so
when it is under ``anti_wrinkle_max_power`` too the window shows a whole tail and is
accepted. A window that starts on a reading above max power keeps the 90% test.

Item 741: these runs used to finalise 4-5 min before the final spin, in the wash's
100/30 W drum stretch past 0.98 x expected, and the spin then restarted a cycle; the
bounds below were one-sided and did not see it. On the clock path the finalise now
asks for the tail's rest as well, so it comes after the spin, once.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from custom_components.ha_washdata.const import (
    ANTI_CREASE_CONFIRM_WINDOW_S,
    SMART_TERM_TAIL_WINDOW_S,
)
from custom_components.ha_washdata.cycle_detector import (
    STATE_ANTI_WRINKLE,
    STATE_RUNNING,
    CycleDetector,
    CycleDetectorConfig,
)

BASE = datetime(2026, 7, 16, 11, 0, 0, tzinfo=timezone.utc)
EXPECTED = 5400.0
WASH_END = 5600.0  # past expected x the finalise ratio (0.98 -> 5292 s)
TAIL_END = 9000.0


def _config() -> CycleDetectorConfig:
    return CycleDetectorConfig(
        min_power=2.0,
        off_delay=150,
        device_type="washing_machine",
        stop_threshold_w=5.0,
        start_threshold_w=6.3,
        anti_wrinkle_enabled=True,
        anti_wrinkle_max_power=400.0,
        anti_wrinkle_max_duration=60.0,
        min_off_gap=480,
    )


def _wash(t: float) -> float:
    if t < 900.0:
        return 2200.0
    if t >= WASH_END - 120.0:
        return 800.0  # the final spin, above anti_wrinkle_max_power
    return 100.0 if int(t) % 120 < 90 else 30.0


def _run(step: float):
    """The wash, then the tumble tail as a plug polled every ``step`` seconds sees
    it: every other report catches a ~60 W drum burst, the rest the ~3 W base, so
    the tail never goes quiet long enough for the ordinary end gates."""
    ended: list[dict] = []
    states: list[tuple[float, str]] = []
    cur = [0.0]
    det = CycleDetector(
        config=_config(),
        on_state_change=lambda _o, n: states.append((cur[0], n)),
        on_cycle_end=ended.append,
    )
    match = ("P", 0.9, EXPECTED, None, False, False, False, False, 60.0, None)
    t, k = 0.0, 0
    while t < TAIL_END:
        power = _wash(t) if t < WASH_END else (60.0 if k % 2 else 3.3)
        cur[0] = t
        det.process_reading(power, BASE + timedelta(seconds=t))
        if not ended:
            det.update_match(match)
        t += step
        k += 1
    return ended, states


def _restarted(states: list[tuple[float, str]], after: float) -> bool:
    return any(s == STATE_RUNNING and t > after for t, s in states)


@pytest.mark.parametrize("step", [37.0, 40.0, 50.0, 70.0, 80.0])
def test_a_steady_sparse_plug_finalises_on_the_tail(step: float) -> None:
    ended, states = _run(step)
    finalised = [t for t, s in states if s == STATE_ANTI_WRINKLE]
    assert ended and finalised, states[-5:]
    # After the spin (item 741), one window plus a reading or two after it, not the
    # trace's end; one cycle.
    assert WASH_END < finalised[0]
    assert finalised[0] - WASH_END <= ANTI_CREASE_CONFIRM_WINDOW_S + 2 * step + 1.0
    assert ended[0]["termination_reason"] == "smart"
    assert len(ended) == 1 and not _restarted(states, finalised[0])


@pytest.mark.parametrize("step", [10.0, 30.0])
def test_a_dense_plug_finalises_on_the_tail(step: float) -> None:
    """After the spin, once both the 180 s window and the #364 trailing mean (the
    last 5% of the run, 270 s here, at most 3.5 x the profile's 60 W tail) have
    cleared it: 200-220 s on these plugs. One window plus a reading was the bound
    while the run finalised before the spin (item 741)."""
    ended, states = _run(step)
    finalised = [t for t, s in states if s == STATE_ANTI_WRINKLE]
    assert finalised
    assert WASH_END + ANTI_CREASE_CONFIRM_WINDOW_S <= finalised[0]
    assert finalised[0] <= WASH_END + SMART_TERM_TAIL_WINDOW_S
    assert len(ended) == 1 and not _restarted(states, finalised[0])


def test_a_window_that_starts_on_the_spin_still_waits() -> None:
    """Step-hold: when the reading before the window is the spin, the start of the
    window was spin, so it needs the 90% test (a reading inside it >= 162 s old)."""
    det = CycleDetector(
        config=_config(), on_state_change=lambda _o, _n: None, on_cycle_end=lambda _d: None,
    )
    match = ("P", 0.9, EXPECTED, None, False, False, False, False, 60.0, None)
    t = 0.0
    while t < WASH_END:
        det.process_reading(_wash(t), BASE + timedelta(seconds=t))
        det.update_match(match)
        t += 40.0
    # The last spin reading, then tail readings 40 s apart: at ``now`` the window
    # (180 s) holds readings 144..0 s old and the reading before it is the spin.
    spin = BASE + timedelta(seconds=t)
    det.process_reading(800.0, spin)
    for i, offset in enumerate((41.0, 81.0, 121.0, 161.0)):
        det.process_reading(60.0 if i % 2 else 3.3, spin + timedelta(seconds=offset))
    now = spin + timedelta(seconds=185.0)
    det.process_reading(3.3, now)
    assert det.state != STATE_ANTI_WRINKLE
    assert not det._is_anticrease_tail(now)  # noqa: SLF001
