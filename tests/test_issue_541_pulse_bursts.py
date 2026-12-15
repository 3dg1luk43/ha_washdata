# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""#541 drum pulses, PR #558 review (r1 B7, r13 B11, r14 B2, r15 B14, r15 B15,
r16 B19).

Both pulse readers (the live programme-end event and the stored tail habit) cut
the trace at the run-down boundary before counting, so a burst already running
there lost its start and a 45 s burst counted as a 30 s pulse. Bursts closer than
``SHAPE_TAIL_BRIDGE_S`` were documented to join and did not. The shape end of a
washer's tail could land inside the last reading's hold, before the power dropped.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from custom_components.ha_washdata import spin_rhythm as sr

sys.path.insert(0, str(Path(__file__).parent))
from test_issue_541_anticrease_tail_shape import (  # noqa: E402
    SPIN_END,
    STOP,
    _peq,
    _trace,
)

# The sparse W1 trace (15 s readings, flat tail) ends its programme here; the
# pulses count from 30 s later.
END = 4228.0


def _with(t: list[float], p: list[float], watts: dict[float, float]) -> list[float]:
    return [watts.get(x, w) for x, w in zip(t, p)]


def _sparse_tail() -> tuple[list[float], list[float]]:
    t, p = _trace(SPIN_END + 420.0, step=15.0, spin_w=200.0, tail="flat")
    assert sr.active_end_s(t, p) == END
    return t, p


# A burst from 4245 to 4290 (45 s, over the 30 s pulse limit) runs across the skip
# boundary at 4258; one genuine 15 s pulse follows at 4350.
_ACROSS = {4245.0: 60.0, 4260.0: 60.0, 4275.0: 60.0, 4350.0: 60.0}


def test_a_burst_running_at_the_skip_boundary_is_not_a_live_pulse() -> None:
    t, p = _sparse_tail()
    assert _peq(t, _with(t, p, _ACROSS), need_pulses=True) is None


def test_a_burst_running_at_the_skip_boundary_is_not_a_stored_pulse() -> None:
    t, p = _sparse_tail()
    ref = sr.member_tail_reference([(t, _with(t, p, _ACROSS), t[-1])], STOP)
    assert ref["tails5"] == 1
    assert ref["pulsed"] == 0


def test_two_genuine_pulses_after_the_boundary_still_count() -> None:
    t, p = _sparse_tail()
    two = {4275.0: 60.0, 4350.0: 60.0}
    assert _peq(t, _with(t, p, two), need_pulses=True) is not None
    assert sr.member_tail_reference([(t, _with(t, p, two), t[-1])], STOP)["pulsed"] == 1


@pytest.mark.parametrize("t, p, pulses", [
    # A one-second dip joins two 5 s bursts into one 11 s pulse.
    ([0, 5, 6, 11], [20, 0, 20, 0], 1),
    # A gap over SHAPE_TAIL_BRIDGE_S keeps them apart.
    ([0, 5, 16, 21], [20, 0, 20, 0], 2),
    # Joined, the burst runs 40 s: no pulse.
    ([0, 18, 22, 40], [20, 0, 20, 0], 0),
])
def test_bursts_closer_than_the_bridge_are_one_pulse(t, p, pulses) -> None:
    assert sr.short_pulses(t, p, 5.0, 30.0) == pulses


def test_the_shape_end_is_not_inside_the_last_hold() -> None:
    """30 W reported until 150 s and nothing until the 3 W reading at 220 s: the
    drum ran until 220 s, so the programme cannot end at 180 s."""
    t = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 220.0, 340.0]
    p = [30.0] * 6 + [3.0, 3.0]
    assert sr.quiet_tail_end_s(t, p, 5.0) == 220.0
