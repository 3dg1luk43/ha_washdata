"""PR #558 review round 40: detector and progress findings.

Each test reproduces the finding it names; see the docstrings.
"""
from __future__ import annotations

from unittest.mock import PropertyMock, patch

from custom_components.ha_washdata.const import STATE_OFF, STATE_PAUSED
from custom_components.ha_washdata.cycle_detector import CycleDetector
from tests.test_item_753_finish import WASH_S, run  # noqa: F401 - fixture


def test_a_dishwasher_finish_ignores_the_previous_cycles_pump_out(run) -> None:  # noqa: F811
    """r40 cycle_detector: the end-spike flag was cleared only on entering ENDING,
    so a new cycle still PAUSED (its learned end wait above Off Delay) read the
    previous cycle's terminal pump-out and Finish filed a quiet mid-programme
    phase as a trusted completion."""
    r = run("dishwasher")
    # What the previous run left: its pump-out at the expected length.
    r.det._end_spike_seen = True  # noqa: SLF001
    r.det._end_spike_duration = 2 * WASH_S  # noqa: SLF001
    r.det.reset(STATE_OFF)
    with patch.object(
        CycleDetector, "_dynamic_end_threshold", new_callable=PropertyMock, return_value=3600.0
    ):
        r.feed(500.0, 500.0)
        r.feed(0.0, 900.0)
        assert r.det.state == STATE_PAUSED
        assert not r.det._finish_trusted(r.det._power_readings[-1][0])  # noqa: SLF001

