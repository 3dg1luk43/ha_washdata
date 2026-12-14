"""PR #558 review round 39: detector, progress and spin-rhythm findings.

Each test reproduces the finding it names; see the docstrings.
"""
from __future__ import annotations

from datetime import timedelta

import pytest

from tests.test_item_753_finish import T0 as T753, run  # noqa: F401 - fixture


def test_a_dishwasher_finish_is_not_capped_before_a_throttled_active_report(
    run,  # noqa: F811
) -> None:
    """r39 cycle_detector: a matched dishwasher with its pump-out seen keeps its
    tail only to the last processed activity (490 s). A 200 W report at 650 s
    the sampling throttle dropped counts for Finish, yet the kept tail ended
    before it: 490 s, under the 600 s Completion Minimum, filed interrupted."""
    r = run("dishwasher")
    r.feed(500.0, 500.0)
    r.feed(0.0, 640.0)
    r.det.note_dropped_report(200.0, T753 + timedelta(seconds=650.0))
    r.feed(0.0, 900.0)
    r.det._end_spike_seen = True  # noqa: SLF001
    r.det._end_spike_duration = r.det._expected_duration  # noqa: SLF001
    assert r.det._expected_duration > 0  # noqa: SLF001 - matched
    end = r.press(900.0)
    assert end["status"] == "completed"
    assert end["duration"] == pytest.approx(650.0)
    last_t, last_p = end["power_data"][-1]
    assert last_t == pytest.approx(650.0)
    assert last_p == pytest.approx(200.0)


def test_a_throttled_finish_report_at_stop_keeps_its_power(run) -> None:  # noqa: F811
    """r39 cycle_detector: a dropped report exactly at Stop (1.2 W here) is
    activity for Finish, which ends the run there; the trailing trim (strictly
    above Stop) removed it and the stored end read the next 0 W report."""
    r = run("washing_machine", matched=False)
    r.feed(500.0, 500.0)
    r.feed(0.0, 640.0)
    r.det.note_dropped_report(1.2, T753 + timedelta(seconds=650.0))
    r.feed(0.0, 900.0)
    end = r.press(900.0)
    assert end["duration"] == pytest.approx(650.0)
    last_t, last_p = end["power_data"][-1]
    assert last_t == pytest.approx(650.0)
    assert last_p == pytest.approx(1.2)


class _ShortStdStore:
    """An envelope whose std band covers only its first three grid points."""

    def __init__(self) -> None:
        grid = [0.0, 15.0, 30.0, 60.0, 120.0]
        avg = [10.0, 100.0, 10.0, 30.0, 40.0]
        self.env = {
            "avg": [[t, y] for t, y in zip(grid, avg)],
            "min": [[t, 0.8 * y] for t, y in zip(grid, avg)],
            "max": [[t, 1.2 * y] for t, y in zip(grid, avg)],
            "std": [[t, 150.0] for t in grid[:3]],
            "time_grid": grid, "target_duration": 120.0, "updated": "r39",
        }

    def get_envelope(self, _name):  # noqa: ANN001
        return self.env


def test_a_short_std_band_that_covers_the_window_sizes_the_variance() -> None:
    """r39 progress: the live window [10, 100, 10] W at 0/15/30 s matches the
    envelope's start, where the std band (150 W) has data; the guard asked the
    band to reach the envelope's END, read 0 W, and a forward step smoothed at
    0.2 instead of 0.05."""
    from custom_components.ha_washdata import progress  # noqa: PLC0415

    trace = [(T753 + timedelta(seconds=s), w) for s, w in ((0, 10.0), (15, 100.0), (30, 10.0))]
    out = progress.estimate_phase_progress(_ShortStdStore(), trace, 30.0, "P")
    assert out is not None
    assert out[1] == pytest.approx(150.0)


class _TailStore:
    def __init__(self, refs: dict) -> None:
        self.refs = refs

    def get_profiles(self) -> dict:
        return {name: {} for name in self.refs}

    def get_envelope(self, name):  # noqa: ANN001
        return {"tail_ref": self.refs[name]}


def test_an_impossible_heater_tail_count_casts_no_device_vote() -> None:
    """r39 progress: an imported reference claiming 3 heater-relative tails of 2
    members voted the device-wide habit, which armed the matched programme's
    event-only finalise and turned its shape clock off; the matched programme
    has only shape-derived tails."""
    from custom_components.ha_washdata import progress  # noqa: PLC0415

    store = _TailStore({
        "Imported": {"n": 2, "hr_with_tail": 3, "hr_median_s": 180.0},
        "Cotton": {"n": 2, "hr_with_tail": 0, "hr_median_s": 0.0,
                   "with_tail": 2, "median_s": 300.0},
    })
    out = progress.anticrease_tail_evidence(store, "washing_machine", "Cotton")
    assert out is not None
    assert out[1] is False
    # A possible count still votes: 2 of 2 make the habit.
    store.refs["Imported"]["hr_with_tail"] = 2
    assert progress.anticrease_tail_evidence(store, "washing_machine", "Cotton")[1] is True
