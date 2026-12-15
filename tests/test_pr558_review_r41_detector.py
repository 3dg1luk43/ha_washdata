"""PR #558 review round 41: detector findings.

Each test reproduces the finding it names; see the docstrings.
"""
from __future__ import annotations

from datetime import timedelta

import pytest

from custom_components.ha_washdata.const import EndGate, TerminationReason
from tests.test_item_753_finish import T0 as T753, run  # noqa: F401 - fixture


def test_cancel_files_the_end_at_a_throttled_active_report(run) -> None:  # noqa: F811
    """r41 cycle_detector: an unmatched washer runs 500 s, then reports 200 W at
    655 s, a report the sampling throttle dropped. Cancel stored the end at the
    last processed activity (490 s), before that activity; Finish already used it."""
    r = run("washing_machine", matched=False)
    r.feed(500.0, 500.0)
    r.feed(0.0, 640.0)
    r.det.note_dropped_report(200.0, T753 + timedelta(seconds=655.0))
    r.feed(0.0, 700.0)
    r.t = 700.0
    assert r.det.user_cancel() is True
    assert len(r.ends) == 1
    end = r.ends[0]
    assert end["status"] == "interrupted"
    assert end["termination_reason"] == TerminationReason.USER_CANCEL
    assert end["end_gate"] == EndGate.USER_CANCEL
    assert end["duration"] == pytest.approx(655.0)
    last_t, last_p = end["power_data"][-1]
    assert last_t == pytest.approx(655.0)
    assert last_p == pytest.approx(200.0)


def _dishwasher_with_a_drying_cap(run, dropped_at: float):  # noqa: ANN001, ANN202
    """A matched dishwasher, no pump-out seen, whose measured drying allowance
    (600 s) caps the kept tail at 1090 s, after a dropped 200 W report."""
    r = run("dishwasher")
    r.feed(500.0, 500.0)
    r.feed(0.0, 640.0)
    r.det.note_dropped_report(200.0, T753 + timedelta(seconds=dropped_at))
    r.feed(0.0, 1200.0)
    assert not r.ends
    r.det._matched_terminal_quiet_s = 600.0  # noqa: SLF001
    return r


def test_a_dishwasher_finish_keeps_a_throttled_report_inside_its_kept_tail(
    run,  # noqa: F811
) -> None:
    """r41 cycle_detector: the matched dishwasher's tail cap (1090 s) falls after a
    200 W report at 655 s the throttle dropped. Finish kept the cap but left the
    report out: it was inserted only when it sat exactly at the stored end."""
    r = _dishwasher_with_a_drying_cap(run, 655.0)
    end = r.press(1200.0)
    assert end["duration"] == pytest.approx(1090.0)  # the later cap is not moved
    pts = end["power_data"]
    assert [655.0, 200.0] in pts
    assert [t for t, _p in pts] == sorted(t for t, _p in pts)
    assert pts[-1][0] == pytest.approx(1090.0)


def test_a_report_with_no_kept_reading_after_it_does_not_draw_the_tail(
    run,  # noqa: F811
) -> None:
    """r41 cycle_detector, guard: with no kept reading after the dropped report,
    the stored end at the cap would be invented at its 200 W, banking the whole
    drying allowance as full draw; the trace stays as before."""
    r = run("dishwasher")
    r.feed(500.0, 500.0)
    r.feed(0.0, 650.0)
    r.det.note_dropped_report(200.0, T753 + timedelta(seconds=655.0))
    r.det._matched_terminal_quiet_s = 600.0  # noqa: SLF001
    end = r.press(1200.0)
    assert end["duration"] == pytest.approx(1090.0)
    assert [655.0, 200.0] not in end["power_data"]
    assert end["power_data"][-1] == [1090.0, 0.0]


def test_a_dishwasher_finish_does_not_duplicate_a_sample_at_the_report(
    run,  # noqa: F811
) -> None:
    """r41 cycle_detector: a processed reading already sits at the dropped report's
    instant (650 s): the trace keeps one sample there."""
    r = _dishwasher_with_a_drying_cap(run, 650.0)
    end = r.press(1200.0)
    times = [t for t, _p in end["power_data"]]
    assert times.count(650.0) == 1
    assert end["duration"] == pytest.approx(1090.0)
