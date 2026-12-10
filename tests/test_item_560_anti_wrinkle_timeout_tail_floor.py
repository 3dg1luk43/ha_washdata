# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Register item 560: anti-wrinkle entered from an ordinary end opened a cycle on the tail.

Item 393a gave STATE_ANTI_WRINKLE a tail floor and a burst length of at least
``ANTI_CREASE_CONFIRM_WINDOW_S`` only when the #296 anti-crease finalise entered it.
After a timeout end (or Smart Termination) the anti-crease tail is still ahead, and
two readings over the exit level more than ``anti_wrinkle_max_duration`` apart read
as one long pulse: TRON4R's Miele ``2314861e5794`` came back from a 487 s plug
dropout at 9.6 W, reported 16.7 W 75 s later, and the tail became a second cycle
(``end_gate_eval --no-programs``; the #486 live-member replay ended it the same way).

Fix: every entry into anti-wrinkle gets the item-393a floor. The power test is
unchanged, so a next wash's heating still leaves at once.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from custom_components.ha_washdata.const import ANTI_CREASE_CONFIRM_WINDOW_S
from custom_components.ha_washdata.cycle_detector import (
    STATE_ANTI_WRINKLE,
    STATE_STARTING,
    CycleDetector,
    CycleDetectorConfig,
)

BASE = datetime(2026, 7, 16, 11, 0, 0, tzinfo=timezone.utc)


def _config(**over) -> CycleDetectorConfig:
    cfg = dict(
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
    cfg.update(over)
    return CycleDetectorConfig(**cfg)


def _to_anti_wrinkle(**over):
    """An unmatched wash ended by the ordinary quiet wait (a timeout)."""
    states: list[tuple[float, str]] = []
    ended: list[dict] = []
    cur = [0.0]
    det = CycleDetector(
        config=_config(**over),
        on_state_change=lambda _o, n: states.append((cur[0], n)),
        on_cycle_end=ended.append,
    )
    t = 0.0
    while t < 3600.0:
        cur[0] = t
        det.process_reading(2200.0 if t < 900.0 else 100.0, BASE + timedelta(seconds=t))
        t += 10.0
    while det.state != STATE_ANTI_WRINKLE and t < 3600.0 + 1200.0:
        cur[0] = t
        det.process_reading(0.0, BASE + timedelta(seconds=t))
        t += 10.0
    assert det.state == STATE_ANTI_WRINKLE, states[-3:]
    assert ended and ended[0]["termination_reason"] == "timeout"

    def feed(readings):
        for dt_s, p in readings:
            cur[0] = t + dt_s
            det.process_reading(p, BASE + timedelta(seconds=t + dt_s))

    return det, states, feed, t


def test_a_tail_burst_after_a_long_gap_stays_in_anti_wrinkle() -> None:
    """The reporter's readings after the dropout: 9.6 W, then 16.7 W 75 s later."""
    det, states, feed, t = _to_anti_wrinkle()
    assert det._anticrease_tail_floor_w is not None  # noqa: SLF001
    feed([(60.0, 9.6), (135.0, 16.7), (137.0, 41.3), (139.0, 41.3), (159.0, 3.2)])
    assert det.state == STATE_ANTI_WRINKLE
    assert not [s for at, s in states if at >= t and s == STATE_STARTING]


def test_a_next_wash_still_leaves_on_its_heating() -> None:
    det, _states, feed, _t = _to_anti_wrinkle()
    feed([(60.0, 9.6), (62.0, 2200.0)])
    assert det.state != STATE_ANTI_WRINKLE


def test_a_sustained_low_power_start_leaves_after_the_window() -> None:
    det, states, feed, t = _to_anti_wrinkle()
    feed([(60.0 + 10.0 * i, 80.0) for i in range(30)])
    starts = [at for at, s in states if at >= t and s == STATE_STARTING]
    assert starts
    assert 60.0 + ANTI_CREASE_CONFIRM_WINDOW_S - 10.0 <= starts[0] - t
    assert starts[0] - t <= 60.0 + ANTI_CREASE_CONFIRM_WINDOW_S + 15.0


def test_a_dryer_finished_by_the_end_gates_gets_the_floor_too() -> None:
    det, _states, feed, _t = _to_anti_wrinkle(device_type="dryer")
    assert det._anticrease_tail_floor_w is not None  # noqa: SLF001
    feed([(60.0 + 10.0 * i, 80.0) for i in range(10)])  # a 90 s tumble
    assert det.state == STATE_ANTI_WRINKLE


_REPO = Path(__file__).resolve().parent.parent
_MIELE = (
    _REPO / "cycle_data" / "tron4r" / "washing_machine"
    / "miele_washer_export_2026-10-30_v0.5.9_486.json"
)


@pytest.mark.slow
@pytest.mark.skipif(not _MIELE.exists(), reason="reporter export not in cycle_data/")
def test_the_reporters_jeans_wash_stays_one_cycle_unmatched() -> None:
    """``2314861e5794`` replayed with no programmes: the end is a timeout."""
    sys.path.insert(0, str(_REPO / "devtools"))
    import end_gate_eval  # noqa: E402  # pylint: disable=import-outside-toplevel

    end_gate_eval._setup_replay(False, False)  # noqa: SLF001
    rows = end_gate_eval._replay_export(  # noqa: SLF001
        _MIELE, False, False, all_formats=True, no_programs=True,
        only=frozenset(
            i for i, c in enumerate(
                end_gate_eval._load_doc(_MIELE, True)["data"]["past_cycles"]  # noqa: SLF001
            ) if str(c.get("id")).startswith("2314861e5794")
        ),
    )
    assert len(rows) == 1
    row = rows[0][1]
    assert row["aw_entry"] == "timeout"
    assert row["aw_restarts"] == 0
    assert row["detected_count"] == 1


def test_a_lowered_ceiling_caps_a_floor_taken_before_it() -> None:
    """PR #558 review round 9: an options reload lowers anti_wrinkle_max_power in
    place; the floor stored at entry still absorbed a reading above the new
    ceiling, so a next load under the old floor never left anti-wrinkle."""
    det, _states, feed, _t = _to_anti_wrinkle()
    det._anticrease_tail_floor_w = 300.0  # noqa: SLF001 - taken under the 400 W ceiling
    det._config.anti_wrinkle_max_power = 50.0  # noqa: SLF001 - the reload
    feed([(60.0, 200.0)])
    assert det.state != STATE_ANTI_WRINKLE
