# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Register item 720: the correction check and the capped #458 pause bar.

The joint end-gate check went with the end-setting optimisers. A correction (#458 /
#527) now passes its own pass's guard and then ``SuggestionEngine.check_correction``:
the split model must find no cycle the settings in force keep whole and the
corrected values split. The #458 pause bar is capped at 0.5 x min(Off Delay, 180 s):
0.5 x Off Delay let a tuned 1800 s Off Delay admit 900 s pauses under the floor.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

from custom_components.ha_washdata.const import (
    CONF_OFF_DELAY,
    CONF_START_THRESHOLD_W,
    CONF_STOP_THRESHOLD_W,
)
from custom_components.ha_washdata.suggestion_engine import (
    SuggestionEngine,
    standby_stop_floor,
)

IDLE = 2.2
OPTIONS = {CONF_STOP_THRESHOLD_W: 1.76, CONF_START_THRESHOLD_W: 2.31, CONF_OFF_DELAY: 180}


def _cycle(cid: str, *, pause_w: float = 2.5, pause_s: int = 600, status: str = "completed",
           reason: str = "timeout", tail_w: float | None = None) -> dict[str, Any]:
    """Standby pre-roll, wash, a low phase at ``pause_w``, spin, then off (or a
    standby tail at ``tail_w``)."""
    pts: list[list[float]] = [[0.0, IDLE]]
    t = 30.0
    for _ in range(60):
        pts.append([t, 1900.0]); t += 30.0
    for _ in range(pause_s // 30):
        pts.append([t, pause_w]); t += 30.0
    for _ in range(40):
        pts.append([t, 400.0]); t += 30.0
    if tail_w is None:
        pts.append([t, 0.0])
    else:
        for _ in range(60):
            pts.append([t, tail_w]); t += 300.0
    return {
        "id": cid, "profile_name": "Cotton", "status": status, "termination_reason": reason,
        "duration": t, "start_time": "2026-09-01T10:00:00+00:00", "power_data": pts,
    }


def _engine(cycles: list[dict[str, Any]], options: dict[str, Any] | None = None) -> SuggestionEngine:
    store = MagicMock()
    store.get_past_cycles.return_value = cycles
    store.get_profiles.return_value = {}
    store.get_suggestions.return_value = {}
    store.has_real_profiles = True
    return SuggestionEngine(None, "entry1", store, device_type="washing_machine").for_job(
        options=dict(options or OPTIONS)
    )


def _history(pause_s: int) -> list[dict[str, Any]]:
    clean = [_cycle(f"c{i}", pause_s=pause_s) for i in range(5)]
    stuck = [
        _cycle(f"fs{i}", pause_s=60, status="force_stopped", reason="force_stopped", tail_w=IDLE)
        for i in range(8)
    ]
    return clean + stuck


def test_a_tuned_off_delay_no_longer_widens_the_pause_bar() -> None:
    """A 600 s resumed pause under the floor: today's 0.5 x 1800 s bar passed it,
    the capped one (0.5 x 180 s) does not."""
    floor = standby_stop_floor(_history(600), 1.76, 1800)
    assert floor is not None
    assert floor["longest_pause_s"] >= 600
    assert floor["safe"] is False


def test_short_pauses_still_pass_the_capped_bar() -> None:
    floor = standby_stop_floor(_history(60), 1.76, 1800)
    assert floor is not None and floor["safe"] is True


# A pause between the Stop in force and the raised one, too low for the End Energy
# gate to hold it (0.25 W x 180 s = 0.0125 Wh < 0.05 Wh).
LOW = {CONF_STOP_THRESHOLD_W: 0.1, CONF_START_THRESHOLD_W: 0.5, CONF_OFF_DELAY: 180}


def test_a_raise_that_splits_an_own_ended_cycle_fails() -> None:
    eng = _engine([_cycle(f"c{i}", pause_w=0.25, pause_s=600) for i in range(3)], LOW)
    verdict = eng.check_correction({CONF_STOP_THRESHOLD_W: 0.5})
    assert verdict.ok is False and verdict.reason == "splits" and verdict.splits >= 1


def test_a_raise_over_short_pauses_passes() -> None:
    eng = _engine([_cycle(f"c{i}", pause_w=0.25, pause_s=60) for i in range(3)], LOW)
    assert eng.check_correction({CONF_STOP_THRESHOLD_W: 0.5}).ok is True


def test_hand_and_force_stops_count_as_evidence() -> None:
    """No cycle ended on its own: the stuck cycles, cut at their last working
    reading, still show the pause the raised Stop would end inside."""
    stuck = [
        _cycle(f"fs{i}", pause_w=0.25, pause_s=600, status="force_stopped",
               reason="force_stopped", tail_w=0.3)
        for i in range(3)
    ]
    verdict = _engine(stuck, LOW).check_correction({CONF_STOP_THRESHOLD_W: 0.5})
    assert verdict.ok is False and verdict.reason == "splits"


def test_a_start_only_change_passes() -> None:
    eng = _engine([_cycle(f"c{i}", pause_s=600) for i in range(3)])
    verdict = eng.check_correction({CONF_START_THRESHOLD_W: 2.0})
    assert verdict.ok is True and verdict.reason == "no_end_gate_change"


def test_an_error_fails_closed() -> None:
    eng = _engine([])
    eng.profile_store.get_past_cycles.side_effect = RuntimeError("boom")
    verdict = eng.check_correction({CONF_STOP_THRESHOLD_W: 2.75})
    assert verdict.ok is False and verdict.reason == "error"


def test_one_check_reads_matchability_once() -> None:
    """PR #558 review: both scans read it, so a profile turning matchable between
    them judged the proposal and the settings in force on different modes."""
    from unittest.mock import patch

    eng = _engine([_cycle(f"c{i}", pause_w=0.25, pause_s=60) for i in range(3)], LOW)
    with patch.object(SuggestionEngine, "_can_match", return_value=True) as can:
        eng.check_correction({CONF_STOP_THRESHOLD_W: 0.5})
    assert can.call_count == 1


def test_the_evidence_token_follows_matchability() -> None:
    """PR #558 review: a label that makes the first profile matchable changes no
    trace, so Apply kept a verdict judged on unmatched runs only."""
    from custom_components.ha_washdata.learning import end_gate_evidence_token

    store = MagicMock()
    store.get_past_cycles.return_value = []
    store._data_generation = 0
    store.has_real_profiles = False
    before = end_gate_evidence_token(store)
    store.has_real_profiles = True
    assert end_gate_evidence_token(store) != before


def test_the_evidence_token_follows_a_status_change() -> None:
    """PR #558 review: a review that promotes an interrupted run to completed
    (item 725) changes no trace, so Apply kept a verdict that never saw that run
    (the check reads only completed and user-ended runs)."""
    from custom_components.ha_washdata.learning import end_gate_evidence_token

    store = MagicMock()
    store.get_past_cycles.return_value = []
    store._data_generation = 0
    store.has_real_profiles = True
    store.status_generation = 3
    before = end_gate_evidence_token(store)
    store.status_generation = 4
    assert end_gate_evidence_token(store) != before


def test_a_scan_that_raises_fails_closed() -> None:
    """PR #558 review: the check called the scan non-strict, so a raising scan
    read as "no split" on both sides and passed the correction ("Any error fails
    closed" in its docstring; the write-time check on 0.6.2 was strict)."""
    from unittest.mock import patch

    from custom_components.ha_washdata import suggestion_engine as se

    engine = _engine([_cycle(f"c{i}") for i in range(3)])
    with patch.object(se, "_segment_gate_need", side_effect=RuntimeError("boom")):
        verdict = engine.check_correction({CONF_STOP_THRESHOLD_W: 2.75})
    assert not verdict.ok and verdict.reason == "error"


def test_stopped_traces_are_cut_in_time_order() -> None:
    """PR #558 review: an imported hand stop whose pause rows are listed after its
    last working row (out of time order) lost the pause to the cut, which takes
    everything after the last working row by list position."""
    from custom_components.ha_washdata.suggestion_engine import _cut_stopped_traces

    cyc = _cycle("h", status="force_stopped", reason="user")
    pts = cyc["power_data"]
    pause = [p for p in pts if p[1] == 2.5]
    cyc["power_data"] = [p for p in pts if p[1] != 2.5] + pause
    cut = _cut_stopped_traces([cyc], 4.0)[0]
    assert sum(1 for _, w in cut if w == 2.5) == len(pause)
    assert [o for o, _ in cut] == sorted(o for o, _ in cut)
