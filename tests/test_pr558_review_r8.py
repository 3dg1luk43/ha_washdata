"""PR #558 review round 8: the Playground switch event carries what a harness needs
to call a switch spent (the length adopted, the programme time at the switch)."""
from __future__ import annotations

import types
from datetime import datetime, timezone

from custom_components.ha_washdata import playground
from custom_components.ha_washdata.match_rules import SwitchState

T0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)


def _sim(stalled_s: float) -> playground._DetailSim:  # noqa: SLF001
    sim = object.__new__(playground._DetailSim)  # noqa: SLF001
    sim.switch = SwitchState(current_program="B", matched_duration=600.0, last_confidence=0.8)
    sim.events = []
    sim.cursor = {"t": 700.0}
    sim.base = T0
    sim.last_logged = {"kind": "matched", "name": "A"}
    sim.last_match = {"name": "A", "conf": 0.8, "expected": 900.0, "ambiguous": False}
    sim.detector = types.SimpleNamespace(
        progress_elapsed_s=lambda elapsed, _ts: max(0.0, elapsed - stalled_s),
        user_paused_s=lambda _ts: 0.0,  # no user pause (round 25 reads it)
    )
    return sim


def test_a_switch_event_carries_the_adopted_length_and_programme_time() -> None:
    sim = _sim(stalled_s=300.0)
    result = types.SimpleNamespace(
        is_confident_mismatch=False, is_ambiguous=False, best_profile="B", candidates=[]
    )
    sim._report_tick("A", False, False, result)  # noqa: SLF001
    (event,) = [e for e in sim.events if e["type"] == "match_changed"]
    assert event["expected_s"] == 600.0
    # 700 s into the trace, 300 s of it a banked stall: 400 s of programme.
    assert event["programme_s"] == 400.0


def test_programme_time_runs_from_the_cycle_start_not_the_trace_start() -> None:
    """PR #558 review round 10: a 300 s quiet prelude before the cycle started; at
    trace offset 700 the cycle is 400 s old, and that is its programme time."""
    from datetime import timedelta

    sim = _sim(stalled_s=0.0)
    sim.detector.current_cycle_start = T0 + timedelta(seconds=300)
    result = types.SimpleNamespace(
        is_confident_mismatch=False, is_ambiguous=False, best_profile="B", candidates=[]
    )
    sim._report_tick("A", False, False, result)  # noqa: SLF001
    (event,) = [e for e in sim.events if e["type"] == "match_changed"]
    assert event["programme_s"] == 400.0
    assert event["t"] == 700.0  # the event itself stays on the trace clock


def test_a_switch_event_names_its_target_whatever_the_source_is_called() -> None:
    """PR #558 review round 12: "Wash -> Dry" switching to "Spin" read the target
    as "Dry -> Spin" from the event's text."""
    sim = _sim(stalled_s=0.0)
    sim.switch = SwitchState(current_program="Spin", matched_duration=600.0, last_confidence=0.8)
    result = types.SimpleNamespace(
        is_confident_mismatch=False, is_ambiguous=False, best_profile="Spin", candidates=[]
    )
    sim._report_tick("Wash -> Dry", False, False, result)  # noqa: SLF001
    (event,) = [e for e in sim.events if e["type"] == "match_changed"]
    assert event["target"] == "Spin"
