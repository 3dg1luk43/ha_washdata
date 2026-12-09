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
        progress_elapsed_s=lambda elapsed, _ts: max(0.0, elapsed - stalled_s)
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
