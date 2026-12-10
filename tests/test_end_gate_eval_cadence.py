"""``end_gate_eval.py --cadence`` (item 607, PR #558 review round 9).

The generated trace is every report the plug sends, so it says so
(``synthetic_offsets = []``: a repeat is a report, not silence), and it stays
ordered when a rounded report time lands past the last reading."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "devtools"))

import end_gate_eval  # noqa: E402

end_gate_eval._integration()  # noqa: SLF001


def _cycle(end: float) -> dict:
    return {"id": "c", "power_data": [[0.0, 300.0], [end / 2, 300.0], [end, 0.0]],
            "synthetic_offsets": [end / 2]}


def test_the_polled_trace_marks_every_row_a_report() -> None:
    polled = end_gate_eval._with_cadence(_cycle(300.0), 30.0, 0.0, "c")  # noqa: SLF001
    assert polled["synthetic_offsets"] == []


def test_the_polled_trace_stays_ordered_at_the_last_reading() -> None:
    polled = end_gate_eval._with_cadence(_cycle(30.27), 30.26, 0.0, "c")  # noqa: SLF001
    times = [t for t, _p in polled["power_data"]]
    assert times == sorted(times) and len(set(times)) == len(times)
    assert times[-1] == 30.27
