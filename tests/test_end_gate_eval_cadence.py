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


def test_a_cadence_past_the_row_budget_is_refused(monkeypatch) -> None:
    """PR #558 review round 19: a sparse month-long trace at 0.1 s asked for ~26
    million rows before anything checked the size."""
    import pytest  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr(end_gate_eval, "_CADENCE_MAX_ROWS", 100)
    assert len(end_gate_eval._with_cadence(_cycle(90.0), 1.0, 0.0, "c")["power_data"]) <= 101  # noqa: SLF001
    with pytest.raises(ValueError, match="cadence"):
        end_gate_eval._with_cadence(_cycle(1000.0), 1.0, 0.0, "c")  # noqa: SLF001


def test_a_cadence_whose_clock_cannot_advance_is_refused() -> None:
    """PR #558 review round 20: at -1e16 s adding 0.1 s leaves the clock where it
    is, so the sampler appended forever within the row estimate."""
    import pytest  # pylint: disable=import-outside-toplevel

    cycle = {"power_data": [[-1e16 + i * 2.0, 100.0] for i in range(16)]}
    with pytest.raises(ValueError, match="cadence"):
        end_gate_eval._with_cadence(cycle, 0.1, 0.0, "c")  # noqa: SLF001


def test_check_refuses_rows_replayed_at_another_cadence(tmp_path) -> None:
    """PR #558 review round 20: `--check BASE --rows rows.json` compared rows a
    `--cadence` run wrote, which a direct `--check` refuses."""
    import json  # pylint: disable=import-outside-toplevel

    import pytest  # pylint: disable=import-outside-toplevel

    base = tmp_path / "base.json"
    base.write_text(json.dumps({"summary": {}, "flags": {}}))
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps([{"id": "c1", "cadence_s": [30.0, 0.0]}]))
    with pytest.raises(SystemExit):
        end_gate_eval.main(["--check", str(base), "--rows", str(rows)])


def test_check_refuses_rows_replayed_on_another_arm(tmp_path) -> None:
    """PR #558 review round 21: rows a `--no-programs --json` run wrote passed
    `--check BASE --rows`, which a direct `--check --no-programs` refuses. Every
    option a check refuses is stamped on the rows it writes, and refused there."""
    import argparse  # pylint: disable=import-outside-toplevel
    import json  # pylint: disable=import-outside-toplevel

    import pytest  # pylint: disable=import-outside-toplevel

    ns = argparse.Namespace(new_entry=False, no_programs=True, as_type=None,
                            export=[], cadence=None)
    assert end_gate_eval._arm_stamp(ns, {}) == {"no_programs": True}  # noqa: SLF001
    ns.no_programs = False
    assert end_gate_eval._arm_stamp(ns, {}) == {}  # noqa: SLF001
    assert end_gate_eval._arm_stamp(ns, {"off_delay": 60}) == {"set": {"off_delay": 60}}  # noqa: SLF001
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"summary": {}, "flags": {}}))
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps([{"id": "c1", "arm": {"no_programs": True}}]))
    with pytest.raises(SystemExit):
        end_gate_eval.main(["--check", str(base), "--rows", str(rows)])


def test_the_documented_minimum_cadence_parses() -> None:
    """PR #558 review round 21: 0.3 - 0.2 is 0.0999... in floats, so `0.3:0.2` was
    refused though its gap is exactly the documented 0.1 s."""
    import pytest  # pylint: disable=import-outside-toplevel

    assert end_gate_eval._parse_cadence("0.3:0.2") == (0.3, 0.2)  # noqa: SLF001
    with pytest.raises(ValueError):
        end_gate_eval._parse_cadence("0.3:0.21")  # noqa: SLF001


def test_cadence_reports_keep_distinct_times() -> None:
    """PR #558 review round 21: a trace starting at 4.45 s polled every 0.1 s gave
    its first two reports the same rounded time, 4.5 s."""
    cyc = {"id": "c", "power_data": [[4.45, 100.0], [6.0, 100.0], [9.0, 0.0]]}
    times = [r[0] for r in end_gate_eval._with_cadence(cyc, 0.1, 0.0, "c")["power_data"]]  # noqa: SLF001
    assert all(b > a for a, b in zip(times, times[1:]))


def test_a_report_carries_the_power_at_its_own_rounded_time() -> None:
    """PR #558 review round 30: at 0.16 s the sampler read the source at 0.96 s and
    wrote it as 1.0 s, the 100 W of before the drop at 1.0 s."""
    cycle = {"id": "c", "power_data": [[0.0, 100.0], [1.0, 0.0], [2.0, 0.0]]}
    polled = end_gate_eval._with_cadence(cycle, 0.16, 0.0, "c")  # noqa: SLF001
    by_t = {t: p for t, p in polled["power_data"]}
    assert by_t[1.0] == 0.0
