"""PR #558 review: end_gate_eval and end_gate_rowdiff argument and change checks."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))

import end_gate_eval  # noqa: E402
import end_gate_rowdiff  # noqa: E402


@pytest.mark.parametrize("spec", ["nan", "inf", "30:nan", "nan:5", "30:inf", "1e-20", "0.05", "1:0.95"])
def test_a_non_finite_cadence_is_refused(spec: str) -> None:
    with pytest.raises(ValueError):
        end_gate_eval._parse_cadence(spec)  # noqa: SLF001


def test_a_finite_cadence_still_parses() -> None:
    assert end_gate_eval._parse_cadence("30:5") == (30.0, 5.0)  # noqa: SLF001


def test_a_change_of_closer_alone_is_a_changed_row() -> None:
    """Only the standby finalise's closer moved (tick -> reading): the row changed."""
    row = {"first_end_s": 100.0, "termination_reason": "timeout", "sb_final_s": 100.0}
    b, a = {**row, "sb_via": "tick"}, {**row, "sb_via": "reading"}
    assert end_gate_rowdiff._reasons(b) != end_gate_rowdiff._reasons(a)  # noqa: SLF001
    assert end_gate_rowdiff._changed(b, a)  # noqa: SLF001


@pytest.mark.parametrize(
    "extra", [["--no-shortening"], ["--as-type=dryer"], ["--halt-at", "600"], ["--set", "x=1"]]
)
def test_the_row_trace_refuses_a_flag_it_cannot_reproduce(extra: list[str]) -> None:
    """PR #558 review: the `=` forms and several replay flags were ignored, so the
    printed row differed from the run it was meant to show."""
    import end_gate_row_trace  # noqa: PLC0415

    with pytest.raises(SystemExit) as err:
        end_gate_row_trace.main(["x", "y", *extra])
    assert err.value.code == 2


def test_a_moved_middle_finish_is_a_changed_row() -> None:
    """PR #558 review: first, last, count and reasons equal, one piece moved."""
    base = {"first_end_s": 3600.0, "final_duration_s": 4800.0, "detected_count": 3,
            "finish_reasons": ["smart", "smart", "smart"], "finishes_s": [3600, 4200, 4800]}
    moved = {**base, "finishes_s": [3600, 4260, 4800]}
    assert end_gate_rowdiff._changed(base, moved)  # noqa: SLF001
    assert not end_gate_rowdiff._same(base, moved)  # noqa: SLF001


def test_a_replay_as_another_type_forces_anti_wrinkle_by_the_replay_type(monkeypatch) -> None:
    """PR #558 review: ``--as-type dryer --anti-wrinkle force`` on a dishwasher
    export replayed with anti-wrinkle off (eligibility read the export's type)."""
    doc = {"entry_data": {"device_type": "dishwasher"},
           "entry_options": {"device_type": "dishwasher"},
           "device_fingerprint": {"device_type": "dishwasher"},
           "data": {"past_cycles": [], "profiles": {}}}
    monkeypatch.setattr(end_gate_eval, "_export_doc", lambda *a: (doc, "dishwasher", []))
    ctx = end_gate_eval._export_setup(Path("dw.json"), anti_wrinkle="force",  # noqa: SLF001
                                      as_type="dryer")
    assert ctx is not None
    assert ctx["device_type"] == "dishwasher"   # rows stay scored as the export's type
    assert ctx["force_aw"] is True
