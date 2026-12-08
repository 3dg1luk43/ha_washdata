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
