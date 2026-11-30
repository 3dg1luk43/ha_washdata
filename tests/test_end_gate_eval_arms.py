"""``end_gate_eval.py`` replay arms (0.6.3, the #549/#550 assessment).

``--new-entry`` / ``--no-programs`` / ``--as-type`` replay the corpus as a new
entry, a new install or another device type. Every arm must be scored on the same
truth as the shipped replay (the export's own Stop Threshold sets the active span
and the programme end), the arms are refused with ``--check`` / ``--write-baseline``,
and ``--per-appliance`` / ``--compare`` report early ends (a false "done") apart from
cuts, duplicates dropped, with an exact sign test. A synthetic corpus in tmp_path.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "devtools"))

import end_gate_eval  # noqa: E402
from tests.test_end_gate_eval_jobs import _export, _run  # noqa: E402


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _export(tmp_path / "cycle_data" / "a" / "washer.json", "washing_machine", 6, 0)
    _export(tmp_path / "cycle_data" / "b" / "dishwasher.json", "dishwasher", 5, 1)
    monkeypatch.setattr(end_gate_eval, "REPO", tmp_path)
    return tmp_path


def _doc() -> dict:
    return {
        "device_fingerprint": {"device_type": "washing_machine"},
        "entry_data": {"name": "W", "power_sensor": "sensor.p", "min_power": 4.0},
        "entry_options": {"device_type": "washing_machine", "off_delay": 2001},
        "data": {"profiles": {"Cotton": {}}, "envelopes": {"Cotton": {}},
                 "profile_groups": {"g": {}}, "past_cycles": [{"id": "c"}]},
    }


def test_no_flags_leave_the_export_alone():
    doc = _doc()
    assert end_gate_eval._arm_doc(doc, "washing_machine") is doc  # noqa: SLF001


def test_no_programs_drops_profiles_envelopes_and_groups_only():
    out = end_gate_eval._arm_doc(_doc(), "washing_machine", no_programs=True)  # noqa: SLF001
    assert out["data"]["profiles"] == {} and out["data"]["envelopes"] == {}
    assert out["data"]["profile_groups"] == {}
    assert out["data"]["past_cycles"] == [{"id": "c"}]
    assert out["entry_options"]["off_delay"] == 2001


def test_new_entry_keeps_only_the_device_type_and_identity():
    out = end_gate_eval._arm_doc(_doc(), "washing_machine", new_entry=True)  # noqa: SLF001
    assert out["entry_options"] == {"device_type": "washing_machine"}
    assert out["entry_data"] == {"name": "W", "power_sensor": "sensor.p"}
    assert out["data"]["profiles"] == {"Cotton": {}}


def test_as_type_is_a_new_entry_of_that_type():
    out = end_gate_eval._arm_doc(_doc(), "washing_machine", as_type="other")  # noqa: SLF001
    assert out["entry_options"] == {"device_type": "other"}
    assert out["entry_data"]["device_type"] == "other"


@pytest.mark.parametrize("flag", ["--new-entry", "--no-programs", "--as-type=other"])
def test_the_arms_are_refused_with_check(corpus, flag):
    baseline = Path(end_gate_eval.__file__).resolve().parent / "end_gate_baseline.json"
    with pytest.raises(SystemExit):
        end_gate_eval.main(["--check", str(baseline), flag])


def test_the_sign_test_is_exact():
    assert end_gate_eval._sign_test_p(0, 0) == 1.0  # noqa: SLF001
    assert end_gate_eval._sign_test_p(0, 3) == pytest.approx(0.25)  # noqa: SLF001
    assert end_gate_eval._sign_test_p(8, 0) == pytest.approx(2 / 256)  # noqa: SLF001
    assert end_gate_eval._sign_test_p(6, 1) == pytest.approx(16 / 128)  # noqa: SLF001


def test_an_early_end_is_a_first_finish_before_the_programme_end_or_no_close():
    early = end_gate_eval._prog_early  # noqa: SLF001
    assert early({"detected": False})
    assert early({"detected": True, "end_offset_s": 5000.0, "first_end_s": 3000.0,
                  "prog_end_s": 3100.0})
    assert not early({"detected": True, "end_offset_s": 5000.0, "first_end_s": 3050.0,
                      "prog_end_s": 3100.0})
    # A start caught late (a short kept piece) closing after the programme end is
    # a cut for `_summarise`, not a false "done".
    assert not early({"detected": True, "end_offset_s": 3500.0, "prog_end_s": 3100.0})


def test_per_appliance_drops_the_known_duplicates(capsys):
    dup = end_gate_eval.DUPLICATE_EXPORT_KEYS[0]
    row = {"device_type": "dishwasher", "detected": True, "detected_count": 1,
           "end_offset_s": 4000.0, "first_end_s": 4000.0, "prog_end_s": 3700.0,
           "active_end_s": 3700.0, "active_span_s": 3600.0, "prog_span_s": 3600.0,
           "final_duration_s": 3600.0, "matched_profile": None, "confidence": None}
    rows = [{**row, "export": "cycle_data/x.json", "id": "a"},
            {**row, "export": f"cycle_data/{dup}.json", "id": "b"}]
    end_gate_eval._print_per_appliance(rows)  # noqa: SLF001
    out = capsys.readouterr().out
    assert "1 rows of duplicate exports dropped" in out
    line = next(ln for ln in out.splitlines() if ln.startswith("dishwasher"))
    assert line.split()[1:3] == ["1", "1"]  # one appliance, one cycle


@pytest.mark.slow  # two serial replays of the synthetic corpus
def test_every_arm_is_scored_on_the_exports_own_truth(corpus, capsys):
    """The yardstick (active span, programme end) is the export's own Stop
    Threshold: a new entry's default Stop must not move what it is measured on."""
    rc1, shipped, _t1 = _run(corpus, capsys, "--jobs", "1")
    rc2, arm, _t2 = _run(corpus, capsys, "--jobs", "1", "--new-entry", "--no-programs")
    assert rc1 == rc2 == 0
    by_id = {(r["export"], r["id"]): r for r in shipped}
    assert len(arm) == len(shipped) == 11
    for r in arm:
        s = by_id[(r["export"], r["id"])]
        assert (r["active_span_s"], r["prog_end_s"]) == (s["active_span_s"], s["prog_end_s"])
    assert all(r["matched_profile"] is None for r in arm)


@pytest.mark.slow  # a spawned pool; each worker imports Home Assistant
def test_the_arms_reach_jobs_workers(corpus, capsys):
    rc1, serial, _t1 = _run(corpus, capsys, "--jobs", "1", "--new-entry", "--no-programs")
    rc2, pooled, _t2 = _run(corpus, capsys, "--jobs", "2", "--new-entry", "--no-programs")
    assert rc1 == rc2 == 0
    assert pooled == serial
