"""PR #558 review round 8: the row-trace fire probe copied the whole growing trace
on every finalise call (quadratic on a dense cycle). It reads only the window and
the reading before it, with the same median."""
from __future__ import annotations

import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "devtools"))

import end_gate_row_trace as rt  # noqa: E402

from custom_components.ha_washdata import cycle_detector as cd  # noqa: E402
from custom_components.ha_washdata import spin_rhythm  # noqa: E402
from custom_components.ha_washdata.const import ANTI_CREASE_CONFIRM_WINDOW_S  # noqa: E402

T0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)


class _NoFullScan(list):
    """A trace that refuses a walk from its start."""

    def __iter__(self):
        raise AssertionError("the whole trace was walked")


def test_the_probe_reads_only_the_window(monkeypatch) -> None:
    monkeypatch.setattr(cd.CycleDetector, "_maybe_finalize_anticrease_tail", lambda _s, _t: True)
    monkeypatch.setattr(rt, "_FIRES", [])
    rt._install_fire_probe()  # noqa: SLF001
    probe = cd.CycleDetector._maybe_finalize_anticrease_tail  # noqa: SLF001
    readings = [(T0 + timedelta(seconds=7 * i), float((i * 37) % 11)) for i in range(3000)]
    ts = readings[-1][0]
    det = types.SimpleNamespace(
        _power_readings=_NoFullScan(readings),
        _gate_elapsed_s=lambda _ts: 1000.0,
        _anticrease_programme_end_armed=lambda: False,
        _config=types.SimpleNamespace(stop_threshold_w=1.0),
        _matched_profile="P", _expected_duration=900.0, _last_match_confidence=0.9,
        _match_ambiguous=False, _matched_terminal_high=None, _cycle_max_power=10.0,
    )
    assert probe(det, ts) is True
    span = ANTI_CREASE_CONFIRM_WINDOW_S
    off = np.asarray([(t - ts).total_seconds() + span for t, _p in readings])
    pw = np.asarray([p for _t, p in readings])
    want = spin_rhythm.tw_median(off, pw, 0.0, span)
    assert rt._FIRES[-1]["window_median_w"] == round(float(want), 1)  # noqa: SLF001


def _stub_harness(devices: list, doc: object) -> object:
    return types.SimpleNamespace(
        REPO=Path("/nonexistent"),
        _setup_replay=lambda *_a: None,
        _parse_cadence=lambda v: v,
        _corpus_module=lambda: types.SimpleNamespace(load_corpus=lambda _p: (devices, ())),
        _export_key=lambda p: str(p),
        _export_doc=lambda *_a: doc,
    )


def test_an_export_that_cannot_be_selected_is_reported(monkeypatch, capsys) -> None:
    """PR #558 review round 17: a mistyped export raised StopIteration, an export
    too small to replay a TypeError; both say why and exit 2."""
    monkeypatch.setattr(rt, "_install_fire_probe", lambda: None)
    monkeypatch.setattr(rt, "_harness", lambda: _stub_harness([], None))
    assert rt.main(["nope", "abc"]) == 2
    assert "no export matches" in capsys.readouterr().err
    dev = types.SimpleNamespace(path="small/export.json")
    monkeypatch.setattr(rt, "_harness", lambda: _stub_harness([dev], None))
    assert rt.main(["small", "abc"]) == 2
    assert "not replayed" in capsys.readouterr().err


def test_an_aborted_cycles_probe_is_not_printed_with_the_next(monkeypatch) -> None:
    """PR #558 review round 19: a cycle that fired the probe and then returned no
    row left its fire for the next cycle's printout."""
    monkeypatch.setattr(rt, "_install_fire_probe", lambda: None)
    monkeypatch.setattr(rt, "_FIRES", [])
    dev = types.SimpleNamespace(path="w/export.json")
    cycles = [{"id": "a1"}, {"id": "a2"}]
    harness = _stub_harness([dev], ({}, "washing_machine", cycles))

    def _replay(_path, *_a, only, **_k):
        (ci,) = only
        harness._simulate(None, None, None, None, None)
        rt._FIRES.append({"ts": ci})
        return [] if ci == 0 else [(None, {"row": ci})]

    printed: list = []
    harness._replay_export = _replay
    harness._simulate = lambda *a: None
    monkeypatch.setattr(rt, "_harness", lambda: harness)
    monkeypatch.setattr(rt, "_print_row", lambda *_a: printed.append(list(rt._FIRES)))
    # The cycle with no row fails the run (PR #558 review round 28).
    assert rt.main(["w/export", "a1,a2"]) == 1
    assert printed == [[{"ts": 1}]]


def test_an_ambiguous_export_is_reported_not_guessed(monkeypatch, capsys) -> None:
    """PR #558 review round 20: two exports matched the fragment and the first was
    taken, so a cycle in the second was never found."""
    monkeypatch.setattr(rt, "_install_fire_probe", lambda: None)
    devs = [types.SimpleNamespace(path="a/washer.json"), types.SimpleNamespace(path="b/washer.json")]
    monkeypatch.setattr(rt, "_harness", lambda: _stub_harness(devs, None))
    assert rt.main(["washer", "abc"]) == 2
    assert "ambiguous" in capsys.readouterr().err
