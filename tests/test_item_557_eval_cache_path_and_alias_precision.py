"""Register item 557: two ``devtools/eval.py`` faults found baselining #486.

(a) The row cache is keyed by a file's bytes, so the same file under another
corpus root was served with the ``path`` of the run that computed it, and
``compare`` could not pair two runs over the same file.

(b) The precision guards counted a label naming the cycle's alias twin (the same
trace stored under two programme names) as a wrong label: labelling more twin
folds failed ``learn_precision@1.0`` while the alias-corrected precision rose.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_PATH = Path(__file__).resolve().parents[1] / "devtools" / "eval.py"
_spec = importlib.util.spec_from_file_location("wd_eval_item_557", _PATH)
ev = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ev   # dataclasses resolve their module through sys.modules
_spec.loader.exec_module(ev)

# minutes, watts per phase: two programmes, short traces (the test runs three passes).
_SHAPES = {"Quick": [(3, 2000), (6, 150), (1, 500)], "Long": [(6, 2200), (14, 200), (3, 650)]}


def _export() -> dict:
    past, seed = [], 0
    for name, phases in _SHAPES.items():
        for j in range(3):
            seed += 1
            rng = np.random.default_rng(seed)
            pts, t = [], 0.0
            for minutes, watts in phases:
                for _ in range(int(minutes * 60 * (1.0 + 0.03 * j) / 30)):
                    pts.append([round(t, 1), round(max(0.0, watts * (1 + 0.05 * rng.standard_normal())), 1)])
                    t += 30.0
            pts.append([round(t, 1), 0.0])
            past.append({"id": f"{name}-{j}", "profile_name": name, "status": "completed",
                         "start_time": f"2026-01-{j + 1:02d}T08:00:00+00:00", "duration": t,
                         "power_data": pts})
    profiles = {n: {"avg_duration": next(c["duration"] for c in past if c["profile_name"] == n),
                    "sample_cycle_id": f"{n}-0"} for n in _SHAPES}
    return {"version": 14, "entry_data": {"device_type": "washing_machine", "name": "Synth"},
            "entry_options": {}, "data": {"profiles": profiles, "past_cycles": past,
                                          "reference_cycles": [], "envelopes": {}}}


def _quiet(*_a, **_k) -> None:
    return None


def test_a_cached_fold_takes_this_runs_path(tmp_path, monkeypatch):
    """The #486 shape: a fold computed under a scratch corpus root, then served from
    the shared cache to a run over the real root, kept the scratch path."""
    # Only a cache-key input; hashing the matcher sources costs ~3 s per run.
    monkeypatch.setattr(ev, "code_sha", lambda: "item557")
    text = json.dumps(_export())
    scratch = tmp_path / "scratch" / "corpus486"
    (scratch / "486").mkdir(parents=True)
    (scratch / "486" / "washer.json").write_text(text)
    real = tmp_path / "cycle_data"
    (real / "tron4r" / "washing_machine").mkdir(parents=True)
    (real / "tron4r" / "washing_machine" / "washer.json").write_text(text)
    cache = tmp_path / "cache"

    kw = {"mode": "full", "cuts": (1.0,), "jobs": 1, "cache_dir": cache, "log": _quiet}
    first = ev.run_eval(scratch, **kw)
    assert {r["path"] for r in first["folds"]} == {"486/washer.json"}
    served = ev.run_eval(real, **kw)                      # every fold from the cache
    assert served["folds"], "nothing scored"
    assert {r["path"] for r in served["folds"]} == {"tron4r/washing_machine/washer.json"}
    assert "user=tron4r" in served["metrics"] and "user=486" not in served["metrics"]

    # A run over the real root pairs with it fold for fold (it paired none before).
    fresh = ev.run_eval(real, **{**kw, "use_cache": False})
    lines: list[str] = []
    assert ev.compare(fresh, served, out=lines.append) == 0
    assert lines[0].startswith(f"paired folds {len(fresh['folds'])} (base-only 0, new-only 0)")


def _doc(rows: list[dict]) -> dict:
    return {"meta": {"rev": "x", "code_sha": "y", "corpus_manifest": "m", "mode": "fast",
                     "harness_version": 1}, "tolerances": ev.DEFAULT_TOLERANCES, "folds": rows}


def _row(i: int, *, lokl: bool, ok: bool, aok: bool | None = None, tw: bool = False) -> dict:
    return {"path": f"u/dev{i % 6}.json", "id": f"c{i}", "cut": 1.0, "dev": "washing_machine",
            "label": "Coton 60°", "top1": "Coton 60°" if ok else "Katoen 60°",
            "ok": ok, "gok": ok, "aok": ok if aok is None else aok, "tw": tw,
            "rank": 1, "lok": False, "lokl": lokl, "mg": 0.2, "conf": 0.8, "g": None, "gin": None}


def _base() -> list[dict]:
    # 50 folds pass the learning gate, 45 right; 20 twin folds stay under it.
    rows = [_row(i, lokl=True, ok=i % 12 != 0) for i in range(50)]
    rows += [_row(i, lokl=False, ok=False, aok=True, tw=True) for i in range(50, 70)]
    return rows


def test_labelling_alias_twins_does_not_fail_the_precision_guard():
    base = _base()
    new = copy.deepcopy(base)
    for r in new:
        if r["tw"] and int(r["id"][1:]) < 60:
            r["lokl"] = True   # ten more twin folds labelled, each with the twin's name
    lines: list[str] = []
    rc = ev.compare(_doc(base), _doc(new), out=lines.append)
    strict = next(ln for ln in lines if ln.startswith("1.0") and " learn_precision " in ln)
    alias = next(ln for ln in lines if ln.startswith("1.0") and " alias_learn_precision " in ln)
    assert float(strict.split()[4]) == -15.0          # strict: 90.00 -> 75.00
    assert float(alias.split()[4]) == 1.67            # alias-corrected: 90.00 -> 91.67
    assert rc == 0, "\n".join(lines)
    assert any("alias_learn_precision@1.0" in ln and ln.rstrip().endswith("ok") for ln in lines)


def test_a_wrong_label_that_is_no_twin_still_fails_the_guard():
    base = _base()
    new = copy.deepcopy(base)
    flipped = 0
    for r in new:
        if r["lokl"] and r["ok"] and flipped < 3:
            r["ok"] = r["gok"] = r["aok"] = False
            r["top1"] = "Jeans 30°"
            flipped += 1
    lines: list[str] = []
    assert ev.compare(_doc(base), _doc(new), out=lines.append) == 1
    assert any("alias_learn_precision@1.0" in ln and "FAIL" in ln for ln in lines)


def test_rows_from_before_the_alias_fields_count_strictly():
    rows = [{k: v for k, v in r.items() if k not in ("aok", "tw")} for r in _base()]
    m = ev.cut_metrics(rows)
    assert m["alias_learn_precision"] == m["learn_precision"] == 90.0
