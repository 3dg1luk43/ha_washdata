#!/usr/bin/env python3
"""Replay one arm with devtools/end_gate_eval.py, per-export option overrides.

    replay_arms.py --name NAME --base new_entry|export [--fp FP.json] [--keys k1,k2]
                   [--second-half] [--copy-from BASE_ROWS.json] --out ROWS.json [--jobs 4]

Every unit is ``end_gate_eval._replay_unit`` (the shipped end-gate replay through the
real detector + Stage 1-5 matcher, ``--all-formats --loo``, scored on the export's own
truth). ``--base new_entry`` = ``--new-entry``. ``--fp``: per export, the options the
fixed-point loop changed (``final_options_changed``), restricted to ``--keys``, are
layered on as ``--set`` would. ``--second-half``: only the cycles listed in the fp
file's ``second_half_ids``. ``--copy-from``: an export with no override is identical to
the arm without overrides (the replay is deterministic), so its rows are copied from
that file instead of replayed.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "devtools"))
sys.path.insert(0, str(REPO))

import end_gate_eval as ege  # noqa: E402

EXCLUDE = ege._duplicate_keys()  # noqa: SLF001 - the same three exports the study excluded


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", choices=("new_entry", "export"), required=True)
    ap.add_argument("--fp")
    ap.add_argument("--keys")
    ap.add_argument("--second-half", action="store_true")
    ap.add_argument("--copy-from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", action="append")
    a = ap.parse_args()
    ege._integration()  # noqa: SLF001
    corpus = REPO / "cycle_data"
    devices, _ = ege._corpus_module().load_corpus(corpus)  # noqa: SLF001
    fp = json.loads(Path(a.fp).read_text()) if a.fp else {}
    keys = set(a.keys.split(",")) if a.keys else None
    copy_rows = json.loads(Path(a.copy_from).read_text()) if a.copy_from else None
    units, copied, plan = [], [], []
    for dev in devices:
        path = corpus / dev.path
        key = ege._export_key(path)  # noqa: SLF001
        if any(x in key for x in EXCLUDE) or (a.only and not any(x in key for x in a.only)):
            continue
        found = ege._export_doc(path, True, None)  # noqa: SLF001
        if found is None:
            continue
        info = fp.get(dev.path)
        over = dict((info or {}).get("final_options_changed") or {})
        if keys is not None:
            over = {k: v for k, v in over.items() if k in keys}
        ids = set((info or {}).get("second_half_ids") or []) if a.second_half else None
        if a.second_half and not ids:
            continue
        plan.append((key, over, len(ids) if ids is not None else None))
        if not over and copy_rows is not None:
            copied += [r for r in copy_rows if r["export"] == key
                       and (ids is None or r["id"] in ids)]
            continue
        kw = {
            "all_formats": True, "shipped_watchdog": False, "anti_wrinkle": "export",
            "tumble_tail": False, "device_types": None, "overrides": over or None,
            "halt": None, "user_pause": False, "standby": None,
            "new_entry": a.base == "new_entry", "no_programs": False, "as_type": None,
        }
        for ci, cyc in enumerate(found[2]):
            if ids is not None and str((cyc or {}).get("id"))[:12] not in ids:
                continue
            units.append((len(units), ci, path, False, True, kw))
    for key, over, nids in plan:
        print(f"  {key[:70]:70s} {over}" + (f" second-half={nids}" if nids is not None else ""))
    t0 = time.monotonic()
    got = []
    with ProcessPoolExecutor(
        a.jobs, mp_context=multiprocessing.get_context("spawn"),
        initializer=ege._setup_replay, initargs=(False, False, str(REPO), False),  # noqa: SLF001
    ) as ex:
        todo = iter(units)
        inflight = {}

        def top_up():
            while len(inflight) < a.jobs * 2:
                u = next(todo, None)
                if u is None:
                    return
                inflight[ex.submit(ege._replay_unit, u)] = u  # noqa: SLF001

        top_up()
        done_n = 0
        while inflight:
            done, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in done:
                inflight.pop(fut)
                idx, ci, rows, _took = fut.result()
                got += [(idx, r) for _c, r in rows]
                done_n += 1
                if done_n % 50 == 0:
                    print(f"  {done_n}/{len(units)} {time.monotonic() - t0:.0f}s",
                          file=sys.stderr, flush=True)
            top_up()
    rows = [r for _i, r in sorted(got, key=lambda x: x[0])] + copied
    for r in rows:
        r["arm"] = a.name
    Path(a.out).write_text(json.dumps(rows, indent=0))
    print(f"{a.name}: {len(rows)} rows ({len(copied)} copied), {len(units)} replayed, "
          f"{time.monotonic() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
