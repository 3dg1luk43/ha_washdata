#!/usr/bin/env python3
"""Fixed-point values of the end-setting suggestions, per corpus device.

Drives devtools/suggestion_loop_eval.py (the real passes, the real Apply-all handler
checks, history re-detected under each applied set) with three changes, all patches
from outside, nothing in the repo edited:

  --start export     round 0 = the export's stored options (the harness default)
  --start new_entry  round 0 = a newly added entry's options: device type only, every
                     setting at its device-type default (end_gate_eval's --new-entry);
                     the stop threshold the traces were recorded under and their
                     sampling interval stay the export's (they describe the traces)
  --keys end         Apply only END_GATE_KEYS + start_threshold_w (ws_apply_suggestions
                     with those keys selected: the same visible filter, the same joint
                     end-gate drop and item-515 refusal, judged on the selected keys)
  --keys all         Apply all (the harness default)
  --half first       the suggestion engine and the match evidence see only the first
                     half of the history (past cycles sorted by start, first n//2);
                     the ids of the second half are written for the replay
  --half all         the whole history

Writes {device: {device_type, public_key, path, start, final, applied_rounds,
verdicts, fixed_point, refused, second_half_ids}} as JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "devtools"))
sys.path.insert(0, str(REPO))

import suggestion_loop_eval as sle  # noqa: E402
from custom_components.ha_washdata import ws_api  # noqa: E402
from custom_components.ha_washdata.const import (  # noqa: E402
    CONF_SAMPLING_INTERVAL,
    CONF_START_THRESHOLD_W,
    resolve_sampling_interval_default,
)
from custom_components.ha_washdata.suggestion_engine import END_GATE_KEYS  # noqa: E402

KEYS_END = tuple(END_GATE_KEYS) + (CONF_START_THRESHOLD_W,)
ALLOWED: tuple[str, ...] | None = None
START = "export"
HALF = "all"
LOOPS: list = []
SECOND_HALF: dict[str, list[str]] = {}

_orig_apply_all = sle.apply_all
_orig_entry_dicts = sle.ev.entry_dicts
_orig_base_data = sle.ev.base_data


def apply_selected(mgr, merged, device_type):
    """sle.apply_all with only ALLOWED keys selected (msg["keys"] = those keys)."""
    if ALLOWED is None:
        return _orig_apply_all(mgr, merged, device_type)
    updates, visible = {}, {}
    for key, item, _s, _c in ws_api._visible_suggestions(mgr.profile_store, merged, device_type):  # noqa: SLF001
        if key not in ALLOWED:
            continue
        val = item["value"]
        visible[key] = item
        updates[key] = int(float(val)) if key in ws_api._SUGGESTION_INT_KEYS else float(val)  # noqa: SLF001
    if updates and not sle.ev.run_coro(ws_api._drop_unsafe_end_gate_updates(  # noqa: SLF001
        sle.ev._InlineHass(), mgr, visible, updates  # noqa: SLF001
    )):
        raise RuntimeError(f"apply_selected: end-gate check failed on {sorted(updates)}")
    pair = ws_api.inverted_threshold_pair(merged, {**merged, **updates}, device_type)
    if pair is not None:
        print(f"apply refused (item 515): {pair} {sorted(updates)}", file=sys.stderr)
        return {}, (float(pair[0]), float(pair[1]))
    return updates, None


def _new_entry_dicts(dev, override):
    data, opts = _orig_entry_dicts(dev, override)
    dtype = opts.get("device_type", data.get("device_type"))
    data = {k: v for k, v in data.items() if k in ("name", "power_sensor", "device_type")}
    return data, ({"device_type": dtype} if dtype else {})


def _sorted_past(past):
    return sorted(past, key=lambda c: str(c.get("start_time") or ""))


def _first_half_base(dev):
    d = _orig_base_data(dev)
    past = _sorted_past(d.get("past_cycles") or [])
    cut = len(past) // 2
    d["past_cycles"] = past[:cut]
    SECOND_HALF[dev.path] = [str(c.get("id"))[:12] for c in past[cut:]]
    return d


class Loop(sle.DeviceLoop):
    def __init__(self, corpus, path, *a, **k):
        if START == "new_entry":
            sle.ev.entry_dicts = _new_entry_dicts
        if HALF == "first":
            sle.ev.base_data = _first_half_base
        try:
            super().__init__(corpus, path, *a, **k)
        finally:
            sle.ev.entry_dicts = _orig_entry_dicts
            sle.ev.base_data = _orig_base_data
        if START == "new_entry":
            dev = sle.ev.load_device(corpus, path)
            ed, eo = _orig_entry_dicts(dev, {})
            m = sle._manager(ed, eo, self.title, {})  # noqa: SLF001
            self.recorded_stop = float(m.detector.config.stop_threshold_w)
            self.s0 = float(eo.get(
                CONF_SAMPLING_INTERVAL, resolve_sampling_interval_default(self.device_type)
            ))
        LOOPS.append(self)


def _eff(loop, options):
    keys = KEYS_END if ALLOWED is not None else sorted(
        set(KEYS_END) | {k for row in loop.history for k in row["applied"]}
    )
    merged = {**loop.entry_data, **options}
    return {k: sle._initial_value(k, merged, loop.device_type) for k in keys}  # noqa: SLF001


def main():
    global ALLOWED, START, HALF  # noqa: PLW0603
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", choices=("export", "new_entry"), default="export")
    ap.add_argument("--keys", choices=("end", "all"), default="end")
    ap.add_argument("--half", choices=("all", "first"), default="all")
    ap.add_argument("--rounds", type=int, default=sle.DEFAULT_ROUNDS)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--device", action="append")
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    START, HALF = a.start, a.half
    ALLOWED = KEYS_END if a.keys == "end" else None
    sle.apply_all = apply_selected
    sle.DeviceLoop = Loop
    corpus = REPO / "cycle_data"
    paths = [p for p in sle.device_paths(corpus)
             if (not a.device or any(x in sle.ev.public_key(p) for x in a.device))
             and not any(x in sle.ev.public_key(p) for x in a.exclude)]
    t0 = time.time()
    paths.sort(key=lambda p: -(corpus / p).stat().st_size)
    with sle._isolated():  # noqa: SLF001
        loops = [Loop(corpus, p, a.rounds, (), False, False, False) for p in paths]
        sle._DEVICES.clear()  # noqa: SLF001
        sle._DEVICES.update({lp.path: lp for lp in loops})  # noqa: SLF001
        try:
            sle._drive(loops, a.jobs)  # noqa: SLF001
        finally:
            sle._DEVICES.clear()  # noqa: SLF001
    out = {}
    for lp in loops:
        res = lp.result()
        out[lp.path] = {
            "public_key": sle.ev.public_key(lp.path),
            "path": lp.path,
            "device_type": lp.device_type,
            "start_options": {k: v for k, v in lp.options0.items()},
            "start": _eff(lp, lp.options0),
            "final": _eff(lp, lp.options),
            "final_options_changed": {
                k: v for k, v in lp.options.items() if lp.options0.get(k) != v
            },
            "applied_rounds": [row["applied"] for row in lp.history],
            "refused": res["refused"],
            "fixed_point": res["fixed_point"],
            "verdicts": {k: v["verdict"] for k, v in res["keys"].items()},
            "erased": len(res["erased"]), "fragmented": len(res["fragmented"]),
            "delayed": len(res["delayed"]), "lag_median_s": res["lag_median_s"],
            "replayable": res["replayable"], "cycles": res["cycles"],
            "second_half_ids": SECOND_HALF.get(lp.path),
            "cpu_s": res["cpu_s"],
        }
    Path(a.json).write_text(json.dumps(out, indent=1, default=str))
    print(f"{len(out)} devices, wall {time.time() - t0:.0f}s -> {a.json}")
    for k, v in sorted(out.items(), key=lambda kv: (kv[1]["device_type"], kv[0])):
        ch = {kk: (v["start"][kk], v["final"][kk]) for kk in v["final"]
              if not sle._same(v["start"].get(kk), v["final"][kk])}  # noqa: SLF001
        print(f"{v['device_type']:16s} {v['public_key'][:60]:60s} fp={v['fixed_point']} "
              f"rounds={len(v['applied_rounds'])} {ch}")


if __name__ == "__main__":
    main()
