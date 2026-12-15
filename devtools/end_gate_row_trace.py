#!/usr/bin/env python3
# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay one ``end_gate_eval.py`` row and print why its first finish fired.

For a row ``end_gate_rowdiff.py`` lists as a new early end or cut: the replay's
events (state changes, match commits, verified pause, finishes), the replayed
readings around the first finish, the export's stop / anti-wrinkle settings and
the matched profile's expected duration and terminal signature. The replay is
``end_gate_eval._replay_export`` for that one cycle with the same flags, so the
row it prints is the row the run wrote.

    python3 devtools/end_gate_row_trace.py EXPORT_SUBSTR CYCLE_ID[,CYCLE_ID...] [end_gate_eval flags]
        [--window S] [--events N]

It reproduces an ``--all-formats`` row, leave-one-out only with ``--loo`` (pass the
run's own flags); the replay arms it does not take (``--new-entry``, ``--no-programs``,
``--as-type``, ``--set``, ``--export``) are refused rather than ignored, and every flag
it takes keeps the harness's default.
"""
from __future__ import annotations

import argparse

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent


def _harness() -> Any:
    spec = importlib.util.spec_from_file_location("wd_end_gate_eval", _HERE / "end_gate_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse(argv: list[str]) -> argparse.Namespace:
    """The flags this trace reproduces; anything else exits 2 (PR #558 review: an
    ignored flag printed a row that differed from the run it was meant to show)."""
    ap = argparse.ArgumentParser(prog="end_gate_row_trace.py")
    ap.add_argument("export_sub")
    ap.add_argument("cid")
    ap.add_argument("--window", type=float, default=900.0)
    ap.add_argument("--events", type=_count, default=60)
    # The evaluator's own choices: a typo selected another replay (PR #558 review).
    ap.add_argument("--anti-wrinkle", choices=("export", "force"), default="export")
    ap.add_argument("--cadence")
    ap.add_argument("--standby-tail")
    ap.add_argument("--standby-cadence", choices=("dense", "keepalive", "silent"),
                    default="keepalive")  # the harness's default
    ap.add_argument("--standby-min", type=float, default=120.0)
    for flag in ("--tumble-tail", "--shipped-watchdog", "--standby-lift", "--standby-floor"):
        ap.add_argument(flag, action="store_true")
    # --all-formats is accepted so a command copied from an end_gate_eval run works;
    # the trace always replays one export with every format. --loo is the run's own
    # choice: a default run's row is in-sample (PR #558 review).
    for flag in ("--loo", "--all-formats"):
        ap.add_argument(flag, action="store_true")
    args = ap.parse_args(argv)
    # A bad cadence is a usage error, not a traceback after the replay set up; an
    # empty one ran the dense default (PR #558 review).
    if args.cadence is not None:
        try:
            _harness()._parse_cadence(args.cadence)  # noqa: SLF001
        except ValueError as err:
            ap.error(str(err))
    return args


def _count(value: str) -> int:
    """``--events``: a limit of 0 or more (PR #558 review: -1 printed all but one)."""
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError(f"needs 0 or more, got {value!r}")
    return n


def _last(seq: list, n: int) -> list:
    """The last ``n`` of ``seq``; none for 0 (``seq[-0:]`` is the whole list)."""
    return seq[-n:] if n > 0 else []



def _selectors(spec: str) -> list[str] | None:
    """The comma-separated cycle ids or prefixes of ``spec``, stripped; None when
    one is empty: ``abc123,`` held an empty one, which every id starts with, so the
    whole export was replayed (PR #558 review)."""
    wanted = [w.strip() for w in str(spec).split(",")]
    return wanted if all(wanted) else None

def main(argv: list[str]) -> int:
    args = _parse(argv)
    export_sub, cid = args.export_sub, args.cid
    window, n_events = args.window, args.events
    eg = _harness()
    flags = {
        "anti_wrinkle": args.anti_wrinkle, "tumble_tail": args.tumble_tail,
        "shipped_watchdog": args.shipped_watchdog,
        "cadence": eg._parse_cadence(args.cadence) if args.cadence is not None else None,  # noqa: SLF001
        "standby": None,
    }
    if args.standby_tail is not None:
        flags["standby"] = {
            "level": args.standby_tail,
            "cadence": args.standby_cadence,
            "minutes": args.standby_min,
            "lift": args.standby_lift,
            "floor": args.standby_floor,
        }
    eg._setup_replay(False, False)  # noqa: SLF001
    _install_fire_probe()
    corpus = eg.REPO / "cycle_data"
    devices, _clones = eg._corpus_module().load_corpus(corpus)  # noqa: SLF001
    paths = [corpus / d.path for d in devices]
    # An exact public key wins; else the fragment must name one export (PR #558
    # review: the first of two matches hid a cycle in the second).
    exact = [p for p in paths if eg._export_key(p) == export_sub]  # noqa: SLF001
    matches = exact or [
        p for p in paths
        if export_sub in str(p) or export_sub in eg._export_key(p)  # noqa: SLF001
    ]
    if not matches:
        print(f"no export matches {export_sub!r}", file=sys.stderr)
        return 2
    if len(matches) > 1:
        names = ", ".join(eg._export_key(p) for p in matches[:5])  # noqa: SLF001
        print(f"{export_sub!r} is ambiguous: {len(matches)} exports ({names})", file=sys.stderr)
        return 2
    path = matches[0]
    found = eg._export_doc(path, True, None)  # noqa: SLF001
    if found is None:
        print(f"{eg._export_key(path)}: not replayed (no device type, or too few cycles)",  # noqa: SLF001
              file=sys.stderr)
        return 2
    _doc, device_type, cycles = found
    wanted = _selectors(cid)
    if wanted is None:
        print(f"{cid!r}: an empty cycle id (every id starts with one)", file=sys.stderr)
        return 2
    cis = [i for i, c in enumerate(cycles) if any(str(c.get("id")).startswith(w) for w in wanted)]
    # A mistyped selector beside a valid one printed only the valid trace and
    # exited 0 (PR #558 review): name every selector that matched nothing.
    unmatched = [w for w in wanted if not any(str(c.get("id")).startswith(w) for c in cycles)]
    for w in unmatched:
        # The public key, never the file name: contributors' real names are in some
        # (PR #558 review).
        print(f"{w!r}: no cycle in {eg._export_key(path)} starts with it",  # noqa: SLF001
              file=sys.stderr)
    captured_by: dict[int, dict[str, Any]] = {}
    real_sim = eg._simulate  # noqa: SLF001
    current: list[int] = []

    def sim(cycle: Any, cfg: Any, store: Any, opts: Any, prebuilt: Any) -> Any:
        out = real_sim(cycle, cfg, store, opts, prebuilt)
        captured_by[current[0]] = dict(cycle=cycle, cfg=cfg, store=store, out=out)
        return out

    eg._simulate = sim  # noqa: SLF001
    rc = 1
    missing = False
    for ci in cis:
        current[:] = [ci]
        _FIRES.clear()  # an aborted cycle's fires are not the next one's (PR #558 review)
        rows = eg._replay_export(  # noqa: SLF001
            path, False, args.loo, all_formats=True, only=frozenset({ci}), memo=True, **flags,
        )
        if not rows:
            # A matched cycle that replays to no row fails the run (PR #558 review).
            print(f"cycle {cycles[ci].get('id')}: no row", file=sys.stderr)
            missing = True
            continue
        rc = 0
        _print_row(eg, path, device_type, cycles, ci, rows[0][1], captured_by[ci], window, n_events)
        print("\n" + "=" * 100 + "\n")
    return 2 if unmatched else (1 if missing else rc)


#: What the detector held when the anti-crease finalise fired, per replay.
_FIRES: list[dict[str, Any]] = []


def _install_fire_probe() -> None:
    """Record the match, clock and gate path at every anti-crease finalise."""
    from custom_components.ha_washdata import cycle_detector as cd  # noqa: PLC0415

    orig = cd.CycleDetector._maybe_finalize_anticrease_tail  # noqa: SLF001

    def fin(self: Any, ts: Any) -> bool:
        elapsed = self._gate_elapsed_s(ts)  # noqa: SLF001
        armed = self._anticrease_programme_end_armed()  # noqa: SLF001
        # The window the finalise judges, as the dryer rest test reads it (#514):
        # step-hold time-weighted median of the last ANTI_CREASE_CONFIRM_WINDOW_S,
        # the reading before it holding into its start; and that test's rest bar.
        import numpy as np  # noqa: PLC0415
        from custom_components.ha_washdata import spin_rhythm  # noqa: PLC0415
        from custom_components.ha_washdata.const import (  # noqa: PLC0415
            ANTI_CREASE_CONFIRM_WINDOW_S, ANTI_CREASE_REST_FACTOR, DEFAULT_ANTI_WRINKLE_EXIT_POWER,
        )
        span = ANTI_CREASE_CONFIRM_WINDOW_S
        # The window and the one reading before it, read backwards: a copy of the
        # whole trace per call was quadratic on a dense cycle (PR #558 review).
        trace = self._power_readings  # noqa: SLF001
        start = len(trace)
        while start > 0 and (trace[start - 1][0] - ts).total_seconds() + span > 0:
            start -= 1
        rd = [(trace[i][0], float(trace[i][1])) for i in range(max(0, start - 1), len(trace))]
        off = np.asarray([(t - ts).total_seconds() + span for t, _p in rd], dtype=float)
        pw = np.asarray([p for _t, p in rd], dtype=float)
        median = spin_rhythm.tw_median(off, pw, 0.0, span) if len(rd) else None
        # The detector's bar: the rest factor when armed, else the standby ceiling.
        exit_w = max(DEFAULT_ANTI_WRINKLE_EXIT_POWER, float(self._config.stop_threshold_w))  # noqa: SLF001
        rest_w = ANTI_CREASE_REST_FACTOR * exit_w if armed else cd.standby_near_stop_ceiling(exit_w)
        info = {
            "window_median_w": None if median is None else round(float(median), 1),
            "rest_w": round(float(rest_w), 2),
            "profile": self._matched_profile,  # noqa: SLF001
            "expected_s": round(float(self._expected_duration), 1),  # noqa: SLF001
            "elapsed_s": round(float(elapsed), 1),
            "conf": round(float(self._last_match_confidence), 3),  # noqa: SLF001
            "ambiguous": bool(self._match_ambiguous),  # noqa: SLF001
            "armed": bool(armed),
            "terminal_high": self._matched_terminal_high,  # noqa: SLF001
            "cycle_max_w": round(float(self._cycle_max_power), 1),  # noqa: SLF001
        }
        fired = orig(self, ts)
        if fired:
            _FIRES.append({"ts": ts, **info})
        return fired

    cd.CycleDetector._maybe_finalize_anticrease_tail = fin  # noqa: SLF001


def _print_row(
    eg: Any, path: Any, device_type: str, cycles: list[Any], ci: int, row: dict[str, Any],
    captured: dict[str, Any], window: float, n_events: int,
) -> None:
    cfg, store = captured["cfg"], captured["store"]
    print(f"export {eg._export_key(path)}  type {device_type}  cycle {row['id']}")  # noqa: SLF001
    print(
        f"stop {cfg.stop_threshold_w} W  start {cfg.start_threshold_w} W  min_power "
        f"{cfg.min_power} W  off_delay {cfg.off_delay}  min_off_gap {cfg.min_off_gap}  "
        f"anti_wrinkle {cfg.anti_wrinkle_enabled} (max {cfg.anti_wrinkle_max_power} W)  "
        f"watchdog {row['watchdog_s']}"
    )
    keys = (
        "label", "matched_profile", "confidence", "active_span_s", "prog_end_s",
        "first_end_s", "end_offset_s", "finishes_s", "finish_reasons", "detected_count",
        "final_duration_s", "ac_final_s", "ac_release", "sb_final_s", "sb_via",
        "aw_entry", "aw_restarts", "last_high_s", "label_profile", "label_reason",
    )
    print(json.dumps({k: row.get(k) for k in keys}))
    # The row's match and label are the longest kept piece's (``playground.finalize``);
    # the first finish this trace explains may be another piece's (PR #558 review).
    ends = captured["out"].get("kept_ends") or []
    first_prog = ends[0].get("program") if ends else None
    if ends:
        e = ends[0]
        print(f"first finish at {float(e.get('t') or 0.0) / 60:.2f}m: programme {first_prog!r} "
              f"(expected {e.get('expected')}, confidence {e.get('confidence')})")
    if int(row.get("detected_count") or 0) > 1:
        print("matched_profile, confidence, final_duration_s, label_profile, label_reason: "
              "the longest kept piece's, not the first finish's")
    roles: dict[str, list[str]] = {}
    for role, name in (("label", row.get("label")),
                       ("longest kept piece", row.get("matched_profile")),
                       ("first finish", first_prog)):
        if name is not None:
            roles.setdefault(name, []).append(role)
    for name, named in roles.items():
        prof = (store.get_profiles() or {}).get(name) or {}
        env = store.get_envelope(name) if hasattr(store, "get_envelope") else None
        env = env or {}
        print(
            f"profile {name!r} ({', '.join(named)}): avg_duration {prof.get('avg_duration')}  "
            f"tail_ref {bool(env.get('tail_ref'))}  spin_ref {bool(env.get('spin_ref'))}"
        )
    base_t = eg.playground._cycle_base_time(captured["cycle"])  # noqa: SLF001
    for f in _FIRES:
        off = (f["ts"] - base_t).total_seconds()
        print("anti-crease fire at " + f"{off / 60:.2f}m: " + json.dumps(
            {k: v for k, v in f.items() if k != "ts"}, ensure_ascii=False, default=str))
    _FIRES.clear()
    events = captured["out"].get("events") or []
    first = row.get("first_end_s")
    print("\nevents:")
    shown = [
        e for e in events
        if e.get("type") not in ("match",)
        and (first is None or abs(float(e.get("t") or 0.0) - float(first)) <= window * 4)
    ]
    for e in _last(shown, n_events):
        print(f"  {float(e['t']) / 60.0:8.2f}m {e['type']:<14} {e['detail']}")
    if first is not None:
        pts = eg._cycle_readings(captured["cycle"])  # noqa: SLF001
        near = [(t, p) for t, p in pts if float(first) - window <= t <= float(first) + 120.0]
        print(f"\nreplayed readings {window / 60:.0f} min before the first finish "
              f"({float(first) / 60:.2f}m; programme end {float(row['prog_end_s'] or 0) / 60:.2f}m):")
        print("  " + "  ".join(f"{t / 60:.2f}m:{p:g}" for t, p in near))
        src = eg._cycle_readings(cycles[ci])  # noqa: SLF001
        after = [(t, p) for t, p in src if float(first) - 60.0 <= t <= float(row["prog_end_s"] or first) + 120.0]
        print(f"\nsource trace from the first finish to the programme end (+2 min), {len(after)} readings:")
        print("  " + "  ".join(f"{t / 60:.2f}m:{p:g}" for t, p in after[:160]))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
