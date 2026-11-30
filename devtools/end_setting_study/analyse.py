#!/usr/bin/env python3
"""Per-appliance comparison of end_gate_eval row files, paired against a reference arm.

    analyse.py --ref NAME [--only-changed FP.json] [--ids-from FP.json] NAME=ROWS.json ...

Definitions are end_gate_eval's: early end = ``_prog_early`` (first finish > 60 s
before the programme end, or never closed: a false "done"); cut = ``_summarise``'s
``prog_split`` (a first end > 60 s before the programme end that continued as another
piece, or a kept piece under 90% of the programme span, which includes a start caught
late); lag = close minus programme end, over finished rows whose dishwasher truth is
certain (register item 719). Duplicate exports dropped (``_duplicate_keys``), aliases
merged (``_appliance``). Merge proxy: the next stored record of the same export starts
(wall clock) before this cycle's replayed close, so its power would arrive in ENDING
and revive the same cycle.

Paired per cycle against ``--ref``: early ends / cuts / merges present in one arm only
(exact two-sided sign test), lag faster / slower by more than 60 s (sign test).
``--only-changed``: report only appliances whose options the fp file changed.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "devtools"))
sys.path.insert(0, str(REPO))
import end_gate_eval as ege  # noqa: E402

TYPES = ("washing_machine", "dishwasher", "dryer", "washer_dryer")
LAG_EPS = 60.0


def _ts(v):
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def merge_index() -> dict[tuple[str, str], tuple[float, float | None]]:
    """(export, id12) -> (trace base epoch, next stored record's start epoch)."""
    ege._integration()  # noqa: SLF001
    corpus = REPO / "cycle_data"
    devices, _ = ege._corpus_module().load_corpus(corpus)  # noqa: SLF001
    out = {}
    for dev in devices:
        key = ege._export_key(corpus / dev.path)  # noqa: SLF001
        past = [c for c in (dev.data.get("past_cycles") or []) if isinstance(c, dict)]
        past = sorted(past, key=lambda c: str(c.get("start_time") or ""))
        for i, c in enumerate(past):
            try:
                base = ege.playground._cycle_base_time(c).timestamp()  # noqa: SLF001
            except Exception:  # noqa: BLE001
                continue
            nxt = _ts(past[i + 1].get("start_time")) if i + 1 < len(past) else None
            out[(key, str(c.get("id"))[:12])] = (base, nxt)
    return out


def _cut(r) -> bool:
    if not r.get("detected") or r.get("end_offset_s") is None:
        return True
    return bool(ege._summarise([r]).get("prog_split_n"))  # noqa: SLF001


def _lag(r):
    if not r.get("detected") or r.get("end_offset_s") is None or r.get("truth_uncertain"):
        return None
    pend = r.get("prog_end_s")
    return float(r["end_offset_s"]) - float(pend if pend is not None else r["active_span_s"])


def _merged(r, midx) -> bool:
    info = midx.get((r["export"], r["id"]))
    if not info or info[1] is None or r.get("end_offset_s") is None:
        return False
    return info[0] + float(r["end_offset_s"]) >= info[1]


def _q(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _p(a, b):
    p = ege._sign_test_p(a, b)  # noqa: SLF001
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def _fmt(v, nd=1):
    return "-" if v is None else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--only-changed")
    ap.add_argument("--ids", help="restrict to export#id pairs present in this rows file")
    ap.add_argument("--json", help="also write the printed numbers here (appliances anonymised)")
    a = ap.parse_args()
    summary: dict = {}
    import hashlib  # noqa: PLC0415

    def pub(rel: str) -> str:  # every appliance anonymised: no paths or handles
        return hashlib.sha1(rel.encode()).hexdigest()[:12]
    dups = ege._duplicate_keys()  # noqa: SLF001
    aliases = ege._appliance_aliases()  # noqa: SLF001
    arms = {}
    for spec in a.arms:
        name, path = spec.split("=", 1)
        rows = [r for r in json.loads(Path(path).read_text())
                if r["device_type"] in TYPES and not any(d in r["export"] for d in dups)]
        ege._mark_truth_uncertain(rows, aliases)  # noqa: SLF001
        arms[name] = {(r["export"], r["id"]): r for r in rows}
    if a.ids:
        keep = {(r["export"], r["id"]) for r in json.loads(Path(a.ids).read_text())}
        arms = {n: {k: v for k, v in m.items() if k in keep} for n, m in arms.items()}
    changed = None
    if a.only_changed:
        fp = json.loads(Path(a.only_changed).read_text())
        changed = {ege._export_key(REPO / "cycle_data" / p)  # noqa: SLF001
                   for p, v in fp.items() if v.get("final_options_changed")}
    midx = merge_index()
    ref = arms[a.ref]
    for name, rows in arms.items():
        if name == a.ref:
            continue
        common = sorted(set(rows) & set(ref))
        print(f"\n### {name} vs {a.ref} ({len(common)} paired cycles)\n")
        js = summary.setdefault(name, {"ref": a.ref, "paired": len(common), "appliances": [], "types": []})
        print("| Type | Appliance | n | Early ref -> arm (only ref / only arm, p) | Cuts ref -> arm "
              "(only ref / only arm, p) | Merges ref -> arm | Lag med ref -> arm (min) | "
              "Lag p90 ref -> arm | Faster / slower cycles (p) |")
        print("|---|---|---|---|---|---|---|---|---|")
        tot = defaultdict(lambda: defaultdict(int))
        app_dir = defaultdict(lambda: [0, 0, 0])
        for dt in TYPES:
            by_app = defaultdict(list)
            for k in common:
                r = ref[k]
                if r["device_type"] != dt:
                    continue
                by_app[ege._appliance(r["export"], aliases)].append(k)  # noqa: SLF001
            for app in sorted(by_app):
                if changed is not None and not any(
                    rows[k]["export"] in changed for k in by_app[app]
                ):
                    continue
                ks = by_app[app]
                c = defaultdict(int)
                lr, la = [], []
                for k in ks:
                    r0, r1 = ref[k], rows[k]
                    e0, e1 = ege._prog_early(r0), ege._prog_early(r1)  # noqa: SLF001
                    c0, c1 = _cut(r0), _cut(r1)
                    m0, m1 = _merged(r0, midx), _merged(r1, midx)
                    c["e0"] += e0; c["e1"] += e1  # noqa: E702
                    c["eo0"] += e0 and not e1; c["eo1"] += e1 and not e0  # noqa: E702
                    c["c0"] += c0; c["c1"] += c1  # noqa: E702
                    c["co0"] += c0 and not c1; c["co1"] += c1 and not c0  # noqa: E702
                    c["m0"] += m0; c["m1"] += m1  # noqa: E702
                    c["mo0"] += m0 and not m1; c["mo1"] += m1 and not m0  # noqa: E702
                    g0, g1 = _lag(r0), _lag(r1)
                    if g0 is not None:
                        lr.append(g0)
                    if g1 is not None:
                        la.append(g1)
                    if g0 is not None and g1 is not None:
                        c["fast"] += g1 < g0 - LAG_EPS
                        c["slow"] += g1 > g0 + LAG_EPS
                for kk, v in c.items():
                    tot[dt][kk] += v
                tot[dt]["n"] += len(ks)
                tot[dt]["apps"] += 1
                med0 = st.median(lr) / 60 if lr else None
                med1 = st.median(la) / 60 if la else None
                if med0 is not None and med1 is not None:
                    d = med1 - med0
                    app_dir[dt][0 if d < -0.5 else 1 if d > 0.5 else 2] += 1
                    tot[dt]["meds0"] = tot[dt].get("meds0", 0)
                    tot.setdefault(dt + "_m", defaultdict(list))
                    tot[dt + "_m"]["m0"].append(med0)
                    tot[dt + "_m"]["m1"].append(med1)
                    tot[dt + "_m"]["p0"].append(_q(lr, 0.9) / 60)
                    tot[dt + "_m"]["p1"].append(_q(la, 0.9) / 60)
                short = app.replace("cycle_data/", "")[:44]
                js["appliances"].append({
                    "type": dt, "appliance": pub(app.replace("cycle_data/", "")), "n": len(ks),
                    **{k: c[k] for k in ("e0", "e1", "eo0", "eo1", "c0", "c1", "co0", "co1",
                                         "m0", "m1", "mo0", "mo1", "fast", "slow")},
                    "early_p": ege._sign_test_p(c["eo0"], c["eo1"]),  # noqa: SLF001
                    "cut_p": ege._sign_test_p(c["co0"], c["co1"]),  # noqa: SLF001
                    "lag_p": ege._sign_test_p(c["fast"], c["slow"]),  # noqa: SLF001
                    "lag_med_min": [med0, med1],
                    "lag_p90_min": [_q(lr, .9) / 60 if lr else None, _q(la, .9) / 60 if la else None],
                })
                print(f"| {dt} | {short} | {len(ks)} | {c['e0']} -> {c['e1']} ({c['eo0']} / "
                      f"{c['eo1']}, {_p(c['eo0'], c['eo1'])}) | "  # noqa: SLF001
                      f"{c['c0']} -> {c['c1']} ({c['co0']} / {c['co1']}, "
                      f"{_p(c['co0'], c['co1'])}) | {c['m0']} -> {c['m1']} | "  # noqa: SLF001
                      f"{_fmt(med0)} -> {_fmt(med1)} | "
                      f"{_fmt(_q(lr, .9) / 60 if lr else None)} -> {_fmt(_q(la, .9) / 60 if la else None)} | "
                      f"{c['fast']} / {c['slow']} ({_p(c['fast'], c['slow'])}) |")  # noqa: SLF001
        print("\nPer type (pooled paired counts; lag = median over appliances of their median / p90;"
              " appliances faster / slower / within 0.5 min):\n")
        print("| Type | Appl. | n | Early only ref / only arm (p) | Cuts only ref / only arm (p) | "
              "Merges only ref / only arm (p) | Lag med ref -> arm | p90 ref -> arm | "
              "Appliances faster/slower/tie | Cycles faster/slower (p) |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for dt in TYPES:
            t = tot.get(dt)
            if not t:
                continue
            m = tot.get(dt + "_m") or {"m0": [], "m1": [], "p0": [], "p1": []}
            sp = ege._sign_test_p  # noqa: SLF001
            js["types"].append({
                "type": dt, "appliances": t["apps"], "n": t["n"],
                **{k: t[k] for k in ("eo0", "eo1", "co0", "co1", "mo0", "mo1", "fast", "slow")},
                "early_p": sp(t["eo0"], t["eo1"]), "cut_p": sp(t["co0"], t["co1"]),
                "merge_p": sp(t["mo0"], t["mo1"]), "lag_p": sp(t["fast"], t["slow"]),
                "lag_med_min": [st.median(m["m0"]) if m["m0"] else None,
                                st.median(m["m1"]) if m["m1"] else None],
                "lag_p90_min": [st.median(m["p0"]) if m["p0"] else None,
                                st.median(m["p1"]) if m["p1"] else None],
                "appliances_faster_slower_tie": list(app_dir[dt]),
            })
            print(f"| {dt} | {t['apps']} | {t['n']} | {t['eo0']} / {t['eo1']} ({_p(t['eo0'], t['eo1'])}) | "
                  f"{t['co0']} / {t['co1']} ({_p(t['co0'], t['co1'])}) | "
                  f"{t['mo0']} / {t['mo1']} ({_p(t['mo0'], t['mo1'])}) | "
                  f"{_fmt(st.median(m['m0']) if m['m0'] else None)} -> {_fmt(st.median(m['m1']) if m['m1'] else None)} | "
                  f"{_fmt(st.median(m['p0']) if m['p0'] else None)} -> {_fmt(st.median(m['p1']) if m['p1'] else None)} | "
                  f"{app_dir[dt][0]}/{app_dir[dt][1]}/{app_dir[dt][2]} | "
                  f"{t['fast']} / {t['slow']} ({_p(t['fast'], t['slow'])}) |")

    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
