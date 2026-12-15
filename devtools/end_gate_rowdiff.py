#!/usr/bin/env python3
# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Row-by-row comparison of two ``end_gate_eval.py --json`` runs (items 607 / 611).

``end_gate_eval.py --compare`` prints paired totals and the first 25 moved ends.
This lists every row whose outcome changed between two arms of the same replay
(same flags, two states of the code) and gives each one verdict:

* ``new early``: the first finish moved to more than 1 min before the programme
  end (``end_gate_eval._prog_early``: a false "done"); ``early fixed`` the reverse.
* ``new cut``: the programme was cut and continued, or the kept piece is under 90%
  of it (``end_gate_eval._prog_cut``, also with the last piece open); ``cut fixed``.
* ``both early, moved``: early in both arms, the first finish moved.
* ``sooner``: the first finish came earlier and is not early; ``later``: later.
* ``reason changed``: same first finish, a different termination reason.
* ``programme end moved``: same finishes, the programme end or span they are
  judged against moved, no verdict flipped.
* ``pieces changed``: same first finish, a later piece or the close moved.

Per device type it also prints the programme-truth summary of both arms (n,
median / mean / p90 lag, early > 1 / > 5 min, cuts) with the first-finish
reasons, and with ``--standby-tail`` rows the #518 closes. Rows need the
``finish_reasons`` field (end_gate_eval since the 607/611 study); older rows read
the final ``termination_reason`` only.

    python3 devtools/end_gate_rowdiff.py BEFORE.json AFTER.json [--json OUT]
        [--ablation no607=ROWS.json ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent


def _harness() -> Any:
    spec = importlib.util.spec_from_file_location("wd_end_gate_eval", _HERE / "end_gate_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


EG = _harness()

VERDICTS = (
    "new early", "new cut", "detection lost", "close lost", "close regained",
    "early fixed", "cut fixed", "both early, moved",
    "sooner", "later", "reason changed", "gate changed", "aw restarts changed",
    "programme end moved", "pieces changed",
)


def _pend(r: dict[str, Any]) -> float | None:
    v = r.get("prog_end_s")
    return float(v) if v is not None else r.get("active_end_s")


def _first_lag(r: dict[str, Any]) -> float | None:
    """The first finish against the programme end, seconds (None: never closed)."""
    first, pend = r.get("first_end_s"), _pend(r)
    if first is None or pend is None:
        return None
    return float(first) - float(pend)


def _cut(r: dict[str, Any]) -> bool:
    # The row's own cut, also with the last piece left open (PR #558 review).
    return EG._prog_cut(r)  # noqa: SLF001


def _first_closer(r: dict[str, Any]) -> str | None:
    """The first finish's closer when the probes saw it: ``anticrease`` (the #296
    finalise) or ``standby/tick`` / ``standby/reading`` (the standby-band finalise
    on the watchdog tick, item 611, or on a reading); None otherwise."""
    first = r.get("first_end_s")
    if first is None:
        return None
    if r.get("ac_final_s") is not None and abs(float(r["ac_final_s"]) - float(first)) < 1.0:
        return "anticrease"
    if r.get("sb_final_s") is not None and abs(float(r["sb_final_s"]) - float(first)) < 1.0:
        return f"standby/{r.get('sb_via') or 'reading'}"
    return None


def _reasons(r: dict[str, Any]) -> list[str]:
    """Each finish's reason, the first one named by its closer (``_first_closer``)
    when the probes saw it; an older row records the final ``termination_reason``
    only."""
    got = r.get("finish_reasons")
    out = [str(r.get("termination_reason"))] if got is None else [str(x) for x in got]
    closer = _first_closer(r)
    if out and closer is not None:
        out[0] = closer
    return out


def _both_have(b: dict[str, Any], a: dict[str, Any], key: str) -> bool:
    return b.get(key) is not None and a.get(key) is not None


def _reasons_differ(b: dict[str, Any], a: dict[str, Any]) -> bool:
    """The finish reasons, compared as both rows record them: an older row without
    ``finish_reasons`` against a newer one is compared on the final reason, so a
    format upgrade is no change (PR #558 review). The first finish's closer is
    compared beside it, never in its place: on a row of two pieces it replaced the
    final reason, so a changed last piece read as "pieces changed" (PR #558 review)."""
    if _both_have(b, a, "finish_reasons"):
        return _reasons(b) != _reasons(a)
    return (str(b.get("termination_reason")), _first_closer(b)) != (
        str(a.get("termination_reason")), _first_closer(a))


def _changed(b: dict[str, Any], a: dict[str, Any]) -> bool:
    keys = (
        "first_end_s", "end_offset_s", "detected_count", "final_duration_s",
        "termination_reason", "detected",
    )
    # The per-finish lists only when both rows record them; else the common
    # timing and reason fields above decide (PR #558 review: an older row read as
    # "pieces changed" against the same row with the lists added).
    lists = [k for k in ("finish_reasons", "finishes_s") if _both_have(b, a, k)]
    # _reasons names the first finish's closer, which no stored field compares.
    return (
        any(b.get(k) != a.get(k) for k in (*keys, *lists)) or _reasons_differ(b, a)
        or _gate_changed(b, a) or _restarts_changed(b, a) or _truth(b) != _truth(a)
    )


def _truth(r: dict[str, Any]) -> tuple[float | None, float | None]:
    """The programme end and span the early and cut verdicts are judged against:
    a moved programme end can flip a verdict with every finish unchanged (PR #558
    review)."""
    span = r.get("prog_span_s")
    if span is None:
        span = r.get("active_span_s")
    pend = _pend(r)
    return (
        None if pend is None else float(pend),
        None if span is None else float(span),
    )


def _restarts_changed(b: dict[str, Any], a: dict[str, Any]) -> bool:
    """The anti-wrinkle restart probes, when both rows count them: an aborted probe
    can change nothing else (PR #558 review)."""
    return "aw_restarts" in b and "aw_restarts" in a and b["aw_restarts"] != a["aw_restarts"]


def _gate_changed(b: dict[str, Any], a: dict[str, Any]) -> bool:
    """The recorded end gate, when both rows have one (an older row has none): two
    gates can share a termination reason (PR #558 review)."""
    return "end_gate" in b and "end_gate" in a and b["end_gate"] != a["end_gate"]


def verdict(b: dict[str, Any], a: dict[str, Any]) -> str | None:
    """One verdict for a changed row pair, None when nothing changed."""
    if not _changed(b, a):
        return None
    # An undetected run counts no cut: name it before the other branches (PR #558
    # review). Older rows carry no ``detected``.
    if b.get("detected", True) and not a.get("detected", True):
        return "detection lost"
    # A replay that never closed is no early finish (PR #558 review): its own verdict.
    if EG._prog_unclosed(a) and not EG._prog_unclosed(b):  # noqa: SLF001
        return "close lost"
    if EG._prog_unclosed(b) and not EG._prog_unclosed(a):  # noqa: SLF001
        return "close regained"
    be, ae = EG._prog_early(b), EG._prog_early(a)  # noqa: SLF001
    bc, ac = _cut(b), _cut(a)
    if ae and not be:
        return "new early"
    if ac and not bc:
        return "new cut"
    if be and not ae:
        return "early fixed"
    if bc and not ac:
        return "cut fixed"
    fb, fa = b.get("first_end_s"), a.get("first_end_s")
    if fb is not None and fa is not None and abs(float(fa) - float(fb)) >= 1.0:
        if be and ae:
            return "both early, moved"
        return "sooner" if float(fa) < float(fb) else "later"
    if (fb is None) != (fa is None):
        return "sooner" if fa is not None else "later"
    if _reasons_differ(b, a):
        return "reason changed"
    if _gate_changed(b, a):
        return "gate changed"
    if _restarts_changed(b, a) and b.get("detected_count") == a.get("detected_count") and (
        not _both_have(b, a, "finishes_s") or b["finishes_s"] == a["finishes_s"]
    ):
        return "aw restarts changed"
    if _truth(b) != _truth(a):
        return "programme end moved"
    return "pieces changed"


def _short(export: str) -> str:
    return export.removeprefix("cycle_data/")


def _cell(value: object) -> str:
    """``value`` as Markdown table cell text: a ``|`` escaped."""
    return str(value).replace("|", "\\|")


def _fmt_min(sec: float | None) -> str:
    return "-" if sec is None else f"{sec / 60.0:+.1f}"


def summary(rows: list[dict[str, Any]], scope: str | None) -> dict[str, Any]:
    s = EG._summarise(rows, scope)  # noqa: SLF001
    sel = [r for r in rows if scope is None or r["device_type"] == scope]
    first = Counter(_reasons(r)[0] if _reasons(r) else "none" for r in sel)
    s["first_reasons"] = dict(first.most_common())
    if any(r.get("standby_start_s") is not None for r in sel):
        s["standby"] = EG._summarise_standby(sel, None)  # noqa: SLF001
    return s


def _reason_cell(d: dict[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in d.items())


def _same(
    x: dict[str, Any] | None, y: dict[str, Any], need_gate: bool = False,
    need_restarts: bool = False,
) -> bool:
    """``x`` gives ``y``'s outcome back. ``need_gate`` / ``need_restarts``: the pair
    under study changed its end gate / anti-wrinkle restart count, so an ablation row
    without that field cannot tell the two apart (PR #558 review)."""
    if x is None or (need_gate and "end_gate" not in x):
        return False
    if need_restarts and "aw_restarts" not in x:
        return False
    return not _changed(x, y)


def compare(
    before: list[dict[str, Any]], after: list[dict[str, Any]],
    ablations: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """``ablations``: {name: rows of the after code with one item reverted}. A changed
    row is attributed to the item whose ablation alone gives the before outcome back."""
    abl_by = {
        name: EG._rows_by_key(rows)[0] for name, rows in (ablations or {}).items()  # noqa: SLF001
    }
    b_by, b_amb = EG._rows_by_key(before)  # noqa: SLF001
    a_by, a_amb = EG._rows_by_key(after)  # noqa: SLF001
    common = sorted(set(b_by) & set(a_by))
    bp = [b_by[k] for k in common]
    ap = [a_by[k] for k in common]
    scopes = [None, *sorted({r["device_type"] for r in bp})]
    table = {
        (s or "ALL"): {"before": summary(bp, s), "after": summary(ap, s)} for s in scopes
    }
    changed = []
    for k in common:
        b, a = b_by[k], a_by[k]
        v = verdict(b, a)
        if v is None:
            continue
        need = (_gate_changed(b, a), _restarts_changed(b, a))
        changed.append({
            "verdict": v,
            "device_type": b["device_type"],
            "export": _short(b["export"]),
            "id": b["id"],
            "label": b.get("label"),
            "matched": a.get("matched_profile"),
            "anti_wrinkle": a.get("anti_wrinkle"),
            "prog_end_min": round(float(_pend(a) or 0.0) / 60.0, 1),
            "first_lag_before_min": None if _first_lag(b) is None else round(_first_lag(b) / 60.0, 1),
            "first_lag_after_min": None if _first_lag(a) is None else round(_first_lag(a) / 60.0, 1),
            "reasons_before": _reasons(b),
            "reasons_after": _reasons(a),
            "pieces_before": b.get("detected_count"),
            "pieces_after": a.get("detected_count"),
            "ac_final_after_min": None if a.get("ac_final_s") is None else round(a["ac_final_s"] / 60.0, 1),
            "sb_final_after_min": None if a.get("sb_final_s") is None else round(a["sb_final_s"] / 60.0, 1),
            "sb_via_after": a.get("sb_via"),
            "aw_entry_after": a.get("aw_entry"),
            "aw_restarts": [b.get("aw_restarts"), a.get("aw_restarts")],
            # Which single-item ablation gives the before row back ("reverts") and
            # which leaves the after row ("keeps"); empty without --ablation.
            "reverted_by": [n for n, by in abl_by.items() if _same(by.get(k), b, *need)],
            "kept_by": [n for n, by in abl_by.items() if _same(by.get(k), a, *need)],
        })
    return {
        "paired": len(common),
        "unpaired": [len(before) - len(common), len(after) - len(common)],
        # Keys two rows share (a missing or repeated id): left unpaired, not guessed.
        "ambiguous": len(b_amb | a_amb),
        "table": table,
        "changed": changed,
        "verdicts": dict(Counter(c["verdict"] for c in changed)),
    }


def print_md(out: dict[str, Any]) -> None:
    amb = f", {out['ambiguous']} ambiguous keys not paired" if out.get("ambiguous") else ""
    print(f"paired rows {out['paired']} (unpaired before/after {out['unpaired']}{amb})\n")
    print("| scope | n | prog med lag | mean | p90 | early >1 / >5 | cuts | first-finish reasons |")
    print("|---|---|---|---|---|---|---|---|")
    for scope, ba in out["table"].items():
        for arm in ("before", "after"):
            s = ba[arm]
            if not s.get("n"):
                continue
            print(
                f"| {scope} {arm} | {s['n']} | {s['prog_median_lag_min']} | "
                f"{s['prog_mean_lag_min']} | {s['prog_p90_lag_min']} | "
                f"{s['prog_early_1min_n']} / {s['prog_early_5min_n']} | {s['prog_split_n']} | "
                f"{_reason_cell(s['first_reasons'])} |"
            )
    if any("standby" in ba["before"] or "standby" in ba["after"] for ba in out["table"].values()):
        print("\n| scope | n | <=5m | <=10m | <=15m | <=30m | <=60m | door | med | early | split | sb fired |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for scope, ba in out["table"].items():
            for arm in ("before", "after"):
                st = ba[arm].get("standby")
                if not st or not st.get("n"):
                    continue
                print(
                    f"| {scope} {arm} | {st['n']} | {st['le_5m']} | {st['le_10m']} | "
                    f"{st['le_15m']} | {st['le_30m']} | {st['le_60m']} | {st['door']} | "
                    f"{st['med_lag_min']} | {st['early']} | {st['split']} | {st['sb_fired']} |"
                )
    print(f"\nchanged rows: {len(out['changed'])}  {out['verdicts']}\n")
    order = {v: i for i, v in enumerate(VERDICTS)}
    print("| verdict | type | export | id | label | aw | first vs prog end (min) | reasons | pieces | ac/sb (min) | reverted by |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in sorted(out["changed"], key=lambda c: (order[c["verdict"]], c["device_type"], c["export"])):
        ac_sb = []
        if c["ac_final_after_min"] is not None:
            ac_sb.append(f"ac {c['ac_final_after_min']}")
        if c["sb_final_after_min"] is not None:
            ac_sb.append(f"sb {c['sb_final_after_min']} {c['sb_via_after']}")
        # Each text cell escaped after truncation: a programme named "Wash | Rinse"
        # added a column (PR #558 review). The JSON keeps the values as they are.
        print(
            f"| {_cell(c['verdict'])} | {_cell(c['device_type'])} | {_cell(c['export'][:38])} | "
            f"{_cell(c['id'])} | "
            f"{_cell(str(c['label'])[:22])} | {'on' if c['anti_wrinkle'] else 'off'} | "
            f"{_fmt_min(None if c['first_lag_before_min'] is None else c['first_lag_before_min'] * 60)}"
            f" -> {_fmt_min(None if c['first_lag_after_min'] is None else c['first_lag_after_min'] * 60)} | "
            f"{_cell(','.join(c['reasons_before']))} -> {_cell(','.join(c['reasons_after']))} | "
            f"{c['pieces_before']} -> {c['pieces_after']} | {_cell('; '.join(ac_sb))} | "
            f"{_cell(_attribution(c))} |"
        )
    if any(c.get("reverted_by") or c.get("kept_by") for c in out["changed"]):
        att = Counter((c["verdict"], _attribution(c)) for c in out["changed"])
        print("\nattribution (verdict, the ablation that reverts it):")
        for (v, who), n in sorted(att.items()):
            print(f"  {v:<18} {who:<28} {n}")


def _attribution(c: dict[str, Any]) -> str:
    if c.get("reverted_by"):
        return "+".join(c["reverted_by"])
    if not c.get("kept_by") and not c.get("reverted_by"):
        return "-"
    return "none (interaction or another item)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--json", help="write the comparison here")
    ap.add_argument(
        "--ablation", action="append", default=[], metavar="NAME=FILE",
        help="rows of the after code with one item reverted (repeatable)",
    )
    args = ap.parse_args(argv)
    before = json.loads(Path(args.before).read_text())
    after = json.loads(Path(args.after).read_text())
    ablations = {
        spec.partition("=")[0]: json.loads(Path(spec.partition("=")[2]).read_text())
        for spec in args.ablation
    }
    out = compare(before, after, ablations)
    print_md(out)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
    if not out.get("paired"):
        # Nothing compared is not "no changes" (PR #558 review).
        print("no cycle paired between the two exports", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
