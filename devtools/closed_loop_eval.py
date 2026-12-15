#!/usr/bin/env python3
# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Chronological closed-loop label replay of the shipped matcher and label gate.

    python3 devtools/closed_loop_eval.py [--jobs N] [--arms oracle,gate,review]
        [--device-types washing_machine,dryer] [--export SUBSTR] [--json OUT]
        [--seeds N] [--answer-seed S] [--config-override JSON|@FILE] [--corpus DIR]
    python3 devtools/closed_loop_eval.py --compare BEFORE.json AFTER.json

``eval.py`` scores every fold against a store in which every other cycle carries
its TRUE label. No install has that store: a cycle is labelled by the cycle-end
gate (``match_rules.cycle_end_label_verdict`` -> ``profile_store.label_verdict``
at ``learning_confidence``), by the user answering a review request, or not at
all, and what it was labelled shapes every later match. This replays that loop.

Per device, each programme's FIRST cycle by start time (``--seeds N``: first N)
is a seed, labelled by hand: all seeds are stored and their envelopes built
before the replay, so every programme exists from the start. Every
later cycle, in start-time order, is matched as a complete cycle
(``in_progress=False``, the cycle-end match) and at 50% of its duration
(``in_progress=True``) against the store built so far, scored against its stored
label, then stored with the label its arm gives it (the labelled profile's
envelope is rebuilt, as the manager does at cycle end):

  oracle  its true label: the world eval.py measures, for reference.
  gate    the label gate's winner, else unlabelled: the user never answers a
          review request.
  review  gate, plus a refused cycle whose ``label_confidence`` reaches
          ``learning_confidence`` is labelled truthfully: the user answers every
          review request the 0.5.8 rule raised for a refused gate (register
          item 433), with no review budget.
  shipped the REAL learning pass in the loop: the cycle is stored with the gate's
          label, ``LearningManager.process_cycle_end`` runs on it as the manager
          calls it (review budget, warm-up and auto-label included), and every
          request it raises is answered truthfully through
          ``async_submit_cycle_feedback``.
  shipped_p50  the same, but each raised request is answered with probability
          0.5 (``--answer-seed``, fixed per device); an unanswered one stays
          waiting and spends its programme's budget.

``--live-commit`` (shipped arms): the expected duration the pass receives is the
manager's, which depends on what the live matcher showed when the cycle ended;
each cycle is first replayed live (``playground.simulate_cycle_detail``, the
switching rules included) against the store built so far. Without it the pass
gets the profile's ``avg_duration`` (else the cycle's length), as if every cycle
had committed live (register item 581). Rows add ``live`` (the programme shown
at the end, None if none was committed). Several times slower.

Each row: ``ok`` (complete-cycle top-1 == truth), ``ok50`` (top-1 at 50%),
``lab`` (the label stored, None = unlabelled), ``truth``, ``reason`` (the gate's
reason), and the complete match's ``best`` / ``lc`` (label_confidence) / ``mg``
(margin); the shipped arms add ``q`` (a review request was raised) and ``ans``
(it was answered). The summary reports per device, per device type and in total:
top-1 at the end and at 50%, the share of cycles labelled, how many labels are
wrong, and for the shipped arms the questions raised and answered.

Devices: observed cycles (``past_cycles``) only, so a store package (a download,
not a chronology) is never replayed; at least 10 labelled traced cycles and 2
programmes; clone files dropped as in eval.py. **Twin entries are excluded**
(``eval.twin_entries``): two config entries on one plug record the same runs
under two label sets (the maintainer's washer ``01KBWSV8``/``01KXGA3C``, the
dishwasher ``01KX67PQ``/``01KDMTAA``), so replaying both counts each physical run
twice and weights one household double; only the entry with the most labelled
traced cycles is kept.

Limits: the profile records (``avg_duration`` etc.) come from the export, i.e.
from the whole history, and only envelopes are rebuilt as cycles arrive; every
other field of a stored cycle (a golden pin, ``manual_duration``) travels with it
whatever label the arm gives it; the live 5-minute cadence, switching rules and
end detection are not replayed (use ``decisive_margin_eval.py`` /
``end_gate_eval.py``). A closed loop amplifies small changes: one refused cycle
labelled differently can move every later match of its device, so judge a change
on the paired flips and on more than one device, and re-check it with
``--seeds 2``. Runs the code of the tree it lives in. ``--config-override`` takes
eval.py's format (options / options_by_device / const).

``--compare`` pairs devices by path and rows by position (the same corpus and
seeds give the same sequence) and prints, per device, device type and arm, the
deltas of top-1 / top-1@50 / labelled / wrong labels with the paired flips
(fixed / broken) and McNemar's exact p. File names under ``user-Contributed/``
carry contributors' names, so output keys those devices by a hash of the path
(``eval.public_key``); the audit's legacy list format is read too.

Exit codes: 0 ok, 2 nothing to replay or to pair.
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from datetime import timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Iterable  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval as E  # noqa: E402

ARMS = ("oracle", "gate", "review")            # the default run
#: Arms that run the real learning pass; the share of raised requests answered.
ANSWER_SHARE = {"shipped": 1.0, "shipped_p50": 0.5}
ALL_ARMS = ARMS + tuple(ANSWER_SHARE)
MIN_CYCLES = 10         # labelled traced observed cycles a device needs
MIN_PROGRAMMES = 2
MIN_POINTS = 8           # readings a replayed cycle needs (eval.MIN_TRACE_POINTS)
HALF = 0.5               # the mid-cycle checkpoint
# _live_end's answer for a replay that kept more than one piece: live learns each
# piece with its own match, this loop has one learning step per cycle, so the arm
# stops there like a failed replay (PR #558 review).
LIVE_SPLIT = "split"
# Its answer for one kept piece whose length differs from the stored cycle's by more
# than PIECE_TOLERANCE_S (the Playground's "end timing changed" step): live stored
# that piece, not the exported trace, so the arm stops there too (PR #558 review).
LIVE_SHORT = "short"
# And for one kept piece of the stored length but another completion status (a
# higher Completion Minimum leaves it interrupted): live stored that status, not the
# export's, so the arm stops there too (PR #558 review).
LIVE_STATUS = "status"
PIECE_TOLERANCE_S = 60.0


# ------------------------------------------------------------------- pure parts

def device_type_of(dev: E.Device) -> str:
    """The device type the manager is built with (eval.entry_dicts' rule)."""
    data, opts = E.entry_dicts(dev, {})
    return str(opts.get("device_type", data.get("device_type")) or "washing_machine")


def replay_cycles(dev: E.Device) -> list[dict]:
    """Labelled observed cycles with a usable trace."""
    return [c for c in (dev.data.get("past_cycles") or [])
            if isinstance(c, dict) and c.get("profile_name")
            and isinstance(c.get("power_data"), list) and len(c["power_data"]) >= MIN_POINTS]


def select_devices(devs: Iterable[E.Device], twins: dict[str, Any],
                   device_types: set[str] | None = None,
                   export: str | None = None) -> list[E.Device]:
    """Devices to replay: observed, enough cycles and programmes, no twin entry."""
    out = []
    for d in devs:
        if d.path.startswith("store/") or d.path in twins:
            continue
        if export and export not in d.path:
            continue
        if device_types and device_type_of(d) not in device_types:
            continue
        # The cycles the replay will use: a device of short traces only would
        # otherwise pass here and report empty rows as a successful run.
        pcs = replay_cycles(d)
        if len(pcs) >= MIN_CYCLES and len({c["profile_name"] for c in pcs}) >= MIN_PROGRAMMES:
            out.append(d)
    return out


def start_ts(c: dict) -> float:
    """Start time (epoch s) for ordering; 0 when unparseable."""
    from custom_components.ha_washdata.profile_store import _parse_start_dt  # noqa: PLC0415
    p = _parse_start_dt(c.get("start_time"))
    if p is None:
        return 0.0
    # A naive stamp (older stores) is UTC, as the Playground reads it; .timestamp()
    # would take it as the machine's local time and reorder it against aware ones.
    return (p if p.tzinfo else p.replace(tzinfo=timezone.utc)).timestamp()


def split_seeds(cycles: list[dict], key: Callable[[dict], float] = start_ts,
                per_programme: int = 1) -> tuple[list[dict], list[dict]]:
    """(seeds, sequence): each programme's first ``per_programme`` cycles by ``key``,
    then the rest in order.

    Stable, so cycles with the same start keep their stored order.
    """
    seen: dict[str, int] = {}
    seeds: list[dict] = []
    seq: list[dict] = []
    for c in sorted(cycles, key=key):
        name = c["profile_name"]
        (seq if seen.get(name, 0) >= per_programme else seeds).append(c)
        seen[name] = seen.get(name, 0) + 1
    return seeds, seq


def arm_label(arm: str, verdict: str | None, best: str | None, conf: float,
              floor: float, truth: str) -> str | None:
    """The label the arm stores for a cycle (None = unlabelled)."""
    if arm == "oracle":
        return truth
    if verdict:
        return verdict
    if arm == "review" and best and conf >= floor:
        return truth
    return None


def answer_rng(seed: int, path: str) -> random.Random:
    """The simulated user's coin for one device: fixed by seed and path, so every
    process and every rerun answers the same requests."""
    return random.Random(f"{seed}:{path}")


def user_answers(arm: str, rng: random.Random) -> bool:
    """Does the user answer a request the shipped arm ``arm`` raised?"""
    share = ANSWER_SHARE[arm]
    return share >= 1.0 or rng.random() < share


def review_answer(detected: str | None, truth: str) -> tuple[bool, str | None]:
    """The truthful answer, as ``async_submit_cycle_feedback`` arguments:
    (user_confirmed, corrected_profile)."""
    return (True, None) if detected == truth else (False, truth)


def tally(rows: list[dict]) -> dict[str, int]:
    """Counts behind every summary figure (``q`` / ``ans`` only for rows that carry them)."""
    t = {
        "n": len(rows),
        "ok": sum(1 for r in rows if r["ok"]),
        "ok50": sum(1 for r in rows if r["ok50"]),
        "lab": sum(1 for r in rows if r["lab"]),
        "wrong": sum(1 for r in rows if r["lab"] and r["lab"] != r["truth"]),
    }
    if any("q" in r for r in rows):
        t["q"] = sum(1 for r in rows if r.get("q"))
        t["ans"] = sum(1 for r in rows if r.get("ans"))
    if any(r.get("live_error") for r in rows):
        t["live_error"] = sum(1 for r in rows if r.get("live_error"))
    if any(r.get("no_end") for r in rows):
        t["no_end"] = sum(1 for r in rows if r.get("no_end"))
    return t


def _add(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: a.get(k, 0) + b.get(k, 0) for k in set(a) | set(b)}


def _pct(num: float, den: float) -> float:
    return 100.0 * num / den if den else 0.0


def fmt_tally(t: dict[str, int]) -> str:
    n = t.get("n", 0)
    return (f"n {n} top1 {_pct(t.get('ok', 0), n):.1f}% top1@50 {_pct(t.get('ok50', 0), n):.1f}% "
            f"labelled {_pct(t.get('lab', 0), n):.1f}% wrong-labels {t.get('wrong', 0)} "
            f"({_pct(t.get('wrong', 0), t.get('lab', 0)):.1f}% of labels)"
            + (f" questions {t['q']} answered {t.get('ans', 0)}" if "q" in t else "")
            + (f" live replay errors {t['live_error']}" if t.get("live_error") else "")
            + (f" replays with no kept end {t['no_end']}" if t.get("no_end") else ""))


def load_doc(path: str | Path) -> dict:
    """A result file, also the audit's legacy ``[[path, seeds, {arm: rows}], ...]``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {"meta": {}, "devices": [
            {"path": E.public_key(p), "dev": "?", "seeds": s, "arms": arms} for p, s, arms in raw]}
    return raw


def summarize(doc: dict, out: Callable[[str], Any] = print) -> None:
    by_type: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    tot: dict[str, dict[str, int]] = defaultdict(dict)
    for d in doc["devices"]:
        line = [d["path"][:50], d.get("dev", "?"), f"seeds {d.get('seeds')}"]
        for arm, rows in d["arms"].items():
            t = tally(rows)
            line.append(f"{arm} {t['ok']}/{t['n']} @50 {t['ok50']} lab {t['lab']} wrong {t['wrong']}"
                        + (f" q {t['q']}" if "q" in t else "")
                        + (" incomplete (live replay failed, split or shortened)" if t.get("live_error") else ""))
            if t.get("live_error"):
                # Its learning stopped at the failure: kept in the JSON, left out of
                # the rates (PR #558 review).
                continue
            by_type[(d.get("dev", "?"), arm)] = _add(by_type[(d.get("dev", "?"), arm)], t)
            tot[arm] = _add(tot[arm], t)
        out(" | ".join(line))
    for (dtype, arm), t in sorted(by_type.items()):
        out(f"{dtype} {arm}: {fmt_tally(t)}")
    for arm, t in tot.items():
        out(f"TOTAL {arm}: {fmt_tally(t)}")


def compare_docs(before: dict, after: dict, out: Callable[[str], Any] = print) -> int:
    """Paired per-device deltas; 2 when no device/arm pairs."""
    bdev = {d["path"]: d for d in before["devices"]}
    pairs = 0
    agg: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    for d in after["devices"]:
        b = bdev.get(d["path"])
        if b is None:
            continue
        for arm, rows in d["arms"].items():
            brows = b["arms"].get(arm)
            if brows is None:
                continue
            if [r["truth"] for r in brows] != [r["truth"] for r in rows]:
                out(f"{d['path'][:50]} {arm}: sequences differ, not paired")
                continue
            if any(r.get("live_error") for r in (*brows, *rows)):
                # Even on the last cycle: its lab=None is no label change (PR #558 review).
                out(f"{d['path'][:50]} {arm}: a live replay failed, not paired")
                continue
            pairs += 1
            tb, ta = tally(brows), tally(rows)
            delta = {k: ta[k] - tb.get(k, 0) for k in ta}
            delta.update(
                n=ta["n"],
                fixed=sum(1 for x, y in zip(brows, rows) if not x["ok"] and y["ok"]),
                broken=sum(1 for x, y in zip(brows, rows) if x["ok"] and not y["ok"]),
                fixed50=sum(1 for x, y in zip(brows, rows) if not x["ok50"] and y["ok50"]),
                broken50=sum(1 for x, y in zip(brows, rows) if x["ok50"] and not y["ok50"]),
            )
            for key in ((d.get("dev", "?"), arm), ("TOTAL", arm)):
                agg[key] = _add(agg[key], delta)
            out(f"{d['path'][:50]} {d.get('dev', '?')} {arm}: " + _fmt_delta(delta))
    for (dtype, arm), dl in sorted(agg.items(), key=lambda kv: (kv[0][0] == "TOTAL", kv[0])):
        out(f"{dtype} {arm}: " + _fmt_delta(dl))
    return 0 if pairs else 2


def _fmt_delta(d: dict[str, int]) -> str:
    """Deltas with the paired flips (fixed / broken) and McNemar's exact p."""
    n = d.get("n", 0)
    fx, br, fx50, br50 = (d.get(k, 0) for k in ("fixed", "broken", "fixed50", "broken50"))
    return (f"n {n} top1 {_pct(d.get('ok', 0), n):+.1f}pp (+{fx} -{br} p={E.mcnemar_p(fx, br):.2f}) "
            f"@50 {_pct(d.get('ok50', 0), n):+.1f}pp (+{fx50} -{br50} p={E.mcnemar_p(fx50, br50):.2f}) "
            f"labelled {d.get('lab', 0):+d} wrong {d.get('wrong', 0):+d}"
            + (f" questions {d['q']:+d}" if "q" in d else ""))


# --------------------------------------------------------------------- replay

def _learning_pass(mgr: Any) -> Any:
    """The manager's own LearningManager, made runnable without a running HA: the
    entry it reads options from is the eval entry, its background jobs (store
    saves, suggestion scans) are dropped, and its dispatcher signal goes nowhere.

    Except the envelope rebuild an auto-label schedules: the next match reads that
    envelope, so it is kept (without its store write) and ``_shipped_step`` awaits
    it before the next cycle, as the manager's loop would have run it by then."""
    lm = mgr.learning_manager
    lm.hass.config_entries.async_get_entry.return_value = mgr.config_entry
    lm.hass.data = {}
    pending: list[Any] = []

    async def _rebuild_only(profile_name: str) -> None:
        await lm._async_rebuild_profile_envelope(profile_name)  # noqa: SLF001

    def _spawn(coro: Any) -> None:
        if getattr(coro, "cr_code", None) is _rebuild_only.__code__:
            pending.append(coro)
        else:
            coro.close()

    lm._async_rebuild_and_save_profile = _rebuild_only  # noqa: SLF001
    lm._spawn_fn = _spawn  # noqa: SLF001
    lm._eval_pending_rebuilds = pending  # noqa: SLF001
    return lm


async def _run_pending_rebuilds(lm: Any) -> None:
    """The envelope rebuilds the cycle-end pass scheduled, in order."""
    pending = getattr(lm, "_eval_pending_rebuilds", None) or []
    while pending:
        await pending.pop(0)


async def _shipped_step(lm: Any, st: Any, data: dict, c2: dict, idx: int, res: Any,
                        verdict: str | None, conf: float, dur: float, truth: str,
                        arm: str, rng: random.Random,
                        live: tuple[str | None, float | None] | None = None,
                        ) -> tuple[str | None, bool, bool]:
    """One cycle end as the manager runs it: stored with the gate's label (its
    envelope rebuilt), then ``process_cycle_end`` with the manager's arguments
    (manager.py ``_async_cycle_end_steps``), then the user's answer, if any,
    through ``async_submit_cycle_feedback``. Returns (label, raised, answered).

    ``live`` (``--live-commit``) is what the live matcher showed when the cycle
    ended, ``(programme, its expected duration)`` or ``(None, None)``; with it the
    expected duration is the manager's own (``learning.review_expected_duration``),
    without it the profile's ``avg_duration``, else the cycle's length."""
    if not c2.get("id"):
        c2["id"] = f"closed-loop-{idx}"
    for key in ("label_source", "auto_labeled", "original_auto_label"):
        c2.pop(key, None)     # the export's provenance: a hand label would skip the pass
    if verdict:
        c2["profile_name"] = verdict
        c2["label_source"] = "auto_match"
    else:
        c2.pop("profile_name", None)
    data["past_cycles"].append(c2)
    if verdict:
        await st.async_rebuild_envelope(verdict)
    detected = verdict or res.best_profile
    profiles = st.get_profiles()
    if live is None:
        expected = (profiles.get(detected) or {}).get("avg_duration") if detected else None
        expected = expected or dur
    else:
        from custom_components.ha_washdata.learning import review_expected_duration  # noqa: PLC0415
        # manager._async_cycle_end_steps: a cycle never committed live (or reverted)
        # shows the complete-cycle winner at the 0.15 display floor, and the pass
        # asks about the label, else that winner, else the programme shown.
        program, live_expected = live
        if not program:
            live_expected = None
            program = (res.best_profile if res.best_profile
                       and float(res.confidence or 0.0) >= 0.15 else "detecting...")
        detected = detected or program
        expected = review_expected_duration(detected, program, live_expected, profiles, res)
    lm.process_cycle_end(c2, detected_profile=detected, confidence=conf,
                         predicted_duration=expected, match_result=res,
                         label_allowed=bool(verdict))
    await _run_pending_rebuilds(lm)
    raised = c2["id"] in st.get_pending_feedback()
    answered = raised and user_answers(arm, rng)
    if answered:
        confirmed, corrected = review_answer(detected, truth)
        await lm.async_submit_cycle_feedback(c2["id"], confirmed, corrected_profile=corrected)
    return c2.get("profile_name"), raised, answered


def _no_match() -> Any:
    from custom_components.ha_washdata.profile_store import MatchResult  # noqa: PLC0415

    return MatchResult(best_profile=None, confidence=0.0, expected_duration=0.0,
                       matched_phase=None, candidates=[], is_ambiguous=False,
                       ambiguity_margin=0.0)


def _live_end(
    st: Any, mgr: Any, cycle: dict
) -> tuple[str | None, float | None] | bool | str | None:
    """What the live matcher showed when ``cycle`` ended: the Playground replay (the
    real detector, matcher and ``match_rules``) against the store built so far.
    ``(programme, its expected duration)``, ``(None, None)`` if none was committed,
    None if the replay failed (counted apart, not as no commit: PR #558 review).
    False if the replay kept no end: live stored no cycle, so nothing is learned
    from it (PR #558 review); the last match it names belongs to a discarded
    piece. ``LIVE_SPLIT`` if it kept more than one piece, ``LIVE_SHORT`` if it kept
    one of another length than the stored cycle's, ``LIVE_STATUS`` if it kept one of
    another completion status."""
    from custom_components.ha_washdata import playground  # noqa: PLC0415

    opts = {**mgr.config_entry.data, **mgr.config_entry.options}
    sim = playground.simulate_cycle_detail(cycle, mgr.detector.config, None, st, opts,
                                           price=None, compute_series=False)
    if not isinstance(sim, dict) or sim.get("error"):
        return None
    outcome = sim.get("outcome") or {}
    if outcome.get("aborted"):
        return None  # stopped on an error part way: a failure, not a live result
    if not outcome.get("detected"):
        return False
    try:
        pieces = int(outcome.get("detected_count") or 1)
    except (TypeError, ValueError):
        pieces = 1
    if pieces > 1:
        return LIVE_SPLIT
    # Each on its own: an unreadable stored length cleared the kept piece's too,
    # so a short piece went uncaught (PR #558 review).
    kept_s = _length_s(outcome.get("final_duration_s"))
    stored_s = _length_s(cycle.get("duration"))
    if stored_s <= 0:
        # No stored length: the trace's own span stands in, so a short piece is
        # still caught and the arm does not learn the whole export (PR #558 review).
        stored_s = _trace_span_s(cycle)
    if kept_s > 0 and stored_s > 0 and abs(kept_s - stored_s) > PIECE_TOLERANCE_S:
        return LIVE_SHORT
    kept_status = outcome.get("status")
    if kept_status and kept_status != (cycle.get("status") or "completed"):
        return LIVE_STATUS
    name = outcome.get("matched_profile")
    return (name, outcome.get("expected_s")) if name else (None, None)


def _length_s(value: Any) -> float:
    """``value`` as seconds; 0.0 (missing) when unreadable or not finite: inf made
    every piece "another length" and NaN skipped the span stand-in (PR #558
    review)."""
    try:
        out = float(value or 0.0)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return out if math.isfinite(out) else 0.0


def _trace_span_s(cycle: dict) -> float:
    """Seconds between the first and last reading of ``cycle``'s trace; 0.0 when
    it has fewer than two readable ones."""
    try:
        pts = E.query_points(cycle)
    except Exception:  # noqa: BLE001
        return 0.0
    if len(pts) < 2:
        return 0.0
    try:
        return max(0.0, float(pts[-1][0]) - float(pts[0][0]))
    except (TypeError, ValueError, IndexError):
        return 0.0


async def run_arm(dev: E.Device, arm: str, seq: list[dict], seeds: list[dict],
                  override: dict, answer_seed: int = 0,
                  live_commit: bool = False) -> tuple[str, list[dict]]:
    from custom_components.ha_washdata import match_rules  # noqa: PLC0415
    data = E.base_data(dev)
    data["past_cycles"] = []
    data["envelopes"] = {}
    # The export's own review queue and answers would spend the replay's budget.
    data["pending_feedback"] = {}
    data["feedback_history"] = {}
    st, mgr = E.fresh_store(dev, data, override)
    floor = float(mgr._learning_confidence or 0.0)  # noqa: SLF001
    lm = _learning_pass(mgr) if arm in ANSWER_SHARE else None
    rng = answer_rng(answer_seed, dev.path)
    data["past_cycles"].extend(seeds)
    for name in list(data["profiles"]):
        await st.async_rebuild_envelope(name)
    rows = []
    for idx, c in enumerate(seq):
        pts = E.query_points(c)
        dur = E.cycle_duration(c, pts)
        # The manager's complete-cycle match input (finished stalls and user pauses
        # cut out, fewer than 10 readings: no final match at all, so no winner).
        final = match_rules.final_match_input(
            {"power_data": [list(p) for p in pts], "duration": dur,
             "halt_spans": c.get("halt_spans")}
        )
        if final is None:
            res = _no_match()
        else:
            res = await st.async_match_profile(final[0], final[1], in_progress=False)
        half = [p for p in pts if p[0] <= pts[0][0] + HALF * dur]
        res50 = (await st.async_match_profile([list(p) for p in half], half[-1][0] - half[0][0],
                                              in_progress=True)
                 if len(half) >= E.MIN_PREFIX_POINTS else None)
        truth = c["profile_name"]
        verdict, reason = match_rules.cycle_end_label_verdict(res, floor, st.get_profiles())
        conf = float(getattr(res, "label_confidence", 0.0) or 0.0)
        c2 = dict(c)
        extra: dict[str, bool] = {}
        if lm is not None:
            live = _live_end(st, mgr, c) if live_commit else None
            if live_commit and (live is None or live in (LIVE_SPLIT, LIVE_SHORT, LIVE_STATUS)):
                # A failed replay: stop the arm here, marked, so no later row rests
                # on a learning step no live run took (PR #558 review). Compare
                # refuses to pair arms of different lengths. A split one too: live
                # learned its pieces, not the whole trace (PR #558 review), and one
                # shortened piece likewise (PR #558 review).
                rows.append({"ok": res.best_profile == truth, "ok50": bool(
                    res50 and res50.best_profile == truth), "lab": None, "truth": truth,
                    "reason": reason, "best": res.best_profile, "lc": round(conf, 4),
                    "mg": round(float(res.ambiguity_margin or 0.0), 4),
                    "q": False, "ans": False, "live_error": True,
                    **({"split": True} if live == LIVE_SPLIT else {}),
                    **({"short_piece": True} if live == LIVE_SHORT else {}),
                    **({"status_differs": True} if live == LIVE_STATUS else {})})
                break
            if live is False:
                # No kept end: live stored nothing here, so no learning step runs
                # and no later row rests on this cycle (PR #558 review).
                rows.append({"ok": res.best_profile == truth, "ok50": bool(
                    res50 and res50.best_profile == truth), "lab": None, "truth": truth,
                    "reason": reason, "best": res.best_profile, "lc": round(conf, 4),
                    "mg": round(float(res.ambiguity_margin or 0.0), 4),
                    "q": False, "ans": False, "no_end": True})
                continue
            lab, raised, answered = await _shipped_step(
                lm, st, data, c2, idx, res, verdict, conf, dur, truth, arm, rng, live=live)
            extra = {"q": raised, "ans": answered}
            if live is not None:
                extra["live"] = live[0]
        else:
            lab = arm_label(arm, verdict, res.best_profile, conf, floor, truth)
            if lab:
                c2["profile_name"] = lab
            else:
                c2.pop("profile_name", None)
            data["past_cycles"].append(c2)
            if lab:
                await st.async_rebuild_envelope(lab)
        rows.append({"ok": res.best_profile == truth,
                     "ok50": bool(res50 and res50.best_profile == truth),
                     "lab": lab, "truth": truth, "reason": reason,
                     "best": res.best_profile, "lc": round(conf, 4),
                     "mg": round(float(res.ambiguity_margin or 0.0), 4), **extra})
    return mgr.device_type, rows


_W: dict[str, Any] = {}


def _init(root: str, override: dict, seeds: int = 1, answer_seed: int = 0,
          live_commit: bool = False) -> None:
    _W.update(root=Path(root), override=override, seeds=seeds, answer_seed=answer_seed,
              live_commit=live_commit)
    E._quiet_logs()  # noqa: SLF001
    if override.get("const") and not _W.get("cm"):
        cm = E.const_overrides(override["const"])
        cm.__enter__()  # held for the worker's lifetime
        _W["cm"] = cm


def _job(args: tuple[str, str]) -> tuple[str, str, int, str, list[dict]]:
    path, arm = args
    dev = E.load_device(_W["root"], path)
    assert dev is not None, path
    seeds, seq = split_seeds(replay_cycles(dev), per_programme=_W.get("seeds", 1))
    dtype, rows = E.run_coro(run_arm(dev, arm, seq, seeds, _W["override"], _W.get("answer_seed", 0),
                                     _W.get("live_commit", False)))
    return path, arm, len(seeds), dtype, rows


def run(corpus: Path, arms: list[str], jobs: int, override: dict,
        device_types: set[str] | None, export: str | None, seeds: int = 1,
        answer_seed: int = 0, live_commit: bool = False) -> dict:
    devs, _ = E.load_corpus(corpus)
    twins = E.twin_entries([d for d in devs if not d.path.startswith("store/")])
    picked = select_devices(devs, twins, device_types, export)
    work = [(d.path, a) for d in picked for a in arms]
    if not work:
        return {"meta": {}, "devices": []}
    if jobs <= 1:
        _init(str(corpus), override, seeds, answer_seed, live_commit)
        try:
            results = [_job(w) for w in work]
        finally:
            cm = _W.pop("cm", None)
            if cm is not None:
                cm.__exit__(None, None, None)
    else:
        with ProcessPoolExecutor(jobs, initializer=_init,
                                 initargs=(str(corpus), override, seeds, answer_seed,
                                           live_commit)) as ex:
            results = list(ex.map(_job, work))
    by_path: dict[str, dict] = {}
    for path, arm, nseed, dtype, rows in results:
        d = by_path.setdefault(path, {"path": E.public_key(path), "dev": dtype,
                                      "seeds": nseed, "arms": {}})
        d["arms"][arm] = rows
    return {
        "meta": {"rev": E._git_rev(), "code_sha": E.code_sha(), "arms": arms,  # noqa: SLF001
                 "override": override, "seeds_per_programme": seeds, "answer_seed": answer_seed,
                 "live_commit": live_commit,
                 "twins_excluded": sorted(E.public_key(p) for p in twins)},
        "devices": [by_path[d.path] for d in picked if d.path in by_path],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", type=Path, default=E.REPO / "cycle_data")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--device-types", default="", help="comma-separated, e.g. washing_machine,dryer")
    ap.add_argument("--export", default="", help="only exports whose path contains this")
    ap.add_argument("--json", type=Path, help="write the rows here")
    ap.add_argument("--seeds", type=int, default=1, help="hand-labelled first runs per programme")
    ap.add_argument("--answer-seed", type=int, default=0,
                    help="which requests shipped_p50's user answers (fixed per device)")
    ap.add_argument("--config-override", default=None, help="eval.py's override (JSON or @file)")
    ap.add_argument("--live-commit", action="store_true",
                    help="shipped arms: replay each cycle live (Playground) for the manager's "
                         "expected duration (slow)")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    a = ap.parse_args(argv)
    if a.compare:
        return compare_docs(load_doc(a.compare[0]), load_doc(a.compare[1]))
    arms = [x for x in a.arms.split(",") if x]
    bad = set(arms) - set(ALL_ARMS)
    if bad:
        ap.error(f"unknown arm(s): {', '.join(sorted(bad))}")
    types = {x for x in a.device_types.split(",") if x} or None
    doc = run(a.corpus, arms, a.jobs, E.parse_override(a.config_override), types, a.export or None,
              max(1, a.seeds), a.answer_seed, a.live_commit)
    if not doc["devices"]:
        print("nothing to replay", file=sys.stderr)
        return 2
    if a.json:
        a.json.write_text(json.dumps(doc), encoding="utf-8")
    summarize(doc)
    if not measured_any(doc):
        # Every arm stopped at a failed live replay: reported and kept in the JSON,
        # but no measurement (PR #558 review).
        print("no requested arm completed", file=sys.stderr)
        return 1
    return 0


def measured_any(doc: dict) -> bool:
    """Whether some device's arm completed (no ``live_error`` row): the runs the
    summary's rates count."""
    return any(
        rows and not any(r.get("live_error") for r in rows)
        for d in doc.get("devices") or []
        for rows in (d.get("arms") or {}).values()
    )


if __name__ == "__main__":
    raise SystemExit(main())
