#!/usr/bin/env python3
# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Iterate "Apply all" on every corpus device: fixed point, oscillation or ladder? (audit F10)

    python3 devtools/suggestion_loop_eval.py [--rounds 5] [--jobs N] [--device SUBSTR]
                                             [--legacy sampling_interval|completion_min|confidence]
                                             [--json FILE]

A suggestion is a feedback loop: the setting it proposes changes how the next cycles
are detected, and those cycles are the evidence for the next proposal. A formula that
looks right on one snapshot of history can still walk a setting without bound once its
own output is fed back (audit SUGGEST-16: three such ratchets shipped until 0.5.8, none
visible to a unit test because no test re-recorded history under the applied values).
This harness closes that loop on the real corpus.

**One round** (per device, all production code, nothing re-implemented):

1. ``WashDataManager`` is built from the device's entry data and CURRENT options (the
   same construction ``devtools/eval.py`` uses, so ``build_detector_config``, the
   matcher's ratios/DTW/energy mode and the LearningManager come out exactly as the
   manager resolves them - never a partial config).
2. Every stored cycle that ended on its own is **re-detected** under that config: its
   trace goes through the Playground replay (real ``CycleDetector`` + real Stage 1-5
   matcher + emulated watchdog keepalives and ghost suppressor, ``playground._DetailSim``,
   with a quiet tail long enough for a dishwasher's end waits: :func:`run_tail`). What
   the detector emits passes the manager's ghost / dishwasher pump-out discard
   (``ghost_rules``, the previous end carried across stored cycles) and
   ``ProfileStore._add_cycle_data`` (the production normaliser: trim, sampling interval,
   signature, energy) and replaces the stored cycle.
3. The update-cadence model behind the operational pass is rebuilt from the
   re-detected cycles that ended on their own: one summary per cycle, the median
   over the last ``CADENCE_RECENT_CYCLES`` (``LearningManager.cadence``).
4. Every suggestion pass runs in cycle-end order (operational, standby floor, start
   threshold, model, detection, batch) through ``LearningManager._apply_suggestions_and_notify`` - the
   noise gates, the post-apply cooldown, locks, ``reconcile_suggestions``.
   First with the cooldown still active (anything non-corrective stored then is a
   cooldown leak), then once it has expired.
5. "Apply all" exactly as ``ws_apply_suggestions``: ``ws_api._visible_suggestions``
   (the one filter behind the Settings list, muted and unchanged keys dropped), int
   coercion, cooldown stamped on the lifetime odometer, suggestions cleared, values
   layered onto the options.

**Unmatched arm** (register item 638; ``--no-unmatched`` skips it): once the loop has
stopped, every replayable cycle is replayed again with nothing to match (no profile,
no matcher: a new programme, a first run, an ambiguous match), under the export's
options and under the last round's, and the run fails when the latter splits,
stores as interrupted or force-stops (``--idle-hold``: a kept tail at or above its
stop) a cycle the former did not, or cannot replay one the former measured. The
rounds above match in-sample, so they could not see that Apply all split dishwasher
drying (audit 2026-11-16: 1 -> 6 of 27 cycles on one device, 0 splits reported). A
replayable cycle it cannot measure (fewer than ``MIN_ACTIVE_READINGS`` real readings
above the recorded stop threshold, too few left after the reading throttle to
replay, or a replay that aborted on an error) is listed as skipped with its reason,
never counted as a pass.

A cycle is replayable (here and in the rounds) when it ended on its own or was
stored interrupted and holds ``MIN_READINGS`` real readings: keepalive rows do not
count.

Repeat until Apply all changes nothing (a fixed point) or ``--rounds`` applies. Round 0
starts from the export's own options with no pending suggestions, no cooldown and no
locks (a muted key would hide its own ladder; ``--keep-locks`` keeps the export's).

**Held fixed** (cannot be re-derived from an export): the raw power traces. A stored
trace stops where its cycle ended (trimmed at the stop threshold it was recorded under
unless the end kept its tail) and the replay appends a synthetic 0 W tail, so a stop
threshold moving below the level the appliance really idles at is not judged by the
replay itself: ``idle_above_stop`` counts the cycles whose kept tail sits at or above
the new threshold, and ``--idle-hold`` replays those as never ending (force-ended, the
#458 outcome) instead. Also fixed: profiles, envelopes and the match pool
(rebuilt once with the current code; matching is in-sample, which flatters confidence);
labels (``profile_name`` / ``label_source`` / ``match_confidence`` carried from the
source to its longest re-detected fragment, other fragments unlabelled); cycles that
did not end on their own (force- or user-stopped: the replay cannot reproduce the
human or the 6 h watchdog, and they are the standby-floor evidence) and untraced
cycles; the wall-clock position of every cycle. Each stored cycle is replayed on its
own, so a back-to-back merge across two stored cycles is not observable here (use
``min_off_gap_eval.py``). The manager's reading throttle (``sampling_interval``) is
emulated on the trace only when the option rises above the value the trace was
recorded at (re-throttling at the recorded value is idempotent; a lower value cannot
restore dropped readings).

**Classification** per (device, setting), from the value after each apply:
``stable`` never changed; ``converged`` stopped changing before the last evaluated
round (reversals and returns to an earlier value are counted on the way); ``ladder``
still changing at the end after >= 3 applies in one direction; ``oscillates`` still
changing after a direction reversal or a return to an earlier value; ``unsettled``
still changing otherwise (too few rounds to tell). A loop can also stop because it
has eaten its own evidence: ``erased`` lists the labelled cycles stored completed
under the export's options that the fixed point's options turn interrupted,
force-stopped or unstored, which every pass then ignores (the SUGGEST-03 ratchet:
Completion Minimum turned the shortest programme interrupted, so the next value rose
again). That is a failure too, and so is ``fragmented`` (still completed, plus an
extra record: register item 455b, a start threshold under the post-end draw) and an
``idle_above_stop`` count that rises (455a, a stop threshold under the draw kept tails
show after the end). ``delayed`` lists the labelled cycles whose end is detected more
than ``DELAY_REPORT_S`` later at the fixed point, from the per-cycle end lag (detected
end minus the source's last reading at or above the recorded stop threshold; its
median per device is ``lag_median_s``). Only reported: a later end is a cost, not lost
evidence. A Smart Termination count is no proxy for it - lowering ``off_delay`` lets
the progress-shortened fallback timeout end a washer before the Smart debounce
(>= 180 s of quiet) can, so Smart Terminations drop while every end gets earlier
(455c).

**Revert check** (``--legacy``): re-enables a suggestion removed in 0.5.8 with its old
logic copied verbatim from ``c006c92~1:custom_components/ha_washdata/suggestion_engine.py``
(the keys are re-admitted to the visible set; the old reconcile Rules 3a-6 are not):
``sampling_interval`` (SUGGEST-04, the median stored interval, read back through the
throttle it sets), ``completion_min`` (SUGGEST-03, half the p05 clean duration with
interrupted cycles excluded and no cap) and ``confidence`` (SUGGEST-01, the learning /
auto-label / match thresholds from percentiles of auto-labels; history is relabelled
each round by the thresholds in force, as ``ladder_sim.py`` did). Measured: the old
Sampling Interval is a ladder (the #427 AEG washer: 2 -> 7 -> 11.1 -> 15 -> 18.2 -> 22
-> 25.3 s, dragging the watchdog and match interval with it); the old Completion
Minimum climbs 900 -> 2294 -> 4071 -> 4322 s on a contributed dishwasher and stops
only once it has erased its shortest programme (two "Quick wash" and a "Rinse" stored
interrupted); the confidence thresholds drop once (auto-label 0.9 -> 0.69, match 0.4 ->
0.68 from the shipped defaults) and hold - a wrong target, not a loop, whose cost is in
label routing, which a detection replay does not score.

Runtime: ~1-10 s of CPU per replayed cycle per round, most of it the matcher. A
device's rounds are sequential, the replays inside a round are not: they are spread
over ``--jobs`` processes, and a matcher call whose inputs are byte-identical to an
earlier one (a pure function) is answered from a per-process memo. Serial and
parallel runs give identical results.

Exit codes: 0 every setting stable/converged, 1 a ladder / oscillation / unsettled
setting, erased or split evidence, a rising ``idle_above_stop``, a cooldown leak or a
muted key applied, 2 no corpus.
"""
from __future__ import annotations

import os

# Before NumPy is imported: one BLAS thread per worker (determinism + throughput).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import copy  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Iterator  # noqa: E402
from unittest.mock import MagicMock  # noqa: E402

import numpy as np  # noqa: E402
from homeassistant.util import dt as dt_util  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from custom_components.ha_washdata import analysis as analysis_mod  # noqa: E402
from custom_components.ha_washdata import ghost_rules, match_rules, playground, ws_api  # noqa: E402
from custom_components.ha_washdata.const import (  # noqa: E402
    CONF_AUTO_LABEL_CONFIDENCE,
    CORRECTION_KEYS,
    CADENCE_RESET_FROM_STATES,
    CONF_COMPLETION_MIN_SECONDS,
    CONF_LEARNING_CONFIDENCE,
    CONF_PROFILE_MATCH_THRESHOLD,
    CONF_SAMPLING_INTERVAL,
    DEFAULT_AUTO_LABEL_CONFIDENCE,
    DEVICE_TYPE_DISHWASHER,
    DEFAULT_LEARNING_CONFIDENCE,
    MIN_SUGGESTION_COOLDOWN_CYCLES,
    PROFILE_EVIDENCE_SOURCES,
    QUIET_PULSE_DEVICE_TYPES,
    QUIET_PULSE_MAX_S,
    STATE_ENDING,
    STATE_FINISHED,
    STATE_OFF,
    STATE_PAUSED,
    STATE_RUNNING,
    STATE_STARTING,
    EndGate,
    TerminationReason,
    resolve_sampling_interval_default,
)
from custom_components.ha_washdata.suggestion_engine import (  # noqa: E402
    OWNER_DETECTION,
    OWNER_MODEL,
    OWNER_OPERATIONAL,
    OWNER_STANDBY_FLOOR,
    OWNER_START_THRESHOLD,
    SuggestionEngine,
    _cycle_readings,
    detect_standby_above_stop,
    recorded_stop_changes,
    select_clean_cycles,
)
from custom_components.ha_washdata.profile_store import ProfileStore, shapes_profile  # noqa: E402
from custom_components.ha_washdata.signal_processing import integrate_cycle_wh  # noqa: E402
from custom_components.ha_washdata.time_utils import (  # noqa: E402
    SYNTHETIC_OFFSETS_KEY,
    offset_key,
    set_synthetic_offsets,
    synthetic_offset_keys,
)

_EVAL_PATH = REPO / "devtools" / "eval.py"
_spec = importlib.util.spec_from_file_location("wd_suggest_loop_eval_corpus", _EVAL_PATH)
ev = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ev  # dataclasses resolve their module through sys.modules
_spec.loader.exec_module(ev)

DEFAULT_ROUNDS = 5
#: A device needs this many re-detectable cycles: the batch and detection passes
#: both require 5 clean cycles before they propose anything.
MIN_REPLAYABLE = 5
#: A cycle is replayed when its trace holds this many real readings. Keepalive rows
#: (``synthetic_offsets``) do not count: the watchdog repeats the last value, which
#: says nothing new about the run (PR #529 review: nine real readings and a
#: keepalive passed here and failed the unmatched arm's real-reading count).
MIN_READINGS = 10
#: The unmatched arm's split check needs an active span to cover: this many real
#: readings above the recorded stop threshold, the first and last bounding it. A
#: replayable cycle with fewer is listed as skipped, never counted as a pass.
MIN_ACTIVE_READINGS = 2
#: The engine reads at most the last 200 stored cycles (the retention cap).
MAX_CYCLES = 200
#: The owner a report records for a reconcile cascade, which has none of its own
#: (``suggestion_engine.reconcile_suggestions``): provenance, not missing metadata.
CASCADE_OWNER = "cascade"
#: Per-device replay caps for a time-budgeted run (path substring -> most recent
#: cycles replayed). Empty for the CLI; the slow test sets it (see there).
CYCLE_CAPS: dict[str, int] = {}
#: Applies in one direction, still moving at the end, before a key is a ladder.
LADDER_MIN_APPLIES = 3
LEGACY_RULES = ("sampling_interval", "completion_min", "confidence")
_LEGACY_KEYS = {
    "sampling_interval": (CONF_SAMPLING_INTERVAL,),
    "completion_min": (),  # a key the shipped engine still suggests
    "confidence": (CONF_LEARNING_CONFIDENCE, CONF_AUTO_LABEL_CONFIDENCE, CONF_PROFILE_MATCH_THRESHOLD),
}
#: Carried from a stored cycle to its longest re-detected fragment.
_LABEL_FIELDS = (
    "profile_name", "label", "label_source", "match_confidence", "original_auto_label",
    "auto_labeled", "ml_review",
)
_AUTO_SOURCES = ("auto_match", "auto_label_post", "auto_label_service")
#: The replay's quiet tail is at least this long (see run_tail).
_TAIL_MIN_S = 7200.0
#: A labelled cycle whose end is detected this much later at the fixed point is reported.
DELAY_REPORT_S = 300.0
#: A kept tail must be at least this long to say where the appliance idles.
_POST_LEVEL_MIN_S = 60.0
_POST_LEVEL_MIN_SAMPLES = 3


def _source_files() -> list[Path]:
    """The code a run replays with: every integration module, this harness and the
    corpus loader it imports."""
    pkg = REPO / "custom_components" / "ha_washdata"
    return sorted({*pkg.rglob("*.py"), Path(__file__).resolve(), _EVAL_PATH.resolve()})


@functools.lru_cache(maxsize=1)
def source_fingerprint() -> str:
    """A digest of :func:`_source_files`: a relabel comparison pairs two runs of one
    implementation only (PR #558 review: a baseline kept from before a detector or
    suggestion change still paired with a later arm)."""
    h = hashlib.sha256()
    for f in _source_files():
        h.update(f.relative_to(REPO).as_posix().encode())
        h.update(b"\0")
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------- matcher memo

_MEMO: dict[tuple, Any] = {}
_MEMO_MAX = 20000
_MEMO_PATCHED: list[tuple[Any, Any]] = []
_MEMO_STATS = {"hit": 0, "miss": 0}


def _install_matcher_memo() -> None:
    """Share Stage 1-4 results between rounds: same inputs, same output.

    ``compute_matches_worker`` is pure NumPy, so a call whose power series, duration,
    candidate snapshots and matcher config are byte-identical returns the identical
    ranking. A setting that only moves the END of a cycle leaves every earlier match
    call identical, which is most of the replay cost after round 0. Patched on
    ``analysis`` and on every loaded integration module that bound it by name, so it
    holds whichever module the replay calls it through.
    """
    real = analysis_mod.compute_matches_worker
    if getattr(real, "_loop_eval_memo", False):
        return

    def memo(powers: Any, duration: Any, snapshots: Any, cfg: Any) -> Any:
        key = (
            hashlib.blake2b(np.asarray(powers, dtype=np.float64).tobytes(), digest_size=16).digest(),
            round(float(duration), 3),
            id(snapshots),
            hashlib.blake2b(repr(sorted((cfg or {}).items())).encode(), digest_size=12).digest(),
        )
        hit = _MEMO.get(key)
        if hit is None:
            if len(_MEMO) >= _MEMO_MAX:
                _MEMO.clear()  # bounded: a worker sees every device's matches
            _MEMO_STATS["miss"] += 1
            hit = (snapshots, real(powers, duration, snapshots, cfg))  # pin snapshots: id() stays valid
            _MEMO[key] = hit
        else:
            _MEMO_STATS["hit"] += 1
        return copy.deepcopy(hit[1])

    memo._loop_eval_memo = True  # type: ignore[attr-defined]
    for mod in list(sys.modules.values()):
        if getattr(mod, "__name__", "").startswith(ev.PKG_NAME) and getattr(
            mod, "compute_matches_worker", None
        ) is real:
            mod.compute_matches_worker = memo  # type: ignore[attr-defined]
            _MEMO_PATCHED.append((mod, real))


@contextlib.contextmanager
def _isolated() -> Iterator[None]:
    """Quiet logs and the matcher memo for one run, then leave the process as found.

    A test calls :func:`run` in-process: a logger left at CRITICAL or a patched
    ``compute_matches_worker`` would leak into every test after it.
    """
    loggers = [logging.getLogger(ev.PKG_NAME), logging.getLogger("homeassistant")]
    levels = [lg.level for lg in loggers]
    _quiet()
    try:
        yield
    finally:
        for lg, level in zip(loggers, levels):
            lg.setLevel(level)
        while _MEMO_PATCHED:
            mod, real = _MEMO_PATCHED.pop()
            if getattr(getattr(mod, "compute_matches_worker", None), "_loop_eval_memo", False):
                mod.compute_matches_worker = real  # type: ignore[attr-defined]
        _MEMO.clear()


def _memo_snapshot_builder(store: Any) -> None:
    """One candidate list per query grid for the whole run, not one per replay.

    ``_DetailSim`` re-grids the templates to each match's ``used_dt`` through
    ``store.build_match_snapshots`` and caches the result per sim only; with the store
    fixed the result is too, and sharing the list object is what lets the matcher
    memo key on it. The list is the one ``_grouped_snapshots`` returns unchanged.
    """
    real = store.build_match_snapshots
    cache: dict[float, Any] = {}

    def build_match_snapshots(used_dt: float) -> Any:
        key = round(float(used_dt), 2)
        if key not in cache:
            cache[key] = real(used_dt)
        return cache[key]

    store.build_match_snapshots = build_match_snapshots


# ------------------------------------------------------------------ legacy rules

def _legacy_suggestions(engine: SuggestionEngine, legacy: tuple[str, ...]) -> dict[str, Any]:
    """The removed suggestions, verbatim from c006c92~1 (suggestion_engine.py).

    Same inputs as ``generate_detection_suggestions``: the last 200 stored cycles,
    filtered by ``select_clean_cycles`` at the current stop threshold.
    """
    options = engine._entry_options()  # noqa: SLF001
    stop_thr = engine._current_stop_threshold(options)  # noqa: SLF001
    all_cycles = engine.profile_store.get_past_cycles()[-200:]
    clean, _excluded = select_clean_cycles(all_cycles, stop_threshold_w=stop_thr)
    out: dict[str, Any] = {}
    if len(clean) < 5:
        return out
    if "sampling_interval" in legacy:  # c006c92~1:1560-1586 (audit SUGGEST-04)
        vals = []
        for c in clean:
            try:
                si = float(c.get("sampling_interval") or 0.0)
            except (TypeError, ValueError):
                continue
            if si > 0:
                vals.append(si)
        if len(vals) >= 5:
            out[CONF_SAMPLING_INTERVAL] = {
                "value": round(float(np.median(vals)), 1), "reason": "legacy sampling_interval",
            }
    if "completion_min" in legacy:  # c006c92~1:1640-1667 (audit SUGGEST-03)
        durations = [
            float(c["duration"]) for c in clean
            if isinstance(c.get("duration"), (int, float))
            and not isinstance(c.get("duration"), bool) and float(c["duration"]) > 0
        ]
        if len(durations) >= 10:
            p05d = float(np.percentile(durations, 5))
            out[CONF_COMPLETION_MIN_SECONDS] = {
                "value": int(max(120, round(p05d * 0.5))), "reason": "legacy completion_min",
            }
    if "confidence" in legacy:  # c006c92~1:1683-1743 (audit SUGGEST-01)
        manual, auto_ok = [], []
        for c in clean:
            raw = c.get("match_confidence")
            if not isinstance(raw, (int, float)) or isinstance(raw, bool) or raw <= 0:
                continue
            src = c.get("label_source")
            if src == "manual":
                manual.append(float(raw))
            elif src in _AUTO_SOURCES and not c.get("original_auto_label"):
                auto_ok.append(float(raw))
        if len(manual) >= 10:
            out[CONF_LEARNING_CONFIDENCE] = {
                "value": round(min(max(float(np.percentile(manual, 5)), 0.3), 0.9), 2),
                "reason": "legacy learning_confidence",
            }
        if len(auto_ok) >= 15:
            out[CONF_AUTO_LABEL_CONFIDENCE] = {
                "value": round(min(max(float(np.percentile(auto_ok, 15)), 0.5), 0.98), 2),
                "reason": "legacy auto_label_confidence",
            }
            out[CONF_PROFILE_MATCH_THRESHOLD] = {
                "value": round(min(max(float(np.percentile(auto_ok, 10)), 0.3), 0.9), 2),
                "reason": "legacy profile_match_threshold",
            }
    return out


@contextlib.contextmanager
def legacy_patch(legacy: tuple[str, ...]) -> Iterator[None]:
    """Re-enable removed suggestions for the duration of a run (revert check)."""
    if not legacy:
        yield
        return
    orig_gen = SuggestionEngine.generate_detection_suggestions
    orig_keys = ws_api._SUGGESTION_KEYS  # noqa: SLF001

    def generate_detection_suggestions(self: SuggestionEngine) -> dict[str, Any]:
        out = orig_gen(self)
        if "completion_min" in legacy:
            out.pop(CONF_COMPLETION_MIN_SECONDS, None)
        out.update(_legacy_suggestions(self, legacy))
        return out

    extra = tuple(k for rule in legacy for k in _LEGACY_KEYS[rule] if k not in orig_keys)
    SuggestionEngine.generate_detection_suggestions = generate_detection_suggestions  # type: ignore[method-assign]
    ws_api._SUGGESTION_KEYS = orig_keys + extra  # noqa: SLF001
    try:
        yield
    finally:
        SuggestionEngine.generate_detection_suggestions = orig_gen  # type: ignore[method-assign]
        ws_api._SUGGESTION_KEYS = orig_keys  # noqa: SLF001


def _relabel(cycle: dict[str, Any], learning: float, auto: float) -> None:
    """Label provenance under the thresholds in force (legacy ``confidence`` arm only).

    The confidence ladder fed on ``label_source``, which the thresholds it suggested
    decide: >= auto_label is labelled silently, >= learning asks, below is unlabelled
    (``ladder_sim.py``). Manual labels are the user's and never move.
    """
    conf = cycle.get("match_confidence")
    if cycle.get("label_source") == "manual" or not isinstance(conf, (int, float)) or isinstance(conf, bool):
        return
    cycle["label_source"] = (
        "auto_label_post" if conf >= auto else "auto_match" if conf >= learning else None
    )
    cycle.pop("original_auto_label", None)


# ------------------------------------------------------------------ production pieces

def _make_hass(entry: Any) -> Any:
    hass = MagicMock()
    hass.config_entries.async_get_entry.return_value = entry
    hass.config_entries.async_update_entry = MagicMock()

    def _create_task(coro: Any, *_a: Any, **_k: Any) -> None:
        close = getattr(coro, "close", None)
        if close is not None:
            close()

    hass.async_create_task = _create_task
    return hass


def _manager(entry_data: dict, options: dict, title: str, data: dict) -> Any:
    """``WashDataManager`` exactly as production builds it, storage stubbed."""
    from custom_components.ha_washdata.manager import WashDataManager  # noqa: PLC0415

    entry = ev._Entry(entry_data, dict(options), title)  # noqa: SLF001
    hass = _make_hass(entry)
    mgr = WashDataManager(hass, entry)
    store = mgr.profile_store
    store.hass = ev._InlineHass()  # noqa: SLF001
    store._store = ev._NullStore()  # noqa: SLF001
    store._data = data  # noqa: SLF001
    # The LearningManager / engine keep the MagicMock hass: their config-entry read
    # is what `for_job()` snapshots, exactly as on the loop.
    return mgr


def _throttle(points: list[tuple[float, float]], s: float, min_p: float) -> list[tuple[float, float]]:
    """The manager's reading throttle (``async_handle_power_change``) on a stored trace.

    A reading at or above ``min_power`` that arrives less than ``sampling_interval``
    after the last processed one is dropped; inside a cycle every low reading bypasses
    the throttle (the detector is active). Same model as ``sampling_ratchet.py``.
    """
    kept: list[tuple[float, float]] = []
    last_t: float | None = None
    for t, p in points:
        if p >= min_p and last_t is not None and (t - last_t) < s:
            continue
        kept.append((t, p))
        last_t = t
    return kept


def _real_readings(c: dict) -> list[tuple[float, float]]:
    """The trace's readings without the watchdog's keepalive rows."""
    synthetic = synthetic_offset_keys(c) or set()
    return [(t, p) for t, p in _cycle_readings(c) if offset_key(t) not in synthetic]


def _replayable(c: Any) -> bool:
    return (
        isinstance(c, dict)
        and c.get("status") in ("completed", "interrupted")
        # Every hand end is kept as stored (item 753): the user's press stands,
        # as live, whatever options a round tries.
        and c.get("termination_reason") not in (
            TerminationReason.USER, TerminationReason.USER_FINISH,
            TerminationReason.USER_CANCEL, TerminationReason.FORCE_STOPPED,
        )
        and len(_real_readings(c)) >= MIN_READINGS
    )


class _ManagerTap:
    """What the manager does around the detector that the Playground replay does not.

    * The cadence model: every real reading the manager processes while the detector
      is active is timed against the previous real one (``_last_sensor_report``: a
      watchdog keepalive is neither timed nor moves that clock), held per cycle, dropped on a
      start from idle or a finished state (``CADENCE_RESET_FROM_STATES``), and committed at the cycle's end only when it ended on its
      own (``process_power_reading`` / ``discard_cycle_cadence`` /
      ``close_cycle_cadence``). Readings past the end of the recorded trace (the
      replay's synthetic quiet tail) are not timed: their spacing is invented.
    * The end clock: ``_on_cycle_end`` stamps the moment the end was detected,
      which the dishwasher pump-out rule measures the next start against.
    """

    _ACTIVE = (STATE_STARTING, STATE_RUNNING, STATE_PAUSED, STATE_ENDING)

    def __init__(self, sim: Any, promote: bool = True) -> None:
        det = sim.detector
        self.pending: list[float] = []
        self.committed: list[list[float]] = []  # one group per cycle end, as live
        # Per end, index-aligned with ``ends``: the intervals it held and whether
        # its reason lets them commit, so a caller that settles the status again
        # (the programme the stored row carries) can commit them as live would.
        self.held: list[list[float]] = []
        self.cadence_eligible: list[bool] = []
        self.ends: list[float] = []
        self._last: Any = None
        self._t_recorded_end = sim.readings[-1][0]
        orig_pr, orig_end, orig_state = det.process_reading, det._on_cycle_end, det._on_state_change  # noqa: SLF001

        def process_reading(power: float, timestamp: Any, synthetic: bool = False,
                            observed: bool = True, cadence: bool = True) -> None:
            if (
                not synthetic and self._last is not None and det.state in self._ACTIVE
                and timestamp <= self._t_recorded_end
            ):
                delta = (timestamp - self._last).total_seconds()
                if 0.1 < delta < 1800:
                    self.pending.append(delta)
            if not synthetic:
                self._last = timestamp
            orig_pr(power, timestamp, synthetic, observed, cadence)

        def on_state_change(old: str, new: str) -> None:
            if new == STATE_STARTING and old in CADENCE_RESET_FROM_STATES:
                self.pending.clear()
            orig_state(old, new)

        def on_cycle_end(data: dict) -> None:
            self.ends.append(float(sim.cursor["t"]))
            completed = data.get("status") == "completed"
            n_ends = len(sim.cycle_ends)
            orig_end(data)
            # The Playground decides an item 725 promotion in its end handler; live
            # then commits the held cadence too (PR #558 review).
            promoted = promote and len(sim.cycle_ends) > n_ends and bool(
                sim.cycle_ends[-1].get("promoted")
            )
            # learning.close_cycle_cadence's rule.
            eligible = data.get("termination_reason") not in (
                TerminationReason.USER, TerminationReason.USER_FINISH, TerminationReason.FORCE_STOPPED,
            )
            # Live keeps the newest `_CYCLE_MAX_INTERVALS` (a bounded deque).
            from custom_components.ha_washdata.learning import (  # noqa: PLC0415
                _CYCLE_MAX_INTERVALS,
            )

            held = self.pending[-_CYCLE_MAX_INTERVALS:]
            self.held.append(list(held))
            self.cadence_eligible.append(bool(eligible))
            if (completed or promoted) and eligible:
                self.committed.append(held)
            self.pending.clear()

        det.process_reading = process_reading
        det._on_state_change = on_state_change  # noqa: SLF001
        det._on_cycle_end = on_cycle_end  # noqa: SLF001


def post_cycle_level(points: list[tuple[float, float]], recorded_stop: float) -> float | None:
    """What the appliance drew once its cycle was over, if the trace recorded it.

    Only a trace that kept its tail (Smart Termination, the dishwasher end spike)
    holds readings past the end, and they are the trailing run below the stop
    threshold it was recorded under. Its last three samples are the level the
    appliance sat at; None when there is no such run (a trimmed trace) or it is 0 W.
    """
    run: list[tuple[float, float]] = []
    for t, p in reversed(points):
        if p >= recorded_stop:
            break
        run.append((t, p))
    if len(run) < _POST_LEVEL_MIN_SAMPLES or run[0][0] - run[-1][0] < _POST_LEVEL_MIN_S:
        return None
    level = float(np.median([p for _, p in run[:_POST_LEVEL_MIN_SAMPLES]]))
    return level if level > 0 else None


def run_tail(sim: Any, cfg: Any) -> None:
    """``_DetailSim.run_tail`` with a quiet tail long enough for every end path.

    The Playground sizes its 0 W tail from ``off_delay`` / ``min_off_gap`` alone
    (x1.5 + 300 s). A dishwasher's own end waits outlast that once those two are
    lowered: on a corpus Eco cycle at off_delay = min_off_gap = 200 s Smart
    Termination needed 1530 s of 0 W against a 600 s tail, so the replay force-ended
    a cycle live would have finished, and the loop read it as lost evidence. Same
    readings, same break and flush; at least ``_TAIL_MIN_S`` long.
    """
    last_ts = sim.readings[-1][0]
    span = max(
        max(float(cfg.off_delay or 0.0), float(cfg.min_off_gap or 0.0)) * 1.5 + 300.0,
        _TAIL_MIN_S,
    )
    step = 30.0
    n_steps = int(span / step) + 1
    for i in range(1, n_steps + 1):
        ts = last_ts + timedelta(seconds=step * i)
        sim.tail_step(ts)
        # `kept` as playground.run_tail: a discarded ghost end is not the close.
        if sim.detector.state in (STATE_OFF, STATE_FINISHED) and sim.kept:
            break
    if not sim.kept and sim.detector.state != STATE_OFF:
        flush_ts = last_ts + timedelta(seconds=step * (n_steps + 2))
        sim.cursor["t"] = (flush_ts - sim.base).total_seconds()
        sim.detector.force_end(flush_ts, gate=EndGate.REPLAY_FLUSH)


def finish_replay(sim: Any, cfg: Any, src: dict, recorded_stop: float, idle_hold: bool,
                  tail: Callable[[], None]) -> bool:
    """End a replay after the recorded trace; True when ``src`` kept a tail at or
    above ``cfg``'s stop threshold (``idle_above_stop``).

    With ``idle_hold`` such a cycle is force-ended at its last reading, as live
    would once a watchdog gave up on it; anything else runs ``tail`` (the 0 W
    quiet tail). The matched and the unmatched replays both end here. An error in
    the tail or the force-end aborts the replay (``sim._aborted``), as one inside
    the recorded trace does, so the caller files the cycle unmeasured (PR #558
    review: ``run_tail`` calls ``tail_step`` directly and the error stopped the
    study).
    """
    level = post_cycle_level(_cycle_readings(src), recorded_stop)
    idle_above = level is not None and level >= float(cfg.stop_threshold_w)
    try:
        if idle_hold and idle_above:
            sim.detector.force_end(
                sim.readings[-1][0] + timedelta(seconds=1), gate=EndGate.REPLAY_FLUSH
            )
        else:
            tail()
    except Exception:  # pylint: disable=broad-exception-caught
        logging.getLogger(__name__).debug("replay finish failed", exc_info=True)
        sim._aborted = True  # noqa: SLF001
    return idle_above


def replay_one(src: dict, cfg: Any, match_store: Any, prebuilt: Any, options: dict,
               throttle_s: float | None, recorded_stop: float,
               idle_hold: bool = False, promote: bool = True) -> dict[str, Any] | None:
    """One stored cycle through the Playground replay under ``cfg``, manager tap attached.

    After the recorded trace the Playground appends 0 W, so every cycle can end. That
    is optimistic exactly where the #458 class lives: a trace that kept its tail can
    show the appliance still drawing a level at or above the NEW stop threshold
    (``idle_above_stop``), and if that level is standby no end gate can ever fire and
    live the cycle runs until a watchdog force-ends it. Whether it is standby or a
    drying phase that later drops to 0 W the trace cannot say, so by default the
    replay keeps the 0 W tail and only counts the case; ``idle_hold`` takes the
    pessimistic reading and records the force-end instead. ``promote=False``
    replays the 0.6.0 manager: no item 725 promotion of a short programme run at
    its end.

    Returns what the detector emitted (``captured``), when each end was detected
    (``ends``, seconds from ``base``), why the manager would not store each end
    (``discarded``: ``ghost_rules.DISCARD_*`` or None, the replay's own rule, which
    knows no end before the replay's first), the cadence intervals the manager
    would have committed, ``idle_above_stop`` and ``work_end`` (the source's last
    reading at or above the recorded stop threshold, the anchor of the end lag);
    None when the trace is too short to replay or the replay aborted on an error:
    what it emitted before the error is no outcome the manager would reach (PR #558
    review), so the row counts as unmeasured.
    """
    cyc = src
    if throttle_s:
        pts = _cycle_readings(src)
        thinned = _throttle(pts, throttle_s, float(cfg.min_power))
        if len(thinned) < len(pts):
            cyc = dict(src, power_data=[[round(t, 1), p] for t, p in thinned])
    sim = playground._DetailSim(  # noqa: SLF001
        cyc, cfg, None, match_store, options, None, compute_series=False, prebuilt=prebuilt,
    )
    if not sim.ready:
        return None
    if not promote:
        # Before the end handler decides it: the detector's terminal state follows
        # the promotion (PR #558 review).
        sim._promote_end = lambda _i, _label: False  # noqa: SLF001
    tap = _ManagerTap(sim, promote)
    sim.step(0, sim.n_readings)
    if getattr(sim, "_aborted", False):
        return None
    src_readings, _pts, src_base = playground._readings_from_cycle(src)  # noqa: SLF001
    work = [ts for ts, p in src_readings if p >= recorded_stop]
    idle_above = finish_replay(sim, cfg, src, recorded_stop, idle_hold, lambda: run_tail(sim, cfg))
    if getattr(sim, "_aborted", False):
        return None
    return {
        "captured": copy.deepcopy(sim.captured), "ends": list(tap.ends),
        # Item 725, kept only in the Playground's end records (index-aligned).
        "promoted": [promote and bool(e.get("promoted")) for e in sim.cycle_ends],
        # The same decision under the programme the stored row will carry, the
        # source's, per end the Playground decided (PR #558 review).
        "promote_as_source": _promote_as_source(sim, src) if promote else {},
        "held": list(tap.held), "cadence_eligible": list(tap.cadence_eligible),
        "discarded": list(sim.discarded), "committed": list(tap.committed), "base": sim.base, "idle_above_stop": idle_above,
        "work_end": (work[-1] - src_base).total_seconds() if work else None,
    }


def _promote_as_source(sim: Any, src: dict) -> dict[int, bool]:
    """Item 725's end decision per decided end, under the source's programme.

    The Playground promotes under the label it decided; the loop stores the
    primary record under the source's, so a run the replay promoted under a short
    programme read completed under a long one it underruns (PR #558 review). Same
    store, programme length and minima as ``_DetailSim._promote_end``; an end the
    replay labelled with the source's programme keeps the replay's own decision.
    """
    label = src.get("profile_name") if isinstance(src, dict) else None
    out: dict[int, bool] = {}
    for i, end in enumerate(sim.cycle_ends):
        if "label" not in end or i >= len(sim.captured):
            continue
        decided = (end.get("label") or (None,))[0]
        if decided == label:
            out[i] = bool(end.get("promoted"))
            continue
        out[i] = bool(label) and match_rules.completed_by_programme(
            {**sim.captured[i], "profile_name": label},
            match_rules.programme_length_s(
                sim.store, str(label),
                lambda lbl=str(label): sim._profiles_without_replayed(lbl),  # noqa: SLF001
                exclude_id=sim.cycle.get("id"),
            ),
            interrupted_min_s=sim.config.interrupted_min_seconds,
            completion_min_s=sim.config.completion_min_seconds,
        )
    return out


def _parse_utc(value: Any) -> datetime | None:
    """An ISO timestamp, a naive one read as UTC (the Playground's
    ``_cycle_base_time`` rule), so the pump-out gap never mixes naive and aware.
    An impossible value (month 13) raises in ``parse_datetime``; it reads as none."""
    try:
        parsed = dt_util.parse_datetime(str(value or ""))
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed is None:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _stored_end(cycle: dict) -> datetime | None:
    """A stored cycle's end: ``end_time``, else ``start_time`` + ``duration``."""
    end = _parse_utc(cycle.get("end_time"))
    if end is not None:
        return end
    start = _parse_utc(cycle.get("start_time"))
    try:
        duration = float(cycle.get("duration") or 0.0)
        if start is None or not math.isfinite(duration) or duration <= 0:
            return None
        return start + timedelta(seconds=duration)
    except (TypeError, ValueError, OverflowError):
        return None  # a corrupt length: the end is unknown, the cycle is kept


def _standby_advisory_fires(store: Any, past: list[dict], stop_w: float) -> bool:
    """Whether the #458 advisory fires on ``past``, with the Stop Threshold changes
    the store's settings changelog recorded, as the device list reads it (PR #558
    review)."""
    return detect_standby_above_stop(
        past, stop_w, stop_changes=recorded_stop_changes(store)
    ) is not None


def _kept_whole(
    past: list[dict], outcome: dict[int, list[Any]], retained: dict[int, Any],
    truncated: Any = None,
) -> list[str]:
    """The labelled runs an arm ends whole and completed, by source identity: the
    replayed ones by their outcome, the ones kept as stored by their status.
    ``truncated``: replayed rows whose record covers under 90% of their activity
    (PR #558 review): completed, not whole."""
    def labelled(idx: int) -> bool:
        return past[idx].get("profile_name") not in (None, "", "noise")

    cut = set(truncated or ())
    ids = {
        _row_key(past[idx].get("id"), idx) for idx, after in outcome.items()
        if labelled(idx) and after == [1, "completed"] and idx not in cut
    }
    # A retained Cancel is no whole run whatever its status (PR #558 review); a
    # retained trusted Finish stored completed still is.
    ids |= {
        _row_key(past[idx].get("id"), idx) for idx, status in retained.items()
        if labelled(idx) and status == "completed"
        and past[idx].get("termination_reason") != TerminationReason.USER_CANCEL
    }
    return sorted(ids)


def _row_key(cid: Any, idx: Any) -> str:
    """A source row's identity across arms: its id for display and its position,
    since the corpus can hold two rows with one id (PR #558 review)."""
    return f"{cid}#{idx}" if cid else f"#{idx}"


def assemble(
    sources: list[dict], replays: dict[int, dict[str, Any] | None], store: Any, cfg: Any,
    options: dict, device_type: str, legacy: tuple[str, ...],
    recorded_stop: float | None = None,
) -> tuple[list[dict], list[float], dict[str, Any]]:
    """Store what the replays emitted, in history order, as the manager would.

    Returns the new ``past_cycles``, the committed cadence intervals per detected cycle end, in order,
    and counts. ``replays`` maps a source index to :func:`replay_one`'s result; a
    source without one is kept as stored. ``recorded_stop``: the Stop the sources
    were recorded at, which the whole-cycle coverage is measured against (the
    arm's own Stop by default): a raised Stop shrank the activity window to the
    loud part (PR #558 review).
    """
    stop = float(cfg.stop_threshold_w)
    cover_stop = stop if recorded_stop is None else float(recorded_stop)
    out: list[dict] = []
    intervals: list[float] = []
    pool: set[Any] = set()
    m: dict[str, Any] = {"replayed": 0, "stored": 0, "splits": 0, "lost": 0, "truncated": 0,
                         "interrupted": 0, "smart": 0, "ghosts": 0, "idle_above_stop": 0}
    # Per stored cycle: [cycles it became, status of the main one or None if lost].
    outcome: dict[int, list[Any]] = {}
    # Per stored cycle: seconds from its last work to the detected end of its main record.
    lag: dict[int, float] = {}
    prev_end = None  # wall clock of the previous end detection (pump-out rule)
    learning = float(options.get(CONF_LEARNING_CONFIDENCE, DEFAULT_LEARNING_CONFIDENCE))
    auto = float(options.get(CONF_AUTO_LABEL_CONFIDENCE, DEFAULT_AUTO_LABEL_CONFIDENCE))
    m["outcome"] = outcome
    m["lag"] = lag
    # Replayed rows whose main record covers under 90% of the activity.
    truncated_rows: list[int] = []
    m["truncated_rows"] = truncated_rows
    # Per stored cycle kept as stored (not replayed): its status, so the arm
    # comparison sees a retained hand end too (PR #558 review); replay counts
    # above stay replay-only.
    retained: dict[int, Any] = {}
    m["retained"] = retained
    # Rows whose replay was attempted and could not run (too few readings once
    # throttled, or it aborted on an error): kept as stored, but no evidence of how
    # this arm ends them (PR #558 review).
    unmeasured: list[int] = []
    m["unmeasured"] = unmeasured
    for idx, src in enumerate(sources):
        rep = replays.get(idx)
        if rep is None:
            out.append(src)
            if idx in replays:
                unmeasured.append(idx)
            else:
                retained[idx] = src.get("status") if isinstance(src, dict) else None
            # A kept (not replayed) cycle still ended: the next pump-out is measured
            # from it, as live measures it from that end. Its stored end, or start +
            # duration, stands in for the detection time (live's clock reads a little
            # later, after the off delay, so this is the conservative side: a wider
            # gap discards less).
            prev_end = _stored_end(src) or None
            continue
        m["replayed"] += 1
        m["idle_above_stop"] += bool(rep.get("idle_above_stop"))
        # Settled against the stored rows' programmes below when the replay says
        # what each end held; an older replay's committed groups stand as they are.
        settle = "held" in rep and "promote_as_source" in rep
        if not settle:
            intervals.extend(list(group) for group in rep["committed"])
        kept: list[dict] = []
        end_at: dict[int, float] = {}
        end_index: dict[int, int] = {}
        promoted_ends = list(rep.get("promoted") or [])
        for i, cd in enumerate(rep["captured"]):
            duration = float(cd.get("duration") or 0.0)
            # What manager._on_cycle_end stores and tests the discards on (#498).
            energy = ghost_rules.cycle_end_energy_wh(cd.get("power_data") or [])
            ends = rep["ends"]
            end_detect = rep["base"] + timedelta(seconds=ends[i] if i < len(ends) else 0.0)
            start_dt = _parse_utc(cd.get("start_time"))
            # manager._on_cycle_end: a ghost (and a dishwasher pump-out right after
            # the previous end) is never stored (ghost_rules, register item 568).
            # Read here rather than from the replay's own `discarded`, which does
            # the same for every end after a replay's first: only this loop knows
            # the previous stored cycle's end, and replays run in parallel.
            ghost = ghost_rules.cycle_end_discard(
                device_type=device_type, duration_s=duration, energy_wh=energy,
                cycle_start=start_dt, prev_cycle_end=prev_end,
            ) is not None
            prev_end = end_detect
            if ghost:
                m["ghosts"] += 1
                continue
            cd = copy.deepcopy(cd)
            end_index[id(cd)] = i
            if i < len(rep.get("promoted") or []) and rep["promoted"][i]:
                # As live stores a run promoted at its end (item 725, PR #558 review).
                cd["status"] = "completed"
                cd["status_promoted"] = "cycle_end"
            cd["energy_wh"] = round(energy, 3)
            if i < len(ends):
                end_at[id(cd)] = float(ends[i])
            kept.append(cd)
        as_source = rep["promote_as_source"] if settle else {}

        def done_as_source(d: dict) -> bool:
            # The status the piece gets under the source's programme, which the
            # stored row carries (PR #558 review): a promotion stands only if
            # that programme confirms it.
            i = end_index[id(d)]
            if i not in as_source:
                return d.get("status") == "completed"
            natural = d.get("status") == "completed" and d.get("status_promoted") != "cycle_end"
            return natural or bool(as_source[i])

        primary = max(
            kept, key=lambda d: (done_as_source(d), float(d.get("duration") or 0.0))
        ) if kept else None
        if settle:
            # Item 725 under the programme each stored row carries: the source's on
            # the primary, none on the others (PR #558 review).
            for cd in kept:
                i = end_index[id(cd)]
                if i not in as_source:
                    continue
                promoted_ends[i] = bool(as_source[i]) if cd is primary else False
                if cd.get("status_promoted") == "cycle_end" and not promoted_ends[i]:
                    cd["status"] = "interrupted"
                    cd.pop("status_promoted", None)
                elif promoted_ends[i] and cd.get("status") != "completed":
                    cd["status"] = "completed"
                    cd["status_promoted"] = "cycle_end"
            held, eligible = rep["held"], rep["cadence_eligible"]
            # A promotion counts only for an end the assembly stored: live drops
            # the held cadence of a discarded end (PR #558 review).
            stored_ends = set(end_index.values())
            for j, group in enumerate(held):
                piece = rep["captured"][j] if j < len(rep["captured"]) else {}
                done = piece.get("status") == "completed" or (
                    j in stored_ends and j < len(promoted_ends) and promoted_ends[j]
                )
                if done and j < len(eligible) and eligible[j]:
                    intervals.append(list(group))
        if not kept:
            m["lost"] += 1
            outcome[idx] = [0, None]
            continue
        if len(kept) > 1:
            m["splits"] += 1
        outcome[idx] = [len(kept), primary.get("status")]
        if rep.get("work_end") is not None and id(primary) in end_at:
            lag[idx] = end_at[id(primary)] - float(rep["work_end"])
        # At or above Stop, as the work end counts it (PR #558 review). Real
        # readings only, as the unmatched check: a keepalive or an invented
        # endpoint holding a positive power is no work to cover (PR #558 review).
        act = sorted(t for t, p in _real_readings(src) if p >= cover_stop)
        # Placed in time, as the unmatched check does: a record opened late can
        # reach the length on the quiet tail alone (PR #558 review).
        if len(act) >= 2 and act[-1] > act[0] and not _covers_activity(
            primary, act[0], act[-1] - act[0], rep.get("base")
        ):
            m["truncated"] += 1
            truncated_rows.append(idx)
        for cd in kept:
            if cd is primary:
                for f in _LABEL_FIELDS:
                    if f in src:
                        cd[f] = copy.deepcopy(src[f])
                if "confidence" in legacy:
                    _relabel(cd, learning, auto)
            else:
                cd["profile_name"] = None
            store._add_cycle_data(cd, target=out, id_pool=pool)  # noqa: SLF001
            if cd is primary and src.get("id") is not None:
                cd["id"] = src["id"]  # keeps profile sample_cycle_id resolvable
            m["stored"] += 1
            m["interrupted"] += cd.get("status") == "interrupted"
            m["smart"] += str(cd.get("termination_reason")) in ("smart", str(TerminationReason.SMART))
    return out, intervals, m


def stored_cycle_intervals(cycle: dict[str, Any]) -> list[float]:
    """A stored cycle's update intervals as the live cadence model takes them.

    ``LearningManager.process_power_reading`` times a real reading against the
    sensor's previous real report (``manager._last_sensor_report``): the watchdog's
    keepalives (the ``synthetic_offsets`` rows) neither add an interval nor move
    that clock, so they are skipped. ``0.1 < dt < 1800`` s, oldest first. A trimmed
    trace or a sensor swap mid-cycle is not visible here.
    """
    synthetic = synthetic_offset_keys(cycle) or set()
    out: list[float] = []
    prev: float | None = None
    for t, _p in _cycle_readings(cycle):
        if offset_key(t) in synthetic:
            continue
        if prev is not None and 0.1 < t - prev < 1800:
            out.append(t - prev)
        prev = t
    return out


def cadence(per_cycle: list[list[float]]) -> tuple[float, float] | None:
    """(p95, median) the operational pass sizes from, as ``LearningManager.cadence``.

    One ``learning.cycle_cadence`` summary per cycle that committed its intervals,
    the median over the last ``CADENCE_RECENT_CYCLES`` (item 637); before any cycle
    has 20 intervals, the newest 200 committed ones (``StatisticalModel``).
    """
    from custom_components.ha_washdata.learning import cycle_cadence, recent_cadence  # noqa: PLC0415

    summaries = [s for s in (cycle_cadence(ivs) for ivs in per_cycle) if s is not None]
    found = recent_cadence(summaries)
    if found is not None:
        return found
    flat = [v for ivs in per_cycle for v in ivs][-200:]
    if len(flat) < 20:
        return None
    arr = np.array(flat)
    return float(np.percentile(arr, 95)), float(np.median(arr))


def run_passes(mgr: Any, cad: tuple[float, float] | None) -> dict[str, Any]:
    """Every suggestion pass, cycle-end order, through the LearningManager gates.

    Returns what the gates let through to ``SuggestionEngine.apply_suggestions``
    (before reconcile), so a caller can tell a corrective entry from one the
    post-apply cooldown should have held back. A correction scan that fails raises,
    as the manual Analyse reports it.
    """
    lm = mgr.learning_manager
    eng = lm.suggestion_engine
    passed: dict[str, Any] = {}
    orig_apply = eng.apply_suggestions

    def _capture(sug: dict[str, Any], **kwargs: Any) -> None:
        passed.update(copy.deepcopy(sug))
        orig_apply(sug, **kwargs)

    eng.apply_suggestions = _capture

    def gate(sug: dict[str, Any], owner: str) -> None:
        # As LearningManager._run_pass (register item 720: no joint check any more).
        lm._apply_suggestions_and_notify(sug, owner=owner)  # noqa: SLF001

    try:
        # LearningManager._async_run_all_passes order: the corrections first, on
        # strict jobs as live: a check that cannot run raises here instead of
        # reading as "no correction" (PR #558 review). {} is a scan that found none.
        gate(lm._strict_job().generate_standby_floor_suggestions(),  # noqa: SLF001
             owner=OWNER_STANDBY_FLOOR)
        gate(lm._strict_job().generate_start_threshold_suggestions(),  # noqa: SLF001
             owner=OWNER_START_THRESHOLD)
        if cad is not None:
            gate(lm._strict_job().generate_operational_suggestions(*cad),  # noqa: SLF001
                 owner=OWNER_OPERATIONAL)
        gate(eng.for_job().generate_model_suggestions(), owner=OWNER_MODEL)
        gate(eng.for_job().generate_detection_suggestions(), owner=OWNER_DETECTION)
    finally:
        eng.apply_suggestions = orig_apply
    return passed


def apply_all(
    mgr: Any, merged: dict, device_type: str, owners: dict[str, Any] | None = None,
    offered: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], tuple[float, float] | None]:
    """``ws_apply_suggestions`` for every visible key: ``(updates, refused)``.

    ``owners``, when given, receives the owner of each key's entry the apply writes
    (or, refused, would write), so a report can tell two corrections on one key
    apart (PR #558 review).

    ``refused`` is the (start, stop) pair when the handler refuses the apply (item
    515), with ``updates`` then empty: the user is stuck, which is not a fixed point.
    ``offered``, when given, receives what the apply would write, refused or not: a
    refused offer is still on the user's screen (PR #558 review).

    The end-gate check runs as the handler runs it (PR #529 review): the handler's
    own ``_drop_unsafe_end_gate_updates`` on the coerced values as written, cascade
    flags dropped, which can withdraw a value the pass-time check on the stored set
    let through (a muted or hidden key is judged there but never written).
    """
    updates: dict[str, Any] = {}
    visible: dict[str, Any] = {}
    for key, item, sugg, _c in ws_api._visible_suggestions(  # noqa: SLF001
        mgr.profile_store, merged, device_type
    ):
        visible[key] = item
        # The coerced value, as the handler writes and judges it (PR #558 review).
        updates[key] = sugg
    if updates:
        withdrawn = ev.run_coro(ws_api._drop_unsafe_end_gate_updates(  # noqa: SLF001
            ev._InlineHass(), mgr, visible, updates  # noqa: SLF001
        ))
        if withdrawn is None:
            # The handler writes nothing and reports an error; here a harness bug.
            raise RuntimeError(f"apply_all: the end-gate check failed on {sorted(updates)}")
        # The handler then deletes what it withdrew (nothing replaced it meanwhile).
        if withdrawn:
            ev.run_coro(ws_api._withdraw_judged(mgr.profile_store, visible, withdrawn))  # noqa: SLF001
    if offered is not None:
        offered.update(updates)
    if owners is not None:
        # A reconcile cascade has no owner of its own: recorded as one, so a report
        # does not read it as missing metadata (PR #558 review).
        owners.update({
            key: visible[key].get("owner")
            or (CASCADE_OWNER if visible[key].get("cascade") else None)
            for key in updates
            if isinstance(visible.get(key), dict)
        })
    # Item 515: the handler refuses an apply that would leave stop >= start.
    pair = ws_api.inverted_threshold_pair(merged, {**merged, **updates}, device_type)
    if pair is not None:
        print(f"apply_all refused (item 515): start {pair[0]:g} W, stop {pair[1]:g} W, "
              f"updates {sorted(updates)}", file=sys.stderr)
        return {}, (float(pair[0]), float(pair[1]))
    return updates, None


# ----------------------------------------------------------------- classification

def _same(a: Any, b: Any) -> bool:
    try:
        fa, fb = float(a), float(b)
    except (TypeError, ValueError):
        return a == b
    return abs(fa - fb) <= 1e-6 * max(1.0, abs(fa), abs(fb))


def classify(values: list[Any], changed_rounds: list[int], last_round: int) -> dict[str, Any]:
    """Verdict for one setting from its value after each apply.

    ``values[0]`` is the value round 0 ran with, ``values[i]`` the value after the
    i-th apply; ``changed_rounds`` the evaluation rounds whose Apply all moved it;
    ``last_round`` the final evaluation round (it applied nothing for this key iff the
    key settled).
    """
    seq = [values[0]]
    for v in values[1:]:
        if not _same(v, seq[-1]):
            seq.append(v)
    n = len(seq) - 1
    if n == 0:
        return {"verdict": "stable", "applies": 0, "values": seq}
    dirs = []
    for a, b in zip(seq, seq[1:]):
        try:
            dirs.append(1 if float(b) > float(a) else -1)
        except (TypeError, ValueError):
            dirs.append(0)
    reversals = sum(1 for a, b in zip(dirs, dirs[1:]) if a and b and a != b)
    revisit = any(_same(seq[j], seq[i]) for j in range(len(seq)) for i in range(j - 1))
    still = bool(changed_rounds) and changed_rounds[-1] == last_round
    if not still:
        verdict = "converged"
    elif revisit or reversals:
        verdict = "oscillates"
    elif n >= LADDER_MIN_APPLIES and len(set(dirs)) == 1:
        verdict = "ladder"
    else:
        verdict = "unsettled"
    return {"verdict": verdict, "applies": n, "values": seq, "reversals": reversals,
            "revisit": revisit}


# ---------------------------------------------------------------------- per device

def _initial_value(key: str, options: dict, device_type: str) -> Any:
    """The value a key ran with before its first apply: set, else its effective default."""
    from custom_components.ha_washdata.detector_config import (  # noqa: PLC0415
        build_detector_config,
        effective_option_values,
    )

    if options.get(key) is not None:
        return options[key]
    legacy_defaults = {
        CONF_SAMPLING_INTERVAL: resolve_sampling_interval_default(device_type),
        CONF_LEARNING_CONFIDENCE: DEFAULT_LEARNING_CONFIDENCE,
        CONF_AUTO_LABEL_CONFIDENCE: DEFAULT_AUTO_LABEL_CONFIDENCE,
    }
    if key in legacy_defaults:
        return legacy_defaults[key]
    effective = effective_option_values(options, device_type)
    if key in effective:
        return effective[key]
    return getattr(build_detector_config(options, options, device_type), key, None)


def _mutable_locks(keys: Any) -> list[str]:
    """The keys a user can mute: a correction key cannot be (``CORRECTION_KEYS``,
    the store drops it from the effective locks), so Apply all still writes it."""
    return sorted(k for k in keys if k not in CORRECTION_KEYS)


def _lock_probe(mgr: Any, cad: Any, merged: dict, device_type: str, locked: list[str]) -> dict[str, Any]:
    """Mute every key Apply all just changed, re-run on the same evidence (SUGGEST-11).

    A muted key may still be stored by a reconcile cascade, but Apply all must never
    change it. Only the keys a user can mute (:func:`_mutable_locks`): an applied
    correction counted as a muted key Apply all changed (PR #558 review).
    """
    locked = _mutable_locks(locked)
    if not locked:
        return {"locked": [], "stored_by_cascade": [], "applied": []}
    st = mgr.profile_store
    saved = (dict(st._data.get("suggestions") or {}), list(st._data.get("locked_suggestions") or []))  # noqa: SLF001
    st._data["suggestions"] = {}  # noqa: SLF001
    st._data["locked_suggestions"] = sorted(locked)  # noqa: SLF001
    try:
        run_passes(mgr, cad)
        stored = sorted(k for k in st.get_suggestions() if k in locked)
        applied = sorted(k for k in apply_all(mgr, merged, device_type)[0] if k in locked)
    finally:
        st._data["suggestions"], st._data["locked_suggestions"] = saved  # noqa: SLF001
    return {"locked": sorted(locked), "stored_by_cascade": stored, "applied": applied}


# --------------------------------------------------------------------------- driver

def _cycle_cap(path: str) -> int:
    """The most recent cycles replayed for a device (``CYCLE_CAPS`` or MAX_CYCLES)."""
    return min([MAX_CYCLES, *(n for key, n in CYCLE_CAPS.items() if key in path)])


def device_paths(corpus: Path, only: list[str] | None = None) -> list[str]:
    """Corpus files with enough re-detectable history, clones dropped (eval.py rules).

    Counted in the same window the replay uses (:func:`_cycle_cap`): a device
    whose capped window held too few replayable cycles would be admitted with no
    work to drive.
    """
    devices, _dropped = ev.load_corpus(corpus)
    out = []
    for dev in devices:
        if only and not any(s in dev.path for s in only):
            continue
        past = list(dev.data.get("past_cycles") or [])[-_cycle_cap(dev.path):]
        if sum(1 for c in past if _replayable(c)) >= MIN_REPLAYABLE:
            out.append(dev.path)
    return out


#: This process's devices, by corpus path. Filled before the worker pool is forked,
#: so every worker inherits each device's rebuilt envelopes instead of rebuilding.
_DEVICES: dict[str, "DeviceLoop"] = {}
_MATCH_SIDES: dict[tuple[str, str], tuple[Any, Any]] = {}
_CFGS: dict[tuple[str, str], Any] = {}


def _opts_key(options: dict) -> str:
    return json.dumps(options, sort_keys=True, default=str)


RELABEL_MODES = ("quiet", "all")


class _LabelledLengths:
    """A cycle list read by the store's own ``get_profile_median_duration`` and
    ``get_profile_labeled_count``, for ``match_rules.programme_length_s`` (a copy
    of the rule fell behind it, PR #558 review)."""

    # Every source shapes a profile, as a store left at the default (the medians
    # read it since PR #558 review).
    _evidence_sources = tuple(PROFILE_EVIDENCE_SOURCES)

    def __init__(
        self, cycles: list[dict], imported: list[dict] | None = None,
        evidence_sources: Any = None,
    ) -> None:
        self._cycles = cycles
        self._imported = imported or []
        # The export's own selection, as the store a manager builds from it reads
        # it: with real cycles excluded the live median is none, and a run promoted
        # against them here was one the live path refused (PR #558 review).
        if evidence_sources:
            self._evidence_sources = tuple(evidence_sources)

    def get_past_cycles(self) -> list[dict]:
        return [c for c in self._cycles if isinstance(c, dict)]

    def iter_stored_cycles(self) -> list[dict]:
        """Every list, as the live store's: reference and backfill runs carry a
        label too (PR #558 review); the medians stay on the past runs."""
        return self.get_past_cycles() + [c for c in self._imported if isinstance(c, dict)]
    get_profile_median_duration = ProfileStore.get_profile_median_duration
    get_profile_labeled_count = ProfileStore.get_profile_labeled_count

    def without(self, cycle: dict) -> _LabelledLengths:
        """This view without ``cycle``, by identity: an id-less source row has no
        ``exclude_id`` to leave it out by (PR #558 review)."""
        return _LabelledLengths(
            [c for c in self._cycles if c is not cycle], self._imported, self._evidence_sources
        )


def _without_learned(profiles: dict | None, cycle: dict, label: str) -> dict:
    """``profiles`` with ``label``'s learned ``avg_duration`` gone when ``cycle`` is
    a run it was learned from: the held-out run must not set its own length (PR
    #558 review). A length set by hand stays."""
    profiles = profiles or {}
    prof = profiles.get(label)
    if not isinstance(prof, dict):
        return profiles
    # A legacy programme made from this run points its sample at it with no
    # ``duration_from_run``: its average is the run's own length (PR #558 review).
    own_sample = cycle.get("id") is not None and prof.get("sample_cycle_id") == cycle.get("id")
    if not shapes_profile(cycle, label) and not own_sample:
        return profiles
    return {**profiles, label: {**prof, "avg_duration": None}}


def _restart_spans(
    gaps: Any, start: datetime | None, lo: float, hi: float
) -> list[tuple[float, float]] | None:
    """A stored cycle's ``restart_gaps`` (HA down) clipped to offsets ``[lo, hi]``;
    None when a gap cannot be placed (no start, a bad stamp)."""
    if not gaps:
        return []
    if start is None or not isinstance(gaps, list):
        return None
    spans: list[tuple[float, float]] = []
    for gap in gaps:
        g_from = _parse_utc(gap.get("start_ts")) if isinstance(gap, dict) else None
        g_to = _parse_utc(gap.get("end_ts")) if isinstance(gap, dict) else None
        if g_from is None or g_to is None:
            return None
        a = max(lo, (g_from - start).total_seconds())
        b = min(hi, (g_to - start).total_seconds())
        if b > a:
            spans.append((a, b))
    return spans


def _union_s(spans: list[tuple[float, float]]) -> float:
    """Seconds covered by ``spans``, each second counted once."""
    total, end = 0.0, float("-inf")
    for a, b in sorted(spans):
        if b <= end:
            continue
        total += b - max(a, end)
        end = b
    return total


def _work_and_pulses(
    pts: list[tuple[float, float]], stop_w: float, pulse_max_w: float | None,
) -> tuple[int | None, list[tuple[float, float]]]:
    """``(last, pulses)`` on time-ordered readings: the index of the last reading
    the live detector counts as activity (at or above ``stop_w``) and the spans of
    the pulses after it that it does not (PR #558 review). A pulse is the #474
    excursion: opened after a quiet reading, peaking at or below ``pulse_max_w``
    and back below stop within ``QUIET_PULSE_MAX_S`` (``_opens_quiet_pulse`` /
    ``_close_quiet_pulse``). ``pulse_max_w`` None: every excursion is activity.
    """
    last: int | None = None
    pulses: list[tuple[float, float]] = []
    i, n = 0, len(pts)
    while i < n:
        if pts[i][1] < stop_w:
            i += 1
            continue
        j, peak = i, 0.0
        while j < n and pts[j][1] >= stop_w:
            peak = max(peak, pts[j][1])
            j += 1
        if (
            pulse_max_w is not None and i > 0 and j < n and peak <= pulse_max_w
            and pts[j][0] - pts[i][0] <= QUIET_PULSE_MAX_S
        ):
            pulses.append((pts[i][0], pts[j][0]))
        else:
            last, pulses = j - 1, []
        i = j
    return last, pulses


def relabel_hand_ends(
    cycles: list[dict], stop_w: float, off_delay_s: float, mode: str,
    device_type: str | None = None, *, interrupted_min_s: float | None = None,
    completion_min_s: float | None = None, profiles: dict | None = None,
    promote: bool = True, imported: list[dict] | None = None,
    evidence_sources: Any = None, pulse_max_w: float | None = None,
) -> tuple[list[dict], int]:
    """Legacy hand ends (``user``) as a trusted Finish stores them (item 753).

    Each relabelled cycle becomes ``user_finish`` with gate ``user_finish``, its
    trace cut at its last reading at or above ``stop_w`` and its length and energy
    with it. ``quiet``: only a cycle quiet below ``stop_w`` for at least the Off
    Delay before the press (the trace's own quiet tail, or the stored end past the
    last activity for a trace the tail cap shortened); ``all``: every one, the
    upper bound. ``quiet`` leaves a dishwasher's cycle as it was: the live Finish
    also needs a terminal pump-out or a trusted program length there, which a
    stored cycle does not hold (PR #558 review), so its quiet arm is the lower bound. A dishwasher's trace is kept whole: its hand end already kept
    the measured drying allowance (``_keep_tail_cap``), as the live Finish does.
    With the detector's minima its status follows the live Finish (PR #558 review):
    completed, interrupted under the Interrupted or Completion Minimum unless its
    stored label is a programme it ran to the length of (item 725, as the
    manager's cycle end; the stored label stands in for the cycle-end verdict).
    ``evidence_sources``: the store's evidence selection, which the programme
    length reads (PR #558 review); None is every source. ``pulse_max_w``: the
    Anti-Crease Max Power; on ``QUIET_PULSE_DEVICE_TYPES`` a short pulse after
    quiet is no activity and its span no quiet, as the live detector counts them
    (#474, :func:`_work_and_pulses`).
    A stored cycle keeps no user-pause spans and no sensor outages (only
    ``restart_gaps``), so ``quiet`` cannot refuse a Finish pressed during a
    Pause or count an outage out as the live Finish does: it can relabel such a
    cycle, an approximation the ``all`` arm bounds (PR #558 review).
    Returns the new list and how many were relabelled.
    """
    from custom_components.ha_washdata import match_rules  # noqa: PLC0415

    lengths = _LabelledLengths(cycles, imported, evidence_sources)
    out: list[dict] = []
    n = 0
    for c in cycles:
        if not isinstance(c, dict) or c.get("termination_reason") != TerminationReason.USER:
            out.append(c)
            continue
        if mode == "quiet" and device_type == DEVICE_TYPE_DISHWASHER:
            out.append(c)
            continue
        # In time order: an imported trace can store its rows out of order and
        # the quiet is found by position (PR #558 review).
        pts = sorted(_real_readings(c), key=lambda row: row[0])
        if not all(math.isfinite(t) and math.isfinite(p) for t, p in pts):
            # A "nan" reading is neither quiet nor activity: the scan below never
            # moves past it, so the row stays as stored (PR #558 review).
            out.append(c)
            continue
        last, pulses = _work_and_pulses(
            pts, stop_w, pulse_max_w if device_type in QUIET_PULSE_DEVICE_TYPES else None
        )
        if last is None or last < 1:
            out.append(c)
            continue
        # From the first reading after the last activity, as the live Finish
        # counts it (PR #558 review): the last active reading holds until then.
        # With none, live ``_finish_trusted`` refuses the Finish (round 9).
        if mode == "quiet" and last + 1 >= len(pts):
            out.append(c)
            continue
        quiet_from = pts[last + 1][0] if last + 1 < len(pts) else pts[last][0]
        end_off = pts[-1][0]
        start, end = _parse_utc(c.get("start_time")), _stored_end(c)
        if start is not None and end is not None:
            end_off = max(end_off, (end - start).total_seconds())
        # A pulse's own span is not quiet either (#474).
        off = list(pulses)
        if mode == "quiet":
            # Nor the time HA was down, as the live Finish leaves it out (PR #558
            # review); a gap the start cannot place leaves the cycle as stored.
            lost = _restart_spans(c.get("restart_gaps"), start, quiet_from, end_off)
            if lost is None:
                out.append(c)
                continue
            off += lost
        # Each second once: a gap inside a pulse is not taken off twice (PR #558 review).
        quiet = end_off - quiet_from - _union_s(off)
        if mode == "quiet" and quiet < off_delay_s:
            out.append(c)
            continue
        # A dishwasher's stored trace is kept whole, its synthetic end markers too
        # (production stores them on purpose): only the quiet test reads real
        # readings (PR #558 review).
        whole = device_type == DEVICE_TYPE_DISHWASHER
        # Elsewhere cut at the last activity, keeping every row up to it, synthetic
        # ones too (an outage's keepalive zeroes), as the live Finish keeps them; the
        # quiet test and the cut point read real readings (PR #558 review).
        ordered = sorted(_cycle_readings(c), key=lambda row: row[0])
        kept = ordered if whole else [(t, p) for t, p in ordered if t <= pts[last][0]]
        new = dict(c)
        new["power_data"] = [[float(t), float(p)] for t, p in kept]
        new["duration"] = float(kept[-1][0])
        if start is not None:
            try:
                new["end_time"] = (start + timedelta(seconds=new["duration"])).isoformat()
            except OverflowError:
                # Its new end is past the calendar: left as stored rather than
                # stopping the whole evaluation (PR #558 review).
                out.append(c)
                continue
        new["energy_wh"] = round(integrate_cycle_wh(
            np.array([t for t, _p in kept]), np.array([p for _t, p in kept])
        ), 3)
        new["termination_reason"] = TerminationReason.USER_FINISH
        new["end_gate"] = EndGate.USER_FINISH
        # The Stop it was trusted under, as the detector records it: a copied older
        # one is what the idle-evidence reader prefers (PR #558 review).
        new["finish_stop_threshold_w"] = float(stop_w)
        if not whole:
            # Its length is the cut now: a copied override is preferred by the
            # envelope build, as live trim drops it (PR #558 review).
            new.pop("manual_duration", None)
            # Only the offsets of rows still in the trace (none: the field goes).
            set_synthetic_offsets(new, c.get(SYNTHETIC_OFFSETS_KEY)
                                  if isinstance(c.get(SYNTHETIC_OFFSETS_KEY), list) else None)
        if interrupted_min_s is not None and completion_min_s is not None:
            short = new["duration"] < max(float(interrupted_min_s), float(completion_min_s))
            new["status"] = "interrupted" if short else "completed"
            new.pop("status_promoted", None)
            new.pop("was_promoted", None)  # filed anew, as the live end files it
            label = new.get("profile_name")
            if promote and short and label and match_rules.completed_by_programme(
                new,
                match_rules.programme_length_s(
                    lengths.without(c), label, _without_learned(profiles, c, label),
                    exclude_id=new.get("id"),
                ),
                interrupted_min_s=interrupted_min_s, completion_min_s=completion_min_s,
            ):
                new["status"] = "completed"
                new["status_promoted"] = "cycle_end"
        out.append(new)
        n += 1
    return out, n


class DeviceLoop:
    """One corpus device's Apply-all loop; the parent drives it a round at a time."""

    def __init__(self, corpus: Path, path: str, rounds: int, legacy: tuple[str, ...],
                 keep_locks: bool, lock_probe: bool, idle_hold: bool = False,
                 relabel: str | None = None, promote: bool = True) -> None:
        dev = ev.load_device(corpus, path)
        assert dev is not None, path
        self.path, self.rounds, self.legacy, self.lock_probe = path, rounds, legacy, lock_probe
        self.idle_hold = idle_hold
        self.promote = promote
        self.title = ev.public_key(dev.path)
        self.base = ev.base_data(dev)
        self.entry_data, self.options = ev.entry_dicts(dev, {})
        self.relabelled = 0
        self.relabel_mode = relabel
        # What a relabel comparison must share besides the mode: the export as read,
        # before the relabel rewrites it, the code that replays it and the replay
        # settings (PR #558 review).
        self.inputs = {
            "source": dev.fsha, "code": source_fingerprint(), "rounds": rounds,
            "legacy": sorted(legacy), "keep_locks": bool(keep_locks),
            "idle_hold": bool(idle_hold),
        }
        if relabel:
            mgr0 = _manager(self.entry_data, self.options, self.title, {})
            cfg0 = mgr0.detector.config
            self.base["past_cycles"], self.relabelled = relabel_hand_ends(
                list(self.base.get("past_cycles") or []),
                float(cfg0.stop_threshold_w), float(cfg0.off_delay), relabel,
                device_type=cfg0.device_type,
                interrupted_min_s=float(cfg0.interrupted_min_seconds),
                completion_min_s=float(cfg0.completion_min_seconds),
                profiles=self.base.get("profiles"), promote=promote,
                imported=list(self.base.get("reference_cycles") or [])
                + list(self.base.get("backfill_cycles") or []),
                evidence_sources=mgr0.profile_store.evidence_sources,
                pulse_max_w=float(cfg0.anti_wrinkle_max_power),
            )
        self.past = list(self.base.get("past_cycles") or [])[-_cycle_cap(path):]
        self.options0 = dict(self.options)  # the export's, for the unmatched arm
        self.unmatched: dict[str, Any] | None = None
        # Every envelope rebuilt once with the current code (exports carry the ones the
        # exporting version built): the fixed match evidence for every round.
        mgr0 = _manager(self.entry_data, self.options, self.title, self.base)
        self.device_type = mgr0.device_type
        # The stop threshold the stored traces were recorded under (as near as an
        # export can say: the one it was exported with).
        self.recorded_stop = float(mgr0.detector.config.stop_threshold_w)

        async def _rebuild() -> None:
            for name in list(self.base["profiles"]):
                await mgr0.profile_store.async_rebuild_envelope(name)

        ev.run_coro(_rebuild())
        self.locks = list(self.base.get("locked_suggestions") or []) if keep_locks else []
        self.s0 = float(self.options.get(
            CONF_SAMPLING_INTERVAL, resolve_sampling_interval_default(self.device_type)
        ))
        self.round = 0
        self.done = False
        self.history: list[dict[str, Any]] = []
        self.trajectory: dict[str, list[tuple[int, Any]]] = {}
        self.initial: dict[str, Any] = {}
        self.stamp = 0
        self.lifetime = max(
            int(self.base.get("lifetime_cycle_count") or 0), len(self.base.get("past_cycles") or [])
        )
        self.leaks: list[str] = []
        self.lock_result: dict[str, Any] | None = None
        self.cpu = 0.0

    # --- worker side ----------------------------------------------------------------

    def throttle_s(self) -> float | None:
        s_now = float(self.options.get(CONF_SAMPLING_INTERVAL, self.s0))
        return s_now if s_now > self.s0 else None

    def jobs(self) -> list[tuple[str, dict, int, float | None]]:
        """This round's replays: one per stored cycle that ended on its own."""
        return [(self.path, self.options, i, self.throttle_s())
                for i, c in enumerate(self.past) if _replayable(c)]

    def match_side(self, options: dict) -> tuple[Any, Any]:
        """(manager over the fixed evidence, prebuilt snapshots), one per matcher config.

        The duration-ratio bounds are suggested keys, so the matcher config can move
        between rounds; the evidence it matches against does not.
        """
        mm = _manager(self.entry_data, options, self.title, self.base)
        sig = repr(sorted(playground._matching_config(mm.profile_store, in_progress=True).items()))  # noqa: SLF001
        hit = _MATCH_SIDES.get((self.path, sig))
        if hit is None:
            _memo_snapshot_builder(mm.profile_store)
            hit = (mm, playground._build_match_snapshots(mm.profile_store))  # noqa: SLF001
            _MATCH_SIDES[(self.path, sig)] = hit
        return hit

    def detector_config(self, options: dict) -> Any:
        key = (self.path, _opts_key(options))
        cfg = _CFGS.get(key)
        if cfg is None:
            cfg = _manager(self.entry_data, options, self.title, {}).detector.config
            _CFGS[key] = cfg
        return cfg

    # --- parent side ----------------------------------------------------------------

    def _data(self, past_cycles: list[dict]) -> dict:
        d = dict(self.base)
        d["past_cycles"] = past_cycles
        d["suggestions"] = {}
        d["locked_suggestions"] = list(self.locks)
        return d

    def finish_round(self, replays: dict[int, dict[str, Any] | None], memo_hit: int,
                     memo_miss: int, cpu: float) -> None:
        """Store the round's re-detected history, run every pass, Apply all."""
        t0 = time.process_time()
        rnd, options = self.round, self.options
        mgr = _manager(self.entry_data, options, self.title, self._data([]))
        cfg = mgr.detector.config
        merged = {**self.entry_data, **options}
        st = mgr.profile_store
        new_past, intervals, m = assemble(
            self.past, replays, st, cfg, merged, self.device_type, self.legacy,
            recorded_stop=self.recorded_stop,
        )
        st._data["past_cycles"] = new_past  # noqa: SLF001
        cad = cadence(intervals)
        n_new = m["stored"]
        # --- cooldown phase: the first cycle end after the apply --------------------
        if self.stamp:
            self.lifetime += 1
            st._data["lifetime_cycle_count"] = self.lifetime  # noqa: SLF001
            st._data["suggestion_apply_cycle_count"] = self.stamp  # noqa: SLF001
            passed = run_passes(mgr, cad)
            self.leaks += [f"r{rnd}:{k}" for k, v in passed.items() if not v.get("corrective")]
        # --- cooldown expired ----------------------------------------------------------
        self.lifetime += max(MIN_SUGGESTION_COOLDOWN_CYCLES, n_new)
        st._data["lifetime_cycle_count"] = self.lifetime  # noqa: SLF001
        st._data["suggestion_apply_cycle_count"] = self.stamp  # noqa: SLF001
        cooldown_active = (
            st.get_suggestion_apply_cycle_count() > 0
            and st.get_lifetime_cycle_count() - st.get_suggestion_apply_cycle_count()
            < MIN_SUGGESTION_COOLDOWN_CYCLES
        )
        run_passes(mgr, cad)
        owners: dict[str, Any] = {}
        offered: dict[str, Any] = {}
        updates, refused = apply_all(mgr, merged, self.device_type, owners, offered)
        if self.lock_probe and rnd == 0 and updates:
            self.lock_result = _lock_probe(mgr, cad, merged, self.device_type, list(updates))
        cpu += time.process_time() - t0
        self.cpu += cpu
        self.history.append({
            "round": rnd, "applied": {k: [options.get(k), v] for k, v in updates.items()},
            "owners": owners,
            "refused": list(refused) if refused else None,
            # What the refused apply would have written: the relabel gate counts it
            # as offered (PR #558 review).
            "refused_offers": (
                {k: [options.get(k), v] for k, v in offered.items()} if refused else None
            ),
            "cooldown_active_after_expiry": cooldown_active, "cadence": cad,
            "replay": m, "cpu_s": round(cpu, 1), "memo_hit": memo_hit, "memo_miss": memo_miss,
            # Whether the #458 advisory fires on this round's history (item 753's arm).
            "standby_advisory": _standby_advisory_fires(
                st, new_past, float(cfg.stop_threshold_w)
            ),
        })
        if (
            rnd == 0 and m["replayed"] and not (memo_hit + memo_miss)
            and getattr(self.match_side(options)[0].profile_store, "has_real_profiles", False)
        ):
            # The replay swallows a matcher exception as "no candidate", so a broken
            # call path would silently turn every replay unmatched.
            raise RuntimeError(f"{self.title}: the replay never reached the matcher")
        if not updates or rnd == self.rounds:
            self.done = True
            return
        for key, val in updates.items():
            if key not in self.initial:
                self.initial[key] = _initial_value(key, options, self.device_type)
            self.trajectory.setdefault(key, []).append((rnd, val))
        self.options = {**options, **updates}
        self.stamp = self.lifetime  # ws_apply_suggestions stamps the odometer
        self.round += 1

    def result(self) -> dict[str, Any]:
        """Verdict per setting; the final round's would-be applies count as still moving."""
        last_round = self.round
        final_updates = self.history[-1]["applied"] if self.history else {}
        keys: dict[str, Any] = {}
        for key in sorted(set(self.trajectory) | set(final_updates)):
            if key not in self.initial:
                self.initial[key] = _initial_value(key, self.options, self.device_type)
            pts = list(self.trajectory.get(key, []))
            if key in final_updates:
                pts.append((last_round, final_updates[key][1]))
            values = [self.initial[key]] + [v for _, v in pts]
            keys[key] = classify(values, [r for r, _ in pts], last_round)
        # Labelled cycles detected whole and completed under the export's options. Under
        # the fixed point's, `erased` ones are no longer stored as completed
        # (interrupted, force-stopped or not stored at all) - evidence every pass then
        # ignores, which is how a suggestion ratchets on its own output (SUGGEST-03);
        # `fragmented` ones are still completed but shed an extra record.
        first = self.history[0]["replay"]["outcome"] if self.history else {}
        last = self.history[-1]["replay"]["outcome"] if self.history else {}
        lag0 = self.history[0]["replay"]["lag"] if self.history else {}
        lag1 = self.history[-1]["replay"]["lag"] if self.history else {}
        both = sorted(set(lag0) & set(lag1))
        # `delayed`: the end of a labelled cycle is detected > DELAY_REPORT_S later at
        # the fixed point than under the export's options. Reported only: a later end
        # is a cost, not lost evidence (a Smart Termination count is no proxy for it:
        # an earlier fallback end replaces it whenever off_delay drops, register item 455c).
        delayed = [
            {"id": self.past[i].get("id"), "label": self.past[i].get("profile_name"),
             "lag_s": [round(lag0[i]), round(lag1[i])]}
            for i in both
            if self.past[i].get("profile_name") and lag1[i] - lag0[i] > DELAY_REPORT_S
        ]
        erased, fragmented = [], []
        for idx, before in first.items():
            src = self.past[idx]
            label = src.get("profile_name")
            after = last.get(idx)
            if not label or label == "noise" or before != [1, "completed"] or after is None:
                continue
            row = {"id": src.get("id"), "idx": idx, "label": label, "after": after}
            if after[0] == 0 or after[1] != "completed":
                erased.append(row)
            elif after[0] > 1:
                fragmented.append(row)
        # The labelled runs this arm ends whole and completed, by source identity:
        # the relabel gate compares them across arms (PR #558 review).
        replay = self.history[-1]["replay"] if self.history else {}
        kept = _kept_whole(
            self.past, last, replay.get("retained") or {}, replay.get("truncated_rows"),
        )
        return {
            "device": self.title, "device_type": self.device_type, "cycles": len(self.past),
            "kept": kept,
            "unmeasured": [_row_key(self.past[i].get("id"), i)
                           for i in replay.get("unmeasured") or []],
            "replayable": sum(1 for c in self.past if _replayable(c)),
            "rounds": self.history, "keys": keys,
            "fixed_point": not final_updates and not (self.history and self.history[-1].get("refused")),
            "refused": [row["round"] for row in self.history if row.get("refused")],
            "erased": erased, "fragmented": fragmented, "delayed": delayed,
            "lag_median_s": [
                round(float(np.median([lag0[i] for i in both]))) if both else None,
                round(float(np.median([lag1[i] for i in both]))) if both else None,
            ],
            "cooldown_leaks": self.leaks, "lock_probe": self.lock_result,
            "legacy": list(self.legacy), "cpu_s": round(self.cpu, 1),
            "unmatched": self.unmatched, "relabelled": self.relabelled,
            # The gate checks the arm really relabelled (PR #558 review).
            "relabel": self.relabel_mode,
            # Promotion keeps a short run completed: two runs differing in it are
            # no pair (PR #558 review).
            "promote": self.promote,
            "inputs": self.inputs,
        }


def _replay_task(path: str, options: dict, idx: int, throttle_s: float | None) -> tuple:
    """Worker: replay one stored cycle of one device under ``options``."""
    t0 = time.process_time()
    _install_matcher_memo()
    hit0, miss0 = _MEMO_STATS["hit"], _MEMO_STATS["miss"]
    dev = _DEVICES[path]
    match_mgr, prebuilt = dev.match_side(options)
    rep = replay_one(
        dev.past[idx], dev.detector_config(options), match_mgr.profile_store, prebuilt,
        {**dev.entry_data, **options}, throttle_s, dev.recorded_stop, dev.idle_hold,
        dev.promote,
    )
    return (idx, rep, _MEMO_STATS["hit"] - hit0, _MEMO_STATS["miss"] - miss0,
            time.process_time() - t0)


def _quiet() -> None:
    logging.getLogger(ev.PKG_NAME).setLevel(logging.CRITICAL)
    logging.getLogger("homeassistant").setLevel(logging.CRITICAL)


def _drive(loops: list[DeviceLoop], jobs: int) -> None:
    """Run every device's rounds; replays are spread over ``jobs`` processes.

    A device's rounds are sequential (each needs the previous Apply all), but the
    cycles inside a round are independent, so they are the unit of work: the
    slowest device no longer sets the wall time on its own.
    """
    acc: dict[str, dict[str, Any]] = {}

    def _start(loop: DeviceLoop) -> list[tuple]:
        work = loop.jobs()
        # Longest traces first, so a round's tail is short.
        work.sort(key=lambda j: -len(loop.past[j[2]].get("power_data") or []))
        acc[loop.path] = {"left": len(work), "replays": {}, "hit": 0, "miss": 0, "cpu": 0.0}
        return work

    def _collect(loop: DeviceLoop, out: tuple) -> bool:
        idx, rep, hit, miss, cpu = out
        a = acc[loop.path]
        a["replays"][idx] = rep
        a["hit"] += hit
        a["miss"] += miss
        a["cpu"] += cpu
        a["left"] -= 1
        if a["left"]:
            return False
        loop.finish_round(a["replays"], a["hit"], a["miss"], a["cpu"])
        return True

    if jobs <= 1:
        _install_matcher_memo()
        for loop in loops:
            while not loop.done:
                for job in _start(loop):
                    _collect(loop, _replay_task(*job))
        return
    import multiprocessing  # noqa: PLC0415
    from concurrent.futures import FIRST_COMPLETED, wait  # noqa: PLC0415

    by_path = {loop.path: loop for loop in loops}
    # Fork, so the workers inherit every device's rebuilt envelopes. Under pytest the
    # parent also runs pycares' idle shutdown thread (blocked on a queue, holding no
    # lock a worker takes), which is what Python's multi-threaded-fork warning is
    # about; the pool forks lazily on submit, so the whole block is covered.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r".*use of fork\(\) may lead to deadlocks.*",
            category=DeprecationWarning,
        )
        with ProcessPoolExecutor(
            max_workers=jobs, mp_context=multiprocessing.get_context("fork"), initializer=_quiet,
        ) as pool:
            pending: dict[Any, str] = {}
            for loop in loops:
                for job in _start(loop):
                    pending[pool.submit(_replay_task, *job)] = loop.path
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    loop = by_path[pending.pop(fut)]
                    if _collect(loop, fut.result()) and not loop.done:
                        for job in _start(loop):
                            pending[pool.submit(_replay_task, *job)] = loop.path


def _unmatched_span(points: list[tuple[float, float]], stop: float) -> tuple[float, float] | None:
    """(first active offset, active span) of the readings at or above ``stop``; None
    with fewer than ``MIN_ACTIVE_READINGS`` of them or no time between the first and
    last."""
    # By time, not row order: an imported trace can list its offsets out of
    # order (PR #558 review). At Stop is work, as the matched arm and the work end
    # count it (PR #558 review).
    act = sorted(t for t, p in points if p >= stop)
    if len(act) < MIN_ACTIVE_READINGS or act[-1] - act[0] <= 0:
        return None
    return act[0], act[-1] - act[0]


def _unmatched_split(ended: list[dict], points: list[tuple[float, float]], stop: float,
                     base: datetime | None = None) -> bool | None:
    """Not ONE stored cycle covering ~all of the trace's active span.

    As ``min_off_gap_eval._is_split``: a fragment shorter than the completion
    minimum is dropped silently, so a count of records alone misses a truncation.
    The record must last 90% of the active span and, when ``base`` (the replay's
    offset 0) places it, cover 90% of it (PR #529 review): a record reopened late in
    the activity can reach that length on the synthetic quiet tail alone, and one
    opened before the activity on a lead-in can end short of it.

    None when the trace has no active span (``_unmatched_span``): nothing was
    measured, which is neither a split nor a pass (PR #529 review).
    """
    active = _unmatched_span(points, stop)
    if active is None:
        return None
    first, span = active
    if len(ended) != 1:
        return True
    return not _covers_activity(ended[0], first, span, base)


def _covers_activity(record: dict, first: float, span: float, base: datetime | None) -> bool:
    """Whether ``record`` lasts 90% of the active window ``[first, first + span]``
    and, when ``base`` (the replay's offset 0) places it, covers 90% of it."""
    duration = float(record.get("duration") or 0.0)
    if duration < 0.9 * span:
        return False
    start = _parse_utc(record.get("start_time")) if base is not None else None
    if start is None:
        return True
    opened = (start - base).total_seconds()
    covered = min(opened + duration, first + span) - max(opened, first)
    return covered >= 0.9 * span


class _NoProfiles:
    """The device's store with nothing to match (``has_real_profiles`` False, the
    gate the replay's matcher checks first). Everything else is the store's own:
    the terminal-drop baseline, the duration cap's longest programme."""

    has_real_profiles = False

    def __init__(self, store: Any) -> None:
        self._store = store

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)


def _unmatched_task(job: tuple[str, str, dict, int]) -> tuple[str, str, int, dict]:
    """Worker: one stored cycle replayed with nothing to match, under ``options``.

    No matcher: what a new programme, a first run or an ambiguous match gets (no
    Smart Termination, no matched deferral), the case the matched in-sample rounds
    above cannot show (audit 2026-11-16, register item 638). The device's history
    stays (`_NoProfiles`): with ML models on, an unmatched run can still end on the
    learned terminal drop (PR #529 review).

    A cycle it cannot measure comes back as ``{"skipped": reason}``, never as
    nothing (PR #529 review: it vanished from both summaries).
    """
    path, arm, options, idx = job
    dev = _DEVICES[path]
    src = dev.past[idx]
    pts = _real_readings(src)
    if len(pts) < MIN_READINGS:
        return path, arm, idx, {"skipped": f"fewer than {MIN_READINGS} real readings"}
    stop = dev.recorded_stop
    if _unmatched_span(pts, stop) is None:
        return path, arm, idx, {"skipped": (
            f"fewer than {MIN_ACTIVE_READINGS} real readings above the recorded stop threshold"
            f" ({stop:g} W): no active span to cover")}
    cfg = dev.detector_config(options)
    # The input `replay_one` gives the matched rounds: the stored cycle (its
    # keepalive rows marked) thinned by the reading throttle when these options
    # raise `sampling_interval` above the recorded one.
    cyc = src
    s_now = float(options.get(CONF_SAMPLING_INTERVAL, dev.s0))
    if s_now > dev.s0:
        thinned = _throttle(_cycle_readings(src), s_now, float(cfg.min_power))
        if len(thinned) < len(_cycle_readings(src)):
            cyc = dict(src, power_data=[[round(t, 1), p] for t, p in thinned])
    match_mgr, _prebuilt = dev.match_side(options)
    sim = playground._DetailSim(  # noqa: SLF001
        cyc, cfg, None, _NoProfiles(match_mgr.profile_store), {**dev.entry_data, **options},
        None, compute_series=False,
    )
    if not sim.ready:
        # Only the reading throttle can leave a replayable trace this short.
        return path, arm, idx, {"skipped": "too few readings left after the reading throttle to replay"}
    # Each detected end with the record it closed, so the lag is the kept cycle's.
    ends: list[tuple[float, dict]] = []
    det = sim.detector
    original = det._on_cycle_end  # noqa: SLF001

    def _end(data: dict, _original: Any = original) -> None:
        ends.append((float(sim.cursor["t"]), data))
        _original(data)

    det._on_cycle_end = _end  # noqa: SLF001
    sim.step(0, sim.n_readings)
    # `--idle-hold` as the matched rounds take it (PR #529 review): a kept tail
    # at or above the new stop is force-ended, not given an invented 0 W tail.
    if not getattr(sim, "_aborted", False):
        finish_replay(sim, cfg, src, stop, dev.idle_hold, sim.run_tail)
    if getattr(sim, "_aborted", False):
        # What it kept before the error is no outcome the manager would reach (PR
        # #558 review): not a split, not a pass.
        return path, arm, idx, {"skipped": "the replay aborted on an error"}
    ended = list(sim.kept)
    # The end lag as `replay_one` measures it: detection time less the source's
    # last reading at or above the recorded stop, both from the cycle's base.
    src_readings, _pts, src_base = playground._readings_from_cycle(src)  # noqa: SLF001
    work = [ts for ts, p in src_readings if p >= stop]
    work_end = (work[-1] - src_base).total_seconds() if work else None
    # The last end the replay keeps (PR #529 review): a dishwasher pump-out the
    # manager discards ends later, and its time is not this cycle's end.
    kept = {id(e) for e in ended}
    kept_ends = [t for t, data in ends if id(data) in kept]
    return path, arm, idx, {
        "split": _unmatched_split(ended, pts, stop, src_base),
        "interrupted": any(e.get("status") == "interrupted" for e in ended),
        # `--idle-hold` force-ends a kept tail at or above the stop: one record over
        # the whole span is no split, and no completion either (PR #529 review).
        "force_stopped": any(e.get("status") == "force_stopped" for e in ended),
        "lag": (kept_ends[-1] - work_end) if kept_ends and work_end is not None else None,
    }


def _unmatched_summary(rows: dict[int, dict]) -> dict[str, Any]:
    """The measured cycles' splits, interruptions, force stops and end lag; the
    skipped ones by index with their reason (``cycles`` counts only the measured)."""
    measured = {i: r for i, r in rows.items() if "skipped" not in r}
    lags = [r["lag"] for r in measured.values() if r["lag"] is not None]
    return {
        "cycles": len(measured),
        "splits": sorted(i for i, r in measured.items() if r["split"]),
        "interrupted": sorted(i for i, r in measured.items() if r["interrupted"]),
        "force_stopped": sorted(i for i, r in measured.items() if r.get("force_stopped")),
        "lag_med": round(float(np.median(lags))) if lags else None,
        "skipped": sorted([i, r["skipped"]] for i, r in rows.items() if "skipped" in r),
    }


def _unmatched_arm(loops: list["DeviceLoop"], jobs: int) -> None:
    """Every replayable cycle, unmatched, under the export's options and the loop's
    last ones; fills ``loop.unmatched``. Same options -> replayed once."""
    jobs_list: list[tuple[str, str, dict, int]] = []
    for loop in loops:
        same = _opts_key(loop.options0) == _opts_key(loop.options)
        for idx, cycle in enumerate(loop.past):
            if not _replayable(cycle):
                continue
            jobs_list.append((loop.path, "initial", loop.options0, idx))
            if not same:
                jobs_list.append((loop.path, "final", loop.options, idx))
    found: dict[tuple[str, str], dict[int, dict]] = {}
    if jobs <= 1:
        outs = [_unmatched_task(j) for j in jobs_list]
    else:
        import multiprocessing  # noqa: PLC0415

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r".*use of fork\(\) may lead to deadlocks.*",
                category=DeprecationWarning,
            )
            with ProcessPoolExecutor(
                max_workers=jobs, mp_context=multiprocessing.get_context("fork"), initializer=_quiet,
            ) as pool:
                outs = list(pool.map(_unmatched_task, jobs_list, chunksize=4))
    for path, arm, idx, row in outs:
        found.setdefault((path, arm), {})[idx] = row
    for loop in loops:
        initial = found.get((loop.path, "initial"), {})
        final = found.get((loop.path, "final"), initial)
        a, b = _unmatched_summary(initial), _unmatched_summary(final)
        ids = {i: loop.past[i].get("id") for i in range(len(loop.past))}
        # Every replayable cycle is compared or listed here with its reason, per
        # option set (the same set is replayed once).
        skipped = [{"id": ids[i], "options": "export", "reason": why} for i, why in a["skipped"]]
        # Measured under the export's options, not under the fixed point's (an
        # abort): a lost measurement, not one neither set could take (PR #558 review).
        lost: list[Any] = []
        if final is not initial:
            skipped += [{"id": ids[i], "options": "fixed point", "reason": why} for i, why in b["skipped"]]
            lost = [ids[i] for i, row in sorted(final.items())
                    if "skipped" in row and i in initial and "skipped" not in initial[i]]
        loop.unmatched = {
            "initial": a, "final": b,
            "splits_added": [ids[i] for i in b["splits"] if i not in a["splits"]],
            "interrupted_added": [ids[i] for i in b["interrupted"] if i not in a["interrupted"]],
            "force_stopped_added": [
                ids[i] for i in b["force_stopped"] if i not in a["force_stopped"]
            ],
            "unmeasured_added": lost,
            "skipped": skipped,
        }


def run(corpus: Path, rounds: int = DEFAULT_ROUNDS, jobs: int = 1, only: list[str] | None = None,
        legacy: tuple[str, ...] = (), keep_locks: bool = False, lock_probe: bool = True,
        idle_hold: bool = False, unmatched: bool = True,
        relabel: str | None = None, promote: bool = True) -> list[dict]:
    """Run the loop on every selected device; one result per device."""
    paths = device_paths(corpus, only)
    # Biggest first: their round-0 replays start before anything else is queued.
    paths.sort(key=lambda p: -(corpus / p).stat().st_size)
    with _isolated(), legacy_patch(tuple(legacy)):
        loops = [DeviceLoop(corpus, p, rounds, tuple(legacy), keep_locks, lock_probe, idle_hold,
                            relabel, promote)
                 for p in paths]
        _DEVICES.clear()
        _DEVICES.update({loop.path: loop for loop in loops})
        try:
            _drive(loops, jobs)
            if unmatched:
                _unmatched_arm(loops, jobs)
        finally:
            _DEVICES.clear()
            _MATCH_SIDES.clear()
            _CFGS.clear()
    return sorted((loop.result() for loop in loops), key=lambda r: r["device"])


BAD = ("ladder", "oscillates", "unsettled")


def failures(results: list[dict]) -> list[str]:
    """Everything the fixed-point contract forbids, one line each."""
    out = []
    for r in results:
        for key, k in r["keys"].items():
            if k["verdict"] in BAD:
                out.append(f"{r['device']}: {key} {k['verdict']} {k['values']}")
        for leak in r["cooldown_leaks"]:
            out.append(f"{r['device']}: non-corrective {leak} stored during the cooldown")
        if any(row["cooldown_active_after_expiry"] for row in r["rounds"]):
            out.append(f"{r['device']}: cooldown never expired")
        if r.get("refused"):
            out.append(f"{r['device']}: Apply all refused (stop >= start, item 515) in round(s) {r['refused']}")
        lp = r.get("lock_probe") or {}
        if lp.get("applied"):
            out.append(f"{r['device']}: Apply all changed muted {lp['applied']}")
        if r.get("erased"):
            out.append(
                f"{r['device']}: the loop erased {len(r['erased'])} labelled cycle(s) "
                f"{[(d['label'], d['after']) for d in r['erased']]}"
            )
        if r.get("fragmented"):
            out.append(
                f"{r['device']}: the loop split {len(r['fragmented'])} labelled cycle(s) "
                f"{[(d['label'], d['after']) for d in r['fragmented']]}"
            )
        um = r.get("unmatched") or {}
        if um.get("splits_added"):
            out.append(
                f"{r['device']}: the fixed point splits {len(um['splits_added'])} cycle(s) "
                f"replayed unmatched {um['splits_added']}"
            )
        if um.get("interrupted_added"):
            out.append(
                f"{r['device']}: the fixed point stores {len(um['interrupted_added'])} cycle(s) "
                f"replayed unmatched as interrupted {um['interrupted_added']}"
            )
        if um.get("force_stopped_added"):
            out.append(
                f"{r['device']}: the fixed point force-stops {len(um['force_stopped_added'])}"
                f" cycle(s) replayed unmatched (kept tail at or above its stop)"
                f" {um['force_stopped_added']}"
            )
        if um.get("unmeasured_added"):
            out.append(
                f"{r['device']}: the fixed point could not replay {len(um['unmeasured_added'])}"
                f" cycle(s) unmatched that the export's options measured"
                f" {um['unmeasured_added']}"
            )
        idle = [row["replay"]["idle_above_stop"] for row in r["rounds"]]
        if idle and idle[-1] > idle[0]:
            out.append(
                f"{r['device']}: {idle[-1] - idle[0]} more kept tail(s) sit at or above the"
                f" fixed point's stop threshold ({idle[0]} -> {idle[-1]})"
            )
    return out


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _fmt_s(v: Any) -> str:
    return "-" if v is None else f"{v}s"


def print_report(results: list[dict], rounds: int) -> None:
    print(f"rounds <= {rounds} applies; per device: replayable cycles, fixed point reached,"
          " CPU seconds")
    for r in results:
        first, last = r["rounds"][0]["replay"], r["rounds"][-1]["replay"]
        moved = " ".join(
            f"{k}={first[k]}->{last[k]}" if first[k] != last[k] else f"{k}={first[k]}"
            for k in ("splits", "lost", "truncated", "interrupted", "smart", "idle_above_stop")
        )
        lag = r.get("lag_median_s") or [None, None]
        lag_s = (f" lag_med={_fmt_s(lag[0])}->{_fmt_s(lag[1])}" if lag[0] != lag[1]
                 else f" lag_med={_fmt_s(lag[0])}")
        print(f"\n{r['device']} [{r['device_type']}] cycles={r['cycles']} replayable={r['replayable']}"
              f" applies={len(r['rounds']) - 1} fixed_point={r['fixed_point']} cpu={r['cpu_s']}s"
              f"\n    replay first->last round: {moved}{lag_s}")
        um = r.get("unmatched")
        if um:
            a, b = um["initial"], um["final"]
            print(f"    unmatched export->fixed point: splits={len(a['splits'])}->{len(b['splits'])}"
                  f" interrupted={len(a['interrupted'])}->{len(b['interrupted'])}"
                  f" force_stopped={len(a['force_stopped'])}->{len(b['force_stopped'])}"
                  f" lag_med={_fmt_s(a['lag_med'])}->{_fmt_s(b['lag_med'])}")
            for s in um.get("skipped") or []:
                print(f"    unmatched skipped ({s['options']} options): {s['id']}: {s['reason']}")
        for key, k in r["keys"].items():
            seq = " -> ".join(_fmt(v) for v in k["values"])
            print(f"    {key:34s} {k['verdict']:10s} applies={k['applies']}  {seq}")
        for kind in ("erased", "fragmented"):
            if r.get(kind):
                print(f"    labelled cycles {kind}: {len(r[kind])}"
                      f" {[(d['label'], d['after']) for d in r[kind]]}")
        if r.get("delayed"):
            print(f"    labelled cycles ending > {DELAY_REPORT_S / 60:g} min later: {len(r['delayed'])}"
                  f" {[(d['label'], d['lag_s']) for d in r['delayed']]}")
        lp = r.get("lock_probe")
        if lp:
            print(f"    lock probe: muted={len(lp['locked'])} stored_by_cascade={lp['stored_by_cascade']}"
                  f" applied={lp['applied']}")
        if r["cooldown_leaks"]:
            print(f"    cooldown leaks: {r['cooldown_leaks']}")
    tally: dict[str, dict[str, int]] = {}
    for r in results:
        for key, k in r["keys"].items():
            tally.setdefault(key, {}).setdefault(k["verdict"], 0)
            tally[key][k["verdict"]] += 1
    print("\nper setting (devices):")
    for key in sorted(tally):
        print(f"    {key:34s} " + ", ".join(f"{v} {n}" for v, n in sorted(tally[key].items())))


def _arm_view(r: dict) -> dict[str, Any]:
    """What the relabel arm is judged on, per device (item 753)."""
    offered: set[str] = set()
    # By owner and key: #458 and #527 move the same keys opposite ways (PR #558 review).
    corrections: set[str] = set()
    no_owners = False
    for row in r.get("rounds") or []:
        owners = row.get("owners")
        # A refused Apply all wrote nothing, but its values stay offered: the gate
        # counts them as the single-run report counts the refusal (PR #558 review).
        for key in [*(row.get("applied") or {}), *(row.get("refused_offers") or {})]:
            offered.add(key)
            if key in CORRECTION_KEYS:
                # Each applied correction names its owner: two reports with none
                # cannot be told apart (PR #558 review).
                owner = owners.get(key) if isinstance(owners, dict) else None
                no_owners |= not owner
                corrections.add(f"{key} ({owner or '?'})")
    rounds = r.get("rounds") or [{}]
    return {
        "device_type": r.get("device_type"), "offered": offered, "corrections": corrections,
        "no_owners": no_owners,
        "erased": len(r.get("erased") or []),
        # An id-less legacy cycle by its source position (PR #558 review).
        "erased_ids": {_row_key(d.get("id"), d.get("idx")) for d in r.get("erased") or []},
        "kept": set(r.get("kept") or []),
        "unmeasured": set(r.get("unmeasured") or []),
        "standby_advisory": bool(rounds[-1].get("standby_advisory")),
        "relabelled": int(r.get("relabelled") or 0),
        "refused": any(row.get("refused") for row in r.get("rounds") or []),
    }


def compare_relabel(base: list[dict], arm: list[dict]) -> list[str]:
    """Print the arm against the baseline per device; return the gate's failures.

    The gate: no correction fires that the baseline did not, and no labelled cycle
    is erased that the baseline kept. A refused Apply all (item 515) writes nothing
    but leaves its values offered: they count as offers, and a refusal only the arm
    hits fails here as it fails the arm's own report. Both runs must cover the same
    devices and share the source export, the code (``source_fingerprint``) and the
    replay settings (``inputs``); only the relabel mode differs.
    """
    by = {r["device"]: _arm_view(r) for r in base}
    raw = {r["device"]: r for r in base}
    bad: list[str] = []
    # A device the arm dropped, or runs with nothing in common, is no pass (PR #558).
    arm_devices = {r["device"] for r in arm}
    bad += [f"{d}: in the baseline, missing from the arm" for d in sorted(set(by) - arm_devices)]
    # And one the baseline lacks was never checked (PR #558 review).
    bad += [f"{d}: in the arm, missing from the baseline" for d in sorted(arm_devices - set(by))]
    if not set(by) & arm_devices:
        bad.append("no device is in both runs")
    print(f"{'device':<34}{'type':<16}{'relab':>6}  offers +/-            corr+  erased  standby")
    for r in sorted(arm, key=lambda r: (r.get("device_type") or "", r["device"])):
        a, b = _arm_view(r), by.get(r["device"])
        if b is None:
            continue
        # A result from before ``kept`` was recorded has no completion evidence:
        # incompatible, not an empty set that lets any loss pass (PR #558 review).
        missing = [name for name, doc in (("baseline", raw[r["device"]]), ("arm", r))
                   if "kept" not in doc]
        if missing:
            bad.append(f"{r['device']}: no 'kept' in the {' and '.join(missing)} result; re-run it")
            continue
        # The baseline passed as the arm too compared equal and passed, though
        # nothing was relabelled (PR #558 review). A count of 0 is still an arm.
        if r.get("relabel") not in RELABEL_MODES:
            bad.append(f"{r['device']}: the arm result did not run --relabel-hand-ends "
                       f"(mode {r.get('relabel')!r}); re-run it")
            continue
        # A relabel report in the baseline position compared equal to itself and
        # passed with no baseline at all (PR #558 review).
        base_doc = raw[r["device"]]
        if "relabel" not in base_doc:
            bad.append(f"{r['device']}: the baseline result did not record its "
                       "--relabel-hand-ends mode; re-run it")
            continue
        if base_doc["relabel"] is not None:
            bad.append(f"{r['device']}: the baseline result ran --relabel-hand-ends "
                       f"(mode {base_doc['relabel']!r}); pass a run without it first")
            continue
        # A --no-promotion arm leaves a short run interrupted that the baseline
        # promoted: the loss read as the relabel's (PR #558 review).
        unrecorded = [name for name, doc in (("baseline", base_doc), ("arm", r))
                      if "promote" not in doc]
        if unrecorded:
            bad.append(f"{r['device']}: the {' and '.join(unrecorded)} result did not "
                       "record its promotion setting; re-run it")
            continue
        if bool(base_doc["promote"]) != bool(r["promote"]):
            bad.append(f"{r['device']}: the promotion setting differs (baseline "
                       f"{'on' if base_doc['promote'] else 'off'}, arm "
                       f"{'on' if r['promote'] else 'off'}); run both with the same "
                       "--no-promotion")
            continue
        # One export, read alike: a trace edited between the runs, or another
        # --rounds / --idle-hold, is no pair however the row keys line up (PR #558
        # review).
        unrecorded = [name for name, doc in (("baseline", base_doc), ("arm", r))
                      if not isinstance(doc.get("inputs"), dict)]
        if unrecorded:
            bad.append(f"{r['device']}: the {' and '.join(unrecorded)} result did not "
                       "record its source export and replay settings; re-run it")
            continue
        # Two implementations cannot isolate the relabel either: a baseline kept
        # from before a code change paired with a later arm (PR #558 review).
        unrecorded = [name for name, doc in (("baseline", base_doc), ("arm", r))
                      if not doc["inputs"].get("code")]
        if unrecorded:
            bad.append(f"{r['device']}: the {' and '.join(unrecorded)} result did not "
                       "record its source fingerprint (code); re-run it")
            continue
        differ = sorted(k for k in set(base_doc["inputs"]) | set(r["inputs"])
                        if base_doc["inputs"].get(k) != r["inputs"].get(k))
        if differ:
            bad.append(f"{r['device']}: the runs differ in {', '.join(differ)}; run both "
                       "on the same export with the same settings and code")
            continue
        # A result from before the owners were recorded cannot tell two corrections
        # on one key apart (PR #558 review).
        unowned = [name for name, view in (("baseline", b), ("arm", a)) if view["no_owners"]]
        if unowned:
            bad.append(f"{r['device']}: no correction owners in the {' and '.join(unowned)} "
                       "result; re-run it")
            continue
        plus, minus = sorted(a["offered"] - b["offered"]), sorted(b["offered"] - a["offered"])
        corr = sorted(a["corrections"] - b["corrections"])
        print(f"{r['device'][:33]:<34}{(a['device_type'] or '?'):<16}{a['relabelled']:>6}  "
              f"{' '.join(['+' + k for k in plus] + ['-' + k for k in minus]) or '-':<20}"
              f"  {','.join(corr) or '-'}  {b['erased']}->{a['erased']}  "
              f"{int(b['standby_advisory'])}->{int(a['standby_advisory'])}")
        if corr:
            bad.append(f"{r['device']}: correction(s) {corr} fire only with relabelled hand ends")
        if a["refused"] and not b["refused"]:
            # The arm's own report fails on it; so does the comparison.
            bad.append(f"{r['device']}: Apply all refused (stop >= start, item 515) only "
                       "with relabelled hand ends")
        more = sorted(str(i) for i in a["erased_ids"] - b["erased_ids"])
        if more:
            bad.append(f"{r['device']}: erased {more}, which the baseline kept")
        lost = sorted(b["kept"] - a["kept"] - a["erased_ids"] - a["unmeasured"])
        if lost:
            bad.append(f"{r['device']}: {lost} not kept whole, which the baseline kept")
        unmeasured = sorted((b["kept"] - a["kept"]) & a["unmeasured"])
        if unmeasured:
            bad.append(f"{r['device']}: {unmeasured} could not be replayed in the arm "
                       "(unmeasured), which the baseline kept")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="max applies per device")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--device", action="append", help="substring of a corpus path (repeatable)")
    ap.add_argument("--legacy", action="append", choices=LEGACY_RULES, default=[],
                    help="re-enable a removed suggestion with its old logic (revert check)")
    ap.add_argument("--keep-locks", action="store_true", help="keep the export's muted keys")
    ap.add_argument("--no-lock-probe", action="store_true")
    ap.add_argument("--idle-hold", action="store_true",
                    help="a kept tail at/above the new stop threshold is standby: force-end, no 0 W tail")
    ap.add_argument("--no-promotion", action="store_true",
                    help="the 0.6.0 manager: no item 725 promotion of a short programme run")
    ap.add_argument("--no-unmatched", action="store_true",
                    help="skip the unmatched replay of the export's vs the fixed point's options")
    ap.add_argument("--corpus", default=str(REPO / "cycle_data"))
    ap.add_argument("--json", help="write the per-device results here")
    ap.add_argument("--relabel-hand-ends", choices=RELABEL_MODES,
                    help="item 753: relabel legacy hand ends as a trusted Finish "
                         "(quiet: those quiet for the Off Delay; all: every one) and cut them")
    ap.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "ARM_JSON"),
                    help="compare two --json runs (baseline, relabel arm) and gate the arm")
    a = ap.parse_args(argv)
    if a.compare:
        base = json.loads(Path(a.compare[0]).read_text())
        arm = json.loads(Path(a.compare[1]).read_text())
        bad = compare_relabel(base, arm)
        for line in bad:
            print("FAIL " + line)
        return 1 if bad else 0
    corpus = Path(a.corpus)
    if not corpus.is_dir():
        print(f"no corpus at {corpus}")
        return 2
    t0 = time.time()
    results = run(corpus, a.rounds, a.jobs, a.device, tuple(a.legacy), a.keep_locks,
                  not a.no_lock_probe, a.idle_hold, unmatched=not a.no_unmatched,
                  relabel=a.relabel_hand_ends, promote=not a.no_promotion)
    if not results:
        print("no device with enough re-detectable history")
        return 2
    print_report(results, a.rounds)
    bad = failures(results)
    print(f"\n{len(results)} devices, wall {time.time() - t0:.0f}s")
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1, default=str))
    if bad:
        print("\nNOT A FIXED POINT:")
        for line in bad:
            print("    " + line)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
