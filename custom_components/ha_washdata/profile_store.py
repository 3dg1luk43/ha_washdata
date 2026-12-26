# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
"""Profile storage and matching logic for WashData."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import copy
import dataclasses
import functools
import hashlib
import json
import logging
import math
import os
import re
import statistics
import threading
import time
import uuid
from array import array
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any, TypeAlias, cast

import numpy as np

from homeassistant.core import CoreState, HomeAssistant, callback
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .const import (
    WATER_CYCLE_FIELDS,
    WATER_IMPLAUSIBLE_L_PER_MIN,
    WATER_IMPLAUSIBLE_MAX_L,
    WATER_STATUS_IMPLAUSIBLE,
    WATER_RESET_TOLERANCE_L,
    WATER_SCOPE_APPLIANCE,
    WATER_SCOPE_HOUSEHOLD,
    WATER_STATUS_MISSING,
    WATER_STATUS_NO_CHANGE,
    WATER_STATUS_OK,
    WATER_STATUS_PURGED,
    WATER_STATUS_RESET,
    WATER_STATUS_STALE,
    COMPLETION_BY_PROGRAMME_REASONS,
    CONFIG_ENTRY_MINOR_VERSION,
    CONFIG_ENTRY_VERSION,
    DEVICE_TYPE_WASHING_MACHINE,
    CADENCE_RECENT_CYCLES,
    CORRECTION_KEYS,
    CONF_NOTIFY_UNLOAD_ENABLED,
    CONF_STOP_THRESHOLD_W,
    TERMINAL_BLIP_MIN_W,
    TERMINAL_BLIP_RATIO,
    CUT_SHORT_MIN_RUNS,
    CUT_SHORT_MIN_SHARE,
    CUT_SHORT_SIBLING_QUIET_SHARE,
    TERMINAL_BLIP_QUIET_MIN_S,
    END_GATE_HAZARD_MIN_CYCLES,
    PRICE_TIMELINE_MAX_POINTS,
    PRICE_TIMELINE_PRICE_DECIMALS,
    CLUSTER_RESAMPLE_N,
    CLUSTER_SHAPE_SIMILARITY_THRESHOLD,
    GROUP_MIN_COHESION,
    TERMINAL_DROP_MIN_PEAK_RATIO,
    TERMINAL_EVENT_MAX_PEAK_FRAC,
    TERMINAL_EVENT_PEAK_FRAC,
    TERMINAL_QUIET_MIN_S,
    TERMINAL_SIGNATURE_MIN_CYCLES,
    SELF_UNMATCHABLE_MIN_CYCLES,
    DEVICE_TYPE_DISHWASHER,
    BACKFILL_TAIL_CUT_KEY,
    BACKFILL_TAIL_TRACE_KEY,
    BANKED_TAIL_REPAIR_KEY,
    CYCLE_ENERGY_REBUILD_KEY,
    CUT_SHORT_REBUILD_KEY,
    CUT_SHORT_RULE_REVISION,
    BANKED_TAIL_REPAIR_MIN_S,
    TERMINAL_QUIET_CAP_S,
    TERMINAL_QUIET_MIN_CONSISTENCY,
    TERMINAL_QUIET_MIN_OBSERVATIONS,
    MAINTENANCE_COUNT_FROM_ENABLE_TYPES,
    MAINTENANCE_CUSTOM_TASK_MAX,
    MAINTENANCE_PROGRAMS_MAX,
    MAINTENANCE_CUSTOM_TASK_PREFIX,
    MAINTENANCE_EVENT_TYPES,
    MAINTENANCE_INTERVAL_CYCLES_MAX,
    MAINTENANCE_INTERVAL_DAYS_MAX,
    MAINTENANCE_RECENT_SUPPRESS_DAYS,
    MATCH_AMBIGUITY_MARGIN,
    MATCH_MEMBER_DEVICE_TYPES,
    MATCH_MEMBER_GATE_CONFIRM,
    MATCH_MEMBER_GATE_RHYTHM_DELTA,
    MATCH_MEMBER_GATE_SINGLE_DELTA,
    MATCH_MEMBER_MAX,
    MATCH_MEMBER_MIN_CYCLES,
    MATCH_MEMBER_TEMPLATES,
    MATCH_SPIN_DISPLAY_DEVICE_TYPES,
    MATCH_MIN_RESAMPLED_POINTS,
    PLAYGROUND_PRESET_MAX,
    PLAYGROUND_PRESET_NAME_MAX,
    REFERENCE_PROFILE_CURVE_POINTS,
    SHAPE_DRIFT_MIN_CYCLES,
    SHAPE_DRIFT_RESAMPLE_N,
    SHAPE_DRIFT_THRESHOLD,
    sanitize_shared_settings,
    SMART_TERM_LANDSCAPE_RATIO,
    SMART_TERM_LANDSCAPE_MIN_SHAPE,
    MATCH_LABEL_MIN_MARGIN,
    CONF_PROFILE_MIN_WARMUP_CYCLES,
    SMART_TERM_PREFIX_MIN_PAUSE_S,
    SMART_TERM_TAIL_WINDOW_FRAC,
    SETTINGS_CHANGELOG_IMPORTED_KEY,
    STORAGE_KEY,
    STORAGE_VERSION,
    FAILED_RESTORE_STORE_SUFFIX,
    PRE_IMPORT_STORE_SUFFIX,
    PRE_IMPORT_STORE_VERSION,
    EVIDENCE_BACKFILL_CYCLES,
    EVIDENCE_REAL_CYCLES,
    EVIDENCE_REFERENCE_CYCLES,
    PROFILE_EVIDENCE_SOURCES,
    DEFAULT_DTW_BANDWIDTH,
    TerminationReason,
    TRUSTED_LENGTH_FLOOR_FRAC,
    ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC,
    ANTI_CREASE_SPIN_ARM_MIN_MEMBERS,
    ANTI_CREASE_SPIN_ARM_MIN_SHARE,
)
from .features import compute_signature
from .signal_processing import (
    compact_price_timeline,
    cycle_cost,
    resample_uniform,
    resample_adaptive,
    Segment,
    integrate_wh,
    integrate_cycle_wh,
    energy_gap_threshold_s,
    resumed_pauses as _resumed_pauses,
    terminal_event_end as _terminal_event_end,
    terminal_event_measure as _terminal_event_walk,
    terminal_quiet_seen as _terminal_quiet_seen,
)
from . import analysis, match_rules, spin_rhythm
from .time_utils import (
    SYNTHETIC_OFFSETS_KEY,
    migrate_power_data_to_offsets,
    normalize_synthetic_offsets,
    offset_key,
    power_data_to_offsets,
    remap_synthetic_offsets,
    set_synthetic_offsets,
    synthetic_offset_keys,
    utc_now,
)
from .trace_codec import (
    count_compact_fields,
    decode_store_payload,
    encode_store_payload,
)
from .maintenance import clean_task_name, coerce_interval, is_due
from .notification_rules import cycle_end_is_finish
from .options_utils import canonical_device_type
from .phase_catalog import (
    DEFAULT_PHASES_BY_DEVICE,
    RETIRED_BUILTIN_PHASES,
    _builtin_phase_id,
    get_builtin_phase_by_id,
    merge_phase_catalog,
    normalize_phase_name,
)
from .log_utils import DeviceLoggerAdapter

# Suggestion entry marks kept in the store (`set_suggestion`).
SUGGESTION_FLAG_KEYS = ("corrective", "cascade", "owner")

_LOGGER = logging.getLogger(__name__)

# Absolute peak-power floor below which a cycle trace is considered a
# mis-capture (e.g. the power sensor wasn't reporting), regardless of profile.
# Used together with a relative (10% of median peak) test in envelope rebuild
# and reference selection so degenerate cycles never become the matching template.
_DEGENERATE_POWER_FLOOR = 15.0  # watts

# How far outside the requested trim window a stored sample may still be snapped
# to. Trim boundaries arrive quantized to whole seconds (panel number input, the
# trim_cycle service), so one second is exactly the input's own resolution -- it
# absorbs that rounding without letting the kept window grow measurably.
_TRIM_SNAP_TOLERANCE_S = 1.0

# Cycle-end save coalescing (register item 456, see ProfileStore.coalesce_saves).
# The window covers the executor jobs a cycle end spawns (suggestion scans, the
# artifact refresh); the delay is HA's own convention for debounced Store writes.
# Only what those follow-ups derive (suggestions, refreshed artifacts) waits for
# the delay: the cycle itself is flushed at once.
_BURST_SAVE_WINDOW_S = 120.0
_BURST_SAVE_DELAY_S = 10.0

# The Clean overlay's record in the active-cycle file (#500): cycle finished, load
# still inside. Additive key with no default, so no storage version.
CLEAN_STATE_KEY = "clean_state"
_MISSING: Any = object()

# Floor of the resampled sample-segment cache (audit ML-12, ~20-45 KB an entry);
# see ProfileStore._sample_segment_cache_cap.
SAMPLE_SEGMENT_CACHE_MIN = 64

JSONDict: TypeAlias = dict[str, Any]
CycleDict: TypeAlias = dict[str, Any]

# Label sources that mean "the matcher guessed this", as opposed to a user confirming it.
# Consulted before overwriting a label, so the original guess is preserved exactly once.
# `auto_label_backfill` is the #344 import's own marker: an auto-labelled backfilled cycle
# feeds its profile's envelope immediately, so a wrong guess shifts what later cycles match
# against and has to stay distinguishable from a confirmed label.
#: Ends whose length is not a programme length even when stored completed: an
#: untrusted hand end (item 753), a Cancel and a watchdog force end.
_NOT_A_PROGRAMME_LENGTH = frozenset({
    TerminationReason.USER, TerminationReason.USER_CANCEL, TerminationReason.FORCE_STOPPED,
})

_AUTO_LABEL_SOURCES = (
    "auto_match", "auto_label_post", "auto_label_service", "auto_label_backfill",
)


def label_verdict(result: Any, floor: float) -> tuple[str | None, str]:
    """May ``result`` label its cycle? Returns ``(profile, reason)``; profile None = no.

    The one gate every auto-label path applies to a COMPLETE-cycle match (audit
    MATCH-DECIDE-02/F-12): a winner, the member-aware ``label_confidence`` at or
    above ``floor`` (item 206), a clear margin over the runner-up (item 310) and
    no Stage-5 safeguard flag (item 387b). ``is True`` so a result without the
    field cannot block. Reasons: ``ok``, ``no_winner``, ``below_floor``,
    ``ambiguous``, ``margin``.
    """
    best = getattr(result, "best_profile", None) if result is not None else None
    if not best:
        return None, "no_winner"
    try:
        conf = float(getattr(result, "label_confidence", 0.0) or 0.0)
    except (TypeError, ValueError, OverflowError):
        conf = 0.0
    if conf < float(floor or 0.0):
        return None, "below_floor"
    if getattr(result, "is_ambiguous", False) is True:
        return None, "ambiguous"
    margin = getattr(result, "ambiguity_margin", None)
    if margin is not None and float(margin) < MATCH_LABEL_MIN_MARGIN:
        return None, "margin"
    return str(best), "ok"


def _trusted_min_by_profile(cycles: Any) -> dict[str, float]:
    """Shortest length the USER has vouched for, per profile name (item 384).

    A cycle is vouched for when it carries a corrected ``manual_duration``, came
    from the manual recorder, or is pinned golden. Shared by the banked-tail
    repair and the live keep-tail floor (match tuple element 13), which both stop
    a dishwasher's stored end from falling below ``TRUSTED_LENGTH_FLOOR_FRAC`` of
    it. Metadata only, no trace decompression. Never raises.
    """
    out: dict[str, float] = {}
    for c in cycles or []:
        try:
            if not isinstance(c, dict) or not c.get("profile_name"):
                continue
            rev = c.get("ml_review")
            vouched = (
                c.get("manual_duration")
                or _is_recorded_cycle(c)
                or (isinstance(rev, dict) and rev.get("golden"))
            )
            if not vouched:
                continue
            d = float(c.get("manual_duration") or c.get("duration") or 0.0)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(d) and d > 0:
            n = str(c["profile_name"])
            out[n] = min(out.get(n, d), d)
    return out


def _is_recorded_cycle(cycle: dict[str, Any]) -> bool:
    """True when a cycle was produced by the manual recorder.

    Two independent signals, because the explicit marker did not always exist:

    1. **Explicit meta marker** (recent recorder builds): ``meta.source ==
       "recorder"`` and, equivalently, ``meta.original_samples`` (the pre-trim
       sample count). (In exported diagnostics ``meta.source`` is redacted, but
       the real stored value is ``"recorder"`` — the migration runs against the
       real store, not the export.)

    2. **Structural signature** (old recordings, ``meta`` is ``None``): the
       recorder builds the cycle dict directly (``ws_process_recording``) and
       never sets ``max_power`` or ``termination_reason``, whereas *every*
       auto-detected cycle goes through ``CycleDetector._finish_cycle`` which
       stamps ``max_power`` unconditionally (in every version — ``termination_reason``
       was added later, so old *auto* cycles can lack it but never lack
       ``max_power``). So a **completed** cycle missing *both* fields is a
       recording that predates the meta marker. Verified against real exports:
       this recovers old recordings that carry only ``meta: None`` — which the
       marker-only check silently missed.
    """
    meta = cycle.get("meta")
    if isinstance(meta, dict) and (
        meta.get("source") == "recorder" or "original_samples" in meta
    ):
        return True
    return (
        cycle.get("status") == "completed"
        and "max_power" not in cycle
        and "termination_reason" not in cycle
    )


def _flag_recorded_cycles_golden(cycles: list[dict[str, Any]]) -> int:
    """Mark manually-recorded cycles as golden references (recorded == golden).

    A recorded cycle (see :func:`_is_recorded_cycle`) is, by definition, a
    hand-picked clean example, so it becomes the profile's golden reference. The
    flag lives in the single ``ml_review`` dict (no duplicate ``recorded`` field).
    Idempotent: already-golden cycles are skipped, so it is safe to re-run from the
    migration and the diagnostics processing trigger.

    Returns the number of cycles newly flagged.
    """
    flagged = 0
    for cycle in cycles:
        if not isinstance(cycle, dict):
            continue
        review = cycle.get("ml_review")
        if isinstance(review, dict) and review.get("golden"):
            continue
        if not _is_recorded_cycle(cycle):
            continue
        review = dict(review) if isinstance(review, dict) else {}
        review["golden"] = True
        if not review.get("quality"):
            review["quality"] = "good"  # recorded cycles are clean by definition
        if not review.get("reviewed_at"):
            review["reviewed_at"] = dt_util.now().isoformat()
        cycle["ml_review"] = review
        flagged += 1
    return flagged


def _empty_ranking() -> list[dict[str, Any]]:
    """Typed default factory for ranking entries."""
    return []




def _safe_offset(value: Any) -> float | None:
    """Coerce a stored power_data offset to float, or None when it is not one.

    ``OverflowError`` too: `json` keeps an oversized integer literal as an
    unbounded ``int`` and ``float()`` on one raises rather than returning ``inf``,
    so a non-finite filter alone does not cover it. It is reached from
    ``_apply_repaired_duration``, whose caller aborts the whole banked-tail repair
    before clearing ``BANKED_TAIL_REPAIR_KEY`` - one hand-edited row would make
    every later setup retry and re-fail it.
    """
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def _parse_start_dt(value: Any) -> datetime | None:
    """Parse a start_time value (ISO string or numeric timestamp) into a datetime.

    Handles the case where legacy cycles stored numeric unix timestamps instead
    of ISO-formatted strings, which dt_util.parse_datetime cannot handle.
    """
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(float(value), tz=dt_util.UTC)
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, str) and value:
        # `parse_datetime` RAISES for a well-formed but impossible value (month 13,
        # a +99:00 offset) rather than returning None; one such row aborted the
        # banked-tail repair halfway through (register item 384).
        try:
            parsed = dt_util.parse_datetime(value)
        except (TypeError, ValueError, OverflowError):
            parsed = None
        if parsed is not None:
            return parsed
        try:
            return datetime.fromtimestamp(float(value), tz=dt_util.UTC)
        except (TypeError, ValueError, OSError, OverflowError):
            return None
    return None


#: Readings a match converts on the loop (under a millisecond). Past this the
#: conversion goes to the executor. Inline below it, a cycle's first matches,
#: too short to score, return without yielding: landing a loop turn later, each
#: cost an extra entity refresh (tests/test_perf_budgets.py).
_MATCH_PREP_INLINE_READINGS = 512


def _prepare_match_trace(
    current_power_data: list[Any],
) -> tuple[np.ndarray, np.ndarray, list[float], float] | None:
    """A match's trace as ``(seconds, watts, resampled watts, grid step)``.

    Pure and executor-safe (``ProfileStore.async_match_profile`` runs it off the
    loop). Readings are ``(datetime | offset seconds | ISO string, watts)``. None
    when the resampled trace is too short to match; raises on a malformed reading.
    """
    first_elem = current_power_data[0][0]
    if isinstance(first_elem, datetime):
        t_start = first_elem.timestamp()
        ts_arr = np.array([(x[0].timestamp() - t_start) for x in current_power_data])
    elif isinstance(first_elem, (int, float)):
        # Already offset timestamps (from compressed format)
        ts_arr = np.array([float(x[0]) for x in current_power_data])
    else:
        t_start = datetime.fromisoformat(first_elem).timestamp()
        ts_arr = np.array(
            [(datetime.fromisoformat(x[0]).timestamp() - t_start) for x in current_power_data]
        )
    p_arr = np.array([float(x[1]) for x in current_power_data])
    segments, used_dt = resample_adaptive(ts_arr, p_arr, min_dt=5.0, gap_s=21600.0)
    if not segments:
        return None
    current_seg = max(segments, key=lambda s: len(s.power))
    if len(current_seg.power) < MATCH_MIN_RESAMPLED_POINTS:
        return None
    return ts_arr, p_arr, current_seg.power.tolist(), used_dt


#: Stored trace points a live match re-grids on the loop when its templates are
#: not cached for the query's grid step (``ProfileStore._async_match_snapshots``),
#: each trace counted as at least ``_MATCH_SEGMENT_TRACE_POINTS`` (its fixed
#: cost). Past this the uncached ones go to the executor: on the largest corpus
#: store (20 profiles, 70 member templates) a cold build took 15-22 ms on the
#: loop, 12-13 ms of it this resampling (PR #529 review).
_MATCH_SEGMENT_INLINE_POINTS = 4096
_MATCH_SEGMENT_TRACE_POINTS = 256
#: Builds one ``ProfileStore.async_rebuild_envelope`` call runs while a setting
#: the build reads keeps changing under it (PR #529 review).
_ENVELOPE_BUILD_ATTEMPTS = 3
#: Executor jobs one such build may run: a job whose results the store's changes
#: meanwhile invalidated collects the misses again (PR #529 review). Past it the
#: build resamples what is left on the loop.
_MATCH_SEGMENT_ATTEMPTS = 3

#: The miss list of a live match's first snapshot pass, per thread: set only on
#: the loop around that pass, so the Playground's own builds (an executor thread)
#: always resample inline.
_SEGMENT_MISSES = threading.local()

#: What a miss returns in that pass: a two-point stand-in, so the pass goes on to
#: ask for every template a full build would (a golden profile's members follow
#: its own template). That pass's snapshots are discarded whenever one was used.
_SEGMENT_PLACEHOLDER = Segment(
    timestamps=np.array([0.0, 1.0]), power=np.zeros(2), mask=np.ones(2, dtype=bool)
)


def _resample_sample_trace(sample_data: Any, dt: float) -> Segment | None:
    """A stored trace (``[[offset, watts], ...]``) on a ``dt`` grid: its longest
    gap-free segment, or None. Pure and executor-safe; raises on a malformed row."""
    if not sample_data or not isinstance(sample_data[0], (list, tuple)):
        return None
    s_ts = np.array([x[0] for x in sample_data], dtype=float)
    s_p = np.array([x[1] for x in sample_data], dtype=float)
    # Imported data can carry NaN (json.loads accepts it); envelopes already drop
    # non-finite rows, the sample template did not (audit MATCH-CORE-05).
    finite = np.isfinite(s_ts) & np.isfinite(s_p)
    if not finite.all():
        s_ts, s_p = s_ts[finite], s_p[finite]
    if s_ts.size < 2:
        return None
    s_segments = resample_uniform(s_ts, s_p, dt_s=dt, gap_s=21600.0)
    if not s_segments:
        return None
    return max(s_segments, key=lambda s: len(s.power))


def _resample_sample_traces(traces: list[Any], dt: float) -> list[Segment | None]:
    """:func:`_resample_sample_trace` over several traces, for one executor job.
    A trace that cannot be resampled is None (the caller's own lookup then
    retries it and logs why)."""
    out: list[Segment | None] = []
    for trace in traces:
        try:
            out.append(_resample_sample_trace(trace, dt))
        except Exception:  # pylint: disable=broad-exception-caught
            out.append(None)
    return out


def _trace_span_s(cycle: dict[str, Any]) -> float | None:
    """The stored trace's span (last offset minus first), or None without a usable
    one: the basis the envelope judges ``manual_duration`` by. A trace whose
    endpoints are no numbers (legacy ``(iso_str, power)`` rows a wholesale import
    keeps until the next setup converts them) is decoded first, as the envelope
    decodes it, so both read one length (PR #558 review)."""
    pd = cycle.get("power_data")
    if not isinstance(pd, list) or len(pd) < 2:
        return None
    try:
        span = float(pd[-1][0]) - float(pd[0][0])
    except (TypeError, ValueError, IndexError, KeyError, OverflowError):
        try:
            pairs = decompress_power_data(cycle)
            span = pairs[-1][0] - pairs[0][0] if len(pairs) >= 2 else 0.0
        except Exception:  # noqa: BLE001  # pylint: disable=broad-exception-caught
            return None
    return span if math.isfinite(span) and span > 0 else None


def _finalise_promotion(cycle: dict[str, Any], parts: Iterable[dict[str, Any]] = ()) -> None:
    """A trim or merge makes a promotion final (register item 727a): the
    ``status_promoted`` marker a later label reverts goes, but the run is still
    completed by a promotion against its programme's length, so ``was_promoted``
    keeps it out of that length (PR #558 review). Optional field, no migration.
    ``parts``: the other runs a merge consumed into ``cycle``; one of them
    promoted (pending or final) makes the merged run promoted too."""
    marker = cycle.pop("status_promoted", None)
    if not marker:
        marker = next(
            (m for p in parts for m in (p.get("status_promoted"), p.get("was_promoted")) if m),
            None,
        )
    if marker and cycle.get("status") == "completed":
        cycle["was_promoted"] = marker


def _no_reference_run(cycle: dict[str, Any]) -> bool:
    """A past record a reference import must not store as a completed run: an
    interrupted one (item 754) or a Cancel, whatever status it kept."""
    return (
        cycle.get("status") == "interrupted"
        or cycle.get("termination_reason") == TerminationReason.USER_CANCEL
    )


def _newest_cycle(candidates: list[Any]) -> Any:
    """The most recent candidate cycle, ordered by parsed instant (``None`` if empty).

    Not by raw ``start_time`` string: ISO stamps only sort chronologically when they
    share a UTC offset, and one store legitimately holds several. The reference
    library carries +02:00, +01:00 and +00:00 side by side (DST either side of a
    transition, plus downloaded community cycles recorded in someone else's zone),
    and e.g. ``11:00+02:00`` sorts above ``10:00+00:00`` while being an hour
    earlier. Sample repair would then adopt an older cycle's trace and duration.

    Unparseable stamps sort last rather than raising, and a naive stamp is read as
    UTC so it can be compared with the aware ones at all.
    """
    if not candidates:
        return None

    def _key(c: Any) -> datetime:
        parsed = _parse_start_dt(c.get("start_time"))
        if parsed is None:
            return datetime.min.replace(tzinfo=dt_util.UTC)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=dt_util.UTC)
        return parsed

    try:
        return max(candidates, key=_key)
    except Exception:  # pylint: disable=broad-exception-caught
        return candidates[-1]


def _parse_maintenance_dt(value: Any) -> datetime | None:
    """Parse a maintenance-log date (ISO date or datetime) into an aware datetime.

    Accepts both full ISO datetimes (as written by ``dt_util.now().isoformat()``)
    and bare ISO dates (``"2026-07-01"``) that the user may enter. Naive results are
    localised so recency/comparison math stays timezone-consistent. Never raises.
    """
    dt = _parse_start_dt(value)
    if dt is None and isinstance(value, str) and value:
        try:
            dt = datetime.fromisoformat(value)
        except ValueError:
            dt = None
    if dt is not None and dt.tzinfo is None:
        dt = dt.replace(tzinfo=dt_util.DEFAULT_TIME_ZONE or dt_util.UTC)
    return dt


def _empty_debug_details() -> dict[str, Any]:
    """Typed default factory for debug details."""
    return {}


def _value_to_timestamp(value: Any) -> float | None:
    """Parse supported datetime-like values into unix seconds."""
    if isinstance(value, datetime):
        return value.timestamp()
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value:
        parsed = dt_util.parse_datetime(value)
        if parsed is not None:
            return parsed.timestamp()
        try:
            return float(value)
        except (TypeError, ValueError, OverflowError):
            return None
    return None


def profile_sort_key(name: str) -> tuple[int, int, str]:
    """Sort key for profile names: numeric-prefixed first (by number), then alphabetically."""
    match = re.match(r'^(\d+)', name)
    if match:
        return (0, int(match.group(1)), name)
    return (1, 0, name)




def trim_zero_power_data(
    data: list[list[float]],
    threshold: float = 0.5
) -> list[list[float]]:
    """Trim leading/trailing zero/near-zero power readings from stored data.

    Args:
        data: List of [offset, power] pairs
        threshold: Power values <= this are considered "zero"

    Returns:
        Trimmed list with leading/trailing zeros removed
    """
    if not data:
        return data

    # Find first non-zero reading
    start_idx = 0
    for i, point in enumerate(data):
        if point[1] > threshold:
            start_idx = i
            break
    else:
        # All readings are zero - keep at least one
        return data[:1] if data else []

    # Find last non-zero reading
    end_idx = len(data) - 1
    for i in range(len(data) - 1, -1, -1):
        if data[i][1] > threshold:
            end_idx = i
            break

    # Return trimmed slice (inclusive of end)
    return data[start_idx:end_idx + 1]


def _events_after_quiet(offsets: list[float], values: list[float], peak: float) -> list[tuple[float, float]]:
    """``(quiet_start_s, event_s)`` for each terminal event a run shows after at least
    ``TERMINAL_BLIP_QUIET_MIN_S`` of quiet (#531): a reading above
    ``TERMINAL_EVENT_PEAK_FRAC`` of its peak but not main activity (at most
    ``TERMINAL_EVENT_MAX_PEAK_FRAC`` of it: a heater restart after a pause is not an
    end), or a blip inside the quiet of ``TERMINAL_BLIP_RATIO`` x the quiet's level
    and ``TERMINAL_BLIP_MIN_W`` more."""
    ceiling = TERMINAL_EVENT_PEAK_FRAC * peak
    main = TERMINAL_EVENT_MAX_PEAK_FRAC * peak
    # Only observed quiet counts (PR #529 review): a step longer than the gap ceiling
    # of the dishwasher gap-free rule, clip(10 x p95 dt, 60, 3600) s, restarts it.
    steps = np.diff(np.asarray(offsets, dtype=float)) if len(offsets) > 1 else np.asarray([])
    gap_ceiling = float(np.clip(10.0 * np.percentile(steps, 95), 60.0, 3600.0)) if steps.size else 60.0
    events: list[tuple[float, float]] = []
    q_start: float | None = None
    q_vals: list[float] = []
    q_level: float | None = None
    prev_t: float | None = None
    for t, v in zip(offsets, values, strict=False):
        unobserved = prev_t is not None and t - prev_t > gap_ceiling
        prev_t = t
        if unobserved:
            q_start, q_vals, q_level = None, [], None
        if v > ceiling:
            if q_start is not None and t - q_start >= TERMINAL_BLIP_QUIET_MIN_S and v <= main:
                events.append((q_start, t))
            q_start, q_vals, q_level = None, [], None
            continue
        if q_start is None:
            q_start, q_vals, q_level = t, [v], None
            continue
        if q_level is None and t - q_start >= TERMINAL_BLIP_QUIET_MIN_S:
            q_level = float(np.median(q_vals))
        if q_level is not None and v >= max(TERMINAL_BLIP_RATIO * q_level, q_level + TERMINAL_BLIP_MIN_W):
            events.append((q_start, t))
            q_start, q_vals, q_level = None, [], None
            continue
        if q_level is None:
            q_vals.append(v)
    return events


def _quiet_clock(offsets: list[float], values: list[float], peak: float) -> tuple[Any, Any]:
    """``(offsets, quiet_s)``: the seconds a run spent quiet up to each reading, each
    reading held to the next (#531). Quiet as :func:`_events_after_quiet` counts it:
    at most ``TERMINAL_EVENT_PEAK_FRAC`` of the peak, and only observed (a step past
    the same gap ceiling is no quiet). ``np.interp(t, *clock)`` reads it at ``t``."""
    o = np.asarray(offsets, dtype=float)
    v = np.asarray(values, dtype=float)
    steps = np.diff(o) if o.size > 1 else np.asarray([])
    gap_ceiling = float(np.clip(10.0 * np.percentile(steps, 95), 60.0, 3600.0)) if steps.size else 60.0
    held = np.where((v[:-1] <= TERMINAL_EVENT_PEAK_FRAC * peak) & (steps <= gap_ceiling), steps, 0.0)
    return o, np.concatenate(([0.0], np.cumsum(held)))


def _summary_lengths(summaries: Any) -> list[float]:
    """The finite positive lengths (s) of :func:`cut_short_mask`'s ``summaries``."""
    out: list[float] = []
    for value in summaries or ():
        length = _positive_duration(value)
        if length is not None:
            out.append(length)
    return out


def summaries_past_traces(
    runs: list[tuple[list[float], list[float], float, bool, float]],
    summaries: Any,
) -> list[float]:
    """The ``summaries`` (lengths of runs kept without a trace) at least
    ``TERMINAL_BLIP_QUIET_MIN_S`` longer than every traced run of ``runs``: a length
    only runs without a trace reached (#531). Pure; never raises."""
    try:
        longest = max((float(r[2]) for r in runs), default=0.0)
        return [d for d in _summary_lengths(summaries) if d >= longest + TERMINAL_BLIP_QUIET_MIN_S]
    except Exception:  # noqa: BLE001 - a statistic must never break an envelope build
        return []


def _held_to_length(
    offsets: list[float], values: list[float], peak: float, length_s: float,
) -> tuple[list[float], list[float], float]:
    """A run closed inside its programme's quiet phase, held at that quiet's level
    (the median reading after its last main activity) to ``length_s`` (#531): what
    the programme drew until its end, less the low-power pump-outs and the terminal
    event no trace of it shows. A length at or before its end changes nothing."""
    end = float(offsets[-1])
    if not length_s > end:
        return offsets, values, max(end, float(length_s or 0.0))
    main = TERMINAL_EVENT_MAX_PEAK_FRAC * peak
    last_main = max((t for t, w in zip(offsets, values, strict=False) if w > main), default=-math.inf)
    tail = [w for t, w in zip(offsets, values, strict=False) if t > last_main]
    level = float(np.median(tail)) if tail else float(values[-1])
    step = min(1.0, (length_s - end) / 2.0)
    return [*offsets, end + step, float(length_s)], [*values, level, level], float(length_s)


def cut_short_mask(
    runs: list[tuple[list[float], list[float], float, bool, float]],
    sources: list[Any] | None = None,
    *,
    summaries: Any = None,
    censored: list[bool] | None = None,
) -> list[bool]:
    """Which of a dishwasher programme's runs were closed inside its quiet phase (#531).

    ``runs``: ``(offsets, values, duration_s, pinned, peak)`` per run, as the envelope
    build parses them. A run is cut off when it shows no terminal event of its own
    in its last ``TERMINAL_BLIP_QUIET_MIN_S`` (a load-adaptive programme's shorter
    runs end on their own event and are complete) and at least
    ``CUT_SHORT_MIN_RUNS`` (and ``CUT_SHORT_MIN_SHARE`` of the runs) others go on
    past its end into at least ``TERMINAL_BLIP_QUIET_MIN_S`` of quiet, begun no
    later than that long after its end or filling more than
    ``CUT_SHORT_SIBLING_QUIET_SHARE`` of that time, and then show one
    (:func:`_events_after_quiet`): its end came before the programme's. The share:
    the short low-power pump-outs after a dishwasher's last heating break the
    quiet, and a run closed before them was counted complete; a sibling still
    working at its end is not quiet for most of the time after it. A pinned run
    (golden or a corrected length) never is. Pure; never raises.

    ``sources`` (one hashable per run, :func:`_cut_short_sources`) names the run
    each one records: runs and votes count once per source, so a stored copy of a
    run is no independent evidence (PR #529 review). Omitted, every run is its own.

    ``summaries``: the lengths (s) of the programme's runs kept without a trace (a
    store from before 0.5.8 kept the newest 20 traces per programme, register item
    463). Each is a run of the programme; one that went on ``TERMINAL_BLIP_QUIET_MIN_S``
    past a run's end votes for it only when that run was closed by Smart
    Termination (``censored``: ended at the programme's learned length, not by the
    appliance) and its length is witnessed: within ``TERMINAL_BLIP_QUIET_MIN_S`` of
    a traced sibling's terminal event that votes for the run, or longer than every
    traced run (:func:`summaries_past_traces`), which only those runs reached. That
    vote's share is of every run, traced or not; the traced siblings' own vote keeps
    its share of the traced runs.
    """
    try:
        n = len(runs)
        src: list[Any] = (
            list(sources) if sources is not None and len(sources) == n else list(range(n))
        )
        summ = _summary_lengths(summaries)
        cens = list(censored) if censored is not None and len(censored) == n else [False] * n
        # The traced runs' vote as before; one with the summaries counts every run.
        distinct = len(set(src))
        need = max(CUT_SHORT_MIN_RUNS, math.ceil(CUT_SHORT_MIN_SHARE * distinct))
        need_all = max(CUT_SHORT_MIN_RUNS, math.ceil(CUT_SHORT_MIN_SHARE * (distinct + len(summ))))
        traced_vote = distinct > need
        if not traced_vote and not (summ and any(cens) and distinct + len(summ) > need_all):
            return [False] * n
        # A length only runs without a trace reached (summaries_past_traces).
        past_traces = max((float(r[2]) for r in runs), default=0.0) + TERMINAL_BLIP_QUIET_MIN_S

        # Terminal only after the run's last main activity: an event the heater
        # restarts after is a pause, not the end (review of PR #529).
        def _terminal(o: list[float], v: list[float], pk: float) -> list[tuple[float, float]]:
            main = TERMINAL_EVENT_MAX_PEAK_FRAC * pk
            last_main = max((t for t, w in zip(o, v, strict=False) if w > main), default=-math.inf)
            return [ev for ev in _events_after_quiet(o, v, pk) if ev[1] > last_main]

        events = [_terminal(o, v, pk) for o, v, _d, _p, pk in runs]
        clocks: dict[int, tuple[Any, Any]] = {}

        def _mostly_quiet(j: int, t0: float) -> bool:
            # Quiet for more than the share of [t0, t0 + TERMINAL_BLIP_QUIET_MIN_S].
            if j not in clocks:
                o, v, _d, _p, pk = runs[j]
                clocks[j] = _quiet_clock(o, v, pk)
            o_j, q_j = clocks[j]
            t1 = t0 + TERMINAL_BLIP_QUIET_MIN_S
            quiet = float(np.interp(t1, o_j, q_j) - np.interp(t0, o_j, q_j))
            return quiet > CUT_SHORT_SIBLING_QUIET_SHARE * TERMINAL_BLIP_QUIET_MIN_S

        mask: list[bool] = []
        for i, (_o, _v, d_i, pinned, _pk) in enumerate(runs):
            if pinned or any(t_e >= d_i - TERMINAL_BLIP_QUIET_MIN_S for _q0, t_e in events[i]):
                mask.append(False)
                continue
            # A sibling's evidence ends where its accepted length does: a trace
            # kept past a corrected end shows what came after the run (PR #529 review).
            witnessed: dict[Any, float] = {}
            for j, ev in enumerate(events):
                if src[j] == src[i]:
                    continue
                for q0, t_e in ev:
                    if (
                        d_i < t_e <= runs[j][2]
                        and t_e - max(q0, d_i) >= TERMINAL_BLIP_QUIET_MIN_S
                        and (q0 <= d_i + TERMINAL_BLIP_QUIET_MIN_S or _mostly_quiet(j, d_i))
                    ):
                        witnessed[src[j]] = min(t_e, witnessed.get(src[j], math.inf))
            votes = len(witnessed)
            if traced_vote and votes >= need:
                mask.append(True)
                continue
            if cens[i] and summ:
                ends = list(witnessed.values())
                votes += sum(
                    1 for d in summ
                    if d >= d_i + TERMINAL_BLIP_QUIET_MIN_S
                    and (d >= past_traces or any(abs(d - t_e) <= TERMINAL_BLIP_QUIET_MIN_S for t_e in ends))
                )
                mask.append(votes >= need_all)
                continue
            mask.append(False)
        return mask
    except Exception:  # noqa: BLE001 - a statistic must never break an envelope build
        return [False] * len(runs)


def _positive_duration(value: Any) -> float | None:
    """``value`` as a finite positive number of seconds, else None (never raises).

    One rule for a stored duration, which an import can carry as anything: the
    matcher's candidate builder and ``resolve_profile_duration`` read a profile's
    length through it, and treat anything else as absent (PR #529 review)."""
    try:
        number = float(value or 0.0)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def _cut_short_sources(runs: list[tuple[Any, Any]]) -> list[Any]:
    """The run each ``(cycle, pairs)`` of a #531 vote records (:func:`cut_short_mask`).

    A reference cycle (a store import) copying another run of the vote is that
    run: its recorded source id (``meta.source`` ``store:<id>``) names the run's
    id, or its trace content (:func:`trace_content_hash`) is the run's. A
    reference import dedups against other references, not against the original
    in the real history, so a copy of a run from this device's own backup was a
    vote of its own (PR #529 review). Every other run is its own source: two
    recorded runs are two observations. Stored copies stay; only the count
    changes. Never raises; hashes only when the vote holds a store import.
    """
    own: list[Any] = [("run", k) for k in range(len(runs))]
    try:
        imports = {k for k, (cycle, _pairs) in enumerate(runs) if _is_store_import(cycle)}
        if not imports:
            return own
        hashes = [trace_content_hash(pairs) for _cycle, pairs in runs]
        by_hash: dict[str, Any] = {}
        by_id: dict[str, Any] = {}
        # The runs that are not imports first, so a copy finds the original.
        for k in sorted(range(len(runs)), key=lambda i: i in imports):
            cycle = runs[k][0]
            if k in imports:
                meta = cycle.get("meta")
                origin = str(meta.get("source") or "") if isinstance(meta, dict) else ""
                while origin.startswith("store:"):
                    origin = origin[len("store:"):]
                if origin and origin != "store" and origin in by_id:
                    own[k] = by_id[origin]
                elif hashes[k] and hashes[k] in by_hash:
                    own[k] = by_hash[hashes[k]]
            if hashes[k]:
                by_hash.setdefault(hashes[k], own[k])
            if cycle.get("id") is not None:
                by_id.setdefault(str(cycle.get("id")), own[k])
        return own
    except Exception:  # noqa: BLE001 - a statistic must never break an envelope build
        return [("run", k) for k in range(len(runs))]


def shapes_profile(cycle: Any, profile_name: str) -> bool:
    """Whether an evidence cycle is one ``profile_name``'s envelope rebuild learns
    from, its length and learned ``avg_duration`` included. A Cancel never does,
    whatever status an import kept for it (PR #558 review). Never raises."""
    try:
        return (
            cycle.get("profile_name") == profile_name
            and cycle.get("status") in ("completed", "force_stopped")
            and cycle.get("termination_reason") != TerminationReason.USER_CANCEL
            and cycle.get("duration", 0) > 60
        )
    except (AttributeError, TypeError):
        return False


def filter_duration_outliers(durations: list[float]) -> list[float]:
    """Return a robust duration set with extreme outliers removed.

    Uses Tukey IQR fences for normal spread and falls back to a MAD-based
    filter when IQR collapses (common when most cycles are identical).
    """
    if len(durations) < 4:
        return durations

    arr = np.array(durations, dtype=float)

    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    iqr = q3 - q1

    if iqr > 0:
        lower = max(60.0, q1 - 1.5 * iqr)
        upper = q3 + 1.5 * iqr
        filtered = arr[(arr >= lower) & (arr <= upper)]
    else:
        # Degenerate spread (e.g. many identical durations); keep values
        # close to median and drop only extreme anomalies.
        median = float(np.median(arr))
        abs_dev = np.abs(arr - median)
        mad = float(np.median(abs_dev))
        if mad == 0:
            tol = max(300.0, median * 0.15)
            filtered = arr[np.abs(arr - median) <= tol]
        else:
            robust_z = abs_dev / (1.4826 * mad)
            filtered = arr[robust_z <= 3.5]

    # Guardrail: do not over-filter sparse datasets.
    if len(filtered) >= max(3, int(len(arr) * 0.6)):
        return filtered.astype(float).tolist()

    return durations





@dataclasses.dataclass
class MatchResult:
    """Result of a profile matching attempt."""

    best_profile: str | None
    confidence: float
    expected_duration: float
    matched_phase: str | None
    candidates: list[dict[str, Any]]
    is_ambiguous: bool
    ambiguity_margin: float
    ranking: list[dict[str, Any]] = dataclasses.field(default_factory=_empty_ranking)
    debug_details: dict[str, Any] = dataclasses.field(default_factory=_empty_debug_details)
    is_confident_mismatch: bool = False
    mismatch_reason: str | None = None
    # (`is_prefix_ambiguous`, the #364 prefix-fit flag the ENDING gates read, was
    # removed in 0.5.8: on the shipped matcher it never fired at a split moment.
    # See the #364 block in const.py.)
    # The #288 full-envelope-shape term, read only by the anti-crease finalize,
    # where blocking can re-hang a cycle the way #296 described.
    is_prefix_ambiguous_full_shape: bool = False
    # Stage 5 only (None for every non-group match): the blended pipeline score
    # the SELECTED member earned on its own curve. `confidence` deliberately stays
    # the group's score - the best-scoring sibling's - because that is what the
    # matcher actually decided on and what every live consumer (Smart Termination,
    # the ML end-guard, ETA, the panel) is calibrated against. But the two can be
    # different members: `collapse_group_candidates` keeps the top sibling's record
    # and `_stage5_pick_member` then chooses by integrated energy. Measured on the
    # real corpus, the pick differs from the top sibling in 16.7% of whole-cycle
    # group wins, by up to 0.157 of score. So a *label* decision - which turns the
    # cycle into evidence for that one member - gets its own number.
    member_confidence: float | None = None
    # Longest expected duration across the FULL candidate population, not the
    # `candidates[:5]` this result carries. The ENDING fallback gate raises its
    # bar to this while the match is ambiguous (register item 330). Deriving the
    # bound from the truncated list let a sixth-ranked longer candidate set the
    # (since removed) prefix flag while staying invisible to the bar, so the gate
    # shortened against a programme it had been warned about.
    longest_candidate_duration_s: float = 0.0
    # The elapsed duration this match scored (the query's), so a candidate's
    # duration ratio can be stated against the cycle (audit MATCH-DECIDE-13).
    query_duration_s: float = 0.0
    # Issue #486: with live member templates, what the end gates read: the
    # single-template ranking's own winner, its confidence, expected duration,
    # ambiguity and #288 prefix-landscape verdict (``_single_template_gate``).
    # None everywhere else, where they read the result's own fields. The member
    # ranking (best_profile, confidence, is_ambiguous) is what is displayed and
    # what the switching rules read.
    gate_profile: str | None = None
    gate_confidence: float | None = None
    gate_expected_duration: float | None = None
    gate_ambiguous: bool | None = None
    gate_prefix_full_shape: bool | None = None
    # The programmes an ambiguous match is torn between, as ``(name, expected
    # duration s)``: every candidate within MATCH_AMBIGUITY_MARGIN of the top
    # (a Stage-5 family expanded to its members), winner first, for the hazard end
    # gate (`hazard_pause_catalogue`). None when the ambiguity does not come from
    # the margin (a Stage-5 safeguard), so no set of candidates explains it.
    # ``gate_contenders`` is the same for the ranking the end gates read (#486).
    ambiguity_contenders: tuple[tuple[str, float], ...] | None = None
    gate_contenders: tuple[tuple[str, float], ...] | None = None
    # Per-run expected duration (2026-11-03 audit, item 2): the gate profile's
    # members nearest this run in energy over the elapsed stretch
    # (``analysis.nearest_member_duration``), for the end gates; None unless they
    # agree, and on every path without the live gate view.
    gate_run_expected: float | None = None
    # The profiles Stage 1's lower bound rejected (``min_duration_ratio``,
    # ``analysis.stage1_min_ratio_rejected``): the cycle is still too short a
    # part of them to compare, so they are missing from the ranking whatever they
    # would have scored. The #530 check reads a pick rejected here as no
    # evidence, not as one ranked below the list (PR #529 review).
    min_ratio_rejected: tuple[str, ...] = ()

    @property
    def label_confidence(self) -> float:
        """The confidence a LABEL / persistence decision may rely on.

        Identical to ``confidence`` for every match except a Stage-5 group win
        whose selected member scored lower than the sibling whose score became the
        group's. There, labelling the cycle makes it evidence for the *selected*
        member, so the bar has to be what that member earned itself, not what its
        sibling did. Both numbers are blended pipeline scores over the same trace,
        so they are directly comparable (unlike ``stage5_member_fit``, which is
        Stage-2 only). ``min`` is defensive: the group score is by construction the
        max over the members, so it is already the larger of the two.

        Falls back to ``confidence`` when the member has no score of its own (the
        matcher rejected it at Stage 1, yet Stage 5 still selected it) - there is no
        comparable number to gate on, and the existing ambiguity / overrun guards
        still apply.
        """
        if self.member_confidence is None:
            return self.confidence
        return min(self.confidence, self.member_confidence)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary with JSON-serializable types, excluding heavy arrays."""
        def _convert(obj: Any) -> Any:
            if isinstance(obj, np.generic):
                return cast(np.generic, obj).item()
            if isinstance(obj, np.ndarray):
                # Fallback for unexpected arrays: just describe shape
                arr = cast(np.ndarray[Any, Any], obj)
                return f"<array shape={arr.shape}>"
            if isinstance(obj, dict):
                # Exclude huge raw data arrays from cycle candidates
                obj_dict = cast(dict[str, Any], obj)
                return {
                    k: _convert(v)
                    for k, v in obj_dict.items()
                    if k not in ("current", "sample", "metrics", "warping_path")
                }
            if isinstance(obj, list):
                obj_list = cast(list[Any], obj)
                return [_convert(v) for v in obj_list]
            if dataclasses.is_dataclass(obj):
                return text_type_safe_asdict(obj)
            return obj

        def text_type_safe_asdict(d_obj: Any) -> dict[str, Any]:
            return {f.name: _convert(getattr(d_obj, f.name)) for f in dataclasses.fields(d_obj)}

        return text_type_safe_asdict(self)



def _safe_file_size_kb(path: str) -> float:
    """Return the size of ``path`` in KiB, or 0.0 if it cannot be read.

    Runs blocking os.path calls; intended to be offloaded to the executor.
    """
    try:
        return os.path.getsize(path) / 1024 if os.path.exists(path) else 0.0
    except OSError:
        return 0.0


def _envelope_y(raw: list[Any] | None) -> np.ndarray:
    """The y column of a stored envelope curve.

    Envelope curves persist as ``[[t, y], ...]``; tolerate a bare ``[y, ...]``
    list so a hand-built or older envelope still reads.
    """
    if not raw:
        return np.array([], dtype=float)
    try:
        return np.asarray(
            [p[1] if isinstance(p, (list, tuple)) else p for p in raw], dtype=float
        )
    except (TypeError, ValueError, IndexError, OverflowError):
        return np.array([], dtype=float)


def decompress_power_data(cycle: CycleDict) -> list[tuple[float, float]]:
    """Return power data as ``[(offset_seconds, power), ...]`` for a cycle.

    Handles both the current canonical ``[offset_float, power]`` format and the
    legacy ``(iso_str, power)`` format transparently.  Returns an empty list if
    data is missing or malformed.
    """
    raw = cycle.get("power_data", [])
    if not isinstance(raw, list) or not raw:
        return []

    start_time_raw = cycle.get("start_time")
    start_time_iso: str | None = start_time_raw if isinstance(start_time_raw, str) and start_time_raw else None
    if isinstance(start_time_raw, datetime):
        start_time_iso = start_time_raw.isoformat()
    offsets = power_data_to_offsets(cast(list[list[Any] | tuple[Any, ...]], raw), start_time_iso)
    return [(float(o), float(p)) for o, p in offsets]


def cycle_report_energy_wh(cycle: Mapping[str, Any]) -> float:
    """User-facing energy (Wh): the meter figure when one was captured, else the
    integrated ``energy_wh`` (issue #316). Cost, lifetime totals, notifications and
    the panel use this; matching, ML and envelopes always use ``energy_wh``."""
    meter = cycle.get("energy_meter_wh")
    if meter is not None:
        try:
            value = float(meter)
            if math.isfinite(value):
                return value
        except (ValueError, TypeError, OverflowError):
            pass
    try:
        value = float(cycle.get("energy_wh", 0.0))
    except (ValueError, TypeError, OverflowError):
        return 0.0
    # A non-finite figure (an imported Infinity) would poison every total it reaches.
    return value if math.isfinite(value) else 0.0


def _price_window(
    timeline: Any, start_off: float, end_off: float
) -> list[tuple[float, float]]:
    """A cycle's frozen price timeline cut to ``[start_off, end_off]`` and re-based
    to ``start_off``: the price in force at ``start_off`` opens it at 0, the changes
    inside follow. Empty when no price is known at ``start_off``."""
    try:
        points = sorted((float(o), float(p)) for o, p in timeline)
    except (TypeError, ValueError, OverflowError):
        return []
    anchor: float | None = None
    window: list[tuple[float, float]] = []
    for off, price in points:
        if off <= start_off:
            anchor = price
        elif off <= end_off:
            window.append((off - start_off, price))
    if anchor is None:
        return []
    return compact_price_timeline(
        [(0.0, anchor), *window],
        max_points=PRICE_TIMELINE_MAX_POINTS,
        decimals=PRICE_TIMELINE_PRICE_DECIMALS,
    )


def _set_dynamic_cost(cycle: CycleDict, points: list[tuple[float, float]]) -> bool:
    """Cost ``cycle`` against ``points`` (offsets from its start) the way the live
    cycle end does (manager._async_apply_dynamic_cost). True when it worked."""
    xy = decompress_power_data(cycle)
    if len(xy) < 2 or not points:
        return False
    ts = np.asarray([t for t, _ in xy], dtype=float)
    power = np.asarray([pw for _, pw in xy], dtype=float)
    result = cycle_cost(
        ts, power, points,
        max_gap_s=energy_gap_threshold_s(ts),
        report_wh=cycle_report_energy_wh(cycle),
    )
    if result is None:
        return False
    cost, effective = result
    cycle["cost"] = round(cost, 4)
    cycle["energy_price"] = round(effective, 6)
    cycle["energy_price_mode"] = "dynamic"
    cycle["price_timeline"] = [[round(o, 1), pr] for o, pr in points]
    return True


def carry_cycle_cost(
    piece: CycleDict,
    parent: CycleDict,
    start_off: float,
    end_off: float,
    logger: logging.Logger | logging.LoggerAdapter[Any] = _LOGGER,
) -> None:
    """Give a piece split out of ``parent`` its own cost (#471).

    The piece is charged at the price its parent was charged at: the slice of the
    parent's frozen price timeline for a time-weighted cost, else the parent's
    single price. A parent with no cost gives the piece none. Never raises."""
    try:
        if parent.get("cost") is None:
            return
        for key in ("cost", "energy_price", "energy_price_mode", "price_timeline"):
            piece.pop(key, None)
        timeline = parent.get("price_timeline")
        if parent.get("energy_price_mode") == "dynamic" and timeline:
            if _set_dynamic_cost(piece, _price_window(timeline, start_off, end_off)):
                return
        price = parent.get("energy_price")
        if price is None:
            return
        price_f = float(price)
        piece["energy_price"] = price_f
        piece["energy_price_mode"] = "fixed"
        piece["cost"] = round(cycle_report_energy_wh(piece) / 1000.0 * price_f, 4)
    except (TypeError, ValueError, OverflowError):
        logger.debug("Could not carry the cost onto a split cycle", exc_info=True)


def water_series_litres(values: Sequence[float]) -> float | None:
    """Litres a meter series counted (#579): every rise summed, as Home
    Assistant's total_increasing statistics do. A drop of more than
    ``WATER_RESET_TOLERANCE_L`` (or 0.5 % of the reading) is a reset, from which
    the next reading counts from zero (a daily utility meter, a counter that
    restarted); a smaller dip is rounding and changes nothing. None for an empty
    series. Pure, never raises."""
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    total = 0.0
    high = vals[0]
    for value in vals[1:]:
        if value >= high:
            total += value - high
            high = value
        elif high - value > max(WATER_RESET_TOLERANCE_L, 0.005 * abs(high)):
            total += max(value, 0.0)
            high = value
    return total


def cycle_water_fields(
    *,
    series: Sequence[float] | None = None,
    start_l: float | None = None,
    end_l: float | None = None,
    status: str | None = None,
    fresh: bool | None = None,
    duration_s: float | None = None,
    price_per_m3: float | None = None,
    dedicated: bool = False,
    meter: str | None = None,
) -> dict[str, Any]:
    """A finished run's water fields (#579).

    The litres come from the meter's recorded ``series`` over the run (resets
    counted, ``water_series_litres``) when it holds two readings or more, else
    from the two readings ``start_l`` / ``end_l`` (a drop is then a ``reset``
    with no total). ``status`` forces a reason (``unit``, ``purged``).
    ``fresh``: whether the meter had reported within ``WATER_METER_STALE_S`` when
    the run ended; False with nothing counted gives ``stale`` (a silent or dead
    meter, not a dry run; a meter that reports only on change and counted the
    run's water stays ``ok``), None (an edit, read later) makes an unchanged
    meter ``no_change`` rather than 0 L. A total past
    the ``WATER_IMPLAUSIBLE_*`` limits is ``implausible``. Only ``ok`` carries a
    price and a cost; a non-ok total keeps its raw ``water_l`` for the panel.
    Pure, never raises."""
    out: dict[str, Any] = {
        "water_scope": WATER_SCOPE_APPLIANCE if dedicated else WATER_SCOPE_HOUSEHOLD,
    }
    if meter:
        out["water_meter"] = meter
    if status:
        out["water_status"] = status
        return out
    litres: float | None = None
    try:
        vals = [float(v) for v in (series or []) if v is not None]
        vals = [v for v in vals if math.isfinite(v)]
        if len(vals) >= 2:
            litres = water_series_litres(vals)
        elif start_l is not None and end_l is not None:
            start, end = float(start_l), float(end_l)
            if math.isfinite(start) and math.isfinite(end):
                if start - end > max(WATER_RESET_TOLERANCE_L, 0.005 * abs(start)):
                    out["water_status"] = WATER_STATUS_RESET
                    return out
                litres = max(end - start, 0.0)
    except (TypeError, ValueError, OverflowError):
        litres = None
    if litres is None:
        out["water_status"] = WATER_STATUS_MISSING
        return out
    litres = round(litres, 1)
    out["water_l"] = litres
    if fresh is False and litres <= 0.0:
        out["water_status"] = WATER_STATUS_STALE
        return out
    minutes = None
    try:
        if duration_s is not None and float(duration_s) > 0:
            minutes = float(duration_s) / 60.0
    except (TypeError, ValueError, OverflowError):
        minutes = None
    if litres > WATER_IMPLAUSIBLE_MAX_L or (
        minutes is not None and minutes >= 1.0 and litres / minutes > WATER_IMPLAUSIBLE_L_PER_MIN
    ):
        out["water_status"] = WATER_STATUS_IMPLAUSIBLE
        return out
    if litres <= 0.0 and fresh is None:
        out["water_status"] = WATER_STATUS_NO_CHANGE
        return out
    out["water_status"] = WATER_STATUS_OK
    try:
        price = None if price_per_m3 is None else float(price_per_m3)
    except (TypeError, ValueError, OverflowError):
        price = None
    if price is not None and math.isfinite(price):
        out["water_price"] = round(price, 6)
        out["water_cost"] = round(litres / 1000.0 * price, 4)
    return out


def profile_water_stats(cycles: list[dict[str, Any]]) -> dict[str, Any]:
    """Water statistics of a program's runs (#579): ``water_n`` runs with a meter
    total, their average, min, max and total litres, and the average water cost
    over the runs with one. Every figure None when no run has a total. Pure,
    never raises."""
    out: dict[str, Any] = {
        "water_n": 0, "avg_water_l": None, "min_water_l": None, "max_water_l": None,
        "total_water_l": None, "avg_water_cost": None,
    }
    try:
        litres = [
            float(c["water_l"]) for c in cycles
            if isinstance(c, dict) and c.get("water_status") == WATER_STATUS_OK
            and c.get("water_l") is not None
        ]
        litres = [v for v in litres if math.isfinite(v)]
        if not litres:
            return out
        total = sum(litres)
        out.update(
            water_n=len(litres),
            avg_water_l=round(total / len(litres), 1),
            min_water_l=round(min(litres), 1),
            max_water_l=round(max(litres), 1),
            total_water_l=round(total, 1),
        )
        costs = [
            float(c["water_cost"]) for c in cycles
            if isinstance(c, dict) and c.get("water_status") == WATER_STATUS_OK
            and c.get("water_cost") is not None
        ]
        costs = [v for v in costs if math.isfinite(v)]
        if costs:
            out["avg_water_cost"] = round(sum(costs) / len(costs), 4)
    except (TypeError, ValueError, OverflowError):
        pass
    return out


def merge_cycle_water(merged: CycleDict, parts: list[dict[str, Any]]) -> None:
    """Water of a cycle merged from ``parts`` (#579), each part's ``water_*``
    fields as they stood before the merge: the sum of their litres (a
    ``no_change`` part counts 0) and of their costs, when every part had a
    figure. Otherwise no water fields. The merge handler then reads the whole
    merged span, gaps included, from the recorder and keeps this sum only when
    the recorder cannot. Never raises."""
    try:
        for key in WATER_CYCLE_FIELDS:
            merged.pop(key, None)
        if not parts or any(
            p.get("water_status") not in (WATER_STATUS_OK, WATER_STATUS_NO_CHANGE) for p in parts
        ):
            return
        if all(p.get("water_status") == WATER_STATUS_NO_CHANGE for p in parts):
            return
        litres = sum(
            float(p["water_l"]) for p in parts if p.get("water_status") == WATER_STATUS_OK
        )
        merged["water_l"] = round(litres, 1)
        merged["water_status"] = WATER_STATUS_OK
        for key in ("water_scope", "water_meter"):
            values = {p.get(key) for p in parts}
            if len(values) == 1 and None not in values:
                merged[key] = next(iter(values))
        priced = [p for p in parts if p.get("water_status") == WATER_STATUS_OK]
        if priced and all(p.get("water_cost") is not None for p in priced):
            cost = sum(float(p["water_cost"]) for p in priced)
            merged["water_cost"] = round(cost, 4)
            if litres > 0:
                merged["water_price"] = round(cost * 1000.0 / litres, 6)
    except (TypeError, ValueError, OverflowError, KeyError):
        for key in WATER_CYCLE_FIELDS:
            merged.pop(key, None)


def merge_cycle_cost(
    merged: CycleDict,
    parts: list[dict[str, Any]],
    logger: logging.Logger | logging.LoggerAdapter[Any] = _LOGGER,
) -> None:
    """Cost of a cycle merged from ``parts`` (#471): the sum of the parts' costs,
    each already charged at its own price. ``parts`` are the parts' pricing as it
    stood before the merge: ``offset`` (start, s after the merged start),
    ``cost``, ``energy_price``, ``energy_price_mode``, ``price_timeline``. Leaves
    no cost when any part had none. Never raises."""
    try:
        for key in ("cost", "energy_price", "energy_price_mode", "price_timeline"):
            merged.pop(key, None)
        if not parts or any(p.get("cost") is None for p in parts):
            return
        total = sum(float(p["cost"]) for p in parts)
        modes = {p.get("energy_price_mode") or "fixed" for p in parts}
        prices = {p.get("energy_price") for p in parts}
        merged["cost"] = round(total, 4)
        if modes == {"fixed"} and len(prices) == 1 and None not in prices:
            merged["energy_price"] = float(next(iter(prices)))
            merged["energy_price_mode"] = "fixed"
            return
        kwh = cycle_report_energy_wh(merged) / 1000.0
        if kwh > 0:
            merged["energy_price"] = round(total / kwh, 6)
        merged["energy_price_mode"] = "dynamic"
        timeline: list[tuple[float, float]] = []
        for part in parts:
            pts = part.get("price_timeline")
            if pts:
                timeline.extend(
                    (float(part["offset"]) + float(o), float(pr)) for o, pr in pts
                )
            elif part.get("energy_price") is not None:
                timeline.append((float(part["offset"]), float(part["energy_price"])))
        if timeline:
            merged["price_timeline"] = [
                [round(o, 1), pr]
                for o, pr in compact_price_timeline(
                    sorted(timeline),
                    max_points=PRICE_TIMELINE_MAX_POINTS,
                    decimals=PRICE_TIMELINE_PRICE_DECIMALS,
                )
            ]
    except (TypeError, ValueError, OverflowError, KeyError):
        logger.debug("Could not merge cycle costs", exc_info=True)


def earliest_sustained_quiet_offset(
    cycles: list[CycleDict],
    stop_threshold_w: float,
    min_quiet_span_s: float,
    min_clean_cycles: int,
    min_peak_ratio: float = TERMINAL_DROP_MIN_PEAK_RATIO,
) -> float | None:
    """Smallest elapsed offset (s) at which any *completed* cycle legitimately went
    quiet: its first sustained (>= ``min_quiet_span_s``) near-zero
    (< ``stop_threshold_w``) span, or its own end.

    This is the device's learned "we have never legitimately been quiet before
    this many seconds into a cycle" baseline, used by the opt-in terminal-drop
    detector: a hard cliff-to-~0 that begins *earlier* than this is anomalous and
    almost certainly a real stop rather than a soak pause.

    **A completed cycle's end is a legitimate quiet onset too (#516).** Only a
    dishwasher stores the quiet after its last activity (``keep_tail``); every
    other type's trace is cut there, so on a washer without sub-threshold pauses
    only an odd late quiet (the standby tail of an over-long run read at a raised
    Stop Threshold) seeded the baseline, later than every normal end, and each
    normal end fired as a terminal drop. The end counted is where the trailing
    quiet begins (the last active reading when the trace is cut there), and only
    of a cycle that was clearly on (peak >= ``min_peak_ratio`` x the stop
    threshold, ``is_terminal_drop``'s own bar): a stored few-watt blip must not
    stand for a programme that ended. The end only CAPS a baseline the quiet
    spans set; it never creates one, so the change can only remove fires.

    Only ``completed`` cycles seed the baseline - interrupted / force-stopped /
    terminal-drop cycles are exactly the anomalies we are trying to catch, so
    including them would poison the baseline and suppress detection. Returns
    ``None`` when there are fewer than ``min_clean_cycles`` completed cycles with
    usable traces, so the caller keeps the proven slow end-detection.

    Using the strict *minimum* (rather than a higher percentile) is deliberately
    conservative: one cycle that happened to go quiet early only lowers the
    baseline, making the detector fire *less* often - never more.
    """
    if not cycles:
        return None
    earliest: float | None = None
    earliest_end: float | None = None
    min_peak = min_peak_ratio * max(stop_threshold_w, 1.0)
    clean = 0
    for cycle in cycles:
        if cycle.get("status") != "completed":
            continue
        points = decompress_power_data(cycle)
        if not points:
            continue
        clean += 1
        span_start: float | None = None
        first_quiet: float | None = None
        last_active: float | None = None
        peak = 0.0
        for offset, power in points:
            if power < stop_threshold_w:
                if span_start is None:
                    span_start = offset
                elif first_quiet is None and (offset - span_start) >= min_quiet_span_s:
                    first_quiet = span_start
            else:
                span_start = None
                last_active = offset
                peak = max(peak, power)
        if first_quiet is not None and (earliest is None or first_quiet < earliest):
            earliest = first_quiet
        # The end as the live check reads a drop: where the trailing quiet run
        # begins, or the last active reading of a trace cut there.
        end = span_start if span_start is not None else last_active
        if (
            end is not None
            and last_active is not None
            and peak >= min_peak
            and (earliest_end is None or end < earliest_end)
        ):
            earliest_end = end
    if clean < min_clean_cycles:
        return None
    if earliest is not None and earliest_end is not None:
        return min(earliest, earliest_end)
    return earliest


def device_active_peak_range(
    cycles: list[CycleDict], min_clean_cycles: int
) -> tuple[float, float] | None:
    """(min_peak, max_peak) across the device's **completed** cycles.

    The peak of a cycle is its maximum power.  This is the device's learned
    "power levels we have produced before" band, used by the terminal-drop
    familiarity gate: a running cycle peaking outside this range (widened by a
    tolerance) is drawing power unlike anything in its history and may be a new
    program, so an early drop on it is deferred rather than assumed terminal.

    Returns ``None`` below ``min_clean_cycles`` completed cycles with usable
    traces (same guard as the quiet-offset baseline)."""
    peaks: list[float] = []
    for cycle in cycles:
        if cycle.get("status") != "completed":
            continue
        points = decompress_power_data(cycle)
        if not points:
            continue
        peaks.append(max(p for _, p in points))
    if len(peaks) < min_clean_cycles:
        return None
    return (min(peaks), max(peaks))


def terminal_drop_baseline(
    cycles: list[CycleDict],
    stop_threshold_w: float,
    min_quiet_span_s: float,
    min_clean_cycles: int,
    min_peak_ratio: float = TERMINAL_DROP_MIN_PEAK_RATIO,
) -> tuple[float | None, tuple[float, float] | None]:
    """Combined ``(earliest_quiet_offset, peak_range)`` baseline.

    Pure (no store / no I/O beyond decompressing the passed-in cycle traces), so
    the manager can offload the whole per-cycle scan to an executor thread in one
    hop instead of decompressing every trace on the event loop (issue #311)."""
    earliest = earliest_sustained_quiet_offset(
        cycles, stop_threshold_w, min_quiet_span_s, min_clean_cycles, min_peak_ratio
    )
    peak_range = device_active_peak_range(cycles, min_clean_cycles)
    return earliest, peak_range


def is_terminal_drop(
    points: list[tuple[float, float]],
    earliest_quiet: float | None,
    peak_range: tuple[float, float] | None,
    stop_threshold_w: float,
    earliness_ratio: float,
    min_peak_ratio: float,
    peak_familiar_tol: float,
) -> bool:
    """Whether a running cycle's current low-power event is an anomalously-early
    terminal drop (plug pulled / cancelled) rather than a soak pause.

    Pure decision logic (no store / no I/O) so it is unit-testable in isolation;
    the manager wires the learned ``earliest_quiet`` / ``peak_range`` baselines
    and gates on the ML opt-in. All three checks must hold:

    * **Clearly ON** - the cycle peaked >= ``min_peak_ratio`` x stop-threshold
      (a low-power idling device can't trip it).
    * **Familiar** - the peak is within the device's historical peak range
      widened by ``peak_familiar_tol``.  A peak outside that band means the cycle
      is drawing power unlike anything seen before (possibly a new program), so
      we DEFER (return ``False``) rather than assume a stop.
    * **Anomalous** - the trailing sub-threshold span began at an offset
      ``< earliest_quiet * earliness_ratio`` - earlier than this device has ever
      legitimately gone quiet.

    Returns ``False`` (keep the proven slow path) whenever a baseline is missing
    or any check fails."""
    if not points or earliest_quiet is None or peak_range is None:
        return False
    peak = max(p for _, p in points)
    if peak < min_peak_ratio * max(stop_threshold_w, 1.0):
        return False
    lo, hi = peak_range
    if not (lo * (1.0 - peak_familiar_tol) <= peak <= hi * (1.0 + peak_familiar_tol)):
        return False
    drop_start: float | None = None
    for offset, power in points:
        if power < stop_threshold_w:
            if drop_start is None:
                drop_start = offset
        else:
            drop_start = None
    if drop_start is None:
        return False
    return drop_start < earliest_quiet * earliness_ratio


def compress_power_data(cycle: CycleDict) -> list[Any] | None:
    """Compress cycle power data to [offset, power] format (Module-level helper).

    Returns the compressed list structure or None if compression failed/not needed.
    """
    raw_data_raw = cycle.get("power_data")
    if not isinstance(raw_data_raw, list) or not raw_data_raw:
        return None
    raw_data = cast(list[Any], raw_data_raw)

    # Check if already compressed (first element is number or mixed format)
    first = raw_data[0]
    if isinstance(first, (int, float)):
        # Already flat list (very old format?) or specific compression
        return None
    if isinstance(first, (list, tuple)):
        first_seq = cast(list[Any] | tuple[Any, ...], first)
        if len(first_seq) == 2 and isinstance(first_seq[0], (int, float)):
            # Already compressed [offset, power]
            return None

    # Proceed with compression from [iso_string, power]
    if "start_time" not in cycle:
        return None

    try:
        start_ts = _value_to_timestamp(cycle.get("start_time"))
        if start_ts is None:
            return None
        compressed: list[list[float]] = []

        last_saved_p = -999.0
        last_saved_t = -999.0

        for i, entry in enumerate(raw_data):
            if isinstance(entry, (list, tuple)):
                entry_seq = cast(list[Any] | tuple[Any, ...], entry)
                if len(entry_seq) != 2:
                    continue
                t_str, p_val_raw = entry_seq
                try:
                    # Handle both ISO string and potential timestamp float
                    t = _value_to_timestamp(t_str)
                    if t is None:
                        continue

                    p_val = float(p_val_raw)
                    offset = round(t - start_ts, 1)
                    if offset < 0:
                        offset = 0.0

                    # Save first and last
                    is_endpoint = i == 0 or i == len(raw_data) - 1

                    # Downsample: change > 1W or gap > 60s
                    if (
                        is_endpoint
                        or abs(p_val - last_saved_p) > 1.0
                        or (offset - last_saved_t) > 60
                    ):
                        compressed.append([offset, round(p_val, 1)])
                        last_saved_p = p_val
                        last_saved_t = offset

                except (ValueError, TypeError, OverflowError):
                    continue
        return compressed
    except Exception:
        return None


class StoreRetiredError(RuntimeError):
    """A write the caller reports as done reached a store its entry unloaded.

    Raised by ``ProfileStore.async_save(required=True)`` (an import, an undo)
    and by the restore-point write: the write is skipped, as every write of a
    retired store, and the caller must not report success. Background work
    stays silent (PR #529 review)."""

    def __init__(
        self,
        message: str = (
            "The appliance was reloaded during this operation, so nothing was "
            "saved. Run it again."
        ),
    ) -> None:
        super().__init__(message)


def raw_cycle_durations(cycles: Iterable[CycleDict]) -> list[float]:
    """The lengths a rebuild with no envelope falls back to: each run's duration
    correction, else its duration, runs over a minute only. Shared with the
    Playground's replay (PR #558 review). A correction that is no positive length
    (an imported or hand-edited store) leaves the run's duration, as the envelope
    build reads it (PR #558 review)."""
    out: list[float] = []
    for c in cycles:
        manual = c.get("manual_duration")
        d = _sane_manual_duration(manual, 0.0) if manual else None
        if d is None:
            try:
                d = float(c.get("duration", 0) or 0)
            except (TypeError, ValueError, OverflowError):
                continue  # a value no float holds: an imported or hand-edited store
        if math.isfinite(d) and d > 60:
            out.append(d)
    return out


class WashDataStore(Store[JSONDict]):
    """Store implementation with migration support.

    Since v19 the file holds each cycle's ``power_data`` / ``debug_data`` and each
    envelope as compact JSON text (``trace_codec``): every write goes through an
    encoded shallow copy of the payload and every load is decoded, so memory never
    holds the text.

    ``retired`` is set once its entry has unloaded (``ProfileStore.async_retire``):
    the replacement writes the same key, so a write from this one would overwrite
    newer data (PR #529 review).
    """

    retired = False

    def __init__(
        self, *args: Any, logger: logging.Logger | logging.LoggerAdapter[Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        # The device's adapter when a ProfileStore owns it, so a skipped write
        # names the appliance (PR #529 review).
        self._device_logger = logger if logger is not None else _LOGGER

    async def async_load(self) -> JSONDict | None:
        """Load (and migrate) the store, with every compact field decoded."""
        data = await super().async_load()
        if isinstance(data, dict):
            # Off the loop: one parse per trace and envelope (~0.1 s on tron4r's
            # 17 MB store). Nothing else holds `data` yet.
            await self.hass.async_add_executor_job(decode_store_payload, data)
        return data

    async def async_save(self, data: JSONDict) -> None:
        """Write ``data`` with its traces and envelopes compact; ``data`` is not changed."""
        if self.retired:
            self._device_logger.debug(
                "Write to %s from an unloaded entry's store skipped", self.key
            )
            return
        if self.hass.state is CoreState.stopping:
            # HA defers this one to its final write, which serialised `data` as it
            # is THEN: encode then too (the override below wraps the function).
            self.async_delay_save(lambda: data)
            return
        await super().async_save(encode_store_payload(data))

    @callback
    def async_delay_save(
        self, data_func: Callable[[], JSONDict], delay: float = 0
    ) -> None:
        """Debounced write; encodes the store as it is when the write fires."""
        if self.retired:
            self._device_logger.debug(
                "Write to %s from an unloaded entry's store skipped", self.key
            )
            return
        super().async_delay_save(lambda: encode_store_payload(data_func()), delay)

    async def _async_migrate_func(
        self,
        old_major_version: int,
        old_minor_version: int,  # pylint: disable=unused-argument
        old_data: JSONDict,
    ) -> JSONDict:
        """Migrate data to the new version."""
        # Whatever version the file claims, every step below reads decoded traces
        # and envelopes.
        # Only a round trip through an older build leaves compact text in an older
        # file (it loads a v19 file without decoding it and writes it back as its
        # own version); a store written by any older build has none.
        decode_store_payload(old_data)

        if old_major_version < 2:
            _LOGGER.info("Migrating storage from v%s to v2", old_major_version)
            # Logic moved from ProfileStore._migrate_v1_to_v2
            cycles_raw = old_data.get("past_cycles", [])
            cycles = cast(list[dict[str, Any]], cycles_raw) if isinstance(cycles_raw, list) else []
            migrated_cycles = 0
            for cycle in cycles:
                if "signature" not in cycle and cycle.get("power_data"):
                    try:
                        # decompress_power_data now returns [(offset_seconds, power), ...]
                        tuples = decompress_power_data(cycle)
                        if tuples and len(tuples) > 10:
                            ts_arr = np.array([t for t, _ in tuples])
                            p_arr = np.array([p for _, p in tuples])
                            sig = compute_signature(ts_arr, p_arr)
                            cycle["signature"] = dataclasses.asdict(sig)
                            migrated_cycles += 1
                    except Exception as e:  # pylint: disable=broad-exception-caught
                        _LOGGER.warning(
                            "Failed to migrate signature for cycle %s: %s", cycle.get("id"), e
                        )

            _LOGGER.info(
                "Migration v1->v2: Computed signatures for %s cycles", migrated_cycles
            )

        if old_major_version < 3:
            _LOGGER.info("Migrating storage from v%s to v3", old_major_version)
            cycles_raw = old_data.get("past_cycles", [])
            profiles_raw = old_data.get("profiles", {})
            cycles = cast(list[dict[str, Any]], cycles_raw) if isinstance(cycles_raw, list) else []
            profiles = cast(dict[str, dict[str, Any]], profiles_raw) if isinstance(profiles_raw, dict) else {}
            migrated_count = 0

            # 1. Migrate Power Data to canonical offset format & ensure status
            for cycle in cycles:
                if "status" not in cycle:
                    cycle["status"] = "completed"

                if cycle.get("power_data") and isinstance(cycle["power_data"], list):
                    try:
                        if migrate_power_data_to_offsets(cycle):
                            migrated_count += 1
                    except Exception as e:
                        _LOGGER.warning(
                            "Failed to migrate power data for cycle %s: %s",
                            cycle.get("id"),
                            e,
                        )

            # 2. Ensure Device Type in Profiles
            for profile in profiles.values():
                if "device_type" not in profile:
                    profile["device_type"] = "washing_machine"

            _LOGGER.info(
                "Migration v2->v3: Migrated power data for %s cycles", migrated_count
            )

        if old_major_version < 4:
            _LOGGER.info("Migrating storage from v%s to v4", old_major_version)
            profiles = old_data.get("profiles", {})
            if isinstance(profiles, dict):
                for profile in cast(dict[str, dict[str, Any]], profiles).values():
                    phases = profile.get("phases")
                    if not isinstance(phases, list):
                        profile["phases"] = []

            custom = old_data.get("custom_phases")
            if not isinstance(custom, dict):
                old_data["custom_phases"] = {}

        if old_major_version < 5:
            _LOGGER.info("Migrating storage from v%s to v5", old_major_version)
            custom = old_data.get("custom_phases")
            if isinstance(custom, list):
                normalized: list[dict[str, Any]] = []
                seen: set[tuple[str, str]] = set()
                for item in cast(list[Any], custom):
                    if not isinstance(item, dict):
                        continue
                    item_dict = cast(dict[str, Any], item)
                    name = str(item_dict.get("name", "")).strip()
                    if not name:
                        continue
                    device_type = str(item_dict.get("device_type", "")).strip()
                    key = (name.casefold(), device_type.casefold())
                    if key in seen:
                        continue
                    seen.add(key)
                    normalized.append(
                        {
                            "name": name,
                            "description": str(item_dict.get("description", "")).strip(),
                            "device_type": device_type,
                            "created_at": item_dict.get("created_at") or dt_util.now().isoformat(),
                        }
                    )
                old_data["custom_phases"] = normalized
            elif isinstance(custom, dict):
                normalized: list[dict[str, Any]] = []
                seen: set[tuple[str, str]] = set()
                custom_dict = cast(dict[str, Any], custom)
                for legacy_device_type, phase_list in custom_dict.items():
                    if not isinstance(phase_list, list):
                        continue
                    for item in cast(list[Any], phase_list):
                        if not isinstance(item, dict):
                            continue
                        item_dict = cast(dict[str, Any], item)
                        name = str(item_dict.get("name", "")).strip()
                        if not name:
                            continue
                        device_type = str(legacy_device_type or "").strip()
                        key = (name.casefold(), device_type.casefold())
                        if key in seen:
                            continue
                        seen.add(key)
                        normalized.append(
                            {
                                "name": name,
                                "description": str(item_dict.get("description", "")).strip(),
                                "device_type": device_type,
                                "created_at": item_dict.get("created_at") or dt_util.now().isoformat(),
                            }
                        )
                old_data["custom_phases"] = normalized
            else:
                old_data["custom_phases"] = []

        if old_major_version < 6:
            _LOGGER.info("Migrating storage from v%s to v6", old_major_version)
            cycles_raw = old_data.get("past_cycles", [])
            cycles = cast(list[dict[str, Any]], cycles_raw) if isinstance(cycles_raw, list) else []
            flagged = _flag_recorded_cycles_golden(cycles)
            _LOGGER.info(
                "Migration v5->v6: flagged %s recorded cycle(s) as golden references", flagged
            )

        if old_major_version < 7:
            # The v6 step only ran when upgrading from below v6, so recorded
            # cycles on installs already at v6 (e.g. recorded by an older build
            # that didn't set the golden flag) were never tagged. Re-run the now
            # broadened backfill once so every historical recorded cycle is
            # recognised. Idempotent: already-golden cycles are skipped.
            _LOGGER.info("Migrating storage from v%s to v7", old_major_version)
            cycles_raw = old_data.get("past_cycles", [])
            cycles = cast(list[dict[str, Any]], cycles_raw) if isinstance(cycles_raw, list) else []
            flagged = _flag_recorded_cycles_golden(cycles)
            _LOGGER.info(
                "Migration v6->v7: tagged %s previously-unmarked recorded cycle(s) as golden",
                flagged,
            )

        if old_major_version < 8:
            # The v6->v7 backfill identified recordings only by the explicit
            # ``meta.source``/``original_samples`` marker, which OLD recordings
            # (made before that marker existed, ``meta: None``) do not carry — so
            # they stayed untagged. _is_recorded_cycle now also recognises them by
            # their structural signature (completed + no max_power/termination_reason).
            # Re-run the backfill once more so those old recordings are finally
            # tagged. Idempotent: already-golden cycles are skipped.
            _LOGGER.info("Migrating storage from v%s to v8", old_major_version)
            cycles_raw = old_data.get("past_cycles", [])
            cycles = cast(list[dict[str, Any]], cycles_raw) if isinstance(cycles_raw, list) else []
            flagged = _flag_recorded_cycles_golden(cycles)
            _LOGGER.info(
                "Migration v7->v8: tagged %s old recorded cycle(s) (no meta marker) as golden",
                flagged,
            )

        if old_major_version < 9:
            # Pre-initialize additive top-level keys so they are present from the
            # first load rather than appearing lazily on first use. Idempotent:
            # setdefault leaves existing values untouched.
            _LOGGER.info("Migrating storage from v%s to v9", old_major_version)
            old_data.setdefault("lifetime_energy_wh", 0.0)
            # Seed the monotonic lifetime cycle counter from the retained history so an
            # existing install does not start at 0 and re-fire past milestones (50/100/...)
            # on cycles it already completed. Matches the cycle_count fallback semantics.
            old_data.setdefault(
                "lifetime_cycle_count", len(old_data.get("past_cycles") or [])
            )
            old_data.setdefault("settings_changelog", [])
            old_data.setdefault("maintenance_log", [])

        if old_major_version < 10:
            # Reference cycles imported from the community store live in their own list,
            # never in past_cycles, so they can feed the envelope/matcher but can never
            # touch usage/energy stats. Additive + idempotent.
            _LOGGER.info("Migrating storage from v%s to v10", old_major_version)
            old_data.setdefault("reference_cycles", [])

        if old_major_version < 11:
            # Marker-only bump. It introduced a per-phase envelope cache for the
            # phase-resolved ETA, which 0.5.8 removed (register item 411); the step
            # stays so older stores still pass through it. No data is added,
            # removed, or altered here.
            _LOGGER.info("Migrating storage from v%s to v11 (phase-profile cache marker)",
                         old_major_version)

        if old_major_version < 12:
            # Cycles recovered from raw power history that predates the integration
            # (issue #344) get their own list. They are auto-detected and unverified, so
            # they belong in neither past_cycles (lifetime stats, ML training labels, the
            # feedback queue, retention eviction) nor reference_cycles (curated
            # community-store templates, golden by construction). Additive + idempotent.
            _LOGGER.info("Migrating storage from v%s to v12", old_major_version)
            old_data.setdefault("backfill_cycles", [])

        if old_major_version < 13:
            # Marker-only bump (register item 297). Smart Termination stored its own
            # confirmation delay as cycle time - measured at a median 12.6 min per
            # smart-terminated cycle across 375 cycles from 16 devices, and washing
            # machines at 22.7 min - so every profile learned from them carries an
            # inflated avg_duration (mean +5.3%, worst +20.2 min). That average is
            # also what drives the ETA and the Smart Termination gate, so the error
            # feeds itself.
            #
            # The repair cannot happen HERE: deciding where a cycle's real activity
            # ended requires `stop_threshold_w`, which lives in entry.options, and
            # this function sees only the store payload. So flag it and let
            # ProfileStore.async_repair_banked_tails do the work once the manager
            # has the config entry - the same split as the v10->v11 bump.
            _LOGGER.info(
                "Migrating storage from v%s to v13 (banked-tail repair marker)",
                old_major_version,
            )
            old_data.setdefault(BANKED_TAIL_REPAIR_KEY, True)

        if old_major_version < 14:
            # Marker-only, and deliberately an assignment, not a `setdefault`
            # (#424). The v13 repair has already run and cleared the key on every
            # 0.5.7 store, but it judged "did the drying already happen?" at the
            # stop threshold while the allowance it withholds is measured at a
            # fraction of the cycle's peak - so on #424's Beko it banked 10 min of
            # standby into every cycle instead of removing it, and it never
            # looked at a dishwasher's fallback-timeout finishes at all. Re-arm
            # it once so the corrected rule (`terminal_quiet_seen`) re-judges
            # history. Idempotent: the repair only ever trims, and re-running it
            # on a repaired cycle reclaims nothing.
            _LOGGER.info(
                "Migrating storage from v%s to v14 (banked-tail repair re-run)",
                old_major_version,
            )
            old_data[BANKED_TAIL_REPAIR_KEY] = True

        if old_major_version < 15:
            # Label provenance repair (audit MANAGER-01). Confirming or correcting a
            # cycle from the review queue set only `profile_name`, so the user's
            # answer kept the matcher's `label_source` and the panel's Auto-label
            # (overwrite=True) re-matched and replaced it, storing the answer as
            # `original_auto_label`. Pure data, idempotent: re-running finds every
            # answered cycle already stamped.
            summary = _repair_answered_feedback_provenance(old_data)
            _LOGGER.info(
                "Migrating storage from v%s to v15 (review-queue answers stamped "
                "manual: %d stamped, %d restored)",
                old_major_version, summary["stamped"], summary["restored"],
            )

        if old_major_version < 16:
            # Review queue cleanup (register item 433). Requests the 0.5.8 rule would
            # not raise - the cycle already carries the detected programme with a
            # clear margin and the programme is past warm-up - are dropped, as are
            # requests whose cycle is gone or was labelled by hand. Pure data,
            # idempotent: a second pass finds nothing left to drop.
            summary = _dismiss_unneeded_feedback(old_data)
            _LOGGER.info(
                "Migrating storage from v%s to v16 (review queue: %d dismissed, "
                "%d already answered by hand, %d without a stored cycle, %d kept)",
                old_major_version, summary["dismissed"], summary["answered"],
                summary["stale"], summary["kept"],
            )

        if old_major_version < 17:
            # The ML early match commit, the quality gate, the matcher weight tuner
            # and on-device training of every head but total_energy were removed in
            # 0.5.8; drop the state only they wrote. No cycle, label or review
            # answer is touched. Idempotent.
            summary = _drop_removed_ml_state(old_data)
            _LOGGER.info(
                "Migrating storage from v%s to v17 (removed ML state: %d ranking "
                "snapshots, matcher tuning %s, model records %s)",
                old_major_version, summary["ranking_snapshots"],
                "dropped" if summary["matching_config"] else "absent",
                summary["model_records"] or "none",
            )

        if old_major_version < 18:
            # #498: stored energy dropped every interval over 10x the MEDIAN report
            # gap, so a change-only plug's silent heater stretches counted as 0 W.
            # Re-integrate from the stored trace (pure data, idempotent) and arm the
            # envelope rebuild that refreshes avg_energy (#495) after setup.
            summary = _recompute_cycle_energy(old_data)
            old_data[CYCLE_ENERGY_REBUILD_KEY] = True
            _LOGGER.info(
                "Migrating storage from v%s to v18 (cycle energy re-integrated: "
                "%d of %d cycles changed, %+.0f Wh in total; %d kept, their energy "
                "did not come from their trace)",
                old_major_version, summary["changed"], summary["examined"],
                summary["delta_wh"], summary["kept"],
            )

        if old_major_version < 19:
            # Compact traces and envelopes on disk (`trace_codec`). Memory keeps the
            # decoded values (the decode at the top made sure of it); the file
            # changes: the write that follows every migration (Store.async_load saves
            # what this returns, the restore of a restore point saves too) stores each
            # cycle's power_data / debug_data and each envelope as compact JSON text,
            # every value bit-identical. Nothing is dropped or rewritten. Idempotent.
            fields, envelopes = count_compact_fields(old_data)
            _LOGGER.info(
                "Migrating storage from v%s to v19 (%d cycle traces and %d envelopes "
                "written compact)",
                old_major_version, fields, envelopes,
            )

        return old_data

#: Trained-model capabilities no longer trained on-device since 0.5.8: the early
#: match commit (C2) and the quality gate's head (C3), removed with their consumers,
#: and the end guard (C1) and remaining-time (C4) heads, whose consumers are frozen
#: off (audit ML-11). A promoted spec for one could never be retrained, so it goes;
#: the shipped quality / end baselines still score the panel's per-cycle health.
#: Only ``total_energy`` is trained (and kept).
_REMOVED_ML_CAPABILITIES = ("live_match", "quality", "end", "remaining_time")


def _export_predates_energy_recompute(meta: dict[str, Any]) -> bool:
    """Does this import payload predate the v18 energy re-integration (#498)?

    The import paths never run `_async_migrate_func`, so an older export brings its
    cycles' old energy with it. An unreadable version counts as old: the recompute
    is idempotent.
    """
    try:
        return int(meta.get("version") or 1) < 18
    except (TypeError, ValueError, OverflowError):
        return True


def _recompute_cycle_energy(data: JSONDict) -> dict[str, Any]:
    """Re-integrate ``energy_wh`` of every past and backfill cycle (#498).

    Uses ``integrate_cycle_wh``, the integrator every stored-energy writer uses
    since #498. Only a figure the old rule (``integrate_wh`` +
    ``energy_gap_threshold_s``) produced from this very trace is replaced: one that
    came from anywhere else (an import of rescaled or hand-edited data, an older
    integrator) is kept, as is a cycle without a usable trace. Where the cycle's
    reported energy is the integrated one (no meter reading), its cost moves with
    it. ``reference_cycles`` are left alone: a community download's trace is
    downsampled, and its energy is the uploader's. The lifetime odometer is not
    touched. Idempotent (a replaced figure no longer matches the old rule); never
    raises.
    """
    summary: dict[str, Any] = {"examined": 0, "changed": 0, "kept": 0, "delta_wh": 0.0}
    for key in ("past_cycles", "backfill_cycles"):
        cycles = data.get(key)
        if not isinstance(cycles, list):
            continue
        for cycle in cycles:
            if not isinstance(cycle, dict):
                continue
            try:
                xy = decompress_power_data(cycle)
                if len(xy) < 2:
                    continue
                summary["examined"] += 1
                ts = np.asarray([t for t, _ in xy], dtype=float)
                pw = np.asarray([p for _, p in xy], dtype=float)
                order = np.argsort(ts, kind="stable")
                ts, pw = ts[order], pw[order]
                new = round(integrate_cycle_wh(ts, pw), 3)
                if not math.isfinite(new):
                    continue
                raw_old = cycle.get("energy_wh")
                old = float(raw_old) if isinstance(raw_old, (int, float)) else None
                if old is not None and math.isfinite(old):
                    if abs(new - old) < 0.001:
                        continue
                    old_rule = integrate_wh(ts, pw, max_gap_s=energy_gap_threshold_s(ts))
                    if abs(old - old_rule) > max(0.5, 0.02 * abs(old_rule)):
                        summary["kept"] += 1
                        continue
                cycle["energy_wh"] = new
                summary["changed"] += 1
                summary["delta_wh"] += new - (old if old is not None and math.isfinite(old) else 0.0)
                if cycle.get("energy_meter_wh") is None and cycle.get("cost") is not None:
                    _rescale_cycle_cost(cycle, old, new)
            except Exception:  # noqa: BLE001 - one bad row must not stop the rest
                _LOGGER.debug("Energy recompute skipped a cycle", exc_info=True)
    return summary


def cycle_extension_points(
    trace_end_s: float,
    last_power: float,
    rows: list[tuple[float, float | None]],
    end_s: float,
    keepalive_s: float,
) -> tuple[list[list[float]], list[float]] | None:
    """The readings that carry a stored trace on to ``end_s`` (#536).

    ``rows`` are the power sensor's recorder rows as ``(offset_s, watts)`` from the
    cycle's start, None for an unavailable one; a row at or before
    ``trace_end_s`` is the state in force at the trace's end. The new end snaps to
    the last real reading at or before ``end_s`` (within the trim's whole-second
    tolerance), as a trim does. A change-only sensor records nothing while its
    value holds, so a silence longer than ``keepalive_s`` gets the keepalives the
    live watchdog would have stored (the held value every ``keepalive_s``), and
    they are returned as synthetic offsets; no keepalive is made across an
    unavailable stretch. The stored cycle then integrates the gap as a live
    trace does (the manager records no row for an unavailable state, and
    ``integrate_cycle_wh`` holds each reading to the next, dropping gaps over
    1 h). Offsets are on the trace's 0.1 s grid. None when no real
    reading lies after the trace's end. Pure; never raises.
    """
    try:
        trace_end = float(trace_end_s)
        limit = float(end_s) + _TRIM_SNAP_TOLERANCE_S
        step = float(keepalive_s)
        if not (math.isfinite(trace_end) and math.isfinite(limit)) or limit <= trace_end:
            return None
        if not math.isfinite(step) or step <= 0:
            step = math.inf
        held: float | None = float(last_power) if math.isfinite(float(last_power)) else None
        clean: list[tuple[float, float | None]] = []
        for offset, watts in rows:
            o = float(offset)
            if not math.isfinite(o):
                continue
            w = None if watts is None else float(watts)
            clean.append((o, w if w is not None and math.isfinite(w) else None))
        clean.sort(key=lambda r: r[0])
        for o, w in clean:
            if o <= trace_end:
                held = w
        after = [(o, w) for o, w in clean if trace_end < o <= limit]
        real = [o for o, w in after if w is not None]
        if not real:
            return None
        new_end = max(real)
        points: dict[int, list[float]] = {}
        synthetic: set[int] = set()
        prev = trace_end
        for o, w in after:
            if o > new_end:
                break
            if held is not None and math.isfinite(step):
                k = prev + step
                while k < o - 0.05:
                    key = round(k * 10)
                    if key > round(trace_end * 10):
                        points[key] = [round(k, 1), held]
                        synthetic.add(key)
                    k += step
            if w is None:
                held = None
            else:
                key = round(o * 10)
                points[key] = [round(o, 1), w]
                synthetic.discard(key)
                held = w
            prev = o
        out = [points[k] for k in sorted(points)]
        return out, [round(k / 10, 1) for k in sorted(synthetic)]
    except (TypeError, ValueError, OverflowError):
        return None


def _rescale_cycle_cost(cycle: CycleDict, old_wh: float | None, new_wh: float) -> None:
    """Move a cycle's cost with its re-integrated energy. A time-weighted cost is
    scaled (its prices are frozen with it); a fixed one is energy x price."""
    cost = float(cycle["cost"])
    price = cycle.get("energy_price")
    if cycle.get("energy_price_mode") != "dynamic" and isinstance(price, (int, float)):
        cycle["cost"] = round(new_wh / 1000.0 * float(price), 4)
    elif old_wh is not None and math.isfinite(old_wh) and old_wh > 0:
        cycle["cost"] = round(cost * new_wh / old_wh, 4)


def _drop_removed_ml_state(data: JSONDict) -> dict[str, Any]:
    """Drop the stored state of the ML parts removed in 0.5.8 (storage v17).

    ``match_ranking_history`` (the live_match training snapshots),
    ``matching_config`` (the matcher weight tuner's record) and the
    ``_REMOVED_ML_CAPABILITIES`` entries of ``ml_model_versions`` and
    ``ml_training_history``. Everything else, every cycle list and the
    ``total_energy`` record included, is left as it is. Never raises.
    """
    summary: dict[str, Any] = {
        "ranking_snapshots": 0, "matching_config": False, "model_records": [],
    }
    try:
        history = data.pop("match_ranking_history", None)
        if isinstance(history, list):
            summary["ranking_snapshots"] = len(history)
        summary["matching_config"] = bool(data.pop("matching_config", None))
        dropped: list[str] = []
        for key in ("ml_model_versions", "ml_training_history"):
            records = data.get(key)
            if not isinstance(records, dict):
                continue
            for cap in _REMOVED_ML_CAPABILITIES:
                if records.pop(cap, None) is not None:
                    dropped.append(f"{key}.{cap}")
        summary["model_records"] = dropped
    except Exception:  # pylint: disable=broad-exception-caught
        _LOGGER.debug("Dropping removed ML state failed", exc_info=True)
    return summary


def _repair_answered_feedback_provenance(data: JSONDict) -> dict[str, int]:
    """Stamp ``label_source="manual"`` on cycles the user answered in the review queue.

    For every ``feedback_history`` record where the user confirmed the detected
    programme or corrected it, the user's answer is ground truth:

    * the cycle still carries that answer -> stamp it ``manual``;
    * the panel's Auto-label replaced it (``label_source == "auto_label_service"``
      with the answer saved as ``original_auto_label``) -> put the answer back,
      keep the matcher's replacement as ``original_auto_label``, stamp ``manual``.

    A cycle relabelled by hand since (already ``manual``) and dismissed requests
    are left alone. Never raises.
    """
    summary = {"stamped": 0, "restored": 0}
    try:
        history = data.get("feedback_history")
        past = data.get("past_cycles")
        if not isinstance(history, dict) or not isinstance(past, list):
            return summary
        by_id = {c.get("id"): c for c in past if isinstance(c, dict)}
        for cycle_id, record in history.items():
            if not isinstance(record, dict):
                continue
            if record.get("user_confirmed"):
                answer = record.get("original_detected_profile")
            else:
                answer = record.get("corrected_profile")
            if not isinstance(answer, str) or not answer:
                continue
            cycle = by_id.get(record.get("cycle_id") or cycle_id)
            if cycle is None or cycle.get("label_source") == "manual":
                continue
            if cycle.get("profile_name") == answer:
                cycle["label_source"] = "manual"
                summary["stamped"] += 1
            elif (
                cycle.get("label_source") == "auto_label_service"
                and cycle.get("original_auto_label") == answer
            ):
                cycle["original_auto_label"] = cycle.get("profile_name")
                cycle["profile_name"] = answer
                cycle["label_source"] = "manual"
                summary["restored"] += 1
    except Exception:  # noqa: BLE001 - a repair must never cost the user their store
        _LOGGER.warning("Review-answer provenance repair failed", exc_info=True)
    return summary


def _dismiss_unneeded_feedback(data: JSONDict) -> dict[str, int]:
    """Drop pending review requests the 0.5.8 feedback rule would not raise.

    Kept: an unlabelled cycle (the label gate refused it), a cycle labelled with a
    different programme than the request names (two opinions, the user decides), a
    margin under ``MATCH_LABEL_MIN_MARGIN`` in the stored ranking, a ranking whose
    top is not the detected programme, and a programme still in warm-up.
    Dropped: everything else, plus requests whose cycle is no longer stored or was
    labelled by hand since. Nothing is written to ``feedback_history``: the user
    did not answer, so no answer is recorded and label provenance is unchanged.
    Never raises.
    """
    summary = {"dismissed": 0, "answered": 0, "stale": 0, "kept": 0}
    try:
        pending = data.get("pending_feedback")
        past = data.get("past_cycles")
        if not isinstance(pending, dict) or not isinstance(past, list):
            return summary
        by_id = {c.get("id"): c for c in past if isinstance(c, dict)}
        labelled = collections.Counter(
            c.get("profile_name") for c in past
            if isinstance(c, dict) and c.get("profile_name")
        )
        imported = {
            c.get("profile_name") for c in (data.get("reference_cycles") or [])
            if isinstance(c, dict) and c.get("profile_name")
        }
        for key, rec in list(pending.items()):
            if not isinstance(rec, dict):
                continue
            cycle = by_id.get(rec.get("cycle_id") or key)
            if cycle is None:
                del pending[key]
                summary["stale"] += 1
                continue
            if cycle.get("label_source") == "manual":
                del pending[key]
                summary["answered"] += 1
                continue
            detected = rec.get("detected_profile")
            ranking = [r for r in (rec.get("ranking") or []) if isinstance(r, dict)]
            scores = [
                float(r["score"]) for r in ranking
                if isinstance(r.get("score"), (int, float)) and not isinstance(r.get("score"), bool)
            ]
            margin = (scores[0] - scores[1]) if len(scores) > 1 else (scores[0] if scores else 0.0)
            keep = (
                not detected
                or cycle.get("profile_name") != detected
                or not ranking
                or ranking[0].get("name") != detected
                or margin < MATCH_LABEL_MIN_MARGIN
                or (labelled[detected] < CONF_PROFILE_MIN_WARMUP_CYCLES and detected not in imported)
            )
            if keep:
                summary["kept"] += 1
                continue
            del pending[key]
            summary["dismissed"] += 1
    except Exception:  # noqa: BLE001 - a cleanup must never cost the user their store
        _LOGGER.warning("Review-queue cleanup failed", exc_info=True)
    return summary


#: A cycle's ``manual_duration`` is trusted only inside this multiple of its own
#: trace span (audit MATCH-EVAL-17).
MANUAL_DURATION_SPAN_BOUNDS = (0.3, 3.0)


def _sane_manual_duration(value: Any, trace_span_s: float) -> float | None:
    """``value`` as seconds when it is plausible for a trace spanning ``trace_span_s``.

    ``manual_duration`` overrides the duration a cycle shapes its profile with,
    unchecked. One export held 385200 s and 378000 s on 107- and 105-minute traces,
    exactly 60x (seconds stored as minutes twice), which put the profile's
    ``avg_duration`` at 36-71 h: Stage 1 then rejected every cycle of it and its ETA
    was useless (audit MATCH-EVAL-17). A correction is a trim or an extension of
    the recorded run, so outside :data:`MANUAL_DURATION_SPAN_BOUNDS` of the trace it
    is a unit slip, not a correction: None, and the caller uses the trace. With no
    span to judge by (a trace of one instant) the value is trusted as before.
    """
    try:
        dur = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(dur) or dur <= 0:
        return None
    lo, hi = MANUAL_DURATION_SPAN_BOUNDS
    if trace_span_s > 0 and not lo * trace_span_s <= dur <= hi * trace_span_s:
        return None
    return dur


def envelope_shape_count(envelope: Any) -> int:
    """How many cycles shaped ``envelope`` (``shape_cycle_count``).

    The envelope's ``cycle_count`` is a USAGE figure: it counts real cycles
    only, every one of them (also those the evidence choice, the mis-capture
    floor or the #531 cut-off rule keep out of the curve). Gating the envelope
    template on it made a backfill-only or store-only profile match one sample
    cycle, never the envelope its cycles built (audit MR-11). An envelope built
    before ``shape_cycle_count`` existed falls back to ``cycle_count``.
    """
    if not isinstance(envelope, dict):
        return 0
    raw = envelope.get("shape_cycle_count", envelope.get("cycle_count"))
    try:
        return int(raw or 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def longest_candidate_duration(candidates: Any) -> float:
    """Longest expected duration among the candidates still in play.

    The ENDING fallback gate raises its bar to this while the matcher calls the
    match ambiguous, instead of refusing to shorten at all: past the longest
    plausible programme's own end there is no candidate left for the run to be a
    mid-soak of, which is the condition the ambiguity flags were standing in for
    (register item 330).

    Returns 0.0 when there is nothing to compare, which leaves the gate on the
    winner's own duration - the pre-330 behaviour. Shared by the manager and the
    Playground sim so the replay cannot diverge from live on this input.
    """
    longest = 0.0
    for cand in candidates or []:
        if not isinstance(cand, dict):
            continue
        try:
            dur = float(cand.get("profile_duration") or 0.0)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(dur) and dur > longest:
            longest = dur
    return longest


class _EnvelopeBuild(tuple):  # type: ignore[type-arg]
    """``(envelope result, durations)`` from ``_rebuild_envelope_sync``, plus the
    members' Stage-4 energy reference (``analysis.member_energy_reference``) as
    ``energy_ref``. Still unpacks as the 2-tuple every caller reads."""

    energy_ref: dict[str, Any] | None = None
    spin_ref: dict[str, Any] | None = None
    tail_ref: dict[str, Any] | None = None
    prog_ends: dict[str, float] | None = None
    #: Ids of the runs the build left out as #531 cut-offs (empty when it fell
    #: back to every run): never the profile's sample while another run can be.
    cut_short_ids: frozenset[str] = frozenset()


def _member_programme_ends(
    decoded: list[tuple[CycleDict, list[tuple[float, float]]]],
) -> dict[str, float] | None:
    """``{cycle id: programme end s}`` for the members whose trace ends in a quiet
    tail (``spin_rhythm.active_end_s``); a member without one ends at its stored
    duration and is left out. Executor-side, with the envelope build (audit item
    2). Never raises."""
    try:
        out: dict[str, float] = {}
        for cycle, pairs in decoded:
            cid = cycle.get("id")
            if not cid or len(pairs) < 3:
                continue
            end = spin_rhythm.active_end_s([p[0] for p in pairs], [p[1] for p in pairs])
            if end is not None and math.isfinite(end) and end > 0:
                out[str(cid)] = round(float(end), 1)
        return out or None
    except Exception:  # noqa: BLE001 - a statistic must never break the build
        return None


def collapse_group_candidates(
    candidates: list[dict], group_members: dict[str, list[str]]
) -> list[dict]:
    """Collapse each cohesive group to one candidate: see
    :func:`_collapse_group_candidates`. The public name runs once per match (on
    the ranking the result is built from; devtools/eval.py records it); the #486
    single-template view calls the implementation directly."""
    return _collapse_group_candidates(candidates, group_members)


def _collapse_group_candidates(
    candidates: list[dict], group_members: dict[str, list[str]]
) -> list[dict]:
    """Replace each cohesive group's scored members with ONE candidate carrying
    the best member's score (#400).

    Members reach the matcher as their own snapshots, so each is scored on its own
    curve; the group is formed afterwards, here. That is the difference from the
    original design, which averaged the member curves into an aggregate snapshot
    *before* scoring - on a temperature family (same silhouette, different heating
    length) the mean curve carries an energy figure no member has and roughly
    doubles the MAE, so the family could lose the program-level match outright and
    Stage-5 member selection never ran.

    What grouping is actually for survives: the members no longer sit next to each
    other in the ranking, so they cannot make each other look ambiguous. The winner
    keeps the group's ``__group__`` name, so the existing Stage-5 hand-off (and
    with it `_stage5_pick_member`, register item 99) is unchanged.

    Pure; ``candidates`` must already be score-sorted, and the returned list keeps
    that order because entries are only dropped, never reordered.
    """
    if not group_members or not candidates:
        return candidates
    member_to_group: dict[str, str] = {
        m: key for key, members in group_members.items() for m in members
    }
    if not member_to_group:
        return candidates
    out: list[dict] = []
    seen_groups: set[str] = set()
    for cand in candidates:
        key = member_to_group.get(str(cand.get("name")))
        if key is None:
            out.append(cand)
            continue
        if key in seen_groups:
            continue  # a lower-scoring sibling; the family is already represented
        seen_groups.add(key)
        out.append({**cand, "name": key, "group_best_member": cand.get("name")})
    return out


def _ambiguity_from_candidates(candidates: list[dict]) -> tuple[float, bool]:
    """Top1-vs-top2 score margin and whether the match is ambiguous.

    Single source for the ambiguity rule shared by both match paths:
    ``is_ambiguous = margin < MATCH_AMBIGUITY_MARGIN``. ``margin`` defaults to
    1.0 when there is only one candidate.
    """
    margin = 1.0
    if len(candidates) > 1:
        margin = candidates[0]["score"] - candidates[1]["score"]
    return margin, margin < MATCH_AMBIGUITY_MARGIN


def _is_family_row(cand: Any, group_members: dict[str, list[str]]) -> bool:
    """Whether ``cand`` is a Stage-5 family's own entry: named by a cohesive
    group's key and carrying the collapse's ``group_best_member`` provenance
    (:func:`collapse_group_candidates`). A real profile merely NAMED like a group
    key (``__group__G``) is an ordinary programme (PR #529 review)."""
    return (
        isinstance(cand, dict)
        and str(cand.get("name")) in group_members
        and isinstance(cand.get("group_best_member"), str)
    )


def _ambiguity_contenders(
    ranking: list[dict],
    group_members: dict[str, list[str]],
    durations: dict[str, Any],
    top_name: str | None,
    top_expected: Any,
    stage5_doubt: bool,
) -> tuple[tuple[str, float], ...] | None:
    """``(name, expected s)`` of every programme an ambiguous match is torn between.

    The winner (as resolved, first), then every candidate of the collapsed,
    score-sorted ``ranking`` within MATCH_AMBIGUITY_MARGIN of its top, a Stage-5
    family expanded to its members (``durations``: each member's own expected
    duration, from its pre-collapse record; a member Stage 1 rejected has none
    and is not a contender). None when the ranking's own margin is clear, or a
    Stage-5 safeguard (``stage5_doubt``) also doubts the pick: then no candidate
    set explains the ambiguity and the hazard end gate keeps its old refusal.
    Pure, never raises.
    """
    try:
        if stage5_doubt or not ranking or not top_name:
            return None
        if not _ambiguity_from_candidates(ranking)[1]:
            return None
        floor = float(ranking[0]["score"]) - MATCH_AMBIGUITY_MARGIN
        out: dict[str, float] = {}

        def _add(name: Any, dur: Any) -> None:
            try:
                value = float(dur or 0.0)
            except (TypeError, ValueError, OverflowError):
                return
            if name and math.isfinite(value) and value > 0:
                out.setdefault(str(name), value)

        _add(top_name, top_expected)
        for cand in ranking:
            if float(cand.get("score") or 0.0) < floor:
                break
            name = str(cand.get("name"))
            if _is_family_row(cand, group_members):
                for member in group_members[name]:
                    _add(member, durations.get(member))
            else:
                _add(name, cand.get("profile_duration"))
        return tuple(out.items()) or None
    except Exception:  # noqa: BLE001 - a statistic must never break matching
        return None


def _pause_frontier(
    pauses: Any,
) -> tuple[tuple[float, float], ...]:
    """The pauses no later-or-equal, longer-or-equal pause dominates, ascending.

    Exact for every question the detector asks of a catalogue - the longest pause
    starting at or after a position, and so the longest at all - so a catalogue
    pooled over many cycles stays a handful of pairs. The frontier of pooled
    frontiers is the frontier of the pool. Pairs must be finite (a non-finite one
    would stand in for the pairs it dominates and then be dropped). Pure.
    """
    out: list[tuple[float, float]] = []
    best = -1.0
    for f, d in sorted(((float(f), float(d)) for f, d in pauses), reverse=True):
        if d > best:
            out.append((f, d))
            best = d
    return tuple(reversed(out))


def _single_template_view(
    candidates: list[dict], group_members: dict[str, list[str]]
) -> list[dict] | None:
    """The single-template ranking a live member match carries (#486).

    Live member templates (``analysis._collapse_member_templates``) rank a
    profile by its nearest member cycles, and a profile with many cycles wins a
    prefix far more easily than one with a single template (it gets many draws),
    so its score and margin are not the numbers the end gates were calibrated
    on. ``compute_matches_worker`` therefore also scores the query on the
    single-template path (what runs with members off) and carries each
    profile's result as ``single_score`` / ``single_shape``. This rebuilds that
    ranking, best first and collapsed into the same Stage-5 families, for
    :meth:`ProfileStore._single_template_gate`. None when no candidate carries
    it: members off, or a completed-cycle match.
    """
    if not any(isinstance(c, dict) and "single_score" in c for c in candidates):
        return None
    single: list[dict] = []
    for cand in candidates:
        try:
            score = float(cand.get("single_score"))
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(score):
            continue
        try:
            shape = float(cand.get("single_shape"))
        except (TypeError, ValueError, OverflowError):
            shape = score
        single.append({
            "name": cand.get("name"),
            "score": score,
            "shape_score": shape if math.isfinite(shape) else score,
            "profile_duration": cand.get("profile_duration"),
        })
    single.sort(key=lambda c: c["score"], reverse=True)
    return _collapse_group_candidates(single, group_members)


def _member_gate_confirmed(
    best: dict, single_view: list[dict] | None, member_ambiguous: bool, ranked: list[dict]
) -> bool:
    """May the end gates follow the member winner on this live tick? (#486)

    Only where the single-template ranking names a different programme and every
    check confirms the member winner: it is clear by its own margin (and Stage 5's
    safeguards), the single-template path scores it within
    ``MATCH_MEMBER_GATE_SINGLE_DELTA`` of that ranking's own winner (not one lucky
    member cycle), and the run's spin/heat rhythm so far agrees with its members
    at least as well, within ``MATCH_MEMBER_GATE_RHYTHM_DELTA``, as with the single
    winner's (``rhythm_live``, washers only). ``ranked`` is the member ranking the
    rhythm tags are read from. When the two rankings agree the single ranking's
    own confidence and margin stand. Pure, never raises.
    """
    try:
        if not MATCH_MEMBER_GATE_CONFIRM or not single_view or member_ambiguous:
            return False
        top = single_view[0]
        if top.get("name") == best.get("name"):
            return False
        own = best.get("single_score")
        if own is None or float(own) < float(top["score"]) - MATCH_MEMBER_GATE_SINGLE_DELTA:
            return False
        rows = {str(c.get("name")): c for c in ranked}
        rival = rows.get(str(top.get("group_best_member") or top.get("name"))) or {}
        ours, theirs = best.get("rhythm_live"), rival.get("rhythm_live")
        if ours is None or theirs is None:
            return False
        return float(ours) >= float(theirs) - MATCH_MEMBER_GATE_RHYTHM_DELTA
    except (TypeError, ValueError, KeyError, OverflowError):
        return False


def _match_prefix_ambiguity(
    candidates: list[dict],
    best_duration: float,
    pauses_below: Callable[[str], bool | None] | None = None,
) -> bool:
    """:func:`_prefix_landscape_ambiguity` on the ranking the result is built from,
    once per match (devtools/prefix_guard_eval.py records this call); the #486
    single-template view's verdict calls the implementation directly."""
    return _prefix_landscape_ambiguity(candidates, best_duration, pauses_below)


def _prefix_landscape_ambiguity(
    candidates: list[dict],
    best_duration: float,
    pauses_below: Callable[[str], bool | None] | None = None,
) -> bool:
    """The #288 prefix-landscape term: ``MatchResult.is_prefix_ambiguous_full_shape``.

    "Might this trace be a *prefix* of a longer programme rather than a complete
    short one?" - True when a non-winning candidate is more than
    ``SMART_TERM_LANDSCAPE_RATIO`` x the winner's duration and still scored
    ``SMART_TERM_LANDSCAPE_MIN_SHAPE`` against its **full** envelope. Read only
    by the anti-crease finalize (audit LIVE-18 took it off the ENDING gates). The
    #364 prefix-fit term that used to be returned beside it was removed in 0.5.8
    (see the #364 block in const.py).

    Pure function, no I/O.

    ``pauses_below`` (#424) maps a candidate name to whether that programme has
    ever paused below the stop threshold mid-cycle (``ProfileStore.
    profile_pauses_below``). A candidate it answers ``False`` for cannot be the
    programme this quiet belongs to, so it does not count. ``None`` (no
    callable, or no traced evidence for that name) keeps the old behaviour - see
    ``SMART_TERM_PREFIX_MIN_PAUSE_S``. A collapsed Stage-5 family arrives under
    its ``__group__`` key, which owns no cycles, so it always reads as no
    evidence and keeps the guard: deliberately, since any one sibling pausing
    would have to keep it anyway.
    """
    if best_duration <= 0 or len(candidates) < 2:
        return False
    for cand in candidates[1:]:
        prof_dur = float(cand.get("profile_duration") or 0)
        if not (
            prof_dur > best_duration * SMART_TERM_LANDSCAPE_RATIO
            and float(cand.get("shape_score", cand.get("score", 0)))
            >= SMART_TERM_LANDSCAPE_MIN_SHAPE
        ):
            continue
        if pauses_below is not None:
            try:
                paused = pauses_below(str(cand.get("name") or ""))
            except Exception:  # noqa: BLE001 - no opinion, keep the guard
                paused = None
            if paused is False:
                continue
        return True
    return False


# ── Selective export/import taxonomy ────────────────────────────────────────────
# One canonical description of the store's top-level data kinds, grouped into the
# user-facing categories offered by the export/import wizard. A single walker
# (``_scan_data``) drives BOTH the export inventory and the import manifest so the
# tree UI is identical on both sides, and the export filter + selective-import
# apply agree on what each category contains.
#
# Keys NOT listed here are handled specially and are never a selectable category:
#   - "envelopes": derived cache -- rebuilt on import for cycle-receiving profiles,
#     or carried verbatim for a profiles-only export so definition-only profiles
#     stay matchable without their raw traces.
#   - "active_cycle" / "last_active_save": transient in-flight state -- never exported.
#   - "store_account": credential (GitHub refresh token) -- never exported.
_EXPORT_CATEGORIES: dict[str, dict[str, Any]] = {
    "profiles":         {"keys": ["profiles"], "kind": "dict", "enumerable": True},
    "real_cycles":      {"keys": ["past_cycles"], "kind": "list", "enumerable": True,
                         "group_by": "profile_name"},
    "reference_cycles": {"keys": ["reference_cycles"], "kind": "list", "enumerable": True,
                         "group_by": "profile_name"},
    # Cycles recovered from this machine's raw power history (#344). Device-specific:
    # a backfill cycle claims to be THIS appliance's own past, which a different
    # device type's history is not (register item 129e).
    "backfill_cycles":  {"keys": ["backfill_cycles"], "kind": "list", "enumerable": True,
                         "group_by": "profile_name", "device_specific": True},
    "custom_phases":    {"keys": ["custom_phases"], "kind": "list"},
    "profile_groups":   {"keys": ["profile_groups"], "kind": "dict"},
    # (`matching_config`, the matcher weight tuner's record, was a category until
    # the tuner was removed in 0.5.8; an older export's copy is no longer offered.)
    "suggestions":      {"keys": ["suggestions", "suggestion_apply_cycle_count"], "kind": "mixed"},
    "feedback":         {"keys": ["feedback_history", "pending_feedback"], "kind": "dict"},
    # The custom task definitions travel with the log entries that reference them
    # (#461). The preset types' counting baselines do not: they are re-stamped on
    # the target at its next config load.
    # The programs that mark a task done (#480) travel with them.
    "maintenance_log":  {"keys": ["maintenance_log", "maintenance_tasks", "maintenance_programs"],
                         "kind": "mixed"},
    "ml_models":        {"keys": ["ml_model_versions", "ml_training_history", "ml_last_training_run"],
                         "kind": "mixed", "device_specific": True},
    "history_logs":     {"keys": ["auto_adjustments", "settings_changelog"], "kind": "list"},
    "lifetime_stats":   {"keys": ["lifetime_energy_wh", "lifetime_cycle_count", "lifetime_cost",
                                  "lifetime_water_l"],
                         "kind": "scalar"},
    "settings":         {"keys": [], "kind": "options", "device_specific": True},
}

# Enumerable/structural categories handled explicitly (not as plain leaf keys).
_STRUCTURAL_CATEGORIES = frozenset(
    {"profiles", "real_cycles", "reference_cycles", "backfill_cycles", "settings"}
)


def _strip_redacted_dict(d: Any) -> dict[str, Any]:
    """Drop diagnostic ``**REDACTED**`` sentinels so they never overwrite real settings."""
    if not isinstance(d, dict):
        return {}
    return {k: v for k, v in d.items() if v != "**REDACTED**"}


def _shareable_settings(opts: Any) -> dict[str, Any]:
    """Filter options to the SHAREABLE allow-list, numeric non-bool only.

    Mirrors the community-bundle settings filter (``store.py`` / ``ws_api.py``): the
    only options that may travel with an export are recognition/matching thresholds,
    never identity keys or the power-sensor binding.
    """
    return sanitize_shared_settings(opts)


def _selected_categories(selection: Any) -> set[str]:
    """Normalize a wizard ``selection`` into the set of enabled category ids.

    Accepts either ``{"categories": [ids...]}`` or ``{"categories": {id: bool}}``.
    Unknown category ids are ignored so a stale client can't inject junk keys.
    """
    if not isinstance(selection, dict):
        return set()
    cats = selection.get("categories")
    out: set[str] = set()
    if isinstance(cats, dict):
        for cid, on in cats.items():
            if on and cid in _EXPORT_CATEGORIES:
                out.add(str(cid))
    elif isinstance(cats, list):
        for cid in cats:
            if cid in _EXPORT_CATEGORIES:
                out.add(str(cid))
    return out


def _refuse_overlapping_groups(groups: Any, added: Any = None) -> None:
    """Raise ``ValueError`` when an import would leave a profile in two profile
    groups, as the panel refuses (``create_profile_group``): Stage 5 would map it
    in each, and the #530 check reads it against the first (PR #529 review).

    ``groups`` is the mapping the import leaves; ``added`` the names of the groups
    it brings into it (None: all), so a merge is not refused over local groups
    alone."""
    if not isinstance(groups, dict):
        return
    owners: dict[str, list[str]] = {}
    for gname, group in groups.items():
        members = group.get("members") if isinstance(group, dict) else None
        if not isinstance(members, (list, tuple)):
            continue
        for member in dict.fromkeys(m for m in members if isinstance(m, str)):
            owners.setdefault(member, []).append(str(gname))
    conflicts = {
        m: gs for m, gs in owners.items()
        if len(gs) > 1 and (added is None or any(g in added for g in gs))
    }
    if conflicts:
        raise ValueError(
            "A profile can be in only one group; the import puts "
            + ", ".join(f"{m} in {' and '.join(gs)}" for m, gs in conflicts.items())
        )


def _cycles_by_profile(seq: Any) -> dict[str, list[dict[str, Any]]]:
    """Group a cycle list by ``profile_name`` (unlabeled cycles under ``""``)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    if not isinstance(seq, list):
        return groups
    for c in seq:
        if not isinstance(c, dict):
            continue
        name = str(c.get("profile_name") or "")
        groups.setdefault(name, []).append(c)
    return groups


def _scan_data(data_dict: Any, entry_options: Any = None) -> dict[str, dict[str, Any]]:
    """Walk a store ``data`` blob and return a per-category inventory.

    Pure and never raises. Drives both the export inventory (over ``self._data``)
    and the import manifest (over an unwrapped payload). Enumerable categories
    carry item/group detail so the panel can render a hierarchical tri-state tree.
    """
    out: dict[str, dict[str, Any]] = {}
    dd = data_dict if isinstance(data_dict, dict) else {}
    profiles = dd.get("profiles") if isinstance(dd.get("profiles"), dict) else {}
    past = dd.get("past_cycles") if isinstance(dd.get("past_cycles"), list) else []
    refs = dd.get("reference_cycles") if isinstance(dd.get("reference_cycles"), list) else []
    backfill = dd.get("backfill_cycles") if isinstance(dd.get("backfill_cycles"), list) else []

    past_by = _cycles_by_profile(past)
    ref_by = _cycles_by_profile(refs)
    backfill_by = _cycles_by_profile(backfill)

    # profiles: each profile with its local real/reference/backfill cycle counts
    prof_items = [
        {
            "name": name,
            "real_cycles": len(past_by.get(name, [])),
            "reference_cycles": len(ref_by.get(name, [])),
            "backfill_cycles": len(backfill_by.get(name, [])),
        }
        for name in profiles
    ]
    out["profiles"] = {"present": bool(profiles), "count": len(profiles), "items": prof_items}

    def _groups(groups: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for name in sorted(groups):
            cs = groups[name]
            result.append(
                {
                    "profile": name,
                    "count": len(cs),
                    "cycles": [
                        {
                            "id": c.get("id"),
                            "date": c.get("start_time"),
                            "duration": c.get("duration"),
                        }
                        for c in cs
                        if isinstance(c, dict)
                    ],
                }
            )
        return result

    out["real_cycles"] = {"present": bool(past), "count": len(past), "groups": _groups(past_by)}
    out["reference_cycles"] = {"present": bool(refs), "count": len(refs), "groups": _groups(ref_by)}
    out["backfill_cycles"] = {
        "present": bool(backfill), "count": len(backfill), "groups": _groups(backfill_by)
    }

    # leaf categories (everything except the structural ones above + settings)
    for cat_id, spec in _EXPORT_CATEGORIES.items():
        if cat_id in _STRUCTURAL_CATEGORIES:
            continue
        present = False
        count = 0
        for key in spec.get("keys", []):
            if key not in dd:
                continue
            val = dd.get(key)
            if isinstance(val, (dict, list)):
                if val:
                    present = True
                    count += len(val)
            elif val not in (None, 0, 0.0, ""):
                present = True
                count += 1
        out[cat_id] = {"present": present, "count": count}

    # settings: the shareable numeric subset of entry_options
    shareable = _shareable_settings(entry_options)
    out["settings"] = {
        "present": bool(shareable),
        "count": len(shareable),
        "keys": sorted(shareable.keys()),
    }
    return out


def _export_predates_banked_tail_repair(meta: dict[str, Any]) -> bool:
    """Does this import payload predate the current banked-tail repair (v14)?

    Only `WashDataStore._async_migrate_func` sets `BANKED_TAIL_REPAIR_KEY`, and
    only on storage LOAD - the import paths assign `_data` directly and never run
    it. So restoring a pre-0.5.7 backup left the marker absent,
    `banked_tail_repair_pending()` returned False, `manager.async_setup` never
    scheduled the repair, and the restored cycles kept their banked confirmation
    delay permanently - feeding `avg_duration`, the ETA and the Smart Termination
    gate, which is the drift item 297 exists to remove.

    An unreadable version is treated as old: running an idempotent repair on an
    already-repaired history costs one pass and changes nothing, while skipping
    it on an unrepaired one is permanent.
    """
    try:
        return int(meta.get("version") or 1) < 14
    except (TypeError, ValueError, OverflowError):
        return True


#: Shape each core store key must have for an import payload to count as carrying it.
_IMPORT_CORE_KEY_TYPES: dict[str, type] = {
    "profiles": dict,
    "past_cycles": list,
    "reference_cycles": list,
    "backfill_cycles": list,
    "envelopes": dict,
}

#: Keys a wholesale import never keeps from the target even when the payload lacks
#: them. Envelopes are derived from the payload's profiles and cycles (a target one
#: would describe a profile the import replaced); the in-flight cycle is per-install.
#: The #531 marker describes how those envelopes were built, so it goes with them.
_WHOLESALE_IMPORT_PAYLOAD_OWNED_KEYS = frozenset(
    {"envelopes", "active_cycle", "last_active_save", CUT_SHORT_REBUILD_KEY}
)
#: Per-cycle cadence rows and the power sensor they were measured on: a wholesale
#: import takes both from the payload or neither.
_CADENCE_PAIR_KEYS = frozenset({"cadence_summaries", "cadence_sensor"})


def unwrap_import_payload(payload: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Normalize any supported export/import wrapper into ``(data_dict, meta)``.

    Handles the four shapes the integration can be handed:
      * HA diagnostics download   -> ``{"home_assistant": ..., "data": {...}}``
      * integration diagnostics   -> ``{..., "store_export": {...}}``
      * v1 flat export            -> ``{"profiles": ..., "past_cycles": ...}``
      * v2+ nested export         -> ``{"version": N, "data": {...}, ...}``

    Returns a shallow-copied, shape-repaired ``data_dict`` (so the caller can mutate
    or assign it without aliasing the input) plus a ``meta`` dict carrying format,
    version, redaction-stripped ``entry_data``/``entry_options``, the device
    fingerprint, the export timestamp and ``supplied_keys`` (the data keys the
    payload actually carried, as opposed to ones the shape repair filled in).
    Raises ``ValueError`` on a payload that is not a usable object.
    """
    if isinstance(payload, dict) and "home_assistant" in payload and "data" in payload:
        payload = payload["data"]
    if isinstance(payload, dict) and "store_export" in payload:
        payload = payload["store_export"]
    if not isinstance(payload, dict):
        raise ValueError("Invalid export payload (not a JSON object)")

    version = payload.get("version", 1)
    # A newer build's store may mean something this one cannot read, and no
    # migration runs backwards; the undo path refuses the same (#511). An
    # unreadable version passes, as the other version checks treat it as old.
    try:
        newer = int(version) > STORAGE_VERSION
    except (TypeError, ValueError, OverflowError):
        newer = False
    if newer:
        raise ValueError(
            f"This export was made by a newer version of WashData (storage v{version}, "
            f"this one reads up to v{STORAGE_VERSION}); update WashData to import it"
        )
    if version == 1 or "data" not in payload:
        data_dict: dict[str, Any] = {
            "profiles": payload.get("profiles", {}),
            "past_cycles": payload.get("past_cycles", []),
            "envelopes": payload.get("envelopes", {}),
        }
        present = {k for k in data_dict if k in payload}
        fmt = "v1"
    else:
        data = payload.get("data")
        if not isinstance(data, dict):
            raise ValueError("Invalid export payload (missing or invalid 'data' key)")
        data_dict = dict(data)  # shallow copy: caller may assign/mutate freely
        present = set(data_dict)
        fmt = "v2"
    # Exports are written decoded, but a store file or restore point handed in as an
    # import carries compact traces and envelopes (v19); copy-on-decode, the payload
    # is not touched.
    decode_store_payload(data_dict)

    # What the payload really carried, read before the repair below fills the core
    # keys in: a null, or a core key of the wrong type, carried nothing. The
    # wholesale import keeps every target key outside this set (register item 195).
    supplied_keys = frozenset(
        key for key in present
        if data_dict.get(key) is not None
        and isinstance(data_dict.get(key), _IMPORT_CORE_KEY_TYPES.get(key, object))
    )

    # Repair top-level shape so downstream code can assume the core keys.
    if not isinstance(data_dict.get("profiles"), dict):
        data_dict["profiles"] = {}
    if not isinstance(data_dict.get("past_cycles"), list):
        data_dict["past_cycles"] = []
    if not isinstance(data_dict.get("reference_cycles"), list):
        data_dict["reference_cycles"] = []
    if not isinstance(data_dict.get("backfill_cycles"), list):
        data_dict["backfill_cycles"] = []
    data_dict.setdefault("envelopes", {})
    # An export from before 0.5.8 still carries the state of the ML parts removed
    # then (storage v17); every import path goes through here, so drop it once.
    _drop_removed_ml_state(data_dict)

    fingerprint = payload.get("device_fingerprint")
    meta: dict[str, Any] = {
        "format": fmt,
        "version": version,
        "entry_data": _strip_redacted_dict(payload.get("entry_data", {})),
        "entry_options": _strip_redacted_dict(payload.get("entry_options", {})),
        "options_version": payload.get("options_version"),
        "device_fingerprint": fingerprint if isinstance(fingerprint, dict) else {},
        "exported_at": payload.get("exported_at"),
        "supplied_keys": supplied_keys,
        # The exporting device's config entry: a selective import tells this
        # device's own settings history from another's by it.
        "entry_id": payload.get("entry_id"),
    }
    return data_dict, meta


def build_import_manifest(
    payload: Any, *, local_device_type: str, local_profile_names: Any
) -> dict[str, Any]:
    """Analyze an import payload and describe what it contains + what can be imported.

    Pure (no store mutation). Returns ``{"error": msg}`` on an unparseable payload so
    the WS layer / panel can render a friendly message instead of failing. Otherwise
    returns the format/version, source-vs-local device type compatibility, per-category
    inventory (with per-profile ``conflict`` flags and ``importable`` gating), and any
    warnings the panel should surface.
    """
    try:
        data_dict, meta = unwrap_import_payload(payload)
    except ValueError as exc:
        return {"error": str(exc)}

    scan = _scan_data(data_dict, entry_options=meta.get("entry_options"))
    # An export of a device type removed in 0.5.9 is the same kind of device as
    # the generic entry it migrated to.
    source_dt = canonical_device_type(
        str((meta.get("device_fingerprint") or {}).get("device_type") or "") or None
    )
    device_type_match = (not source_dt) or (source_dt == local_device_type)

    local_names = {str(n).casefold() for n in (local_profile_names or [])}
    for item in scan.get("profiles", {}).get("items", []):
        item["conflict"] = str(item.get("name", "")).casefold() in local_names

    for cat_id, info in scan.items():
        spec = _EXPORT_CATEGORIES.get(cat_id, {})
        importable = bool(info.get("present"))
        if spec.get("device_specific") and not device_type_match:
            importable = False
        info["importable"] = importable

    warnings: list[str] = []
    if not device_type_match:
        warnings.append("device_type_mismatch")

    return {
        "format": meta.get("format"),
        "version": meta.get("version"),
        "exported_at": meta.get("exported_at"),
        "source_device_type": source_dt,
        "local_device_type": local_device_type,
        "device_type_match": device_type_match,
        "real_history_allowed": device_type_match,
        "categories": scan,
        "warnings": warnings,
    }


def _unique_profile_name(existing: dict[str, Any], base: str) -> str:
    """Return ``base`` or ``"base 2"``/``"base 3"``… so it doesn't collide in ``existing``."""
    if base not in existing:
        return base
    i = 2
    while f"{base} {i}" in existing:
        i += 1
    return f"{base} {i}"


def _usable_reference_pairs(points: Any) -> list[list[float]] | None:
    """Validate a raw ``[[offset, watts], ...]`` trace for reference-cycle import: drop
    non-finite/non-numeric samples, require >= 2 points and a positive time span. Returns the
    sorted ``[offset, watts]`` pairs, or ``None`` if the trace is unusable (would no-op).

    Single source of the "is this trace importable" rule, shared by ``_add_reference_cycle_nosave``
    (which mutates) and the selective-import replace guard (which must not wipe a destination
    when every selected cycle would silently no-op)."""
    pairs: list[list[float]] = []
    for p in (points if isinstance(points, (list, tuple)) else []):
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            continue
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, OverflowError):
            continue
        if np.isfinite(x) and np.isfinite(y):
            pairs.append([x, y])
    if len(pairs) < 2:
        return None
    pairs.sort(key=lambda q: q[0])  # defensive: normalize any out-of-order offsets
    span = float(pairs[-1][0] - pairs[0][0])
    if span <= 0:
        return None
    try:
        # The insert stamps end_time = now + span: a span no date can hold (1e14 s)
        # passed the replace guard and raised there (PR #558 review).
        _ = dt_util.utcnow() + timedelta(seconds=span)
    except (OverflowError, ValueError):
        return None
    return pairs


#: Community-store import quality bounds (audit STORE-03). The census of 427
#: harvested store cycles held 2-point straight lines, a 36 s "cycle", a 77 h wool
#: wash and traces with one gap over 30 min; each enters the profile's envelope.
STORE_TRACE_MIN_POINTS = 30
STORE_TRACE_MAX_SPAN_S = 6 * 3600.0
STORE_TRACE_MIN_GAP_CAP_S = 900.0
STORE_TRACE_GAP_CAP_FRAC = 0.10


def _store_trace_ok(pairs: list[list[float]]) -> bool:
    """Whether a validated store trace is fit to shape a profile (audit STORE-03).

    Span in (0, 6 h], at least 30 points, no single gap over max(15 min, 10% of
    the span), and a peak above the degenerate-power floor.
    """
    if len(pairs) < STORE_TRACE_MIN_POINTS:
        return False
    span = float(pairs[-1][0] - pairs[0][0])
    if not 0.0 < span <= STORE_TRACE_MAX_SPAN_S:
        return False
    gaps = np.diff(np.asarray([p[0] for p in pairs], dtype=float))
    if gaps.size and float(gaps.max()) > max(
        STORE_TRACE_MIN_GAP_CAP_S, STORE_TRACE_GAP_CAP_FRAC * span
    ):
        return False
    return max(p[1] for p in pairs) >= _DEGENERATE_POWER_FLOOR


def trace_content_hash(pairs: Any) -> str | None:
    """Profile-agnostic hash of a trace's content (audit STORE-05).

    Offsets re-based to the first sample and rounded to the second, watts to the
    watt, so the same recording filed under another program name, device or id
    hashes alike. None for a trace with fewer than two usable points.
    """
    pts = _usable_reference_pairs(pairs)
    if pts is None:
        return None
    t0 = pts[0][0]
    body = ";".join(f"{round(t - t0)}:{round(w)}" for t, w in pts)
    return hashlib.sha1(body.encode(), usedforsecurity=False).hexdigest()


def _is_store_import(cycle: Any) -> bool:
    meta = cycle.get("meta") if isinstance(cycle, dict) else None
    src = meta.get("source") if isinstance(meta, dict) else None
    return isinstance(src, str) and src.startswith("store")


def _effective_golden_flags(cycles: list[Any]) -> list[bool]:
    """Which of a profile's cycles define its reference shape and template.

    The user's own golden cycles (pinned, or recorded). A community-store import
    counts only in a profile with no cycle of the user's own (audit STORE-04):
    forced golden, one import became the shape every real cycle was warped onto
    and the matching template, costing 31-43% of the user's own margins.
    """
    user = [
        bool(isinstance(c.get("ml_review"), dict) and c["ml_review"].get("golden"))
        and not _is_store_import(c)
        for c in cycles
    ]
    if any(user):
        return user
    if cycles and all(_is_store_import(c) for c in cycles):
        return [True] * len(cycles)
    return [False] * len(cycles)


def _pins_golden_template(cycles: list[Any]) -> bool:
    """Whether a profile's matching template is a pinned golden cycle, not its envelope.

    Register item 570: by the envelope's own rule (`_effective_golden_flags`), and only
    for a cycle flagged golden itself. The snapshot builder read the raw flag, so a
    store import older versions forced golden replaced the envelope template of a
    profile with 20 of the user's own cycles. A store-only profile keeps what it had
    (its forced-golden import pinned, an unflagged one on the envelope).
    """
    return any(
        eff and isinstance(c.get("ml_review"), dict) and bool(c["ml_review"].get("golden"))
        for c, eff in zip(cycles, _effective_golden_flags(cycles))
    )


def _remap_review_request(req: Any, remap: Mapping[str, str]) -> None:
    """Rename the programmes a pending review request names, in place.

    The detected programme and the ranking, whose entries name the one-tap review
    answers (learning.review_choices: the panel's buttons and the notification's
    actions), a group entry by its best member. Names absent from ``remap`` stay.
    """
    if not isinstance(req, dict):
        return
    detected = req.get("detected_profile")
    if isinstance(detected, str) and detected in remap:
        req["detected_profile"] = remap[detected]
    ranking = req.get("ranking")
    # A backup's ranking that is no list (7) raised mid-import, after the copied
    # programme was in memory (PR #558 review): left as it is.
    for cand in ranking if isinstance(ranking, list) else ():
        if not isinstance(cand, dict):
            continue
        for key in ("name", "group_best_member"):
            val = cand.get(key)
            if isinstance(val, str) and val in remap:
                cand[key] = remap[val]


def _mark_changelog_imported(rows: list[Any]) -> list[Any]:
    """``rows`` (a settings changelog) as new rows marked
    ``SETTINGS_CHANGELOG_IMPORTED_KEY``: still listed, but no Stop the standby
    advisory reads as the one the stored cycles ended under (PR #529 review)."""
    return [
        {**row, SETTINGS_CHANGELOG_IMPORTED_KEY: True} if isinstance(row, dict) else row
        for row in rows
    ]


def _merge_list_dedup(
    base: list[Any], incoming: list[Any], ignore_keys: tuple[str, ...] = ()
) -> None:
    """Append items from ``incoming`` to ``base`` in place, skipping duplicates.

    Dedupes by ``id`` when items carry one, else by a stable JSON signature so
    re-importing the same log file is idempotent for id-less list entries.
    ``ignore_keys`` are left out of that signature: marks an import adds (a
    settings change merged back from another device is the local one, review of
    PR #529). Of two such matching items the unmarked one is kept, whichever
    arrived first (PR #529 review); otherwise the one already in ``base``.
    """
    def _signature(item: Any) -> str:
        if ignore_keys and isinstance(item, dict):
            item = {k: v for k, v in item.items() if k not in ignore_keys}
        return json.dumps(item, sort_keys=True, default=str)

    def _marked(item: Any) -> bool:
        return isinstance(item, dict) and any(item.get(k) for k in ignore_keys)

    seen_ids = {str(x.get("id")) for x in base if isinstance(x, dict) and x.get("id") is not None}
    # Signature -> index in ``base`` of the item kept for it (an unmarked one first).
    seen_sigs: dict[str, int] = {}
    for idx, x in enumerate(base):
        try:
            sig = _signature(x)
        except (TypeError, ValueError, OverflowError):
            continue
        if sig not in seen_sigs or (_marked(base[seen_sigs[sig]]) and not _marked(x)):
            seen_sigs[sig] = idx
    for item in incoming:
        if isinstance(item, dict) and item.get("id") is not None:
            key = str(item.get("id"))
            if key in seen_ids:
                continue
            seen_ids.add(key)
            base.append(item)
            continue
        try:
            sig = _signature(item)
        except (TypeError, ValueError, OverflowError):
            sig = None
        if sig is not None:
            if sig in seen_sigs:
                kept = seen_sigs[sig]
                if _marked(base[kept]) and not _marked(item):
                    base[kept] = item  # this device's own row, back after its copy
                continue
            seen_sigs[sig] = len(base)
        base.append(item)


def _last_high_block(
    times: list[float], powers: list[float], level: float
) -> tuple[float, float, float] | None:
    """``(start_frac, seconds, start_offset_s)`` of the LAST contiguous run above
    ``level`` in one trace, or None (#399). The measurement behind
    :meth:`ProfileStore.profile_terminal_high_block`, applied to the envelope's
    ``max`` band, the sample cycle or one member's own trace (register item 207).
    """
    # Trim trailing near-silence before measuring positions. How much idle
    # tail a stored trace carries is a property of the capture, not the
    # appliance - the same programme on the same machine ranges from 0 s to
    # 613 s of trailing quiet in the #399 reporter's own store - and it is
    # what makes profile_tail_power's last-5% mean swing by two orders of
    # magnitude. Left in, it would push a genuine terminal spin below
    # ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC and silently disarm the guard.
    # Floor is relative to the trace's own peak, so it needs no config and
    # keeps a real low-power tumble tail (which legitimately means the block
    # is not terminal).
    peak = max(powers) if powers else 0.0
    quiet_floor = max(1.0, peak * 0.02)
    end = len(powers) - 1
    while end > 0 and powers[end] <= quiet_floor:
        end -= 1
    if end < 1:
        return None
    times = times[: end + 1]
    powers = powers[: end + 1]

    span = float(times[-1]) - float(times[0])
    if span <= 0:
        return None
    # Walk back to the last sample above the level, then back to the start
    # of the contiguous run it belongs to.
    last = None
    for i in range(len(powers) - 1, -1, -1):
        if powers[i] > level:
            last = i
            break
    if last is None:
        return None  # this programme never draws above the level
    first = last
    while first > 0 and powers[first - 1] > level:
        first -= 1
    # Absolute seconds from the start of the trace. `times` is already
    # quiet-trimmed, but the trim is TRAILING only, so this offset is
    # identical on the trimmed and untrimmed traces - which is exactly the
    # capture-tail invariance the fraction needs the trim to get, obtained
    # here for free (see the item-196 note in the docstring).
    start_offset = float(times[first]) - float(times[0])
    start_frac = start_offset / span
    # The block covers the interval up to the sample AFTER its last one, so
    # a single-sample spike still has a length (its own step). When the run
    # reaches the trimmed trace's final sample there IS no following one, so
    # the step is carried over from the preceding interval instead of
    # clamping back onto times[last]: clamping made the block one step short,
    # and for a single-sample spike it made it zero-length, which fell
    # through the guard below and returned None. That silently disarmed the
    # anti-crease spin wait for a profile whose spin runs to the end of its
    # own trace - the shape this method exists to detect.
    if last + 1 < len(times):
        end_t = float(times[last + 1])
    elif last > 0:
        # No trailing sample, so the final step has to be estimated. Use the
        # trace's own MEDIAN positive interval rather than the immediately
        # preceding one: on an irregular trace that neighbour can be an
        # outage-sized gap, and copying it verbatim reported a block hours
        # longer than the one actually observed, inflating `needed` until the
        # anti-crease wait ran to its ceiling. The median is representative
        # by construction and cannot be dragged by a single gap.
        diffs = [
            float(times[i + 1]) - float(times[i])
            for i in range(len(times) - 1)
            if float(times[i + 1]) - float(times[i]) > 0
        ]
        step = statistics.median(diffs) if diffs else 0.0
        end_t = float(times[last]) + step
    else:
        end_t = float(times[last])
    seconds = end_t - float(times[first])
    if seconds <= 0:
        return None
    return (min(max(start_frac, 0.0), 1.0), seconds, start_offset)


# --- Trace summaries --------------------------------------------------------------
# The per-profile statistics the detector is fed (pause catalogues, terminal quiet,
# member terminal spins, the prefix term's "ever paused below") each decompressed
# every evidence cycle of the profile, on the event loop, on the first match tick
# after the profile's evidence changed (0.8 s at 300 cycles, ~3 s at 1000). What
# they read from one trace is a pure function of that trace, so it is computed once
# per trace, off the loop (`ProfileStore.async_warm_trace_summaries`), and the
# statistics aggregate the summaries. The signature and pause parts are those
# statistics' own per-cycle bodies, moved; the spin part answers `_last_high_block`
# at any level (tests/test_issue_510_statistics_off_loop.py checks it against that
# function). The aggregates are bit-identical to the inline computation.


class _PartFailed(Exception):
    """A summary part whose computation raised. Reading it raises, so the statistic
    fails the way it did when it computed the part inline (and is not cached)."""


_PART_FAILED = object()


def _terminal_event_measure(points: list[tuple[float, float]]) -> tuple[float, ...] | None:
    """One cycle's input to :meth:`ProfileStore.compute_profile_terminal_signature`.

    :func:`signal_processing.terminal_event_measure` at the signature's own
    thresholds; the live standby-band finalise (#518) asks the same walk.
    """
    return _terminal_event_walk(
        points, TERMINAL_EVENT_PEAK_FRAC, TERMINAL_QUIET_MIN_S, TERMINAL_EVENT_MAX_PEAK_FRAC
    )


class _SpinTail:
    """What :func:`_last_high_block` can return a TERMINAL block from, at any level.

    ``_member_terminal_spins`` keeps a member's last block above the level only when
    it starts at ``ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC`` or later, and the standby
    finalise asks at a level that follows the live cycle's peak, so the answer
    cannot be cached per level ahead of time. A block that starts before index ``B``
    (the first sample at or past that fraction of the trimmed span) is never kept,
    so only the samples from ``B - 1`` on are held: about a tenth of the trace. The
    trim, span and median step are the trace's own, computed as ``_last_high_block``
    computes them. A trace whose times are not sorted keeps all of it.
    """

    __slots__ = ("t", "p", "t0", "span", "step", "s")

    def __init__(self, points: list[tuple[float, float]]) -> None:
        times = [float(pt[0]) for pt in points]
        powers = [float(pt[1]) for pt in points]
        # The trim and span of _last_high_block, level-independent.
        peak = max(powers) if powers else 0.0
        quiet_floor = max(1.0, peak * 0.02)
        end = len(powers) - 1
        while end > 0 and powers[end] <= quiet_floor:
            end -= 1
        self.t: array[float] = array("d")
        self.p: array[float] = array("d")
        self.t0 = 0.0
        self.span = 0.0
        self.step = 0.0
        self.s = 0
        if end < 1:
            return
        times = times[: end + 1]
        powers = powers[: end + 1]
        span = float(times[-1]) - float(times[0])
        if span <= 0:
            return
        t0 = float(times[0])
        diffs = [
            float(times[i + 1]) - float(times[i])
            for i in range(len(times) - 1)
            if float(times[i + 1]) - float(times[i]) > 0
        ]
        self.step = statistics.median(diffs) if diffs else 0.0
        self.t0 = t0
        self.span = span
        if all(times[i] <= times[i + 1] for i in range(len(times) - 1)):
            b = len(times) - 1
            while b > 0 and (float(times[b - 1]) - t0) / span >= (
                ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC
            ):
                b -= 1
            self.s = max(b - 1, 0)
        self.t = array("d", times[self.s :])
        self.p = array("d", powers[self.s :])

    def terminal_block(self, level: float) -> tuple[float, float] | None:
        """``(start_offset_s, seconds)`` of ``_last_high_block(trace, level)`` when
        that block starts at ``ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC`` or later, else
        None. The same walk on the held samples."""
        t, p = self.t, self.p
        if self.span <= 0 or not p:
            return None
        last = None
        for i in range(len(p) - 1, -1, -1):
            if p[i] > level:
                last = i
                break
        if last is None:
            return None  # nothing above the level from B - 1 on: not terminal
        first = last
        while first > 0 and p[first - 1] > level:
            first -= 1
        if first == 0 and self.s > 0:
            return None  # the run starts at B - 1 or earlier: not terminal
        start_offset = float(t[first]) - self.t0
        start_frac = start_offset / self.span
        if last + 1 < len(t):
            end_t = float(t[last + 1])
        elif self.s + last > 0:
            end_t = float(t[last]) + self.step
        else:
            end_t = float(t[last])
        seconds = end_t - float(t[first])
        if seconds <= 0:
            return None
        if min(max(start_frac, 0.0), 1.0) < ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC:
            return None
        return (start_offset, seconds)


class _TraceSummary:
    """Everything the profile statistics read from one stored trace.

    Valid while the cycle holds the same ``power_data`` object (every edit assigns
    a new one) with the same length and ``start_time``: the inputs of
    ``decompress_power_data``. ``pauses`` maps a stop level to the
    :func:`_pause_frontier` of ``signal_processing.resumed_pauses`` at that level,
    flattened into doubles (``(f0, d0, f1, d1, ...)``); :meth:`pause_pairs` gives
    the tuples back. Every question asked of a trace's pauses (the longest from a
    position on, the longest at all) has the same answer on its frontier, which is
    a handful of a washer trace's ~120 pauses (register item 601).
    """

    __slots__ = ("raw", "n_raw", "start", "n", "sig", "spin", "pauses")

    def __init__(self, raw: Any, start: Any) -> None:
        self.raw = raw
        self.n_raw = _raw_len(raw)
        self.start = start
        self.n = 0
        self.sig: Any = None
        self.spin: Any = None
        self.pauses: dict[float, array[float]] = {}

    def pause_pairs(self, level: float) -> list[tuple[float, float]]:
        flat = self.pauses[level]
        return list(zip(flat[0::2], flat[1::2]))

    def longest_pause(self, level: float) -> float:
        return max(self.pauses[level][1::2], default=0.0)

    def valid_for(self, raw: Any, start: Any) -> bool:
        return self.raw is raw and self.n_raw == _raw_len(raw) and self.start == start

    def signature(self) -> tuple[float, ...] | None:
        if self.sig is _PART_FAILED:
            raise _PartFailed
        return cast("tuple[float, ...] | None", self.sig)

    def spin_block(self, level: float) -> tuple[float, float] | None:
        if self.spin is _PART_FAILED:
            raise _PartFailed
        return self.spin.terminal_block(level) if self.spin is not None else None


def _raw_len(raw: Any) -> int:
    return len(raw) if isinstance(raw, list) else -1


def _trace_points(raw: Any, start: Any) -> list[tuple[float, float]]:
    """``decompress_power_data`` of a cycle holding ``raw`` and ``start``."""
    return decompress_power_data(cast(Any, {"power_data": raw, "start_time": start}))


def _resumed_pauses_at(points: list[tuple[float, float]], level: float) -> array[float]:
    """The :func:`_pause_frontier` of the trace's resumed pauses at ``level``,
    flattened (register item 601). A non-finite pair is dropped first, as the
    detector drops it on intake, so the frontier never keeps one in place of a
    pair it dominates."""
    flat: array[float] = array("d")
    if len(points) >= 2:
        pauses = [
            (f, d) for f, d in _resumed_pauses(points, level)
            if math.isfinite(f) and math.isfinite(d)
        ]
        for f, d in _pause_frontier(pauses):
            flat.append(f)
            flat.append(d)
    return flat


def _summarise_trace(raw: Any, start: Any, levels: Any) -> _TraceSummary:
    """One trace's summary. Raises only if decompression does (pure otherwise)."""
    points = _trace_points(raw, start)
    summary = _TraceSummary(raw, start)
    summary.n = len(points)
    try:
        summary.sig = _terminal_event_measure(points)
    except Exception:  # noqa: BLE001 - the statistic reading it fails instead
        summary.sig = _PART_FAILED
    if summary.n >= 10:
        try:
            summary.spin = _SpinTail(points)
        except Exception:  # noqa: BLE001
            summary.spin = _PART_FAILED
    for level in levels:
        summary.pauses[float(level)] = _resumed_pauses_at(points, float(level))
    return summary


def _first_traced(candidates: list[tuple[str, CycleDict]]) -> set[str]:
    """The programmes among ``candidates`` with a trace of at least three points
    (the envelope build skips shorter ones); each programme's later cycles are not
    decoded once one is found. Pure, executor-safe."""
    found: set[str] = set()
    for name, c in candidates:
        if name not in found and len(decompress_power_data(c)) >= 3:
            found.add(name)
    return found


def _summarise_traces(
    todo: list[tuple[Any, Any]], levels: tuple[float, ...]
) -> list[_TraceSummary]:
    """Executor job: the summaries of ``todo`` (``(raw, start)`` pairs). Never
    raises; a trace that cannot be decompressed is left to the statistic, which
    fails on it as before."""
    out: list[_TraceSummary] = []
    for raw, start in todo:
        try:
            out.append(_summarise_trace(raw, start, levels))
        except Exception:  # noqa: BLE001
            continue
    return out


class ProfileStore:
    """Manages storage of washer profiles and past cycles."""

    def __init__(
        self,
        hass: HomeAssistant,
        entry_id: str,
        min_duration_ratio: float = 0.50,
        max_duration_ratio: float = 1.50,
        save_debug_traces: bool = False,
        device_name: str = "",
    ) -> None:
        """Initialize the profile store."""
        self.hass = hass
        self.entry_id = entry_id
        self._logger = DeviceLoggerAdapter(_LOGGER, device_name)
        # Bumped by every change of a setting ``match_settings`` reports (each one
        # set through its property or ``set_duration_ratio_limits``): a caller
        # holding a ranking across a match can tell a setting changed and changed
        # back meanwhile, which a comparison of the values cannot (PR #529 review).
        self._match_settings_revision: int = 0
        # The same for the settings an envelope build reads (``_ENVELOPE_SETTINGS``):
        # not the Stage-1 ratios, which no build reads (PR #529 review).
        self._envelope_settings_revision: int = 0
        self._min_duration_ratio = min_duration_ratio
        self._max_duration_ratio = max_duration_ratio
        self._dtw_bandwidth: float = DEFAULT_DTW_BANDWIDTH
        # Stage-4 energy-agreement mode ("mean"|"integrated"); the manager sets it
        # from the device type via analysis.stage4_energy_mode. Default "mean"
        # keeps behaviour byte-identical until wired.
        self._energy_mode: str = "mean"
        # The device type, pushed in by the manager like energy_mode. Scopes the
        # nearest-member templates (MATCH_MEMBER_DEVICE_TYPES, #486); None = off.
        self._device_type: str | None = None
        # The detector's stop threshold, pushed in by the manager like device_type.
        # Where an imported dishwasher cycle's last activity sits is judged at it
        # (`_cut_backfill_tails_nosave`, #518); None = the store cannot judge, so
        # nothing is cut. A washer's envelope build reads it too (its quiet tail,
        # #541), so a change bumps ``envelope_settings_revision`` (the property).
        self._stop_threshold_w: float | None = None
        # Which cycle categories may shape a profile (see CONF_PROFILE_EVIDENCE_SOURCES).
        # Pushed in by the manager from entry options, the way energy_mode is; the store
        # has no access to them itself. Defaults to all three, i.e. pre-setting behaviour.
        self._evidence_sources: tuple[str, ...] = tuple(PROFILE_EVIDENCE_SOURCES)
        # #565: the shortest anomaly mark in seconds, pushed in by the manager from
        # the entry options. 0 = the built-in minimums of detect_cycle_artifacts.
        self._artifact_min_duration_s: float = 0.0
        self._artifact_settings_revision = 0  # bumped by every change of it
        self._save_debug_traces = save_debug_traces
        # One summary per stored trace (keyed by its power_data object) and the stop
        # levels each carries its pauses at, pinned by the manager: what the profile
        # statistics read, computed off the loop (async_warm_trace_summaries).
        self._trace_summaries: dict[int, _TraceSummary] = {}
        self._trace_summary_levels: tuple[float, ...] = ()

        # Cache for resampled sample segments: key=(cycle_id, dt), least recently
        # used first, bounded by _sample_segment_cache_cap (audit ML-12). Written
        # from the Playground's executor thread too, so every access goes through
        # the lock (audit PLAYGROUND-22). Never held across an await.
        self._cached_sample_segments: dict[tuple[str, float], Segment] = {}
        self._sample_segment_lock = threading.Lock()
        self._terminal_quiet_cache: dict[
            str, tuple[tuple[int, str, int, int], float | None]
        ] = {}
        # Legacy (unstamped) maintenance entries: task id -> ((log time, odometer,
        # record count, status generation), cycles since). See _maintenance_since.
        self._legacy_maintenance_cache: dict[str, tuple[tuple[Any, ...], int]] = {}
        # The live detector's config (the Completion Minimum and the false-start
        # floor), pushed in by the manager: a short run the user labels is promoted
        # to completed against it (register item 727a). None (tests, the
        # Playground's store): no promotion, a revert still works.
        self.detector_config: Any = None
        # Bumped on every status promotion or revert of a stored cycle: the caches
        # keyed on the history's shape (count, last id) that read ``status``
        # include it (register item 727a).
        self._status_generation: int = 0
        # Moves on every label set or cleared on an observed run (PR #558 review).
        self._label_generation: int = 0
        # Cache for group cohesion scores to avoid re-running DTW on the event loop
        # every 5 minutes.  Keyed by sorted-members tuple; invalidated when profile_groups
        # content changes (tracked by a simple generation counter).
        self._cohesion_cache: dict[tuple[str, ...], float] = {}
        self._cohesion_cache_generation: int = 0
        self._cohesion_cache_generation_checked: int = -1
        # Bumped whenever an import or an undo replaces the stored data: a build
        # that started before reads the old cycles and must not write into the new.
        self._data_generation: int = 0
        # Bumped when a profile leaves the store under its name (deleted, renamed,
        # cleaned up as an orphan): ``profile_set_revision``. Not the data
        # generation, which discards every in-flight build, pass and Apply.
        self._profile_set_revision: int = 0
        # group_cohesion runs in executor threads (live matching + Playground can
        # touch the same store concurrently); serialize the read-clear-compute-store
        # sequence so a concurrent call can't clear a half-populated cache or
        # duplicate the DTW work.  A plain thread lock, never held across an await.
        self._cohesion_cache_lock = threading.Lock()
        # Profile duration tolerance (set by manager; reserved for duration-based heuristics)
        # Retention policy: cap total cycles and number of full-resolution traces per profile
        # Separate store for each entry to avoid giant files
        # Use WashDataStore to handle migration
        self._store: Store[JSONDict] = WashDataStore(
            hass, STORAGE_VERSION, f"{STORAGE_KEY}.{entry_id}", logger=self._logger
        )
        # The in-flight cycle snapshot lives in its own small file (audit PERF-03 /
        # MANAGER-07): written every 60 s of every cycle, it used to rewrite the
        # whole store - 6.7 MB per save, 1.1 GB over one 4 h cycle on the loop.
        self._active_store: Store[JSONDict] = Store(
            hass, 1, f"{STORAGE_KEY}.{entry_id}.active"
        )
        self._active_data: JSONDict = {}
        # The Clean overlay's record (#500) as last written to the active file;
        # _MISSING until the file is read. Lets the manager's unload/stop write
        # land even when the write-through task that would have carried it was
        # cancelled by the unload.
        self._clean_state_on_disk: Any = _MISSING
        # The last snapshot that failed to restore (register item 266 follow-up):
        # written only on a failure, read only by the diagnostics download.
        self._failed_restore_store: Store[JSONDict] = Store(
            hass, 1, f"{STORAGE_KEY}.{entry_id}.{FAILED_RESTORE_STORE_SUFFIX}"
        )
        # "Undo last import" restore point (register item 195), its own file for the
        # same reason as the active cycle. Status reads are memoised: Store does not
        # cache a completed load, and the record is a whole store.
        self._pre_import_store: Store[JSONDict] = self._new_pre_import_store()
        self._pre_import_meta: JSONDict | None = None
        self._pre_import_meta_loaded = False
        self._data: JSONDict = {
            "profiles": {},
            "past_cycles": [],
            "reference_cycles": [],  # Imported store cycles: envelope/matcher only, never usage stats
            "backfill_cycles": [],  # Cycles recovered from raw history (#344): unverified,
                                    # envelope/matcher only, never stats/ML/shareable
            "envelopes": {},  # Cached statistical envelopes per profile
            "auto_adjustments": [],  # Log of automatic setting changes
            "suggestions": {},  # Suggested settings (do NOT change user options)
            "feedback_history": {},  # Persisted user feedback (cycle_id -> record)
            "pending_feedback": {},  # Persisted pending feedback requests
            "custom_phases": [],  # Shared custom phase catalog
            "ml_model_versions": {},  # On-device trained model specs (Stage 4)
            "profile_groups": {},  # Named groups of near-duplicate profiles (Stage 5)
            "maintenance_log": [],  # User-logged maintenance events (Group E)
            "playground_presets": {},  # Named Playground setting snapshots (sandbox only)
        }




    def set_suggestion(
        self,
        key: str,
        value: Any,
        reason: str | None = None,
        reason_key: str | None = None,
        reason_params: dict[str, Any] | None = None,
        flags: dict[str, Any] | None = None,
    ) -> None:
        """Store a suggested setting value without changing config entry options.

        ``reason`` is the English fallback text; ``reason_key`` + ``reason_params``
        are the localization key + interpolation values the panel resolves via
        ``_t(reason_key, reason_params, reason)``. Both localization fields are
        optional so old callers / persisted entries keep working. ``flags`` keeps
        the entry's ``corrective`` / ``cascade`` marks and the ``owner`` pass that
        produced it (``SUGGESTION_FLAG_KEYS``): reconcile must not move a
        corrective, and a pass withdraws what it owns and no longer proposes.
        """
        suggestions: JSONDict = self._data.setdefault("suggestions", {})
        entry: dict[str, Any] = {
            "value": value,
            "reason": reason,
            "updated": dt_util.now().isoformat(),
        }
        # Store localization sidecars only when present so we never overwrite an
        # existing key with a stale ``None`` (keeps the shape lean for old data).
        if reason_key is not None:
            entry["reason_key"] = reason_key
        if reason_params is not None:
            entry["reason_params"] = reason_params
        for flag in SUGGESTION_FLAG_KEYS:
            if flags and flags.get(flag):
                entry[flag] = flags[flag]
        suggestions[key] = entry

    def get_suggestions(self) -> dict[str, Any]:
        """Return current suggestion map."""
        raw = self._data.get("suggestions")
        if isinstance(raw, dict):
            suggestions = cast(JSONDict, raw)
            return suggestions.copy()
        return {}

    def delete_suggestion(self, key: str) -> None:
        """Remove a single suggestion entry by key."""
        suggestions: JSONDict = self._data.setdefault("suggestions", {})
        suggestions.pop(key, None)

    def get_locked_suggestions(self) -> list[str]:
        """Return the setting keys the user has locked against auto-tuning (#343).

        A locked key is never re-surfaced as a suggestion, so the auto-tuner stops
        repeatedly proposing a value the user has rejected (e.g. a stop/start
        threshold that breaks an anti-crease-tuned device). Never raises.
        """
        # The keys a correction writes cannot be muted (register item 720): a lock
        # stored on one by an older version is ignored by every reader, and kept in
        # the raw list so a downgrade finds it again.
        return [k for k in self._raw_locked_suggestions() if k not in CORRECTION_KEYS]

    def _raw_locked_suggestions(self) -> list[str]:
        raw = self._data.get("locked_suggestions")
        return [str(k) for k in raw] if isinstance(raw, list) else []

    async def set_suggestion_locked(self, key: str, locked: bool) -> None:
        """Lock or unlock a suggestion key and persist (#343).

        Locking also drops any currently-pending suggestion for the key so it
        disappears immediately; unlocking lets the auto-tuner surface it again.
        Reads and writes the raw list, so a hidden lock on a correction key
        survives any other mute or unmute (``ws_set_suggestion_lock`` refuses new
        ones).
        """
        cur = set(self._raw_locked_suggestions())
        if locked:
            cur.add(key)
            self.delete_suggestion(key)
        else:
            cur.discard(key)
        self._data["locked_suggestions"] = sorted(cur)
        await self.async_save()

    async def clear_suggestions(
        self,
        *,
        keys: Any = None,
        keep: Callable[[str, Any], bool] | None = None,
    ) -> None:
        """Clear pending suggestions and persist: all of them, only ``keys`` (what
        an Apply wrote), or all but the entries ``keep`` accepts (Dismiss keeps the
        corrections, register item 720)."""
        # A non-map (an import stored a list) reads as empty and is replaced (PR #558 review).
        current = self.get_suggestions()
        if keys is not None:
            drop = set(keys)
            self._data["suggestions"] = {k: v for k, v in current.items() if k not in drop}
        elif keep is not None:
            self._data["suggestions"] = {k: v for k, v in current.items() if keep(k, v)}
        else:
            self._data["suggestions"] = {}
        await self.async_save()

    def get_cadence_summaries(self, sensor: str | None = None) -> list[list[float]]:
        """Per-cycle ``[p95, median]`` update intervals, newest last (item 637).

        ``sensor``: the power sensor asked about. Rows measured on another one are
        not its cadence (PR #529 review: after a swap the old plug's rows outvoted
        the new one's), so none are returned; rows from before the sensor was
        recorded count for any.
        """
        recorded = self._data.get("cadence_sensor")
        if sensor is not None and recorded is not None and recorded != sensor:
            return []
        raw = self._data.get("cadence_summaries")
        return [list(r) for r in raw if isinstance(r, (list, tuple))] if isinstance(raw, list) else []

    def add_cadence_summary(self, p95: float, median: float, sensor: str | None = None) -> None:
        """Keep one cycle's cadence, for ``sensor``; saved with the cycle-end write."""
        rows = self.get_cadence_summaries(sensor)
        rows.append([round(float(p95), 2), round(float(median), 2)])
        self._data["cadence_summaries"] = rows[-CADENCE_RECENT_CYCLES:]
        if sensor is not None:
            self._data["cadence_sensor"] = sensor

    def get_suggestion_apply_cycle_count(self) -> int:
        """Return the total cycle count recorded at the last user suggestion apply."""
        return int(self._data.get("suggestion_apply_cycle_count", 0))

    def set_suggestion_apply_cycle_count(self, count: int) -> None:
        """Record the total cycle count at the moment the user applies suggestions."""
        self._data["suggestion_apply_cycle_count"] = count

    # ─── Settings changelog (Group D7) ─────────────────────────────────────────

    #: Maximum settings-changelog entries retained per device (newest kept).
    SETTINGS_CHANGELOG_MAX = 50
    #: Stop Threshold rows kept past that cap: the standby advisory reads which
    #: threshold each recent cycle ended under from them (register item 646).
    SETTINGS_CHANGELOG_KEEP_STOP = 10

    def get_settings_changelog(self) -> list[dict[str, Any]]:
        """Return the recorded settings-change history (most-recent-first).

        Never raises: returns an empty list when no changelog exists yet.
        """
        try:
            raw = self._data.get("settings_changelog", [])
            if isinstance(raw, list):
                return raw
        except Exception:  # pylint: disable=broad-exception-caught
            pass
        return []

    def get_settings_sources(self) -> dict[str, dict[str, Any]]:
        """Which writer last set each setting: ``{key: {"source", "timestamp", "value"}}``.

        Kept beside the changelog and NOT capped with it: an Apply all writes up to
        nine rows at once, so the row that says who set a value can leave the
        newest 50 while the value is still in force (assessment of #549/#550).
        Device-local: not an export category. A key without an entry has an
        unknown source (set before 0.6.3); an entry whose ``value`` differs from
        the option in force was overwritten by a writer that records nothing (a
        config-entry migration, the reconfigure flow), so its source is unknown
        too. Never raises.
        """
        try:
            raw = self._data.get("settings_sources", {})
            if isinstance(raw, dict):
                return raw
        except Exception:  # pylint: disable=broad-exception-caught
            pass
        return {}

    async def async_record_settings_changes(self, changes: list[dict]) -> None:
        """Append settings-change entries and persist (capped at the newest 50).

        Each entry is normalized to ``{"key", "old", "new", "timestamp"}`` (plus a
        Stop Threshold row's ``old_effective`` and the writer's ``source``) and
        prepended so the list stays most-recent-first. A row with a ``source``
        also updates ``settings_sources`` for its key. No-op on empty/invalid input.
        """
        if not changes:
            return
        log = self._data.setdefault("settings_changelog", [])
        if not isinstance(log, list):
            log = []
            self._data["settings_changelog"] = log
        # Snapshot for the rollback below. Shallow copy is enough: entries are only
        # ever inserted or dropped wholesale, never edited in place.
        before = list(log)
        sources_raw = self._data.get("settings_sources")
        sources_before = dict(sources_raw) if isinstance(sources_raw, dict) else None
        sources = dict(sources_raw) if isinstance(sources_raw, dict) else {}

        from .suggestion_engine import is_effective_stop_row  # noqa: PLC0415

        now_iso = dt_util.now().isoformat()
        added = False
        inserted: list[dict[str, Any]] = []
        for ch in changes:
            if not isinstance(ch, dict) or "key" not in ch:
                continue
            row = {
                "key": str(ch.get("key")),
                "old": ch.get("old"),
                "new": ch.get("new"),
                "timestamp": ch.get("timestamp") or now_iso,
            }
            # A Stop Threshold row's resolved previous value (ws_api._note_stop_in_force).
            if ch.get("old_effective") is not None:
                row["old_effective"] = ch.get("old_effective")
            # Who wrote it (ws_api._record_option_changes: user, apply_suggestions,
            # store_download, ...). The row is skipped by readers that do not know it.
            source = ch.get("source")
            if isinstance(source, str) and source:
                row["source"] = source
                # A Stop another setting moved is not a write of the Stop setting.
                # The value is kept so a reader can tell a later write that records
                # nothing (a config-entry migration, the reconfigure flow) from the
                # one described: a different current value means the source is unknown.
                if not is_effective_stop_row(row):
                    sources[row["key"]] = {
                        "source": source, "timestamp": row["timestamp"], "value": row["new"],
                    }
            log.insert(0, row)
            inserted.append(row)
            added = True

        if not added:
            return
        self._data["settings_sources"] = sources

        # Newest first by the time each row records, not by position: a history
        # merge appends the imported rows after the local ones whatever their age,
        # and the limits below would drop a newer imported row (PR #529 review).
        def _age(row: Any) -> datetime:
            when = _parse_start_dt(row.get("timestamp")) if isinstance(row, dict) else None
            if when is None:
                return datetime.min.replace(tzinfo=dt_util.UTC)
            return when if when.tzinfo else when.replace(tzinfo=dt_util.UTC)

        log.sort(key=_age, reverse=True)

        # Keep only the newest entries (list is most-recent-first). The slots past
        # them go to the Stop rows the standby advisory can read
        # (``stop_threshold_changes``: this device's own, with a readable time);
        # a merge's foreign rows took them and evicted the last local change (PR
        # #529 review). Only rows the settings history lists count: a Stop row
        # for a Stop another setting moved is hidden there and took the slot of a
        # real change (PR #529 review); among those newest ones it is kept, and
        # past them it competes for the Stop slots.
        self._cap_settings_log(log)
        self._data["settings_changelog"] = log
        # Rows a cap evicts stay at hand while any record's save is pending: two
        # writers under different locks whose saves both fail put back each
        # other's evictions too (PR #558 review).
        self._settings_writes_pending = getattr(self, "_settings_writes_pending", 0) + 1
        try:
            await self.async_save()
        except BaseException:
            # Roll the insert back rather than leave an entry that was never
            # persisted: get_settings_changelog() reads straight off _data, so the
            # failed audit line would be shown as history and then written for real
            # by whatever saves next. Restored here rather than at the call sites so
            # every caller gets it, and the snapshot is taken before any mutation.
            # A cancelled save too: the row stayed and the next save wrote it (PR
            # #558 review). Only this call's rows and sources: another writer under
            # another lock can have added its own during the await, and the whole
            # snapshot put back took them out (PR #558 review).
            self._rollback_settings_rows(inserted, before, sources_before, sources, _age, log)
            raise
        finally:
            self._settings_writes_pending -= 1
            if self._settings_writes_pending <= 0:
                self._settings_writes_pending = 0
                self.__dict__.pop("_settings_evicted", None)
                self.__dict__.pop("_settings_rolled_back", None)

    def _cap_settings_log(self, log: list[Any], owner: list[Any] | None = None) -> None:
        """Cut a newest-first settings log to its cap, in place (see the caller).
        The rows it drops are kept in ``_settings_evicted`` while a record's save
        is pending, for a rollback (PR #558 review), filed under the log they left
        (``owner``, else ``log``): a log a wipe replaced does not give its rows to
        the new one (PR #558 review)."""
        if len(log) <= self.SETTINGS_CHANGELOG_MAX:
            return
        before_cap = list(log)
        try:
            self._cap_settings_log_inner(log)
        finally:
            kept = {id(r) for r in log}
            home = log if owner is None else owner
            pools: dict[int, tuple[list[Any], dict[int, Any]]] = self.__dict__.setdefault(
                "_settings_evicted", {}
            )
            evicted = pools.setdefault(id(home), (home, {}))[1]
            for row in before_cap:
                if id(row) not in kept:
                    evicted[id(row)] = row

    def _settings_evicted_from(self, log: Any) -> list[Any]:
        """The rows a pending write's cap dropped from ``log`` (see above)."""
        held = getattr(self, "_settings_evicted", {}).get(id(log))
        return list(held[1].values()) if held is not None and held[0] is log else []

    def _cap_settings_log_inner(self, log: list[Any]) -> None:
        """:meth:`_cap_settings_log`'s cut."""
        from .suggestion_engine import (  # noqa: PLC0415
            is_effective_stop_row,
            stop_threshold_changes,
        )

        cut, listed = len(log), 0
        for idx, row in enumerate(log):
            if not is_effective_stop_row(row):
                listed += 1
                if listed == self.SETTINGS_CHANGELOG_MAX:
                    cut = idx + 1
                    break
        older_stops = [
            row for row in log[cut:]
            if isinstance(row, dict) and stop_threshold_changes([row])
        ][: self.SETTINGS_CHANGELOG_KEEP_STOP]
        log[cut:] = older_stops

    def _rollback_settings_rows(
        self,
        inserted: list[dict[str, Any]],
        before: list[Any],
        sources_before: dict[str, Any] | None,
        sources: dict[str, Any],
        age: Callable[[Any], datetime],
        written: list[Any],
    ) -> None:
        """Undo one :meth:`async_record_settings_changes` whose save failed: its own
        rows out of the current log, the rows its cap dropped back in while
        ``written`` (the log it wrote) is still the store's, and each source it set
        back to the previous one while that is still its entry."""
        mine = {id(r) for r in inserted}
        # This call's rows are out for good: another writer's snapshot that still
        # holds one does not put it back (PR #558 review).
        dead: dict[int, Any] = self.__dict__.setdefault("_settings_rolled_back", {})
        for row in inserted:
            dead[id(row)] = row
        cur = self._data.get("settings_changelog")
        kept = [r for r in cur if id(r) not in mine] if isinstance(cur, list) else []
        if cur is written:
            # A wipe or an import that replaced the log meanwhile keeps its own: the
            # old rows put back reappeared in a history just cleared (PR #558 review).
            # Every row a pending write's cap evicted comes back too, so two failed
            # writes keep the whole saved log (PR #558 review).
            seen = {id(r) for r in kept}
            # Only this log's: a row an older write evicted from a log a wipe has
            # since replaced came back into the wiped history (PR #558 review).
            pool = self._settings_evicted_from(written)
            for row in [*before, *pool]:
                if id(row) not in seen and id(row) not in dead:
                    seen.add(id(row))
                    kept.append(row)
        kept.sort(key=age, reverse=True)
        # Another writer's row kept beside the ones put back stays within the cap
        # (PR #558 review); a lone failed write gets its own log back.
        self._cap_settings_log(kept, owner=cur if cur is written else None)
        if cur is written:
            # In place: a later rollback of another writer still sees its log.
            cur[:] = kept
            kept = cur
        self._data["settings_changelog"] = kept
        cur_src = self._data.get("settings_sources")
        if not isinstance(cur_src, dict):
            return
        restored = dict(cur_src)
        for key, entry in sources.items():
            if restored.get(key) is not entry or (
                sources_before is not None and sources_before.get(key) is entry
            ):
                continue  # another writer's, or one this call did not set
            if sources_before is not None and key in sources_before:
                restored[key] = sources_before[key]
            else:
                restored.pop(key, None)
        if restored or sources_before is not None:
            self._data["settings_sources"] = restored
        else:
            self._data.pop("settings_sources", None)

    # ─── On-device ML model versions (Stage 4) ────────────────────────────────

    def get_ml_model_versions(self) -> dict[str, Any]:
        """Return the map of on-device trained model specs (capability -> record).

        Each record is ``{spec, trained_at, cycle_count, metrics, baseline_auc}``
        where ``spec`` is a NumPy-only standardized-logistic model produced by
        :mod:`.ml.trainer`. Empty when nothing has been trained on-device.
        """
        raw = self._data.get("ml_model_versions")
        if isinstance(raw, dict):
            return cast(JSONDict, raw).copy()
        return {}

    async def set_ml_model_version(self, capability: str, record: dict[str, Any]) -> None:
        """Persist a trained model record for a capability (``total_energy`` since 0.5.8)."""
        versions: JSONDict = self._data.setdefault("ml_model_versions", {})
        versions[capability] = record
        await self.async_save()

    async def clear_ml_model_versions(self) -> None:
        """Drop all on-device trained models (reverts to embedded baselines)."""
        self._data["ml_model_versions"] = {}
        await self.async_save()

    def get_ml_last_training_run(self) -> str | None:
        """ISO timestamp of the last *completed* on-device training run, or None.

        Distinct from each model's ``trained_at`` (the promotion time): this
        advances on every run even when no model beat the baseline, so the panel's
        "Last trained" reflects that training actually ran.
        """
        ts = self._data.get("ml_last_training_run")
        return ts if isinstance(ts, str) else None

    async def set_ml_last_training_run(self, iso: str) -> None:
        """Record when on-device training last completed (regardless of promotion)."""
        self._data["ml_last_training_run"] = iso
        await self.async_save()

    def get_ml_training_history(self) -> dict[str, list[dict[str, Any]]]:
        """Per-capability held-out-score history across training runs.

        ``{capability: [{"ts": iso, "promoted": bool, "score": float,
        "higher_better": bool, "reason_code": str, "reason_params": dict}, ...]}``
        oldest-first, one entry per run. ``score`` is absent when the run had no
        held-out metric, ``reason_code`` when it promoted. Entries written before
        0.5.8 carry no ``promoted``. Empty until training has run.
        """
        raw = self._data.get("ml_training_history")
        return cast(dict[str, list[dict[str, Any]]], raw) if isinstance(raw, dict) else {}

    async def append_ml_training_history(self, run_iso: str, results: list[dict[str, Any]]) -> None:
        """Append one entry per capability for a training run.

        ``results`` is ``train_from_cycles``'s per-capability records; classifiers
        report ``new_auc`` (higher is better), regressors ``model_mae`` (lower is
        better). Every run is recorded, with whether it promoted and, when it did
        not, why (audit ML-20: the panel's trend badge read every candidate,
        promoted or not, and a run that promoted nothing left no reason to show).
        Retains at most ``ML_TRAINING_HISTORY_MAX`` runs each.
        """
        from .const import ML_TRAINING_HISTORY_MAX  # noqa: PLC0415

        hist: JSONDict = self._data.setdefault("ml_training_history", {})
        changed = False
        for rec in results or []:
            if not isinstance(rec, dict):
                continue
            cap = rec.get("capability")
            if not isinstance(cap, str) or not cap:
                continue
            entry: JSONDict = {"ts": run_iso, "promoted": bool(rec.get("promoted"))}
            if rec.get("new_auc") is not None:
                entry.update(score=round(float(rec["new_auc"]), 5), higher_better=True)
            elif rec.get("model_mae") is not None:
                entry.update(score=round(float(rec["model_mae"]), 5), higher_better=False)
            if not entry["promoted"]:
                params = rec.get("reason_params")
                entry["reason_code"] = str(rec.get("reason_code") or "unknown")
                entry["reason_params"] = dict(params) if isinstance(params, dict) else {}
                entry["reason"] = str(rec.get("reason") or "")
            series = hist.setdefault(cap, [])
            if not isinstance(series, list):
                series = hist[cap] = []
            series.append(entry)
            del series[:-ML_TRAINING_HISTORY_MAX]
            changed = True
        if changed:
            await self.async_save()

    def _matching_overrides(self) -> dict[str, Any]:
        """Matcher config merged last by ``async_match_profile``: none live.

        The live matcher always runs the shipped defaults. This is the seam the
        Playground's ``_SimStore`` overrides to replay with its own config (the
        what-if Stage-1 ratios). It also carried the on-device matcher weight
        tuner's record until that tuner was removed in 0.5.8 (audit MR-10: it
        never promoted on a real export).
        """
        return {}

    async def set_cycle_review(
        self,
        cycle_id: str,
        *,
        quality: str | None = None,
        golden: bool | None = None,
        tags: list[str] | None = None,
        notes: str | None = None,
    ) -> bool:
        """Attach an ML-Lab review to a cycle (Stage 4b).

        The review (``quality``/``golden``/``tags``/``notes``) is stored under the
        cycle's ``ml_review`` key (``golden`` pins a reference cycle; the quality
        model it once labelled stopped training in 0.5.8). Only the provided fields
        are updated. Returns True when the cycle was found and updated.
        """
        cycle = next(
            (c for c in self._data.get("past_cycles", []) if c.get("id") == cycle_id),
            None,
        )
        if not cycle:
            raise ValueError(f"Cycle {cycle_id} not found")
        prev_review = cycle.get("ml_review")
        prev_golden = bool(prev_review.get("golden")) if isinstance(prev_review, dict) else False
        review = dict(prev_review or {})
        if quality is not None:
            review["quality"] = quality
        if golden is not None:
            review["golden"] = bool(golden)
        if tags is not None:
            review["tags"] = list(tags)
        if notes is not None:
            review["notes"] = notes
        review["reviewed_at"] = dt_util.now().isoformat()
        cycle["ml_review"] = review
        # Golden cycles seed the profile's matching reference/envelope. When the
        # golden flag actually flips (either direction), rebuild the affected
        # profile so its envelope + reference cycle + cohesion cache reflect the
        # new golden set. Only when the value changed — an unchanged save stays
        # idempotent and skips the (executor-bound) rebuild.
        golden_changed = golden is not None and bool(golden) != prev_golden
        profile_name = cycle.get("profile_name")
        if golden_changed and isinstance(profile_name, str) and profile_name:
            await self.async_rebuild_envelope(profile_name)
        await self.async_save()
        # Don't log the full review (notes/tags are user-entered) — only field names.
        _changed = [
            n for n, v in (("quality", quality), ("golden", golden), ("tags", tags), ("notes", notes))
            if v is not None
        ]
        self._logger.info(
            "Recorded ML review for cycle %s (updated: %s)", cycle_id, ", ".join(_changed) or "none"
        )
        return True

    async def async_backfill_recorded_golden(self) -> int:
        """Flag manually-recorded cycles (meta.source == 'recorder') as golden
        references. Recorded == golden: a single stored flag, no duplicate field.
        Idempotent; saves only when something changed. Returns the count flagged.
        """
        cycles = self._data.get("past_cycles", [])
        if not isinstance(cycles, list):
            return 0
        # Snapshot each cycle's golden state (aligned by list position, which
        # _flag_recorded_cycles_golden never reorders) so we can rebuild exactly
        # the profiles whose cycles get newly flagged — golden cycles seed the
        # matching reference/envelope.
        before_golden = [
            bool(c.get("ml_review", {}).get("golden"))
            if isinstance(c, dict) and isinstance(c.get("ml_review"), dict)
            else False
            for c in cycles
        ]
        flagged = _flag_recorded_cycles_golden(cycles)
        if flagged:
            affected: set[str] = set()
            for was_golden, cycle in zip(before_golden, cycles):
                if was_golden or not isinstance(cycle, dict):
                    continue
                review = cycle.get("ml_review")
                if isinstance(review, dict) and review.get("golden"):
                    pname = cycle.get("profile_name")
                    if isinstance(pname, str) and pname:
                        affected.add(pname)
            for pname in affected:
                await self.async_rebuild_envelope(pname)
            await self.async_save()
            self._logger.info("Backfilled golden flag on %s recorded cycle(s)", flagged)
        return flagged

    def get_feedback_history(self) -> dict[str, dict[str, Any]]:
        """Return mutable feedback history mapping (cycle_id -> record)."""
        raw = self._data.setdefault("feedback_history", {})
        if isinstance(raw, dict):
            return cast(dict[str, dict[str, Any]], raw)
        return {}

    def get_pending_feedback(self) -> dict[str, dict[str, Any]]:
        """Return mutable pending feedback mapping (cycle_id -> request)."""
        raw = self._data.setdefault("pending_feedback", {})
        if isinstance(raw, dict):
            return cast(dict[str, dict[str, Any]], raw)
        return {}

    def add_pending_feedback(self, cycle_id: str, request_data: dict[str, Any]) -> None:
        """Add a pending feedback request (sync wrapper, does not save immediately)."""
        feedbacks = self.get_pending_feedback()
        feedbacks[cycle_id] = request_data
        # Caller must ensure save is called eventually

    def prune_orphaned_feedback(self) -> int:
        """Drop pending-feedback entries whose cycle no longer exists.

        A cycle that was deleted/merged/trimmed can leave its pending feedback
        behind, so the device's "needs review" count stays >0 while the Cycles
        review filter (which matches feedback ids against real cycles) shows
        nothing. Returns the number pruned; never raises. Caller saves.
        """
        try:
            pending = self._data.get("pending_feedback")
            if not isinstance(pending, dict) or not pending:
                return 0
            live_ids = {c.get("id") for c in self.get_past_cycles()}
            orphans = [cid for cid in list(pending) if cid not in live_ids]
            for cid in orphans:
                pending.pop(cid, None)
            return len(orphans)
        except Exception:  # noqa: BLE001
            return 0


    def get_profile(self, name: str) -> JSONDict | None:
        """Return a single profile by name with calculated stats (as list_profiles)."""
        _rows, by_name = self._profile_summaries()
        row = by_name.get(name)
        return dict(row) if row is not None else None

    def get_profiles(self) -> dict[str, JSONDict]:
        """Return mutable profiles mapping (profile_name -> profile data)."""
        raw = self._data.setdefault("profiles", {})
        if isinstance(raw, dict):
            return cast(dict[str, JSONDict], raw)
        return {}

    def get_past_cycles(self) -> list[CycleDict]:
        """Return mutable list of stored cycles."""
        raw = self._data.setdefault("past_cycles", [])
        if isinstance(raw, list):
            return cast(list[CycleDict], raw)
        return []

    def last_finished_cycle(self) -> CycleDict | None:
        """The most recent observed run, or None (#501's last-cycle sensors).

        ``past_cycles`` only (a download or a replayed history is not a run of this
        appliance), newest first whatever the list order (``_newest_cycle``), and
        only a cycle the cycle_finished trigger would announce
        (``cycle_end_is_finish``): an interrupted false start must not replace the
        wash it followed.

        Called on every entity refresh, so the scan is cached while the list, its
        length and its last element are unchanged and the cached cycle still sits
        at its index; a delete, merge, split, import or wipe changes one of those,
        and an in-place start time rewrite (reprocess, trim, interactive merge)
        bumps ``_start_edit_gen`` (PR #529 review: a reprocessed run moved from 10:00
        to 10:02 stayed behind a cached 10:01 one). The returned dict is the stored
        one, so an in-place trim or relabel shows.
        """
        cycles = self.get_past_cycles()
        key = (
            id(cycles), len(cycles), id(cycles[-1]) if cycles else None,
            getattr(self, "_start_edit_gen", 0), self.status_generation,
        )
        cached = getattr(self, "_last_finished_cache", None)
        if cached is not None and cached[0] == key:
            idx, cycle = cached[1], cached[2]
            if cycle is None or (0 <= idx < len(cycles) and cycles[idx] is cycle):
                return cycle
        best = _newest_cycle([
            c for c in cycles
            if isinstance(c, dict) and cycle_end_is_finish(c.get("status"))
            # An imported Cancel can keep ``completed`` (usage_stats._ran, PR #558 review).
            and c.get("termination_reason") != TerminationReason.USER_CANCEL
        ])
        best_idx = next(
            (i for i in range(len(cycles) - 1, -1, -1) if cycles[i] is best), -1
        )
        self._last_finished_cache = (key, best_idx, best)
        return cast("CycleDict | None", best)

    @property
    def status_generation(self) -> int:
        """Moves on every promotion or revert of a stored cycle's status (item 727a).

        For a cache keyed on the history's shape that reads ``status``: a label
        that promotes a run in place changes neither the count nor the last id.
        """
        return int(getattr(self, "_status_generation", 0))

    @property
    def label_generation(self) -> int:
        """Moves on every label set or cleared on an observed run: a label cleared
        and set again leaves the history's shape and statuses as they were, yet a
        check that read it meanwhile saw no matchable programme (PR #558 review)."""
        return int(getattr(self, "_label_generation", 0))

    # ── Legacy per-device community-store account ─────────────────────────────
    def get_store_account(self) -> dict[str, Any]:
        """The pre-global per-device store account incl. the refresh token.

        Read once by ``_migrate_online_to_global``, which hoists it into
        ``store_account.py`` and then clears it; nothing writes it any more.
        """
        raw = self._data.get("store_account")
        return dict(raw) if isinstance(raw, dict) else {}

    async def clear_store_account(self) -> None:
        self._data.pop("store_account", None)
        await self.async_save()

    def get_reference_cycles(self) -> list[CycleDict]:
        """Return the imported-store reference cycles.

        These are NOT in ``past_cycles``: they feed only the envelope shape and the
        matcher template, never usage/energy/count/trend stats.
        """
        raw = self._data.setdefault("reference_cycles", [])
        if isinstance(raw, list):
            return cast(list[CycleDict], raw)
        return []

    def get_backfill_cycles(self) -> list[CycleDict]:
        """Return the cycles recovered from raw power history (issue #344).

        A third list, deliberately neither of the other two. Like ``reference_cycles``
        these shape the envelope and can serve as a matching template once labelled, and
        never touch usage/energy/count stats. Unlike them they are **not** curated: they
        were auto-detected by replaying a history export, nothing has verified them, so
        they are never golden, never shareable, and never training data.
        """
        raw = self._data.setdefault("backfill_cycles", [])
        if isinstance(raw, list):
            return cast(list[CycleDict], raw)
        return []

    def iter_stored_cycles(self) -> list[CycleDict]:
        """Every stored cycle, from all three lists.

        The single source for "find a cycle by id" and "is this id still real?". Profile
        garbage collection and sample repair delete a profile whose ``sample_cycle_id``
        resolves to nothing, so a read path that forgets one of the lists silently
        destroys an import-only profile. Route those lookups through here rather than
        open-coding the union.
        """
        return [
            *self.get_past_cycles(),
            *self.get_reference_cycles(),
            *self.get_backfill_cycles(),
        ]

    # The settings an envelope build reads: the evidence sources pick its cycles
    # on the loop, the worker reads the rest (the DTW band, the #531 dishwasher
    # rule and the member programme ends by device type, the rhythm and tail
    # references by energy mode). Not the Stage-1 duration ratios.
    _ENVELOPE_SETTINGS = frozenset(
        {"_dtw_bandwidth", "_energy_mode", "_device_type", "_evidence_sources"}
    )

    def _set_match_setting(self, attr: str, value: Any) -> None:
        """Store one of the matcher's scoring settings (``match_settings``) in
        ``attr``, bumping ``match_settings_revision`` when its value changes, and
        ``envelope_settings_revision`` too when an envelope build reads it."""
        if getattr(self, attr, _MISSING) != value:
            self._match_settings_revision = getattr(self, "_match_settings_revision", 0) + 1
            if attr in self._ENVELOPE_SETTINGS:
                self._envelope_settings_revision = (
                    getattr(self, "_envelope_settings_revision", 0) + 1
                )
        setattr(self, attr, value)

    @property
    def match_settings_revision(self) -> int:
        """Bumped by every change of a ``match_settings`` value. Comparing it
        across a match tells a setting changed meanwhile even when it was changed
        back before the end: the matcher reads its settings after its trace
        preparation, so the ranking can be the intermediate settings' (the #530
        check, PR #529 review)."""
        return int(getattr(self, "_match_settings_revision", 0))

    @property
    def stop_threshold_w(self) -> float | None:
        """The detector's Stop Threshold, pushed in by the manager."""
        return getattr(self, "_stop_threshold_w", None)

    @stop_threshold_w.setter
    def stop_threshold_w(self, value: float | None) -> None:
        # A washer's envelope build finds the quiet tail at it (`_shape_tail_w`,
        # #541) while it runs, so a change, even one changed back before the
        # build ends, discards that build (PR #558 review). Not a match setting:
        # the matcher does not read it.
        if getattr(self, "_stop_threshold_w", None) != value:
            self._envelope_settings_revision = (
                getattr(self, "_envelope_settings_revision", 0) + 1
            )
        self._stop_threshold_w = value

    @property
    def envelope_settings_revision(self) -> int:
        """Bumped by every change of a setting an envelope build reads
        (``_ENVELOPE_SETTINGS``). A build such a change straddled is discarded; a
        Stage-1 ratio change is not one: no build reads it and nothing rebuilds
        after it, so discarding left e.g. a deleted cycle in the envelope (PR #529
        review)."""
        return int(getattr(self, "_envelope_settings_revision", 0))

    @property
    def profile_set_revision(self) -> int:
        """Bumped whenever a profile leaves the store under its name (deleted,
        renamed, cleaned up as an orphan, or dropped with the last imported or
        backfilled cycle relabelled or deleted out of it). A ranking taken across
        one can name a profile that is gone (the #530 check, review of PR #529).
        Narrower than ``_data_generation``, which also discards unrelated envelope
        builds, suggestion passes and Apply all."""
        return int(getattr(self, "_profile_set_revision", 0))

    def _profile_left(self) -> None:
        self._profile_set_revision = getattr(self, "_profile_set_revision", 0) + 1

    @property
    def dtw_bandwidth(self) -> float:
        """The Stage-3 Sakoe-Chiba band, pushed in by the manager."""
        return self._dtw_bandwidth

    @dtw_bandwidth.setter
    def dtw_bandwidth(self, value: float) -> None:
        self._set_match_setting("_dtw_bandwidth", value)

    @property
    def energy_mode(self) -> str:
        """The Stage-4 energy-agreement mode (``analysis.stage4_energy_mode``)."""
        return self._energy_mode

    @energy_mode.setter
    def energy_mode(self, value: str) -> None:
        self._set_match_setting("_energy_mode", value)

    @property
    def device_type(self) -> str | None:
        """The entry's device type, pushed in by the manager."""
        return self._device_type

    @device_type.setter
    def device_type(self, value: str | None) -> None:
        self._set_match_setting("_device_type", value)

    @property
    def artifact_min_duration_s(self) -> float:
        """The shortest pause, dip or spike marked as an anomaly (#565); 0 = built-in."""
        return self._artifact_min_duration_s

    @artifact_min_duration_s.setter
    def artifact_min_duration_s(self, value: Any) -> None:
        """A finite, non-negative number of seconds; anything else reads as 0."""
        try:
            seconds = float(value)
        except (TypeError, ValueError, OverflowError):
            seconds = 0.0
        if isinstance(value, bool) or not math.isfinite(seconds) or seconds < 0:
            seconds = 0.0
        if seconds != getattr(self, "_artifact_min_duration_s", 0.0):
            # A refresh this change straddled measured on the old minimum: its
            # marks are discarded (`_async_refresh_cycle_artifacts`).
            self._artifact_settings_revision = (
                getattr(self, "_artifact_settings_revision", 0) + 1
            )
        self._artifact_min_duration_s = seconds

    async def async_refresh_all_cycle_artifacts(self) -> int:
        """Recompute every stored cycle's anomaly marks and save if any changed.

        After a change of ``artifact_min_duration_s`` (#565): the marks are cached on
        the cycles and otherwise refreshed only nightly or for the profile a cycle
        end touched.
        """
        changed = await self._async_refresh_cycle_artifacts(None)
        if changed:
            await self.async_save()
        return changed

    async def _async_refresh_cycle_artifacts(
        self, profiles: frozenset[str] | None, *, again: bool = True
    ) -> int:
        """Collect in the executor, then apply on the loop, unless the minimum
        length changed meanwhile: the marks were measured on the old one, and the
        refresh that change started writes the current ones (a mark kept after the
        minimum was set back, PR #558 review). Nor to a cycle whose trace, start or
        label changed meanwhile: its marks were measured on the old time axis or
        programme, and the edit (a trim) measures its own (PR #558 review). Nor
        when its programme's envelope was rebuilt meanwhile: those marks read the
        old bands, and replaced the ones a cycle end's refresh had just measured on
        the new; that programme is measured again, once (``again``; PR #558
        review). The number of cycles updated."""
        revision = getattr(self, "_artifact_settings_revision", 0)
        # Each trace held, so its identity stays its own until the apply.
        measured = {
            id(c): (c, c.get("power_data"), c.get("start_time"), c.get("profile_name"))
            for c in self.iter_stored_cycles() if isinstance(c, dict)
        }
        envelopes = self._data.get("envelopes")
        bands = dict(envelopes) if isinstance(envelopes, dict) else {}
        pending = await self.hass.async_add_executor_job(
            self._collect_cycle_artifact_updates, profiles
        )
        if getattr(self, "_artifact_settings_revision", 0) != revision:
            self._logger.debug("Discarding anomaly marks measured on a changed minimum")
            return 0

        def _unchanged(cycle: CycleDict) -> bool:
            was = measured.get(id(cycle))
            return was is not None and was[0] is cycle and (
                cycle.get("power_data") is was[1]
                and cycle.get("start_time") == was[2]
                and cycle.get("profile_name") == was[3]
            )

        now = self._data.get("envelopes")
        now = now if isinstance(now, dict) else {}
        kept: list[tuple[CycleDict, list[dict[str, Any]]]] = []
        rebuilt: set[str] = set()
        for cycle, fresh in pending:
            if not _unchanged(cycle):
                continue
            name = cycle.get("profile_name")
            if name and now.get(name) is not bands.get(name):
                rebuilt.add(str(name))
                continue
            kept.append((cycle, fresh))
        count = self._apply_cycle_artifact_updates(kept)
        if rebuilt and again:
            self._logger.debug("Measuring anomaly marks again on rebuilt bands: %s", rebuilt)
            count += await self._async_refresh_cycle_artifacts(frozenset(rebuilt), again=False)
        return count

    @property
    def evidence_sources(self) -> tuple[str, ...]:
        """Categories currently allowed to shape a profile."""
        return self._evidence_sources

    @evidence_sources.setter
    def evidence_sources(self, value: Any) -> None:
        """Accept a user selection, falling back to all categories.

        An empty or unrecognised selection is treated as "all": with nothing allowed
        every envelope would be empty and every profile unmatchable, which is worse than
        ignoring the setting. Unknown names are dropped rather than trusted.
        """
        wanted = tuple(
            name for name in PROFILE_EVIDENCE_SOURCES
            if isinstance(value, (list, tuple, set, frozenset)) and name in value
        )
        if not wanted:
            if value:
                self._logger.warning(
                    "Ignoring profile-evidence selection %s: no known category left, "
                    "falling back to all", value,
                )
            wanted = tuple(PROFILE_EVIDENCE_SOURCES)
        self._set_match_setting("_evidence_sources", wanted)

    @property
    def save_debug_traces(self) -> bool:
        """Whether rich per-cycle debug traces are persisted with each cycle.

        Pushed in by the manager from entry options, the way energy_mode and
        evidence_sources are; the store has no access to them itself.
        """
        return self._save_debug_traces

    @save_debug_traces.setter
    def save_debug_traces(self, value: Any) -> None:
        self._save_debug_traces = bool(value)

    def iter_evidence_cycles(self) -> list[CycleDict]:
        """Stored cycles the user allows to shape a profile.

        The gated twin of :meth:`iter_stored_cycles`. Use this for the envelope, the
        matcher's snapshot pool and the matching template - anything that answers "what
        does this profile look like". Never use it for a lookup by id or a validity check:
        an excluded cycle still exists, and profile garbage collection reading this view
        would delete a profile whose only cycles the user had merely stopped trusting.
        """
        allowed = self._evidence_sources
        out: list[CycleDict] = []
        if EVIDENCE_REAL_CYCLES in allowed:
            out.extend(self.get_past_cycles())
        if EVIDENCE_REFERENCE_CYCLES in allowed:
            out.extend(self.get_reference_cycles())
        if EVIDENCE_BACKFILL_CYCLES in allowed:
            out.extend(self.get_backfill_cycles())
        return out

    def find_stored_cycle(self, cycle_id: str) -> tuple[CycleDict | None, str]:
        """Locate a cycle by id, returning it with the name of the list holding it.

        The origin is what decides capability: ``past`` cycles are fully editable,
        ``backfill`` cycles can be labelled and trimmed (#518) but not split, and
        ``reference`` cycles can only be labelled.
        """
        for origin, cycles in (
            ("past", self.get_past_cycles()),
            ("reference", self.get_reference_cycles()),
            ("backfill", self.get_backfill_cycles()),
        ):
            match = next((c for c in cycles if c.get("id") == cycle_id), None)
            if match is not None:
                return match, origin
        return None, ""

    def set_cycle_store_share(self, cycle_id: str, share: dict[str, str] | None) -> bool:
        """Record (or with None clear) where a cycle was shared in the community store:
        ``{"cycle_id", "profile_id", "program"}``. The store bridge reads it to refuse a
        second copy after the program or appliance is renamed (item 746). In memory
        only; the caller saves. Returns False when no stored cycle has that id."""
        cycle, _origin = self.find_stored_cycle(cycle_id)
        if cycle is None:
            return False
        if share:
            cycle["store_share"] = dict(share)
        else:
            cycle.pop("store_share", None)
        return True

    def get_shareable_cycles(self) -> list[dict[str, Any]]:
        """Recorded/golden reference cycles eligible to share to the community store.

        A cycle qualifies when it is hand-flagged golden (``ml_review.golden``) or a
        manual recording (``meta.source == "recorder"``) and carries a program label.
        Imported ``reference_cycles`` are intentionally excluded (you do not re-share
        what you downloaded). Returns light summaries (no traces), most-recent-first;
        the whole set (not a page) so the panel's share tree can offer all of them.
        Never raises.
        """
        out: list[dict[str, Any]] = []
        for c in self.get_past_cycles():
            if not isinstance(c, dict):
                continue
            program = str(c.get("profile_name") or "").strip()
            if not program:
                continue
            review = c.get("ml_review") if isinstance(c.get("ml_review"), dict) else {}
            meta = c.get("meta") if isinstance(c.get("meta"), dict) else {}
            if not (review.get("golden") or meta.get("source") == "recorder"):
                continue
            out.append({
                "id": c.get("id"),
                "profile_name": program,
                "start_time": c.get("start_time"),
                "duration": c.get("duration"),
                "source": meta.get("source"),
            })
        out.sort(key=lambda r: r.get("start_time") or "", reverse=True)
        return out

    def stored_trace_hashes(self) -> set[str]:
        """Content hashes of every stored cycle's trace (audit STORE-05)."""
        out: set[str] = set()
        for c in self.iter_stored_cycles():
            try:
                h = trace_content_hash(decompress_power_data(c))
            except Exception:  # noqa: BLE001 - one bad trace must not block imports
                h = None
            if h:
                out.add(h)
        return out

    def reference_import_verdict(
        self, points: Any, meta: dict[str, Any], known_hashes: set[str] | None = None
    ) -> str:
        """``ok``, ``invalid``, ``low_quality`` or ``duplicate`` for an import.

        The quality and duplicate checks apply to community-store downloads only
        (``meta.community``, set by the store bridge). Not ``store_cycle_id``: the
        selective import passes one for the user's own exported cycles too, and
        the user's own data is never second-guessed.
        """
        pairs = _usable_reference_pairs(points)
        if pairs is None:
            return "invalid"
        if not meta.get("community"):
            return "ok"
        if not _store_trace_ok(pairs):
            return "low_quality"
        h = trace_content_hash(pairs)
        hashes = known_hashes if known_hashes is not None else self.stored_trace_hashes()
        if h and h in hashes:
            return "duplicate"
        return "ok"

    def _add_reference_cycle_nosave(
        self, profile_name: str, points: list[list[float]], meta: dict[str, Any],
        *, id_pool: set[Any] | None = None, known_hashes: set[str] | None = None,
    ) -> str:
        """Validate + append one reference cycle. NO envelope rebuild, NO save.

        The mutation core shared by ``add_reference_cycle`` (single-cycle: rebuild +
        save after) and ``async_import_data_selective`` (bulk: rebuild each touched
        profile once + a single save at the end). Returns the new cycle id, or ``""``
        when the trace is unusable, or a store trace fails the quality bar or is
        already stored (mutating nothing). ``known_hashes`` lets a bulk caller hash
        the store once; it is updated with each import, so a bundle dedups itself.
        """
        # Validate the trace BEFORE creating any persistent state (profile entry / reference
        # cycle): a garbage trace returns "" and mutates nothing. Same rule the import guard
        # uses to decide whether a replace has anything usable to refill a destination with.
        if self.reference_import_verdict(points, meta, known_hashes) != "ok":
            return ""
        pairs = _usable_reference_pairs(points)
        if pairs is None:
            return ""
        if known_hashes is not None and meta.get("community"):
            h = trace_content_hash(pairs)
            if h:
                known_hashes.add(h)
        duration = float(pairs[-1][0] - pairs[0][0])
        # Re-base to offset 0 so envelope reconstruction and DTW work correctly.
        origin = pairs[0][0]
        if origin != 0.0:
            pairs = [[p[0] - origin, p[1]] for p in pairs]
        now = dt_util.as_utc(dt_util.now())
        store_id = str(meta.get("store_cycle_id") or "")
        cycle: CycleDict = {
            "profile_name": profile_name,
            "power_data": pairs,
            "start_time": now.isoformat(),
            # Keep the timestamp interval consistent with the imported duration
            # (both were previously "now", giving a zero-length interval).
            "end_time": (now + timedelta(seconds=duration)).isoformat(),
            "duration": duration,
            "status": "completed",
            # Not golden (audit STORE-04): `_effective_golden_flags` lets a store
            # import define the shape only in a profile with none of the user's own.
            "meta": {
                "source": f"store:{store_id}" if store_id else "store",
                "store_uploaded_at": meta.get("store_uploaded_at"),
            },
        }
        if meta.get("sampling_interval"):
            # ignore a malformed sampling_interval rather than raise mid-import
            with contextlib.suppress(TypeError, ValueError, OverflowError):
                cycle["sampling_interval"] = float(meta["sampling_interval"])
        # Only the real-history-to-reference import supplies this (register item
        # 353). A community-store download has no termination_reason and never
        # gets one here, which is exactly what keeps
        # `async_repair_banked_tails` off curated data: the repair looks for
        # `TerminationReason.SMART`, so a store cycle is unreachable to it by
        # construction rather than by a filter someone could later relax.
        _reason = meta.get("termination_reason")
        if isinstance(_reason, str) and _reason:
            cycle["termination_reason"] = _reason
        # The user's trim or edit (register item 384's sibling): the envelope build
        # treats either as a corrected length, which the #531 cut-off vote never
        # overrules (review of PR #529). Not golden: a store import still shapes
        # no profile that has runs of the user's own.
        for _marker in ("trim", "edited"):
            if meta.get(_marker):
                cycle["meta"][_marker] = meta[_marker]
        _manual = meta.get("manual_duration")
        if _manual is not None and not isinstance(_manual, bool):
            with contextlib.suppress(TypeError, ValueError, OverflowError):
                _md = float(_manual)
                if math.isfinite(_md) and _md > 0:
                    cycle["manual_duration"] = _md
        # A reference cycle implies its program exists locally; create a minimal profile
        # entry if absent so the matcher iterates it and the rebuild can set its template.
        profiles = self._data.setdefault("profiles", {})
        if profile_name not in profiles:
            profiles[profile_name] = {"avg_duration": duration}
        # The source's keepalive rows, re-based with the trace: without them the
        # quiet they filled reads as observed, e.g. as a terminal event for the
        # #531 cut-off vote (review of PR #529). A source that does not say stays
        # without the field.
        syn = meta.get(SYNTHETIC_OFFSETS_KEY)
        if isinstance(syn, list):
            rebased: list[float] = []
            for o in syn:
                with contextlib.suppress(TypeError, ValueError, OverflowError):
                    rebased.append(float(o) - origin)
            set_synthetic_offsets(cycle, rebased)
        self._add_cycle_data(cycle, target=self._data.setdefault("reference_cycles", []), id_pool=id_pool)
        return str(cycle.get("id", ""))

    async def add_reference_cycle(
        self, profile_name: str, points: list[list[float]], meta: dict[str, Any],
        *, known_hashes: set[str] | None = None,
    ) -> str:
        """Import a reference cycle downloaded from the store into ``reference_cycles``.

        ``points`` is a raw trace of ``[offset_seconds, watts]`` pairs. ``meta`` may carry
        ``store_cycle_id`` (-> ``meta.source = "store:<id>"``), ``store_uploaded_at`` and
        ``sampling_interval``. The cycle is stamped with import-time timestamps (its real
        run time is meaningless locally) and forced ``status="completed"``, then the
        envelope is rebuilt. Never accumulates lifetime energy or touches ``past_cycles``.
        """
        cid = self._add_reference_cycle_nosave(
            profile_name, points, meta, known_hashes=known_hashes
        )
        if not cid:
            return ""
        await self.async_rebuild_envelope(profile_name)
        await self.async_save()
        return cid

    # ── Profile groups (Stage 5: near-duplicate variants) ──────────────────────

    def get_profile_groups(self) -> dict[str, JSONDict]:
        """Return mutable profile-groups mapping (group_name -> {members, created_at}).

        A group bundles near-duplicate profiles (e.g. the same program at
        different temperature/spin). The matcher scores every member on its own
        curve, collapses a cohesive group into one family afterwards, and picks the
        exact member once the group wins (no aggregate curve since #400). Groups
        with fewer than 2 present members are ignored by the matcher.
        """
        raw = self._data.setdefault("profile_groups", {})
        if not isinstance(raw, dict):
            self._data["profile_groups"] = {}
            return self._data["profile_groups"]
        # Drop members that no longer exist as profiles (kept consistent lazily).
        profiles = self.get_profiles()
        for g in raw.values():
            if isinstance(g, dict) and isinstance(g.get("members"), list):
                kept = [m for m in g["members"] if m in profiles]
                # Written only when a member went: the Playground and the match
                # snapshots read this from the executor, and a write on every
                # read raced a panel edit of the same list (PR #558 review).
                if len(kept) != len(g["members"]):
                    g["members"] = kept
        return cast(dict[str, JSONDict], raw)

    def profile_groups_snapshot(self) -> dict[str, JSONDict]:
        """A copy of the profile groups without deleted members. Never writes.

        For readers off the loop (the Playground, a replay's snapshots): the
        lazy pruning in ``get_profile_groups`` writes the stored list, which could
        replace a panel edit made meanwhile (PR #558 review).
        """
        raw = self._data.get("profile_groups")
        if not isinstance(raw, dict):
            return {}
        profiles = self.get_profiles()
        out = copy.deepcopy(raw)
        for g in out.values():
            if isinstance(g, dict) and isinstance(g.get("members"), list):
                g["members"] = [m for m in g["members"] if m in profiles]
        return cast(dict[str, JSONDict], out)

    def _members_in_other_groups(self, members: list[str], exclude: str | None) -> dict[str, str]:
        """Map any member already assigned to a DIFFERENT group -> that group name."""
        owner: dict[str, str] = {}
        for gname, g in self.get_profile_groups().items():
            if gname == exclude or not isinstance(g, dict):
                continue
            for m in (g.get("members") or []):
                owner.setdefault(m, gname)
        return {m: owner[m] for m in members if m in owner}

    async def create_profile_group(self, name: str, members: list[str]) -> bool:
        """Create (or overwrite) a group with the given member profile names."""
        name = (name or "").strip()
        if not name:
            raise ValueError("Group name is required")
        profiles = self.get_profiles()
        members = [m for m in dict.fromkeys(members or []) if m in profiles]
        # A profile may belong to at most one group (else _grouped_snapshots would
        # collapse it inconsistently). Reject up front — no partial mutation.
        conflicts = self._members_in_other_groups(members, exclude=name)
        if conflicts:
            raise ValueError(
                "Already in another group: "
                + ", ".join(f"{m} ({g})" for m, g in conflicts.items())
            )
        groups = self.get_profile_groups()
        groups[name] = {"members": members, "created_at": dt_util.now().isoformat()}
        self._cohesion_cache_generation += 1
        await self.async_save()
        self._logger.info("Created profile group %r with %d members", name, len(members))
        return True

    async def set_profile_group_members(self, name: str, members: list[str]) -> bool:
        """Replace a group's member list. Deletes the group if left empty."""
        groups = self.get_profile_groups()
        if name not in groups:
            raise ValueError(f"Group {name} not found")
        profiles = self.get_profiles()
        members = [m for m in dict.fromkeys(members or []) if m in profiles]
        conflicts = self._members_in_other_groups(members, exclude=name)
        if conflicts:
            raise ValueError(
                "Already in another group: "
                + ", ".join(f"{m} ({g})" for m, g in conflicts.items())
            )
        if members:
            groups[name]["members"] = members
        else:
            groups.pop(name, None)
        self._cohesion_cache_generation += 1
        await self.async_save()
        return True

    async def rename_profile_group(self, name: str, new_name: str) -> bool:
        groups = self.get_profile_groups()
        new_name = (new_name or "").strip()
        if name not in groups or not new_name:
            raise ValueError("Group not found or new name empty")
        if new_name != name:
            if new_name in groups:
                raise ValueError(f"A group named {new_name!r} already exists")
            groups[new_name] = groups.pop(name)
        self._cohesion_cache_generation += 1
        await self.async_save()
        return True

    async def delete_profile_group(self, name: str) -> bool:
        groups = self.get_profile_groups()
        if groups.pop(name, None) is None:
            return False
        self._cohesion_cache_generation += 1
        await self.async_save()
        self._logger.info("Deleted profile group %r", name)
        return True

    def _profile_curve(self, name: str, n: int = 150) -> np.ndarray | None:
        """A profile's envelope average resampled to n points, or None."""
        env = self._data.get("envelopes", {}).get(name) if isinstance(self._data.get("envelopes"), dict) else None
        avg = env.get("avg") if isinstance(env, dict) else None
        if not avg or not isinstance(avg[0], (list, tuple)):
            return None
        ys = np.asarray([float(p[1]) for p in avg], dtype=float)
        if ys.size < 4:
            return None
        return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, ys.size), ys)

    @staticmethod
    def _shape_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Duration- and amplitude-tolerant shape similarity in (0,1].

        Peak-normalises both curves (so temperature/spin amplitude differences
        don't count against membership) then aligns them with a Sakoe-Chiba-band
        DTW (so a longer heating or draining phase at a different setting warps
        into alignment instead of being penalised as a different shape). 1.0 =
        identical shape; genuinely different programs score low even after warping.
        """
        na = a / (float(a.max()) or 1.0)
        nb = b / (float(b.max()) or 1.0)
        dist = analysis.compute_dtw_lite(na, nb, band_width_ratio=0.2)
        norm = dist / max(len(na), 1)  # mean per-sample distance on [0,1] curves
        return 1.0 / (1.0 + norm / 0.15)

    def group_cohesion(self, members: list[str]) -> float:
        """Minimum pairwise shape similarity among a group's members (1.0 =
        identical shapes; see _shape_similarity for the DTW/peak-normalised
        metric). Low cohesion means the members are not really the same program,
        so a family win would say little about which one ran - the matcher does
        not map a group below GROUP_MIN_COHESION (its members compete on their
        own) and the UI warns the user.

        Results are cached per member-set and invalidated via
        ``_cohesion_cache_generation`` (incremented by group mutation methods) so
        the DTW pairwise comparison does not run on the event loop every 5 minutes.
        """
        key = tuple(sorted(members))
        with self._cohesion_cache_lock:
            if self._cohesion_cache_generation != self._cohesion_cache_generation_checked:
                self._cohesion_cache.clear()
                self._cohesion_cache_generation_checked = self._cohesion_cache_generation
            if key in self._cohesion_cache:
                return self._cohesion_cache[key]
            curves = [c for c in (self._profile_curve(m) for m in members) if c is not None]
            if len(members) < 2:
                # A genuinely single-member group is trivially cohesive (and is never
                # mapped as a family anyway).
                result = 1.0
            elif len(curves) < 2:
                # Multi-member but too few built curves -> insufficient evidence, treat as
                # NOT cohesive, so its members keep competing on their own for now.
                result = 0.0
            else:
                result = 1.0
                for i in range(len(curves)):
                    for j in range(i + 1, len(curves)):
                        result = min(result, self._shape_similarity(curves[i], curves[j]))
            self._cohesion_cache[key] = result
            return result

    def _match_groups(self) -> dict[str, Any] | None:
        """A copy of the profile groups for ``async_match_profile`` to map, taken
        when it is called (edits mutate the stored mapping in place). None when
        they cannot be read: ``_grouped_snapshots`` then reads them itself.
        Never raises."""
        try:
            return self.profile_groups_snapshot()
        except Exception:  # pylint: disable=broad-exception-caught
            return None

    def _grouped_snapshots(
        self, snapshots: list[dict[str, Any]], groups: dict[str, Any] | None = None
    ) -> tuple[list[dict[str, Any]], dict[str, list[str]], dict[str, dict[str, Any]]]:
        """Map each *cohesive* group to its member snapshots for the Stage-5 pass.

        Returns (snapshots, group_members, member_snaps). Snapshots are returned
        **unchanged**: every member is scored on its own curve, and the family is
        formed afterwards by ``collapse_group_candidates`` (#400). Groups with <2
        present members, or cohesion below GROUP_MIN_COHESION, are not mapped at
        all, so their members simply stay individual candidates.

        Until #400 this method averaged the member curves into one ``__group__``
        aggregate snapshot. That is what the collapse replaces: on a temperature
        family the averaged curve belongs to no member (it has a half-height
        heating block and an energy figure neither member reaches), which cost the
        family the program-level match before Stage 5 could pick between them.

        ``groups``: the profile groups to map (``async_match_profile`` reads them
        when called); the store's current ones when omitted.
        """
        if groups is None:
            groups = self.profile_groups_snapshot()
        if not groups:
            return snapshots, {}, {}
        by_name = {s["name"]: s for s in snapshots}
        group_members: dict[str, list[str]] = {}
        member_snaps: dict[str, dict[str, Any]] = {}
        for gname, g in groups.items():
            present = [m for m in (g.get("members") or []) if m in by_name]
            if len(present) < 2 or self.group_cohesion(present) < GROUP_MIN_COHESION:
                continue  # keep members individual
            group_members[f"__group__{gname}"] = present
            for m in present:
                member_snaps[m] = by_name[m]
        return snapshots, group_members, member_snaps

    def _single_template_gate(
        self,
        single_view: list[dict],
        current_power: list[float],
        current_duration: float,
        group_members: dict[str, list[str]],
        member_snaps: dict[str, dict[str, Any]],
        pauses_fn: Callable[[str], bool | None] | None,
        durations: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """What the end gates read on a live member match (#486) unless the member
        winner is confirmed (:func:`_member_gate_confirmed`): the single-template
        ranking as a match of its own, i.e. exactly what they read with member
        templates off.

        Its winner (a Stage-5 family resolved to a member the way the result's own
        winner is, with the same two safeguards), that winner's score as the
        confidence and its expected duration, the ranking's own margin as the
        ambiguity and its #288 prefix-landscape verdict. Every end gate - Smart
        Termination, the anti-crease finalise, the late shortening, the deferral,
        the per-profile tail, terminal-spin and pause statistics the detector looks
        up by name - was calibrated on this ranking, and the member ranking moved
        them both ways: unguarded it split three washer cycles and ended two dryers
        early (register item 555), and reading only its confidence and duration
        from here while calling every disagreement ambiguous (the first guard)
        ended 32 cycles more than a minute later and 4 earlier (end_gate_eval
        --loo --all-formats: the forced ambiguity blocked the anti-crease finalise
        and Smart Termination, the member ranking's own prefix verdict blocked the
        finalise where both agreed, and a family's member came from the member
        ranking). An empty ranking reads as ambiguous at no confidence.
        ``contenders`` is :func:`_ambiguity_contenders` on this ranking. Never
        raises.
        """
        try:
            if not single_view:
                return {"profile": None, "confidence": 0.0, "expected": None,
                        "ambiguous": True, "prefix": False, "contenders": None}
            top = single_view[0]
            name = str(top.get("name"))
            score = float(top.get("score") or 0.0)
            expected = float(top.get("profile_duration") or 0.0)
            ambiguous = _ambiguity_from_candidates(single_view)[1]
            doubt = False
            if _is_family_row(top, group_members):
                chosen, fit, member_dur = self._stage5_pick_member(
                    current_power, current_duration, group_members[name], member_snaps,
                    in_progress=True, preferred=top.get("group_best_member"),
                )
                name = chosen
                if member_dur:
                    expected = float(member_dur)
                if fit is not None and score > 0 and fit < 0.55 * score:
                    ambiguous = doubt = True
                if expected and current_duration > expected * 1.05:
                    ambiguous = doubt = True
            prefix = _prefix_landscape_ambiguity(single_view, expected, pauses_fn)
            return {"profile": name or None, "confidence": score,
                    "expected": expected or None, "ambiguous": bool(ambiguous),
                    "prefix": bool(prefix),
                    "contenders": _ambiguity_contenders(
                        single_view, group_members, durations or {}, name, expected, doubt
                    )}
        except Exception:  # noqa: BLE001 - never fail a match over its gate view
            return {"profile": None, "confidence": 0.0, "expected": None,
                    "ambiguous": True, "prefix": False, "contenders": None}

    def _stage5_pick_member(
        self, current_power: list[float], current_duration: float,
        members: list[str], member_snaps: dict[str, dict[str, Any]],
        in_progress: bool = False,
        preferred: str | None = None,
    ) -> tuple[str, float | None, float | None]:
        """Within a winning group, pick the member whose integrated ENERGY best
        matches the cycle.

        Group members already share shape and duration (that is what the cohesion
        gate collapses them for), so the within-group discriminator is temperature
        / spin, and the clean signal for that is integrated energy (Sum P*dt) --
        NOT whole-cycle mean power (diluted, because hotter cycles also run longer)
        nor peak (dominated by the ~constant heating-element draw, so it is flat
        across variants). Validated on real store data (leave-one-cycle-out member
        pick, 196 cycles): energy-only 73.3% vs the old duration*mean*peak product
        63.3%; adding any duration term back regressed it (grouped members are
        duration-cohesive, so duration only adds noise). Duration is still returned
        (for ETA and the overrun guard) but is intentionally not part of selection.

        ``in_progress`` marks a live, still-running cycle and makes the comparison
        like-for-like, exactly as Stage 4 does (#400): each member is integrated
        only up to the elapsed time via the shared ``analysis.prefix_mean``. Without
        it the partial cycle's energy is graded against every member's COMPLETE
        energy, and since a partial figure is always the smaller one the group
        resolves to its coolest member for most of every run - the same defect this
        stage exists to fix, one stage later. Off at cycle end, where the whole-cycle
        comparison is the correct one and item 99's validation applies unchanged.

        While the cycle is RUNNING, ``preferred`` - the sibling the full pipeline
        scored best (``group_best_member``) - wins instead: mid-cycle the energy
        pick lost to it, 29.8% vs 63.8% right member at 90% elapsed over 47 group
        wins, and on user groups 51.0% vs 62.7% (audit MATCH-DECIDE-04, MR-04). At
        cycle end the energy pick stands; the two measurements there disagree.

        Returns (member_name, individual_fit_score, member_avg_duration). The fit
        score is the chosen member's own alignment score, used as a sanity check."""
        cur = np.asarray(current_power, dtype=float)
        if cur.size == 0 or not members:
            return (members[0] if members else ""), None, None
        # Energy proxy = mean power * duration; the 1/3600 Wh factor cancels in the
        # log-ratio, so this is exact up to that constant.  This proxy equals the
        # true integral only because `current_power` is already resampled onto a
        # uniform grid by the matcher; raw or irregular traces must use
        # signal_processing.integrate_wh instead.
        cur_energy = float(cur.mean()) * float(current_duration)

        def agree(a: float, b: float, scale: float) -> float:
            if a <= 0 or b <= 0:
                return 0.0
            return 1.0 / (1.0 + abs(math.log(a / b)) / scale)

        best_m, best_sc, best_dur = members[0], -1.0, None
        use_preferred = bool(
            in_progress and preferred in members and member_snaps.get(preferred)
        )
        if use_preferred:
            best_m = str(preferred)
            best_dur = float(member_snaps[best_m].get("avg_duration") or 0.0) or None
        for m in () if use_preferred else members:
            snap = member_snaps.get(m)
            if not snap:
                continue
            sp = np.asarray(snap.get("sample_power") or [], dtype=float)
            if sp.size == 0:
                continue
            md = float(snap.get("avg_duration") or 0.0)
            if in_progress:
                mem_mean, mem_span = analysis.prefix_mean(
                    sp, current_duration, float(snap.get("sample_span_s") or md or 0.0), md
                )
                mem_energy = mem_mean * mem_span
            else:
                mem_energy = float(sp.mean()) * md
            # Scale 0.30 is validated as insensitive over 0.25-0.40 on real data.
            sc = agree(cur_energy, mem_energy, 0.30)
            if sc > best_sc:
                best_sc, best_m, best_dur = sc, m, md
        fit = None
        snap = member_snaps.get(best_m)
        if snap and snap.get("sample_power"):
            try:
                fit = float(analysis.find_best_alignment(current_power, snap["sample_power"], 1.0)[0])
            except Exception:  # pylint: disable=broad-exception-caught
                fit = None
        return best_m, fit, best_dur

    # ------------------------------------------------------------------
    # A1: Underrun anomaly helpers
    # ------------------------------------------------------------------

    def get_profile_median_duration(
        self, profile_name: str, exclude_id: str | None = None, *,
        completed_only: bool = False, min_count: int = 2, natural_only: bool = False,
    ) -> float | None:
        """Median cycle duration (s) for this profile across all labeled cycles,
        without the cycle ``exclude_id`` (the Playground's replayed one).
        ``completed_only``: finished runs only, the programme length item 725
        compares to (an underrun must not qualify another, PR #558 review), never
        an untrusted hand end, a Cancel, a force end stored completed or a run
        promoted to completed against this very length (``status_promoted``, or
        ``was_promoted`` once a trim or merge made it final), each
        at its corrected ``manual_duration`` when plausible, as the envelope
        learns it. ``natural_only``: runs that ended naturally
        (``COMPLETION_BY_PROGRAMME_REASONS``), whatever their status, never a
        stop, a force end or a promoted run; the same correction. ``min_count``: fewer durations
        give None. Never raises.

        Both of those name the programme length a run is promoted against, a
        "what does this profile look like" reading: with Real cycles excluded
        from the evidence they read none (PR #558 review). The plain median
        (the underrun display) keeps the observed history."""
        corrected = completed_only or natural_only
        try:
            if corrected and EVIDENCE_REAL_CYCLES not in self._evidence_sources:
                return None
            def _length(c: CycleDict) -> float | None:
                # Each row on its own: one unreadable duration ("bad") raised and
                # took the programme's median with it (PR #558 review).
                raw = c.get("duration")
                if isinstance(raw, bool):
                    return None  # true read as 1.0 s (PR #558 review)
                try:
                    stored = float(raw)  # type: ignore[arg-type]
                except (TypeError, ValueError, OverflowError):
                    return None
                if not math.isfinite(stored) or stored <= 0:
                    return None
                # Judged against the trace span where there is one, as the envelope
                # judges it; a summary-only row by its stored length (PR #558 review).
                return (corrected and _sane_manual_duration(
                    c.get("manual_duration"), _trace_span_s(c) or stored
                )) or stored

            def _reason_ok(c: CycleDict) -> bool:
                # A malformed end reason ([]) raised in the set tests below and took
                # the programme's median with it: that row alone is left out (PR
                # #558 review). A legacy row with none keeps counting.
                reason = c.get("termination_reason")
                return reason is None or isinstance(reason, str)

            durations = [
                _length(c)
                for c in self.get_past_cycles()
                if c.get("profile_name") == profile_name and c.get("duration")
                and (exclude_id is None or c.get("id") != exclude_id)
                and (not corrected or _reason_ok(c))
                and (not completed_only or (
                    c.get("status") == "completed"
                    # A hand stop or a force end is no programme length, even
                    # stored completed (PR #558 review).
                    and c.get("termination_reason") not in _NOT_A_PROGRAMME_LENGTH
                    # Nor a run promoted against this length: counted, it would
                    # lower the bar for the next promotion (PR #558 review), a
                    # trimmed or merged one included (``was_promoted``).
                    and not c.get("status_promoted") and not c.get("was_promoted")
                ))
                and (not natural_only or (
                    c.get("status") in ("completed", "interrupted")
                    and c.get("termination_reason") in COMPLETION_BY_PROGRAMME_REASONS
                    # Nor here a run promoted against this length (PR #558 review).
                    and not c.get("status_promoted") and not c.get("was_promoted")
                ))
            ]
            # A stored "0" or a NaN is no length (PR #558 review).
            lengths = [d for d in durations if d is not None and math.isfinite(d) and d > 0]
            return float(np.median(lengths)) if len(lengths) >= max(1, min_count) else None
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------------
    # A2: Energy anomaly helpers
    # ------------------------------------------------------------------

    def get_profile_energy_stats(self, profile_name: str) -> dict[str, float] | None:
        """Energy stats {avg_wh, std_wh, n} for this profile. None if fewer than 3 cycles. Never raises."""
        try:
            energies = [
                float(c["energy_wh"])
                for c in self.get_past_cycles()
                if c.get("profile_name") == profile_name and c.get("energy_wh")
            ]
            if len(energies) < 3:
                return None
            arr = np.asarray(energies, dtype=float)
            return {"avg_wh": float(np.mean(arr)), "std_wh": float(np.std(arr)), "n": len(energies)}
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------------
    # A4: Profile warm-up mode helper
    # ------------------------------------------------------------------

    def get_profile_labeled_count(
        self, profile_name: str, exclude_id: str | None = None, *, every_list: bool = False,
    ) -> int:
        """Number of labeled cycles for this profile, without ``exclude_id``.
        ``every_list``: imported reference and backfilled runs too
        (``iter_stored_cycles``). Never raises."""
        try:
            pool = self.iter_stored_cycles() if every_list else self.get_past_cycles()
            return sum(
                1 for c in pool
                if c.get("profile_name") == profile_name
                and (exclude_id is None or c.get("id") != exclude_id)
            )
        except Exception:  # noqa: BLE001
            return 0

    def profile_has_reference_cycles(self, profile_name: str) -> bool:
        """True if this profile was seeded from imported store reference cycle(s).

        Such a profile is a trusted, community-shared template that the user
        downloaded to match immediately, so it is exempt from the local warm-up
        gate (which exists to stabilise profiles built from a few local cycles).
        """
        try:
            return any(
                c.get("profile_name") == profile_name
                for c in self.get_reference_cycles()
            )
        except Exception:  # noqa: BLE001
            return False

    # ------------------------------------------------------------------
    # B1: Lifetime energy accumulator (HA Energy dashboard)
    # ------------------------------------------------------------------

    def get_lifetime_energy_wh(self) -> float:
        """Total accumulated lifetime energy (Wh). Pure getter — never persists. Never raises."""
        try:
            return float(self._data.get("lifetime_energy_wh", 0.0))
        except Exception:  # noqa: BLE001
            return 0.0

    async def async_add_lifetime_energy_wh(self, wh: float) -> None:
        """Add *wh* (clamped >= 0) to the lifetime energy total and persist.

        Called exactly once per completed cycle so it never double-counts. Does
        not backfill from history — the meter starts at 0 and accumulates forward.
        Ignores non-numeric input.
        """
        try:
            add = max(0.0, float(wh))
        except (ValueError, TypeError, OverflowError):
            return
        base = self.get_lifetime_energy_wh()
        self._data["lifetime_energy_wh"] = round(base + add, 3)
        await self.async_save()

    # ------------------------------------------------------------------
    # Lifetime cost (#501 follow-up): the Total Cost sensor
    # ------------------------------------------------------------------

    def _lifetime_float(self, key: str) -> float | None:
        """A stored lifetime figure as a finite float, or None. Never raises."""
        value = self._data.get(key)
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) else None

    def _add_lifetime_float(self, key: str, value: Any) -> None:
        """Add ``value`` to a lifetime figure in memory WITHOUT persisting; a
        missing or non-finite value adds nothing."""
        if value is None or isinstance(value, bool):
            return
        try:
            add = float(value)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(add):
            return
        base = self._lifetime_float(key) or 0.0
        self._data[key] = round(base + add, 4)

    def _seed_lifetime_sum(self, key: str, values: Any) -> None:
        """Start a lifetime figure from the stored runs when there is none yet.

        Only when the stored value is missing or unusable, so it runs once per
        store and never moves a running total. With nothing on record the key
        stays absent and its sensor reads unknown. Never raises."""
        try:
            if self._lifetime_float(key) is not None:
                return
            total = 0.0
            seen = False
            for raw in values:
                if raw is None or isinstance(raw, bool):
                    continue
                try:
                    value = float(raw)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(value):
                    total += value
                    seen = True
            if seen:
                self._data[key] = round(total, 4)
            else:
                self._data.pop(key, None)
        except Exception:  # noqa: BLE001 - a seed must never break a load
            self._logger.debug("Could not seed %s", key, exc_info=True)

    def get_lifetime_cost(self) -> float | None:
        """What every stored run has cost, in HA's currency, or None before any
        run had a cost. Pure getter. Never raises."""
        return self._lifetime_float("lifetime_cost")

    def add_lifetime_cost(self, cost: Any) -> None:
        """Add one stored run's cost in memory WITHOUT persisting.

        Called once per stored run at its end, before the lifetime-energy save
        that persists it (one write per cycle). A run without a cost adds
        nothing; a negative one (a negative dynamic price) counts as it is.
        """
        self._add_lifetime_float("lifetime_cost", cost)

    def _seed_lifetime_cost(self) -> None:
        """Seed the lifetime cost from the stored runs' costs (see
        ``_seed_lifetime_sum``)."""
        self._seed_lifetime_sum(
            "lifetime_cost",
            (c.get("cost") for c in self.get_past_cycles() if isinstance(c, dict)),
        )

    def get_lifetime_water_l(self) -> float | None:
        """Litres every stored run has used (#579), or None before any run had a
        water total. Pure getter. Never raises."""
        return self._lifetime_float("lifetime_water_l")

    def add_lifetime_water(self, litres: Any) -> None:
        """Add one stored run's litres in memory WITHOUT persisting, like
        ``add_lifetime_cost``. A run without a total adds nothing."""
        self._add_lifetime_float("lifetime_water_l", litres)

    def _seed_lifetime_water(self) -> None:
        """Seed the lifetime water from the stored runs' totals (#579)."""
        self._seed_lifetime_sum(
            "lifetime_water_l",
            (
                c.get("water_l")
                for c in self.get_past_cycles()
                if isinstance(c, dict) and c.get("water_status") == WATER_STATUS_OK
            ),
        )

    def get_lifetime_cycle_count(self) -> int:
        """Cycles this appliance has run, ever - the odometer.

        Only ever increments (never regresses when history is trimmed, merged or
        deleted from), so it is the correct basis for milestone crossings, the
        maintenance reminders and the cycle-count sensor (#414).

        Floored at ``len(past_cycles)``: a stored record is evidence of a run, so
        the odometer can never read below the number of records on hand. That makes
        the getter correct even before :meth:`_heal_lifetime_cycle_count` has
        persisted the floor (a v8->v9 seed predating a replace-mode import), and it
        stops a hand-correction from being quietly undone at the next restart. Pure
        getter - never persists. Never raises; returns 0 when unset.
        """
        try:
            stored = int(self._data.get("lifetime_cycle_count", 0) or 0)
        except Exception:  # noqa: BLE001
            stored = 0
        try:
            return max(stored, len(self.get_past_cycles()))
        except Exception:  # noqa: BLE001
            return stored

    def set_lifetime_cycle_count(self, count: int, *, force: bool = False) -> None:
        """Set the lifetime cycle count in memory WITHOUT persisting.

        The cycle-end path batches this with the immediately-following lifetime
        energy save (:meth:`async_add_lifetime_energy_wh`) so the store is written
        once per cycle. Encapsulates the storage key so callers need not touch
        ``_data`` directly. Ignores non-integer input.

        This is an odometer: it changes when a cycle persists, or when the user
        explicitly corrects it. A decrease is therefore refused unless ``force``
        is set (the user-correction path, WS ``set_lifetime_cycle_count``), so no
        ordinary code path can walk the appliance's life total backwards - the bug
        behind discussion #414, where deleting a record lowered the count and an
        external "every 30 cycles" maintenance task stopped firing.
        """
        try:
            value = int(count)
        except (TypeError, ValueError, OverflowError):
            return
        if value < 0:
            return
        if not force and value < self.get_lifetime_cycle_count():
            return
        self._data["lifetime_cycle_count"] = value

    def _heal_lifetime_cycle_count(self) -> None:
        """Persist the ``len(past_cycles)`` floor that the getter already applies.

        The v8->v9 migration seeded the counter from the history that existed at
        that moment, and a replace-mode selective import can overwrite history
        without its ``lifetime_stats``. Either way the appliance has demonstrably
        run at least as many cycles as are stored. Writing the floor down at load
        keeps the stored key in step with
        :meth:`get_lifetime_cycle_count`, so an export carries the real reading.
        Only ever increases. Never raises.
        """
        try:
            try:
                stored = int(self._data.get("lifetime_cycle_count", 0) or 0)
            except (TypeError, ValueError, OverflowError):
                # Same fallback :meth:`get_lifetime_cycle_count` uses: an unusable
                # stored value is no reading at all, so the floor below replaces it
                # outright. Skipping the heal instead left the malformed value in
                # ``_data``, which ``export_data`` copies verbatim, so it travelled
                # into the export and back in on the next import.
                self._logger.debug(
                    "Lifetime cycle count %r is not a number; replacing it with the "
                    "stored-history floor",
                    self._data.get("lifetime_cycle_count"),
                )
                stored = 0
            real = len(self.get_past_cycles())
            if real > stored:
                self._data["lifetime_cycle_count"] = real
                self._logger.debug(
                    "Healed lifetime cycle count %d -> %d (stored history is larger)",
                    stored,
                    real,
                )
        except Exception:  # noqa: BLE001
            self._logger.debug("Lifetime cycle count heal failed", exc_info=True)

    # ------------------------------------------------------------------
    # Armed program (pre-arm a manual program for the next cycle, #411)
    # ------------------------------------------------------------------

    def get_armed_program(self) -> str | None:
        """Return the program the user pinned for the current or next cycle.

        Persisted because arming is an idle-time action: the user picks the
        programme now and starts the machine later, so it has to survive a Home
        Assistant restart in between. (The mid-cycle pin rides the active-cycle
        snapshot instead, see ``manual_program_name``.) Never raises.
        """
        try:
            value = self._data.get("armed_program")
            return value if isinstance(value, str) and value else None
        except Exception:  # noqa: BLE001
            return None

    async def async_set_armed_program(self, program: str | None) -> None:
        """Persist (or clear, with ``None``) the armed program. Never raises."""
        try:
            if isinstance(program, str) and program:
                self._data["armed_program"] = program
            else:
                self._data.pop("armed_program", None)
            await self.async_save()
        except Exception:  # noqa: BLE001
            # In-memory arming (manager._armed_program) has already taken effect and
            # is what applies the program to the next cycle, so this is not a failed
            # arm - it is an arm that will not survive a restart. Worth a warning
            # rather than a debug line, because the user sees no error and would have
            # no way to explain the choice being gone after a restart.
            self._logger.warning(
                "Failed to persist the armed program; it stays armed for this session "
                "but will not survive a Home Assistant restart",
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # E1: Maintenance log & predictive-maintenance reminders (Group E)
    # ------------------------------------------------------------------

    def get_maintenance_log(self) -> list[dict[str, Any]]:
        """Return logged maintenance events, most-recent-first. Never raises.

        Each entry is ``{"id", "date", "event_type", "notes", "cycle_count_at_log"}``
        (the last is absent on entries logged before #414). Entries with an
        unparseable date sort last.
        """
        try:
            raw = self._data.get("maintenance_log", [])
            if not isinstance(raw, list):
                return []
            entries = [dict(e) for e in raw if isinstance(e, dict)]
            _floor = datetime.min.replace(tzinfo=dt_util.UTC)
            entries.sort(
                key=lambda e: _parse_maintenance_dt(e.get("date")) or _floor,
                reverse=True,
            )
            return entries
        except Exception:  # noqa: BLE001
            return []

    async def async_add_maintenance_event(
        self, event_type: str, date: str | None = None, notes: str = ""
    ) -> dict[str, Any]:
        """Append a maintenance event and persist. Returns the created entry.

        ``event_type`` must be one of :data:`MAINTENANCE_EVENT_TYPES` or the id of
        one of this device's custom tasks (else raises ``ValueError``). ``date``
        defaults to the current timestamp; a short unique id is generated for the
        entry. A custom task's entry also records its name at the time, so the log
        still reads after the task is renamed or removed (#461).
        """
        custom = self._find_maintenance_task(event_type)
        if event_type not in MAINTENANCE_EVENT_TYPES and custom is None:
            raise ValueError(f"Unknown maintenance event_type: {event_type!r}")
        when = date if isinstance(date, str) and date else dt_util.now().isoformat()
        # Reject a date the log cannot read back, for the same reason event_type is
        # validated above: an unparseable date poisons the entry twice over. It makes
        # the stamp below rewind the odometer by the WHOLE retained history (the
        # parser returns None and `_odometer_at(None)` reads that as "since the
        # beginning of time"), and `cycles_since_maintenance` then skips the entry
        # when picking the latest event for its type - so the task reports as never
        # serviced and its reminder comes due immediately. The WS handler already
        # maps ValueError to `invalid_format`.
        parsed_when = _parse_maintenance_dt(when)
        if parsed_when is None:
            raise ValueError(f"Unparseable maintenance date: {when!r}")
        entry: dict[str, Any] = {
            "id": uuid.uuid4().hex[:12],
            "date": when,
            "event_type": event_type,
            "notes": str(notes or ""),
            # Odometer reading at the moment of servicing (#414). "Cycles since" is
            # then a subtraction against the monotonic lifetime counter instead of a
            # scan of `past_cycles`, which shrinks when the user deletes a record (and
            # was capped at 200 until 0.5.8) - both of which silently froze the
            # reminder. Derived from the event's own date rather than from "now", so
            # a back-dated entry ("descaled it three months ago") still reports the
            # cycles run since that date instead of collapsing to zero.
            "cycle_count_at_log": self._odometer_at(parsed_when),
        }
        if custom is not None:
            entry["task_name"] = str(custom.get("name") or "")
        log = self._data.setdefault("maintenance_log", [])
        if not isinstance(log, list):
            log = []
            self._data["maintenance_log"] = log
        log.append(entry)
        await self.async_save()
        return entry

    async def async_delete_maintenance_event(self, event_id: str) -> bool:
        """Remove a maintenance event by id, persist, and report whether removed."""
        log = self._data.get("maintenance_log")
        if not isinstance(log, list):
            return False
        remaining = [e for e in log if not (isinstance(e, dict) and e.get("id") == event_id)]
        if len(remaining) == len(log):
            return False
        self._data["maintenance_log"] = remaining
        await self.async_save()
        return True

    # ─── Playground presets ────────────────────────────────────────────────────
    # Named snapshots of the Playground's settings control panel. Sandbox data:
    # nothing here ever reaches the live detector or matcher - the user publishes
    # individual values to entry.options explicitly (ws_set_options) if they want
    # them live. Stored per device because the values are device-scale (watts,
    # seconds tuned for THIS appliance). Stored records are kept as written: a
    # key the Playground no longer offers (the pre-0.5.8 matcher weights) is
    # filtered when the list is read for the panel, never deleted here.

    def get_playground_presets(self) -> dict[str, JSONDict]:
        """Return the mutable playground-presets mapping (name -> record).

        Each record is ``{"values": {...}, "created_at": iso, "updated_at": iso}``.
        Self-heals a corrupt/missing key to an empty mapping. Never raises.
        """
        raw = self._data.setdefault("playground_presets", {})
        if not isinstance(raw, dict):
            self._data["playground_presets"] = {}
            return cast(dict[str, JSONDict], self._data["playground_presets"])
        return cast(dict[str, JSONDict], raw)

    @staticmethod
    def _playground_preset_key(name: str) -> str:
        """Canonical storage key for a Playground preset name.

        Save and delete MUST derive the key the same way: truncating only on save
        meant a name longer than the cap was stored truncated but looked up in
        full, leaving a preset that could never be deleted. The trailing strip()
        runs after the clamp so a cut landing mid-space cannot bake a trailing
        space into the key.
        """
        return (name or "").strip()[:PLAYGROUND_PRESET_NAME_MAX].strip()

    async def async_save_playground_preset(
        self, name: str, values: dict[str, Any]
    ) -> JSONDict:
        """Create or overwrite a named Playground preset and persist it.

        ``values`` must already be sanitized by ``playground.sanitize_setting_values``
        (the store deliberately does not import the playground module - that would
        be a cycle). Raises ``ValueError`` for an empty name, an empty value map, or
        when the per-device preset cap is reached by a NEW name.
        """
        name = self._playground_preset_key(name)
        if not name:
            raise ValueError("Preset name is required")
        if not isinstance(values, dict) or not values:
            raise ValueError("Preset has no settings to save")
        presets = self.get_playground_presets()
        existing = presets.get(name)
        if existing is None and len(presets) >= PLAYGROUND_PRESET_MAX:
            raise ValueError(
                f"Preset limit reached ({PLAYGROUND_PRESET_MAX}); delete one first"
            )
        now = dt_util.now().isoformat()
        created = now
        if isinstance(existing, dict) and isinstance(existing.get("created_at"), str):
            created = existing["created_at"]
        record: JSONDict = {
            "values": dict(values),
            "created_at": created,
            "updated_at": now,
        }
        presets[name] = record
        await self.async_save()
        self._logger.info(
            "Saved playground preset %r with %d values", name, len(values)
        )
        return record

    async def async_delete_playground_preset(self, name: str) -> bool:
        """Remove a Playground preset by name; report whether one was removed."""
        presets = self.get_playground_presets()
        if presets.pop(self._playground_preset_key(name), None) is None:
            return False
        await self.async_save()
        self._logger.info("Deleted playground preset %r", name)
        return True

    def _cycles_after(
        self, since: datetime | None, *, include_all_statuses: bool = False
    ) -> int:
        """Stored cycles that started after *since* (all of them if None).

        A scan of the stored history, so it shrinks when a record is deleted (and was
        capped at 200 cycles until 0.5.8). Used only to place a maintenance event on
        the odometer at log time, and as the legacy fallback for events logged
        before that stamp existed. Never raises.

        ``include_all_statuses`` selects the basis, and the two callers need
        different ones. :meth:`_odometer_at` rewinds the lifetime odometer, which
        counts every persisted cycle regardless of status, so it must subtract on
        that same basis or the rewind is short and the stamp it writes is too high.
        The legacy date-scan fallback keeps the completed-only basis it was
        written with, so entries logged before the stamp existed keep answering
        the way they always did.
        """
        try:
            cycles = [
                c for c in self.get_past_cycles()
                if isinstance(c, dict)
                and (include_all_statuses or c.get("status") == "completed")
            ]
            if since is None:
                return len(cycles)
            count = 0
            for c in cycles:
                start = _parse_start_dt(c.get("start_time"))
                if start is None:
                    continue
                # A naive stamp cannot be compared with the aware `since` at all
                # ("can't compare offset-naive and offset-aware datetimes"), and an
                # ISO string without an offset parses naive - reachable through an
                # import or a hand-edited file even though every record this device
                # writes is aware. Read as UTC, the same way `newest` does in
                # async_repair_profile_samples.
                if start.tzinfo is None:
                    start = start.replace(tzinfo=dt_util.UTC)
                # Guarded per cycle, not once around the loop: the outer handler
                # below returns 0 for the WHOLE tally, and 0 means "no cycles since
                # that date", so a single odd record used to make _odometer_at stamp
                # the CURRENT odometer onto a back-dated event. cycles_since_maintenance
                # then subtracts that stamp and the reminder is late by every cycle
                # run since the service.
                try:
                    if start > since:
                        count += 1
                except TypeError:  # pragma: no cover - defensive
                    continue
            return count
        except Exception:  # noqa: BLE001
            return 0

    def _odometer_at(self, when: datetime | None) -> int:
        """The lifetime cycle count as it stood at *when*.

        ``odometer_now - cycles_after(when)``, clamped to >= 0. For "now" this is
        simply the current reading; for a back-dated maintenance entry it rewinds
        the odometer by the cycles run since that date.

        The rewind counts every persisted status, matching what the odometer itself
        counts. Rewinding on completed-only left the stamp too high by the number of
        interrupted or force-stopped runs in between, and since
        :meth:`cycles_since_maintenance` subtracts that stamp, the reminder came due
        late by the same amount. Never raises.
        """
        try:
            return max(
                0,
                self.get_lifetime_cycle_count()
                - self._cycles_after(when, include_all_statuses=True),
            )
        except Exception:  # noqa: BLE001
            return 0

    def _latest_maintenance_by_type(self) -> dict[str, tuple[datetime, dict[str, Any]]]:
        """The most recent log entry per event type, as ``(date, entry)``. One pass.

        Entries whose date does not parse are skipped, as they always were when
        picking the latest event for a type. Never raises.
        """
        latest: dict[str, tuple[datetime, dict[str, Any]]] = {}
        try:
            for e in self._data.get("maintenance_log", []) or []:
                if not isinstance(e, dict):
                    continue
                event_type = e.get("event_type")
                if not isinstance(event_type, str):
                    continue
                dt = _parse_maintenance_dt(e.get("date"))
                if dt is None:
                    continue
                current = latest.get(event_type)
                if current is None or dt > current[0]:
                    latest[event_type] = (dt, e)
        except Exception:  # noqa: BLE001
            return {}
        return latest

    def _maintenance_origin(self, task_id: str) -> tuple[int, datetime | None] | None:
        """Where a never-logged task starts counting: ``(odometer, date)``, or None.

        A custom task counts from when it was created or last switched on, a preset
        type from the baseline :meth:`sync_maintenance_baselines` stamped when its
        reminder first applied. The original five types have no origin: never
        logged, they count the whole odometer, as before #461. Never raises.
        """
        try:
            if task_id.startswith(MAINTENANCE_CUSTOM_TASK_PREFIX):
                record = self._find_maintenance_task(task_id)
                count, when = (
                    (record.get("since_cycle_count"), record.get("since"))
                    if record is not None else (None, None)
                )
            elif task_id in MAINTENANCE_COUNT_FROM_ENABLE_TYPES:
                baselines = self._data.get("maintenance_baselines")
                stamp = baselines.get(task_id) if isinstance(baselines, dict) else None
                count, when = (
                    (stamp.get("cycle_count"), stamp.get("date"))
                    if isinstance(stamp, dict) else (None, None)
                )
            else:
                return None
            if not isinstance(count, (int, float)) or isinstance(count, bool):
                return None
            return int(count), _parse_maintenance_dt(when)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _days_since(when: datetime | None) -> float | None:
        """Days elapsed since *when* (never negative), or None without a date.

        An interval, so it is taken on UTC: two aware local stamps subtract on
        wall-clock fields and are an hour off across a DST change (DETECT-01).
        """
        if when is None:
            return None
        try:
            return max(0.0, (utc_now() - dt_util.as_utc(when)).total_seconds() / 86400.0)
        except (TypeError, ValueError, OverflowError):
            return None

    def _maintenance_since(
        self,
        task_id: str,
        latest: dict[str, tuple[datetime, dict[str, Any]]],
    ) -> tuple[int, float | None]:
        """``(cycles, days)`` since a task was last done (or started counting).

        Measured against the monotonic lifetime odometer
        (:meth:`get_lifetime_cycle_count`): the reading now minus the reading stamped
        on the most recent matching event. That is retention-proof and
        deletion-proof, which the previous ``past_cycles`` scan was not - past the
        old 200-cycle cap it stopped rising and every deleted record set the
        reminder back (#414). Events logged before the stamp existed have no
        reading to subtract, so they fall back to the old date-based scan.

        Never logged: from the task's origin (:meth:`_maintenance_origin`) when it
        has one; a preset type or custom task without one has not started counting
        yet (0, the next config load stamps it); one of the original five counts the
        whole odometer. ``days`` is None when there is no date to count from.
        """
        odometer = self.get_lifetime_cycle_count()
        hit = latest.get(task_id)
        if hit is not None:
            when, entry = hit
            stamp = entry.get("cycle_count_at_log")
            if isinstance(stamp, (int, float)) and not isinstance(stamp, bool):
                cycles = max(0, odometer - int(stamp))
            else:
                # The date scan reads every stored record, and the maintenance sensor
                # asks on every power reading, so it is cached until a cycle is added
                # (odometer), deleted (record count), changes status (the scan counts
                # completed runs, item 727a), moves its start (a trim or merge) or the
                # history is replaced, or the task is logged again. The stored ids
                # too: a split and a delete together leave the count where it was.
                past = self.get_past_cycles()
                try:
                    key: tuple[Any, ...] | None = (
                        when.isoformat(), odometer, len(past),
                        hash(tuple(c.get("id") for c in past if isinstance(c, dict))),
                        self.status_generation, getattr(self, "_start_edit_gen", 0),
                        getattr(self, "_data_generation", 0),
                    )
                except TypeError:
                    key = None  # an imported id that cannot be hashed: scan, no cache
                cached = self._legacy_maintenance_cache.get(task_id)
                if key is not None and cached is not None and cached[0] == key:
                    cycles = cached[1]
                else:
                    cycles = self._cycles_after(when)
                    if key is not None:
                        self._legacy_maintenance_cache[task_id] = (key, cycles)
            return cycles, self._days_since(when)
        origin = self._maintenance_origin(task_id)
        if origin is not None:
            count, when = origin
            return max(0, odometer - count), self._days_since(when)
        if (
            task_id in MAINTENANCE_COUNT_FROM_ENABLE_TYPES
            or task_id.startswith(MAINTENANCE_CUSTOM_TASK_PREFIX)
        ):
            return 0, None
        return odometer, None

    def cycles_since_maintenance(self, event_type: str) -> int:
        """Cycles this appliance has run since it was last serviced for *event_type*.

        See :meth:`_maintenance_since`. Note the odometer counts every persisted
        cycle, including ones recorded as interrupted or force-stopped, where the
        old scan counted only completed ones: a filter still gets dirty on a run the
        watchdog had to close. Never raises.
        """
        try:
            return self._maintenance_since(
                str(event_type), self._latest_maintenance_by_type()
            )[0]
        except Exception:  # noqa: BLE001
            return 0

    def get_maintenance_status(self, reminder_cfg: dict[str, Any] | None) -> list[dict[str, Any]]:
        """Every active reminder with how far along it is (#461). Never raises.

        Built-in types with a positive interval in ``reminder_cfg`` (in its order),
        then this device's custom tasks with any interval set. Each row is
        ``{"id", "custom", "name", "cycles_interval", "days_interval",
        "cycles_since", "days_since", "due", "programs"}``; ``name`` is the user's
        text for a custom task and None for a built-in type (callers translate
        those); ``days_since`` is whole days, or None when there is no date to count
        from; ``programs`` mark the task done when they finish (#480). A task is due
        when either of its intervals is reached.
        """
        rows: list[dict[str, Any]] = []
        try:
            latest = self._latest_maintenance_by_type()
            programs = self.get_maintenance_programs()

            def _row(task_id: str, name: str | None, cycles: int, days: int) -> None:
                since_cycles, since_days = self._maintenance_since(task_id, latest)
                rows.append({
                    "id": task_id,
                    "custom": name is not None,
                    "name": name,
                    "cycles_interval": cycles,
                    "days_interval": days,
                    "cycles_since": since_cycles,
                    "days_since": None if since_days is None else int(since_days),
                    "due": is_due(since_cycles, cycles, since_days, days),
                    "programs": programs.get(task_id, []),
                })

            if isinstance(reminder_cfg, dict):
                for event_type, threshold in reminder_cfg.items():
                    try:
                        thr = int(threshold)
                    except (TypeError, ValueError, OverflowError):
                        continue
                    if thr > 0:
                        _row(str(event_type), None, thr, 0)
            for task in self.get_maintenance_tasks():
                cycles = int(task.get("cycles") or 0)
                days = int(task.get("days") or 0)
                if cycles > 0 or days > 0:
                    _row(task["id"], str(task.get("name") or task["id"]), cycles, days)
        except Exception:  # noqa: BLE001
            self._logger.debug("Maintenance status failed", exc_info=True)
        return rows

    def get_maintenance_due(self, reminder_cfg: dict[str, Any] | None) -> list[str]:
        """Ids of the tasks that are due: built-in types, then custom tasks.

        For each event type with a positive integer threshold in ``reminder_cfg``,
        includes it when ``cycles_since_maintenance(event_type) >= threshold``; a
        custom task is due when its cycle or day interval is reached. Never raises.
        """
        return [row["id"] for row in self.get_maintenance_status(reminder_cfg) if row["due"]]

    def sync_maintenance_baselines(self, reminder_cfg: dict[str, Any] | None) -> bool:
        """Stamp or clear the counting origin of the preset types (#461).

        A preset type (salt, rinse aid, lint filter, condenser) counts from the
        moment its reminder applies, not from odometer 0, so neither an upgrade nor
        switching the reminder on opens with "due". Called on every config load:
        a type that is on and has no baseline gets one at the current odometer; a
        type that is off loses its baseline, so switching it on again later counts
        from then. A logged event still takes precedence over the baseline.

        Cheap and idempotent; returns whether anything changed and, if so,
        schedules a debounced write rather than awaiting one (this runs inside
        ``async_setup``, whose awaits are billed to startup time, #408). Never raises.
        """
        try:
            raw = self._data.get("maintenance_baselines")
            baselines = dict(raw) if isinstance(raw, dict) else {}
            changed = not isinstance(raw, dict) and raw is not None
            cfg = reminder_cfg if isinstance(reminder_cfg, dict) else {}
            for event_type in sorted(MAINTENANCE_COUNT_FROM_ENABLE_TYPES):
                try:
                    enabled = int(cfg.get(event_type) or 0) > 0
                except (TypeError, ValueError, OverflowError):
                    enabled = False
                if enabled and not isinstance(baselines.get(event_type), dict):
                    baselines[event_type] = {
                        "cycle_count": self.get_lifetime_cycle_count(),
                        "date": dt_util.now().isoformat(),
                    }
                    changed = True
                elif not enabled and event_type in baselines:
                    del baselines[event_type]
                    changed = True
            if not changed:
                return False
            self._data["maintenance_baselines"] = baselines
            self.schedule_save()
            return True
        except Exception:  # noqa: BLE001
            self._logger.debug("Maintenance baseline sync failed", exc_info=True)
            return False

    # ── Custom maintenance tasks (#461) ──────────────────────────────────────

    def _maintenance_task_list(self) -> list[dict[str, Any]]:
        """The live custom-task list, self-healed to a list. Never raises."""
        raw = self._data.get("maintenance_tasks")
        if not isinstance(raw, list):
            raw = []
            self._data["maintenance_tasks"] = raw
        return raw

    def _find_maintenance_task(self, task_id: Any) -> dict[str, Any] | None:
        """The stored record of a custom task by id, or None. Never raises."""
        if not isinstance(task_id, str) or not task_id.startswith(MAINTENANCE_CUSTOM_TASK_PREFIX):
            return None
        raw = self._data.get("maintenance_tasks")
        if not isinstance(raw, list):
            return None
        for task in raw:
            if isinstance(task, dict) and task.get("id") == task_id:
                return task
        return None

    def get_maintenance_tasks(self) -> list[dict[str, Any]]:
        """This device's custom maintenance tasks, oldest first (copies). Never raises.

        Each is ``{"id", "name", "cycles", "days", "since", "since_cycle_count"}``:
        intervals of 0 are off; ``since`` / ``since_cycle_count`` are the date and
        odometer it counts from until it is first logged.
        """
        raw = self._data.get("maintenance_tasks")
        if not isinstance(raw, list):
            return []
        return [
            dict(t) for t in raw
            if isinstance(t, dict)
            and isinstance(t.get("id"), str)
            and t["id"].startswith(MAINTENANCE_CUSTOM_TASK_PREFIX)
        ]

    def _maintenance_name_taken(self, name: str, exclude_id: str | None = None) -> bool:
        folded = name.casefold()
        return any(
            str(t.get("name") or "").casefold() == folded
            for t in self.get_maintenance_tasks()
            if t.get("id") != exclude_id
        )

    async def async_add_maintenance_task(
        self, name: Any, cycles: Any = 0, days: Any = 0
    ) -> dict[str, Any]:
        """Create a custom maintenance task and persist it. Returns the record.

        Raises ``ValueError`` for an empty or duplicate name, an invalid interval,
        or when the per-device task limit is reached. It counts from now: a task
        just defined is not due until its interval has passed.
        """
        clean = clean_task_name(name)
        if not clean:
            raise ValueError("A task needs a name")
        cycles_i = coerce_interval(cycles, MAINTENANCE_INTERVAL_CYCLES_MAX)
        days_i = coerce_interval(days, MAINTENANCE_INTERVAL_DAYS_MAX)
        tasks = self._maintenance_task_list()
        if len(self.get_maintenance_tasks()) >= MAINTENANCE_CUSTOM_TASK_MAX:
            raise ValueError(
                f"Task limit reached ({MAINTENANCE_CUSTOM_TASK_MAX}); remove one first"
            )
        if self._maintenance_name_taken(clean):
            raise ValueError(f"A task named {clean!r} already exists")
        task: dict[str, Any] = {
            "id": f"{MAINTENANCE_CUSTOM_TASK_PREFIX}{uuid.uuid4().hex[:10]}",
            "name": clean,
            "cycles": cycles_i,
            "days": days_i,
            "since": dt_util.now().isoformat(),
            "since_cycle_count": self.get_lifetime_cycle_count(),
        }
        tasks.append(task)
        await self.async_save()
        return dict(task)

    async def async_update_maintenance_task(
        self,
        task_id: str,
        *,
        name: Any = None,
        cycles: Any = None,
        days: Any = None,
    ) -> dict[str, Any]:
        """Rename a custom task or change its intervals; persist. Returns the record.

        ``None`` leaves a field as it is. Raises ``ValueError`` for an unknown
        task, an empty or duplicate name or an invalid interval. A task switched
        back on after being off (both intervals 0) counts from now, so it does not
        reopen as due for the time it spent switched off. Log entries keep the name
        they were written with.
        """
        task = self._find_maintenance_task(task_id)
        if task is None:
            raise ValueError(f"Unknown maintenance task: {task_id!r}")
        updates: dict[str, Any] = {}
        if name is not None:
            clean = clean_task_name(name)
            if not clean:
                raise ValueError("A task needs a name")
            if self._maintenance_name_taken(clean, exclude_id=task_id):
                raise ValueError(f"A task named {clean!r} already exists")
            updates["name"] = clean
        if cycles is not None:
            updates["cycles"] = coerce_interval(cycles, MAINTENANCE_INTERVAL_CYCLES_MAX)
        if days is not None:
            updates["days"] = coerce_interval(days, MAINTENANCE_INTERVAL_DAYS_MAX)
        was_off = int(task.get("cycles") or 0) <= 0 and int(task.get("days") or 0) <= 0
        task.update(updates)
        now_on = int(task.get("cycles") or 0) > 0 or int(task.get("days") or 0) > 0
        if was_off and now_on:
            task["since"] = dt_util.now().isoformat()
            task["since_cycle_count"] = self.get_lifetime_cycle_count()
        await self.async_save()
        return dict(task)

    async def async_delete_maintenance_task(self, task_id: str) -> bool:
        """Remove a custom task; report whether one was removed.

        Its log entries stay (they carry the task's name), so the history of what
        was done is not lost with the reminder.
        """
        raw = self._data.get("maintenance_tasks")
        if not isinstance(raw, list):
            return False
        remaining = [t for t in raw if not (isinstance(t, dict) and t.get("id") == task_id)]
        if len(remaining) == len(raw):
            return False
        self._data["maintenance_tasks"] = remaining
        programs = self._data.get("maintenance_programs")
        if isinstance(programs, dict):
            programs.pop(task_id, None)
        await self.async_save()
        return True

    # ── Done by a program (#480) ─────────────────────────────────────────────

    def get_maintenance_programs(self) -> dict[str, list[str]]:
        """The programs whose finished cycle marks each task done (#480).

        ``{task_id: [profile names]}`` for built-in types and custom tasks alike,
        copies, empty lists left out. Only names that are still profiles: every
        removal path also drops its name (``_rename_maintenance_program``), this
        covers one that does not (a partial import). Never raises.
        """
        raw = self._data.get("maintenance_programs")
        if not isinstance(raw, dict):
            return {}
        profiles = self._data.get("profiles")
        if not isinstance(profiles, dict):
            profiles = {}
        out: dict[str, list[str]] = {}
        for task_id, names in raw.items():
            if isinstance(task_id, str) and isinstance(names, list):
                clean = [n for n in names if isinstance(n, str) and n in profiles]
                if clean:
                    out[task_id] = clean
        return out

    async def async_set_maintenance_programs(
        self, task_id: str, programs: Any
    ) -> list[str]:
        """Set the programs that mark ``task_id`` done when they finish (#480).

        Persists and returns the stored list (duplicates dropped, order kept); an
        empty list turns it off. Raises ``ValueError`` for an unknown task, a name
        that is not one of this device's programs, or too many programs.
        """
        if (
            task_id not in MAINTENANCE_EVENT_TYPES
            and self._find_maintenance_task(task_id) is None
        ):
            raise ValueError(f"Unknown maintenance task: {task_id!r}")
        if not isinstance(programs, (list, tuple)):
            raise ValueError("Programs must be a list of program names")
        profiles = self._data.get("profiles", {})
        names: list[str] = []
        for name in programs:
            if not isinstance(name, str) or name not in profiles:
                raise ValueError(f"Unknown program: {name!r}")
            if name not in names:
                names.append(name)
        if len(names) > MAINTENANCE_PROGRAMS_MAX:
            raise ValueError(f"At most {MAINTENANCE_PROGRAMS_MAX} programs per task")
        raw = self._data.get("maintenance_programs")
        if not isinstance(raw, dict):
            raw = {}
            self._data["maintenance_programs"] = raw
        if names:
            raw[task_id] = names
        else:
            raw.pop(task_id, None)
        await self.async_save()
        return list(names)

    def log_maintenance_done_by_program(self, cycle: dict[str, Any]) -> list[str]:
        """Log as done every task that lists this finished cycle's program (#480).

        The caller passes a persisted, finished, labelled cycle (a label is only
        written by a confident match or a hand-picked program). The entry is dated
        at the cycle's end and stamped with the odometer that already counts it,
        so the task restarts from zero; it names the program and the cycle, and a
        cycle never logs a task twice. In memory only: the cycle-end save persists
        it. Returns the task ids logged. Never raises.
        """
        try:
            program = cycle.get("profile_name")
            if not isinstance(program, str) or not program:
                return []
            cycle_id = cycle.get("id")
            when = cycle.get("end_time")
            parsed = _parse_maintenance_dt(when) if isinstance(when, str) else None
            if parsed is None:
                when = dt_util.now().isoformat()
                parsed = _parse_maintenance_dt(when)
            log = self._data.get("maintenance_log")
            if not isinstance(log, list):
                log = []
                self._data["maintenance_log"] = log
            done: list[str] = []
            for task_id, names in self.get_maintenance_programs().items():
                if program not in names:
                    continue
                custom = self._find_maintenance_task(task_id)
                if task_id not in MAINTENANCE_EVENT_TYPES and custom is None:
                    continue
                if cycle_id and any(
                    isinstance(e, dict)
                    and e.get("cycle_id") == cycle_id
                    and e.get("event_type") == task_id
                    for e in log
                ):
                    continue
                entry: dict[str, Any] = {
                    "id": uuid.uuid4().hex[:12],
                    "date": when,
                    "event_type": task_id,
                    "notes": "",
                    "cycle_count_at_log": self._odometer_at(parsed),
                    "program": program,
                    "cycle_id": cycle_id,
                }
                if custom is not None:
                    entry["task_name"] = str(custom.get("name") or "")
                log.append(entry)
                done.append(task_id)
            return done
        except Exception:  # noqa: BLE001
            self._logger.debug("Maintenance done-by-program failed", exc_info=True)
            return []

    def _rename_maintenance_program(self, old: str, new: str | None) -> None:
        """Follow a program rename (``new``) or deletion (None) in the lists (#480)."""
        raw = self._data.get("maintenance_programs")
        if not isinstance(raw, dict):
            return
        for task_id in list(raw):
            names = raw[task_id]
            if not isinstance(names, list) or old not in names:
                continue
            kept: list[str] = []
            for name in names:
                name = new if name == old else name
                if name and name not in kept:
                    kept.append(name)
            if kept:
                raw[task_id] = kept
            else:
                del raw[task_id]

    def has_recent_maintenance(
        self, event_type: str, days: int = MAINTENANCE_RECENT_SUPPRESS_DAYS
    ) -> bool:
        """True if a matching maintenance event was logged within ``days``. Never raises."""
        try:
            cutoff = dt_util.now() - timedelta(days=max(0, int(days)))
            for e in self._data.get("maintenance_log", []) or []:
                if not isinstance(e, dict) or e.get("event_type") != event_type:
                    continue
                dt = _parse_maintenance_dt(e.get("date"))
                if dt is not None and dt >= cutoff:
                    return True
            return False
        except Exception:  # noqa: BLE001
            return False

    def compute_profile_health(self) -> dict[str, dict[str, Any]]:
        """Compute per-profile health indicators from labeled cycle history.

        For each profile that has at least 3 labeled cycles, returns a dict with:
          ``cycle_count``      – number of labeled cycles used in the calculation
          ``confidence_mean``  – mean match_confidence across those cycles (0–1)
          ``duration_cv``      – coefficient of variation of cycle durations (lower = consistent)
          ``health_score``     – composite 0–1 health score (1 = healthy, 0 = needs attention)
          ``health_status``    – "healthy" / "fair" / "poor" / "unknown"
          ``shape_drift``      – True when the early/recent envelope correlation is below
                                 SHAPE_DRIFT_THRESHOLD (only present when >= SHAPE_DRIFT_MIN_CYCLES
                                 labeled cycles with power_data exist)
          ``shape_drift_correlation`` – Pearson r between early and recent average envelopes

        Profiles with fewer than 3 labeled cycles return ``health_status="unknown"``.
        Never raises — returns an empty dict on any error.
        """
        try:
            cycles = self.get_past_cycles()
            from collections import defaultdict  # pylint: disable=import-outside-toplevel
            by_profile: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for c in cycles:
                name = c.get("profile_name")
                if name:
                    by_profile[str(name)].append(c)

            result: dict[str, dict[str, Any]] = {}
            for name, pcy in by_profile.items():
                count = len(pcy)
                durations = [float(c["duration"]) for c in pcy if c.get("duration")]
                confidences = [
                    float(c["match_confidence"])
                    for c in pcy
                    if c.get("match_confidence") is not None  # keep genuine 0.0, drop only absent
                ]

                if count < 3 or not durations:
                    result[name] = {"cycle_count": count, "health_status": "unknown"}
                    continue

                dur_arr = np.asarray(durations, dtype=float)
                dur_mean = float(np.mean(dur_arr))
                dur_cv = float(np.std(dur_arr) / dur_mean) if dur_mean > 0 else 0.0

                conf_mean = float(np.mean(confidences)) if confidences else 0.5

                # consistency: 1 at CV=0, linearly decays to 0 at CV=0.5+
                consistency = max(0.0, 1.0 - dur_cv / 0.5)
                health_score = round(0.5 * consistency + 0.5 * conf_mean, 3)

                if health_score >= 0.65:
                    status = "healthy"
                elif health_score >= 0.40:
                    status = "fair"
                else:
                    status = "poor"

                # A5: Shape drift — compare early vs recent power curve envelopes.
                _sd: dict[str, Any] = {}
                _traced = [c for c in pcy if c.get("power_data")]
                if len(_traced) >= SHAPE_DRIFT_MIN_CYCLES:
                    _third = len(_traced) // 3
                    _early = _traced[:_third]
                    _recent = _traced[-_third:]
                    try:
                        from .signal_processing import resample_to_n as _resamp  # noqa: PLC0415

                        def _avg_env(cycles: list[dict[str, Any]]) -> "np.ndarray | None":
                            _traces = []
                            for _c in cycles:
                                _raw = decompress_power_data(_c)
                                if not _raw:
                                    continue
                                _pwr = [float(_p) for _, _p in _raw]
                                if len(_pwr) < 5:
                                    continue
                                _t = np.asarray(_resamp(_pwr, SHAPE_DRIFT_RESAMPLE_N), dtype=float)
                                _mx = _t.max()
                                if _mx > 0:
                                    _t = _t / _mx
                                _traces.append(_t)
                            if len(_traces) < 2:
                                return None
                            return np.mean(np.stack(_traces), axis=0)

                        _early_env = _avg_env(_early)
                        _rec_env = _avg_env(_recent)
                        if _early_env is not None and _rec_env is not None:
                            _corr = float(np.corrcoef(_early_env, _rec_env)[0, 1])
                            if not np.isfinite(_corr):
                                _corr = 1.0
                            _sd = {
                                "shape_drift": _corr < SHAPE_DRIFT_THRESHOLD,
                                "shape_drift_correlation": round(_corr, 3),
                            }
                    except Exception:  # noqa: BLE001
                        pass

                result[name] = {
                    "cycle_count": count,
                    "confidence_mean": round(conf_mean, 3),
                    "duration_cv": round(dur_cv, 3),
                    "health_score": health_score,
                    "health_status": status,
                    **_sd,   # merges shape_drift and shape_drift_correlation when available
                }
            return result
        except Exception:  # noqa: BLE001
            return {}

    # ------------------------------------------------------------------
    # Coverage gap detection (unmatched cycle clustering)
    # ------------------------------------------------------------------

    def suggest_coverage_gaps(
        self,
        recent_window: int = 30,
        min_unmatched: int = 3,
        min_unmatched_rate: float = 0.20,
        low_confidence_threshold: float = 0.40,
        duration_bucket_s: float = 900.0,
        *,
        cluster_mode: str = "relative",
        relative_tol: float = 0.25,
        shape_mode: str = "index",
        subset: bool = True,
        max_traces: int = 5,
        shape_threshold: float | None = None,
        max_unmatched_confidence: float | None = 0.7,
    ) -> dict[str, Any]:
        """Detect gaps in profile coverage from recent unlabelled cycles.

        Defaults measured with ``devtools/advisory_usefulness_eval.py`` (register
        item 436): 3 unmatched cycles (was 5), duration groups chained at 25%
        (fixed 15-min buckets split one programme's runs), the largest
        shape-similar subset (one odd cycle sank a whole bucket), and unmatched
        cycles that matched a known programme at >= 0.7 left out (they were
        refused for a small margin, not unknown). Held-out programmes caught:
        realistic 20% -> 55%, live 23% -> 39%; live precision 94% -> 82%.

        Looks at the ``recent_window`` most recent cycles.  When there are
        enough unmatched (no ``profile_name``) or low-confidence cycles,
        returns a record with:

          ``unmatched_count``       – number of cycles with no profile label
          ``low_confidence_count``  – number of labelled cycles below the confidence
                                      threshold (potential mis-matches)
          ``unmatched_rate``        – fraction of recent cycles that are unmatched
          ``suggest_create``        – True when unmatched_count >= min_unmatched
                                      AND unmatched_rate >= min_unmatched_rate
          ``duration_clusters``     – list of duration-cluster dicts for unmatched
                                      cycles: ``{"duration_bucket_min": int,
                                      "count": int, "avg_duration_s": float}``
                                      sorted descending by count. Only clusters
                                      with ≥ 2 members are returned.

        Returns an empty dict when there are fewer than ``min_unmatched``
        unmatched cycles or on any error (never raises).
        """
        try:
            cycles = self.get_past_cycles()
            recent = cycles[-recent_window:] if len(cycles) > recent_window else cycles
            if not recent:
                return {}

            unmatched: list[dict[str, Any]] = []
            low_conf: list[dict[str, Any]] = []
            for c in recent:
                name = c.get("profile_name")
                if not name:
                    unmatched.append(c)
                else:
                    conf = c.get("match_confidence")
                    if (
                        isinstance(conf, (int, float))
                        and not isinstance(conf, bool)
                        and conf < low_confidence_threshold
                    ):
                        low_conf.append(c)

            n_unmatched = len(unmatched)
            n_total = len(recent)
            rate = n_unmatched / n_total if n_total > 0 else 0.0

            if n_unmatched < min_unmatched:
                return {}

            # Cluster unmatched cycles by duration bucket (simple histogram)
            bucket_dur: dict[int, list[float]] = {}
            for c in unmatched:
                dur = c.get("duration")
                if isinstance(dur, (int, float)) and not isinstance(dur, bool) and dur > 0:
                    bucket = int(dur // duration_bucket_s)
                    bucket_dur.setdefault(bucket, []).append(float(dur))

            clusters = []
            for bucket, durs in sorted(bucket_dur.items(), key=lambda kv: -len(kv[1])):
                if len(durs) >= 2:
                    clusters.append({
                        "duration_bucket_min": int(bucket * duration_bucket_s / 60),
                        "count": len(durs),
                        "avg_duration_s": round(float(np.mean(durs)), 1),
                    })

            # A3: shape-similarity clustering within duration groups. The knobs
            # (cluster_mode / shape_mode / subset / max_traces) exist so
            # devtools/advisory_usefulness_eval.py can measure alternatives; the
            # defaults are the shipped behaviour.
            profile_suggestions = self._coverage_shape_clusters(
                unmatched, bucket_dur, duration_bucket_s,
                cluster_mode=cluster_mode, relative_tol=relative_tol,
                shape_mode=shape_mode, subset=subset, max_traces=max_traces,
                threshold=(CLUSTER_SHAPE_SIMILARITY_THRESHOLD if shape_threshold is None else shape_threshold),
                max_confidence=max_unmatched_confidence,
            )

            # Most-recent unmatched cycle id, so the setup advisor's phase-2
            # "unmatched" nudge can deep-link straight to it (open_cycle:<id>)
            # instead of always falling back to the whole unlabelled list.
            last_unmatched_cycle_id = None
            for c in reversed(unmatched):
                cid = c.get("id")
                if cid:
                    last_unmatched_cycle_id = cid
                    break

            return {
                "unmatched_count": n_unmatched,
                "low_confidence_count": len(low_conf),
                "unmatched_rate": round(rate, 3),
                "suggest_create": bool(n_unmatched >= min_unmatched and rate >= min_unmatched_rate),
                "duration_clusters": clusters,
                "profile_suggestions": profile_suggestions,   # NEW (A3)
                "last_unmatched_cycle_id": last_unmatched_cycle_id,
            }
        except Exception:  # noqa: BLE001
            return {}

    def _coverage_shape_clusters(
        self,
        unmatched: list[dict[str, Any]],
        bucket_dur: dict[int, list[float]],
        duration_bucket_s: float,
        *,
        cluster_mode: str,
        relative_tol: float,
        shape_mode: str,
        subset: bool,
        max_traces: int,
        threshold: float,
        max_confidence: float | None = None,
    ) -> list[dict[str, Any]]:
        """Shape-similar clusters of unmatched cycles for :meth:`suggest_coverage_gaps`.

        ``cluster_mode``: ``bucket`` groups by fixed ``duration_bucket_s`` buckets;
        ``relative`` chains cycles whose durations are within ``relative_tol`` of
        their neighbour (sorted), so one program's runs are not split at a bucket
        edge. ``shape_mode``: ``index`` (Pearson on index-resampled traces),
        ``time`` (Pearson on time-resampled traces) or ``dtw`` (the matcher's
        peak-normalised DTW similarity, as group cohesion uses). ``subset`` keeps
        the largest set of traces similar to a seed instead of requiring the whole
        group's average to clear ``threshold``. ``max_confidence`` leaves out an
        unmatched cycle whose stored ``match_confidence`` reached it: that cycle
        matched a known programme well and was only refused for a small margin, so
        it is not evidence of a programme the user has not created. Never raises."""
        from .signal_processing import resample_to_n  # noqa: PLC0415

        timed = [
            c for c in unmatched
            if c.get("power_data") and isinstance(c.get("duration"), (int, float))
            and not isinstance(c.get("duration"), bool) and float(c["duration"]) > 0
            and not (
                max_confidence is not None
                and isinstance(c.get("match_confidence"), (int, float))
                and not isinstance(c.get("match_confidence"), bool)
                and float(c["match_confidence"]) >= max_confidence
            )
        ]
        groups: list[list[dict[str, Any]]] = []
        if cluster_mode == "relative":
            ordered = sorted(timed, key=lambda c: float(c["duration"]))
            cur: list[dict[str, Any]] = []
            for c in ordered:
                if cur and float(c["duration"]) > float(cur[-1]["duration"]) * (1.0 + relative_tol):
                    groups.append(cur)
                    cur = []
                cur.append(c)
            if cur:
                groups.append(cur)
        else:
            for bucket, durs in sorted(bucket_dur.items(), key=lambda kv: -len(kv[1])):
                if len(durs) < 2:
                    continue
                groups.append([
                    c for c in timed if int(float(c["duration"]) // duration_bucket_s) == bucket
                ])
        groups = sorted((g for g in groups if len(g) >= 2), key=len, reverse=True)

        def _trace(c: dict[str, Any]) -> np.ndarray | None:
            raw = decompress_power_data(c)
            if not raw or len(raw) < 5:
                return None
            pw = np.asarray([float(p) for _, p in raw], dtype=float)
            if shape_mode == "time":
                ts = np.asarray([float(o) for o, _ in raw], dtype=float)
                if np.all(np.diff(ts) >= 0) and ts[-1] > ts[0]:
                    return np.interp(np.linspace(ts[0], ts[-1], CLUSTER_RESAMPLE_N), ts, pw)
            return np.asarray(resample_to_n(pw.tolist(), CLUSTER_RESAMPLE_N), dtype=float)

        def _sim(a: np.ndarray, b: np.ndarray) -> float:
            if shape_mode == "dtw":
                return float(self._shape_similarity(a, b))
            na, nb = a / (a.max() or 1.0), b / (b.max() or 1.0)
            r = float(np.corrcoef(na, nb)[0, 1])
            return r if np.isfinite(r) else float("nan")

        out: list[dict[str, Any]] = []
        for group in groups:
            try:
                traces: list[np.ndarray] = []
                ids: list[str] = []
                durs: list[float] = []
                for c in group[:max_traces]:
                    t = _trace(c)
                    if t is None:
                        continue
                    traces.append(t)
                    ids.append(str(c.get("id", "")))
                    durs.append(float(c["duration"]))
                if len(traces) < 2:
                    continue
                n = len(traces)
                sim = np.full((n, n), np.nan)
                for i in range(n):
                    for j in range(i + 1, n):
                        sim[i, j] = sim[j, i] = _sim(traces[i], traces[j])
                if subset:
                    # Seed = the trace most similar to the rest; keep everything
                    # that clears the threshold against it.
                    seed = int(np.nanargmax(np.nanmean(np.where(np.isnan(sim), -1.0, sim), axis=1)))
                    keep = [seed] + [j for j in range(n) if j != seed and sim[seed, j] >= threshold]
                    if len(keep) < 2:
                        continue
                    pair = [sim[i, j] for i in keep for j in keep if i < j and np.isfinite(sim[i, j])]
                else:
                    keep = list(range(n))
                    pair = [sim[i, j] for i in range(n) for j in range(i + 1, n) if np.isfinite(sim[i, j])]
                if not pair:
                    continue
                avg = float(np.mean(pair))
                if avg < threshold:
                    continue
                kd = [durs[i] for i in keep]
                avg_dur_s = float(np.mean(kd))
                out.append({
                    "suggested_name": f"~{int(avg_dur_s // 60)} min program",
                    "cycle_ids": [ids[i] for i in keep if ids[i]],
                    "avg_duration_s": round(avg_dur_s, 1),
                    "count": len(keep),
                    "similarity": round(avg, 3),
                })
            except Exception:  # noqa: BLE001
                continue
        return out

    # ------------------------------------------------------------------
    # Profile trend analysis (pure stats, appliance performance drift)
    # ------------------------------------------------------------------

    def compute_profile_trends(
        self,
        min_cycles: int = 12,
        recent_window: int = 8,
        slope_threshold_pct: float = 0.08,
    ) -> dict[str, dict[str, Any]]:
        """Detect per-profile duration / energy drift using ordinary least-squares.

        Uses all labeled cycles in chronological order.  For each profile with at
        least ``min_cycles`` labeled cycles:

        * Fits a linear trend (OLS via NumPy) to the most-recent N=``len(cycles)``
          values (not just the window — the window is used only for the *recent
          mean* display; the slope is computed on all data so short histories don't
          give noisy slopes).
        * Expresses the slope as percent-change-per-cycle relative to the mean,
          so the magnitude is comparable across low- and high-duration profiles.
        * Classifies as ``"up"`` / ``"down"`` / ``"stable"`` per metric when the
          normalized slope exceeds ``slope_threshold_pct`` (default 8%/cycle).

        Returns a dict mapping profile_name → trend record:
          ``duration_trend``            – "up" / "down" / "stable"
          ``duration_slope_pct``        – normalized slope (%/cycle)
          ``duration_recent_mean_s``    – mean duration of the last N cycles (s)
          ``energy_trend``              – "up" / "down" / "stable" (if available)
          ``energy_slope_pct``          – normalized slope (%/cycle)
          ``energy_recent_mean_wh``     – mean energy of the last N cycles (Wh)
          ``cycle_count``               – number of labeled cycles used
          ``recent_window``             – how many cycles the recent means cover

        Profiles with fewer than ``min_cycles`` labeled cycles are omitted.
        Never raises — returns ``{}`` on any error.
        """
        try:
            cycles = self.get_past_cycles()
            from collections import defaultdict  # pylint: disable=import-outside-toplevel
            by_profile: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for c in cycles:
                name = c.get("profile_name")
                if name:
                    by_profile[str(name)].append(c)

            result: dict[str, dict[str, Any]] = {}
            for name, pcy in by_profile.items():
                if len(pcy) < min_cycles:
                    continue
                # Preserve insertion order (chronological from get_past_cycles)
                durations = [float(c["duration"]) for c in pcy if c.get("duration")]
                energies = [float(c["energy_wh"]) for c in pcy if c.get("energy_wh")]

                if len(durations) < min_cycles:
                    continue

                def _slope_pct(values: list[float]) -> float:
                    """OLS slope as % of mean per cycle."""
                    arr = np.asarray(values, dtype=float)
                    n = len(arr)
                    x = np.arange(n, dtype=float)
                    x -= x.mean()
                    denom = float(np.dot(x, x))
                    if denom < 1e-9:
                        return 0.0
                    slope = float(np.dot(x, arr)) / denom
                    mean_val = float(np.mean(arr))
                    return (slope / mean_val) if abs(mean_val) > 1e-9 else 0.0

                def _classify(slope_pct: float) -> str:
                    if slope_pct > slope_threshold_pct:
                        return "up"
                    if slope_pct < -slope_threshold_pct:
                        return "down"
                    return "stable"

                dur_slope = _slope_pct(durations)
                dur_recent = float(np.mean(durations[-recent_window:]))

                rec: dict[str, Any] = {
                    "cycle_count": len(pcy),
                    "recent_window": min(recent_window, len(durations)),
                    "duration_trend": _classify(dur_slope),
                    "duration_slope_pct": round(dur_slope * 100, 2),
                    "duration_recent_mean_s": round(dur_recent, 1),
                }
                if len(energies) >= min_cycles:
                    en_slope = _slope_pct(energies)
                    en_recent = float(np.mean(energies[-recent_window:]))
                    rec["energy_trend"] = _classify(en_slope)
                    rec["energy_slope_pct"] = round(en_slope * 100, 2)
                    rec["energy_recent_mean_wh"] = round(en_recent, 1)
                result[name] = rec
            return result
        except Exception:  # noqa: BLE001
            return {}

    def unmatchable_profiles(self) -> dict[str, str]:
        """Profiles the matcher cannot even consider, mapped to the reason.

        ``_build_match_snapshots`` admits a profile to the candidate pool from one of
        two sources: its multi-cycle envelope, or a single sample cycle (its pinned
        ``sample_cycle_id``, else any labelled evidence cycle). A profile with neither
        is skipped with a ``debug`` log and nothing else - it can never win a match,
        and it cannot veto a shorter look-alike through a candidate-pool guard either,
        since those only inspect candidates that made it into the ranking. #400
        was reported against exactly that state: five wrong programs won in turn while
        the right one sat outside the contest, and the cycle was then cut at 0.98x the
        wrong program's length.

        This is a *sufficient* condition, deliberately weaker than the builder's own
        skip list: it reports a profile only when BOTH sources are unusable, so it
        never claims a profile is unmatchable when the builder would have admitted it.
        (What it does not predict is a resample failure on a cycle that does have data.)
        ``test_issue_400_label_provenance`` pins it against a real match so the two
        cannot drift apart.

        Reads the *evidence* view, so a profile whose only cycles the user excluded via
        the evidence-source setting is reported too - that is genuinely the state they
        have put it in. Never raises; returns ``{}`` on error.
        """
        try:
            profiles = self._data.get("profiles") or {}
            if not isinstance(profiles, dict) or not profiles:
                return {}

            # Same two lookups the snapshot builder precomputes, same selections.
            by_id: dict[str, CycleDict] = {}
            labeled_by_profile: dict[str, CycleDict] = {}
            for c in self.iter_evidence_cycles():
                cid = c.get("id")
                if cid is not None and cid not in by_id:
                    by_id[cid] = c
                pname = c.get("profile_name")
                if not pname or not c.get("power_data"):
                    continue
                # A Cancel is never the template, as the builder skips it (PR #558
                # review).
                if c.get("termination_reason") == TerminationReason.USER_CANCEL:
                    continue
                if (
                    pname not in labeled_by_profile
                    and c.get("status") in ("completed", "force_stopped")
                ):
                    labeled_by_profile[pname] = c

            envelopes = self._data.get("envelopes") or {}
            out: dict[str, str] = {}

            for name, profile in profiles.items():
                if not isinstance(profile, dict):
                    continue

                # Source 1: the envelope average curve (needs >= 2 cycles and a duration).
                env = envelopes.get(name) if isinstance(envelopes, dict) else None
                env_avg = env.get("avg") if isinstance(env, dict) else None
                env_usable = False
                if (
                    isinstance(env, dict)
                    and envelope_shape_count(env) >= 2
                    and isinstance(env_avg, list)
                    and len(env_avg) > 1
                    and isinstance(env_avg[0], (list, tuple))
                    and len(env_avg[0]) >= 2
                ):
                    try:
                        span = float(env_avg[-1][0]) - float(env_avg[0][0])
                    except (TypeError, ValueError, IndexError, OverflowError):
                        span = 0.0
                    env_usable = bool(
                        env.get("target_duration") or profile.get("avg_duration") or span
                    )

                # Source 2: a single sample cycle.
                sample_id = profile.get("sample_cycle_id")
                sample = by_id.get(sample_id) if sample_id else None
                if (
                    sample is None or not sample.get("power_data")
                    or sample.get("termination_reason") == TerminationReason.USER_CANCEL
                ):
                    sample = labeled_by_profile.get(name)
                sample_power_data = (sample or {}).get("power_data") or []
                sample_present = bool(sample is not None and sample_power_data)
                sample_usable = sample_present and bool(
                    profile.get("avg_duration")
                    or (sample or {}).get("duration")
                    # Third fallback in _build_match_snapshots: when both stored
                    # durations are falsy it derives one from the RESAMPLED
                    # segment's timestamp span, so a profile with neither can still
                    # be admitted. Deliberately not reproduced exactly - that needs
                    # _get_cached_sample_segment, whose longest-gap-free-run pick
                    # this method cannot afford on the event loop - so any sample
                    # with two readings counts as usable. That is the weaker
                    # direction this method documents: never claim a profile is
                    # unmatchable where the builder might admit it.
                    or len(sample_power_data) >= 2
                )

                if env_usable or sample_usable:
                    continue
                # "no usable duration" means evidence EXISTS and only the length is
                # missing, so the advisory can tell the user to set one. An envelope
                # curve alone does not qualify: below 2 cycles the builder never
                # admits it, so there is nothing to size a match against either way.
                env_has_evidence = (
                    isinstance(env, dict)
                    and envelope_shape_count(env) >= 2
                    and isinstance(env_avg, list)
                )
                out[name] = (
                    "no usable duration"
                    if (sample_present or env_has_evidence)
                    else "no evidence cycle with power data"
                )
            return out
        except Exception:  # noqa: BLE001
            return {}

    def compute_profile_advisories(
        self,
        health: dict[str, Any] | None = None,
        trends: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Actionable per-profile maintenance advisories from existing signals.

        Pure statistics (no ML): consolidates :meth:`compute_profile_health` and
        :meth:`compute_profile_trends` into a small ranked list of human-readable,
        actionable recommendations (e.g. "durations trending longer -> re-record").
        These surface as recommendations in the Profiles tab - never a
        notification. Each item is ``{profile, severity, code, message}``; severity
        is ``"warning"`` or ``"info"``. Returns ``[]`` on error (never raises).
        ``health``/``trends`` let a caller that already computed them skip the
        recomputation.
        """
        try:
            advisories: list[dict[str, Any]] = []
            health = (health if health is not None else self.compute_profile_health()) or {}
            trends = (trends if trends is not None else self.compute_profile_trends()) or {}

            # A program that cannot be matched at all comes first: no other advice about
            # it means anything, and until now this state was invisible (a debug log in
            # the snapshot builder). See :meth:`unmatchable_profiles`.
            unmatchable = self.unmatchable_profiles() or {}
            for name, reason in unmatchable.items():
                # Two reasons, two different things to do about it. Telling a user
                # whose profile HAS a cycle to go and record one sends them after a
                # problem they do not have.
                if reason == "no usable duration":
                    message = (
                        f"'{name}' can never match: its cycle has no usable duration. "
                        "Re-record this program or set its expected duration."
                    )
                    message_key = "msg.advisory_unmatchable_no_duration"
                else:
                    message = (
                        f"'{name}' can never match: no cycle with power data is "
                        "behind it. Label or record a cycle of this program to fix it."
                    )
                    message_key = "msg.advisory_unmatchable"
                advisories.append({
                    "profile": name, "severity": "warning", "code": "unmatchable",
                    "message": message,
                    "message_key": message_key,
                    "message_params": {"name": name},
                })

            # A labelled cycle whose own length falls outside the matcher's
            # duration gate against its own profile can NEVER match that profile
            # (Stage 1 rejects it before scoring). So it is not evidence of the
            # program it claims to be: it is a mislabelled cycle, a merged double
            # cycle, or a sign that one label covers two different programs. Worth
            # naming because it also drags `avg_duration`, and therefore the
            # displayed time remaining, for every future run.
            #
            # The criterion is the shipped gate rather than a chosen threshold,
            # which is what keeps it rare: measured over 420 cycles in 63 profiles
            # from the whole corpus it flags 5 cycles (1.2%) in 5 profiles (7.9%).
            for name, offenders in self._self_unmatchable_cycles().items():
                # `ratio` is stored as `round(dur / avg, 3)`, so it lands on
                # exactly 0.0 once `dur / avg < 0.0005` - reachable with a
                # hand-set or corrupt `target_duration` over ~33 h against the
                # 60 s floor `_self_unmatchable_cycles` applies. `math.log(0.0)`
                # then raises ValueError into `compute_profile_advisories`'s own
                # broad `except`, and the cost is wildly out of proportion to the
                # cause: the handler returns [], so ONE outlier cycle removes
                # every advisory for every profile - the `unmatchable` warnings
                # appended above this loop included. Clamped only in the sort key,
                # which just ranks "furthest from 1.0x"; the displayed ratio is
                # left as measured.
                worst = max(
                    offenders,
                    key=lambda o: abs(math.log(max(float(o["ratio"]), 1e-9))),
                )
                advisories.append({
                    "profile": name,
                    "severity": "warning",
                    "code": "duration_outlier",
                    "message": (
                        f"{len(offenders)} cycle(s) labelled ‘{name}’ are too far "
                        f"from its usual length to ever match (worst: "
                        # Two decimals, not one: the values that reach this
                        # advisory are by definition the ones far from 1.0, and
                        # `.1f` collapsed the informative end of that range - a
                        # cycle at 0.04x its profile rendered as "0.0x", which
                        # states the cycle had no length and reads like a bug.
                        # Real corpus cycles run as short as 0.148x (item 311).
                        f"{worst['ratio']:.2f}x). They are probably mislabelled or hold "
                        "two runs. Relabel or split them so they stop skewing its time "
                        "estimate."
                    ),
                    "message_key": "msg.advisory_duration_outlier",
                    "message_params": {
                        "name": name,
                        "n": len(offenders),
                        # Same format as the English fallback above, so a
                        # localized render and the fallback cannot disagree.
                        "ratio": f"{worst['ratio']:.2f}",
                    },
                    "cycle_ids": [o["id"] for o in offenders if o.get("id")],
                })

            for name, h in health.items():
                if h.get("health_status") == "poor":
                    advisories.append({
                        "profile": name, "severity": "warning", "code": "poor_health",
                        "message": (
                            f"'{name}' fits poorly: its recent cycles vary a lot or "
                            "match weakly. Review its cycles or re-record it to keep "
                            "matching and estimates accurate."
                        ),
                        # Localization: panel renders _t(message_key, message_params,
                        # message). The English `message` above is the fallback.
                        "message_key": "msg.advisory_poor_health",
                        "message_params": {"name": name},
                    })
                elif h.get("shape_drift"):
                    corr = h.get("shape_drift_correlation")
                    corr_str = f" (correlation {corr:.2f})" if corr is not None else ""
                    advisories.append({
                        "profile": name, "severity": "info", "code": "shape_drift",
                        "message": (
                            f"'{name}' has drifted from its original power "
                            f"shape{corr_str}, perhaps from limescale or wear. "
                            "Consider re-recording it with recent cycles."
                        ),
                        "message_key": (
                            "msg.advisory_shape_drift_corr"
                            if corr is not None
                            else "msg.advisory_shape_drift"
                        ),
                        "message_params": (
                            {"name": name, "corr": f"{corr:.2f}"}
                            if corr is not None
                            else {"name": name}
                        ),
                    })

            for name, t in trends.items():
                # Skip profiles already flagged poor to avoid double advice.
                if health.get(name, {}).get("health_status") == "poor":
                    continue
                if t.get("duration_trend") == "up":
                    # duration_slope_pct is already expressed as %/cycle by
                    # compute_profile_trends (dur_slope * 100); do NOT re-scale.
                    pct = abs(float(t.get("duration_slope_pct") or 0.0))
                    advisories.append({
                        "profile": name, "severity": "info", "code": "duration_trend_up",
                        "message": (
                            f"'{name}' cycles keep getting longer "
                            f"(about +{pct:.0f}% per cycle). If the appliance "
                            "changed, re-record or rebuild this profile."
                        ),
                        "message_key": "msg.advisory_duration_trend_up",
                        "message_params": {"name": name, "pct": f"{pct:.0f}"},
                    })
                elif t.get("energy_trend") == "up":
                    # energy_slope_pct is already %/cycle (en_slope * 100); no re-scale.
                    pct = abs(float(t.get("energy_slope_pct") or 0.0))
                    advisories.append({
                        "profile": name, "severity": "info", "code": "energy_trend_up",
                        "message": (
                            f"'{name}' uses more energy each cycle "
                            f"(about +{pct:.0f}% per cycle). Check the appliance "
                            "if that is unexpected."
                        ),
                        "message_key": "msg.advisory_energy_trend_up",
                        "message_params": {"name": name, "pct": f"{pct:.0f}"},
                    })

            # E1: suppress the "needs maintenance" nag (duration-trending-longer /
            # shape-drift/poor-fit) when the user recently logged a descale, filter
            # clean, or drum clean — any recent maintenance clears the reminder.
            try:
                # ``is True`` (not truthiness) so a mocked store whose method
                # returns a MagicMock does not accidentally suppress advisories.
                if any(
                    self.has_recent_maintenance(evt) is True
                    for evt in ("descale", "filter_clean", "drum_clean")
                ):
                    _nag_codes = {"duration_trend_up", "poor_health", "shape_drift"}
                    advisories = [a for a in advisories if a.get("code") not in _nag_codes]
            except Exception:  # noqa: BLE001
                pass

            order = {"warning": 0, "info": 1}
            advisories.sort(key=lambda a: order.get(a["severity"], 2))
            return advisories
        except Exception:  # noqa: BLE001
            return []

    def _get_shared_custom_phases(self) -> list[dict[str, Any]]:
        """Return mutable shared custom phase list with legacy flattening."""
        raw = self._data.setdefault("custom_phases", [])
        if isinstance(raw, list):
            return cast(list[dict[str, Any]], raw)

        # Legacy format: {device_type: [phase, ...]}. Flatten to shared list.
        flattened: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        if isinstance(raw, dict):
            raw_dict = cast(dict[str, Any], raw)
            for legacy_device_type, phase_list in raw_dict.items():
                if not isinstance(phase_list, list):
                    continue
                for item in cast(list[Any], phase_list):
                    if not isinstance(item, dict):
                        continue
                    item_dict = cast(dict[str, Any], item)
                    name = str(item_dict.get("name", "")).strip()
                    if not name:
                        continue
                    device_type = str(legacy_device_type or "").strip()
                    key = (name.casefold(), device_type.casefold())
                    if key in seen:
                        continue
                    seen.add(key)
                    flattened.append(
                        {
                            "name": name,
                            "description": str(item_dict.get("description", "")).strip(),
                            "device_type": device_type,
                            "created_at": item_dict.get("created_at") or dt_util.now().isoformat(),
                        }
                    )

        self._data["custom_phases"] = flattened
        return self._data["custom_phases"]

    async def async_repair_custom_phase_scope(self, device_type: str) -> int:
        """Re-scope custom phases stored under a device type this entry is not.

        Each entry owns its own store file, so every custom phase in it was
        created by (or imported into) this one device. A phase carrying some
        OTHER concrete device type is therefore unreachable: ``list_custom_phases``
        filters it out of every catalog this entry can ask for, so it renders
        nowhere and cannot be edited or deleted - yet ``async_create_custom_phase``
        still refuses the name as a duplicate (#450).

        An empty ``device_type`` means "applies to every device" and is left
        alone. A phase whose name the target catalog ALREADY has is left alone
        too: see the comment on ``taken`` below. Returns the number of phases
        re-scoped; idempotent, and saves only when something actually changed.
        """
        target = str(device_type or "").strip()
        if not target:
            return 0

        # Every name already reachable in the target catalog - built-ins plus the
        # customs this entry can see, i.e. exactly what `async_create_custom_phase`
        # refuses as a duplicate.
        taken = {
            str(p.get("name", "")).strip().casefold()
            for p in self.list_phase_catalog(target)
            if str(p.get("name", "")).strip()
        }

        repaired = 0
        for phase in self._get_shared_custom_phases():
            current = str(phase.get("device_type", "")).strip()
            if not current or current == target:
                continue
            name = str(phase.get("name", "")).strip().casefold()
            # Re-scoping a name the target already has would put TWO entries with
            # one name in the same catalog, and rename/delete propagate to profile
            # assignments BY NAME (`async_delete_custom_phase` filters on
            # `name.casefold()`), so a later edit of either would rewrite the
            # assignments belonging to both. Leave it unreachable instead:
            # invisible is recoverable, a phase deleted out from under the user's
            # profiles is not. Updated as we go, so two stale phases sharing a
            # name cannot collide with each other either.
            if name and name in taken:
                continue
            phase["device_type"] = target
            if name:
                taken.add(name)
            repaired += 1

        if repaired:
            await self.async_save()
        return repaired

    async def async_adopt_retired_builtin_phases(self, device_type: str) -> int:
        """Keep the removed device types' built-in phases a profile still uses (0.5.9).

        Profiles assign phases by name, and the Air Fryer / Bread Maker built-ins
        went with their device types, so a migrated entry's "Kneading" range named
        a phase no catalog lists: the panel's phase editor showed it blank, and a
        save there dropped it. Each such name becomes a custom phase of this
        entry's device type, with the built-in's id and English description. A
        name the catalog already has is left to it. Idempotent; saves only on a
        change. Returns the number of phases created.
        """
        target = str(device_type or "").strip()
        in_use: set[str] = set()
        for profile in self.get_profiles().values():
            for assigned in profile.get("phases") or []:
                if isinstance(assigned, dict):
                    name = str(assigned.get("name", "")).strip()
                    if name:
                        in_use.add(name.casefold())
        if not in_use:
            return 0
        catalog = {
            str(p.get("name", "")).strip().casefold()
            for p in self.list_phase_catalog(target)
        }
        missing = in_use - catalog
        if not missing:
            return 0
        # "Keep Warm" was a built-in of both types: take the description of the
        # type whose phases this entry uses most.
        ranked = sorted(
            RETIRED_BUILTIN_PHASES.items(),
            key=lambda kv: -sum(1 for name, _ in kv[1] if name.casefold() in in_use),
        )
        phases = self._get_shared_custom_phases()
        taken_ids = {str(p.get("id", "")) for p in phases}
        adopted = 0
        for old_type, builtins in ranked:
            for name, description in builtins:
                if name.casefold() not in missing:
                    continue
                missing.discard(name.casefold())
                phase_id = _builtin_phase_id(old_type, name)
                if phase_id in taken_ids:
                    phase_id = str(uuid.uuid4())
                taken_ids.add(phase_id)
                phases.append(
                    {
                        "id": phase_id,
                        "name": name,
                        "description": description,
                        "device_type": target,
                        "created_at": dt_util.now().isoformat(),
                    }
                )
                adopted += 1
        if adopted:
            await self.async_save()
        return adopted

    def list_custom_phases(self, device_type: str) -> list[dict[str, Any]]:
        """Return shared custom phases relevant to the requested device type."""

        def applies_to_device(item_device_type: str, target_device_type: str) -> bool:
            if not item_device_type:
                return True
            return item_device_type == target_device_type

        target = str(device_type or "").strip()
        phases = self._get_shared_custom_phases()
        return [
            {
                "id": str(p.get("id", "")),
                "name": str(p.get("name", "")).strip(),
                "description": str(p.get("description", "")).strip(),
                "device_type": str(p.get("device_type", "")).strip(),
                "is_default": False,
            }
            for p in phases
            if p.get("name")
            and applies_to_device(str(p.get("device_type", "")).strip(), target)
        ]

    def list_phase_catalog(self, device_type: str) -> list[dict[str, Any]]:
        """Return merged shared default + custom phase catalog."""
        return merge_phase_catalog(device_type, self.list_custom_phases(device_type))

    async def async_create_custom_phase(
        self,
        device_type: str,
        phase_name: str,
        description: str = "",
    ) -> None:
        """Create a custom phase in the shared catalog."""
        target_device_type = str(device_type or "").strip()
        name = normalize_phase_name(phase_name)
        desc = str(description or "").strip()
        catalog = self.list_phase_catalog(target_device_type)
        if any(str(p.get("name", "")).casefold() == name.casefold() for p in catalog):
            raise ValueError("duplicate_phase")

        self._get_shared_custom_phases().append(
            {
                "id": str(uuid.uuid4()),
                "name": name,
                "description": desc,
                "device_type": target_device_type,
                "created_at": dt_util.now().isoformat(),
            }
        )
        await self.async_save()

    async def async_update_custom_phase(
        self,
        phase_id: str,
        new_name: str,
        description: str = "",
    ) -> None:
        """Update a phase by id, propagating rename to profile assignments.

        If phase_id matches a built-in, a custom override is created using the
        built-in's id so the merge can replace it in-place.
        """
        target_name = normalize_phase_name(new_name)
        desc = str(description or "").strip()
        phases = self._get_shared_custom_phases()

        # Look for an existing custom entry with this id.
        found: dict[str, Any] | None = next(
            (p for p in phases if str(p.get("id", "")) == phase_id), None
        )
        creating_new = found is None

        if creating_new:
            builtin = get_builtin_phase_by_id(phase_id)
            if builtin is None:
                raise ValueError("phase_not_found")
            candidate: dict[str, Any] = {
                "id": phase_id,
                "name": str(builtin.get("name", "")),
                "description": "",
                "device_type": str(builtin.get("device_type", "")),
                "created_at": dt_util.now().isoformat(),
            }
        else:
            candidate = found  # type: ignore[assignment]

        old_name = str(candidate.get("name", ""))
        target_device_type = str(candidate.get("device_type", "")).strip()

        # Duplicate-name check before any mutation.
        for p in self.list_phase_catalog(target_device_type):
            pname = str(p.get("name", ""))
            if pname.casefold() == target_name.casefold() and pname.casefold() != old_name.casefold():
                raise ValueError("duplicate_phase")

        if creating_new:
            phases.append(candidate)
            found = candidate

        found["name"] = target_name  # type: ignore[index]
        found["description"] = desc  # type: ignore[index]

        # Propagate rename to profile assignments.
        for profile in self.get_profiles().values():
            profile_device_type = str(profile.get("device_type", "")).strip()
            if target_device_type and profile_device_type != target_device_type:
                continue
            phases_assigned = profile.get("phases", [])
            if not isinstance(phases_assigned, list):
                continue
            for assigned in cast(list[dict[str, Any]], phases_assigned):
                if str(assigned.get("name", "")).casefold() == old_name.casefold():
                    assigned["name"] = target_name

        await self.async_save()

    async def async_delete_custom_phase(self, phase_id: str) -> int:
        """Delete a custom phase by id and remove matching profile assignments.

        Returns number of removed assignments.
        Raises ValueError('phase_not_found') if no custom phase has this id, which
        includes an unedited built-in.

        An edited built-in is stored as an override under the built-in's id (see
        async_update_custom_phase) and listed as editable, so the panel offers
        Delete on it. Deleting it used to raise 'cannot_delete_builtin' every time;
        it now drops the override, which restores the built-in, and points the
        profiles' ranges back at the built-in name instead of removing them.
        """
        phases = self._get_shared_custom_phases()
        found = next((p for p in phases if str(p.get("id", "")) == phase_id), None)
        if found is None:
            raise ValueError("phase_not_found")

        phase_name = str(found.get("name", ""))
        phase_scope = str(found.get("device_type", "")).strip()
        self._data["custom_phases"] = [p for p in phases if str(p.get("id", "")) != phase_id]

        builtin = get_builtin_phase_by_id(phase_id)
        if builtin is not None:
            builtin_name = str(builtin.get("name", ""))
            for profile in self.get_profiles().values():
                profile_device_type = str(profile.get("device_type", "")).strip()
                if phase_scope and profile_device_type != phase_scope:
                    continue
                assigned = profile.get("phases", [])
                if not isinstance(assigned, list):
                    continue
                for p in cast(list[dict[str, Any]], assigned):
                    if str(p.get("name", "")).casefold() == phase_name.casefold():
                        p["name"] = builtin_name
            await self.async_save()
            return 0

        removed_assignments = 0
        for profile in self.get_profiles().values():
            profile_device_type = str(profile.get("device_type", "")).strip()
            if phase_scope and profile_device_type != phase_scope:
                continue
            assigned = profile.get("phases", [])
            if not isinstance(assigned, list):
                continue
            assigned_list = cast(list[dict[str, Any]], assigned)
            before = len(assigned_list)
            profile["phases"] = [
                p for p in assigned_list
                if str(p.get("name", "")).casefold() != phase_name.casefold()
            ]
            removed_assignments += before - len(profile["phases"])

        await self.async_save()
        return removed_assignments

    def get_profile_phase_ranges(self, profile_name: str) -> list[dict[str, Any]]:
        """Return assigned phase ranges for a profile."""
        profiles = self._data.get("profiles", {})
        if not isinstance(profiles, dict):
            return []
        profile_raw = cast(dict[str, Any], profiles).get(profile_name)
        profile = cast(dict[str, Any], profile_raw) if isinstance(profile_raw, dict) else None
        if not isinstance(profile, dict):
            return []
        phases = profile.get("phases", [])
        if not isinstance(phases, list):
            return []
        phases_list = cast(list[dict[str, Any]], phases)
        cleaned: list[dict[str, Any]] = []
        for phase in phases_list:
            try:
                start = float(phase.get("start", 0.0))
                end = float(phase.get("end", 0.0))
            except (TypeError, ValueError, OverflowError):
                continue
            if end <= start:
                continue
            cleaned.append(
                {
                    "name": str(phase.get("name", "")).strip(),
                    "start": start,
                    "end": end,
                    "description": str(phase.get("description", "")).strip(),
                }
            )
        return sorted(cleaned, key=lambda x: (x["start"], x["end"], x["name"]))

    def get_profile_phase_ranges_for_device(
        self, profile_name: str, device_type: str
    ) -> list[dict[str, Any]]:
        """Return assigned ranges enriched with catalog descriptions."""
        ranges = self.get_profile_phase_ranges(profile_name)
        catalog = self.list_phase_catalog(device_type)
        desc_map = {
            str(p.get("name", "")).casefold(): str(p.get("description", "")).strip()
            for p in catalog
        }
        enriched: list[dict[str, Any]] = []
        for row in ranges:
            name = str(row.get("name", "")).strip()
            enriched.append(
                {
                    "name": name,
                    "start": float(row.get("start", 0.0)),
                    "end": float(row.get("end", 0.0)),
                    "description": desc_map.get(name.casefold(), ""),
                }
            )
        return enriched

    async def async_set_profile_phase_ranges(
        self, profile_name: str, ranges: list[dict[str, Any]]
    ) -> None:
        """Replace assigned phase ranges for a profile."""
        profile = self._data.get("profiles", {}).get(profile_name)
        if not isinstance(profile, dict):
            raise ValueError("profile_not_found")

        normalized: list[dict[str, Any]] = []
        for item in ranges:
            name = normalize_phase_name(str(item.get("name", "")))
            try:
                start = float(item.get("start", 0.0))
                end = float(item.get("end", 0.0))
            except (TypeError, ValueError, OverflowError) as e:
                raise ValueError("invalid_phase_range") from e
            if end <= start:
                raise ValueError("invalid_phase_range")
            normalized.append({"name": name, "start": start, "end": end})

        normalized.sort(key=lambda x: (x["start"], x["end"]))
        prev_end = None
        for row in normalized:
            if prev_end is not None and row["start"] < prev_end:
                raise ValueError("overlapping_phase_ranges")
            prev_end = row["end"]

        profile["phases"] = normalized
        await self.async_save()

    def get_duration_ratio_limits(self) -> tuple[float, float]:
        """Return (min_duration_ratio, max_duration_ratio) used for duration matching."""
        return (float(self._min_duration_ratio), float(self._max_duration_ratio))

    def match_settings(self) -> tuple[Any, ...]:
        """The entry settings ``async_match_profile`` scores with: the Stage-1
        ratios, the DTW band, the Stage-4 energy mode, the device type (members,
        the live rhythm term) and the evidence sources (the templates). For
        comparison only: a caller holding a ranking across an options reload can
        tell it was scored under other settings (the #530 check, PR #529 review).
        Never raises."""
        try:
            return (
                self.get_duration_ratio_limits(),
                float(self.dtw_bandwidth),
                self.energy_mode,
                self.device_type,
                tuple(self.evidence_sources),
            )
        except Exception:  # pylint: disable=broad-exception-caught
            return ()

    def set_duration_ratio_limits(self, *, min_ratio: float, max_ratio: float) -> None:
        """Update duration ratio bounds used for duration matching."""
        try:
            low, high = float(min_ratio), float(max_ratio)
        except (TypeError, ValueError, OverflowError):
            return
        self._set_match_setting("_min_duration_ratio", low)
        self._set_match_setting("_max_duration_ratio", high)

    def _migrate_phase_ids(self) -> bool:
        """Assign ids to any custom phase missing one. Returns True if anything changed."""
        phases = self._data.get("custom_phases", [])
        if not isinstance(phases, list):
            return False
        changed = False
        for phase in cast(list[dict[str, Any]], phases):
            if phase.get("id"):
                continue
            dt = str(phase.get("device_type", "")).strip()
            name = str(phase.get("name", "")).strip()
            matched_id: str | None = None
            for bdt, bphases in DEFAULT_PHASES_BY_DEVICE.items():
                if dt and bdt != dt:
                    continue
                for bp in bphases:
                    if str(bp.get("name", "")).strip().casefold() == name.casefold():
                        matched_id = _builtin_phase_id(bdt, str(bp.get("name", "")))
                        break
                if matched_id:
                    break
            phase["id"] = matched_id if matched_id else str(uuid.uuid4())
            changed = True
        return changed

    async def async_load(self) -> None:
        """Load data from storage with migration."""
        # WashDataStore handles migration internally via _async_migrate_func
        data = await self._store.async_load()
        if data:
            self._data = data
        await self._async_load_active()
        # The odometer can only be behind, never ahead, of the stored history (#414).
        self._heal_lifetime_cycle_count()
        self._seed_lifetime_cost()
        self._seed_lifetime_water()
        # Ensure legacy custom phase formats are normalized in-memory.
        self._get_shared_custom_phases()
        # Assign ids to any custom phase missing one.
        if self._migrate_phase_ids():
            await self.async_save()
        # Repair cycles whose power_data was corrupted by the double-subtract bug.
        if self.repair_corrupted_power_data():
            await self.async_save()
            await self.async_rebuild_all_envelopes()
            await self.async_save()
        # Prune pending feedback whose cycle no longer exists, so the device's
        # "needs review" count can't disagree with the Cycles review filter.
        if self.prune_orphaned_feedback():
            await self.async_save()

    # _migrate_v1_to_v2 and _decompress_power_from_raw removed; logic moved to WashDataStore

    async def async_repair_profile_samples(self) -> dict[str, int]:
        """Repair profile sample references after retention or migrations.

        Ensures each profile's sample_cycle_id points to an existing cycle that still
        has full-resolution power_data. If it does not, the profile is re-pointed at the
        newest cycle **already labelled to it** - real, imported or backfilled, so an
        import-only profile is repaired from its own cycles rather than left broken.

        What this deliberately does NOT do (#400 follow-up): adopt an *unlabelled*
        cycle. It used to hand each sampleless profile the newest unlabelled cycle -
        any cycle, no similarity check - as its template, its avg_duration and its
        label. Since this runs on every setup, a program left without evidence (its
        cycles deleted, unlabelled via the Cleanup tab, or excluded by the evidence-
        source setting) silently adopted an unrelated wash at the next restart, and then
        matched and mis-estimated against it. A profile with no cycles of its own is a
        legitimate pending state (``cleanup_orphaned_profiles`` keeps it on purpose);
        it is reported by :meth:`unmatchable_profiles` instead of being papered over.

        A sample that is **another programme's run** (or an unlabelled one) is broken
        too, and repaired the same way: re-pointed at the profile's own newest cycle,
        or cleared when it has none. A relabel used to leave the profile it moved off
        pointing at the moved cycle, so that profile kept competing in the matcher with
        another programme's trace as its template (tron4r's "Oberhemden 30°", whose
        only "sample" was a "Pflegeleicht 40°" run, beat the right programme on
        "Pflegeleicht 30°" cycles). Every relabel path now heals the pointer
        (:meth:`heal_profile_sample`); this pass fixes stores written before that.
        Clearing keeps the profile (pending state, as above) - it is never deleted
        here. State-based and idempotent, so it needs no storage-version marker.

        Returns stats dict (``profiles_repaired`` includes ``foreign_samples``, the
        count of such cross-programme pointers re-pointed or cleared).
        ``cycles_labeled_as_sample`` is retained for diagnostics continuity and is
        now always 0.
        """
        stats = {
            "profiles_checked": 0,
            "profiles_repaired": 0,
            "foreign_samples": 0,
            "cycles_labeled_as_sample": 0,
        }

        profiles: dict[str, dict[str, Any]] = self._data.get("profiles", {}) or {}
        cycles: list[dict[str, Any]] = self._data.get("past_cycles", []) or []
        if not profiles:
            return stats

        # Sample validity must recognise imported and backfilled cycles: an import-only
        # profile legitimately points its sample at one of those. Without this, such a
        # sample looks "missing" and the repair below would steal an unrelated unlabeled
        # real cycle into the imported profile.
        by_id: dict[str, dict[str, Any]] = {
            c["id"]: c for c in self.iter_stored_cycles() if c.get("id")
        }

        # The "no evidence at all" bail-out is taken on every stored list, not on
        # past_cycles. A device whose history is entirely imported or backfilled has an
        # empty past_cycles, so guarding on that list returned before the loop and left
        # exactly the import-only profile this method exists to repair broken.
        if not by_id:
            return stats

        for profile_name, profile in profiles.items():
            stats["profiles_checked"] += 1
            sample_id = profile.get("sample_cycle_id")
            sample = by_id.get(sample_id) if sample_id else None
            # A stored cycle that is not labelled to this profile is not its sample.
            foreign = sample is not None and sample.get("profile_name") != profile_name

            # Sample is valid only if it is one of this profile's own cycles and still
            # has power_data.
            if sample and sample.get("power_data") and not foreign:
                continue

            # Newest cycle already labelled to this profile that still has power_data.
            # Real cycles first (they are this appliance's own evidence); an imported or
            # backfilled cycle is a valid template too, and for an import-only profile
            # it is the ONLY one - searching past_cycles alone left such a profile
            # unrepairable, which is what made the unlabelled-steal look necessary.
            chosen = _newest_cycle([
                c
                for c in cycles
                if c.get("profile_name") == profile_name and c.get("power_data")
            ]) or _newest_cycle([
                c
                for c in self.iter_stored_cycles()
                if c.get("profile_name") == profile_name and c.get("power_data")
            ])

            if not chosen:
                # No evidence of its own: leave the profile alone (pending state) so it
                # cannot adopt an unrelated cycle's shape and duration - and drop a
                # pointer at another programme's run for the same reason.
                if foreign:
                    profile["sample_cycle_id"] = None
                    stats["foreign_samples"] += 1
                    stats["profiles_repaired"] += 1
                    self._logger.info(
                        "Cleared profile '%s' sample: cycle %s is labelled %r",
                        profile_name, sample_id, sample.get("profile_name"),
                    )
                continue

            profile["sample_cycle_id"] = chosen.get("id")
            if chosen.get("duration"):
                profile["avg_duration"] = chosen["duration"]
                profile["duration_from_run"] = True
            if foreign:
                stats["foreign_samples"] += 1

            stats["profiles_repaired"] += 1
            try:
                await self.async_rebuild_envelope(profile_name)
            except Exception:  # pylint: disable=broad-exception-caught
                # The repair stands; the envelope stays as it was until the next
                # rebuild, which is worth knowing when matching looks off (#511).
                self._logger.warning(
                    "Envelope rebuild after repairing profile '%s' failed",
                    profile_name, exc_info=True,
                )

        return stats

    async def async_save(self, *, required: bool = False) -> None:
        """Save data to storage.

        Inside a cycle-end burst (:meth:`coalesce_saves`) the write is debounced
        instead: HA's Store rewrites the whole file on every save (MBs on a real
        store), and one cycle end used to write it six times (register item 456).

        Once the entry has unloaded (:meth:`async_retire`) the write is skipped.
        ``required`` (an import, an undo: the caller reports it done) raises
        :class:`StoreRetiredError` instead, debounced or not; background work
        stays silent (PR #529 review).
        """
        if required and self.retired:
            raise StoreRetiredError
        if time.monotonic() < getattr(self, "_coalesce_until", 0.0):
            self.schedule_save()
            return
        self._delayed_save_pending = False
        try:
            await self._store.async_save(self._data)
        except asyncio.CancelledError:
            # An unload cancelled it, maybe while another write held the file: the
            # retirement flush writes it before the replacement loads (PR #558 review).
            self._delayed_save_pending = True
            raise

    def schedule_save(self) -> None:
        """Write the store with a debounced save: after a short delay, by HA's final
        write at shutdown, and by :meth:`async_flush_saves` and retirement until
        then. Also what keeps a change whose own save failed from being lost to a
        reload (PR #558 review)."""
        self._delayed_save_pending = True
        self._store.async_delay_save(self._data_for_delayed_write, _BURST_SAVE_DELAY_S)

    def _data_for_delayed_write(self) -> JSONDict:
        """What a debounced write serialises: the store as it is when it fires."""
        self._delayed_save_pending = False
        return self._data

    def coalesce_saves(self, window_s: float = _BURST_SAVE_WINDOW_S) -> None:
        """Debounce every save of the next ``window_s`` seconds into one write.

        Opened by the cycle end. The work that follows it - the post-cycle artifact
        refresh, the learning pass's feedback request and the suggestion passes it
        spawns as executor jobs - each used to write the whole store on its own.
        What must be durable at once is written by :meth:`async_flush_saves`; a
        debounced write that has not fired yet is flushed by HA's final write on
        shutdown and by the manager on unload.
        """
        self._coalesce_until = time.monotonic() + max(0.0, float(window_s))

    async def async_flush_saves(self) -> None:
        """Write now if a debounced save is pending (no-op otherwise)."""
        if getattr(self, "_delayed_save_pending", False):
            self._delayed_save_pending = False
            await self._store.async_save(self._data)

    @property
    def retired(self) -> bool:
        """Whether its entry has unloaded (:meth:`async_retire`): no write lands.
        Only a real ``True`` counts (a test's stand-in store answers anything)."""
        return (
            getattr(self, "_retired", False) is True
            or getattr(getattr(self, "_store", None), "retired", False) is True
        )

    async def async_retire(self) -> None:
        """Write a pending debounced save, then never write this store again.

        Called once its entry has unloaded. Work the unload does not cancel (a
        manual analysis the WS handler awaits) could otherwise save this store
        after the replacement loaded the same file and overwrite newer data (PR
        #529 review). Every write, either file, is then skipped.
        """
        try:
            await self.async_flush_saves()
        finally:
            self._retired = True
            self._store.retired = True

    async def _async_load_active(self) -> None:
        """Load the active-cycle file; adopt a snapshot the main store still holds.

        One-way migration from the pre-0.5.8 layout, where the snapshot lived in
        the main store: it is moved here and dropped from there, so a restart in
        the middle of a cycle upgraded across this change still restores it.
        """
        try:
            active = await self._active_store.async_load()
        except Exception as err:  # noqa: BLE001 - a lost snapshot only loses a restore
            self._logger.warning("Could not read the active-cycle snapshot: %s", err)
            active = None
        self._active_data = dict(active) if isinstance(active, dict) else {}
        self._clean_state_on_disk = self._active_data.get(CLEAN_STATE_KEY)
        legacy = self._data.pop("active_cycle", None)
        legacy_saved = self._data.pop("last_active_save", None)
        if not self._active_data.get("active_cycle") and isinstance(legacy, dict):
            self._active_data.update(
                {"active_cycle": legacy, "last_active_save": legacy_saved}
            )
            await self._async_write_active()

    async def _async_write_active(self) -> None:
        if getattr(self, "_retired", False):
            self._logger.debug("Active-cycle write from an unloaded entry's store skipped")
            return
        data = dict(self._active_data)
        try:
            await self._active_store.async_save(data)
        except Exception as err:  # noqa: BLE001 - never break the cycle for a snapshot
            self._logger.warning("Could not write the active-cycle snapshot: %s", err)
            return
        self._clean_state_on_disk = data.get(CLEAN_STATE_KEY)

    async def async_save_active_cycle(self, detector_snapshot: JSONDict) -> None:
        """Save the active cycle state to its own file (throttled by Manager)."""
        self._active_data = {
            **self._clean_state_entry(),
            "active_cycle": detector_snapshot,
            "last_active_save": dt_util.now().isoformat(),
        }
        await self._async_write_active()

    def _clean_state_entry(self) -> JSONDict:
        """The Clean record as an ``_active_data`` fragment, so a snapshot write or
        clear keeps it (#500)."""
        record = self._active_data.get(CLEAN_STATE_KEY)
        return {CLEAN_STATE_KEY: record} if isinstance(record, dict) else {}

    def get_clean_state(self) -> JSONDict | None:
        """The persisted Clean overlay (#500): finished, load still inside."""
        raw = self._active_data.get(CLEAN_STATE_KEY)
        return cast(JSONDict, raw) if isinstance(raw, dict) else None

    async def async_save_clean_state(self, record: JSONDict | None) -> None:
        """Persist (or with None, drop) the Clean overlay (#500).

        Lives in the small active-cycle file, not the main store: it changes at
        every cycle end and reminder, and the main store is megabytes. Writes only
        when the file holds something else, so the manager can call it on every
        change and at unload/stop. Never raises.
        """
        if isinstance(record, dict):
            self._active_data[CLEAN_STATE_KEY] = record
        else:
            record = None
            self._active_data.pop(CLEAN_STATE_KEY, None)
        if self._clean_state_on_disk is not _MISSING and self._clean_state_on_disk == record:
            return
        await self._async_write_active()

    def get_active_cycle(self) -> JSONDict | None:
        """Get the saved active cycle."""
        raw = self._active_data.get("active_cycle")
        if isinstance(raw, dict):
            return cast(JSONDict, raw)
        return None

    def get_last_active_save(self) -> datetime | None:
        """Return the last time the active cycle snapshot was persisted."""
        raw = self._active_data.get("last_active_save")
        if not isinstance(raw, str) or not raw:
            return None
        try:
            return dt_util.parse_datetime(raw)
        except ValueError:
            return None

    async def async_keep_failed_restore(self, record: JSONDict) -> None:
        """Keep the last active-cycle snapshot that failed to restore.

        One per device, overwritten by the next failure, so the diagnostics download
        can show what broke instead of the cycle vanishing without a trace. Never
        raises: losing this record must not stop setup.
        """
        try:
            await self._failed_restore_store.async_save(record)
        except Exception as err:  # noqa: BLE001
            self._logger.warning("Could not keep the failed snapshot: %s", err)

    async def async_get_failed_restore(self) -> JSONDict | None:
        """The last snapshot that failed to restore, or None. Never raises."""
        try:
            raw = await self._failed_restore_store.async_load()
        except Exception:  # noqa: BLE001
            return None
        return cast(JSONDict, raw) if isinstance(raw, dict) else None

    async def async_clear_active_cycle(self) -> None:
        """Clear the active cycle snapshot from storage (the Clean record stays)."""
        if any(k != CLEAN_STATE_KEY for k in self._active_data):
            self._active_data = self._clean_state_entry()
            await self._async_write_active()

    async def async_add_cycle(self, cycle_data: CycleDict) -> set[str]:
        """Add a completed cycle to history asynchronously.

        Returns the profiles retention changed, which the caller rebuilds. Since
        0.5.8 retention keeps every cycle and trace (register item 463), so this is
        empty. (The sync ``add_cycle`` wrapper, which scheduled retention as an
        untracked task, had no caller left and is gone.)
        """
        self._add_cycle_data(cycle_data)
        return await self.async_enforce_retention()

    def _add_cycle_data(
        self,
        cycle_data: CycleDict,
        target: list[CycleDict] | None = None,
        *,
        id_pool: set[Any] | None = None,
    ) -> None:
        """Internal logic to add cycle data to storage.

        ``target`` defaults to ``past_cycles``; ``add_reference_cycle`` passes the
        separate ``reference_cycles`` list so imported cycles never enter usage stats.

        ``id_pool`` lets a bulk caller (e.g. selective import) hand in a reusable set of
        already-assigned ids so the SHA-id uniqueness check stays O(1) amortized instead
        of rebuilding the id set from the growing destination list on every call (which is
        O(N^2) over a large import and would block the event loop). When supplied it is
        mutated in place with the newly-minted id.
        """
        dest = self._data["past_cycles"] if target is None else target
        # Generate SHA256 ID — dedup suffix avoids collisions when two cycles share
        # an identical raw start_time + duration (e.g. bulk reference-cycle imports).
        existing_ids = id_pool if id_pool is not None else {c.get("id") for c in dest if isinstance(c, dict)}
        unique_str = f"{cycle_data['start_time']}_{cycle_data['duration']}"
        candidate = hashlib.sha256(unique_str.encode()).hexdigest()[:12]
        suffix = 0
        while candidate in existing_ids:
            suffix += 1
            candidate = hashlib.sha256(f"{unique_str}_{suffix}".encode()).hexdigest()[:12]
        cycle_data["id"] = candidate
        if id_pool is not None:
            id_pool.add(candidate)

        # Preserve profile_name if already set by manager; default to None otherwise
        if "profile_name" not in cycle_data:
            cycle_data["profile_name"] = None  # Initially unknown

        # Store power data at native sampling resolution
        # Format: [seconds_offset, power] preserves actual sample rate from device
        # (e.g., 3s intervals from test socket, 60s intervals from real socket)
        raw_data: list[Any] = cycle_data.get("power_data", []) or []
        self._logger.debug("add_cycle: raw_data has %s points", len(raw_data))

        if raw_data:
            start_time_raw = cycle_data.get("start_time")
            start_time_iso: str | None = None
            if start_time_raw is not None:
                parsed_dt = _parse_start_dt(start_time_raw)
                if parsed_dt is not None:
                    start_time_iso = parsed_dt.isoformat()
                    # Keep original ISO string as-is if it was already a valid ISO string
                    if isinstance(start_time_raw, str) and dt_util.parse_datetime(start_time_raw) is not None:
                        start_time_iso = start_time_raw
                else:
                    try:
                        ts = float(start_time_raw)
                        start_time_iso = dt_util.utc_from_timestamp(ts).isoformat()
                    except (ValueError, OSError, OverflowError):
                        self._logger.debug(
                            "add_cycle: unparseable string start_time %r, falling back",
                            start_time_raw,
                        )
            elif isinstance(start_time_raw, datetime):
                start_time_iso = start_time_raw.isoformat()
            elif isinstance(start_time_raw, (int, float)):
                try:
                    start_time_iso = dt_util.utc_from_timestamp(float(start_time_raw)).isoformat()
                except (ValueError, OSError, OverflowError):
                    pass
            if start_time_iso is not None:
                cycle_data["start_time"] = start_time_iso
            if start_time_iso is None and _value_to_timestamp(start_time_raw) is None:
                self._logger.debug("add_cycle: invalid start_time %r, skipping power_data normalization", start_time_raw)
                if hasattr(self, "_save_debug_traces") and not self._save_debug_traces:
                    cycle_data.pop("debug_data", None)
                dest.append(cycle_data)
                return

            # Use unified normalizer: handles offset, ISO-string, and datetime formats
            pairs = power_data_to_offsets(
                cast(list[list[Any] | tuple[Any, ...]], raw_data), start_time_iso
            )
            # A non-finite reading (an import, a hand-edited file) is dropped: kept,
            # it made the cycle's energy NaN, which no later recompute replaced.
            stored: list[list[float]] = [
                [round(p[0], 1), round(p[1], 1)]
                for p in pairs
                if math.isfinite(p[0]) and math.isfinite(p[1])
            ]
            offsets: list[float] = [p[0] for p in stored]

            # Calculate average sampling interval (in seconds)
            if len(offsets) > 1:
                intervals = np.diff(offsets)
                positive_intervals = intervals[intervals > 0]
                sampling_interval = float(np.median(positive_intervals)) if positive_intervals.size > 0 else 0.0
            else:
                sampling_interval = 1.0  # Default fallback

            # Trim leading/trailing zero readings for cleaner data
            # SKIP for completed cycles to preserve end spike data
            if cycle_data.get("status") in ("completed", "force_stopped"):
                # Only trim leading zeros for completed cycles, keep trailing data
                start_idx = 0
                for i, point in enumerate(stored):
                    if point[1] > 1.0:
                        start_idx = i
                        break
                stored = stored[start_idx:]
                self._logger.debug("add_cycle: Skipping trailing trim for completed cycle")
            else:
                stored = trim_zero_power_data(stored, threshold=1.0)

            cycle_data["power_data"] = stored
            # The keepalive / invented rows (item 568), normalised like the trace
            # and kept only where a stored row still is.
            set_synthetic_offsets(
                cycle_data,
                normalize_synthetic_offsets(
                    cycle_data.get(SYNTHETIC_OFFSETS_KEY), raw_data, start_time_iso
                ),
            )
            cycle_data["sampling_interval"] = round(sampling_interval, 1)

            # Helper to get arrays for signature (use stored data for consistency)
            ts_arr = np.array([t for t, _ in stored])
            p_arr = np.array([p for _, p in stored])

            # Compute and store signature
            if len(ts_arr) > 1 and len(ts_arr) == len(p_arr):
                sig = compute_signature(ts_arr, p_arr)
                cycle_data["signature"] = dataclasses.asdict(sig)

            # Compute and store energy (Wh) if not already set (e.g. by manager).
            # Shared stored-cycle integrator (#498; single source with
            # manager._on_cycle_end).
            if "energy_wh" not in cycle_data and len(ts_arr) > 1:
                sort_idx = np.argsort(ts_arr)
                ts_s = ts_arr[sort_idx]
                p_s = p_arr[sort_idx]
                cycle_data["energy_wh"] = round(
                    integrate_cycle_wh(ts_s, p_s), 3
                )

            self._logger.debug(
                "add_cycle: stored %s samples at %.1fs intervals",
                len(stored),
                sampling_interval,
            )

        # 4. Handle Debug Data (Strip if not enabled)
        if hasattr(self, "_save_debug_traces") and not self._save_debug_traces:
            if "debug_data" in cycle_data:
                del cycle_data["debug_data"]

        dest.append(cycle_data)
        # Apply retention after adding


    async def async_enforce_retention(self) -> set[str]:
        """Apply retention policy; returns the profiles it changed (see async_add_cycle).

        Only the debug-trace rule is left (item 380), which changes no profile, so
        nothing is rebuilt here. The per-profile rebuild it used to schedule was an
        untracked task an unload could not cancel (audit MANAGER-13), unreachable
        since item 463; a rule that changes profiles again must have its callers
        rebuild what this returns, the way the cycle end does.
        """
        return self._enforce_retention_data()

    def _enforce_retention_data(self) -> set[str]:
        """Retention, data operations only. Returns the profiles it changed.

        Since 0.5.8 every cycle and its full power trace are kept: the 200-cycle cap
        and the per-program trace caps are gone (register item 463), so nothing here
        can change what shapes a profile and the result is always empty. What is
        left is the debug-trace rule (register item 380): ``debug_data`` is the
        matcher's full ranking for one cycle, read by nothing but a human looking at
        that cycle, so it goes with a trace that is missing (older stores pruned
        some) and with every one while "save debug traces" is off.
        """
        raw_cycles = self._data.get("past_cycles", [])
        cycles: list[CycleDict] = (
            cast(list[CycleDict], raw_cycles) if isinstance(raw_cycles, list) else []
        )
        keep_debug = getattr(self, "_save_debug_traces", True)
        for cy in cycles:
            if "debug_data" in cy and (not keep_debug or not cy.get("power_data")):
                cy.pop("debug_data", None)
        return set()

    def cleanup_orphaned_profiles(self) -> int:
        """Remove profiles that reference non-existent cycles.
        Returns number of profiles removed."""
        # Imported reference cycles and backfilled history cycles are valid sample
        # targets too (an import-only profile points its sample at one), so every list
        # counts here or such profiles would be wrongly deleted as orphans.
        cycle_ids = {c["id"] for c in self.iter_stored_cycles() if c.get("id")}
        orphaned: list[str] = []
        for name, profile in self._data["profiles"].items():
            ref = profile.get("sample_cycle_id")
            # Only delete if it references a non-existent cycle ID (Broken Link)
            # Creating a profile without a sample (None) is allowed (Pending State)
            if ref and ref not in cycle_ids:
                orphaned.append(name)

        for name in orphaned:
            del self._data["profiles"][name]
            self._profile_left()
            self._rename_maintenance_program(name, None)  # #480
            self._logger.info(
                "Cleaned up orphaned profile '%s' (cycle no longer exists)", name
            )

        return len(orphaned)

    def prune_orphaned_envelopes(self) -> int:
        """Drop envelopes whose profile no longer exists; returns how many.

        ``delete_profile`` now removes its own, but older deletes, the orphan GC
        above and a rebuild for a label with no profile left them behind, in
        storage and in exports (audit ML-09).
        """
        envelopes = self._data.get("envelopes")
        if not isinstance(envelopes, dict):
            return 0
        profiles = self._data.get("profiles") or {}
        stale = [name for name in list(envelopes) if name not in profiles]
        for name in stale:
            del envelopes[name]
        if stale:
            self._logger.info(
                "Removed %d envelope(s) of deleted profiles: %s",
                len(stale), ", ".join(sorted(map(str, stale))),
            )
        return len(stale)

    async def async_run_maintenance(self) -> dict[str, int]:
        """Run full maintenance: cleanup orphans, merge fragments, trim old cycles.

        Also rebuilds envelopes. Returns stats dict with counts of actions taken.
        """
        stats = {
            "orphaned_profiles": 0,
            "merged_cycles": 0,
            "split_cycles": 0,
            "rebuilt_envelopes": 0,
        }

        # 1. Clean up orphaned profiles
        stats["orphaned_profiles"] = self.cleanup_orphaned_profiles()

        # 2. Auto-Label missed cycles (retroactive matching)
        # Use overwrite=False to respect existing manual/confident labels
        label_stats = await self.auto_label_cycles(confidence_threshold=0.75, overwrite=False)
        stats["labeled_cycles"] = label_stats.get("labeled", 0)

        # 3. Smart Process History (Merge/Split/Rebuild)
        proc_stats = await self.async_smart_process_history()
        stats["merged_cycles"] = proc_stats.get("merged", 0)
        stats["split_cycles"] = proc_stats.get("split", 0)

        # 4. Rebuild every profile's envelope so bands stay fresh, and report the
        # real count of successful rebuilds (not an approximation).
        rebuilt = 0
        for profile_name in list(self._data.get("profiles", {}).keys()):
            try:
                # Count only real rebuilds; a no-op/failed rebuild returns False.
                if await self.async_rebuild_envelope(profile_name):
                    rebuilt += 1
            except Exception:  # pylint: disable=broad-exception-caught
                self._logger.debug(
                    "Envelope rebuild failed for %s during maintenance", profile_name, exc_info=True
                )
        stats["rebuilt_envelopes"] = rebuilt
        stats["pruned_envelopes"] = self.prune_orphaned_envelopes()

        # 5. Refresh the frozen per-cycle artifact list. These are computed once at
        # cycle end and then cached on the cycle, so they describe whatever the
        # envelope looked like then - and step 4 just changed every envelope. They
        # also drive the Cycles-list badge, not only the graph shading, so leaving
        # them stale would keep showing markers the current bands no longer
        # support (the whole back catalogue of the proportional-stretch false
        # positives, register item 324). Recomputed together so badge and graph
        # cannot disagree.
        stats["refreshed_artifacts"] = await self._async_refresh_cycle_artifacts(None)

        # 4. Save if any changes made (smart process saves internally if needed, but explicit save safe)
        if any(stats.values()):
            await self.async_save()
            self._logger.info("Maintenance completed: %s", stats)

        return stats

    async def async_post_cycle_refresh(self, profiles: Any) -> dict[str, int]:
        """What one finished cycle invalidates, and nothing more (register item 456).

        The cycle end used to run :meth:`async_run_maintenance`: every envelope
        rebuilt, every stored cycle's artifacts recomputed (a decompression each),
        every unlabelled cycle re-matched, two whole-store writes - work that grew
        with the store and repeated at every cycle end. A cycle end changes only the
        envelopes of the profiles it touched (the labelled one, and any retention
        trimmed), which the manager rebuilds before it saves; this refreshes the
        artifacts that read those envelopes. The global passes stay in the nightly
        maintenance.

        Kept here: the orphaned-profile GC. It is O(cycles) with no decompression,
        and it is the safety net for a sample pointer the cycle lists' changes left
        dangling (retention re-points the ones it drops, so normally a no-op).
        """
        names = frozenset(p for p in (profiles or ()) if isinstance(p, str) and p)
        stats = {
            "orphaned_profiles": self.cleanup_orphaned_profiles(),
            "refreshed_artifacts": 0,
        }
        if names:
            stats["refreshed_artifacts"] = await self._async_refresh_cycle_artifacts(names)
        if any(stats.values()):
            await self.async_save()
        return stats

    def _collect_cycle_artifact_updates(
        self,
        profiles: frozenset[str] | None = None,
    ) -> list[tuple[CycleDict, list[dict[str, Any]]]]:
        """Recompute every stored cycle's cached ``artifacts`` against today's bands.

        ``profiles`` narrows it to the cycles labelled with one of those profiles:
        a cycle's artifacts read only its own profile's envelope, so after a cycle
        end that rebuilt one envelope nothing else can have changed.

        Computes only; the caller applies the updates on the event loop. This
        runs in an executor over dictionaries that live inside ``self._data``,
        and while it is awaited any other coroutine can reach ``async_save`` -
        which walks that same structure to serialise it. Adding or removing an
        ``artifacts`` key from another thread mid-walk surfaces as
        ``RuntimeError: dictionary changed size during iteration`` on a save
        that has nothing to do with maintenance. Returning the work and applying
        it on the loop removes the cross-thread mutation entirely.

        An empty list means "remove the key". Still executor-safe (pure NumPy
        over already-loaded data) and it never raises: a maintenance pass must
        not be abandoned over a display aid.
        """
        pending: list[tuple[CycleDict, list[dict[str, Any]]]] = []
        try:
            for cycle in self.iter_stored_cycles():
                name = cycle.get("profile_name")
                if profiles is not None and name not in profiles:
                    continue
                if not name:
                    # Unlabelled: there is no envelope to judge it against, so a
                    # stale list from a label since removed has to go.
                    if cycle.get("artifacts") is not None:
                        pending.append((cycle, []))
                    continue
                pairs = decompress_power_data(cycle)
                if len(pairs) < 6:
                    # No trace left to mark (#459): retention pruned it, so a list
                    # computed while it existed points at nothing. Nor one too short
                    # to measure (a trim to five readings, PR #558 review): its marks
                    # were measured on the old one.
                    if cycle.get("artifacts") is not None:
                        pending.append((cycle, []))
                    continue
                fresh = self.detect_cycle_artifacts(str(name), pairs)
                if fresh != (cycle.get("artifacts") or []):
                    pending.append((cycle, fresh))
        except Exception:  # pylint: disable=broad-exception-caught
            self._logger.debug("Artifact refresh failed", exc_info=True)
        return pending

    @staticmethod
    def _apply_cycle_artifact_updates(
        pending: list[tuple[CycleDict, list[dict[str, Any]]]],
    ) -> int:
        """Write what ``_collect_cycle_artifact_updates`` found. Event loop only.

        Its own method so the caller and the tests cannot drift on where the
        mutation happens, which is the whole point of splitting the two.
        """
        for cycle, fresh in pending:
            if fresh:
                cycle["artifacts"] = fresh
            else:
                cycle.pop("artifacts", None)
        return len(pending)

    def _reprocess_all_data_sync(self) -> int:
        """Synchronous implementation of reprocessing logic (run in executor)."""
        cycles_raw = self._data.get("past_cycles", [])
        cycles = cast(list[CycleDict], cycles_raw) if isinstance(cycles_raw, list) else []
        if not cycles:
            return 0

        processed_count = 0

        # 1. Update Signatures & Optimize Data
        for cycle in cycles:
            # Data Optimization: Trim leading/trailing zeros (0W)
            # Only apply to compressed data to avoid breaking legacy format
            p_data = cycle.get("power_data")
            if (
                p_data
                and isinstance(p_data, list)
                and p_data
                and isinstance(p_data[0], (list, tuple))
            ):
                first_point = cast(list[Any] | tuple[Any, ...], p_data[0])
                # Only trim offset-format data (numeric offsets). Legacy ISO-format
                # cycles skip trimming but still reach the signature block below.
                if len(first_point) == 2 and isinstance(first_point[0], (int, float)):
                    p_data_list = cast(list[list[float]], p_data)
                    # Apply trim helper
                    original_len = len(p_data_list)

                    # Logic: For completed cycles, only trim leading zeros.
                    # For others, trim both ends.
                    if cycle.get("status") in ("completed", "force_stopped"):
                        # Only trim leading
                        start_idx = 0
                        for i, point in enumerate(p_data_list):
                            if point[1] > 1.0: # Match threshold below
                                start_idx = i
                                break
                        trimmed: list[list[float]] = p_data_list[start_idx:]
                    else:
                        trimmed = trim_zero_power_data(p_data_list, threshold=1.0) # Conservative 1W threshold

                    if trimmed and len(trimmed) < original_len:
                        # Data was trimmed - check for start time shift
                        first_offset = trimmed[0][0]

                        if first_offset > 0:
                            # Leading zeros removed - Must shift start_time forward
                            try:
                                start_dt = _parse_start_dt(cycle["start_time"])
                                if start_dt is None:
                                    raise ValueError("unparseable start_time")
                                new_start = start_dt + timedelta(seconds=first_offset)
                                cycle["start_time"] = dt_util.as_utc(new_start).isoformat()
                                self._start_edit_gen = getattr(self, "_start_edit_gen", 0) + 1

                                # Re-normalize offsets to 0
                                shifted_data: list[list[float]] = []
                                for row in trimmed:
                                    # row is [offset, power]
                                    shifted_data.append([round(row[0] - first_offset, 1), row[1]])
                                cycle["power_data"] = shifted_data
                                remap_synthetic_offsets(
                                    cycle,
                                    lambda o, shift=first_offset: round(o - shift, 1),
                                )
                                processed_count += 1
                            except (ValueError, TypeError, OverflowError) as e:
                                self._logger.warning("Failed to shift start_time for trimmed cycle: %s", e)
                        else:
                            # Only trailing trimmed or no shift needed
                            cycle["power_data"] = trimmed
                            remap_synthetic_offsets(cycle, lambda o: o)
                            processed_count += 1

                        # Update duration to match new data length
                        # If we only trimmed the head, the new duration is old_duration - first_offset
                        # This preserves trailing silence.
                        if cycle.get("power_data"):
                            old_dur = float(cycle.get("duration", 0.0) or 0.0)
                            # If we shifted (first_offset > 0), new duration is old_dur - first_offset
                            # Otherwise if we only trimmed tail, we might want to snap,
                            # but for completed cycles we don't trim tail in this loop.
                            if first_offset > 0:
                                cycle["duration"] = max(0.0, old_dur - first_offset)
                            else:
                                # Only trailing was trimmed (not expected for completed cycles here)
                                # or no trim happened.
                                # If trailing was trimmed, we SHOULD snap.
                                if len(trimmed) < original_len:
                                    cycle["duration"] = cycle["power_data"][-1][0]

                    # Self-heal duration/end_time drift.  A freshly-finalized cycle
                    # always has last_offset == duration (the finalizer appends a
                    # terminal point at end_time, and add_cycle keeps the tail for
                    # completed cycles), so this is a no-op for healthy records.  It
                    # repairs older / manually-edited cycles whose trace was trimmed
                    # without updating duration + end_time - e.g. a legacy record
                    # whose drying tail was dropped while duration kept the pre-trim
                    # value (duration says 8820s but the trace and end_time end at
                    # 6845s).  Snap both to the trace so the three always agree.
                    pd_now = cycle.get("power_data")
                    if (
                        isinstance(pd_now, list)
                        and pd_now
                        and isinstance(pd_now[-1], (list, tuple))
                        and len(pd_now[-1]) == 2
                    ):
                        trace_end = float(pd_now[-1][0])
                        stored_dur = float(cycle.get("duration", 0.0) or 0.0)
                        si = float(cycle.get("sampling_interval", 0.0) or 0.0)
                        # Tolerance above rounding + one sampling gap; the drifts we
                        # repair are large (minutes), so this never churns healthy data.
                        tol = max(5.0, 2.0 * si)
                        if trace_end > 0 and abs(stored_dur - trace_end) > tol:
                            cycle["duration"] = round(trace_end, 1)
                            start_ts = _value_to_timestamp(cycle.get("start_time"))
                            if start_ts is not None:
                                cycle["end_time"] = dt_util.utc_from_timestamp(
                                    start_ts + trace_end
                                ).isoformat()
                            processed_count += 1
                            self._logger.info(
                                "Reprocess self-heal: cycle %s duration %.0fs -> %.0fs "
                                "(snapped to trace; end_time realigned)",
                                cycle.get("id"),
                                stored_dur,
                                trace_end,
                            )

            if cycle.get("power_data"):
                try:
                    tuples = decompress_power_data(cycle)
                    if tuples and len(tuples) > 10:
                        ts_arr: list[float] = []
                        p_arr: list[float] = []
                        for offset_sec, p in tuples:
                            ts_arr.append(float(offset_sec))
                            p_arr.append(float(p))

                        sig = compute_signature(np.array(ts_arr, dtype=float), np.array(p_arr, dtype=float))
                        cycle["signature"] = dataclasses.asdict(sig)
                        processed_count += 1
                except Exception as e: # pylint: disable=broad-exception-caught
                    self._logger.warning("Failed to reprocess signature: %s", e)

        # 2. Rebuild Envelopes


        return processed_count

    async def async_reprocess_all_data(self) -> int:
        """Reprocess all historical data to update signatures and rebuild envelopes.

        This is a non-destructive operation for raw cycle data. It:
        1. Recalculates signatures for ALL past cycles using current logic.
        2. Rebuilds all profile envelopes from scratch.
        3. Updates global stats.

        Returns total number of cycles processed.
        """
        self._logger.info("Starting reprocessing (offloaded)...")

        # Offload heavy synchronous work
        processed_count = await self.hass.async_add_executor_job(
            self._reprocess_all_data_sync
        )

        # 2. Rebuild Envelopes (Using new async infrastructure)
        await self.async_rebuild_all_envelopes()

        await self.async_save()

        return processed_count

    async def get_storage_stats(self) -> dict[str, Any]:
        """Get storage usage stats.

        The on-disk size lookup uses blocking os.path calls, so it is offloaded
        to the executor. We deliberately never json.dumps(self._data) as a
        fallback: with power_data included the dataset can be many megabytes and
        serialising it on the event loop previously stalled the loop long enough
        that the diagnostics view appeared to hang on a spinner.
        """
        cycles = self._data.get("past_cycles", [])
        profiles = self._data.get("profiles", {})
        debug_traces_count = sum(1 for c in cycles if c.get("debug_data"))

        file_size_kb = 0.0
        path = getattr(self._store, "path", None)
        if path:
            file_size_kb = await self.hass.async_add_executor_job(
                _safe_file_size_kb, path
            )

        return {
            "file_size_kb": round(file_size_kb, 1),
            "total_cycles": len(cycles),
            "total_profiles": len(profiles),
            "debug_traces_count": debug_traces_count,
        }

    async def async_clear_debug_data(self) -> int:
        """Clear debug data from all cycles."""
        cycles = self._data.get("past_cycles", [])
        count = 0
        for cycle in cycles:
            if "debug_data" in cycle:
                del cycle["debug_data"]
                count += 1

        if count > 0:
            await self.async_save()
            self._logger.info("Cleared debug data from %s cycles", count)

        return count

    def _warn_ignored_manual_duration(
        self, cycle: CycleDict, value: Any, trace_span_s: float
    ) -> None:
        """Log, once per cycle per run, a ``manual_duration`` the envelope ignored."""
        warned: set[str] = self.__dict__.setdefault("_manual_duration_ignored", set())
        cid = str(cycle.get("id"))
        if cid in warned:
            return
        warned.add(cid)
        self._logger.warning(
            "Ignoring manual_duration %r on cycle %s of '%s': outside %.1f-%.1fx its "
            "%.0f s trace (a unit slip?). Its trace length shapes the profile instead; "
            "correct the cycle's duration to clear this.",
            value, cid, cycle.get("profile_name"),
            MANUAL_DURATION_SPAN_BOUNDS[0], MANUAL_DURATION_SPAN_BOUNDS[1], trace_span_s,
        )

    def _envelope_members(self, labeled_cycles: list[CycleDict]) -> tuple[
        list[tuple[CycleDict, Any]],
        list[tuple[list[float], list[float], float]],
        list[float],
        list[bool],
        frozenset[str],
    ] | None:
        """The runs an envelope build learns from, as :meth:`_rebuild_envelope_sync`
        reads them: ``(decoded, members, durations, golden_mask, cut_short_ids)``,
        ``members`` the ``(offsets, watts, duration)`` triples, or None without one.
        Also the Playground's, for its tail references at an overridden Stop
        Threshold (PR #558 review)."""
        # First pass: decompress everything and record each cycle's peak so we
        # can judge degeneracy relative to the profile (works for both a 2000W
        # dishwasher and a low-power pump).
        parsed: list[tuple[list[float], list[float], float, bool, float]] = []
        decoded = [(c, decompress_power_data(c)) for c in labeled_cycles]
        # #531: a dishwasher run kept without a trace (the per-programme trace cap
        # before 0.5.8, register item 463) is a run of the programme all the same;
        # its stored length is the only record of how long it ran.
        summaries = [
            d for d in (
                _positive_duration(c.get("duration")) for c, p in decoded
                if len(p) < 3 and c.get("status") == "completed" and not _is_store_import(c)
            ) if d is not None
        ] if self.device_type == "dishwasher" else []
        decoded = [(c, p) for c, p in decoded if len(p) >= 3]
        flags = _effective_golden_flags([c for c, _ in decoded])
        for (cycle, pairs), is_golden in zip(decoded, flags):
            offsets = [p[0] for p in pairs]
            values = [p[1] for p in pairs]
            stored_dur = float(cycle.get("duration", 0.0) or 0.0)
            authoritative_dur = float(max(offsets[-1], stored_dur))
            man_dur = cycle.get("manual_duration")
            final_dur = authoritative_dur
            if man_dur:
                checked = _sane_manual_duration(man_dur, offsets[-1] - offsets[0])
                if checked is not None:
                    final_dur = checked
                else:
                    self._warn_ignored_manual_duration(cycle, man_dur, offsets[-1] - offsets[0])
            peak = max(values) if values else 0.0
            parsed.append((offsets, values, final_dur, is_golden, peak))

        if not parsed:
            return None

        # #531: a dishwasher run closed inside its programme's quiet phase is a prefix
        # of the programme, so it builds neither the curve, its length (the live
        # expected duration is the envelope's `target_duration`) nor `avg_duration`
        # (`cut_short_mask`). A corrected length or a golden pin is the user's word
        # and always counts.
        # Degeneracy floor: below max(_DEGENERATE_POWER_FLOOR, 10% of the median
        # peak) a cycle is treated as a mis-capture and dropped (unless golden).
        peaks = sorted(p[4] for p in parsed)
        median_peak = peaks[len(peaks) // 2] if peaks else 0.0
        degen_floor = max(_DEGENERATE_POWER_FLOOR, 0.10 * median_peak)

        # Only the runs the build keeps may vote on each other (a mis-capture is no
        # evidence). A user trim or edit is a corrected length, as manual_duration.
        cut_short = [False] * len(parsed)
        restore_s: float | None = None
        if self.device_type == "dishwasher":
            voters = [k for k, p in enumerate(parsed) if p[4] >= degen_floor or p[3]]

            def _corrected(c: Any, offsets: list[float]) -> bool:
                # The correction the build itself accepts, not the raw field: a
                # unit-error manual_duration it rejects is no user correction.
                manual = c.get("manual_duration")
                sane = bool(manual) and (
                    _sane_manual_duration(manual, offsets[-1] - offsets[0]) is not None
                )
                meta = c.get("meta")
                return sane or bool(
                    isinstance(meta, dict) and (meta.get("trim") or meta.get("edited"))
                )

            def _observed(k: int) -> tuple[list[float], list[float]]:
                # WashData's own keepalives are no observation: left out, the quiet
                # they filled reads as the gap it was (PR #529 review).
                syn = synthetic_offset_keys(decoded[k][0]) or set()
                pairs = [
                    (t, v) for t, v in zip(parsed[k][0], parsed[k][1], strict=True)
                    if offset_key(t) not in syn
                ]
                return [t for t, _ in pairs], [v for _, v in pairs]

            voter_runs = [
                (*_observed(k), parsed[k][2],
                 bool(parsed[k][3] or _corrected(decoded[k][0], parsed[k][0])),
                 parsed[k][4])
                for k in voters
            ]
            sub = cut_short_mask(
                voter_runs,
                # A stored copy of a run (a reference imported from this
                # device's own backup) votes as that run (PR #529 review).
                _cut_short_sources([decoded[k] for k in voters]),
                summaries=summaries,
                # Closed at the learned length, not by the appliance: the only
                # runs a summary may call cut off.
                censored=[
                    decoded[k][0].get("termination_reason") == TerminationReason.SMART
                    for k in voters
                ],
            )
            for k, cut in zip(voters, sub, strict=True):
                cut_short[k] = cut
            # Every traced run cut off, on the word of runs without a trace that
            # went on past them all: no trace shows the programme's end, so the
            # cut-offs keep the curve, held at their quiet level to the length those
            # runs reached. Falling back to them as stored kept the cut-off length,
            # and the next run ended there again.
            if voters and all(sub):
                past = summaries_past_traces(voter_runs, summaries)
                if past:
                    restore_s = float(np.median(past))

        raw_cycles_data: list[tuple[list[float], list[float], float]] = []
        durations: list[float] = []
        golden_mask: list[bool] = []
        dropped = 0
        for (offsets, values, final_dur, is_golden, peak), cut in zip(parsed, cut_short):
            if (peak < degen_floor and not is_golden) or (cut and restore_s is None):
                dropped += 1
                continue
            if cut and restore_s is not None:
                offsets, values, final_dur = _held_to_length(offsets, values, peak, restore_s)
            raw_cycles_data.append((offsets, values, final_dur))
            durations.append(final_dur)
            golden_mask.append(is_golden)
        cut_short_ids = frozenset(
            str(decoded[k][0].get("id"))
            for k, cut in enumerate(cut_short)
            if cut and restore_s is None and decoded[k][0].get("id") is not None
        )
        if restore_s is not None:
            self._logger.debug(
                "Envelope rebuild: %d run(s) closed inside the programme's quiet phase "
                "held to %.0f s, the length its runs without a trace reached (#531)",
                sum(cut_short), restore_s,
            )
        elif any(cut_short):
            self._logger.debug(
                "Envelope rebuild: %d run(s) closed inside the programme's quiet phase "
                "left out of its length (#531)", sum(cut_short),
            )

        # Never drop everything: if the filter removed all cycles (e.g. a truly
        # low-power profile misjudged), fall back to using them all.
        if not raw_cycles_data:
            cut_short_ids = frozenset()
            for offsets, values, final_dur, is_golden, _peak in parsed:
                raw_cycles_data.append((offsets, values, final_dur))
                durations.append(final_dur)
                golden_mask.append(is_golden)
        elif dropped:
            self._logger.debug(
                "Envelope rebuild: excluded %d degenerate cycle(s) below %.0fW "
                "(median peak %.0fW)", dropped, degen_floor, median_peak,
            )

        if not raw_cycles_data:
            return None
        return decoded, raw_cycles_data, durations, golden_mask, cut_short_ids

    def _rebuild_envelope_sync(
        self, labeled_cycles: list[CycleDict]
    ) -> tuple[Any, list[float]] | None:
        """Sync worker to parse data and build envelope (run in executor).

        Degenerate cycles (a near-flat trace whose peak is a tiny fraction of the
        profile's typical peak - e.g. a run where the power sensor wasn't
        reporting) are excluded so they cannot pollute the envelope average that
        the live matcher scores against, or drag ``avg_duration`` around.
        User-pinned golden cycles are always kept.
        """
        members = self._envelope_members(labeled_cycles)
        if members is None:
            return None
        decoded, raw_cycles_data, durations, golden_mask, cut_short_ids = members

        # Run Heavy Computation. When the profile has user-verified "golden"
        # cycles, they define the reference shape (see compute_envelope_worker).
        result = analysis.compute_envelope_worker(
            cast(Any, raw_cycles_data),
            self.dtw_bandwidth,
            reference_mask=golden_mask if any(golden_mask) else None,
        )

        if not result:
            return None

        built = _EnvelopeBuild((result, durations))
        built.cut_short_ids = cut_short_ids
        # Audit item 2: each member's programme end (spin_rhythm.active_end_s, the
        # #486 definition) by cycle id, for the per-run end expectation.
        if self.device_type in MATCH_MEMBER_DEVICE_TYPES:
            built.prog_ends = _member_programme_ends(decoded)
        # Stage 4's expected energy, from the same members (w7g): the warped
        # average inherits the reference cycle's heating length.
        built.energy_ref = analysis.member_energy_reference(raw_cycles_data)
        if self.energy_mode == "integrated":
            built.spin_ref = spin_rhythm.member_rhythm_reference(raw_cycles_data)
            # The quiet anti-crease tail after the programme end, for the ETA (#486)
            # and element 18; on a washing machine also by the tail's shape (#541).
            built.tail_ref = spin_rhythm.member_tail_reference(
                raw_cycles_data, self._shape_tail_w()
            )
        return built

    def _shape_tail_w(self) -> float | None:
        """The Stop Threshold a washing machine's quiet tail is also found by (by its
        shape, #541), else None: a dryer's or a washer-dryer's quiet stretch after
        heating is cool-down or anti-wrinkle, and read as the programme end it would
        shorten the countdown and arm element 18 there."""
        if self.device_type != DEVICE_TYPE_WASHING_MACHINE:
            return None
        try:
            stop = float(self.stop_threshold_w) if self.stop_threshold_w is not None else None
        except (TypeError, ValueError, OverflowError):
            return None
        return stop if stop is not None and math.isfinite(stop) and stop > 0 else None

    def _cycle_peak(self, cycle: CycleDict) -> float:
        """Peak power of a cycle's trace (0.0 if it has none).

        Memoised per cycle on the stored trace's shape (length and end points): the
        reference-cycle pick calls this for every cycle of a profile on every
        envelope rebuild, on the event loop, and each call decompressed the whole
        trace (audit PERF-08 budgets: ~4 decompressions per stored cycle per cycle
        end). A trim, split or repair changes the key, so a stale peak is never read.
        """
        raw = cycle.get("power_data")
        key = None
        if isinstance(raw, list) and raw:
            key = (str(cycle.get("id") or ""), len(raw), repr(raw[0]), repr(raw[-1]))
            cache = self.__dict__.setdefault("_peak_cache", {})
            hit = cache.get(key[0])
            if hit is not None and hit[0] == key:
                return hit[1]
        pairs = decompress_power_data(cycle)
        peak = max((p[1] for p in pairs), default=0.0) if pairs else 0.0
        if key is not None:
            self.__dict__.setdefault("_peak_cache", {})[key[0]] = (key, peak)
        return peak

    def _select_reference_cycle_id(
        self,
        profile_name: str,
        target_duration: float | None = None,
        exclude: Collection[str] | None = None,
    ) -> str | None:
        """Choose the best reference cycle for a profile's matching template.

        Preference order: user-pinned golden cycles first, then non-degenerate
        cycles (peak not a tiny fraction of the profile's median peak - this
        rejects mis-captured near-flat traces), and among those the one closest
        to the profile's representative duration (so a truncated half-cycle is
        not chosen). ``exclude``: ids the envelope build left out (#531 cut-offs),
        passed over while the pool holds another cycle (PR #529 review: one whose
        length sat nearest the new average became the sample). Returns a cycle
        id, or None if there are no usable cycles.
        """
        cands = [
            c for c in self.iter_evidence_cycles()
            if c.get("profile_name") == profile_name
            and c.get("status") in ("completed", "force_stopped")
            # A Cancel is never the template, a legacy golden one included (PR
            # #558 review).
            and c.get("termination_reason") != TerminationReason.USER_CANCEL
            and isinstance(c.get("power_data"), list) and len(c["power_data"]) >= 3
        ]
        if not cands:
            return None
        peaks = {c["id"]: self._cycle_peak(c) for c in cands}
        med_peak = sorted(peaks.values())[len(peaks) // 2] if peaks else 0.0
        degen_floor = max(_DEGENERATE_POWER_FLOOR, 0.10 * med_peak)

        golden = [c for c, g in zip(cands, _effective_golden_flags(cands)) if g]
        if golden:
            pool = golden
        else:
            pool = [c for c in cands if peaks.get(c["id"], 0.0) >= degen_floor] or cands
        if exclude:
            pool = [c for c in pool if str(c.get("id")) not in exclude] or pool

        if target_duration and target_duration > 0:
            best = min(pool, key=lambda c: abs(float(c.get("duration") or 0.0) - target_duration))
        else:
            # No duration hint: prefer the longest (avoids truncated half-cycles).
            best = max(pool, key=lambda c: float(c.get("duration") or 0.0))
        return best.get("id")

    def _own_sample_cycle_id(self, profile_name: str) -> str | None:
        """A sample for ``profile_name`` drawn from its OWN cycles, or ``None``.

        The envelope rebuild's pick first (:meth:`_select_reference_cycle_id`, on the
        evidence view). When that finds nothing - every own cycle is excluded from
        evidence, or none is a completed trace - the newest stored cycle labelled to
        it that has a trace (the :meth:`async_repair_profile_samples` rule), so an
        import-only profile keeps a sample of its own. Never another programme's
        run, never an unlabelled one.
        """
        profile = (self._data.get("profiles") or {}).get(profile_name)
        target: float | None = None
        if isinstance(profile, dict):
            try:
                target = float(profile.get("avg_duration") or 0.0) or None
            except (TypeError, ValueError, OverflowError):
                target = None
        chosen = self._select_reference_cycle_id(profile_name, target)
        if chosen:
            return chosen
        own = _newest_cycle([
            c for c in self.iter_stored_cycles()
            if c.get("profile_name") == profile_name and c.get("power_data") and c.get("id")
        ])
        return own.get("id") if own else None

    def heal_profile_sample(self, profile_name: str | None) -> bool:
        """Stop ``profile_name`` using a cycle that is no longer its own as its sample.

        Called by every path that moves a label off a cycle (manual relabel,
        auto-label, review-queue correction, create-from-cycle, split, merge). When
        the profile's ``sample_cycle_id`` is a stored cycle now labelled to another
        programme, or unlabelled, it is re-pointed at one of the profile's own cycles
        (:meth:`_own_sample_cycle_id`) or cleared when it has none. Left alone, the
        matcher admitted the profile with another programme's run as its template:
        with no envelope of its own (fewer than two cycles) the sample IS the
        candidate curve, so the profile competed with a copy of the other
        programme's trace.

        A cleared profile is kept (the pending state ``cleanup_orphaned_profiles``
        and :meth:`async_repair_profile_samples` preserve; reported by
        :meth:`unmatchable_profiles`), never deleted: a user-created programme can
        lose its last cycle to a relabel and gain one back. A dangling id (no such
        cycle) is not touched - that is the repair's and the orphan GC's case.
        Synchronous, no rebuild, no save. Returns True when the pointer changed.
        """
        if not profile_name:
            return False
        profile = (self._data.get("profiles") or {}).get(profile_name)
        if not isinstance(profile, dict):
            return False
        sample_id = profile.get("sample_cycle_id")
        if not sample_id:
            return False
        sample, _origin = self.find_stored_cycle(sample_id)
        if sample is None or sample.get("profile_name") == profile_name:
            return False
        new_id = self._own_sample_cycle_id(profile_name)
        profile["sample_cycle_id"] = new_id
        self._logger.debug(
            "Profile '%s' sample %s is now labelled %r: re-pointed to %s",
            profile_name, sample_id, sample.get("profile_name"), new_id,
        )
        return True

    async def async_rebuild_all_envelopes(self) -> int:
        """Rebuild envelopes for all profiles. Returns count of envelopes rebuilt."""
        count = 0
        for profile_name in list(self._data["profiles"].keys()):
            if await self.async_rebuild_envelope(profile_name):
                count += 1
        return count

    def repair_corrupted_power_data(self) -> int:
        """Fix cycles whose power_data offsets were corrupted by the double-subtract bug.

        The bug caused ``offset = small_float - unix_timestamp`` to be stored instead of
        just ``small_float``.  Corrupted cycles have a first-offset < -1e8 (a value that
        can never occur for a real appliance cycle offset).  Recovery: add ``start_ts``
        back to every offset in the affected cycle.

        Returns the number of cycles repaired.
        """
        repaired = 0
        for cycle in self._data.get("past_cycles", []):
            power_data = cycle.get("power_data")
            if not isinstance(power_data, list) or not power_data:
                continue
            first = power_data[0]
            if not isinstance(first, (list, tuple)) or len(first) < 2:
                continue
            first_offset = first[0]
            if not isinstance(first_offset, (int, float)) or first_offset > -1e8:
                continue  # Not corrupted

            start_ts = _value_to_timestamp(cycle.get("start_time"))
            if start_ts is None:
                continue

            repaired_rows: list[list[float]] = []
            for pt in power_data:
                if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                    continue
                try:
                    repaired_rows.append([round(float(pt[0]) + start_ts, 1), round(float(pt[1]), 1)])
                except (TypeError, ValueError, OverflowError):
                    continue
            if not repaired_rows:
                continue  # all rows malformed - leave original trace untouched
            cycle["power_data"] = repaired_rows
            remap_synthetic_offsets(
                cycle, lambda o, shift=start_ts: round(o + shift, 1)
            )
            repaired += 1
            repaired_data = cycle["power_data"]
            if len(repaired_data) > 1:
                r_offsets = [pt[0] for pt in repaired_data]
                r_intervals = np.diff(r_offsets)
                r_pos = r_intervals[r_intervals > 0]
                r_si = float(np.median(r_pos)) if len(r_pos) > 0 else 1.0
                cycle["sampling_interval"] = round(r_si, 1)
                # duration = last sample offset from cycle start (not span between
                # first and last sample, which would be wrong when leading zeros
                # were trimmed before storage)
                r_duration = round(r_offsets[-1], 1)
                cycle["duration"] = r_duration
                cycle["end_time"] = dt_util.utc_from_timestamp(
                    start_ts + r_duration
                ).isoformat()
                r_ts = np.array(r_offsets, dtype=float)
                r_p = np.array([pt[1] for pt in repaired_data], dtype=float)
                r_sig = compute_signature(r_ts, r_p)
                cycle["signature"] = dataclasses.asdict(r_sig)
            elif len(repaired_data) == 1:
                cycle["sampling_interval"] = 1.0
                cycle["duration"] = 0.0
                cycle["end_time"] = dt_util.utc_from_timestamp(start_ts).isoformat()
                cycle["signature"] = None

        if repaired:
            self._logger.warning(
                "Repaired corrupted power_data offsets in %d cycle(s)", repaired
            )
        return repaired

    def _envelope_inputs(
        self, profile_name: str
    ) -> tuple[tuple[Any, ...], tuple[Any, ...], list[Any]]:
        """What :meth:`async_rebuild_envelope` reads for ``profile_name``.

        ``(evidence, built, refs)``: ``evidence`` is everything the build is
        computed from (the evidence setting, the DTW band, and per stored cycle of
        the profile, in list order: the dict and its trace by identity plus the
        trace's length and end points - the key ``_cycle_peak`` already trusts -
        and every field the build or the reference pick reads); ``built`` is what
        the build itself writes (the profile's stats, the envelope object).
        ``refs`` keeps every object whose ``id()`` is in the key alive, so an id
        can never be recycled into a false match. O(stored cycles), no decoding.
        """
        refs: list[Any] = []
        rows: list[tuple[Any, ...]] = []
        for list_name in ("past_cycles", "reference_cycles", "backfill_cycles"):
            seq = self._data.get(list_name)
            if not isinstance(seq, list):
                continue
            for c in seq:
                if not isinstance(c, dict) or c.get("profile_name") != profile_name:
                    continue
                pd = c.get("power_data")
                rev = c.get("ml_review")
                meta = c.get("meta")
                refs.append(c)
                refs.append(pd)
                has_pts = isinstance(pd, list) and bool(pd)
                rows.append((
                    list_name, id(c), id(pd),
                    len(pd) if isinstance(pd, list) else -1,
                    repr(pd[0]) if has_pts else None,
                    repr(pd[-1]) if has_pts else None,
                    c.get("id"), c.get("status"), c.get("duration"),
                    c.get("manual_duration"), c.get("energy_wh"), c.get("start_time"),
                    c.get("energy_meter_wh"),
                    repr(rev.get("golden")) if isinstance(rev, dict) else None,
                    repr(meta.get("source")) if isinstance(meta, dict) else None,
                ))
        profiles = self._data.get("profiles")
        prof = profiles.get(profile_name) if isinstance(profiles, dict) else None
        envelopes = self._data.get("envelopes")
        env = envelopes.get(profile_name) if isinstance(envelopes, dict) else None
        refs.extend((prof, env))
        built: tuple[Any, ...] = (id(env), id(prof))
        if isinstance(prof, dict):
            built += tuple(
                repr(prof.get(k))
                for k in ("min_duration", "max_duration", "avg_duration", "sample_cycle_id")
            )
        # The device type too: the build filters a dishwasher's cut-off runs
        # (#531), so a type change must not reuse the other type's build. And a
        # washer's Stop Threshold, which finds its quiet tail (`tail_ref`, #541).
        evidence = (
            tuple(self._evidence_sources), self.dtw_bandwidth, self.device_type,
            self._shape_tail_w(), tuple(rows),
        )
        return evidence, built, refs

    async def async_rebuild_envelope(self, profile_name: str, *, keep_saved: bool = False) -> bool:
        """
        Build/rebuild statistical envelope for a profile asynchronously.
        Offloads heavy DTW/normalization to executor.

        ``keep_saved`` (a Stop change or the #531 sweep, where the runs are
        unchanged): a build that makes no curve of its runs keeps the envelope it
        had (PR #558 review), and one that finds no runs changes nothing. Otherwise
        a build with no runs left, or one a newer build superseded, still has none.

        A no-op when nothing it reads changed since this profile's last successful
        build (:meth:`_envelope_inputs`): the build is deterministic, so it would
        reproduce the same envelope and stats. A cycle end used to rebuild the
        labelled profile twice (the manager, then the learning pass confirming the
        same label) and every other profile once more (register item 456).

        First the profile's trace summaries: every edit of its cycles reaches this
        method, so what the next match tick's statistics read is ready off the loop.

        Then the end wait of its history-imported dishwasher cycles is cut
        (:meth:`_cut_backfill_tails_nosave`, #518): every path that gives such a
        cycle a programme (a label, the bulk auto-label, a new profile from it, an
        import) rebuilds that programme here, so the build never learns the wait.

        A build a setting it reads changed under (``envelope_settings_revision``)
        is discarded and run again under the current settings, up to
        ``_ENVELOPE_BUILD_ATTEMPTS`` builds, while this call still owns the
        profile's build: nothing rebuilds after e.g. a DTW band change, so a
        caller that saved its edit kept the edit out of the envelope (a deleted
        cycle stayed in it, PR #529 review). A newer build of the profile, a
        replaced store, a removed profile or an unloaded entry ends it as before.
        """
        # Bound to the store it started on: one replaced during a wait (Undo Import,
        # an import, a wipe) is not this call's to change (PR #558 review).
        started_on = getattr(self, "_data_generation", 0)
        for _attempt in range(_ENVELOPE_BUILD_ATTEMPTS):
            built = await self._async_build_envelope_once(
                profile_name, keep_saved=keep_saved, data_generation=started_on
            )
            if built is not None:
                return built
            if self.retired or getattr(self, "_data_generation", 0) != started_on:
                break
            self._logger.debug(
                "Building the envelope of %s again under the changed settings", profile_name
            )
        return False

    async def _async_build_envelope_once(
        self, profile_name: str, *, keep_saved: bool = False,
        data_generation: int | None = None,
    ) -> bool | None:
        """One build of :meth:`async_rebuild_envelope`: its result, or ``None``
        when a setting the build reads changed during it (discarded, may run
        again). ``data_generation``: the store the call started on; a build on a
        store replaced since changes nothing and returns False."""
        if data_generation is None:
            data_generation = getattr(self, "_data_generation", 0)

        def _holder() -> Any:
            return (self._data.get("profiles") or {}).get(profile_name)

        # The profile (the dict a rename moves) the name holds now: a rename during
        # a wait can give the name to another one, an envelope-only import say,
        # whose template is not this build's to drop or overwrite (PR #558 review).
        owner = _holder()
        await self.async_warm_trace_summaries((profile_name,))
        if getattr(self, "_data_generation", 0) != data_generation or (
            owner is not None and _holder() is not owner
        ):
            return False
        if self._cut_backfill_tails_nosave(profile_name)[0]:
            # The cut traces are new lists: summarise them off the loop too.
            await self.async_warm_trace_summaries((profile_name,))
            if getattr(self, "_data_generation", 0) != data_generation or (
                owner is not None and _holder() is not owner
            ):
                return False
        before = self._envelope_inputs(profile_name)
        memo: dict[str, tuple[tuple[Any, ...], tuple[Any, ...], list[Any]]] = (
            self.__dict__.setdefault("_envelope_built_from", {})
        )
        last = memo.get(profile_name)
        if last is not None and last[0] == before[0] and last[1] == before[1]:
            return True
        memo.pop(profile_name, None)
        # Rebuilds of one profile are not serialised (cycle end, label edits, the
        # learning pass, maintenance) and the executor job below takes seconds, so
        # an older build finishing last overwrote a newer one, and a build that
        # straddled a delete or rename wrote an envelope under the dead name
        # (audit ML-08). Only the newest build of a profile writes, and not once
        # the profile it started for is gone.
        generations: dict[str, int] = self.__dict__.setdefault(
            "_envelope_rebuild_generation", {}
        )
        generation = generations.get(profile_name, 0) + 1
        generations[profile_name] = generation
        # The executor job reads the device type and energy mode while it runs: a
        # type changed and changed back meanwhile (no new data generation) built
        # a dishwasher profile without the #531 rule, and the inputs compared
        # equal again, so the build was memoised (PR #529 review). A change of a
        # setting the build reads during the job discards it; a Stage-1 ratio
        # change does not (nothing rebuilds after it, PR #529 review).
        settings_revision = self.envelope_settings_revision
        existed = profile_name in (self._data.get("profiles") or {})
        owner = _holder()
        # A rebuild changes this profile's curve, which feeds group cohesion, so
        # invalidate the cohesion cache (not only on group mutations) to avoid stale
        # cohesion approving/rejecting a collapse against outdated shapes.
        self._cohesion_cache_generation += 1
        # 1. Gather Data (Main Thread)
        def _eligible(seq: list[CycleDict]) -> list[CycleDict]:
            return [c for c in seq if shapes_profile(c, profile_name)]

        # Real cycles drive usage stats (energy/count). Imported reference cycles and
        # backfilled history cycles additionally shape the curves + matching duration,
        # but never usage stats.
        #
        # Which of the three may shape the curve is the user's choice
        # (CONF_PROFILE_EVIDENCE_SOURCES); usage stats are not evidence and keep counting
        # real cycles either way, so unticking "real cycles" removes them from the curve
        # without making the profile claim it has never run.
        allowed = self._evidence_sources
        real_cycles = _eligible(self._data["past_cycles"])
        shape_real = real_cycles if EVIDENCE_REAL_CYCLES in allowed else []
        ref_cycles: list[CycleDict] = []
        if EVIDENCE_REFERENCE_CYCLES in allowed:
            ref_cycles += _eligible(self._data.get("reference_cycles", []))
        if EVIDENCE_BACKFILL_CYCLES in allowed:
            ref_cycles += _eligible(self._data.get("backfill_cycles", []))
        shape_cycles = shape_real + ref_cycles

        if not shape_cycles:
            if keep_saved:
                # Both sweeps list only programmes with runs: none here means a
                # rename gave the name to another one meanwhile (one imported as an
                # envelope only, say), whose template is not this sweep's to drop.
                # The edit that moved the runs rebuilds on its own (PR #558 review).
                return False
            if profile_name in self._data.get("envelopes", {}):
                del self._data["envelopes"][profile_name]
            # No run shapes it any more: the length set by hand is the program's
            # again, not the one learned from a run since unlabelled (PR #558 review).
            prof = self._data.get("profiles", {}).get(profile_name)
            if isinstance(prof, dict):
                hand = match_rules.profile_duration(prof.get("set_duration"))
                if hand is not None:
                    prof["avg_duration"] = hand
            return False

        # Kept for the fallback path + duration-stat code below (behaviour is
        # byte-identical to before when there are no reference cycles).
        labeled_cycles = shape_cycles

        # 2. Run Heavy Computation in Executor (Parsing + DTW)
        result_pkg = await self.hass.async_add_executor_job(
            self._rebuild_envelope_sync,
            shape_cycles
        )

        if (
            generations.get(profile_name) != generation
            or getattr(self, "_data_generation", 0) != data_generation
            # Gone, or the name now another profile's (a rename meanwhile).
            or (existed and _holder() is not owner)
        ):
            self._logger.debug(
                "Discarding a superseded envelope build for %s", profile_name
            )
            return False
        if self.envelope_settings_revision != settings_revision:
            self._logger.debug(
                "Discarding an envelope build of %s a setting changed under", profile_name
            )
            return None
        if self.device_type != DEVICE_TYPE_DISHWASHER:
            # Built without the #531 cut-off rule, so it keeps a dishwasher's
            # cut-off runs: the one-time rebuild under the rule is due again once
            # the entry is a dishwasher again (PR #529 review).
            self._data.pop(CUT_SHORT_REBUILD_KEY, None)

        # A Stop-only rebuild that keeps the saved envelope keeps its duration
        # statistics too: a 300 s average published beside a 7200 s template
        # (PR #558 review).
        keeps_saved = keep_saved and profile_name in self._data.get("envelopes", {})
        if not result_pkg:
            # Envelope shape couldn't be built (no power data / too few points).
            # Still update profile min/max/avg from raw cycle durations so that
            # a duration correction via feedback is immediately reflected in stats.
            if (
                labeled_cycles and profile_name in self._data.get("profiles", {})
                and not keeps_saved
            ):
                raw_durs = raw_cycle_durations(labeled_cycles)
                if raw_durs:
                    raw_arr_fallback = np.array(raw_durs, dtype=float)
                    self._data["profiles"][profile_name]["min_duration"] = float(np.min(raw_arr_fallback))
                    self._data["profiles"][profile_name]["max_duration"] = float(np.max(raw_arr_fallback))
                    self._data["profiles"][profile_name]["avg_duration"] = float(np.mean(raw_arr_fallback))
            if not keep_saved and profile_name in self._data.get("envelopes", {}):
                del self._data["envelopes"][profile_name]
            return False

        result, durations = result_pkg
        energy_ref = getattr(result_pkg, "energy_ref", None)
        spin_ref = getattr(result_pkg, "spin_ref", None)
        tail_ref = getattr(result_pkg, "tail_ref", None)
        prog_ends = getattr(result_pkg, "prog_ends", None)

        # Update profile stats in storage (Fast metadata update)
        if (
            durations and profile_name in self._data.get("profiles", {})
            and not (keeps_saved and not result)
        ):
            stats_durations = filter_duration_outliers(durations)
            raw_arr = np.array(durations, dtype=float)
            # min/max reflect the actual observed range (including outliers)
            # avg uses the outlier-filtered set for a robust representative value
            min_duration = float(np.min(raw_arr))
            max_duration = float(np.max(raw_arr))
            avg_duration = float(np.mean(stats_durations))
            self._data["profiles"][profile_name]["min_duration"] = min_duration
            self._data["profiles"][profile_name]["max_duration"] = max_duration
            self._data["profiles"][profile_name]["avg_duration"] = avg_duration

            # Re-point the matching reference to a golden / non-degenerate cycle
            # near the representative duration, so a mis-captured (flat) or
            # truncated cycle can never remain the profile's template.
            ref_id = self._select_reference_cycle_id(
                profile_name, avg_duration,
                exclude=getattr(result_pkg, "cut_short_ids", None),
            )
            if ref_id and self._data["profiles"][profile_name].get("sample_cycle_id") != ref_id:
                old = self._data["profiles"][profile_name].get("sample_cycle_id")
                self._data["profiles"][profile_name]["sample_cycle_id"] = ref_id
                self._logger.debug(
                    "Re-selected reference cycle for %s: %s -> %s",
                    profile_name, old, ref_id,
                )

        if not result:
            if not keep_saved and profile_name in self._data.get("envelopes", {}):
                del self._data["envelopes"][profile_name]
            return False

        time_grid, min_curve, max_curve, avg_curve, std_curve, target_duration = result

        # 3. Update Storage
        # Convert to list of points [[x, y], ...]
        def to_points(y_vals: list[float]) -> list[list[float]]:
            return [[round(t, 1), round(y, 1)] for t, y in zip(time_grid, y_vals)]

        # Calculate scalar stats
        duration_std_dev = float(np.std(durations)) if durations else 0.0

        # Usage stats (avg_energy, cycle_count) come from REAL cycles only, so imported
        # reference cycles can shape the curve without ever inflating energy/count.
        # avg_energy is the mean of what each cycle reports (meter first), the figure
        # the cycle list shows (#495). The averaged curve is a mean of DTW-warped
        # members, which keeps the values but not the area: a dishwasher at 0.30 kWh
        # a run showed 0.73 kWh. Reference/backfill energies stand in only for a
        # profile with no real cycle, and the curve only when no cycle has an energy.
        def _mean_report_kwh(cycles: list[CycleDict]) -> float | None:
            values = [
                wh for wh in (cycle_report_energy_wh(c) for c in cycles) if wh > 0
            ]
            return sum(values) / len(values) / 1000.0 if values else None

        avg_energy = _mean_report_kwh(real_cycles)
        if avg_energy is None:
            avg_energy = _mean_report_kwh(ref_cycles)
        if avg_energy is None:
            # avg_curve is in Watts, time_grid in seconds; integrate_wh returns Wh.
            avg_energy = integrate_wh(time_grid, avg_curve) / 1000.0
        # Every real run, as avg_energy: the curve's own filters (a mis-capture, a
        # #531 run cut inside its drying) shape `shape_cycle_count`, not the usage
        # count (PR #529 review: four runs with one cut off read as three).
        cycle_count = len(real_cycles)

        envelope_data: dict[str, Any] = {
            "time_grid": time_grid,  # Time grid used by manager for phase estimation
            "target_duration": target_duration,  # Target duration for phase estimation
            "min": to_points(min_curve),
            "max": to_points(max_curve),
            "avg": to_points(avg_curve),
            "std": to_points(std_curve),
            "cycle_count": cycle_count,
            # The cycles the curve was actually built from: what gates the envelope
            # as a matching template (envelope_shape_count, audit MR-11).
            "shape_cycle_count": len(durations),
            "avg_energy": avg_energy,
            "duration_std_dev": duration_std_dev,
            "updated": dt_util.now().isoformat(),
        }
        if energy_ref:
            # Stage 4's expected energy from the members' own traces
            # (analysis.member_energy_reference); absent on envelopes built before.
            envelope_data["energy_ref"] = energy_ref
        if spin_ref:
            envelope_data["spin_ref"] = spin_ref
        if tail_ref:
            envelope_data["tail_ref"] = tail_ref
        if prog_ends:
            # Audit item 2: the members' programme ends, for the per-run end
            # expectation (_member_templates); absent on envelopes built before.
            envelope_data["member_prog_s"] = prog_ends

        if "envelopes" not in self._data:
            self._data["envelopes"] = {}
        self._data["envelopes"][profile_name] = envelope_data

        # Remember what this build was computed from, unless the evidence moved
        # while the executor job ran (then the next request must build again).
        after = self._envelope_inputs(profile_name)
        if after[0] == before[0]:
            memo[profile_name] = after
        # A deleted profile's entry would pin its old cycles in memory.
        live = self._data.get("profiles")
        for stale in [k for k in memo if not isinstance(live, dict) or k not in live]:
            memo.pop(stale, None)
        return True

    def get_envelope(self, profile_name: str) -> JSONDict | None:
        """Get cached envelope for a profile, or None if not available."""
        envelopes = self._data.get("envelopes", {})
        if isinstance(envelopes, dict):
            envelopes_map = cast(dict[str, Any], envelopes)
            env = envelopes_map.get(profile_name)
            return cast(JSONDict, env) if isinstance(env, dict) else None
        return None

    @staticmethod
    def _envelope_time_power(
        envelope: JSONDict | None,
        curve_key: str = "avg",
    ) -> tuple[list[float], list[float]] | None:
        """Extract (time_grid, power) from an envelope curve, or None.

        Handles both the new ``[[t, p], ...]`` and legacy ``[p, ...]`` formats
        (reconstructing the grid from ``time_grid`` / ``target_duration`` / a 60 s
        fallback). Single source of the envelope time axis for both the alignment
        worker and the Smart-Termination release span (#348), so the mapped position
        and the span it is compared against always live on the same grid.

        ``curve_key`` selects the band: ``"avg"`` (the default, every existing
        caller) or ``"max"``, which #399 uses to ask whether ANY member of the
        profile ends with a high-power block.
        """
        if not envelope:
            return None
        env_avg_raw = envelope.get(curve_key, [])
        if not env_avg_raw:
            return None
        try:
            if isinstance(env_avg_raw[0], (list, tuple)) and len(env_avg_raw[0]) >= 2:
                env_points = cast(list[list[Any] | tuple[Any, ...]], env_avg_raw)
                env_time = [float(p[0]) for p in env_points]
                env_power = [float(p[1]) for p in env_points]
            else:
                env_values = cast(list[float | int], env_avg_raw)
                env_power = [float(p) for p in env_values]
                env_time_raw = envelope.get("time_grid")
                env_time = cast(list[float], env_time_raw) if isinstance(env_time_raw, list) else None
                if not env_time or len(env_time) != len(env_power):
                    target_dur = float(envelope.get("target_duration", 0.0) or 0.0)
                    if target_dur > 0:
                        env_time = cast(list[float], np.linspace(0, target_dur, len(env_power)).tolist())
                    else:
                        env_time = [float(i * 60) for i in range(len(env_power))]
            # Inside the try: a stored time_grid with non-numeric entries must
            # yield the safe None fallback, not propagate to async_verify_alignment.
            return [float(t) for t in env_time], env_power
        except (TypeError, ValueError, IndexError, OverflowError):
            return None

    @staticmethod
    def _resample_trace_to_grid(
        offsets: list[float], powers: list[float], env_time: list[float]
    ) -> list[float]:
        """Resample a live ``(offsets, powers)`` trace onto the envelope's uniform
        time step, so its sample index maps to elapsed seconds on the envelope grid
        (#350). Linear interpolation (matching the envelope build side), bounded at
        2x the envelope length. Falls back to the raw powers when a grid cannot be
        formed (too few points / non-positive step), leaving behavior unchanged.
        """
        if len(offsets) < 2 or len(env_time) < 2:
            return list(powers)
        diffs = np.diff(np.asarray(env_time, dtype=float))
        pos = diffs[diffs > 0]
        if pos.size == 0:
            return list(powers)
        step = float(np.median(pos))
        span = float(env_time[-1])
        # Sort and deduplicate before computing t_max so the grid span reflects the
        # true maximum offset even when the raw trace is non-monotonic.
        off_arr = np.asarray(offsets, dtype=float)
        pow_arr = np.asarray(powers, dtype=float)
        order = np.argsort(off_arr, kind="stable")
        off_arr, pow_arr = off_arr[order], pow_arr[order]
        # Remove duplicate offsets; np.unique keeps the first occurrence after sorting.
        off_arr, unique_idx = np.unique(off_arr, return_index=True)
        pow_arr = pow_arr[unique_idx]
        t_max = min(float(off_arr[-1]), 2.0 * span) if span > 0 else float(off_arr[-1])
        if step <= 0 or t_max <= 0:
            return list(powers)
        n = max(2, round(t_max / step) + 1)
        grid = np.arange(n, dtype=float) * step
        return np.interp(grid, off_arr, pow_arr).tolist()

    def envelope_time_span(self, profile_name: str) -> float:
        """Total time span (seconds) of a profile's envelope grid, 0 if unavailable.

        This is exactly the maximum value ``async_verify_alignment`` maps onto, so
        dividing a mapped position by it yields a true 0..1 fraction through the
        cycle - unlike ``avg_duration`` (a differently-derived trimmed mean) which
        could push the 0.95 Smart-Termination release threshold out of reach (#348).
        """
        curves = self._envelope_time_power(self.get_envelope(profile_name))
        if not curves or not curves[0]:
            return 0.0
        return float(curves[0][-1])

    def profile_tail_power(
        self,
        profile_name: str,
        window_frac: float = SMART_TERM_TAIL_WINDOW_FRAC,
    ) -> float | None:
        """Mean power (W) a profile draws over the last ``window_frac`` of its own
        run, or None when the profile has no usable trace.  Never raises.

        This is the reference level the Smart-Termination power-plausibility guard
        compares the live trailing power against (#364).  Both Smart-Termination
        paths key on ``elapsed >= 0.98 * expected``; when the matcher has locked onto
        a *shorter* look-alike profile that anchor lands mid-wash, and neither path
        asks whether the appliance is still working.  "Several times what this
        programme draws at its own end" is the signal that it is.

        Prefers the profile's envelope average curve; falls back to the sample
        cycle's raw trace, because a thinly-trained profile (one labelled cycle, so
        no envelope) is still a match candidate and would otherwise get no guard at
        all.  Pure statistics, no ML - same never-raises contract as
        ``compute_envelope_conformance``.
        """
        try:
            frac = min(max(float(window_frac), 0.01), 1.0)

            curves = self._envelope_time_power(self.get_envelope(profile_name))
            if curves and len(curves[0]) >= 2:
                env_time, env_power = curves
                cutoff = float(env_time[-1]) * (1.0 - frac)
                tail = [p for t, p in zip(env_time, env_power) if t >= cutoff]
                if tail:
                    return float(np.mean(tail))

            profile = self.get_profiles().get(profile_name)
            if not isinstance(profile, dict):
                return None
            sample_id = profile.get("sample_cycle_id")
            if not sample_id:
                return None
            cycle, _ = self.find_stored_cycle(str(sample_id))
            if not cycle:
                return None
            # Through decompress_power_data, not raw power_data: a legacy cycle stores
            # (iso_string, power) pairs, and float() on the ISO string would raise into
            # the broad except below, silently leaving the #364 guard inert for that
            # profile. The isinstance check does not catch it - [iso_str, power] is a list.
            points = decompress_power_data(cycle)
            if len(points) < 2:
                return None
            offsets = [float(pt[0]) for pt in points]
            powers = [float(pt[1]) for pt in points]
            cutoff = offsets[-1] * (1.0 - frac)
            tail = [p for t, p in zip(offsets, powers) if t >= cutoff]
            if not tail:
                return None
            return float(np.mean(tail))
        except Exception:  # noqa: BLE001
            return None

    def banked_tail_repair_pending(self) -> bool:
        """Whether the one-time banked-tail repair still has to run."""
        return bool(self._data.get(BANKED_TAIL_REPAIR_KEY))

    def cycle_energy_rebuild_pending(self) -> bool:
        """Whether the envelope rebuild armed by the v18 energy fix still has to run."""
        return bool(self._data.get(CYCLE_ENERGY_REBUILD_KEY))

    def cut_short_rebuild_pending(self) -> bool:
        """Whether this store still has to be rebuilt once under the #531 cut-off
        rule (`CUT_SHORT_REBUILD_KEY` absent: a store from before it, or one an
        envelope build under another device type has run on since; or below
        `CUT_SHORT_RULE_REVISION`: rebuilt under an older rule, 0.6.1's True)."""
        marker = self._data.get(CUT_SHORT_REBUILD_KEY)
        return not (type(marker) is int and marker >= CUT_SHORT_RULE_REVISION)

    def traced_evidence_profiles(self) -> set[str]:
        """The profiles with a traced evidence cycle: the ones an envelope rebuild can
        build from. One known only by its saved envelope (an import without its
        cycles) is not among them; rebuilding it would delete that envelope.
        Decodes traces where it runs: on the event loop use
        :meth:`async_traced_evidence_profiles`."""
        return _first_traced(self._traced_candidates())

    async def async_traced_evidence_profiles(self) -> set[str]:
        """:meth:`traced_evidence_profiles` with the trace decoding in the executor:
        a Stop change decoded the first usable trace of every programme on the loop
        (PR #558 review). The candidates are listed here, on the loop."""
        return await self.hass.async_add_executor_job(
            _first_traced, self._traced_candidates()
        )

    def _traced_candidates(self) -> list[tuple[str, CycleDict]]:
        """``(programme, cycle)`` for each evidence cycle a rebuild learns from
        (``shapes_profile``: one with only interrupted traces would rebuild to
        nothing), in order, without decoding any trace. A trace stored with under
        three points is left out undecoded (PR #558 review)."""
        profiles = set(self._data.get("profiles") or {})
        out: list[tuple[str, CycleDict]] = []
        for c in self.iter_evidence_cycles():
            if not isinstance(c, dict) or not c.get("profile_name"):
                continue
            name = str(c.get("profile_name"))
            raw = c.get("power_data")
            if name not in profiles or not isinstance(raw, list) or len(raw) < 3:
                continue
            if shapes_profile(c, c.get("profile_name")):
                out.append((name, c))
        return out

    async def async_rebuild_for_cut_short_rule(self, device_type: str | None = None) -> int:
        """Rebuild, once, every profile that has traced evidence cycles (#531).

        Only those: a profile known only by its saved envelope (an import without
        its cycles) has nothing to rebuild from, and the rebuild's no-evidence path
        would delete that envelope. The marker is set after the pass and saved;
        an interrupted pass runs again at the next start, and so does one where a
        profile's rebuild raised or an import/undo replaced the data meanwhile (PR
        #529 review: the marker must not land on data the pass never rebuilt).
        ``device_type`` is the type the pass was dispatched for (default: the
        store's now): a reconfigure to another type meanwhile builds the rest
        without the dishwasher rule, so the pass stops and the marker stays unset
        (PR #529 review). Returns how many envelopes were rebuilt. Never raises.
        """
        count = 0
        try:
            data_generation = getattr(self, "_data_generation", 0)
            bound_type = self.device_type if device_type is None else device_type

            def _stale() -> bool:
                return (
                    getattr(self, "_data_generation", 0) != data_generation
                    or self.device_type != bound_type
                )

            def _profile(name: str) -> Any:
                return (self._data.get("profiles") or {}).get(name)

            async def _listed() -> tuple[dict[str, Any], bool]:
                """``{name: profile}`` with traced runs, each the profile (the dict a
                rename moves) the name held when the candidates were listed; and
                whether a rename moved a listed name during the decode. Such a name
                is left out: it may now be an envelope-only profile, whose template
                a rebuild would delete (PR #558 review)."""
                before = dict(self._data.get("profiles") or {})
                # Traces decoded in the executor, not on the loop (PR #558 review).
                names = await self.async_traced_evidence_profiles()
                kept = {n: before[n] for n in names if n in before and _profile(n) is before[n]}
                return kept, len(kept) != len(names)

            # By profile, not name: a reused name must not inherit another profile's
            # result (PR #558 review). Each dict is held, so its id stays its own.
            failed: dict[int, Any] = {}
            done: dict[int, Any] = {}
            # Until every profile the store now holds is done: a rename during the
            # pass (no new data generation) moves an unrebuilt envelope to a name
            # the first list did not have (review of PR #529). Bounded.
            for _round in range(3):
                if _stale():
                    break
                listed, moved = await _listed()
                if _stale():
                    break
                pending = sorted(
                    n for n, p in listed.items() if id(p) not in done and id(p) not in failed
                )
                if not pending and not moved:
                    break
                for name in pending:
                    # The names came from the data this pass started on: once an
                    # import or undo replaced it, a name may be an envelope-only
                    # profile of the new data, which a rebuild would delete (PR
                    # #529 review).
                    if _stale():
                        break
                    prof = listed[name]
                    if _profile(name) is not prof:
                        # Renamed during an earlier rebuild: the next round finds it
                        # under its new name (PR #558 review).
                        continue
                    try:
                        # A newer build of the same profile started meanwhile: this
                        # one was discarded and that one's outcome is unknown here,
                        # so the profile stays pending (the next round retries it)
                        # rather than counting as rebuilt (review of PR #529).
                        gens = self.__dict__.setdefault("_envelope_rebuild_generation", {})
                        taken = gens.get(name, 0) + 1
                        # Likewise a build a setting it reads changed under (a
                        # type changed and back): discarded, so the profile stays
                        # pending (PR #529 review).
                        revision = self.envelope_settings_revision
                        # Keeping the saved envelope when the runs make no curve:
                        # one listed for a trace of three points, two at one
                        # offset, builds nothing, and the import's envelope went
                        # (PR #558 review). The sweep moves no run.
                        if await self.async_rebuild_envelope(name, keep_saved=True):
                            count += 1
                        if (
                            gens.get(name, 0) <= taken
                            and self.device_type == bound_type
                            and self.envelope_settings_revision == revision
                            # Renamed meanwhile, the build was discarded (PR #558).
                            and _profile(name) is prof
                        ):
                            done[id(prof)] = prof
                    except Exception as exc:  # noqa: BLE001 - keep the rest, retry later
                        failed[id(prof)] = prof
                        self._logger.warning("Rebuild of %s under the #531 rule failed: %s", name, exc)
            if failed or _stale():
                return count  # still pending: the next start runs it again
            listed, moved = await _listed()
            if _stale() or moved or any(id(p) not in done for p in listed.values()):
                return count
            self._data[CUT_SHORT_REBUILD_KEY] = CUT_SHORT_RULE_REVISION
            await self.async_save()
        except Exception as exc:  # noqa: BLE001 - never cost the user their history
            self._logger.warning("Rebuild under the #531 cut-off rule aborted: %s", exc)
        return count

    def backfill_tail_cut_pending(self) -> bool:
        """Whether the one-time import tail cut (#518) still has to run. Absent
        counts as pending, so a store from before it runs it once."""
        return self._data.get(BACKFILL_TAIL_CUT_KEY, True) is not False

    def arm_backfill_tail_cut(self) -> None:
        """Ask for the import tail cut again (the stop threshold changed)."""
        self._data[BACKFILL_TAIL_CUT_KEY] = True

    async def async_cut_backfill_tails(self) -> dict[str, Any]:
        """Cut the end wait off every labelled imported dishwasher cycle, once (#518).

        For installs that labelled history-imported cycles before the cut existed:
        new labels are cut by the envelope rebuild they trigger. Rebuilds only the
        profiles it changed and saves only then; the marker is cleared either way
        (a cycle the rule declined is retried by its profile's next rebuild). Needs
        the stop threshold the manager pushes in. Never raises.

        Re-armed by a stop threshold change: a cut judged at another level is first
        undone from its kept tail (:meth:`_restore_backfill_tails_nosave`, register
        item 618), so the cut below redoes it from the full trace, at another point
        or not at all (``restored`` counts them).
        """
        summary: dict[str, Any] = {
            "cut": 0, "reclaimed_s": 0.0, "profiles": 0, "restored": 0,
        }
        try:
            if self.stop_threshold_w is None:
                return summary
            names = sorted({
                str(c.get("profile_name"))
                for c in self.get_backfill_cycles()
                if isinstance(c, dict) and c.get("profile_name")
            } & set(self._data.get("profiles") or {}))
            touched: list[str] = []
            for name in names:
                restored = self._restore_backfill_tails_nosave(name)
                cut, reclaimed = self._cut_backfill_tails_nosave(name)
                if cut or restored:
                    touched.append(name)
                    summary["cut"] += cut
                    summary["reclaimed_s"] += reclaimed
                    summary["restored"] += restored
            self._data[BACKFILL_TAIL_CUT_KEY] = False
            summary["profiles"] = len(touched)
            if touched:
                for name in touched:
                    with contextlib.suppress(Exception):
                        await self.async_rebuild_envelope(name)
                await self.async_save()
        except Exception as exc:  # noqa: BLE001 - never cost the user their history
            self._logger.warning("Import tail cut aborted: %s", exc)
        return summary

    async def async_rebuild_envelopes_after_energy_fix(self) -> int:
        """Rebuild every envelope once after the cycle energies were re-integrated
        (#498), so each profile's avg_energy is the mean of its cycles (#495).

        The marker is cleared only after the rebuild, so an interrupted run is
        repeated at the next start. Returns the number of envelopes rebuilt.
        """
        # An import or undo while it runs replaces the profiles it walks, and its
        # in-flight build is discarded: go again on the data now stored, so the
        # marker is never cleared for profiles that were not rebuilt.
        for _attempt in range(3):
            data_generation = getattr(self, "_data_generation", 0)
            count = await self.async_rebuild_all_envelopes()
            if getattr(self, "_data_generation", 0) == data_generation:
                break
        else:
            return count
        self._data.pop(CYCLE_ENERGY_REBUILD_KEY, None)
        await self.async_save()
        return count

    async def async_repair_banked_tails(
        self, stop_threshold_w: float, device_type: str
    ) -> dict[str, Any]:
        """Rewrite stored cycles that banked Smart Termination's confirmation delay.

        One-time, idempotent, and marked done in the store so it cannot run twice.
        Applies exactly the rule ``CycleDetector._keep_tail_cap`` now applies live,
        so a repaired history and a freshly recorded one agree:

        * every device type except a dishwasher ends on activity, so the cycle ends
          at its last sample above ``stop_threshold_w``;
        * a dishwasher may end in a passive drying phase, so it keeps up to its
          profile's MEASURED quiet span past that sample - and is left untouched
          when that span is not trustworthy, rather than truncating a real drying
          phase on no evidence.

        ``past_cycles`` AND ``reference_cycles`` are scanned - see the item-353
        paragraph below for why the second list is in scope, and note that this
        means the repair CAN rewrite cycles marked ``golden``. Within both, only
        cycles recorded as ``TerminationReason.SMART`` are touched - plus, on a
        dishwasher, ``TerminationReason.TIMEOUT``, whose finish keeps its tail
        through the same cap (#424).
        ``backfill_cycles`` are not scanned here, but they DO carry a banked tail:
        the history replay runs unmatched, so a dishwasher's timeout finish keeps
        its whole ``min_off_gap`` wait (audit PLAYGROUND-07, #518). They are cut by
        the same dishwasher rule with their programme's statistics, at import
        (``history_import.async_import_tail_cuts``) and once labelled
        (:meth:`_cut_backfill_tails_nosave`, run by every envelope rebuild). A
        user-stopped, unattributed, or hand-corrected cycle is left alone for the
        reasons given at the filter.

        **``reference_cycles`` are NOT all community templates (register item
        353).** `async_import_data_selective` defaults `cycle_destination` to
        ``"reference"``, so importing a pre-v13 export of a device's OWN history
        rebases those cycles into `reference_cycles` with `duration` taken from
        the trace span - and a Smart-Terminated trace holds its confirmation tail,
        because `_finish_cycle` appends a final sample at `end_time`. Marked
        ``golden``, they feed `avg_duration` / `target_duration` through
        `async_rebuild_envelope`, so the inflation this repair exists to remove
        walked straight back in through the import door.

        So both lists are scanned, and the SAME `TerminationReason.SMART` filter
        decides. That filter is what keeps curated data safe, and it does so by
        construction rather than by a rule someone could relax:
        `_add_reference_cycle_nosave` only records `termination_reason` when the
        caller passes one, and the only caller that does is the
        real-history-to-reference import. A community-store download has no such
        field and is therefore unreachable to this repair.

        Returns a summary for the log. Never raises: a failed repair must not cost
        the user their history, so the store is left exactly as it was.
        """
        summary: dict[str, Any] = {"examined": 0, "repaired": 0, "reclaimed_s": 0.0}
        try:
            past = self._data.get("past_cycles")
            refs = self._data.get("reference_cycles")
            cycles = [
                *(past if isinstance(past, list) else []),
                *(refs if isinstance(refs, list) else []),
            ]
            if not isinstance(past, list) and not isinstance(refs, list):
                self._data[BANKED_TAIL_REPAIR_KEY] = False
                return summary
            is_dishwasher = device_type == DEVICE_TYPE_DISHWASHER
            touched: set[str] = set()
            # Memoised per profile, and that is correctness as well as cost.
            # `profile_terminal_quiet_seconds` runs
            # `compute_profile_terminal_signature`, which decompresses and scans
            # every evidence cycle of the profile - quadratic over the loop, on
            # the event loop, with every stored long dishwasher trace (unbounded
            # since 0.5.8). Worse, calling it per cycle makes the result ORDER
            # DEPENDENT: a cycle repaired earlier in this loop has a trimmed
            # trace and an appended terminal sample, so later calls measure a
            # history this very loop has been rewriting. One value per profile,
            # taken from the pre-repair history, removes both.
            quiet_by_profile: dict[str, float | None] = {}
            # The shortest length the USER has vouched for, per profile: a
            # corrected `manual_duration`, a recorder capture, or a pinned golden
            # cycle. A dishwasher repair never cuts below 0.9 x that. The terminal
            # quiet statistic can be wrong in exactly the direction that destroys
            # data: on a machine whose drying runs ~113 min silent before the
            # pump-out, three of the four cycles it was measured on had been closed
            # early by Smart Termination, so it read 649 s and the repair cut three
            # ECO cycles from ~235 min to ~121 min - irreversibly, the trace past the
            # cut is deleted - while the user's own correction of a sibling said
            # 234 min. Taken from the pre-repair history, like `quiet_by_profile`.
            trusted_min = _trusted_min_by_profile(cycles)
            for cycle in cycles:
                if not isinstance(cycle, dict):
                    continue
                summary["examined"] += 1
                # A cycle the user trimmed by hand is theirs, like `manual_duration`
                # below - the trim deletes `manual_duration`, so that exemption no
                # longer covers it and the repair re-cut user trims.
                _meta = cycle.get("meta")
                if isinstance(_meta, dict) and (_meta.get("edited") or _meta.get("trim")):
                    continue
                # Smart Termination is where the confirmation delay was banked
                # (item 297). `user_stop` also
                # finishes with `keep_tail=True` but DELIBERATELY uncapped - "User
                # implies Done Now" - so repairing it would truncate a tail the
                # user asked to keep, and rewrite the profile statistics with it.
                # A cycle with no recorded reason is left alone too: it cannot be
                # shown to have been Smart-terminated, and a one-time upgrade
                # rewrite must never guess about history it cannot verify. This
                # also matches what was measured (item 297): smart-terminated
                # cycles banked a median 12.6 min, every other path ~0.
                #
                # But it is not the only path that passes a `tail_cap`: a
                # dishwasher's fallback-timeout finishes keep their tail too
                # (`keep_tail = device_type == "dishwasher"`, same `_keep_tail_cap`),
                # so on a dishwasher they are in scope as well
                # (#424): the Samsung in that report banked 10.3 min on a timeout
                # finish exactly the way the Beko did on its smart ones. Every
                # other type's timeout snaps back to the last activity, so there
                # is nothing to repair there.
                _reason = cycle.get("termination_reason")
                if _reason != TerminationReason.SMART and not (
                    is_dishwasher and _reason == TerminationReason.TIMEOUT
                ):
                    continue
                # A corrected duration is the same kind of statement `user_stop`
                # is, and gets the same exemption. `manual_duration` is what the
                # user answered when asked how long the cycle really ran, and
                # `_rebuild_envelope_sync` prefers it over the stored duration
                # (`final_dur = float(man_dur) if man_dur else authoritative_dur`),
                # as does the no-envelope fallback in `async_rebuild_envelope`.
                # The correction path writes BOTH fields, so `old_duration` here
                # IS the corrected value - meaning the repair can only fire on a
                # cycle the user made LONGER than its last activity, which is
                # precisely the case it must not touch. Repairing it would trim
                # the trace and rewrite `end_time` while the envelope carried on
                # reading `manual_duration`: all of the cost, none of the effect.
                if cycle.get("manual_duration"):
                    continue
                try:
                    points = decompress_power_data(cycle)
                except Exception:  # noqa: BLE001 - a bad trace is not repairable
                    continue
                if not points or len(points) < 2:
                    continue
                last_active = None
                for offset, power in reversed(points):
                    if power > stop_threshold_w:
                        last_active = offset
                        break
                if last_active is None:
                    continue  # never rose above the threshold; not ours to judge
                allowance = 0.0
                if is_dishwasher:
                    pname = str(cycle.get("profile_name") or "")
                    if pname not in quiet_by_profile:
                        quiet_by_profile[pname] = self.profile_terminal_quiet_seconds(
                            pname
                        )
                    quiet = quiet_by_profile[pname]
                    if quiet is None:
                        continue  # no trustworthy measurement -> leave it alone
                    allowance = min(float(quiet), TERMINAL_QUIET_CAP_S)
                    # ...unless `last_active` IS the terminal pump-out, in which
                    # case the drying already happened BEFORE it and adding the
                    # allowance on top counts the same quiet twice.
                    # `quiet_before_s` is measured as the quiet *preceding* the
                    # terminal event (`compute_profile_terminal_signature`), so
                    # a cycle whose final above-threshold sample is that event
                    # needs no allowance at all - which is exactly what
                    # `CycleDetector._keep_tail_cap` does with `_end_spike_seen`.
                    # The repair has no live detector state, so it asks the
                    # trace the same question: is there already a quiet run of
                    # comparable length immediately before `last_active`?
                    # Double-counting here shrinks the reclaim below
                    # BANKED_TAIL_REPAIR_MIN_S and leaves the banked tail in
                    # place, so the bug hides itself.
                    if _terminal_quiet_seen(
                        points,
                        last_active,
                        stop_threshold_w,
                        float(quiet),
                        TERMINAL_EVENT_PEAK_FRAC,
                    ):
                        allowance = 0.0
                        # The terminal event may sit below the stop threshold,
                        # after `last_active`; keep it (register item 384).
                        last_active = _terminal_event_end(
                            points, last_active, TERMINAL_EVENT_PEAK_FRAC
                        )
                new_duration = last_active + allowance
                if is_dishwasher:
                    _floor = trusted_min.get(str(cycle.get("profile_name") or ""))
                    if _floor:
                        new_duration = max(new_duration, TRUSTED_LENGTH_FLOOR_FRAC * _floor)
                try:
                    old_duration = float(cycle.get("duration") or 0.0)
                except (TypeError, ValueError, OverflowError):
                    continue
                if old_duration - new_duration < BANKED_TAIL_REPAIR_MIN_S:
                    continue
                # One malformed row is skipped, not allowed to abort the pass: an
                # abort left every cycle before it repaired, every one after it
                # not, and the pending key set, so each restart stopped on the
                # same row (register item 384).
                try:
                    self._apply_repaired_duration(cycle, new_duration)
                except Exception:  # noqa: BLE001
                    self._logger.debug(
                        "Banked-tail repair: skipped cycle %s", cycle.get("id"), exc_info=True
                    )
                    continue
                summary["repaired"] += 1
                summary["reclaimed_s"] += old_duration - new_duration
                name = cycle.get("profile_name")
                if isinstance(name, str) and name:
                    touched.add(name)

            self._data[BANKED_TAIL_REPAIR_KEY] = False
            if summary["repaired"]:
                # avg_duration and the envelope are both derived from the cycles we
                # just rewrote, so they have to be rebuilt or the repair fixes the
                # history and leaves the number everything READS still inflated.
                for name in touched:
                    with contextlib.suppress(Exception):
                        await self.async_rebuild_envelope(name)
            await self.async_save()
        except Exception as exc:  # noqa: BLE001 - never cost the user their history
            self._logger.warning("Banked-tail repair aborted: %s", exc)
        return summary

    def _apply_repaired_duration(self, cycle: dict[str, Any], new_duration: float) -> None:
        """Trim one cycle to ``new_duration`` seconds, trace included.

        Drops this cycle's ``_cached_sample_segments`` entries, exactly as
        ``trim_cycle_power_data`` does after its own rewrite. The cache is keyed
        by ``(cycle_id, dt)`` and the id does not change here, so without this a
        match that ran before the repair keeps serving the pre-repair trace as
        ``sample_power`` - and since the repair rebuilds ``avg_duration`` from
        the shortened cycles, the template and its duration would describe
        different traces until the next restart.
        """
        cycle_id = str(cycle.get("id") or "")
        if cycle_id:
            self._drop_cached_sample_segments(cycle_id)
        start_raw = cycle.get("start_time")
        start_dt = _parse_start_dt(start_raw) if start_raw else None
        if start_dt is not None:
            cycle["end_time"] = (
                start_dt + timedelta(seconds=float(new_duration))
            ).isoformat()
        raw = cycle.get("power_data")
        if isinstance(raw, list) and raw and isinstance(raw[0], (list, tuple)):
            kept = [
                pt
                for pt in raw
                if isinstance(pt, (list, tuple))
                and len(pt) >= 2
                and _safe_offset(pt[0]) is not None
                and _safe_offset(pt[0]) <= new_duration + 1e-6
            ]
            # Never leave a cycle without a curve: a trace that cannot be trimmed
            # sensibly keeps its samples and only the duration is corrected.
            if len(kept) >= 2:
                invented: list[float] = []
                # A dishwasher's allowance extends `new_duration` past the last
                # ACTIVE sample, and a change-only plug reports nothing during
                # passive drying - so without a terminal point the trace ends
                # before the duration. `_reprocess_all_data_sync` treats that gap
                # as drift and snaps duration/end_time back down to the trace
                # (tolerance `max(5, 2 * sampling_interval)`, against an allowance
                # of up to TERMINAL_QUIET_CAP_S), which would silently undo the
                # measured drying this repair exists to keep. Same contract as
                # `CycleDetector._finish_cycle`: the trace covers the duration.
                last_off = _safe_offset(kept[-1][0])
                if last_off is not None and last_off < float(new_duration) - 1e-6:
                    # The terminal point must not carry ACTIVE power. When no raw
                    # sample falls between the last active sample and
                    # `new_duration` - a change-only plug reporting the drop late,
                    # which is the very population this repair exists for -
                    # `kept[-1]` IS that active sample, and copying its power makes
                    # interpolation read the whole drying allowance (up to
                    # TERMINAL_QUIET_CAP_S) as full draw. That lands in `signature`
                    # below, in the rebuilt envelope, and in every conformance and
                    # artifact check taken against it. `last_active` is the LAST
                    # sample above `stop_threshold_w`, so every raw sample past
                    # `new_duration` is quiet by construction: the first of them is
                    # a real observation of the level this point should carry. Fall
                    # back to `kept[-1]` only when the trace ends here.
                    terminal_p = kept[-1][1]
                    for pt in raw:
                        if not (isinstance(pt, (list, tuple)) and len(pt) >= 2):
                            continue
                        off = _safe_offset(pt[0])
                        if off is None or off <= float(new_duration) + 1e-6:
                            continue
                        # `_safe_offset` is a finite-float coercion, and this row
                        # was only ever vetted on its offset: a hand-edited power
                        # must not replace a usable fallback, nor reach the signature
                        # recompute below and abort the whole repair.
                        quiet_p = _safe_offset(pt[1])
                        if quiet_p is not None:
                            terminal_p = quiet_p
                        break
                    kept.append([round(float(new_duration), 1), terminal_p])
                    invented.append(round(float(new_duration), 1))
                cycle["power_data"] = kept
                # Same offsets (no re-base); the terminal point is not a report.
                remap_synthetic_offsets(cycle, lambda o: o, invented)
                # The signature is derived from the trace, so it has to be rebuilt
                # from the kept samples - exactly as the sibling trim and the merge
                # path already do. Left stale it would describe a duration and a
                # power distribution taken from samples this cycle no longer has,
                # and it feeds candidate rejection.
                try:
                    ts_arr = np.asarray([float(pt[0]) for pt in kept], dtype=float)
                    p_arr = np.asarray([float(pt[1]) for pt in kept], dtype=float)
                    cycle["signature"] = dataclasses.asdict(
                        compute_signature(ts_arr, p_arr)
                    )
                except Exception:  # pylint: disable=broad-exception-caught
                    # A stale signature beats an abandoned repair: the duration
                    # correction is the point, and this is a derived statistic.
                    self._logger.debug(
                        "Banked-tail repair: signature recompute failed for cycle %s",
                        cycle.get("id"),
                        exc_info=True,
                    )
        # Last, so a row that fails above keeps its old duration with its old trace
        # rather than a cut duration over an uncut one (register item 384).
        cycle["duration"] = round(float(new_duration), 3)

    def _apply_backfill_tail_cut(
        self, cycle: CycleDict, new_duration: float, *, stop_w: Any = None
    ) -> None:
        """Cut a history-imported cycle's end wait at ``new_duration`` seconds (#518).

        :meth:`_apply_repaired_duration` does the trim; this re-integrates
        ``energy_wh`` from the kept trace (a backfill cycle has no meter figure, and
        its stored energy was integrated over the wait) and stamps
        ``meta["tail_cut_s"]``, the seconds removed, so the cut never runs twice on
        one cycle. Shared by the import (``ws_api``) and the label-time cut.

        The readings it removes are kept (register item 618), with the length and
        end the cycle had and the stop threshold the cut was judged at (``stop_w``,
        else the store's): a pass at another stop threshold puts them back
        (:meth:`_restore_backfill_tail`) and cuts again from the full trace. A cut
        that could not be undone exactly keeps nothing and is final, as before.
        """
        old_duration = float(cycle.get("duration") or 0.0)
        old_end = cycle.get("end_time")
        before = cycle.get("power_data")
        # Which removed rows were keepalives goes with them, or a restore would
        # put them back as real reports (review of PR #529). None: unknown.
        syn_before = cycle.get(SYNTHETIC_OFFSETS_KEY)
        syn_before = list(syn_before) if isinstance(syn_before, list) else None
        self._apply_repaired_duration(cycle, new_duration)
        points = decompress_power_data(cycle)
        if len(points) > 1:
            ts = np.asarray([t for t, _ in points], dtype=float)
            power = np.asarray([p for _, p in points], dtype=float)
            cycle["energy_wh"] = round(integrate_cycle_wh(ts, power), 3)
        meta = cycle.get("meta")
        if not isinstance(meta, dict):
            meta = cycle["meta"] = {}
        meta["tail_cut_s"] = round(max(0.0, old_duration - float(new_duration)), 1)
        kept = self._backfill_kept_tail(
            cycle, before, old_duration, old_end,
            self.stop_threshold_w if stop_w is None else stop_w,
            synthetic_before=syn_before,
        )
        if kept is None:
            cycle.pop(BACKFILL_TAIL_TRACE_KEY, None)
        else:
            cycle[BACKFILL_TAIL_TRACE_KEY] = kept

    @staticmethod
    def _backfill_kept_tail(
        cycle: CycleDict, before: Any, old_duration: float, old_end: Any, stop_w: Any,
        *, synthetic_before: list[Any] | None = None,
    ) -> dict[str, Any] | None:
        """What a tail cut removed from ``cycle``, as :meth:`_restore_backfill_tail`
        reads it, or None when the cut cannot be undone exactly.

        ``points``: the removed rows as stored (every one past the new end);
        ``end_row``: the cut appended a terminal row at the new end
        (:meth:`_apply_repaired_duration`); ``duration`` / ``end_time``: the cycle's
        before the cut; ``cut_s``: its length after; ``stop_w``: the level the cut
        was judged at. None when the trace was not trimmed, a removed row is not a
        clean ``[offset, watts]`` past the cut, or the level is unknown: a restore
        rebuilds the trace exactly or not at all. Never raises.
        """
        try:
            stop = _safe_offset(stop_w)
            after = cycle.get("power_data")
            if (
                stop is None
                or not isinstance(before, list)
                or not isinstance(after, list)
                or after is before
                or not after
            ):
                return None
            cut_s = float(cycle.get("duration") or 0.0)
            before_ids = {id(pt) for pt in before}
            after_ids = {id(pt) for pt in after}
            tail: list[list[Any]] = []
            for pt in before:
                if id(pt) in after_ids:
                    continue
                if not (isinstance(pt, (list, tuple)) and len(pt) >= 2):
                    return None
                off = _safe_offset(pt[0])
                if off is None or _safe_offset(pt[1]) is None or off <= cut_s + 1e-6:
                    return None
                tail.append([pt[0], pt[1]])
            syn_keys = (
                {offset_key(o) for o in synthetic_before}
                if synthetic_before is not None else None
            )
            return {
                "points": tail,
                # The removed rows that were keepalives; None when the cycle did
                # not say (provenance stays unknown through a restore).
                "synthetic": (
                    [pt[0] for pt in tail if offset_key(pt[0]) in syn_keys]
                    if syn_keys is not None else None
                ),
                "end_row": id(after[-1]) not in before_ids,
                "duration": old_duration,
                "end_time": old_end if isinstance(old_end, str) else None,
                "cut_s": cut_s,
                "stop_w": stop,
            }
        except Exception:  # noqa: BLE001 - keeping it is optional, the cut is not
            return None

    def _restore_backfill_tail(self, cycle: CycleDict) -> bool:
        """Undo :meth:`_apply_backfill_tail_cut` on ``cycle`` from its kept tail.

        The kept readings go back after the trace (minus the terminal row the cut
        appended), the length and end become what they were before the cut,
        ``energy_wh`` is re-integrated (``integrate_cycle_wh``) and the signature
        recomputed from the full trace, and the cut stamp and the kept tail are
        cleared, so the cut rule judges the cycle as freshly imported. Only while
        the cycle is exactly what the cut left (its length, its last row): any other
        change means the tail no longer belongs to it, and it is left alone. All or
        nothing; True when restored. Never raises.
        """
        record = cycle.get(BACKFILL_TAIL_TRACE_KEY)
        if not isinstance(record, dict):
            return False
        try:
            points = record.get("points")
            duration = _safe_offset(record.get("duration"))
            cut_s = _safe_offset(record.get("cut_s"))
            current = cycle.get("power_data")
            if (
                not isinstance(points, list)
                or duration is None
                or cut_s is None
                or duration <= cut_s
                or not isinstance(current, list)
                or abs(float(cycle.get("duration") or 0.0) - cut_s) > 1e-6
            ):
                return False
            trace = list(current)
            if record.get("end_row") is True and trace:
                trace.pop()
            if len(trace) < 2 or not all(
                isinstance(pt, (list, tuple)) and len(pt) >= 2 for pt in trace
            ):
                return False
            last = _safe_offset(trace[-1][0])
            if last is None or last > cut_s + 1e-6:
                return False
            tail: list[list[Any]] = []
            for pt in points:
                if not (isinstance(pt, (list, tuple)) and len(pt) >= 2):
                    return False
                off = _safe_offset(pt[0])
                if off is None or _safe_offset(pt[1]) is None or off <= last:
                    return False
                tail.append([pt[0], pt[1]])
            restored = [*trace, *tail]
            ts = np.asarray([float(pt[0]) for pt in restored], dtype=float)
            power = np.asarray([float(pt[1]) for pt in restored], dtype=float)
            signature = dataclasses.asdict(compute_signature(ts, power))
            energy = round(integrate_cycle_wh(ts, power), 3)
        except Exception:  # noqa: BLE001 - a failed restore leaves the cut as it was
            self._logger.debug(
                "Import tail restore: skipped cycle %s", cycle.get("id"), exc_info=True
            )
            return False
        cycle_id = str(cycle.get("id") or "")
        if cycle_id:
            self._drop_cached_sample_segments(cycle_id)
        cycle["power_data"] = restored
        # The tail's keepalive markers come back with it; a tail whose rows were
        # never marked (an older record, an unmarked cycle) leaves the whole
        # cycle unknown rather than reading its keepalives as reports.
        current_syn = cycle.get(SYNTHETIC_OFFSETS_KEY)
        tail_syn = record.get("synthetic")
        if isinstance(current_syn, list) and isinstance(tail_syn, list):
            set_synthetic_offsets(cycle, [*current_syn, *tail_syn])
        elif isinstance(current_syn, list):
            set_synthetic_offsets(cycle, None)
        cycle["signature"] = signature
        cycle["energy_wh"] = energy
        cycle["duration"] = duration
        end_time = record.get("end_time")
        if isinstance(end_time, str) and end_time:
            cycle["end_time"] = end_time
        else:
            cycle.pop("end_time", None)
        meta = cycle.get("meta")
        if isinstance(meta, dict):
            meta.pop("tail_cut_s", None)
        cycle.pop(BACKFILL_TAIL_TRACE_KEY, None)
        return True

    def _restore_backfill_tails_nosave(self, profile_name: str) -> int:
        """Put back the end wait of ``profile_name``'s imports cut at another stop
        threshold (register item 618), so the cut that follows judges each one at
        the current level from its full trace.

        A higher stop threshold can read a standby as the end of activity and cut
        it away, and the cut stamp kept that cut when the threshold was lowered
        again: only Undo import brought the readings back. Only cycles that carry a
        kept tail judged at a level other than the current one, and that the user
        has not trimmed (``meta.edited`` / ``meta.trim``) or given a corrected
        length (``manual_duration``) since: those are the user's statement of where
        the cycle ended. Returns how many were restored; the caller cuts, rebuilds
        and saves. Never raises.
        """
        if self.device_type != DEVICE_TYPE_DISHWASHER or not profile_name:
            return 0
        stop = _safe_offset(self.stop_threshold_w)
        if stop is None:
            return 0
        restored = 0
        for cycle in self.get_backfill_cycles():
            try:
                if not isinstance(cycle, dict) or cycle.get("profile_name") != profile_name:
                    continue
                record = cycle.get(BACKFILL_TAIL_TRACE_KEY)
                if not isinstance(record, dict):
                    continue
                if (
                    cycle.get("termination_reason") != TerminationReason.TIMEOUT
                    or cycle.get("manual_duration")
                ):
                    continue
                meta = cycle.get("meta")
                if (
                    not isinstance(meta, dict)
                    or meta.get("tail_cut_s") is None
                    or meta.get("edited")
                    or meta.get("trim")
                ):
                    continue
                judged = _safe_offset(record.get("stop_w"))
                if judged is None or math.isclose(judged, stop, rel_tol=1e-9, abs_tol=1e-9):
                    continue
                if self._restore_backfill_tail(cycle):
                    restored += 1
            except Exception:  # noqa: BLE001 - one bad row must not stop the rest
                self._logger.debug("Import tail restore: skipped a cycle", exc_info=True)
        if restored:
            self._logger.info(
                "Put back the end wait of %d imported cycle(s) of '%s' to cut them "
                "again at the new stop threshold (%.2f W)",
                restored, profile_name, stop,
            )
        return restored

    def _backfill_tail_candidates(self, profile_name: str) -> list[CycleDict]:
        """``profile_name``'s imported cycles that may still hold their end wait.

        A dishwasher's timeout finish keeps its tail (``keep_tail``), and the
        unmatched history replay has no expected duration to cap it with, so an
        imported one stores the whole ``min_off_gap`` wait (audit PLAYGROUND-07). Not
        a cycle already cut (``meta.tail_cut_s``), trimmed by the user (``meta.edited``
        / ``meta.trim``) or given a corrected length (``manual_duration``): those are
        the user's statement of where it ended. Metadata only, no trace decoding.
        """
        if self.device_type != DEVICE_TYPE_DISHWASHER or not profile_name:
            return []
        out: list[CycleDict] = []
        for cycle in self.get_backfill_cycles():
            if not isinstance(cycle, dict) or cycle.get("profile_name") != profile_name:
                continue
            if cycle.get("termination_reason") != TerminationReason.TIMEOUT:
                continue
            if cycle.get("manual_duration"):
                continue
            meta = cycle.get("meta")
            if isinstance(meta, dict) and (
                meta.get("tail_cut_s") is not None or meta.get("edited") or meta.get("trim")
            ):
                continue
            out.append(cycle)
        return out

    def _backfill_tail_expected_s(
        self, profile_name: str, candidates: list[CycleDict]
    ) -> float | None:
        """The programme length the cut falls back to when no drying span is measured.

        The median length of the profile's evidence cycles that cannot hold an
        uncut import wait - live cycles, references, imports already cut or ended
        another way - and never ``avg_duration``: that mean includes the very waits
        being cut (#518: 8,461 -> 10,193 s), so anchoring on it would keep most of
        each one. None when the profile has no such cycle; the candidates then wait
        for evidence (each rebuild of the profile asks again).
        """
        skip = {id(c) for c in candidates}
        lengths: list[float] = []
        for cycle in self.iter_evidence_cycles():
            if (
                not isinstance(cycle, dict)
                or id(cycle) in skip
                or cycle.get("profile_name") != profile_name
                or cycle.get("status") not in ("completed", "force_stopped")
            ):
                continue
            try:
                length = float(cycle.get("manual_duration") or cycle.get("duration") or 0.0)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(length) and length > 60:
                lengths.append(length)
        return float(statistics.median(lengths)) if lengths else None

    def _cut_backfill_tails_nosave(self, profile_name: str) -> tuple[int, float]:
        """Cut the end wait off ``profile_name``'s imported dishwasher cycles (#518).

        The import cuts a candidate only when it confidently matches an existing
        programme (``history_import.async_import_tail_cuts``), so on a first import,
        with no programme yet, nothing was cut, and once labelled each cycle carried
        its whole ``min_off_gap`` wait into the profile. Here the programme is known
        (the label), so the SAME rule, :func:`history_import.import_tail_cut_s`, is
        applied with its statistics: the measured drying span before the terminal
        pump-out (from the traces, so the waits after it cannot inflate it), the
        user-vouched length floor, and only without a span the length of its other
        cycles (:meth:`_backfill_tail_expected_s`). Shorten-only, at least
        ``BANKED_TAIL_REPAIR_MIN_S``; statistics are read once, before any cut.

        A cycle the rule declines is not stamped, so a later rebuild (more evidence,
        a new stop threshold) can still cut it; a cut one never runs again unless a
        new stop threshold first restores it (:meth:`_restore_backfill_tails_nosave`).
        Returns ``(cycles cut, seconds removed)``; the caller rebuilds and saves.
        Never raises.
        """
        try:
            stop = self.stop_threshold_w
            if stop is None or not math.isfinite(float(stop)):
                return 0, 0.0
            candidates = self._backfill_tail_candidates(profile_name)
            if not candidates:
                return 0, 0.0
            from . import history_import  # pylint: disable=import-outside-toplevel

            config = SimpleNamespace(
                device_type=DEVICE_TYPE_DISHWASHER, stop_threshold_w=float(stop)
            )
            quiet = self.profile_terminal_quiet_seconds(profile_name)
            trusted = self.profile_trusted_min_duration(profile_name)
            expected = (
                self._backfill_tail_expected_s(profile_name, candidates)
                if quiet is None
                else None
            )
            cut = 0
            reclaimed = 0.0
            for cycle in candidates:
                try:
                    view = {
                        "power_data": decompress_power_data(cycle),
                        "duration": cycle.get("duration"),
                        "termination_reason": cycle.get("termination_reason"),
                    }
                    new_duration = history_import.import_tail_cut_s(
                        view, config, quiet, trusted, expected
                    )
                    if new_duration is None:
                        continue
                    old_duration = float(cycle.get("duration") or 0.0)
                    self._apply_backfill_tail_cut(cycle, new_duration)
                except Exception:  # noqa: BLE001 - one bad row must not stop the rest
                    self._logger.debug(
                        "Import tail cut: skipped cycle %s", cycle.get("id"), exc_info=True
                    )
                    continue
                cut += 1
                reclaimed += old_duration - float(new_duration)
            if cut:
                self._logger.info(
                    "Cut the end wait off %d imported cycle(s) of '%s' (%.0f min)",
                    cut, profile_name, reclaimed / 60.0,
                )
            return cut, reclaimed
        except Exception:  # noqa: BLE001 - a cut must never break the rebuild
            self._logger.debug("Import tail cut failed for '%s'", profile_name, exc_info=True)
            return 0, 0.0

    def profile_trusted_min_duration(self, profile_name: str) -> float | None:
        """Shortest user-vouched length of this profile, or None (item 384).

        Element 13 of the live match tuple. Read from ``past_cycles`` and
        ``reference_cycles``, the lists the banked-tail repair takes it from, so
        the live floor and the repair's floor are the same number. Never raises.
        """
        try:
            past = self._data.get("past_cycles")
            refs = self._data.get("reference_cycles")
            cycles = [
                c for c in (
                    *(past if isinstance(past, list) else []),
                    *(refs if isinstance(refs, list) else []),
                )
                if isinstance(c, dict) and c.get("profile_name") == profile_name
            ]
            return _trusted_min_by_profile(cycles).get(profile_name)
        except Exception:  # noqa: BLE001 - a statistic must never break matching
            return None

    def profile_terminal_quiet_seconds(self, profile_name: str) -> float | None:
        """How long this programme is measured to stay quiet after its last real
        activity, in seconds, or None when it has not been measured (register item 297).

        Bounds how much post-activity time Smart Termination may bank into a
        stored cycle. The number that bound used to use was the profile's own
        ``avg_duration``, which is the mean of those same stored durations - so a
        banked tail raised the average, the higher average allowed a longer tail,
        and the cycle's reported end drifted later every run. Measured over 375
        cycles from 16 devices, smart-terminated cycles banked a median 12.6 min
        (washing machines 22.7 min) against ~0 for every other termination path,
        and the profiles carried a mean +5.3% duration inflation as a result.

        Taken from :meth:`compute_profile_terminal_signature`'s ``quiet_before_s``,
        the median quiet span measured between a cycle's last activity and its
        terminal event. That statistic is derived from the trace, not from the
        stored duration, so it cannot be inflated by the tail it bounds - which is
        the whole point of using it here.

        Returns None (meaning "no opinion, keep the previous behaviour") when the
        profile has too few cycles to measure or has never shown a quiet phase.
        Never raises: this feeds a live match tuple.
        """
        try:
            # Cached on an evidence fingerprint. `compute_profile_terminal_signature`
            # decompresses and scans every evidence cycle of the profile, and this
            # runs on the EVENT LOOP: it is element 11 of the live match tuple, so
            # a match tick pays for it. Measured on the worst export in
            # `cycle_data/` (20 cycles, 24172 samples) it is 0.77 ms, but at 200
            # long dishwasher traces it is **91 ms** (and history is unbounded since
            # 0.5.8),
            # which is a visible stall however rare the tick. The repair loop
            # already memoises this per run for the same reason plus determinism.
            #
            # The fingerprint is deliberately not just a count: the banked-tail
            # repair and `trim_cycle_power_data` rewrite a cycle's trace and
            # duration IN PLACE, leaving the count and the last id untouched, and
            # a stale span here would bound `_keep_tail_cap` against a trace that
            # no longer exists. Summed durations move whenever either of those
            # runs, and membership changes move the count and the last id.
            cache = getattr(self, "_terminal_quiet_cache", None)
            if cache is None:
                cache = self._terminal_quiet_cache = {}
            fingerprint = self._terminal_quiet_fingerprint(profile_name)
            hit = cache.get(profile_name)
            if hit is not None and hit[0] == fingerprint:
                return hit[1]

            def _remember(val: float | None) -> float | None:
                cache[profile_name] = (fingerprint, val)
                return val

            sig = self.compute_profile_terminal_signature(profile_name)
            if not sig:
                return _remember(None)
            quiet = sig.get("quiet_before_s")
            if quiet is None:
                return _remember(None)
            # Only report a span the profile has shown CONSISTENTLY. The
            # signature's own docstring warns that the event's presence is
            # informative and its absence is not, and the corpus bears that out:
            # across 20 real profiles the two dishwashers measured their quiet
            # phase in 20/20 and 17/17 cycles, while washing machines produced
            # values from a SINGLE cycle out of 4-10 - one of them 2400 s, which
            # as an allowance would have banked 40 min, worse than the bug. A
            # median over one observation is not a measurement.
            seen = int(sig.get("seen_in") or 0)
            consistency = float(sig.get("consistency") or 0.0)
            if seen < TERMINAL_QUIET_MIN_OBSERVATIONS:
                return _remember(None)
            if consistency < TERMINAL_QUIET_MIN_CONSISTENCY:
                return _remember(None)
            value = float(quiet)
            if not math.isfinite(value) or value < 0:
                return _remember(None)
            return _remember(value)
        except Exception:  # noqa: BLE001 - a statistic must never break matching
            # Deliberately NOT cached: a failure is not a measurement, and
            # remembering one would pin "no opinion" until the evidence changes.
            return None

    def profile_pauses_below(
        self, profile_name: str, stop_threshold_w: float
    ) -> bool | None:
        """Has this programme ever paused below ``stop_threshold_w`` mid-cycle? (#424)

        True when at least one of its traced evidence cycles holds a run below the
        threshold lasting ``SMART_TERM_PREFIX_MIN_PAUSE_S`` that power later
        RESUMED from - a soak, a passive drying phase, anything the end gates could
        mistake for an end. False when it has traced evidence and none of it ever
        did. None when there is no traced evidence: no opinion.

        Read by the #288 prefix-landscape term (``_match_prefix_ambiguity``, now
        the anti-crease finalize's guard only). A longer candidate that has never
        paused below this threshold cannot be the programme a quiet below it
        belongs to. Measured on #424's second reporter, when the term still gated
        Smart Termination: a dishwasher whose programmes never drop below 1.44 W
        until it switches itself off had every cycle blocked by a three-hour
        programme sharing its first hour, and ended on a one-hour fallback.

        Any single pause keeps the guard (the strictest reading, and the one the
        measurement used); see ``signal_processing.has_resumed_pause`` for how a
        pause is timed. Cached on the evidence fingerprint and the threshold.
        Never raises.
        """
        try:
            stop = float(stop_threshold_w)
            if not math.isfinite(stop) or stop <= 0:
                return None
            cache = getattr(self, "_pause_cache", None)
            if cache is None:
                cache = self._pause_cache = {}
            key = (profile_name, round(stop, 4))
            fingerprint = self._terminal_quiet_fingerprint(profile_name)
            hit = cache.get(key)
            if hit is not None and hit[0] == fingerprint:
                return hit[1]
            traced = 0
            seen = False
            for cycle in self.iter_evidence_cycles():
                if cycle.get("profile_name") != profile_name or not cycle.get("power_data"):
                    continue
                summary = self._trace_summary(cycle, stop)
                if summary.n < 2:
                    continue
                traced += 1
                # `has_resumed_pause` on the trace: its longest resumed pause.
                if summary.longest_pause(stop) >= SMART_TERM_PREFIX_MIN_PAUSE_S:
                    seen = True
                    break
            value: bool | None = seen if traced else None
            cache[key] = (fingerprint, value)
            return value
        except Exception:  # noqa: BLE001 - a statistic must never break matching
            return None

    def profile_pause_catalogue(
        self, profile_name: str, stop_threshold_w: float
    ) -> tuple[int, tuple[tuple[float, float], ...]] | None:
        """``(traced cycles, pauses)`` for the hazard end gate (audit DETECT-16).

        The below-``stop_threshold_w`` pauses that power later resumed from, as
        ``(start_fraction, seconds)``, across the profile's traced evidence cycles,
        reduced to their :func:`_pause_frontier`. The detector asks "has this
        programme ever paused this long from this far in?" and waits only that
        long; it also reads the longest pause at all (the dishwasher release floor,
        an orphaned pause's wait) and the near-stop ceiling's catalogue for the
        stall display, and the frontier answers each of these exactly as the full
        list did. Register item 601: the full list held every pause (122k pairs at
        1000 washer cycles), which the detector scanned on every ENDING reading and
        wrote into the active snapshot every 60 s. None without traced evidence.
        Cached on the evidence fingerprint and the threshold; never raises.
        """
        try:
            stop = float(stop_threshold_w)
            if not math.isfinite(stop) or stop <= 0:
                return None
            cache = getattr(self, "_pause_catalogue_cache", None)
            if cache is None:
                cache = self._pause_catalogue_cache = {}
            key = (profile_name, round(stop, 4))
            fingerprint = self._terminal_quiet_fingerprint(profile_name)
            hit = cache.get(key)
            if hit is not None and hit[0] == fingerprint:
                return hit[1]
            traced = 0
            pauses: list[tuple[float, float]] = []
            for cycle in self.iter_evidence_cycles():
                if cycle.get("profile_name") != profile_name or not cycle.get("power_data"):
                    continue
                summary = self._trace_summary(cycle, stop)
                if summary.n < 10:
                    continue
                traced += 1
                pauses.extend(summary.pause_pairs(stop))  # each trace's frontier
            value = (traced, _pause_frontier(pauses)) if traced else None
            cache[key] = (fingerprint, value)
            return value
        except Exception:  # noqa: BLE001 - a statistic must never break matching
            return None

    def device_pause_catalogue(
        self, stop_threshold_w: float
    ) -> tuple[int, tuple[tuple[float, float], ...]] | None:
        """:meth:`profile_pause_catalogue` pooled over every labelled traced evidence
        cycle of this device, reduced to its :func:`_pause_frontier`.

        The hazard end gate's evidence for a programme with too few traced runs of
        its own: "has this machine ever paused this long from this far into a
        programme?". Cached on the device's evidence fingerprint and the
        threshold; never raises.
        """
        try:
            stop = float(stop_threshold_w)
            if not math.isfinite(stop) or stop <= 0:
                return None
            cache = getattr(self, "_device_pause_cache", None)
            if cache is None:
                cache = self._device_pause_cache = {}
            key = round(stop, 4)
            labelled = [
                c for c in self.iter_evidence_cycles()
                if isinstance(c, dict) and c.get("profile_name")
            ]
            total = 0.0
            for cycle in labelled:
                try:
                    total += float(cycle.get("duration") or 0.0)
                except (TypeError, ValueError, OverflowError):
                    continue
            fingerprint = (
                len(labelled), str(labelled[-1].get("id") or "") if labelled else "",
                int(total),
            )
            hit = cache.get(key)
            if hit is not None and hit[0] == fingerprint:
                return hit[1]
            # Per cycle too, so a new cycle costs one trace summary, not the store's
            # (this runs on the event loop, in ENDING).
            per_cycle = getattr(self, "_cycle_pause_cache", {}).get(key, {})
            kept: dict[tuple[str, int, str], Any] = {}
            traced = 0
            pauses: list[tuple[float, float]] = []
            for cycle in labelled:
                raw = cycle.get("power_data")
                if not raw:
                    continue
                ckey = (str(cycle.get("id") or ""),
                        len(raw) if hasattr(raw, "__len__") else 0,
                        str(cycle.get("duration") or ""))
                got = per_cycle.get(ckey)
                if got is None:
                    # Each cycle's own frontier: a pause another pause of its cycle
                    # dominates is dominated in the pool too, so the pooled frontier
                    # is the same, sorted over a handful per cycle instead of every
                    # pause of the device (44k at 375 washer cycles: 150 ms here).
                    summary = self._trace_summary(cycle, stop)
                    got = (summary.n >= 10,
                           _pause_frontier(summary.pause_pairs(stop)) if summary.n >= 10 else ())
                if ckey[0]:
                    kept[ckey] = got
                if got[0]:
                    traced += 1
                    pauses.extend(got[1])
            if not hasattr(self, "_cycle_pause_cache"):
                self._cycle_pause_cache = {}
            self._cycle_pause_cache[key] = kept
            value = (traced, _pause_frontier(pauses)) if traced else None
            cache[key] = (fingerprint, value)
            return value
        except Exception:  # noqa: BLE001 - a statistic must never break matching
            return None

    def hazard_pause_catalogue(
        self,
        profile_name: str | None,
        expected_duration: Any,
        ambiguous: bool,
        contenders: Any,
        stop_threshold_w: float,
    ) -> tuple[int, tuple[tuple[float, float], ...]] | None:
        """Match element 16: the hazard end gate's evidence where the matched
        profile's own catalogue (element 14) cannot serve, else None.

        Element 14 serves an unambiguous match with END_GATE_HAZARD_MIN_CYCLES
        traced cycles. For the rest:

        * an ambiguous match: the catalogues of every contender (``contenders``,
          :func:`_ambiguity_contenders`, plus the matched profile itself), each
          rescaled onto ``expected_duration`` (the detector places the quiet as a
          fraction of it), so a pause qualifies wherever ANY of the programmes the
          match is torn between could still be soaking. Counted as the fewest
          traced cycles among them; None when the ambiguity has no contender set.
        * a programme (or contender) with fewer traced cycles: the device's pooled
          catalogue (:meth:`device_pause_catalogue`) instead of its own.

        None as soon as any programme in the set has no usable evidence: the gate
        then waits as it always did. Never raises.
        """
        try:
            if not profile_name:
                return None
            ref = float(expected_duration or 0.0)
            stop = float(stop_threshold_w)
            if not (math.isfinite(ref) and ref > 0 and math.isfinite(stop) and stop > 0):
                return None
            if ambiguous:
                if not contenders:
                    return None
                members = {str(n): float(d) for n, d in contenders}
                members[str(profile_name)] = ref
            else:
                own = self.profile_pause_catalogue(profile_name, stop)
                if own is not None and own[0] >= END_GATE_HAZARD_MIN_CYCLES:
                    return None
                members = {str(profile_name): ref}
            traced: int | None = None
            pauses: list[tuple[float, float]] = []
            for name, expected in members.items():
                if not (math.isfinite(expected) and expected > 0):
                    return None
                cat = self.profile_pause_catalogue(name, stop)
                if cat is None or cat[0] < END_GATE_HAZARD_MIN_CYCLES:
                    cat = self.device_pause_catalogue(stop)
                if cat is None or cat[0] < END_GATE_HAZARD_MIN_CYCLES:
                    return None
                traced = cat[0] if traced is None else min(traced, cat[0])
                scale = expected / ref
                pauses.extend((f * scale, d) for f, d in cat[1])
            if traced is None:
                return None
            return (traced, _pause_frontier(pauses))
        except Exception:  # noqa: BLE001 - a statistic must never break matching
            return None

    def set_trace_summary_levels(self, levels: Any) -> bool:
        """The stop levels every trace summary carries its pauses at (the manager's
        stop threshold and near-stop ceiling); True when they changed.

        A statistic asked at another level (a Playground what-if) still gets it, by
        decompressing that trace once for the level, wherever it runs.
        """
        new = tuple(sorted({float(v) for v in levels if math.isfinite(float(v))}))
        old = self.__dict__.get("_trace_summary_levels", ())
        self._trace_summary_levels = new
        return new != old

    def _trace_summary(self, cycle: CycleDict, level: float | None = None) -> _TraceSummary:
        """The summary of ``cycle``'s trace, with its pauses at ``level`` if given.

        Read from the cache when :meth:`async_warm_trace_summaries` (or an earlier
        read) computed it for this very ``power_data`` object; computed here
        otherwise, which is the decompression every statistic used to do inline.
        Callable from an executor (the Playground, the panel's statistics): cache
        writes are single dict assignments. Raises what decompression raises.
        """
        cache: dict[int, _TraceSummary] = self.__dict__.setdefault("_trace_summaries", {})
        raw = cycle.get("power_data")
        start = cycle.get("start_time")
        hit = cache.get(id(raw))
        if hit is not None and hit.valid_for(raw, start):
            if level is not None and level not in hit.pauses:
                hit.pauses[level] = _resumed_pauses_at(_trace_points(raw, start), level)
            return hit
        levels = set(self.__dict__.get("_trace_summary_levels", ()))
        if level is not None:
            levels.add(level)
        summary = _summarise_trace(raw, start, levels)
        cache[id(raw)] = summary
        return summary

    def _missing_trace_summaries(self, profiles: Any = None) -> list[tuple[Any, Any]]:
        """``(raw, start)`` of every labelled evidence trace (of ``profiles``, if
        given) without a current summary at every pinned level. O(cycles), no
        decompression."""
        # Runs on every match tick, so the validity test is inlined (valid_for).
        cache: dict[int, _TraceSummary] = self.__dict__.setdefault("_trace_summaries", {})
        levels = self.__dict__.get("_trace_summary_levels", ())
        names = None if profiles is None else {p for p in profiles if p}
        out: list[tuple[Any, Any]] = []
        queued: set[int] = set()
        for cycle in self.iter_evidence_cycles():
            if not isinstance(cycle, dict):
                continue
            name = cycle.get("profile_name")
            if not name or (names is not None and name not in names):
                continue
            raw = cycle.get("power_data")
            if not raw:
                continue
            key = id(raw)
            hit = cache.get(key)
            start = cycle.get("start_time")
            if (
                hit is not None
                and hit.raw is raw
                and hit.n_raw == (len(raw) if isinstance(raw, list) else -1)
                and hit.start == start
            ):
                pauses = hit.pauses
                for level in levels:
                    if level not in pauses:
                        break
                else:
                    continue
            if key in queued:
                continue
            queued.add(key)
            out.append((raw, start))
        return out

    async def async_warm_trace_summaries(self, profiles: Any = None) -> int:
        """Compute the missing trace summaries in the executor; how many.

        Run where a profile's traces change (every envelope rebuild: cycle end,
        label, delete, trim, merge, split, import, migrations), at setup and on a
        stop-threshold change, and by the live match tick before it reads the
        statistics, so the first tick after a new cycle aggregates summaries instead
        of decompressing every cycle of the profile on the event loop. A no-op that
        never yields when nothing is missing. Never raises.
        """
        try:
            todo = self._missing_trace_summaries(profiles)
            if not todo:
                return 0
            levels = tuple(self.__dict__.get("_trace_summary_levels", ()))
            built = await self.hass.async_add_executor_job(_summarise_traces, todo, levels)
            if not isinstance(built, list):
                return 0
            cache: dict[int, _TraceSummary] = self.__dict__.setdefault(
                "_trace_summaries", {}
            )
            count = 0
            for summary in built:
                if isinstance(summary, _TraceSummary):
                    cache[id(summary.raw)] = summary
                    count += 1
            self._prune_trace_summaries()
            return count
        except Exception:  # noqa: BLE001 - a cache fill must never break its caller
            self._logger.debug("Trace summary warm-up failed", exc_info=True)
            return 0

    def _prune_trace_summaries(self) -> None:
        """Drop summaries of traces no stored cycle holds any more (each pins its
        trace's memory). Rebuilt and swapped, never mutated mid-iteration."""
        cache: dict[int, _TraceSummary] = self.__dict__.get("_trace_summaries") or {}
        live = [c.get("power_data") for c in self.iter_stored_cycles() if isinstance(c, dict)]
        if len(cache) <= len(live) + 64:
            return
        kept: dict[int, _TraceSummary] = {}
        for raw in live:
            hit = cache.get(id(raw))
            if hit is not None and hit.raw is raw:
                kept[id(raw)] = hit
        self._trace_summaries = kept

    def _terminal_quiet_fingerprint(self, profile_name: str) -> tuple[int, str, int, int]:
        """Cheap stand-in for "has this profile's evidence changed?".

        Ids and durations only, no trace decompression, so it costs microseconds
        against the tens of milliseconds it guards. See the caller for why the
        summed duration is in here and a bare count is not enough. The status
        generation too: its readers keep only completed cycles, and a label can
        promote one in place (register item 727a).
        """
        count = 0
        last_id = ""
        total = 0.0
        for cycle in self.iter_evidence_cycles():
            if not isinstance(cycle, dict) or cycle.get("profile_name") != profile_name:
                continue
            count += 1
            last_id = str(cycle.get("id") or "")
            try:
                total += float(cycle.get("duration") or 0.0)
            except (TypeError, ValueError, OverflowError):
                continue
        return (count, last_id, int(total), self.status_generation)

    def profile_terminal_high_block(
        self,
        profile_name: str,
        threshold_w: float,
    ) -> tuple[float, float, float] | None:
        """Position and length of the LAST contiguous run above ``threshold_w`` in a
        profile's own trace: ``(start_frac, seconds, start_offset_s)``, or None (#399).

        ``start_frac`` is where that run begins as a fraction of the profile's
        quiet-trimmed span, and answers only one question: is this block *terminal*
        (``ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC``)? ``start_offset_s`` is the same
        position in ABSOLUTE seconds from the start of the trace, and is what the
        detector scans from. This is what tells the anti-crease finalise that a
        programme ends with a spin, and roughly how long that spin runs, so it can
        wait for the live counterpart instead of closing the wash seconds before it.

        The two are deliberately on different bases, because they answer different
        questions and the caller has no denominator that fits both (register item
        196). The fraction MUST divide by the trimmed span, or a capture's idle tail
        pushes a genuine terminal spin under the gate and disarms the guard (see the
        trim comment below). The scan offset must NOT be reconstructed from it as
        ``start_frac x expected``, because ``expected`` is the profile's
        ``avg_duration``, which tracks the UNTRIMMED span - measured over 152 real
        washer/dryer cycles a recorded ``duration`` sits at relative error 0.0000
        (median) from the full span versus 0.0274 from the trimmed one. Multiplying
        a trimmed-basis fraction by an untrimmed-basis duration produced a
        systematically LATE offset (median +180 s, max +1731 s over 13 real armed
        profiles), so the run's own spin fell before the scan window and was never
        counted: over 36 real armed profile/cycle pairs the product recognised the
        spin 3 times, the absolute offset 14. Returning the offset removes the
        denominator from the question entirely.

        Reads the envelope's ``max`` band first - a spin recorded by ANY member is
        a spin this programme can have - and falls back to the sample cycle's raw
        trace, because a thinly-trained profile (one labelled cycle, so no envelope)
        is still a match candidate and would otherwise get no guard at all. Pure
        statistics, never raises; same contract as ``profile_tail_power``.

        **The band decides only whether the guard arms (register item 207).** Its
        members are DTW-warped onto the reference before the pointwise max, so its
        terminal block starts later than the spins of the cycles that formed it
        (8372 s against eight own spins at 7490-8168 s); a run whose spin lands
        before that never earned ``seen`` and the finalise waited out the 1.25x
        cap. Once armed, the scan position is the earliest of the members' own
        terminal spins and the length the shortest of them, each capped at the
        band's value, so the change can only shorten a hold. Members never arm a
        profile the band leaves unarmed.

        **They can disarm it (register item 480).** The band is a pointwise max, so
        one member whose spin crossed the level arms the programme for every run,
        and a washer's spin straddles 400 W: 8 of the 14 runs held to the cap on the
        corpus spun at 331-394 W and could never earn the release. Fewer than
        ``ANTI_CREASE_SPIN_ARM_MIN_SHARE`` of the completed traced members with a
        terminal block of their own (out of at least
        ``ANTI_CREASE_SPIN_ARM_MIN_MEMBERS``) returns None.
        """
        try:
            level = float(threshold_w)
            if not (level > 0):
                return None

            curves = self._envelope_time_power(self.get_envelope(profile_name), "max")
            if not curves or len(curves[0]) < 2:
                profile = self.get_profiles().get(profile_name)
                if not isinstance(profile, dict):
                    return None
                sample_id = profile.get("sample_cycle_id")
                if not sample_id:
                    return None
                cycle, _ = self.find_stored_cycle(str(sample_id))
                if not cycle:
                    return None
                # Through decompress_power_data, not raw power_data: a legacy cycle
                # stores (iso_string, power) pairs (see profile_tail_power).
                points = decompress_power_data(cycle)
                if len(points) < 2:
                    return None
                times = [float(pt[0]) for pt in points]
                powers = [float(pt[1]) for pt in points]
            else:
                times, powers = curves
            block = _last_high_block(list(times), list(powers), level)
            if block is None or block[0] < ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC:
                return block  # not armed; the members never arm a profile (item 207)
            spins = self._member_terminal_spins(profile_name, level)
            if spins is None:
                return block  # no completed traced member: the band decides
            starts, lengths, members = spins
            # Register item 480: a programme most of whose runs end without a block
            # above the level does not owe this run one. Measured (end_gate_eval
            # --loo --all-formats --anti-wrinkle force --tumble-tail): cap releases
            # 14 -> 9, early releases 6 -> 6, cut 9 -> 9.
            if (
                members >= ANTI_CREASE_SPIN_ARM_MIN_MEMBERS
                and len(starts) < ANTI_CREASE_SPIN_ARM_MIN_SHARE * members
            ):
                return None
            if not starts:
                return block
            # Register item 207: scan from the earliest member spin and ask for half
            # the SHORTEST member spin, which every observed run of this programme
            # reaches. Never later or longer than the band's, so a hold can only get
            # shorter. Measured (end_gate_eval --loo --all-formats --anti-wrinkle
            # force --tumble-tail): cap holds 18 -> 14, no new early release. A 3%
            # earlier scan released 3 more but split one run on an interim spin.
            return (block[0], min(block[1], lengths[0]), min(block[2], starts[0]))
        except Exception:  # noqa: BLE001
            return None

    def _member_terminal_spins(
        self, profile_name: str, level: float
    ) -> tuple[tuple[float, ...], tuple[float, ...], int] | None:
        """``(starts, lengths, members)``: the start offsets and lengths, both
        sorted, of the terminal block above ``level`` in each of the profile's
        completed traced evidence cycles that has one (register item 207), and how
        many such cycles were read (item 480). None when there are none to read.

        A member offers a position only when its OWN last block above ``level`` is
        terminal (``ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC`` of its quiet-trimmed span), so a run
        whose spin stayed under the level does not offer its heating as a spin
        position. Only ``completed`` cycles: an interrupted or force-stopped trace
        ends wherever it was cut, and its last block reads as terminal at any
        position. Cached per level on the evidence fingerprint, because this
        decompresses every member and runs on the event loop with each match tick.
        """
        cache = self.__dict__.setdefault("_member_terminal_spins_cache", {})
        key = (profile_name, round(level, 4))
        fingerprint = self._terminal_quiet_fingerprint(profile_name)
        hit = cache.get(key)
        if hit is not None and hit[0] == fingerprint:
            return cast(
                "tuple[tuple[float, ...], tuple[float, ...], int] | None", hit[1]
            )
        starts: list[float] = []
        lengths: list[float] = []
        members = 0
        for cycle in self.iter_evidence_cycles():
            if (
                cycle.get("profile_name") != profile_name
                or cycle.get("status") != "completed"
                or not cycle.get("power_data")
            ):
                continue
            summary = self._trace_summary(cycle)
            if summary.n < 10:
                continue
            members += 1
            # `_last_high_block` on the member's trace, kept when terminal.
            block = summary.spin_block(level)
            if block is not None:
                starts.append(block[0])
                lengths.append(block[1])
        value = (
            (tuple(sorted(starts)), tuple(sorted(lengths)), members) if members else None
        )
        if len(cache) > 64:
            cache.clear()
        cache[key] = (fingerprint, value)
        return value

    def reference_curve(
        self, profile_name: str, n: int = REFERENCE_PROFILE_CURVE_POINTS
    ) -> JSONDict | None:
        """Compact, read-only reference power curve for a matched profile.

        Downsamples the profile envelope's average power-over-time shape to at
        most ``n`` points so it can be exposed as an entity attribute for
        consumers (e.g. home energy managers) that want the *forward-looking
        load shape* rather than a scalar ETA - to anticipate, say, a heating
        spike later in the cycle. Shape::

            {
                "points": [[offset_s, watts], ...],  # <= n samples
                "duration_s": float,                 # profile target duration
                "cycle_count": int,                  # traces behind the average
            }

        Offsets are absolute seconds from cycle start (0 .. ``duration_s``); a
        consumer derives the *remaining* curve by slicing from the live progress
        position (already exposed as the progress sensor). The curve is static
        per profile - it only changes when the profile is re-learned - so it can
        be surfaced as an attribute without recorder churn.

        Pure statistics (no ML); never raises - returns ``None`` when the
        envelope is missing or too short to be meaningful.

        Memoised per envelope revision: the program sensor reads it on every
        state write, and a rebuild replaces the envelope dict (register item 456).
        The memo holds the envelope itself, so the identity test cannot be fooled
        by a recycled ``id()``.
        """
        try:
            env = self.get_envelope(profile_name)
            if not isinstance(env, dict):
                return None
            memo = self.__dict__.setdefault("_reference_curve_memo", {})
            hit = memo.get((profile_name, n))
            if hit is None or hit[0] is not env or hit[1] != env.get("updated"):
                if len(memo) > 256:
                    memo.clear()
                hit = (env, env.get("updated"), ProfileStore._compute_reference_curve(env, n))
                memo[(profile_name, n)] = hit
            curve = hit[2]
            if curve is None:
                return None
            # A copy: the attribute dict goes to HA's state machine.
            return {**curve, "points": [list(p) for p in curve["points"]]}
        except Exception:  # pragma: no cover - defensive; never break the sensor
            return None

    @staticmethod
    def _compute_reference_curve(env: JSONDict, n: int) -> JSONDict | None:
        """Downsampled avg curve of one envelope (see :meth:`reference_curve`)."""
        try:
            avg = env.get("avg")
            if (
                not isinstance(avg, list)
                or len(avg) < 2
                or not isinstance(avg[0], (list, tuple))
                or len(avg[0]) < 2
            ):
                return None
            ts = np.asarray([float(p[0]) for p in avg], dtype=float)
            ws = np.asarray([float(p[1]) for p in avg], dtype=float)
            if ts.size < 2 or not (np.all(np.isfinite(ts)) and np.all(np.isfinite(ws))):
                return None
            if ts[-1] <= ts[0]:
                return None
            duration = float(env.get("target_duration") or 0.0)
            if duration <= 0:
                duration = float(ts[-1])
            count = max(2, min(int(n), ts.size))
            grid = np.linspace(float(ts[0]), float(ts[-1]), count)
            vals = np.interp(grid, ts, ws)
            points = [
                [int(round(float(g))), round(float(v), 1)]
                for g, v in zip(grid, vals)
            ]
            return {
                "points": points,
                "duration_s": round(duration, 1),
                # The traces behind the curve (PR #529 review), not the usage
                # count: a run the #531 rule or the evidence choice keeps out of
                # the curve is no part of it, and a reference-only curve has some.
                "cycle_count": envelope_shape_count(env),
            }
        except Exception:  # pragma: no cover - defensive; never break the sensor
            return None

    def get_profile_power_profile(
        self, profile_name: str, interval_s: float = 900.0
    ) -> list[float]:
        """Average power (W) per fixed interval across a profile's learned shape.

        Resamples the profile envelope's average power-over-time curve into
        consecutive ``interval_s`` buckets (default 15 min) and returns the mean
        watts in each, e.g. ``[2200, 2200, 800, 800, 1500, 500, 400, 200]`` - the
        flat per-slot array external planners such as tibber_prices'
        ``power_profile`` consume to pick the cheapest window to run the appliance
        (issue #272). Unlike :meth:`reference_curve` (a downsampled time/watt shape
        surfaced on the running-program sensor), this is a fixed-interval average
        exposed per profile so it can be read for planning before a cycle starts.

        The final bucket is averaged only over the part of the cycle that actually
        falls inside it. Pure statistics; never raises. Returns an empty list when
        the profile has no learned envelope yet.
        """
        try:
            if interval_s <= 0:
                return []
            env = self.get_envelope(profile_name)
            if not isinstance(env, dict):
                return []
            # Memoised per envelope revision: every profile sensor reads this on
            # every state write, and the envelope only changes on a rebuild, which
            # replaces the dict (audit PERF-01).
            memo_key = (profile_name, id(env), env.get("updated"), float(interval_s))
            memo = getattr(self, "_power_profile_memo", None)
            if memo is None:
                memo = self._power_profile_memo = {}
            if memo_key in memo:
                return list(memo[memo_key])
            result = self._compute_profile_power_profile(env, interval_s)
            if len(memo) > 256:
                memo.clear()
            memo[memo_key] = result
            return list(result)
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _compute_profile_power_profile(env: JSONDict, interval_s: float) -> list[float]:
        """Fixed-interval bucket means of an envelope's avg curve (see caller)."""
        try:
            avg = env.get("avg")
            if (
                not isinstance(avg, list)
                or len(avg) < 2
                or not isinstance(avg[0], (list, tuple))
                or len(avg[0]) < 2
            ):
                return []
            ts = np.asarray([float(p[0]) for p in avg], dtype=float)
            ws = np.asarray([float(p[1]) for p in avg], dtype=float)
            if ts.size < 2 or not (np.all(np.isfinite(ts)) and np.all(np.isfinite(ws))):
                return []
            if ts[-1] <= ts[0]:
                return []
            total = float(env.get("target_duration") or 0.0)
            if total <= 0:
                total = float(ts[-1])
            if total <= 0:
                return []
            n_buckets = int(math.ceil(total / interval_s))
            out: list[float] = []
            for k in range(n_buckets):
                lo = k * interval_s
                hi = min(lo + interval_s, total)
                if hi <= lo:
                    break
                # Time-average the curve over the half-open slot [lo, hi) on a fine
                # interpolated grid, so the result is independent of the envelope's
                # grid spacing. endpoint=False keeps a slot boundary from being
                # double-counted into the adjacent slot.
                fine = np.linspace(lo, hi, 16, endpoint=False)
                out.append(round(float(np.mean(np.interp(fine, ts, ws))), 1))
            return out
        except Exception:  # pragma: no cover - defensive; never break the sensor
            return []

    def resolve_profile_duration(self, profile_name: str) -> float | None:
        """A profile's expected duration the way the MATCHER resolves it, or None.

        `_build_match_snapshots` takes the first usable of three sources, and a
        caller that checks fewer of them disagrees with the candidate pool about
        which profiles exist and how long they are:

          1. ``profile["avg_duration"]`` - the rolling average.
          2. the sample cycle's own ``duration``.
          3. the wall-clock span of that cycle's stored trace.

        Source 3 is the weaker cousin of the builder's third fallback, which uses
        the RESAMPLED segment's span (and therefore the longest gap-free run). The
        raw span is used here because resampling is too expensive for a caller on
        the event loop, and it errs the same way item 251 does: toward believing a
        profile is usable, never toward hiding one.

        Never raises; returns ``None`` when no source yields a positive duration.
        """
        try:
            profiles = self._data.get("profiles") or {}
            profile = profiles.get(profile_name) if isinstance(profiles, dict) else None
            if not isinstance(profile, dict):
                return None

            direct = _positive_duration(profile.get("avg_duration"))
            if direct is not None:
                return direct

            sample_id = profile.get("sample_cycle_id")
            # find_stored_cycle returns (cycle, origin), not the cycle.
            sample = self.find_stored_cycle(sample_id)[0] if sample_id else None
            if sample is None:
                for candidate in self.iter_evidence_cycles():
                    if candidate.get("profile_name") == profile_name and candidate.get(
                        "power_data"
                    ):
                        sample = candidate
                        break
            if sample is None:
                return None

            stored = _positive_duration(sample.get("duration"))
            if stored is not None:
                return stored

            points = decompress_power_data(cast(Any, sample))
            if len(points) < 2:
                return None
            return _positive_duration(points[-1][0] - points[0][0])
        except Exception:  # noqa: BLE001 - a duration lookup must never raise
            return None

    def compute_profile_terminal_signature(
        self, profile_name: str
    ) -> dict[str, Any] | None:
        """How this program ends, measured from its OWN cycles. Pure statistics.

        A dishwasher's cycle does not end at its last wash activity: it goes quiet
        for a passive drying phase and then, usually, emits a short low-power
        terminal event (the final pump-out) before standby. Measured across the
        real corpus, that quiet-plus-event span is a median 11% of the cycle and
        reaches 43%, so the phase is substantial cycle content rather than a tail.

        Returns ``None`` when the profile has fewer than
        ``TERMINAL_SIGNATURE_MIN_CYCLES`` evidence cycles to measure, else::

            quiet_before_s     median seconds of quiet before the terminal event
            event_seconds      median duration of the event itself
            event_watts        median peak power of the event
            event_watts_frac   that peak as a fraction of the cycle's own peak
            position_frac      where the event sits in the cycle (0-1)
            seen_in / measured how many of the measured cycles showed one.
                               ``measured`` counts the cycles that showed it plus
                               those that stayed quiet at least ``quiet_before_s``
                               without it; with nothing seen, every measurable one.
                               A degenerate trace (too few points, all-zero, zero
                               span) is never counted
            censored          cycles left out of ``measured``: they ended before
                               ``quiet_before_s`` of quiet, so cannot say whether
                               the event would have come (register item 469)
            consistency       seen_in / measured, 0-1

        **Read `consistency` before trusting the rest.** The same appliance emits
        the event only sometimes: on the best-sampled device in the corpus (5-10 s
        sampling, 1100+ samples through the quiet phase) it appeared in roughly 6
        of 15 runs of one program, the others reaching the same duration with
        nothing above 0.6 W. So the event's PRESENCE is informative and its
        ABSENCE is not, which is why this is reported rather than acted on - see
        register item 238 for the two end-detection rules this evidence rejected.

        The detection threshold scales with each cycle's own peak
        (``TERMINAL_EVENT_PEAK_FRAC``) instead of a fixed wattage, because a
        fixed one does not survive the range involved: measured terminal events
        are a median 1.3% of their cycle's peak, and the #399 spin extractor's
        400 W ceiling finds nothing at all on a dishwasher whose pump-out is 33 W.

        The bound of scaling that way: an appliance whose standby is a large
        FRACTION of its own peak has no quiet phase to find. A 2000 W dishwasher
        idling at 2 W is 0.1% and reads as quiet; a 60 W pump idling at 0.5 W is
        0.8% and does not. That is the honest answer for such a device (its
        standby is not distinguishable from its running load at this resolution),
        so it reports ``seen_in: 0`` rather than a fabricated event.

        **Main activity is not a terminal event, and a cut-off trace is censored**
        (register item 469). The last run must peak at no more than
        ``TERMINAL_EVENT_MAX_PEAK_FRAC`` of the cycle's peak: a dishwasher's heating
        blocks are 120-160 s apart on 01KGM619, which ``TERMINAL_QUIET_MIN_S``
        cannot separate, so a cycle closed before its pump-out offered its last
        heating block, and the median of 4840-4860 s pump-out quiets and 120-160 s
        heating gaps read 2500 s, a quiet no cycle has. A cycle whose last run is
        main activity (or follows it within ``TERMINAL_QUIET_MIN_S``) observed no
        event, and its quiet tail says only "none came in this long": it counts
        against ``consistency`` once that tail reaches ``quiet_before_s`` (the event
        is due and did not come), and is censored otherwise. Counting every such
        cycle as an absence made the same profile read 6/20 consistent instead of
        6/9, because most of its stored cycles had been closed before the pump-out.

        Never raises; returns ``None`` on any error.
        """
        try:
            cycles = [
                c
                for c in self.iter_evidence_cycles()
                if c.get("profile_name") == profile_name and c.get("power_data")
            ]
            if len(cycles) < TERMINAL_SIGNATURE_MIN_CYCLES:
                return None

            quiet: list[float] = []
            seconds: list[float] = []
            watts: list[float] = []
            watt_fracs: list[float] = []
            positions: list[float] = []
            # Quiet tail of each cycle that observed no event (item 469).
            no_event_tails: list[float] = []
            measured = 0

            for cycle in cycles:
                # The per-cycle walk is `_terminal_event_measure`, read from the
                # trace's summary (decompressed once, off the loop).
                measure = self._trace_summary(cycle).signature()
                if measure is None:
                    continue
                # Counted only once the trace is measurable AT ALL. An all-zero
                # cycle (a stored cycle that is nothing but 0.0 W keepalives,
                # item 260) or a zero-span one can never produce an event, so
                # putting it in the denominator would report the appliance as
                # less consistent for a reason that is not about the appliance.
                # Every cycle BELOW this line either showed the event or records
                # how long it stayed quiet without one, which decides after the
                # loop whether it is an absence or censored (item 469).
                measured += 1
                if not measure:
                    continue
                if len(measure) == 1:
                    # The last run is the main activity (item 469): no event seen,
                    # only how long the trace stayed quiet after it.
                    no_event_tails.append(measure[0])
                    continue
                gap, event_s, event_peak, event_frac, position = measure
                quiet.append(gap)
                seconds.append(event_s)
                watts.append(event_peak)
                watt_fracs.append(event_frac)
                positions.append(position)

            if not measured:
                return None
            if not quiet:
                return {
                    "quiet_before_s": None,
                    "event_seconds": None,
                    "event_watts": None,
                    "event_watts_frac": None,
                    "position_frac": None,
                    "seen_in": 0,
                    "measured": measured,
                    "censored": 0,
                    "consistency": 0.0,
                }
            quiet_before = float(np.median(quiet))
            # A trace that stayed quiet as long as the event usually takes and saw
            # none is an absence; one that ended sooner is censored (item 469).
            absent = sum(1 for tail in no_event_tails if tail >= quiet_before)
            measured = len(quiet) + absent
            return {
                "quiet_before_s": round(quiet_before, 1),
                "event_seconds": round(float(np.median(seconds)), 1),
                "event_watts": round(float(np.median(watts)), 2),
                "event_watts_frac": round(float(np.median(watt_fracs)), 4),
                "position_frac": round(float(np.median(positions)), 4),
                "seen_in": len(quiet),
                "measured": measured,
                "censored": len(no_event_tails) - absent,
                "consistency": round(len(quiet) / measured, 3),
            }
        except Exception:  # noqa: BLE001 - a statistic must never break the panel
            return None

    def _align_to_envelope(
        self,
        env: dict[str, Any],
        t_obs: np.ndarray,
        p_obs: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        """Observed sample times mapped into one envelope's time base.

        Single source of truth for "where on the envelope does this sample sit",
        shared by :meth:`compute_envelope_conformance` and
        :meth:`detect_cycle_artifacts` so the two can never disagree about the
        same cycle. Delegates to :func:`analysis.align_trace_to_envelope`, which
        re-derives the build's own DTW warp and degrades to the proportional
        stretch when it cannot.

        Warps onto ``avg``, the mean of the warped members, **not** onto the
        pre-DTW reference the build itself warped onto. That looks like the
        obvious choice and was tried: persisting the build's reference scored
        slightly *worse* on the maintainer's 188-cycle corpus (conformance 0.695
        vs 0.707, 6 vs 4 cycles under the auto-label floor) and no better on any
        entry with more than 10 cycles, because that reference is the median of
        *unwarped* absolute-time curves and so has blurred transitions, while
        ``avg`` has sharp ones - and a sharp target aligns better. Do not
        reintroduce the stored reference curve for this.
        """
        tg = np.asarray(env.get("time_grid") or [], dtype=float)
        ref = _envelope_y(env.get("avg") or [])
        return analysis.align_trace_to_envelope(
            t_obs, p_obs, tg, ref if ref.size == tg.size else None, self.dtw_bandwidth
        )

    def compute_envelope_conformance(
        self,
        profile_name: str,
        points: list[tuple[float, float]],
    ) -> dict[str, Any] | None:
        """Score how well the current power trace conforms to the profile envelope band.

        Places ``points`` on the envelope's time grid with
        :meth:`_align_to_envelope` and computes the fraction of samples that land
        within the [lower, upper] band.  Returns a dict:

          ``conformance``     – fraction of samples inside the envelope band (0–1)
          ``outside_frac``    – fraction outside the band (1 - conformance)
          ``samples``         – number of samples compared
          ``aligned``         – True when the band comparison used the build's DTW
            warp; False when it fell back to the proportional stretch, which
            understates conformance (see ``align_trace_to_envelope``)
          ``envelope_name``   – profile_name used

        Returns ``None`` if the envelope or points are unavailable / too short.
        Never raises.

        This is a complementary signal to match confidence: confidence measures
        shape correlation, while conformance measures absolute level/spread.  A
        high-confidence but low-conformance score may indicate the cycle was
        mis-detected (merged cycles, offset start) or the appliance is running
        anomalously.
        """
        try:
            if not points or len(points) < 4:
                return None
            env = self.get_envelope(profile_name)
            if not env:
                return None
            time_grid = env.get("time_grid")
            lower_raw = env.get("min")
            upper_raw = env.get("max")
            if not time_grid or not lower_raw or not upper_raw:
                return None

            tg = np.asarray(time_grid, dtype=float)
            # Envelope curves are stored as [[t, y], ...]; extract the y column.
            lo = _envelope_y(lower_raw)
            hi = _envelope_y(upper_raw)

            # Place the observed trace on the envelope's own time base the way
            # the bands were built (DTW), not by stretching the axis.
            t_obs = np.asarray([t for t, _ in points], dtype=float)
            p_obs = np.asarray([p for _, p in points], dtype=float)
            t_clamped, aligned = self._align_to_envelope(env, t_obs, p_obs)

            lo_interp = np.interp(t_clamped, tg, lo)
            hi_interp = np.interp(t_clamped, tg, hi)

            inside = np.sum((p_obs >= lo_interp) & (p_obs <= hi_interp))
            n = len(p_obs)
            conformance = float(inside) / n if n > 0 else 0.0

            return {
                "conformance": round(conformance, 3),
                "outside_frac": round(1.0 - conformance, 3),
                "samples": n,
                "aligned": bool(aligned),
                "envelope_name": profile_name,
            }
        except Exception:  # noqa: BLE001
            return None

    def expected_curve_for_cycle(
        self,
        profile_name: str,
        points: list[tuple[float, float]],
        at_times: list[float] | None = None,
    ) -> list[list[float]] | None:
        """The profile's expected curve on **this cycle's own** time axis.

        The panel used to overlay ``envelope["avg"]`` at the envelope's absolute
        times, which slides against the trace by however much the cycle's
        duration differs from ``target_duration`` - so the overlay disagreed both
        with the trace and with the artifact shading computed beside it, and read
        as the profile being learned wrong. Sampling the envelope through the
        same alignment the comparison uses puts all three on one axis.

        Args:
            profile_name: profile whose envelope to project.
            points: the cycle's full ``[(offset_s, power), ...]`` trace - the
                alignment needs the whole trace, not the thinned copy.
            at_times: offsets to emit at (e.g. the downsampled x values the panel
                actually plots). Defaults to every observed offset.

        Returns ``[[offset_s, watts], ...]`` or ``None``. Never raises.
        """
        try:
            if not profile_name or not points or len(points) < 4:
                return None
            env = self.get_envelope(profile_name)
            if not env:
                return None
            tg = np.asarray(env.get("time_grid") or [], dtype=float)
            avg = _envelope_y(env.get("avg") or [])
            if tg.size < 2 or avg.size != tg.size:
                return None

            t_obs = np.asarray([t for t, _ in points], dtype=float)
            p_obs = np.asarray([max(0.0, float(p)) for _, p in points], dtype=float)
            t_scaled, _aligned = self._align_to_envelope(env, t_obs, p_obs)

            out_t = (
                np.asarray(at_times, dtype=float)
                if at_times is not None and len(at_times) >= 2
                else t_obs
            )
            # Observed axis -> envelope axis -> expected power.
            expected = np.interp(np.interp(out_t, t_obs, t_scaled), tg, avg)
            return [
                [round(float(t), 1), round(float(y), 1)]
                for t, y in zip(out_t, expected)
            ]
        except Exception:  # noqa: BLE001 - a display aid must never break the WS
            return None

    def _stage1_duration_for(self, name: str, profile: dict[str, Any]) -> float:
        """The duration Stage 1 actually divides by, for one profile.

        Mirrors the precedence in `_build_match_snapshots`: a profile with a
        pinned golden cycle keeps its own `avg_duration`, but otherwise an
        envelope shaped by >= 2 cycles (`envelope_shape_count`) supplies `target_duration` FIRST -
        which is the duration of the cycle nearest the median
        (`compute_envelope_worker`), not the outlier-filtered mean.

        `_self_unmatchable_cycles` used `profile["avg_duration"]` unconditionally
        and claimed in its docstring to use "the same robust figure the matcher
        sizes against". On the envelope path that was untrue, and the two can sit
        far apart on exactly the profiles the advisory targets - ones mixing two
        programmes - so it could flag a cycle Stage 1 accepts and miss one it
        rejects. Returns 0.0 when nothing usable exists, which the caller skips.
        """
        try:
            has_golden = _pins_golden_template([
                c for c in self.iter_evidence_cycles()
                if c.get("power_data") and c.get("profile_name") == name
            ])
            envelope = (self._data.get("envelopes") or {}).get(name)
            if not has_golden and envelope and envelope_shape_count(envelope) >= 2:
                env_avg = envelope.get("avg")
                span = 0.0
                if env_avg and len(env_avg) > 1:
                    try:
                        span = float(env_avg[-1][0]) - float(env_avg[0][0])
                    except (TypeError, ValueError, IndexError, OverflowError):
                        span = 0.0
                return float(
                    envelope.get("target_duration")
                    or profile.get("avg_duration")
                    or span
                    or 0.0
                )
            # The sample-cycle path: avg_duration, then the sample's own duration
            # and trace span, as the snapshot builder takes them.
            return float(self.resolve_profile_duration(name) or 0.0)
        except Exception:  # pylint: disable=broad-exception-caught
            # The envelope path's float() can be what raised (an oversized
            # target_duration); the fallback must not raise again.
            return float(self.resolve_profile_duration(name) or 0.0)

    def _self_unmatchable_cycles(self) -> dict[str, list[dict[str, Any]]]:
        """Labelled cycles that fall outside the duration gate for their OWN profile.

        Returns ``{profile_name: [{"id", "duration", "ratio"}, ...]}`` for profiles
        that have at least one. Compared against whatever Stage 1 itself divides
        by, resolved through :meth:`_stage1_duration_for` - which is NOT always
        ``avg_duration``: an envelope with two or more cycles supplies
        ``target_duration`` first. Judging against a denominator the matcher does
        not use is how this advisory told users to re-label cycles Stage 1
        accepts.

        Needs at least ``SELF_UNMATCHABLE_MIN_CYCLES`` cycles before judging: below
        that there is no "usual length" to be an outlier from, and calling the
        second cycle of a program an error would be nonsense. Pure statistics,
        never raises.
        """
        out: dict[str, list[dict[str, Any]]] = {}
        try:
            min_ratio = float(self._min_duration_ratio)
            max_ratio = float(self._max_duration_ratio)
            by_profile: dict[str, list[CycleDict]] = {}
            for cycle in self.iter_evidence_cycles():
                name = cycle.get("profile_name")
                if not name:
                    continue
                # The SAME status filter `async_rebuild_envelope._eligible` uses
                # to build `avg_duration` (`:5183`). Without it an interrupted
                # cycle is judged against an average it never contributed to -
                # and being short it trips `min_duration_ratio`, so the advisory
                # told the user to re-label or split a run that was merely cut
                # off.
                if cycle.get("status") not in ("completed", "force_stopped"):
                    continue
                try:
                    dur = float(cycle.get("duration") or 0.0)
                except (TypeError, ValueError, OverflowError):
                    continue
                if dur > 60:
                    by_profile.setdefault(str(name), []).append(cycle)
            profiles = self.get_profiles()
            for name, cycles in by_profile.items():
                if len(cycles) < SELF_UNMATCHABLE_MIN_CYCLES:
                    continue
                # The denominator Stage 1 itself uses, not `avg_duration` flat.
                avg = self._stage1_duration_for(name, profiles.get(name) or {})
                if avg <= 0:
                    durs = [float(c.get("duration") or 0.0) for c in cycles]
                    core = filter_duration_outliers([d for d in durs if d > 60])
                    avg = float(np.mean(core)) if core else 0.0
                if avg <= 0:
                    continue
                bad = []
                for cycle in cycles:
                    dur = float(cycle.get("duration") or 0.0)
                    ratio = dur / avg
                    if min_ratio <= ratio <= max_ratio:
                        continue
                    bad.append(
                        {"id": cycle.get("id"), "duration": dur, "ratio": round(ratio, 3)}
                    )
                if bad:
                    out[name] = bad
        except Exception:  # noqa: BLE001 - an advisory must never break the panel
            return {}
        return out

    def detect_cycle_artifacts(
        self,
        profile_name: str,
        points: list[tuple[float, float]],
    ) -> list[dict[str, Any]]:
        """Detect transient artifacts in a cycle by comparing it to the profile band.

        Walks the trace against the matched profile's envelope and flags contiguous
        segments that deviate from what the program normally does:

          * ``pause``  – power fell to ~0 where the profile expects activity and then
            resumed (e.g. the door was opened mid-cycle to add an item, or a manual
            pause); excluded at the very end (that's just the cycle finishing).
          * ``dip``    – ran sustainedly below the usual power band.
          * ``spike``  – ran sustainedly above the usual power band.

        Returns a chronological list of ``{type, start_s, end_s, detail, severity}``
        in the trace's own time offsets (so the panel can mark them on the graph),
        capped to the most significant few. ``[]`` when unavailable. Pure statistics
        (no ML), never raises — and the events double as candidate labels for a
        future supervised anomaly model.
        """
        try:
            if not points or len(points) < 6:
                return []
            env = self.get_envelope(profile_name)
            if not env:
                return []
            tg = np.asarray(env.get("time_grid") or [], dtype=float)
            # Envelope curves are stored as [[t, y], ...]; extract the y column.
            lo = _envelope_y(env.get("min") or [])
            hi = _envelope_y(env.get("max") or [])
            avg = _envelope_y(env.get("avg") or [])
            if tg.size < 2 or lo.size != tg.size or hi.size != tg.size:
                return []

            t_obs = np.asarray([t for t, _ in points], dtype=float)
            p_obs = np.asarray([max(0.0, float(p)) for _, p in points], dtype=float)
            obs_dur = float(t_obs[-1]) if t_obs.size > 1 else 1.0
            env_dur = float(tg[-1]) if tg.size > 1 else 1.0
            if obs_dur <= 0 or env_dur <= 0:
                return []

            # Map each observed time onto the envelope grid the same way the
            # bands were built (shared with compute_envelope_conformance). A
            # proportional stretch here is what used to manufacture a
            # spike/dip pair at every transition the two curves disagreed on.
            t_scaled, _aligned = self._align_to_envelope(env, t_obs, p_obs)
            lo_i = np.interp(t_scaled, tg, lo)
            hi_i = np.interp(t_scaled, tg, hi)
            avg_i = np.interp(t_scaled, tg, avg) if avg.size == tg.size else (lo_i + hi_i) / 2.0

            peak = max(float(np.max(hi)), 1.0)
            active_thr = max(5.0, 0.05 * peak)   # profile expects real power here
            pause_thr = max(2.0, 0.03 * peak)    # observed effectively off
            margin = max(10.0, 0.12 * peak)      # band slack to ignore edge noise

            # Pre-check: if the cycle does not sit on this envelope even after
            # alignment (e.g. it is a different programme, or two merged cycles),
            # the band comparison produces unreliable artifacts.  Compute tight
            # conformance (no margin) over the active region; bail out when more
            # than 45 % of expected-active samples are outside the raw band.
            active_mask = avg_i > active_thr
            n_active = int(np.sum(active_mask))
            if n_active > 10:
                outside_tight = int(np.sum(
                    (p_obs[active_mask] < lo_i[active_mask]) |
                    (p_obs[active_mask] > hi_i[active_mask])
                ))
                if outside_tight / n_active > 0.45:
                    return []

            # `expects_power` is load-bearing for pauses and must stay: dropping it
            # in favour of a purely self-referential test ("ran before, resumes
            # after") was tried and produced 757 pauses across the 188-cycle corpus
            # instead of 41, because a dishwasher genuinely drops to ~0 W to drain
            # and refill between phases. What makes a pause a pause is that the
            # profile does NOT normally go quiet there.
            states: list[str] = []
            for i in range(len(p_obs)):
                expects_power = avg_i[i] > active_thr
                if expects_power and p_obs[i] <= pause_thr:
                    states.append("pause")
                elif expects_power and p_obs[i] < lo_i[i] - margin:
                    states.append("dip")
                elif p_obs[i] > hi_i[i] + margin:
                    states.append("spike")
                else:
                    states.append("ok")

            # #565: a user minimum raises the built-in ones, never lowers them.
            floor = self.artifact_min_duration_s
            if not isinstance(floor, (int, float)) or isinstance(floor, bool):
                floor = 0.0
            min_dur = {
                kind: max(builtin, float(floor))
                for kind, builtin in (("pause", 25.0), ("dip", 45.0), ("spike", 30.0))
            }
            sev_scale = {"pause": 300.0, "dip": 600.0, "spike": 300.0}
            events: list[dict[str, Any]] = []
            n = len(states)
            i = 0
            while i < n:
                s = states[i]
                if s == "ok":
                    i += 1
                    continue
                j = i
                while j + 1 < n and states[j + 1] == s:
                    j += 1
                start_s, end_s = float(t_obs[i]), float(t_obs[j])
                dur = end_s - start_s
                resumes = (j + 1 < n) and float(np.max(p_obs[j + 1:])) > active_thr
                if dur >= min_dur[s] and (s != "pause" or resumes):
                    if s == "pause":
                        detail = (f"Power dropped to near zero for ~{int(dur)}s, then resumed. "
                                  "The door was probably opened or the cycle paused.")
                        detail_key = "msg.artifact_pause_detail"
                    elif s == "dip":
                        detail = f"Drew below the usual power band for ~{int(dur)}s."
                        detail_key = "msg.artifact_dip_detail"
                    else:
                        detail = f"Drew above the usual power band for ~{int(dur)}s."
                        detail_key = "msg.artifact_spike_detail"
                    events.append({
                        "type": s,
                        "start_s": round(start_s, 1),
                        "end_s": round(end_s, 1),
                        "detail": detail,
                        "detail_key": detail_key,
                        "detail_params": {"n": int(dur)},
                        "severity": round(min(1.0, dur / sev_scale[s]), 3),
                    })
                i = j + 1

            events.sort(key=lambda e: -e["severity"])
            events = events[:6]
            events.sort(key=lambda e: e["start_s"])
            return events
        except Exception:  # noqa: BLE001
            return []

    def get_match_candidates_summary(
        self, match_result: MatchResult, limit: int = 3
    ) -> list[dict[str, Any]]:
        """Extract top candidates from query result for UI display.

        Args:
            match_result: MatchResult from profile matching
            limit: Number of top candidates to return

        Returns:
            List of dicts with keys: profile_name, confidence_pct, mae, correlation, duration_ratio
        """
        candidates: list[dict[str, Any]] = []

        for candidate in match_result.ranking[:limit]:
            try:
                confidence_pct = round(candidate.get("score", 0.0) * 100, 1)
                metrics = candidate.get("metrics", {})
                mae = round(metrics.get("mae", 0.0), 2)
                corr = round(metrics.get("corr", 0.0), 3)

                profile_duration = candidate.get("profile_duration", 0.0)
                # The cycle's elapsed duration at this match. It used to be the
                # WINNER's expected duration, so the winner always read +0.0% and
                # the rest their ratio to it (audit MATCH-DECIDE-13).
                actual_duration = float(getattr(match_result, "query_duration_s", 0.0) or 0.0)
                duration_ratio = (
                    round((actual_duration / profile_duration - 1.0) * 100, 1)
                    if profile_duration > 0 and actual_duration > 0
                    else 0.0
                )

                candidates.append({
                    "profile_name": candidate.get("name", "Unknown"),
                    "confidence_pct": confidence_pct,
                    "mae": mae,
                    "correlation": corr,
                    "duration_ratio": duration_ratio,  # ±% from expected
                })
            except (TypeError, ValueError, KeyError, OverflowError):
                continue

        return candidates

    def _envelope_template_on_grid(
        self, name: str, envelope: JSONDict, used_dt: float
    ) -> list[float]:
        """The envelope's average curve resampled onto the query's grid.

        Stage 2 compares template and query sample by sample, so both must share a
        time step. Sample-cycle templates were re-gridded to ``used_dt``; envelope
        templates - the template for every profile with two or more cycles - were
        passed on their own grid (the raw median cadence of the members), so the
        comparison paired different moments of the cycle wherever the two cadences
        differed: item 303's bug, still live for the common case. 31% of cycles with
        an envelope sat more than 20% off-grid; re-gridding measured +1.28 to
        +1.44pp complete-cycle top-1 (8-10 better, 0-1 worse; audit MATCH-CORE-01,
        MR-01, MATCH-EVAL-02). Cached per envelope revision and grid step.
        """
        avg = envelope.get("avg") or []
        revision = envelope.get("updated")
        key = (name, float(round(used_dt, 2)))
        cache = getattr(self, "_envelope_template_cache", None)
        if cache is None:
            cache = self._envelope_template_cache = {}
        hit = cache.get(key)
        if hit is not None and hit[0] is envelope and hit[1] == revision:
            return hit[2]
        values = [float(p[1]) for p in avg]
        try:
            ts = np.asarray([float(p[0]) for p in avg], dtype=float)
            pw = np.asarray(values, dtype=float)
            finite = np.isfinite(ts) & np.isfinite(pw)
            ts, pw = ts[finite], pw[finite]
            if ts.size >= 2 and used_dt > 0:
                segs = resample_uniform(ts, pw, dt_s=used_dt, gap_s=21600.0)
                if segs:
                    seg = max(segs, key=lambda q: len(q.power))
                    if len(seg.power) >= 2:
                        values = [float(v) for v in seg.power]
        except Exception:  # noqa: BLE001 - fall back to the raw curve, never fail a match
            pass
        # Only the current revision of each profile, on at most two grid steps
        # (live and a Playground replay can alternate): keyed by the envelope's id
        # and step, every rebuild and every jittered step of a change-only plug
        # kept a template and its whole old envelope alive until 512 piled up
        # (#521). Snapshots and pop(), so a concurrent matcher thread is harmless.
        mine = [k for k in list(cache) if k[0] == name and k != key]
        for k in mine:
            old_entry = cache.get(k)
            if old_entry is None or old_entry[0] is not envelope:
                cache.pop(k, None)
        mine = [k for k in list(cache) if k[0] == name and k != key]
        for k in mine[:-1]:
            cache.pop(k, None)
        if len(cache) > 512:  # profiles deleted or renamed since
            cache.clear()
        cache[key] = (envelope, revision, values)
        return values

    def build_match_snapshots(self, used_dt: float) -> list[dict[str, Any]]:
        """The candidate templates a match scores against, on the query's grid.

        One builder for live matching and the Playground (register item 387a). The
        Playground used to build its own - always the sample cycle's raw, unevenly
        spaced points sized by ``avg_duration`` - while live matching uses the
        envelope average (sized by ``target_duration``) once a profile has two
        cycles, or the pinned golden cycle, and re-grids a sample cycle to
        ``used_dt``. Top-1 differed on 26.5% of matches, so every replay harness
        measured a different matcher from the one users run.

        Reads the store but writes only the sample-segment cache; iterates a copy of
        the profile map so it is safe from the executor (the Playground's thread).
        Does not group: callers pass the result to ``_grouped_snapshots``.
        """
        # Prepare Snapshots. Imported reference cycles and backfilled history
        # cycles are eligible as matching templates alongside real cycles (so an
        # import-only profile can match) - subject to the user's evidence choice, so
        # the pool and the envelope always agree about what a profile looks like.
        all_cycles = self.iter_evidence_cycles()
        # Precompute per-profile lookups ONCE so the loop below is O(profiles),
        # not O(profiles x cycles). Rescanning all_cycles with next()/any() for
        # every profile made matching quadratic and stalled low-power hosts on
        # auto-label (many matches x many cycles) - issue #311. Selections are
        # byte-identical: cycles_by_id keeps the FIRST occurrence (== next()),
        # labeled_by_profile keeps the first eligible cycle in all_cycles order,
        # and golden_profiles is `_pins_golden_template` over each profile's traced
        # cycles (register item 570).
        cycles_by_id: dict[str, CycleDict] = {}
        labeled_by_profile: dict[str, CycleDict] = {}
        traced_by_profile: dict[str, list[CycleDict]] = {}
        # Issue #486: each profile's member cycles, for nearest-member templates.
        members_on = bool(MATCH_MEMBER_TEMPLATES) and (
            self.device_type in MATCH_MEMBER_DEVICE_TYPES
        )
        members_by_profile: dict[str, list[CycleDict]] = {}
        for c in all_cycles:
            cid = c.get("id")
            if cid is not None and cid not in cycles_by_id:
                cycles_by_id[cid] = c
            pname = c.get("profile_name")
            if not pname or not c.get("power_data"):
                continue
            # A Cancel is a partial run: never a template, as it shapes no
            # envelope (PR #558 review); it keeps its label in history. Nor does
            # a golden one pin its profile to a template it never is (PR #558
            # review): the envelope then matches.
            if c.get("termination_reason") == TerminationReason.USER_CANCEL:
                continue
            traced_by_profile.setdefault(pname, []).append(c)
            if (
                pname not in labeled_by_profile
                and c.get("status") in ("completed", "force_stopped")
            ):
                labeled_by_profile[pname] = c
            if members_on and c.get("status") in ("completed", "force_stopped"):
                try:
                    long_enough = float(c.get("duration") or 0.0) > 60
                except (TypeError, ValueError, OverflowError):
                    long_enough = False
                if long_enough:
                    members_by_profile.setdefault(pname, []).append(c)
        golden_profiles = {
            pname for pname, traced in traced_by_profile.items()
            if _pins_golden_template(traced)
        }

        snapshots: list[dict[str, Any]] = []
        skipped_profiles: list[str] = []
        for name, profile in list((self._data.get("profiles") or {}).items()):
            # Try sample_cycle_id first, fall back to any labeled cycle
            sample_id = profile.get("sample_cycle_id")
            sample_cycle = cycles_by_id.get(sample_id) if sample_id else None
            if (
                sample_cycle is not None
                and sample_cycle.get("termination_reason") == TerminationReason.USER_CANCEL
            ):
                sample_cycle = None  # a Cancel is never the template (PR #558 review)
            # Fallback: the pinned golden run when there is one (the pin keeps the
            # envelope off), else ANY completed cycle labeled with this profile.
            if not sample_cycle and name in golden_profiles:
                traced = traced_by_profile.get(name) or []
                sample_cycle = next(
                    (
                        c for c, eff in zip(traced, _effective_golden_flags(traced))
                        if eff and c.get("status") in ("completed", "force_stopped")
                        and isinstance(c.get("ml_review"), dict)
                        and bool(c["ml_review"].get("golden"))
                    ),
                    None,
                )
            if not sample_cycle:
                sample_cycle = labeled_by_profile.get(name)
            # Boost user-pinned "golden" cycles: when a profile has one, use
            # its sharp single-cycle trace as the matching template instead
            # of the envelope average. The envelope average smears the
            # wash-phase peaks (each cycle's spikes land at slightly
            # different times), which hurts correlation for sharply-shaped
            # programs; a trusted golden cycle preserves that shape.
            has_golden = name in golden_profiles

            # Prefer envelope avg curve when ≥2 labeled cycles have been
            # confirmed - it gives a more representative reference signal
            # than the original sample alone, so confidence improves over
            # time as the user keeps confirming correct detections. Skipped
            # when a golden cycle is pinned (see above).
            envelope = self._data.get("envelopes", {}).get(name)
            _env_avg = envelope.get("avg") if envelope else None
            if (
                not has_golden
                and envelope
                and envelope_shape_count(envelope) >= 2
                and _env_avg
                and isinstance(_env_avg[0], (list, tuple))
                and len(_env_avg[0]) >= 2
            ):
                avg_y = self._envelope_template_on_grid(name, envelope, used_dt)
                _env_ts_duration = (
                    float(_env_avg[-1][0]) - float(_env_avg[0][0])
                    if len(_env_avg) > 1 else 0.0
                )
                # Each source only as a finite positive number: an imported
                # non-numeric one raised here and cost every profile its match
                # (PR #529 review).
                avg_duration = (
                    _positive_duration(envelope.get("target_duration"))
                    or _positive_duration(profile.get("avg_duration"))
                    or _positive_duration(_env_ts_duration)
                )
                if not avg_duration:
                    skipped_profiles.append(
                        f"{name}: no valid duration (envelope has no target_duration, avg_duration, or timestamp span)"
                    )
                    continue
                snapshots.append({
                    "name": name,
                    "avg_duration": float(avg_duration),
                    "sample_power": avg_y,
                    # True wall-clock span of `sample_power` (#364). NOT the same
                    # as avg_duration, which prefers target_duration / the
                    # profile's rolling mean - so index fraction only equals time
                    # fraction against this. Needed to truncate the curve to an
                    # elapsed duration for prefix scoring.
                    "sample_span_s": float(_env_ts_duration or avg_duration),
                    "energy_ref": envelope.get("energy_ref"),
                    "spin_ref": envelope.get("spin_ref"),
                })
                if members_on and envelope_shape_count(envelope) >= MATCH_MEMBER_MIN_CYCLES:
                    mems = self._member_templates(
                        members_by_profile.get(name) or [], used_dt,
                        envelope.get("member_prog_s"),
                    )
                    if mems:
                        snapshots[-1]["members"] = mems
                continue

            if not sample_cycle:
                skipped_profiles.append(
                    f"{name}: no sample cycle (sample_id={sample_id})"
                )
                continue

            # Prepare sample segment (using cache)
            sample_seg = self._get_cached_sample_segment(sample_cycle, used_dt)
            if not sample_seg:
                skipped_profiles.append(
                    f"{name}: failed to resample cycle {sample_cycle.get('id')}"
                )
                continue
            # avg_duration preference order:
            #   1. profile["avg_duration"] (rolling average, most accurate)
            #   2. sample_cycle["duration"] (raw cycle field)
            #   3. timestamp span of sample_seg (estimate from the resampled data)
            # Profiles created before avg_duration tracking was added may have
            # 0 or a missing value; falling back to the segment estimate prevents
            # update_match() from always seeing expected_duration=0, which
            # silences time-remaining estimates and logs a misleading warning.
            _seg_ts_duration = (
                float(sample_seg.timestamps[-1]) - float(sample_seg.timestamps[0])
                if len(sample_seg.timestamps) > 1 else 0.0
            )
            # Each only as a finite positive number, as above.
            avg_dur = (
                _positive_duration(profile.get("avg_duration"))
                or _positive_duration(sample_cycle.get("duration"))
                or _positive_duration(_seg_ts_duration)
            )
            if not avg_dur:
                skipped_profiles.append(
                    f"{name}: no valid duration (avg_duration, cycle duration, and timestamp span all zero/missing)"
                )
                continue
            snapshots.append({
                "name": name,
                "avg_duration": float(avg_dur),
                "sample_power": sample_seg.power.tolist(),
                "sample_dt": used_dt,
                # True wall-clock span of `sample_power` (#364). _get_cached_sample_segment
                # keeps only the LONGEST gap-free segment, so a cycle with an internal
                # outage yields a curve covering less than avg_dur - truncating by a
                # fraction of avg_dur would then cut the wrong place.
                "sample_span_s": float(_seg_ts_duration or avg_dur),
                # Stage 4 still takes the expected energy from the profile's own
                # cycles when it has them (a golden template, or one cycle).
                "energy_ref": envelope.get("energy_ref") if isinstance(envelope, dict) else None,
                "spin_ref": envelope.get("spin_ref") if isinstance(envelope, dict) else None,
            })
            # Issue #486: a golden-pinned profile keeps its golden trace as its own
            # template and gains its other members, like an envelope profile.
            # Without them one pinned cycle stood for the whole programme: on the
            # #486 Miele, a 142-min run for a 23-cycle Easy Care 40.
            if (
                members_on
                and has_golden
                and envelope_shape_count(envelope) >= MATCH_MEMBER_MIN_CYCLES
            ):
                mems = self._member_templates(
                    [c for c in members_by_profile.get(name) or []
                     if c.get("id") != sample_cycle.get("id")],
                    used_dt,
                    envelope.get("member_prog_s") if isinstance(envelope, dict) else None,
                )
                if mems:
                    snapshots[-1]["members"] = mems

        if skipped_profiles and getattr(_SEGMENT_MISSES, "misses", None) is None:
            self._logger.debug(
                "Profile matching skipped %d profiles: %s",
                len(skipped_profiles),
                "; ".join(skipped_profiles)
            )

        return snapshots

    def _member_templates(
        self, cycles: list[CycleDict], used_dt: float,
        prog_ends: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """A profile's member cycles as matching templates on the query grid (#486).

        The ``MATCH_MEMBER_MAX`` most recent, so the cost per match stays bounded
        however long the history grows and a programme that drifts with the season
        (inlet water temperature) is represented by how it runs now. Degenerate
        members (peak under the envelope build's floor) are skipped, as the
        envelope skips them. Re-gridded through the sample-segment cache, so a
        live tick re-grids only when the query's step changes. Never raises.
        """
        try:
            if not cycles:
                return []
            peaks = [self._cycle_peak(c) for c in cycles]
            med = sorted(peaks)[len(peaks) // 2]
            floor = max(_DEGENERATE_POWER_FLOOR, 0.10 * med)
            pool = [c for c, pk in zip(cycles, peaks) if pk >= floor] or list(cycles)
            cap = int(MATCH_MEMBER_MAX or 0)
            if cap > 0 and len(pool) > cap:

                def _started(c: CycleDict) -> float:
                    parsed = _parse_start_dt(c.get("start_time"))
                    return parsed.timestamp() if parsed is not None else float("-inf")

                pool = sorted(pool, key=_started, reverse=True)[:cap]
            out: list[dict[str, Any]] = []
            for c in pool:
                seg = self._get_cached_sample_segment(c, used_dt)
                if not seg or len(seg.power) < 2:
                    continue
                span = float(seg.timestamps[-1]) - float(seg.timestamps[0])
                dur = float(c.get("duration") or 0.0) or span
                out.append({
                    "id": c.get("id"),
                    "sample_power": seg.power.tolist(),
                    "sample_span_s": span or dur,
                    "duration": dur,
                })
                # Audit item 2: its programme end, from the envelope build
                # (`member_prog_s`); without one, the stored duration.
                prog = (prog_ends or {}).get(str(c.get("id")))
                out[-1]["prog_s"] = (
                    float(prog)
                    if isinstance(prog, (int, float)) and 0 < float(prog) < dur
                    else dur
                )
            return out
        except Exception:  # noqa: BLE001 - members are optional, never fail a match
            return []

    def _get_cached_sample_segment(
        self, sample_cycle: dict[str, Any], dt: float
    ) -> Segment | None:
        """Get or compute resampled segment for a sample cycle, using cache.

        In a live match's first snapshot pass (``_async_match_snapshots``) a miss
        is recorded instead of computed, and a stand-in returned."""
        cycle_id = sample_cycle.get("id")
        if not cycle_id:
            return None

        # Round dt to avoid float cache misses
        dt_key = float(round(dt, 2))
        key = (cycle_id, dt_key)

        with self._segment_cache_lock():
            cache = self._cached_sample_segments
            hit = cache.pop(key, None)
            if hit is not None:
                cache[key] = hit  # most recently used last
                return hit

        # Miss: Compute
        sample_data = sample_cycle.get("power_data")
        if not sample_data:
            return None
        sink = getattr(_SEGMENT_MISSES, "misses", None)
        if sink is not None:
            sink.append((sample_cycle, sample_data))
            return _SEGMENT_PLACEHOLDER

        try:
            sample_seg = _resample_sample_trace(sample_data, dt)
            if sample_seg is None:
                return None
            self._store_sample_segment(key, sample_seg)
            return sample_seg
        except Exception as e: # pylint: disable=broad-exception-caught
            self._logger.warning("Error caching sample segment %s: %s", cycle_id, e)
            return None

    def _store_sample_segment(self, key: tuple[Any, float], segment: Segment) -> None:
        """Cache ``segment`` under ``key``, evicting the least recently used. Live
        matching's grid step drifts on change-only plugs (2.75 distinct steps per
        cycle, up to 22) and nothing dropped a deleted cycle's entries, so the
        cache grew for the life of the install (audit ML-12)."""
        cap = self._sample_segment_cache_cap()
        with self._segment_cache_lock():
            cache = self._cached_sample_segments
            cache.pop(key, None)
            cache[key] = segment
            while len(cache) > cap:
                del cache[next(iter(cache))]

    async def _async_match_snapshots(self, used_dt: float) -> list[dict[str, Any]]:
        """:meth:`build_match_snapshots` for a live match, with the templates it
        has not cached for ``used_dt`` resampled in the executor (PR #529 review).

        A first pass on the loop records the misses instead of computing them;
        with none (the usual case) its snapshots are the result. Otherwise, past
        ``_MATCH_SEGMENT_INLINE_POINTS``, their traces are copied and resampled
        in one executor job, cached on the loop if nothing changed them
        meanwhile, and the snapshots built again: the same builder on a warm
        cache, so the templates are the ones an inline build makes. The store is
        read and the cache written only on the loop.

        A cycle whose trace changed during the job (trimmed, repaired, replaced)
        loses only its own result; a cache an import or a wipe reset loses all
        of them. Either way the misses are collected again under the same budget
        (``_MATCH_SEGMENT_ATTEMPTS`` jobs at most), so a trim of one cycle no
        longer sends every other template to the loop (PR #529 review)."""
        dt_key = float(round(used_dt, 2))
        # Traces a job could not resample: the build retries them inline and logs
        # why, as it always did, rather than another job.
        unresampled: set[tuple[Any, float]] = set()
        for _attempt in range(_MATCH_SEGMENT_ATTEMPTS):
            misses: list[tuple[CycleDict, Any]] = []
            _SEGMENT_MISSES.misses = misses
            try:
                snapshots = self.build_match_snapshots(used_dt)
            finally:
                _SEGMENT_MISSES.misses = None
            if not misses:
                return snapshots
            jobs: dict[tuple[Any, float], tuple[CycleDict, Any]] = {}
            for cycle, data in misses:
                key = (cycle.get("id"), dt_key)
                if key not in unresampled:
                    jobs.setdefault(key, (cycle, data))
            points = sum(
                max(len(data) if isinstance(data, list) else 0, _MATCH_SEGMENT_TRACE_POINTS)
                for _c, data in jobs.values()
            )
            if points <= _MATCH_SEGMENT_INLINE_POINTS:
                break
            cache = self._cached_sample_segments
            changed: set[Any] = set()
            token = object()
            watchers = self._segment_drop_watchers()
            watchers[token] = changed
            copies = [list(data) for _c, data in jobs.values()]
            try:
                segments = await self.hass.async_add_executor_job(
                    _resample_sample_traces, copies, used_dt
                )
            except Exception:  # pylint: disable=broad-exception-caught
                break
            finally:
                watchers.pop(token, None)
            if cache is not self._cached_sample_segments:
                continue  # reset by an import or a wipe: none of it is current
            for (key, (cycle, data)), seg in zip(jobs.items(), segments):
                # Trimmed, repaired or replaced meanwhile (a new list, or its
                # entries dropped): the next pass misses it again.
                if key[0] in changed or cycle.get("power_data") is not data:
                    continue
                if seg is None:
                    unresampled.add(key)
                    continue
                self._store_sample_segment(key, seg)
        return self.build_match_snapshots(used_dt)

    def _segment_drop_watchers(self) -> dict[object, set[Any]]:
        """The cycle-id sets of the template jobs in flight
        (:meth:`_async_match_snapshots`): :meth:`_drop_cached_sample_segments`
        adds each changed cycle to every one."""
        watchers = self.__dict__.get("_segment_drop_watchers_map")
        if watchers is None:
            watchers = self.__dict__.setdefault("_segment_drop_watchers_map", {})
        return cast(dict[object, set[Any]], watchers)

    def _segment_cache_lock(self) -> threading.Lock:
        """The sample-segment cache's lock (created on first use for bare fixtures)."""
        lock = self.__dict__.get("_sample_segment_lock")
        if lock is None:
            lock = self.__dict__.setdefault("_sample_segment_lock", threading.Lock())
        return cast(threading.Lock, lock)

    def _sample_segment_cache_cap(self) -> int:
        """Entries the sample-segment cache keeps.

        At least two grid steps per profile, so one match (one lookup per
        sample-template profile) never evicts its own entries; never below
        ``SAMPLE_SEGMENT_CACHE_MIN``.
        """
        profiles = self._data.get("profiles") if isinstance(self._data, dict) else None
        count = len(profiles) if isinstance(profiles, dict) else 0
        if MATCH_MEMBER_TEMPLATES and self.device_type in MATCH_MEMBER_DEVICE_TYPES:
            # Member templates (#486) cache up to MATCH_MEMBER_MAX members' segments
            # per profile as well.
            count += count * max(0, int(MATCH_MEMBER_MAX or 0))
        return max(SAMPLE_SEGMENT_CACHE_MIN, 2 * count)

    def _drop_cached_sample_segments(self, cycle_id: str) -> None:
        """Forget every cached segment of ``cycle_id`` (its trace changed).

        Iterates a copy under the lock: the Playground inserts from an executor
        thread, and a live walk raised "dictionary changed size during
        iteration" (audit PLAYGROUND-22).
        """
        with self._segment_cache_lock():
            for changed in self._segment_drop_watchers().values():
                changed.add(cycle_id)
            cache = self._cached_sample_segments
            for key in [k for k in list(cache) if k[0] == cycle_id]:
                cache.pop(key, None)

    async def async_match_profile(
        self,
        current_power_data: list[tuple[str, float]] | list[tuple[datetime, float]] | list[tuple[float, float]] | list[list[float]],
        current_duration: float,
        in_progress: bool = False,
        stop_threshold_w: float | None = None,
    ) -> MatchResult:
        """Run profile matching asynchronously in executor.

        ``in_progress`` marks a live, still-running cycle, which makes Stage 4
        compare the elapsed stretch against the same stretch of each candidate
        instead of against its complete duration/energy (#400). Defaults to False
        so the final match at cycle end - where the cycle IS complete - and every
        other caller keep their existing behaviour.

        ``stop_threshold_w`` lets the prefix-landscape guard drop longer candidates
        that have never paused below it (#424, ``profile_pauses_below``). Omitted,
        the guard behaves as before.
        """
        group_members: dict[str, list[str]] = {}
        member_snaps: dict[str, dict[str, Any]] = {}

        if not current_power_data:
            return MatchResult(None, 0.0, 0.0, None, [], False, 0.0)

        # The profile groups, as they are when called, before the first await
        # (PR #529 review): read after the trace preparation below, a group edit
        # made while it ran and undone during the scoring built the ranking from a
        # membership the caller never saw (the #530 check compares the groups it
        # read next to the call with those after it).
        call_groups = self._match_groups()
        call_generation = getattr(self, "_data_generation", 0)
        call_revision = self.profile_set_revision

        # 1. The trace, converted and resampled: in the executor once it is long,
        # where that is milliseconds per match (PR #529 review: a pinned 4 h cycle
        # at 2 s), a copy so a caller's list that grows meanwhile is read as
        # passed. A short one inline (``_MATCH_PREP_INLINE_READINGS``).
        try:
            if len(current_power_data) <= _MATCH_PREP_INLINE_READINGS:
                prepared = _prepare_match_trace(current_power_data)
            else:
                prepared = await self.hass.async_add_executor_job(
                    _prepare_match_trace, list(current_power_data)
                )
        except Exception as e:  # pylint: disable=broad-exception-caught
            self._logger.error("Preparation for async match failed: %s", e)
            return MatchResult(None, 0.0, 0.0, None, [], False, 0.0)
        if prepared is None:
            return MatchResult(None, 0.0, 0.0, None, [], False, 0.0)
        ts_arr, p_arr, current_power_list, used_dt = prepared

        # 2. The candidates, on the loop (the store's state is read here only;
        # uncached template resampling goes to the executor).
        try:
            snapshots = await self._async_match_snapshots(used_dt)
            # An import or Undo Import replaced the store during the preparation
            # or the template resampling: the groups read at the call are the
            # replaced data's, the templates the new data's. Mapped together they
            # make a family the store never held (PR #529 review), so the groups
            # are read again, with the templates (no await between them). So does
            # a profile renamed or deleted meanwhile (no new data generation): a
            # member renamed A -> C left the groups naming A, the templates C, and
            # the cohesive group was skipped (PR #529 review).
            if (
                getattr(self, "_data_generation", 0) != call_generation
                or self.profile_set_revision != call_revision
            ):
                call_groups = self._match_groups()

            # Stage 5: map cohesive near-duplicate groups to their members (loose
            # groups stay individual). The members are scored individually and the
            # family is collapsed after the worker. No-op without groups.
            snapshots, group_members, member_snaps = self._grouped_snapshots(
                snapshots, call_groups
            )

            config = {
                "min_duration_ratio": self._min_duration_ratio,
                "max_duration_ratio": self._max_duration_ratio,
                "dtw_bandwidth": self.dtw_bandwidth,
                "energy_mode": self.energy_mode,
                "in_progress": bool(in_progress),
                # Issue #486: the RAW trace for the washer rhythm term (the
                # resampled grid smears seconds-long spin spikes). Extracted in the
                # executor, not here on the loop.
                "spin_trace": (
                    (ts_arr, p_arr) if self.energy_mode == "integrated" else None
                ),
                # The live display-only rhythm term (#486 follow-up) is washing
                # machines only (MATCH_SPIN_DISPLAY_DEVICE_TYPES).
                **(
                    {} if self.device_type in MATCH_SPIN_DISPLAY_DEVICE_TYPES
                    else {"spin_weight_in_progress_display": 0.0}
                ),
                # Empty live; the Playground's replay config (see _matching_overrides).
                **self._matching_overrides(),
            }

        except Exception as e:  # pylint: disable=broad-exception-caught
            self._logger.error("Preparation for async match failed: %s", e)
            return MatchResult(None, 0.0, 0.0, None, [], False, 0.0)

        # 3. Run Heavy Logic in Executor. Guarded like the preparation above: the
        # cycle-end final match runs before the cycle is stored, so a raise here
        # must cost the match, never the cycle (audit MATCH-CORE-06).
        try:
            candidates = await self.hass.async_add_executor_job(
                analysis.compute_matches_worker,
                current_power_list,
                current_duration,
                cast(Any, snapshots),
                config
            )
        except Exception as e:  # pylint: disable=broad-exception-caught
            self._logger.error("Profile matching failed: %s", e)
            return MatchResult(None, 0.0, 0.0, None, [], False, 0.0)

        # 4. Process Result (Main Thread)
        if not candidates:
            profiles_count = len(self._data.get("profiles", {}))
            snapshots_count = len(snapshots) if 'snapshots' in dir() else 0
            self._logger.debug(
                "No profile match candidates: profiles=%d, snapshots=%d, "
                "duration=%.0fs. Possible reasons: duration ratio filter, "
                "no labeled cycles, or no profiles defined.",
                profiles_count,
                snapshots_count,
                current_duration
            )
            return MatchResult(None, 0.0, 0.0, None, [], False, 0.0, [], {}, is_confident_mismatch=True, mismatch_reason="all_rejected")

        # Stage 5, part 1 (#400): the members of a cohesive group were scored on
        # their own curves; collapse each family to its best-scoring member now.
        # Must happen BEFORE the ambiguity check - two members of the same family
        # sitting next to each other in the ranking is precisely what grouping
        # exists to stop reading as an ambiguous top-2.
        # Captured BEFORE the collapse: every member was scored on its own curve,
        # and the collapse drops all but the best sibling. This is the only place
        # the selected member's own blended score still exists (see
        # MatchResult.label_confidence).
        scored_by_name = {str(c.get("name")): c for c in candidates}
        durations = {k: c.get("profile_duration") for k, c in scored_by_name.items()}
        # Element 12's population, captured here for a related reason. The
        # collapse keeps only the best sibling of each cohesive family, so a
        # LONGER sibling's duration leaves the list entirely - and element 12 is
        # the ENDING gate's bar precisely while the match is ambiguous, which is
        # when Stage 5's own safeguards (member-fit backstop, overrun guard) are
        # saying the selected member may be the wrong one. Read from the
        # collapsed list the bar can be the selected member's shorter duration,
        # and the cycle ends while a longer sibling is still plausible - the
        # split direction item 330 exists to avoid. A superset can only ever
        # RAISE the bar, so this defers ends, never hastens them.
        pre_collapse_candidates = list(candidates)
        candidates = collapse_group_candidates(candidates, group_members)
        # The collapsed ranking before Stage 5 relabels its winner: a family keeps
        # its group name here, which the hazard contenders expand to its members.
        ranked_collapsed = candidates

        best = candidates[0]

        # Reconstruct MatchResult. Top-level ambiguity (safeguard #1): a close
        # group-vs-runner-up call is flagged so it goes to the uncertain/feedback
        # path, not a confident commit.
        margin, is_ambiguous = _ambiguity_from_candidates(candidates)
        # Issue #486, live member templates: the members choose the winner (and
        # its own margin is the ambiguity the switching rules read); the end gates
        # read the single-template ranking (_single_template_view,
        # _single_template_gate). Off (None) on every other path.
        single_view = (
            _single_template_view(pre_collapse_candidates, group_members)
            if in_progress else None
        )

        best_name = best["name"]
        best_duration = best["profile_duration"]
        member_confidence: float | None = None
        stage5_doubt = False
        # Stage 5: if a group won, pick the best-fitting member. Only a family's
        # own entry: a real profile named like its key is no group (PR #529 review).
        if _is_family_row(best, group_members):
            chosen, member_fit, member_dur = self._stage5_pick_member(
                current_power_list, current_duration, group_members[best_name], member_snaps,
                in_progress=in_progress,
                preferred=best.get("group_best_member"),
            )
            best_name = chosen
            if member_dur:
                best_duration = member_dur
            # The selected member's OWN blended pipeline score, for the label gate.
            # None when the member has no candidate record at all: `member_snaps`
            # holds every present member, including ones `compute_matches_worker`
            # rejected at the Stage-1 duration gate, so Stage 5 can select a member
            # the matcher itself refused to consider (measured: 2 of 267 group wins).
            _chosen_cand = scored_by_name.get(chosen)
            if _chosen_cand is not None:
                try:
                    member_confidence = float(_chosen_cand["score"])
                except (TypeError, ValueError, KeyError, OverflowError):
                    member_confidence = None
            # Safeguard #2: the group won but if the chosen member
            # does not individually fit reasonably (vs the group score), the real
            # program may be a different single profile -> treat as uncertain.
            # member_fit is a Stage-2-only score; best["score"] includes DTW-blend +
            # duration/energy agreement. Use 0.55× to avoid the threshold being
            # effectively too strict for DTW-boosted groups.
            #
            # This is a coarse "is the member nowhere near" backstop, NOT a
            # mislabel detector, and it must not be recalibrated into one. Measured
            # on the real corpus (267 group wins), member_fit/best["score"] has
            # median 0.877 whole-cycle and 1.018 mid-cycle - so the ratio is not a
            # stable ~0.75 as the "25-30% higher" note used to claim, it straddles
            # 1.0 and reaches 2.07 mid-cycle (member_fit warps the FULL trace
            # against the FULL template, while mid-cycle Stage 2 scored a prefix
            # pair). Worse, on the folds where Stage 5 picked the WRONG member the
            # ratio is *higher* than where it picked the right one (median 0.992 vs
            # 0.947), so no constant K separates them: sweeping K from 0.55 to 1.00
            # cost up to 53 correct labels to prevent 12 wrong ones. The label gate
            # uses MatchResult.label_confidence instead, which compares two
            # like-for-like blended scores.
            if member_fit is not None and best["score"] > 0 and member_fit < 0.55 * best["score"]:
                is_ambiguous = True
                stage5_doubt = True
            # Overrun guard: if the cycle has already outlasted the chosen member's
            # expected duration we may be running the longer group member — downgrade
            # to ambiguous so Smart Termination falls back to the power timeout.
            if best_duration and current_duration > best_duration * 1.05:
                is_ambiguous = True
                stage5_doubt = True
            # Relabel the winning candidate for the ranking / diagnostics, and carry
            # the Stage-5 provenance with it. `score` deliberately stays the group's
            # (i.e. the best-scoring sibling's) blended score: that is the number the
            # matcher decided on, and every live consumer - Smart Termination's
            # match_confidence_threshold, the ML end-guard's defer_finish_confidence,
            # the unmatch/divergence tracking, the ETA blend - is calibrated against
            # it. Lowering it here would silently re-tune end detection.
            #
            # What the cohesion gate does NOT make close is this blended score. It
            # bounds the *shape* spread (measured sibling Stage-2 spread: median
            # 0.068 whole-cycle), but Stage 4's duration/energy agreement exists
            # precisely to pull temperature/spin siblings apart, so the blended
            # spread is 2.3x wider (median 0.154, max 0.431). Hence
            # `stage5_member_score`: the selected member's own blended score, which
            # MatchResult.label_confidence gates labelling on. The ranking therefore
            # records all three numbers and never implies the chosen member earned
            # its sibling's score.
            candidates = [
                {
                    **best,
                    "name": best_name,
                    "profile_duration": best_duration,
                    "stage5_member_fit": member_fit,
                    "stage5_member_score": member_confidence,
                    "stage5_group": best["name"],
                },
                *candidates[1:],
            ]

        matched_phase = None
        if best_name:
            # Always resolve phase for the matched profile so phase sensors can
            # show user-assigned phase names even when confidence is moderate.
            matched_phase = self.check_phase_match(best_name, current_duration)

        # The #288 prefix-landscape term: a non-winning candidate much longer
        # than the matched profile whose shape matched well before Stage 4
        # penalised its duration, so the trace may be a prefix of that longer
        # program. Only the anti-crease finalize reads it (audit LIVE-18).
        pauses_fn: Callable[[str], bool | None] | None = None
        if stop_threshold_w is not None:
            pauses_fn = functools.partial(
                self.profile_pauses_below, stop_threshold_w=float(stop_threshold_w)
            )
        full_shape_hit = _match_prefix_ambiguity(
            candidates, best_duration or 0.0, pauses_fn
        )
        # Issue #486: the end gates read the single-template ranking, whole, unless
        # the member winner is confirmed (_member_gate_confirmed).
        gate: dict[str, Any] | None = None
        if single_view is not None:
            if _member_gate_confirmed(
                best, single_view, bool(is_ambiguous), pre_collapse_candidates
            ):
                gate = {"profile": best_name, "confidence": float(best["score"]),
                        "expected": float(best_duration or 0.0) or None,
                        "ambiguous": False, "prefix": bool(full_shape_hit),
                        "contenders": None}
            else:
                gate = self._single_template_gate(
                    single_view, current_power_list, float(current_duration or 0.0),
                    group_members, member_snaps, pauses_fn, durations,
                )
        # From the pre-collapse population, not just before the [:5] truncation
        # below: see `pre_collapse_candidates` above for why the collapse is the
        # more dangerous of the two filters here.
        longest_candidate_s = longest_candidate_duration(pre_collapse_candidates)
        # Audit item 2: this run's own expected duration from the gate profile's
        # nearest members, live member path only (the end gates' view).
        gate_run_expected: float | None = None
        if single_view is not None and gate:
            gate_run_expected = self._run_expected_for(
                gate.get("profile"), {str(s.get("name")): s for s in snapshots},
                current_power_list, float(current_duration or 0.0),
            )

        return MatchResult(
            best_name,
            best["score"],
            best_duration,
            matched_phase,
            candidates[:5],
            is_ambiguous,
            margin,
            ranking=candidates[:5],  # populate ranking (consumed for training snapshots)
            is_prefix_ambiguous_full_shape=full_shape_hit,
            member_confidence=member_confidence,
            longest_candidate_duration_s=longest_candidate_s,
            query_duration_s=float(current_duration or 0.0),
            gate_profile=gate["profile"] if gate else None,
            gate_confidence=gate["confidence"] if gate else None,
            gate_expected_duration=gate["expected"] if gate else None,
            gate_ambiguous=gate["ambiguous"] if gate else None,
            gate_prefix_full_shape=gate["prefix"] if gate else None,
            ambiguity_contenders=_ambiguity_contenders(
                ranked_collapsed, group_members, durations, best_name, best_duration,
                stage5_doubt,
            ),
            gate_contenders=gate.get("contenders") if gate else None,
            gate_run_expected=gate_run_expected,
            min_ratio_rejected=analysis.stage1_min_ratio_rejected(
                current_duration, snapshots, config
            ),
        )

    @staticmethod
    def _run_expected_for(
        name: str | None,
        snap_by_name: dict[str, dict[str, Any]],
        current_power: list[float],
        current_duration: float,
    ) -> float | None:
        """``analysis.nearest_member_duration`` for profile ``name``'s member
        templates (audit item 2); None without members. Never raises."""
        try:
            snap = snap_by_name.get(str(name)) if name else None
            members = snap.get("members") if isinstance(snap, dict) else None
            if not members:
                return None
            return analysis.nearest_member_duration(
                current_power, current_duration, members, duration_key="prog_s",
            )
        except Exception:  # noqa: BLE001 - a statistic must never break matching
            return None

    async def async_verify_alignment(
        self,
        profile_name: str,
        current_power_data: list[list[float]] | list[tuple[Any, ...]],
    ) -> tuple[bool, float, float]:
        """
        Verify if the current power trace aligns with an expected low-power region in the envelope.
        Returns: (is_confirmed_low_power, mapped_envelope_time, mapped_envelope_power)
        """
        if not current_power_data:
            return False, 0.0, 9999.0

        # "avg" can be a list of [t, p] (new) or [p, ...] (legacy); the shared helper
        # normalizes both to (time_grid, power) - identical to envelope_time_span so
        # the mapped position and the release span live on the same grid (#348).
        envelope = self.get_envelope(profile_name)
        curves = self._envelope_time_power(envelope)
        if curves is None:
            if envelope and envelope.get("avg"):
                self._logger.error(
                    "Malformed envelope 'avg' data for %s", profile_name
                )
            return False, 0.0, 9999.0
        env_time, env_power = curves

        # Resample the live trace onto the envelope's own time step BEFORE alignment,
        # so its sample index corresponds to elapsed SECONDS, not sample count (#350).
        # The worker warps power-vs-power; with no shared time axis an irregularly or
        # sparsely sampled tail (e.g. 0 W keepalives every off_delay) maps one grid
        # step per sample regardless of wall-clock, so the position crawls - and a
        # dense short prefix instead races to the end. Linear interpolation matches
        # the envelope build side so the two curves stay comparable.
        try:
            offsets = [float(x[0]) for x in current_power_data]
            powers = [float(x[1]) for x in current_power_data]
        except (TypeError, ValueError, IndexError, OverflowError):
            # A legacy ISO-timestamped trace (x[0] is a string) lands here. The
            # signature admits ``list[tuple[Any, ...]]``, so normalize through the
            # shared helper instead of bailing out: returning early skipped
            # alignment entirely, which silently reduced the legacy-envelope guard
            # in tests/repro/test_issue_112.py to a no-op. Production callers pass
            # offsets and never reach this branch, so the fast path is unchanged.
            normalized = power_data_to_offsets(
                cast(list[list[Any] | tuple[Any, ...]], current_power_data)
            )
            if not normalized:
                return False, 0.0, 9999.0
            try:
                offsets = [float(x[0]) for x in normalized]
                powers = [float(x[1]) for x in normalized]
            except (TypeError, ValueError, IndexError, OverflowError):
                return False, 0.0, 9999.0
        current_power_list = self._resample_trace_to_grid(offsets, powers, env_time)

        # Offload to worker
        mapped_time, mapped_power, score = await self.hass.async_add_executor_job(
            analysis.verify_profile_alignment_worker,
            current_power_list,
            env_power,
            env_time,
            self.dtw_bandwidth
        )

        # Verify if mapped power and alignment score indicate an expected low-power region.
        # Thresholds: Expected power < 15W, Alignment score > 0.4
        is_confirmed = (mapped_power < 15.0) and (score > 0.4)

        return is_confirmed, mapped_time, mapped_power


    def check_phase_match(self, profile_name: str, duration: float) -> str | None:
        """
        Check if the current duration aligns with a known phase in the profile.
        Returns the phase name (e.g., 'Rinse', 'Spin') or None.
        """
        profile = self._data["profiles"].get(profile_name)
        if not profile:
            return None

        phases = profile.get("phases", [])
        if not phases:
            return None

        # Guard against non-dict entries (legacy/malformed storage) and
        # None/non-numeric start values before sorting.
        phases_sorted = sorted(
            [p for p in phases if isinstance(p, dict)],
            key=lambda p: float(p.get("start") or 0),
        )

        last_matched: str | None = None
        for phase in phases_sorted:
            p_start = float(phase.get("start") or 0)
            p_end = float(phase.get("end") or 0)
            if p_end <= p_start:
                # Missing or zero end — phase range is invalid; skip silently.
                continue
            if p_start <= duration <= p_end:
                return str(phase.get("name", "Unknown"))
            if p_start <= duration:
                # Track the last phase whose start we have passed; used for gap fallback.
                last_matched = str(phase.get("name", "Unknown"))

        # Duration is outside explicit bounds — keep a label so entities avoid
        # falling back to generic running/starting states.
        if phases_sorted:
            if duration < float(phases_sorted[0].get("start") or 0):
                return str(phases_sorted[0].get("name", "Unknown"))
            # Return the phase that just ended (last_matched) when in a gap, or the
            # final phase when past all ranges, rather than always the absolute last.
            return last_matched or str(phases_sorted[-1].get("name", "Unknown"))

        return None



    async def create_profile(self, name: str, source_cycle_id: str) -> None:
        """Create a new profile from a cycle, real or imported.

        ``reference_cycles`` are searched too: an imported cycle (community store, or a
        historical import per issue #344) is a legitimate source for a brand-new profile,
        and for a history import it is the *primary* one - the whole point is to name the
        programs found in months of past data. Looking only in ``past_cycles`` made
        "Label -> Create new profile..." fail outright on those cycles.

        The envelope is rebuilt here rather than left for the next match or maintenance
        pass, so the profile is usable the moment it is created (mirroring
        :meth:`assign_profile_to_cycle`).
        """
        cycle, origin = self.find_stored_cycle(source_cycle_id)
        if not cycle:
            raise ValueError("Cycle not found")

        # The cycle may be moving here from another profile: that profile must not
        # keep it as its sample, and its envelope loses the cycle.
        leaving = cycle.get("profile_name")
        # The user named it, as in assign_profile_to_cycle: a later bulk Auto-label
        # must not overwrite it (register item 727a).
        if leaving and leaving != name and not cycle.get("original_auto_label"):
            if cycle.get("label_source", "") in _AUTO_LABEL_SOURCES:
                cycle["original_auto_label"] = leaving
        cycle["profile_name"] = name
        cycle["label_source"] = "manual"
        self.note_label_change()  # the correction check's token (PR #558 review)

        self._data.setdefault("profiles", {})[name] = {
            "avg_duration": cycle["duration"],
            # Copied from a run, never entered (PR #558 review): match_rules.entered_length.
            "duration_from_run": True,
            "sample_cycle_id": source_cycle_id,
        }
        if origin == "past":
            # Register item 727a, as in assign_profile_to_cycle: the new programme's
            # only run is the one it is named after.
            self.settle_promotion(cycle, may_promote=True, keep=leaving == name)

        if leaving and leaving != name:
            self.heal_profile_sample(leaving)
            await self.async_rebuild_envelope(leaving)
        await self.async_rebuild_envelope(name)
        # Save to persist the label
        await self.async_save()

    @property
    def has_real_profiles(self) -> bool:
        """True if at least one stored profile is backed by a cycle that counts as evidence.

        A profile with no cycle behind it cannot be matched, so this gates matching and
        the setup notifications. Imported reference cycles and backfilled history cycles
        count: an import-only install has zero `past_cycles` and is still fully matchable.
        Evidence-gated, so a profile whose only cycles the user has excluded reads as not
        matchable - which is what excluding them means.
        """
        profile_names = self._data.get("profiles", {}).keys()
        if not profile_names:
            return False
        assigned = {
            c.get("profile_name")
            for c in self.iter_evidence_cycles()
            if c.get("profile_name")
        }
        return bool(assigned.intersection(profile_names))

    def _profiles_fingerprint(self) -> tuple[Any, ...]:
        """Everything :meth:`list_profiles` reads, in a cheap comparable form.

        The summaries are rebuilt only when this changes, so the cache is correct
        by construction rather than relying on every mutation site to invalidate
        it. Building it is O(profiles + cycles) tuple work, far below the summary
        build it guards (audit PERF-01).
        """
        data = self._data
        raw_profiles = data.get("profiles", {})
        raw_envs = data.get("envelopes", {})
        past = data.get("past_cycles", [])
        prof_fp: tuple[Any, ...] = ()
        if isinstance(raw_profiles, dict):
            prof_fp = tuple(
                (
                    name,
                    id(meta),
                    meta.get("avg_duration"),
                    meta.get("min_duration"),
                    meta.get("max_duration"),
                    meta.get("sample_cycle_id"),
                )
                if isinstance(meta, dict)
                else (name, None)
                for name, meta in raw_profiles.items()
            )
        env_fp: tuple[Any, ...] = ()
        if isinstance(raw_envs, dict):
            env_fp = tuple(
                (name, id(env), env.get("updated") if isinstance(env, dict) else None)
                for name, env in raw_envs.items()
            )
        past_fp: tuple[Any, ...] = ()
        if isinstance(past, list):
            past_fp = tuple(
                (
                    c.get("profile_name"), c.get("start_time"), c.get("cost"),
                    # #579: water written onto a run later (an edit's re-read).
                    c.get("water_status"), c.get("water_l"), c.get("water_cost"),
                )
                for c in past
                if isinstance(c, dict)
            )
        ref_fp = tuple(c.get("profile_name") for c in self.get_reference_cycles())
        bf_fp = tuple(c.get("profile_name") for c in self.get_backfill_cycles())
        return (
            id(raw_profiles), prof_fp, id(raw_envs), env_fp, id(past), past_fp,
            ref_fp, bf_fp,
        )

    def _profile_summaries(self) -> tuple[list[JSONDict], dict[str, JSONDict]]:
        """Cached profile summaries (sorted list + by-name map); see list_profiles.

        Every entity write used to rebuild every profile's statistics: ``get_profile``
        was ``list_profiles()`` plus a scan, called 3x per profile sensor per power
        reading, so a 13-profile washer spent ~200 ms of event loop per reading
        (audit PERF-01). Returned rows are shared; callers get copies.
        """
        fingerprint = self._profiles_fingerprint()
        cached = getattr(self, "_profile_summary_cache", None)
        if cached is not None and cached[0] == fingerprint:
            return cached[1], cached[2]
        rows = self._build_profile_summaries()
        by_name = {row["name"]: row for row in rows}
        self._profile_summary_cache = (fingerprint, rows, by_name)
        return rows, by_name

    def profile_summaries_revision(self) -> object:
        """A token that is a new object whenever the profile summaries are rebuilt.

        Compare with ``is``. The per-profile sensors read only the summaries and
        the envelopes, both covered by the summary cache's fingerprint, so they
        need a state write only when this changes (register item 456). The caller
        holds the old token, which keeps its identity unique.
        """
        return self._profile_summaries()[0]

    def _build_profile_summaries(self) -> list[JSONDict]:
        """Build one summary per profile in a single pass over the cycle lists."""
        profiles: list[JSONDict] = []
        raw_profiles = self._data.get("profiles", {})
        profiles_map = (
            cast(dict[str, Any], raw_profiles) if isinstance(raw_profiles, dict) else {}
        )
        cycles_by_profile: dict[str, list[CycleDict]] = {}
        for c in self._data.get("past_cycles", []):
            if isinstance(c, dict):
                cycles_by_profile.setdefault(c.get("profile_name"), []).append(c)
        reference_names = {
            c.get("profile_name") for c in self.get_reference_cycles() if isinstance(c, dict)
        }
        backfill_counts: dict[Any, int] = {}
        for c in self.get_backfill_cycles():
            if isinstance(c, dict):
                key = c.get("profile_name")
                backfill_counts[key] = backfill_counts.get(key, 0) + 1

        for name, data in profiles_map.items():
            profile_meta = cast(JSONDict, data) if isinstance(data, dict) else {}

            # Calculate count and last_run
            p_cycles = cycles_by_profile.get(name, [])
            cycle_count = len(p_cycles)

            last_run = None
            if p_cycles:
                last_c = max(p_cycles, key=lambda x: x.get("start_time", ""))
                last_run = last_c.get("start_time")

            # Fetch envelope stats
            envelope = self.get_envelope(name)
            avg_energy = envelope.get("avg_energy") if envelope else None
            duration_std_dev = envelope.get("duration_std_dev") if envelope else None

            # Per-profile cost aggregates from frozen per-cycle costs. Never raises;
            # both default to None when no cycle carries a cost.
            avg_cost: float | None = None
            total_cost: float | None = None
            try:
                costs = [float(c["cost"]) for c in p_cycles if c.get("cost") is not None]
                if costs:
                    total_cost = round(sum(costs), 4)
                    avg_cost = round(sum(costs) / len(costs), 4)
            except Exception:  # noqa: BLE001
                avg_cost = None
                total_cost = None

            # #579: water per program, over the runs with a meter total. Display
            # only; absent (None) until a run of this program has one.
            water = profile_water_stats(p_cycles)

            # Downsampled power signature (the profile's real average power curve),
            # for the profile-card mini graph. Small (<=40 pts), power values only.
            sig_curve: list[float] = []
            try:
                avg_pts = (envelope or {}).get("avg") or []
                ps = [
                    float(p[1]) for p in avg_pts
                    if isinstance(p, (list, tuple)) and len(p) >= 2
                ]
                if not ps:  # legacy flat [p, ...] envelopes
                    ps = [float(x) for x in avg_pts if isinstance(x, (int, float))]
                if len(ps) > 40:
                    step = (len(ps) - 1) / 39.0
                    sig_curve = [ps[round(i * step)] for i in range(40)]
                else:
                    sig_curve = ps
            except Exception:  # noqa: BLE001
                sig_curve = []

            profiles.append(
                {
                    "name": name,
                    "avg_duration": profile_meta.get("avg_duration", 0),
                    "min_duration": profile_meta.get("min_duration", 0),
                    "max_duration": profile_meta.get("max_duration", 0),
                    "sample_cycle_id": profile_meta.get("sample_cycle_id"),
                    "cycle_count": cycle_count,
                    "last_run": last_run,
                    "avg_energy": avg_energy,
                    "duration_std_dev": duration_std_dev,
                    "avg_cost": avg_cost,
                    "total_cost": total_cost,
                    **water,
                    "signature_curve": sig_curve,
                    "is_imported": name in reference_names,
                    # Cycles recovered from imported history (#344). Reported separately
                    # from cycle_count, which counts only real observed cycles, so a
                    # profile built purely from backfilled history does not look empty.
                    "backfill_count": backfill_counts.get(name, 0),
                }
            )
        return sorted(profiles, key=lambda p: profile_sort_key(p.get("name", "")))

    def list_profiles(self) -> list[dict[str, Any]]:
        """List all profiles with metadata (copies of the cached summaries)."""
        rows, _by_name = self._profile_summaries()
        return [dict(row) for row in rows]

    def matcher_label_counts(self) -> dict[str, int]:
        """Per profile: observed cycles the matcher labelled on its own (STORE-21).

        Only ``past_cycles`` (cycles recorded on this appliance) whose label came
        from the matcher (``_AUTO_LABEL_SOURCES``); a label the user set or
        corrected is the user's decision, not matcher evidence. Local only: shown
        on imported program cards so an import that never fits can be pruned.
        """
        counts: dict[str, int] = {}
        for cycle in self._data.get("past_cycles", []) or []:
            if not isinstance(cycle, dict):
                continue
            name = cycle.get("profile_name")
            if name and cycle.get("label_source") in _AUTO_LABEL_SOURCES:
                counts[name] = counts.get(name, 0) + 1
        return counts

    async def create_profile_standalone(
        self,
        name: str,
        reference_cycle_id: str | None = None,
        avg_duration: float | None = None,
    ) -> None:
        """Create a profile without immediately labeling a cycle.
        If reference_cycle_id is provided, use that cycle's characteristics.
        If avg_duration is provided (and no reference cycle), use it as baseline."""
        if name in self._data.get("profiles", {}):
            raise ValueError(f"Profile '{name}' already exists")

        profile_data: JSONDict = {}
        labelled_past: CycleDict | None = None
        if reference_cycle_id:
            cycle, origin = self.find_stored_cycle(reference_cycle_id)
            if cycle:
                profile_data = {
                    "avg_duration": cycle["duration"],
                    "duration_from_run": True,  # copied, not entered (PR #558 review)
                    "sample_cycle_id": reference_cycle_id,
                }
                # Label the reference cycle with the new profile so that
                # statistics are immediately populated after creation. The user
                # picked it, so the label is theirs (register item 727a).
                if not cycle.get("profile_name"):
                    cycle["profile_name"] = name
                    cycle["label_source"] = "manual"
                    if origin == "past":
                        labelled_past = cycle
        elif avg_duration is not None and avg_duration > 0:
            # The entered length is also the hand-set one a no-evidence rebuild
            # returns to, as an edit stores it (PR #558 review).
            profile_data = {
                "avg_duration": float(avg_duration),
                "set_duration": float(avg_duration),
            }

        # Create profile with minimal data (will be updated when cycles are labeled)
        profile_data.setdefault("phases", [])
        self._data.setdefault("profiles", {})[name] = profile_data
        # The matcher's candidates changed: the correction check's token moves
        # (PR #558 review), as on delete.
        self.note_label_change()
        # A reference cycle that already belongs to another programme seeds the
        # duration only: as the sample it would make this profile a copy of that
        # programme's run in the matcher (the state the setup repair clears).
        self.heal_profile_sample(name)
        if labelled_past is not None:
            # Register item 727a, as in assign_profile_to_cycle.
            self.settle_promotion(labelled_past, may_promote=True)

        # Build the envelope from any already-labeled cycles (e.g. reference cycle above)
        await self.async_rebuild_envelope(name)

        await self.async_save()
        self._logger.info("Created standalone profile '%s'", name)

    def learned_duration_profiles(self) -> set[str]:
        """Profiles whose ``avg_duration`` the envelope rebuild computes (#158).

        The rebuild's own test (:func:`shapes_profile`): an evidence cycle
        labelled with the profile that completed (or was force-stopped), ran for
        over a minute and was no Cancel (PR #558 review). For these the stored
        duration is derived from the cycles; a hand edit cannot stick.
        """
        out: set[str] = set()
        for cycle in self.iter_evidence_cycles():
            if not isinstance(cycle, dict):
                continue
            name = cycle.get("profile_name")
            if not name:
                continue
            try:
                shaped = shapes_profile(
                    {**cycle, "duration": float(cycle.get("duration") or 0.0)}, name
                )
            except (TypeError, ValueError, OverflowError):
                continue
            if shaped:
                out.add(str(name))
        return out

    async def update_profile(
        self, old_name: str, new_name: str, avg_duration: float | None = None
    ) -> int:
        """Update a profile's name and/or average duration.
        Returns number of cycles updated (if renamed)."""
        profiles = self._data.get("profiles", {})
        if old_name not in profiles:
            raise ValueError(f"Profile '{old_name}' not found")

        # Handle Rename
        renamed = False
        if new_name != old_name:
            if new_name in profiles:
                raise ValueError(f"Profile '{new_name}' already exists")

            # Rename in profiles dict
            profiles[new_name] = profiles.pop(old_name)
            self._profile_left()

            # Rename in envelopes
            if "envelopes" in self._data and old_name in self._data["envelopes"]:
                self._data["envelopes"][new_name] = self._data["envelopes"].pop(
                    old_name
                )

            renamed = True

        target_name = new_name if renamed else old_name

        # Handle Duration Update. A profile with cycles has its duration computed
        # by every envelope rebuild, so a hand-set value lasted only until the next
        # cycle (#158); the panel shows that duration read-only and this refuses it.
        learned = self.learned_duration_profiles()
        if avg_duration is not None and avg_duration > 0 and (
            old_name in learned or target_name in learned
        ):
            self._logger.info(
                "Ignored a manual duration for '%s': it is computed from its cycles",
                target_name,
            )
        elif avg_duration is not None and avg_duration > 0:
            profiles[target_name]["avg_duration"] = float(avg_duration)
            # A new hand length, and the one the programme returns to when no run
            # shapes it: a run already holding the sample (an interrupted one) means
            # no first run records it later (PR #558 review).
            profiles[target_name]["set_duration"] = float(avg_duration)
            profiles[target_name].pop("duration_from_run", None)
            self._logger.info(
                "Updated baseline duration for '%s' to %ss",
                target_name,
                avg_duration,
            )

        # Update cycles and feedback if renamed
        count = 0
        if renamed:
            # 1. Update every stored cycle (imports and backfills carry profile_name
            #    too; leaving them under the old name orphans them from the matcher).
            for cycle in self.iter_stored_cycles():
                if cycle.get("profile_name") == old_name:
                    cycle["profile_name"] = new_name
                    count += 1

            # 2. Update pending feedback
            pending = self.get_pending_feedback()
            for req in pending.values():
                _remap_review_request(req, {old_name: new_name})

            # 3. Update feedback history
            history = self.get_feedback_history()
            for record in history.values():
                if record.get("original_detected_profile") == old_name:
                    record["original_detected_profile"] = new_name
                if record.get("corrected_profile") == old_name:
                    record["corrected_profile"] = new_name

            # 4. Update group membership (rename the member in any group)
            for g in self._data.get("profile_groups", {}).values():
                mems = g.get("members") if isinstance(g, dict) else None
                if isinstance(mems, list) and old_name in mems:
                    g["members"] = [new_name if m == old_name else m for m in mems]

            # 5. The maintenance tasks this program marks done (#480).
            self._rename_maintenance_program(old_name, new_name)

            self._logger.info(
                "Renamed profile '%s' to '%s', updated %s cycles and associated feedback",
                old_name,
                new_name,
                count,
            )

        await self.async_save()
        return count

    async def delete_profile(self, name: str, unlabel_cycles: bool = True) -> int:
        """Delete a profile.
        If unlabel_cycles=True, removes profile label from cycles.
        If unlabel_cycles=False, cycles keep the label (orphaned).
        Returns number of cycles affected."""
        if name not in self._data.get("profiles", {}):
            raise ValueError(f"Profile '{name}' not found")

        # Delete profile, and its envelope with it: nothing else removed it, so the
        # orphan stayed in storage and in exports (audit ML-09).
        del self._data["profiles"][name]
        self.note_label_change()  # the correction check's token (PR #558 review)
        self._profile_left()
        envelopes = self._data.get("envelopes")
        if isinstance(envelopes, dict):
            envelopes.pop(name, None)

        # Handle cycles from every list: imported and backfilled cycles carry
        # profile_name too, so they would otherwise keep a dangling label for a
        # deleted profile.
        count = 0
        past = {id(c) for c in self.get_past_cycles()}
        for cycle in self.iter_stored_cycles():
            if cycle.get("profile_name") == name:
                if unlabel_cycles:
                    cycle["profile_name"] = None
                    if id(cycle) in past:
                        # A run its label promoted is interrupted again (item 727a).
                        self.settle_promotion(cycle, may_promote=False)
                count += 1
        self._rename_maintenance_program(name, None)  # #480

        await self.async_save()
        action = "unlabeled" if unlabel_cycles else "orphaned"
        self._logger.info("Deleted profile '%s', %s %s cycles", name, action, count)
        return count

    async def clear_all_data(self) -> None:
        """Clear all profiles, cycle data, and derived state."""
        # A replacement like an import: work taken from the old data (Apply all's
        # selection, a pass in flight) must see it (PR #529 review).
        self._data_generation = getattr(self, "_data_generation", 0) + 1
        self._data["past_cycles"] = []
        self._data["reference_cycles"] = []
        self._data["backfill_cycles"] = []
        self._data["profiles"] = {}
        self._data["envelopes"] = {}
        self._data["suggestions"] = {}
        self._data["locked_suggestions"] = []
        self._data["feedback_history"] = {}
        self._data["pending_feedback"] = {}
        self._data["auto_adjustments"] = []
        self._active_data = {}
        # Newer persisted state must also be wiped, else a "wipe all" leaves trained
        # models, groups and histories behind. The two lifetime
        # odometers are the documented exception - see the note below.
        self._data["custom_phases"] = []
        self._data["ml_model_versions"] = {}
        self._data["profile_groups"] = {}
        self._data["maintenance_log"] = []
        self._data["maintenance_programs"] = {}  # names the profiles wiped above
        self._data.pop("armed_program", None)
        self._data["playground_presets"] = {}
        # State of the ML parts removed in 0.5.8 (storage v17 drops it on load; an
        # older wholesale import can bring it back, inert).
        self._data.pop("matching_config", None)
        self._data.pop("match_ranking_history", None)
        self._data["ml_last_training_run"] = None
        self._data["ml_training_history"] = {}
        # The two lifetime odometers deliberately SURVIVE a wipe (#414). They record
        # what the appliance has done, not what WashData has stored: the cycle count
        # now drives the maintenance reminders (and any external "every N cycles"
        # task), and the energy total backs a TOTAL_INCREASING Energy-dashboard
        # sensor where a silent reset reads as a meter replacement. Both remain
        # correctable by hand - the panel's Maintenance tab edits the cycle count.
        self._data["settings_changelog"] = []
        self._data.pop("settings_sources", None)
        self._data["suggestion_apply_cycle_count"] = 0
        self._data["cadence_summaries"] = []
        self._cached_sample_segments = {}
        self._cohesion_cache = {}
        self._cohesion_cache_generation += 1
        await self.async_save()
        await self._async_write_active()
        self._logger.info("Cleared all WashData storage")

    def settle_promotion(
        self, cycle: CycleDict, *, may_promote: bool, keep: bool = False,
        set_length_s: float | None = None, filed_duration_s: Any = None,
    ) -> str | None:
        """A stored run's status after its label changed (register items 725, 727a).

        ``match_rules.promotion_change`` on ``cycle`` as now labelled, against that
        programme's length without it (``programme_length_s`` with ``exclude_id``),
        read after the caller seeded the profile. A programme with nothing to
        compare (no other labelled run and no stated length) takes the run as
        named; one whose other runs all stopped short has no length and promotes
        nothing. ``may_promote``: the label is the user's, on a cycle of
        ``past_cycles``; the minima are the live detector's (``detector_config``,
        pushed in by the manager), and without them nothing is promoted.
        ``keep``: neither the label nor the run moved. ``set_length_s``: the
        profile's length as it was before the caller seeded it from this run (a
        length set by hand), used in place of the seeded one. ``filed_duration_s``:
        the run's length before a review corrected it, which decides whether only
        the Completion Minimum filed it interrupted. A promotion marks
        ``status_promoted = "user_label"``; a revert restores ``interrupted`` and
        drops the marker (``cycle_end`` marks the manager's item 725 promotion).
        Only the status and the marker change: the odometer, lifetime energy and
        cost, the maintenance log and notifications never follow a later change.
        Synchronous, no rebuild, no save; the caller rebuilds the label's envelope
        afterwards. Returns ``match_rules.PROMOTE`` / ``REVERT`` or None.
        """
        if not isinstance(cycle, dict):
            return None
        if filed_duration_s is None:
            # A review corrected the length earlier: the run was filed with this
            # one (PR #558 review).
            filed_duration_s = cycle.get("filed_duration")
        if cycle.get("status_promoted") and cycle.get("status") != "completed":
            cycle.pop("status_promoted", None)  # stale: the status moved on its own
        label = cycle.get("profile_name")
        programme: float | None = None
        if label:
            profiles = self.get_profiles()
            if set_length_s is not None and isinstance(profiles, dict):
                profiles = {**profiles, str(label): {
                    **(profiles.get(str(label)) or {}), "avg_duration": set_length_s,
                }}
            programme = match_rules.programme_length_s(
                self, str(label), profiles, exclude_id=cycle.get("id")
            )
            if programme is None and not self.get_profile_labeled_count(
                str(label), exclude_id=cycle.get("id"), every_list=True
            ):
                # Nothing to compare: the run is the programme as named. Runs that
                # all stopped short leave no length, so nothing is promoted.
                programme = match_rules.profile_duration(cycle.get("duration"))
        cfg = getattr(self, "detector_config", None)
        # The minima that filed the run, not today's (PR #558 review).
        filed = match_rules.filed_minima(cycle, (
            getattr(cfg, "interrupted_min_seconds", None),
            getattr(cfg, "completion_min_seconds", None),
        ))
        change = match_rules.promotion_change(
            cycle, programme,
            may_promote=may_promote, keep=keep,
            interrupted_min_s=filed[0],
            completion_min_s=filed[1],
            filed_duration_s=filed_duration_s,
        )
        if change == match_rules.PROMOTE:
            cycle["status"] = "completed"
            cycle["status_promoted"] = "user_label"
            # Its intervals were dropped at its end: kept apart from the marker,
            # which a trim or merge clears (PR #558 review).
            cycle["no_cadence"] = True
            self._logger.info(
                "Cycle %s of %.0fs is under the Completion Minimum but ran program "
                "'%s' to its length: counted as finished now that it is labelled.",
                cycle.get("id"), float(cycle.get("duration") or 0.0), label,
            )
        elif change == match_rules.REVERT:
            cycle["status"] = "interrupted"
            cycle.pop("status_promoted", None)
            self._logger.info(
                "Cycle %s is interrupted again: its label %r no longer makes it a "
                "finished run.", cycle.get("id"), label,
            )
        if change is not None:
            self._status_generation = self.status_generation + 1
        return change

    def note_label_change(self) -> None:
        """A label moved: the correction check's evidence token changes with it."""
        self._label_generation = self.label_generation + 1

    def keep_entered_length(self, profile_name: str, cycle_id: str) -> float | None:
        """Before a run first shapes ``profile_name`` (no sample yet): the length the
        user entered, kept apart as ``set_duration`` so the program goes back to it
        when the last run it learned from leaves (PR #558 review: an unlabelled
        promotion left its own length behind). ``set_duration`` wins; an
        ``avg_duration`` counts only on a program no run has shaped (one from before
        ``set_duration``), never one learned from another run. Returns that length."""
        profile = self._data.get("profiles", {}).get(profile_name)
        if not isinstance(profile, dict) or profile.get("sample_cycle_id"):
            return None
        set_length = match_rules.profile_duration(profile.get("set_duration"))
        if set_length is None and not self.get_profile_labeled_count(
            profile_name, exclude_id=cycle_id, every_list=True
        ):
            set_length = match_rules.entered_length(profile)
        if set_length is not None:
            profile["set_duration"] = set_length
        return set_length

    async def assign_profile_to_cycle(
        self, cycle_id: str, profile_name: str | None
    ) -> None:
        """Assign an existing profile to a cycle. Rebuilds envelope."""
        old_profile = None
        found, origin = self.find_stored_cycle(cycle_id)
        if found is None:
            raise ValueError(f"Cycle {cycle_id} not found")
        if origin != "past":
            # An imported store recording or a backfilled history cycle (separate lists,
            # never in usage stats): relabelling just moves which profile's template it
            # seeds.
            await self._assign_reference_cycle_profile(found, profile_name)
            return
        cycle = found

        # Track old profile for envelope rebuild
        old_profile = cycle.get("profile_name")

        if profile_name and profile_name not in self._data.get("profiles", {}):
            raise ValueError(f"Profile '{profile_name}' not found. Create it first.")

        # Preserve original auto-assigned label before first manual relabeling
        if profile_name and old_profile and not cycle.get("original_auto_label"):
            orig_src = cycle.get("label_source", "")
            if orig_src in _AUTO_LABEL_SOURCES:
                cycle["original_auto_label"] = old_profile

        # Update cycle
        cycle["profile_name"] = profile_name if profile_name else None
        cycle["label_source"] = "manual" if profile_name else None
        self.note_label_change()

        # Update profile metadata if this is the first cycle
        set_length: float | None = None
        if profile_name:
            profile = self._data["profiles"][profile_name]
            if not profile.get("sample_cycle_id"):
                # A length set by hand is what the promotion below compares the
                # run with, not the run's own duration seeded here (PR #558 review).
                # The one kept apart wins; avg_duration is that length only on a
                # program no run has shaped yet (one from before set_duration), else
                # a run's learned length replaced the one set by hand (PR #558 review).
                set_length = self.keep_entered_length(profile_name, cycle_id)
                profile["sample_cycle_id"] = cycle_id
                profile["avg_duration"] = cycle["duration"]
                if set_length is None:
                    profile["duration_from_run"] = True
            self.heal_profile_sample(profile_name)

        # The profile this cycle left must not keep it as its sample: with no other
        # cycle it had no envelope, so the moved run stayed its whole matching template
        # (the rebuild below re-points only a profile with cycles left to build from).
        if old_profile and old_profile != profile_name:
            self.heal_profile_sample(old_profile)

        # Register item 727a: a short run the Completion Minimum alone filed as
        # interrupted counts as finished once the user names a programme it ran to
        # length (the same label again promotes a run labelled before 0.6.3, and
        # never reverts one). Unlabelled, or named a programme it is an underrun
        # of, a promoted run is interrupted again. Before the rebuilds, so the
        # envelope learns from it.
        self.settle_promotion(
            cycle,
            may_promote=bool(profile_name),
            keep=bool(profile_name) and profile_name == old_profile,
            set_length_s=set_length,
        )
        if set_length is not None and cycle.get("status") == "interrupted":
            # An underrun of the length set by hand: that length stays the
            # program's, else naming the same program again compared the run with
            # its own duration and counted it as finished (PR #558 review).
            self._data["profiles"][profile_name]["avg_duration"] = set_length

        # Rebuild envelopes for affected profiles
        if old_profile and old_profile != profile_name:
            await self.async_rebuild_envelope(old_profile)  # Old profile lost a cycle
        if profile_name:
            await self.async_rebuild_envelope(profile_name)  # New profile gained a cycle
            # Retention after labelling: only the debug-trace rule is left (item 463).
            await self.async_enforce_retention()

        await self.async_save()
        self._logger.info("Assigned profile '%s' to cycle %s", profile_name, cycle_id)
        # Trigger smart processing to potentially merge now-labeled cycle
        await self.async_smart_process_history()

    def _relabel_non_real_cycle(
        self, ref: CycleDict, profile_name: str | None
    ) -> set[str]:
        """Move a non-real cycle onto a profile, returning the envelopes to rebuild.

        The bookkeeping half of :meth:`_assign_reference_cycle_profile`, split out so a
        bulk caller (:meth:`auto_label_cycles`) can apply it to many cycles and then
        rebuild and save **once** instead of per cycle - the same batching the real-cycle
        path uses, and the difference between one store write and one per imported cycle.

        Synchronous and self-contained: it validates the target, moves the label, heals a
        stale ``sample_cycle_id`` on the profile the cycle is leaving
        (:meth:`heal_profile_sample`: re-pointed at its own cycle, else cleared), and drops that
        profile outright when nothing is left in it (mirrors `_delete_non_real_cycle`;
        without it a sampleless profile would later be re-populated by sample repair
        stealing an unrelated real cycle). Returns the names whose envelope the caller
        must rebuild - a profile this dropped is deliberately absent from that set.
        """
        if profile_name and profile_name not in self._data.get("profiles", {}):
            raise ValueError(f"Profile '{profile_name}' not found. Create it first.")
        old_profile = ref.get("profile_name")
        ref["profile_name"] = profile_name if profile_name else None
        # A reference label decides matchability too (PR #558 review).
        self.note_label_change()
        touched: set[str] = set()
        if old_profile and old_profile != profile_name:
            # Re-point (or clear) a sample that was this cycle, as the real path does.
            self.heal_profile_sample(old_profile)
            old_has_cycles = any(
                c.get("profile_name") == old_profile
                for c in self.iter_stored_cycles()
            )
            if old_has_cycles:
                touched.add(old_profile)
            else:
                if self._data.get("profiles", {}).pop(old_profile, None) is not None:
                    self._profile_left()
                self._data.get("envelopes", {}).pop(old_profile, None)
                self._rename_maintenance_program(old_profile, None)  # #480
        if profile_name:
            touched.add(profile_name)
        return touched

    async def _assign_reference_cycle_profile(
        self, ref: CycleDict, profile_name: str | None
    ) -> None:
        """Reassign a non-real cycle - an imported store recording or a backfilled
        history cycle - to a different profile.

        The cycle stays in its own list (out of usage stats); only which profile envelope
        it seeds changes. Rebuilds the old and new envelopes. ``profile_name=None`` clears
        the label (the cycle then seeds nothing).

        This is the *manual* (user-driven) relabel path, so it stamps provenance exactly
        like the real-cycle path in ``assign_profile_to_cycle``: preserve the original
        auto-guess once, then mark the label ``manual``. Without the manual stamp a later
        ``auto_label_cycles(overwrite=True)`` would still see an auto ``label_source`` on a
        backfilled cycle and silently overwrite the user's correction.
        """
        old_profile = ref.get("profile_name")
        # Preserve the original auto-assigned label before the first manual relabel.
        if profile_name and old_profile and not ref.get("original_auto_label"):
            if ref.get("label_source", "") in _AUTO_LABEL_SOURCES:
                ref["original_auto_label"] = old_profile
        touched = self._relabel_non_real_cycle(ref, profile_name)
        # _relabel_non_real_cycle only moves profile_name (it is shared with the auto
        # bulk path, which sets its own source); stamp the manual provenance here.
        ref["label_source"] = "manual" if profile_name else None
        for name in touched:
            await self.async_rebuild_envelope(name)
        await self.async_save()
        self._logger.info(
            "Reassigned imported reference cycle %s to profile '%s'",
            ref.get("id"), profile_name,
        )

    async def auto_label_cycles(
        self,
        confidence_threshold: float = 0.75,
        overwrite: bool = False,
        *,
        progress: Callable[[int, int], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, int]:
        """Auto-label cycles retroactively using profile matching.

        Args:
            confidence_threshold: Min confidence to apply a label.
            overwrite: If True, re-evaluates already labeled cycles.
            progress: ``(done, total)`` before each cycle (the registry task).
            should_cancel: polled before each cycle; True stops the pass, keeping
                the labels applied so far.

        Returns stats: {labeled: int, relabeled: int, skipped: int, total: int}

        Covers **backfilled history cycles** (#344) as well as real ones. Nobody remembers
        which wash was Eco 40 six months later, so an import that left dozens of unnamed
        cycles to hand-label would be barely better than no import at all. The gate is the
        same for both (``confidence >= threshold`` and not ambiguous), but a backfilled
        cycle is written through :meth:`_relabel_non_real_cycle` rather than mutated like a
        real one, because moving one off a profile has to clear a stale sample pointer and
        may leave that profile empty.

        A label applied here is stamped ``auto_label_backfill``, distinct from the
        real-cycle ``auto_label_service``. That distinction matters: an auto-labelled
        backfill cycle immediately feeds its profile's envelope, so a wrong guess shifts
        what later cycles match against, and the marker is what makes that recoverable -
        by the user or by a later pass - rather than indistinguishable from a confirmed
        label.

        NB on a fresh install with no profiles there is nothing to match against, so the
        real sequence is "hand-label a couple, then auto-label the rest": each label
        strengthens the envelope the next batch matches against. There is no
        self-matching circularity - with ``overwrite=False`` only unlabelled cycles are
        touched, and an unlabelled cycle is in no envelope yet.
        """
        stats = {"labeled": 0, "relabeled": 0, "skipped": 0, "total": 0}

        # (cycle, is_backfill) so the write path can differ while the gate does not.
        candidates: list[tuple[CycleDict, bool]] = [
            *((c, False) for c in self._data.get("past_cycles", [])),
            *((c, True) for c in self.get_backfill_cycles()),
        ]
        if not overwrite:
            candidates = [(c, b) for c, b in candidates if not c.get("profile_name")]

        stats["total"] = len(candidates)
        # Envelopes are rebuilt once at the end, not per cycle: this is a bulk pass and
        # `_assign_reference_cycle_profile`'s per-call rebuild+save would mean one whole
        # store write per imported cycle.
        touched: set[str] = set()

        for done, (cycle, is_backfill) in enumerate(candidates):
            if should_cancel is not None and should_cancel():
                stats["cancelled"] = 1
                break
            if progress is not None:
                progress(done, len(candidates))
            # Never overwrite a user's manual label, even with overwrite=True: a manual
            # correction is exactly the ground truth this pass should defer to (real and
            # non-real alike - the non-real manual relabel now stamps this too).
            if cycle.get("label_source") == "manual":
                stats["skipped"] += 1
                continue
            # A Cancel is never labelled, at its end or here (item 753, PR #558
            # review): it would count toward the programme's statistics.
            if cycle.get("termination_reason") == TerminationReason.USER_CANCEL:
                stats["skipped"] += 1
                continue

            # Reconstruct power data for matching
            power_data = decompress_power_data(cycle)
            if not power_data or len(power_data) < 10:
                stats["skipped"] += 1
                continue

            # Try to match
            result = await self.async_match_profile(power_data, cycle["duration"])

            # The match awaited the executor. A cycle deleted, merged or split
            # away meanwhile (the delete action and the panel's per-cycle edits
            # take no write lock) is not labelled, so no profile is rebuilt for a
            # cycle the store no longer holds.
            pool = (
                self.get_backfill_cycles() if is_backfill
                else self._data.get("past_cycles", [])
            )
            if not any(c is cycle for c in pool):
                stats["skipped"] += 1
                continue
            # Nor one the user labelled while it matched (the label handler takes no
            # write lock): a manual label, or any label when this pass only fills
            # unlabelled cycles (PR #558 review).
            if cycle.get("label_source") == "manual" or (
                not overwrite and cycle.get("profile_name")
            ):
                stats["skipped"] += 1
                continue

            # The same verdict the cycle-end labeller applies (item 387c).
            if label_verdict(result, confidence_threshold)[0]:
                current_label = cycle.get("profile_name")
                # Sanitize: strip heavy current/sample arrays before persisting.
                ranking_top5 = [
                    {
                        "name": c.get("name"),
                        "score": round(float(c.get("score", 0.0)), 3),
                        "profile_duration": c.get("profile_duration"),
                    }
                    for c in (getattr(result, "ranking", []) or [])[:5]
                ]

                label_source = "auto_label_backfill" if is_backfill else "auto_label_service"

                def _apply(
                    target: CycleDict = cycle,
                    backfill: bool = is_backfill,
                    match: MatchResult = result,
                    source: str = label_source,
                    ranking: list[dict[str, Any]] = ranking_top5,
                ) -> None:
                    """Move the label, then stamp the provenance the mover does not.

                    `_relabel_non_real_cycle` only moves `profile_name`, so without this
                    an auto-labelled imported cycle would carry no confidence for the
                    Cycles list to show and no marker saying the matcher guessed it.

                    EVERY loop value it reads is bound as a default, not closed over: the
                    call happens in the same iteration today, but a later change that
                    defers it (collect the callables, run them after the loop) would
                    otherwise silently apply the LAST iteration's match to every cycle.
                    """
                    if backfill:
                        touched.update(
                            self._relabel_non_real_cycle(target, match.best_profile)
                        )
                    else:
                        leaving = target.get("profile_name")
                        target["profile_name"] = match.best_profile
                        self.note_label_change()  # the correction check's token
                        # Both envelopes changed: the gaining one has a new member,
                        # the leaving one lost one (register item 493). Rebuilt once
                        # each at the end, like the backfill moves.
                        if match.best_profile:
                            touched.add(match.best_profile)
                        if leaving and leaving != match.best_profile:
                            self.heal_profile_sample(leaving)
                            touched.add(leaving)
                        # A matcher guess never promotes; it can only take back a
                        # promotion the new programme does not support (item 727a).
                        self.settle_promotion(
                            target, may_promote=False,
                            keep=leaving == match.best_profile,
                        )
                    target["match_confidence"] = float(match.label_confidence)
                    target["label_source"] = source
                    if ranking:
                        target["match_ranking_top5"] = ranking

                # If overwriting, check if new match is different and better/valid
                if current_label:
                    if current_label != result.best_profile:
                        # Preserve original label before first auto-service relabeling
                        if not cycle.get("original_auto_label"):
                            orig_src = cycle.get("label_source", "")
                            if orig_src in _AUTO_LABEL_SOURCES:
                                cycle["original_auto_label"] = current_label
                        _apply()
                        stats["relabeled"] += 1
                        self._logger.info(
                            "Relabeled cycle %s: '%s' -> '%s' (confidence: %.2f)",
                            cycle["id"],
                            current_label,
                            result.best_profile,
                            result.label_confidence,
                        )
                else:
                    _apply()
                    stats["labeled"] += 1
                    self._logger.info(
                        "Auto-labeled cycle %s as '%s' (confidence: %.2f)",
                        cycle["id"],
                        result.best_profile,
                        result.label_confidence,
                    )
            else:
                stats["skipped"] += 1

        if stats["labeled"] > 0 or stats["relabeled"] > 0:
            # A labelled cycle shapes its profile's envelope (a backfill one exists
            # only for that), so rebuild what changed before saving - otherwise the
            # pass changes nothing the matcher sees until the nightly maintenance.
            for name in sorted(touched):
                await self.async_rebuild_envelope(name)
            await self.async_save()
            # Trigger smart processing after bulk labeling
            await self.async_smart_process_history()

        self._logger.info(
            "Auto-labeling complete: %s labeled, %s relabeled, %s skipped",
            stats["labeled"],
            stats["relabeled"],
            stats["skipped"],
        )
        return stats

    async def async_backfill_match_confidence(self) -> int:
        """Populate match_confidence for labeled cycles that predate the field.

        Runs the matcher once per cycle with profile_name set but no
        match_confidence, and persists the resulting confidence if the same
        profile is returned. Returns the number of cycles updated. Safe to
        call repeatedly - already-backfilled cycles are skipped, and so is a
        cycle the matcher already disagreed with: it runs on every setup, and
        without the marker each such cycle (typically one the user relabelled by
        hand) cost one full match per Home Assistant start, forever.
        """
        cycles = self._data.get("past_cycles", []) or []
        updated = 0
        tried = 0
        for cycle in cycles:
            if cycle.get("match_confidence") is not None:
                continue
            if cycle.get("match_confidence_backfill_tried"):
                continue
            profile_name = cycle.get("profile_name")
            if not profile_name:
                continue
            power_data = decompress_power_data(cycle)
            if not power_data or len(power_data) < 10:
                continue
            try:
                result = await self.async_match_profile(
                    power_data, cycle.get("duration", 0)
                )
            except Exception:  # pylint: disable=broad-exception-caught
                continue
            # Member-aware, like every other writer of this field (item 387c).
            if result.best_profile == profile_name and result.label_confidence > 0:
                cycle["match_confidence"] = float(result.label_confidence)
                updated += 1
            else:
                cycle["match_confidence_backfill_tried"] = True
                tried += 1
        if updated or tried:
            await self.async_save()
            self._logger.info("Backfilled match_confidence on %d cycles", updated)
        return updated

    async def async_migrate_cycles_to_compressed(self) -> int:
        """
        Migrate all cycles to the compressed format.
        Ensures all cycles use [offset_seconds, power] format.
        Returns number of cycles migrated.
        """
        raw_cycles = self._data.get("past_cycles", [])
        cycles: list[CycleDict] = (
            cast(list[CycleDict], raw_cycles) if isinstance(raw_cycles, list) else []
        )
        migrated = 0

        for cycle in cycles:
            raw_data: list[Any] = cycle.get("power_data", []) or []
            if not raw_data:
                continue

            # Check if already compressed (first element is number or mixed format)
            first_elem = raw_data[0][0]
            if isinstance(first_elem, (int, float)):
                # Already in offset format
                continue

            # Old format: ISO timestamp strings. Convert to compressed offsets.
            try:
                compressed = compress_power_data(cycle)
                if compressed:
                    cycle["power_data"] = compressed
                    # Compression drops readings: keep the rows that are left.
                    remap_synthetic_offsets(cycle, lambda o: o)
                    migrated += 1
            except Exception as e:  # pylint: disable=broad-exception-caught
                self._logger.warning("Failed to migrate cycle %s: %s", cycle.get("id"), e)
                continue

        if migrated > 0:
            self._logger.info("Migrated %s cycles to compressed format", migrated)
            await self.async_save()

        return migrated



    async def async_smart_process_history(
        self
    ) -> dict[str, int]:
        # Orchestrate smart history processing: Cleanup, Retention.
        # Split/Merge is now manual via Interactive Editor.
        stats = {"cleaned_profiles": 0}

        # 1. Cleanup
        self._logger.debug("Running maintenance: cleanup_orphaned_profiles")
        stats["cleaned_profiles"] = self.cleanup_orphaned_profiles()

        # 2. Retention
        self._logger.debug("Running maintenance: async_enforce_retention")
        await self.async_enforce_retention()

        # 3. Save
        self._logger.debug("Maintenance complete, saving")
        await self.async_save()

        return stats



    def export_data(
        self,
        entry_data: JSONDict | None = None,
        entry_options: JSONDict | None = None,
        selection: dict[str, Any] | None = None,
    ) -> JSONDict:
        # Return a serializable snapshot of the store for backup/export.
        # Includes config entry data/options so users can transfer fine-tuned settings.
        #
        # ``selection`` (wizard) narrows the payload to chosen categories/items; when
        # ``None`` this is the whole-store dump the diagnostics + quick-export callers
        # rely on. The envelope shape ({version, data, entry_data, entry_options, ...})
        # is identical either way so old importers accept a selective export too.
        opts = entry_options or {}
        data = entry_data or {}
        _FINGERPRINT_KEYS = (
            "off_delay", "min_power", "sampling_interval",
            "start_power_threshold", "idle_power_threshold",
            "min_cycle_duration", "max_cycle_duration",
            "delay_start_detect_enabled",
        )
        device_fingerprint: JSONDict = {
            "device_type": data.get("device_type") or opts.get("device_type", "unknown"),
        }
        for key in _FINGERPRINT_KEYS:
            if key in opts:
                device_fingerprint[key] = opts[key]
        if selection is None:
            # Never let a backup/diagnostics export carry the GitHub refresh token: the
            # (legacy, now-global) per-device store account may still hold it. Shallow-copy
            # so we can drop the credential without mutating live state, and so a caller
            # can't alias-mutate self._data through the returned snapshot.
            export_store = dict(self._data)
            export_store.pop("store_account", None)
            out_entry_data = data
            # The unload reminder's switch is absent when off: written out, so a
            # restore into a device with it on turns it off (PR #558 review).
            out_entry_options = {
                **opts,
                CONF_NOTIFY_UNLOAD_ENABLED: opts.get(CONF_NOTIFY_UNLOAD_ENABLED) is True,
            }
        else:
            # Selective export: start from an empty blob and copy only chosen categories
            # (store_account can never leak because it is not a category). Raw entry_data
            # is never shipped (it carries the source power_sensor binding); settings
            # travel only as the shareable numeric subset, and only when selected.
            export_store = self._filter_export_data(dict(self._data), selection, opts)
            cats = _selected_categories(selection)
            out_entry_data = {}
            out_entry_options = _shareable_settings(opts) if "settings" in cats else {}
        return {
            "version": STORAGE_VERSION,
            # The config-entry schema of ``entry_options``: an import tells an
            # export from before a settings change by it (PR #558 review: a
            # pre-0.6.3 unload reminder has no switch).
            "options_version": [CONFIG_ENTRY_VERSION, CONFIG_ENTRY_MINOR_VERSION],
            "entry_id": self.entry_id,
            "exported_at": dt_util.now().isoformat(),
            "device_fingerprint": device_fingerprint,
            "data": export_store,
            "entry_data": out_entry_data,
            "entry_options": out_entry_options,
        }

    def get_export_inventory(self, entry_options: JSONDict | None = None) -> dict[str, Any]:
        """Per-category inventory of this device's store, for the export wizard tree."""
        return _scan_data(self._data, entry_options=entry_options or {})

    def _filter_export_data(
        self, data: dict[str, Any], selection: dict[str, Any], entry_options: JSONDict
    ) -> dict[str, Any]:
        """Build a filtered ``data`` blob containing only the selected categories/items.

        Enumerable categories (profiles, real/reference cycles) honour an optional
        per-category id/name subset from ``selection``; when the subset is absent the
        whole category is included. The "profiles empty" rule: when profiles are
        selected but neither cycle category is, the profiles' cached envelopes are
        carried so the target can still match without the raw traces.
        """
        cats = _selected_categories(selection)
        out: dict[str, Any] = {}
        profiles_src = data.get("profiles") if isinstance(data.get("profiles"), dict) else {}

        selected_profiles: set[str] | None = None
        if "profiles" in cats:
            names = selection.get("profiles")
            if isinstance(names, list):
                selected_profiles = {str(n) for n in names}
                out["profiles"] = {
                    n: profiles_src[n] for n in profiles_src if n in selected_profiles
                }
            else:
                selected_profiles = set(profiles_src.keys())
                out["profiles"] = dict(profiles_src)

        def _filter_cycles(key: str, id_sel_key: str) -> list[Any]:
            src = data.get(key) if isinstance(data.get(key), list) else []
            ids = selection.get(id_sel_key)
            if isinstance(ids, list):
                idset = {str(i) for i in ids}
                return [c for c in src if isinstance(c, dict) and str(c.get("id")) in idset]
            return [c for c in src if isinstance(c, dict)]

        include_real = "real_cycles" in cats
        include_ref = "reference_cycles" in cats
        include_backfill = "backfill_cycles" in cats
        if include_real:
            out["past_cycles"] = _filter_cycles("past_cycles", "real_cycle_ids")
        if include_ref:
            out["reference_cycles"] = _filter_cycles("reference_cycles", "reference_cycle_ids")
        if include_backfill:
            out["backfill_cycles"] = _filter_cycles("backfill_cycles", "backfill_cycle_ids")

        # "profiles empty" rule: carry cached envelopes when profiles ship without cycles.
        if "profiles" in cats and not include_real and not include_ref and not include_backfill:
            envs = data.get("envelopes") if isinstance(data.get("envelopes"), dict) else {}
            carried = {n: envs[n] for n in (selected_profiles or set()) if n in envs}
            if carried:
                out["envelopes"] = carried

        # Leaf categories: copy their raw store keys verbatim.
        for cat_id in cats:
            if cat_id in _STRUCTURAL_CATEGORIES:
                continue
            for key in _EXPORT_CATEGORIES.get(cat_id, {}).get("keys", []):
                if key in data:
                    out[key] = data[key]
        return out

    # ── Pre-import restore point: "Undo last import" (register item 195) ─────────
    #
    # A replace import writes the store as it is (plus this device's options) to its
    # own Store file first, so the user can put it back. One slot per device: the
    # next replace import overwrites it and a successful undo consumes it. A plain
    # additive merge loses nothing and leaves the slot alone.

    def _new_pre_import_store(self) -> Store[JSONDict]:
        return Store(
            self.hass, PRE_IMPORT_STORE_VERSION,
            f"{STORAGE_KEY}.{self.entry_id}.{PRE_IMPORT_STORE_SUFFIX}",
        )

    @staticmethod
    def _pre_import_counts(data: Any) -> dict[str, int]:
        """Headline counts shown next to the restore point (never raises)."""
        d = data if isinstance(data, dict) else {}

        def _n(key: str) -> int:
            value = d.get(key)
            return len(value) if isinstance(value, (list, dict)) else 0

        return {
            "profiles": _n("profiles"),
            "real_cycles": _n("past_cycles"),
            "reference_cycles": _n("reference_cycles"),
            "backfill_cycles": _n("backfill_cycles"),
        }

    async def async_save_pre_import_snapshot(
        self, source: str, entry_options: JSONDict | None = None
    ) -> bool:
        """Write the store as it is now to the restore point, before a replace import.

        Returns whether a restore point now describes the pre-import state. Best
        effort: a snapshot that cannot be written must not block the import the user
        confirmed, so a failure is logged and reported as ``False`` and the previous
        slot is dropped, because it no longer describes "before the last import".

        ``entry_options`` is this device's options at that moment, put back by the
        undo; ``None`` (a caller without an entry) leaves the options alone on undo.

        Raises :class:`StoreRetiredError` once the entry has unloaded: an import
        resumed after a reload is no longer current, and the slot may hold the
        restore point a newer import on the replacement saved (PR #529 review).
        Checked with no await before the write below.
        """
        if self.retired:
            raise StoreRetiredError
        # A save during shutdown is deferred to HA's final write, which would
        # serialise the store as it is AFTER the import mutated it.
        if getattr(self.hass, "state", None) is CoreState.stopping:
            await self.async_discard_pre_import_snapshot()
            return False
        record: JSONDict = {
            "created_at": dt_util.now().isoformat(),
            "source": str(source or "import"),
            "store_version": STORAGE_VERSION,
            # The options' schema, so an undo knows a restore point from before the
            # unload reminder's switch (0.6.3, minor 17; item 752).
            "entry_minor_version": CONFIG_ENTRY_MINOR_VERSION,
            "counts": self._pre_import_counts(self._data),
            "entry_options": dict(entry_options) if isinstance(entry_options, dict) else None,
            # A whole store, so its traces and envelopes go compact like the main
            # file's (v19).
            # Otherwise aliases the live store: Store.async_save serialises before it
            # returns and the caller mutates nothing until then (it holds the write lock).
            "data": encode_store_payload(self._data),
        }
        try:
            await self._pre_import_store.async_save(record)
        except Exception as err:  # noqa: BLE001 - never let the safety net block the import
            self._logger.warning("Could not save the pre-import restore point: %s", err)
            await self.async_discard_pre_import_snapshot()
            return False
        self._pre_import_meta = {k: record[k] for k in ("created_at", "source", "counts")}
        self._pre_import_meta_loaded = True
        self._logger.info("Saved a restore point before the import (%s)", record["source"])
        return True

    async def _async_load_pre_import_snapshot(self) -> JSONDict | None:
        """The whole restore-point record, or ``None`` when there is none (never raises)."""
        try:
            raw = await self._pre_import_store.async_load()
        except Exception as err:  # noqa: BLE001 - a damaged slot must not break the panel
            self._logger.debug("Pre-import restore point unreadable: %s", err)
            return None
        if not isinstance(raw, dict) or not isinstance(raw.get("data"), dict):
            return None
        return raw

    async def async_get_pre_import_snapshot(self) -> JSONDict | None:
        """``{created_at, source, counts}`` of the restore point, or ``None``.

        Never returns the data itself. Memoised, so only the first status read after
        setup touches the file.
        """
        if not self._pre_import_meta_loaded:
            raw = await self._async_load_pre_import_snapshot()
            meta: JSONDict | None = None
            if raw is not None:
                counts = raw.get("counts")
                meta = {
                    "created_at": raw.get("created_at"),
                    "source": raw.get("source"),
                    "counts": counts if isinstance(counts, dict)
                    else self._pre_import_counts(raw.get("data")),
                }
            self._pre_import_meta = meta
            self._pre_import_meta_loaded = True
        return dict(self._pre_import_meta) if self._pre_import_meta else None

    async def async_discard_pre_import_snapshot(self) -> None:
        """Delete the restore point (never raises).

        Not once the entry has unloaded: the file is the replacement's, and may
        hold a newer import's restore point (PR #529 review)."""
        self._pre_import_meta = None
        self._pre_import_meta_loaded = True
        if self.retired:
            return
        try:
            await self._pre_import_store.async_remove()
        except Exception as err:  # noqa: BLE001
            self._logger.debug("Could not delete the pre-import restore point: %s", err)
        # A fresh Store object: the old one may still hold the loaded record.
        self._pre_import_store = self._new_pre_import_store()

    async def async_restore_pre_import_snapshot(
        self, *, on_replace: Callable[[], Any] | None = None
    ) -> JSONDict:
        """Put the store back exactly as it was before the last replace import.

        Raises ``ValueError`` when there is no usable restore point. The snapshot is
        consumed: deleted once the restored store is written, so an undo can never be
        applied twice over newer data. Returns ``restored_from`` (when the snapshot
        was taken), ``counts`` and ``entry_options`` (``None`` = leave them alone);
        the caller writes the options, which live on the config entry.

        ``on_replace`` is called once the validated snapshot has replaced the data
        in memory, before the first write: state derived from the replaced history
        goes with it, and an undo refused above keeps it (PR #529 review). Never
        raises from it.
        """
        raw = await self._async_load_pre_import_snapshot()
        if raw is None:
            # The memo can outlive the file (deleted by hand): stop offering it.
            self._pre_import_meta = None
            self._pre_import_meta_loaded = True
            raise ValueError("There is no import to undo")
        try:
            version = int(raw.get("store_version"))
        except (TypeError, ValueError, OverflowError) as err:
            raise ValueError("The restore point has no readable storage version") from err
        if version > STORAGE_VERSION:
            raise ValueError("The restore point was saved by a newer version of WashData")
        data: JSONDict = dict(raw["data"])
        # Written compact since v19 (older restore points are not): decoded before
        # a migration step or the restored store reads a trace or an envelope.
        await self.hass.async_add_executor_job(decode_store_payload, data)
        if version < STORAGE_VERSION:
            # Taken before an upgrade: same forward migration the main store runs on
            # load, which an import path never does by itself.
            migrator = WashDataStore(
                self.hass, STORAGE_VERSION,
                f"{STORAGE_KEY}.{self.entry_id}.{PRE_IMPORT_STORE_SUFFIX}",
            )
            data = await migrator._async_migrate_func(version, 1, data)  # pylint: disable=protected-access
        # The in-flight cycle lives in its own file since 0.5.8; never resurrect one.
        data.pop("active_cycle", None)
        data.pop("last_active_save", None)
        self._data = data
        # A restore point from before 0.6.2 has costs but no Total Cost yet.
        self._seed_lifetime_cost()
        self._seed_lifetime_water()
        self._data_generation = getattr(self, "_data_generation", 0) + 1
        self._cached_sample_segments = {}
        self._cohesion_cache_generation += 1
        if on_replace is not None:
            try:
                on_replace()
            except Exception:  # noqa: BLE001 - the restore itself must complete
                self._logger.debug("Restore follow-up failed", exc_info=True)
        # Required: a store its entry unloaded skips the write, and the restore
        # point must outlive a restore that was never saved (PR #529 review).
        await self.async_save(required=True)
        await self.async_flush_saves()
        await self.async_discard_pre_import_snapshot()
        self._logger.info("Restored the store from the %s restore point", raw.get("created_at"))
        entry_options = raw.get("entry_options")
        return {
            "restored_from": raw.get("created_at"),
            "counts": self._pre_import_counts(data),
            "entry_options": dict(entry_options) if isinstance(entry_options, dict) else None,
            "entry_minor_version": raw.get("entry_minor_version"),
        }

    async def async_import_data(
        self,
        payload: dict[str, Any],
        *,
        entry_options: JSONDict | None = None,
        source: str = "import_config",
        on_replace: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        """Wholesale import: replace the entire store from a JSON payload.

        Migration/wrapper aware via ``unwrap_import_payload`` (HA diagnostics,
        integration ``store_export``, v1 flat, v2 nested). This is the destructive
        "replace everything" path used by the legacy service / raw-JSON fallback;
        selective merge lives in ``async_import_data_selective``.

        Every key the payload carries replaces the target's. A key the payload does
        not carry is **kept** (register item 195): an older or thinner export has no
        ``backfill_cycles``, ``matching_config``, ``ml_training_history`` or lifetime
        counters, and assigning the payload wholesale set those to nothing, including
        state earned on-device over weeks that no re-import can rebuild. Only
        ``_WHOLESALE_IMPORT_PAYLOAD_OWNED_KEYS`` always come from the payload;
        ``_CADENCE_PAIR_KEYS`` come from it only together.

        The store as it was is saved as the device's restore point first (register
        item 195); ``entry_options`` (this device's, so the undo can put them back)
        and ``source`` only describe that snapshot and are never applied here.

        ``on_replace`` is called once the payload has replaced the data in memory,
        before the first await after it, as Undo Import's: state derived from the
        replaced history goes with it, and a refused import keeps it (PR #529
        review). Only when the payload replaces ``past_cycles`` or the cadence
        pair: one that keeps both replaced nothing that state describes. Never
        raises from it.
        """
        data_dict, meta = unwrap_import_payload(payload)
        self._logger.info(
            "Importing %s format: %s cycles",
            meta.get("format"),
            len(data_dict.get("past_cycles", [])),
        )

        if not data_dict.get("profiles") and not data_dict.get("past_cycles"):
            raise ValueError(
                "Import payload contains no profiles or cycles — aborting to prevent data loss"
            )
        # The payload's groups replace this device's: refused like a panel edit
        # that puts a profile in two of them.
        _refuse_overlapping_groups(data_dict.get("profile_groups"))
        # After the guards (a refused import must not burn the restore point), before
        # the first mutation.
        restore_point_saved = await self.async_save_pre_import_snapshot(source, entry_options)
        supplied = meta.get("supplied_keys") or frozenset()
        if len(_CADENCE_PAIR_KEYS & supplied) == 1:
            # The cadence rows and the sensor they were measured on are one record
            # (PR #529 review): half of it would pair the file's rows with this
            # device's sensor, or this device's rows with the file's. Taken only
            # whole; this device keeps its own pair otherwise.
            supplied = supplied - _CADENCE_PAIR_KEYS
            for key in _CADENCE_PAIR_KEYS:
                data_dict.pop(key, None)
        # Who wrote each setting is this device's own record (0.6.3): exported for
        # analysis, never imported. The import's option write stamps what it changes.
        data_dict.pop("settings_sources", None)
        supplied = supplied - {"settings_sources"}
        kept = {
            key: value
            for key, value in self._data.items()
            if key not in supplied and key not in _WHOLESALE_IMPORT_PAYLOAD_OWNED_KEYS
        }
        if kept:
            self._logger.info(
                "Import payload lacks %s; keeping this device's", ", ".join(sorted(kept))
            )
        # A settings history brought without the cycles it describes (the local
        # ones are kept) is another appliance's to these cycles, as in the
        # selective import: visible, but no Stop the standby advisory reads.
        # Mirrored: another appliance's cycles brought without their history
        # leave this device's history describing none of them (PR #529 review).
        foreign = str(meta.get("entry_id") or "") != str(self.entry_id)
        if (
            foreign
            and "past_cycles" in kept
            and isinstance(data_dict.get("settings_changelog"), list)
        ):
            data_dict["settings_changelog"] = _mark_changelog_imported(
                data_dict["settings_changelog"]
            )
        if (
            foreign
            and "past_cycles" in supplied
            and isinstance(kept.get("settings_changelog"), list)
        ):
            kept["settings_changelog"] = _mark_changelog_imported(kept["settings_changelog"])
        self._data = {**data_dict, **kept}
        self._data_generation = getattr(self, "_data_generation", 0) + 1
        # The live cadence describes the real history and the plug's stored rows:
        # an import that keeps both (profiles only) keeps the running cycle's
        # intervals and queued summaries (PR #529 review).
        if on_replace is not None and (
            "past_cycles" in supplied or _CADENCE_PAIR_KEYS <= supplied
        ):
            try:
                on_replace()
            except Exception:  # noqa: BLE001 - the import itself must complete
                self._logger.debug("Import follow-up failed", exc_info=True)
        # The payload's envelopes were built without any cycle list kept above, so
        # rebuild the profiles those lists label. A list kept from the target also
        # means a profile kept from it can lack a payload envelope.
        cycle_lists = ("past_cycles", "reference_cycles", "backfill_cycles")
        stale_from = cycle_lists if "profiles" in kept else [k for k in cycle_lists if k in kept]
        merged_profiles = self._data.get("profiles") or {}
        stale_profiles = sorted({
            str(c["profile_name"])
            for key in stale_from
            for c in (self._data.get(key) or [])
            if isinstance(c, dict) and c.get("profile_name") in merged_profiles
        })
        # Another install's in-flight cycle is never this device's (exports older
        # than the separate active-cycle file carried it in the main data).
        self._data.pop("active_cycle", None)
        self._data.pop("last_active_save", None)
        # An import bypasses _async_migrate_func, so the repair marker has to be
        # re-armed here for a payload old enough to carry banked tails.
        if _export_predates_banked_tail_repair(meta):
            self._data[BANKED_TAIL_REPAIR_KEY] = True
        # ...and the v18 energy re-integration (#498), with the envelope rebuild
        # it arms (the payload's avg_energy came from the old curve rule, #495).
        if _export_predates_energy_recompute(meta):
            _recompute_cycle_energy(self._data)
            self._data[CYCLE_ENERGY_REBUILD_KEY] = True
        self._cached_sample_segments = {}
        # profile_groups may have been replaced under the same member names.
        self._cohesion_cache_generation += 1
        # Re-apply the odometer floor: an import can add or replace past_cycles
        # after async_load already healed it, and export_data copies the STORED
        # value rather than the getter's floored one - so an export taken before
        # the next restart could report a lifetime count below its own retained
        # history. Only ever increases, and idempotent.
        self._heal_lifetime_cycle_count()
        self._seed_lifetime_cost()
        self._seed_lifetime_water()
        for name in stale_profiles:
            await self.async_rebuild_envelope(name)
        # Required: an unload during the rebuilds retired this store, and a
        # skipped write must not read as an import done (PR #529 review).
        await self.async_save(required=True)

        return {
            "entry_data": meta.get("entry_data", {}),
            "entry_options": meta.get("entry_options", {}),
            "options_version": meta.get("options_version"),
            "restore_point_saved": restore_point_saved,
            # The stored cycles are now the payload's, run under its options: the
            # options write records its Stop row as Undo Import's (PR #529 review).
            "replaced_past_cycles": "past_cycles" in supplied,
        }

    async def async_import_data_selective(
        self,
        payload: dict[str, Any],
        *,
        selection: dict[str, Any],
        mode: str = "merge",
        conflict_resolutions: dict[str, str] | None = None,
        cycle_destination: str = "reference",
        apply_settings: bool = True,
        local_device_type: str = "",
        entry_options: JSONDict | None = None,
        on_replace: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        """Selectively import chosen categories/items, merging into existing data.

        ``mode`` = ``"merge"`` (additive, nothing local is lost) or ``"replace"``
        (each ticked category is wiped and replaced from the file). ``cycle_destination``
        routes imported real cycles to ``"reference"`` (shape-only, never touches usage/
        energy/count/lifetime stats — the hard isolation invariant) or ``"real_history"``
        (``past_cycles``, feeds stats; only when the source device type matches).
        ``conflict_resolutions`` maps a source profile name to
        ``keep_mine`` / ``overwrite`` / ``import_as_copy``.

        ``backfill_cycles`` (history recovered by the #344 import) always land back in
        ``backfill_cycles`` and are **additive in both modes**: a replace never wipes
        them. They are rebuilt only by re-scanning raw history that HA's recorder has
        usually purged by then, and the one restore point (register item 195) is
        overwritten by the next replace, so a wipe would become permanent. Re-imports
        dedupe on the same start/overlap rule as
        the history-import apply, and the per-device backfill cap applies.

        Reuses the community-adopt primitives (``_add_reference_cycle_nosave``,
        ``_add_cycle_data``) and rebuilds each cycle-receiving profile's envelope
        exactly once. Never routes through the wholesale replace path.

        A destructive import (``mode="replace"``, or a merge told to ``overwrite`` a
        name clash) saves the device's restore point first (register item 195);
        ``entry_options`` is this device's, kept for the undo and never applied here.
        A plain additive merge loses nothing and leaves the restore point alone.

        ``on_replace`` is called once a replace has emptied ``past_cycles``, before
        the first await after it, as the wholesale import's: state derived from the
        replaced real history goes with it (PR #529 review). Never raises from it.
        """
        data_dict, meta = unwrap_import_payload(payload)
        conflict_resolutions = conflict_resolutions or {}
        mode = "replace" if str(mode) == "replace" else "merge"
        cycle_destination = (
            "real_history" if str(cycle_destination) == "real_history" else "reference"
        )
        cats = _selected_categories(selection)
        if not cats:
            raise ValueError("Import selection is empty — nothing to import")

        # Device-type gating: block device-specific categories and force reference-only
        # cycle destination when the source device type does not match this device.
        source_dt = canonical_device_type(
            str((meta.get("device_fingerprint") or {}).get("device_type") or "") or None
        )
        # Keep this identical to build_import_manifest so the analysis shown to the user
        # (which disables device-specific categories / real-history on a mismatch) cannot
        # diverge from what the apply actually does. An unknown local device type is treated
        # as a mismatch (conservative), matching the manifest.
        device_type_match = (not source_dt) or (source_dt == local_device_type)
        if not device_type_match:
            cats = {c for c in cats if not _EXPORT_CATEGORIES.get(c, {}).get("device_specific")}
            cycle_destination = "reference"

        src_profiles = data_dict.get("profiles") if isinstance(data_dict.get("profiles"), dict) else {}
        src_past = [c for c in (data_dict.get("past_cycles") or []) if isinstance(c, dict)]
        src_refs = [c for c in (data_dict.get("reference_cycles") or []) if isinstance(c, dict)]
        src_backfill = [c for c in (data_dict.get("backfill_cycles") or []) if isinstance(c, dict)]

        prof_filter = selection.get("profiles") if isinstance(selection.get("profiles"), list) else None
        real_id_filter = (
            selection.get("real_cycle_ids") if isinstance(selection.get("real_cycle_ids"), list) else None
        )
        ref_id_filter = (
            selection.get("reference_cycle_ids")
            if isinstance(selection.get("reference_cycle_ids"), list)
            else None
        )

        def _apply_prof_filter(names: list[str]) -> list[str]:
            if prof_filter is None:
                return names
            keep = {str(n) for n in prof_filter}
            return [n for n in names if n in keep]

        def _apply_id_filter(cycles: list[dict[str, Any]], idf: list[Any] | None) -> list[dict[str, Any]]:
            if idf is None:
                return cycles
            keep = {str(i) for i in idf}
            return [c for c in cycles if str(c.get("id")) in keep]

        # The cycles that will actually be imported once the per-item id selection is applied.
        selected_refs = _apply_id_filter(src_refs, ref_id_filter)
        selected_past = _apply_id_filter(src_past, real_id_filter)
        backfill_id_filter = (
            selection.get("backfill_cycle_ids")
            if isinstance(selection.get("backfill_cycle_ids"), list)
            else None
        )
        selected_backfill = _apply_id_filter(src_backfill, backfill_id_filter)

        def _any_usable(cs: list[dict[str, Any]]) -> bool:
            # A cycle bound for reference storage only refills the destination if its trace is
            # usable (_add_reference_cycle_nosave silently no-ops on a degenerate trace), so
            # the wipe guard checks usability, not mere presence, for reference-bound cycles.
            return any(_usable_reference_pairs(c.get("power_data")) is not None for c in cs)

        def _real_duration(c: dict[str, Any]) -> float | None:
            # A real-history record's length, finite and positive, else None: "abc"
            # stored as one broke every median of its programme (PR #558 review),
            # and true read as 1.0 s (PR #558 review).
            if isinstance(c.get("duration"), bool):
                return None
            try:
                dur = float(c.get("duration"))  # type: ignore[arg-type]
            except (TypeError, ValueError, OverflowError):
                return None
            return dur if math.isfinite(dur) and dur > 0 else None

        def _start_ok(value: Any) -> bool:
            # A start _add_cycle_data can read: a datetime, an ISO string or a
            # timestamp ({} passed a None check and raised there, PR #558 review).
            if _parse_start_dt(value) is not None:
                return True
            if isinstance(value, str):
                try:
                    return math.isfinite(float(value))
                except (TypeError, ValueError, OverflowError):
                    return False
            return False

        def _real_row_ok(c: dict[str, Any]) -> bool:
            # What Step 3 inserts as real history: a readable start_time and a
            # usable duration (the fields _add_cycle_data requires), and a meta it
            # can copy.
            meta_v = c.get("meta")
            return (
                _start_ok(c.get("start_time"))
                and _real_duration(c) is not None
                and (not meta_v or isinstance(meta_v, dict))
            )

        def _real_row_inserts(c: dict[str, Any]) -> bool:
            # Step 3's test, then its insert itself on a copy into a scratch list:
            # a row both passed and the insert refused (``power_data: 1``) saved
            # over the restore point before history was put back, so the earlier
            # import could no longer be undone (PR #558 review).
            if not _real_row_ok(c):
                return False
            probe = {**c, "duration": _real_duration(c), "meta": dict(c.get("meta") or {})}
            probe.pop("id", None)
            try:
                self._add_cycle_data(probe, target=[])
            except Exception:  # noqa: BLE001 - a row the insert refuses
                return False
            return True

        def _any_real_importable(cs: list[dict[str, Any]]) -> bool:
            # The wipe guard reads Step 3's own test, so a selection none of whose
            # records it inserts never wipes past_cycles to refill nothing (a meta
            # it could not copy passed the guard, PR #558 review). Stops at the
            # first row that goes in.
            return any(_real_row_inserts(c) for c in cs)

        # Replace-mode anti-data-loss guard: never wipe a destination unless the file has a
        # SELECTED set that will actually refill it. Guarding on the post-filter sets (not raw
        # src_*) means a stale/malformed id selection that matches nothing aborts here instead
        # of emptying the local list; for reference-bound cycles we further require at least
        # one usable trace so an all-degenerate selection can't wipe-then-add-nothing. Profiles
        # are never wiped (per-name overwrite/copy), so a profiles-only replace needs no guard.
        if mode == "replace":
            # Both categories can write the reference list: the guard reads what
            # either brings it (PR #558 review). Step 2 skips a reference with no
            # programme name, and both an interrupted run or a Cancel (item 754,
            # PR #558 review), so none of them refills it.
            to_refs: list[dict[str, Any]] = []
            if "reference_cycles" in cats:
                to_refs += [
                    c for c in selected_refs
                    if c.get("profile_name") and not _no_reference_run(c)
                ]
            if "real_cycles" in cats and cycle_destination == "reference":
                to_refs += [c for c in selected_past if not _no_reference_run(c)]
            if (
                "reference_cycles" in cats
                or ("real_cycles" in cats and cycle_destination == "reference")
            ) and not _any_usable(to_refs):
                raise ValueError(
                    "Import payload has no usable reference cycles — aborting to prevent data loss"
                    if "reference_cycles" in cats
                    else "Import payload has no usable cycles: aborting to prevent data loss"
                )
            if "real_cycles" in cats:
                # In the executor: the probe normalises a whole trace (PR #558 review).
                if cycle_destination == "real_history" and not await self.hass.async_add_executor_job(
                    _any_real_importable, selected_past
                ):
                    raise ValueError(
                        "Import payload contains no real cycles — aborting to prevent data loss"
                    )
        # The groups the import leaves (Step 4: a replace takes the file's, a merge
        # adds the file's under new names): refused like a panel edit that puts a
        # profile in two of them.
        src_groups = data_dict.get("profile_groups")
        if "profile_groups" in cats and isinstance(src_groups, dict):
            if mode == "replace":
                _refuse_overlapping_groups(src_groups)
            else:
                local_groups = self._data.get("profile_groups")
                local_groups = local_groups if isinstance(local_groups, dict) else {}
                _refuse_overlapping_groups(
                    {**src_groups, **local_groups},
                    added={g for g in src_groups if g not in local_groups},
                )

        # Restore point: after the wipe guards (a refused import must not burn it),
        # before the first mutation below.
        restore_point_saved = False
        if mode == "replace" or (
            "profiles" in cats
            and any(str(v) == "overwrite" for v in conflict_resolutions.values())
        ):
            restore_point_saved = await self.async_save_pre_import_snapshot(
                f"import_selective_{mode}", entry_options
            )

        # The data changes from here, and the envelope rebuilds below await: work
        # taken from the data before (a #530 check scoring a programme this
        # overwrites under its name) must not land on the new while they run
        # (PR #529 review). Bumped again once the import is complete.
        self._data_generation = getattr(self, "_data_generation", 0) + 1
        local_profiles = self._data.setdefault("profiles", {})
        name_remap: dict[str, str] = {}
        touched: set[str] = set()
        overwritten: set[str] = set()  # profiles whose definition the file replaced in place
        created_profiles = 0
        conflicts_resolved = 0
        real_imported = 0
        # The id each real row was stored under, by the file's id: its pending
        # review follows it (PR #558 review).
        real_id_map: dict[str, str] = {}
        ref_imported = 0
        malformed_skipped = 0  # records dropped mid-import (surfaced in the summary)

        # ── Step 1: profiles + conflict resolution ──────────────────────────────
        if "profiles" in cats:
            for name in _apply_prof_filter(list(src_profiles.keys())):
                src_def = src_profiles.get(name)
                if not isinstance(src_def, dict):
                    continue
                if name in local_profiles:
                    # In replace mode the file wins for every ticked category, so a name
                    # clash always overwrites the local profile in place. This is enforced
                    # here (not just as a default) because the panel still transmits its
                    # analyze-time per-conflict resolutions even though it hides the resolver
                    # in replace mode — honouring an "import_as_copy" there would leave a
                    # stale original with an un-rebuilt envelope and, when reference_cycles
                    # is also replaced, a dangling sample_cycle_id. Merge mode keeps the safe
                    # copy default and shows the resolver.
                    res = "overwrite" if mode == "replace" else str(
                        conflict_resolutions.get(name, "import_as_copy")
                    )
                    conflicts_resolved += 1
                    if res == "keep_mine":
                        name_remap[name] = name  # cycles route to the existing local profile
                    elif res == "overwrite":
                        local_profiles[name] = dict(src_def)
                        name_remap[name] = name
                        overwritten.add(name)  # let Step 5 replace any stale local envelope
                    else:  # import_as_copy
                        new_name = _unique_profile_name(local_profiles, f"{name} (imported)")
                        local_profiles[new_name] = dict(src_def)
                        name_remap[name] = new_name
                        created_profiles += 1
                else:
                    local_profiles[name] = dict(src_def)
                    name_remap[name] = name
                    created_profiles += 1

        def _ensure_profile(name: str, duration: Any) -> None:
            nonlocal created_profiles
            if name and name not in local_profiles:
                # A duration that is no number seeds 0 s, as a missing one: the
                # preflight counted the cycle by its trace, so it must insert
                # (PR #558 review: "bad" saved an empty reference list).
                try:
                    seed = float(duration or 0)
                except (TypeError, ValueError, OverflowError):
                    seed = 0.0
                local_profiles[name] = {
                    "avg_duration": seed if math.isfinite(seed) and seed > 0 else 0.0
                }
                if math.isfinite(seed) and seed > 0:
                    # A run's length, not one entered: labelling the program's first
                    # run must not keep it as set by hand (PR #558 review).
                    local_profiles[name]["duration_from_run"] = True
                created_profiles += 1

        def _adopt_inserted_profile(name: str, duration: Any, existed: bool) -> None:
            # A reference's programme counts only once the reference went in (the
            # insert creates it): made first, a rejected reference (an empty trace)
            # left a programme with no sample or envelope (PR #558 review). Seeded
            # from the record's length when it reads, else the trace span stays.
            nonlocal created_profiles
            if existed or not name or name not in local_profiles:
                return
            created_profiles += 1
            # Its length is the trace's, a run's, whether or not the record's own
            # duration reads below (PR #558 review).
            local_profiles[name]["duration_from_run"] = True
            if isinstance(duration, bool):
                return
            try:
                seed = float(duration)
            except (TypeError, ValueError, OverflowError):
                return
            if math.isfinite(seed) and seed > 0:
                local_profiles[name]["avg_duration"] = seed
                local_profiles[name]["duration_from_run"] = True

        # Replace-mode wipes (hoisted so the id pools + dedup set below reflect the
        # post-wipe lists). Each ticked cycle category clears the list it actually writes to
        # (per the docstring's "each ticked category is wiped and replaced"), so real_cycles
        # routed to the default reference destination wipes reference_cycles too -- not just
        # when the reference_cycles category itself is ticked. The empty-payload guard above
        # already refused to run if the file had nothing to replace it with.
        wipe_past = False
        wiped_references: list[CycleDict] | None = None
        wiped_past: tuple[list[CycleDict], Any] | None = None
        if mode == "replace":
            wipe_reference = "reference_cycles" in cats or (
                "real_cycles" in cats and cycle_destination == "reference"
            )
            wipe_past = "real_cycles" in cats and cycle_destination == "real_history"
            if wipe_reference:
                # Put back if nothing refills it (checked after Step 3).
                wiped_references = list(self._data.get("reference_cycles") or [])
                self._data["reference_cycles"] = []
            if wipe_past:
                # Put back if nothing refills it (checked after Step 3).
                wiped_past = (
                    list(self._data.get("past_cycles") or []),
                    self._data.get("settings_changelog"),
                )
                self._data["past_cycles"] = []
                # The local settings history describes none of another appliance's
                # cycles that replace them (PR #529 review): listed, no Stop read.
                # The file's own history, when it brings one, replaces it below.
                local_log = self._data.get("settings_changelog")
                if isinstance(local_log, list) and (
                    str(meta.get("entry_id") or "") != str(self.entry_id)
                ):
                    self._data["settings_changelog"] = _mark_changelog_imported(local_log)

        # O(N) id pools threaded through the bulk cycle adds so SHA-id uniqueness stays
        # O(1) amortized instead of rebuilding the id set from the growing destination on
        # every insert (previously O(N^2) for a large import, all on the event loop).
        # Real cycles copied into past_cycles carry their own termination_reason,
        # so an old payload brings banked tails with it. Same re-arm as the
        # wholesale path: a selective import never runs _async_migrate_func
        # either, and the repair is idempotent.
        if (
            "real_cycles" in cats
            and _export_predates_banked_tail_repair(meta)
        ):
            # Both destinations (item 353). `real_history` copies the cycles
            # verbatim; `reference` - the DEFAULT - rebases them into
            # `reference_cycles` with `duration` taken from the trace span, which
            # includes the banked confirmation tail just the same.
            self._data[BANKED_TAIL_REPAIR_KEY] = True

        ref_id_pool: set[Any] = {c.get("id") for c in self._data.get("reference_cycles", []) if isinstance(c, dict)}
        past_id_pool: set[Any] = {c.get("id") for c in self._data.get("past_cycles", []) if isinstance(c, dict)}
        def _bare_store_id(raw_id: Any) -> str:
            # A reference cycle exported after a prior import already carries
            # meta.source="store:<id>". Strip EVERY leading "store:" so re-prefixing does not
            # accumulate "store:store:..." across round-trips and, crucially, so historical
            # double-prefixed values already persisted collapse to the same canonical id --
            # otherwise a later import of "store:<id>" would miss a stored "store:store:<id>"
            # and add a duplicate.
            sid = str(raw_id or "")
            while sid.startswith("store:"):
                sid = sid[len("store:"):]
            return sid

        def _ref_dedup_key(raw_id: Any) -> str:
            bare = _bare_store_id(raw_id)
            return f"store:{bare}" if bare else ""

        # Reference-cycle dedup: skip re-importing a reference cycle already held so a
        # repeated import stays idempotent (otherwise envelopes get double-weighted and
        # cycle_count inflates). Keyed on the CANONICAL source id, so a legacy double-prefixed
        # persisted value and a fresh single-prefixed import map to the same key.
        existing_ref_sources: set[str] = set()
        for c in self._data.get("reference_cycles", []):
            if not isinstance(c, dict):
                continue
            cyc_meta = c.get("meta")
            src = cyc_meta.get("source") if isinstance(cyc_meta, dict) else None
            if src:
                existing_ref_sources.add(_ref_dedup_key(src))

        # ── Step 2: reference cycles (shape-only) ───────────────────────────────
        # Each record is processed defensively: a single malformed record is skipped (not
        # fatal) so a replace-mode import can never abort part-way and leave a wiped
        # destination in an inconsistent state (the wipe above already happened).
        if "reference_cycles" in cats:
            for c in selected_refs:
                try:
                    orig = str(c.get("profile_name") or "")
                    target = name_remap.get(orig, orig)
                    if not target:
                        continue
                    # Stored as completed with no end reason below: a Cancel or an
                    # interrupted run would shape the envelope, as Step 3 knows
                    # (PR #558 review).
                    if _no_reference_run(c):
                        continue
                    src_meta = c.get("meta") if isinstance(c.get("meta"), dict) else {}
                    raw_sid = src_meta.get("source") or c.get("id")
                    dkey = _ref_dedup_key(raw_sid)
                    if dkey and dkey in existing_ref_sources:
                        continue  # already imported -> keep re-import idempotent
                    existed = target in local_profiles
                    cid = self._add_reference_cycle_nosave(
                        target,
                        c.get("power_data") or [],
                        {
                            "store_cycle_id": _bare_store_id(raw_sid),
                            "store_uploaded_at": src_meta.get("store_uploaded_at"),
                            "sampling_interval": c.get("sampling_interval"),
                            SYNTHETIC_OFFSETS_KEY: c.get(SYNTHETIC_OFFSETS_KEY),
                            # A trim, edit or length correction carried by an
                            # exported reference copy, under the real-cycles path's
                            # device gate (review of PR #529): dropped, a re-import
                            # loses the pin that keeps the #531 cut-off vote off
                            # the corrected length.
                            "manual_duration": (
                                c.get("manual_duration") if device_type_match else None
                            ),
                            **(
                                {k: src_meta.get(k) for k in ("trim", "edited")}
                                if device_type_match
                                else {}
                            ),
                        },
                        id_pool=ref_id_pool,
                    )
                    if cid:
                        _adopt_inserted_profile(target, c.get("duration"), existed)
                        if dkey:
                            existing_ref_sources.add(dkey)
                        touched.add(target)
                        ref_imported += 1
                except Exception:  # noqa: BLE001 - skip a malformed record, never abort the import
                    malformed_skipped += 1
                    self._logger.debug("selective import: skipped a malformed reference cycle", exc_info=True)

        # ── Step 3: real cycles (reference-shape or real-history) ───────────────
        if "real_cycles" in cats:
            # Identity set (native ids + prior import provenance) for real-history dedup.
            known_ids: set[str] = set()
            for c in self._data.get("past_cycles", []):
                if isinstance(c, dict):
                    if c.get("id"):
                        known_ids.add(str(c.get("id")))
                    imp = (c.get("meta") or {}).get("imported_from")
                    if imp:
                        known_ids.add(str(imp))
            for c in selected_past:
              try:
                orig = str(c.get("profile_name") or "")
                target = name_remap.get(orig, orig)
                if cycle_destination == "reference":
                    # Stored as completed below, so an interrupted run (a false
                    # start, a plug pull, a Cancel) would shape the envelope
                    # (register item 754). So would a Cancel kept completed by an
                    # older export (PR #558 review).
                    if _no_reference_run(c):
                        continue
                    raw_sid = c.get("id")
                    dkey = _ref_dedup_key(raw_sid)
                    if dkey and dkey in existing_ref_sources:
                        continue  # already imported as a reference cycle
                    existed = (target or "(imported)") in local_profiles
                    cid = self._add_reference_cycle_nosave(
                        target or "(imported)", c.get("power_data") or [],
                        {
                            SYNTHETIC_OFFSETS_KEY: c.get(SYNTHETIC_OFFSETS_KEY),
                            "store_cycle_id": _bare_store_id(raw_sid),
                            # Carried so the banked-tail repair can reach this
                            # cycle (item 353). A Smart-Terminated trace holds
                            # its confirmation tail, and `duration` here is the
                            # trace span, so without this the tail is baked into
                            # GOLDEN evidence that feeds avg_duration and nothing
                            # ever corrects it.
                            #
                            # **Only when the device types match** (item 365).
                            # Item 353 argued this was safe by construction
                            # because the only caller passing a reason is the
                            # real-history import, i.e. "the user's own history".
                            # That misses this path: on a MISMATCH the import
                            # forces `cycle_destination = "reference"`, and
                            # `real_cycles` carries no `device_specific` flag so
                            # it survives the category filter - foreign cycles
                            # land here too. Stamped, `async_repair_banked_tails`
                            # would treat a dishwasher's cycles as this washer's
                            # own: the non-dishwasher branch sets `allowance = 0`
                            # and cuts each trace at its last sample above the
                            # LOCAL `stop_threshold_w`, deleting the dishwasher's
                            # passive drying phase from cycles marked `golden`
                            # and rebuilding the profile from the shortened
                            # durations. The local threshold says nothing about
                            # where a different appliance's activity ended.
                            "termination_reason": (
                                c.get("termination_reason")
                                if device_type_match
                                else None
                            ),
                            # The user's own length correction (register item
                            # 384). The envelope build prefers it over the trace
                            # span and the banked-tail repair exempts a cycle that
                            # carries it; dropped here, the repair could cut a
                            # cycle the user had made longer, and the live floor
                            # lost its vouched length. Same device gate as above.
                            "manual_duration": (
                                c.get("manual_duration")
                                if device_type_match
                                else None
                            ),
                            # Its trim or edit, under the same device gate.
                            **(
                                {
                                    k: (c.get("meta") or {}).get(k)
                                    for k in ("trim", "edited")
                                }
                                if device_type_match and isinstance(c.get("meta"), dict)
                                else {}
                            ),
                        },
                        id_pool=ref_id_pool,
                    )
                    if cid:
                        _adopt_inserted_profile(
                            target or "(imported)", c.get("duration"), existed
                        )
                        if dkey:
                            existing_ref_sources.add(dkey)
                        touched.add(target or "(imported)")
                        ref_imported += 1
                else:  # real_history
                    orig_id = str(c.get("id") or "")
                    if orig_id and orig_id in known_ids:
                        continue  # already imported / round-trip -> skip duplicate
                    duration = _real_duration(c)
                    if duration is None or not _real_row_ok(c):
                        # Malformed real record -> skip, don't raise.
                        malformed_skipped += 1
                        continue
                    _ensure_profile(target, duration)
                    cyc = dict(c)
                    cyc["duration"] = duration
                    cyc["profile_name"] = target or None
                    meta_c = dict(cyc.get("meta") or {})
                    if orig_id:
                        meta_c["imported_from"] = orig_id
                    cyc["meta"] = meta_c
                    cyc.pop("id", None)  # let _add_cycle_data assign a fresh, collision-safe id
                    self._add_cycle_data(
                        cyc, target=self._data.setdefault("past_cycles", []), id_pool=past_id_pool
                    )
                    if orig_id:
                        known_ids.add(orig_id)
                        real_id_map[orig_id] = str(cyc["id"])
                    if target:
                        touched.add(target)
                    real_imported += 1
              except Exception:  # noqa: BLE001 - skip a malformed record, never abort the import
                  malformed_skipped += 1
                  self._logger.debug("selective import: skipped a malformed cycle", exc_info=True)

        # A replace whose every selected reference failed to insert (a malformed
        # record the preflight could not see) keeps the list it wiped rather than
        # saving an empty one (PR #558 review).
        if wiped_references and not self._data.get("reference_cycles"):
            self._logger.warning(
                "Import inserted no reference cycle: keeping the %d already stored",
                len(wiped_references),
            )
            self._data["reference_cycles"] = wiped_references
        # The same for real history: a record the preflight passed and the insert
        # still refused keeps the history (PR #558 review).
        if wiped_past is not None and not self._data.get("past_cycles"):
            if wiped_past[0]:
                self._logger.warning(
                    "Import inserted no real cycle: keeping the %d already stored",
                    len(wiped_past[0]),
                )
            self._data["past_cycles"] = wiped_past[0]
            if wiped_past[1] is None:
                self._data.pop("settings_changelog", None)
            else:
                self._data["settings_changelog"] = wiped_past[1]
        # Replaced only once a row went in: then the cadence measured on the old
        # history goes, and the result says so (its settings history marked). A
        # Replace that inserted nothing kept both (PR #558 review).
        replaced_past = wiped_past is not None and real_imported > 0
        if replaced_past and on_replace is not None:
            try:
                on_replace()
            except Exception:  # noqa: BLE001 - the import itself must complete
                self._logger.debug("Import follow-up failed", exc_info=True)
        # The programmes whose references the replace removed: rebuilt below (Step
        # 5), or a skipped interrupted trace left them their deleted references'
        # envelope (PR #558 review).
        ref_orphans: set[str] = set()
        if wiped_references and self._data.get("reference_cycles") is not wiped_references:
            kept_ids = {c.get("id") for c in self._data.get("reference_cycles") or []}
            ref_orphans = {
                str(c["profile_name"]) for c in wiped_references
                if isinstance(c, dict) and c.get("profile_name") and c.get("id") not in kept_ids
            }
        # Likewise the programmes whose real runs a Replace removed: a skipped row
        # (legacy duration 0) left one its deleted runs' envelope (PR #558 review).
        if replaced_past and wiped_past is not None:
            kept_ids = {c.get("id") for c in self._data.get("past_cycles") or []}
            ref_orphans |= {
                str(c["profile_name"]) for c in wiped_past[0]
                if isinstance(c, dict) and c.get("profile_name") and c.get("id") not in kept_ids
            }

        # ── Step 3b: backfill cycles (this machine's recovered history) ────────
        # Additive in both modes (see the docstring), deduped against every stored
        # cycle like the history-import apply, so a round trip into the same device
        # adds nothing. Category-gated on a device-type mismatch above.
        backfill_imported = 0
        if "backfill_cycles" in cats and selected_backfill:
            # Local import: history_import pulls in the detector, which the store does
            # not otherwise need at load time.
            from . import history_import  # pylint: disable=import-outside-toplevel
            from .const import (  # pylint: disable=import-outside-toplevel
                HISTORY_IMPORT_MAX_TOTAL_CYCLES,
                HISTORY_IMPORT_SOURCE,
            )

            backfill_target = self.get_backfill_cycles()
            stored = self.iter_stored_cycles()
            seen_keys = history_import.existing_dedup_keys(stored)
            intervals = history_import.stored_intervals(stored)
            backfill_id_pool: set[Any] = {
                c.get("id") for c in backfill_target if isinstance(c, dict)
            }
            room = max(0, HISTORY_IMPORT_MAX_TOTAL_CYCLES - len(backfill_target))
            for c in selected_backfill:
                try:
                    # A usable length, as real history: "bad" kept no dedup key, so
                    # the same file imported again added the row again (PR #558 review).
                    start, duration = c.get("start_time"), _real_duration(c)
                    if start is None or duration is None:
                        malformed_skipped += 1  # _add_cycle_data needs both
                        continue
                    key = history_import.dedup_key(start, duration)
                    if (key is not None and key in seen_keys) or history_import.overlaps_stored(
                        start, duration, intervals
                    ):
                        continue  # already on record (live, imported or backfilled)
                    if backfill_imported >= room:
                        malformed_skipped += 1  # over the per-device backfill cap
                        continue
                    orig = str(c.get("profile_name") or "")
                    target = name_remap.get(orig, orig)
                    if target:
                        _ensure_profile(target, duration)
                    cyc = dict(c)
                    cyc["duration"] = duration
                    cyc["profile_name"] = target or None
                    meta_c = dict(cyc.get("meta") or {})
                    meta_c.setdefault("source", HISTORY_IMPORT_SOURCE)
                    orig_id = str(c.get("id") or "")
                    if orig_id:
                        meta_c["imported_from"] = orig_id
                    cyc["meta"] = meta_c
                    review = cyc.get("ml_review")
                    if isinstance(review, dict) and "golden" in review:
                        # Never golden: nothing verified an auto-detected segment.
                        cyc["ml_review"] = {k: v for k, v in review.items() if k != "golden"}
                    cyc.pop("id", None)  # _add_cycle_data assigns a collision-safe id
                    self._add_cycle_data(cyc, target=backfill_target, id_pool=backfill_id_pool)
                    if key is not None:
                        seen_keys.add(key)
                    intervals = sorted([*intervals, *history_import.stored_intervals([cyc])])
                    if target:
                        touched.add(target)
                    backfill_imported += 1
                except Exception:  # noqa: BLE001 - skip a malformed record, never abort the import
                    malformed_skipped += 1
                    self._logger.debug(
                        "selective import: skipped a malformed backfill cycle", exc_info=True
                    )

        # ── Step 4: leaf categories (additive merge / replace) ──────────────────
        # The review requests taken from the file: only these follow its runs to
        # their stored ids below (PR #558 review).
        backup_pending: set[str] = set()
        for cat_id in cats:
            if cat_id in _STRUCTURAL_CATEGORIES:
                continue
            if cat_id == "lifetime_stats" and mode == "merge":
                continue  # never sum lifetime totals -- would double-count
            for key in _EXPORT_CATEGORIES.get(cat_id, {}).get("keys", []):
                if key not in data_dict:
                    continue
                src_val = data_dict.get(key)
                if key == "maintenance_programs" and isinstance(src_val, dict):
                    # Program names follow the profiles' import (#480): an
                    # "import as copy" renamed the file's profile.
                    src_val = {
                        task_id: list(dict.fromkeys(
                            name_remap.get(n, n) for n in names if isinstance(n, str)
                        ))
                        for task_id, names in src_val.items()
                        if isinstance(names, list)
                    }
                if (
                    key == "settings_changelog"
                    and isinstance(src_val, list)
                    and str(meta.get("entry_id") or "") != str(self.entry_id)
                ):
                    # Another device's settings history stays visible, but a Stop
                    # it records is not the one this appliance's cycles ended
                    # under (PR #529 review); an export without an entry id
                    # counts as another device's.
                    src_val = _mark_changelog_imported(src_val)
                if key == "pending_feedback" and isinstance(src_val, dict):
                    # A programme imported as a copy is the request's programme
                    # under its new name (PR #558 review).
                    renamed = {o: n for o, n in name_remap.items() if o != n}
                    if renamed:
                        src_val = copy.deepcopy(src_val)
                        for req in src_val.values():
                            _remap_review_request(req, renamed)
                    cur_pending = self._data.get(key)
                    backup_pending.update(
                        str(k) for k in src_val
                        if mode == "replace" or not isinstance(cur_pending, dict)
                        or k not in cur_pending
                    )
                if mode == "replace":
                    self._data[key] = src_val
                    continue
                cur = self._data.get(key)
                if isinstance(src_val, dict):
                    base = cur if isinstance(cur, dict) else {}
                    for k, v in src_val.items():
                        if key == "maintenance_programs" and isinstance(base.get(k), list):
                            # A task both stores configure does what either named.
                            base[k] = list(dict.fromkeys([*base[k], *v]))
                            continue
                        base.setdefault(k, v)  # keep-mine on key collision
                    self._data[key] = base
                elif isinstance(src_val, list):
                    base = cur if isinstance(cur, list) else []
                    _merge_list_dedup(
                        base, src_val,
                        # A change merged into another device and back is the
                        # local one: kept once, unmarked (review of PR #529).
                        (SETTINGS_CHANGELOG_IMPORTED_KEY,) if key == "settings_changelog" else (),
                    )
                    self._data[key] = base
                elif cur is None:
                    self._data[key] = src_val  # scalar: fill only when absent locally

        # An older export's cycles carry the pre-#498 energy; re-integrate them before
        # the rebuild below, and arm the full one for the carried envelopes (#495).
        # Idempotent, so this device's own cycles come out as they were.
        if _export_predates_energy_recompute(meta):
            _recompute_cycle_energy(self._data)
            self._data[CYCLE_ENERGY_REBUILD_KEY] = True

        # ── Step 5: envelopes -- carry for definition-only profiles, rebuild the rest ─
        src_envs = data_dict.get("envelopes") if isinstance(data_dict.get("envelopes"), dict) else {}
        local_envs = self._data.setdefault("envelopes", {})
        carried: set[str] = set()
        for orig, new_name in name_remap.items():
            if new_name in touched:
                continue  # will be rebuilt from imported cycles
            # Carry the file's envelope when the target has none, OR when the file
            # overwrote the definition in place (replace/overwrite: the file wins, so its
            # envelope must supersede the now-mismatched stale local one instead of being
            # discarded — otherwise matching keeps using the old shape).
            if orig in src_envs and (new_name not in local_envs or new_name in overwritten):
                local_envs[new_name] = src_envs[orig]  # keep it matchable without raw traces
                carried.add(new_name)
        # The programmes repaired below, by identity: a Delete or Rename does not
        # take this import's lock, and a Rename during a rebuild await moves the
        # definition to another key (PR #558 review).
        tracked = {
            n: local_profiles[n]
            for n in set(name_remap.values()) | touched | ref_orphans
            if isinstance(local_profiles.get(n), dict)
        }

        def _now_named(n: str) -> str | None:
            obj = tracked.get(n)
            if obj is None or local_profiles.get(n) is obj:
                return n if n in local_profiles else None
            return next((k for k, v in local_profiles.items() if v is obj), None)

        # Before the first await: a sample on a removed reference is the broken link
        # the orphan cleanup deletes a programme for, and a label edit can run that
        # cleanup while a rebuild below awaits (PR #558 review). The passes after the
        # rebuilds pick again from what then shapes each programme. Every programme,
        # not only those this file names: a Replace of real history can remove a
        # sample of one it sent no row for (PR #558 review).
        # The review requests the replace saw: one a run that ends during a rebuild
        # below queues is about a run the replace kept (PR #558 review).
        pending_now = self._data.get("pending_feedback")
        pending_seen = set(pending_now) if isinstance(pending_now, dict) else set()
        for p in sorted(local_profiles):
            prof = local_profiles.get(p)
            sid = prof.get("sample_cycle_id") if isinstance(prof, dict) else None
            if sid and self.find_stored_cycle(sid)[0] is None:
                prof["sample_cycle_id"] = self._own_sample_cycle_id(p)

        for p in sorted(touched):
            name = _now_named(p)
            if name is not None:
                await self.async_rebuild_envelope(name)
        # A programme given the file's envelope above keeps it; any other whose
        # references went is rebuilt from what still shapes it (none: its envelope
        # goes), its sample re-pointed. The file defining it is not enough: with no
        # envelope carried, the old one was built from the removed references (PR
        # #558 review).
        for p in sorted(ref_orphans - touched - carried):
            name = _now_named(p)
            if name is None:
                continue
            await self.async_rebuild_envelope(name)
            name = _now_named(p)  # again after the await
            prof = local_profiles.get(name) if name is not None else None
            if not isinstance(prof, dict):
                continue
            sid = prof.get("sample_cycle_id")
            if sid and self.find_stored_cycle(sid)[0] is None:
                prof["sample_cycle_id"] = self._own_sample_cycle_id(name)
        # A profile definition carries the SOURCE store's sample id, and imported
        # cycles get fresh ids. Dangling, it made `cleanup_orphaned_profiles` delete a
        # definition-only import at the next maintenance or label edit; on a round
        # trip it can name a local cycle of another programme. Re-point it at one of
        # the profile's own cycles, else clear it (the carried envelope still matches).
        # Every programme this import rebuilt or took references from too: a replace
        # whose rebuild found nothing to shape it left its sample on a removed
        # reference, and the orphan cleanup then deleted it (PR #558 review).
        for orig_name in sorted(set(name_remap.values()) | touched | ref_orphans):
            new_name = _now_named(orig_name)
            prof = local_profiles.get(new_name) if new_name is not None else None
            if not isinstance(prof, dict):
                continue
            sid = prof.get("sample_cycle_id")
            if sid and self.find_stored_cycle(sid)[0] is None:
                prof["sample_cycle_id"] = self._own_sample_cycle_id(new_name)
            else:
                self.heal_profile_sample(new_name)

        self._cached_sample_segments = {}
        # Re-apply the odometer floor: an import can add or replace past_cycles
        # after async_load already healed it, and export_data copies the STORED
        # value rather than the getter's floored one - so an export taken before
        # the next restart could report a lifetime count below its own retained
        # history. Only ever increases, and idempotent.
        self._heal_lifetime_cycle_count()
        self._seed_lifetime_cost()
        self._seed_lifetime_water()
        # A row stored under a new id (a legacy duration hashes differently once
        # normalised) keeps its pending review (PR #558 review).
        # Read from the requests as they were: a run can take the id another run
        # gives up, and moving in place carried the first run's request on to the
        # second (PR #558 review).
        # Only a request taken from the file moves: a local one under the same id
        # was about a local run the replace removed, which is not the file's run
        # (pruned below) (PR #558 review).
        pending = self._data.get("pending_feedback")
        if replaced_past and isinstance(pending, dict):
            # A local request was about a local run the replace removed. It stays
            # only on a run the file brought back under its own id; a row with no id
            # can hash to the removed run's id (300 and 300.0 s normalise alike) and
            # is not shown to be that run (PR #558 review).
            for key in [
                k for k in pending
                if k in pending_seen and k not in backup_pending and real_id_map.get(k) != k
            ]:
                del pending[key]
        if isinstance(pending, dict) and real_id_map:
            before = dict(pending)
            moves = {
                old_id: new_id for old_id, new_id in real_id_map.items()
                if old_id != new_id and old_id in before and old_id in backup_pending
            }
            after = {k: v for k, v in before.items() if k not in moves}
            source_of = {new_id: old_id for old_id, new_id in real_id_map.items()}
            if wiped_past is not None:
                # A request under an id a replacement row now carries for another
                # run is not that run's, and must not block the request moving onto
                # it (an unticked 300.0 s twin of a ticked 300 s run, PR #558 review).
                after = {k: v for k, v in after.items() if source_of.get(k, k) == k}
            else:
                # A merge likewise for a request taken from the file whose own run
                # was not imported: a local request under that id is about a local
                # run, and stays (PR #558 review).
                after = {
                    k: v for k, v in after.items()
                    if not (
                        k in backup_pending and k not in real_id_map
                        and source_of.get(k, k) != k
                    )
                }
            moved_in: set[str] = set()
            for old_id, new_id in moves.items():
                entry = before[old_id]
                if new_id in after:
                    after.setdefault(old_id, entry)  # taken: left where it was
                    continue
                if isinstance(entry, dict) and "cycle_id" in entry:
                    entry = {**entry, "cycle_id": new_id}
                after[new_id] = entry
                moved_in.add(new_id)
            if wiped_past is not None:
                # A request left under an id a replacement row now carries for
                # another run (two file runs normalised onto one id, 300 and 300.0
                # s) is not about that run: dropped (PR #558 review).
                for key in [k for k in after if k not in moved_in]:
                    if source_of.get(key, key) != key:
                        del after[key]
            pending.clear()
            pending.update(after)
        # A real-history replace can take cycles whose review requests stay
        # queued: drop them, as a split, merge or load does (#362), so they neither
        # show nor spend their programme's review budget.
        self.prune_orphaned_feedback()
        self._data_generation = getattr(self, "_data_generation", 0) + 1
        # Required, as the wholesale import's (PR #529 review).
        await self.async_save(required=True)

        settings_out: dict[str, Any] = {}
        if apply_settings and "settings" in cats and device_type_match:
            settings_out = _shareable_settings(meta.get("entry_options") or {})

        return {
            "profiles_imported": created_profiles,
            "real_cycles_imported": real_imported,
            "reference_cycles_imported": ref_imported,
            "backfill_cycles_imported": backfill_imported,
            "conflicts_resolved": conflicts_resolved,
            "skipped_cycles": malformed_skipped,
            "categories_applied": sorted(cats),
            "device_type_match": device_type_match,
            "settings": settings_out,
            "restore_point_saved": restore_point_saved,
            # The real history was replaced: its cycles ran under the imported
            # settings, not this device's (the settings-history Stop rows).
            "replaced_past_cycles": replaced_past,
        }

    async def delete_cycle(self, cycle_id: str) -> bool:
        """Delete a cycle by ID."""
        cycles = cast(list[CycleDict], self._data.get("past_cycles", []))
        initial_len = len(cycles)
        cycle_to_delete = next((c for c in cycles if c.get("id") == cycle_id), None)
        if not cycle_to_delete:
            # Not a real cycle -- it may be an imported store recording or a backfilled
            # history cycle, which live in their own lists (never in usage stats).
            return await self._delete_non_real_cycle(cycle_id)

        profile_name = cycle_to_delete.get("profile_name")
        self._data["past_cycles"] = [c for c in cycles if c.get("id") != cycle_id]

        if len(self._data["past_cycles"]) < initial_len:
            # Check profile references
            for _p_name, p_data in self.get_profiles().items():
                if p_data.get("sample_cycle_id") == cycle_id:
                    p_data["sample_cycle_id"] = None

            # Drop any pending feedback for this cycle so it can't orphan the
            # "needs review" count (the count would say 1 while the cycle is gone).
            self._data.get("pending_feedback", {}).pop(cycle_id, None)

            # Rebuild envelope if cycle belonged to a profile
            if profile_name:
                await self.async_rebuild_envelope(profile_name)

            await self.async_save()
            return True
        return False

    async def _delete_non_real_cycle(self, cycle_id: str) -> bool:
        """Delete a single imported store recording or backfilled history cycle.

        Rebuilds the affected profile's envelope so removing a bad import immediately
        stops influencing the matcher template. Returns False when neither list carries
        that id.
        """
        cycle: CycleDict | None = None
        for key in ("reference_cycles", "backfill_cycles"):
            items = cast(list[CycleDict], self._data.get(key, []))
            cycle = next((c for c in items if c.get("id") == cycle_id), None)
            if cycle is not None:
                self._data[key] = [c for c in items if c.get("id") != cycle_id]
                break
        if cycle is None:
            return False
        profile_name = cycle.get("profile_name")
        # Clear any profile that sampled this now-deleted reference cycle, mirroring
        # the real-cycle path in delete_cycle, so no sample id is left dangling.
        for _p_name, p_data in self.get_profiles().items():
            if p_data.get("sample_cycle_id") == cycle_id:
                p_data["sample_cycle_id"] = None
        if profile_name:
            # If removing this recording leaves the profile with no cycles at all
            # (no real, no imported), drop the now-empty profile. Otherwise a
            # sampleless import-only profile would be re-populated by
            # async_repair_profile_samples stealing an unlabeled real cycle into it.
            remaining = any(
                c.get("profile_name") == profile_name
                for c in self.iter_stored_cycles()
            )
            if remaining:
                await self.async_rebuild_envelope(profile_name)
            else:
                if self._data.get("profiles", {}).pop(profile_name, None) is not None:
                    self._profile_left()
                self._data.get("envelopes", {}).pop(profile_name, None)
                self._rename_maintenance_program(profile_name, None)  # #480
        await self.async_save()
        return True

    def get_cycle_power_data(self, cycle_id: str) -> list[tuple[float, float]]:
        """Return decompressed power data for a cycle as [(offset_s, watts), ...].

        Returns an empty list if the cycle is not found or has no power data.
        """
        # Imported and backfilled cycles live in their own lists; the panel opens them
        # from the same Cycles table, so all three are searched.
        cycle, _origin = self.find_stored_cycle(cycle_id)
        if cycle is None:
            return []
        return decompress_power_data(cycle)

    async def trim_cycle_power_data(
        self,
        cycle_id: str,
        new_start_s: float,
        new_end_s: float,
        extension: tuple[list[list[float]], list[float]] | None = None,
    ) -> bool:
        """Trim a cycle's power_data to the window [new_start_s, new_end_s].

        ``extension`` (#536, :func:`cycle_extension_points`): readings after the
        trace's end, from the power sensor's history, appended before the window
        is cut, so the end can move past the stored one. Only a cycle this device
        observed live (``past``), and not over the next stored run; its energy,
        cost and meter reading move with the added stretch.

        Offsets are renormalized so the kept segment starts at 0.0.
        The cycle's ``duration``, ``signature``, and ``sampling_interval`` are
        recomputed from the trimmed data.

        Returns True if successful, False if the cycle was not found or the
        resulting data is empty.

        Real and history-imported (``backfill``) cycles: an import can hold an end
        wait or a merged neighbour the user wants gone, and deleting it was the
        only way out (#518). A community-store ``reference`` cycle stays as
        downloaded.
        """
        cycle, origin = self.find_stored_cycle(cycle_id)
        if cycle is None or origin not in ("past", "backfill"):
            return False

        p_data = decompress_power_data(cycle)
        if not p_data:
            return False

        new_start_s = max(0.0, float(new_start_s))
        new_end_s = float(new_end_s)

        old_end_s = float(p_data[-1][0])
        ext_synthetic: list[float] = []
        ext_meter_wh = 0.0
        old_report_wh: float | None = None
        if extension is not None:
            ext_points, ext_synthetic = extension
            ext_points = [
                [float(o), float(w)] for o, w in ext_points
                if math.isfinite(float(o)) and math.isfinite(float(w)) and float(o) > old_end_s
            ]
            if origin != "past" or not ext_points:
                return False
            start_ts = _value_to_timestamp(cycle.get("start_time"))
            if start_ts is None or self._extension_overlaps(
                cycle_id, start_ts + old_end_s, start_ts + ext_points[-1][0]
            ):
                return False
            # The added stretch, held from the trace's last reading; its energy is
            # taken once the kept window is known.
            stretch = [[float(r[0]), float(r[1])] for r in (p_data[-1], *ext_points)]
            old_report_wh = cycle_report_energy_wh(cycle)
            p_data = [*p_data, *ext_points]

        # Guard against a destructive trim (#366): an inverted/empty window would
        # produce a zero- or single-sample segment that collapses the cycle to
        # duration 0 / energy 0. Reject before touching the cycle.
        if new_end_s <= new_start_s:
            return False

        # Snap both boundaries to a real sample offset (#373). Trim inputs round
        # to whole seconds, but sample offsets are frequently fractional -- a
        # nominal 10 s cadence drifts, so ~3132.3 is the norm -- and the
        # [start, end] filter below is inclusive, so a whole-second entry lands
        # just below the sample the user aimed at and silently drops it. Snapping
        # against the full-resolution stored trace (independent of any client-side
        # curve decimation) makes the kept window land on the samples the
        # boundaries name, on both ends.
        #
        # Snap *inward*, tolerating only the whole-second input quantization
        # (_TRIM_SNAP_TOLERANCE_S). Nearest-in-either-direction snapping could
        # widen the window by up to half a sample interval per side -- on a
        # coarse trace (samples at 0 s and 100 s, request 40-60 s) that silently
        # kept the entire cycle while meta["trim"] claimed a narrow window.
        offsets = [float(offset) for offset, _ in p_data]
        starts = [o for o in offsets if o >= new_start_s - _TRIM_SNAP_TOLERANCE_S]
        ends = [o for o in offsets if o <= new_end_s + _TRIM_SNAP_TOLERANCE_S]
        if not starts or not ends:
            return False
        new_start_s = min(starts)
        new_end_s = max(ends)
        if new_end_s <= new_start_s:
            return False

        kept = sorted(
            (
                (offset, power)
                for offset, power in p_data
                if new_start_s <= offset <= new_end_s
            ),
            key=lambda x: x[0],
        )
        if not kept:
            return False

        # Re-normalize offsets so the trimmed segment starts at 0.0
        base = kept[0][0]
        renorm: list[list[float]] = [
            [round(offset - base, 2), power] for offset, power in kept
        ]

        # A window that keeps fewer than two samples (or whose kept span is zero)
        # would collapse the cycle to duration 0 with no recovery. Reject here,
        # BEFORE the start_time mutation below, so the stored cycle is untouched
        # and the caller reports a failure instead of destroying data (#366).
        if len(renorm) < 2 or round(renorm[-1][0], 1) <= 0.0:
            return False

        # Advance start_time when trimming from the front
        if base > 0:
            start_ts = _value_to_timestamp(cycle.get("start_time"))
            if start_ts is not None:
                cycle["start_time"] = dt_util.utc_from_timestamp(
                    start_ts + base
                ).isoformat()
                self._start_edit_gen = getattr(self, "_start_edit_gen", 0) + 1

        # Recompute sampling interval
        if len(renorm) > 1:
            offsets_arr = np.array([r[0] for r in renorm], dtype=float)
            intervals = np.diff(offsets_arr)
            pos = intervals[intervals > 0]
            sampling_interval = float(np.median(pos)) if len(pos) > 0 else 1.0
        else:
            sampling_interval = 1.0

        # Recompute signature
        ts_arr = np.array([r[0] for r in renorm], dtype=float)
        p_arr = np.array([r[1] for r in renorm], dtype=float)
        if len(ts_arr) > 1:
            sig = compute_signature(ts_arr, p_arr)
            cycle["signature"] = dataclasses.asdict(sig)
        else:
            cycle["signature"] = None

        new_duration = round(renorm[-1][0], 1) if renorm else 0.0
        cycle["power_data"] = renorm
        remap_synthetic_offsets(
            cycle,
            lambda o: round(o - base, 2) if new_start_s <= o <= new_end_s else None,
            [round(o - base, 2) for o in ext_synthetic if new_start_s <= o <= new_end_s],
        )
        cycle["sampling_interval"] = round(sampling_interval, 1)
        cycle["duration"] = new_duration

        # Recompute energy and max_power from the trimmed trace so stored stats
        # reflect the kept window (not the pre-trim full cycle).
        ts_s = np.array([r[0] for r in renorm], dtype=float)
        p_s = np.array([r[1] for r in renorm], dtype=float)
        if len(ts_s) > 1:
            cycle["energy_wh"] = round(
                integrate_cycle_wh(ts_s, p_s), 3
            )
            cycle["max_power"] = round(float(np.max(p_s)), 1)
        elif len(ts_s) == 1:
            cycle["energy_wh"] = 0.0
            cycle["max_power"] = round(float(p_s[0]), 1)

        # Keep end_time consistent with the updated start_time and duration
        new_start_ts = _value_to_timestamp(cycle.get("start_time"))
        if new_start_ts is not None:
            cycle["end_time"] = dt_util.utc_from_timestamp(
                new_start_ts + new_duration
            ).isoformat()

        # Clear manual_duration override - trimmed duration is now authoritative
        cycle.pop("manual_duration", None)
        # The user reshaped the run: its status stays, and no later label takes
        # back a promotion of it (register item 727a).
        _finalise_promotion(cycle)
        cycle.pop("filed_duration", None)  # a new length: the run is filed anew

        extended = extension is not None and new_end_s > old_end_s
        if extended:
            # A meter reading stops where the cycle used to: the added stretch's
            # integrated energy carries it on. The cost follows the energy as an
            # energy re-integration moves it.
            # The stretch up to the kept end. A start cut at or past the old end
            # keeps none of the trace the meter reading describes: it is dropped
            # and the integrated energy stands in, as for a cycle with no meter.
            kept = [r for r in stretch if r[0] <= new_end_s]
            if len(kept) > 1:
                ext_meter_wh = integrate_cycle_wh(
                    np.array([r[0] for r in kept], dtype=float),
                    np.array([r[1] for r in kept], dtype=float),
                )
            # As cycle_report_energy_wh reads it: an imported numeric string
            # counts, an integer too large for a float does not.
            meter = cycle.get("energy_meter_wh")
            try:
                meter_wh = (
                    None if meter is None or isinstance(meter, bool) else float(meter)
                )
            except (TypeError, ValueError, OverflowError):
                meter_wh = None
            if new_start_s >= old_end_s:
                cycle.pop("energy_meter_wh", None)
            elif meter_wh is not None and math.isfinite(meter_wh):
                cycle["energy_meter_wh"] = round(meter_wh + ext_meter_wh, 3)
            if cycle.get("cost") is not None:
                try:
                    _rescale_cycle_cost(cycle, old_report_wh, cycle_report_energy_wh(cycle))
                except (TypeError, ValueError, OverflowError):
                    self._logger.debug("Could not move the cost with the extension", exc_info=True)

        # Mark the cycle as edited so store-upload provenance (qc) can distinguish a
        # trimmed cycle from a plain detected one.
        meta = cycle.setdefault("meta", {})
        if isinstance(meta, dict):
            meta["edited"] = True
            meta["trim"] = [round(new_start_s, 1), round(new_end_s, 1)]
            if extended:
                meta["extend"] = [round(old_end_s, 1), round(new_end_s, 1)]

        # Invalidate cached sample segments for this cycle so future lookups
        # are recomputed from the trimmed data
        self._drop_cached_sample_segments(cycle_id)

        # Rebuild envelope for the associated profile
        profile_name = cycle.get("profile_name")
        if profile_name:
            await self.async_rebuild_envelope(profile_name)
            # The cached anomaly marks were measured on the old time axis, and the
            # cycle detail prefers them: measured again on the kept window, with
            # the rest of the programme's against its rebuilt bands (PR #558 review).
            # A display aid: a failure here must not cost the trim its save.
            try:
                await self._async_refresh_cycle_artifacts(frozenset({str(profile_name)}))
            except Exception:  # pylint: disable=broad-exception-caught
                self._logger.debug("Artifact refresh after a trim failed", exc_info=True)
        else:
            cycle.pop("artifacts", None)

        await self.async_save()
        return True

    def _extension_overlaps(self, cycle_id: str, from_ts: float, to_ts: float) -> str | None:
        """The id of another run of this device, observed or history-imported,
        that starts at or after ``from_ts`` and at or before ``to_ts`` (#536), else
        None: an end moved past it would take its readings twice. A downloaded
        reference cycle ran in another home and is not one. Never raises."""
        try:
            for other in (*self.get_past_cycles(), *self.get_backfill_cycles()):
                if other.get("id") == cycle_id:
                    continue
                try:
                    ts = _value_to_timestamp(other.get("start_time"))
                except (TypeError, ValueError, OverflowError):
                    continue  # an impossible date must not end the scan
                # Inclusive at the trace's end: a split leaves the next run
                # starting on the first run's last reading.
                if ts is not None and from_ts <= ts <= to_ts:
                    return str(other.get("id") or "?")
        except Exception:  # noqa: BLE001
            return None
        return None

    def analyze_split_sync(
        self, cycle: CycleDict, min_gap_s: int = 900, idle_power: float = 2.0
    ) -> list[tuple[float, float]]:
        """Analyze cycle for potential splits (sync for executor)."""
        p_data = decompress_power_data(cycle)
        if not p_data:
            return []

        # Parse all points to (rel_t, power)
        points: list[tuple[float, float]] = []
        for offset_seconds, val in p_data:
            points.append((float(offset_seconds), float(val)))

        if not points:
            return []

        valid_segments: list[tuple[float, float]] = []
        seg_start = 0.0

        for i in range(1, len(points)):
            t, _ = points[i]
            prev_t, prev_p = points[i-1]

            # Detect idle gap
            gap = t - prev_t
            if prev_p < idle_power and gap > min_gap_s:
                # Segment ending at prev_t
                if (prev_t - seg_start) > 60:
                    valid_segments.append((seg_start, prev_t))
                seg_start = t

        # Last segment
        last_t = points[-1][0]
        if (last_t - seg_start) > 60:
            valid_segments.append((seg_start, last_t))

        if len(valid_segments) < 2:
            return []

        self._logger.debug(
            "Analyzed split for %s: found %d segments",
            cycle.get("id"),
            len(valid_segments)
        )
        return valid_segments

    def build_split_segments_from_offsets(
        self,
        cycle: CycleDict,
        split_offsets_s: list[float],
        min_segment_s: float = 60.0,
    ) -> list[tuple[float, float]]:
        """Build segments for a manual split from explicit offsets (seconds from cycle start).

        Returns adjacent [(start, end)] segments covering the cycle window, split at the
        given offsets. Offsets are sorted and deduplicated; offsets outside the cycle window
        or producing a sub-`min_segment_s` slice are dropped. Returns [] if fewer than two
        segments would result.
        """
        p_data = decompress_power_data(cycle)
        if not p_data:
            return []

        last_t = float(p_data[-1][0])
        if last_t <= 0:
            return []

        unique_offsets = sorted(
            {round(float(o), 3) for o in split_offsets_s if 0.0 < float(o) < last_t}
        )
        if not unique_offsets:
            return []

        filtered_offsets: list[float] = []
        for offset in unique_offsets:
            if offset <= min_segment_s:
                continue
            if offset >= (last_t - min_segment_s):
                continue
            if filtered_offsets and (offset - filtered_offsets[-1]) < min_segment_s:
                continue
            filtered_offsets.append(offset)

        if not filtered_offsets:
            return []

        boundaries = [0.0, *filtered_offsets, last_t]
        segments: list[tuple[float, float]] = []
        for i in range(len(boundaries) - 1):
            seg_start = boundaries[i]
            seg_end = boundaries[i + 1]
            if (seg_end - seg_start) >= min_segment_s:
                segments.append((seg_start, seg_end))

        if len(segments) < 2:
            return []

        self._logger.debug(
            "Built manual split for %s: %d segments at offsets %s",
            cycle.get("id"),
            len(segments),
            filtered_offsets,
        )
        return segments

    async def apply_split_interactive(
        self, cycle_id: str, segments: list[dict[str, Any]]
    ) -> list[str]:
        """Apply a manual split config.

        segments format: [{"start": float, "end": float, "profile": str|None}]
        Returns list of new cycle IDs.
        """
        cycles = cast(list[CycleDict], self._data.get("past_cycles", []))
        idx = next((i for i, c in enumerate(cycles) if c.get("id") == cycle_id), -1)

        if idx == -1:
            return []

        cycle = cycles[idx]

        # Validate before mutating — early returns below this point would otherwise
        # permanently delete the source cycle from the live list.
        start_dt_base_parsed = _parse_start_dt(cycle["start_time"])
        if not start_dt_base_parsed:
            return []

        p_data_tuples = decompress_power_data(cycle)
        if not p_data_tuples:
            return []

        # Pre-materialise all segment bounds before touching history; a malformed
        # segment that raises after the pop would leave the source cycle permanently
        # deleted with only partial children created.
        try:
            materialized_segs: list[tuple[float, float, str | None]] = []
            for seg in segments:
                if isinstance(seg, (list, tuple)):
                    seg_s = float(seg[0])
                    seg_e = float(seg[1])
                    seg_p: str | None = None
                else:
                    seg_s = float(seg["start"])
                    seg_e = float(seg["end"])
                    seg_p = seg.get("profile")
                if seg_e <= seg_s:
                    return []
                materialized_segs.append((seg_s, seg_e, seg_p))
        except (TypeError, ValueError, KeyError, IndexError, OverflowError):
            return []
        # A split into fewer than two pieces is not a real split; guard here so
        # an empty or single-element segments list can't pop the source cycle and
        # leave zero or one orphaned children.
        if len(materialized_segs) < 2:
            return []

        cycles.pop(idx)  # Remove original — all segments validated, safe to mutate

        new_ids: list[str] = []
        piece_bounds: list[tuple[CycleDict, float, float]] = []
        original_profile = cycle.get("profile_name")
        start_ts = start_dt_base_parsed.timestamp()

        # Prepare points (relative seconds)
        points: list[tuple[float, float]] = []
        for offset_seconds, val in p_data_tuples:
            points.append((float(offset_seconds), float(val)))
        # The parent's keepalive / invented rows (item 568); None when it does not say.
        parent_synthetic = synthetic_offset_keys(cycle)
        # A parent whose intervals never entered the live cadence model keeps its
        # pieces out of it too, as a merge does (PR #558 review).
        from .learning import counts_for_cadence  # pylint: disable=import-outside-toplevel

        parent_cadence = counts_for_cadence(cycle)

        # Create new cycles
        for seg_start, seg_end, seg_profile in materialized_segs:
            seg_dur = seg_end - seg_start
            new_cycle_start = start_dt_base_parsed + timedelta(seconds=seg_start)
            new_cycle_start_ts = new_cycle_start.timestamp()

            # Extract points for this segment
            p_data_abs: list[list[float]] = []

            # Find closest state before/at start to ensure continuity?
            # Or just take points strictly inside?
            # Generally better to capture the state at start 0.
            state_val = 0.0
            state_t: float | None = None
            for t, p in points:
                if t <= seg_start:
                    state_val = p
                    state_t = t
                else:
                    break

            # Start point (t=0 relative to new cycle)
            p_data_abs.append([round(new_cycle_start_ts, 1), state_val])
            # In the trace's format, for async_add_cycle to normalise with it. The
            # start point is a report only when a report sits exactly there.
            piece_synthetic: list[float] = []
            if parent_synthetic is not None and (
                state_t is None
                or offset_key(state_t) != offset_key(seg_start)
                or offset_key(state_t) in parent_synthetic
            ):
                piece_synthetic.append(round(new_cycle_start_ts, 1))

            for t, p in points:
                if seg_start < t <= seg_end:
                    p_data_abs.append([round(start_ts + t, 1), p])
                    if parent_synthetic is not None and offset_key(t) in parent_synthetic:
                        piece_synthetic.append(round(start_ts + t, 1))

            # Create Cycle Record
            new_cycle: dict[str, Any] = {
                "start_time": dt_util.as_utc(new_cycle_start).isoformat(),
                "end_time": dt_util.as_utc(new_cycle_start + timedelta(seconds=seg_dur)).isoformat(),
                "duration": round(seg_dur, 1),
                "status": "completed",
                "power_data": p_data_abs,
                "profile_name": seg_profile
            }
            if parent_synthetic is not None:
                new_cycle[SYNTHETIC_OFFSETS_KEY] = piece_synthetic
            if not parent_cadence:
                new_cycle["no_cadence"] = True
            # A piece of a run promoted against its programme's length is no
            # length of it either, as a trim or merge keeps it (PR #558 review).
            _finalise_promotion(new_cycle, (cycle,))
            # #579: the parent's water no longer describes a piece. Marked purged
            # with the parent's meter, scope and price; the split handler reads
            # each piece from the meter's history.
            if cycle.get("water_status") is not None:
                new_cycle.update(cycle_water_fields(
                    status=WATER_STATUS_PURGED,
                    dedicated=cycle.get("water_scope") == WATER_SCOPE_APPLIANCE,
                    meter=cycle.get("water_meter"),
                ))
                if cycle.get("water_price") is not None:
                    new_cycle["water_price"] = cycle["water_price"]
            await self.async_add_cycle(new_cycle)
            new_ids.append(new_cycle["id"])
            piece_bounds.append((new_cycle, seg_start, seg_end))

        # #471: a piece is rebuilt from the trace only, so it had no cost. Share a
        # captured meter reading by each piece's integrated energy (the total stays
        # what the meter measured), by its duration when the trace integrates to
        # nothing, then charge each piece at its parent's price.
        meter = cycle.get("energy_meter_wh")
        weight_key = "energy_wh"
        total_w = sum(float(pc.get("energy_wh") or 0.0) for pc, _, _ in piece_bounds)
        if total_w <= 0:
            weight_key = "duration"
            total_w = sum(float(pc.get("duration") or 0.0) for pc, _, _ in piece_bounds)
        for piece, seg_start, seg_end in piece_bounds:
            if meter is not None and total_w > 0:
                try:
                    piece["energy_meter_wh"] = round(
                        float(meter) * float(piece.get(weight_key) or 0.0) / total_w, 3
                    )
                except (TypeError, ValueError, OverflowError):
                    pass
            carry_cycle_cost(piece, cycle, seg_start, seg_end, self._logger)

        # Fix profile refs (handle original sample cycle logic)
        original_sample_id = cycle.get("id")
        best_replacement_id = None
        longest_dur = 0
        new_cycles_objs = [c for c in cycles if c["id"] in new_ids]

        for c in new_cycles_objs:
            # Only a segment that kept the original label: a piece the user labelled
            # as another programme is not this profile's run.
            if c.get("profile_name") != original_profile:
                continue
            d = c.get("duration", 0)
            if d > longest_dur:
                longest_dur = d
                best_replacement_id = c["id"]

        # Every profile that sampled the split (now deleted) cycle: the original one
        # moves to its longest own segment; any other (or the original, when no
        # segment kept its label) to one of its own cycles, else None. A pointer left
        # at the deleted id made `cleanup_orphaned_profiles` delete the profile.
        for p_name, p_data in self.get_profiles().items():
            if not isinstance(p_data, dict) or p_data.get("sample_cycle_id") != original_sample_id:
                continue
            if original_profile and p_name == original_profile and best_replacement_id:
                p_data["sample_cycle_id"] = best_replacement_id
            else:
                p_data["sample_cycle_id"] = self._own_sample_cycle_id(p_name)

        # Rebuild envelopes ONLY for the profiles whose dataset actually changed:
        # the original profile (it lost the parent cycle) plus any profile a labeled
        # segment was assigned to. This replaces a blanket rebuild-all-envelopes in
        # the caller, which re-scanned every profile serially and stalled low-power
        # hosts on a split (issue #311 follow-up).
        touched: set[str] = set()
        if original_profile:
            touched.add(original_profile)
        for seg in segments:
            if isinstance(seg, dict):
                seg_prof = seg.get("profile")
                if seg_prof:
                    touched.add(seg_prof)
        for name in touched:
            await self.async_rebuild_envelope(name)

        # The original cycle is gone; drop its now-orphaned pending feedback so the
        # "needs review" badge stays consistent with the review list (#362).
        self.prune_orphaned_feedback()

        await self.async_save()
        self._logger.info("Interactive Split Applied to %s -> %s", cycle_id, new_ids)
        return new_ids

    async def apply_merge_interactive(
        self, cycle_ids: list[str], target_profile: str | None
    ) -> str | None:
        """
        Merge multiple past cycles into a single cycle record, filling gaps between traces with short zero-power segments.
        
        Parameters:
            cycle_ids (list[str]): Unordered set of past-cycle IDs to merge; at least two IDs are required.
                The function internally sorts cycles by start_time and mutates the chronologically earliest cycle.
            target_profile (str | None): Profile name to assign to the merged cycle, or `None` to leave unlabeled.

        Description:
            When successful, this sorts the provided cycles by start_time and replaces the earliest cycle with the merged cycle,
            removing the other consumed cycles and updating related metadata.
        
            Side effects:
            - Updates the store's past_cycles (removes consumed cycles and replaces the first cycle with the merged record).
            - Clears any `manual_duration` override on the resulting cycle.
            - Updates `sample_cycle_id` references in profiles that pointed to removed cycles.
            - Attempts to recompute and store the merged cycle's signature.
            - Persists changes to storage and triggers envelope rebuilds for affected profiles.
        
        Returns:
            merged_id (str | None): The new merged cycle's ID if the merge was applied, `None` if the merge could not be performed.
        """
        if len(cycle_ids) < 2:
            return None

        cycles = self.get_past_cycles()
        target_cycles = [c for c in cycles if c.get("id") in cycle_ids]

        if len(target_cycles) != len(cycle_ids):
            return None

        # Sort by time - use timestamp comparison to handle mixed timezone offsets correctly
        def _cycle_start_ts(c: CycleDict) -> float:
            ts = _value_to_timestamp(c.get("start_time"))
            return ts if ts is not None else float("inf")

        target_cycles.sort(key=_cycle_start_ts)

        # Collect affected profiles for envelope rebuild
        affected_profiles: set[str] = set()
        for c in target_cycles:
            if c.get("profile_name"):
                affected_profiles.add(c["profile_name"])
        if target_profile:
            affected_profiles.add(target_profile)

        # We modify the first cycle (c1) to become the merged one
        c1 = target_cycles[0]
        ids_to_remove: list[str] = []

        # Base setup
        c1_start_dt = _parse_start_dt(c1["start_time"])
        if not c1_start_dt:
            return None

        # #471: each part's pricing and reported energy, captured before c1 is
        # rewritten, so the merged cycle can carry the parts' total cost.
        merge_parts: list[dict[str, Any]] = []
        part_meters: list[bool] = []
        for part in target_cycles:
            part_ts = _value_to_timestamp(part.get("start_time"))
            part_meters.append(part.get("energy_meter_wh") is not None)
            merge_parts.append({
                "offset": (part_ts - c1_start_dt.timestamp()) if part_ts is not None else 0.0,
                "cost": part.get("cost"),
                "energy_price": part.get("energy_price"),
                "energy_price_mode": part.get("energy_price_mode"),
                "price_timeline": part.get("price_timeline"),
                "report_wh": cycle_report_energy_wh(part),
                # #579: the parts' water, summed by merge_cycle_water.
                **{key: part.get(key) for key in WATER_CYCLE_FIELDS},
            })

        # Helper to get parsed points from a cycle
        def get_points(cy: CycleDict) -> list[tuple[float, float, float]]:
            # content: [(timestamp, offset, power)]
            raw = decompress_power_data(cy)
            res: list[tuple[float, float, float]] = []
            if not raw:
                return []
            base_dt = _parse_start_dt(cy["start_time"])
            if base_dt is None:
                return []
            base_t = base_dt.timestamp()
            for offset_seconds, val in raw:
                t_abs = base_t + float(offset_seconds)
                res.append((t_abs, float(offset_seconds), float(val)))
            return res

        # Start with C1 points
        merged_points_abs: list[list[float]] = [] # [timestamp, power]
        # The parts' keepalive / invented rows (item 568) and the gap fill, at
        # their absolute times; None once a consumed part does not say.
        merged_synthetic: list[float] | None = []

        def note_synthetic(cy: CycleDict, pts: list[tuple[float, float, float]]) -> None:
            nonlocal merged_synthetic
            keys = synthetic_offset_keys(cy)
            if keys is None or merged_synthetic is None:
                merged_synthetic = None
                return
            merged_synthetic.extend(t for t, off, _p in pts if offset_key(off) in keys)

        # Add C1 points
        c1_pts = get_points(c1)
        for t_abs, _, p in c1_pts:
            merged_points_abs.append([t_abs, p])
        note_synthetic(c1, c1_pts)

        # Use the maximum t_abs seen so far (guards against out-of-order or corrupted points)
        last_t_abs = max((pt[0] for pt in c1_pts), default=c1_start_dt.timestamp())

        # Iterate others
        max_power = c1.get("max_power", 0)

        for next_c in target_cycles[1:]:
            c_start_dt = _parse_start_dt(next_c.get("start_time"))
            if not c_start_dt:
                continue

            c_pts = get_points(next_c)
            if not c_pts:
                continue

            current_start_ts = c_pts[0][0]

            # --- GAP FILLING ---
            gap = current_start_ts - last_t_abs
            # If gap > 1s, inject 0W points to ensure graph drops to 0
            if gap > 1.0:
                merged_points_abs.append([last_t_abs + 0.1, 0.0])
                merged_points_abs.append([current_start_ts - 0.1, 0.0])
                if merged_synthetic is not None:
                    merged_synthetic.extend((last_t_abs + 0.1, current_start_ts - 0.1))

            # Append points; track the running maximum to guard against reversed/corrupt data
            for t_abs, _, p in c_pts:
                merged_points_abs.append([t_abs, p])
                if t_abs > last_t_abs:
                    last_t_abs = t_abs
            note_synthetic(next_c, c_pts)

            max_power = max(max_power, next_c.get("max_power", 0))
            ids_to_remove.append(next_c["id"])

        # Derive merged end time from power data when available; otherwise fall back to
        # the end_time field of the last cycle (handles cycles without recorded power data).
        if merged_points_abs:
            # Use the maximum absolute timestamp from all collected data points
            last_t_abs = max(pt[0] for pt in merged_points_abs)
            final_end_dt = dt_util.utc_from_timestamp(last_t_abs)
        else:
            last_cycle = target_cycles[-1]
            fallback_end_dt = _parse_start_dt(last_cycle.get("end_time"))
            if fallback_end_dt is not None:
                final_end_dt = fallback_end_dt
            else:
                final_end_dt = c1_start_dt

        new_dur = (final_end_dt - c1_start_dt).total_seconds()

        c1["start_time"] = dt_util.as_utc(c1_start_dt).isoformat()
        self._start_edit_gen = getattr(self, "_start_edit_gen", 0) + 1
        c1["end_time"] = dt_util.as_utc(final_end_dt).isoformat()
        c1["duration"] = round(new_dur, 1)
        c1["max_power"] = max_power
        c1["profile_name"] = target_profile
        # Remove manual_duration override so the freshly computed duration is shown
        c1.pop("manual_duration", None)
        # A new run: the status stays, and no later label takes it back (item 727a).
        # Promoted when any consumed part was, not only the first (PR #558 review).
        _finalise_promotion(
            c1, [c for c in target_cycles[1:] if c.get("id") in ids_to_remove]
        )
        c1.pop("filed_duration", None)
        # A consumed part whose intervals never entered the live cadence model keeps
        # the merged trace out of it too: its readings are in it (PR #558 review).
        # The live rule itself, so a Finish or an interrupted part counts as well.
        from .learning import counts_for_cadence  # pylint: disable=import-outside-toplevel

        if any(
            not counts_for_cadence(c)
            for c in target_cycles[1:] if c.get("id") in ids_to_remove
        ):
            c1["no_cadence"] = True
        # The first part's gate no longer says how the merged cycle ended (item 753).
        c1.pop("end_gate", None)

        # Generate new compressed power_data [offset, power]
        new_power_data: list[list[float]] = []
        c1_start_ts = c1_start_dt.timestamp()

        for t_abs, p in merged_points_abs:
            offset = round(t_abs - c1_start_ts, 1)
            new_power_data.append([offset, float(p)])

        c1["power_data"] = new_power_data
        set_synthetic_offsets(
            c1,
            None
            if merged_synthetic is None
            else [round(t_abs - c1_start_ts, 1) for t_abs in merged_synthetic],
        )

        # Recompute energy from the merged trace (merge keeps only c1's original
        # energy_wh which under-represents the combined cycle).
        try:
            ts_s = np.array([pt[0] for pt in new_power_data], dtype=float)
            p_s = np.array([pt[1] for pt in new_power_data], dtype=float)
            if len(ts_s) > 1:
                c1["energy_wh"] = round(
                    integrate_cycle_wh(ts_s, p_s), 3
                )
        except Exception:  # pylint: disable=broad-exception-caught
            self._logger.warning("Energy recompute failed after cycle merge", exc_info=True)

        # Only the parts the merge consumed: one it skipped (no usable trace) stays
        # in history with its own energy and cost.
        consumed = [True] + [c.get("id") in ids_to_remove for c in target_cycles[1:]]
        merge_parts = [p for p, keep in zip(merge_parts, consumed) if keep]
        any_meter = any(m for m, keep in zip(part_meters, consumed) if keep)
        # A meter reading of one part does not describe the whole: the merged
        # figure is the sum of every part's reported energy (meter or integrated).
        if any_meter:
            c1["energy_meter_wh"] = round(sum(p["report_wh"] for p in merge_parts), 3)
        else:
            c1.pop("energy_meter_wh", None)
        merge_cycle_cost(c1, merge_parts, self._logger)
        merge_cycle_water(c1, merge_parts)

        # New Hash ID
        new_id = hashlib.sha256(f"{c1['start_time']}_{c1['duration']}".encode()).hexdigest()[:12]
        old_c1_id = c1["id"]
        c1["id"] = new_id

        # Update references in profiles
        all_removed_ids = ids_to_remove + [old_c1_id]
        for p_data in self.get_profiles().values():
            if p_data.get("sample_cycle_id") in all_removed_ids:
                p_data["sample_cycle_id"] = new_id

        # Remove consumed cycles
        self._data["past_cycles"] = [
            c for c in cycles if c.get("id") not in ids_to_remove
        ]
        # The merged record carries `target_profile`'s label: a profile that sampled
        # one of the parts under another label re-points at its own cycle (after the
        # removal above, so a consumed part cannot be picked) or clears.
        for p_name, p_data in self.get_profiles().items():
            if isinstance(p_data, dict) and p_data.get("sample_cycle_id") == new_id:
                self.heal_profile_sample(p_name)

        # Update signature
        try:
            ts_arr = np.array([pt[0] for pt in new_power_data], dtype=float)
            p_arr = np.array([pt[1] for pt in new_power_data], dtype=float)
            if len(ts_arr) > 1:
                sig = compute_signature(ts_arr, p_arr)
                c1["signature"] = dataclasses.asdict(sig)
        except Exception as e:  # pylint: disable=broad-exception-caught
            self._logger.warning("Failed to update signature for merged cycle %s: %s", new_id, e)

        # Consumed cycles are gone; drop any pending feedback that pointed at them so
        # the "needs review" badge does not keep counting non-existent cycles (#362).
        self.prune_orphaned_feedback()

        await self.async_save()
        self._logger.info("Interactive Merge Applied: %s -> %s", cycle_ids, new_id)

        # Rebuild envelopes for all affected profiles
        for p_name in affected_profiles:
            await self.async_rebuild_envelope(p_name)

        return new_id

