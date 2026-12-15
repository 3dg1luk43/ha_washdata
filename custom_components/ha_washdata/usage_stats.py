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
"""How often an appliance runs (#542). Pure, no Home Assistant, never raises.

Counted from the cycles that ran (``notification_rules.cycle_end_is_finish``: every
status but interrupted, as the finish notification counts them; never a Cancel), observed live
(``past_cycles``, not reference or backfilled ones). A rate is the count over the
window scaled to a week or a month, over the part of the window the history covers,
so a 20-day history is not read as a quiet 90 days.
"""
from __future__ import annotations

import statistics
from datetime import datetime, timedelta, timezone
from typing import Any

from .const import TerminationReason
from .notification_rules import cycle_end_is_finish

#: The windows the panel offers, in days (None = the whole history).
USAGE_WINDOWS_DAYS: tuple[int | None, ...] = (30, 90, 365, None)
#: A rate needs at least this much history behind it.
USAGE_MIN_SPAN_DAYS = 7.0
DAYS_PER_MONTH = 30.44


def _ran(cycle: Any) -> bool:
    """A run that counts: a finished status, and not ended by Cancel (an imported
    record can keep ``completed`` beside ``user_cancel``; PR #558 review)."""
    return (
        isinstance(cycle, dict)
        and cycle_end_is_finish(cycle.get("status"))
        and cycle.get("termination_reason") != TerminationReason.USER_CANCEL
    )


def _plus_days(when: datetime, days: float) -> datetime | None:
    """``when`` plus ``days``, or None past the last date a datetime holds."""
    try:
        return when + timedelta(days=days)
    except OverflowError:
        return None


def _start(cycle: Any) -> datetime | None:
    try:
        raw = cycle.get("start_time")
        if isinstance(raw, datetime):
            when = raw
        elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
            # A legacy numeric start (epoch seconds), as ``pump_runs_today`` reads it.
            when = datetime.fromtimestamp(float(raw), tz=timezone.utc)
        elif isinstance(raw, str) and raw:
            try:
                when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            except ValueError:
                # Epoch seconds as text, which the store also reads as a start
                # (``profile_store._parse_start_dt``, PR #558 review).
                when = datetime.fromtimestamp(float(raw), tz=timezone.utc)
        else:
            return None
        # In UTC, so a window is elapsed time: a local wall clock 30 days back is
        # an hour off across a DST change.
        return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).astimezone(
            timezone.utc
        )
    except (AttributeError, TypeError, ValueError, OverflowError, OSError):
        return None


def usage_next_change(cycles: Any, now: datetime) -> datetime | None:
    """When the next run that counts leaves one of the attribute windows (30, 90,
    365 days), or the history first spans ``USAGE_MIN_SPAN_DAYS`` (a rate appears),
    or within the hour while the history cuts a window short (its span, and so its
    rate, grows with the clock; PR #558 review), or a run stamped ahead of the clock
    reaches its start, or None: a cached attribute set is
    current until then. Never raises."""
    try:
        now = now.astimezone(timezone.utc)
        starts = [s for s in (_start(c) for c in (cycles or []) if isinstance(c, dict)) if s]
        due = [
            # Guarded as the windows are: a first run in 9999 has no span deadline,
            # and must not take the future start with it (PR #558 review).
            span
            for first in (min(starts),) if starts
            for span in (_plus_days(first, USAGE_MIN_SPAN_DAYS),)
            if span is not None and span > now
        ] + [
            now + timedelta(hours=1)
            for first in (min(starts),) if starts
            if first > now - timedelta(days=365)
        ] + [
            out
            for c in (cycles or [])
            if _ran(c)
            for s in (_start(c),) if s is not None
            for w in (30, 90, 365)
            # Each on its own: one no date can hold (a start in 9999) raised and
            # took every other deadline with it (PR #558 review).
            for out in (_plus_days(s, w),)
            if out is not None and out >= now  # still counted at that instant (lo <= s)
        ] + [
            # A run stamped ahead of the clock is counted from its start (s <= now).
            s
            for c in (cycles or [])
            if _ran(c)
            for s in (_start(c),) if s is not None and s > now
        ]
        return min(due) if due else None
    except Exception:  # noqa: BLE001 - a cache bound must never break a sensor
        return None


def usage_stats(cycles: Any, now: datetime, window_days: int | None) -> dict[str, Any]:
    """``{count, span_days, per_week, per_month, median_gap_days}`` for one window.

    ``per_week`` / ``per_month`` are None under ``USAGE_MIN_SPAN_DAYS`` of history,
    ``median_gap_days`` (between consecutive starts) under two cycles.
    """
    out: dict[str, Any] = {
        "window_days": window_days, "count": 0, "span_days": 0.0,
        "per_week": None, "per_month": None, "median_gap_days": None,
    }
    try:
        now = now.astimezone(timezone.utc)
        starts_all = sorted(s for s in (_start(c) for c in (cycles or [])) if s is not None)
        if not starts_all:
            return out
        ran = sorted(
            s for c in (cycles or [])
            if _ran(c)
            for s in (_start(c),) if s is not None
        )
        lo = starts_all[0] if window_days is None else max(
            starts_all[0], now - timedelta(days=window_days)
        )
        inside = [s for s in ran if lo <= s <= now]
        span = max(0.0, (now - lo).total_seconds() / 86400.0)
        out["count"] = len(inside)
        out["span_days"] = round(span, 1)
        # A window the history cuts short starts AT the first cycle, so that cycle
        # opens the span rather than falling in it: counted, a weekly user with 7
        # days of history read as 2 a week.
        clipped = lo == starts_all[0]
        runs = len(inside) - 1 if clipped and inside and inside[0] == lo else len(inside)
        if span >= USAGE_MIN_SPAN_DAYS:
            out["per_week"] = round(runs / span * 7.0, 1)
            out["per_month"] = round(runs / span * DAYS_PER_MONTH, 1)
        if len(inside) >= 2:
            gaps = [(b - a).total_seconds() / 86400.0 for a, b in zip(inside, inside[1:])]
            out["median_gap_days"] = round(statistics.median(gaps), 1)
    except Exception:  # noqa: BLE001 - statistics must never break a reply or a sensor
        return out
    return out


def usage_summary(cycles: Any, now: datetime) -> dict[str, dict[str, Any]]:
    """Every window the panel offers, keyed ``"30"``, ``"90"``, ``"365"``, ``"all"``."""
    return {
        ("all" if w is None else str(w)): usage_stats(cycles, now, w) for w in USAGE_WINDOWS_DAYS
    }


def usage_attributes(cycles: Any, now: datetime) -> dict[str, Any]:
    """The cycle-count sensor's attributes (#542): fixed names, documented."""
    d30, d90, d365 = (usage_stats(cycles, now, w) for w in (30, 90, 365))
    return {
        "cycles_last_30_days": d30["count"],
        "cycles_last_365_days": d365["count"],
        "cycles_per_week_90d": d90["per_week"],
        "median_days_between_cycles_90d": d90["median_gap_days"],
    }
