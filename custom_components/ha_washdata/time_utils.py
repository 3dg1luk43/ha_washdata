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
"""Unified time/power-data utilities for WashData.

Canonical storage format for power_data: ``[[offset_seconds, power], ...]``
where ``offset_seconds`` is a float relative to the cycle's ``start_time``.

All helpers in this module accept *any* of the three in-flight formats and
normalise them to the canonical form so consumers never need to guess.

Formats recognised:
    - ``(datetime, float)``       – live trace from CycleDetector internals
    - ``(iso_str, float)``        – legacy on-disk format (pre-offset era)
    - ``[offset_float, float]``   – current canonical on-disk format
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from typing import Any, Literal, cast

import homeassistant.util.dt as dt_util

_LOGGER = logging.getLogger(__name__)


def utc_now() -> datetime:
    """Return the current time as an aware UTC datetime, for interval arithmetic.

    Two aware datetimes that share one tzinfo instance are subtracted on their
    wall-clock fields, and every ``dt_util.now()`` stamp shares HA's ZoneInfo, so
    ``now() - earlier_now()`` is an hour wrong across a DST change (audit
    DETECT-01). Use this for anything that is subtracted, compared or stored to
    be subtracted later; keep ``dt_util.now()`` only where the LOCAL clock is the
    point (quiet hours, "finished at 14:05"). It reads ``dt_util.now()`` rather
    than ``dt_util.utcnow()`` so tests that freeze ``dt_util.now`` keep
    controlling the clock.
    """
    return dt_util.as_utc(dt_util.now())

# Type aliases
PowerPoint = list[Any] | tuple[Any, ...]
PowerData = list[PowerPoint]


def detect_power_data_format(
    power_data: PowerData,
) -> Literal["offset", "iso", "datetime", "empty", "unknown", "unix_timestamp"]:
    """Identify which format a power_data list is in.

    Returns one of: ``"offset"``, ``"iso"``, ``"datetime"``, ``"empty"``,
    ``"unknown"``, ``"unix_timestamp"``.
    """
    if not power_data:
        return "empty"
    ts = None
    for sample in power_data:
        if isinstance(sample, (list, tuple)) and len(sample) >= 2 and sample[0] is not None:
            ts = sample[0]
            break
    if ts is None:
        return "unknown"
    if isinstance(ts, datetime):
        return "datetime"
    if isinstance(ts, str):
        return "iso"
    if isinstance(ts, (int, float)):
        # Values > 1e8 (≈ 3+ years of seconds) are absolute Unix epoch timestamps,
        # not relative offsets. Treat them differently so we can subtract start_time.
        try:
            value = float(ts)
        except OverflowError:   # an int beyond float range (an imported file)
            return "unknown"
        if value > 1e8:
            return "unix_timestamp"
        return "offset"
    return "unknown"


def power_data_to_offsets(
    power_data: PowerData,
    start_time_iso: str | None = None,
) -> list[list[float]]:
    """Normalise *any* power_data format to ``[[offset_sec, power], ...]``.

    Args:
        power_data: Input list in any recognised format.
        start_time_iso: ISO-8601 cycle start time string. Required when
            converting from the ISO-string format so that offsets can be
            computed. When converting from datetime format, used as the anchor
            if provided; falls back to the first sample's timestamp otherwise.
            Ignored for offset format.

    Returns:
        List of ``[offset_seconds, power]`` pairs. Empty list on failure.
    """
    if not power_data:
        return []

    fmt = detect_power_data_format(power_data)

    if fmt == "unix_timestamp":
        # Absolute Unix epoch floats - subtract cycle start to get relative offsets.
        base_ts: float | None = None
        if start_time_iso:
            try:
                parsed_start = dt_util.parse_datetime(start_time_iso)
                if parsed_start is not None:
                    base_ts = parsed_start.timestamp()
            except (ValueError, OSError, OverflowError) as e:
                _LOGGER.debug("Failed to parse start_time_iso %s: %s", start_time_iso, e)
        result: list[list[float]] = []
        for item in power_data:
            try:
                ts_abs = float(item[0])
                p = float(item[1])
                if base_ts is None:
                    base_ts = ts_abs  # use first reading as anchor
                offset = round(ts_abs - base_ts, 1)
                result.append([max(0.0, offset), p])
            except (TypeError, ValueError, KeyError, IndexError, OverflowError):
                continue
        return result

    if fmt == "offset":
        # Already canonical – return a clean list of [float, float]
        result: list[list[float]] = []
        for item in power_data:
            try:
                result.append([float(item[0]), float(item[1])])
            except (TypeError, ValueError, KeyError, IndexError, OverflowError):
                continue
        return result

    if fmt == "datetime":
        start_ts: float | None = None
        if start_time_iso:
            try:
                parsed_start = dt_util.parse_datetime(start_time_iso)
                if parsed_start is not None:
                    start_ts = parsed_start.timestamp()
            except (ValueError, OSError, OverflowError) as e:
                _LOGGER.debug("Failed to parse datetime %s: %s", start_time_iso, e)
        result: list[list[float]] = []
        for item in power_data:
            try:
                ts_raw = item[0]
                if not isinstance(ts_raw, datetime):
                    continue
                p = float(item[1])
                ts = ts_raw
                if start_ts is None:
                    start_ts = ts.timestamp()
                result.append([round(ts.timestamp() - start_ts, 1), p])
            except (TypeError, ValueError, AttributeError, KeyError, IndexError, OverflowError):
                continue
        return result

    if fmt == "iso":
        # We need start_time to compute offsets
        base_ts: float | None = None
        if start_time_iso:
            try:
                parsed = dt_util.parse_datetime(start_time_iso)
                if parsed is None:
                    return []
                base_ts = parsed.timestamp()
            except (ValueError, OSError, OverflowError) as e:
                _LOGGER.debug("Failed to parse datetime %s: %s", start_time_iso, e)
                return []

        result: list[list[float]] = []
        first_ts: float | None = None
        for item in power_data:
            try:
                ts_raw = item[0]
                if not isinstance(ts_raw, str):
                    continue
                p = float(item[1])
                parsed_ts = dt_util.parse_datetime(ts_raw)
                if parsed_ts is None:
                    continue
                t_val = parsed_ts.timestamp()
                if base_ts is not None:
                    offset = round(t_val - base_ts, 1)
                else:
                    # Fallback: use first reading as zero reference
                    if first_ts is None:
                        first_ts = t_val
                        _LOGGER.warning(
                            "power_data_to_offsets: start_time_iso missing/invalid; "
                            "shifting timestamps to first sample as zero reference "
                            "(first sample: %s, total samples: %d)",
                            ts_raw,
                            len(power_data),
                        )
                    offset = round(t_val - first_ts, 1)
                if offset < 0:
                    _LOGGER.debug(
                        "power_data_to_offsets: clamping negative offset %.1f to 0 "
                        "(power=%.1f, index=%d)",
                        offset, p, len(result),
                    )
                result.append([max(0.0, offset), p])
            except (TypeError, ValueError, AttributeError, KeyError, IndexError, OverflowError):
                continue
        return result

    _LOGGER.debug("power_data_to_offsets: unrecognised format, returning empty")
    return []


def migrate_power_data_to_offsets(cycle: dict[str, Any]) -> bool:
    """Migrate a single cycle's power_data to offset format in-place.

    Detects if ``power_data`` is still in legacy ISO-string format and converts
    it. Safe to call on already-converted cycles.

    Returns:
        ``True`` if the cycle was modified, ``False`` if no change was needed.
    """
    raw = cycle.get("power_data")
    if not isinstance(raw, list) or not raw:
        return False
    raw_power_data = cast(PowerData, raw)

    fmt = detect_power_data_format(raw_power_data)
    if fmt in ("offset", "empty"):
        return False  # Already canonical

    if fmt not in ("iso", "datetime", "unix_timestamp"):
        _LOGGER.warning(
            "migrate_power_data_to_offsets: unknown format '%s', skipping", fmt
        )
        return False

    start_time_raw = cycle.get("start_time")
    start_time_iso: str | None = (
        str(start_time_raw) if isinstance(start_time_raw, str) and start_time_raw else None
    )
    if fmt == "iso":
        if not start_time_iso:
            _LOGGER.warning(
                "migrate_power_data_to_offsets: missing start_time, skipping"
            )
            return False
        if dt_util.parse_datetime(start_time_iso) is None:
            _LOGGER.warning(
                "migrate_power_data_to_offsets: unparsable start_time '%s', skipping",
                start_time_iso,
            )
            return False

    converted = power_data_to_offsets(raw_power_data, start_time_iso)
    if not converted:
        _LOGGER.warning(
            "migrate_power_data_to_offsets: conversion produced empty result, skipping"
        )
        return False

    cycle["power_data"] = converted
    return True


#: Per-cycle field (register item 568): the offsets of the ``power_data`` rows that
#: are not a sensor report - the live watchdog's keepalives, which repeat the
#: sensor's last value, and the points a trace builder adds (the terminal point of
#: a capped or repaired end, a split piece's opening point, a merge's 0 W gap
#: fill). Present, every other row is a report; absent (anything recorded before
#: it, a history import, a store download), nobody knows, and the Playground keeps
#: reading a repeated value as silence. Offsets are on the trace's own 0.1 s grid.
SYNTHETIC_OFFSETS_KEY = "synthetic_offsets"


def offset_key(offset: Any) -> int | None:
    """``offset`` on the stored trace's 0.1 s grid, as an int to look rows up by."""
    try:
        value = float(offset)
    except (TypeError, ValueError, OverflowError):
        return None
    scaled = value * 10.0   # finite before scaling is not enough: 1e308 x 10 is inf
    return round(scaled) if math.isfinite(scaled) else None


def synthetic_offset_keys(cycle: Mapping[str, Any]) -> set[int] | None:
    """The :func:`offset_key` of every synthetic row, or None when ``cycle`` does not say."""
    raw = cycle.get(SYNTHETIC_OFFSETS_KEY)
    if not isinstance(raw, list):
        return None
    return {key for key in (offset_key(o) for o in raw) if key is not None}


def set_synthetic_offsets(cycle: dict[str, Any], offsets: Iterable[Any] | None) -> None:
    """Store ``offsets`` (new-trace offsets) as ``cycle``'s synthetic rows.

    Only an offset that names a row of ``cycle``'s current ``power_data`` is kept,
    as that row's own offset, so the field never names a reading the trace does not
    hold (a trim or compression that dropped it). None removes the field.
    """
    if offsets is None:
        cycle.pop(SYNTHETIC_OFFSETS_KEY, None)
        return
    raw = cycle.get("power_data")
    rows: dict[int, float] = {}
    if isinstance(raw, list) and raw:
        start = cycle.get("start_time")
        for off, _p in power_data_to_offsets(
            cast(PowerData, raw), start if isinstance(start, str) else None
        ):
            key = offset_key(off)
            if key is not None:
                rows.setdefault(key, float(off))
    wanted = {key for key in (offset_key(o) for o in offsets) if key is not None}
    cycle[SYNTHETIC_OFFSETS_KEY] = sorted(rows[key] for key in wanted if key in rows)


def remap_synthetic_offsets(
    cycle: dict[str, Any],
    mapper: Callable[[float], float | None],
    added: Iterable[Any] = (),
) -> None:
    """Carry ``cycle``'s synthetic rows through an in-place rewrite of its trace.

    Call it once ``power_data`` (and ``start_time``) are rewritten: ``mapper`` takes
    an old offset to the same row's new one (None for a dropped row), with the
    rewrite's own arithmetic, and ``added`` are the points the rewrite invented.
    A cycle without the field is left without it (unknown stays unknown).
    """
    old = cycle.get(SYNTHETIC_OFFSETS_KEY)
    if not isinstance(old, list):
        return
    moved: list[float] = []
    for raw in old:
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        new = mapper(value) if math.isfinite(value) else None
        if new is not None:
            moved.append(new)
    set_synthetic_offsets(cycle, [*moved, *added])


def normalize_synthetic_offsets(
    raw: Any, power_data: PowerData, start_time_iso: str | None
) -> list[float] | None:
    """``raw`` (a cycle's synthetic rows, in its ``power_data``'s format) as offsets.

    Converted by :func:`power_data_to_offsets` on the same anchor as the trace, so
    each comes out exactly as its row does. None when the cycle does not say, or
    the two lists are not in one format (then nobody knows which row is which).
    """
    if not isinstance(raw, list):
        return None
    if not raw:
        return []
    rows: PowerData = [[value, 0.0] for value in raw]
    if detect_power_data_format(rows) != detect_power_data_format(power_data):
        return None
    usable = False
    if start_time_iso:
        try:
            usable = dt_util.parse_datetime(start_time_iso) is not None
        except (ValueError, OverflowError, TypeError):
            usable = False
    if usable or not power_data:
        return [off for off, _p in power_data_to_offsets(rows, start_time_iso)]
    # No usable start time: the converter anchors each list on its own first row,
    # which would put the first synthetic row at 0 s. Converted behind the trace's
    # first row, they share its anchor, as the trace's own rows do.
    converted = power_data_to_offsets([power_data[0], *rows], None)
    if len(converted) != len(rows) + 1:
        return None   # the anchor row did not convert: which row is which is unknown
    return [off for off, _p in converted[1:]]
