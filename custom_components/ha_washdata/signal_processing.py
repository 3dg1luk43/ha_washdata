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
"""Signal processing primitives for WashData.

Constraint: NumPy only.
Constraint: All computations must be dt-aware (robust to irregular cadence).
Constraint: Resampling must be segment-based (no interpolation across gaps).
"""

from __future__ import annotations

import math
from bisect import bisect_right

from dataclasses import dataclass
from collections.abc import Sequence
from typing import List, Tuple

import numpy as np


@dataclass
class Segment:
    """A continuous metrics segment suitable for matching.

    Attributes:
        timestamps: Uniformly spaced timestamps (seconds)
        power: Interpolated power values (Watts)
        mask: Boolean mask (True = valid, False = gap/invalid).
              In strict segmentation, typically all True, but support mask for partial validity.
    """

    timestamps: np.ndarray
    power: np.ndarray
    mask: np.ndarray
    # Future extensibility: might add other channels here


def energy_gap_threshold_s(timestamps: np.ndarray) -> float:
    """Data-driven gap threshold (seconds) for energy integration.

    Ten times the median sample interval, clamped to ``[60, 3600]``. Segments
    longer than this are treated as sensor outages and excluded from the energy
    sum, without masking valid slow-sampling configurations. Single source for
    both persistence paths (``manager._on_cycle_end`` / ``ProfileStore.async_add_cycle``).
    """
    ts = np.asarray(timestamps, dtype=float)
    if ts.size < 2:
        return 3600.0
    intervals = np.diff(np.sort(ts))
    positive = intervals[intervals > 0]
    median_interval = float(np.median(positive)) if positive.size > 0 else 0.0
    return float(np.clip(10.0 * median_interval, 60.0, 3600.0))


def integrate_wh(
    timestamps: np.ndarray,
    power: np.ndarray,
    *,
    max_gap_s: float | None = None,
) -> float:
    """Compute energy in Wh using trapezoidal integration.

    Args:
        timestamps: Array of timestamps in seconds (must be ascending).
        power: Array of power values in Watts.
        max_gap_s: When set, segments whose ``dt`` exceeds this (or is non-positive)
            are excluded, so sensor-outage gaps don't inflate the total. When
            ``None`` (default) every segment is integrated - the original behaviour.

    Returns:
        Energy in Watt-hours.
    """
    if len(timestamps) < 2:
        return 0.0

    # np.diff(timestamps) is in seconds; divide by 3600 for hours.
    dt_hours = np.diff(np.asarray(timestamps, dtype=float)) / 3600.0
    power = np.asarray(power, dtype=float)

    # Trapezoidal rule: (p[i] + p[i+1]) / 2 * dt
    avg_power = (power[:-1] + power[1:]) * 0.5

    if max_gap_s is None:
        return float(np.sum(avg_power * dt_hours))

    mask = (dt_hours > 0) & (dt_hours <= float(max_gap_s) / 3600.0)
    return float(np.sum(avg_power[mask] * dt_hours[mask]))


def cumulative_wh(timestamps: np.ndarray, power: np.ndarray) -> np.ndarray:
    """Running :func:`integrate_wh` (no gap mask) at each reading, from the first.

    ``out[k] - out[lo]`` equals ``integrate_wh(ts[lo:k + 1], p[lo:k + 1])`` and, when
    no interval in it exceeds ``max_gap_s``, the masked form too; a scan over many
    windows of one trace reads them in O(1) each instead of re-integrating.
    """
    ts = np.asarray(timestamps, dtype=float)
    ps = np.asarray(power, dtype=float)
    if ts.size < 2:
        return np.zeros(ts.size, dtype=float)
    dt = np.diff(ts)
    # Non-positive intervals add nothing, as integrate_wh's mask leaves them out.
    seg = np.where(dt > 0, (ps[:-1] + ps[1:]) * 0.5 * dt / 3600.0, 0.0)
    return np.concatenate(([0.0], np.cumsum(seg)))


def cumulative_held_wh(timestamps: Sequence[float], power: Sequence[float]) -> list[float]:
    """Energy (Wh) from the first reading to each reading, each held to the next.

    The held model of :func:`integrate_cycle_wh` with no gap rule (a caller skips
    outages itself), as running sums: ``held_wh_until`` reads any instant from it.
    """
    out = [0.0]
    for k in range(1, len(timestamps)):
        out.append(out[-1] + float(power[k - 1]) * (float(timestamps[k]) - float(timestamps[k - 1])) / 3600.0)
    return out


def held_wh_until(
    timestamps: Sequence[float], power: Sequence[float], cumulative: list[float], t: float
) -> float:
    """Held energy (Wh) from the first reading to instant ``t``, from
    :func:`cumulative_held_wh`'s running sums; 0 at or before the first reading
    (no reading holds there: review of PR #529, a window reaching back past the
    pause's first reading read a negative term and looked fuller than it was)."""
    if not timestamps or t <= float(timestamps[0]):
        return 0.0
    k = bisect_right(timestamps, t) - 1
    k = max(0, min(k, len(timestamps) - 1))
    return cumulative[k] + float(power[k]) * (t - float(timestamps[k])) / 3600.0


#: A stored cycle's interval longer than this is an outage, not a held reading.
#: The top of ``energy_gap_threshold_s``'s range; 0.2% of 1018 recorded cycles have
#: one (``devtools/cycle_energy_eval.py``).
CYCLE_ENERGY_MAX_GAP_S = 3600.0


def integrate_cycle_wh(timestamps: np.ndarray, power: np.ndarray) -> float:
    """Energy (Wh) of a stored cycle trace: every stored-energy writer uses it.

    Each reading holds until the next one, which is what a Home Assistant power
    sensor means (a state lasts until it changes) and how the live accumulator
    counts. Only an interval over ``CYCLE_ENERGY_MAX_GAP_S`` is left out.

    The trapezoid with the median gap rule (``integrate_wh`` +
    ``energy_gap_threshold_s``, kept for the end gates) stored 429 Wh for a 1566 Wh
    dishwasher cycle (#498): the watchdog's 30 s keepalives in the quiet stretches
    set the median, so a heater the plug did not re-report for 5 minutes counted as
    nothing, and trimming the 0 W tail moved the figure. A cadence-derived ceiling
    of any kind fails the same way on a change-only plug, whose silences are its
    steady states; under the hold an interval after a low reading costs little
    whichever way it is judged.
    """
    ts = np.asarray(timestamps, dtype=float)
    pw = np.asarray(power, dtype=float)
    if ts.size < 2 or pw.size != ts.size:
        return 0.0
    order = np.argsort(ts, kind="stable")
    ts, pw = ts[order], pw[order]
    dt = np.diff(ts)
    mask = (dt > 0) & (dt <= CYCLE_ENERGY_MAX_GAP_S)
    return float(np.sum(pw[:-1][mask] * dt[mask]) / 3600.0)



# ─── Time-weighted energy cost (#426) ─────────────────────────────────────────
#
# A dynamic tariff moves while the appliance runs, so the single price in force
# when the cycle ended is not the price the energy was bought at. These helpers
# integrate the power trace against a piecewise-constant price timeline instead.
#
# Pure and hass-free on purpose: the manager (live cycles), the recorder backfill
# (historic cycles) and the tests all go through the same math, so a cycle costed
# live and the same cycle recosted from recorder history cannot disagree.


def compact_price_timeline(
    points: Sequence[Tuple[float, float]],
    *,
    max_points: int = 240,
    decimals: int = 6,
) -> List[Tuple[float, float]]:
    """Normalize a ``(offset_s, price)`` timeline for storage.

    Sorts by offset, rounds prices, drops entries that repeat the previous price
    (a tariff that did not change costs nothing to record), and coarsens to at
    most ``max_points`` by keeping the entries that introduce the largest price
    steps - the points that matter least to the integral go first, so the capped
    timeline stays close to the uncapped one instead of being truncated at an
    arbitrary time.
    """
    cleaned: List[Tuple[float, float]] = []
    for entry in points or []:
        try:
            offset = float(entry[0])
            price = round(float(entry[1]), decimals)
        except (TypeError, ValueError, IndexError, OverflowError):
            # OverflowError: json keeps an oversized integer literal as an unbounded
            # int, and float() on one of those raises rather than returning inf. An
            # imported cycle's price_timeline reaches here unvalidated, and this
            # function's contract is to drop a malformed entry, not to raise.
            continue
        if not np.isfinite(offset) or not np.isfinite(price):
            # nan AND +-inf: "inf" parses out of a sensor state like any other
            # float, and an infinite price makes every downstream cost infinite.
            continue
        cleaned.append((offset, price))
    if not cleaned:
        return []
    cleaned.sort(key=lambda item: item[0])

    deduped: List[Tuple[float, float]] = []
    for offset, price in cleaned:
        if deduped and deduped[-1][1] == price:
            continue
        deduped.append((offset, price))

    if max_points > 0 and len(deduped) > max_points:
        # Rank the entries by the size of the price step each one introduces and keep
        # the largest. Index 0 is never a candidate - it anchors the price in force at
        # cycle start. Ranked in one pass rather than removing the smallest step
        # repeatedly: this also runs on the event loop (the in-memory bound in
        # ``manager._append_price_sample``), and the quadratic version is what a
        # pathologically chatty price entity would pay for.
        ranked = sorted(
            range(1, len(deduped)),
            key=lambda i: abs(deduped[i][1] - deduped[i - 1][1]),
            reverse=True,
        )
        keep = set(ranked[: max_points - 1])
        keep.add(0)
        deduped = [deduped[i] for i in sorted(keep)]
    return deduped


# Numerators that are a hundredth of the currency: a Tibber sensor in ct/kWh read as
# EUR/kWh costs every cycle 100x (#570). Compared lowercased, a trailing period
# dropped ("Rp./kWh").
_PRICE_SUBUNITS = frozenset(
    {"ct", "c", "cent", "cents", "¢", "€ct", "c€", "p", "pence", "öre", "øre", "ore",
     "rp", "rappen", "gr"}
)
# The energy a price is quoted per, as (multiplier, divisor) to reach per kWh.
_PRICE_ENERGY_PER_KWH = {"kwh": (1, 1), "wh": (1000, 1), "mwh": (1, 1000)}


def price_per_kwh(value: float, unit: str | None) -> float | None:
    """``value`` read in ``unit``, as currency per kWh; None for an unrecognised unit.

    The numerator is a currency (taken as is) or one of its cent subunits (/100);
    the denominator is kWh, Wh (x1000) or MWh (/1000), case and spaces ignored
    ("EUR / MWh"). No denominator, or no unit at all (an ``input_number``), is
    read as already per kWh, as before #570. Anything else (``EUR/m³``, two
    slashes) returns None: the caller decides what to do with an unknown unit.
    Pure, never raises.
    """
    text = str(unit or "").strip().lower()
    if not text:
        return value
    parts = text.split("/")
    if len(parts) > 2:
        return None
    multiplier, divisor = 1, 1
    if len(parts) == 2:
        per = _PRICE_ENERGY_PER_KWH.get("".join(parts[1].split()))
        if per is None:
            return None
        multiplier, divisor = per
    if parts[0].strip().rstrip(".") in _PRICE_SUBUNITS:
        divisor *= 100
    # Multiply then divide by integers: 38.45 / 100 is 0.3845, 38.45 * 0.01 is not.
    return value * multiplier / divisor


# Water (#579). Litres per unit of a cumulative meter, keys lowercased with spaces
# removed: Home Assistant's water units (L, mL, m³, gal, ft³, CCF) and the spellings
# meters use for them. A US gallon; CCF is 100 ft³.
US_GALLON_L = 3.785411784
_CUBIC_FOOT_L = 28.316846592
_VOLUME_LITRES = {
    "l": 1.0, "liter": 1.0, "litre": 1.0, "liters": 1.0, "litres": 1.0,
    "ml": 0.001,
    "m³": 1000.0, "m3": 1000.0,
    "gal": US_GALLON_L,
    "ft³": _CUBIC_FOOT_L, "ft3": _CUBIC_FOOT_L,
    "ccf": 100 * _CUBIC_FOOT_L,
    "mcf": 1000 * _CUBIC_FOOT_L,
}
# The time a flow is quoted per, in minutes.
_FLOW_MINUTES = {
    "s": 1 / 60, "sec": 1 / 60, "min": 1.0, "h": 60.0, "hr": 60.0, "d": 1440.0, "day": 1440.0,
}


def water_litres_factor(unit: str | None) -> float | None:
    """Litres per unit of a water meter reading in ``unit``.

    No unit at all is read as litres (a template or an ``input_number`` without
    one); an unrecognised unit returns None, so a wrongly picked entity (kWh, W)
    gives no total rather than a wrong one. Pure, never raises."""
    text = "".join(str(unit or "").split()).lower()
    if not text:
        return 1.0
    return _VOLUME_LITRES.get(text)


def water_flow_factor(unit: str | None) -> float | None:
    """L/min per unit of a flow reading in ``unit`` (``<volume>/<time>``).

    No unit at all is read as L/min; anything else this table does not know
    returns None. Pure, never raises."""
    text = "".join(str(unit or "").split()).lower()
    if not text:
        return 1.0
    parts = text.split("/")
    if len(parts) != 2:
        return None
    litres = _VOLUME_LITRES.get(parts[0])
    minutes = _FLOW_MINUTES.get(parts[1])
    if litres is None or minutes is None:
        return None
    return litres / minutes


def water_price_per_m3(value: float, unit: str | None, us_customary: bool = False) -> float | None:
    """A water price read in ``unit``, as currency per m³; None for an unknown unit.

    ``<currency>/<volume>``: the numerator a currency or one of its cent subunits
    (/100, as for energy, #570); the denominator any meter volume unit. No unit,
    or no denominator, is the static price's own unit: per m³, or per US gallon
    when Home Assistant uses US customary units. Pure, never raises."""
    try:
        price = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(price):
        return None
    text = str(unit or "").strip().lower()
    parts = text.split("/") if text else [""]
    if len(parts) > 2:
        return None
    if len(parts) == 2:
        litres = _VOLUME_LITRES.get("".join(parts[1].split()))
        if litres is None:
            return None
    else:
        # A bare volume or flow is a meter, not a price: the meter picked as its
        # own price would charge the reading per m³ (the #439 trap, for water).
        bare = "".join(parts[0].split())
        if bare in _VOLUME_LITRES:
            return None
        litres = US_GALLON_L if us_customary else 1000.0
    divisor = 100 if parts[0].strip().rstrip(".") in _PRICE_SUBUNITS else 1
    return price * 1000.0 / litres / divisor


def integrate_wh_by_price(
    timestamps: np.ndarray,
    power: np.ndarray,
    price_points: Sequence[Tuple[float, float]],
    *,
    max_gap_s: float | None = None,
) -> List[Tuple[float, float]]:
    """Split a trace's energy across a piecewise-constant price timeline.

    Returns ``[(price, wh), ...]``, one entry per price point, in timeline order.

    Each trapezoid interval is charged whole to the price in force at its
    *midpoint* rather than being split at the price boundary. That keeps the sum
    of the returned Wh **exactly** equal to :func:`integrate_wh` over the same
    inputs, which is what lets the caller apportion an external meter reading
    across the segments without the two figures drifting apart. Splitting would
    also break the ``max_gap_s`` outage mask: a boundary inserted inside a gap
    would turn one excluded interval into two short included ones. The error is
    bounded by a single sample interval per price change - seconds against a
    tariff that steps hourly.
    """
    try:
        prices = [float(p) for _, p in price_points or []]
        offsets = np.asarray([float(o) for o, _ in price_points or []], dtype=float)
    except (TypeError, ValueError, OverflowError):
        # Same JSON boundary as compact_price_timeline above, which already drops
        # an entry for exactly these reasons: an imported or hand-edited
        # price_timeline keeps an oversized integer literal as an unbounded int,
        # and float() on one raises rather than returning inf. Every in-repo
        # caller compacts first, so this only binds a direct caller - and for one
        # of those "unusable timeline" means no timeline, which is the empty
        # return cycle_cost below already falls back on. Returning a zero Wh per
        # price instead would claim the timeline was fine and the trace carried no
        # energy, a different statement that only lands on the same fallback by
        # accident.
        return []
    if not prices:
        return []
    ts = np.asarray(timestamps, dtype=float)
    pw = np.asarray(power, dtype=float)
    if ts.size < 2 or pw.size != ts.size:
        return [(price, 0.0) for price in prices]

    dt_hours = np.diff(ts) / 3600.0
    avg_power = (pw[:-1] + pw[1:]) * 0.5
    energy = avg_power * dt_hours
    if max_gap_s is not None:
        mask = (dt_hours > 0) & (dt_hours <= float(max_gap_s) / 3600.0)
        energy = np.where(mask, energy, 0.0)

    midpoints = (ts[:-1] + ts[1:]) * 0.5
    # side="right" - 1 gives the last price point at or before the midpoint.
    # Clipped at 0 so a trace that starts before the first price point is charged
    # at that first price rather than dropped.
    idx = np.clip(np.searchsorted(offsets, midpoints, side="right") - 1, 0, len(prices) - 1)
    totals = np.bincount(idx, weights=energy, minlength=len(prices))
    return [(prices[i], float(totals[i])) for i in range(len(prices))]


def cycle_cost(
    timestamps: np.ndarray,
    power: np.ndarray,
    price_points: Sequence[Tuple[float, float]],
    *,
    max_gap_s: float | None = None,
    report_wh: float | None = None,
) -> Tuple[float, float] | None:
    """Time-weighted cost of a cycle, and the effective price per kWh it implies.

    ``report_wh`` is the user-facing energy figure when it differs from the
    integral - i.e. an external meter's start->end delta (issue #316). The
    segments are scaled so they sum to it, which apportions the meter's total by
    the shape of the power trace and guarantees ``cost == report_wh/1000 *
    effective_price``. Without that, the cost shown next to a kWh figure would be
    computed from a different amount of energy than the kWh figure itself.

    Returns ``None`` when the trace carries no energy to charge for, or when
    ``report_wh`` is given but is not a usable positive figure, so the caller can
    fall back to the single-price behaviour instead of reporting a false zero or a
    cost that describes a different amount of energy than the kWh beside it.
    """
    segments = integrate_wh_by_price(timestamps, power, price_points, max_gap_s=max_gap_s)
    if not segments:
        return None
    integrated = sum(wh for _, wh in segments)
    if integrated <= 0:
        return None
    scale = 1.0
    if report_wh is not None:
        try:
            report = float(report_wh)
        # OverflowError alongside the rest, as in compact_price_timeline above: an
        # imported or hand-edited record keeps an oversized integer literal as an
        # unbounded int, and float() on one raises instead of returning inf. This
        # function's contract is to hand the decision back, not to raise.
        except (TypeError, ValueError, OverflowError):
            return None
        if not np.isfinite(report) or report <= 0:
            # The caller asked for the cost of *this* figure. Costing the trace
            # integral instead would print a price beside a 0 kWh readout, so hand
            # the decision back rather than answer a question that was not asked.
            return None
        scale = report / integrated
    cost = sum(wh * scale / 1000.0 * price for price, wh in segments)
    # Finite inputs can still leave the finite range: a price near the float
    # ceiling against a multi-kWh trace overflows to inf, and a subnormal
    # `report_wh` (5e-324 passes every check above) makes `scale` underflow, so
    # the charged energy rounds to exactly 0.0 and the division raises. Both end
    # in a non-finite or undefined cost, which is what the caller's fallback is
    # for, so hand the decision back rather than publish one.
    charged_kwh = integrated * scale / 1000.0
    if not np.isfinite(cost) or charged_kwh <= 0.0:
        return None
    effective_price = cost / charged_kwh
    if not np.isfinite(effective_price):
        return None
    return cost, effective_price


def resample_uniform(
    timestamps: np.ndarray, power: np.ndarray, dt_s: float = 5.0, gap_s: float = 60.0
) -> List[Segment]:
    """Resample irregularly sampled data onto a uniform grid, respecting gaps.

    Returns a LIST of Segments. Does NOT interpolate across gaps > gap_s.

    Args:
        timestamps: Raw timestamps (seconds).
        power: Raw power values.
        dt_s: Target uniform step size (seconds).
        gap_s: Max gap to interpolate across (seconds).

    Returns:
        List of Segment objects.
    """
    if len(timestamps) < 2:
        return []

    segments: List[Segment] = []

    # Find indices where dt > gap_s
    diffs = np.diff(timestamps)
    break_indices = np.where(diffs > gap_s)[0] + 1

    # Add start and end indices
    start_indices = np.concatenate(([0], break_indices))
    end_indices = np.concatenate((break_indices, [len(timestamps)]))

    for start_idx, end_idx in zip(start_indices, end_indices):
        chunk_ts = timestamps[start_idx:end_idx]
        chunk_p = power[start_idx:end_idx]

        if len(chunk_ts) < 2:
            continue

        # Define uniform grid for this chunk
        # Define uniform grid for this chunk (start at first timestamp)
        # Simple approach: start at t[0], go to t[-1] stepping by dt_s

        grid_start = chunk_ts[0]
        grid_end = chunk_ts[-1]

        # Ensure at least two points
        if grid_end - grid_start < dt_s:
            continue

        # arange(start, end + epsilon, dt)
        target_ts = np.arange(grid_start, grid_end + 0.001, dt_s)

        # Use numpy interp (linear interpolation)
        # It's safe here because we know max gap < gap_s within this chunk
        interpolated_p = np.interp(target_ts, chunk_ts, chunk_p)

        segments.append(
            Segment(
                timestamps=target_ts,
                power=interpolated_p,
                mask=np.ones_like(target_ts, dtype=bool),
            )
        )

    return segments


def resample_to_n(power: list[float], n: int) -> list[float]:
    """Resample a power trace to exactly *n* evenly-spaced points via linear interpolation.

    Works on raw power-value lists (no timestamp required — assumes uniform
    original spacing).  Returns a plain Python list so callers can convert to
    NumPy as needed.

    Args:
        power: Input power values. 2+ points are interpolated; fewer are handled
            explicitly (see Returns).
        n: Desired number of output points.

    Returns:
        List of *n* float values, except:
        - returns the input unchanged when it already has exactly *n* points;
        - returns ``[]`` for non-positive *n* or an empty input (no data to
          resample — a "missing" marker, not fabricated zeros);
        - returns *n* copies of the sole value for a single-sample input.
    """
    if len(power) == n:
        return list(power)
    if n < 1:
        return []
    src = np.asarray(power, dtype=float)
    # An empty trace has no data to resample: return empty (a "missing" marker)
    # rather than fabricating n zeros that read as real zero-power samples.
    # Callers already guard empty/short input before calling.
    if src.size == 0:
        return []
    # A single sample can only be replicated: return n copies of that value.
    if src.size == 1:
        return [float(src[0])] * n
    src_x = np.linspace(0.0, 1.0, src.size)
    dst_x = np.linspace(0.0, 1.0, n)
    # Return native Python floats (not np.float64) so callers/JSON get plain floats.
    return [float(v) for v in np.interp(dst_x, src_x, src)]


def resample_adaptive(
    timestamps: np.ndarray,
    power: np.ndarray,
    min_dt: float = 5.0,
    gap_s: float = 300.0,
) -> Tuple[List[Segment], float]:
    """Resample data using an adaptive time step based on input cadence.

    Target dt is based on observed cadence with a lower bound:
    ``target_dt = max(min_dt, median_interval)``.
    - If data is dense (for example 1s), it is downsampled to ``min_dt``.
    - If data is sparse (for example 30s), cadence is preserved.

    Args:
        timestamps: Raw timestamps (seconds).
        power: Raw power values.
        min_dt: Minimum allowed dt (seconds).
        gap_s: Max gap to interpolate across.

    Returns:
        Tuple of ``(segments, used_dt_s)`` where ``segments`` are gap-aware,
        uniformly sampled chunks and ``used_dt_s`` is the chosen target step.
    """
    if len(timestamps) < 2:
        return [], min_dt

    # Determine cadence
    diffs = np.diff(timestamps)
    # Filter strictly zero diffs (duplicates)
    valid_diffs = diffs[diffs > 0.001]

    if len(valid_diffs) == 0:
        median_dt = min_dt
    else:
        median_dt = float(np.median(valid_diffs))

    # Logic: Never resample finer than sensor (median_dt).
    # Also enforce min_dt (don't go finer than 5s).
    # We ignore max_dt for clamping down, to respect "never finer" rule.
    min_dt = max(min_dt, 1e-3)  # Guard against non-positive step
    target_dt = max(min_dt, median_dt)
    gap_s = max(gap_s, target_dt * 1.5, 1e-3)  # Guard against non-positive gap

    # Delegate to uniform resampler with chosen dt
    segments = resample_uniform(timestamps, power, dt_s=target_dt, gap_s=gap_s)

    return segments, target_dt


def quiet_run_before(
    points: list[tuple[float, float]], last_active: float, stop_threshold_w: float
) -> float:
    """Length of the sub-threshold run immediately preceding ``last_active``.

    Recognises a terminal pump-out from the trace alone: if the final
    above-threshold sample is preceded by a long quiet stretch, that sample is
    the event the drying led up to, not the last moment of washing. Returns 0.0
    when the sample before it is still active.

    Shared on purpose. The banked-tail repair and ``CycleDetector._keep_tail_cap``
    have to answer this question the same way, or a cycle gets one allowance live
    and a different one when the repair re-judges it (register item 347).
    """
    # The terminal event is a RUN of above-threshold samples, not one sample, so
    # walk back to where that run starts before measuring the quiet in front of
    # it. Measuring from `last_active` itself finds only the run's own width.
    idx = [i for i, (o, _p) in enumerate(points) if o <= last_active]
    if not idx:
        return 0.0
    i = idx[-1]
    while i > 0 and points[i - 1][1] > stop_threshold_w:
        i -= 1
    run_start = points[i][0]
    # Now the last above-threshold sample before that run, if any.
    prev_active: float | None = None
    for offset, power in points:
        if offset >= run_start:
            break
        if power > stop_threshold_w:
            prev_active = offset
    if prev_active is None:
        return 0.0
    return max(0.0, run_start - prev_active)


#: How much of a profile's measured terminal quiet a run must have been through to
#: count as having had it (:func:`terminal_quiet_seen`, the #518 standby finalise).
TERMINAL_QUIET_SEEN_FRAC = 0.5


def terminal_quiet_seen(
    points: list[tuple[float, float]],
    last_active: float,
    stop_threshold_w: float,
    quiet_s: float,
    peak_frac: float,
) -> bool:
    """Has this trace ALREADY been through the quiet phase its profile ends with?

    ``quiet_s`` is ``compute_profile_terminal_signature``'s ``quiet_before_s``: the
    quiet measured before the LAST run above ``peak * peak_frac`` of each cycle.
    A kept tail may add up to that much past the last activity, on the reasoning
    that a run which has not yet dried is still drying - so the allowance must be
    withheld when this run already did.

    Asked two ways, and either one answers yes (shorten-only):

    * at ``stop_threshold_w``, from ``last_active`` - the original test (register
      item 347);
    * at the SIGNATURE'S OWN threshold, from the last sample above it (#424). The
      statistic and the test of whether it has happened must use the same level.
      On #424's Beko the quiet is measured at 7.9 W (0.4% of a 1.97 kW peak) while
      its stop threshold is 0.96 W; its run ends 15-20 W drain -> 1.3 W -> 0.3 W,
      so at the stop threshold the last activity is the 1.3 W wind-down sample,
      preceded by the drain, and the test found no quiet at all. Every cycle then
      banked the full 611 s allowance as cycle time. At 7.9 W the same traces show
      605-630 s of quiet, i.e. the phase had happened.

    Shared by ``CycleDetector._keep_tail_cap`` and the banked-tail repair so a
    cycle is judged the same way live and in history. Pure; never raises.
    """
    try:
        if quiet_s <= 0 or not points:
            return False
        need = TERMINAL_QUIET_SEEN_FRAC * float(quiet_s)
        if quiet_run_before(points, last_active, stop_threshold_w) >= need:
            return True
        peak = max(p for _o, p in points)
        if peak <= 0:
            return False
        thr = peak * peak_frac
        last_event: float | None = None
        for offset, power in reversed(points):
            if power > thr:
                last_event = offset
                break
        if last_event is None:
            return False
        return quiet_run_before(points, last_event, thr) >= need
    except Exception:  # noqa: BLE001 - a statistic must never break a finish
        return False


def terminal_event_end(
    points: Sequence[tuple[float, float]], last_active: float, peak_frac: float
) -> float:
    """Where a run that has been through its terminal quiet actually ends.

    ``last_active`` (the last sample above the stop threshold), or the last sample
    above ``peak * peak_frac`` when that is later: a stop threshold above the
    signature's level leaves a quiet pump-out BELOW it, and when only
    :func:`terminal_quiet_seen`'s peak-fraction test fires, ending at
    ``last_active`` cut that pump-out off (register item 384). Shared by the live
    cap and the banked-tail repair, like ``terminal_quiet_seen``. Never raises.
    """
    try:
        peak = max((p for _o, p in points), default=0.0)
        if peak <= 0:
            return last_active
        thr = peak * peak_frac
        for offset, power in reversed(points):
            if power > thr:
                return max(float(last_active), float(offset))
        return last_active
    except Exception:  # noqa: BLE001
        return last_active


def terminal_event_measure(
    points: Sequence[tuple[float, float]],
    peak_frac: float,
    quiet_min_s: float,
    max_peak_frac: float,
) -> tuple[float, ...] | None:
    """The trace's terminal event: the last run above ``peak * peak_frac`` and the
    quiet before it.

    None: not measurable (too few points, all-zero, zero span). ``()``: measured,
    no run above the threshold. ``(tail,)``: the last run is main activity (it
    peaks above ``max_peak_frac`` of the peak, or follows the previous activity
    within ``quiet_min_s``, or nothing precedes it), with the quiet tail after it
    (item 469). Otherwise ``(gap, seconds, event_peak, event_peak_frac, position)``.

    One walk for the profile's terminal signature
    (``profile_store._terminal_event_measure``) and the live dishwasher
    standby-band finalise (#518), so "this run has had its terminal event" means
    what the profile's statistic means. Pure.
    """
    if len(points) < 5:
        return None
    peak = max(p for _t, p in points)
    if peak <= 0:
        return None
    threshold = peak * peak_frac
    span = points[-1][0] - points[0][0]
    if span <= 0:
        return None
    # Walk back to the last run above the threshold, then to the start of that
    # run, then to the end of the quiet stretch before it.
    end_i = None
    for i in range(len(points) - 1, -1, -1):
        if points[i][1] > threshold:
            end_i = i
            break
    if end_i is None:
        return ()
    start_i = end_i
    while start_i > 0 and points[start_i - 1][1] > threshold:
        start_i -= 1
    # The quiet PHASE, not the sample interval: walk back to the previous activity.
    # Measuring the gap to the preceding sample would just report the plug's
    # reporting rate, since a plug that keeps sampling through the drying phase has
    # no large interval.
    prev_i = None
    for i in range(start_i - 1, -1, -1):
        if points[i][1] > threshold:
            prev_i = i
            break
    event_peak = max(p for _t, p in points[start_i : end_i + 1])
    if (
        prev_i is None  # the run reaches the start, or nothing precedes it
        or points[start_i][0] - points[prev_i][0] < quiet_min_s
        or event_peak > peak * max_peak_frac
    ):
        # The last run is the main activity (item 469): no event seen, only how
        # long the trace stayed quiet after it.
        return (points[-1][0] - points[end_i][0],)
    gap = points[start_i][0] - points[prev_i][0]
    return (
        gap,
        points[end_i][0] - points[start_i][0],
        event_peak,
        event_peak / peak,
        (points[start_i][0] - points[0][0]) / span,
    )


def has_resumed_pause(
    points: Sequence[tuple[float, float]], threshold_w: float, min_pause_s: float
) -> bool:
    """Does this trace hold a pause below ``threshold_w`` of ``min_pause_s`` or more
    that power later came back from? (#424)

    Timed on the wall clock from the first below-threshold sample to the next one at
    or above it, so a change-only plug that reports one 0 W row and then nothing
    still counts its silence. A run still open at the end of the trace never
    resumed: that is the cycle's own end, not a pause. A run that starts on the
    first sample is the standby before the cycle (a curve pre-roll), not a pause
    either. Pure; never raises.
    """
    return longest_resumed_pause_s(points, threshold_w, skip_leading=True) >= min_pause_s


def longest_resumed_pause_s(
    points: Sequence[tuple[float, float]], threshold_w: float, *, skip_leading: bool = True
) -> float:
    """Longest pause below ``threshold_w`` that power later came back from (#458).

    Timed like :func:`has_resumed_pause`. With ``skip_leading`` a run that starts on
    the trace's first sample is ignored: that is standby before the cycle began (a
    curve pre-roll), which the end gates never see. A run still open at the end of
    the trace is the cycle's own end and is ignored too. Pure; never raises.
    """
    return max(
        (d for _f, d in resumed_pauses(points, threshold_w, skip_leading=skip_leading)),
        default=0.0,
    )


def resumed_pauses(
    points: Sequence[tuple[float, float]], threshold_w: float, *, skip_leading: bool = True
) -> list[tuple[float, float]]:
    """``(start_fraction, seconds)`` of every pause below ``threshold_w`` that power
    later came back from, timed like :func:`has_resumed_pause`.

    ``start_fraction`` is where the pause began as a share of the trace's span: the
    hazard end gate's per-profile pause catalogue (audit DETECT-16). Pure; never
    raises.
    """
    try:
        out: list[tuple[float, float]] = []
        if not points:
            return out
        t0 = float(points[0][0])
        span = float(points[-1][0]) - t0
        first_below: float | None = None
        leading = True
        for offset, power in points:
            if power < threshold_w:
                if first_below is None:
                    first_below = offset
            else:
                if first_below is not None and not (skip_leading and leading):
                    out.append((
                        (first_below - t0) / span if span > 0 else 0.0,
                        offset - first_below,
                    ))
                first_below = None
                leading = False
        return out
    except Exception:  # noqa: BLE001
        return []


def percentile_linear(values: Sequence[float], q: float) -> float:
    """``np.percentile(values, q)`` (linear method) without NumPy, bit for bit.

    For the detector's 20-interval cadence window, where NumPy's per-call
    overhead (40-185 us) dwarfed the arithmetic (audit PERF-07). Same virtual
    index ``(n - 1) * q`` and the same two-sided lerp NumPy uses. ``values``
    must be non-empty.
    """
    a = sorted(float(v) for v in values)
    n = len(a)
    virtual = (n - 1) * (q / 100.0)
    lo = math.floor(virtual)
    hi = min(lo + 1, n - 1)
    lo = min(max(lo, 0), n - 1)
    t = virtual - lo
    x, y = a[lo], a[hi]
    diff = y - x
    return y - diff * (1.0 - t) if t >= 0.5 else x + diff * t


def median_fast(values: Sequence[float]) -> float:
    """``np.median(values)`` without NumPy, bit for bit; ``values`` non-empty."""
    a = sorted(float(v) for v in values)
    n = len(a)
    mid = n // 2
    if n % 2:
        return a[mid]
    return (a[mid - 1] + a[mid]) / 2.0

