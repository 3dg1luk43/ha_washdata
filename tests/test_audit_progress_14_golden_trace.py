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
"""Audit PROGRESS-14: a multi-step golden trace of the progress estimator.

The single-call tests in test_progress_module.py lock one blend or one EMA step
each; nothing locked what the estimator does over a whole cycle, where the EMA
state, the phase scan, the backward-step damping, the 99% cap and the overrun
rule interact. This steps a short synthetic cycle (a 60 min profile that runs
10% long) through ``estimate_phase_progress`` + ``compute_progress`` the way
``manager._update_remaining_only`` does - phase only once the trace has 10
rows, the EMA carried between estimates, the real gap as ``dt_seconds`` - and
compares every estimate to a sequence generated once and committed below.

A deliberate change to the progress maths changes this sequence: regenerate it
with ``python tests/test_audit_progress_14_golden_trace.py`` and say in the
commit why the new numbers are right.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from custom_components.ha_washdata import progress

PROFILE = "Cotton 60"
PROFILE_S = 3600.0          # the profile's expected duration
STRETCH = 1.1               # the replayed cycle runs 10% long (3960 s)
SAMPLE_S = 10               # the plug reports every 10 s
ESTIMATE_S = 60             # one estimate per minute
QUIET_W = 2.0               # the detector's off floor
T0 = datetime(2026, 3, 1, 9, 0, tzinfo=timezone.utc)


def _shape(t: float) -> float:
    """Profile power at ``t`` seconds into the 60 min profile."""
    if t < 300:
        return 12.0 + 3.0 * math.sin(t / 20.0)                   # fill
    if t < 1200:
        return 2000.0 + 40.0 * math.sin(t / 45.0)                # heat
    if t < 2400:
        return 200.0 + 60.0 * math.sin(2 * math.pi * t / 120.0)  # wash, drum reversing
    if t < 2700:
        return 60.0 + 5.0 * math.sin(t / 15.0)                   # drain
    if t < 3000:
        return 900.0 + 100.0 * math.sin(t / 30.0)                # rinse heat
    if t < 3300:
        return 400.0 + 200.0 * ((t - 3000.0) / 300.0)            # spin ramp
    return 4.0 + 1.0 * math.sin(t / 10.0)                        # tail


class _Store:
    """The one ``ProfileStore`` method ``estimate_phase_progress`` reads."""

    def __init__(self) -> None:
        grid = [float(t) for t in range(0, int(PROFILE_S) + 1, 30)]
        avg = [_shape(t) for t in grid]
        self._envelope = {
            "time_grid": grid,
            "avg": avg,
            "min": [0.85 * v for v in avg],
            "max": [1.15 * v for v in avg],
            "std": [0.05 * v for v in avg],
            "target_duration": PROFILE_S,
            "updated": "golden",
        }

    def get_envelope(self, name: str):
        return self._envelope if name == PROFILE else None


def _replay() -> list[tuple[int, str, float, float]]:
    """``(elapsed_s, source, progress_pct, remaining_s)`` for every estimate."""
    store = _Store()
    real_s = int(PROFILE_S * STRETCH)
    trace: list[tuple[datetime, float]] = []
    smoothed = 0.0
    out: list[tuple[int, str, float, float]] = []
    prev_at: int | None = None
    for t in range(0, real_s + 1, SAMPLE_S):
        # The cycle runs the profile's shape slowed down, with a little plug jitter.
        trace.append((T0 + timedelta(seconds=t), _shape(t / STRETCH) + 1.5 * math.sin(t / 7.0)))
        if t == 0 or t % ESTIMATE_S:
            continue
        phase = None
        if len(trace) >= 10:
            phase = progress.estimate_phase_progress(
                store, trace, float(t), PROFILE, quiet_threshold_w=QUIET_W
            )
        res = progress.compute_progress(
            "washing_machine", PROFILE_S, float(t), smoothed, phase,
            dt_seconds=None if prev_at is None else float(t - prev_at),
        )
        assert res is not None
        smoothed = res.smoothed
        prev_at = t
        out.append((t, res.source, round(res.progress, 3), round(res.remaining, 1)))
    return out


# Generated once from _replay() on 2026-10-04 (HEAD 0.5.8). See the module docstring.
# Regenerated 2026-10-04 (wave 6): the overrun rows at 3840/3960 s hold 100% instead
# of falling back to 97.7/96.9% (progress.py, overrun hold).
GOLDEN: list[tuple[int, str, float, float]] = [
    (60, 'linear', 1.667, 3540.0),
    (120, 'phase', 4.771, 3428.2),
    (180, 'phase', 2.656, 3504.4),
    (240, 'phase', 4.063, 3453.7),
    (300, 'phase', 2.607, 3506.1),
    (360, 'phase', 6.118, 3379.7),
    (420, 'phase', 7.519, 3329.3),
    (480, 'phase', 9.043, 3274.5),
    (540, 'phase', 11.524, 3185.2),
    (600, 'phase', 13.42, 3116.9),
    (660, 'phase', 14.529, 3076.9),
    (720, 'phase', 18.959, 2917.5),
    (780, 'phase', 19.108, 2912.1),
    (840, 'phase', 19.748, 2889.1),
    (900, 'phase', 26.507, 2645.8),
    (960, 'phase', 25.048, 2698.3),
    (1020, 'phase', 27.707, 2602.5),
    (1080, 'phase', 26.961, 2629.4),
    (1140, 'phase', 27.348, 2615.5),
    (1200, 'phase', 28.653, 2568.5),
    (1260, 'phase', 29.655, 2532.4),
    (1320, 'phase', 31.099, 2480.5),
    (1380, 'phase', 39.388, 2182.0),
    (1440, 'phase', 41.51, 2105.6),
    (1500, 'phase', 42.432, 2072.4),
    (1560, 'phase', 44.047, 2014.3),
    (1620, 'phase', 45.711, 1954.4),
    (1680, 'phase', 47.377, 1894.4),
    (1740, 'phase', 49.044, 1834.4),
    (1800, 'phase', 50.71, 1774.4),
    (1860, 'phase', 52.377, 1714.4),
    (1920, 'phase', 53.268, 1682.4),
    (1980, 'phase', 54.881, 1624.3),
    (2040, 'phase', 56.544, 1564.4),
    (2100, 'phase', 58.21, 1504.4),
    (2160, 'phase', 59.101, 1472.4),
    (2220, 'phase', 60.714, 1414.3),
    (2280, 'phase', 62.377, 1354.4),
    (2340, 'phase', 64.044, 1294.4),
    (2400, 'phase', 62.606, 1346.2),
    (2460, 'phase', 64.059, 1293.9),
    (2520, 'phase', 62.607, 1346.1),
    (2580, 'phase', 63.283, 1321.8),
    (2640, 'phase', 64.882, 1264.2),
    (2700, 'phase', 68.872, 1120.6),
    (2760, 'phase', 70.699, 1054.9),
    (2820, 'phase', 72.376, 994.5),
    (2880, 'phase', 68.611, 1130.0),
    (2940, 'phase', 72.233, 999.6),
    (3000, 'phase', 74.034, 934.8),
    (3060, 'phase', 80.366, 706.8),
    (3120, 'phase', 77.697, 802.9),
    (3180, 'phase', 78.29, 781.6),
    (3240, 'phase', 79.882, 724.2),
    (3300, 'phase', 76.888, 832.0),
    (3360, 'phase', 82.114, 643.9),
    (3420, 'phase', 87.13, 463.3),
    (3480, 'phase', 89.027, 395.0),
    (3540, 'phase', 89.157, 390.3),
    (3600, 'phase', 89.166, 0.0),
    (3660, 'phase', 89.943, 0.0),
    (3720, 'phase', 92.324, 0.0),
    (3780, 'phase', 97.144, 0.0),
    (3840, 'phase', 98.872, 0.0),
    (3900, 'linear', 100.0, 0.0),
    (3960, 'phase', 100.0, 0.0),
]


def test_the_estimator_reproduces_the_committed_trace() -> None:
    got = _replay()
    assert [row[:2] for row in got] == [row[:2] for row in GOLDEN], (
        "a different estimate cadence or a different branch (phase/linear) was taken"
    )
    for (t, _src, pct, rem), (_, _, want_pct, want_rem) in zip(got, GOLDEN):
        assert pct == pytest.approx(want_pct, abs=0.01), f"progress at {t} s"
        assert rem == pytest.approx(want_rem, abs=1.0), f"remaining at {t} s"


def test_the_trace_exercises_what_it_claims_to() -> None:
    """The golden sequence is only worth locking if it covers the interesting rules."""
    sources = {src for _, src, _, _ in GOLDEN}
    assert sources == {"phase", "linear"}, "both branches must appear"
    overrun = [(t, rem) for t, _, _, rem in GOLDEN if t >= PROFILE_S]
    assert overrun and all(rem == 0.0 for _, rem in overrun), "the overrun rule"
    assert all(pct <= 99.0 for t, src, pct, _ in GOLDEN if src == "phase" and t < PROFILE_S), "the 99% cap"
    # Past the expected end the shown progress never falls back (PROGRESS-13
    # follow-up): the linear branch's 100% is held through the phase estimates.
    tail = [pct for t, _, pct, _ in GOLDEN if t >= PROFILE_S]
    assert all(b >= a for a, b in zip(tail, tail[1:])), "no fall-back in the overrun"
    steps = list(zip(GOLDEN, GOLDEN[1:]))
    assert any(b[2] < a[2] for a, b in steps if b[1] == "phase"), "a backward step"


if __name__ == "__main__":
    print("GOLDEN: list[tuple[int, str, float, float]] = [")
    for row in _replay():
        print(f"    {row!r},")
    print("]")
