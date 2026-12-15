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
"""#551: the dryer's remaining time collapsed in every heater pause.

A dryer whose thermostat cycles the heater (~2.2 kW blocks, ~200 W drum-only
pauses) and ends in a long ~200 W cool-down. The envelope grid is 30.9 s (built
from a mostly 30 s history); the plug now reports every 5 s. The phase scan's
60 s live window then holds 12 readings, and the shipped scan compared them with
the next 12 GRID points, i.e. ~6 min of envelope: at the true position that
slice contains the next heater block, so the long flat cool-down won and the
remaining time collapsed to a few minutes in every pause.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np

from custom_components.ha_washdata import progress

PROFILE = "1 heure"
TARGET_S = 3614.0
GRID_N = 118                     # 30.9 s grid step
SAMPLE_S = 5.0                   # the plug's cadence
T0 = datetime(2026, 11, 29, 13, 30, tzinfo=timezone.utc)
COOL_START_S = 48.5 * 60
# Heater on-blocks (start, end) in seconds; drum-only pauses between them.
HEAT = [(0, 250), (430, 560), (740, 870), (1050, 1180), (1360, 1490),
        (1680, 1830), (2040, 2180), (2380, 2530), (2740, 2880)]


def _level(t: float) -> float:
    if t >= COOL_START_S:
        return 200.0
    return 2180.0 if any(a <= t < b for a, b in HEAT) else 200.0


class _Store:
    def __init__(self) -> None:
        grid = np.linspace(0.0, TARGET_S, GRID_N)
        # A real envelope's avg wiggles a few watts on a plateau (DTW-aligned
        # members), which is what lets a flat live window correlate with it.
        avg = [_level(t) + 4.0 * math.sin(i * 1.3) for i, t in enumerate(grid)]
        lo = [0.92 * v if v > 1000 else 180.0 for v in avg]
        hi = [1.07 * v if v > 1000 else 222.0 for v in avg]
        self.env = {
            "time_grid": grid.tolist(), "avg": avg, "min": lo, "max": hi,
            "std": [60.0 if v > 1000 else 8.0 for v in avg],
            "target_duration": TARGET_S, "updated": "issue-551",
        }

    def get_envelope(self, name: str):
        return self.env if name == PROFILE else None


def _trace(until_s: float) -> list[tuple[datetime, float]]:
    out = []
    t = 0.0
    while t <= until_s:
        noise = 3.0 * math.sin(t * 0.37) + 2.0 * math.cos(t * 1.3)
        out.append((T0 + timedelta(seconds=t), _level(t) + noise))
        t += SAMPLE_S
    return out


def test_heater_pause_is_located_in_its_own_pause_not_the_cool_down() -> None:
    store = _Store()
    for t in (330.0, 640.0, 960.0, 1600.0, 2300.0):   # inside heater pauses
        res = progress.estimate_phase_progress(store, _trace(t), t, PROFILE, quiet_threshold_w=104.8)
        assert res is not None
        pos_s = res[0] / 100.0 * TARGET_S
        assert abs(pos_s - t) < 300.0, (t, pos_s)       # shipped: ~50-57 min (cool-down)


def test_remaining_time_does_not_collapse_through_a_cycle() -> None:
    store = _Store()
    smoothed, prev_t = 0.0, None
    worst = 0.0
    for t in np.arange(60.0, 3600.0, 30.0):
        trace = _trace(float(t))
        phase = progress.estimate_phase_progress(store, trace, float(t), PROFILE, quiet_threshold_w=104.8)
        res = progress.compute_progress("dryer", TARGET_S, float(t), smoothed, phase,
                                        dt_seconds=None if prev_t is None else float(t) - prev_t)
        smoothed, prev_t = res.smoothed, float(t)
        true_rem = TARGET_S - float(t)
        if true_rem > 600.0:
            worst = max(worst, (true_rem - res.remaining) / true_rem)
    # shipped: the countdown fell to well under half the true remaining in pauses
    assert worst < 0.25, worst


def test_an_incomplete_std_band_still_locates_the_phase() -> None:
    """PR #558 review: the scan read ``std`` at every candidate start, so an
    imported envelope with a short or missing band raised and the progress and
    remaining-time update was skipped."""
    import pytest

    full = progress.estimate_phase_progress(_Store(), _trace(640.0), 640.0, PROFILE, quiet_threshold_w=104.8)
    assert full is not None
    for std in ([], [8.0] * 10, None):
        store = _Store()
        if std is None:
            del store.env["std"]
        else:
            store.env["std"] = std
        res = progress.estimate_phase_progress(store, _trace(640.0), 640.0, PROFILE, quiet_threshold_w=104.8)
        assert res is not None
        assert res[0] == pytest.approx(full[0])
