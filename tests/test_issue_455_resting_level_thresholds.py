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
"""Register item 455: the resting-level statistic (``resting_level_w``).

Where an appliance rests while the Stop Threshold reads it as quiet: a dishwasher's
0.8 W passive drying, a washer's 3.3 W between tumbles. The batch threshold pass
that first read it was retired in register item 720; the detector still uses it.
"""
from __future__ import annotations

import pytest


def _level(cycles: list[list[tuple[float, float]]], stop: float) -> float | None:
    from custom_components.ha_washdata.suggestion_engine import resting_level_w  # noqa: PLC0415

    return resting_level_w(cycles, stop)


def test_resting_level_is_time_weighted() -> None:
    """One long drying plateau outweighs many brief 0 W readings."""
    pts = [(float(t), 0.0) for t in range(0, 200, 10)]  # 20 readings, 200 s at 0 W
    pts += [(200.0 + 60 * i, 0.8) for i in range(50)]   # 50 readings held 60 s each
    pts += [(3200.0, 900.0)]
    assert _level([pts] * 5, 1.5) == pytest.approx(0.8)


def test_resting_level_ignores_an_outage_and_working_power() -> None:
    work = [(float(t), 900.0) for t in range(0, 600, 30)]
    rest = [(600.0 + 30 * i, 0.0) for i in range(10)]
    # A 0.8 W reading followed by a 3 h silence is a dropout, not a level.
    outage = [(900.0, 0.8), (900.0 + 3 * 3600, 900.0)]
    assert _level([work + rest + outage] * 5, 1.5) == pytest.approx(0.0)


def test_resting_level_needs_five_cycles_and_never_raises() -> None:
    pts = [(float(t), 0.8) for t in range(0, 600, 30)] + [(600.0, 900.0)]
    assert _level([pts] * 4, 1.5) is None
    assert _level([pts] * 5, 1.5) == pytest.approx(0.8)
    assert _level([[("x", "y"), (1, 2)]] * 5, 1.5) is None  # type: ignore[list-item]
