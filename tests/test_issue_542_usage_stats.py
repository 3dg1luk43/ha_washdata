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
"""#542: how often an appliance runs, on the Maintenance tab and as sensor attributes."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from custom_components.ha_washdata.usage_stats import usage_attributes, usage_stats, usage_summary

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)


def _cycles(days_ago: list[float], status: str = "completed") -> list[dict[str, Any]]:
    return [
        {"id": f"c{i}", "status": status, "start_time": (NOW - timedelta(days=d)).isoformat()}
        for i, d in enumerate(sorted(days_ago, reverse=True))
    ]


def test_a_steady_history() -> None:
    """Every second day for 100 days: 46 runs in the last 90 days (both ends in), every 2 days."""
    cycles = _cycles([2.0 * k for k in range(50)])
    d90 = usage_stats(cycles, NOW, 90)
    assert d90["count"] == 46  # starts at 0, 2, ... 90 days ago
    assert d90["per_week"] == pytest.approx(3.6, abs=0.05)
    assert d90["median_gap_days"] == 2.0


def test_only_cycles_that_ran_count() -> None:
    cycles = _cycles([1, 3, 5]) + _cycles([2, 4], status="interrupted") + _cycles([6], status="force_stopped")
    assert usage_stats(cycles, NOW, 30)["count"] == 4


def test_a_short_history_is_not_a_quiet_window() -> None:
    """20 days of history in a 90-day window: the rate is over the 20 days, and the
    first cycle opens that span rather than counting in it."""
    cycles = _cycles([0.5 + 2 * k for k in range(10)])
    d90 = usage_stats(cycles, NOW, 90)
    assert d90["span_days"] == pytest.approx(18.5, abs=0.1)
    assert d90["per_week"] == pytest.approx(9 / 18.5 * 7, abs=0.05)


def test_a_weekly_user_with_one_week_of_history() -> None:
    """The reviewed case: two runs 7 days apart read as 2 a week before."""
    d = usage_stats(_cycles([7.0, 0.0]), NOW, 30)
    assert d["per_week"] == 1.0
    assert d["median_gap_days"] == 7.0


def test_too_little_history_gives_no_rate() -> None:
    d = usage_stats(_cycles([1, 2, 3]), NOW, 30)
    assert d["per_week"] is None and d["per_month"] is None
    assert d["median_gap_days"] == 1.0


def test_empty_and_broken_input() -> None:
    assert usage_stats([], NOW, 30)["count"] == 0
    assert usage_stats([{"start_time": "garbage"}, None, 7], NOW, None)["count"] == 0
    assert set(usage_summary([], NOW)) == {"30", "90", "365", "all"}


def test_the_sensor_attributes_have_fixed_names() -> None:
    attrs = usage_attributes(_cycles([2.0 * k for k in range(50)]), NOW)
    assert set(attrs) == {
        "cycles_last_30_days", "cycles_last_365_days",
        "cycles_per_week_90d", "median_days_between_cycles_90d",
    }
    assert attrs["cycles_last_30_days"] == 16


async def test_the_cycle_count_sensor_carries_them(hass: Any, setup_washdata_entry: Any) -> None:
    """Through a real entry: the state is untouched, the attributes are added."""
    from homeassistant.util import dt as dt_util

    from custom_components.ha_washdata.const import DOMAIN

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    now = dt_util.now()
    manager.profile_store._data["past_cycles"] = [  # noqa: SLF001
        {"id": f"c{k}", "status": "completed", "duration": 3600.0,
         "start_time": (now - timedelta(days=3 * k + 0.1)).isoformat()}
        for k in range(12, -1, -1)
    ]
    state_entity = next(
        e for e in hass.states.async_all("sensor") if e.entity_id.endswith("_cycle_count")
    )
    from homeassistant.helpers.entity_component import async_update_entity

    await async_update_entity(hass, state_entity.entity_id)
    await hass.async_block_till_done()
    attrs = hass.states.get(state_entity.entity_id).attributes
    assert attrs["stored_cycles"] == 13
    assert attrs["cycles_last_30_days"] == 10  # 0.1, 3.1, ... 27.1 days ago
    assert attrs["median_days_between_cycles_90d"] == 3.0


@pytest.mark.parametrize("start", [1764604800, "1764604800", "1764604800.0"])
def test_an_epoch_start_counts_as_text_too(start: Any) -> None:
    """The store reads an epoch string as a start (``_parse_start_dt``); here it was
    dropped, so an imported run kept with such a start was missing from the counts
    (PR #558 review)."""
    now = datetime(2025, 12, 20, tzinfo=timezone.utc)
    assert usage_stats([{"start_time": start, "status": "completed"}], now, None)["count"] == 1
