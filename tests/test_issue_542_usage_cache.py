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
"""#542 (PR #558 review): the usage windows are elapsed time, and the cached
sensor attributes follow a run leaving a window and an in-place start edit."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from homeassistant.util import dt as dt_util

from custom_components.ha_washdata.const import DOMAIN
from custom_components.ha_washdata.usage_stats import usage_stats


def test_a_window_is_elapsed_time_across_a_dst_change() -> None:
    ny = ZoneInfo("America/New_York")
    now = datetime(2026, 11, 15, 12, 0, tzinfo=ny)  # EST; 30 days back is EDT
    old = datetime(2026, 10, 16, 12, 30, tzinfo=ny)  # 720.5 h before now
    cycles = [{"id": "a", "status": "completed", "start_time": old.isoformat()}]
    assert usage_stats(cycles, now, 30)["count"] == 0


async def _manager(hass: Any, setup_washdata_entry: Any, freezer: Any, days_ago: float):
    freezer.move_to("2026-12-02T12:00:00+00:00")
    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    start = dt_util.now() - timedelta(days=days_ago)
    manager.profile_store._data["past_cycles"] = [  # noqa: SLF001
        {"id": "c0", "status": "completed", "duration": 3600.0, "start_time": start.isoformat()}
    ]
    return manager


async def test_a_run_leaving_the_window_today_is_dropped(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    manager = await _manager(hass, setup_washdata_entry, freezer, 30 - 1 / 24)
    assert manager.usage_attributes()["cycles_last_30_days"] == 1
    freezer.tick(timedelta(hours=2))  # the same local date
    assert manager.usage_attributes()["cycles_last_30_days"] == 0


async def test_an_in_place_start_edit_is_seen(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    manager = await _manager(hass, setup_washdata_entry, freezer, 20)
    assert manager.usage_attributes()["cycles_last_30_days"] == 1
    store = manager.profile_store
    cycle = store._data["past_cycles"][0]  # noqa: SLF001
    cycle["start_time"] = (dt_util.now() - timedelta(days=40)).isoformat()
    store._start_edit_gen = getattr(store, "_start_edit_gen", 0) + 1  # as a trim does
    assert manager.usage_attributes()["cycles_last_30_days"] == 0


def test_an_expiry_at_now_still_bounds_the_cache() -> None:
    """PR #558 review: a run still counts at exactly its start plus 30 days, so
    that instant is when the cache must next change, not a later window."""
    from custom_components.ha_washdata.usage_stats import usage_next_change

    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    run = {"status": "completed", "start_time": (now - timedelta(days=30)).isoformat()}
    assert usage_stats([run], now, 30)["count"] == 1
    assert usage_next_change([run], now) == now
