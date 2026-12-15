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
"""Issue #566: the unload reminder's cap is a setting.

The cap was a fixed 48 reminders, and it also ends the wait for an unload at
delay x (cap + 1) after the end, so a load left in for two days (one at a 30 min
delay) stopped being reminded and the Clean state reset. Maximum Reminders
(default 48) sets it per device; 0 removes the limit.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from custom_components.ha_washdata.const import (
    CONF_NOTIFY_UNLOAD_MAX_REMINDERS,
    DEFAULT_NOTIFY_UNLOAD_MAX_REMINDERS,
    DOMAIN,
    STATE_FINISHED,
)
from custom_components.ha_washdata.manager import WashDataManager

DELAY_MIN = 5
DELAY_S = DELAY_MIN * 60


@pytest.fixture
def manager(hass: HomeAssistant) -> WashDataManager:
    entry = MagicMock()
    entry.entry_id = "test_566_entry"
    entry.title = "Test Washer"
    entry.options = {"power_sensor": "sensor.test_power"}
    entry.data = {}
    hass.config_entries.async_get_entry = MagicMock(return_value=entry)
    with (
        patch("custom_components.ha_washdata.manager.ProfileStore"),
        patch("custom_components.ha_washdata.manager.CycleDetector"),
    ):
        mgr = WashDataManager(hass, entry)
    mgr.detector.state = STATE_FINISHED
    mgr.detector.config.power_off_threshold_w = 0.0
    mgr.detector.config.stop_threshold_w = 5.0
    mgr.detector.config.power_off_delay = 30
    mgr._current_power = 0.0
    mgr._notify_unload_delay_minutes = DELAY_MIN
    mgr._notify_unload_enabled = True
    mgr._notify_finish_services = ["notify.mobile_app_test"]
    mgr._notify_actions = []
    mgr._progress_reset_delay = 10_000_000
    start = dt_util.now() - timedelta(seconds=1)
    mgr._cycle_completed_time = start
    mgr._clean_state_start = start
    mgr._is_clean_state = True
    mgr._notified_clean_laundry = False
    mgr._dispatch_notification = MagicMock(return_value=True)
    mgr._notify_update = MagicMock()
    return mgr


async def _run(mgr: WashDataManager, intervals: int) -> None:
    base = mgr._clean_state_start
    for i in range(1, intervals + 1):
        await mgr._handle_state_expiry(base + timedelta(seconds=DELAY_S * i + 1))


def test_the_default_keeps_48() -> None:
    assert DEFAULT_NOTIFY_UNLOAD_MAX_REMINDERS == 48


async def test_a_set_cap_bounds_the_repeats_and_the_wait(manager: WashDataManager) -> None:
    manager._notify_unload_repeat = True
    manager._notify_unload_max_reminders = 3
    await _run(manager, 10)
    assert manager._dispatch_notification.call_count == 3
    end = manager._clean_state_start + timedelta(seconds=DELAY_S * 4 + 2)
    assert manager._unload_nag_active(end) is False


async def test_zero_reminds_until_the_load_is_unloaded(manager: WashDataManager) -> None:
    manager._notify_unload_repeat = True
    manager._notify_unload_max_reminders = 0
    await _run(manager, 60)
    assert manager._dispatch_notification.call_count == 60
    later = manager._clean_state_start + timedelta(seconds=DELAY_S * 500)
    assert manager._unload_nag_active(later) is True


async def test_zero_keeps_a_one_shot_load_waiting(manager: WashDataManager) -> None:
    """Without repeats the one reminder went out; the load still waits past 48 delays."""
    manager._notify_unload_repeat = False
    manager._notify_unload_max_reminders = 0
    await _run(manager, 2)
    assert manager._dispatch_notification.call_count == 1
    later = manager._clean_state_start + timedelta(seconds=DELAY_S * 500)
    assert manager._unload_nag_active(later) is True


@pytest.mark.parametrize(
    "raw,expected",
    [(None, 48), (10, 10), (0, 0), ("12", 12), (-3, 48), (True, 48), ("x", 48), (2.5, 48)],
)
async def test_the_setting_is_read_at_setup_and_on_save(
    hass: HomeAssistant, setup_washdata_entry: Any, raw: Any, expected: int
) -> None:
    entry = await setup_washdata_entry(options={})
    mgr = hass.data[DOMAIN][entry.entry_id]
    assert mgr._notify_unload_max_reminders == 48
    options = {**entry.options}
    if raw is not None:
        options[CONF_NOTIFY_UNLOAD_MAX_REMINDERS] = raw
    else:
        options[CONF_NOTIFY_UNLOAD_MAX_REMINDERS] = 7
    hass.config_entries.async_update_entry(entry, options=options)
    await hass.async_block_till_done()
    if raw is None:
        assert mgr._notify_unload_max_reminders == 7
        return
    assert mgr._notify_unload_max_reminders == expected
