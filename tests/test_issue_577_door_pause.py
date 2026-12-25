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
"""Issue #577: a door opened mid-cycle paused it for ever.

With a door sensor and "Opening the Door Ends the Cycle" off, opening the door in
an active cycle set the Pause button's sticky user pause. Closing the door did not
end it, every end gate and safety stop waits a user pause out, and a restart
restored it: two appliances stayed open for 36 and 39 days, recording 800k
readings, until the growing trace froze Home Assistant.

Now a door pause ends when the door reads closed (a close event, the sensor coming
back closed, a restart with the door closed) or when power comes back; a resume
restarts the quiet clock; a door opened in the end wait means the load is out (no
Clean state); and any user pause ends the cycle as interrupted after
``USER_PAUSE_MAX_S``.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from custom_components.ha_washdata.const import (
    DOMAIN,
    STATE_ENDING,
    STATE_PAUSED,
    STATE_RUNNING,
    STATE_USER_PAUSED,
    USER_PAUSE_MAX_S,
    EndGate,
)

pytestmark = pytest.mark.slow  # real-HA cycles, 5-10 s each

POWER = "sensor.washer_power"
DOOR = "binary_sensor.washer_door"
OPTS = {
    "min_power": 2.0,
    "stop_threshold_w": 4.0,
    "start_threshold_w": 5.0,
    "off_delay": 600,
    "min_off_gap": 600,
    "completion_min_seconds": 300,
    "watchdog_interval": 30,
    "door_sensor_entity": DOOR,
}

_ACTIVE = (STATE_RUNNING, STATE_PAUSED, STATE_ENDING)


async def _tick(hass: HomeAssistant, freezer: Any, seconds: int, watts: float | None) -> None:
    freezer.tick(timedelta(seconds=seconds))
    if watts is not None:
        hass.states.async_set(
            POWER, str(watts), {"unit_of_measurement": "W"}, force_update=True
        )
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()


async def _door(hass: HomeAssistant, state: str) -> None:
    hass.states.async_set(DOOR, state)
    await hass.async_block_till_done()


async def _running(
    hass: HomeAssistant, setup_washdata_entry, freezer, options: dict | None = None
) -> tuple[Any, Any, list[dict[str, Any]]]:
    hass.states.async_set(DOOR, "off")
    entry = await setup_washdata_entry(power_sensor=POWER, options=options or OPTS)
    manager = hass.data[DOMAIN][entry.entry_id]
    ends: list[dict[str, Any]] = []
    original = manager.detector._on_cycle_end

    def _spy(cycle_data: dict[str, Any]) -> None:
        ends.append(dict(cycle_data))
        original(cycle_data)

    manager.detector._on_cycle_end = _spy
    for i in range(40):  # 20 min of washing
        await _tick(hass, freezer, 30, 300.0 + i % 2)
    assert manager.detector.state == STATE_RUNNING
    return entry, manager, ends


async def test_door_close_ends_the_door_pause(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, ends = await _running(hass, setup_washdata_entry, freezer)
    await _door(hass, "on")
    assert manager._is_user_paused is True
    assert manager.check_state() == STATE_USER_PAUSED
    await _tick(hass, freezer, 120, 0.0)
    await _door(hass, "off")
    assert manager._is_user_paused is False
    assert manager.check_state() != STATE_USER_PAUSED
    assert manager._total_user_paused_seconds >= 120
    assert manager.detector._user_pause_spans  # banked, left out of programme time
    assert not ends


async def test_a_pause_longer_than_the_end_wait_does_not_end_the_cycle_on_close(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """The quiet clock restarts at the close: before, the quiet accrued through the
    pause ended the cycle on the first reading after it."""
    _, manager, ends = await _running(hass, setup_washdata_entry, freezer)
    await _door(hass, "on")
    for _ in range(40):  # 20 min open, twice the end wait
        await _tick(hass, freezer, 30, 0.0)
    assert manager.detector.state in _ACTIVE and not ends
    await _door(hass, "off")
    await _tick(hass, freezer, 30, 0.0)
    assert not ends, "ended on the first quiet reading after the door closed"
    for i in range(8):  # the dryer is restarted
        await _tick(hass, freezer, 30, 300.0 + i % 2)
    assert not ends
    for _ in range(60):  # left alone: ends after the normal wait
        await _tick(hass, freezer, 30, 0.0)
        if ends:
            break
    assert len(ends) == 1


async def test_the_pause_button_is_not_ended_by_the_door(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, _ = await _running(hass, setup_washdata_entry, freezer)
    assert await manager.async_pause_cycle() is True
    await _door(hass, "on")
    await _tick(hass, freezer, 60, 0.0)
    await _door(hass, "off")
    assert manager._is_user_paused is True
    assert manager._pause_source == "user"
    for i in range(4):  # power back does not end it either
        await _tick(hass, freezer, 30, 300.0 + i % 2)
    assert manager._is_user_paused is True


async def test_a_close_while_the_sensor_was_away_ends_the_door_pause(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, _ = await _running(hass, setup_washdata_entry, freezer)
    await _door(hass, "on")
    await _door(hass, "unavailable")
    assert manager._is_user_paused is True
    await _door(hass, "off")
    assert manager._is_user_paused is False


async def test_power_back_ends_a_door_pause_whose_close_was_missed(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, _ = await _running(hass, setup_washdata_entry, freezer)
    await _door(hass, "on")
    await _tick(hass, freezer, 60, 0.0)
    assert manager._is_user_paused is True
    for i in range(4):  # readings inside the sampling interval are throttled
        await _tick(hass, freezer, 30, 300.0 + i % 2)
    assert manager._is_user_paused is False
    assert manager.detector.state == STATE_RUNNING


async def test_a_restart_with_the_door_closed_ends_the_door_pause(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    entry, manager, _ = await _running(hass, setup_washdata_entry, freezer)
    await _door(hass, "on")
    await _tick(hass, freezer, 60, 0.0)
    assert manager._pause_source == "door"
    await manager.profile_store.async_save_active_cycle(
        manager._augment_active_snapshot(manager.detector.get_state_snapshot())
    )
    hass.states.async_set(DOOR, "off")  # closed while HA was down
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager.detector.state in _ACTIVE
    assert manager._is_user_paused is False


async def test_a_restart_with_the_door_open_keeps_the_door_pause(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    entry, manager, _ = await _running(hass, setup_washdata_entry, freezer)
    await _door(hass, "on")
    await _tick(hass, freezer, 60, 0.0)
    await manager.profile_store.async_save_active_cycle(
        manager._augment_active_snapshot(manager.detector.get_state_snapshot())
    )
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager._is_user_paused is True
    assert manager._pause_source == "door"
    await _door(hass, "off")
    assert manager._is_user_paused is False


async def test_a_snapshot_from_before_577_restores_a_sticky_pause(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    entry, manager, _ = await _running(hass, setup_washdata_entry, freezer)
    await _door(hass, "on")
    augment = manager._augment_active_snapshot

    def _pre_577(snapshot: dict[str, Any]) -> dict[str, Any]:
        out = augment(snapshot)
        out.pop("user_pause_source", None)
        out.pop("door_opened_in_quiet", None)
        return out

    manager._augment_active_snapshot = _pre_577  # every save, the unload's too
    await manager.profile_store.async_save_active_cycle(
        _pre_577(manager.detector.get_state_snapshot())
    )
    hass.states.async_set(DOOR, "off")
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager._is_user_paused is True
    assert manager._pause_source == "user"


async def test_a_pause_past_the_limit_ends_the_cycle_interrupted(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, ends = await _running(hass, setup_washdata_entry, freezer)
    assert await manager.async_pause_cycle() is True
    hours = int(USER_PAUSE_MAX_S // 3600)
    for _ in range(hours * 2 - 2):  # a reading every 30 min, just under the limit
        await _tick(hass, freezer, 1800, 0.0)
    assert not ends
    for _ in range(4):
        await _tick(hass, freezer, 1800, 0.0)
        if ends:
            break
    assert len(ends) == 1
    assert ends[0]["status"] == "interrupted"
    assert ends[0]["end_gate"] == EndGate.USER_PAUSE_EXPIRED
    assert manager._is_user_paused is False
    assert manager.is_clean_state is False


async def test_a_door_opened_in_the_end_wait_means_unloaded(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """The reporter's case: the load is taken out in the end wait. The cycle ends
    after it, with the door closed, but no Clean state and no unload reminder."""
    _, manager, ends = await _running(hass, setup_washdata_entry, freezer)
    for _ in range(40):
        await _tick(hass, freezer, 30, 0.0)
        if manager.detector.state in (STATE_PAUSED, STATE_ENDING):
            break
    assert manager.detector.state in (STATE_PAUSED, STATE_ENDING)
    await _door(hass, "on")
    await _tick(hass, freezer, 60, 0.0)
    await _door(hass, "off")
    for _ in range(60):
        await _tick(hass, freezer, 30, 0.0)
        if ends:
            break
    assert len(ends) == 1 and ends[0]["status"] == "completed"
    assert manager.is_clean_state is False


async def test_a_cycle_ending_with_the_door_never_opened_enters_clean(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, ends = await _running(hass, setup_washdata_entry, freezer)
    for _ in range(80):
        await _tick(hass, freezer, 30, 0.0)
        if ends:
            break
    assert len(ends) == 1 and ends[0]["status"] == "completed"
    assert manager.is_clean_state is True
