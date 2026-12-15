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
"""Item 760, PR #558 review round 16 (B15): an arrival waits for the door.

Anna got home and took the load out while HA was down, and the door sensor is
still ``unavailable`` when HA starts. The arrival check reminded her anyway; the
door's later ``on`` cleared Clean, but the reminder had gone. The arrival now
waits for the door's first usable state (open: no reminder; closed: the
reminder), and at most ten minutes for a sensor that never reports.
"""
from __future__ import annotations

from datetime import timedelta

import pytest
from homeassistant.core import HomeAssistant

from custom_components.ha_washdata.const import CONF_DOOR_SENSOR_ENTITY, STATE_CLEAN

from .test_item_760_remind_at_home import (
    ANNA,
    _feed,
    _home_id,
    _move,
    _nags,
    _reminded,
    _restart,
    _tap,
)

DOOR = "binary_sensor.washer_door"


async def _home_with_the_door_down(hass, setup_washdata_entry, freezer, hass_storage):
    hass.states.async_set(DOOR, "off")
    entry, manager, calls = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_DOOR_SENSOR_ENTITY: DOOR}
    )
    await _tap(hass, _home_id(manager, ANNA))

    async def _home_door_down() -> None:
        await _move(hass, ANNA, "home")
        hass.states.async_set(DOOR, "unavailable")

    manager = await _restart(hass, entry, hass_storage, between=_home_door_down)
    return manager, calls


@pytest.mark.parametrize(("door", "reminded"), [("on", False), ("off", True)], ids=["open", "closed"])
async def test_the_arrival_waits_for_the_door_to_report(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_storage, door: str, reminded: bool
) -> None:
    manager, calls = await _home_with_the_door_down(hass, setup_washdata_entry, freezer, hass_storage)
    assert len(_nags(calls[ANNA])) == 1  # nothing yet: the door has not reported
    hass.states.async_set(DOOR, door)
    await hass.async_block_till_done()
    assert len(_nags(calls[ANNA])) == (2 if reminded else 1)
    assert (manager.check_state() == STATE_CLEAN) is reminded


async def test_a_door_that_never_reports_holds_the_arrival_ten_minutes(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_storage
) -> None:
    manager, calls = await _home_with_the_door_down(hass, setup_washdata_entry, freezer, hass_storage)
    await _feed(hass, freezer, 0, 540)
    assert len(_nags(calls[ANNA])) == 1
    await _feed(hass, freezer, 0, 90)
    assert len(_nags(calls[ANNA])) == 2


async def test_someone_who_left_while_the_door_was_silent_is_reminded_on_their_next_arrival(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_storage
) -> None:
    """PR #558 review round 18: Anna got home after a restart and left again before
    the door reported closed; the held arrival still reminded her, away."""
    manager, calls = await _home_with_the_door_down(hass, setup_washdata_entry, freezer, hass_storage)
    await _move(hass, ANNA, "not_home")
    hass.states.async_set(DOOR, "off")
    await hass.async_block_till_done()
    assert len(_nags(calls[ANNA])) == 1
    assert manager.check_state() == STATE_CLEAN
    await _move(hass, ANNA, "home")
    assert len(_nags(calls[ANNA])) == 2
