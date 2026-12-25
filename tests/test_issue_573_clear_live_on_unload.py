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
"""#573: the unload dismisses the cycle's live notification.

The Live Activity stayed on the Lock Screen until the user swiped it away or iOS
dropped it after hours: nothing cleared the live tag after the cycle end except
the end itself, and with #555 (``notify_live_replaces_cards``) the live
notification turns into the finished message and is meant to stay. Every unload
(door, Unloaded button, confirmation entity, notification action, all through
``mark_unloaded``) now clears the live tag on each phone that had it, once, and
only when a live notification ran for that cycle. The lifecycle (finished) card
is left alone. Real HA, real manager, schema guard running.
"""
from __future__ import annotations

import copy
from datetime import timedelta
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    async_fire_time_changed,
    async_mock_service,
)

from custom_components.ha_washdata.const import (
    CONF_DOOR_SENSOR_ENTITY,
    CONF_NOTIFY_LIVE_REPLACES_CARDS,
    CONF_NOTIFY_UNLOAD_ENABLED,
    CONF_PROGRESS_RESET_DELAY,
    DOMAIN,
    STATE_CLEAN,
    STORAGE_KEY,
)

POWER = "sensor.plug_power"
DOOR = "binary_sensor.washer_door"
PHONE = "notify.mobile_app_phone"
CLEAR = "clear_notification"
OPTIONS: dict[str, Any] = {
    "min_power": 2.0,
    "off_delay": 60,
    "min_off_gap": 60,
    "watchdog_interval": 30,
    "completion_min_seconds": 300,
    CONF_PROGRESS_RESET_DELAY: 7200,
    "notify_start_services": [PHONE],
    "notify_finish_services": [PHONE],
    "notify_live_services": [PHONE],
    "notify_finish_message": "{device} finished.",
}
WITH_DOOR = {**OPTIONS, CONF_DOOR_SENSOR_ENTITY: DOOR}
NO_DOOR = {**OPTIONS, CONF_NOTIFY_UNLOAD_ENABLED: True}


async def _feed(hass: HomeAssistant, freezer: Any, watts: float, seconds: int) -> None:
    t = 0
    while t < seconds:
        freezer.tick(timedelta(seconds=30))
        hass.states.async_set(POWER, str(watts), {"unit_of_measurement": "W"}, force_update=True)
        async_fire_time_changed(hass, dt_util.utcnow())
        await hass.async_block_till_done()
        t += 30


async def _cycle(hass: HomeAssistant, freezer: Any) -> None:
    await _feed(hass, freezer, 500, 900)
    await _feed(hass, freezer, 0, 300)


def _on_tag(calls: list[Any], tag: str) -> list[Any]:
    return [c for c in calls if (c.data.get("data") or {}).get("tag") == tag]


def _clears(calls: list[Any], tag: str) -> list[Any]:
    return [c for c in _on_tag(calls, tag) if c.data.get("message") == CLEAR]


def _cards(calls: list[Any], tag: str) -> list[Any]:
    return [c for c in _on_tag(calls, tag) if c.data.get("message") != CLEAR]


async def _setup(
    hass: HomeAssistant, setup_washdata_entry, freezer: Any, options: dict[str, Any],
    *, profile: bool = True,
) -> tuple[Any, Any, list[Any]]:
    """A washer that just finished a cycle and waits in Clean.

    With ``profile`` a first cycle is named first, so the measured one has live
    progress; without, the measured cycle runs no live notification at all.
    """
    if CONF_DOOR_SENSOR_ENTITY in options:
        hass.states.async_set(DOOR, "off")
    calls = async_mock_service(hass, "notify", "mobile_app_phone")
    entry = await setup_washdata_entry(power_sensor=POWER, options=options)
    mgr = hass.data[DOMAIN][entry.entry_id]
    if profile:
        await _cycle(hass, freezer)
        cycles = mgr.profile_store.get_past_cycles()
        assert cycles, "the learning cycle was not stored"
        await mgr.profile_store.create_profile("Cotton", cycles[-1]["id"])
        if mgr.is_clean_state:
            mgr.mark_unloaded("test setup")
        await hass.async_block_till_done()
    calls.clear()
    await _cycle(hass, freezer)
    assert mgr.check_state() == STATE_CLEAN
    return entry, mgr, calls


async def _open_door(hass: HomeAssistant) -> None:
    hass.states.async_set(DOOR, "on")
    await hass.async_block_till_done()


async def _press_unloaded(hass: HomeAssistant, entry: Any) -> None:
    entity_id = er.async_get(hass).async_get_entity_id(
        "button", DOMAIN, f"{entry.entry_id}_mark_unloaded"
    )
    assert entity_id
    await hass.services.async_call("button", "press", {"entity_id": entity_id}, blocking=True)
    await hass.async_block_till_done()


async def test_door_unload_clears_the_live_notification(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, mgr, calls = await _setup(hass, setup_washdata_entry, freezer, WITH_DOOR)
    live, lifecycle = mgr._live_notification_tag, mgr._lifecycle_tag
    assert _cards(calls, live), "no live notification ran"
    calls.clear()

    await _open_door(hass)

    assert not mgr.is_clean_state
    assert len(_clears(calls, live)) == 1, [c.data for c in calls]
    assert not _clears(calls, lifecycle), "the finished card was dismissed"
    # Once: a later door open is no unload.
    calls.clear()
    hass.states.async_set(DOOR, "off")
    await hass.async_block_till_done()
    await _open_door(hass)
    assert not _clears(calls, live)


async def test_button_unload_clears_the_live_notification(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    entry, mgr, calls = await _setup(hass, setup_washdata_entry, freezer, NO_DOOR)
    live, lifecycle = mgr._live_notification_tag, mgr._lifecycle_tag
    assert _cards(calls, live), "no live notification ran"
    calls.clear()

    await _press_unloaded(hass, entry)

    assert not mgr.is_clean_state
    assert len(_clears(calls, live)) == 1, [c.data for c in calls]
    assert not _clears(calls, lifecycle)


async def test_no_clear_when_no_live_notification_ran(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, mgr, calls = await _setup(
        hass, setup_washdata_entry, freezer, WITH_DOOR, profile=False
    )
    live = mgr._live_notification_tag
    assert not _cards(calls, live), "a live notification ran"
    calls.clear()

    await _open_door(hass)

    assert not mgr.is_clean_state
    assert not _on_tag(calls, live), [c.data for c in calls]


async def test_555_final_message_is_cleared_at_unload(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """With #555 the finished message is the live notification's last update and
    stays after the end; the unload takes it off the phone."""
    _, mgr, calls = await _setup(
        hass, setup_washdata_entry, freezer,
        {**WITH_DOOR, CONF_NOTIFY_LIVE_REPLACES_CARDS: True},
    )
    live = mgr._live_notification_tag
    on_live = _on_tag(calls, live)
    assert on_live and on_live[-1].data["message"] == "Washer finished.", [
        c.data for c in on_live
    ]
    assert on_live[-1].data["data"]["live_update"] is True
    calls.clear()

    await _open_door(hass)

    assert len(_clears(calls, live)) == 1, [c.data for c in calls]


async def test_555_final_message_is_cleared_after_a_restart(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_storage
) -> None:
    """The Clean state survives a restart (#500), and so does the list of phones
    whose live tag the unload clears: the #555 finished message is still there."""
    entry, mgr, calls = await _setup(
        hass, setup_washdata_entry, freezer,
        {**WITH_DOOR, CONF_NOTIFY_LIVE_REPLACES_CARDS: True},
    )
    live = mgr._live_notification_tag
    key = f"{STORAGE_KEY}.{entry.entry_id}.active"
    on_disk = copy.deepcopy(hass_storage.get(key))
    assert on_disk is not None
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    hass_storage[key] = on_disk  # a restart: what was written while HA ran
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    mgr = hass.data[DOMAIN][entry.entry_id]
    assert mgr.check_state() == STATE_CLEAN
    calls.clear()

    await _open_door(hass)

    assert len(_clears(calls, live)) == 1, [c.data for c in calls]


async def test_unloaded_in_the_end_wait_clears_the_555_final_message(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """#577: a door opened while the run is quiet means the load is out, so the
    cycle ends without Clean. There is no later unload to clear the #555 final
    message, so the end clears it."""
    hass.states.async_set(DOOR, "off")
    calls = async_mock_service(hass, "notify", "mobile_app_phone")
    entry = await setup_washdata_entry(
        power_sensor=POWER,
        options={**WITH_DOOR, CONF_NOTIFY_LIVE_REPLACES_CARDS: True},
    )
    mgr = hass.data[DOMAIN][entry.entry_id]
    await _cycle(hass, freezer)
    cycles = mgr.profile_store.get_past_cycles()
    await mgr.profile_store.create_profile("Cotton", cycles[-1]["id"])
    if mgr.is_clean_state:
        mgr.mark_unloaded("test setup")
    await hass.async_block_till_done()
    calls.clear()

    await _feed(hass, freezer, 500, 900)
    await _feed(hass, freezer, 0, 30)  # quiet: the run has stopped
    await _open_door(hass)
    await _feed(hass, freezer, 0, 30)
    hass.states.async_set(DOOR, "off")
    await hass.async_block_till_done()
    await _feed(hass, freezer, 0, 600)

    live = mgr._live_notification_tag
    assert not mgr.is_clean_state
    on_live = _on_tag(calls, live)
    assert on_live and on_live[-1].data.get("message") == CLEAR, [c.data for c in on_live]
