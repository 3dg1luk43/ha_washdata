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
"""Register item 760: "Remind me at home" on the repeating unload reminder (0.6.3).

Each phone answers for its owner (the person whose device tracker the phone's
mobile_app entry provides). Away, the phone offers "Remind me at home" in place of
"Stop reminding"; tapped, that person's phones are cleared and skipped until they
arrive, when one reminder goes to their phones only. Everyone else's repeats carry
on. A person already home never sees the button.
"""
from __future__ import annotations

import copy
from datetime import timedelta
from typing import Any
from unittest.mock import MagicMock

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_fire_time_changed,
    async_mock_service,
)

from custom_components.ha_washdata.const import (
    CONF_NOTIFY_FINISH_SERVICES,
    CONF_NOTIFY_UNLOAD_DELAY_MINUTES,
    CONF_NOTIFY_UNLOAD_ENABLED,
    CONF_NOTIFY_UNLOAD_MESSAGE,
    CONF_NOTIFY_UNLOAD_REPEAT,
    CONF_PROGRESS_RESET_DELAY,
    DOMAIN,
    STATE_CLEAN,
    STORAGE_KEY,
)

POWER = "sensor.plug_power"
EVENT = "mobile_app_notification_action"
ANNA, BEN = "person.anna", "person.ben"
ANNA_PHONE, BEN_PHONE = "notify.mobile_app_anna_phone", "notify.mobile_app_ben_phone"
OPTIONS = {
    "min_power": 2.0,
    "off_delay": 60,
    "min_off_gap": 60,
    "watchdog_interval": 30,
    "completion_min_seconds": 300,
    CONF_PROGRESS_RESET_DELAY: 600,
    CONF_NOTIFY_UNLOAD_ENABLED: True,
    CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 5,
    CONF_NOTIFY_UNLOAD_REPEAT: True,
    CONF_NOTIFY_FINISH_SERVICES: [ANNA_PHONE, BEN_PHONE],
    CONF_NOTIFY_UNLOAD_MESSAGE: "NAG {duration}",
}


def _phone(hass: HomeAssistant, device_name: str, tracker: str, person: str, where: str) -> None:
    """A mobile_app entry, its device tracker and the person who carries it."""
    entry = MockConfigEntry(
        domain="mobile_app",
        data={"device_name": device_name, "user_id": "shared-family-login"},
    )
    entry.add_to_hass(hass)
    er.async_get(hass).async_get_or_create(
        "device_tracker", "mobile_app", f"uid-{tracker}",
        config_entry=entry, suggested_object_id=tracker,
    )
    hass.states.async_set(
        person, where, {"device_trackers": [f"device_tracker.{tracker}"]}
    )


async def _feed(hass: HomeAssistant, freezer: Any, watts: float, seconds: int) -> None:
    t = 0
    while t < seconds:
        freezer.tick(timedelta(seconds=30))
        hass.states.async_set(POWER, str(watts), {"unit_of_measurement": "W"}, force_update=True)
        async_fire_time_changed(hass, dt_util.utcnow())
        await hass.async_block_till_done()
        t += 30


def _nags(calls: list[Any]) -> list[Any]:
    return [c for c in calls if str(c.data.get("message", "")).startswith("NAG")]


def _clears(calls: list[Any]) -> list[Any]:
    return [c for c in calls if c.data.get("message") == "clear_notification"]


async def _reminded(
    hass: HomeAssistant, setup_washdata_entry, freezer, *,
    anna: str = "not_home", ben: str = "home", **extra: Any,
) -> tuple[Any, Any, dict[str, list[Any]]]:
    """Anna and Ben, one phone each; the first reminder just went out."""
    _phone(hass, "Anna Phone", "anna_phone", ANNA, anna)
    _phone(hass, "Ben Phone", "ben_phone", BEN, ben)
    calls = {
        ANNA: async_mock_service(hass, "notify", "mobile_app_anna_phone"),
        BEN: async_mock_service(hass, "notify", "mobile_app_ben_phone"),
    }
    entry = await setup_washdata_entry(power_sensor=POWER, options={**OPTIONS, **extra})
    await _feed(hass, freezer, 500, 900)
    await _feed(hass, freezer, 0, 300)
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager.check_state() == STATE_CLEAN
    await _feed(hass, freezer, 0, 150)
    assert len(_nags(calls[ANNA])) == len(_nags(calls[BEN])) == 1
    return entry, manager, calls


def _home_id(manager: Any, person: str) -> str:
    start = int(manager._clean_state_start.timestamp())
    return f"UNLOAD_HOME_WD_{manager.entry_id[:8].upper()}_{start}_{person.split('.', 1)[1]}"


async def _tap(hass: HomeAssistant, action: str) -> None:
    hass.bus.async_fire(EVENT, {"action": action})
    await hass.async_block_till_done()


async def _move(hass: HomeAssistant, person: str, where: str) -> None:
    state = hass.states.get(person)
    hass.states.async_set(person, where, dict(state.attributes))
    await hass.async_block_till_done()


async def test_an_away_phone_offers_remind_at_home_and_a_home_phone_stop(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    done = {"action": manager._unload_done_action_id, "title": "Unloaded"}
    anna = _nags(calls[ANNA])[0].data["data"]["actions"]
    ben = _nags(calls[BEN])[0].data["data"]["actions"]
    assert anna == [done, {"action": _home_id(manager, ANNA), "title": "Remind me at home"}]
    assert ben == [done, {"action": manager._unload_dismiss_action_id, "title": "Stop reminding"}]


async def test_one_shot_mode_never_offers_it(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, calls = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_UNLOAD_REPEAT: False}
    )
    done = [{"action": manager._unload_done_action_id, "title": "Unloaded"}]
    assert _nags(calls[ANNA])[0].data["data"]["actions"] == done
    assert _nags(calls[BEN])[0].data["data"]["actions"] == done


async def test_a_tap_clears_that_persons_phone_and_skips_it_until_home(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    ben_clears = len(_clears(calls[BEN]))

    await _tap(hass, _home_id(manager, ANNA))

    anna_clears = _clears(calls[ANNA])
    assert anna_clears and anna_clears[-1].data["data"]["tag"] == manager._clean_tag
    assert len(_clears(calls[BEN])) == ben_clears  # Ben's card stays
    await _feed(hass, freezer, 0, 330)
    assert len(_nags(calls[ANNA])) == 1  # skipped while away
    assert len(_nags(calls[BEN])) == 2  # Ben's repeats carry on
    assert manager.check_state() == STATE_CLEAN


async def test_arrival_reminds_that_person_once(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    await _tap(hass, _home_id(manager, ANNA))
    ben_nags = len(_nags(calls[BEN]))

    await _move(hass, ANNA, "home")

    nags = _nags(calls[ANNA])
    assert len(nags) == 2
    assert nags[-1].data["data"]["actions"][-1]["title"] == "Stop reminding"  # home now
    assert len(_nags(calls[BEN])) == ben_nags
    # GPS updates while home send nothing more.
    await _move(hass, ANNA, "home")
    assert len(_nags(calls[ANNA])) == 2


async def test_someone_elses_arrival_does_nothing_for_her(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    await _tap(hass, _home_id(manager, ANNA))
    await _move(hass, BEN, "not_home")
    await _move(hass, BEN, "home")
    assert len(_nags(calls[ANNA])) == 1
    assert ANNA in manager._unload_home_waits


async def test_with_everyone_waiting_nothing_goes_out_and_the_repeat_counts(
    hass: HomeAssistant, setup_washdata_entry, freezer, monkeypatch
) -> None:
    pn = MagicMock(return_value=True)
    monkeypatch.setattr("custom_components.ha_washdata.manager._pn_create", pn)
    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer, ben="not_home")
    await _tap(hass, _home_id(manager, ANNA))
    await _tap(hass, _home_id(manager, BEN))
    count = manager._unload_nag_count

    await _feed(hass, freezer, 0, 330)

    assert len(_nags(calls[ANNA])) == len(_nags(calls[BEN])) == 1
    assert manager._unload_nag_count == count + 1
    assert not [c for c in pn.call_args_list if str(c.args[1]).startswith("NAG")]


async def test_unloaded_during_the_wait_sends_nothing_on_arrival(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    await _tap(hass, _home_id(manager, ANNA))
    await _tap(hass, manager._unload_done_action_id)  # Ben took it out
    assert manager.is_clean_state is False
    assert manager._unload_home_waits == {}

    await _move(hass, ANNA, "home")
    assert len(_nags(calls[ANNA])) == 1


async def test_stop_reminding_leaves_the_wait(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    await _tap(hass, _home_id(manager, ANNA))
    await _tap(hass, manager._unload_dismiss_action_id)  # Ben
    await _feed(hass, freezer, 0, 330)
    assert len(_nags(calls[BEN])) == 1  # no more repeats
    # Her wait keeps the load past the reminder's own bound (delay x 49).
    freezer.tick(timedelta(hours=5))
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()
    assert manager.check_state() == STATE_CLEAN

    await _move(hass, ANNA, "home")
    assert len(_nags(calls[ANNA])) == 2


async def test_a_tap_by_someone_home_or_unknown_is_ignored(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    await _tap(hass, _home_id(manager, BEN))  # Ben is home
    await _tap(hass, _home_id(manager, "person.nobody"))
    stale = _home_id(manager, ANNA).replace(
        str(int(manager._clean_state_start.timestamp())),
        str(int(manager._clean_state_start.timestamp()) - 7200),
    )
    await _tap(hass, stale)  # an earlier load's card
    assert manager._unload_home_waits == {}
    await _feed(hass, freezer, 0, 330)
    assert len(_nags(calls[BEN])) == 2
    assert len(_nags(calls[ANNA])) == 2


async def test_a_wait_lapses_after_a_day(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    await _tap(hass, _home_id(manager, ANNA))
    manager._unload_home_waits[ANNA] = dt_util.utcnow() - timedelta(hours=25)
    await _feed(hass, freezer, 0, 330)
    assert len(_nags(calls[ANNA])) == 2  # reminded again, still offered the button
    assert _nags(calls[ANNA])[-1].data["data"]["actions"][-1]["title"] == "Remind me at home"
    assert ANNA not in manager._unload_home_waits


async def _restart(hass: HomeAssistant, entry: Any, hass_storage: Any, between: Any = None) -> Any:
    key = f"{STORAGE_KEY}.{entry.entry_id}.active"
    on_disk = copy.deepcopy(hass_storage.get(key))
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    hass_storage[key] = on_disk
    if between is not None:
        await between()
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return hass.data[DOMAIN][entry.entry_id]


async def test_a_restart_keeps_the_wait(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_storage
) -> None:
    entry, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    await _tap(hass, _home_id(manager, ANNA))
    manager = await _restart(hass, entry, hass_storage)
    assert ANNA in manager._unload_home_waits
    await _feed(hass, freezer, 0, 330)
    assert len(_nags(calls[ANNA])) == 1

    await _move(hass, ANNA, "home")
    assert len(_nags(calls[ANNA])) == 2


async def test_coming_home_while_ha_was_down_counts_as_arrival(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_storage
) -> None:
    entry, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    await _tap(hass, _home_id(manager, ANNA))

    async def _home() -> None:
        await _move(hass, ANNA, "home")

    manager = await _restart(hass, entry, hass_storage, between=_home)
    assert ANNA not in manager._unload_home_waits
    assert len(_nags(calls[ANNA])) == 2


@pytest.mark.parametrize("ambiguous", ["two entries", "no person"])
async def test_a_phone_with_no_single_owner_keeps_stop_reminding(
    hass: HomeAssistant, setup_washdata_entry, freezer, ambiguous: str
) -> None:
    if ambiguous == "two entries":
        MockConfigEntry(domain="mobile_app", data={"device_name": "Anna Phone"}).add_to_hass(hass)
    else:
        _phone(hass, "Anna Phone", "anna_phone", ANNA, "not_home")
        hass.states.async_set(ANNA, "not_home", {"device_trackers": []})
    if ambiguous == "two entries":
        _phone(hass, "Anna Phone", "anna_phone", ANNA, "not_home")
    _phone(hass, "Ben Phone", "ben_phone", BEN, "home")
    calls = async_mock_service(hass, "notify", "mobile_app_anna_phone")
    async_mock_service(hass, "notify", "mobile_app_ben_phone")
    entry = await setup_washdata_entry(power_sensor=POWER, options=OPTIONS)
    await _feed(hass, freezer, 500, 900)
    await _feed(hass, freezer, 0, 450)
    manager = hass.data[DOMAIN][entry.entry_id]
    actions = _nags(calls)[0].data["data"]["actions"]
    assert actions[-1]["action"] == manager._unload_dismiss_action_id


async def test_a_door_opened_while_ha_was_down_wins_over_the_arrival(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_storage
) -> None:
    """PR #558 review round 10: Anna got home and the door opened while HA was
    down. The startup arrival check ran before the door check and reminded her
    about a load already taken out."""
    from custom_components.ha_washdata.const import CONF_DOOR_SENSOR_ENTITY

    door = "binary_sensor.washer_door"
    hass.states.async_set(door, "off")
    entry, manager, calls = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_DOOR_SENSOR_ENTITY: door}
    )
    await _tap(hass, _home_id(manager, ANNA))

    async def _home_and_open() -> None:
        await _move(hass, ANNA, "home")
        hass.states.async_set(door, "on")

    manager = await _restart(hass, entry, hass_storage, between=_home_and_open)
    assert len(_nags(calls[ANNA])) == 1
    assert manager.check_state() != STATE_CLEAN
