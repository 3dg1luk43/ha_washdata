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
"""Register item 752: every unload reminder carries an "Unloaded" action (0.6.3).

Tapping it confirms the unload like the door, the confirmation entity, the Mark
Unloaded button and the service (``mark_unloaded``, ``how: notification``). The
action id carries the Clean episode's start, so a tap on an older reminder never
clears a newer load. Repeat mode keeps "Stop reminding" next to it.
"""
from __future__ import annotations

import copy
import logging
from datetime import timedelta
from typing import Any
from unittest.mock import MagicMock

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    async_fire_time_changed,
    async_mock_service,
)

from custom_components.ha_washdata.const import (
    CONF_NOTIFY_FINISH_SERVICES,
    CONF_NOTIFY_QUIET_END_HOUR,
    CONF_NOTIFY_QUIET_START_HOUR,
    CONF_NOTIFY_UNLOAD_DELAY_MINUTES,
    CONF_NOTIFY_UNLOAD_ENABLED,
    CONF_NOTIFY_UNLOAD_MESSAGE,
    CONF_NOTIFY_UNLOAD_REPEAT,
    CONF_PROGRESS_RESET_DELAY,
    DOMAIN,
    NOTIFY_EVENT_CLEAN,
    STATE_CLEAN,
    STATE_RUNNING,
    STORAGE_KEY,
    TRIGGER_UNLOADED,
)

POWER = "sensor.plug_power"
EVENT = "mobile_app_notification_action"
OPTIONS = {
    "min_power": 2.0,
    "off_delay": 60,
    "min_off_gap": 60,
    "watchdog_interval": 30,
    "completion_min_seconds": 300,
    CONF_PROGRESS_RESET_DELAY: 600,
    CONF_NOTIFY_UNLOAD_ENABLED: True,
    CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 5,
    CONF_NOTIFY_FINISH_SERVICES: ["notify.mobile_app_phone"],
    CONF_NOTIFY_UNLOAD_MESSAGE: "NAG {duration}",
}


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


def _listeners(hass: HomeAssistant) -> int:
    return hass.bus.async_listeners().get(EVENT, 0)


async def _reminded(
    hass: HomeAssistant, setup_washdata_entry, freezer, **extra: Any
) -> tuple[Any, Any, list[Any]]:
    """A standalone washer whose first reminder just went out (or was queued)."""
    calls = async_mock_service(hass, "notify", "mobile_app_phone")
    entry = await setup_washdata_entry(power_sensor=POWER, options={**OPTIONS, **extra})
    await _feed(hass, freezer, 500, 900)
    await _feed(hass, freezer, 0, 300)
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager.check_state() == STATE_CLEAN
    await _feed(hass, freezer, 0, 150)
    return entry, manager, calls


async def _tap(hass: HomeAssistant, action: str) -> None:
    hass.bus.async_fire(EVENT, {"action": action})
    await hass.async_block_till_done()


@pytest.mark.parametrize("repeat", [False, True], ids=["one-shot", "repeat"])
async def test_every_reminder_carries_unloaded(
    hass: HomeAssistant, setup_washdata_entry, freezer, repeat: bool
) -> None:
    _, manager, calls = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_UNLOAD_REPEAT: repeat}
    )
    nags = _nags(calls)
    assert len(nags) == 1
    actions = nags[0].data["data"]["actions"]
    expected = [{"action": manager._unload_done_action_id, "title": "Unloaded"}]
    if repeat:
        expected.append(
            {"action": manager._unload_dismiss_action_id, "title": "Stop reminding"}
        )
    assert actions == expected
    assert manager._unload_done_action_id.startswith(manager._unload_done_action_prefix)


async def test_tap_clears_dismisses_and_triggers(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    manager._fire_device_trigger = MagicMock(wraps=manager._fire_device_trigger)
    before = len(_clears(calls))

    await _tap(hass, manager._unload_done_action_id)

    assert manager.is_clean_state is False
    clears = _clears(calls)[before:]
    assert clears and clears[-1].data["data"]["tag"] == manager._clean_tag
    fired = [c for c in manager._fire_device_trigger.call_args_list
             if c.args and c.args[0] == TRIGGER_UNLOADED]
    assert len(fired) == 1
    assert fired[0].kwargs["how"] == "notification"
    assert manager._unload_done_action_id is None


async def test_stale_token_is_ignored(
    hass: HomeAssistant, setup_washdata_entry, freezer, caplog
) -> None:
    _, manager, _ = await _reminded(hass, setup_washdata_entry, freezer)
    caplog.set_level(logging.DEBUG, logger="custom_components.ha_washdata.manager")
    older = int(manager._clean_state_start.timestamp()) - 7200
    await _tap(hass, f"{manager._unload_done_action_prefix}{older}")
    assert manager.is_clean_state is True
    assert "earlier reminder" in caplog.text
    # Another device's id is not ours either.
    await _tap(hass, "UNLOAD_DONE_WD_ABCDEF12_" + str(older + 7200))
    assert manager.is_clean_state is True


async def test_tap_after_restart(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_storage
) -> None:
    entry, manager, _ = await _reminded(hass, setup_washdata_entry, freezer)
    action = manager._unload_done_action_id
    key = f"{STORAGE_KEY}.{entry.entry_id}.active"
    on_disk = copy.deepcopy(hass_storage.get(key))
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    hass_storage[key] = on_disk
    freezer.tick(timedelta(seconds=1200))  # past the reset delay
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager.check_state() == STATE_CLEAN
    assert manager._unload_done_action_id == action

    await _tap(hass, action)
    assert manager.is_clean_state is False


async def test_queued_reminder_registers_the_listener(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    hour = dt_util.as_local(dt_util.utcnow()).hour
    _, manager, calls = await _reminded(
        hass, setup_washdata_entry, freezer,
        **{CONF_NOTIFY_QUIET_START_HOUR: hour, CONF_NOTIFY_QUIET_END_HOUR: (hour + 3) % 24},
    )
    assert not _nags(calls)  # held for the quiet hours
    assert manager._notified_clean_laundry is True
    assert manager._remove_unload_action_listener is not None

    await _tap(hass, manager._unload_done_action_id)
    assert manager.is_clean_state is False


async def test_reload_and_unload_leave_no_stale_listener(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    baseline = _listeners(hass)
    entry, manager, _ = await _reminded(hass, setup_washdata_entry, freezer)
    action = manager._unload_done_action_id
    with_listener = _listeners(hass)
    assert with_listener > baseline

    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    # The restored Clean state re-registers its own; the old manager's is gone.
    assert _listeners(hass) == with_listener

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert _listeners(hass) <= baseline
    await _tap(hass, action)  # nothing listens, nothing raises


async def test_a_new_cycle_clears_the_old_reminder(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """The next load supersedes the waiting one: its card ("still inside", a dead
    Unloaded) must not stay on the phone (final review of item 752)."""
    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    tag = manager._clean_tag
    before = len(_clears(calls))
    await _feed(hass, freezer, 500, 300)
    assert manager.check_state() == STATE_RUNNING
    assert any(c.data["data"]["tag"] == tag for c in _clears(calls)[before:])


async def test_an_expired_clean_state_drops_its_queued_reminder(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """PR #558 review: the expiry to Off cleared Clean but left a held reminder
    queued, so it went out later with an Unloaded action for a load gone."""
    hour = dt_util.as_local(dt_util.utcnow()).hour
    _, manager, _calls = await _reminded(
        hass, setup_washdata_entry, freezer,
        **{CONF_NOTIFY_QUIET_START_HOUR: hour, CONF_NOTIFY_QUIET_END_HOUR: (hour + 3) % 24},
    )
    queued = manager._quiet_pending_notifications + manager._pending_notifications
    assert any(n.get("event_type") == NOTIFY_EVENT_CLEAN for n in queued)

    manager._reset_terminal_to_off()
    queued = manager._quiet_pending_notifications + manager._pending_notifications
    assert not any(n.get("event_type") == NOTIFY_EVENT_CLEAN for n in queued)


async def test_unloaded_still_works_after_a_restart_once_repeats_were_stopped(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_storage
) -> None:
    """PR #558 review round 14: "Stop reminding" ends the repeats only; a card that
    still offers Unloaded (one sent on someone's arrival home) must work after a
    restart, but the restored load had no listener once repeats were stopped."""
    entry, manager, _ = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_UNLOAD_REPEAT: True}
    )
    action = manager._unload_done_action_id
    await _tap(hass, manager._unload_dismiss_action_id)
    assert manager._unload_nag_dismissed is True
    key = f"{STORAGE_KEY}.{entry.entry_id}.active"
    on_disk = copy.deepcopy(hass_storage.get(key))
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    hass_storage[key] = on_disk
    freezer.tick(timedelta(seconds=1200))
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager.check_state() == STATE_CLEAN
    assert manager._unload_nag_dismissed is True  # the repeats stay stopped

    await _tap(hass, action)
    assert manager.is_clean_state is False
