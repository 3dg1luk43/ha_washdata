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
"""Register item 752: the unload reminder works by itself (0.6.3).

``notify_unload_enabled`` is the reminder's on switch. On a device with no door
sensor and no confirmation entity it alone tracks the load, and once a reminder
went out the load stays "inside" until it is confirmed, bounded at
delay x (``NOTIFY_UNLOAD_REPEAT_MAX_REMINDERS`` + 1) from the Clean start: the
reminder's own "Unloaded" button must not go dead on the first tick past the
reset delay. Door and entity users keep today's expiry.
"""
from __future__ import annotations

import copy
from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    async_fire_time_changed,
    async_mock_service,
)

from custom_components.ha_washdata.const import (
    CONF_DOOR_SENSOR_ENTITY,
    CONF_NOTIFY_FINISH_SERVICES,
    CONF_NOTIFY_UNLOAD_DELAY_MINUTES,
    CONF_NOTIFY_UNLOAD_ENABLED,
    CONF_NOTIFY_UNLOAD_MESSAGE,
    CONF_PROGRESS_RESET_DELAY,
    DOMAIN,
    NOTIFY_EVENT_CLEAN,
    NOTIFY_UNLOAD_REPEAT_MAX_REMINDERS,
    STATE_CLEAN,
    STATE_FINISHED,
    STATE_OFF,
    STORAGE_KEY,
)
from custom_components.ha_washdata.manager import WashDataManager

DOOR = "binary_sensor.washer_door"
CAP = NOTIFY_UNLOAD_REPEAT_MAX_REMINDERS + 1


# ─── The decision, driven tick by tick ─────────────────────────────────────────


def _make(
    hass: HomeAssistant,
    *,
    enabled: bool = True,
    door: str | None = None,
    delay_min: int = 60,
    repeat: bool = False,
    services: tuple[str, ...] = ("notify.mobile_app_phone",),
    reset_s: int = 1800,
) -> WashDataManager:
    entry = MagicMock()
    entry.entry_id = "test_752_entry"
    entry.title = "Washer"
    options: dict[str, Any] = {"power_sensor": "sensor.p", CONF_NOTIFY_UNLOAD_ENABLED: enabled}
    if door:
        options[CONF_DOOR_SENSOR_ENTITY] = door
    entry.options = options
    entry.data = {}
    hass.config_entries.async_get_entry = MagicMock(return_value=entry)
    with (
        patch("custom_components.ha_washdata.manager.ProfileStore"),
        patch("custom_components.ha_washdata.manager.CycleDetector"),
    ):
        mgr = WashDataManager(hass, entry)
    mgr.profile_store.get_suggestions = MagicMock(return_value={})
    mgr.profile_store.get_profiles = MagicMock(return_value={})
    mgr.profile_store.async_add_cycle = AsyncMock()
    mgr.profile_store.async_clear_active_cycle = AsyncMock()
    mgr.profile_store.async_rebuild_envelope = AsyncMock()
    mgr.profile_store.async_match_profile = AsyncMock(
        return_value=MagicMock(best_profile=None, confidence=0.0, ranking=[])
    )
    mgr._run_post_cycle_processing = AsyncMock()
    mgr.detector.config.power_off_threshold_w = 0.0  # timer-based Off
    mgr.detector.config.stop_threshold_w = 5.0
    mgr._current_power = 0.0
    mgr._notify_unload_delay_minutes = delay_min
    mgr._notify_unload_repeat = repeat
    mgr._notify_finish_services = list(services)
    mgr._notify_actions = []
    mgr._progress_reset_delay = reset_s
    mgr._dispatch_notification = MagicMock(return_value=True)
    mgr._clear_clean_notification = MagicMock()
    mgr._notify_update = MagicMock()
    return mgr


def _enter_clean(mgr: WashDataManager) -> Any:
    start = dt_util.now() - timedelta(seconds=1)
    mgr.detector.state = STATE_FINISHED
    mgr._cycle_completed_time = start
    mgr._clean_state_start = start
    mgr._is_clean_state = True
    mgr._notified_clean_laundry = False
    return start


def _reminders(mgr: WashDataManager) -> int:
    return sum(
        1 for c in mgr._dispatch_notification.call_args_list
        if c.kwargs.get("event_type") == NOTIFY_EVENT_CLEAN
    )


def _cycle_data() -> dict[str, Any]:
    return {
        "id": "cycle-752",
        "start_time": "2026-05-01T08:00:00+00:00",
        "duration": 3600.0,
        "status": "completed",
        "power_data": [[0.0, 50.0], [60.0, 200.0]],
    }


async def test_switch_off_sends_no_reminder_even_with_a_door(hass: HomeAssistant) -> None:
    """The door still owns Clean entry; the switch alone decides the reminder."""
    mgr = _make(hass, enabled=False, door=DOOR, delay_min=5)
    hass.states.async_set(DOOR, "off")
    await mgr._async_process_cycle_end(_cycle_data())
    await hass.async_block_till_done()
    assert mgr.is_clean_state is True
    mgr.detector.state = STATE_FINISHED
    start = mgr._clean_state_start

    for at in (timedelta(minutes=5, seconds=1), timedelta(minutes=10, seconds=1)):
        await mgr._handle_state_expiry(start + at)
    assert _reminders(mgr) == 0
    assert mgr._unload_nag_active(start + timedelta(minutes=10)) is False
    # Nothing holds it past the reset delay.
    await mgr._handle_state_expiry(start + timedelta(minutes=31))
    assert mgr.is_clean_state is False


async def test_standalone_one_shot_waits_for_the_answer(hass: HomeAssistant) -> None:
    mgr = _make(hass, delay_min=60, reset_s=1800)
    start = _enter_clean(mgr)

    await mgr._handle_state_expiry(start + timedelta(minutes=60, seconds=1))
    assert _reminders(mgr) == 1
    assert mgr.is_clean_state is True
    await mgr._handle_state_expiry(start + timedelta(hours=6))
    assert mgr.is_clean_state is True
    await mgr._handle_state_expiry(start + timedelta(minutes=60 * CAP - 1))
    assert mgr.is_clean_state is True
    await mgr._handle_state_expiry(start + timedelta(minutes=60 * CAP, seconds=1))
    assert mgr.is_clean_state is False
    assert _reminders(mgr) == 1


async def test_the_held_card_goes_when_the_hold_expires(hass: HomeAssistant) -> None:
    """PR #558 review round 9: the expiry cleared Clean and the action listener but
    left the delivered card up, with an Unloaded button nothing listens for; the
    next load's clear skipped it too, Clean being already off."""
    mgr = _make(hass, delay_min=60, reset_s=1800)
    start = _enter_clean(mgr)
    await mgr._handle_state_expiry(start + timedelta(minutes=60, seconds=1))
    assert _reminders(mgr) == 1
    mgr._clear_clean_notification.assert_not_called()
    await mgr._handle_state_expiry(start + timedelta(minutes=60 * CAP, seconds=1))
    assert mgr.is_clean_state is False
    mgr._clear_clean_notification.assert_called_once()


async def test_an_expiry_with_no_reminder_sent_clears_nothing(hass: HomeAssistant) -> None:
    mgr = _make(hass, enabled=False)
    start = _enter_clean(mgr)
    await mgr._handle_state_expiry(start + timedelta(minutes=31))
    assert mgr.is_clean_state is False
    mgr._clear_clean_notification.assert_not_called()


async def test_stop_reminding_keeps_the_standalone_load(hass: HomeAssistant) -> None:
    """"Stop reminding" silences the repeats; the load still counts as inside."""
    mgr = _make(hass, delay_min=5, repeat=True)
    start = _enter_clean(mgr)
    await mgr._handle_state_expiry(start + timedelta(minutes=5, seconds=1))
    assert _reminders(mgr) == 1

    hass.bus.async_fire(
        "mobile_app_notification_action", {"action": mgr._unload_dismiss_action_id}
    )
    await hass.async_block_till_done()
    assert mgr._unload_nag_dismissed is True

    for minutes in (10, 60, 4 * 60):
        await mgr._handle_state_expiry(start + timedelta(minutes=minutes, seconds=1))
    assert _reminders(mgr) == 1
    assert mgr.is_clean_state is True
    await mgr._handle_state_expiry(start + timedelta(minutes=5 * CAP, seconds=1))
    assert mgr.is_clean_state is False


@pytest.mark.parametrize("route", ["door", "entity"])
async def test_every_route_waits_for_the_answer_once_reminded(
    hass: HomeAssistant, route: str
) -> None:
    """The reminder's Unloaded button must work for door and entity users too.

    Final review of item 752: with the defaults (one-shot, delay 60, reset 30 min)
    Clean expired on the tick that sent the reminder, so its button was dead. Once
    a reminder went out, every route holds it until confirmed, bounded.
    """
    mgr = _make(hass, door=DOOR if route == "door" else None, delay_min=60, reset_s=1800)
    if route == "entity":
        mgr._unload_confirm_entity = "input_button.unloaded"
    start = _enter_clean(mgr)
    await mgr._handle_state_expiry(start + timedelta(minutes=60, seconds=1))
    assert _reminders(mgr) == 1
    assert mgr.is_clean_state is True
    assert mgr._remove_unload_action_listener is not None
    await mgr._handle_state_expiry(start + timedelta(hours=6))
    assert mgr.is_clean_state is True
    await mgr._handle_state_expiry(start + timedelta(minutes=60 * CAP, seconds=1))
    assert mgr.is_clean_state is False


async def test_the_last_repeat_keeps_its_buttons(hass: HomeAssistant) -> None:
    """Ticks drift each repeat later; the 48th must not land past the bound and die."""
    mgr = _make(hass, delay_min=5, repeat=True)
    start = _enter_clean(mgr)
    at = start
    for _ in range(NOTIFY_UNLOAD_REPEAT_MAX_REMINDERS):
        at += timedelta(seconds=300 + 50)  # 48 x 350 s = 280 min, past 245 min
        await mgr._handle_state_expiry(at)
    assert _reminders(mgr) == NOTIFY_UNLOAD_REPEAT_MAX_REMINDERS
    assert mgr.is_clean_state is True
    await mgr._handle_state_expiry(at + timedelta(seconds=299))
    assert mgr.is_clean_state is True
    await mgr._handle_state_expiry(at + timedelta(seconds=301))
    assert mgr.is_clean_state is False


async def test_progress_resets_while_the_load_waits(hass: HomeAssistant) -> None:
    """The hold keeps Clean, not the 100 %: past the reset delay progress is 0, as
    with power-based Off and a restore."""
    mgr = _make(hass, delay_min=60, reset_s=1800)
    start = _enter_clean(mgr)
    mgr._cycle_progress = 100.0
    await mgr._handle_state_expiry(start + timedelta(minutes=10))
    assert mgr._cycle_progress == 100.0
    await mgr._handle_state_expiry(start + timedelta(minutes=40))
    assert mgr.is_clean_state is True
    assert mgr._cycle_progress == 0.0
    await mgr._handle_state_expiry(start + timedelta(minutes=60, seconds=1))
    assert mgr.is_clean_state is True
    assert mgr._cycle_progress == 0.0


async def test_non_mobile_target_still_ends(hass: HomeAssistant) -> None:
    """No buttons on Telegram: the cap stops the repeats, the Mark Unloaded button ends it."""
    mgr = _make(hass, delay_min=5, repeat=True, services=("notify.telegram_x",))
    start = _enter_clean(mgr)
    for k in range(1, NOTIFY_UNLOAD_REPEAT_MAX_REMINDERS + 1):
        await mgr._handle_state_expiry(start + timedelta(seconds=300 * k + 1))
    assert _reminders(mgr) == NOTIFY_UNLOAD_REPEAT_MAX_REMINDERS
    await mgr._handle_state_expiry(start + timedelta(minutes=5 * CAP - 1))
    assert _reminders(mgr) == NOTIFY_UNLOAD_REPEAT_MAX_REMINDERS
    assert mgr.is_clean_state is True

    assert mgr.mark_unloaded("button", how="button") is True
    assert mgr.is_clean_state is False


# ─── A real Home Assistant ─────────────────────────────────────────────────────

POWER = "sensor.plug_power"
OPTIONS = {
    "min_power": 2.0,
    "off_delay": 60,
    "min_off_gap": 60,
    "watchdog_interval": 30,
    "completion_min_seconds": 300,
    CONF_PROGRESS_RESET_DELAY: 600,
    CONF_NOTIFY_UNLOAD_ENABLED: True,
    CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 5,
    CONF_NOTIFY_FINISH_SERVICES: ["notify.pager"],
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


async def _finished_standalone(hass: HomeAssistant, setup_washdata_entry, freezer):
    calls = async_mock_service(hass, "notify", "pager")
    entry = await setup_washdata_entry(power_sensor=POWER, options=dict(OPTIONS))
    await _feed(hass, freezer, 500, 900)
    await _feed(hass, freezer, 0, 300)
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager.check_state() == STATE_CLEAN
    return entry, manager, calls


async def test_standalone_entry_enters_clean_and_reminds(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _, manager, calls = await _finished_standalone(hass, setup_washdata_entry, freezer)
    assert not _nags(calls)
    await _feed(hass, freezer, 0, 150)
    assert len(_nags(calls)) == 1
    assert manager.check_state() == STATE_CLEAN


@pytest.mark.parametrize("switch_after", [True, False], ids=["switch-on", "switch-off"])
async def test_restore_keeps_standalone_clean(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_storage, switch_after: bool
) -> None:
    """Past the reset delay with the reminder sent: restored while the switch is on."""
    entry, _, calls = await _finished_standalone(hass, setup_washdata_entry, freezer)
    await _feed(hass, freezer, 0, 150)
    assert len(_nags(calls)) == 1

    key = f"{STORAGE_KEY}.{entry.entry_id}.active"
    on_disk = copy.deepcopy(hass_storage.get(key))
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    hass_storage[key] = on_disk
    freezer.tick(timedelta(seconds=1200))
    if not switch_after:
        hass.config_entries.async_update_entry(
            entry, options={**entry.options, CONF_NOTIFY_UNLOAD_ENABLED: False}
        )
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]

    assert manager.check_state() == (STATE_CLEAN if switch_after else STATE_OFF)
    assert manager.is_clean_state is switch_after
