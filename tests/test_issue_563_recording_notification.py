# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""#563: a manual recording ran 69 days with nothing to show it.

An opt-in phone card runs with the recording (an Android chronometer counting up
from its start, what the appliance is doing, a Stop Recording button), and a
forgotten recording is warned about after a set time, on the sidebar and on the
phones, again after each further period. Every stop route clears both."""
from __future__ import annotations

import copy
from datetime import timedelta
from typing import Any

from homeassistant.components import persistent_notification
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    async_fire_time_changed,
    async_mock_service,
)

from custom_components.ha_washdata.const import (
    CONF_NOTIFY_FINISH_SERVICES,
    CONF_NOTIFY_LIVE_SERVICES,
    CONF_NOTIFY_RECORDING,
    CONF_NOTIFY_RECORDING_MESSAGE,
    CONF_NOTIFY_RECORDING_WARN_HOURS,
    CONF_NOTIFY_TIMEOUT_SECONDS,
    DOMAIN,
    STORAGE_KEY,
)

POWER = "sensor.plug_power"
PHONE = "notify.mobile_app_phone"
EVENT = "mobile_app_notification_action"
BASE = {
    "min_power": 2.0,
    CONF_NOTIFY_LIVE_SERVICES: [PHONE],
    CONF_NOTIFY_RECORDING: True,
    CONF_NOTIFY_RECORDING_MESSAGE: "REC {activity} {power}",
}


async def _setup(hass: HomeAssistant, setup_washdata_entry, **options: Any):
    calls = async_mock_service(hass, "notify", "mobile_app_phone")
    entry = await setup_washdata_entry(power_sensor=POWER, options={**BASE, **options})
    return entry, hass.data[DOMAIN][entry.entry_id], calls


async def _power(hass: HomeAssistant, freezer: Any, watts: float, seconds: int = 30) -> None:
    t = 0
    while t < seconds:
        freezer.tick(timedelta(seconds=30))
        hass.states.async_set(POWER, str(watts), {"unit_of_measurement": "W"}, force_update=True)
        async_fire_time_changed(hass, dt_util.utcnow())
        await hass.async_block_till_done()
        t += 30


async def _wait(hass: HomeAssistant, freezer: Any, seconds: float) -> None:
    freezer.tick(timedelta(seconds=seconds))
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()


def _cards(calls: list[Any]) -> list[Any]:
    return [
        c for c in calls
        if (c.data.get("data") or {}).get("tag", "").endswith("_recording")
        and c.data.get("message") != "clear_notification"
    ]


def _clears(calls: list[Any]) -> list[Any]:
    return [
        c for c in calls
        if c.data.get("message") == "clear_notification"
        and (c.data.get("data") or {}).get("tag", "").endswith("_recording")
    ]


def _sidebar(hass: HomeAssistant, manager: Any) -> Any:
    return persistent_notification._async_get_or_create_notifications(hass).get(  # noqa: SLF001
        manager._recording_pn_id  # noqa: SLF001
    )


async def test_starting_a_recording_sends_the_card(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _entry, manager, calls = await _setup(
        hass, setup_washdata_entry, **{CONF_NOTIFY_TIMEOUT_SECONDS: 120}
    )
    await manager.async_start_recording()
    await hass.async_block_till_done()
    cards = _cards(calls)
    assert len(cards) == 1
    data = cards[0].data["data"]
    start = manager.recorder.start_time
    assert data["chronometer"] is True and data["when"] == int(start.timestamp())
    assert "countdown" not in data
    assert data["sticky"] == "true" and data["alert_once"] is True
    assert "timeout" not in data  # the card stays while the recording runs
    assert data["actions"] == [{
        "action": f"REC_STOP_WD_{manager.entry_id[:8].upper()}_{manager.recorder.recording_token}",
        "title": "Stop recording",
    }]
    assert cards[0].data["message"] == "REC idle 0"


async def test_a_recording_started_under_load_shows_that_power(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """Before the recording's first reading the card reads the plug's current
    power for both the activity and the watts, never "running, 0 W"."""
    _entry, manager, calls = await _setup(hass, setup_washdata_entry)
    await _power(hass, freezer, 420.0, 30)
    await manager.async_start_recording()
    await hass.async_block_till_done()
    assert manager.recorder.last_power is None
    assert _cards(calls)[0].data["message"] == "REC running 420"


async def test_the_card_is_off_by_default(hass: HomeAssistant, setup_washdata_entry) -> None:
    _entry, manager, calls = await _setup(hass, setup_washdata_entry, **{CONF_NOTIFY_RECORDING: False})
    await manager.async_start_recording()
    await hass.async_block_till_done()
    assert _cards(calls) == []


async def test_the_card_follows_what_the_appliance_does_and_nothing_else(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """Re-sent (silently) only when the activity changed at a check: an idle
    forgotten recording sends nothing more."""
    _entry, manager, calls = await _setup(hass, setup_washdata_entry)
    await manager.async_start_recording()
    await hass.async_block_till_done()
    await _power(hass, freezer, 0.0, 1800)
    assert len(_cards(calls)) == 1
    await _power(hass, freezer, 450.0, 960)
    cards = _cards(calls)
    assert len(cards) == 2
    assert cards[1].data["message"] == "REC running 450"
    data = cards[1].data["data"]
    assert data["alert_once"] is True and data["silent"] is True
    assert data["push"] == {"interruption-level": "passive"}


async def test_a_forgotten_recording_is_warned_about_each_period(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _entry, manager, calls = await _setup(
        hass, setup_washdata_entry, **{CONF_NOTIFY_RECORDING_WARN_HOURS: 1}
    )
    await manager.async_start_recording()
    await hass.async_block_till_done()
    await _wait(hass, freezer, 3600 + 5)
    warnings = [c for c in _cards(calls) if "has been recording" in c.data["message"]]
    assert len(warnings) == 1
    assert "alert_once" not in warnings[0].data["data"]  # it sounds, once
    note = _sidebar(hass, manager)
    assert note is not None and f"device={manager.entry_id}" in note["message"]
    await _wait(hass, freezer, 3600 + 5)
    assert len([c for c in _cards(calls) if "has been recording" in c.data["message"]]) == 2


async def test_a_tiny_warning_period_is_bounded_not_a_crash(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """A stored 1e-310 h passed the >= 0 check; the division then overflowed in
    the timer callback, which left no timer armed (PR #558 review)."""
    _entry, manager, calls = await _setup(
        hass, setup_washdata_entry, **{CONF_NOTIFY_RECORDING_WARN_HOURS: 1e-310}
    )
    await manager.async_start_recording()
    await hass.async_block_till_done()
    await _wait(hass, freezer, 40)
    await _wait(hass, freezer, 40)
    assert manager._remove_recording_timer is not None
    warnings = [c for c in _cards(calls) if "has been recording" in c.data["message"]]
    assert len(warnings) == 2  # bounded at 0.01 h (36 s): at 36 s and 72 s


async def test_with_the_card_off_the_warning_reaches_the_finish_phones(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """The reporter never opted into a card: the warning still reaches a phone."""
    _entry, manager, calls = await _setup(
        hass, setup_washdata_entry,
        **{CONF_NOTIFY_RECORDING: False, CONF_NOTIFY_LIVE_SERVICES: [],
           CONF_NOTIFY_FINISH_SERVICES: [PHONE], CONF_NOTIFY_RECORDING_WARN_HOURS: 2},
    )
    await manager.async_start_recording()
    await hass.async_block_till_done()
    assert _cards(calls) == []
    await _wait(hass, freezer, 2 * 3600 + 5)
    cards = _cards(calls)
    assert len(cards) == 1 and "has been recording for 2 h 00 min" in cards[0].data["message"]
    assert cards[0].data["data"]["actions"][0]["action"].startswith("REC_STOP_WD_")
    assert _sidebar(hass, manager) is not None


async def test_the_stop_button_stops_and_keeps_the_run(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _entry, manager, calls = await _setup(hass, setup_washdata_entry)
    await manager.async_start_recording()
    await hass.async_block_till_done()
    await _power(hass, freezer, 300.0, 120)
    action = _cards(calls)[0].data["data"]["actions"][0]["action"]
    hass.bus.async_fire(EVENT, {"action": action})
    await hass.async_block_till_done()
    assert not manager.recorder.is_recording
    assert manager.recorder.last_run and manager.recorder.last_run["data"]
    assert len(_clears(calls)) == 1
    assert hass.bus.async_listeners().get(EVENT, 0) == 0 or not manager._remove_recording_action_listener  # noqa: SLF001


async def test_a_stop_from_an_earlier_recordings_card_does_nothing(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _entry, manager, calls = await _setup(hass, setup_washdata_entry)
    await manager.async_start_recording()
    await hass.async_block_till_done()
    old = _cards(calls)[0].data["data"]["actions"][0]["action"]
    await manager.async_stop_recording()
    await _wait(hass, freezer, 60)
    await manager.async_start_recording()
    await hass.async_block_till_done()
    hass.bus.async_fire(EVENT, {"action": old})
    await hass.async_block_till_done()
    assert manager.recorder.is_recording


async def test_every_stop_route_clears_the_card_and_the_warning(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _entry, manager, calls = await _setup(
        hass, setup_washdata_entry, **{CONF_NOTIFY_RECORDING_WARN_HOURS: 1}
    )
    await manager.async_start_recording()
    await hass.async_block_till_done()
    await _wait(hass, freezer, 3600 + 5)
    assert _sidebar(hass, manager) is not None
    await hass.services.async_call(DOMAIN, "record_stop", {"device_id": _device_id(hass, manager)}, blocking=True)
    await hass.async_block_till_done()
    assert not manager.recorder.is_recording
    assert len(_clears(calls)) == 1 and _sidebar(hass, manager) is None
    # Finish stops a recording too (#376).
    await manager.async_start_recording()
    await hass.async_block_till_done()
    assert await manager.async_terminate_cycle() is True
    assert len(_clears(calls)) == 2


def _device_id(hass: HomeAssistant, manager: Any) -> str:
    from homeassistant.helpers import device_registry as dr

    dev = next(
        d for d in dr.async_get(hass).devices.values()
        if manager.entry_id in d.config_entries
    )
    return dev.id


async def test_a_recording_that_survived_a_reload_gets_its_card_back(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_storage
) -> None:
    entry, manager, calls = await _setup(
        hass, setup_washdata_entry, **{CONF_NOTIFY_RECORDING_WARN_HOURS: 1}
    )
    await manager.async_start_recording()
    await hass.async_block_till_done()
    start = manager.recorder.start_time
    await _power(hass, freezer, 300.0, 60)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager.recorder.is_recording and manager.recorder.start_time == start
    assert len(_clears(calls)) == 1  # the unload cleared it
    sent = len(_cards(calls))
    await _wait(hass, freezer, 61)
    cards = _cards(calls)
    assert len(cards) == sent + 1
    assert cards[-1].data["data"]["when"] == int(start.timestamp())
    # The samples recorded before the reload were saved by the unload.
    key = f"{STORAGE_KEY}.recorder.{entry.entry_id}"
    assert copy.deepcopy(hass_storage[key]["data"]["buffer"])


async def test_turning_the_card_off_while_recording_clears_it(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    entry, manager, calls = await _setup(hass, setup_washdata_entry)
    await manager.async_start_recording()
    await hass.async_block_till_done()
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_NOTIFY_RECORDING: False}
    )
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]
    await _wait(hass, freezer, 90)
    assert _clears(calls)
    assert manager.recorder.is_recording
    before = len(_cards(calls))
    await _power(hass, freezer, 450.0, 1800)
    assert len(_cards(calls)) == before


async def test_a_phone_added_mid_recording_gets_the_card(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """PR #558 review round 32: with the card on and no Live Progress phone, a phone
    added during the recording got no card (the switch had not changed) and none
    later; a phone taken out has its card cleared, one kept is not alerted again."""
    other = async_mock_service(hass, "notify", "mobile_app_tablet")
    entry, manager, calls = await _setup(
        hass, setup_washdata_entry, **{CONF_NOTIFY_LIVE_SERVICES: []}
    )
    await manager.async_start_recording()
    await hass.async_block_till_done()
    assert not _cards(calls)
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_NOTIFY_LIVE_SERVICES: [PHONE]}
    )
    await hass.async_block_till_done()
    assert len(_cards(calls)) == 1
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_NOTIFY_LIVE_SERVICES: ["notify.mobile_app_tablet"]}
    )
    await hass.async_block_till_done()
    assert len(_cards(calls)) == 1 and len(_clears(calls)) == 1
    assert len(_cards(other)) == 1
