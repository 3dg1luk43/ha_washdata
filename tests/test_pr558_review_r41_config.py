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
"""PR #558 review round 41 reproducers: no household names in the upgrade
warnings, disabled presses in the Finish Repairs scan, and the unload reminder
switch in a legacy full import and a non-Boolean import or restore."""
from __future__ import annotations

import logging
from typing import Any

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.ha_washdata import async_migrate_entry, ws_api
from custom_components.ha_washdata.button import async_sync_force_stop_issue
from custom_components.ha_washdata.const import (
    CONF_DOOR_SENSOR_ENTITY,
    CONF_NOTIFY_ACTIONS,
    CONF_NOTIFY_PEOPLE,
    CONF_NOTIFY_UNLOAD_DELAY_MINUTES,
    CONF_NOTIFY_UNLOAD_ENABLED,
    CONF_OFF_DELAY,
    CONF_POWER_SENSOR,
    CONFIG_ENTRY_MINOR_VERSION,
    DOMAIN,
    FORCE_STOP_ISSUE,
)

PERSON = "person.alex_private"
DOOR = "binary_sensor.washer_door"


def _entry(hass: HomeAssistant, options: dict[str, Any], minor: int) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN, title="Washer", data={"name": "Washer"}, options=dict(options),
        version=3, minor_version=minor,
    )
    entry.add_to_hass(hass)
    return entry


# ── __init__ 643/652: the people list migration logs no person ids ───────────────


@pytest.mark.parametrize(
    ("stored", "warned"),
    [
        ({CONF_NOTIFY_PEOPLE: [PERSON]}, "was cleared"),
        ({CONF_NOTIFY_PEOPLE: [PERSON],
          CONF_NOTIFY_ACTIONS: [{"action": "notify.notify", "data": {"message": "x"}}]},
         "old actions keep"),
    ],
    ids=["cleared", "moved"],
)
@pytest.mark.parametrize("minor", [5, 15])
async def test_the_people_list_migration_names_no_person(
    hass: HomeAssistant, caplog, stored, warned, minor
) -> None:
    """r41 __init__: both warnings wrote the people list into the HA log; person
    entity ids name household members. The log says what happened and where the
    setting is, not who was on the list."""
    entry = _entry(hass, {CONF_POWER_SENSOR: "sensor.p", **stored}, minor)
    with caplog.at_level(logging.WARNING):
        assert await async_migrate_entry(hass, entry) is True
    [line] = [r.getMessage() for r in caplog.records
              if r.levelno == logging.WARNING and "Notify Only When Home" in r.getMessage()]
    assert warned in line and "Settings > Notifications" in line
    assert PERSON not in line and "alex" not in line


# ── button 216: the upgrade warning logs a count, Repairs keeps the names ────────


def _finish(hass: HomeAssistant, entry) -> str:
    entity_id = er.async_get(hass).async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end")
    assert entity_id is not None
    return entity_id


async def _automations(hass: HomeAssistant, actions: list[Any]) -> None:
    assert await async_setup_component(hass, "automation", {"automation": [
        {"alias": f"A{i}", "triggers": [{"trigger": "event", "event_type": f"e{i}"}],
         "actions": action if isinstance(action, list) else [action]}
        for i, action in enumerate(actions)
    ]})
    await hass.async_block_till_done()


async def test_the_force_end_warning_names_no_automation(
    hass: HomeAssistant, setup_washdata_entry, caplog
) -> None:
    """r41 button: the WARNING copied the automations' friendly names (which can
    name a household member) into the HA log. Repairs keeps them; the log counts."""
    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    finish = _finish(hass, entry)
    assert await async_setup_component(hass, "automation", {"automation": [{
        "alias": "Alex stops the wash",
        "triggers": [{"trigger": "event", "event_type": "abort_wash"}],
        "actions": [{"action": "button.press", "target": {"entity_id": finish}}],
    }]})
    await hass.async_block_till_done()
    with caplog.at_level(logging.WARNING):
        assert async_sync_force_stop_issue(hass, entry) == ["Alex stops the wash"]
    issue = ir.async_get(hass).async_get_issue(DOMAIN, f"{FORCE_STOP_ISSUE}_{entry.entry_id}")
    assert issue is not None and issue.translation_placeholders["users"] == "Alex stops the wash"
    [line] = [r.getMessage() for r in caplog.records
              if r.levelno == logging.WARNING and "Force End Cycle" in r.getMessage()]
    assert "Alex" not in line and "1" in line and "Repairs" in line


# ── button 292/365: a disabled press step is no press ────────────────────────────


async def test_a_disabled_press_is_not_listed(hass: HomeAssistant, setup_washdata_entry) -> None:
    """r41 button: a ``button.press`` step with ``enabled: false`` never runs, yet
    both scans listed its automation in Repairs. Skipped with its nested steps; an
    enabled sibling and a templated ``enabled`` (decided at run time) still count."""
    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    finish = _finish(hass, entry)
    reg = er.async_get(hass).async_get(finish)
    laundry = ar.async_get(hass).async_create("Laundry")
    dr.async_get(hass).async_update_device(reg.device_id, area_id=laundry.id)
    press = {"action": "button.press", "target": {"entity_id": finish}}
    area = {"action": "button.press", "target": {"area_id": laundry.id}}
    device = {"device_id": reg.device_id, "domain": "button", "entity_id": reg.id, "type": "press"}
    await _automations(hass, [
        {**area, "enabled": False},                                     # A0 scoped scan
        {**press, "enabled": False},                                    # A1 direct scan
        {**device, "enabled": False},                                   # A2 device action
        {"sequence": [press, area], "enabled": "off"},                  # A3 nested
        {"parallel": [{"sequence": [area], "enabled": False}]},         # A4 parallel branch
        [{**press, "enabled": False}, area],                            # A5 enabled sibling
        {**press, "enabled": "{{ is_state('input_boolean.x', 'on') }}"},  # A6 template
        {**area, "enabled": True},                                      # A7 explicit on
    ])
    assert async_sync_force_stop_issue(hass, entry) == ["A5", "A6", "A7"]


# ── ws_api 5215: a full legacy backup without a delay key ────────────────────────


async def test_a_full_legacy_backup_with_the_default_delay_turns_the_reminder_on(
    hass: HomeAssistant,
) -> None:
    """r41 __init__: a pre-0.6.3 full backup of a door-sensor device whose delay was
    never changed holds no delay key. Imported into a device with a door sensor,
    the reminder stayed off, where the in-place upgrade of the same options turns
    it on. A full backup carries its entry data; a selective export never does."""
    entry = _entry(hass, {CONF_DOOR_SENSOR_ENTITY: DOOR}, CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, entry,
        {"entry_data": {"name": "Washer", CONF_POWER_SENSOR: "sensor.p"},
         "entry_options": {CONF_OFF_DELAY: 300, CONF_DOOR_SENSOR_ENTITY: "binary_sensor.old"}},
        "import_config",
    )
    assert entry.options.get(CONF_NOTIFY_UNLOAD_ENABLED) is True
    assert CONF_NOTIFY_UNLOAD_DELAY_MINUTES not in entry.options
    assert entry.options[CONF_DOOR_SENSOR_ENTITY] == DOOR


async def test_a_full_legacy_backup_needs_a_route_and_keeps_an_explicit_zero(
    hass: HomeAssistant,
) -> None:
    """Without this device's own route the full backup turns nothing on, and its
    explicit 0 (the old "off") still turns the switch off."""
    full = {"name": "Washer", CONF_POWER_SENSOR: "sensor.p"}
    bare = _entry(hass, {}, CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, bare, {"entry_data": full, "entry_options": {CONF_OFF_DELAY: 300}}, "import_config",
    )
    assert CONF_NOTIFY_UNLOAD_ENABLED not in bare.options

    door = _entry(hass, {CONF_DOOR_SENSOR_ENTITY: DOOR, CONF_NOTIFY_UNLOAD_ENABLED: True},
                  CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, door,
        {"entry_data": full, "entry_options": {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 0}},
        "import_config",
    )
    assert door.options[CONF_NOTIFY_UNLOAD_ENABLED] is False


async def test_a_full_legacy_backup_round_trips_through_the_store_import(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    """The cue survives the real import: the store hands the payload's entry data
    to the options write."""
    entry = await setup_washdata_entry(
        power_sensor="sensor.washer_power", options={CONF_DOOR_SENSOR_ENTITY: DOOR},
    )
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    payload = store.export_data(dict(entry.data), {CONF_OFF_DELAY: 300})
    payload.pop("options_version")  # a pre-0.6.3 export carried none...
    payload["entry_options"].pop(CONF_NOTIFY_UNLOAD_ENABLED)  # ...and no switch
    payload["data"]["profiles"] = {"Eco": {"avg_duration": 3600.0}}  # an empty one aborts
    updates = await store.async_import_data(payload, entry_options=dict(entry.options))
    await ws_api.async_apply_imported_entry_options(hass, entry, updates, "import_config")
    await hass.async_block_till_done()
    assert entry.options.get(CONF_NOTIFY_UNLOAD_ENABLED) is True


# ── ws_api 5215/5614: a non-Boolean switch in an import or a restore ─────────────


@pytest.mark.parametrize("local", [True, False, None])
@pytest.mark.parametrize("bad", ["false", "true", 1, 0, [], {}])
async def test_an_imported_non_boolean_switch_keeps_the_local_one(
    hass: HomeAssistant, local: bool | None, bad: Any
) -> None:
    """r41 ws_api: an import with ``"notify_unload_enabled": "false"`` saved the
    string and the manager's bool() read it as on. As a Settings save refuses it,
    the import keeps this device's own switch."""
    options: dict[str, Any] = {CONF_DOOR_SENSOR_ENTITY: DOOR}
    if local is not None:
        options[CONF_NOTIFY_UNLOAD_ENABLED] = local
    entry = _entry(hass, options, CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, entry,
        {"entry_options": {CONF_NOTIFY_UNLOAD_ENABLED: bad, CONF_OFF_DELAY: 300},
         "options_version": [3, CONFIG_ENTRY_MINOR_VERSION]},
        "import_config",
    )
    assert entry.options.get(CONF_NOTIFY_UNLOAD_ENABLED) is local
    assert entry.options[CONF_OFF_DELAY] == 300


@pytest.mark.parametrize("local", [True, False, None])
async def test_a_restored_non_boolean_switch_keeps_the_local_one(
    hass: HomeAssistant, local: bool | None
) -> None:
    """The restore replaces the options whole, so the local switch is carried."""
    options: dict[str, Any] = {CONF_DOOR_SENSOR_ENTITY: DOOR, CONF_OFF_DELAY: 120}
    if local is not None:
        options[CONF_NOTIFY_UNLOAD_ENABLED] = local
    entry = _entry(hass, options, CONFIG_ENTRY_MINOR_VERSION)
    await ws_api._async_restore_entry_options(  # noqa: SLF001
        hass, entry, {CONF_NOTIFY_UNLOAD_ENABLED: "false", CONF_OFF_DELAY: 300},
    )
    assert entry.options.get(CONF_NOTIFY_UNLOAD_ENABLED) is local
    assert entry.options[CONF_OFF_DELAY] == 300


async def test_a_boolean_or_null_switch_still_imports(hass: HomeAssistant) -> None:
    """An explicit false still lands, and null still means unset (a Settings save
    takes both)."""
    entry = _entry(hass, {CONF_NOTIFY_UNLOAD_ENABLED: True}, CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, entry, {"entry_options": {CONF_NOTIFY_UNLOAD_ENABLED: False}}, "import_config",
    )
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is False
    await ws_api.async_apply_imported_entry_options(
        hass, entry, {"entry_options": {CONF_NOTIFY_UNLOAD_ENABLED: True}}, "import_config",
    )
    await ws_api.async_apply_imported_entry_options(
        hass, entry, {"entry_options": {CONF_NOTIFY_UNLOAD_ENABLED: None}}, "import_config",
    )
    assert CONF_NOTIFY_UNLOAD_ENABLED not in entry.options
