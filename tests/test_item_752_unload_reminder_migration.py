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
"""Register item 752: the unload reminder gets its own on switch (0.6.3).

The 3.16 -> 3.17 step (and the one-pass legacy path) turns ``notify_unload_enabled``
on exactly where a reminder is sent today: a delay above 0 and a way to confirm the
unload (door sensor, confirmation entity or the retired "Confirm Unload Manually").
A delay of 0 meant off; the switch says that now, and the delay goes back to its
default. ``unload_track_without_door`` folds into the switch and is removed.
"""
from __future__ import annotations

from typing import Any

import pytest
from homeassistant.core import HomeAssistant
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.ha_washdata import async_migrate_entry, ws_api
from custom_components.ha_washdata.const import (
    CONF_DOOR_SENSOR_ENTITY,
    CONF_NOTIFY_UNLOAD_DELAY_MINUTES,
    CONF_NOTIFY_UNLOAD_ENABLED,
    CONF_OFF_DELAY,
    CONF_POWER_SENSOR,
    CONF_UNLOAD_CONFIRM_ENTITY,
    CONF_UNLOAD_TRACK_WITHOUT_DOOR,
    CONFIG_ENTRY_MINOR_VERSION,
    CONFIG_ENTRY_VERSION,
    DEFAULT_NOTIFY_UNLOAD_DELAY_MINUTES,
    DOMAIN,
    RETIRED_OPTION_KEYS,
)

DOOR = "binary_sensor.washer_door"
BUTTON = "input_button.unloaded"


def _entry(hass: HomeAssistant, options: dict[str, Any], minor: int = 16) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN, title="Washer", data={"name": "Washer"},
        options=dict(options), version=3, minor_version=minor,
    )
    entry.add_to_hass(hass)
    return entry


# (stored, switch, delay): on exactly where a reminder is sent today.
CASES = [
    ({CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 60, CONF_DOOR_SENSOR_ENTITY: DOOR}, True, 60),
    ({CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 30, CONF_UNLOAD_CONFIRM_ENTITY: BUTTON}, True, 30),
    ({CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 45, CONF_UNLOAD_TRACK_WITHOUT_DOOR: True}, True, 45),
    # The default delay (absent) with a door sensor: reminders were sent.
    ({CONF_DOOR_SENSOR_ENTITY: DOOR}, True, DEFAULT_NOTIFY_UNLOAD_DELAY_MINUTES),
    # No way to confirm: no Clean state, so no reminder was ever sent.
    ({CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 60}, False, 60),
    ({CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 60, CONF_UNLOAD_TRACK_WITHOUT_DOOR: False}, False, 60),
    # A delay of 0 was "off": the switch is off and the delay its default.
    ({CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 0, CONF_DOOR_SENSOR_ENTITY: DOOR}, False,
     DEFAULT_NOTIFY_UNLOAD_DELAY_MINUTES),
    ({CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 0, CONF_UNLOAD_TRACK_WITHOUT_DOOR: True}, False,
     DEFAULT_NOTIFY_UNLOAD_DELAY_MINUTES),
    ({}, False, DEFAULT_NOTIFY_UNLOAD_DELAY_MINUTES),
]
IDS = ["door", "entity", "manual", "door-default-delay", "no-route", "manual-off",
       "door-delay-0", "manual-delay-0", "empty"]


def _check(entry: MockConfigEntry, switch: bool, delay: int) -> None:
    assert (entry.version, entry.minor_version) == (CONFIG_ENTRY_VERSION, CONFIG_ENTRY_MINOR_VERSION)
    assert entry.minor_version == 17
    assert entry.options.get(CONF_NOTIFY_UNLOAD_ENABLED, False) is switch
    assert entry.options.get(CONF_NOTIFY_UNLOAD_DELAY_MINUTES, DEFAULT_NOTIFY_UNLOAD_DELAY_MINUTES) == delay
    assert CONF_UNLOAD_TRACK_WITHOUT_DOOR not in entry.options
    assert CONF_UNLOAD_TRACK_WITHOUT_DOOR not in entry.data


@pytest.mark.parametrize(("stored", "switch", "delay"), CASES, ids=IDS)
async def test_3_16_to_3_17(hass: HomeAssistant, stored, switch, delay) -> None:
    entry = _entry(hass, {CONF_OFF_DELAY: 120, **stored})
    assert await async_migrate_entry(hass, entry) is True
    _check(entry, switch, delay)
    # Everything else stays.
    assert entry.options[CONF_OFF_DELAY] == 120
    for key in (CONF_DOOR_SENSOR_ENTITY, CONF_UNLOAD_CONFIRM_ENTITY):
        assert entry.options.get(key) == stored.get(key)


@pytest.mark.parametrize(("stored", "switch", "delay"), CASES, ids=IDS)
async def test_a_3_11_entry_keeps_its_flag_to_the_3_17_step(
    hass: HomeAssistant, stored, switch, delay
) -> None:
    """The 3.12 step strips retired keys: the manual flag must reach this step."""
    entry = _entry(hass, {CONF_OFF_DELAY: 120, **stored}, minor=11)
    assert await async_migrate_entry(hass, entry) is True
    _check(entry, switch, delay)


@pytest.mark.parametrize(("stored", "switch", "delay"), CASES, ids=IDS)
async def test_the_one_pass_path_folds_too(hass: HomeAssistant, stored, switch, delay) -> None:
    entry = _entry(
        hass,
        {CONF_POWER_SENSOR: "sensor.p", "device_type": "washing_machine",
         CONF_OFF_DELAY: 120, **stored},
        minor=5,
    )
    assert await async_migrate_entry(hass, entry) is True
    _check(entry, switch, delay)


@pytest.mark.parametrize("minor", [5, 11, 16])
async def test_migrating_twice_changes_nothing(hass: HomeAssistant, minor: int) -> None:
    """The fold reads an absent flag as off: it runs once, inside the versioned step."""
    entry = _entry(hass, {
        CONF_POWER_SENSOR: "sensor.p", CONF_OFF_DELAY: 120,
        CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 45, CONF_UNLOAD_TRACK_WITHOUT_DOOR: True,
    }, minor=minor)
    assert await async_migrate_entry(hass, entry) is True
    first = (dict(entry.data), dict(entry.options), entry.minor_version)
    assert first[1][CONF_NOTIFY_UNLOAD_ENABLED] is True

    assert await async_migrate_entry(hass, entry) is True
    assert (dict(entry.data), dict(entry.options), entry.minor_version) == first


def test_the_manual_flag_is_a_retired_key() -> None:
    """Saves, imports and the options view drop a submitted copy (item 544's rule)."""
    assert CONF_UNLOAD_TRACK_WITHOUT_DOOR in RETIRED_OPTION_KEYS


# ── An export or restore point from before 0.6.3 (final review) ──────────────


async def test_import_of_an_old_export_folds_the_flag(hass: HomeAssistant) -> None:
    entry = _entry(hass, {}, minor=CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, entry,
        {"entry_options": {CONF_UNLOAD_TRACK_WITHOUT_DOOR: True,
                           CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 45, CONF_OFF_DELAY: 300}},
        "import_config",
    )
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is True
    assert entry.options[CONF_NOTIFY_UNLOAD_DELAY_MINUTES] == 45
    assert CONF_UNLOAD_TRACK_WITHOUT_DOOR not in entry.options
    assert entry.options[CONF_OFF_DELAY] == 300


async def test_import_of_an_old_delay_0_turns_the_switch_off(hass: HomeAssistant) -> None:
    """0 was "off": the switch goes off and no 0 lands below the panel's minimum."""
    entry = _entry(hass, {CONF_DOOR_SENSOR_ENTITY: DOOR, CONF_NOTIFY_UNLOAD_ENABLED: True},
                   minor=CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, entry,
        {"entry_options": {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 0, CONF_OFF_DELAY: 300}},
        "import_config",
    )
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is False
    assert entry.options.get(CONF_NOTIFY_UNLOAD_DELAY_MINUTES, 60) > 0
    assert entry.options[CONF_DOOR_SENSOR_ENTITY] == DOOR


async def test_import_of_an_old_delay_0_removes_this_device_s_delay(hass: HomeAssistant) -> None:
    """PR #558 review round 9: the import merges, so dropping the 0 kept this
    device's own 15 min; turned back on, the reminder used it, not the default."""
    entry = _entry(hass, {CONF_DOOR_SENSOR_ENTITY: DOOR, CONF_NOTIFY_UNLOAD_ENABLED: True,
                          CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 15},
                   minor=CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, entry, {"entry_options": {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 0}}, "import_config",
    )
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is False
    assert CONF_NOTIFY_UNLOAD_DELAY_MINUTES not in entry.options


async def test_import_without_a_delay_keeps_this_device_s_delay(hass: HomeAssistant) -> None:
    entry = _entry(hass, {CONF_DOOR_SENSOR_ENTITY: DOOR, CONF_NOTIFY_UNLOAD_ENABLED: True,
                          CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 15},
                   minor=CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, entry, {"entry_options": {CONF_OFF_DELAY: 300}}, "import_config",
    )
    assert entry.options[CONF_NOTIFY_UNLOAD_DELAY_MINUTES] == 15


async def test_import_of_an_old_export_reads_this_device_s_door(hass: HomeAssistant) -> None:
    """The exporter's door is never imported; this device's own decides the route."""
    entry = _entry(hass, {CONF_DOOR_SENSOR_ENTITY: DOOR}, minor=CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, entry,
        {"entry_options": {CONF_UNLOAD_TRACK_WITHOUT_DOOR: False,
                           CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 30}},
        "import_config",
    )
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is True


async def test_import_reads_the_door_inside_the_options_lock(hass: HomeAssistant) -> None:
    """PR #558 review round 8: a save that cleared the door while the import waited
    for the lock lost to the import's earlier door snapshot (reminder on, no route)."""
    import asyncio  # pylint: disable=import-outside-toplevel

    entry = _entry(hass, {CONF_DOOR_SENSOR_ENTITY: DOOR}, minor=CONFIG_ENTRY_MINOR_VERSION)
    async with ws_api._entry_options_lock(hass, entry.entry_id):  # noqa: SLF001
        task = hass.async_create_task(ws_api.async_apply_imported_entry_options(
            hass, entry,
            {"entry_options": {CONF_UNLOAD_TRACK_WITHOUT_DOOR: False,
                               CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 30}},
            "import_config",
        ))
        await asyncio.sleep(0)
        hass.config_entries.async_update_entry(entry, options={})
    await task
    assert entry.options.get(CONF_NOTIFY_UNLOAD_ENABLED, False) is False


async def test_import_of_a_new_export_is_left_alone(hass: HomeAssistant) -> None:
    entry = _entry(hass, {}, minor=CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, entry,
        {"entry_options": {CONF_NOTIFY_UNLOAD_ENABLED: False,
                           CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 30}},
        "import_config",
    )
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is False
    assert entry.options[CONF_NOTIFY_UNLOAD_DELAY_MINUTES] == 30


async def test_undo_import_of_an_old_restore_point_folds_too(hass: HomeAssistant) -> None:
    entry = _entry(hass, {CONF_OFF_DELAY: 300}, minor=CONFIG_ENTRY_MINOR_VERSION)
    await ws_api._async_restore_entry_options(  # noqa: SLF001
        hass, entry,
        {CONF_UNLOAD_TRACK_WITHOUT_DOOR: True, CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 45,
         CONF_OFF_DELAY: 120},
    )
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is True
    assert CONF_UNLOAD_TRACK_WITHOUT_DOOR not in entry.options
    assert entry.options[CONF_OFF_DELAY] == 120


async def test_undo_of_an_old_restore_point_with_a_door_keeps_its_reminder(
    hass: HomeAssistant,
) -> None:
    """PR #558 review: a restore point from before 0.6.3 with a positive delay and
    a door sensor (no flag) sent reminders; restored, the absent switch read off."""
    entry = _entry(hass, {CONF_DOOR_SENSOR_ENTITY: DOOR}, minor=CONFIG_ENTRY_MINOR_VERSION)
    await ws_api._async_restore_entry_options(  # noqa: SLF001
        hass, entry, {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 45, CONF_DOOR_SENSOR_ENTITY: DOOR},
        legacy=True,
    )
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is True
    assert entry.options[CONF_NOTIFY_UNLOAD_DELAY_MINUTES] == 45


async def test_undo_of_a_current_restore_point_keeps_the_reminder_off(
    hass: HomeAssistant,
) -> None:
    entry = _entry(hass, {CONF_DOOR_SENSOR_ENTITY: DOOR}, minor=CONFIG_ENTRY_MINOR_VERSION)
    await ws_api._async_restore_entry_options(  # noqa: SLF001
        hass, entry, {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 45, CONF_DOOR_SENSOR_ENTITY: DOOR},
    )
    assert entry.options.get(CONF_NOTIFY_UNLOAD_ENABLED, False) is False


async def test_a_restore_point_records_the_options_schema(hass: HomeAssistant) -> None:
    from unittest.mock import AsyncMock, patch

    from custom_components.ha_washdata.profile_store import ProfileStore

    with patch("custom_components.ha_washdata.profile_store.WashDataStore"):
        store = ProfileStore(hass, "e")
    saved: dict[str, Any] = {}
    store._pre_import_store.async_save = AsyncMock(side_effect=saved.update)  # noqa: SLF001
    assert await store.async_save_pre_import_snapshot("import", {"off_delay": 60})
    assert saved["entry_minor_version"] == CONFIG_ENTRY_MINOR_VERSION


@pytest.mark.parametrize("raw", [1e999, float("-inf")])
def test_an_infinite_delay_does_not_raise(raw: float) -> None:
    from custom_components.ha_washdata import (
        _fold_unload_reminder,
        _fold_unload_reminder_payload,
    )

    opts = {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: raw, CONF_DOOR_SENSOR_ENTITY: DOOR}
    _fold_unload_reminder(opts, {})
    payload = {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: raw, CONF_UNLOAD_TRACK_WITHOUT_DOOR: True}
    _fold_unload_reminder_payload(payload, {})


@pytest.mark.parametrize("typed", [0, 0.5])
async def test_a_typed_delay_of_0_saves_the_default(
    hass: HomeAssistant, setup_washdata_entry, hass_ws_client, typed: float
) -> None:
    """PR #558 review round 8: a delay of 0 is the retired "off", which the
    manager still reads as off, under a switch that says on. Saved, the default
    applies, as the migration and imports already do. Round 14: 0.5 is 0 too, in the
    whole minutes the manager reads; it was stored and silenced the reminder."""
    entry = await setup_washdata_entry(options={CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 30})
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({
        "type": f"{DOMAIN}/set_options", "entry_id": entry.entry_id,
        "options": {CONF_NOTIFY_UNLOAD_ENABLED: True, CONF_NOTIFY_UNLOAD_DELAY_MINUTES: typed},
    })
    res = await client.receive_json()
    await hass.async_block_till_done()
    assert res["success"] is True, res
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is True
    assert CONF_NOTIFY_UNLOAD_DELAY_MINUTES not in entry.options


async def test_a_reverted_delay_of_0_turns_the_reminder_off(
    hass: HomeAssistant, setup_washdata_entry, hass_ws_client
) -> None:
    """PR #558 review round 10: Revert in settings history sends the old 0 alone;
    it dropped the delay and left the switch on, so the 60 min default reminded.
    The retired "off" turns the switch off, and history records that too."""
    entry = await setup_washdata_entry(
        options={CONF_NOTIFY_UNLOAD_ENABLED: True, CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 30}
    )
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({
        "type": f"{DOMAIN}/set_options", "entry_id": entry.entry_id,
        "options": {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 0},
    })
    res = await client.receive_json()
    await hass.async_block_till_done()
    assert res["success"] is True, res
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is False
    assert CONF_NOTIFY_UNLOAD_DELAY_MINUTES not in entry.options
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    rows = {row.get("key"): row for row in store.get_settings_changelog()}
    assert rows[CONF_NOTIFY_UNLOAD_ENABLED]["new"] is False


async def test_import_of_an_old_door_export_turns_the_reminder_on(hass: HomeAssistant) -> None:
    """PR #558 review round 12: a pre-0.6.3 export of a door-sensor device holds a
    45 min delay and no flag (the door made the route). Nothing marked it as old, so
    the fold skipped it and the reminder stayed off where the migration turns it on."""
    entry = _entry(hass, {CONF_DOOR_SENSOR_ENTITY: DOOR}, minor=CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, entry, {"entry_options": {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 45}}, "import_config",
    )
    assert entry.options.get(CONF_NOTIFY_UNLOAD_ENABLED) is True
    assert entry.options[CONF_NOTIFY_UNLOAD_DELAY_MINUTES] == 45


async def test_import_of_a_current_export_leaves_the_switch_unset(hass: HomeAssistant) -> None:
    """A 0.6.3 export carries its options schema: a delay with the switch unset is
    a reminder left off, and stays so."""
    entry = _entry(hass, {CONF_DOOR_SENSOR_ENTITY: DOOR}, minor=CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, entry,
        {"entry_options": {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 45},
         "options_version": [3, CONFIG_ENTRY_MINOR_VERSION]},
        "import_config",
    )
    assert CONF_NOTIFY_UNLOAD_ENABLED not in entry.options


async def test_import_of_an_old_export_without_unload_settings_leaves_the_switch(
    hass: HomeAssistant,
) -> None:
    """No delay in the old export (its default): nothing about the reminder to
    infer, the device's own switch stays."""
    entry = _entry(hass, {CONF_DOOR_SENSOR_ENTITY: DOOR}, minor=CONFIG_ENTRY_MINOR_VERSION)
    await ws_api.async_apply_imported_entry_options(
        hass, entry, {"entry_options": {CONF_OFF_DELAY: 300}}, "import_config",
    )
    assert CONF_NOTIFY_UNLOAD_ENABLED not in entry.options


def test_an_export_carries_its_options_schema() -> None:
    from unittest.mock import MagicMock

    from custom_components.ha_washdata.const import CONFIG_ENTRY_VERSION
    from custom_components.ha_washdata.profile_store import ProfileStore
    store = ProfileStore(MagicMock(), "e")
    out = store.export_data({}, {})
    assert out["options_version"] == [CONFIG_ENTRY_VERSION, CONFIG_ENTRY_MINOR_VERSION]


def test_an_options_version_out_of_range_counts_as_unknown() -> None:
    """PR #558 review round 13: ``[1e309, 17]`` reads as inf and ``int(inf)``
    raised OverflowError, failing the import."""
    from custom_components.ha_washdata import options_predate_unload_switch

    assert options_predate_unload_switch([float("inf"), 17]) is True
    assert options_predate_unload_switch([10**400, 17]) is False
