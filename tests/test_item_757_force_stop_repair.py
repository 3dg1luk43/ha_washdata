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
"""Register item 757: Force Stop became Finish in 0.6.3 (item 753).

An automation that pressed Force End Cycle to abort a program now saves a
finished run and sends the finish notification. Repairs names every automation
and script that presses a device's Force End Cycle button, so it can move to
Cancel; the entry goes away once none does.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.setup import async_setup_component

from custom_components.ha_washdata.button import async_sync_force_stop_issue
from custom_components.ha_washdata.const import DOMAIN, FORCE_STOP_ISSUE

POWER = "sensor.washer_power"
STRINGS = Path(__file__).parents[1] / "custom_components" / "ha_washdata" / "strings.json"


def _finish_entity(hass: HomeAssistant, entry) -> str:
    entity_id = er.async_get(hass).async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end")
    assert entity_id is not None
    return entity_id


async def _automation_pressing(hass: HomeAssistant, entity_id: str) -> None:
    assert await async_setup_component(hass, "automation", {"automation": [{
        "alias": "Abort the wash",
        "triggers": [{"trigger": "event", "event_type": "abort_wash"}],
        "actions": [{"action": "button.press", "target": {"entity_id": entity_id}}],
    }]})
    await hass.async_block_till_done()


def _issue(hass: HomeAssistant, entry):
    return ir.async_get(hass).async_get_issue(DOMAIN, f"{FORCE_STOP_ISSUE}_{entry.entry_id}")


async def test_an_automation_pressing_force_end_is_listed(hass: HomeAssistant, setup_washdata_entry) -> None:
    entry = await setup_washdata_entry(power_sensor=POWER)
    finish = _finish_entity(hass, entry)
    await _automation_pressing(hass, finish)

    assert async_sync_force_stop_issue(hass, entry) == ["Abort the wash"]
    issue = _issue(hass, entry)
    assert issue is not None and issue.translation_key == FORCE_STOP_ISSUE
    assert issue.severity == ir.IssueSeverity.WARNING and not issue.is_fixable
    assert issue.translation_placeholders == {
        "device": entry.title, "finish": finish, "users": "Abort the wash",
    }


async def test_nothing_pressing_it_raises_nothing(hass: HomeAssistant, setup_washdata_entry) -> None:
    entry = await setup_washdata_entry(power_sensor=POWER)
    assert await async_setup_component(hass, "automation", {"automation": []})
    assert async_sync_force_stop_issue(hass, entry) == []
    assert _issue(hass, entry) is None


async def test_the_entry_is_raised_at_setup_and_cleared_once_unused(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    entry = await setup_washdata_entry(power_sensor=POWER)
    await _automation_pressing(hass, _finish_entity(hass, entry))
    assert _issue(hass, entry) is None  # set up before the automation existed

    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert _issue(hass, entry) is not None  # the start check, here at the reload

    with patch(
        "homeassistant.config.load_yaml_config_file", autospec=True,
        return_value={"automation": []},
    ):
        await hass.services.async_call("automation", "reload", blocking=True)
    await hass.async_block_till_done()
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert _issue(hass, entry) is None


async def test_removing_the_device_removes_its_entry(hass: HomeAssistant, setup_washdata_entry) -> None:
    entry = await setup_washdata_entry(power_sensor=POWER)
    await _automation_pressing(hass, _finish_entity(hass, entry))
    async_sync_force_stop_issue(hass, entry)
    assert _issue(hass, entry) is not None
    assert await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert _issue(hass, entry) is None


def test_the_repair_text_takes_every_placeholder() -> None:
    issue = json.loads(STRINGS.read_text(encoding="utf-8"))["issues"][FORCE_STOP_ISSUE]
    text = issue["title"] + issue["description"]
    for name in ("{device}", "{finish}", "{users}"):
        assert name in text


async def _device_action_pressing(hass: HomeAssistant, entity_id: str, alias: str) -> None:
    ent = er.async_get(hass).async_get(entity_id)
    assert ent is not None and ent.device_id
    assert await async_setup_component(hass, "automation", {"automation": [{
        "alias": alias,
        "triggers": [{"trigger": "event", "event_type": "abort_wash"}],
        "actions": [{
            "device_id": ent.device_id, "domain": "button",
            "entity_id": ent.id, "type": "press",
        }],
    }]})
    await hass.async_block_till_done()


async def test_a_device_action_pressing_it_is_listed(hass: HomeAssistant, setup_washdata_entry) -> None:
    """PR #558 review: the UI's device action ("Press Force End Cycle") is kept
    under the automation's devices, not its entities."""
    entry = await setup_washdata_entry(power_sensor=POWER)
    await _device_action_pressing(hass, _finish_entity(hass, entry), "Abort from the device page")
    assert async_sync_force_stop_issue(hass, entry) == ["Abort from the device page"]


async def test_a_device_action_on_another_button_is_not(hass: HomeAssistant, setup_washdata_entry) -> None:
    entry = await setup_washdata_entry(power_sensor=POWER)
    cancel = er.async_get(hass).async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_cancel_cycle")
    assert cancel is not None
    await _device_action_pressing(hass, cancel, "Cancel from the device page")
    assert async_sync_force_stop_issue(hass, entry) == []


async def _automations(hass: HomeAssistant, *configs: dict) -> None:
    assert await async_setup_component(hass, "automation", {"automation": list(configs)})
    await hass.async_block_till_done()


async def test_an_automation_watching_finish_is_not_listed(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    """PR #558 review round 8: a trigger on the button's state is not a press."""
    entry = await setup_washdata_entry(power_sensor=POWER)
    finish = _finish_entity(hass, entry)
    await _automations(hass, {
        "alias": "Log a finish",
        "triggers": [{"trigger": "state", "entity_id": finish}],
        "actions": [{"action": "logbook.log", "data": {"name": "x", "message": "y"}}],
    })
    assert async_sync_force_stop_issue(hass, entry) == []


@pytest.mark.parametrize("action", [
    {"action": "button.press", "target": {"entity_id": "FINISH"}},
    {"service": "button.press", "data": {"entity_id": ["FINISH"]}},
    {"action": "button.press", "entity_id": "FINISH"},
    # PR #558 review round 13: the legacy data_template form HA still accepts.
    {"service": "button.press", "data_template": {"entity_id": "FINISH"}},
    # PR #558 review round 17: a templated action, and the legacy service_template.
    {"action": "{{ 'button.press' }}", "target": {"entity_id": "FINISH"}},
    {"service_template": "button.press", "target": {"entity_id": "FINISH"}},
])
async def test_every_form_of_a_press_is_listed(
    hass: HomeAssistant, setup_washdata_entry, action: dict
) -> None:
    entry = await setup_washdata_entry(power_sensor=POWER)
    finish = _finish_entity(hass, entry)
    body = json.loads(json.dumps(action).replace("FINISH", finish))
    await _automations(hass, {
        "alias": "Abort the wash",
        "triggers": [{"trigger": "event", "event_type": "abort_wash"}],
        "actions": [body],
    })
    assert async_sync_force_stop_issue(hass, entry) == ["Abort the wash"]


def test_a_list_valued_entity_id_does_not_raise() -> None:
    """PR #558 review round 8: ``in`` on a set raised on a list (unhashable)."""
    from custom_components.ha_washdata.button import _presses  # noqa: PLC0415

    assert _presses({"domain": "button", "type": "press", "entity_id": ["a"]}, {"x"}) is False
