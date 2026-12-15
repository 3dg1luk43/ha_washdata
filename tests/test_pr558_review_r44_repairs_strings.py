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
"""PR #558 review round 44, Repairs and strings group (item 814).

The Force End Cycle Repairs scan (item 757) missed three presses HA runs: a
device named in the service data, a label on the button's area, and a direct
press inside a ``repeat``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers import label_registry as lr
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from custom_components.ha_washdata.button import async_sync_force_stop_issue
from custom_components.ha_washdata.const import DOMAIN, FORCE_STOP_ISSUE
from tests.test_pr558_review_r32 import _automations

POWER = "sensor.washer_power"


def _finish(hass: HomeAssistant, entry) -> er.RegistryEntry:
    entity_id = er.async_get(hass).async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end")
    reg = er.async_get(hass).async_get(entity_id) if entity_id else None
    assert reg is not None and reg.device_id
    return reg


# ── finding 1: a device under data / data_template ────────────────────────────


@pytest.mark.parametrize("key", ["data", "data_template"])
async def test_a_device_under_service_data_is_listed(
    hass: HomeAssistant, setup_washdata_entry, key: str
) -> None:
    """``button.press`` with the device under ``data`` (or the legacy
    ``data_template``): HA passes it to the button service as a device target,
    but the scan read a device only under ``target``."""
    entry = await setup_washdata_entry(power_sensor=POWER)
    reg = _finish(hass, entry)
    await _automations(hass, [{"action": "button.press", key: {"device_id": reg.device_id}}])
    assert async_sync_force_stop_issue(hass, entry) == ["A0"]


async def test_an_explicit_target_device_wins_over_service_data(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    """HA merges the target over the service data, so a target naming another
    device presses that device's buttons only."""
    entry = await setup_washdata_entry(power_sensor=POWER)
    reg = _finish(hass, entry)
    other = dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, identifiers={(DOMAIN, "other")}, name="Other"
    )
    await _automations(hass, [{
        "action": "button.press",
        "target": {"device_id": other.id},
        "data": {"device_id": reg.device_id},
    }])
    assert async_sync_force_stop_issue(hass, entry) == []


# ── finding 2: a label on the button's area ───────────────────────────────────


async def test_a_label_on_the_buttons_area_is_listed_and_followed(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """HA expands a label on an area to every button there: the scan read labels
    from the button and its device only. Labelling the area later raises the
    entry through the area-update listener."""
    entry = await setup_washdata_entry(power_sensor=POWER)
    reg = _finish(hass, entry)
    laundry = ar.async_get(hass).async_create("Laundry")
    dr.async_get(hass).async_update_device(reg.device_id, area_id=laundry.id)
    room = lr.async_get(hass).async_create("Utility room")
    await _automations(hass, [{"action": "button.press", "target": {"label_id": room.label_id}}])
    freezer.tick(5)  # the device move's own settled check runs first
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()
    issue = f"{FORCE_STOP_ISSUE}_{entry.entry_id}"
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue) is None

    ar.async_get(hass).async_update(laundry.id, labels={room.label_id})
    await hass.async_block_till_done()
    freezer.tick(5)
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue) is not None
    assert async_sync_force_stop_issue(hass, entry) == ["A0"]


async def test_a_label_on_another_area_is_not_listed(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    """The button has its own area: a label on its device's area does not reach
    it (HA expands an area through a device only to entities without one)."""
    entry = await setup_washdata_entry(power_sensor=POWER)
    reg = _finish(hass, entry)
    laundry = ar.async_get(hass).async_create("Laundry")
    garage = ar.async_get(hass).async_create("Garage")
    room = lr.async_get(hass).async_create("Utility room")
    ar.async_get(hass).async_update(laundry.id, labels={room.label_id})
    dr.async_get(hass).async_update_device(reg.device_id, area_id=laundry.id)
    er.async_get(hass).async_update_entity(reg.entity_id, area_id=garage.id)
    await _automations(hass, [{"action": "button.press", "target": {"label_id": room.label_id}}])
    assert async_sync_force_stop_issue(hass, entry) == []


# ── finding 3: a direct press inside a repeat ─────────────────────────────────


def _repeat(step: dict, **extra) -> dict:
    return {"repeat": {"count": 1, "sequence": [step], **extra}}


@pytest.mark.parametrize("form", ["entity", "device", "registry_id"])
async def test_a_direct_press_inside_a_repeat_is_listed(
    hass: HomeAssistant, setup_washdata_entry, form: str
) -> None:
    """HA's reference lookups do not read a ``repeat`` sequence, and the fallback
    scan matched only scopes, ``all`` and templates."""
    entry = await setup_washdata_entry(power_sensor=POWER)
    reg = _finish(hass, entry)
    step = {
        "entity": {"action": "button.press", "target": {"entity_id": reg.entity_id}},
        "device": {"action": "button.press", "target": {"device_id": reg.device_id}},
        "registry_id": {
            "device_id": reg.device_id, "domain": "button", "entity_id": reg.id, "type": "press",
        },
    }[form]
    await _automations(hass, [_repeat(step)])
    assert async_sync_force_stop_issue(hass, entry) == ["A0"]


async def test_a_repeat_that_only_watches_or_is_disabled_is_not_listed(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    entry = await setup_washdata_entry(power_sensor=POWER)
    reg = _finish(hass, entry)
    press = {"action": "button.press", "target": {"entity_id": reg.entity_id}}
    log = {"action": "logbook.log", "data": {"name": "x", "message": "y"}}
    watch = {"condition": "state", "entity_id": reg.entity_id, "state": "unknown"}
    await _automations(hass, [
        _repeat({**press, "enabled": False}),
        {"repeat": {"count": 1, "sequence": [press]}, "enabled": False},
        {"repeat": {"while": [watch], "sequence": [log]}},
    ])
    assert async_sync_force_stop_issue(hass, entry) == []


# ── findings 4-6: wording ─────────────────────────────────────────────────────

ROOT = Path(__file__).parents[1] / "custom_components" / "ha_washdata"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_cancel_text_does_not_promise_a_saved_record() -> None:
    """A short, low-energy run Cancel ends is discarded as a ghost
    (``ghost_rules.cycle_end_discard_with_gap``), so neither the Repairs text nor
    the panel's Cancel confirmation may promise a saved record."""
    issue = _json(ROOT / "strings.json")["issues"][FORCE_STOP_ISSUE]["description"]
    cancel = issue[issue.index("Cancel Cycle button"):].split(". ")[0]
    panel = _json(ROOT / "translations" / "panel" / "en.json")["modal"]["cancel_cycle_msg"]
    for text in (cancel, panel):
        assert "save" not in text.lower(), text


def test_max_reminders_help_counts_reminders() -> None:
    """The load keeps waiting past Maximum Reminders x Reminder Delay (one more
    interval, so the last reminder's Unloaded still works): the help counts
    reminders only, and keeps the meaning of 0."""
    doc = _json(ROOT / "translations" / "panel" / "en.json")["setting"][
        "notify_unload_max_reminders"]["doc"]
    assert "Reminder Delay" not in doc and "0 means no limit" in doc
    panel = (ROOT / "www" / "ha-washdata-panel.js").read_text(encoding="utf-8")
    assert f"doc: '{doc}'" in panel  # the fallback matches


def test_auto_label_confidence_range_is_the_sliders() -> None:
    """The service takes 0-1 (``_SERVICE_SCHEMAS``); 0.50-0.95 is the selector's."""
    import yaml  # noqa: PLC0415

    text = _json(ROOT / "strings.json")["services"]["auto_label_cycles"]["fields"][
        "confidence_threshold"]["description"]
    assert "slider" in text and "0-1" in text, text
    yml = yaml.safe_load((ROOT / "services.yaml").read_text(encoding="utf-8"))
    assert yml["auto_label_cycles"]["fields"]["confidence_threshold"]["description"] == text
