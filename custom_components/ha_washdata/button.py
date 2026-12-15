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
"""Button platform for WashData."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import voluptuous as vol
from homeassistant.components.button import ButtonEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EVENT_STATE_CHANGED
from homeassistant.core import CoreState, Event, HomeAssistant, callback
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.entity_component import DATA_INSTANCES
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.event import async_call_later
from homeassistant.helpers.start import async_at_started
from jinja2 import Environment
from jinja2 import nodes as jinja_nodes

from .const import DOMAIN, FORCE_STOP_ISSUE, STATE_RUNNING, STATE_STARTING, STATE_PAUSED, STATE_ENDING, SIGNAL_WASHER_UPDATE
from .manager import WashDataManager

_LOGGER = logging.getLogger(__name__)

#: Seconds without another script added or removed before the legacy-Finish check
#: runs again: a reload replaces every changed script, one after another.
_SCRIPT_CHANGE_SETTLE_S = 1.0


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the WashData button."""
    manager: WashDataManager = hass.data[DOMAIN][entry.entry_id]

    async_add_entities([
        WashDataTerminateButton(manager, entry),
        WashDataCancelCycleButton(manager, entry),
        WashDataPauseCycleButton(manager, entry),
        WashDataResumeCycleButton(manager, entry),
        WashDataRecordStartButton(manager, entry),
        WashDataRecordStopButton(manager, entry),
        WashDataMarkUnloadedButton(manager, entry),
    ])

    @callback
    def _check_force_stop_users(_hass: HomeAssistant) -> None:
        async_sync_force_stop_issue(hass, entry)

    # Once started, so the automations and scripts are loaded (item 757).
    entry.async_on_unload(async_at_started(hass, _check_force_stop_users))

    # Again after every automation or script reload, so an edit that moved the last
    # press to Cancel clears the entry without a restart (PR #558 review).
    # Automations announce a finished reload; scripts do not, but a reload
    # replaces each script whose config changed (and removes a deleted one), so
    # the check follows those entity changes, settled for a moment: a slow reload
    # is read once it is done, not at a fixed time after its call.
    @callback
    def _on_automations_reloaded(_event: Event) -> None:
        if hass.is_running:
            async_sync_force_stop_issue(hass, entry)

    entry.async_on_unload(hass.bus.async_listen("automation_reloaded", _on_automations_reloaded))

    script_check: list[Any] = []

    @callback
    def _script_added_or_removed(event_data: Any) -> bool:
        return str(event_data.get("entity_id") or "").startswith("script.") and (
            event_data.get("old_state") is None or event_data.get("new_state") is None
        )

    @callback
    def _check_after_script_change(_now: Any) -> None:
        script_check.clear()
        # Running, not starting: the start check reads them all once loaded.
        if hass.state is CoreState.running:
            async_sync_force_stop_issue(hass, entry)

    @callback
    def _on_script_change(_event: Event) -> None:
        for cancel in script_check:
            cancel()
        script_check[:] = [
            async_call_later(hass, _SCRIPT_CHANGE_SETTLE_S, _check_after_script_change)
        ]

    entry.async_on_unload(hass.bus.async_listen(
        EVENT_STATE_CHANGED, _on_script_change, event_filter=_script_added_or_removed
    ))

    @callback
    def _press_scope_changed(event_data: Any) -> bool:
        # A registry edit moving Finish (or its device) into or out of an area or
        # label a press targets fires no reload (PR #558 review): the same settled
        # check runs.
        if event_data.get("action") != "update":
            return False
        if not {"area_id", "labels"} & set(event_data.get("changes") or {}):
            return False
        registry = er.async_get(hass)
        finish = registry.async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end")
        if not finish:
            return False
        if "entity_id" in event_data:
            return event_data.get("entity_id") == finish
        reg = registry.async_get(finish)
        return reg is not None and reg.device_id is not None and (
            event_data.get("device_id") == reg.device_id
        )

    for event_type in (dr.EVENT_DEVICE_REGISTRY_UPDATED, er.EVENT_ENTITY_REGISTRY_UPDATED):
        entry.async_on_unload(hass.bus.async_listen(
            event_type, _on_script_change, event_filter=_press_scope_changed
        ))

    @callback
    def _press_area_changed(event_data: Any) -> bool:
        # Finish's area moved to another floor or had its labels changed (PR #558
        # review): a floor or label press reads the area's, so the same settled
        # check runs.
        if event_data.get("action") != "update":
            return False
        registry = er.async_get(hass)
        finish = registry.async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end")
        reg = registry.async_get(finish) if finish else None
        return reg is not None and event_data.get("area_id") in _press_scope(hass, reg)["area_id"]

    entry.async_on_unload(hass.bus.async_listen(
        ar.EVENT_AREA_REGISTRY_UPDATED, _on_script_change, event_filter=_press_area_changed
    ))

    @callback
    def _cancel_script_check() -> None:
        for cancel in script_check:
            cancel()
        script_check.clear()

    entry.async_on_unload(_cancel_script_check)


@callback
def async_sync_force_stop_issue(hass: HomeAssistant, entry: ConfigEntry) -> list[str]:
    """Item 757: list the automations and scripts that press Force End Cycle.

    Since 0.6.3 that button means Finish (item 753), so one that pressed it to
    abort a program now saves a finished run and sends the finish notification.
    Raises a Repairs entry naming them, or clears it when none does; returns the
    names. Reads the automation and script configs, so it runs once started.
    """
    issue_id = f"{FORCE_STOP_ISSUE}_{entry.entry_id}"
    registry = er.async_get(hass)
    finish = registry.async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end")
    reg = registry.async_get(finish) if finish else None
    users: list[str] = []
    if finish and "automation" in hass.config.components:
        from homeassistant.components.automation import (  # noqa: PLC0415
            automations_with_device,
            automations_with_entity,
        )

        users += _action_users(
            hass, "automation", automations_with_entity(hass, finish), reg, finish
        )
        if reg is not None and reg.device_id:
            users += _device_action_users(
                hass, "automation", automations_with_device(hass, reg.device_id), reg
            )
    if finish and "script" in hass.config.components:
        from homeassistant.components.script import (  # noqa: PLC0415
            scripts_with_device,
            scripts_with_entity,
        )

        users += _action_users(hass, "script", scripts_with_entity(hass, finish), reg, finish)
        if reg is not None and reg.device_id:
            users += _device_action_users(
                hass, "script", scripts_with_device(hass, reg.device_id), reg
            )
    if finish and reg is not None:
        users += _scoped_or_template_users(hass, reg, finish, set(users))
    if not finish or not users:
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return []
    names = sorted({(state.name if (state := hass.states.get(e)) else e) for e in users})
    ir.async_create_issue(
        hass, DOMAIN, issue_id,
        is_fixable=False,
        is_persistent=False,
        severity=ir.IssueSeverity.WARNING,
        translation_key=FORCE_STOP_ISSUE,
        translation_placeholders={"device": entry.title, "finish": finish, "users": ", ".join(names)},
    )
    # A count, not the names: a friendly name can name a household member, and
    # Repairs lists them (PR #558 review).
    _LOGGER.warning(
        "%s: Force End Cycle now means Finish (0.6.3); pressed by %d automation(s) "
        "or script(s). One that aborts a program should press Cancel Cycle instead "
        "(see Repairs)",
        entry.title, len(names),
    )
    return names


def _targets(
    value: Any, ids: set[str], *, csv: bool = False, templates: bool = True
) -> bool:
    """Whether an ``entity_id`` / ``device_id`` value names one of ``ids``: a
    string, a list, or a template (counted, so a real press is never missed;
    ``templates=False`` counts none). ``csv``: an ``entity_id``, which HA also
    takes as one comma-separated string (``cv.ensure_list_csv``) (PR #558 review)."""
    values = value if isinstance(value, list) else [value]
    return any(
        isinstance(v, str) and (
            v in ids or (templates and ("{{" in v or "{%" in v))
            or (csv and any(part.strip() in ids for part in v.split(",")))
        )
        for v in values
    )


_TEMPLATE_RESULTS_MAX = 64
# Parses an action template's syntax only: nothing is compiled or rendered.
_JINJA = Environment()


def _literal_results(node: Any) -> set[str] | None:
    """The strings a template piece renders to when it is built only of text,
    string literals and ``if``/``else``; None when anything else decides it."""
    if isinstance(node, jinja_nodes.TemplateData):
        return {node.data}
    if isinstance(node, jinja_nodes.Const) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, jinja_nodes.CondExpr):
        first = _literal_results(node.expr1)
        second = {""} if node.expr2 is None else _literal_results(node.expr2)
        return None if first is None or second is None else first | second
    return None


def _may_press(act: Any) -> bool:
    """Whether an action name can be ``button.press``: the name, or a template
    that can render to it. One built only of literals and ``if``/``else``
    (``{{ 'light.turn_on' }}``, ``light.turn_{{ 'on' if x else 'off' }}``) renders
    to one of them, so only those are read (PR #558 review); any other template
    is counted, never rendered here, so a real press is not missed."""
    if act == "button.press":
        return True
    # HA's own template test: ``{#`` (a comment) makes a template too, and
    # ``button.{# note #}press`` renders to the press (PR #558 review).
    if not isinstance(act, str) or not any(d in act for d in ("{{", "{%", "{#")):
        return False
    try:
        body = _JINJA.parse(act).body
    except Exception:  # noqa: BLE001 - unreadable: counted
        return True
    results = {""}
    for output in body:
        if not isinstance(output, jinja_nodes.Output):
            return True
        for node in output.nodes:
            part = _literal_results(node)
            if part is None:
                return True
            results = {r + p for r in results for p in part}
            if len(results) > _TEMPLATE_RESULTS_MAX:
                return True
    return "button.press" in {r.strip() for r in results}


def _disabled(step: dict[str, Any]) -> bool:
    """Whether HA skips this step, and every step nested in it: ``enabled`` reads
    false as ``cv.boolean`` reads it. A templated one is decided when it runs, so
    it is counted, never rendered here (PR #558 review)."""
    if "enabled" not in step:
        return False
    try:
        return not cv.boolean(step["enabled"])
    except vol.Invalid:
        return False


def _presses(
    config: Any, ids: set[str], device_id: str | None = None, *, templates: bool = True
) -> bool:
    """Whether a raw automation or script config presses the button: a device
    action (``ids``: its registry id, which the UI writes, or its entity id) or
    a ``button.press`` action naming it or its device. A trigger or condition on
    its state only watches it (PR #558 review). ``templates=False``: a templated
    target counts only where the scoped scan reads it (naming the button)."""
    if isinstance(config, dict):
        if _disabled(config):
            return False
        if (
            config.get("domain") == "button"
            and config.get("type") == "press"
            and isinstance(config.get("entity_id"), str)
            and config.get("entity_id") in ids
        ):
            return True
        act = config.get("action") or config.get("service") or config.get("service_template")
        # A templated action naming the button is counted, as a templated target
        # is (PR #558 review): never rendered here, so a real press is not missed.
        if _may_press(act):
            target = config.get("target") if isinstance(config.get("target"), dict) else {}
            data = config.get("data") if isinstance(config.get("data"), dict) else {}
            # The legacy ``data_template`` key HA still accepts (PR #558 review).
            legacy = (
                config.get("data_template")
                if isinstance(config.get("data_template"), dict) else {}
            )
            if any(
                _targets(src.get("entity_id"), ids, csv=True, templates=templates)
                for src in (config, target, data, legacy)
            ):
                return True
            # A template as the whole target, as a templated entity_id (PR #558 review).
            if isinstance(config.get("target"), str) and _targets(
                config["target"], ids, templates=templates
            ):
                return True
            # HA merges the target over the service data (``data_template`` over
            # ``data``), so a device there presses too unless the target names
            # one (PR #558 review).
            device = next(
                (src["device_id"] for src in (target, legacy, data) if "device_id" in src), None
            )
            if device_id and _targets(device, {device_id}, templates=templates):
                return True
        # Only action steps press, as in the scoped scan: an event's data, a
        # trigger, a condition or variables shaped like a press are not one (PR
        # #558 review).
        return any(
            _presses(v, ids, device_id, templates=templates)
            for k, v in config.items() if k not in _NOT_ACTION_KEYS
        )
    if isinstance(config, list):
        return any(_presses(v, ids, device_id, templates=templates) for v in config)
    return False


def _press_scope(hass: HomeAssistant, reg: er.RegistryEntry) -> dict[str, set[str]]:
    """The area, floor and labels a ``button.press`` target can reach the button
    by: HA expands them to every button there when the action runs."""
    device = dr.async_get(hass).async_get(reg.device_id) if reg.device_id else None
    area_id = reg.area_id or (device.area_id if device is not None else None)
    area = ar.async_get(hass).async_get_area(area_id) if area_id else None
    labels = set(reg.labels) | (set(device.labels) if device is not None else set())
    # A label on that area reaches every button in it too (PR #558 review).
    labels |= set(area.labels) if area is not None else set()
    return {
        "area_id": {area_id} if area_id else set(),
        "floor_id": {area.floor_id} if area is not None and area.floor_id else set(),
        "label_id": labels,
    }


def _names_one(value: Any, ids: set[str]) -> bool:
    values = value if isinstance(value, list) else [value]
    return any(isinstance(v, str) and v in ids for v in values)


def _template_names(value: Any, needles: set[str]) -> bool:
    """A template naming one of ``needles`` in its text (it is never rendered)."""
    values = value if isinstance(value, list) else [value]
    return any(
        isinstance(v, str) and ("{{" in v or "{%" in v) and any(n in v for n in needles)
        for v in values
    )


def _presses_by_scope(config: Any, scope: dict[str, set[str]], needles: set[str]) -> bool:
    """Whether a raw config presses the button without naming it statically: a
    ``button.press`` on its area, floor or label, or a template naming the button
    or its device (PR #558 review)."""
    if isinstance(config, dict):
        if _disabled(config):
            return False
        act = config.get("action") or config.get("service") or config.get("service_template")
        if _may_press(act):
            target = config.get("target") if isinstance(config.get("target"), dict) else {}
            data = config.get("data") if isinstance(config.get("data"), dict) else {}
            legacy = (
                config.get("data_template")
                if isinstance(config.get("data_template"), dict) else {}
            )
            srcs = (config, target, data, legacy)
            if any(_names_one(src.get(k), ids) for src in srcs for k, ids in scope.items()):
                return True
            # ``entity_id: all`` presses every button, this one included (PR #558
            # review); only in an action, never a trigger or condition. A
            # templated action that can press counts, as above (PR #558 review).
            if any(
                _names_one(src.get("entity_id"), {"all"}) for src in srcs
            ):
                return True
            if any(
                _template_names(src.get(k), needles)
                for src in srcs for k in ("entity_id", "device_id")
            ):
                return True
            # A template as the whole target, read as one naming it (PR #558 review).
            if _template_names(config.get("target"), needles):
                return True
        # Only action steps press: a trigger's or an event's data, a condition or
        # variables shaped like a press are not one (PR #558 review).
        return any(
            _presses_by_scope(v, scope, needles)
            for k, v in config.items() if k not in _NOT_ACTION_KEYS
        )
    if isinstance(config, list):
        return any(_presses_by_scope(v, scope, needles) for v in config)
    return False


# Keys of an automation or script config whose values are never action steps.
_NOT_ACTION_KEYS = frozenset({
    "trigger", "triggers", "condition", "conditions", "if", "while", "until",
    "event_data", "event_data_template", "variables", "data", "data_template",
    "target", "fields",
    # A repeat's items are data it iterates; its ``sequence`` is still read (PR
    # #558 review).
    "for_each",
})


def _scoped_or_template_users(
    hass: HomeAssistant, reg: er.RegistryEntry, finish: str, seen: set[str]
) -> list[str]:
    """The automations and scripts that press the button through its area, floor or
    label, a template naming it, or a direct target HA's reference lookups do not
    read (a ``repeat`` sequence): they list none of these, so every loaded one is
    read (once started, a few dozen configs) (PR #558 review)."""
    scope = _press_scope(hass, reg)
    needles = {finish, reg.id, *((reg.device_id,) if reg.device_id else ())}
    ids = {finish, reg.id}
    out: list[str] = []
    for domain in ("automation", "script"):
        component = (
            hass.data.get(DATA_INSTANCES, {}).get(domain)
            if domain in hass.config.components else None
        )
        for entity in list(getattr(component, "entities", None) or []):
            entity_id = getattr(entity, "entity_id", None)
            if not entity_id or entity_id in seen or entity_id in out:
                continue
            config = getattr(entity, "raw_config", None)
            if _presses_by_scope(config, scope, needles) or _presses(
                config, ids, reg.device_id, templates=False
            ):
                out.append(entity_id)
    return out


def _action_users(
    hass: HomeAssistant, domain: str, candidates: list[str], reg: er.RegistryEntry | None,
    entity_id: str,
) -> list[str]:
    """The automations or scripts among ``candidates`` (those referencing the
    button) that press it, not ones that only watch it. One whose config cannot
    be read is kept: a real press is never missed."""
    component = hass.data.get(DATA_INSTANCES, {}).get(domain)
    ids = {entity_id, *((reg.id,) if reg is not None else ())}
    device_id = reg.device_id if reg is not None else None
    out: list[str] = []
    for candidate in candidates:
        entity = component.get_entity(candidate) if component is not None else None
        config = getattr(entity, "raw_config", None) if entity is not None else None
        if config is None or _presses(config, ids, device_id):
            out.append(candidate)
    return out


def _device_action_users(
    hass: HomeAssistant, domain: str, candidates: list[str], reg: er.RegistryEntry
) -> list[str]:
    """The automations or scripts among ``candidates`` (those referencing the
    device) whose device action presses this button: a device action is recorded
    under the device, not the entity, and the device has other buttons too."""
    component = hass.data.get(DATA_INSTANCES, {}).get(domain)
    ids = {reg.id, reg.entity_id}
    out: list[str] = []
    for entity_id in candidates:
        entity = component.get_entity(entity_id) if component is not None else None
        if entity is not None and _presses(
            getattr(entity, "raw_config", None), ids, reg.device_id
        ):
            out.append(entity_id)
    return out


class WashDataTerminateButton(ButtonEntity):
    """Finish: the cycle ended and WashData missed it (register item 753).

    Formerly Force End Cycle: the unique id and translation key are kept, so
    existing entity ids and automations keep working.
    """

    _attr_should_poll = False  # state is pushed; nothing to poll (PERF-02)

    _attr_has_entity_name = True
    _attr_translation_key = "force_end_cycle"
    _attr_icon = "mdi:flag-checkered"

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the button."""
        self._manager = manager
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_force_end"
        self._attr_device_info = {
            "identifiers": {(DOMAIN, entry.entry_id)},
            "name": entry.title,
            "manufacturer": "WashData",
        }

    def press(self) -> None:
        """Handle the button press."""
        raise NotImplementedError()

    async def async_press(self) -> None:
        """Handle the button press."""
        # Before any await, so a Cancel pressed by the same call sees it.
        context_id = self._context.id if self._context else None
        self._manager.note_finish_press(context_id)
        try:
            await self._manager.async_terminate_cycle()
        finally:
            self._manager.finish_press_done(context_id)


class WashDataCancelCycleButton(ButtonEntity):
    """Cancel: the cycle was stopped early, stored interrupted (register item 753)."""

    _attr_should_poll = False  # state is pushed; nothing to poll (PERF-02)

    _attr_has_entity_name = True
    _attr_translation_key = "cancel_cycle"
    _attr_icon = "mdi:cancel"

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the button."""
        self._manager = manager
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_cancel_cycle"
        self._attr_device_info = {
            "identifiers": {(DOMAIN, entry.entry_id)},
            "name": entry.title,
            "manufacturer": "WashData",
        }

    def press(self) -> None:
        """Handle the button press."""
        raise NotImplementedError()

    async def async_press(self) -> None:
        """Handle the button press.

        A ``button.press`` aimed at the device presses Finish and Cancel together,
        in an order that varies between restarts. One turn of the loop lets a
        Finish of the same call note itself first, and the finished run wins
        (PR #558 review). Only a Finish of this press counts: an automation's
        later Cancel shares the context of its earlier Finish.
        """
        context_id = self._context.id if self._context else None
        since = self._manager.finish_press_mark()
        await asyncio.sleep(0)
        if self._manager.finish_pressed_in(context_id, since):
            return
        await self._manager.async_cancel_cycle()


class WashDataPauseCycleButton(ButtonEntity):
    """Button to pause the current cycle (user-triggered)."""

    _attr_should_poll = False  # state is pushed; nothing to poll (PERF-02)

    _attr_has_entity_name = True
    _attr_translation_key = "pause_cycle"
    _attr_icon = "mdi:pause-circle-outline"

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the button."""
        self._manager = manager
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_pause_cycle"
        self._attr_device_info = {
            "identifiers": {(DOMAIN, entry.entry_id)},
            "name": entry.title,
            "manufacturer": "WashData",
        }

    async def async_added_to_hass(self) -> None:
        """Register callbacks."""
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass,
                SIGNAL_WASHER_UPDATE.format(self._entry.entry_id),
                self._update_callback,
            )
        )

    @callback
    def _update_callback(self) -> None:
        self.async_write_ha_state()

    @property
    def available(self) -> bool:
        """Only available when a cycle is active and not already user-paused. The
        detector's own state too, as the press checks it: an ended run waiting for
        its label shows as ending (item 725, PR #558 review)."""
        live = (STATE_RUNNING, STATE_STARTING, STATE_PAUSED, STATE_ENDING)
        return (
            self._manager.check_state() in live
            and self._manager.detector.state in live
            and not self._manager.is_user_paused
        )

    async def async_press(self) -> None:
        """Handle the button press."""
        await self._manager.async_pause_cycle()


class WashDataResumeCycleButton(ButtonEntity):
    """Button to resume a user-paused cycle."""

    _attr_should_poll = False  # state is pushed; nothing to poll (PERF-02)

    _attr_has_entity_name = True
    _attr_translation_key = "resume_cycle"
    _attr_icon = "mdi:play-circle-outline"

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the button."""
        self._manager = manager
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_resume_cycle"
        self._attr_device_info = {
            "identifiers": {(DOMAIN, entry.entry_id)},
            "name": entry.title,
            "manufacturer": "WashData",
        }

    async def async_added_to_hass(self) -> None:
        """Register callbacks."""
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass,
                SIGNAL_WASHER_UPDATE.format(self._entry.entry_id),
                self._update_callback,
            )
        )

    @callback
    def _update_callback(self) -> None:
        self.async_write_ha_state()

    @property
    def available(self) -> bool:
        """Only available when the cycle is user-paused."""
        return self._manager.is_user_paused

    async def async_press(self) -> None:
        """Handle the button press."""
        await self._manager.async_resume_cycle()


class WashDataRecordStartButton(ButtonEntity):
    """Button to start manually recording a clean cycle."""

    _attr_should_poll = False  # state is pushed; nothing to poll (PERF-02)

    _attr_has_entity_name = True
    _attr_translation_key = "record_start"
    _attr_icon = "mdi:record-circle-outline"

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the button."""
        self._manager = manager
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_record_start"
        self._attr_device_info = {
            "identifiers": {(DOMAIN, entry.entry_id)},
            "name": entry.title,
            "manufacturer": "WashData",
        }

    async def async_added_to_hass(self) -> None:
        """Register callbacks."""
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass,
                SIGNAL_WASHER_UPDATE.format(self._entry.entry_id),
                self._update_callback,
            )
        )

    @callback
    def _update_callback(self) -> None:
        self.async_write_ha_state()

    @property
    def available(self) -> bool:
        """Only available when not already recording and no active cycle is running."""
        return (
            not self._manager.recorder.is_recording
            # The state entities show, so a hidden standby re-probe (item 501)
            # does not toggle availability on every reading. Idle (#452) is a
            # switched-on appliance between cycles: recording starts from there too.
            and self._manager.detector.exposed_state in ("off", "idle")
        )

    async def async_press(self) -> None:
        """Handle the button press."""
        await self._manager.async_start_recording()


class WashDataRecordStopButton(ButtonEntity):
    """Button to stop manual recording."""

    _attr_should_poll = False  # state is pushed; nothing to poll (PERF-02)

    _attr_has_entity_name = True
    _attr_translation_key = "record_stop"
    _attr_icon = "mdi:stop-circle"

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the button."""
        self._manager = manager
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_record_stop"
        self._attr_device_info = {
            "identifiers": {(DOMAIN, entry.entry_id)},
            "name": entry.title,
            "manufacturer": "WashData",
        }

    async def async_added_to_hass(self) -> None:
        """Register callbacks."""
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass,
                SIGNAL_WASHER_UPDATE.format(self._entry.entry_id),
                self._update_callback,
            )
        )

    @callback
    def _update_callback(self) -> None:
        self.async_write_ha_state()

    @property
    def available(self) -> bool:
        """Only available while a recording is active."""
        return self._manager.recorder.is_recording

    async def async_press(self) -> None:
        """Handle the button press."""
        await self._manager.async_stop_recording()

class WashDataMarkUnloadedButton(ButtonEntity):
    """Button to confirm the load has been taken out (#451).

    The automation-facing half of unload confirmation: a physical button, an NFC
    tag or any other automation can press this instead of the door sensor WashData
    would otherwise need. Available only while the machine is in the Clean state
    (cycle finished, load still inside) - there is nothing to confirm otherwise,
    and Home Assistant skips an unavailable entity in a service call, so an
    automation that presses it unconditionally is a harmless no-op.
    """
    _attr_should_poll = False  # state is pushed; nothing to poll (PERF-02)

    _attr_has_entity_name = True
    _attr_translation_key = "mark_unloaded"
    _attr_icon = "mdi:basket-check-outline"

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the button."""
        self._manager = manager
        self._entry = entry
        self._attr_unique_id = f"{entry.entry_id}_mark_unloaded"
        self._attr_device_info = {
            "identifiers": {(DOMAIN, entry.entry_id)},
            "name": entry.title,
            "manufacturer": "WashData",
        }

    async def async_added_to_hass(self) -> None:
        """Register callbacks."""
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass,
                SIGNAL_WASHER_UPDATE.format(self._entry.entry_id),
                self._update_callback,
            )
        )

    @callback
    def _update_callback(self) -> None:
        self.async_write_ha_state()

    @property
    def available(self) -> bool:
        """Only available while the finished load is still waiting to be taken out."""
        return self._manager.is_clean_state

    async def async_press(self) -> None:
        """Handle the button press."""
        self._manager.mark_unloaded("mark unloaded button", how="button")
