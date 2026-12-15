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
"""PR #558 review round 40 reproducers: the options form, the panel config saves,
the unload reminder switch in a Settings save and in a legacy import."""
from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

import pytest
from homeassistant.const import CONF_NAME
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.ha_washdata import frontend as wd_frontend
from custom_components.ha_washdata import ws_api
from custom_components.ha_washdata.const import (
    CONF_DEVICE_TYPE,
    CONF_MIN_POWER,
    CONF_NOTIFY_UNLOAD_DELAY_MINUTES,
    CONF_NOTIFY_UNLOAD_ENABLED,
    CONF_POWER_SENSOR,
    CONF_UNLOAD_TRACK_WITHOUT_DOOR,
    CONFIG_ENTRY_MINOR_VERSION,
    DOMAIN,
)


def _defaults(res: dict[str, Any]) -> dict[str, Any]:
    return {str(k): k.default() for k in res["data_schema"].schema}


# ── config_flow 390: the redisplay follows this submission's own outcome ─────────


async def test_a_refused_show_after_a_saved_hide_stays_on_the_form(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    """r40 config_flow: Hide was saved but failed to apply, so the sidebar was
    pending. Show then failed to reach the disk; the form read the old pending flag,
    showed Hide again, and submitting it retried Hide. Show stays on the form, and a
    Show that was saved but failed to apply shows as the saved choice."""
    entry = await setup_washdata_entry(options={CONF_MIN_POWER: 4.0})
    res = await hass.config_entries.options.async_init(entry.entry_id)
    assert _defaults(res)["show_in_sidebar"] is True
    form = {CONF_NAME: "Washer", CONF_DEVICE_TYPE: "washing_machine",
            CONF_POWER_SENSOR: "sensor.washer_power", CONF_MIN_POWER: 5.0}

    with patch.object(wd_frontend, "async_update_panel_sidebar", return_value=False):
        res = await hass.config_entries.options.async_configure(
            res["flow_id"], {**form, "show_in_sidebar": False})
    assert res["errors"] == {"base": "unknown"}
    assert ws_api.sidebar_apply_pending(hass) and ws_api.panel_in_sidebar(hass) is False
    assert _defaults(res)["show_in_sidebar"] is False  # the saved choice

    with patch.object(ws_api, "_save_panel_data", side_effect=OSError("disk full")):
        res = await hass.config_entries.options.async_configure(
            res["flow_id"], {**form, "show_in_sidebar": True})
    assert res["errors"] == {"base": "unknown"}
    assert ws_api.panel_in_sidebar(hass) is False  # not saved
    assert _defaults(res)["show_in_sidebar"] is True, "the refused Show stays"

    res = await hass.config_entries.options.async_configure(res["flow_id"], _defaults(res))
    assert res["type"] is FlowResultType.CREATE_ENTRY
    assert ws_api.panel_in_sidebar(hass) is True
    assert not ws_api.sidebar_apply_pending(hass)

    # Saved but not applied: the saved choice shows, and an unchanged submit retries it.
    res = await hass.config_entries.options.async_init(entry.entry_id)
    with patch.object(wd_frontend, "async_update_panel_sidebar", return_value=False):
        res = await hass.config_entries.options.async_configure(
            res["flow_id"], {**form, "show_in_sidebar": False})
    assert res["errors"] == {"base": "unknown"}
    assert _defaults(res)["show_in_sidebar"] is ws_api.panel_in_sidebar(hass) is False
    res = await hass.config_entries.options.async_configure(res["flow_id"], _defaults(res))
    assert res["type"] is FlowResultType.CREATE_ENTRY
    assert not ws_api.sidebar_apply_pending(hass)


# ── ws_api 1365: a refused sidebar choice is not written by another save ─────────


@pytest.mark.parametrize("command", ["set_user_prefs", "set_panel_config"])
async def test_a_concurrent_panel_save_does_not_persist_a_refused_sidebar_choice(
    hass: HomeAssistant, setup_washdata_entry, hass_admin_user, command: str
) -> None:
    """r40 ws_api: the disk refused Hide, and a preference save made while the
    sidebar save read its file back wrote the staged Hide. The form reported the
    error, yet the next load showed the panel hidden."""
    from types import SimpleNamespace  # noqa: PLC0415

    from homeassistant.helpers import storage  # noqa: PLC0415

    await setup_washdata_entry()
    assert ws_api.panel_in_sidebar(hass) is True
    real_save = ws_api._save_panel_data  # noqa: SLF001
    real_load = storage.Store.async_load
    calls = {"save": 0}
    sent: list[Any] = []
    conn = SimpleNamespace(
        user=hass_admin_user, send_result=lambda *a: sent.append(a),
        send_message=lambda *a: sent.append(a), send_error=lambda *a: sent.append(a),
    )
    other: list[asyncio.Task] = []

    async def save(h: HomeAssistant) -> None:
        calls["save"] += 1
        if calls["save"] == 1:
            return  # the sidebar's own write: HA's Store logs a full disk and returns
        await real_save(h)

    async def read_back(self):  # noqa: ANN001
        data = await real_load(self)  # still the old choice
        if not other:
            msg = ({"id": 7, "type": f"{DOMAIN}/set_user_prefs", "prefs": {"show_raw": True}}
                   if command == "set_user_prefs"
                   else {"id": 7, "type": f"{DOMAIN}/set_panel_config", "panel": {"poll_interval_s": 7}})
            handler = ws_api.ws_set_user_prefs if command == "set_user_prefs" else ws_api.ws_set_panel_config
            other.append(hass.async_create_task(handler.__wrapped__(hass, conn, msg)))
            for _ in range(10):
                await asyncio.sleep(0)
        return data

    with patch.object(ws_api, "_save_panel_data", side_effect=save), \
            patch.object(storage.Store, "async_load", read_back):
        assert await ws_api.async_set_panel_in_sidebar(hass, False) is False
        await other[0]
    assert sent, "the other save completed"
    stored = await storage.Store(hass, ws_api._PANEL_STORE_VERSION,  # noqa: SLF001
                                 ws_api._PANEL_STORE_FILE).async_load()  # noqa: SLF001
    assert stored["panel"]["show_in_sidebar"] is True, "the refused Hide reached the disk"
    assert ws_api.panel_in_sidebar(hass) is True


# ── ws_api 2922: the unload reminder switch is a Boolean ──────────────────────────


@pytest.mark.parametrize("bad", ["false", "true", 0, 1, "", [], {}])
async def test_a_non_boolean_unload_switch_is_refused(
    hass: HomeAssistant, setup_washdata_entry, hass_ws_client, bad: Any
) -> None:
    """r40 ws_api: "false" was saved as it came, and the manager's bool("false")
    turned the reminder on. A Boolean, null (a Revert of a never-saved switch) and
    the legacy zero delay sent alone still save."""
    entry = await setup_washdata_entry(options={CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 30})
    client = await hass_ws_client(hass)

    async def send(options: dict[str, Any]) -> dict[str, Any]:
        await client.send_json_auto_id({
            "type": f"{DOMAIN}/set_options", "entry_id": entry.entry_id, "options": options,
        })
        res = await client.receive_json()
        await hass.async_block_till_done()
        return res

    res = await send({CONF_NOTIFY_UNLOAD_ENABLED: bad})
    assert res["success"] is False, res
    assert CONF_NOTIFY_UNLOAD_ENABLED not in entry.options
    assert (await send({CONF_NOTIFY_UNLOAD_ENABLED: True}))["success"] is True
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is True
    assert (await send({CONF_NOTIFY_UNLOAD_ENABLED: False}))["success"] is True
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is False
    assert (await send({CONF_NOTIFY_UNLOAD_ENABLED: None}))["success"] is True
    assert CONF_NOTIFY_UNLOAD_ENABLED not in entry.options
    assert (await send({CONF_NOTIFY_UNLOAD_ENABLED: True}))["success"] is True
    assert (await send({CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 0}))["success"] is True
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is False


# ── __init__ 611: an explicit "no manual route" is no "reminder off" ──────────────


def _entry(hass: HomeAssistant, options: dict[str, Any]) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN, title="Washer", data={"name": "Washer"}, options=dict(options),
        version=3, minor_version=CONFIG_ENTRY_MINOR_VERSION,
    )
    entry.add_to_hass(hass)
    return entry


@pytest.mark.parametrize("manual", [False, None])
async def test_a_legacy_export_without_the_manual_route_keeps_a_standalone_reminder(
    hass: HomeAssistant, manual: bool | None
) -> None:
    """r40 __init__: an old export with a 20 min delay and
    ``unload_track_without_door: false`` turned off the target's standalone
    reminder; the same export without the flag left it on. On the source an
    explicit false still reminded through a door sensor."""
    entry = _entry(hass, {CONF_NOTIFY_UNLOAD_ENABLED: True})
    exported: dict[str, Any] = {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 20}
    if manual is not None:
        exported[CONF_UNLOAD_TRACK_WITHOUT_DOOR] = manual
    await ws_api.async_apply_imported_entry_options(
        hass, entry, {"entry_options": exported}, "import_config",
    )
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is True
    assert entry.options[CONF_NOTIFY_UNLOAD_DELAY_MINUTES] == 20
    assert CONF_UNLOAD_TRACK_WITHOUT_DOOR not in entry.options


async def test_a_legacy_export_with_a_zero_delay_still_turns_the_reminder_off(
    hass: HomeAssistant,
) -> None:
    entry = _entry(hass, {CONF_NOTIFY_UNLOAD_ENABLED: True, CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 30})
    await ws_api.async_apply_imported_entry_options(
        hass, entry,
        {"entry_options": {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 0, CONF_UNLOAD_TRACK_WITHOUT_DOOR: False}},
        "import_config",
    )
    assert entry.options[CONF_NOTIFY_UNLOAD_ENABLED] is False
    assert CONF_NOTIFY_UNLOAD_DELAY_MINUTES not in entry.options
