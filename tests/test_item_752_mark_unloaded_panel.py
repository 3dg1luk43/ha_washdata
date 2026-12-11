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
"""Register item 752: the panel can mark the load unloaded.

The Mark Unloaded button entity and service existed, but the panel had no way to
confirm the unload: ``get_devices`` says when a load waits and
``ha_washdata/mark_unloaded`` clears it like every other confirmation route.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from custom_components.ha_washdata import ws_api
from custom_components.ha_washdata.const import DOMAIN


def _device(hass: HomeAssistant, entry_id: str) -> dict:
    conn = MagicMock()
    ws_api.ws_get_devices(hass, conn, {"id": 1, "type": "ha_washdata/get_devices"})
    devices = conn.send_result.call_args[0][1]["devices"]
    return next(d for d in devices if d["entry_id"] == entry_id)


def _wait_for_unload(manager) -> None:
    manager._is_clean_state = True  # noqa: SLF001
    manager._clean_state_start = dt_util.utcnow()  # noqa: SLF001


async def test_the_device_says_when_a_load_waits(hass: HomeAssistant, setup_washdata_entry) -> None:
    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    assert _device(hass, entry.entry_id)["unload_pending"] is False
    _wait_for_unload(manager)
    assert _device(hass, entry.entry_id)["unload_pending"] is True


async def test_the_mark_unloaded_ws_command(
    hass: HomeAssistant, setup_washdata_entry, hass_ws_client
) -> None:
    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    _wait_for_unload(manager)
    client = await hass_ws_client(hass)
    with patch.object(manager, "_fire_device_trigger", wraps=manager._fire_device_trigger) as fire:  # noqa: SLF001
        await client.send_json_auto_id({"type": f"{DOMAIN}/mark_unloaded", "entry_id": entry.entry_id})
        res = await client.receive_json()
        assert res["success"] is True and res["result"]["ok"] is True
        await hass.async_block_till_done()
    assert manager.is_clean_state is False
    # Automations see where the confirmation came from.
    assert fire.call_args.kwargs["how"] == "panel"
    await client.send_json_auto_id({"type": f"{DOMAIN}/mark_unloaded", "entry_id": entry.entry_id})
    res = await client.receive_json()
    assert res["success"] is True and res["result"]["ok"] is False  # nothing left waiting
