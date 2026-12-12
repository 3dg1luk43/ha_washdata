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
"""#547: WashData can be hidden from the sidebar without a way to lose the panel.

One setting for all WashData devices, in the options flow of any of them (never in
the panel itself), default on. Hidden, the panel has no sidebar entry but keeps its
route, every WashData device page links to it, and the same options form turns it
back on.
"""
from __future__ import annotations

from typing import Any

from homeassistant.components.frontend import DATA_PANELS
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import device_registry as dr

from custom_components.ha_washdata.const import DOMAIN
from custom_components.ha_washdata.frontend import PANEL_URL_PATH
from custom_components.ha_washdata.ws_api import panel_in_sidebar


def _panel(hass: Any) -> Any:
    return hass.data[DATA_PANELS][PANEL_URL_PATH]


async def _options(hass: Any, entry: Any, **changes: Any) -> Any:
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert result["type"] is FlowResultType.FORM
    defaults = {
        k.schema: (k.default() if callable(k.default) else k.default)
        for k in result["data_schema"].schema
        if hasattr(k, "default")
    }
    return await hass.config_entries.options.async_configure(
        result["flow_id"], {**defaults, **changes}
    )


async def test_a_new_installation_shows_the_panel(hass: Any, setup_washdata_entry: Any) -> None:
    await setup_washdata_entry()
    assert panel_in_sidebar(hass) is True
    assert _panel(hass).sidebar_title == "WashData"
    assert _panel(hass).sidebar_icon == "mdi:washing-machine"


async def test_hiding_keeps_the_route_and_the_title(hass: Any, setup_washdata_entry: Any) -> None:
    entry = await setup_washdata_entry()
    result = await _options(hass, entry, show_in_sidebar=False)
    assert result["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    panel = _panel(hass)
    # No sidebar entry at all: a hidden-by-default panel still shows to anyone whose
    # saved sidebar order lists it. The route stays.
    assert panel.sidebar_title is None
    assert panel.frontend_url_path == PANEL_URL_PATH
    assert "show_in_sidebar" not in entry.options  # global, not this entry's


async def test_any_device_turns_it_back_on(hass: Any, setup_washdata_entry: Any) -> None:
    first = await setup_washdata_entry("Washer", power_sensor="sensor.washer_power")
    second = await setup_washdata_entry("Dryer", power_sensor="sensor.dryer_power")
    await _options(hass, first, show_in_sidebar=False)
    await hass.async_block_till_done()
    result = await hass.config_entries.options.async_init(second.entry_id)
    shown_default = next(
        k.default() for k in result["data_schema"].schema if getattr(k, "schema", None) == "show_in_sidebar"
    )
    assert shown_default is False  # the form shows the global state
    hass.config_entries.options.async_abort(result["flow_id"])
    await _options(hass, second, show_in_sidebar=True)
    await hass.async_block_till_done()
    assert _panel(hass).sidebar_title == "WashData"


async def test_the_choice_survives_a_restart_of_the_panel(hass: Any, setup_washdata_entry: Any) -> None:
    from custom_components.ha_washdata import ws_api

    entry = await setup_washdata_entry()
    await _options(hass, entry, show_in_sidebar=False)
    await hass.async_block_till_done()
    stored = await ws_api.Store(hass, ws_api._PANEL_STORE_VERSION, ws_api._PANEL_STORE_FILE).async_load()  # noqa: SLF001
    assert stored["panel"]["show_in_sidebar"] is False


async def test_the_device_page_links_to_the_panel(hass: Any, setup_washdata_entry: Any) -> None:
    entry = await setup_washdata_entry()
    device = dr.async_get(hass).async_get_device(identifiers={(DOMAIN, entry.entry_id)})
    assert device is not None
    assert device.configuration_url == f"homeassistant://ha-washdata?device={entry.entry_id}"


async def test_submitting_the_same_choice_retries_a_failed_apply(
    hass: Any, setup_washdata_entry: Any
) -> None:
    """PR #558 review round 9: the choice is kept in memory before the write and the
    re-registration; when either failed, the same choice submitted again was skipped
    as unchanged, so the form could not retry it."""
    from unittest.mock import patch

    entry = await setup_washdata_entry()
    with patch(
        "custom_components.ha_washdata.frontend.async_update_panel_sidebar", return_value=False
    ):
        await _options(hass, entry, show_in_sidebar=False)
        await hass.async_block_till_done()
    assert _panel(hass).sidebar_title == "WashData"  # the apply failed
    await _options(hass, entry, show_in_sidebar=False)
    await hass.async_block_till_done()
    assert _panel(hass).sidebar_title is None


async def test_a_failed_sidebar_change_is_reported_on_the_form(
    hass: Any, setup_washdata_entry: Any
) -> None:
    """PR #558 review round 10: a re-registration that failed returned False, which
    was discarded, and the form completed as if the sidebar had changed."""
    from unittest.mock import patch

    entry = await setup_washdata_entry()
    with patch(
        "custom_components.ha_washdata.frontend.async_update_panel_sidebar", return_value=False
    ):
        result = await _options(hass, entry, show_in_sidebar=False)
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "unknown"}
    assert panel_in_sidebar(hass) is False  # kept for the retry


async def test_no_registered_panel_applies_the_choice_later(
    hass: Any, setup_washdata_entry: Any
) -> None:
    from unittest.mock import patch

    entry = await setup_washdata_entry()
    with patch(
        "custom_components.ha_washdata.frontend.async_update_panel_sidebar", return_value=None
    ):
        result = await _options(hass, entry, show_in_sidebar=False)
    assert result["type"] is FlowResultType.CREATE_ENTRY


async def test_a_slow_panel_config_load_keeps_the_holder_a_faster_one_published(hass) -> None:
    """PR #558 review round 18: two loads overlap at startup (panel registration
    and the options flow); the slower one replaced the holder the faster one had
    published, reverting a Hide submitted in between."""
    import asyncio
    from unittest.mock import patch

    from custom_components.ha_washdata import ws_api

    gate = asyncio.Event()
    calls = 0

    async def _load(self):  # noqa: ANN001
        nonlocal calls
        calls += 1
        if calls == 1:
            await gate.wait()
        return {"panel": {}}

    with patch.object(ws_api.Store, "async_load", _load):
        slow = hass.async_create_task(ws_api.async_load_panel_config(hass))
        await asyncio.sleep(0)
        await ws_api.async_load_panel_config(hass)
        holder = hass.data[ws_api._PANEL_DATA_KEY]
        holder["data"]["panel"]["hidden_marker"] = True  # the submission's write
        gate.set()
        await slow
    assert hass.data[ws_api._PANEL_DATA_KEY] is holder
