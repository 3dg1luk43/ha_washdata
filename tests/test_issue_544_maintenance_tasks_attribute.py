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
"""#544: the maintenance-due sensor lists every reminder, for the card's Maintenance layout."""
from __future__ import annotations

from typing import Any

from custom_components.ha_washdata.const import DOMAIN
from tests.test_discussion_461_maintenance_tasks import _due_entity, _send


async def test_every_reminder_with_its_progress(
    hass: Any, setup_washdata_entry: Any, hass_ws_client: Any
) -> None:
    entry = await setup_washdata_entry("Dishwasher", device_type="dishwasher")
    ent_id = _due_entity(hass, entry)
    client = await hass_ws_client(hass)
    res = await _send(client, {"type": f"{DOMAIN}/set_lifetime_cycle_count",
                               "entry_id": entry.entry_id, "count": 35})
    assert res["success"], res
    await hass.async_block_till_done()
    attrs = hass.states.get(ent_id).attributes
    by_id = {t["id"]: t for t in attrs["tasks"]}
    # salt (30) is due at 35, rinse aid (40) is not: both are listed, flagged.
    assert by_id["salt"]["due"] is True and by_id["salt"]["name"] == "Refill salt"
    assert by_id["rinse_aid"]["due"] is False and by_id["rinse_aid"]["cycles_since"] == 35
    # The due list keeps its exact shape (automations read it).
    assert attrs["due_task_ids"] == ["salt"]
    assert "due" not in attrs["due_tasks"][0]
