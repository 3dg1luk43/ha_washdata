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
"""#541 (PR #558 review): a washer's quiet tail (``tail_ref``) is found by the
Stop Threshold too, so a new threshold rebuilds a washer's envelopes, as a new
evidence selection does; the other types keep theirs."""
from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from homeassistant.core import HomeAssistant

from custom_components.ha_washdata.const import CONF_STOP_THRESHOLD_W, DOMAIN

POWER = "sensor.plug_power"


@pytest.mark.parametrize(("device_type", "rebuilt"), [("washing_machine", True), ("dryer", False)])
async def test_a_new_stop_threshold_rebuilds_a_washers_envelopes(
    hass: HomeAssistant, setup_washdata_entry, device_type: str, rebuilt: bool
) -> None:
    entry = await setup_washdata_entry(
        power_sensor=POWER, device_type=device_type, options={CONF_STOP_THRESHOLD_W: 1.2}
    )
    manager = hass.data[DOMAIN][entry.entry_id]
    # Every profile with a traced run is rebuilt (PR #558 round 15: one per name,
    # so an imported envelope with no runs is kept).
    rebuild = AsyncMock(return_value=True)
    manager.profile_store.async_traced_evidence_profiles = AsyncMock(return_value={"Cotton"})
    manager.profile_store.async_rebuild_envelope = rebuild
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_STOP_THRESHOLD_W: 4.0}
    )
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager.detector.config.stop_threshold_w == 4.0
    assert rebuild.called is rebuilt
    if rebuilt:
        rebuild.assert_called_with("Cotton", keep_saved=True)
