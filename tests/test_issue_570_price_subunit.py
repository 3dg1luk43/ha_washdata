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
"""Issue #570 - a price entity in ct/kWh costs every cycle 100x.

The reporter's Tibber sensor read 38.45 ct/kWh and an 898.5 Wh cycle was stored at
34.60 EUR instead of 0.35 EUR. Every place that reads the price entity (live state,
the dynamic-price listener and the recorder history) must rescale a subunit price.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from homeassistant.core import State

from custom_components.ha_washdata.manager import WashDataManager, _price_per_kwh


def _manager(hass):
    entry = MagicMock()
    entry.entry_id = "test_entry_570"
    entry.title = "Test Washer"
    entry.options = {
        "power_sensor": "sensor.plug_power",
        "energy_price_entity": "sensor.tariff",
        "energy_price_static": 0.30,
    }
    entry.data = {}
    hass.config_entries.async_get_entry = MagicMock(return_value=entry)
    with patch("custom_components.ha_washdata.manager.ProfileStore"), patch(
        "custom_components.ha_washdata.manager.CycleDetector"
    ):
        return WashDataManager(hass, entry)


def test_a_cent_price_entity_is_charged_in_currency_per_kwh(hass):
    mgr = _manager(hass)
    hass.states.async_set("sensor.tariff", "38.45", {"unit_of_measurement": "ct/kWh"})
    assert mgr._price_entity_id() == "sensor.tariff"  # still a price (#439 guard)
    assert mgr._resolve_energy_price() == pytest.approx(0.3845)


def test_a_currency_price_entity_is_unchanged(hass):
    mgr = _manager(hass)
    hass.states.async_set("sensor.tariff", "0.3845", {"unit_of_measurement": "EUR/kWh"})
    assert mgr._resolve_energy_price() == pytest.approx(0.3845)


@pytest.mark.parametrize(
    ("unit", "expected"),
    [("ct/kWh", 0.25), ("c/kWh", 0.25), ("p/kWh", 0.25), ("öre/kWh", 0.25), ("¢/kWh", 0.25),
     ("EUR/kWh", 25.0), (None, 25.0)],
)
def test_recorder_and_listener_states_are_rescaled_the_same_way(unit, expected):
    attrs = {"unit_of_measurement": unit} if unit else {}
    assert _price_per_kwh(State("sensor.tariff", "25", attrs)) == pytest.approx(expected)


def test_a_non_numeric_price_state_is_no_price():
    assert _price_per_kwh(State("sensor.tariff", "unavailable", {})) is None
