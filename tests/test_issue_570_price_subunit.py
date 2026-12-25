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
the dynamic-price listener and the recorder history) must rescale a subunit price,
and an energy denominator other than kWh (EUR/MWh, which passes the #439 guard, was
1000x). An unknown unit keeps the value and warns once; a unitless entity (an
``input_number``, #576) is read as is, silently.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
from homeassistant.core import State

from custom_components.ha_washdata.const import STATE_RUNNING
from custom_components.ha_washdata.manager import WashDataManager
from custom_components.ha_washdata.signal_processing import price_per_kwh


def _manager(hass, entity="sensor.tariff"):
    entry = MagicMock()
    entry.entry_id = "test_entry_570"
    entry.title = "Test Washer"
    entry.options = {
        "power_sensor": "sensor.plug_power",
        "energy_price_entity": entity,
        "energy_price_static": 0.30,
    }
    entry.data = {}
    hass.config_entries.async_get_entry = MagicMock(return_value=entry)
    with patch("custom_components.ha_washdata.manager.ProfileStore"), patch(
        "custom_components.ha_washdata.manager.CycleDetector"
    ):
        return WashDataManager(hass, entry)


def _unit_warnings(caplog):
    return [r for r in caplog.records
            if r.levelno == logging.WARNING and "reports its price in" in r.getMessage()]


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
def test_recorder_and_listener_states_are_rescaled_the_same_way(hass, unit, expected):
    attrs = {"unit_of_measurement": unit} if unit else {}
    mgr = _manager(hass)
    assert mgr._price_per_kwh(State("sensor.tariff", "25", attrs)) == pytest.approx(expected)


def test_a_non_numeric_price_state_is_no_price(hass):
    assert _manager(hass)._price_per_kwh(State("sensor.tariff", "unavailable", {})) is None


# --- the pure conversion ------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        (38.45, "ct/kWh", 0.3845),
        (38.45, "CT/KWH", 0.3845),
        (38.45, " ct / kWh ", 0.3845),
        (25.0, "øre/kWh", 0.25),
        (25.0, "ore/kWh", 0.25),
        (25.0, "Rp./kWh", 0.25),
        (25.0, "cents/kWh", 0.25),
        (0.30, "EUR/kWh", 0.30),
        (0.30, "€/kWh", 0.30),
        (0.30, "EUR", 0.30),  # monetary, no denominator: per kWh as before
        (85.0, "EUR/MWh", 0.085),
        (85.0, "EUR / MWh", 0.085),
        (0.0003, "EUR/Wh", 0.3),
        (0.03, "ct/Wh", 0.3),
        (8500.0, "ct/MWh", 0.085),
        (0.30, "", 0.30),
        (0.30, None, 0.30),
    ],
)
def test_the_unit_table(value, unit, expected):
    assert price_per_kwh(value, unit) == pytest.approx(expected)


def test_a_cent_price_divides_exactly():
    # 38.45 * 0.01 is 0.38449999999999995; the stored price should read 0.3845.
    assert price_per_kwh(38.45, "ct/kWh") == 0.3845


@pytest.mark.parametrize("unit", ["EUR/m³", "EUR/kW", "EUR/h", "EUR/kWh/day"])
def test_an_unknown_unit_is_not_guessed(unit):
    assert price_per_kwh(0.30, unit) is None


# --- every read site on a real manager ----------------------------------------


@pytest.mark.parametrize(
    ("state", "unit", "expected"),
    [("85", "EUR/MWh", 0.085), ("0.0003", "EUR/Wh", 0.3)],
)
def test_an_energy_denominator_is_converted_and_still_a_price(hass, state, unit, expected):
    mgr = _manager(hass)
    hass.states.async_set("sensor.tariff", state, {"unit_of_measurement": unit})
    assert mgr._price_entity_id() == "sensor.tariff"  # passes the #439 guard
    assert mgr._resolve_energy_price() == pytest.approx(expected)


def test_an_unknown_unit_keeps_the_value_and_warns_once_per_unit(hass, caplog):
    mgr = _manager(hass)
    caplog.set_level(logging.WARNING)
    hass.states.async_set("sensor.tariff", "0.30", {"unit_of_measurement": "EUR/m³"})
    assert mgr._resolve_energy_price() == pytest.approx(0.30)
    assert mgr._resolve_energy_price() == pytest.approx(0.30)
    assert len(_unit_warnings(caplog)) == 1
    hass.states.async_set("sensor.tariff", "0.30", {"unit_of_measurement": "EUR/kW"})
    mgr._resolve_energy_price()
    mgr._resolve_energy_price()
    assert len(_unit_warnings(caplog)) == 2  # a new unit is reported once too


@pytest.mark.parametrize("entity", ["input_number.tariff", "number.tariff"])
def test_a_unitless_number_entity_is_read_as_is_and_silently(hass, caplog, entity):
    mgr = _manager(hass, entity)
    caplog.set_level(logging.WARNING)
    hass.states.async_set(entity, "0.27", {"min": 0, "max": 2, "step": 0.01})
    assert mgr._price_entity_id() == entity
    assert mgr._resolve_energy_price() == pytest.approx(0.27)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_the_static_price_is_never_converted(hass):
    mgr = _manager(hass, entity=None)
    mgr.config_entry.options["energy_price_static"] = 25.0
    assert mgr._resolve_energy_price() == pytest.approx(25.0)


async def test_the_listener_records_the_converted_price(hass):
    mgr = _manager(hass)
    hass.states.async_set("sensor.tariff", "30", {"unit_of_measurement": "ct/kWh"})
    await mgr._setup_price_listener()
    mgr.detector.state = STATE_RUNNING
    mgr._start_price_timeline()

    hass.states.async_set("sensor.tariff", "45", {"unit_of_measurement": "ct/kWh"})
    await hass.async_block_till_done()

    assert [p for _, p in mgr._price_timeline] == pytest.approx([0.30, 0.45])


async def test_recorder_rows_convert_each_by_its_own_unit(hass):
    """The sensor changed unit inside the window (an integration update): each row
    is read in the unit it was recorded with, and a non-numeric one is skipped."""
    mgr = _manager(hass)
    hass.states.async_set("sensor.tariff", "0.30", {"unit_of_measurement": "EUR/kWh"})
    start = datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc)
    rows = [
        State("sensor.tariff", "38.45", {"unit_of_measurement": "ct/kWh"},
              last_changed=start - timedelta(hours=2)),
        State("sensor.tariff", "unavailable", {}, last_changed=start + timedelta(minutes=5)),
        State("sensor.tariff", "0.41", {"unit_of_measurement": "EUR/kWh"},
              last_changed=start + timedelta(minutes=10)),
        State("sensor.tariff", "390", {"unit_of_measurement": "EUR/MWh"},
              last_changed=start + timedelta(minutes=20)),
    ]

    class _Instance:
        async def async_add_executor_job(self, fn, *args):
            return fn(*args)

    with patch("homeassistant.components.recorder.history.state_changes_during_period",
               return_value={"sensor.tariff": rows}), \
         patch("homeassistant.components.recorder.get_instance", return_value=_Instance()):
        got = await mgr._async_price_history(start, start + timedelta(hours=1))

    base = start.timestamp()
    assert [t - base for t, _ in got] == [0.0, 600.0, 1200.0]
    assert [p for _, p in got] == pytest.approx([0.3845, 0.41, 0.39])
