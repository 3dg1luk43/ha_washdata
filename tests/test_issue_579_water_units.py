"""#579: water unit conversion is pure and has one table (signal_processing)."""

from __future__ import annotations

import math

import pytest

from custom_components.ha_washdata.signal_processing import (
    water_flow_factor,
    water_litres_factor,
    water_price_per_m3,
)


@pytest.mark.parametrize(
    ("unit", "litres"),
    [
        ("L", 1.0),
        (" l ", 1.0),
        ("mL", 0.001),
        ("m³", 1000.0),
        ("m3", 1000.0),
        ("gal", 3.785411784),
        ("ft³", 28.316846592),
        ("CCF", 2831.6846592),
        (None, 1.0),
        ("", 1.0),
    ],
)
def test_meter_units_convert_to_litres(unit, litres):
    assert water_litres_factor(unit) == pytest.approx(litres)


def test_the_reporters_m3_meter_keeps_fractional_litres():
    # The #579 example: 12.3874 m³ - 12.3400 m³ is 47.4 L.
    f = water_litres_factor("m³")
    assert round(12.3874 * f - 12.3400 * f, 1) == 47.4


@pytest.mark.parametrize("unit", ["kWh", "W", "m³/h", "L/min", "%"])
def test_a_meter_in_another_unit_gives_no_factor(unit):
    assert water_litres_factor(unit) is None


@pytest.mark.parametrize(
    ("unit", "l_per_min"),
    [
        ("L/min", 1.0),
        ("L/h", 1 / 60),
        ("L/s", 60.0),
        ("mL/s", 0.06),
        ("m³/h", 1000 / 60),
        ("m³/s", 60000.0),
        ("gal/min", 3.785411784),
        ("gal/h", 3.785411784 / 60),
        ("ft³/min", 28.316846592),
        (None, 1.0),
    ],
)
def test_flow_units_convert_to_l_per_min(unit, l_per_min):
    assert water_flow_factor(unit) == pytest.approx(l_per_min)


@pytest.mark.parametrize("unit", ["L", "W", "L/day/x", "kWh/min"])
def test_a_flow_in_another_unit_gives_no_factor(unit):
    assert water_flow_factor(unit) is None


@pytest.mark.parametrize(
    ("value", "unit", "us", "per_m3"),
    [
        (2.5, "EUR/m³", False, 2.5),
        (0.0025, "EUR/L", False, 2.5),
        (250, "ct/m³", False, 2.5),
        (2.5, None, False, 2.5),  # the static price: per m³
        (2.5, "EUR", False, 2.5),
        (0.01, None, True, 0.01 * 1000 / 3.785411784),  # US customary: per gal
        (0.01, "USD/gal", False, 0.01 * 1000 / 3.785411784),
    ],
)
def test_water_prices_normalise_to_per_m3(value, unit, us, per_m3):
    assert water_price_per_m3(value, unit, us) == pytest.approx(per_m3)


@pytest.mark.parametrize(
    ("value", "unit"),
    [(2.5, "EUR/kWh"), (2.5, "a/b/c"), (math.inf, "EUR/m³"), (math.nan, None), ("x", None)],
)
def test_an_unusable_water_price_is_none(value, unit):
    assert water_price_per_m3(value, unit) is None
