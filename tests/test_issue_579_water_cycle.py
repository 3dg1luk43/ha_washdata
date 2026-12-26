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
"""Issue #579: water per cycle from a meter, read-only and out of the way.

With no water entity nothing water-related is stored, created or exposed. With
a cumulative meter each stored run gets its litres (the meter's recorded series
over the run, resets counted, else the readings frozen at its start and end), a
status saying why there is none, the scope (shared or dedicated meter), the
meter it came from, and with a price its water cost. The entities follow the
options (the cost one only with a price). Edits read the run again and keep the
stored figures when they cannot. Never read by detection.
"""
from __future__ import annotations

import dataclasses
from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from custom_components.ha_washdata import notification_rules as notif_rules
from custom_components.ha_washdata import ws_api
from custom_components.ha_washdata.const import (
    CONF_WATER_FLOW_ENTITY,
    CONF_WATER_METER_DEDICATED,
    CONF_WATER_METER_ENTITY,
    CONF_WATER_PRICE_ENTITY,
    CONF_WATER_PRICE_STATIC,
    DOMAIN,
    STATE_RUNNING,
)
from custom_components.ha_washdata.detector_config import build_detector_config
from custom_components.ha_washdata.profile_store import (
    cycle_water_fields,
    merge_cycle_water,
    profile_water_stats,
    water_series_litres,
)
from custom_components.ha_washdata.sensor import WATER_SENSOR_KEYS, WasherStateSensor

METER = "sensor.water_meter"
FLOW = "sensor.water_flow"
PRICE = "sensor.water_price"
POWER = "sensor.washer_power"


# ---- pure -------------------------------------------------------------------


def test_a_total_with_a_price() -> None:
    out = cycle_water_fields(
        series=[12340.0, 12360.0, 12387.4], price_per_m3=2.5, meter=METER, duration_s=3600,
        fresh=True,
    )
    assert out == {
        "water_scope": "household",
        "water_meter": METER,
        "water_status": "ok",
        "water_l": 47.4,
        "water_price": 2.5,
        "water_cost": pytest.approx(0.1185),
    }


def test_a_series_counts_through_a_meter_reset() -> None:
    # 20 L, a daily reset to 5, then 10 more: 35 L, as HA's statistics count it.
    assert water_series_litres([100.0, 120.0, 5.0, 15.0]) == pytest.approx(35.0)
    # A rounding dip is not a reset.
    assert water_series_litres([100.0, 99.8, 101.0]) == pytest.approx(1.0)
    assert water_series_litres([]) is None
    out = cycle_water_fields(series=[100.0, 120.0, 5.0, 15.0], fresh=True)
    assert out["water_status"] == "ok" and out["water_l"] == 35.0


@pytest.mark.parametrize(
    ("start", "end", "fresh", "status"),
    [(None, 10.0, True, "missing"), (10.0, None, True, "missing"),
     (50.0, 3.0, True, "reset"), (50.0, 50.0, None, "no_change"),
     (50.0, 50.0, False, "stale"), (float("nan"), 3.0, True, "missing")],
)
def test_no_total_says_why(start, end, fresh, status) -> None:
    out = cycle_water_fields(start_l=start, end_l=end, fresh=fresh, price_per_m3=2.5,
                             dedicated=True)
    assert out["water_status"] == status and out["water_scope"] == "appliance"
    assert "water_cost" not in out


def test_a_dry_run_on_a_live_meter_is_zero_litres() -> None:
    out = cycle_water_fields(start_l=50.0, end_l=50.0, fresh=True)
    assert out["water_status"] == "ok" and out["water_l"] == 0.0


def test_a_silent_meter_that_counted_the_run_stays_ok() -> None:
    """A meter that reports only on change, silent through a long drying phase."""
    out = cycle_water_fields(start_l=50.0, end_l=62.0, fresh=False)
    assert out["water_status"] == "ok" and out["water_l"] == 12.0


@pytest.mark.parametrize(("end", "duration"), [(6100.0, None), (700.0, 600.0)])
def test_an_implausible_total_is_kept_but_not_counted(end, duration) -> None:
    out = cycle_water_fields(start_l=0.0, end_l=end, fresh=True, duration_s=duration,
                             price_per_m3=2.5)
    assert out["water_status"] == "implausible"
    assert out["water_l"] == end and "water_cost" not in out


def test_a_forced_status_carries_no_figure() -> None:
    out = cycle_water_fields(status="purged", meter=METER, series=[1.0, 9.0])
    assert out == {"water_scope": "household", "water_meter": METER, "water_status": "purged"}


def test_no_price_no_cost() -> None:
    out = cycle_water_fields(start_l=0.0, end_l=47.4, fresh=True)
    assert out["water_l"] == 47.4 and "water_cost" not in out and "water_price" not in out


def test_merge_sums_only_when_every_part_has_a_figure() -> None:
    parts = [
        {"water_status": "ok", "water_l": 20.0, "water_cost": 0.05,
         "water_scope": "household", "water_meter": METER},
        {"water_status": "ok", "water_l": 27.4, "water_cost": 0.0685,
         "water_scope": "household", "water_meter": METER},
    ]
    merged: dict[str, Any] = {"water_l": 20.0, "water_status": "ok"}
    merge_cycle_water(merged, parts)
    assert merged["water_l"] == 47.4 and merged["water_status"] == "ok"
    assert merged["water_cost"] == pytest.approx(0.1185)
    assert merged["water_price"] == pytest.approx(2.5)
    assert merged["water_scope"] == "household" and merged["water_meter"] == METER

    merged = {}
    merge_cycle_water(merged, [parts[0], {"water_status": "no_change", "water_meter": "x"}])
    assert merged["water_l"] == 20.0 and "water_meter" not in merged

    merged = {"water_l": 20.0, "water_status": "ok"}
    merge_cycle_water(merged, [parts[0], {"water_status": "missing"}])
    assert not any(k.startswith("water_") for k in merged)


def test_program_statistics() -> None:
    cycles = [
        {"water_status": "ok", "water_l": 40.0, "water_cost": 0.1},
        {"water_status": "ok", "water_l": 50.0},
        {"water_status": "reset"},
        {"water_status": "implausible", "water_l": 6000.0},
        {"cost": 0.3},
    ]
    stats = profile_water_stats(cycles)
    assert stats == {
        "water_n": 2, "avg_water_l": 45.0, "min_water_l": 40.0, "max_water_l": 50.0,
        "total_water_l": 90.0, "avg_water_cost": 0.1,
    }
    assert profile_water_stats([{"cost": 1}])["water_n"] == 0
    assert profile_water_stats([{"cost": 1}])["avg_water_l"] is None


def test_the_finish_text_drops_an_unknown_water_with_its_separator() -> None:
    template = "{device} finished · {water}"
    assert notif_rules.drop_empty_placeholder(template, "water").format(device="W") == "W finished"


def test_water_never_reaches_the_detector() -> None:
    base = {"min_power": 2.0, "off_delay": 180}
    water = {
        **base,
        CONF_WATER_METER_ENTITY: METER,
        CONF_WATER_FLOW_ENTITY: FLOW,
        CONF_WATER_METER_DEDICATED: True,
        CONF_WATER_PRICE_ENTITY: PRICE,
        CONF_WATER_PRICE_STATIC: 2.5,
    }
    a = build_detector_config(base, {}, "washing_machine")
    b = build_detector_config(water, {}, "washing_machine")
    assert dataclasses.asdict(a) == dataclasses.asdict(b)


def test_live_water_attributes_are_not_recorded() -> None:
    for key in ("water_meter_entity", "water_flow_entity", "water_meter_factor",
                "water_flow_factor", "water_meter_unit", "water_flow_unit",
                "water_start_l"):
        assert key in WasherStateSensor._unrecorded_attributes


# ---- real Home Assistant ----------------------------------------------------

START = "2026-12-26T10:00:00+00:00"
END = "2026-12-26T11:00:00+00:00"


def _run(**extra: Any) -> dict[str, Any]:
    return {"start_time": START, "end_time": END, "duration": 3600.0, **extra}


def _at(minutes: float):
    return dt_util.parse_datetime(START) + timedelta(minutes=minutes)


def _water_entity_ids(hass: HomeAssistant, entry) -> dict[str, str | None]:
    reg = er.async_get(hass)
    return {
        key: reg.async_get_entity_id("sensor", DOMAIN, f"{entry.entry_id}_{key}")
        for key in WATER_SENSOR_KEYS
    }


def _state_attrs(hass: HomeAssistant, entry) -> dict[str, Any]:
    entity_id = er.async_get(hass).async_get_entity_id(
        "sensor", DOMAIN, f"{entry.entry_id}_washer_state"
    )
    return dict(hass.states.get(entity_id).attributes)


async def test_without_water_nothing_is_created_or_exposed(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager.water_live_info() is None
    assert manager._freeze_water_ctx() is None
    assert all(eid is None for eid in _water_entity_ids(hass, entry).values())
    assert not any(k.startswith("water_") for k in _state_attrs(hass, entry))
    cycle = _run()
    await manager._async_apply_cycle_water(cycle, manager._freeze_water_ctx())
    assert not any(k.startswith("water_") for k in cycle)
    await hass.config_entries.async_unload(entry.entry_id)


async def test_the_water_entities_follow_the_options(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    hass.states.async_set(METER, "12.3400", {"unit_of_measurement": "m³"})
    entry = await setup_washdata_entry(options={CONF_WATER_METER_ENTITY: METER})
    ids = _water_entity_ids(hass, entry)
    assert ids["last_cycle_water"] and ids["total_water"]
    assert ids["last_cycle_water_cost"] is None  # no price yet

    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_WATER_PRICE_STATIC: 2.5}
    )
    await hass.async_block_till_done()
    ids = _water_entity_ids(hass, entry)
    assert all(ids.values())
    assert all(hass.states.get(eid) is not None for eid in ids.values())

    options = {k: v for k, v in entry.options.items() if k != CONF_WATER_PRICE_STATIC}
    hass.config_entries.async_update_entry(entry, options=options)
    await hass.async_block_till_done()
    ids = _water_entity_ids(hass, entry)
    assert ids["last_cycle_water"] and ids["last_cycle_water_cost"] is None

    options = {k: v for k, v in options.items() if k != CONF_WATER_METER_ENTITY}
    hass.config_entries.async_update_entry(entry, options=options)
    await hass.async_block_till_done()
    assert all(eid is None for eid in _water_entity_ids(hass, entry).values())
    await hass.config_entries.async_unload(entry.entry_id)


async def test_a_flow_entity_alone_creates_no_entity(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    hass.states.async_set(FLOW, "12.4", {"unit_of_measurement": "L/min"})
    entry = await setup_washdata_entry(options={CONF_WATER_FLOW_ENTITY: FLOW})
    manager = hass.data[DOMAIN][entry.entry_id]
    assert all(eid is None for eid in _water_entity_ids(hass, entry).values())
    info = manager.water_live_info()
    assert info == {"meter_entity": None, "flow_entity": FLOW, "meter_factor": None,
                    "flow_factor": 1.0, "meter_unit": None, "flow_unit": "L/min",
                    "start_l": None}
    attrs = _state_attrs(hass, entry)
    assert attrs["water_flow_entity"] == FLOW and attrs["water_flow_factor"] == 1.0
    assert "water_meter_entity" not in attrs
    await hass.config_entries.async_unload(entry.entry_id)


async def _metered(hass, setup_washdata_entry, **options):
    hass.states.async_set(METER, "12.3874", {"unit_of_measurement": "m³"})
    entry = await setup_washdata_entry(options={CONF_WATER_METER_ENTITY: METER, **options})
    return entry, hass.data[DOMAIN][entry.entry_id]


async def test_the_recorded_series_makes_the_total(
    hass: HomeAssistant, setup_washdata_entry, monkeypatch
) -> None:
    entry, manager = await _metered(hass, setup_washdata_entry, **{CONF_WATER_PRICE_STATIC: 2.5})
    rows = [(_at(0), 12340.0), (_at(5), 12360.0), (_at(50), 12387.4)]
    monkeypatch.setattr(manager, "_async_water_history", AsyncMock(return_value=rows))
    ctx = manager._freeze_water_ctx()
    assert ctx["meter"] == METER and ctx["fresh"] is True and ctx["price_m3"] == 2.5
    cycle = _run()
    await manager._async_apply_cycle_water(cycle, ctx)
    assert cycle["water_l"] == 47.4 and cycle["water_status"] == "ok"
    assert cycle["water_scope"] == "household" and cycle["water_meter"] == METER
    assert cycle["water_cost"] == pytest.approx(0.1185)
    assert manager._format_water(cycle) == "47.4 L"
    await hass.config_entries.async_unload(entry.entry_id)


async def test_the_frozen_end_reading_tops_up_a_lagging_recorder(
    hass: HomeAssistant, setup_washdata_entry, monkeypatch
) -> None:
    entry, manager = await _metered(hass, setup_washdata_entry)
    rows = [(_at(0), 100.0), (_at(30), 120.0)]
    monkeypatch.setattr(manager, "_async_water_history", AsyncMock(return_value=rows))
    ctx = {**manager._freeze_water_ctx(), "end_l": 130.0, "end_ts": _at(59)}
    cycle = _run()
    await manager._async_apply_cycle_water(cycle, ctx)
    assert cycle["water_l"] == 30.0
    # A report after the run's end is not its water.
    cycle = _run()
    await manager._async_apply_cycle_water(cycle, {**ctx, "end_ts": _at(65)})
    assert cycle["water_l"] == 20.0
    await hass.config_entries.async_unload(entry.entry_id)


async def test_a_meter_with_no_reading_at_the_start_falls_back_to_the_live_ones(
    hass: HomeAssistant, setup_washdata_entry, monkeypatch
) -> None:
    entry, manager = await _metered(hass, setup_washdata_entry)
    # The meter's first reading came 20 minutes into the run.
    rows = [(_at(20), 500.0), (_at(50), 520.0)]
    monkeypatch.setattr(manager, "_async_water_history", AsyncMock(return_value=rows))
    ctx = {**manager._freeze_water_ctx(), "start_l": None}
    cycle = _run()
    await manager._async_apply_cycle_water(cycle, ctx)
    assert cycle["water_status"] == "missing"
    await hass.config_entries.async_unload(entry.entry_id)


async def test_live_readings_stand_in_without_the_recorder(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    """The test HA has no recorder: the start reading and the meter at the end."""
    hass.states.async_set(METER, "147.4", {"unit_of_measurement": "L"})
    entry = await setup_washdata_entry(
        options={CONF_WATER_METER_ENTITY: METER, CONF_WATER_METER_DEDICATED: True}
    )
    manager = hass.data[DOMAIN][entry.entry_id]
    manager._water_start_l, manager._water_start_meter = 100.0, METER
    ctx = manager._freeze_water_ctx()
    # A back-to-back cycle commits while this one's end is processed.
    manager._water_start_l = 147.4
    cycle = _run()
    await manager._async_apply_cycle_water(cycle, ctx)
    assert cycle["water_l"] == 47.4 and cycle["water_scope"] == "appliance"
    assert "water_cost" not in cycle
    assert manager._water_start_l == 147.4  # the new cycle's start is untouched
    await hass.config_entries.async_unload(entry.entry_id)


async def test_a_meter_swapped_mid_cycle_gives_no_cross_meter_total(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    hass.states.async_set(METER, "147.4", {"unit_of_measurement": "L"})
    entry = await setup_washdata_entry(options={CONF_WATER_METER_ENTITY: METER})
    manager = hass.data[DOMAIN][entry.entry_id]
    manager._water_start_l, manager._water_start_meter = 100.0, "sensor.old_meter"
    cycle = _run()
    await manager._async_apply_cycle_water(cycle, manager._freeze_water_ctx())
    assert cycle["water_status"] == "missing"
    await hass.config_entries.async_unload(entry.entry_id)


async def test_a_meter_silent_for_hours_that_counted_nothing_is_stale(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    hass.states.async_set(METER, "100", {"unit_of_measurement": "L"})
    entry = await setup_washdata_entry(options={CONF_WATER_METER_ENTITY: METER})
    manager = hass.data[DOMAIN][entry.entry_id]
    manager._water_start_l, manager._water_start_meter = 100.0, METER
    freezer.tick(timedelta(hours=2))
    ctx = manager._freeze_water_ctx()
    assert ctx["fresh"] is False
    cycle = _run()
    await manager._async_apply_cycle_water(cycle, ctx)
    assert cycle["water_status"] == "stale"
    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize(
    ("price", "unit", "per_m3"),
    [("250", "ct/m³", 2.5), ("0.0025", "EUR/L", 2.5), ("2.5", None, 2.5)],
)
async def test_a_price_entity_outranks_the_static_price(
    hass: HomeAssistant, setup_washdata_entry, price, unit, per_m3
) -> None:
    hass.states.async_set(METER, "0", {"unit_of_measurement": "L"})
    hass.states.async_set(PRICE, price, {"unit_of_measurement": unit} if unit else {})
    entry = await setup_washdata_entry(options={
        CONF_WATER_METER_ENTITY: METER,
        CONF_WATER_PRICE_ENTITY: PRICE,
        CONF_WATER_PRICE_STATIC: 9.0,
    })
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager._resolve_water_price_m3() == pytest.approx(per_m3)
    hass.states.async_set(PRICE, "unavailable")
    assert manager._resolve_water_price_m3() == pytest.approx(9.0)
    await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize(
    ("entity", "state", "attrs"),
    [(METER, "147.4", {"unit_of_measurement": "L"}),
     (PRICE, "147.4", {"unit_of_measurement": "L"}),
     (PRICE, "2.5", {"unit_of_measurement": "EUR/m³", "device_class": "water"})],
)
async def test_a_quantity_is_never_read_as_the_water_price(
    hass: HomeAssistant, setup_washdata_entry, entity, state, attrs
) -> None:
    """The #439 trap: the meter (or a volume) picked as the price."""
    hass.states.async_set(METER, "147.4", {"unit_of_measurement": "L"})
    hass.states.async_set(entity, state, attrs)
    entry = await setup_washdata_entry(options={
        CONF_WATER_METER_ENTITY: METER,
        CONF_WATER_PRICE_ENTITY: entity,
        CONF_WATER_PRICE_STATIC: 2.0,
    })
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager._resolve_water_price_m3() == pytest.approx(2.0)
    await hass.config_entries.async_unload(entry.entry_id)


async def test_an_unknown_meter_unit_gives_no_total(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    hass.states.async_set(METER, "5.2", {"unit_of_measurement": "kWh"})
    entry = await setup_washdata_entry(options={CONF_WATER_METER_ENTITY: METER})
    manager = hass.data[DOMAIN][entry.entry_id]
    manager._water_start_l, manager._water_start_meter = 1.0, METER
    cycle = _run()
    await manager._async_apply_cycle_water(cycle, manager._freeze_water_ctx())
    assert cycle["water_status"] == "unit" and "water_l" not in cycle
    assert manager.water_live_info()["meter_factor"] is None
    await hass.config_entries.async_unload(entry.entry_id)


async def test_the_start_reading_survives_a_restart(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    hass.states.async_set(METER, "100", {"unit_of_measurement": "L"})
    entry = await setup_washdata_entry(options={CONF_WATER_METER_ENTITY: METER})
    manager = hass.data[DOMAIN][entry.entry_id]
    manager._water_start_l, manager._water_start_meter = 100.0, METER
    snapshot = manager._augment_active_snapshot({})
    assert snapshot["water_start_l"] == 100.0 and snapshot["water_start_meter"] == METER
    await hass.config_entries.async_unload(entry.entry_id)


async def _stored(manager, cycle: dict[str, Any]) -> dict[str, Any]:
    manager.profile_store._data.setdefault("past_cycles", []).append(cycle)
    return cycle


async def test_an_edit_reads_the_run_again_and_keeps_it_when_it_cannot(
    hass: HomeAssistant, setup_washdata_entry, monkeypatch
) -> None:
    entry, manager = await _metered(hass, setup_washdata_entry, **{CONF_WATER_PRICE_STATIC: 9.0})
    lifetime = manager.profile_store.get_lifetime_water_l()
    trimmed = await _stored(manager, _run(
        id="trim", water_status="ok", water_l=47.4, water_price=2.5, water_cost=0.1185,
        water_scope="appliance", water_meter="sensor.old_meter",
    ))
    piece = await _stored(manager, _run(
        id="piece", water_status="purged", water_price=2.5, water_scope="household",
        water_meter=METER,
    ))
    never = await _stored(manager, _run(id="never"))
    history = AsyncMock(return_value=None)
    monkeypatch.setattr(manager, "_async_water_history", history)
    monkeypatch.setattr(manager.profile_store, "async_save", AsyncMock())
    await manager.async_refresh_cycle_water(["trim", "piece", "never"])
    assert trimmed["water_l"] == 47.4 and piece["water_status"] == "purged"
    assert not any(k.startswith("water_") for k in never)

    history.return_value = [(_at(0), 10.0), (_at(40), 30.0)]
    await manager.async_refresh_cycle_water(["trim", "piece", "never"])
    # Read from each run's own meter, at the price and scope it was stored with.
    assert [c.args[0] for c in history.call_args_list[-2:]] == ["sensor.old_meter", METER]
    assert trimmed["water_l"] == 20.0 and trimmed["water_cost"] == pytest.approx(0.05)
    assert trimmed["water_scope"] == "appliance"
    assert piece["water_status"] == "ok" and piece["water_l"] == 20.0
    assert not any(k.startswith("water_") for k in never)
    assert manager.profile_store.get_lifetime_water_l() == lifetime
    await hass.config_entries.async_unload(entry.entry_id)


async def _set_options(hass: HomeAssistant, entry, options: dict) -> MagicMock:
    connection = MagicMock()
    with patch.object(ws_api, "_record_option_changes", AsyncMock()):
        await ws_api.ws_set_options.__wrapped__(
            hass, connection, {"id": 1, "entry_id": entry.entry_id, "options": options}
        )
    return connection


@pytest.mark.parametrize(
    "options",
    [{CONF_WATER_METER_DEDICATED: "false"}, {CONF_WATER_PRICE_STATIC: "abc"},
     {CONF_WATER_PRICE_STATIC: float("inf")}, {CONF_WATER_PRICE_STATIC: -1}],
)
async def test_set_options_refuses_a_bad_water_value(
    hass: HomeAssistant, setup_washdata_entry, options
) -> None:
    entry = await setup_washdata_entry()
    connection = await _set_options(hass, entry, options)
    assert connection.send_error.call_args.args[1] == "invalid_format"
    await hass.config_entries.async_unload(entry.entry_id)


def test_lifetime_water_seeds_from_the_stored_totals(tmp_path) -> None:
    from custom_components.ha_washdata.profile_store import ProfileStore

    store = ProfileStore.__new__(ProfileStore)
    store._data = {"past_cycles": [
        {"water_status": "ok", "water_l": 40.0},
        {"water_status": "reset"},
        {"water_status": "implausible", "water_l": 9000.0},
        {"water_status": "ok", "water_l": 7.4},
    ]}
    import logging
    store._logger = logging.getLogger("test")
    store._seed_lifetime_water()
    assert store.get_lifetime_water_l() == 47.4
    store.add_lifetime_water(2.6)
    assert store.get_lifetime_water_l() == 50.0
    store._seed_lifetime_water()  # never moves a running total
    assert store.get_lifetime_water_l() == 50.0


@pytest.mark.slow
async def test_a_real_cycle_stores_its_water(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    hass.states.async_set(METER, "1000.0", {"unit_of_measurement": "L"})
    entry = await setup_washdata_entry(
        power_sensor=POWER,
        options={
            "min_power": 2.0, "stop_threshold_w": 4.0, "start_threshold_w": 5.0,
            "off_delay": 180, "min_off_gap": 180, "completion_min_seconds": 300,
            "watchdog_interval": 30, CONF_WATER_METER_ENTITY: METER,
            CONF_WATER_PRICE_STATIC: 2.0,
        },
    )
    manager = hass.data[DOMAIN][entry.entry_id]
    ends: list[dict[str, Any]] = []
    original = manager.detector._on_cycle_end

    def _spy(cycle_data: dict[str, Any]) -> None:
        ends.append(cycle_data)
        original(cycle_data)

    manager.detector._on_cycle_end = _spy

    async def tick(seconds: int, watts: float, litres: float) -> None:
        freezer.tick(timedelta(seconds=seconds))
        hass.states.async_set(METER, str(litres), {"unit_of_measurement": "L"},
                              force_update=True)
        hass.states.async_set(POWER, str(watts), {"unit_of_measurement": "W"},
                              force_update=True)
        async_fire_time_changed(hass, dt_util.utcnow())
        await hass.async_block_till_done()

    litres = 1000.0
    for i in range(40):  # 20 min of washing, 1.2 L a tick
        litres += 1.2
        await tick(30, 300.0 + i % 2, litres)
    assert manager.detector.state == STATE_RUNNING
    assert manager._water_start_l is not None and manager._water_start_meter == METER
    live = manager.water_live_info()
    assert live["start_l"] == manager._water_start_l
    for _ in range(20):
        await tick(30, 0.0, litres)
    for _ in range(20):
        await hass.async_block_till_done()
        if ends:
            break
    assert ends, "the cycle did not end"
    stored = manager.profile_store.get_past_cycles()[-1]
    assert stored["water_status"] == "ok" and stored["water_meter"] == METER
    assert 40.0 <= stored["water_l"] <= 48.0
    assert stored["water_cost"] == pytest.approx(stored["water_l"] / 1000 * 2.0, abs=1e-4)
    assert manager.profile_store.get_lifetime_water_l() == pytest.approx(stored["water_l"])
    await hass.config_entries.async_unload(entry.entry_id)
