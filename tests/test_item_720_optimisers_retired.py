# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Register item 720: the end-setting optimisers are retired.

On the recorded corpus applying them changed no false "done", cut or merge and made
"done" later (devtools/end_setting_suggestion_summary.json). No pass proposes Min Off
Gap, End Energy or Min Power any more, the batch pass is gone, and the stored entries
an older version left behind are never shown, counted or written.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from custom_components.ha_washdata.const import (
    CONF_END_ENERGY_THRESHOLD,
    CONF_MIN_OFF_GAP,
    CONF_MIN_POWER,
    CONF_OFF_DELAY,
    CONF_START_THRESHOLD_W,
    CONF_STOP_THRESHOLD_W,
    CONF_WATCHDOG_INTERVAL,
    DOMAIN,
)
from custom_components.ha_washdata.suggestion_engine import (
    SuggestionEngine,
    reconcile_suggestions,
)

RETIRED = (CONF_MIN_OFF_GAP, CONF_END_ENERGY_THRESHOLD, CONF_MIN_POWER)


def test_the_batch_pass_is_gone() -> None:
    assert not hasattr(SuggestionEngine, "run_batch_simulation")
    assert not hasattr(SuggestionEngine, "joint_end_gate_drops")


def test_no_pass_proposes_a_retired_key() -> None:
    cycles = []
    for i in range(12):
        pts = [[0.0, 2.0]] + [[30.0 * k, 1900.0] for k in range(1, 60)] + [[1800.0 + 30 * k, 0.4] for k in range(20)]
        pts += [[2400.0 + 30 * k, 400.0] for k in range(40)] + [[3600.0, 0.0]]
        cycles.append({"id": f"c{i}", "profile_name": "Cotton", "status": "completed",
                       "termination_reason": "timeout", "duration": 3600.0,
                       "start_time": "2026-09-01T10:00:00+00:00", "power_data": pts})
    store = MagicMock()
    store.get_past_cycles.return_value = cycles
    store.get_profiles.return_value = {"Cotton": {"avg_duration": 3600.0}}
    store.resolve_profile_duration.return_value = 3600.0
    store.get_suggestions.return_value = {}
    eng = SuggestionEngine(None, "e", store, device_type="washing_machine").for_job(
        options={CONF_STOP_THRESHOLD_W: 1.0, CONF_START_THRESHOLD_W: 2.0}
    )
    found = {
        **eng.generate_operational_suggestions(10.0, 5.0),
        **eng.generate_model_suggestions(),
        **eng.generate_detection_suggestions(),
    }
    assert not set(found) & set(RETIRED)
    assert CONF_OFF_DELAY not in found  # a washer


def test_the_reconcile_no_longer_cascades_min_power_or_min_off_gap() -> None:
    out, _changed = reconcile_suggestions(
        {CONF_STOP_THRESHOLD_W: {"value": 1.0}, CONF_OFF_DELAY: {"value": 600}},
        {CONF_MIN_POWER: 5.0, CONF_MIN_OFF_GAP: 60, CONF_START_THRESHOLD_W: 3.0},
    )
    assert CONF_MIN_POWER not in out and CONF_MIN_OFF_GAP not in out


def _seed(store, key: str, entry: dict[str, Any]) -> None:
    flags = {f: entry.get(f) for f in ("owner", "corrective", "cascade")}
    store.set_suggestion(key, entry["value"], reason="0.6.2", flags=flags)


@pytest.mark.asyncio
async def test_a_0_6_2_store_shows_none_of_its_optimiser_entries(
    hass, setup_washdata_entry, hass_ws_client,
) -> None:
    entry = await setup_washdata_entry(options={CONF_STOP_THRESHOLD_W: 1.76, CONF_START_THRESHOLD_W: 2.31})
    manager = hass.data[DOMAIN][entry.entry_id]
    store = manager.profile_store
    _seed(store, CONF_STOP_THRESHOLD_W, {"value": 1.2, "owner": "batch"})
    _seed(store, CONF_START_THRESHOLD_W, {"value": 1.5, "owner": "batch"})
    _seed(store, CONF_OFF_DELAY, {"value": 373, "owner": "operational"})
    _seed(store, CONF_MIN_OFF_GAP, {"value": 1647, "owner": "model"})
    _seed(store, CONF_MIN_POWER, {"value": 1.4, "owner": "detection"})
    _seed(store, CONF_WATCHDOG_INTERVAL, {"value": 45, "owner": "operational"})
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({"type": f"{DOMAIN}/get_suggestions", "entry_id": entry.entry_id})
    res = await client.receive_json()
    shown = {r["key"] for r in res["result"]["suggestions"]}
    assert shown == {CONF_WATCHDOG_INTERVAL}
    manager.learning_manager.purge_stale_suggestions()
    assert not {CONF_STOP_THRESHOLD_W, CONF_START_THRESHOLD_W, CONF_OFF_DELAY} & set(store.get_suggestions())
