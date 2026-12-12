"""PR #558 review, round 23: the findings, each reproduced."""
# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import types
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from custom_components.ha_washdata.const import EndGate
from custom_components.ha_washdata.profile_store import ProfileStore

from tests.test_import_selective import _cyc, _payload, mock_hass, store  # noqa: F401
from tests.test_item_753_finish import WASH_S, run  # noqa: F401 - fixture


# --- External End reads the sensor's own state -------------------------------------------

def test_an_external_end_while_the_sensor_draws_takes_no_tail_floor(run) -> None:  # noqa: F811
    """The last reading is quiet, but the sensor reads a draw the throttle dropped:
    the anti-wrinkle watch takes no floor from the quiet reading, which held a
    low-power next load off as tail."""
    r = run("dryer", anti_wrinkle_enabled=True)
    r.feed(500.0, WASH_S)
    r.feed(0.5, WASH_S + 300)
    r.press(r.t, gate=EndGate.EXTERNAL, drawing=True)
    assert r.det._anticrease_tail_floor_w is None  # noqa: SLF001


def test_the_external_trigger_passes_the_sensor_draw() -> None:
    from custom_components.ha_washdata.manager import WashDataManager

    now = datetime(2026, 12, 12, tzinfo=timezone.utc)
    live: list[float] = [250.0]
    mgr = types.SimpleNamespace(
        config_entry=types.SimpleNamespace(options={}),
        detector=MagicMock(state="running", config=types.SimpleNamespace(stop_threshold_w=2.0)),
        _logger=MagicMock(),
        _live_power_state=lambda: (live[0], now),
    )
    mgr._sensor_drawing_now = lambda: WashDataManager._sensor_drawing_now(mgr)  # type: ignore[arg-type]
    on, off = types.SimpleNamespace(state="on"), types.SimpleNamespace(state="off")
    event = types.SimpleNamespace(data={"entity_id": "binary_sensor.t", "new_state": on,
                                        "old_state": off})
    WashDataManager._handle_external_trigger_change(mgr, event)  # type: ignore[arg-type]
    assert mgr.detector.user_stop.call_args.kwargs == {"gate": EndGate.EXTERNAL, "drawing": True}
    live[0] = 0.5
    WashDataManager._handle_external_trigger_change(mgr, event)  # type: ignore[arg-type]
    assert mgr.detector.user_stop.call_args.kwargs["drawing"] is False


# --- A Stop rebuild does not put back an envelope a newer build removed ----------------------

async def test_a_superseded_stop_rebuild_leaves_the_envelope_removed(store) -> None:  # noqa: F811
    """The user unticked the runs' evidence while the Stop rebuild's job ran: the
    newer build removed the envelope, and the superseded one put it back."""
    from custom_components.ha_washdata.manager import WashDataManager

    store._data["profiles"]["Cotton"] = {"avg_duration": 3600.0}
    store._data["past_cycles"] = [_cyc("a", "Cotton", 2000)]
    store._data["envelopes"] = {"Cotton": {"avg": [[0.0, 1.0]], "target_duration": 3600.0}}
    store.async_save = AsyncMock()  # type: ignore[method-assign]

    def _newer_build_removes_it(_self: Any, _cycles: Any) -> None:
        gens = store.__dict__["_envelope_rebuild_generation"]
        gens["Cotton"] += 1
        store._data["envelopes"].pop("Cotton", None)

    mgr = types.SimpleNamespace(profile_store=store)
    with patch.object(ProfileStore, "_rebuild_envelope_sync", _newer_build_removes_it):
        await WashDataManager._async_rebuild_envelopes_and_save(mgr, traced_only=True)  # type: ignore[arg-type]
    assert store.get_envelope("Cotton") is None


# --- Labelling a run keeps the length set by hand ---------------------------------------------

async def test_labelling_a_run_keeps_the_length_set_by_hand(store) -> None:  # noqa: F811
    """Set to 7200 s, its traced sample deleted, a 600 s summary-only run left: the
    rebuild learned 600 s as avg_duration, and the next label copied it over the
    length set by hand, which the program went back to once its runs left."""
    store._data["profiles"]["Long"] = {
        "avg_duration": 600.0, "set_duration": 7200.0, "sample_cycle_id": None,
    }
    summary_only = {"id": "s", "profile_name": "Long", "duration": 600.0,
                    "status": "completed", "start_time": "2026-01-01T10:00:00+00:00"}
    store._data["past_cycles"] = [summary_only, _cyc("n", None, 2000, dur=7000)]
    for name in ("async_rebuild_envelope", "async_enforce_retention", "async_save",
                 "async_smart_process_history"):
        setattr(store, name, AsyncMock())
    await store.assign_profile_to_cycle("n", "Long")
    assert store.get_profiles()["Long"]["set_duration"] == 7200.0


async def test_a_legacy_program_with_no_run_takes_its_length_as_set_by_hand(store) -> None:  # noqa: F811
    store._data["profiles"]["Old"] = {"avg_duration": 5400.0}
    store._data["past_cycles"] = [_cyc("n", None, 2000, dur=5000)]
    for name in ("async_rebuild_envelope", "async_enforce_retention", "async_save",
                 "async_smart_process_history"):
        setattr(store, name, AsyncMock())
    await store.assign_profile_to_cycle("n", "Old")
    assert store.get_profiles()["Old"]["set_duration"] == 5400.0


# --- Import: a Replace keeps the history it cannot refill -----------------------------------

async def test_a_replace_whose_rows_cannot_be_inserted_keeps_the_history(store) -> None:  # noqa: F811
    """One row with a meta Step 3 cannot read, one with no usable length: the guard
    passed on the first, so Replace cleared the history and saved it empty."""
    mine = {**_cyc("mine", "Cotton 40", 2000)}
    store._data["profiles"]["Cotton 40"] = {"avg_duration": 3600.0}
    store._data["past_cycles"] = [mine]
    on_replace = MagicMock()
    payload = _payload(profiles={"Cotton 40": {"avg_duration": 3600}}, past=[
        {**_cyc("p1", "Cotton 40", 2000), "meta": "recorder"},
        {**_cyc("p2", "Cotton 40", 2000), "duration": "bad"},
    ])
    try:
        await store.async_import_data_selective(
            payload, selection={"categories": ["real_cycles"]}, mode="replace",
            cycle_destination="real_history", local_device_type="washing_machine",
            on_replace=on_replace,
        )
    except ValueError:
        pass
    assert [c["id"] for c in store.get_past_cycles()] == ["mine"]
    on_replace.assert_not_called()


async def test_a_replace_with_one_insertable_row_still_runs(store) -> None:  # noqa: F811
    store._data["profiles"]["Cotton 40"] = {"avg_duration": 3600.0}
    store._data["past_cycles"] = [{**_cyc("mine", "Cotton 40", 2000)}]
    payload = _payload(profiles={"Cotton 40": {"avg_duration": 3600}}, past=[
        {**_cyc("p1", "Cotton 40", 2000), "meta": "recorder"},
        _cyc("p3", "Cotton 40", 2100),
    ])
    summary = await store.async_import_data_selective(
        payload, selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine",
    )
    assert summary["real_cycles_imported"] == 1
    assert [c["meta"]["imported_from"] for c in store.get_past_cycles()] == ["p3"]


# --- Import: a backfill row with no usable length is skipped --------------------------------

async def test_a_backfill_row_with_no_usable_length_is_skipped(store) -> None:  # noqa: F811
    bad = {**_cyc("b1", "New", 2000), "duration": "bad"}
    good = {**_cyc("b2", "New", 2000), "start_time": "2023-01-02T10:00:00+00:00",
            "duration": "3600"}
    summary = await store.async_import_data_selective(
        _payload(extra={"backfill_cycles": [bad, good]}),
        selection={"categories": ["backfill_cycles"]}, local_device_type="washing_machine",
    )
    assert summary["backfill_cycles_imported"] == 1
    [row] = store.get_backfill_cycles()
    assert row["meta"]["imported_from"] == "b2" and row["duration"] == 3600.0


async def test_a_replace_whose_insert_fails_keeps_the_history(store) -> None:  # noqa: F811
    store._data["profiles"]["Cotton 40"] = {"avg_duration": 3600.0}
    store._data["past_cycles"] = [{**_cyc("mine", "Cotton 40", 2000)}]
    payload = _payload(profiles={"Cotton 40": {"avg_duration": 3600}},
                       past=[_cyc("p3", "Cotton 40", 2100)])
    # The Replace guard probes the first row (round 26), then the real insert fails.
    with patch.object(store, "_add_cycle_data", side_effect=[None, RuntimeError("boom")]):
        summary = await store.async_import_data_selective(
            payload, selection={"categories": ["real_cycles"]}, mode="replace",
            cycle_destination="real_history", local_device_type="washing_machine",
        )
    assert summary["real_cycles_imported"] == 0
    assert [c["id"] for c in store.get_past_cycles()] == ["mine"]


# --- An imported envelope whose time grid runs backwards is not read --------------------------

def test_an_unsorted_time_grid_gives_no_phase_estimate() -> None:
    import logging

    from custom_components.ha_washdata import progress

    env = {"avg": [1.0, 2.0, 3.0, 4.0], "min": [0.0] * 4, "max": [5.0] * 4,
           "time_grid": [0.0, 60.0, 30.0, 90.0], "target_duration": 90.0}
    log = logging.getLogger(__name__)
    assert progress._parse_phase_envelope(env, "P", log) is None  # noqa: SLF001
    env["time_grid"] = [0.0, 30.0, 60.0, float("nan")]
    assert progress._parse_phase_envelope(env, "P", log) is None  # noqa: SLF001
    env["time_grid"] = [0.0, 30.0, 60.0, 90.0]
    assert progress._parse_phase_envelope(env, "P", log) is not None  # noqa: SLF001


def test_an_unsorted_time_grid_gives_no_energy_fraction() -> None:
    from custom_components.ha_washdata import progress

    env = {"avg": [1.0, 2.0, 3.0, 4.0], "time_grid": [0.0, 60.0, 30.0, 90.0], "updated": "x"}
    store = types.SimpleNamespace(get_envelope=lambda _p: env)
    assert progress.envelope_energy_fraction(store, "P", 50.0) is None
    env2 = {**env, "time_grid": [0.0, 30.0, 60.0, 90.0], "updated": "y"}
    store2 = types.SimpleNamespace(get_envelope=lambda _p: env2)
    assert progress.envelope_energy_fraction(store2, "P", 50.0) is not None


# --- Two pauses that resume at one offset keep the long one's need ----------------------------

def test_a_duplicate_resume_offset_keeps_the_long_pause_need() -> None:
    """A stored trace with repeated offsets: the zero-length pause after the long
    one has the same resume key, and replaced its need with 0, so a pause both
    settings close at the same wait read as a new matched split."""
    from custom_components.ha_washdata.const import (
        CONF_END_ENERGY_THRESHOLD,
        CONF_MIN_OFF_GAP,
        CONF_OFF_DELAY,
        CONF_START_THRESHOLD_W,
        CONF_STOP_THRESHOLD_W,
    )
    from custom_components.ha_washdata.suggestion_engine import SuggestionEngine

    pts = [(0.0, 100.0), (10.0, 0.0), (150.0, 100.0), (150.0, 0.0), (150.0, 100.0),
           (300.0, 100.0), (310.0, 0.0)]
    base = {CONF_STOP_THRESHOLD_W: 2.0, CONF_START_THRESHOLD_W: 3.0, CONF_OFF_DELAY: 20,
            CONF_MIN_OFF_GAP: 180, CONF_END_ENERGY_THRESHOLD: 0.05}
    store = MagicMock()
    store.get_past_cycles.return_value = []
    store.get_profiles.return_value = {}
    store.get_suggestions.return_value = {}
    eng = SuggestionEngine(None, "e", store, device_type="washing_machine").for_job(
        options=dict(base)
    )
    judged = {**base, CONF_OFF_DELAY: 100}
    assert eng._new_matched_split_moments([pts], base, judged) == frozenset()  # noqa: SLF001


# --- Apply announces a withdrawal on every exit -----------------------------------------------

async def test_a_refused_apply_still_announces_what_it_withdrew(hass) -> None:
    """The stored fix Stop 6 / Start 7.5 on Start 2.3 / Stop 1.8: the fresh check
    withdrew the Start entry, and the Stop left alone was refused, so the handler
    returned before announcing the withdrawal; the Suggested Settings sensor (no
    polling) kept showing the deleted entry."""
    from custom_components.ha_washdata import ws_api
    from custom_components.ha_washdata.const import CONF_START_THRESHOLD_W, CONF_STOP_THRESHOLD_W

    from tests.test_audit_settings_515_threshold_pair import WM, _entry

    entry = _entry(hass, {CONF_START_THRESHOLD_W: 2.3, CONF_STOP_THRESHOLD_W: 1.8})
    suggestions = {
        CONF_STOP_THRESHOLD_W: {"value": 6.0, "owner": "standby_floor"},
        CONF_START_THRESHOLD_W: {"value": 7.5, "cascade": True},
    }
    manager = MagicMock()
    manager.device_type = WM
    manager.profile_store.get_suggestions.return_value = suggestions
    manager.profile_store.get_locked_suggestions.return_value = []
    manager.profile_store.get_lifetime_cycle_count.return_value = 10
    manager.profile_store.async_save = AsyncMock()
    engine = manager.learning_manager.suggestion_engine.for_job.return_value
    engine.generate_standby_floor_suggestions.return_value = {
        k: v for k, v in suggestions.items() if not v.get("cascade")
    }
    engine._with_cascades.side_effect = lambda _proposed: dict(suggestions)

    async def _withdraw_start(_hass: Any, _mgr: Any, _visible: Any, updates: dict) -> list[str]:
        updates.pop(CONF_START_THRESHOLD_W, None)
        return [CONF_START_THRESHOLD_W]

    connection = MagicMock()
    with patch.object(ws_api, "_get_manager", return_value=manager), patch.object(
        ws_api, "_record_option_changes", AsyncMock()
    ), patch.object(ws_api, "_drop_unsafe_end_gate_updates", _withdraw_start):
        await ws_api.ws_apply_suggestions.__wrapped__(
            hass, connection,
            {"id": 1, "entry_id": entry.entry_id,
             "keys": [CONF_STOP_THRESHOLD_W, CONF_START_THRESHOLD_W]},
        )
    assert connection.send_error.call_args.args[1] == "invalid_threshold_pair"
    manager.profile_store.delete_suggestion.assert_called_with(CONF_START_THRESHOLD_W)
    manager.notify_update.assert_called_once()
    assert entry.options[CONF_STOP_THRESHOLD_W] == 1.8


# --- Hiding the panel also clears show_in_sidebar where HA has it -----------------------------

def test_hiding_the_panel_clears_show_in_sidebar_where_ha_has_it(hass) -> None:
    """HA 2026.5+ reapplies an admin's saved title after registration: a null title
    alone left the entry in the sidebar, as show_in_sidebar stayed true."""
    from homeassistant.components import frontend as ha_frontend

    from custom_components.ha_washdata import frontend as wd_front

    calls: list[dict[str, Any]] = []

    def _new_ha(hass_: Any, component_name: str, sidebar_title: Any = None,
                sidebar_icon: Any = None, sidebar_default_visible: bool = True,
                frontend_url_path: Any = None, config: Any = None, require_admin: bool = False,
                *, update: bool = False, config_panel_domain: Any = None,
                show_in_sidebar: bool = True) -> None:
        calls.append({"title": sidebar_title, "show": show_in_sidebar})

    def _old_ha(hass_: Any, component_name: str, sidebar_title: Any = None,
                sidebar_icon: Any = None, sidebar_default_visible: bool = True,
                frontend_url_path: Any = None, config: Any = None, require_admin: bool = False,
                *, update: bool = False, config_panel_domain: Any = None) -> None:
        calls.append({"title": sidebar_title})

    hass.data[wd_front.PANEL_KWARGS_KEY] = {"component_name": "custom",
                                            "frontend_url_path": "ha-washdata"}
    hass.data[wd_front.PANEL_REGISTERED_KEY] = True
    with patch.object(ha_frontend, "async_register_built_in_panel", _new_ha):
        assert wd_front.async_update_panel_sidebar(hass, False) is True
        assert wd_front.async_update_panel_sidebar(hass, True) is True
    with patch.object(ha_frontend, "async_register_built_in_panel", _old_ha):
        assert wd_front.async_update_panel_sidebar(hass, False) is True
    assert calls == [{"title": None, "show": False}, {"title": "WashData", "show": True},
                     {"title": None}]


# --- devtools/suggestion_loop_eval.py -------------------------------------------------------

def _sle() -> Any:
    from tests.test_suggestion_loop_eval import loop

    return loop


def test_relabel_clears_the_duration_override_of_a_cut_trace() -> None:
    """Cut at its last activity, the trace kept the copied manual_duration, which
    the envelope build prefers: the relabel arm learned the old length."""
    from tests.test_suggestion_loop_eval import _hand_end

    c = {**_hand_end(10, "m"), "manual_duration": 2400.0}
    out, n = _sle().relabel_hand_ends([c], 2.0, 180.0, "quiet")
    assert n == 1 and "manual_duration" not in out[0]
    out, n = _sle().relabel_hand_ends([c], 2.0, 180.0, "all", "dishwasher")
    assert n == 1 and out[0]["manual_duration"] == 2400.0  # kept whole: kept


def test_the_mute_probe_leaves_out_the_keys_no_one_can_mute() -> None:
    """A correction key cannot be muted, so Apply all still writes it: the probe
    counted that as a muted key Apply all changed."""
    from custom_components.ha_washdata.const import (
        CONF_OFF_DELAY,
        CONF_STOP_THRESHOLD_W,
        CORRECTION_KEYS,
    )

    probe = _sle()._lock_probe(None, None, {}, "washing_machine", sorted(CORRECTION_KEYS))
    assert probe == {"locked": [], "stored_by_cascade": [], "applied": []}
    assert _sle()._mutable_locks([CONF_STOP_THRESHOLD_W, CONF_OFF_DELAY]) == [CONF_OFF_DELAY]
