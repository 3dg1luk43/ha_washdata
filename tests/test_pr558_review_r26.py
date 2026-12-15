"""PR #558 review, round 26: the findings, each reproduced."""
# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import logging
import types
from datetime import timedelta
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from tests.test_import_selective import _cyc, _payload, mock_hass, store  # noqa: F401


# --- A switch a fraction of a second before the programme's end is not spent ----------------

def test_a_switch_event_keeps_the_programme_time_unrounded() -> None:
    """299.96 s into a 300 s programme was reported as 300.0, which the margin
    harness then counted as a switch to a spent programme."""
    from tests.test_pr558_review_r8 import _sim  # noqa: PLC0415

    sim = _sim(stalled_s=0.04)
    sim.cursor = {"t": 300.0}
    result = types.SimpleNamespace(
        is_confident_mismatch=False, is_ambiguous=False, best_profile="B", candidates=[]
    )
    sim._report_tick("A", False, False, result)  # noqa: SLF001
    (event,) = [e for e in sim.events if e["type"] == "match_changed"]
    assert event["programme_s"] == pytest.approx(299.96)
    assert event["programme_s"] < 300.0


# --- A store replaced during the Stop Threshold sweep keeps its envelopes ---------------------

async def test_a_store_replaced_mid_sweep_ends_the_stop_threshold_rebuild() -> None:
    """An import replaced the store while A's build awaited; the sweep went on to B,
    whose imported envelope had no runs, and deleted it."""
    from custom_components.ha_washdata.manager import WashDataManager  # noqa: PLC0415

    built: list[str] = []
    ps = types.SimpleNamespace(_data_generation=3, async_save=AsyncMock())
    ps.async_traced_evidence_profiles = AsyncMock(return_value={"A", "B"})

    async def rebuild(name: str, *, keep_saved: bool = False) -> bool:
        built.append(name)
        if name == "A":
            ps._data_generation += 1  # the import swapped the store meanwhile
        return True

    ps.async_rebuild_envelope = rebuild
    await WashDataManager._async_rebuild_envelopes_and_save(  # noqa: SLF001
        types.SimpleNamespace(profile_store=ps), traced_only=True
    )
    assert built == ["A"]


# --- A Replace whose rows cannot be inserted is refused before the restore point ------------

async def test_a_replace_row_the_insert_refuses_keeps_the_restore_point(store) -> None:  # noqa: F811
    """``power_data: 1`` passed the preflight, the restore point was saved over, the
    insert failed and history was put back: the earlier import could not be undone."""
    store._data["profiles"]["Cotton 40"] = {"avg_duration": 3600.0}
    store._data["past_cycles"] = [{**_cyc("mine", "Cotton 40", 2000)}]
    bad = {**_cyc("p1", "Cotton 40", 2000), "duration": 300, "power_data": 1}
    snap = AsyncMock(return_value=True)
    with patch.object(store, "async_save_pre_import_snapshot", snap), pytest.raises(ValueError):
        await store.async_import_data_selective(
            _payload(profiles={"Cotton 40": {"avg_duration": 3600}}, past=[bad]),
            selection={"categories": ["real_cycles"]}, mode="replace",
            cycle_destination="real_history", local_device_type="washing_machine",
        )
    snap.assert_not_awaited()
    assert [c["id"] for c in store.get_past_cycles()] == ["mine"]


async def test_a_replace_with_an_insertable_row_still_saves_the_restore_point(store) -> None:  # noqa: F811
    store._data["profiles"]["Cotton 40"] = {"avg_duration": 3600.0}
    store._data["past_cycles"] = [{**_cyc("mine", "Cotton 40", 2000)}]
    snap = AsyncMock(return_value=True)
    with patch.object(store, "async_save_pre_import_snapshot", snap):
        summary = await store.async_import_data_selective(
            _payload(profiles={"Cotton 40": {"avg_duration": 3600}},
                     past=[_cyc("p3", "Cotton 40", 2100)]),
            selection={"categories": ["real_cycles"]}, mode="replace",
            cycle_destination="real_history", local_device_type="washing_machine",
        )
    snap.assert_awaited_once()
    assert summary["real_cycles_imported"] == 1


# --- An envelope with oversized bands and no time grid gives no phase estimate ----------------

def test_oversized_bands_without_a_time_grid_are_not_read() -> None:
    from custom_components.ha_washdata import progress  # noqa: PLC0415
    from custom_components.ha_washdata.const import MAX_ALIGN_GRID_POINTS  # noqa: PLC0415

    log = logging.getLogger(__name__)
    n = MAX_ALIGN_GRID_POINTS + 1
    env = {"avg": [1.0] * n, "min": [0.0] * n, "max": [2.0] * n, "target_duration": 600.0}
    assert progress._parse_phase_envelope(env, "P", log) is None  # noqa: SLF001
    n = MAX_ALIGN_GRID_POINTS
    env = {"avg": [1.0] * n, "min": [0.0] * n, "max": [2.0] * n, "target_duration": 600.0}
    assert progress._parse_phase_envelope(env, "P", log) is not None  # noqa: SLF001


# --- Apply judges the Stop Threshold it writes, not the unrounded one -----------------------

async def test_apply_rechecks_a_correction_rounded_on_its_way_to_the_write(
    hass: HomeAssistant,
) -> None:
    """A kW sensor's floor of 0.00046 passed the split check; Apply writes 0.0005
    (4 dp) and reused that verdict, though 0.0005 put a pause under Stop."""
    from custom_components.ha_washdata import ws_api  # noqa: PLC0415
    from custom_components.ha_washdata.const import CONF_STOP_THRESHOLD_W  # noqa: PLC0415
    from custom_components.ha_washdata.suggestion_engine import (  # noqa: PLC0415
        OWNER_STANDBY_FLOOR,
    )

    judged: list[dict] = []

    class _Engine:
        def generate_standby_floor_suggestions(self) -> dict:
            return {CONF_STOP_THRESHOLD_W: {"value": 0.00046, "owner": OWNER_STANDBY_FLOOR}}

        def generate_start_threshold_suggestions(self) -> dict:
            return {}

        def _with_cascades(self, proposed: dict) -> dict:
            return proposed

        def check_correction(self, values: dict):
            judged.append(dict(values))
            return types.SimpleNamespace(ok=values[CONF_STOP_THRESHOLD_W] == 0.00046)

    store_ = types.SimpleNamespace(
        get_past_cycles=lambda: [], has_real_profiles=False, status_generation=0,
    )
    manager = types.SimpleNamespace(
        profile_store=store_,
        learning_manager=types.SimpleNamespace(
            suggestion_engine=types.SimpleNamespace(for_job=_Engine)
        ),
    )
    visible = {CONF_STOP_THRESHOLD_W: {"value": 0.0005, "owner": OWNER_STANDBY_FLOOR}}
    updates = {CONF_STOP_THRESHOLD_W: 0.0005}
    drops = await ws_api._drop_unsafe_end_gate_updates(  # noqa: SLF001
        hass, manager, visible, updates
    )
    assert drops == [CONF_STOP_THRESHOLD_W]
    assert judged and judged[-1] == {CONF_STOP_THRESHOLD_W: 0.0005}


# --- The closed loop learns nothing from a replay that kept no cycle -------------------------

async def test_a_replay_that_kept_no_end_takes_no_learning_step(monkeypatch) -> None:
    from devtools import closed_loop_eval as cl  # noqa: PLC0415

    st = types.SimpleNamespace(
        async_rebuild_envelope=AsyncMock(),
        async_match_profile=AsyncMock(return_value=cl._no_match()),  # noqa: SLF001
        get_profiles=lambda: {},
    )
    mgr = types.SimpleNamespace(_learning_confidence=0.5, device_type="washing_machine")
    monkeypatch.setattr(cl.E, "base_data", lambda _dev: {"profiles": {}})
    monkeypatch.setattr(cl.E, "fresh_store", lambda *_a: (st, mgr))
    monkeypatch.setattr(cl.E, "query_points", lambda _c: [(float(i), 100.0) for i in range(40)])
    monkeypatch.setattr(cl.E, "cycle_duration", lambda *_a: 39.0)
    monkeypatch.setattr(cl, "_learning_pass", lambda _m: object())
    monkeypatch.setattr(cl, "_live_end", lambda *_a: False)
    steps: list[int] = []

    async def _step(*_a, **_k):
        steps.append(1)
        return "A", False, False

    monkeypatch.setattr(cl, "_shipped_step", _step)
    arm = sorted(cl.ANSWER_SHARE)[0]
    seq = [{"profile_name": "A"}, {"profile_name": "A"}]
    _t, rows = await cl.run_arm(types.SimpleNamespace(path="x"), arm, seq, [], {}, live_commit=True)
    assert steps == []
    assert len(rows) == 2 and all(r["no_end"] is True and r["lab"] is None for r in rows)


def test_live_end_tells_a_discarded_piece_from_no_commit(monkeypatch) -> None:
    from custom_components.ha_washdata import playground  # noqa: PLC0415
    from devtools import closed_loop_eval as cl  # noqa: PLC0415

    mgr = types.SimpleNamespace(
        config_entry=types.SimpleNamespace(data={}, options={}),
        detector=types.SimpleNamespace(config=None),
    )
    out = {"outcome": {"detected": False, "matched_profile": "A"}}
    monkeypatch.setattr(playground, "simulate_cycle_detail", lambda *_a, **_k: out)
    assert cl._live_end(None, mgr, {}) is False  # noqa: SLF001
    out["outcome"] = {"detected": True, "matched_profile": None}
    assert cl._live_end(None, mgr, {}) == (None, None)  # noqa: SLF001


# --- The Playground's underrun warning uses the live boundary --------------------------------

def test_the_replay_underrun_warning_uses_the_live_boundary() -> None:
    from custom_components.ha_washdata import playground  # noqa: PLC0415
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CYCLE_OVERRUN_ANOMALY_RATIO,
        CYCLE_UNDERRUN_ANOMALY_RATIO,
    )

    assert playground._duration_alert(CYCLE_UNDERRUN_ANOMALY_RATIO) is None  # noqa: SLF001
    below = playground._duration_alert(CYCLE_UNDERRUN_ANOMALY_RATIO - 0.001)  # noqa: SLF001
    assert below is not None and below["code"] == "underrun"
    over = playground._duration_alert(CYCLE_OVERRUN_ANOMALY_RATIO)  # noqa: SLF001
    assert over is not None and over["code"] == "overrun"
    assert playground._duration_alert(1.0) is None  # noqa: SLF001


# --- Harness input checks ---------------------------------------------------------------------

def test_row_trace_refuses_an_empty_cycle_selector() -> None:
    """``abc123,`` held an empty selector, which every id starts with."""
    from devtools import end_gate_row_trace as rt  # noqa: PLC0415

    assert rt._selectors("abc123,") is None  # noqa: SLF001
    assert rt._selectors(" ,abc") is None  # noqa: SLF001
    assert rt._selectors("abc, def") == ["abc", "def"]  # noqa: SLF001


def test_rows_with_no_cycle_id_are_never_paired() -> None:
    from devtools import end_gate_eval as eg  # noqa: PLC0415

    rows = [{"export": "x", "id": None}, {"export": "x", "id": "None"},
            {"export": "x", "id": ""}, {"export": "x", "id": "c1"}]
    by, shared = eg._rows_by_key(rows)  # noqa: SLF001
    assert list(by) == [("x", "c1")]
    assert len(shared) == 3


def test_a_cadence_whose_jitter_range_overflows_is_refused() -> None:
    from devtools import end_gate_eval as eg  # noqa: PLC0415

    with pytest.raises(ValueError):
        eg._parse_cadence("1.5e308:1e308")  # noqa: SLF001
    assert eg._parse_cadence("30:5") == (30.0, 5.0)  # noqa: SLF001


def test_rowdiff_escapes_a_pipe_in_a_table_cell() -> None:
    from devtools import end_gate_rowdiff as rd  # noqa: PLC0415

    assert rd._cell("Wash | Rinse") == "Wash \\| Rinse"  # noqa: SLF001
    assert rd._cell(None) == "None"  # noqa: SLF001


def test_relabel_promotion_reads_the_exports_evidence_selection() -> None:
    """With real cycles excluded from the evidence, the live store reads no
    programme length from them; the loop's view still promoted against them."""
    from tests.test_suggestion_loop_eval import _hand_end, loop  # noqa: PLC0415

    c = {**_hand_end(10, "s"), "profile_name": "Quick"}
    runs = [{"id": f"r{i}", "profile_name": "Quick", "status": "completed",
             "duration": 29 * 60.0, "termination_reason": "smart"} for i in range(2)]
    kw = {"interrupted_min_s": 600.0, "completion_min_s": 3600.0}
    out, _n = loop.relabel_hand_ends([*runs, c], 2.0, 180.0, "quiet", **kw)
    assert out[-1]["status"] == "completed"
    out, _n = loop.relabel_hand_ends(
        [*runs, c], 2.0, 180.0, "quiet", **kw, evidence_sources=("reference_cycles",)
    )
    assert out[-1]["status"] == "interrupted"
    view = loop._LabelledLengths(runs, evidence_sources=("reference_cycles",))  # noqa: SLF001
    assert view.without(runs[0])._evidence_sources == ("reference_cycles",)  # noqa: SLF001


# --- The settings history keeps another writer's row when a save fails ------------------------

async def test_a_failed_changelog_save_rolls_back_only_its_own_row(store) -> None:  # noqa: F811
    calls = 0

    async def save() -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            # A Settings save lands while the odometer row's save awaits.
            await store.async_record_settings_changes(
                [{"key": "min_power", "old": 1.0, "new": 2.0, "source": "user"}]
            )
            raise OSError("disk full")

    with patch.object(store, "async_save", side_effect=save), pytest.raises(OSError):
        await store.async_record_settings_changes(
            [{"key": "cycle_count_offset", "old": 0, "new": 5, "source": "user"}]
        )
    keys = [r["key"] for r in store.get_settings_changelog()]
    assert keys == ["min_power"]
    assert set(store.get_settings_sources()) == {"min_power"}


async def test_a_cancelled_changelog_save_rolls_its_row_back(store) -> None:  # noqa: F811
    import asyncio  # noqa: PLC0415

    with patch.object(store, "async_save", side_effect=asyncio.CancelledError), \
            pytest.raises(asyncio.CancelledError):
        await store.async_record_settings_changes(
            [{"key": "min_power", "old": 1.0, "new": 2.0, "source": "user"}]
        )
    assert store.get_settings_changelog() == []
    assert store.get_settings_sources() == {}


# --- One unreadable stored duration does not hide the programme's median ----------------------

def test_one_unreadable_duration_keeps_the_programme_median(store) -> None:  # noqa: F811
    store._data["past_cycles"] = [
        {"id": "a", "profile_name": "Eco", "status": "completed", "duration": 420.0},
        {"id": "b", "profile_name": "Eco", "status": "completed", "duration": 420.0},
        {"id": "c", "profile_name": "Eco", "status": "completed", "duration": "bad"},
    ]
    assert store.get_profile_median_duration("Eco", completed_only=True) == 420.0
    assert store.get_profile_median_duration("Eco") == 420.0


# --- A merge keeps a consumed part's cadence exclusion ---------------------------------------

async def test_a_merge_with_a_part_outside_the_cadence_model_stays_out(store) -> None:  # noqa: F811
    from tests.test_issue_471_split_merge_cost import START, _cycle  # noqa: PLC0415

    first = _cycle("a", START, [[float(t), 2000.0] for t in range(0, 1801, 30)])
    second = _cycle("b", START + timedelta(seconds=2400),
                    [[float(t), 1000.0] for t in range(0, 1801, 30)], no_cadence=True)
    store._data["past_cycles"] = [first, second]
    merged_id = await store.apply_merge_interactive(["a", "b"], None)
    (merged,) = [c for c in store.get_past_cycles() if c["id"] == merged_id]
    assert merged.get("no_cadence") is True


# --- A failed sidebar save restores the published choice ---------------------------------------

async def test_a_failed_sidebar_save_restores_the_choice_a_panel_save_replaced(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    from custom_components.ha_washdata import ws_api  # noqa: PLC0415

    await setup_washdata_entry()

    async def save(h: HomeAssistant) -> None:
        # A panel settings save publishes a copy of the panel config meanwhile.
        data = h.data[ws_api._PANEL_DATA_KEY]["data"]  # noqa: SLF001
        data["panel"] = dict(data["panel"])
        raise OSError("disk full")

    with patch.object(ws_api, "_save_panel_data", side_effect=save):
        assert await ws_api.async_set_panel_in_sidebar(hass, False) is False
    assert ws_api.panel_in_sidebar(hass) is True


async def test_an_unchanged_form_retries_the_saved_sidebar_choice(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    """Form A opened with the panel shown; form B hid it and applying failed. Form A
    then saved only Min Power and, as the retry, wrote its stale "shown"."""
    from homeassistant.data_entry_flow import FlowResultType  # noqa: PLC0415

    from custom_components.ha_washdata import frontend  # noqa: PLC0415
    from custom_components.ha_washdata.ws_api import panel_in_sidebar  # noqa: PLC0415

    first = await setup_washdata_entry("Washer", power_sensor="sensor.washer_power")
    second = await setup_washdata_entry("Dryer", power_sensor="sensor.dryer_power")
    forms = []
    for entry in (first, second):
        result = await hass.config_entries.options.async_init(entry.entry_id)
        defaults = {
            k.schema: (k.default() if callable(k.default) else k.default)
            for k in result["data_schema"].schema if hasattr(k, "default")
        }
        forms.append((result["flow_id"], defaults))
    (fid_a, def_a), (fid_b, def_b) = forms
    applied: list[bool] = []

    def update(_hass, shown, **_kw):
        applied.append(shown)
        return False if len(applied) == 1 else True

    with patch.object(frontend, "async_update_panel_sidebar", side_effect=update):
        res = await hass.config_entries.options.async_configure(
            fid_b, {**def_b, "show_in_sidebar": False}
        )
        assert res["type"] is FlowResultType.FORM  # not applied: the form says so
        res = await hass.config_entries.options.async_configure(fid_a, {**def_a, "min_power": 3.0})
        assert res["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    assert applied == [False, False]
    assert panel_in_sidebar(hass) is False


# --- "Stop reminding" leaves Unloaded working on another phone --------------------------------

async def test_unloaded_still_works_after_stop_reminding(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    from custom_components.ha_washdata.const import CONF_NOTIFY_UNLOAD_REPEAT  # noqa: PLC0415
    from tests.test_item_752_unloaded_action import _reminded, _tap  # noqa: PLC0415

    _entry, manager, _ = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_UNLOAD_REPEAT: True}
    )
    action = manager._unload_done_action_id  # noqa: SLF001
    await _tap(hass, manager._unload_dismiss_action_id)  # noqa: SLF001
    assert manager._unload_nag_dismissed is True  # noqa: SLF001
    assert manager.is_clean_state is True
    await _tap(hass, action)
    assert manager.is_clean_state is False


# --- A restored load's door check also holds the next repeat ---------------------------------

async def test_a_due_repeat_waits_for_the_restored_door_check(hass: HomeAssistant) -> None:
    from tests.test_item_752_standalone_unload_reminder import (  # noqa: PLC0415
        _enter_clean,
        _make,
        _reminders,
    )

    hass.states.async_set("binary_sensor.door", "unavailable")
    mgr = _make(hass, door="binary_sensor.door", delay_min=1, repeat=True, reset_s=86400)
    _enter_clean(mgr)
    mgr._notified_clean_laundry = True  # noqa: SLF001
    record = {**mgr._clean_state_record(), "notified": True, "held": True}  # noqa: SLF001
    mgr._is_clean_state = False  # noqa: SLF001
    assert mgr._apply_clean_record(record)  # noqa: SLF001
    await hass.async_block_till_done()
    now = dt_util.utcnow()
    mgr._last_unload_nag_time = now - timedelta(minutes=10)  # noqa: SLF001
    count = mgr._unload_nag_count  # noqa: SLF001
    await mgr._handle_state_expiry(now)  # noqa: SLF001
    assert _reminders(mgr) == 0, "a repeat went out before the door reported"
    assert mgr._held_reminder_resend is True  # noqa: SLF001
    await mgr._handle_state_expiry(now + timedelta(seconds=601))  # noqa: SLF001
    assert _reminders(mgr) == 1
    assert mgr._unload_nag_count == count, "the held reminder took a repeat slot"  # noqa: SLF001


# --- One unreadable linked chart folder does not hide another's charts -----------------------

def test_a_linked_chart_folder_listing_error_checks_the_rest(tmp_path, monkeypatch, caplog) -> None:
    from custom_components.ha_washdata import frontend  # noqa: PLC0415

    (tmp_path / "feedback").mkdir()
    (tmp_path / "profiles").mkdir()
    (tmp_path / "profiles" / "profile_eco.svg").write_text("<svg/>")
    real = frontend.os.listdir

    def listdir(path):
        if str(path).endswith("feedback"):
            raise PermissionError("denied")
        return real(path)

    monkeypatch.setattr(frontend.os, "listdir", listdir)
    with caplog.at_level(logging.WARNING):
        frontend._warn_linked_charts(str(tmp_path), frontend.LEGACY_SVG_PATTERNS)  # noqa: SLF001
    assert "delete them by hand" in caplog.text


# --- A blueprint's .nan default is the same value -------------------------------------------

def test_a_nan_default_compares_equal_to_itself() -> None:
    from custom_components.ha_washdata import blueprint_catalog as bc  # noqa: PLC0415

    nan = float("nan")
    assert bc._same(nan, float("nan")) is True  # noqa: SLF001
    assert bc._same({"default": nan}, {"default": float("nan")}) is True  # noqa: SLF001
    assert bc._same(nan, 1.0) is False  # noqa: SLF001
    assert bc._same(True, 1) is False  # noqa: SLF001
