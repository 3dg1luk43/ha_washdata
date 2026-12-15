"""PR #558 CodeRabbit review round 32: reproducers."""

from __future__ import annotations

from typing import Any

import pytest

from custom_components.ha_washdata.const import STATE_RUNNING
from tests.test_import_selective import mock_hass, store  # noqa: F401 - fixtures
from tests.test_item_753_finish import run  # noqa: F401 - fixture

# A well-formed time that underflows on the conversion to UTC.
UNDERFLOW = "0001-01-01T00:00:00+01:00"


@pytest.mark.parametrize("key", ["user_pause_since", "quiet_pulse_run"])
def test_a_time_that_underflows_in_utc_keeps_the_cycle(run: Any, key: str) -> None:  # noqa: F811
    """The parser accepted it and the UTC conversion ran outside the guard, so the
    OverflowError reset the restore to Off; the field is optional and is dropped."""
    from custom_components.ha_washdata.cycle_detector import CycleDetector
    from tests.test_item_753_finish import WASH_S, _cfg

    r = run("washing_machine", matched=False)
    r.feed(500.0, WASH_S / 2)
    value: Any = [UNDERFLOW, 30.0] if key == "quiet_pulse_run" else UNDERFLOW
    snap = {**r.det.get_state_snapshot(), "state": STATE_RUNNING, key: value}
    det = CycleDetector(_cfg("washing_machine"), lambda *_: None, lambda *_: None)
    assert det.restore_state_snapshot(snap)
    assert det.state == STATE_RUNNING


def test_a_run_dated_at_the_calendar_end_keeps_its_future_start() -> None:
    """The seven-day span deadline overflowed first and the whole helper returned
    None, so the run stamped ahead of the clock lost its own deadline (its start)."""
    from datetime import datetime, timezone

    from custom_components.ha_washdata.usage_stats import usage_next_change

    now = datetime(2026, 12, 13, tzinfo=timezone.utc)

    def due(year: int) -> Any:
        run = {"start_time": f"{year}-12-30T00:00:00+00:00", "status": "completed"}
        return usage_next_change([run], now)

    assert due(9998) is not None
    assert due(9999) == due(9998)


async def test_a_malformed_previous_run_still_schedules_the_save(hass) -> None:
    """``{"data": 7}`` made the delay raise after the pending flag was set, so no
    save was ever scheduled for the rest of the recording."""
    from tests.test_issue_563_recorder_saves import _recorder

    rec = _recorder(hass)
    await rec.start_recording()
    rec._last_run = {"data": 7}  # noqa: SLF001
    rec.process_reading(500.0)
    rec._store.async_delay_save.assert_called_once()  # noqa: SLF001


async def test_an_unload_during_the_delayed_write_saves_the_latest_buffer(hass) -> None:
    """HA took the data (the pending flag cleared) and is still writing it when the
    entry unloads: the flush skipped, and the next setup could load the older file."""
    from tests.test_issue_563_recorder_saves import _recorder

    rec = _recorder(hass)
    await rec.start_recording()
    rec._store.async_save.reset_mock()  # noqa: SLF001
    rec.process_reading(500.0)
    rec._store.async_delay_save.call_args.args[0]()  # HA takes the data  # noqa: SLF001
    await rec.async_flush(retire=True)
    rec._store.async_save.assert_awaited_once()  # noqa: SLF001


def test_an_oversized_envelope_is_rejected_unread_and_once(monkeypatch, caplog) -> None:
    """Four 200,000-point bands were converted before the length check, and the
    rejection was not cached, so every live estimate converted them again."""
    import logging
    from unittest.mock import MagicMock

    from custom_components.ha_washdata import progress as P
    from custom_components.ha_washdata.const import MAX_ALIGN_GRID_POINTS

    n = MAX_ALIGN_GRID_POINTS + 1
    # Values no conversion accepts: reading them would log "Invalid envelope format".
    env = {k: ["x"] * n for k in ("avg", "min", "max", "std")}
    env.update(target_duration=float(n), updated="r32")
    calls: list[int] = []
    real = P._parse_phase_envelope  # noqa: SLF001
    monkeypatch.setattr(P, "_parse_phase_envelope", lambda *a: calls.append(1) or real(*a))
    store = MagicMock()
    store.get_envelope.return_value = env
    trace = [(float(t), 500.0) for t in range(0, 600, 30)]
    with caplog.at_level(logging.DEBUG):
        assert P.estimate_phase_progress(store, trace, 600.0, "Big") is None
        assert P.estimate_phase_progress(store, trace, 600.0, "Big") is None
    assert "Invalid envelope format" not in caplog.text
    assert len(calls) == 1


async def test_the_options_flow_records_after_the_options_apply(hass, setup_washdata_entry) -> None:
    """The history row was written while the entry still held the old options (HA
    writes the flow's result after the step returns); a panel save landing during
    that write is still kept."""
    from unittest.mock import patch

    from homeassistant.const import CONF_NAME

    from custom_components.ha_washdata import ws_api
    from custom_components.ha_washdata.const import (
        CONF_DEVICE_TYPE, CONF_MIN_POWER, CONF_OFF_DELAY, CONF_POWER_SENSOR,
    )
    entry = await setup_washdata_entry(options={CONF_MIN_POWER: 4.0})
    real = ws_api._record_option_changes  # noqa: SLF001
    seen: list[float] = []

    async def record(h, e, updates, source, **kw):
        if source == "reconfigure":
            seen.append(e.options.get(CONF_MIN_POWER))
            h.config_entries.async_update_entry(e, options={**e.options, CONF_OFF_DELAY: 777})
        await real(h, e, updates, source, **kw)

    form = {CONF_NAME: "Washer", CONF_DEVICE_TYPE: "washing_machine",
            CONF_POWER_SENSOR: "sensor.washer_power", CONF_MIN_POWER: 5.0}
    with patch.object(ws_api, "_record_option_changes", record):
        res = await hass.config_entries.options.async_init(entry.entry_id)
        await hass.config_entries.options.async_configure(res["flow_id"], form)
        await hass.async_block_till_done()
    assert seen == [5.0]
    assert entry.options[CONF_MIN_POWER] == 5.0
    assert entry.options[CONF_OFF_DELAY] == 777


async def test_a_failed_sidebar_change_keeps_the_submitted_fields(hass, setup_washdata_entry) -> None:
    """The error form was rebuilt from the saved entry, so the name, sensor and Min
    Power the user had just typed were lost."""
    from unittest.mock import AsyncMock, patch

    from homeassistant.const import CONF_NAME

    from custom_components.ha_washdata import ws_api
    from custom_components.ha_washdata.const import (
        CONF_DEVICE_TYPE, CONF_MIN_POWER, CONF_POWER_SENSOR,
    )
    entry = await setup_washdata_entry(options={CONF_MIN_POWER: 4.0})
    res = await hass.config_entries.options.async_init(entry.entry_id)
    shown = {str(k): k.default() for k in res["data_schema"].schema}["show_in_sidebar"]
    form = {CONF_NAME: "Renamed", CONF_DEVICE_TYPE: "washing_machine",
            CONF_POWER_SENSOR: "sensor.washer_power", CONF_MIN_POWER: 7.0,
            "show_in_sidebar": not shown}
    with patch.object(ws_api, "async_set_panel_in_sidebar", AsyncMock(return_value=False)):
        res = await hass.config_entries.options.async_configure(res["flow_id"], form)
    assert res["errors"] == {"base": "unknown"}
    defaults = {str(k): k.default() for k in res["data_schema"].schema}
    assert defaults[CONF_NAME] == "Renamed"
    assert defaults[CONF_MIN_POWER] == 7.0
    # Round 38: the disk refused it (nothing pending), so the submitted choice stays.
    assert defaults["show_in_sidebar"] is (not shown)


async def test_a_sidebar_choice_the_disk_refused_is_not_reported_saved(hass) -> None:
    """HA's Store logs a WriteError (a full disk) and returns normally: the panel
    was hidden and the form accepted, and a restart brought the old choice back."""
    from unittest.mock import patch

    from homeassistant.exceptions import HomeAssistantError

    from custom_components.ha_washdata import ws_api

    await ws_api.async_load_panel_config(hass)
    store = hass.data[ws_api._PANEL_DATA_KEY]["store"]  # noqa: SLF001
    assert await ws_api.async_set_panel_in_sidebar(hass, True)

    class WriteError(HomeAssistantError):
        pass

    with patch("homeassistant.helpers.storage.WriteError", WriteError), patch.object(
        store, "_async_write_data", side_effect=WriteError("disk full")
    ):
        assert not await ws_api.async_set_panel_in_sidebar(hass, False)
    assert ws_api.panel_in_sidebar(hass) is True
    # A save that lands is still reported saved.
    assert await ws_api.async_set_panel_in_sidebar(hass, False)
    assert ws_api.panel_in_sidebar(hass) is False


async def test_a_washdata_sidebar_change_clears_has_own_hide_setting(hass, monkeypatch) -> None:
    """HA 2026.5+ applies an admin's saved per-panel ``show_in_sidebar`` over the
    registration: a panel hidden there stayed hidden while WashData said shown.
    The newer WashData choice drops only that field; the title set there stays."""
    from unittest.mock import MagicMock

    from homeassistant.components import frontend as ha_frontend

    from custom_components.ha_washdata import frontend as wd_frontend

    monkeypatch.setattr(ha_frontend, "DATA_PANELS_CONFIG", "t_panels_config", raising=False)
    monkeypatch.setattr(ha_frontend, "DATA_PANELS_STORE", "t_panels_store", raising=False)
    monkeypatch.setattr(ha_frontend, "async_register_built_in_panel", MagicMock())
    store = MagicMock()
    hass.data["t_panels_config"] = {
        wd_frontend.PANEL_URL_PATH: {"show_in_sidebar": False, "title": "Laundry"},
        "other": {"show_in_sidebar": False},
    }
    hass.data["t_panels_store"] = store
    hass.data[wd_frontend.PANEL_REGISTERED_KEY] = True
    hass.data[wd_frontend.PANEL_KWARGS_KEY] = {"component_name": "custom"}
    assert wd_frontend.async_update_panel_sidebar(hass, True) is True
    assert hass.data["t_panels_config"] == {
        wd_frontend.PANEL_URL_PATH: {"title": "Laundry"}, "other": {"show_in_sidebar": False},
    }
    store.async_delay_save.assert_called_once()


async def _automations(hass, actions: list[dict]) -> None:
    from homeassistant.setup import async_setup_component

    assert await async_setup_component(hass, "automation", {"automation": [
        {"alias": f"A{i}", "triggers": [{"trigger": "event", "event_type": f"e{i}"}],
         "actions": [action]}
        for i, action in enumerate(actions)
    ]})
    await hass.async_block_till_done()


async def test_an_area_or_template_press_of_finish_is_listed(hass, setup_washdata_entry) -> None:
    """The Repairs scan read only automations naming the button or its device: a
    press on the device's area (HA expands it to every button there) or a template
    naming the button was missed."""
    from homeassistant.helpers import area_registry as ar
    from homeassistant.helpers import device_registry as dr
    from homeassistant.helpers import entity_registry as er

    from custom_components.ha_washdata.button import async_sync_force_stop_issue
    from custom_components.ha_washdata.const import DOMAIN

    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    finish = er.async_get(hass).async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end")
    reg = er.async_get(hass).async_get(finish)
    laundry = ar.async_get(hass).async_create("Laundry")
    ar.async_get(hass).async_create("Kitchen")
    dr.async_get(hass).async_update_device(reg.device_id, area_id=laundry.id)
    await _automations(hass, [
        {"action": "button.press", "target": {"area_id": laundry.id}},
        {"action": "button.press", "target": {"area_id": "kitchen"}},
        {"action": "button.press", "target": {"entity_id": "{{ '" + finish + "' }}"}},
        {"action": "button.press", "target": {"entity_id": "{{ 'button.doorbell' }}"}},
    ])
    assert async_sync_force_stop_issue(hass, entry) == ["A0", "A2"]


def test_a_cancelled_run_is_never_a_matching_sample() -> None:
    """Label -> Create on a cancelled run made it the new programme's sample, and
    the matcher read it by id although the envelope leaves Cancels out."""
    from unittest.mock import MagicMock

    from custom_components.ha_washdata.const import TerminationReason
    from custom_components.ha_washdata.profile_store import ProfileStore

    trace = [[float(t), 500.0 if t < 1200 else 2.0] for t in range(0, 1801, 30)]
    cancel = {"id": "x1", "profile_name": "New", "status": "interrupted",
              "termination_reason": TerminationReason.USER_CANCEL, "duration": 1800.0,
              "start_time": "2026-12-01T10:00:00+00:00", "power_data": trace}
    store = ProfileStore(MagicMock(), "r32")
    store._data["past_cycles"] = [cancel]  # noqa: SLF001
    store._data["profiles"] = {"New": {"sample_cycle_id": "x1", "avg_duration": 1800.0}}  # noqa: SLF001
    assert not [s for s in store.build_match_snapshots(30.0) if s.get("name") == "New"]
    # The same run ended by its own end is still the sample.
    store._data["past_cycles"] = [{**cancel, "termination_reason": "timeout"}]  # noqa: SLF001
    assert [s for s in store.build_match_snapshots(30.0) if s.get("name") == "New"]


@pytest.mark.asyncio
async def test_a_replace_of_real_history_rebuilds_a_programme_it_left_without_runs(store) -> None:  # noqa: F811
    """A Replace of real history whose Eco row was skipped (legacy duration 0)
    removed Eco's runs but kept the envelope built from them, so Eco went on
    matching against the deleted history."""
    from tests.test_import_selective import _cyc, _payload  # noqa: PLC0415

    store._data["profiles"]["Eco"] = {"avg_duration": 3600, "sample_cycle_id": "old_eco"}  # noqa: SLF001
    store._data["profiles"]["Cotton"] = {"avg_duration": 3600, "sample_cycle_id": "old_cot"}  # noqa: SLF001
    store._data["past_cycles"] = [_cyc("old_eco", "Eco", 900), _cyc("old_cot", "Cotton", 1200)]  # noqa: SLF001
    await store.async_rebuild_envelope("Eco")
    assert "Eco" in store._data["envelopes"]  # noqa: SLF001
    bad_eco = {**_cyc("new_eco", "Eco", 900), "duration": 0}
    await store.async_import_data_selective(
        _payload(past=[bad_eco, _cyc("new_cot", "Cotton", 1200)]),
        selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine")
    assert "Eco" in store.get_profiles()
    assert "Eco" not in store._data["envelopes"]  # noqa: SLF001


def test_turning_anti_wrinkle_off_releases_an_active_watch() -> None:
    """Anti-Wrinkle turned off while the detector sat in its watch held every
    reading there: only the option's own exit could start a cycle, so the next
    load, even far above the old ceiling, went unseen until the 2 h safety exit."""
    from datetime import datetime, timedelta, timezone  # noqa: PLC0415
    from unittest.mock import Mock  # noqa: PLC0415

    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        DEVICE_TYPE_DRYER, STATE_ANTI_WRINKLE,
    )
    from custom_components.ha_washdata.cycle_detector import (  # noqa: PLC0415
        CycleDetector, CycleDetectorConfig,
    )

    t0 = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
    det = CycleDetector(
        config=CycleDetectorConfig(
            min_power=5.0, start_threshold_w=6.0, stop_threshold_w=2.0, off_delay=60,
            device_type=DEVICE_TYPE_DRYER, anti_wrinkle_enabled=True,
            anti_wrinkle_max_power=400.0, anti_wrinkle_max_duration=60.0,
            anti_wrinkle_idle_timeout=600.0,
        ),
        on_state_change=Mock(), on_cycle_end=Mock(),
    )
    t = 0
    for t in range(0, 1500, 10):
        det.process_reading(500.0, t0 + timedelta(seconds=t))
    while det.state != STATE_ANTI_WRINKLE and t < 3000:
        t += 10
        det.process_reading(0.0, t0 + timedelta(seconds=t))
    assert det.state == STATE_ANTI_WRINKLE
    det.config.anti_wrinkle_enabled = False  # an options reload assigns in place
    for _ in range(60):
        t += 10
        det.process_reading(1500.0, t0 + timedelta(seconds=t))
    assert det.state == STATE_RUNNING


async def test_a_cancel_opened_on_one_recording_never_stops_the_next(
    hass, setup_washdata_entry, hass_ws_client
) -> None:
    """Cancel opened while recording A (from Off) sent no token, as did the
    confirmation for recording B, so a late confirmation stopped B. Each recording
    has its own token, published with the device row."""
    from custom_components.ha_washdata.const import DOMAIN  # noqa: PLC0415

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    client = await hass_ws_client(hass)

    async def _row_token() -> str | None:
        await client.send_json_auto_id({"type": f"{DOMAIN}/get_devices"})
        rows = (await client.receive_json())["result"]
        rows = rows.get("devices", rows) if isinstance(rows, dict) else rows
        return next(r for r in rows if r["entry_id"] == entry.entry_id).get("cycle_token")

    async def _cancel(token: str | None) -> dict:
        await client.send_json_auto_id({"type": f"{DOMAIN}/cancel_cycle",
                                        "entry_id": entry.entry_id, "cycle_token": token})
        return (await client.receive_json())["result"]

    await manager.async_start_recording()
    token_a = await _row_token()
    assert token_a
    await manager.async_stop_recording()
    await manager.async_start_recording()
    token_b = await _row_token()
    assert token_b and token_b != token_a
    assert await _cancel(token_a) == {"ok": False, "error": "cycle_changed"}
    assert manager.recorder.is_recording, "B keeps recording"
    # Only a recording stopped: the reply says so (PR #558 review round 41).
    assert await _cancel(token_b) == {"ok": True, "outcome": "recording"}
    assert not manager.recorder.is_recording


async def test_the_state_sensor_says_when_the_ended_run_waits_for_its_label(
    hass, setup_washdata_entry,
) -> None:
    """The card enabled Finish and Cancel on the "ending" a held end shows, where
    the detector ignores both; the state sensor now says it is that ending."""
    from homeassistant.helpers import entity_registry as er  # noqa: PLC0415

    from custom_components.ha_washdata.const import DOMAIN, STATE_INTERRUPTED  # noqa: PLC0415

    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    manager = hass.data[DOMAIN][entry.entry_id]
    state_id = next(
        e.entity_id for e in er.async_entries_for_config_entry(er.async_get(hass), entry.entry_id)
        if e.domain == "sensor" and e.translation_key == "washer_state"
    )
    det = manager.detector
    det._state = STATE_INTERRUPTED  # noqa: SLF001
    det._end_label_pending = True  # noqa: SLF001
    manager._notify_update()  # noqa: SLF001
    await hass.async_block_till_done()
    st = hass.states.get(state_id)
    assert st.state == "ending"
    assert st.attributes.get("end_label_pending") is True
    det._end_label_pending = False  # noqa: SLF001
    det._state = "off"  # noqa: SLF001
    manager._notify_update()  # noqa: SLF001
    await hass.async_block_till_done()
    assert "end_label_pending" not in hass.states.get(state_id).attributes


@pytest.mark.asyncio
async def test_a_replace_keeps_a_pending_review_on_its_reinserted_run(store) -> None:  # noqa: F811
    """A Replace of real history and feedback re-inserted a legacy run (duration
    300, an int) under the hash of 300.0, a new id; its pending review stayed
    under the old id and was pruned as orphaned."""
    from tests.test_import_selective import _cyc, _payload  # noqa: PLC0415

    row = {**_cyc("will_change", "Eco", 900, dur=300), "start_time": "2026-06-01T00:00:00+00:00"}
    payload = _payload(past=[row], extra={
        "pending_feedback": {"will_change": {"cycle_id": "will_change", "detected_profile": "Eco"}},
        "feedback_history": {},
    })
    await store.async_import_data_selective(
        payload, selection={"categories": ["real_cycles", "feedback"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine")
    new_id = store._data["past_cycles"][0]["id"]  # noqa: SLF001
    pending = store._data.get("pending_feedback") or {}  # noqa: SLF001
    assert list(pending) == [new_id]
    assert pending[new_id]["cycle_id"] == new_id


async def test_an_unload_mid_bundle_keeps_what_was_already_in_the_store(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch
) -> None:
    """The first item was already in the store and an unload interrupted the
    second: the cancelled result listed its id without saying it was a duplicate,
    and the panel counted it as a new share."""
    import asyncio  # noqa: PLC0415

    from custom_components.ha_washdata import store as store_mod, task_registry  # noqa: PLC0415
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_STORE_BRAND, CONF_STORE_MODEL, DOMAIN,
    )

    entry = await setup_washdata_entry(options={CONF_STORE_BRAND: "Bosch", CONF_STORE_MODEL: "WAT28660"})
    monkeypatch.setattr(store_mod, "online_features_enabled", lambda _hass: True)
    mgr = hass.data[DOMAIN][entry.entry_id]
    halfway = asyncio.Event()

    async def _share(*_a, committed=None, committed_duplicates=None, **_k):
        committed.extend(["s1", "s2"])
        committed_duplicates.add(0)
        halfway.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(mgr.store_bridge, "share_device", _share)
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({"type": f"{DOMAIN}/store_upload_device",
                                    "entry_id": entry.entry_id, "items": []})
    task = task_registry.get_registry(hass).get((await client.receive_json())["result"]["task_id"])
    await asyncio.wait_for(halfway.wait(), 5)
    reg = task_registry.get_registry(hass)
    await asyncio.gather(*reg.cancel_entry_tasks(entry.entry_id), return_exceptions=True)
    assert task.state == task_registry.STATE_CANCELLED
    assert {k: task.result.get(k) for k in ("cycle_ids", "created", "duplicates")} == {
        "cycle_ids": ["s1", "s2"], "created": 1, "duplicates": 1}


async def test_a_bundle_records_which_items_the_store_already_had() -> None:
    from unittest.mock import AsyncMock, MagicMock  # noqa: PLC0415

    from custom_components.ha_washdata.store_client import StoreClient  # noqa: PLC0415

    client = StoreClient(MagicMock(), "pid", "key")
    client.ensure_id_token = AsyncMock(return_value="T")
    client._english_skips = AsyncMock(return_value={})  # noqa: SLF001
    answers = iter([{"id": "c1", "created": False}, {"id": "c2", "created": True}])

    async def _upload(*_a, **_k):
        return next(answers)

    client.upload_reference_cycle = _upload
    committed: list = []
    dups: set = set()
    await client.upload_device_bundle(
        "rt", "u1", None, {"applianceType": "washer", "brand": "Bosch", "model": "WAT"},
        [{"program": "Cotton", "points": [[0, 1.0]]}, {"program": "Eco", "points": [[0, 1.0]]}],
        committed=committed, committed_duplicates=dups,
    )
    assert committed == ["c1", "c2"] and dups == {0}


def test_a_stop_correction_finds_the_pause_its_lower_stop_ends_earlier() -> None:
    """Lowering Stop 8 -> 4 W ends the pause at the 5 W reading (250 s), not the
    100 W one (260 s). The settings in force were looked up at 250 s, had no pause
    there and read a new split, so the correction was withheld; on the corpus this
    withheld every Stop lowering on 3 of 28 devices."""
    from unittest.mock import MagicMock  # noqa: PLC0415

    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_END_ENERGY_THRESHOLD, CONF_MIN_OFF_GAP, CONF_OFF_DELAY,
        CONF_START_THRESHOLD_W, CONF_STOP_THRESHOLD_W,
    )
    from custom_components.ha_washdata.suggestion_engine import SuggestionEngine  # noqa: PLC0415

    pts = [(0.0, 100.0)] + [(float(t), 0.0) for t in range(10, 250, 10)]
    pts += [(250.0, 5.0), (260.0, 100.0), (270.0, 100.0), (280.0, 0.0)]
    options = {
        CONF_STOP_THRESHOLD_W: 8.0, CONF_START_THRESHOLD_W: 10.0, CONF_OFF_DELAY: 180,
        CONF_MIN_OFF_GAP: 60, CONF_END_ENERGY_THRESHOLD: 0.05,
    }
    store = MagicMock()
    store.get_past_cycles.return_value = []
    store.get_profiles.return_value = {}
    store.get_suggestions.return_value = {}
    eng = SuggestionEngine(None, "entry1", store, device_type="pump").for_job(options=dict(options))
    judged = {**options, CONF_STOP_THRESHOLD_W: 4.0}
    assert eng._new_matched_split_moments([pts], options, judged) == frozenset()  # noqa: SLF001
