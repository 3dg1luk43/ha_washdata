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
"""PR #558 review round 37 reproducers."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from custom_components.ha_washdata.cycle_detector import (
    CycleDetector,
    CycleDetectorConfig,
)

BASE = datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone.utc)


def _washer() -> CycleDetector:
    cfg = CycleDetectorConfig(
        min_power=2.0, off_delay=180, device_type="washing_machine",
        stop_threshold_w=2.0, start_threshold_w=5.0, min_off_gap=900,
    )
    return CycleDetector(config=cfg, on_state_change=lambda *_a: None, on_cycle_end=lambda _c: None)


@pytest.mark.parametrize("restart", [False, True])
def test_a_throttled_report_survives_a_restart(restart: bool) -> None:
    """r37 cycle_detector: the above-Stop report the throttle dropped lived only in
    memory, so after a restart Finish trusted 200 s of quiet it had not seen."""
    det = _washer()
    t = 0.0
    while t < 1200.0:
        det.process_reading(300.0 + (t % 90), BASE + timedelta(seconds=t))
        t += 30.0
    for k in range(8):  # 1200 .. 1410 s quiet
        det.process_reading(0.3, BASE + timedelta(seconds=1200.0 + 30.0 * k))
    det.note_dropped_report(150.0, BASE + timedelta(seconds=1415.0))
    det.process_reading(0.4, BASE + timedelta(seconds=1416.0))
    if restart:
        fresh = _washer()
        assert fresh.restore_state_snapshot(det.get_state_snapshot())
        det = fresh
    assert not det._finish_trusted(BASE + timedelta(seconds=1420.0))  # noqa: SLF001


from tests.test_item_753_finish import T0 as T753, WASH_S, run  # noqa: E402,F401 - fixture


def test_a_pulse_before_a_dropped_report_is_not_taken_off_finish(run) -> None:  # noqa: F811
    """r37 cycle_detector: Off Delay 180 s; a 10 s pulse at +100 s, then a dropped
    above-Stop report at +115 s. Finish counts from the first reading after it
    (+116 s), so at +302 s it has 186 s of quiet, yet it still took the earlier
    pulse off: 176 s, a hand end."""
    from custom_components.ha_washdata.const import TerminationReason  # noqa: PLC0415

    r = run("dryer", matched=False)
    r.det._config.off_delay = 180  # noqa: SLF001
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 100)
    at = lambda s: T753 + timedelta(seconds=WASH_S + s)  # noqa: E731
    r.t = WASH_S + 100
    r.det.process_reading(60.0, at(100))
    r.t = WASH_S + 110
    r.feed(0.0, WASH_S + 115)
    r.det.note_dropped_report(60.0, at(115))
    r.t = WASH_S + 116
    r.feed(0.0, WASH_S + 302)
    assert not r.ends
    end = r.press(WASH_S + 302)
    assert end["termination_reason"] == TerminationReason.USER_FINISH


async def test_a_late_stop_leaves_the_next_recordings_card(hass, setup_washdata_entry, freezer) -> None:
    """r37 manager: a Stop still awaiting its save cleared the card of a recording
    started meanwhile, and its timer: the new recording ran with no card."""
    import asyncio  # noqa: PLC0415

    from tests import test_issue_563_recording_notification as t563  # noqa: PLC0415

    _entry, manager, calls = await t563._setup(hass, setup_washdata_entry)  # noqa: SLF001
    await manager.async_start_recording()
    await hass.async_block_till_done()
    gate = asyncio.Event()
    real_save = manager.recorder._async_save  # noqa: SLF001
    held = {"n": 0}

    async def slow_save(*a, **kw):
        held["n"] += 1
        if held["n"] == 1:
            await gate.wait()
        return await real_save(*a, **kw)

    manager.recorder._async_save = slow_save  # noqa: SLF001
    stop = hass.async_create_task(manager.async_stop_recording())
    await asyncio.sleep(0)
    assert not manager.recorder.is_recording
    await manager.async_start_recording()  # the next recording, while the stop saves
    gate.set()
    await stop
    await hass.async_block_till_done()
    assert manager.recorder.is_recording
    assert len(t563._cards(calls)) == 2 and t563._clears(calls) == []  # noqa: SLF001
    assert manager._remove_recording_timer is not None  # noqa: SLF001


@pytest.mark.parametrize("delivered_first", [False, True])
async def test_a_finish_held_by_quiet_hours_clears_the_start_card(
    hass, freezer, delivered_first: bool,
) -> None:
    """r37 manager: one phone with Start, Live and Finish; the cycle ends inside
    the start card's minute while quiet hours hold the finished card. The phone was
    left out of the clear as a Finish target, so it showed "started" until quiet
    hours ended."""
    from custom_components.ha_washdata.const import START_CARD_MIN_VISIBLE_S  # noqa: PLC0415
    from tests.real_manager import boot, feed, make_entry  # noqa: PLC0415
    from tests.test_issue_553_start_card_cleared import (  # noqa: PLC0415
        _lifecycle, _record, _until_start_card,
    )

    from homeassistant.util import dt as dt_util  # noqa: PLC0415

    calls = _record(hass)
    hour = dt_util.as_local(dt_util.utcnow()).hour
    mgr = await boot(hass, make_entry(hass, {
        "notify_live_services": ["notify.mobile_app_phone"],
        "notify_start_services": ["notify.mobile_app_phone"],
        "notify_finish_services": ["notify.mobile_app_phone"],
        "completion_min_seconds": 30, "interrupted_min_seconds": 20,
        # Quiet from now on: the start card goes out (never held), the finish waits.
        "notify_quiet_start_hour": hour, "notify_quiet_end_hour": (hour + 4) % 24,
    }))
    await feed(hass, freezer, 500, 900)
    await feed(hass, freezer, 0, 300)
    await mgr.profile_store.create_profile("Cotton", mgr.profile_store.get_past_cycles()[-1]["id"])
    calls.clear()
    tag = mgr._lifecycle_tag  # noqa: SLF001
    await _until_start_card(hass, freezer, calls, tag)
    assert mgr._lifecycle_handover_pending is True  # noqa: SLF001
    assert await mgr.async_terminate_cycle()
    await hass.async_block_till_done()
    assert mgr._quiet_pending_notifications, "the finished card was not held"  # noqa: SLF001
    if delivered_first:  # the held card went out before the clear: it stays
        mgr._quiet_pending_notifications.clear()  # noqa: SLF001
    await feed(hass, freezer, 0, 180)
    starts, clears = _lifecycle(calls, tag)
    assert len(starts) == 1
    if delivered_first:
        assert clears == []
        return
    assert len(clears) == 1, "the start card stayed while quiet hours held the finish"
    assert (clears[0][0] - starts[0][0]).total_seconds() >= START_CARD_MIN_VISIBLE_S


async def test_a_press_shaped_trigger_or_event_data_is_not_a_press(hass, setup_washdata_entry) -> None:
    """r37 button: the scope scan walked every mapping of the raw config, so a
    custom event trigger's ``event_data`` (or an event action's) shaped like a
    press on the device's area listed an automation that only turns on a light. A
    real press nested in a choose is still listed."""
    from homeassistant.helpers import area_registry as ar
    from homeassistant.helpers import device_registry as dr
    from homeassistant.helpers import entity_registry as er
    from homeassistant.setup import async_setup_component

    from custom_components.ha_washdata.button import async_sync_force_stop_issue
    from custom_components.ha_washdata.const import DOMAIN

    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    finish = er.async_get(hass).async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end")
    reg = er.async_get(hass).async_get(finish)
    laundry = ar.async_get(hass).async_create("Laundry")
    dr.async_get(hass).async_update_device(reg.device_id, area_id=laundry.id)
    press = {"action": "button.press", "target": {"area_id": laundry.id}}
    assert await async_setup_component(hass, "automation", {"automation": [
        {"alias": "Trig", "triggers": [{"trigger": "event", "event_type": "x", "event_data": press}],
         "actions": [{"action": "light.turn_on", "target": {"entity_id": "light.a"}}]},
        {"alias": "Ev", "triggers": [{"trigger": "event", "event_type": "y"}],
         "actions": [{"event": "z", "event_data": press}]},
        {"alias": "Cond", "triggers": [{"trigger": "event", "event_type": "w"}],
         "conditions": [{"condition": "template", "value_template": "{{ true }}", "alias": "x",
                         "variables": press}],
         "actions": [{"action": "light.turn_on", "target": {"entity_id": "light.a"}}]},
        {"alias": "Choose", "triggers": [{"trigger": "event", "event_type": "v"}],
         "actions": [{"choose": [{"conditions": [], "sequence": [press]}]}]},
    ]})
    await hass.async_block_till_done()
    assert async_sync_force_stop_issue(hass, entry) == ["Choose"]


async def test_moving_the_area_to_a_pressed_floor_raises_the_repair(
    hass, setup_washdata_entry, freezer,
) -> None:
    """r37 button: a press on a floor reads the area's floor, but only device and
    entity registry updates rescanned: moving the area to that floor said nothing."""
    from homeassistant.helpers import area_registry as ar
    from homeassistant.helpers import device_registry as dr
    from homeassistant.helpers import entity_registry as er
    from homeassistant.helpers import floor_registry as fr
    from homeassistant.helpers import issue_registry as ir
    from homeassistant.util import dt as dt_util
    from pytest_homeassistant_custom_component.common import async_fire_time_changed

    from custom_components.ha_washdata.button import async_sync_force_stop_issue
    from custom_components.ha_washdata.const import DOMAIN, FORCE_STOP_ISSUE
    from tests.test_pr558_review_r32 import _automations

    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    finish = er.async_get(hass).async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end")
    reg = er.async_get(hass).async_get(finish)
    cellar = fr.async_get(hass).async_create("Cellar")
    laundry = ar.async_get(hass).async_create("Laundry")
    dr.async_get(hass).async_update_device(reg.device_id, area_id=laundry.id)
    await _automations(hass, [{"action": "button.press", "target": {"floor_id": cellar.floor_id}}])
    await hass.async_block_till_done()
    freezer.tick(5)  # the device move's own settled check runs first
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()
    issue = f"{FORCE_STOP_ISSUE}_{entry.entry_id}"
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue) is None
    assert async_sync_force_stop_issue(hass, entry) == []
    ar.async_get(hass).async_update(laundry.id, floor_id=cellar.floor_id)
    await hass.async_block_till_done()
    freezer.tick(5)
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue) is not None


async def test_a_sidebar_edit_survives_another_fields_error(hass, setup_washdata_entry) -> None:
    """r37 config_flow: unticked the sidebar and typed Min Power 0. The error form
    put the checkbox back to the saved value, so correcting only Min Power saved
    with WashData still in the sidebar. An untouched checkbox still follows the
    saved choice, so it cannot undo another form's change."""
    from homeassistant.const import CONF_NAME
    from homeassistant.data_entry_flow import FlowResultType

    from custom_components.ha_washdata.const import (
        CONF_DEVICE_TYPE, CONF_MIN_POWER, CONF_POWER_SENSOR,
    )
    from custom_components.ha_washdata.ws_api import panel_in_sidebar

    entry = await setup_washdata_entry(options={CONF_MIN_POWER: 4.0})
    res = await hass.config_entries.options.async_init(entry.entry_id)
    shown = {str(k): k.default() for k in res["data_schema"].schema}["show_in_sidebar"]
    form = {CONF_NAME: "Washer", CONF_DEVICE_TYPE: "washing_machine",
            CONF_POWER_SENSOR: "sensor.washer_power", CONF_MIN_POWER: 0,
            "show_in_sidebar": not shown}
    res = await hass.config_entries.options.async_configure(res["flow_id"], form)
    assert res["errors"] == {CONF_MIN_POWER: "invalid_power"}
    defaults = {str(k): k.default() for k in res["data_schema"].schema}
    assert defaults["show_in_sidebar"] is (not shown)
    res = await hass.config_entries.options.async_configure(
        res["flow_id"], {**defaults, CONF_MIN_POWER: 5.0},
    )
    assert res["type"] == FlowResultType.CREATE_ENTRY
    assert panel_in_sidebar(hass) is (not shown)


from tests.test_import_selective import mock_hass, store  # noqa: E402,F401 - fixtures


def test_a_full_backup_carries_an_off_unload_reminder(store) -> None:  # noqa: F811
    """r37 __init__: a door-sensor device migrated from a 0 min delay has no switch
    key (absent is off), so its full backup said nothing and an import into a
    device with the reminder on left it on. A selective export stays sparse."""
    from custom_components.ha_washdata.const import CONF_NOTIFY_UNLOAD_ENABLED

    opts = {"door_sensor_entity": "binary_sensor.door", "min_power": 3.0}
    full = store.export_data({}, opts)
    assert full["entry_options"][CONF_NOTIFY_UNLOAD_ENABLED] is False
    on = store.export_data({}, {**opts, CONF_NOTIFY_UNLOAD_ENABLED: True})
    assert on["entry_options"][CONF_NOTIFY_UNLOAD_ENABLED] is True
    part = store.export_data({}, opts, selection={"categories": ["settings"]})
    assert CONF_NOTIFY_UNLOAD_ENABLED not in part["entry_options"]


async def test_the_cut_short_sweep_decodes_traces_off_the_loop(
    hass, hass_storage, enable_custom_integrations, monkeypatch,
) -> None:
    """r37 profile_store: the dishwasher's cut-short sweep listed its programmes
    with the synchronous selector, decoding a trace per programme on the event
    loop, twice. It lists them in the executor now, and still finishes."""
    from custom_components.ha_washdata.const import CUT_SHORT_REBUILD_KEY, CUT_SHORT_RULE_REVISION
    from custom_components.ha_washdata.profile_store import ProfileStore
    from tests import test_issue_531_traceless_history as t531

    def _on_loop(self):  # noqa: ANN001
        raise AssertionError("traces decoded on the event loop")

    monkeypatch.setattr(ProfileStore, "traced_evidence_profiles", _on_loop)
    await t531.test_the_reporter_s_0_6_1_store_is_rebuilt_at_the_first_start(
        hass, hass_storage, enable_custom_integrations,
    )
    store = next(iter(hass.data["ha_washdata"].values())).profile_store
    assert store._data.get(CUT_SHORT_REBUILD_KEY) == CUT_SHORT_RULE_REVISION  # noqa: SLF001


# ── profile_store selective import reviews (r37 15246, 15249) ────────────────


async def test_a_replace_moves_the_selected_runs_review_onto_its_id(mock_hass) -> None:  # noqa: F811
    """Replace with the file's reviews, two file runs at one start (300 and 300.0
    s), only the first ticked. It takes the id the unticked second carried, whose
    request blocked the move, so the ticked run's review was dropped."""
    from tests.test_import_selective import _cyc, _payload, store as _fixture  # noqa: PLC0415

    st = _fixture.__wrapped__(mock_hass)
    start = "2026-06-01T00:00:00+00:00"
    probe = _payload(past=[{**_cyc("probe", "Eco", 900, dur=300.0), "start_time": start}])
    await st.async_import_data_selective(
        probe, selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine")
    taken = st._data["past_cycles"][0]["id"]  # noqa: SLF001 - the id 300.0 hashes to
    first = {**_cyc("legacy_first", "Eco", 900, dur=300), "start_time": start}
    second = {**_cyc(taken, "Eco", 900, dur=300.0), "start_time": start}
    pending = {
        "legacy_first": {"cycle_id": "legacy_first", "detected_profile": "First"},
        taken: {"cycle_id": taken, "detected_profile": "Second"},
    }
    await st.async_import_data_selective(
        _payload(past=[first, second], extra={"pending_feedback": pending}),
        selection={"categories": ["real_cycles", "feedback"], "real_cycle_ids": ["legacy_first"]},
        mode="replace", cycle_destination="real_history", local_device_type="washing_machine")
    assert [c["id"] for c in st._data["past_cycles"]] == [taken]  # noqa: SLF001
    req = (st._data.get("pending_feedback") or {}).get(taken)  # noqa: SLF001
    assert req == {"cycle_id": taken, "detected_profile": "First"}


async def test_a_review_follows_its_programme_imported_as_a_copy(store) -> None:  # noqa: F811
    """Merge, the file's Eco imported as "Eco (imported)" beside a local Eco: the
    file's review of an unlabelled run still named Eco (and its ranking too), so
    confirming it labelled the run with the local programme."""
    from tests.test_import_selective import _cyc, _payload  # noqa: PLC0415

    store._data["profiles"]["Eco"] = {"avg_duration": 1000}  # noqa: SLF001
    run = {**_cyc("c1", None, 900, dur=600), "start_time": "2026-06-01T00:00:00+00:00"}
    pending = {"c1": {
        "cycle_id": "c1", "detected_profile": "Eco",
        "ranking": [{"name": "Eco"}, {"name": "Fam", "group_best_member": "Eco"},
                    {"name": "Cotton"}],
    }}
    await store.async_import_data_selective(
        _payload(profiles={"Eco": {"avg_duration": 600}}, past=[run],
                 extra={"pending_feedback": pending}),
        selection={"categories": ["profiles", "real_cycles", "feedback"]},
        mode="merge", cycle_destination="real_history", local_device_type="washing_machine")
    assert "Eco (imported)" in store._data["profiles"]  # noqa: SLF001
    (req,) = (store._data.get("pending_feedback") or {}).values()  # noqa: SLF001
    assert req["detected_profile"] == "Eco (imported)"
    assert req["ranking"] == [
        {"name": "Eco (imported)"},
        {"name": "Fam", "group_best_member": "Eco (imported)"},
        {"name": "Cotton"},
    ]
    assert pending["c1"]["detected_profile"] == "Eco"  # the file is not edited


# ── recorder (r37 298-305) ────────────────────────────────────────────────────


async def test_a_failed_checkpoint_retries_without_another_reading(hass) -> None:
    """A change-only plug sends one reading, then nothing: the delayed write of it
    failed and only a next reading scheduled the retry, so the file kept the older
    buffer. The failure schedules the short retry itself, once recording."""
    from unittest.mock import patch

    from homeassistant.helpers.storage import Store
    from homeassistant.util.file import WriteError

    from custom_components.ha_washdata.recorder import CycleRecorder

    async def _fail(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        raise WriteError("disk full")

    rec = CycleRecorder(hass, "r37_rec")
    await rec.start_recording()
    rec.process_reading(500.0)
    with patch.object(Store, "_async_write_data", _fail):
        await rec._store._async_handle_write_data()  # noqa: SLF001 - the delayed write fires
    assert rec._store.last_write_failed is True  # noqa: SLF001
    assert rec._store._data is not None, "a retry is pending"  # noqa: SLF001
    handle = rec._store._delay_handle  # noqa: SLF001
    assert handle is not None
    assert handle.when() - hass.loop.time() <= 300.0 + 1
    await rec._store._async_handle_write_data()  # noqa: SLF001 - the retry fires
    assert rec._store.last_write_failed is False  # noqa: SLF001
    assert len((await rec._store.async_load())["buffer"]) == 1  # noqa: SLF001

    # Retired (unload): no retry of an instance that takes no more readings.
    from custom_components.ha_washdata import recorder as rec_mod  # noqa: PLC0415

    with patch.object(Store, "_async_write_data", _fail), patch.object(
        rec_mod, "_RETIRE_RETRY_DELAY_S", 0.0
    ):
        await rec.async_flush(retire=True)
    assert rec._store._data is None  # noqa: SLF001


# ── store bridge shares (r37 store.py 432/626, 471) ──────────────────────────

from tests.test_store_bridge import bridge  # noqa: E402,F401 - fixture


@pytest.mark.parametrize("path", ["single", "bundle"])
async def test_a_cancel_during_downsampling_skips_the_prior_copy_lookup(
    bridge, monkeypatch, path,  # noqa: F811
) -> None:
    """A cancel asked for while the trace was downsampled still started the prior
    copy's status lookup (up to 15 s) under the entry's write lock."""
    from custom_components.ha_washdata import store as store_mod
    from tests.test_item_746_store_share_marker import _setup

    br, _ps, (c1, _c2) = await _setup(bridge)
    flag: list[int] = []
    real = store_mod._downsample  # noqa: SLF001

    def _downsample(pts):  # noqa: ANN001
        flag.append(1)  # the cancel arrives meanwhile
        return real(pts)

    monkeypatch.setattr(store_mod, "_downsample", _downsample)
    looked: list[str] = []

    async def _lookup(local_id, *_a, **_k):  # noqa: ANN001
        looked.append(local_id)

    br._already_shared = _lookup  # noqa: SLF001
    if path == "single":
        res = await br.share_cycle(
            c1, "Jeans 30", "Bosch", "WAT28660", "washer", should_cancel=lambda: bool(flag))
    else:
        res = await br.share_device(
            "Bosch", "WAT28660", "washer", [{"local_cycle_id": c1, "program": "Jeans 30"}],
            should_cancel=lambda: bool(flag))
    assert res.get("cancelled") is True
    assert looked == []
    assert br._client.uploads == 0  # noqa: SLF001


async def test_a_single_share_cancelled_awaiting_the_reply_keeps_its_marker(
    bridge,  # noqa: F811
) -> None:
    """A reload cancelled the single share after the store took the cycle and
    before its reply: no marker, so a share under a renamed programme made a
    second copy. The intended id is kept, as the bundle keeps it."""
    import asyncio

    from tests.test_item_746_store_share_marker import _pid, _setup

    br, ps, (c1, _c2) = await _setup(bridge)

    async def _upload(*_a, _intended=None, **_k):  # noqa: ANN001, ANN003
        _intended.append("sent-id")
        raise asyncio.CancelledError

    br._client.upload_reference_cycle = _upload  # noqa: SLF001
    with pytest.raises(asyncio.CancelledError):
        await br.share_cycle(c1, "Jeans 30", "Bosch", "WAT28660", "washer")
    share = ps.find_stored_cycle(c1)[0]["store_share"]
    assert share["cycle_id"] == "sent-id"
    assert share["profile_id"] == _pid("Jeans 30") and share["program"] == "Jeans 30"
    assert not br._client.write_lock.locked()  # noqa: SLF001


# ── ws_api sidebar choice (r37 1314) ──────────────────────────────────────────


async def test_the_sidebar_choice_is_not_visible_before_it_is_saved(hass, monkeypatch) -> None:
    """The choice was put in the shared panel config before its save: a panel
    registering during a save that then failed took the unsaved choice, and
    restoring the config did not restore the registered sidebar. A panel config
    save made meanwhile still writes the choice being saved."""
    import asyncio

    from homeassistant.helpers import storage

    from custom_components.ha_washdata import ws_api

    await ws_api.async_load_panel_config(hass)
    assert await ws_api.async_set_panel_in_sidebar(hass, True)
    seen: list[bool] = []
    real_load = storage.Store.async_load
    fail = {"on": True}

    async def _read_back(self):  # noqa: ANN001
        seen.append(ws_api.panel_in_sidebar(hass))  # what a registration reads now
        # Another panel setting saved during the wait writes the staged choice too.
        await ws_api._save_panel_data(hass)  # noqa: SLF001
        data = await real_load(self)
        if fail["on"]:
            return {"panel": {"show_in_sidebar": True}}  # the disk kept the old one
        return data

    monkeypatch.setattr(storage.Store, "async_load", _read_back)
    assert not await ws_api.async_set_panel_in_sidebar(hass, False)
    assert seen == [True] and ws_api.panel_in_sidebar(hass) is True
    fail["on"] = False
    seen.clear()
    assert await ws_api.async_set_panel_in_sidebar(hass, False)
    assert seen == [True], "published only after the read-back"
    assert ws_api.panel_in_sidebar(hass) is False
    monkeypatch.setattr(storage.Store, "async_load", real_load)
    stored = await storage.Store(hass, ws_api._PANEL_STORE_VERSION,  # noqa: SLF001
                                 ws_api._PANEL_STORE_FILE).async_load()  # noqa: SLF001
    assert stored["panel"]["show_in_sidebar"] is False
    await asyncio.sleep(0)


# ── store_client brand badge (r37 1121) ───────────────────────────────────────


async def test_the_brand_badge_reads_the_selected_brand_first() -> None:
    """Both de’longhi (an appliance shared before the names were cleaned, where its
    uploads still go) and de'longhi exist: the badge showed the cleaned one's
    status for the selected De’Longhi."""
    from tests.test_store_client import _client, _Resp, _Session

    s = _Session()
    s.queue_get(_Resp(200, {"name": ".../brands/de’longhi", "fields": {"status": {"stringValue": "approved"}}}))
    s.queue_get(_Resp(200, {"name": ".../brands/de'longhi", "fields": {"status": {"stringValue": "pending"}}}))
    c = _client(s)
    assert (await c.get_brand("De’Longhi"))["status"] == "approved"
    assert len(s.gets) == 1 and s.gets[0][0].endswith("/brands/de%E2%80%99longhi")


# ── suggestion_loop_eval (r37 4906562305, 4906562312, 1306) ──────────────────


def test_a_replay_that_could_not_run_is_unmeasured_not_kept() -> None:
    """Throttling left a labelled completed run too few readings, the replay
    returned None, and the assembly counted it as a retained whole completion; a
    row kept out of the replay on purpose still counts as stored."""
    from tests.test_pr558_review_r36 import _relabel_run, _sle, _store_and_cfg

    loop = _sle()
    src = {"id": "u", "profile_name": "Eco", "status": "completed",
           "power_data": [[0.0, 900.0], [10.0, 0.0]]}
    kept_src = {**src, "id": "k"}
    store, cfg = _store_and_cfg()
    out, _iv, m = loop.assemble([src, kept_src], {0: None}, store, cfg, {}, "washing_machine", ())
    assert len(out) == 2
    assert m["unmeasured"] == [0] and list(m["retained"]) == [1]
    assert loop._kept_whole([src, kept_src], {}, m["retained"]) == ["k#1"]  # noqa: SLF001
    # The gate names an arm's unmeasured row as such, not as a loss of the run.
    base = {**_relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0), "kept": ["u#0"], "relabel": None}
    arm = {**_relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0), "kept": [], "unmeasured": ["u#0"]}
    bad = loop.compare_relabel([base], [arm])
    assert bad == ["d: ['u#0'] could not be replayed in the arm (unmeasured), which the baseline kept"]


@pytest.mark.parametrize("owners", [{}, {"start_threshold_w": None}])
def test_an_applied_correction_without_its_owner_asks_for_a_re_run(owners) -> None:
    """Both reports applied Start with no owner recorded for it: both read
    "start_threshold_w (?)" and the gate passed without telling the corrections
    apart."""
    from tests.test_pr558_review_r36 import _relabel_run, _sle

    loop = _sle()
    run = _relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0)
    run["rounds"][0]["owners"] = owners
    bad = loop.compare_relabel([{**run, "relabel": None}], [run])
    assert bad == ["d: no correction owners in the baseline and arm result; re-run it"]
    # A round that applied no correction may record none.
    quiet = {**run, "rounds": [{"applied": {}, "owners": {}}]}
    assert loop.compare_relabel([{**quiet, "relabel": None}], [quiet]) == []


def test_a_legacy_sample_pointer_marks_the_average_as_the_runs() -> None:
    """A legacy programme made from its only (interrupted, 500 s) hand end stores
    avg_duration 500 and points its sample at the run, with no duration_from_run:
    --relabel-hand-ends all promoted the run against its own 500 s."""
    from tests.test_pr558_review_r36 import _sle

    loop = _sle()
    run = {"id": "h", "profile_name": "Eco", "status": "interrupted", "duration": 500.0}
    profiles = {"Eco": {"avg_duration": 500.0, "sample_cycle_id": "h"}}
    assert loop._without_learned(profiles, run, "Eco")["Eco"]["avg_duration"] is None  # noqa: SLF001
    entered = {"Eco": {"avg_duration": 500.0, "set_duration": 700.0, "sample_cycle_id": "h"}}
    assert loop._without_learned(entered, run, "Eco")["Eco"]["set_duration"] == 700.0  # noqa: SLF001
    other = {"Eco": {"avg_duration": 500.0, "sample_cycle_id": "x"}}
    assert loop._without_learned(other, run, "Eco") is other  # noqa: SLF001
