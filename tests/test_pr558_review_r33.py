"""PR #558 CodeRabbit review round 33: reproducers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import Mock

import pytest

from custom_components.ha_washdata.const import (
    DEVICE_TYPE_DRYER,
    STATE_ANTI_WRINKLE,
    STATE_OFF,
    STATE_RUNNING,
    STATE_STARTING,
)
from custom_components.ha_washdata.cycle_detector import (
    CycleDetector,
    CycleDetectorConfig,
)
from tests.test_import_selective import mock_hass, store  # noqa: F401 - fixtures
from tests.test_store_bridge import bridge  # noqa: F401 - fixture


def _dryer(**over: Any) -> CycleDetector:
    cfg = dict(
        min_power=5.0, start_threshold_w=6.0, stop_threshold_w=2.0, off_delay=60,
        device_type=DEVICE_TYPE_DRYER, anti_wrinkle_enabled=True,
        anti_wrinkle_max_power=400.0, anti_wrinkle_max_duration=60.0,
        anti_wrinkle_idle_timeout=600.0,
    )
    cfg.update(over)
    return CycleDetector(
        config=CycleDetectorConfig(**cfg), on_state_change=Mock(), on_cycle_end=Mock()
    )


def _into_watch(det: CycleDetector, t0: datetime) -> int:
    t = 0
    for t in range(0, 1500, 10):
        det.process_reading(500.0, t0 + timedelta(seconds=t))
    while det.state != STATE_ANTI_WRINKLE and t < 3000:
        t += 10
        det.process_reading(0.0, t0 + timedelta(seconds=t))
    assert det.state == STATE_ANTI_WRINKLE
    return t


def test_a_reading_that_leaves_a_disabled_watch_is_measured_against_start() -> None:
    """The exit ran after the thresholds, so the reading that left the watch was
    measured against Stop (the watch's own threshold): 3 W with Stop at 2 W and
    Start at 6 W opened a start probe that a detector already in Off ignores."""
    t0 = datetime(2026, 5, 1, 12, 0, 0, tzinfo=timezone.utc)
    det = _dryer()
    t = _into_watch(det, t0)
    det.config.anti_wrinkle_enabled = False  # an options reload assigns in place
    t += 10
    det.process_reading(3.0, t0 + timedelta(seconds=t))
    assert det.state == STATE_OFF


@pytest.mark.parametrize("enabled", [True, False])
def test_turning_anti_wrinkle_off_ends_its_tail_hold_in_off(enabled: bool) -> None:
    """A programme-end tail hold outlives the watch in Off, where it keeps any
    load under the anti-wrinkle ceiling from starting. Turning Anti-Wrinkle off
    left it armed, so a 150 W load waited out the 45 minutes."""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    det = _dryer()
    snap = {
        **det.get_state_snapshot(),
        "state": STATE_OFF,
        "anticrease_tail_hold_until": (now + timedelta(minutes=45)).isoformat(),
    }
    det.restore_state_snapshot(snap)
    assert det.anticrease_hold_pending
    det.config.anti_wrinkle_enabled = enabled
    for s in range(0, 600, 10):
        det.process_reading(150.0, now + timedelta(seconds=s))
    if enabled:
        assert det.state == STATE_OFF  # the hold still guards the tail
    else:
        assert det.state in (STATE_STARTING, STATE_RUNNING)


async def test_a_failed_delayed_recording_write_is_retried_at_ha_stop(hass) -> None:
    """HA takes the data (clearing the pending flag) before its delayed write; a
    write that then failed left nothing pending, so HA stop skipped the save and
    the buffered readings were lost."""
    from unittest.mock import AsyncMock, MagicMock  # noqa: PLC0415

    from custom_components.ha_washdata.recorder import CycleRecorder  # noqa: PLC0415

    rec = CycleRecorder(hass, "r33")
    rec._store.async_save = AsyncMock()  # noqa: SLF001
    rec._store.async_delay_save = MagicMock()  # noqa: SLF001
    await rec.start_recording()
    rec.process_reading(500.0)
    rec._store.async_delay_save.call_args.args[0]()  # HA takes the data; the write fails  # noqa: SLF001
    rec._store.async_save.reset_mock()  # noqa: SLF001
    await rec.async_flush()  # the manager's HA-stop path
    rec._store.async_save.assert_awaited_once()  # noqa: SLF001
    assert rec._store.async_save.call_args.args[0]["buffer"]  # noqa: SLF001


@pytest.mark.parametrize("path", ["cycle", "device"])
@pytest.mark.parametrize("change", ["opt_out", "disconnect"])
async def test_an_opt_out_during_the_lookup_sends_nothing(bridge, path, change) -> None:  # noqa: F811
    """The upload went out on the account copied before the prior-copy lookup, so
    turning online features off (or disconnecting) while it ran still wrote to the
    store. Consent is checked again under the client lock."""
    from custom_components.ha_washdata import store_account  # noqa: PLC0415
    from tests.test_item_746_store_share_marker import _setup  # noqa: PLC0415

    br, _ps, (c1, _c2) = await _setup(bridge)
    hass = bridge[2]
    real = br._already_shared  # noqa: SLF001

    async def _lookup(*a, **k):
        data = hass.data[store_account._DATA_KEY]["data"]  # noqa: SLF001
        if change == "opt_out":
            data["online_enabled"] = False
        else:
            data["account"] = {}
        return await real(*a, **k)

    br._already_shared = _lookup  # noqa: SLF001
    if path == "cycle":
        res = await br.share_cycle(c1, "Jeans 30", "Bosch", "WAT28660", "washer")
        assert br._client.uploads == 0  # noqa: SLF001
    else:
        res = await br.share_device(
            "Bosch", "WAT28660", "washer", [{"local_cycle_id": c1, "program": "Jeans 30"}]
        )
        assert not hasattr(br._client, "uploaded_bundle")  # noqa: SLF001
    assert res == {"error": "not_connected"}


@pytest.mark.parametrize("cancelled", [True, False])
async def test_a_cancel_during_the_lookup_reads_cancelled(bridge, cancelled) -> None:  # noqa: F811
    """A cancel asked for while the prior-copy lookup waited, which then timed out,
    finished the single share as "store unreachable" although nothing was sent. The
    bundle already reported the cancel; without one the error still stands."""
    from tests.test_item_746_store_share_marker import _setup  # noqa: PLC0415

    br, _ps, (c1, _c2) = await _setup(bridge)
    flag = {"on": False}

    async def _lookup(*_a, **_k):
        flag["on"] = cancelled
        return {"error": "store_unreachable"}

    br._already_shared = _lookup  # noqa: SLF001
    res = await br.share_cycle(
        c1, "Jeans 30", "Bosch", "WAT28660", "washer", should_cancel=lambda: flag["on"]
    )
    assert res == ({"cancelled": True} if cancelled else {"error": "store_unreachable"})
    assert br._client.uploads == 0  # noqa: SLF001


async def test_the_first_card_reads_the_plugs_live_power(
    hass, setup_washdata_entry, freezer
) -> None:
    """Before its first sample the card read the manager's event cache, which a
    throttled report leaves low: "idle, 0 W" under a 420 W load."""
    from tests.test_issue_563_recording_notification import (  # noqa: PLC0415
        _cards, _power, _setup,
    )

    _entry, manager, calls = await _setup(hass, setup_washdata_entry)
    await _power(hass, freezer, 420.0, 30)
    manager._current_power = 0.0  # the report the throttle dropped  # noqa: SLF001
    await manager.async_start_recording()
    await hass.async_block_till_done()
    assert manager.recorder.last_power is None
    assert _cards(calls)[0].data["message"] == "REC running 420"


async def test_stop_recording_from_an_earlier_card_never_stops_the_next(
    hass, setup_washdata_entry, freezer
) -> None:
    """The card's action named the recording by its start second, so a late tap on
    recording A's card stopped B when B started in the same second."""
    from tests.test_issue_563_recording_notification import _setup  # noqa: PLC0415

    _entry, manager, _calls = await _setup(hass, setup_washdata_entry)
    await manager.async_start_recording()
    action_a = manager._recording_stop_action_id()  # noqa: SLF001
    await manager.async_stop_recording()
    await manager.async_start_recording()  # same frozen second
    await hass.async_block_till_done()
    hass.bus.async_fire("mobile_app_notification_action", {"action": action_a})
    await hass.async_block_till_done()
    assert manager.recorder.is_recording
    hass.bus.async_fire(
        "mobile_app_notification_action",
        {"action": manager._recording_stop_action_id()},  # noqa: SLF001
    )
    await hass.async_block_till_done()
    assert not manager.recorder.is_recording


async def test_finish_in_a_delayed_start_wait_finishes_nothing(
    hass, setup_washdata_entry
) -> None:
    """The wait has no cycle: Finish reset it and answered ok, so the panel and
    the WebSocket said "Cycle finished" with nothing recorded."""
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        DOMAIN, STATE_DELAY_WAIT,
    )

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    det = manager.detector
    det.config.delay_detect_enabled = True
    det.config.delay_confirm_seconds = 60.0
    det.config.start_threshold_w = 50.0
    det.config.stop_threshold_w = 2.0
    t0 = datetime.now(timezone.utc)
    det.process_reading(0.0, t0)
    for i in range(1, 20):
        det.process_reading(20.0, t0 + timedelta(seconds=5 * i))
    assert det.state == STATE_DELAY_WAIT and det.current_cycle_start is None
    assert await manager.async_terminate_cycle() is False
    assert det.state == STATE_OFF


def _dme():
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import decisive_margin_eval as dme  # noqa: PLC0415

    return dme


def test_a_discarded_piece_is_not_the_first_kept_piece() -> None:
    """The Playground flags only the state events of a piece it discarded (no
    Finished), so a switch made in it was counted as the first kept piece's."""
    dme = _dme()
    events = [
        {"type": "state", "detail": "off->starting", "discarded": True},
        {"type": "match_commit", "t": 50.0, "detail": "A (conf=0.9)"},
        {"type": "state", "detail": "running->ending", "discarded": True},
        {"type": "match_changed", "t": 90.0, "detail": "A -> B", "target": "B"},
        {"type": "state", "detail": "ending->off", "discarded": True},
        {"type": "state", "detail": "off->starting"},
        {"type": "match_commit", "t": 400.0, "detail": "C (conf=0.9)"},
        {"type": "finished", "detail": "reason=smart"},
        {"type": "match_changed", "t": 900.0, "detail": "C -> D", "target": "D"},
    ]
    shown, commit_t, changes, ending_commits = dme._first_kept_piece(events, None)  # noqa: SLF001
    assert shown == ["C"] and commit_t == 400.0
    assert changes == [] and ending_commits == 0


def test_every_replay_skipped_keeps_its_rows(tmp_path, monkeypatch, capsys) -> None:
    """--switching returned before writing the skipped rows and said the corpus
    had nothing to replay."""
    import json  # noqa: PLC0415

    dme = _dme()
    monkeypatch.setattr(dme, "_paths", lambda _all: ["x.json"])
    monkeypatch.setattr(dme, "_switching_rows",
                        lambda _job: [{"device_type": "dryer", "skipped": True}])
    out = tmp_path / "rows.json"
    assert dme.main(["--switching", "--json", str(out)]) == 2
    # Round 42: each reason named apart (an undetected run is not a skipped one).
    assert "replays skipped: 1 (dryer 1)" in capsys.readouterr().err
    assert json.loads(out.read_text()) == [{"device_type": "dryer", "skipped": True}]


def test_live_commit_catches_a_short_piece_of_a_cycle_without_a_duration(monkeypatch) -> None:
    """With no stored duration the length check read 0 and never ran: a replay
    that kept a piece shorter than the trace was learned as the whole export."""
    import sys  # noqa: PLC0415
    import types  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import closed_loop_eval as cl  # noqa: PLC0415

    from custom_components.ha_washdata import playground  # noqa: PLC0415

    mgr = types.SimpleNamespace(
        config_entry=types.SimpleNamespace(data={}, options={}),
        detector=types.SimpleNamespace(config=None),
    )
    out = {"outcome": {"detected": True, "final_duration_s": 1800.0,
                       "matched_profile": "A", "expected_s": 3600.0}}
    monkeypatch.setattr(playground, "simulate_cycle_detail", lambda *_a, **_k: out)
    cycle = {"power_data": [[0, 500.0], [1800, 300.0], [3600, 0.0]]}
    assert cl._live_end(None, mgr, cycle) == cl.LIVE_SHORT  # noqa: SLF001
    out["outcome"]["final_duration_s"] = 3600.0
    assert cl._live_end(None, mgr, cycle) == ("A", 3600.0)  # noqa: SLF001


@pytest.mark.parametrize("flag", [
    ["--standby-tail", "2", "--standby-cadence", "keepalvie"],
    ["--anti-wrinkle", "forced"],
])
def test_the_row_trace_refuses_an_unknown_replay_arm(flag: list[str]) -> None:
    """A typo selected another replay (the single-report fallback, or the export's
    anti-wrinkle) instead of being refused."""
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import end_gate_row_trace as rt  # noqa: PLC0415

    with pytest.raises(SystemExit) as exc:
        rt._parse(["me/x.json", "cid", *flag])  # noqa: SLF001
    assert exc.value.code == 2


@pytest.mark.parametrize("kind", ["automation", "script"])
async def test_a_reload_that_drops_the_last_press_clears_the_repairs_entry(
    hass, setup_washdata_entry, freezer, kind: str
) -> None:
    """The legacy-Finish check ran only at start: moving the last press to Cancel
    and reloading left the Repairs entry naming it until a restart."""
    from unittest.mock import patch  # noqa: PLC0415

    from homeassistant.helpers import issue_registry as ir  # noqa: PLC0415
    from homeassistant.setup import async_setup_component  # noqa: PLC0415
    from homeassistant.util import dt as dt_util  # noqa: PLC0415
    from pytest_homeassistant_custom_component.common import (  # noqa: PLC0415
        async_fire_time_changed,
    )

    from custom_components.ha_washdata.button import (  # noqa: PLC0415
        async_sync_force_stop_issue,
    )
    from custom_components.ha_washdata.const import DOMAIN, FORCE_STOP_ISSUE  # noqa: PLC0415
    from tests.test_item_757_force_stop_repair import POWER, _finish_entity  # noqa: PLC0415

    entry = await setup_washdata_entry(power_sensor=POWER)
    finish = _finish_entity(hass, entry)
    press = [{"action": "button.press", "target": {"entity_id": finish}}]
    if kind == "automation":
        conf = {"automation": [{"alias": "Abort", "actions": press,
                                "triggers": [{"trigger": "event", "event_type": "x"}]}]}
    else:
        conf = {"script": {"abort": {"alias": "Abort", "sequence": press}}}
    assert await async_setup_component(hass, kind, conf)
    await hass.async_block_till_done()
    assert async_sync_force_stop_issue(hass, entry) == ["Abort"]

    def _issue():
        return ir.async_get(hass).async_get_issue(DOMAIN, f"{FORCE_STOP_ISSUE}_{entry.entry_id}")

    assert _issue() is not None
    with patch("homeassistant.config.load_yaml_config_file", autospec=True,
               return_value={kind: [] if kind == "automation" else {}}):
        await hass.services.async_call(kind, "reload", blocking=True)
    await hass.async_block_till_done()
    freezer.tick(10)
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()
    assert _issue() is None


async def test_a_sidebar_choice_with_no_panel_registered_still_drops_has_hide(
    hass, monkeypatch
) -> None:
    """With the sole entry disabled no panel is registered: the choice was stored
    but HA's own hide setting stayed, so the panel stayed hidden once re-enabled."""
    from unittest.mock import MagicMock  # noqa: PLC0415

    from homeassistant.components import frontend as ha_frontend  # noqa: PLC0415

    from custom_components.ha_washdata import frontend as wd_frontend  # noqa: PLC0415

    monkeypatch.setattr(ha_frontend, "DATA_PANELS_CONFIG", "t_panels_config", raising=False)
    monkeypatch.setattr(ha_frontend, "DATA_PANELS_STORE", "t_panels_store", raising=False)
    register = MagicMock()
    monkeypatch.setattr(ha_frontend, "async_register_built_in_panel", register)
    hass.data["t_panels_config"] = {wd_frontend.PANEL_URL_PATH: {"show_in_sidebar": False}}
    hass.data["t_panels_store"] = MagicMock()
    hass.data.pop(wd_frontend.PANEL_REGISTERED_KEY, None)
    assert wd_frontend.async_update_panel_sidebar(hass, True) is None
    assert hass.data["t_panels_config"] == {}
    register.assert_not_called()


async def test_a_replace_moves_each_pending_review_once(store) -> None:  # noqa: F811
    """Two runs at one start, 300 and 300.0 s: the first takes the id the second
    gives up, and moving requests in place carried the first run's review on to
    the second run."""
    from tests.test_import_selective import _cyc, _payload  # noqa: PLC0415

    start = "2026-06-01T00:00:00+00:00"
    probe = _payload(past=[{**_cyc("probe", "Eco", 900, dur=300.0), "start_time": start}])
    await store.async_import_data_selective(
        probe, selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine")
    taken = store._data["past_cycles"][0]["id"]  # noqa: SLF001 - the id 300.0 hashes to

    first = {**_cyc("legacy_first", "Eco", 900, dur=300), "start_time": start}
    second = {**_cyc(taken, "Eco", 900, dur=300.0), "start_time": start}
    payload = _payload(past=[first, second], extra={
        "pending_feedback": {"legacy_first": {"cycle_id": "legacy_first", "detected_profile": "Eco"}},
        "feedback_history": {},
    })
    await store.async_import_data_selective(
        payload, selection={"categories": ["real_cycles", "feedback"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine")
    ids = [c["id"] for c in store._data["past_cycles"]]  # noqa: SLF001
    assert len(ids) == 2 and taken in ids
    pending = store._data.get("pending_feedback") or {}  # noqa: SLF001
    assert list(pending) == [taken]  # the first run, now under the id 300.0 hashes to
    assert pending[taken]["cycle_id"] == taken


def test_a_golden_cancel_does_not_hide_its_programmes_envelope() -> None:
    """A golden Cancel counted as the pinned template, so the matcher skipped the
    profile's valid envelope and then dropped the Cancel too: no template at all."""
    from unittest.mock import MagicMock  # noqa: PLC0415

    from custom_components.ha_washdata.const import TerminationReason  # noqa: PLC0415
    from custom_components.ha_washdata.profile_store import ProfileStore  # noqa: PLC0415

    trace = [[float(t), 500.0 if t < 1200 else 2.0] for t in range(0, 1801, 30)]
    cancel = {"id": "x1", "profile_name": "Eco", "status": "interrupted",
              "termination_reason": TerminationReason.USER_CANCEL, "duration": 1800.0,
              "start_time": "2026-12-01T10:00:00+00:00", "power_data": trace,
              "ml_review": {"golden": True}}
    store = ProfileStore(MagicMock(), "r33")
    store._data["past_cycles"] = [cancel]  # noqa: SLF001
    store._data["profiles"] = {"Eco": {"sample_cycle_id": "x1", "avg_duration": 1800.0}}  # noqa: SLF001
    store._data["envelopes"] = {"Eco": {  # noqa: SLF001
        "avg": [[float(t), 500.0 if t < 1200 else 2.0] for t in range(0, 1801, 30)],
        "shape_cycle_count": 3, "cycle_count": 3, "target_duration": 1800.0,
        "updated": "2026-12-01T00:00:00+00:00",
    }}
    assert [s for s in store.build_match_snapshots(30.0) if s.get("name") == "Eco"]


async def test_a_refresh_that_cannot_check_a_correction_keeps_it(
    hass, setup_washdata_entry
) -> None:
    """A replay error in the Start Threshold check read as "no correction", and
    the refresh withdrew the stored one; a device that cannot start a cycle never
    reaches the cycle end that would offer it again."""
    from unittest.mock import patch  # noqa: PLC0415

    from custom_components.ha_washdata import suggestion_engine as se  # noqa: PLC0415
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_START_THRESHOLD_W, CONF_STOP_THRESHOLD_W, DOMAIN,
    )
    from custom_components.ha_washdata.learning import OWNER_START_THRESHOLD  # noqa: PLC0415

    entry = await setup_washdata_entry()
    await hass.async_block_till_done()
    lm = hass.data[DOMAIN][entry.entry_id].learning_manager
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    found = {  # the corrective pair; Stop moves, so the end-gate replay runs
        CONF_START_THRESHOLD_W: {"value": 40.0, "reason": "r", "corrective": True},
        CONF_STOP_THRESHOLD_W: {"value": 20.0, "reason": "r", "corrective": True},
    }
    lm._apply_suggestions_and_notify(dict(found), owner=OWNER_START_THRESHOLD)  # noqa: SLF001
    assert CONF_START_THRESHOLD_W in (store.get_suggestions() or {})

    def _broken(*_a, **_k):
        raise RuntimeError("replay broke")

    with (
        patch.object(se, "start_above_running", lambda *_a, **_k: {"start": 3.0}),
        patch.object(se, "steady_load_threshold_suggestions", lambda _adv: dict(found)),
        patch.object(se.SuggestionEngine, "_end_gate_evidence", _broken),
    ):
        await lm.async_refresh_suggestions()
    assert CONF_START_THRESHOLD_W in (store.get_suggestions() or {})


async def test_a_history_run_reports_a_cycle_gone_before_it_began(
    hass, setup_washdata_entry
) -> None:
    """The selection dropped an asked-for id that no longer existed, so the task
    started with nothing omitted and never said that cycle was not replayed."""
    from custom_components.ha_washdata import task_registry, ws_api  # noqa: PLC0415

    entry = await setup_washdata_entry()
    reg = task_registry.get_registry(hass)
    task = reg.create(entry.entry_id, "pg_history", "Test on history")
    await ws_api._pg_history_task(hass, task, entry.entry_id, ["gone"], None)  # noqa: SLF001
    assert task.state == task_registry.STATE_DONE
    assert task.result["omitted"] == ["gone"]


@pytest.mark.parametrize("rbac", [False, True])
@pytest.mark.parametrize("kind", ["store_upload_cycle", "store_upload", "pg_history"])
def test_only_an_administrator_reads_a_store_upload_result(rbac: bool, kind: str) -> None:
    """The upload became a task, and a user with read access to the device could
    read its result, which holds what the store refused (a description)."""
    from custom_components.ha_washdata import task_registry  # noqa: PLC0415
    from tests.test_audit_testing_21_ws_authorization import _check, _hass  # noqa: PLC0415

    hass = _hass(rbac=rbac, level="full")
    task = task_registry.get_registry(hass).create("e1", kind, "x")
    store = kind.startswith("store_")
    assert _check(hass, "user", "get_task_result", task_id=task.id, entry_id="e1") == (
        (False, "forbidden") if store else (True, None)
    )
    assert _check(hass, "admin", "get_task_result", task_id=task.id) == (True, None)


async def test_a_bundle_counts_each_item_by_its_own_store_answer(
    hass, hass_ws_client, setup_washdata_entry, monkeypatch,
) -> None:
    """Two items that land on one store cycle, the first new and the second the
    same trace again: an unload mid-bundle read the duplicates by store id, so both
    counted as duplicates (created 0, duplicates 2). Counted per item, it is 1 and 1."""
    import asyncio  # noqa: PLC0415

    from custom_components.ha_washdata import store as store_mod, task_registry  # noqa: PLC0415
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_STORE_BRAND, CONF_STORE_MODEL, DOMAIN,
    )
    from custom_components.ha_washdata.store_client import StoreClient  # noqa: PLC0415

    # The client records the item's position, not the store id.
    from unittest.mock import AsyncMock, MagicMock  # noqa: PLC0415
    client = StoreClient(MagicMock(), "pid", "key")
    client.ensure_id_token = AsyncMock(return_value="T")
    client._english_skips = AsyncMock(return_value={})  # noqa: SLF001
    answers = iter([{"id": "c1", "created": True}, {"id": "c1", "created": False}])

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
    assert committed == ["c1", "c1"] and dups == {1}

    entry = await setup_washdata_entry(options={CONF_STORE_BRAND: "Bosch", CONF_STORE_MODEL: "WAT28660"})
    monkeypatch.setattr(store_mod, "online_features_enabled", lambda _hass: True)
    mgr = hass.data[DOMAIN][entry.entry_id]
    halfway = asyncio.Event()

    async def _share(*_a, committed=None, committed_duplicates=None, **_k):
        committed.extend(["s1", "s1"])
        committed_duplicates.add(1)
        halfway.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(mgr.store_bridge, "share_device", _share)
    ws = await hass_ws_client(hass)
    await ws.send_json_auto_id({"type": f"{DOMAIN}/store_upload_device",
                                "entry_id": entry.entry_id, "items": []})
    task = task_registry.get_registry(hass).get((await ws.receive_json())["result"]["task_id"])
    await asyncio.wait_for(halfway.wait(), 5)
    reg = task_registry.get_registry(hass)
    await asyncio.gather(*reg.cancel_entry_tasks(entry.entry_id), return_exceptions=True)
    assert {k: task.result.get(k) for k in ("created", "duplicates")} == {"created": 1, "duplicates": 1}


def test_the_single_share_reply_and_its_result_are_declared_apart() -> None:
    """One type served both the command's reply and its task result, so the API
    docs listed a store id on the reply (which carries only the task id) and a
    task id on the result."""
    from typing import get_type_hints  # noqa: PLC0415

    from custom_components.ha_washdata.ws_schema import (  # noqa: PLC0415
        WS_RESPONSE_TYPES, WS_TASK_RESULT_TYPES,
    )

    reply = get_type_hints(WS_RESPONSE_TYPES["store_upload_cycle"])
    result = get_type_hints(WS_TASK_RESULT_TYPES["store_upload_cycle"])
    assert "task_id" in reply and "store_cycle_id" not in reply
    assert "store_cycle_id" in result and "task_id" not in result


def test_the_ps_fallback_keeps_the_whole_script_operand(tmp_path, monkeypatch) -> None:
    """``bash /tmp/wash data tree/devtools/testbox/smoke.sh`` with a shorter
    ``data tree/devtools/testbox/smoke.sh`` existing here: the shorter path won,
    ``/tmp/wash`` stayed the operand and a running smoke read as no box script, so
    ``up.sh --fresh`` could tear down its container."""
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import verify  # noqa: PLC0415

    decoy = tmp_path / "data tree" / "devtools" / "testbox" / "smoke.sh"
    decoy.parent.mkdir(parents=True)
    decoy.write_text("#!/bin/bash\n")
    monkeypatch.chdir(tmp_path)
    argv = verify._ps_argv("bash /tmp/wash data tree/devtools/testbox/smoke.sh --reuse")  # noqa: SLF001
    assert argv == ["bash", "/tmp/wash data tree/devtools/testbox/smoke.sh", "--reuse"]
    assert verify._box_script_of(argv) == "smoke.sh"  # noqa: SLF001
