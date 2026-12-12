"""PR #558 review round 29 reproducers."""
from __future__ import annotations

import pytest

from custom_components.ha_washdata.const import TerminationReason


def test_an_imported_cancel_kept_completed_reaches_no_cadence() -> None:
    from custom_components.ha_washdata.learning import counts_for_cadence

    assert counts_for_cadence({"status": "completed"})
    assert not counts_for_cadence(
        {"status": "completed", "termination_reason": TerminationReason.USER_CANCEL}
    )


def test_cancelled_runs_are_no_steady_load_evidence_for_the_start_correction() -> None:
    from custom_components.ha_washdata.suggestion_engine import start_above_running

    def runs(reason: str | None) -> list[dict]:
        return [
            {"status": "completed", "termination_reason": reason, "duration": 40.0,
             "power_data": [[float(i * 10), 100.0] for i in range(5)]}
            for _ in range(3)
        ]

    assert start_above_running(runs(None), 120.0, 5.0) is not None
    assert start_above_running(runs(TerminationReason.USER_CANCEL), 120.0, 5.0) is None


@pytest.mark.asyncio
async def test_a_cancel_during_the_brand_lookup_wins_over_its_failure() -> None:
    from tests.test_store_client import _client, _Session

    c = _client(_Session())
    asked = {"cancel": False}

    async def _token(*_a, **_k):
        return "tok"

    async def _brand(*_a, **_k):
        asked["cancel"] = True  # pressed while the lookup waited; it then timed out
        c._refusal = {"error": "store_unreachable"}  # noqa: SLF001
        return None

    c.ensure_id_token = _token
    c._appliance_brand_id = _brand  # noqa: SLF001
    res = await c.upload_device_bundle(
        "rt", "uid", None, {"applianceType": "washer", "brand": "Bosch", "model": "X"},
        [{"program": "Eco"}], should_cancel=lambda: asked["cancel"],
    )
    assert res.get("cancelled") is True


def test_a_cycle_deleted_before_its_chunk_is_reported_omitted(monkeypatch) -> None:
    from types import SimpleNamespace

    from custom_components.ha_washdata import playground

    fake_store = SimpleNamespace(get_past_cycles=lambda: [{"id": "a"}])
    monkeypatch.setattr(playground, "simulate_cycle_detail",
                        lambda cycle, *_a, **_k: {"cycle_id": cycle["id"], "outcome": {}})
    monkeypatch.setattr(playground, "_detail_to_row", lambda d: {
        "cycle_id": d["cycle_id"], "detected": True, "label": None, "match_correct": None,
        "matched_profile": "P", "detected_count": 1})
    out = playground.run_playground_history(
        fake_store, ["a", "gone"], None, None, {}, None, 2, prebuilt=(1, 2, 3, 4)
    )
    assert [r["cycle_id"] for r in out["rows"]] == ["a"]
    assert out["omitted"] == ["gone"]


from tests.test_import_selective import mock_hass, store  # noqa: E402,F401
from tests.test_store_bridge import bridge  # noqa: E402,F401


async def test_a_failed_settings_save_beside_another_writer_keeps_the_cap(store) -> None:  # noqa: F811
    """A settings edit and an odometer correction each dropped an old row; the edit's
    save failed and put both back beside the correction's row: 51 rows."""
    import asyncio
    from unittest.mock import patch

    rows = [{"key": f"k{i}", "old": 0, "new": i, "timestamp": f"2026-12-01T10:{i:02d}:00+00:00"}
            for i in range(store.SETTINGS_CHANGELOG_MAX)]
    store._data["settings_changelog"] = list(rows)
    other = {"key": "cycle_count", "old": 1, "new": 2, "timestamp": "2026-12-02T10:00:00+00:00"}

    async def save():
        log = store._data["settings_changelog"]
        log.insert(0, other)  # the other writer's row, under its own lock
        log.pop()  # and its cap
        raise asyncio.CancelledError

    with patch.object(store, "async_save", save), pytest.raises(asyncio.CancelledError):
        await store.async_record_settings_changes([{"key": "new", "old": 1, "new": 2}])
    log = store._data["settings_changelog"]
    assert len(log) == store.SETTINGS_CHANGELOG_MAX
    assert log[0] is other


@pytest.mark.parametrize("cancel", [True, False], ids=["cancel", "finish"])
async def test_a_cancel_crossing_a_milestone_sends_no_finish_type_message(
    hass, setup_washdata_entry, freezer, cancel: bool
) -> None:
    from pytest_homeassistant_custom_component.common import async_mock_service

    from custom_components.ha_washdata.const import CONF_NOTIFY_MILESTONES, DOMAIN
    from tests import test_item_753_cancel as t753

    calls = async_mock_service(hass, "notify", "mobile_app_phone")
    entry = await setup_washdata_entry(
        power_sensor=t753.POWER, options={**t753.OPTS, CONF_NOTIFY_MILESTONES: [1]}
    )
    manager = hass.data[DOMAIN][entry.entry_id]
    for i in range(40):
        await t753._tick(hass, freezer, 300.0 + 40 * (i % 3))  # noqa: SLF001
    if cancel:
        await manager.async_cancel_cycle()
    for _ in range(30):
        await t753._tick(hass, freezer, 0.0)  # noqa: SLF001
    await hass.async_block_till_done()
    assert manager.profile_store.get_past_cycles(), "the run is stored either way"
    milestone = [c for c in calls if "completed 1 cycles" in str(c.data.get("message"))]
    assert bool(milestone) is not cancel


def test_a_cancelled_pump_out_sized_run_is_kept() -> None:
    """Cancel stores the run as interrupted; the automatic pump-out discard dropped
    a cancelled 60 s, 0.67 Wh dishwasher run five minutes after the last end."""
    from datetime import datetime, timedelta, timezone

    from custom_components.ha_washdata import ghost_rules

    end = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    kw = dict(device_type="dishwasher", duration_s=60.0, energy_wh=0.67,
              cycle_start=end + timedelta(minutes=5), prev_cycle_end=end)
    assert ghost_rules.cycle_end_discard(**kw) == ghost_rules.DISCARD_PUMP_OUT
    assert ghost_rules.cycle_end_discard(**kw, cancelled=True) is None
    assert ghost_rules.cycle_end_discard(  # a cancelled blip is still a ghost
        **{**kw, "duration_s": 20.0, "energy_wh": 0.01}, cancelled=True
    ) == ghost_rules.DISCARD_GHOST


async def test_the_manager_keeps_a_cancelled_pump_out_sized_run(hass, setup_washdata_entry) -> None:
    from datetime import timedelta

    from homeassistant.util import dt as dt_util

    from custom_components.ha_washdata.const import DOMAIN

    entry = await setup_washdata_entry(options={"device_type": "dishwasher"})
    manager = hass.data[DOMAIN][entry.entry_id]
    manager.device_type = "dishwasher"
    end = dt_util.utcnow()
    data = {"start_time": (end + timedelta(minutes=5)).isoformat(),
            "termination_reason": TerminationReason.USER_CANCEL}
    assert manager._cycle_end_discard(data, 60.0, 0.67, end) is None  # noqa: SLF001
    data.pop("termination_reason")
    assert manager._cycle_end_discard(data, 60.0, 0.67, end) is not None  # noqa: SLF001


async def test_a_cancel_confirmed_after_its_cycle_ended_cancels_nothing(
    hass, setup_washdata_entry, freezer, hass_ws_client
) -> None:
    """The prompt opened on cycle A; A ended and B started; the confirmation then
    stored B as cancelled. The panel sends A's token, which is refused."""
    from custom_components.ha_washdata.const import DOMAIN, STATE_RUNNING
    from tests import test_item_753_cancel as t753

    entry, manager, _calls = await t753._running(hass, setup_washdata_entry, freezer)  # noqa: SLF001
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({"type": f"{DOMAIN}/get_power_history", "entry_id": entry.entry_id})
    token = (await client.receive_json())["result"].get("cycle_token")
    assert token and token == manager.active_cycle_token
    for stale in ("an-earlier-cycle", None):
        await client.send_json_auto_id({"type": f"{DOMAIN}/cancel_cycle",
                                        "entry_id": entry.entry_id, "cycle_token": stale})
        res = (await client.receive_json())["result"]
        assert res == {"ok": False, "error": "cycle_changed"}
        assert manager.detector.state == STATE_RUNNING, "nothing changed"
    await client.send_json_auto_id({"type": f"{DOMAIN}/cancel_cycle",
                                    "entry_id": entry.entry_id, "cycle_token": token})
    assert (await client.receive_json())["result"] == {"ok": True}


async def test_a_rebuild_that_waited_through_an_undo_import_keeps_the_restored_envelope(
    store,  # noqa: F811
) -> None:
    """Undo Import restored an envelope-only Eco while an older rebuild warmed its
    trace summaries; the rebuild then found no runs and deleted the envelope."""
    store._data.setdefault("profiles", {})["Eco"] = {"avg_duration": 3600.0}
    store._data.setdefault("envelopes", {})["Eco"] = {"avg": [[0, 100.0]], "target_duration": 3600.0}
    real_warm = store.async_warm_trace_summaries

    async def _warm(names):
        store._data_generation = getattr(store, "_data_generation", 0) + 1  # the Undo
        await real_warm(names)

    store.async_warm_trace_summaries = _warm
    assert await store.async_rebuild_envelope("Eco") is False
    assert "Eco" in store._data["envelopes"], "the restored envelope survives"


@pytest.mark.parametrize("keep_saved", [True, False])
async def test_a_stop_only_rebuild_that_keeps_the_envelope_keeps_its_durations(
    store, keep_saved: bool  # noqa: F811
) -> None:
    """A 300 s run whose readings share one offset makes no curve: the Stop-only
    rebuild kept the 7200 s template but published a 300 s average."""
    store._data.setdefault("profiles", {})["Eco"] = {
        "avg_duration": 7200.0, "min_duration": 7000.0, "max_duration": 7400.0}
    store._data.setdefault("envelopes", {})["Eco"] = {
        "avg": [[0, 100.0], [7200, 50.0]], "target_duration": 7200.0}
    store._data["past_cycles"] = [{
        "id": "c1", "profile_name": "Eco", "status": "completed", "duration": 300.0,
        "start_time": "2026-12-01T10:00:00+00:00",
        "power_data": [[0.0, 100.0], [0.0, 120.0], [0.0, 110.0]],
    }]
    await store.async_rebuild_envelope("Eco", keep_saved=keep_saved)
    if keep_saved:
        assert "Eco" in store._data["envelopes"]
        assert store._data["profiles"]["Eco"]["avg_duration"] == 7200.0
    else:
        assert store._data["profiles"]["Eco"]["avg_duration"] == 300.0


def test_the_pulse_veto_reads_a_draw_held_across_its_cutoff() -> None:
    """A sparse plug reports 360 W just before end + 30 s and holds it 10 s past;
    the veto read only readings timestamped after the cutoff and accepted the
    end on a draw above half the final spin."""
    from custom_components.ha_washdata import spin_rhythm
    from tests.test_issue_486_anticrease_programme_end import SPIN_END, _miele, _trace

    ts, ws = _trace(_miele, SPIN_END + 600)
    found = spin_rhythm.programme_end_quiet(ts, ws, 5.0, 400.0, 120.0, pulse_spin_frac=0.5)
    assert found is not None
    end = found[0]
    t2 = [t for t in ts if t <= end]
    w2 = ws[: len(t2)]
    t2.append(end + 28.0)
    w2.append(360.0)
    x = end + 40.0
    while x < end + 600.0:
        t2.append(x)
        w2.append(3.0)
        x += 12.0
    assert spin_rhythm.programme_end_quiet(t2, w2, 5.0, 400.0, 120.0) is not None
    assert spin_rhythm.programme_end_quiet(
        t2, w2, 5.0, 400.0, 120.0, pulse_spin_frac=0.5) is None


def test_cancel_at_confirmed_idle_leaves_the_next_load_free_to_start(clock_753) -> None:
    """Cancel pressed in ENDING at 0 W armed Finish's restart lockout anyway: a
    change-only plug's next report is the next load's 500 W, and the lockout swallowed
    it for 180 s. Still drawing (the sensor reads at or above Stop) keeps the lockout."""
    from custom_components.ha_washdata.const import STATE_STARTING
    from tests.test_item_753_cancel import _at, _detector, _to_state

    det, ends = _detector()
    _to_state(det, "ending", clock_753)
    t = clock_753["t"]
    assert det.user_cancel() is True and len(ends) == 1
    det.process_reading(500.0, _at(t + 10))
    assert det.state == STATE_STARTING

    det, ends = _detector()
    _to_state(det, "ending", clock_753)
    t = clock_753["t"]
    assert det.user_cancel(drawing=True) is True
    det.process_reading(500.0, _at(t + 10))
    assert det.state != STATE_STARTING


@pytest.fixture
def clock_753():
    from unittest.mock import patch

    from tests.test_item_753_cancel import _at

    now = {"t": 0.0}
    with patch("homeassistant.util.dt.now", side_effect=lambda: _at(now["t"])):
        yield now


async def test_the_person_waiting_for_home_gets_the_reminder_held_for_the_empty_house(
    hass, setup_washdata_entry, freezer, monkeypatch
) -> None:
    """Anna taps "Remind me at home" while Ben is home; Ben leaves, the next repeat
    waits for someone home. Anna arrives in quiet hours: the presence flush ran first
    and skipped her phone (her wait still open), then the arrival handler stood down
    for quiet hours, so the one person who asked got nothing."""
    from custom_components.ha_washdata.const import CONF_NOTIFY_PEOPLE, NOTIFY_EVENT_CLEAN
    from tests.test_item_760_remind_at_home import (
        ANNA, BEN, _feed, _home_id, _move, _nags, _reminded, _tap,
    )

    _, manager, calls = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_PEOPLE: [ANNA, BEN]}
    )
    await _tap(hass, _home_id(manager, ANNA))
    await _move(hass, BEN, "not_home")
    await _feed(hass, freezer, 0, 330)
    assert any(
        n.get("event_type") == NOTIFY_EVENT_CLEAN for n in manager._pending_notifications  # noqa: SLF001
    ), "the repeat waits for someone home"
    monkeypatch.setattr(manager, "_in_quiet_hours", lambda *a, **k: True)

    await _move(hass, ANNA, "home")

    assert len(_nags(calls[ANNA])) == 2, "Anna gets the held reminder once"
    assert ANNA not in manager._unload_home_waits  # noqa: SLF001


def test_the_playground_flat_stop_comes_due_past_the_tick_budget() -> None:
    """With a 10 s watchdog the 960-tick budget ends 2.7 h into a 5 h flat silence;
    the replay then fed the next reading and never asked the 4 h flat-power stop."""
    from custom_components.ha_washdata import playground
    from custom_components.ha_washdata.detector_config import build_detector_config
    from tests.test_flat_power_guard import OPTIONS, T0, W, _programme

    pts = [[float(t), _programme(t)] for t in range(0, 1800, 10)]
    pts += [[1800.0, 120.0], [1800.0 + 5 * 3600, 120.0], [1810.0 + 5 * 3600, 0.0]]
    cycle = {
        "id": "flat-silence", "start_time": T0.isoformat(), "duration": pts[-1][0],
        "status": "completed", "power_data": pts,
    }
    cfg = build_detector_config({**OPTIONS, "watchdog_interval": 10}, {}, "washing_machine")
    out = playground.simulate_cycle_detail(cycle, cfg, None, None, {"watchdog_interval": 10})
    assert out["outcome"]["status"] == "force_stopped"
    ends = [e["t"] for e in out["events"] if e["type"] == "finished"]
    assert ends and ends[0] == pytest.approx(1800.0 + W, abs=30.0)


async def test_a_cycle_share_runs_as_a_task_not_inside_the_request(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch
) -> None:
    """The share's lookups and upload ran inside the WS request, holding the entry
    write lock until the marker save; now the request answers with a task id at once
    and the task carries the old reply as its result."""
    import asyncio

    from custom_components.ha_washdata import store as store_mod, task_registry, ws_api
    from custom_components.ha_washdata.const import CONF_STORE_BRAND, CONF_STORE_MODEL, DOMAIN

    entry = await setup_washdata_entry(options={
        CONF_STORE_BRAND: "Bosch", CONF_STORE_MODEL: "WAT28660",
    })
    monkeypatch.setattr(store_mod, "online_features_enabled", lambda _hass: True)
    manager = hass.data[DOMAIN][entry.entry_id]
    gate = asyncio.Event()

    async def _share(*_a, **_k):
        await gate.wait()
        return {"store_cycle_id": "x"}

    monkeypatch.setattr(manager.store_bridge, "share_cycle", _share)
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({
        "type": f"{DOMAIN}/store_upload_cycle", "entry_id": entry.entry_id,
        "local_cycle_id": "c1", "program": "Jeans 30",
    })
    res = await asyncio.wait_for(client.receive_json(), 2)
    task_id = res["result"]["task_id"]
    assert ws_api._entry_write_lock(hass, entry.entry_id).locked()  # noqa: SLF001
    gate.set()
    await hass.async_block_till_done()
    task = task_registry.get_registry(hass).get(task_id)
    assert task.state == task_registry.STATE_DONE
    assert task.result == {"store_cycle_id": "x"}
    assert not ws_api._entry_write_lock(hass, entry.entry_id).locked()  # noqa: SLF001


async def test_a_bundle_cancelled_while_it_waits_for_the_client_lock_stops_there(
    bridge,  # noqa: F811
) -> None:
    """Appliance B's bundle waited for appliance A's upload to free the shared client
    lock: a cancel only set a flag, B held its entry lock through the wait and then
    began its lookups. The wait now ends on the cancel."""
    import asyncio

    from tests.test_item_746_store_share_marker import _setup

    br, _ps, (c1, _c2) = await _setup(bridge)
    flag: list[int] = []
    async with br._client.write_lock:  # noqa: SLF001  (A's upload)
        job = asyncio.ensure_future(br.share_device(
            "Bosch", "WAT28660", "washer", [{"local_cycle_id": c1, "program": "Jeans 30"}],
            should_cancel=lambda: bool(flag),
        ))
        for _ in range(5):
            await asyncio.sleep(0)
        assert not job.done()
        flag.append(1)
        res = await asyncio.wait_for(job, 3)
    assert res.get("cancelled") is True
    assert not hasattr(br._client, "uploaded_bundle")  # noqa: SLF001


async def test_the_replace_insertion_probe_runs_in_the_executor(store) -> None:  # noqa: F811
    """A Replace into real history test-inserted the first importable row (its full
    trace normalised and its signature computed) on the event loop."""
    from tests.test_import_selective import _cyc, _payload

    probe_calls = []
    real = store._add_cycle_data

    def _spy(cycle, target=None, **kw):
        probe_calls.append(target is not None and target == [] and "id" not in cycle)
        return real(cycle, target, **kw)

    store._add_cycle_data = _spy
    payload = _payload(profiles={"Cotton 40": {"avg_duration": 3600}},
                       past=[_cyc("p1", "Cotton 40", 2000)])
    await store.async_import_data_selective(
        payload, selection={"categories": ["profiles", "real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine",
    )
    ran = [getattr(c.args[0], "__name__", "") for c in store.hass.async_add_executor_job.call_args_list]
    assert probe_calls and probe_calls[0], "the probe inserts into a scratch list"
    assert "_any_real_importable" in ran


def test_a_late_promotion_keeps_a_user_paused_start_probe() -> None:
    """A 250 W dryer probe (under the 400 W watch ceiling) paused while the earlier
    run waited for its label: the promotion reset the detector into the anti-crease
    watch and dropped the paused probe, so Resume had nothing to resume."""
    from custom_components.ha_washdata.const import STATE_FINISHED, STATE_STARTING
    from tests.test_item_725_completion_by_programme import _held_dryer_end

    det, at = _held_dryer_end()
    det.process_reading(250.0, at)
    assert det.state == STATE_STARTING
    det.set_verified_pause(True)
    det.set_user_paused(True, at)
    assert det.count_end_as_finished(at) is True
    assert det.state == STATE_STARTING
    assert det._probe_terminal_from[0] == STATE_FINISHED  # noqa: SLF001


@pytest.mark.parametrize("paused_after_end", [True, False])
async def test_the_earlier_runs_close_keeps_a_pause_its_successors_probe_owns(
    hass, setup_washdata_entry, paused_after_end: bool
) -> None:
    """The earlier run's cycle-end close cleared the user pause of a start probe
    opened (and paused) after that end, with the switch it had turned off left off
    and Resume no longer offered. A pause from before the end still goes."""
    from datetime import timedelta

    from homeassistant.util import dt as dt_util

    from custom_components.ha_washdata.const import DOMAIN, STATE_STARTING

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    now = dt_util.utcnow()
    manager.detector.process_reading(250.0, now)
    assert manager.detector.state == STATE_STARTING
    ended_at = now - timedelta(minutes=1)
    manager._is_user_paused = True  # noqa: SLF001
    manager._user_pause_start = now if paused_after_end else ended_at - timedelta(minutes=5)  # noqa: SLF001
    await manager._async_close_cycle_end(None, ended_at=ended_at)  # noqa: SLF001
    assert manager.is_user_paused is paused_after_end
