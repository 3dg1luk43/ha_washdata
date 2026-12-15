"""PR #558 CodeRabbit review round 34: reproducers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from tests.test_import_selective import mock_hass, store  # noqa: F401 - fixtures
from tests.test_store_bridge import bridge  # noqa: F401 - fixture
from tests.test_item_753_finish import T0 as T753, WASH_S, run  # noqa: F401 - fixture

T0 = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)


def test_a_resume_does_not_close_on_the_standby_the_pause_left() -> None:
    """A change-only plug reports 5 W when the washer is paused, then nothing for
    12 min. Past the expected time, the first watchdog tick after Resume carried
    that 5 W over the pause and closed the cycle before the plug reported again."""
    from tests.test_item_742_744_standby_tick_silence import _Run, _washer, _dense  # noqa: PLC0415

    run = _Run(_washer(4.0), 1800.0)
    _dense(run, 0.0, 3000.0, 500.0)  # well past its expected 1800 s
    at = lambda s: T0 + timedelta(seconds=s)  # noqa: E731
    run.det.set_user_paused(True, at(3000.0))
    run.det.set_verified_pause(True)
    run.report(3010.0, 5.0)
    run.ticks_until(3730.0)
    assert not run.ends
    run.det.set_verified_pause(False)
    run.det.set_user_paused(False, at(3730.0))
    run.ticks_until(3800.0)
    assert not run.ends and run.closed_at is None


def test_a_promoted_run_does_not_lower_the_natural_end_reference(store) -> None:  # noqa: F811
    """With no finished run and no entered length, a 450 s run promoted against an
    800 s natural end joined the natural-end median (625 s), so a 360 s run, 45%
    of the original, qualified next. Unpromoted natural ends still count."""
    store._data["past_cycles"] = [
        {"id": "a", "profile_name": "Eco", "status": "interrupted", "duration": 800.0,
         "termination_reason": "timeout"},
        {"id": "b", "profile_name": "Eco", "status": "completed", "duration": 450.0,
         "termination_reason": "timeout", "status_promoted": True},
    ]
    assert store.get_profile_median_duration("Eco", natural_only=True, min_count=1) == 800.0


@pytest.mark.parametrize("path", ["cycle", "device"])
async def test_an_opt_out_during_the_clients_lookups_sends_nothing(path) -> None:
    """The bridge checked consent under the lock, then the client looked the brand
    and names up on the store before writing: an opt-out during those lookups still
    published. The client asks the caller again right before its first write."""
    from tests.test_item_745_store_counters import (  # noqa: PLC0415
        META, PTS, _client, _commits, _Resp, _Session,
    )

    s = _Session()
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))
    c = _client(s)
    consent = {"on": True}
    real = c._english_skips  # noqa: SLF001

    async def _lookup(*a, **k):
        consent["on"] = False  # the user turns online features off meanwhile
        return await real(*a, **k)

    c._english_skips = _lookup  # noqa: SLF001
    if path == "cycle":
        res = await c.upload_reference_cycle(
            "rt", "u1", "A", META, PTS, {}, 2, return_status=True,
            may_publish=lambda: consent["on"],
        )
        assert res == {"id": None, "created": False}
        assert c.last_refusal() == {"error": "not_connected"}
    else:
        dev = {k: META[k] for k in ("applianceType", "brand", "model")}
        res = await c.upload_device_bundle(
            "rt", "u1", "A", dev,
            [{"program": "Cotton 40", "points": PTS}, {"program": "Eco", "points": PTS}],
            may_publish=lambda: consent["on"],
        )
        assert res["error"] == "not_connected" and not res["cycle_ids"]
    assert _commits(s) == []


async def test_the_bridge_hands_the_client_its_live_consent(bridge) -> None:  # noqa: F811
    """Both share paths pass a consent check that reads the live state."""
    from custom_components.ha_washdata import store_account  # noqa: PLC0415
    from tests.test_item_746_store_share_marker import _setup  # noqa: PLC0415

    br, _ps, (c1, c2) = await _setup(bridge)
    hass = bridge[2]
    seen: list = []
    real_one, real_bundle = br._client.upload_reference_cycle, br._client.upload_device_bundle  # noqa: SLF001

    async def _one(*a, may_publish=None, **k):
        seen.append(may_publish)
        return await real_one(*a, **k)

    async def _bundle(*a, may_publish=None, **k):
        seen.append(may_publish)
        return await real_bundle(*a, **k)

    br._client.upload_reference_cycle = _one  # noqa: SLF001
    br._client.upload_device_bundle = _bundle  # noqa: SLF001
    await br.share_cycle(c1, "Jeans 30", "Bosch", "WAT28660", "washer")
    await br.share_device("Bosch", "WAT28660", "washer", [{"local_cycle_id": c2, "program": "Eco"}])
    assert len(seen) == 2 and all(callable(f) and f() for f in seen)
    hass.data[store_account._DATA_KEY]["data"]["online_enabled"] = False  # noqa: SLF001
    assert not any(f() for f in seen)


def test_live_commit_stops_when_the_kept_piece_has_another_status(monkeypatch) -> None:
    """A higher Completion Minimum left the one kept piece interrupted at the stored
    length; the arm still learned the export's completed record."""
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
    out = {"outcome": {"detected": True, "final_duration_s": 3600.0, "status": "interrupted",
                       "matched_profile": "A", "expected_s": 3600.0}}
    monkeypatch.setattr(playground, "simulate_cycle_detail", lambda *_a, **_k: out)
    cycle = {"duration": 3600.0, "status": "completed"}
    assert cl._live_end(None, mgr, cycle) == "status"  # noqa: SLF001
    out["outcome"]["status"] = "completed"
    assert cl._live_end(None, mgr, cycle) == ("A", 3600.0)  # noqa: SLF001


def test_an_outage_inside_an_accepted_pulse_is_taken_off_finish_once(run) -> None:  # noqa: F811
    """Off Delay 180 s; a 60 W pulse from +100 to +110 s with the sensor away from
    +101 to +105 s inside it. Finish at +191 s took off both the 10 s pulse and the
    4 s outage within it: 177 s of quiet instead of 181 s, so not trusted."""
    from custom_components.ha_washdata.const import TerminationReason  # noqa: PLC0415

    r = run("dryer", matched=False)
    r.det._config.off_delay = 180  # noqa: SLF001
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 100)
    at = lambda s: T753 + timedelta(seconds=WASH_S + s)  # noqa: E731
    r.t = WASH_S + 100
    r.det.process_reading(60.0, at(100))
    r.t = WASH_S + 101
    r.det.mark_sensor_unavailable(at(101))
    r.t = WASH_S + 105
    r.det.process_reading(60.0, at(105))
    r.t = WASH_S + 110
    r.feed(0.0, WASH_S + 191)
    assert not r.ends
    end = r.press(WASH_S + 191)
    assert end["termination_reason"] == TerminationReason.USER_FINISH


def test_finish_in_an_anti_crease_watch_ends_nothing(run) -> None:  # noqa: F811
    """After a trusted Finish the dryer's watch has no cycle: a second Finish only
    reset it, yet reported a finished cycle. A real Finish still reports one."""
    from custom_components.ha_washdata.const import STATE_ANTI_WRINKLE  # noqa: PLC0415

    r = run("dryer", anti_wrinkle_enabled=True)
    r.feed(500.0, WASH_S)
    r.feed(0.5, WASH_S + 600)
    r.t = WASH_S + 600
    assert r.det.user_stop() is True and len(r.ends) == 1
    assert r.det.state == STATE_ANTI_WRINKLE
    assert r.det.user_stop() is False and len(r.ends) == 1


def test_finish_on_a_probe_after_a_pending_end_ends_nothing(run, monkeypatch) -> None:  # noqa: F811
    """A probe out of an end still waiting for its label goes back to that end:
    Finish ended neither, yet the panel said "Cycle finished"."""
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        STATE_INTERRUPTED, STATE_STARTING,
    )

    r = run("washing_machine")
    back: list = []
    monkeypatch.setattr(r.det, "_return_probe_to_terminal", lambda *a: back.append(a))
    r.det._state = STATE_STARTING  # noqa: SLF001
    r.det._end_label_pending = True  # noqa: SLF001
    r.det._probe_terminal_from = (STATE_INTERRUPTED, None)  # noqa: SLF001
    assert r.det.user_stop() is False
    assert back and not r.ends


async def test_the_manager_answers_finish_from_what_ended(hass, setup_washdata_entry) -> None:
    """The manager answers ok only when the detector ended a cycle."""
    from unittest.mock import patch  # noqa: PLC0415

    from custom_components.ha_washdata.const import DOMAIN, STATE_RUNNING  # noqa: PLC0415

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    with patch.object(type(manager.detector), "state", new=STATE_RUNNING), \
            patch.object(manager.detector, "user_stop", return_value=False):
        assert await manager.async_terminate_cycle() is False


class _TailStore:
    def __init__(self, refs: dict) -> None:
        self._refs = refs

    def get_profiles(self) -> dict:
        return {name: {} for name in self._refs}

    def get_envelope(self, name: str) -> dict:
        return {"tail_ref": self._refs[name]}


def test_a_malformed_matched_tail_keeps_the_devices_pulse_evidence() -> None:
    """Programme A has two pulsed tails; the matched B carries an unreadable
    heater-relative figure. The fallback read B again outside the per-profile guard
    and the whole evidence went (None): a sparse plug no longer had to show pulses."""
    from custom_components.ha_washdata.progress import anticrease_tail_evidence  # noqa: PLC0415

    store = _TailStore({"A": {"tails5": 2, "pulsed": 2},
                        "B": {"n": 3, "hr_with_tail": "bad"}})
    assert anticrease_tail_evidence(store, "washing_machine", "B") == (True, True)


def test_an_impossible_pulse_count_is_no_pulse_habit() -> None:
    """Three pulsed tails of two (an import) read as a drum-pulse habit. Ignored, and
    the same reference's heater-relative tails still count."""
    from custom_components.ha_washdata.progress import anticrease_tail_evidence  # noqa: PLC0415

    store = _TailStore({"A": {"tails5": 2, "pulsed": 3, "n": 2, "hr_with_tail": 2,
                              "hr_median_s": 300.0}})
    assert anticrease_tail_evidence(store, "washing_machine") == (False, True)


async def test_a_stop_change_decodes_no_trace_on_the_event_loop(hass, setup_washdata_entry) -> None:
    """A new washer Stop Threshold rebuilt the traced programmes, and listing them
    decoded the first usable trace of each on the event loop."""
    import threading  # noqa: PLC0415
    from unittest.mock import AsyncMock, patch  # noqa: PLC0415

    from custom_components.ha_washdata import profile_store as ps_mod  # noqa: PLC0415
    from custom_components.ha_washdata.const import DOMAIN  # noqa: PLC0415

    entry = await setup_washdata_entry(device_type="washing_machine")
    manager = hass.data[DOMAIN][entry.entry_id]
    store = manager.profile_store
    store._data["profiles"]["Cotton"] = {"avg_duration": 3600.0}  # noqa: SLF001
    store._data["past_cycles"] = [{  # noqa: SLF001
        "id": "c1", "profile_name": "Cotton", "status": "completed", "duration": 3600.0,
        "power_data": [[0, 500.0], [1800, 400.0], [3600, 0.0]],
    }]
    loop_thread = threading.get_ident()
    threads: list[int] = []
    real = ps_mod.decompress_power_data

    def _spy(c):
        threads.append(threading.get_ident())
        return real(c)

    with patch.object(ps_mod, "decompress_power_data", _spy), \
            patch.object(store, "async_rebuild_envelope", new=AsyncMock()) as rebuild, \
            patch.object(store, "async_save", new=AsyncMock()):
        await manager._async_rebuild_envelopes_and_save(traced_only=True)  # noqa: SLF001
    assert threads and loop_thread not in threads
    rebuild.assert_awaited_once_with("Cotton", keep_saved=True)


async def _finish_issue_setup(hass, setup_washdata_entry, conf: dict):
    from homeassistant.setup import async_setup_component  # noqa: PLC0415

    from tests.test_item_757_force_stop_repair import POWER  # noqa: PLC0415

    entry = await setup_washdata_entry(power_sensor=POWER)
    assert await async_setup_component(hass, "script", conf)
    await hass.async_block_till_done()
    return entry


async def test_a_press_on_every_button_counts(hass, setup_washdata_entry) -> None:
    """``target: {entity_id: all}`` on ``button.press`` presses Finish too; the scan
    looked only for named ids, scopes and templates, and could clear the warning."""
    from custom_components.ha_washdata.button import async_sync_force_stop_issue  # noqa: PLC0415

    conf = {"script": {
        "all": {"alias": "Every button", "sequence": [
            {"action": "button.press", "target": {"entity_id": "all"}}]},
        "watch": {"alias": "Watcher", "sequence": [
            {"condition": "state", "entity_id": "all", "state": "on"}]},
    }}
    entry = await _finish_issue_setup(hass, setup_washdata_entry, conf)
    assert async_sync_force_stop_issue(hass, entry) == ["Every button"]


async def test_a_script_change_rechecks_once_it_has_landed(
    hass, setup_washdata_entry, freezer,
) -> None:
    """The recheck ran 5 s after the ``script.reload`` call, so a reload slower than
    that was read before it replaced the script. It now follows the script being
    removed or added, whenever that lands."""
    from homeassistant.core import CoreState  # noqa: PLC0415
    from homeassistant.helpers import issue_registry as ir  # noqa: PLC0415
    from homeassistant.helpers.entity_component import DATA_INSTANCES  # noqa: PLC0415
    from homeassistant.util import dt as dt_util  # noqa: PLC0415
    from pytest_homeassistant_custom_component.common import (  # noqa: PLC0415
        async_fire_time_changed,
    )

    from custom_components.ha_washdata.button import async_sync_force_stop_issue  # noqa: PLC0415
    from custom_components.ha_washdata.const import DOMAIN, FORCE_STOP_ISSUE  # noqa: PLC0415
    from tests.test_item_757_force_stop_repair import _finish_entity  # noqa: PLC0415

    from homeassistant.setup import async_setup_component  # noqa: PLC0415

    from tests.test_item_757_force_stop_repair import POWER  # noqa: PLC0415

    entry0 = await setup_washdata_entry(power_sensor=POWER)
    finish = _finish_entity(hass, entry0)
    assert await async_setup_component(hass, "script", {"script": {"abort": {
        "alias": "Abort",
        "sequence": [{"action": "button.press", "target": {"entity_id": finish}}]}}})
    await hass.async_block_till_done()
    script = hass.data[DATA_INSTANCES]["script"].get_entity("script.abort")
    assert async_sync_force_stop_issue(hass, entry0) == ["Abort"]
    hass.set_state(CoreState.running)
    await script.async_remove()  # the reload's own step, long after its call
    await hass.async_block_till_done()
    freezer.tick(5)
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()
    assert ir.async_get(hass).async_get_issue(
        DOMAIN, f"{FORCE_STOP_ISSUE}_{entry0.entry_id}") is None


async def test_a_failed_recording_write_is_retried_after_the_shortest_wait(hass) -> None:
    """At the six-hour wait, a write that failed (HA logs it and tells nobody) was
    followed by another six-hour wait: nearly twelve hours a crash could lose."""
    from unittest.mock import MagicMock, patch  # noqa: PLC0415

    from homeassistant.exceptions import HomeAssistantError  # noqa: PLC0415
    from homeassistant.helpers.storage import Store  # noqa: PLC0415

    from custom_components.ha_washdata import recorder as rec_mod  # noqa: PLC0415

    rec = rec_mod.CycleRecorder(hass, "r34")
    await rec.start_recording()
    with patch.object(rec, "save_delay_s", return_value=rec_mod._SAVE_MAX_DELAY_S):  # noqa: SLF001
        with patch.object(Store, "_async_write_data", side_effect=HomeAssistantError("disk")):
            with pytest.raises(HomeAssistantError):
                await rec._store._async_write_data({"data": {}})  # noqa: SLF001
        rec._save_pending = False  # HA took the data before the write  # noqa: SLF001
        rec._store.async_delay_save = MagicMock()  # noqa: SLF001
        rec.process_reading(500.0)
        assert rec._store.async_delay_save.call_args.args[1] == rec_mod._SAVE_MIN_DELAY_S  # noqa: SLF001
        with patch.object(Store, "_async_write_data", return_value=None):
            await rec._store._async_write_data({"data": {}})  # noqa: SLF001
        rec._save_pending = False  # noqa: SLF001
        rec.process_reading(500.0)
        assert rec._store.async_delay_save.call_args.args[1] == rec_mod._SAVE_MAX_DELAY_S  # noqa: SLF001


def test_a_pulse_with_no_time_above_is_no_pulse() -> None:
    """A high and a low reading sharing an offset counted as a drum pulse, so two
    such pairs could mark a tail pulsed. A real pulse still counts."""
    from custom_components.ha_washdata.spin_rhythm import short_pulses  # noqa: PLC0415

    t = [0.0, 100.0, 100.0, 300.0, 300.0, 500.0]
    p = [0.0, 80.0, 0.0, 80.0, 0.0, 0.0]
    assert short_pulses(t, p, 5.0, 30.0) == 0
    assert short_pulses([0.0, 100.0, 108.0, 300.0], [0.0, 80.0, 0.0, 0.0], 5.0, 30.0) == 1


def _dme():
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import decisive_margin_eval as dme  # noqa: PLC0415

    return dme


def test_a_replay_with_only_discarded_pieces_has_no_kept_piece(tmp_path, monkeypatch, capsys) -> None:
    """A replay that ended inside a discarded piece was scored as a kept piece
    with that piece's switches (PR #558 review)."""
    dme = _dme()
    from tests.test_audit_match_decide_11_decisive_margin_loo import _export  # noqa: PLC0415

    events = [
        {"type": "state", "detail": "off->starting", "discarded": True},
        {"type": "match_commit", "t": 50.0, "detail": "A (conf=0.9)"},
        {"type": "match_changed", "t": 90.0, "detail": "A -> B", "target": "B"},
        {"type": "state", "detail": "ending->off", "discarded": True},
    ]
    shown, commit_t, changes, ending = dme._first_kept_piece(events, None)  # noqa: SLF001
    assert shown is None and commit_t is None and changes == [] and ending == 0

    path = tmp_path / "export.json"
    _export(path)
    pg = dme._eg().playground  # noqa: SLF001
    monkeypatch.setattr(pg, "simulate_cycle_detail", lambda *_a, **_k: {
        "outcome": {"detected": False, "detected_count": 0}, "events": events})
    rows = dme._switching_rows((str(path), False, False))  # noqa: SLF001
    assert rows and all(r.get("no_kept") for r in rows)
    dme._print_switching(rows + [dict(rows[0], no_kept=False, skipped=True)], False)  # noqa: SLF001
    out = capsys.readouterr().out
    assert "no kept piece" in out and "replays skipped: 1" in out


def test_an_interrupted_replay_is_left_out_of_the_notification_rate(tmp_path, monkeypatch, capsys) -> None:
    """An interrupted kept piece sends no finish notification, yet its row was
    scored as one (PR #558 review)."""
    dme = _dme()
    from tests.test_audit_match_decide_11_decisive_margin_loo import _export  # noqa: PLC0415

    path = tmp_path / "export.json"
    _export(path)
    pg = dme._eg().playground  # noqa: SLF001
    events = [{"type": "match_commit", "t": 10.0, "detail": "A (conf=0.80)"},
              {"type": "finished", "t": 20.0, "detail": ""}]
    outcome = {"detected": True, "detected_count": 1, "would_label": True,
               "label_profile": "A", "status": "interrupted"}
    monkeypatch.setattr(pg, "simulate_cycle_detail",
                        lambda *_a, **_k: {"outcome": outcome, "events": events})
    rows = [r for r in dme._switching_rows((str(path), False, False)) if not r.get("skipped")]  # noqa: SLF001
    assert rows and all(r["notify_right"] is None for r in rows)
    dme._print_switching(rows, False)  # noqa: SLF001
    assert "did not finish left out" in capsys.readouterr().out
    outcome["status"] = "completed"
    rows = [r for r in dme._switching_rows((str(path), False, False)) if not r.get("skipped")]  # noqa: SLF001
    assert all(r["notify_right"] is not None for r in rows)


def test_a_replay_with_too_few_readings_is_a_failed_replay() -> None:
    """The end-gate harness turned a cycle the Playground cannot replay into an
    undetected row (PR #558 review)."""
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import end_gate_eval as eg  # noqa: PLC0415

    eg._integration()  # noqa: SLF001
    cycle = {"id": "c1", "start_time": "2026-12-03T09:00:00+00:00", "duration": 120.0,
             "status": "completed",
             "power_data": [["2026-12-03T09:00:00+00:00", 300.0],
                            ["2026-12-03T09:01:00+00:00", 300.0],
                            ["2026-12-03T09:02:00+00:00", 0.0]]}
    assert eg._simulate_or_fail(cycle, None, None, {}, None) is None  # noqa: SLF001


async def test_every_correction_check_is_strict(hass, setup_washdata_entry) -> None:
    """The cycle-end correction jobs and a refresh's operational pass read a
    check that could not run as "no correction" and withdrew the stored one
    (PR #558 review)."""
    from unittest.mock import patch  # noqa: PLC0415

    from custom_components.ha_washdata.const import DOMAIN  # noqa: PLC0415
    from custom_components.ha_washdata.suggestion_engine import SuggestionEngine  # noqa: PLC0415

    entry = await setup_washdata_entry()
    await hass.async_block_till_done()
    lm = hass.data[DOMAIN][entry.entry_id].learning_manager
    seen: dict[str, list[bool]] = {}

    def spy(name: str):
        def run(self, *_a, **_k):
            seen.setdefault(name, []).append(bool(self._raise_check_errors))  # noqa: SLF001
            return {}
        return run

    names = ("generate_standby_floor_suggestions", "generate_start_threshold_suggestions",
             "generate_operational_suggestions")
    with (
        patch.object(lm, "cadence", return_value=(60.0, 30.0)),
        patch.multiple(SuggestionEngine, **{n: spy(n) for n in names}),
    ):
        lm.run_threshold_correctives()
        lm._update_operational_suggestions()  # noqa: SLF001
        await hass.async_block_till_done()
        await lm.async_refresh_suggestions()
        await hass.async_block_till_done()
    assert set(seen) == set(names)
    assert all(all(flags) for flags in seen.values()), seen


def test_a_repeated_id_takes_one_replay_slot() -> None:
    """60 copies of one id filled every replay slot and reported a cycle that
    exists as omitted (PR #558 review)."""
    from custom_components.ha_washdata import playground  # noqa: PLC0415
    from tests.test_audit_platform_04_pg_task_caps import _Past  # noqa: PLC0415

    store = _Past(3)
    picked = playground._select_cycles(store, ["c000"] * 60 + ["c001"])  # noqa: SLF001
    assert [c["id"] for c in picked] == ["c000", "c001"]


async def test_overlapping_sidebar_saves_leave_the_sidebar_on_the_saved_choice(hass, monkeypatch) -> None:
    """An older save whose read-back returned late applied its choice after a
    newer save had finished: the sidebar disagreed with the stored setting
    (PR #558 review)."""
    import asyncio  # noqa: PLC0415

    from homeassistant.helpers import storage  # noqa: PLC0415

    from custom_components.ha_washdata import frontend as wd_frontend  # noqa: PLC0415
    from custom_components.ha_washdata import ws_api  # noqa: PLC0415

    await ws_api.async_load_panel_config(hass)
    applied: list[bool] = []
    monkeypatch.setattr(wd_frontend, "async_update_panel_sidebar",
                        lambda _h, shown, **_kw: applied.append(shown) or True)
    real_load = storage.Store.async_load
    calls = {"n": 0}

    async def slow_first_read(self):
        data = await real_load(self)
        calls["n"] += 1
        if calls["n"] == 1:
            await asyncio.sleep(0.05)  # read on disk, not yet returned
        return data

    monkeypatch.setattr(storage.Store, "async_load", slow_first_read)
    first = hass.async_create_task(ws_api.async_set_panel_in_sidebar(hass, False))
    await asyncio.sleep(0)
    await asyncio.sleep(0.01)
    second = hass.async_create_task(ws_api.async_set_panel_in_sidebar(hass, True))
    assert await first and await second
    monkeypatch.setattr(storage.Store, "async_load", real_load)
    stored = await storage.Store(hass, ws_api._PANEL_STORE_VERSION,  # noqa: SLF001
                                 ws_api._PANEL_STORE_FILE).async_load()  # noqa: SLF001
    assert stored["panel"]["show_in_sidebar"] is True
    assert applied[-1] is True and ws_api.panel_in_sidebar(hass) is True


async def test_a_split_keeps_a_parent_out_of_the_cadence_model(hass) -> None:
    """A run whose intervals never reached the live cadence model split into
    completed pieces that the replay harnesses counted (PR #558 review)."""
    from unittest.mock import AsyncMock  # noqa: PLC0415

    from custom_components.ha_washdata.learning import counts_for_cadence  # noqa: PLC0415
    from custom_components.ha_washdata.profile_store import ProfileStore  # noqa: PLC0415
    from tests.test_issue_471_split_merge_cost import START, _cycle, _two_loads  # noqa: PLC0415

    st = ProfileStore(hass, "test_r34_split")
    st._data = {"past_cycles": [], "profiles": {}, "envelopes": {}}  # noqa: SLF001
    st.async_save = AsyncMock()
    st.async_rebuild_envelope = AsyncMock()
    segs = [{"start": 0.0, "end": 3900.0, "profile": None},
            {"start": 3900.0, "end": 7800.0, "profile": None}]
    for parent, counted in (
        (_cycle("p", START, _two_loads(), status_promoted="user_label", no_cadence=True), False),
        (_cycle("q", START, _two_loads(), termination_reason="user"), False),
        (_cycle("r", START, _two_loads()), True),
    ):
        st._data["past_cycles"] = [parent]  # noqa: SLF001
        ids = await st.apply_split_interactive(parent["id"], segs)
        by_id = {c["id"]: c for c in st._data["past_cycles"]}  # noqa: SLF001
        assert len(ids) == 2
        assert [counts_for_cadence(by_id[i]) for i in ids] == [counted, counted], parent["id"]


async def test_a_cancel_does_not_lock_a_programmes_duration(hass) -> None:
    """An imported Cancel kept as completed locked the hand-set duration while
    the rebuild learned nothing from it (PR #558 review)."""
    from custom_components.ha_washdata.profile_store import ProfileStore  # noqa: PLC0415

    st = ProfileStore(hass, "test_r34_lock")
    run = {"id": "a", "profile_name": "Eco", "status": "completed", "duration": 300.0,
           "start_time": "2026-12-01T09:00:00+00:00", "power_data": [[0.0, 5.0]]}
    st._data = {"past_cycles": [dict(run, termination_reason="user_cancel")],  # noqa: SLF001
                "profiles": {"Eco": {}}, "envelopes": {}}
    assert "Eco" not in st.learned_duration_profiles()
    st._data["past_cycles"].append(dict(run, id="b"))  # noqa: SLF001
    assert "Eco" in st.learned_duration_profiles()
