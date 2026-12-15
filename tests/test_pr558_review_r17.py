"""PR #558 review round 17 (and the round 16 findings posted after its harvest)."""

from __future__ import annotations

import pytest

from custom_components.ha_washdata.const import (
    CONF_NOTIFY_UNLOAD_DELAY_MINUTES,
    CONF_NOTIFY_UNLOAD_ENABLED,
)


@pytest.mark.parametrize("typed", [0, 0.5, "0.5"])
def test_a_payload_with_the_switch_drops_a_sub_minute_delay(typed) -> None:
    """An import or restore carrying the switch kept a 0.5 min delay, which the
    manager reads as 0 and never reminds. It goes back to the default, as a
    Settings save drops it."""
    from custom_components.ha_washdata import _fold_unload_reminder_payload

    payload = {CONF_NOTIFY_UNLOAD_ENABLED: True, CONF_NOTIFY_UNLOAD_DELAY_MINUTES: typed}
    _fold_unload_reminder_payload(payload, {})
    assert payload[CONF_NOTIFY_UNLOAD_DELAY_MINUTES] is None
    assert payload[CONF_NOTIFY_UNLOAD_ENABLED] is True


@pytest.mark.parametrize("typed", [1, 45, "30"])
def test_a_payload_with_the_switch_keeps_a_whole_minute_delay(typed) -> None:
    from custom_components.ha_washdata import _fold_unload_reminder_payload

    payload = {CONF_NOTIFY_UNLOAD_ENABLED: False, CONF_NOTIFY_UNLOAD_DELAY_MINUTES: typed}
    _fold_unload_reminder_payload(payload, {})
    assert payload == {CONF_NOTIFY_UNLOAD_ENABLED: False, CONF_NOTIFY_UNLOAD_DELAY_MINUTES: typed}


# --- Finish across many restarts (round 15 follow-up) ------------------------------

from tests.test_item_753_finish import run  # noqa: E402,F401 - fixture


def test_a_finish_counts_no_restart_gap_as_quiet_after_nine_restarts(run) -> None:  # noqa: F811
    """HA down five minutes, then eight short restarts in the same quiet run: the
    span list kept the newest eight and dropped the five minutes, so they counted
    toward the 180 s Off Delay and Finish trusted the run. The oldest spans merge
    instead (counting the seen quiet between them as unseen: Finish only waits)."""
    from datetime import timedelta

    from custom_components.ha_washdata.const import TerminationReason
    from custom_components.ha_washdata.cycle_detector import CycleDetector
    from tests.test_item_753_finish import T0, WASH_S, _cfg

    r = run("washing_machine", matched=False)
    r.det._config.min_off_gap = 1200  # noqa: SLF001
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 20)
    det = r.det
    ends: list[dict] = []
    for gap in [290] + [1] * 8:
        snap = det.get_state_snapshot()
        r.t += gap
        ends = []
        det = CycleDetector(_cfg("washing_machine"), lambda *_: None, ends.append)
        det._config.min_off_gap = 1200  # noqa: SLF001
        assert det.restore_state_snapshot(snap)
        r.t += 2
        det.process_reading(0.0, T0 + timedelta(seconds=r.t))
    assert len(det._unobserved_spans) <= 8  # noqa: SLF001
    r.t = WASH_S + 340
    det.user_stop()
    assert ends
    assert ends[0]["termination_reason"] == TerminationReason.USER


# --- end_gate_eval: an appended halt shifts nothing ----------------------------------

def test_an_appended_halt_keeps_the_rows_own_clock() -> None:
    """--halt-at 1 appends the plateau after the work, so no reading moved; the
    truth check still took the plateau off the stored trace's end and an ECO run
    whose record reaches a sibling's later pump-out lost its uncertain flag."""
    from devtools import end_gate_eval

    rows = [
        {"export": "a", "id": "silent", "device_type": "dishwasher", "label": "ECO",
         "prog_end_s": 3600.0, "trace_end_s": 10800.0,
         "halt_start_s": 3610.0, "halt_end_s": 3610.0 + 7200.0, "halt_shifts": False},
        {"export": "a", "id": "pumped", "device_type": "dishwasher", "label": "ECO",
         "prog_end_s": 9000.0, "trace_end_s": 9000.0},
    ]
    assert end_gate_eval._mark_truth_uncertain(rows, {}) == 1  # noqa: SLF001
    assert rows[0]["truth_uncertain"] is True


# --- Round 17 runtime findings ----------------------------------------------------------

def test_a_negative_last_reading_survives_a_restart(run) -> None:  # noqa: F811
    """B1: a plug reporting -0.2 W at rest is quiet; the restore dropped the signed
    reading as malformed, so Finish after a restart with no new report fell back
    to a plain hand end."""
    from datetime import timedelta

    from custom_components.ha_washdata.const import TerminationReason
    from custom_components.ha_washdata.cycle_detector import CycleDetector
    from tests.test_item_753_finish import T0, WASH_S, _cfg

    r = run("washing_machine", matched=False)
    r.det._config.min_off_gap = 1200  # noqa: SLF001
    r.feed(500.0, WASH_S)
    r.feed(-0.2, WASH_S + 400)
    snap = r.det.get_state_snapshot()
    ends: list[dict] = []
    det = CycleDetector(_cfg("washing_machine"), lambda *_: None, ends.append)
    det._config.min_off_gap = 1200  # noqa: SLF001
    r.t += 5
    assert det.restore_state_snapshot(snap)
    assert det._real_reading_before_restart is not None  # noqa: SLF001
    assert det._real_reading_before_restart[1] == pytest.approx(-0.2)  # noqa: SLF001
    r.t += 5
    det.user_stop()
    assert ends and ends[0]["termination_reason"] == TerminationReason.USER_FINISH
    del T0, timedelta


def test_a_restored_pulse_run_still_refuses_a_negative_length() -> None:
    from custom_components.ha_washdata.cycle_detector import CycleDetector

    assert CycleDetector._restored_stamped_value(["2026-09-01T10:00:00+00:00", -3]) == (None, 0.0)  # noqa: SLF001


def test_blueprint_mapping_compare_indexes_its_keys() -> None:
    """B6: each key scanned the other mapping, n^2 compares on a big template."""
    from custom_components.ha_washdata.blueprint_catalog import _same

    calls = {"n": 0}

    class K:
        def __init__(self, i: int) -> None:
            self.i = i

        def __hash__(self) -> int:
            return hash(self.i)

        def __eq__(self, other: object) -> bool:
            calls["n"] += 1
            return isinstance(other, K) and other.i == self.i

    n = 2000
    assert _same({K(i): i for i in range(n)}, {K(i): i for i in range(n)})
    assert calls["n"] < 10 * n
    assert not _same({True: 0}, {1: 0})
    assert not _same({(True, 2): 0}, {(1, 2): 0})
    assert _same({(1, 2): 0}, {(1, 2): 0})


def test_a_retired_suggestion_key_is_not_live() -> None:
    """B14: a model-owned Min Off Gap from before 0.6.3 passed the setup purge,
    since its owner still runs; no pass writes these keys any more."""
    from custom_components.ha_washdata.suggestion_engine import is_live_suggestion

    stored = {
        "min_off_gap": {"value": 600, "owner": "model"},
        "min_power": {"value": 3.0, "owner": "detection"},
        "end_energy_threshold": {"value": 0.1, "owner": "detection"},
        "profile_match_min_duration_ratio": {"value": 0.1, "owner": "model", "corrective": True},
    }
    for key in ("min_off_gap", "min_power", "end_energy_threshold"):
        assert is_live_suggestion(key, stored[key], stored, "washing_machine") is False, key
    assert is_live_suggestion(
        "profile_match_min_duration_ratio", stored["profile_match_min_duration_ratio"],
        stored, "washing_machine",
    ) is True


async def test_an_aborted_detail_replay_is_an_error(hass, monkeypatch) -> None:
    """B9: a replay whose step raised finished as a normal result; the panel
    showed the partial outcome as the simulation."""
    from types import SimpleNamespace

    from custom_components.ha_washdata import playground, task_registry, ws_api

    class _Sim:
        ready, n_readings = True, 1

        def step(self, *_a): return None
        def run_tail(self): return None
        def finalize(self): return {"outcome": {"aborted": True}}

    monkeypatch.setattr(ws_api, "_playground_context", lambda *_a: (None, None, {}, {}, None))
    monkeypatch.setattr(playground, "build_cycle_detail_sim_by_id", lambda *_a: _Sim())
    reg = task_registry.get_registry(hass)
    task = reg.start("pg_detail", entry_id="e1") if hasattr(reg, "start") else None
    if task is None:
        task = SimpleNamespace(cancel_requested=False)
    finished: dict = {}
    monkeypatch.setattr(reg, "finish", lambda _t, **kw: finished.update(kw))
    monkeypatch.setattr(reg, "update", lambda *_a, **_k: None)
    await ws_api._pg_detail_task(hass, task, "e1", "c1", None)  # noqa: SLF001
    assert finished["state"] == task_registry.STATE_ERROR


async def test_a_held_end_is_marked_for_the_panel(hass, setup_washdata_entry) -> None:
    """B8: a short run waiting for its final match shows as ending, so the panel
    offered Finish and Cancel, which do nothing there. The device says so."""
    from unittest.mock import MagicMock

    from custom_components.ha_washdata import ws_api
    from custom_components.ha_washdata.const import DOMAIN
    from custom_components.ha_washdata.cycle_detector import STATE_ENDING, STATE_INTERRUPTED

    entry = await setup_washdata_entry()
    det = hass.data[DOMAIN][entry.entry_id].detector

    def info() -> dict:
        conn = MagicMock()
        ws_api.ws_get_devices(hass, conn, {"id": 1, "type": "ha_washdata/get_devices"})
        devices = conn.send_result.call_args[0][1]["devices"]
        return next(d for d in devices if d["entry_id"] == entry.entry_id)

    assert info()["end_label_pending"] is False
    det._state = STATE_INTERRUPTED  # noqa: SLF001
    det._end_label_pending = True  # noqa: SLF001
    got = info()
    assert got["detector_state"] == STATE_ENDING
    assert got["end_label_pending"] is True
    det._state = STATE_ENDING  # noqa: SLF001
    det._end_label_pending = False  # noqa: SLF001
    assert info()["end_label_pending"] is False


# --- end_gate_rowdiff / end_gate_eval --compare ------------------------------------------

def _rd():
    from devtools import end_gate_rowdiff

    return end_gate_rowdiff


def _row(rid: str = "c1", **kw) -> dict:
    base = {"export": "cycle_data/e", "id": rid, "device_type": "washing_machine",
            "label": "Cotton", "prog_end_s": 3600.0, "first_end_s": 3800.0,
            "end_offset_s": 3800.0, "detected_count": 1, "final_duration_s": 3800.0,
            "termination_reason": "timeout", "finish_reasons": ["timeout"],
            "finishes_s": [3800.0], "detected": True, "active_span_s": 3600.0,
            "active_end_s": 3600.0, "last_high_s": 3500.0, "matched_profile": "Cotton",
            "confidence": 0.9, "truth_uncertain": False, "ac_final_s": None, "aw_entry": None}
    base.update(kw)
    return base


def test_rowdiff_reports_a_changed_end_gate() -> None:
    """B16: a close that moved from quiet_wait to the flat-standby wait at the same
    time read as unchanged."""
    rd = _rd()
    b, a = _row(end_gate="quiet_wait"), _row(end_gate="quiet_wait_flat_standby")
    assert rd.verdict(b, a) == "gate changed"
    assert rd.verdict(_row(), _row(end_gate="quiet_wait")) is None  # an older row has none


def test_rowdiff_prints_standby_measured_only_before(capsys) -> None:
    """B15: the table was printed only when the after arm had standby rows."""
    rd = _rd()
    before = [_row(standby_start_s=3700.0, standby_level_w=3.0, standby_end_s=4000.0)]
    after = [_row()]
    rd.print_md(rd.compare(before, after))
    assert "<=5m" in capsys.readouterr().out


def test_rowdiff_leaves_ambiguous_keys_unpaired(capsys) -> None:
    """B17: two cycles sharing a key kept only the last row and paired it silently."""
    rd = _rd()
    before = [_row("None", first_end_s=3700.0), _row("None", first_end_s=3900.0)]
    after = [_row("None", first_end_s=3700.0), _row("None", first_end_s=3600.0)]
    out = rd.compare(before, after)
    assert out["paired"] == 0
    assert out["ambiguous"] == 1
    rd.print_md(out)
    assert "ambiguous" in capsys.readouterr().out


def test_compare_prints_paired_early_ends_when_one_arm_never_closes(tmp_path, capsys) -> None:
    """B18: the after arm closing nothing made its summary n=0, and the paired
    early-end and cut counts were skipped with the lag figures."""
    import json as _json

    from devtools import end_gate_eval

    b = tmp_path / "b.json"
    a = tmp_path / "a.json"
    b.write_text(_json.dumps([_row()]))
    a.write_text(_json.dumps([_row(detected=False, first_end_s=None, end_offset_s=None,
                                   detected_count=0, final_duration_s=None,
                                   finish_reasons=[], finishes_s=[])]))
    end_gate_eval._compare(str(b), str(a))  # noqa: SLF001
    assert "paired early ends" in capsys.readouterr().out


# --- end_gate_eval replay hygiene ---------------------------------------------------------

def test_cadence_replay_reads_readings_in_time_order() -> None:
    """B20: an out-of-order trace sampled the 0 s value at 10 s."""
    from devtools import end_gate_eval

    end_gate_eval._integration()  # noqa: SLF001
    out = end_gate_eval._with_cadence(  # noqa: SLF001
        {"power_data": [[0, 1], [20, 3], [10, 2], [30, 4]]}, 10, 0, "x"
    )["power_data"]
    assert out[:3] == [[0, 1.0], [10, 2.0], [20, 3.0]]


def test_an_aborted_replay_is_a_failed_replay() -> None:
    """B21: a replay whose step raised still gave a row, read as never closed."""
    from devtools import end_gate_eval

    assert end_gate_eval._replay_failed({"error": "x"})  # noqa: SLF001
    assert end_gate_eval._replay_failed({"outcome": {"aborted": True}})  # noqa: SLF001
    assert not end_gate_eval._replay_failed({"outcome": {"detected": False}})  # noqa: SLF001


def test_the_harness_replay_keeps_every_event(monkeypatch) -> None:
    """B22: the Playground keeps 300 events per cycle; a replay that filled the log
    lost its close and read as never closed. The harness lifts the cap for its own
    replay only."""
    from custom_components.ha_washdata import playground
    from devtools import end_gate_eval

    seen: list[int] = []

    class _Sim:
        ready = False

        def __init__(self, *_a, **_k) -> None:
            seen.append(playground.MAX_EVENTS_PER_CYCLE)

        def empty_payload(self) -> dict:
            return {}

    end_gate_eval._integration()  # noqa: SLF001
    before = playground.MAX_EVENTS_PER_CYCLE
    monkeypatch.setattr(playground, "_DetailSim", _Sim)
    end_gate_eval._simulate({}, None, None, {}, None)  # noqa: SLF001
    assert seen and seen[0] > 10**6
    assert playground.MAX_EVENTS_PER_CYCLE == before


def test_rowdiff_exits_non_zero_when_nothing_pairs(tmp_path) -> None:
    """PR #558 review round 19: two exports with disjoint cycles compared nothing
    and exited 0, like a comparison with no changes."""
    import json as _json  # pylint: disable=import-outside-toplevel

    rd = _rd()
    b, a, same = tmp_path / "b.json", tmp_path / "a.json", tmp_path / "s.json"
    b.write_text(_json.dumps([_row("c1")]))
    a.write_text(_json.dumps([_row("c2")]))
    same.write_text(_json.dumps([_row("c1")]))
    assert rd.main([str(b), str(a)]) != 0
    assert rd.main([str(b), str(same)]) == 0


def test_a_replay_that_raises_is_counted_as_failed(monkeypatch) -> None:
    """PR #558 review round 19: a raised replay was skipped before the failure
    count, so the report gave no warning that its row was left out."""
    from devtools import end_gate_eval

    def _boom(*_a, **_k):
        raise RuntimeError("tail step")

    monkeypatch.setattr(end_gate_eval, "_simulate", _boom)
    assert end_gate_eval._simulate_or_fail({}, None, None, {}, None) is None  # noqa: SLF001
    monkeypatch.setattr(end_gate_eval, "_simulate", lambda *_a: {"outcome": {"aborted": True}})
    assert end_gate_eval._simulate_or_fail({}, None, None, {}, None) is None  # noqa: SLF001
    monkeypatch.setattr(end_gate_eval, "_simulate", lambda *_a: {"outcome": {"detected": False}})
    assert end_gate_eval._simulate_or_fail({}, None, None, {}, None) == {"outcome": {"detected": False}}  # noqa: SLF001


# --- Finish across a recovered sensor outage (round 20) ------------------------------

@pytest.mark.parametrize("recovered", [True, False])
def test_a_finish_counts_no_sensor_outage_as_quiet(run, recovered) -> None:  # noqa: F811
    """PR #558 review round 20: low, unavailable 10 s later for 190 s, low again,
    Finish 1 s later counted 201 s as quiet against the 180 s Off Delay and
    trusted the run. The outage is unobserved like a restart gap; the quiet on
    both sides still counts. An outage still open at the press is not quiet either."""
    from datetime import timedelta

    from custom_components.ha_washdata.const import TerminationReason
    from tests.test_item_753_finish import T0, WASH_S

    r = run("washing_machine", matched=False)
    r.det._config.min_off_gap = 1200  # noqa: SLF001
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 10)
    r.det.mark_sensor_unavailable(T0 + timedelta(seconds=WASH_S + 10))
    if recovered:
        r.det.process_reading(0.0, T0 + timedelta(seconds=WASH_S + 200))
    end = r.press(WASH_S + 201)
    assert end["termination_reason"] == TerminationReason.USER


def test_a_legacy_sub_minute_string_delay_turns_the_reminder_off() -> None:
    """PR #558 review round 20: "0.5" from a legacy export on a door-sensor device
    raised in int(), fell back to 60 min, turned the switch on and kept the
    string, which the manager reads as 0: on, and never reminding."""
    from custom_components.ha_washdata import _fold_unload_reminder_payload
    from custom_components.ha_washdata.const import CONF_DOOR_SENSOR_ENTITY

    payload = {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: "0.5"}
    _fold_unload_reminder_payload(
        payload, {CONF_DOOR_SENSOR_ENTITY: "binary_sensor.door"}, legacy=True
    )
    assert not payload.get(CONF_NOTIFY_UNLOAD_ENABLED)
    assert payload.get(CONF_NOTIFY_UNLOAD_DELAY_MINUTES) in (None, 0) or (
        CONF_NOTIFY_UNLOAD_DELAY_MINUTES not in payload
    )


def test_rowdiff_reports_a_changed_anti_wrinkle_restart_count() -> None:
    """PR #558 review round 20: an added anti-wrinkle restart probe that aborted
    left every compared field equal and the row was skipped."""
    rd = _rd()
    assert rd.verdict(_row(aw_restarts=0), _row(aw_restarts=1)) == "aw restarts changed"
    assert rd.verdict(_row(), _row(aw_restarts=1)) is None  # an older row has none


def test_rowdiff_prints_a_restart_only_change(capsys) -> None:
    """PR #558 review round 21: the restart verdict was missing from VERDICTS, so
    printing a comparison holding one raised KeyError."""
    rd = _rd()
    rd.print_md(rd.compare([_row(aw_restarts=0)], [_row(aw_restarts=1)]))
    assert "aw restarts changed" in capsys.readouterr().out


def test_decisive_switching_counts_the_replays_it_skipped(capsys) -> None:
    """PR #558 review round 20: a replay that raised or failed vanished from the
    switching denominators with no count."""
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import decisive_margin_eval as dme  # noqa: PLC0415

    row = {
        "device_type": "washing_machine", "label": "Eco", "scorable": True,
        "commit_frac": 0.2, "commit_s": 600.0, "committed": True, "first_right": True,
        "final_right": True, "notify_right": True, "switches": 0, "reverts": 0,
        "wrong_to_right": 0, "right_to_wrong": 0, "changes": [],
    }
    dme._print_switching([row, {"device_type": "washing_machine", "skipped": True}], True)
    out = capsys.readouterr().out
    assert "replays skipped: 1 (washing_machine 1)" in out


def test_a_finish_counts_no_outage_saved_open_across_a_restart_as_quiet(run) -> None:  # noqa: F811
    """PR #558 review round 21: low, unavailable 10 s later, a snapshot 180 s into
    the outage, HA back 10 s later and the sensor with it, Finish 1 s after: the
    snapshot lost the open outage, so only the 10 s restart was deducted and 191 s
    counted against the 180 s Off Delay. Saved as a span to the snapshot, it is
    deducted too; a restart with no outage keeps the quiet seen before it."""
    from datetime import timedelta

    from custom_components.ha_washdata.const import TerminationReason
    from custom_components.ha_washdata.cycle_detector import CycleDetector
    from tests.test_item_753_finish import T0, WASH_S, _cfg

    for outage in (True, False):
        r = run("washing_machine", matched=False)
        r.det._config.min_off_gap = 1200  # noqa: SLF001
        r.feed(500.0, WASH_S)
        r.feed(0.0, WASH_S + 10)
        if outage:
            r.det.mark_sensor_unavailable(T0 + timedelta(seconds=WASH_S + 20))
        r.t = WASH_S + 200
        snap = r.det.get_state_snapshot()
        ends: list[dict] = []
        det = CycleDetector(_cfg("washing_machine"), lambda *_: None, ends.append)
        det._config.min_off_gap = 1200  # noqa: SLF001
        r.t = WASH_S + 210
        assert det.restore_state_snapshot(snap)
        det.process_reading(0.0, T0 + timedelta(seconds=WASH_S + 210))
        r.t = WASH_S + 211
        det.user_stop()
        assert ends
        want = TerminationReason.USER if outage else TerminationReason.USER_FINISH
        assert ends[0]["termination_reason"] == want, outage
