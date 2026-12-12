"""PR #558 review, round 27: the findings, each reproduced."""
# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from datetime import timedelta

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from tests.test_import_selective import mock_hass, store  # noqa: F401


# --- A restored load's door check keeps the load it is checking ------------------------------

def _restored_due(hass: HomeAssistant):
    """A one-shot 45 min reminder, HA back at 44:30 with the door sensor not up yet:
    on the 45:30 tick the reminder is due and the door check still holds it."""
    from tests.test_item_752_standalone_unload_reminder import _enter_clean, _make  # noqa: PLC0415

    hass.states.async_set("binary_sensor.door", "unavailable")
    mgr = _make(hass, door="binary_sensor.door", delay_min=45, reset_s=1800)
    _enter_clean(mgr)
    start = dt_util.now() - timedelta(minutes=44, seconds=30)
    mgr._clean_state_start = mgr._cycle_completed_time = start  # noqa: SLF001
    record = mgr._clean_state_record()  # noqa: SLF001
    mgr._is_clean_state = False  # noqa: SLF001
    assert mgr._apply_clean_record(record)  # noqa: SLF001
    return mgr


async def test_a_due_reminder_held_by_the_door_check_keeps_the_load(hass: HomeAssistant) -> None:
    """The tick suppressed the reminder for the door check, then the 30 min reset
    cleared Clean: the closed door reported a minute later had nothing to remind about."""
    from tests.test_item_752_standalone_unload_reminder import _reminders  # noqa: PLC0415

    mgr = _restored_due(hass)
    await hass.async_block_till_done()
    now = dt_util.utcnow() + timedelta(minutes=1)
    await mgr._handle_state_expiry(now)  # noqa: SLF001
    assert _reminders(mgr) == 0
    assert mgr.is_clean_state is True, "the reset cleared the load during the door check"
    hass.states.async_set("binary_sensor.door", "off")
    mgr._recheck_restored_clean_door(hass)  # noqa: SLF001
    await mgr._handle_state_expiry(now + timedelta(minutes=1))  # noqa: SLF001
    assert _reminders(mgr) == 1


async def test_a_door_open_after_the_restart_still_clears_without_a_reminder(
    hass: HomeAssistant,
) -> None:
    from tests.test_item_752_standalone_unload_reminder import _reminders  # noqa: PLC0415

    mgr = _restored_due(hass)
    await hass.async_block_till_done()
    now = dt_util.utcnow() + timedelta(minutes=1)
    await mgr._handle_state_expiry(now)  # noqa: SLF001
    hass.states.async_set("binary_sensor.door", "on")
    mgr._recheck_restored_clean_door(hass)  # noqa: SLF001
    await mgr._handle_state_expiry(now + timedelta(minutes=1))  # noqa: SLF001
    assert mgr.is_clean_state is False
    assert _reminders(mgr) == 0


async def test_the_door_check_hold_ends_with_its_window(hass: HomeAssistant) -> None:
    """Bounded: a sensor that never reports does not pin the load past the wait."""
    from tests.test_item_752_standalone_unload_reminder import _reminders  # noqa: PLC0415

    mgr = _restored_due(hass)
    await hass.async_block_till_done()
    now = dt_util.utcnow() + timedelta(minutes=1)
    assert mgr._unload_nag_active(now) is True  # noqa: SLF001
    later = now + timedelta(seconds=541)
    await mgr._handle_state_expiry(later)  # noqa: SLF001
    assert _reminders(mgr) == 1


# --- A reference the insert cannot date leaves the restore point alone ------------------------

async def test_a_reference_span_no_date_can_hold_keeps_the_restore_point(store) -> None:  # noqa: F811
    """A 1e14 s trace passed the wipe guard, the restore point was saved over, the
    insert raised on its end time and the old references were put back: Undo then
    pointed at an import that changed nothing."""
    from unittest.mock import AsyncMock, patch  # noqa: PLC0415

    from tests.test_import_selective import _cyc, _payload  # noqa: PLC0415

    store._data["profiles"]["Cotton 40"] = {"avg_duration": 3600.0}
    store._data["reference_cycles"] = [{**_cyc("old", "Cotton 40", 2000)}]
    traceless = {**_cyc("r1", "Cotton 40", 2000), "power_data": []}
    huge = {**_cyc("p1", "Cotton 40", 2000), "power_data": [[0, 100], [100000000000000, 0]]}
    snap = AsyncMock(return_value=True)
    with patch.object(store, "async_save_pre_import_snapshot", snap), pytest.raises(ValueError):
        await store.async_import_data_selective(
            _payload(profiles={"Cotton 40": {"avg_duration": 3600}}, refs=[traceless], past=[huge]),
            selection={"categories": ["reference_cycles", "real_cycles"]}, mode="replace",
            cycle_destination="reference", local_device_type="washing_machine",
        )
    snap.assert_not_awaited()
    assert [c["id"] for c in store._data["reference_cycles"]] == ["old"]


def test_an_ordinary_reference_span_is_still_usable() -> None:
    from custom_components.ha_washdata.profile_store import _usable_reference_pairs  # noqa: PLC0415

    assert _usable_reference_pairs([[0, 100], [7200, 0]]) == [[0.0, 100.0], [7200.0, 0.0]]
    assert _usable_reference_pairs([[0, 100], [100000000000000, 0]]) is None


# --- A programme's removed sample is re-pointed before the import awaits ----------------------

async def test_a_label_edit_during_the_import_rebuild_keeps_a_programme(store) -> None:  # noqa: F811
    """A's only reference was its sample; the replace brought an interrupted A trace
    (not stored as a reference) and a completed B one. While B's rebuild awaited, a
    label edit's orphan cleanup saw A's sample missing and deleted A."""
    from tests.test_import_selective import _cyc, _payload  # noqa: PLC0415

    store._data["profiles"]["A"] = {"avg_duration": 3600.0, "sample_cycle_id": "oldA"}
    store._data["profiles"]["B"] = {"avg_duration": 3600.0}
    store._data["reference_cycles"] = [{**_cyc("oldA", "A", 2000)}]
    real_rebuild = store.async_rebuild_envelope
    swept: list[int] = []

    async def rebuild(name, *args, **kwargs):
        if not swept:
            swept.append(store.cleanup_orphaned_profiles())  # a label edit meanwhile
        return await real_rebuild(name, *args, **kwargs)

    store.async_rebuild_envelope = rebuild
    await store.async_import_data_selective(
        _payload(
            profiles={"A": {"avg_duration": 3600}, "B": {"avg_duration": 3600}},
            refs=[
                {**_cyc("ra", "A", 2000), "status": "interrupted"},
                {**_cyc("rb", "B", 1500)},
            ],
        ),
        selection={"categories": ["reference_cycles"]}, mode="replace",
        local_device_type="washing_machine",
    )
    assert swept == [0], "the cleanup found a broken sample link mid-import"
    assert "A" in store.get_profiles()


# --- A split replay does not teach the loop the whole cycle -----------------------------------

def test_a_replay_that_kept_two_pieces_is_marked_split(monkeypatch) -> None:
    import types  # noqa: PLC0415

    from custom_components.ha_washdata import playground  # noqa: PLC0415
    from devtools import closed_loop_eval as cl  # noqa: PLC0415

    mgr = types.SimpleNamespace(
        config_entry=types.SimpleNamespace(data={}, options={}),
        detector=types.SimpleNamespace(config=None),
    )
    out = {"outcome": {"detected": True, "detected_count": 2, "matched_profile": "A",
                       "expected_s": 5000.0}}
    monkeypatch.setattr(playground, "simulate_cycle_detail", lambda *_a, **_k: out)
    assert cl._live_end(None, mgr, {}) == cl.LIVE_SPLIT  # noqa: SLF001
    out["outcome"]["detected_count"] = 1
    assert cl._live_end(None, mgr, {}) == ("A", 5000.0)  # noqa: SLF001


async def test_a_split_replay_stops_the_arm_before_it_learns(monkeypatch) -> None:
    """Live learns each kept piece with its own match; the harness learned the whole
    trace with the full-trace match, and that trace shaped the next envelope."""
    import types  # noqa: PLC0415
    from unittest.mock import AsyncMock  # noqa: PLC0415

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
    monkeypatch.setattr(cl, "_live_end", lambda *_a: cl.LIVE_SPLIT)
    steps: list[int] = []

    async def _step(*_a, **_k):
        steps.append(1)
        return "A", False, False

    monkeypatch.setattr(cl, "_shipped_step", _step)
    arm = sorted(cl.ANSWER_SHARE)[0]
    seq = [{"profile_name": "A"}, {"profile_name": "A"}]
    _t, rows = await cl.run_arm(types.SimpleNamespace(path="x"), arm, seq, [], {}, live_commit=True)
    assert steps == []
    assert len(rows) == 1 and rows[0]["split"] is True
    assert cl.tally(rows)["live_error"] == 1, "left out of the rates like a failed replay"


# --- A Boolean or malformed record does not set a programme's length --------------------------

def test_a_boolean_duration_is_no_programme_length(store) -> None:  # noqa: F811
    """``duration: true`` read as 1.0 s, so a 400 s natural end under a 600 s
    Completion Minimum was promoted against it rather than the stated 1,200 s."""
    store._data["past_cycles"] = [
        {"id": "a", "profile_name": "Eco", "status": "completed", "duration": True},
    ]
    assert store.get_profile_median_duration("Eco", completed_only=True, min_count=1) is None
    store._data["past_cycles"].append(
        {"id": "b", "profile_name": "Eco", "status": "completed", "duration": 7200.0}
    )
    assert store.get_profile_median_duration("Eco", completed_only=True, min_count=1) == 7200.0


async def test_a_boolean_history_duration_is_not_imported(store) -> None:  # noqa: F811
    from tests.test_import_selective import _cyc, _payload  # noqa: PLC0415

    store._data["profiles"]["Eco"] = {"avg_duration": 1200.0}
    await store.async_import_data_selective(
        _payload(profiles={"Eco": {"avg_duration": 1200}},
                 past=[{**_cyc("t", "Eco", 2000), "duration": True},
                       {**_cyc("ok", "Eco", 2000)}]),
        selection={"categories": ["real_cycles"]}, mode="merge",
        cycle_destination="real_history", local_device_type="washing_machine",
    )
    durations = [c["duration"] for c in store.get_past_cycles()]
    assert durations == [3600.0]


def test_a_malformed_end_reason_keeps_the_valid_completed_median(store) -> None:  # noqa: F811
    """``termination_reason: []`` raised in the set test and the whole median went,
    so the promotion fell back to a 300 s hand-set baseline."""
    store._data["past_cycles"] = [
        {"id": "a", "profile_name": "Eco", "status": "completed", "duration": 7200.0},
        {"id": "b", "profile_name": "Eco", "status": "completed", "duration": 300.0,
         "termination_reason": []},
        {"id": "c", "profile_name": "Eco", "status": "completed", "duration": 7000.0,
         "termination_reason": "smart"},
    ]
    assert store.get_profile_median_duration("Eco", completed_only=True, min_count=1) == 7100.0
    assert store.get_profile_median_duration("Eco", natural_only=True, min_count=1) == 7000.0


# --- A Cancel record is no stopped trace for the correction check -----------------------------

def test_a_cancelled_run_stored_force_stopped_is_not_read_as_a_stop() -> None:
    """An import kept status force_stopped beside user_cancel; the status alone let
    its resumed pause veto a correction, though Cancel must not feed learning."""
    from custom_components.ha_washdata.suggestion_engine import _cut_stopped_traces  # noqa: PLC0415

    trace = [[float(t), 200.0 if t < 600 or t >= 900 else 2.0] for t in range(0, 1500, 30)]
    cancelled = {"status": "force_stopped", "termination_reason": "user_cancel",
                 "power_data": trace}
    watchdog = {"status": "force_stopped", "termination_reason": "force_stopped",
                "power_data": trace}
    assert _cut_stopped_traces([cancelled], 4.0) == []
    assert len(_cut_stopped_traces([watchdog], 4.0)) == 1


# --- One unrepresentable deadline keeps the others -------------------------------------------

def test_a_start_in_year_9999_keeps_the_other_window_deadlines() -> None:
    """+30 days on 31 Dec 9999 raised and the whole bound went (None), so a normal
    run that left its window that morning stayed counted until the date changed."""
    from datetime import datetime, timezone  # noqa: PLC0415

    from custom_components.ha_washdata.usage_stats import usage_next_change  # noqa: PLC0415

    now = datetime(2026, 12, 12, 9, 0, tzinfo=timezone.utc)
    normal = {"status": "completed", "start_time": "2026-11-12T10:00:00+00:00"}
    far = {"status": "completed", "start_time": "9999-12-31T00:00:00+00:00"}
    assert usage_next_change([normal], now) == datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)
    assert usage_next_change([normal, far], now) == datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc)


# --- A label cleared and set again during Apply moves the evidence token ----------------------

async def test_a_label_cleared_and_restored_moves_the_correction_token(store) -> None:  # noqa: F811
    """With the only labelled run unlabelled during the check, the matched split scan
    was skipped; the label came back before the second read and both tokens agreed."""
    from custom_components.ha_washdata.learning import end_gate_evidence_token  # noqa: PLC0415
    from tests.test_import_selective import _cyc  # noqa: PLC0415

    store._data["profiles"]["Eco"] = {"avg_duration": 3600.0, "sample_cycle_id": "a"}
    store._data["past_cycles"] = [{**_cyc("a", "Eco", 2000), "label_source": "manual"}]
    before = end_gate_evidence_token(store)
    await store.assign_profile_to_cycle("a", None)
    await store.assign_profile_to_cycle("a", "Eco")
    assert end_gate_evidence_token(store) != before


# --- A failed settings save does not bring back a wiped history -------------------------------

async def test_a_failed_settings_save_after_a_wipe_keeps_the_history_empty(store) -> None:  # noqa: F811
    """Wipe History cleared the log while a correction's save awaited; the save was
    cancelled and its rollback put the old rows back."""
    import asyncio  # noqa: PLC0415
    from unittest.mock import patch  # noqa: PLC0415

    store._data["settings_changelog"] = [
        {"key": "stop_threshold_w", "old": 2, "new": 3, "timestamp": "2026-12-01T10:00:00+00:00"},
    ]

    async def save():
        store._data["settings_changelog"] = []  # Wipe History meanwhile
        store._data["settings_sources"] = {}
        raise asyncio.CancelledError

    with patch.object(store, "async_save", save), pytest.raises(asyncio.CancelledError):
        await store.async_record_settings_changes(
            [{"key": "start_threshold_w", "old": 5, "new": 6, "source": "user"}]
        )
    assert store._data["settings_changelog"] == []


async def test_a_failed_settings_save_still_restores_rows_its_cap_dropped(store) -> None:  # noqa: F811
    import asyncio  # noqa: PLC0415
    from unittest.mock import patch  # noqa: PLC0415

    rows = [{"key": f"k{i}", "old": 0, "new": i, "timestamp": f"2026-12-01T10:{i:02d}:00+00:00"}
            for i in range(store.SETTINGS_CHANGELOG_MAX)]
    store._data["settings_changelog"] = list(rows)

    async def save():
        raise asyncio.CancelledError

    with patch.object(store, "async_save", save), pytest.raises(asyncio.CancelledError):
        await store.async_record_settings_changes([{"key": "new", "old": 1, "new": 2}])
    assert sorted(r["key"] for r in store._data["settings_changelog"]) == sorted(r["key"] for r in rows)


# --- A rejected reference creates no programme --------------------------------------------------

async def test_a_rejected_reference_creates_no_programme(store) -> None:  # noqa: F811
    """A reference for a new programme A with ``duration: "bad"`` and an empty trace
    created and counted A, then the insert added nothing: a programme with no
    sample or envelope."""
    from tests.test_import_selective import _cyc, _payload  # noqa: PLC0415

    store._data["profiles"]["B"] = {"avg_duration": 3600.0}
    summary = await store.async_import_data_selective(
        _payload(refs=[{**_cyc("rb", "B", 1500)},
                       {**_cyc("ra", "A", 1500), "duration": "bad", "power_data": []}]),
        selection={"categories": ["reference_cycles"]}, mode="merge",
        local_device_type="washing_machine",
    )
    assert "A" not in store.get_profiles()
    assert summary["profiles_imported"] == 0


async def test_a_reference_with_an_unreadable_duration_imports_on_its_trace_span(store) -> None:  # noqa: F811
    from tests.test_import_selective import _cyc, _payload  # noqa: PLC0415

    summary = await store.async_import_data_selective(
        _payload(refs=[{**_cyc("ra", "A", 1500, dur=1800), "duration": "bad"}]),
        selection={"categories": ["reference_cycles"]}, mode="merge",
        local_device_type="washing_machine",
    )
    assert summary["profiles_imported"] == 1
    span = store._data["reference_cycles"][-1]["duration"]
    assert span > 0
    assert store.get_profiles()["A"]["avg_duration"] == span



# --- A first programme shown during Ending counts as an Ending change --------------------------

def test_a_commit_while_ending_counts_as_an_ending_change(tmp_path, monkeypatch) -> None:
    """The detector ran a match tick in ENDING and committed the first programme:
    the display went from detecting to a programme, the report showed 0 changes."""
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import decisive_margin_eval as dme  # noqa: PLC0415
    from tests.test_audit_match_decide_11_decisive_margin_loo import _export  # noqa: PLC0415

    path = tmp_path / "export.json"
    _export(path)
    pg = dme._eg().playground  # noqa: SLF001
    events = [
        {"type": "state", "t": 5.0, "detail": "running->ending"},
        {"type": "match_commit", "t": 10.0, "detail": "A (conf=0.80)"},
        {"type": "finished", "t": 20.0, "detail": ""},
    ]
    monkeypatch.setattr(pg, "simulate_cycle_detail",
                        lambda *_a, **_k: {"outcome": {"detected": True}, "events": events})
    rows = [r for r in dme._switching_rows((str(path), False, False)) if not r.get("skipped")]  # noqa: SLF001
    assert rows
    for r in rows:
        assert r["ending_commits"] == 1
        assert r["ending_changes"] == 1
        assert r["changes"] == [], "kept apart from a switch between programmes"


# --- Row diff: a moved programme end is a changed row -----------------------------------------

def test_a_moved_programme_end_is_a_changed_row() -> None:
    """Both replays finished at 1000 s; the programme end moved 1050 -> 1100, which
    turns the first finish into a false "done". The row was skipped as unchanged."""
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import end_gate_rowdiff as rd  # noqa: PLC0415

    row = {"detected": True, "first_end_s": 1000.0, "end_offset_s": 1000.0,
           "final_duration_s": 1000.0, "detected_count": 1, "termination_reason": "timeout",
           "finish_reasons": ["timeout"], "finishes_s": [1000.0], "active_span_s": 1000.0,
           "device_type": "washing_machine", "matched_profile": None, "confidence": None}
    b, a = {**row, "prog_end_s": 1050.0}, {**row, "prog_end_s": 1100.0}
    assert rd._changed(b, a)  # noqa: SLF001
    assert rd.verdict(b, a) == "new early"
    assert not rd._same(b, a), "an ablation cannot claim to restore this row"  # noqa: SLF001
    moved = {**row, "prog_end_s": 1010.0}
    assert rd.verdict({**row, "prog_end_s": 1020.0}, moved) == "programme end moved"


# --- Row trace: a selector that matched nothing is named and fails the run --------------------

def test_the_row_trace_names_a_selector_that_matched_nothing(monkeypatch, capsys) -> None:
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import end_gate_row_trace as rt  # noqa: PLC0415

    cycles = [{"id": "abc111"}, {"id": "def222"}]
    eg = SimpleNamespace(REPO=Path("/nonexistent"))
    eg._parse_cadence = lambda s: None
    eg._setup_replay = lambda *a: None
    eg._corpus_module = lambda: SimpleNamespace(
        load_corpus=lambda corpus: ([SimpleNamespace(path="dev/x.json")], None))
    eg._export_key = lambda p: "dev/x.json"
    eg._export_doc = lambda *a: ({}, "washing_machine", cycles)
    eg._simulate = lambda *a: {"ok": True}

    def replay(path, *a, only, **k):
        eg._simulate(cycles[next(iter(only))], None, None, None, None)
        return [(None, {"row": 1})]

    eg._replay_export = replay
    printed: list[int] = []
    monkeypatch.setattr(rt, "_harness", lambda: eg)
    monkeypatch.setattr(rt, "_install_fire_probe", lambda: None)
    monkeypatch.setattr(rt, "_print_row", lambda *a: printed.append(a[4]))
    rc = rt.main(["dev/x.json", "abc,zzz9"])
    assert printed == [0], "the matching cycle still replays"
    assert rc != 0
    assert "'zzz9'" in capsys.readouterr().err
    printed.clear()
    assert rt.main(["dev/x.json", "abc"]) == 0


# --- Store brand picker: a curly apostrophe finds a cleaned brand -----------------------------

@pytest.mark.asyncio
async def test_the_brand_picker_finds_a_cleaned_name_from_its_curly_spelling() -> None:
    """Shared as De’Longhi, stored as ``de'longhi``; typing the curly form in a cold
    picker found nothing. Both prefixes are queried (server-side, each capped) and
    a brand held under either spelling is listed once."""
    from tests.test_store_client import _client, _Resp, _Session  # noqa: PLC0415

    s = _Session()
    s.queue_post(_Resp(200, [  # the raw prefix: an older brand kept its curly id
        {"document": {"name": ".../brands/de’longhi",
                      "fields": {"brand_lc": {"stringValue": "de’longhi"}}}},
    ]))
    s.queue_post(_Resp(200, [  # the cleaned prefix
        {"document": {"name": ".../brands/de'longhi",
                      "fields": {"brand_lc": {"stringValue": "de'longhi"}}}},
    ]))
    c = _client(s)
    items = await c.list_brands(q="De’L")
    assert sorted(i["id"] for i in items) == sorted(["de'longhi", "de’longhi"])
    filters = [
        [f["fieldFilter"]["value"]["stringValue"]
         for f in p[1]["json"]["structuredQuery"]["where"]["compositeFilter"]["filters"]
         if f.get("fieldFilter", {}).get("op") == "GREATER_THAN_OR_EQUAL"]
        for p in s.posts
    ]
    assert filters == [["de’l"], ["de'l"]], "a prefix range each, no full catalogue"


# --- Playground alerts carry a translation key ------------------------------------------------

def test_every_playground_alert_carries_a_translated_detail() -> None:
    """The length and timeout alerts (and the rest) sent English only."""
    import json  # noqa: PLC0415
    import re  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from custom_components.ha_washdata import playground as pg  # noqa: PLC0415
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CYCLE_OVERRUN_ANOMALY_RATIO, CYCLE_UNDERRUN_ANOMALY_RATIO,
    )

    en = json.loads((Path(pg.__file__).parent / "translations/panel/en.json").read_text())
    alerts = [
        pg._duration_alert(CYCLE_OVERRUN_ANOMALY_RATIO + 0.1),  # noqa: SLF001
        pg._duration_alert(CYCLE_UNDERRUN_ANOMALY_RATIO - 0.1),  # noqa: SLF001
        pg._timeout_alert({"matched_profile": "Eco"}, 600),  # noqa: SLF001
        pg._timeout_alert({"matched_profile": None}, 600),  # noqa: SLF001
    ]
    for code in ("discarded", "did_not_finish", "false_end", "unmatched", "ambiguous",
                 "would_run_indefinitely"):
        alerts.append(pg._alert(code, "warn", "x"))  # noqa: SLF001
    src = Path(pg.__file__).read_text()
    assert '{"code": "' not in src, "an alert built without _alert has no key"
    for a in alerts:
        section, key = a["detail_key"].split(".", 1)
        text = en[section][key]
        for name in re.findall(r"\{(\w+)\}", text):
            if a["detail"] != "x":
                assert name in a["detail_params"], (key, name)
    over = alerts[0]
    assert over["detail_params"] == {"pct": round((CYCLE_OVERRUN_ANOMALY_RATIO + 0.1) * 100)}
    assert alerts[3]["detail_params"] == {"minutes": 10}


# --- A held reminder is not sent again to a phone an arrival just reminded --------------------

async def test_a_held_resend_skips_the_phone_an_arrival_just_reminded(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """A saved home wait and a saved held repeat: Anna's arrival reminded her phone,
    then the next tick sent the held repeat to everyone, her phone again."""
    from tests.test_item_760_remind_at_home import (  # noqa: PLC0415
        ANNA, BEN, _home_id, _move, _nags, _reminded, _tap,
    )

    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    await _tap(hass, _home_id(manager, ANNA))
    manager._held_reminder_resend = True  # a repeat held when HA stopped  # noqa: SLF001
    ben = len(_nags(calls[BEN]))
    await _move(hass, ANNA, "home")
    assert len(_nags(calls[ANNA])) == 2  # the arrival reminder
    await manager._handle_state_expiry(dt_util.utcnow())  # noqa: SLF001
    await hass.async_block_till_done()
    assert len(_nags(calls[ANNA])) == 2, "not sent again to the phone just reminded"
    assert len(_nags(calls[BEN])) == ben + 1, "the held repeat still reaches Ben"
    assert manager._held_reminder_resend is False  # noqa: SLF001


# --- One-cycle share does not wait behind a long job ------------------------------------------

async def test_a_cycle_share_behind_a_long_job_answers_busy_at_once(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch
) -> None:
    """Process History held the entry lock: the share request waited for the whole
    job with the panel busy and nothing to follow or cancel."""
    import asyncio  # noqa: PLC0415

    from custom_components.ha_washdata import store as store_mod, ws_api  # noqa: PLC0415
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_STORE_BRAND, CONF_STORE_MODEL, DOMAIN,
    )

    entry = await setup_washdata_entry(options={
        CONF_STORE_BRAND: "Bosch", CONF_STORE_MODEL: "WAT28660",
    })
    monkeypatch.setattr(store_mod, "online_features_enabled", lambda _hass: True)
    manager = hass.data[DOMAIN][entry.entry_id]
    calls: list[str] = []

    async def _share(*_a, **_k):
        calls.append("shared")
        return {"store_cycle_id": "x"}

    monkeypatch.setattr(manager.store_bridge, "share_cycle", _share)
    client = await hass_ws_client(hass)
    body = {"type": f"{DOMAIN}/store_upload_cycle", "entry_id": entry.entry_id,
            "local_cycle_id": "c1", "program": "Jeans 30"}
    async with ws_api._entry_write_lock(hass, entry.entry_id):  # noqa: SLF001
        await client.send_json_auto_id(body)
        res = await asyncio.wait_for(client.receive_json(), 2)
    assert res["success"] is True
    assert res["result"] == {"error": "device_busy"}
    assert calls == []
    await client.send_json_auto_id(body)  # free again: shared (a registry task, round 29)
    res = await asyncio.wait_for(client.receive_json(), 2)
    assert res["result"].get("task_id")
    await hass.async_block_till_done()
    assert calls == ["shared"]


@pytest.mark.asyncio
async def test_the_brand_picker_lowercases_the_cleaned_prefix() -> None:
    """Round 28: cleaning expands ``℃`` to ``°C`` after the query was
    lowercased, so ``X℃`` looked for ``x°C`` and missed the stored ``x°c``."""
    from tests.test_store_client import _client, _Resp, _Session  # noqa: PLC0415

    s = _Session()
    s.queue_post(_Resp(200, []))  # the raw prefix
    s.queue_post(_Resp(200, [
        {"document": {"name": ".../brands/x°c",
                      "fields": {"brand_lc": {"stringValue": "x°c"}}}},
    ]))
    c = _client(s)
    items = await c.list_brands(q="X℃")
    assert [i["id"] for i in items] == ["x°c"]
    lows = [
        [f["fieldFilter"]["value"]["stringValue"]
         for f in p[1]["json"]["structuredQuery"]["where"]["compositeFilter"]["filters"]
         if f.get("fieldFilter", {}).get("op") == "GREATER_THAN_OR_EQUAL"]
        for p in s.posts
    ]
    assert lows == [["x℃"], ["x°c"]]
