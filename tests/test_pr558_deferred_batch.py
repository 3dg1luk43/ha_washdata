"""PR #558 deferral batch (maintainer decision 2026-12-13): findings from review
rounds 19-27 and 32-34 that were held for the maintainer, now fixed or measured."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tests.test_import_selective import mock_hass, store  # noqa: F401
from tests.test_store_bridge import bridge  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))


def _verify():
    import verify  # noqa: PLC0415

    return verify


# ── verify.py: a script operand stays apart from its arguments (r20 359) ──────


def test_a_driver_script_is_not_merged_with_the_box_script_it_is_given(tmp_path, monkeypatch) -> None:
    """Without /proc, ``bash /tmp/driver.sh ./check_finish_cancel.sh`` read as a
    running check_finish_cancel.sh and skipped the box stage."""
    verify = _verify()
    monkeypatch.chdir(tmp_path)
    argv = verify._ps_argv("bash /tmp/driver.sh ./check_finish_cancel.sh")  # noqa: SLF001
    assert argv == ["bash", "/tmp/driver.sh", "./check_finish_cancel.sh"]
    assert verify._box_script_of(argv) is None  # noqa: SLF001


# ── workflow harness: a rename fixture (r19 182) ──────────────────────────────


def test_a_rename_into_translations_is_not_a_localisation_only_pr() -> None:
    """The harness wrapped every file as ``{filename}``, so a fixture could not
    model a file moved into translations/ from outside it."""
    from tests.test_item_766_template_gates import _filled, _pr, _run  # noqa: PLC0415

    moved = {"filename": "custom_components/ha_washdata/translations/xx.json",
             "previous_filename": "custom_components/ha_washdata/manager.py"}
    out = _run("validate_pr.yml", "check-issue-link", [_pr(
        662, _filled().replace("Closes #7", "Closes nothing"), files=[moved])])
    assert "needs accepted issue" in out["items"]["662"].get("labels", [])
    out = _run("validate_pr.yml", "check-issue-link", [_pr(
        663, _filled().replace("Closes #7", "Closes nothing"),
        files=["custom_components/ha_washdata/translations/de.json"])])
    assert "needs accepted issue" not in out["items"]["663"].get("labels", [])


# ── suggestion_churn_eval: Apply all clears only what it wrote (r20 343) ──────


def test_the_churn_walk_carries_what_apply_all_left_stored(tmp_path, monkeypatch) -> None:
    """Live Apply all clears only the keys it writes; the walk cleared every stored
    suggestion, so a hidden correction vanished from the next history prefix."""
    import json  # noqa: PLC0415

    from tests.test_suggestion_churn_eval import _export, churn  # noqa: PLC0415

    (tmp_path / "synth").mkdir()
    (tmp_path / "synth" / "export.json").write_text(json.dumps(_export()))
    sle = churn.sle
    real_manager = sle._manager  # noqa: SLF001
    seen: list[set[str]] = []

    def manager(entry_data, options, path, data):
        seen.append(set(data.get("suggestions") or {}))
        mgr = real_manager(entry_data, options, path, data)
        if len(seen) == 1:
            mgr.profile_store._data["suggestions"] = {  # noqa: SLF001
                "watchdog_interval": {"value": 30, "reason": "seed"},
                "stop_threshold_w": {"value": 1.2, "reason": "seed", "corrective": True},
            }
        return mgr

    calls = {"n": 0}

    def apply_all(mgr, merged, device_type):
        calls["n"] += 1
        return ({"watchdog_interval": 30} if calls["n"] == 1 else {}), None

    monkeypatch.setattr(sle, "_manager", manager)
    monkeypatch.setattr(sle, "apply_all", apply_all)
    churn.walk(str(tmp_path), "synth/export.json", "shipped")
    assert "stop_threshold_w" in seen[1] and "watchdog_interval" not in seen[1]


# ── eval.py compare: one alias rule for both arms (r20 1243, r21 156) ─────────


def _ev():
    from tests.test_item_557_eval_cache_path_and_alias_precision import ev  # noqa: PLC0415

    return ev


_TWINS = {f"u/dev{i}.json": [["Coton 60°", "Katoen 60°"]] for i in range(6)}


def _twin_rows(*, with_aok: bool) -> list[dict]:
    from tests.test_item_557_eval_cache_path_and_alias_precision import _row  # noqa: PLC0415

    rows = [_row(i, lokl=True, ok=i % 12 != 0) for i in range(50)]
    rows += [_row(i, lokl=True, ok=False, aok=True, tw=True) for i in range(50, 60)]
    if not with_aok:
        rows = [{k: v for k, v in r.items() if k not in ("aok", "tw")} for r in rows]
    return rows


def _alias_line(lines: list[str], name: str) -> str:
    return next(ln for ln in lines if ln.startswith("1.0") and f" {name} " in ln)


def test_an_old_base_without_aok_is_rescored_with_the_new_alias_map() -> None:
    """The same predictions read strict on the old arm and alias-corrected on the
    new one, so the alias precision reported a gain that did not happen."""
    from tests.test_item_557_eval_cache_path_and_alias_precision import _doc  # noqa: PLC0415

    ev = _ev()
    base, new = _doc(_twin_rows(with_aok=False)), _doc(_twin_rows(with_aok=True))
    new["meta"]["alias_twins"] = _TWINS
    lines: list[str] = []
    assert ev.compare(base, new, out=lines.append) == 0, "\n".join(lines)
    assert float(_alias_line(lines, "alias_learn_precision").split()[4]) == 0.0


def test_an_alias_guard_without_any_alias_map_fails_closed() -> None:
    from tests.test_item_557_eval_cache_path_and_alias_precision import _doc  # noqa: PLC0415

    ev = _ev()
    lines: list[str] = []
    rc = ev.compare(_doc(_twin_rows(with_aok=False)), _doc(_twin_rows(with_aok=True)), out=lines.append)
    assert rc == 1, "\n".join(lines)
    guard = next(ln for ln in lines if ln.lstrip().startswith("alias_learn_precision@1.0"))
    assert "regenerate" in guard
    assert _alias_line(lines, "alias_learn_precision").split()[4] == "-"


def test_a_saved_base_with_strict_precision_tolerances_guards_alias_precision() -> None:
    """A result saved before item 557 carries the strict keys; compare used them and
    failed on labelling more twin folds at better precision."""
    from tests.test_item_557_eval_cache_path_and_alias_precision import _base, _doc  # noqa: PLC0415
    import copy  # noqa: PLC0415

    ev = _ev()
    base = _doc(_base())
    base["tolerances"] = {**{k: v for k, v in ev.DEFAULT_TOLERANCES.items() if not k.startswith("alias_")},
                          "learn_precision@1.0": 1.0, "label_precision@1.0": 3.0}
    new = copy.deepcopy(base)
    for r in new["folds"]:
        if r["tw"] and int(r["id"][1:]) < 60:
            r["lokl"] = True
    lines: list[str] = []
    assert ev.compare(base, new, out=lines.append) == 0, "\n".join(lines)
    guarded = lines[lines.index("guarded (max drop, pp):"):]
    assert any(ln.lstrip().startswith("alias_learn_precision@1.0") for ln in guarded)
    assert not any(ln.lstrip().startswith("learn_precision@1.0") for ln in guarded)
    # An explicit --tol is taken as given.
    assert ev.compare(base, new, tol={"learn_precision@1.0": 1.0}, out=lines.append) == 1


# ── end_gate_rowdiff: an ablation without a gate cannot explain a gate change (r19 158) ──


def test_an_ablation_without_an_end_gate_is_not_credited_with_a_gate_change() -> None:
    from tests.test_pr558_review_r17 import _rd, _row  # noqa: PLC0415

    rd = _rd()
    before, after = [_row(end_gate="quiet_wait")], [_row(end_gate="smart")]
    out = rd.compare(before, after, {"old": [_row()], "gated": [_row(end_gate="quiet_wait")]})
    (row,) = out["changed"]
    assert row["verdict"] == "gate changed"
    assert row["reverted_by"] == ["gated"]
    assert row["kept_by"] == []


# ── decisive_margin_eval: a commitment after a revert is a displayed change (r19 305) ──


def test_a_commit_after_a_revert_counts_as_a_displayed_change(tmp_path, monkeypatch, capsys) -> None:
    """A -> detecting -> B recorded the revert but not the change to B."""
    import decisive_margin_eval as dme  # noqa: PLC0415
    from tests.test_audit_match_decide_11_decisive_margin_loo import _export  # noqa: PLC0415

    path = tmp_path / "export.json"
    _export(path)
    events = [
        {"type": "match_commit", "t": 10.0, "detail": "A (conf=0.80)"},
        {"type": "match_reverted", "t": 20.0, "detail": "A -> detecting"},
        {"type": "match_commit", "t": 30.0, "detail": "B (conf=0.80)"},
        {"type": "finished", "t": 40.0, "detail": ""},
    ]
    monkeypatch.setattr(dme._eg().playground, "simulate_cycle_detail",  # noqa: SLF001
                        lambda *_a, **_k: {"outcome": {"detected": True}, "events": events})
    rows = [r for r in dme._switching_rows((str(path), False, False)) if not r.get("skipped")]  # noqa: SLF001
    assert rows
    for r in rows:
        assert r["commit_s"] == 10.0, "the first commit's timing stays"
        assert (r["switches"], r["reverts"], r["recommits"]) == (0, 1, 1)
    dme._print_switching(rows, False)  # noqa: SLF001
    assert "rec/cyc" in capsys.readouterr().out


# ── suggestion_loop_eval: a promotion follows the programme the row carries (r23 4892676576) ──


def _promoted_rep(promote_as_source: dict) -> tuple[dict, list]:
    from datetime import datetime, timezone  # noqa: PLC0415

    start = datetime(2026, 10, 1, 10, 0, tzinfo=timezone.utc)
    trace = [[0.0, 900.0], [200.0, 900.0], [400.0, 0.0]]
    rep = {"captured": [{"start_time": start.isoformat(), "duration": 400.0,
                         "status": "interrupted", "termination_reason": "timeout",
                         "power_data": trace}],
           "ends": [400.0], "base": start, "committed": [[30.0, 30.0]], "work_end": None,
           "promoted": [True], "held": [[30.0, 30.0]], "cadence_eligible": [True],
           "promote_as_source": promote_as_source}
    return rep, trace


def test_a_promotion_under_the_replays_short_programme_is_not_stored_under_the_long_one() -> None:
    """The replay promoted a 400 s run under its own 400 s programme; the row was then
    stored under the source's 1200 s programme as completed, an underrun."""
    from types import SimpleNamespace  # noqa: PLC0415

    import suggestion_loop_eval as loop  # noqa: PLC0415

    rep, trace = _promoted_rep({0: False})
    store = SimpleNamespace(_add_cycle_data=lambda cd, target, id_pool: target.append(cd))
    out, intervals, m = loop.assemble(
        [{"id": "r", "profile_name": "Long", "power_data": trace}], {0: rep}, store,
        SimpleNamespace(stop_threshold_w=2.0), {}, "dishwasher", (),
    )
    assert out[0]["status"] == "interrupted"
    assert "status_promoted" not in out[0]
    assert m["interrupted"] == 1
    assert intervals == [], "its cadence was committed only by the promotion"


def test_a_promotion_the_source_programme_confirms_stays() -> None:
    from types import SimpleNamespace  # noqa: PLC0415

    import suggestion_loop_eval as loop  # noqa: PLC0415

    rep, trace = _promoted_rep({0: True})
    store = SimpleNamespace(_add_cycle_data=lambda cd, target, id_pool: target.append(cd))
    out, intervals, _m = loop.assemble(
        [{"id": "r", "profile_name": "Rinse", "power_data": trace}], {0: rep}, store,
        SimpleNamespace(stop_threshold_w=2.0), {}, "dishwasher", (),
    )
    assert out[0]["status"] == "completed" and out[0]["status_promoted"] == "cycle_end"
    assert intervals == [[30.0, 30.0]]


# ── round 35 ──────────────────────────────────────────────────────────────────


def test_the_active_span_reads_offsets_in_time_order() -> None:
    """An imported trace listed ``0, 1000, 100``: the span read as 100 s, so a
    record covering only the first 100 s passed the coverage check."""
    import suggestion_loop_eval as loop  # noqa: PLC0415

    pts = [(0.0, 100.0), (1000.0, 100.0), (100.0, 100.0)] + [
        (float(t), 100.0) for t in range(200, 1000, 100)
    ]
    assert loop._unmatched_span(pts, 2.0) == (0.0, 1000.0)  # noqa: SLF001


def test_a_spaced_rcfile_value_does_not_hide_the_box_script(tmp_path) -> None:
    """``bash --rcfile '/x/rc dir/rcfile' smoke.sh`` without /proc: the split value
    read as the script operand and the running box was missed."""
    verify = _verify()
    rc = tmp_path / "rc dir" / "rcfile"
    rc.parent.mkdir()
    rc.write_text("")
    argv = verify._ps_argv(f"bash --rcfile {rc} smoke.sh")  # noqa: SLF001
    assert argv == ["bash", "--rcfile", str(rc), "smoke.sh"]
    assert verify._box_script_of(argv) == "smoke.sh"  # noqa: SLF001


# ── issue workflows (r19 82, r20 179, r35 184) ────────────────────────────────


def _gate():
    from tests.test_item_766_template_gates import (  # noqa: PLC0415
        FREE_FORM_521, GATE, MARKER, _issue, _opened, _run,
    )

    return FREE_FORM_521, GATE, MARKER, _issue, _opened, _run


def test_a_maintainer_comment_posted_during_the_sweep_keeps_the_issue_open() -> None:
    free, gate, _marker, _issue, _opened, _run = _gate()
    fine = {"body": "/fine", "user": {"login": "o", "type": "User"}, "author_association": "OWNER"}
    out = _run(*gate, [_issue(720, free, after_comments=[fine], after_comments_at=2)])
    assert out["items"]["720"]["state"] == "open"


def test_the_notice_stays_true_when_the_close_fails() -> None:
    free, gate, marker, _issue, _opened, _run = _gate()
    out = _run(*gate, [_issue(721, free, fail={"update": 503})])
    (notice,) = [c for c in out["items"]["721"]["comments"] if marker in c]
    assert out["items"]["721"]["state"] == "open"
    assert "is being closed" not in notice


def test_one_generic_heading_is_not_assigned() -> None:
    _free, _gate_, _marker, _issue, _opened, _run = _gate()
    issue = _issue(722, "## Expected Behavior\nIt should not leak.\n")
    out = _run("auto_assign_issues.yml", "assign", [issue], event="issues", payload=_opened(issue))
    assert not [w for w in out["writes"] if w["op"] == "addAssignees"]
    web = _issue(723, "### Describe the Bug\n\nIt splits.\n\n### Device Type\n\nDryer\n")
    out = _run("auto_assign_issues.yml", "assign", [web], event="issues", payload=_opened(web))
    assert [w for w in out["writes"] if w["op"] == "addAssignees"]


@pytest.mark.parametrize("reason", ["user", "user_finish"])
async def test_the_manager_keeps_a_finished_pump_out_sized_run(hass, setup_washdata_entry, reason) -> None:
    """Finish returned success and the run vanished: the pump-out discard dropped
    a user-ended dishwasher run that Cancel already kept."""
    from datetime import timedelta  # noqa: PLC0415

    from homeassistant.util import dt as dt_util  # noqa: PLC0415

    from custom_components.ha_washdata import ghost_rules  # noqa: PLC0415
    from custom_components.ha_washdata.const import DOMAIN  # noqa: PLC0415

    entry = await setup_washdata_entry(options={"device_type": "dishwasher"})
    manager = hass.data[DOMAIN][entry.entry_id]
    manager.device_type = "dishwasher"
    end = dt_util.utcnow()
    data = {"start_time": (end + timedelta(minutes=5)).isoformat(), "termination_reason": reason}
    assert manager._cycle_end_discard(data, 60.0, 0.67, end) is None  # noqa: SLF001
    assert manager._cycle_end_discard(data, 20.0, 0.01, end)[0] == ghost_rules.DISCARD_GHOST  # noqa: SLF001


async def test_an_opt_out_while_a_create_is_pending_stops_the_next_commit() -> None:
    """Consent was asked once before the first write: an opt-out while the brand
    create was pending still sent the device, programme and recording."""
    from tests.test_item_745_store_counters import META, PTS, _client, _commits, _Resp, _Session  # noqa: PLC0415

    s = _Session()
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))
    c = _client(s)
    consent = {"on": True}
    real = c._commit_create_ex  # noqa: SLF001

    async def _ex(*a, **k):
        out = await real(*a, **k)
        consent["on"] = False  # turned off while that create was in flight
        return out

    c._commit_create_ex = _ex  # noqa: SLF001
    res = await c.upload_reference_cycle(
        "rt", "u1", "A", META, PTS, {}, 2, return_status=True, may_publish=lambda: consent["on"],
    )
    assert res == {"id": None, "created": False}
    assert c.last_refusal() == {"error": "not_connected"}
    sent = [w[0]["update"]["name"].split("/documents/")[1].split("/")[0] for w in _commits(s)]
    assert sent == ["brands"]


def test_a_malformed_trace_row_is_skipped_not_raised() -> None:
    """``[[0, 100], {}, [120, 0]]``: the dict row raised KeyError out of the offset
    decoder and stopped the discovery pass for every programme."""
    from custom_components.ha_washdata import profile_store  # noqa: PLC0415
    from custom_components.ha_washdata.time_utils import power_data_to_offsets  # noqa: PLC0415

    rows = [[0, 100], {}, [120, 0], [180, 0]]
    assert power_data_to_offsets(rows) == [[0.0, 100.0], [120.0, 0.0], [180.0, 0.0]]
    assert power_data_to_offsets([[1.7e9, 100], {}, [1.7e9 + 60, 0]]) == [[0.0, 100.0], [60.0, 0.0]]
    found = profile_store._first_traced([("Eco", {"power_data": rows}), ("Mix", {"power_data": rows})])  # noqa: SLF001
    assert found == {"Eco", "Mix"}


async def test_a_write_that_fails_shortens_the_long_save_already_pending(hass) -> None:
    """A reading during a slow failing write scheduled the long delay (the failure
    not known yet); the pending flag then kept every later reading from moving the
    retry to five minutes, so up to six hours went unsaved."""
    from tests.test_issue_563_recorder_saves import _recorder  # noqa: PLC0415

    rec = _recorder(hass)
    await rec.start_recording()
    rec._buffer = [("2026-12-01T00:00:00+00:00", 1.0)] * 1_200_000  # noqa: SLF001
    rec._store.last_write_failed = False  # noqa: SLF001
    rec.process_reading(500.0)
    assert rec._store.async_delay_save.call_args.args[1] >= 4 * 3600  # noqa: SLF001
    rec._store.last_write_failed = True  # noqa: SLF001  (the write in flight failed)
    rec.process_reading(500.0)
    assert rec._store.async_delay_save.call_count == 2  # noqa: SLF001
    assert rec._store.async_delay_save.call_args.args[1] == 300.0  # noqa: SLF001
    rec.process_reading(500.0)
    assert rec._store.async_delay_save.call_count == 2, "one retry, not one per reading"  # noqa: SLF001


async def test_a_hidden_probe_keeps_the_pending_label_attribute(hass, setup_washdata_entry) -> None:
    """A standby reading then a high one opened a hidden STARTING probe on the held
    end: the state still showed ending, the attribute vanished, and the card
    enabled Finish and Cancel there."""
    from homeassistant.helpers import entity_registry as er  # noqa: PLC0415

    from custom_components.ha_washdata.const import DOMAIN, STATE_INTERRUPTED, STATE_STARTING  # noqa: PLC0415

    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    manager = hass.data[DOMAIN][entry.entry_id]
    state_id = next(
        e.entity_id for e in er.async_entries_for_config_entry(er.async_get(hass), entry.entry_id)
        if e.domain == "sensor" and e.translation_key == "washer_state"
    )
    det = manager.detector
    det._state = STATE_STARTING  # noqa: SLF001
    det._probe_hidden = True  # noqa: SLF001
    det._probe_hidden_state = STATE_INTERRUPTED  # noqa: SLF001
    det._end_label_pending = True  # noqa: SLF001
    manager._notify_update()  # noqa: SLF001
    await hass.async_block_till_done()
    st = hass.states.get(state_id)
    assert st.state == "ending"
    assert st.attributes.get("end_label_pending") is True


@pytest.mark.asyncio
async def test_a_later_label_judges_the_minima_on_the_filed_length(mock_hass) -> None:
    """A false start filed at 120 s (floor 150 s) had its length corrected to 240 s
    in a review; a later direct label read the floor against 240 s and promoted it."""
    from types import SimpleNamespace  # noqa: PLC0415
    from unittest.mock import patch  # noqa: PLC0415

    from custom_components.ha_washdata.const import TerminationReason  # noqa: PLC0415
    from custom_components.ha_washdata.learning import LearningManager  # noqa: PLC0415
    from tests.test_audit_store_493_relabel_envelope_rebuild import store as _store_fx  # noqa: PLC0415

    store = _store_fx.__wrapped__(mock_hass)
    store._data["profiles"] = {"Rinse": {"avg_duration": 240.0}}  # noqa: SLF001
    run = {"id": "r", "profile_name": None, "duration": 120.0, "status": "interrupted",
           "termination_reason": TerminationReason.TIMEOUT, "status_minima": [150, 600],
           "start_time": "2026-12-01T10:00:00+00:00"}
    store._data["past_cycles"] = [run]  # noqa: SLF001
    store.detector_config = SimpleNamespace(interrupted_min_seconds=150, completion_min_seconds=600)
    store._data["pending_feedback"] = {"r": {  # noqa: SLF001
        "cycle_id": "r", "detected_profile": None, "confidence": 0.5,
        "estimated_duration": 120.0, "actual_duration": 120.0,
        "created_at": "2026-12-01T10:05:00+00:00"}}
    lm = LearningManager(mock_hass, "e", store)
    with patch("custom_components.ha_washdata.learning.async_dispatcher_send"):
        assert await lm.async_submit_cycle_feedback("r", False, corrected_duration=240.0)
    assert run["duration"] == 240.0 and run["status"] == "interrupted"
    run["profile_name"], run["label_source"] = "Rinse", "manual"
    assert store.settle_promotion(run, may_promote=True) is None
    assert run["status"] == "interrupted"


async def test_a_held_resend_skips_reached_phones_when_a_repeat_falls_due(
    hass, setup_washdata_entry, freezer
) -> None:
    """The repeat falling due on the same tick dropped the reached set: the phone an
    arrival had reminded got the held reminder again, counted as no repeat."""
    from datetime import timedelta  # noqa: PLC0415

    from pytest_homeassistant_custom_component.common import async_mock_service  # noqa: PLC0415

    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_NOTIFY_FINISH_SERVICES, CONF_NOTIFY_UNLOAD_REPEAT,
    )
    from tests.test_item_752_unloaded_action import _feed, _nags, _reminded  # noqa: PLC0415

    other = async_mock_service(hass, "notify", "mobile_app_other")
    _entry, manager, calls = await _reminded(
        hass, setup_washdata_entry, freezer, **{
            CONF_NOTIFY_UNLOAD_REPEAT: True,
            CONF_NOTIFY_FINISH_SERVICES: ["notify.mobile_app_phone", "notify.mobile_app_other"],
        },
    )
    count = manager._unload_nag_count  # noqa: SLF001
    before_phone, before_other = len(_nags(calls)), len(_nags(other))
    manager._held_reminder_resend = True  # noqa: SLF001
    manager._held_resend_reached = {"notify.mobile_app_phone"}  # noqa: SLF001
    # The repeat falls due on the very tick the held resend goes out.
    manager._last_unload_nag_time -= timedelta(minutes=6)  # noqa: SLF001
    await _feed(hass, freezer, 0, 30)
    assert len(_nags(calls)) == before_phone, "the reached phone is not reminded again"
    assert len(_nags(other)) == before_other + 1
    assert manager._unload_nag_count == count  # noqa: SLF001
    assert manager._held_reminder_resend is False  # noqa: SLF001


async def test_a_warning_sent_before_a_restart_is_cleared_and_its_stop_works(
    hass, setup_washdata_entry, freezer
) -> None:
    """With the card off, the warning went to the Finish phones; after a restart the
    manager forgot them: a stop skipped the phone's clear, and the warning's Stop
    action did nothing."""
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_NOTIFY_FINISH_SERVICES, CONF_NOTIFY_LIVE_SERVICES, CONF_NOTIFY_RECORDING,
        CONF_NOTIFY_RECORDING_WARN_HOURS,
    )
    from tests.test_issue_563_recording_notification import (  # noqa: PLC0415
        EVENT, PHONE, _cards, _clears, _setup, _wait,
    )

    _entry, manager, calls = await _setup(
        hass, setup_washdata_entry,
        **{CONF_NOTIFY_RECORDING: False, CONF_NOTIFY_LIVE_SERVICES: [],
           CONF_NOTIFY_FINISH_SERVICES: [PHONE], CONF_NOTIFY_RECORDING_WARN_HOURS: 2},
    )
    await manager.async_start_recording()
    await hass.async_block_till_done()
    await _wait(hass, freezer, 2 * 3600 + 5)
    action = _cards(calls)[0].data["data"]["actions"][0]["action"]
    # HA restarts: what the manager held in memory is gone, the phone keeps it.
    manager._reset_recording_notification()  # noqa: SLF001
    manager._recording_card_services = []  # noqa: SLF001
    manager._restore_recording_notification()  # noqa: SLF001
    hass.bus.async_fire(EVENT, {"action": action})
    await hass.async_block_till_done()
    assert not manager.recorder.is_recording
    assert len(_clears(calls)) == 1


async def test_a_sidebar_retry_reads_the_saved_choice_inside_the_lock(hass) -> None:
    """An unchanged form retried the choice it read before waiting for the lock; a
    newer save that applied meanwhile was reversed by it."""
    import asyncio  # noqa: PLC0415

    from custom_components.ha_washdata import ws_api  # noqa: PLC0415

    await ws_api.async_load_panel_config(hass)
    ws_api._panel_data(hass).setdefault("panel", {})["show_in_sidebar"] = True  # noqa: SLF001
    hass.data[ws_api._SIDEBAR_APPLY_PENDING_KEY] = True  # noqa: SLF001
    lock = hass.data.setdefault(ws_api._SIDEBAR_SAVE_LOCK_KEY, asyncio.Lock())  # noqa: SLF001
    await lock.acquire()
    retry = hass.async_create_task(ws_api.async_set_panel_in_sidebar(hass, True, retry=True))
    await asyncio.sleep(0)
    # Another device's save holds the lock and applies "hidden".
    ws_api._panel_data(hass)["panel"]["show_in_sidebar"] = False  # noqa: SLF001
    hass.data[ws_api._SIDEBAR_APPLY_PENDING_KEY] = False  # noqa: SLF001
    lock.release()
    assert await retry is True
    assert ws_api.panel_in_sidebar(hass) is False


def test_a_start_only_correction_keeps_the_evidence_it_was_checked_on(monkeypatch) -> None:
    """Only end-gate keys took an evidence token, so a Start-only fix saved after a
    cycle changed the history it was judged on."""
    from types import SimpleNamespace  # noqa: PLC0415

    from custom_components.ha_washdata import ws_api  # noqa: PLC0415
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_NOTIFY_TITLE, CONF_START_THRESHOLD_W,
    )

    monkeypatch.setattr(ws_api, "end_gate_evidence_token", lambda _store: ("T",))
    mgr = SimpleNamespace(profile_store=object())
    assert ws_api._end_gate_evidence(mgr, {CONF_START_THRESHOLD_W: 3.0}) == ("T",)  # noqa: SLF001
    assert ws_api._end_gate_evidence(mgr, {CONF_NOTIFY_TITLE: "x"}) is None  # noqa: SLF001


async def test_a_finish_confirmed_after_its_cycle_ended_finishes_nothing(
    hass, setup_washdata_entry, freezer, hass_ws_client
) -> None:
    """The Finish prompt opened on cycle A; B was running when it was confirmed,
    and Finish could store B as a trusted finish. The panel sends A's token."""
    from custom_components.ha_washdata.const import DOMAIN, STATE_RUNNING  # noqa: PLC0415
    from tests import test_item_753_cancel as t753  # noqa: PLC0415

    entry, manager, _calls = await t753._running(hass, setup_washdata_entry, freezer)  # noqa: SLF001
    client = await hass_ws_client(hass)
    token = manager.active_cycle_token
    await client.send_json_auto_id({"type": f"{DOMAIN}/terminate_cycle",
                                    "entry_id": entry.entry_id, "cycle_token": "an-earlier-cycle"})
    res = (await client.receive_json())["result"]
    assert res == {"ok": False, "error": "cycle_changed"}
    assert manager.detector.state == STATE_RUNNING
    await client.send_json_auto_id({"type": f"{DOMAIN}/terminate_cycle",
                                    "entry_id": entry.entry_id, "cycle_token": token})
    assert (await client.receive_json())["result"] == {"ok": True, "outcome": "stopped"}  # still drawing


async def test_a_bundle_cancelled_while_waiting_settles_before_the_lock_opens(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch
) -> None:
    """Cancelled while Process History held the lock, the task stayed running
    (sending nothing) until the lock opened."""
    import asyncio  # noqa: PLC0415

    from custom_components.ha_washdata import store as store_mod, task_registry, ws_api  # noqa: PLC0415
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_STORE_BRAND, CONF_STORE_MODEL, DOMAIN,
    )

    entry = await setup_washdata_entry(options={CONF_STORE_BRAND: "Bosch", CONF_STORE_MODEL: "WAT28660"})
    monkeypatch.setattr(store_mod, "online_features_enabled", lambda _hass: True)
    client = await hass_ws_client(hass)
    reg = task_registry.get_registry(hass)
    async with ws_api._entry_write_lock(hass, entry.entry_id):  # noqa: SLF001
        await client.send_json_auto_id({
            "type": f"{DOMAIN}/store_upload_device", "entry_id": entry.entry_id, "items": [],
        })
        task = reg.get((await client.receive_json())["result"]["task_id"])
        assert reg.cancel(task.id)
        for _ in range(60):
            if task.state != task_registry.STATE_RUNNING:
                break
            await asyncio.sleep(0.05)
        assert task.state == task_registry.STATE_CANCELLED


@pytest.mark.parametrize("acknowledged", [False, True])
async def test_a_single_share_cancelled_during_the_catalogue_checks_sends_nothing(
    bridge, acknowledged,  # noqa: F811
) -> None:
    """The cancel landed while the client read the catalogue (after the bridge took
    the lock); the client's last check before writing only asked for consent, so the
    recording went out. A write the store already acknowledged still reports it."""
    from tests.test_item_746_store_share_marker import _setup  # noqa: PLC0415

    br, _ps, (c1, _c2) = await _setup(bridge)
    flag = {"on": False}
    sent: list[int] = []

    async def _upload(*_a, may_publish=None, **_k):
        if not acknowledged:
            flag["on"] = True  # the cancel arrives during the catalogue reads
        if may_publish is not None and not may_publish():
            return None
        sent.append(1)
        flag["on"] = True  # a cancel after the store acknowledged the write
        return "newcycle"

    br._client.upload_reference_cycle = _upload  # noqa: SLF001
    res = await br.share_cycle(
        c1, "Jeans 30", "Bosch", "WAT28660", "washer", should_cancel=lambda: flag["on"]
    )
    if acknowledged:
        assert res.get("store_cycle_id") == "newcycle" and sent == [1]
    else:
        assert res == {"cancelled": True} and sent == []


async def test_a_replace_without_feedback_drops_the_local_review_of_a_removed_run(
    store,  # noqa: F811
) -> None:
    """A local run and another appliance's backup run shared a source id; Replace
    real history (Feedback not selected) stored the backup's under a new id, and the
    local run's review followed the id map onto that different run."""
    from tests.test_import_selective import _cyc, _payload  # noqa: PLC0415

    store._data["past_cycles"] = [  # noqa: SLF001
        {**_cyc("shared_id", "Eco", 900, dur=300.0), "start_time": "2026-06-01T00:00:00+00:00"}]
    store._data["pending_feedback"] = {  # noqa: SLF001
        "shared_id": {"cycle_id": "shared_id", "detected_profile": "Eco"}}
    row = {**_cyc("shared_id", "Eco", 900, dur=300), "start_time": "2026-06-01T00:00:00+00:00"}
    await store.async_import_data_selective(
        _payload(past=[row]), selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine")
    new_id = store._data["past_cycles"][0]["id"]  # noqa: SLF001
    assert new_id != "shared_id"
    assert (store._data.get("pending_feedback") or {}) == {}  # noqa: SLF001


def test_a_history_batch_counts_replayed_and_missing_ids_against_one_limit(monkeypatch) -> None:
    """Unknown ids were dropped before the batch cap, so a request led by missing
    ids replayed cycles past the cap while those ids were reported as omitted too."""
    from types import SimpleNamespace  # noqa: PLC0415

    from custom_components.ha_washdata import playground  # noqa: PLC0415

    monkeypatch.setattr(playground, "MAX_BATCH_CYCLES", 3)
    store = SimpleNamespace(get_past_cycles=lambda: [{"id": f"c{i}"} for i in range(5)])
    asked = ["gone1", "gone2", "c0", "c1", "c2"]
    picked = [c["id"] for c in playground._select_cycles(store, asked)]  # noqa: SLF001
    assert picked == ["c0"]


def test_the_churn_walk_seeds_a_programme_without_relabelling_its_first_run(store) -> None:  # noqa: F811
    """``prefix_profile`` created a programme with ``create_profile``, which marked
    the run's label as the user's and could promote an interrupted natural finish:
    the next pass then counted a completed run the export never had."""
    import copy  # noqa: PLC0415
    import importlib.util  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    path = Path(__file__).resolve().parents[1] / "devtools" / "suggestion_churn_eval.py"
    spec = importlib.util.spec_from_file_location("wd_churn_prefix", path)
    churn = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = churn
    spec.loader.exec_module(churn)
    from tests.test_import_selective import _cyc  # noqa: PLC0415

    run = {**_cyc("r1", "Eco", 900, dur=1800.0), "status": "interrupted",
           "termination_reason": "timeout", "label_source": "auto",
           "start_time": "2026-06-01T00:00:00+00:00"}
    store._data["past_cycles"] = [run]  # noqa: SLF001
    store.detector_config = SimpleNamespace(
        interrupted_min_seconds=300, completion_min_seconds=2400)
    before = copy.deepcopy(run)
    churn.prefix_profile(store, "Eco", run)
    assert "Eco" in store.get_profiles()
    assert run == before


async def test_a_promoted_finish_is_published_before_its_replayed_tumble(
    hass, setup_washdata_entry
) -> None:
    """A run the final label promoted replayed its buffered tumble at the
    promotion, awaits before ``cycle_finished``, under the programme shown before
    the label: an automation saw the tumble first, with no programme."""
    from datetime import timedelta  # noqa: PLC0415
    from unittest.mock import AsyncMock, patch  # noqa: PLC0415

    from homeassistant.util import dt as dt_util  # noqa: PLC0415

    from custom_components.ha_washdata import trigger_rules  # noqa: PLC0415
    from custom_components.ha_washdata.const import DOMAIN  # noqa: PLC0415
    from tests.test_item_725_completion_by_programme import _cycle, _result  # noqa: PLC0415

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    manager.profile_store._data["profiles"] = {"Rinse": {"avg_duration": 400.0}}  # noqa: SLF001
    cycle = _cycle(400.0)
    end = dt_util.utcnow()
    cycle["end_time"] = end.isoformat()
    manager.detector.config.start_threshold_w = 50.0
    manager.detector.config.stop_threshold_w = 5.0
    manager._current_power = 0.0  # noqa: SLF001
    manager._trigger_ended_program = None  # noqa: SLF001

    async def _match(*_a, **_k):
        manager._track_tumble(300.0, end + timedelta(seconds=2))  # noqa: SLF001
        manager._track_tumble(0.0, end + timedelta(seconds=20))  # noqa: SLF001
        return _result("Rinse")

    manager.profile_store.async_match_profile = AsyncMock(side_effect=_match)
    manager._hold_tumbles_for_end()  # noqa: SLF001
    with patch.object(trigger_rules, "trigger_offered", return_value=True), patch.object(
        manager, "_fire_device_trigger"
    ) as fire:
        await manager._async_process_cycle_end(cycle, end_minima=(150, 900))  # noqa: SLF001
        await hass.async_block_till_done()
    assert cycle["status"] == "completed"
    order = [c.args[0] for c in fire.call_args_list if c.args]
    assert "still_tumbling" in order and "cycle_finished" in order
    assert order.index("cycle_finished") < order.index("still_tumbling")
    tumble = next(c for c in fire.call_args_list if c.args and c.args[0] == "still_tumbling")
    finished = next(c for c in fire.call_args_list if c.args and c.args[0] == "cycle_finished")
    assert tumble.args[1] == finished.args[1]


@pytest.mark.parametrize("promoted", [True, False])
async def test_a_tumble_during_the_label_wait_fires_once(hass, setup_washdata_entry, promoted) -> None:
    """An older finish's tracker fired on a burst during the final match, and the
    promoted run then replayed the same burst: two still_tumbling for one tumble.
    Held until the label decides: the promoted run's own, else the older one's."""
    from datetime import timedelta  # noqa: PLC0415
    from unittest.mock import AsyncMock, patch  # noqa: PLC0415

    from homeassistant.util import dt as dt_util  # noqa: PLC0415

    from custom_components.ha_washdata import trigger_rules  # noqa: PLC0415
    from custom_components.ha_washdata.const import DOMAIN  # noqa: PLC0415
    from tests.test_item_725_completion_by_programme import _cycle, _result  # noqa: PLC0415

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    manager.profile_store._data["profiles"] = {"Rinse": {"avg_duration": 400.0}}  # noqa: SLF001
    cycle = _cycle(400.0)
    end = dt_util.utcnow()
    cycle["end_time"] = end.isoformat()
    manager.detector.config.start_threshold_w = 50.0
    manager.detector.config.stop_threshold_w = 5.0
    manager._current_power = 0.0  # noqa: SLF001
    manager._tumble_tracker.arm(end - timedelta(minutes=30), 0.0, 50.0)  # noqa: SLF001

    async def _match(*_a, **_k):
        manager._track_tumble(300.0, end + timedelta(seconds=2))  # noqa: SLF001
        manager._track_tumble(0.0, end + timedelta(seconds=20))  # noqa: SLF001
        return _result("Rinse", conf=0.9 if promoted else 0.1)

    manager.profile_store.async_match_profile = AsyncMock(side_effect=_match)
    manager._hold_tumbles_for_end()  # noqa: SLF001
    with patch.object(trigger_rules, "trigger_offered", return_value=True), patch.object(
        manager, "_fire_device_trigger"
    ) as fire:
        await manager._async_process_cycle_end(cycle, end_minima=(150, 900))  # noqa: SLF001
        await hass.async_block_till_done()
    assert cycle["status"] == ("completed" if promoted else "interrupted")
    tumbles = [c for c in fire.call_args_list if c.args and c.args[0] == "still_tumbling"]
    assert len(tumbles) == 1
    assert (tumbles[0].kwargs["minutes_since_finish"] < 1) is promoted


async def test_a_quick_finish_clears_the_start_card_on_a_live_only_phone(hass, freezer) -> None:
    """Phone A had Start and Live, phone B Finish; finished inside the start card's
    minute, the waiting handover was dropped with the cycle and nothing replaced
    A's start card: "started" stayed after the finish."""
    from homeassistant.core import ServiceCall  # noqa: PLC0415

    from custom_components.ha_washdata.const import START_CARD_MIN_VISIBLE_S  # noqa: PLC0415
    from tests.real_manager import boot, feed, make_entry  # noqa: PLC0415
    from tests.test_issue_553_start_card_cleared import (  # noqa: PLC0415
        _lifecycle, _record, _until_start_card,
    )

    calls = _record(hass)
    other: list[dict] = []

    async def _svc(call: ServiceCall) -> None:
        other.append(dict(call.data))

    hass.services.async_register("notify", "mobile_app_other", _svc)
    mgr = await boot(hass, make_entry(hass, {
        "notify_live_services": ["notify.mobile_app_phone"],
        "notify_start_services": ["notify.mobile_app_phone"],
        "notify_finish_services": ["notify.mobile_app_other"],
        "completion_min_seconds": 30, "interrupted_min_seconds": 20,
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
    assert any(d.get("data", {}).get("tag") == tag for d in other), "no finished card"
    await feed(hass, freezer, 0, 180)
    starts, clears = _lifecycle(calls, tag)
    assert len(starts) == 1
    assert len(clears) == 1, "the start card stayed on the live-only phone"
    assert (clears[0][0] - starts[0][0]).total_seconds() >= START_CARD_MIN_VISIBLE_S
    assert not any(d.get("message") == "clear_notification" for d in other)


def test_an_unmatched_split_at_a_second_pause_is_new() -> None:
    """A hand-stopped pump trace with a 360 s pause the settings in force close and a
    150 s one they keep: Off Delay 300 -> 80 closes both, and the check compared
    whole traces, so the 150 s pause's new split went unseen."""
    from unittest.mock import MagicMock  # noqa: PLC0415

    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_END_ENERGY_THRESHOLD, CONF_MIN_OFF_GAP, CONF_OFF_DELAY,
        CONF_START_THRESHOLD_W, CONF_STOP_THRESHOLD_W,
    )
    from custom_components.ha_washdata.suggestion_engine import SuggestionEngine  # noqa: PLC0415

    pts = [[float(t), 900.0] for t in range(0, 600, 10)]
    pts += [[float(t), 0.0] for t in range(600, 750, 10)]
    pts += [[float(t), 900.0] for t in range(750, 1050, 10)]
    pts += [[float(t), 0.0] for t in range(1050, 1410, 10)]
    pts += [[float(t), 900.0] for t in range(1410, 1710, 10)] + [[1710.0, 0.0]]
    cyc = {"id": "p1", "status": "completed", "termination_reason": "timeout",
           "duration": 1710.0, "start_time": "2026-09-01T10:00:00+00:00", "power_data": pts}
    store = MagicMock()
    store.get_past_cycles.return_value = [dict(cyc, id=f"p{i}") for i in range(3)]
    store.get_profiles.return_value = {}
    store.get_suggestions.return_value = {}
    store.has_real_profiles = False
    eng = SuggestionEngine(None, "entry1", store, device_type="pump").for_job(options={
        CONF_STOP_THRESHOLD_W: 5.0, CONF_START_THRESHOLD_W: 6.0, CONF_OFF_DELAY: 300,
        CONF_MIN_OFF_GAP: 60, CONF_END_ENERGY_THRESHOLD: 0.05,
    })
    verdict = eng.check_correction({CONF_OFF_DELAY: 80})
    assert verdict.ok is False and verdict.reason == "splits"
    # A value that closes only the pause the settings in force close: allowed.
    assert eng.check_correction({CONF_OFF_DELAY: 200}).ok is True


async def test_the_state_sensor_says_when_the_last_user_pause_ended(
    hass, setup_washdata_entry
) -> None:
    """Only a card that saw a pause knew when it ended: one opened after a resume
    into ending counted from the remaining time's last change."""
    from datetime import timedelta  # noqa: PLC0415

    from homeassistant.helpers import entity_registry as er  # noqa: PLC0415

    from custom_components.ha_washdata.const import DOMAIN  # noqa: PLC0415
    from custom_components.ha_washdata.time_utils import utc_now  # noqa: PLC0415

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    det = manager.detector
    state_id = er.async_get(hass).async_get_entity_id("sensor", DOMAIN, f"{entry.entry_id}_washer_state")
    start = utc_now() - timedelta(minutes=40)
    det._current_cycle_start = start  # noqa: SLF001
    det._state = "ending"  # noqa: SLF001
    det.set_user_paused(True, start + timedelta(minutes=20))
    det.set_user_paused(False, start + timedelta(minutes=30))
    manager._notify_update()  # noqa: SLF001
    await hass.async_block_till_done()
    attrs = hass.states.get(state_id).attributes
    assert attrs.get("resumed_at") == (start + timedelta(minutes=30)).isoformat()
    det._state = "off"  # noqa: SLF001
    det._user_pause_spans = []  # noqa: SLF001
    manager._notify_update()  # noqa: SLF001
    await hass.async_block_till_done()
    assert "resumed_at" not in hass.states.get(state_id).attributes


@pytest.mark.parametrize(("quiet_ticks", "outcome", "reason"), [
    (0, "stopped", "user"), (7, "finished", "user_finish"),
], ids=["drawing", "quiet"])
async def test_finish_reports_a_hand_end_apart_from_a_finished_run(
    hass, setup_washdata_entry, freezer, hass_ws_client, quiet_ticks, outcome, reason
) -> None:
    """r25 ws_api 7977: Finish pressed while the washer still drew power stored a
    hand end (``user``) yet the reply was a bare ok and the panel said "Cycle
    finished". The reply now names what the press did."""
    from custom_components.ha_washdata.const import DOMAIN
    from tests import test_item_753_cancel as t753

    entry, manager, _calls = await t753._running(hass, setup_washdata_entry, freezer)  # noqa: SLF001
    for _ in range(quiet_ticks):
        await t753._tick(hass, freezer, 0.0)  # noqa: SLF001
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({"type": f"{DOMAIN}/terminate_cycle", "entry_id": entry.entry_id})
    res = (await client.receive_json())["result"]
    await hass.async_block_till_done()
    assert manager.profile_store.get_past_cycles()[-1]["termination_reason"] == reason
    assert res == {"ok": True, "outcome": outcome}


async def test_a_finish_that_only_stopped_a_recording_does_not_say_finished(
    hass, setup_washdata_entry, freezer, hass_ws_client
) -> None:
    """r20 ws_api 7948: a cycle that started during the recording's save is kept
    (the press was for the recording), yet the reply was a bare ok and the panel
    said "Cycle finished"."""
    from datetime import timedelta  # noqa: PLC0415

    from homeassistant.util import dt as dt_util

    from custom_components.ha_washdata.const import DOMAIN, STATE_STARTING
    from tests import test_item_753_stop_recording_race as race

    entry = await setup_washdata_entry(power_sensor=race.POWER, options=race.OPTS)
    manager = hass.data[DOMAIN][entry.entry_id]
    await manager.async_start_recording()
    real_stop = manager.recorder.stop_recording

    async def stop_with_a_start_in_the_save():
        result = await real_stop()
        freezer.tick(timedelta(seconds=5))
        manager.detector.process_reading(300.0, dt_util.utcnow())
        return result

    manager.recorder.stop_recording = stop_with_a_start_in_the_save
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({"type": f"{DOMAIN}/terminate_cycle", "entry_id": entry.entry_id})
    res = (await client.receive_json())["result"]
    await hass.async_block_till_done()
    assert manager.detector.state == STATE_STARTING
    assert res == {"ok": True, "outcome": "recording"}


async def test_the_hourly_usage_tick_recomputes_a_short_history_rate(
    hass, setup_washdata_entry, freezer
) -> None:
    """r20 sensor 1161: a cache filled at 12:00:31 was due at 13:00:31, so the
    sensor's 13:00:30 tick reused it and a silent plug's rate went stale until
    14:00:30. The tick now recomputes the attributes that age with the clock."""
    from datetime import timedelta  # noqa: PLC0415

    from homeassistant.util import dt as dt_util
    from pytest_homeassistant_custom_component.common import async_fire_time_changed

    from custom_components.ha_washdata import usage_stats
    from tests import test_issue_542_usage_cache as t542

    manager = await t542._manager(hass, setup_washdata_entry, freezer, 10)  # noqa: SLF001
    real = usage_stats.usage_attributes
    computed: list = []

    def _spy(cycles, now):
        computed.append(now)
        return real(cycles, now)

    usage_stats.usage_attributes = _spy
    try:
        freezer.move_to("2026-12-02T12:00:31+00:00")
        manager.usage_attributes()
        assert len(computed) == 1
        freezer.move_to("2026-12-02T13:00:30+00:00")
        async_fire_time_changed(hass, dt_util.utcnow())
        await hass.async_block_till_done()
        assert len(computed) == 2, "the hourly tick reused the hour-old rate"
    finally:
        usage_stats.usage_attributes = real


async def test_a_straight_typed_brand_of_a_curly_appliance_stays_under_its_brand() -> None:
    """r20 store_client 1611: the appliance was shared as ``De’Longhi`` before the
    names were cleaned; typing ``De'Longhi`` gives the same appliance id, but the
    brand read was skipped (the typed id already equalled the cleaned one), so the
    recording created and counted a second, straight-spelled brand."""
    from custom_components.ha_washdata import store_client as sc
    from tests.test_store_client import _client, _Resp, _Session

    s = _Session()
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))
    d_id = sc.device_id("washer", "De'Longhi", "X1")
    assert d_id == sc.device_id("washer", "De’Longhi", "X1")
    s.queue_get(_Resp(200, {"name": f"projects/p/databases/(default)/documents/devices/{d_id}",
                            "fields": {"brand_lc": {"stringValue": "de’longhi"}}}))
    c = _client(s)
    cid = await c.upload_reference_cycle(
        "refresh", "uid42", "Alice",
        {"applianceType": "washer", "brand": "De'Longhi", "model": "X1", "program": "Cotton 40"},
        [[0, 2000], [60, 100], [120, 0]], {"duration": 3600}, 2,
    )
    assert cid
    writes = [w for url, kw in s.posts if url.endswith(":commit") for w in kw["json"]["writes"]]
    names = [w.get("update", {}).get("name", "") or w.get("transform", {}).get("document", "")
             for w in writes]
    assert not any(n.endswith("/brands/de'longhi") or n.endswith("/brands/de%27longhi")
                   for n in names), names
    cyc = next(w for w in writes if "/cycles/" in w.get("update", {}).get("name", ""))
    assert cyc["update"]["fields"]["brand_lc"] == {"stringValue": "de’longhi"}


async def test_a_bundle_reads_its_appliance_brand_once() -> None:
    """r20 store_client 1708: a bundle resolved the appliance's brand, then every
    item's upload read the same appliance again, all under the write lock."""
    from unittest.mock import AsyncMock, patch

    from tests.test_store_client import _client, _Session

    c = _client(_Session())
    real = c._appliance_brand_id  # noqa: SLF001
    reads: list = []

    async def _count(*a, **kw):
        reads.append(a)
        return await real(*a, **kw)

    with patch.object(c, "ensure_id_token", AsyncMock(return_value="T")), patch.object(
        c, "_appliance_brand_id", side_effect=_count
    ):
        out = await c.upload_device_bundle(
            "refresh", "uid", "Alice", {"applianceType": "washer", "brand": "De’Longhi", "model": "X1"},
            [{"program": f"Cotton {t}", "points": [[0, 1], [60, 2000], [120, 0]], "stats": {}, "qc": 2}
             for t in (20, 40, 60)],
        )
    assert out["ok"] is True and len(out["cycle_ids"]) == 3, out
    assert len(reads) == 1, reads


async def test_an_unload_during_a_bundle_items_commit_keeps_its_cycle_id() -> None:
    """r21/r25 store_client 1723: the store took the second item, then an unload
    cancelled the request before its reply; ``committed`` held only the first id,
    so the bridge marked one share and a renamed program could share the other
    again. A marker whose store copy is missing stops blocking at the next share
    (``_already_shared``), so recording the in-flight id is safe."""
    import asyncio
    from unittest.mock import AsyncMock, patch

    from tests.test_store_client import _client, _Session

    c = _client(_Session())
    cycle_commits: list[str] = []

    async def _create(_tok, path, *_a, **_kw):
        if path.startswith("cycles/"):
            cycle_commits.append(path)
            if len(cycle_commits) == 2:
                raise asyncio.CancelledError
        return True, True

    committed: list = []
    with patch.object(c, "ensure_id_token", AsyncMock(return_value="T")), patch.object(
        c, "_commit_create_ex", side_effect=_create
    ):
        with pytest.raises(asyncio.CancelledError):
            await c.upload_device_bundle(
                "refresh", "uid", "Alice", {"applianceType": "washer", "brand": "Bosch", "model": "X1"},
                [{"program": f"Cotton {t}", "points": [[0, 1], [60, 2000], [120, 0]], "stats": {}, "qc": 2}
                 for t in (20, 40, 60)],
                committed=committed,
            )
    assert committed == [p.split("/", 1)[1] for p in cycle_commits], (committed, cycle_commits)


def test_a_template_with_an_undeclared_input_is_not_reported_installed(tmp_path) -> None:
    """r20 blueprint_catalog 285: HA's schema alone accepts an ``!input`` with no
    definition; HA's ``Blueprint`` (what ``blueprint/save`` runs) refuses it. A copy
    of such a template read as installed, so the panel skipped the save that would
    have reported the error."""
    from custom_components.ha_washdata import blueprint_catalog
    from tests import test_item_545_blueprint_installed_version as t545

    broken = t545.V1.replace("entity_id: !input plug", "entity_id: !input nowhere")
    target = tmp_path / t545.PATH
    target.parent.mkdir(parents=True)
    target.write_text(broken, encoding="utf-8")
    item = blueprint_catalog.describe("good", broken, t545.META)
    assert blueprint_catalog.installed_state(str(tmp_path), item) != "same"
    # A valid library template over that broken copy is another version.
    assert blueprint_catalog.installed_state(
        str(tmp_path), blueprint_catalog.describe("good", t545.V1, t545.META)
    ) == "different"


def test_a_comparison_that_fails_loses_only_its_own_verdict(tmp_path, monkeypatch) -> None:
    """r20 blueprint_catalog 339: any error out of one comparison but a
    RecursionError reached the list-wide fallback and every template lost its
    installed state."""
    from custom_components.ha_washdata import blueprint_catalog
    from tests import test_item_545_blueprint_installed_version as t545

    target = tmp_path / t545.PATH
    target.parent.mkdir(parents=True)
    target.write_text(t545.V1, encoding="utf-8")
    good = blueprint_catalog.describe("good", t545.V1, t545.META)
    other = {**good, "path": f"{blueprint_catalog.INSTALL_DIR}/other.yaml"}
    real = blueprint_catalog._same  # noqa: SLF001
    calls: list = []

    def _fails_first(*a, **kw):
        if not calls:
            calls.append(1)
            raise TypeError("unhashable")
        return real(*a, **kw)

    monkeypatch.setattr(blueprint_catalog, "_same", _fails_first)
    out = blueprint_catalog._with_installed(str(tmp_path), [good, other])  # noqa: SLF001
    assert "installed" not in out[0]
    assert out[1]["installed"] == "none"


# ── end_gate_eval (F31) ───────────────────────────────────────────────────────


def _row(**kw):
    base = {"export": "e", "device_type": "dishwasher", "id": "c", "label": "Eco",
            "anti_wrinkle": True, "ac_final_s": 100.0, "ac_held": False,
            "first_end_s": 100.0, "active_end_s": 90.0, "ac_event": False}
    return {**base, **kw}


def test_a_dishwasher_replayed_as_a_dryer_counts_in_the_anti_crease_report() -> None:
    """r20 end_gate_eval 1628: ``--as-type dryer --anti-wrinkle force`` turned
    anti-crease on for a dishwasher export, but the report selected rows by the
    export's type, so the replay it asked for was never in it."""
    import end_gate_eval  # noqa: PLC0415

    replayed = _row(replay_type="dryer")
    assert end_gate_eval._summarise_ac([replayed])["n"] == 1  # noqa: SLF001
    # Grouped under the export's own type, which keeps programme truth.
    assert end_gate_eval._summarise_ac([replayed], "dishwasher")["n"] == 1  # noqa: SLF001
    assert end_gate_eval._summarise_ac([_row()])["n"] == 0  # noqa: SLF001


def test_a_replay_that_never_closed_is_not_an_early_finish(tmp_path, capsys) -> None:
    """r19 end_gate_eval 1935: no finish and no cycle kept read as an early finish,
    a false "done" the detector never said. A missing close is counted on its own,
    also when one piece finished early and a later one was left open."""
    import json  # noqa: PLC0415

    import end_gate_eval  # noqa: PLC0415

    early, unclosed = end_gate_eval._prog_early, end_gate_eval._prog_unclosed  # noqa: SLF001
    never = {"detected": False, "prog_end_s": 3100.0}
    assert not early(never) and unclosed(never)
    piece_open = {"detected": True, "first_end_s": 1500.0, "end_offset_s": None, "prog_end_s": 3100.0}
    assert early(piece_open) and unclosed(piece_open)
    closed = {"detected": True, "first_end_s": 3090.0, "end_offset_s": 3090.0, "prog_end_s": 3100.0}
    assert not early(closed) and not unclosed(closed)

    base = {"export": "e.json", "id": "c1", "device_type": "dryer", "active_span_s": 3000.0,
            "detected_count": 1, "final_duration_s": 3090.0, "active_end_s": 3100.0,
            "prog_span_s": 3000.0, "matched_profile": None, "confidence": None}
    (tmp_path / "b.json").write_text(json.dumps([{**base, **closed}]))
    (tmp_path / "a.json").write_text(json.dumps([{**base, **never}]))
    end_gate_eval._compare(str(tmp_path / "b.json"), str(tmp_path / "a.json"))  # noqa: SLF001
    out = capsys.readouterr().out
    assert "paired early ends    before only 0, after only 0" in out, out
    assert "paired missing close before only 0, after only 1" in out, out


def _eg():
    import end_gate_eval  # noqa: PLC0415

    end_gate_eval._integration()  # noqa: SLF001
    return end_gate_eval


def test_a_polled_trace_does_not_turn_a_watchdog_zero_into_a_plug_report() -> None:
    """r19 end_gate_eval 619: ``--cadence 30`` held a stored watchdog 0 W until the
    next report and then listed every generated row as the plug's, so the
    detector saw a quiet the sensor never reported."""
    eg = _eg()
    cycle = {"power_data": [[0.0, 100.0], [30.0, 0.0], [180.0, 100.0], [200.0, 0.0]],
             "synthetic_offsets": [30.0]}
    polled = eg._with_cadence(cycle, 30.0, 0.0, "c1")  # noqa: SLF001
    rows = polled["power_data"]
    assert all(p == 100.0 for t, p in rows if t < 200.0), rows
    assert polled["synthetic_offsets"] == []


def test_a_keepalive_tail_with_no_injection_keeps_the_heads_provenance() -> None:
    """r20 end_gate_eval 732: a tail ending before the first watchdog injection
    dropped the head's ``synthetic_offsets``, so its marked rows lost their
    provenance; one injection later and they kept it."""
    eg = _eg()
    cycle = {"power_data": [[0.0, 0.0], [60.0, 300.0], [90.0, 0.0], [120.0, 300.0],
                            [600.0, 300.0], [660.0, 0.0]],
             "synthetic_offsets": [90.0]}
    pts = [(float(t), float(p)) for t, p in cycle["power_data"]]
    out, _t0, _t1 = eg._with_standby_tail(  # noqa: SLF001
        cycle, pts, 5.0, 1.0, 1.0, "keepalive", False, lambda _a, _b: [],
        device_type="dishwasher",
    )
    assert out.get("synthetic_offsets") == [90.0], out.get("synthetic_offsets")


def test_a_held_cycle_is_force_ended_at_the_watchdog_deadline_not_after_it(monkeypatch) -> None:
    """r21 end_gate_eval 987: an open cycle at the deadline was stepped another 30 s
    and force-ended 30 s after that, so its close read up to a minute late."""
    from custom_components.ha_washdata import playground
    from custom_components.ha_washdata.cycle_detector import CycleDetector
    from tests import test_item_559_end_gate_eval_held_cycle_close as t559

    monkeypatch.setattr(CycleDetector, "_should_defer_finish", lambda self, d: True)
    _shipped, harness = t559._both(first_piece=False)  # noqa: SLF001
    last = max(t for t, _p in t559._trace(False))  # noqa: SLF001
    cap = playground._TAIL_VERIFIED_PAUSE_CAP_S  # noqa: SLF001
    assert harness["outcome"]["termination_reason"] == "force_stopped"
    assert t559.eg._end_offset(harness["events"]) == last + cap  # noqa: SLF001


def test_the_held_continuation_is_the_watchdogs_keepalives(monkeypatch) -> None:
    """r26 end_gate_eval (Major): past the Playground's tail the harness fed 0 W
    reports every 30 s, a plug that never went silent. Live, a silent plug gets the
    watchdog's ticks on its own phase (flat power, standby band, ghost) and its
    keepalives of the last report: synthetic readings."""
    from datetime import timedelta  # noqa: PLC0415

    from custom_components.ha_washdata.cycle_detector import CycleDetector
    from custom_components.ha_washdata.detector_config import build_detector_config
    from tests import test_item_559_end_gate_eval_held_cycle_close as t559

    opts = {**t559.OPTIONS, "watchdog_interval": 60}
    orig_defer = CycleDetector._should_defer_finish  # noqa: SLF001

    def held(self, duration):
        start = self._current_cycle_start  # noqa: SLF001
        if start is not None and duration < t559.HOLD_S:
            return True
        return orig_defer(self, duration)

    monkeypatch.setattr(CycleDetector, "_should_defer_finish", held)
    fed: list = []
    orig = CycleDetector.process_reading

    def spy(self, power, ts, *a, **kw):
        fed.append((ts, bool(kw.get("synthetic"))))
        return orig(self, power, ts, *a, **kw)

    monkeypatch.setattr(CycleDetector, "process_reading", spy)
    pts = t559._trace(False)  # noqa: SLF001
    cfg = build_detector_config(opts, {}, "washing_machine")
    cycle = {"id": "c26", "start_time": t559.T0.isoformat(), "power_data": pts}
    harness = t559.eg._simulate(cycle, cfg, None, opts, None)  # noqa: SLF001
    tail_end = t559.T0 + timedelta(seconds=pts[-1][0] + playground_tail_s(cfg))
    late = [(ts, syn) for ts, syn in fed if ts > tail_end]
    assert late, "the hold outlives the Playground's tail"
    assert all(syn for _ts, syn in late), late[:5]
    assert harness["outcome"]["termination_reason"] != "force_stopped"


def playground_tail_s(cfg) -> float:
    from custom_components.ha_washdata import playground  # noqa: PLC0415

    span = playground._tail_span_s(cfg)  # noqa: SLF001
    return 30.0 * (min(int(span / 30.0) + 1, 400) + 2)
