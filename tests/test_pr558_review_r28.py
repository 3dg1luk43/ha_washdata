"""PR #558 review, round 28: the findings, each reproduced."""
# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from tests.test_import_selective import mock_hass, store  # noqa: F401


# --- A reference label edit moves the correction token ----------------------------------------

async def test_a_reference_relabel_moves_the_correction_token(store) -> None:  # noqa: F811
    """The device's only labelled run was a reference: cleared and given back during
    Apply, matchability read false in between and both tokens agreed."""
    from custom_components.ha_washdata.learning import end_gate_evidence_token  # noqa: PLC0415
    from tests.test_import_selective import _cyc  # noqa: PLC0415

    store._data["profiles"]["Eco"] = {"avg_duration": 3600.0, "sample_cycle_id": "r"}
    store._data["reference_cycles"] = [{**_cyc("r", "Eco", 2000), "label_source": "manual"}]
    store._data["past_cycles"] = [_cyc("a", None, 2000)]
    before = end_gate_evidence_token(store)
    await store.assign_profile_to_cycle("r", None)
    store._data["profiles"]["Eco"] = {"avg_duration": 3600.0}
    await store.assign_profile_to_cycle("r", "Eco")
    assert end_gate_evidence_token(store) != before


# --- A review answer keeps a legacy entered length --------------------------------------------

async def test_a_review_label_keeps_the_programme_length_entered_by_hand(mock_hass) -> None:  # noqa: F811
    """A legacy Rinse (600 s entered, no run yet) got its first run from a review
    answer: the rebuild replaced 600 s with the run's length and an unlabel could
    not bring it back (direct labelling keeps it as ``set_duration``)."""
    from unittest.mock import patch  # noqa: PLC0415

    from custom_components.ha_washdata.learning import LearningManager  # noqa: PLC0415
    from tests.test_item_727_user_label_promotes import (  # noqa: PLC0415
        _add, _get, _pending, _rinse, store as _store_fixture,
    )

    ps = _store_fixture.__wrapped__(mock_hass)
    ps.get_profiles()["Rinse"] = {"avg_duration": 600.0}
    cid = _add(ps, _rinse(420.0, label="Eco"))
    _pending(ps, cid, "Eco")
    lm = LearningManager(mock_hass, "e727", ps)
    with patch("custom_components.ha_washdata.learning.async_dispatcher_send"):
        assert await lm.async_submit_cycle_feedback(cid, False, corrected_profile="Rinse")
    assert _get(ps, cid)["profile_name"] == "Rinse"
    assert ps.get_profiles()["Rinse"].get("set_duration") == 600.0
    await ps.assign_profile_to_cycle(cid, None)
    assert ps.get_profiles()["Rinse"]["avg_duration"] == 600.0


# --- A programme an import seeds from a run's length is not one entered by hand ---------------

async def test_an_import_seeded_programme_length_is_run_derived(store) -> None:  # noqa: F811
    """A 7200 s Eco run imported without Eco's definition made Eco with
    ``avg_duration=7200`` and no ``duration_from_run``: the next first run labelled
    Eco kept 7200 s as a hand-set length."""
    from custom_components.ha_washdata import match_rules  # noqa: PLC0415
    from tests.test_import_selective import _cyc, _payload  # noqa: PLC0415

    store._data["profiles"].pop("Eco", None)
    await store.async_import_data_selective(
        _payload(profiles={}, past=[{**_cyc("t", "Eco", 7200), "status": "interrupted"}]),
        selection={"categories": ["real_cycles"]}, mode="merge",
        cycle_destination="real_history", local_device_type="washing_machine",
    )
    prof = store.get_profiles()["Eco"]
    assert prof.get("duration_from_run") is True
    assert match_rules.entered_length({"avg_duration": prof["avg_duration"],
                                       "duration_from_run": prof["duration_from_run"]}) is None


# --- A merge that consumes a Finish stays out of the cadence model ----------------------------

@pytest.mark.parametrize(("extra", "out"), [
    ({"termination_reason": "user"}, True),       # a trusted Finish: never in cadence live
    ({"status": "interrupted"}, True),            # an interrupted part: never in it live
    ({"termination_reason": "timeout"}, False),   # a natural completion: still counts
])
async def test_a_merged_part_outside_the_live_cadence_rule_keeps_the_merge_out(
    store, extra, out  # noqa: F811
) -> None:
    from datetime import timedelta  # noqa: PLC0415

    from tests.test_issue_471_split_merge_cost import START, _cycle  # noqa: PLC0415

    first = _cycle("a", START, [[float(t), 2000.0] for t in range(0, 1801, 30)],
                   termination_reason="timeout")
    second = _cycle("b", START + timedelta(seconds=2400),
                    [[float(t), 1000.0] for t in range(0, 1801, 30)], **extra)
    store._data["past_cycles"] = [first, second]
    merged_id = await store.apply_merge_interactive(["a", "b"], None)
    (merged,) = [c for c in store.get_past_cycles() if c["id"] == merged_id]
    assert bool(merged.get("no_cadence")) is out


# --- An imported Cancel kept "completed" is no finished run -----------------------------------

def test_an_imported_cancel_kept_completed_is_no_end_gate_evidence(mock_hass) -> None:  # noqa: F811
    from custom_components.ha_washdata.suggestion_engine import SuggestionEngine  # noqa: PLC0415
    from tests.test_audit_2026_11_16_suggestions import _Store  # noqa: PLC0415

    trace = [[0.0, 2000.0], [600.0, 0.5], [2400.0, 2000.0], [3000.0, 0.4]]
    natural = {"id": "n", "status": "completed", "termination_reason": "timeout",
               "power_data": trace}
    cancel = {"id": "c", "status": "completed", "termination_reason": "user_cancel",
              "power_data": trace}
    store = _Store(cycles=[natural, cancel])
    store.get_past_cycles = lambda: store.cycles
    eng = SuggestionEngine(mock_hass, "e", store, device_type="washing_machine")
    assert len(eng._end_gate_evidence()) == 1  # noqa: SLF001


def test_an_imported_cancel_kept_completed_is_not_counted_as_a_run() -> None:
    from datetime import datetime, timezone  # noqa: PLC0415

    from custom_components.ha_washdata.usage_stats import (  # noqa: PLC0415
        usage_next_change, usage_stats,
    )

    now = datetime(2026, 12, 12, 9, 0, tzinfo=timezone.utc)
    ran = {"status": "completed", "termination_reason": "timeout",
           "start_time": "2026-12-01T10:00:00+00:00"}
    cancel = {"status": "completed", "termination_reason": "user_cancel",
              "start_time": "2026-12-05T10:00:00+00:00"}
    assert usage_stats([ran, cancel], now, 30)["count"] == 1
    assert usage_next_change([ran, cancel], now) == usage_next_change([ran], now)


@pytest.mark.parametrize(("duration", "underrun"), [(55.0, False), (54.9, True)])
def test_the_underrun_badge_and_the_promotion_share_the_55_percent_boundary(
    duration: float, underrun: bool
) -> None:
    """A run at exactly 55% of its programme is no underrun and may promote; one
    under it is both (PR #558 review: ``0.55 * 100`` is ``55.00000000000001``)."""
    from types import SimpleNamespace

    from custom_components.ha_washdata import match_rules
    from custom_components.ha_washdata.manager import _apply_post_cycle_anomalies

    assert match_rules.reaches_programme_length(duration, 100.0) is not underrun
    cycle = {"profile_name": "Eco", "duration": duration, "energy_wh": 0}
    store = SimpleNamespace(get_profile_median_duration=lambda _name: 100.0)
    _apply_post_cycle_anomalies(cycle, store)
    assert (cycle.get("anomaly") == "underrun") is underrun


def test_a_cycle_whose_override_replay_aborts_is_reported_and_left_out_of_both_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test on history compares the same cycles before and after, and names the
    ones it could not replay (PR #558 review)."""
    from types import SimpleNamespace

    from custom_components.ha_washdata import playground

    cycles = [{"id": "a"}, {"id": "b"}]
    fake_store = SimpleNamespace(get_past_cycles=lambda: cycles)

    def _detail(cycle, _cfg, override, *_a, **_k):
        aborted = bool(override) and cycle["id"] == "b"
        return {"cycle_id": cycle["id"], "outcome": {"aborted": aborted}}

    def _row(detail):
        return {"cycle_id": detail["cycle_id"], "detected": True, "label": None,
                "match_correct": None, "matched_profile": "P", "detected_count": 1}

    monkeypatch.setattr(playground, "simulate_cycle_detail", _detail)
    monkeypatch.setattr(playground, "_detail_to_row", _row)
    out = playground.run_playground_history(
        fake_store, ["a", "b"], None, {"off_delay": 60}, {}, None, 2, prebuilt=(1, 2, 3, 4)
    )
    assert out["omitted"] == ["b"]
    assert [r["cycle_id"] for r in out["rows"]] == ["a"]
    assert [r["cycle_id"] for r in out["baseline_rows"]] == ["a"]
    assert out["summary"]["cycles"] == out["baseline_summary"]["cycles"] == 1
    final = playground.finalize_history(out["rows"], out["baseline_rows"], True, out["omitted"])
    assert final["omitted"] == ["b"]


def test_a_legacy_export_with_a_blank_unload_delay_does_not_turn_the_reminder_on() -> None:
    """A null delay says nothing about the reminder: the device's own switch
    stands (PR #558 review)."""
    from custom_components.ha_washdata import _fold_unload_reminder_payload
    from custom_components.ha_washdata.const import (
        CONF_DOOR_SENSOR_ENTITY,
        CONF_NOTIFY_UNLOAD_DELAY_MINUTES,
        CONF_NOTIFY_UNLOAD_ENABLED,
    )

    payload = {CONF_NOTIFY_UNLOAD_DELAY_MINUTES: None}
    _fold_unload_reminder_payload(
        payload, {CONF_DOOR_SENSOR_ENTITY: "binary_sensor.door"}, predates=True
    )
    assert payload.get(CONF_NOTIFY_UNLOAD_ENABLED) is not True


def test_a_replay_that_kept_one_shortened_piece_is_not_learned_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live stored the kept piece, not the exported trace, so the closed loop must
    not learn the whole trace from it (PR #558 review)."""
    import types

    from custom_components.ha_washdata import playground
    from devtools import closed_loop_eval as cl

    mgr = types.SimpleNamespace(
        config_entry=types.SimpleNamespace(data={}, options={}),
        detector=types.SimpleNamespace(config=None),
    )
    out = {"outcome": {"detected": True, "detected_count": 1, "matched_profile": "A",
                       "expected_s": 5000.0, "final_duration_s": 3000.0}}
    monkeypatch.setattr(playground, "simulate_cycle_detail", lambda *_a, **_k: out)
    assert cl._live_end(None, mgr, {"duration": 5000.0}) == cl.LIVE_SHORT  # noqa: SLF001
    out["outcome"]["final_duration_s"] = 4990.0  # intact: still eligible
    assert cl._live_end(None, mgr, {"duration": 5000.0}) == ("A", 5000.0)  # noqa: SLF001


def test_a_split_replay_is_left_out_of_the_notification_rate(tmp_path, monkeypatch) -> None:
    """The verdict a split replay carries is its longest piece's, not the first
    piece's that the switching scan scores (PR #558 review)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import decisive_margin_eval as dme
    from tests.test_audit_match_decide_11_decisive_margin_loo import _export

    path = tmp_path / "export.json"
    _export(path)
    pg = dme._eg().playground  # noqa: SLF001
    events = [{"type": "match_commit", "t": 10.0, "detail": "A (conf=0.80)"},
              {"type": "finished", "t": 20.0, "detail": ""}]
    outcome = {"detected": True, "detected_count": 2, "would_label": True,
               "label_profile": "A"}
    monkeypatch.setattr(pg, "simulate_cycle_detail",
                        lambda *_a, **_k: {"outcome": outcome, "events": events})
    rows = [r for r in dme._switching_rows((str(path), False, False)) if not r.get("skipped")]  # noqa: SLF001
    assert rows
    assert all(r["notify_right"] is None for r in rows)
    outcome["detected_count"] = 1
    rows = [r for r in dme._switching_rows((str(path), False, False)) if not r.get("skipped")]  # noqa: SLF001
    assert all(r["notify_right"] is not None for r in rows)


def test_the_row_trace_fails_when_a_matched_cycle_yields_no_row(monkeypatch, capsys) -> None:
    """A cycle that matched a selector but replayed to no row exited 0 beside a
    good one, and errors named the private file name (PR #558 review)."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import end_gate_row_trace as rt

    cycles = [{"id": "abc111"}, {"id": "abd222"}]
    eg = SimpleNamespace(REPO=Path("/nonexistent"))
    eg._parse_cadence = lambda s: None
    eg._setup_replay = lambda *a: None
    eg._corpus_module = lambda: SimpleNamespace(
        load_corpus=lambda corpus: ([SimpleNamespace(path="dev/Private Name.json")], None))
    eg._export_key = lambda p: "cycle_data/public-key.json"
    eg._export_doc = lambda *a: ({}, "washing_machine", cycles)
    eg._simulate = lambda *a: {"ok": True}

    def replay(path, *a, only, **k):
        ci = next(iter(only))
        eg._simulate(cycles[ci], None, None, None, None)
        return [(None, {"row": 1})] if ci == 0 else []

    eg._replay_export = replay
    monkeypatch.setattr(rt, "_harness", lambda: eg)
    monkeypatch.setattr(rt, "_install_fire_probe", lambda: None)
    monkeypatch.setattr(rt, "_print_row", lambda *a: None)
    assert rt.main(["public-key", "ab"]) != 0
    err = capsys.readouterr().err
    assert "abd222" in err
    assert rt.main(["public-key", "abc,zzz"]) != 0
    err = capsys.readouterr().err
    assert "public-key.json" in err and "Private Name" not in err


def test_the_ps_fallback_skips_an_option_value_named_like_a_box_script() -> None:
    """``bash --rcfile /tmp/check_env.sh <path with a space>/smoke.sh``: the option's
    value ended the search, so a running smoke went unseen (PR #558 review)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import verify

    argv = verify._ps_argv(  # noqa: SLF001
        "bash --rcfile /tmp/check_env.sh /tmp/wash data/devtools/testbox/smoke.sh --reuse"
    )
    assert "/tmp/wash data/devtools/testbox/smoke.sh" in argv
    assert verify._box_script_of(argv) == "smoke.sh"  # noqa: SLF001


@pytest.mark.parametrize("hold", ["presence", "quiet hours"])
async def test_a_held_reminder_keeps_the_phones_it_must_skip(
    hass: HomeAssistant, setup_washdata_entry, hold: str
) -> None:
    """A resend that skips a phone an arrival just reminded, held by quiet hours or
    an empty house, was released to every phone (PR #558 review)."""
    from pytest_homeassistant_custom_component.common import async_mock_service

    from custom_components.ha_washdata.const import (
        CONF_NOTIFY_FINISH_SERVICES,
        CONF_NOTIFY_PEOPLE,
        CONF_NOTIFY_QUIET_END_HOUR,
        CONF_NOTIFY_QUIET_START_HOUR,
        DOMAIN,
        NOTIFY_EVENT_CLEAN,
    )

    calls = {
        "a": async_mock_service(hass, "notify", "phone_a"),
        "b": async_mock_service(hass, "notify", "phone_b"),
    }
    options: dict = {CONF_NOTIFY_FINISH_SERVICES: ["notify.phone_a", "notify.phone_b"]}
    if hold == "presence":
        hass.states.async_set("person.anna", "not_home", {})
        options[CONF_NOTIFY_PEOPLE] = ["person.anna"]
    else:
        hour = dt_util.as_local(dt_util.utcnow()).hour
        options.update({CONF_NOTIFY_QUIET_START_HOUR: hour,
                        CONF_NOTIFY_QUIET_END_HOUR: (hour + 3) % 24})
    entry = await setup_washdata_entry(options=options)
    manager = hass.data[DOMAIN][entry.entry_id]
    sent = manager._dispatch_notification(  # noqa: SLF001
        "NAG", event_type=NOTIFY_EVENT_CLEAN, skip_services={"notify.phone_a"}
    )
    assert sent is False and manager._last_dispatch_deferred  # noqa: SLF001
    if hold == "presence":
        manager._flush_pending_notifications(None, None)  # noqa: SLF001
    else:
        manager._flush_quiet_hours_notifications()  # noqa: SLF001
    await hass.async_block_till_done()
    assert [c.data.get("message") for c in calls["b"]] == ["NAG"]
    assert calls["a"] == [], "the phone the arrival reminded is skipped on release too"


def test_a_restored_held_entry_keeps_only_well_formed_skips() -> None:
    from custom_components.ha_washdata.manager import _held_skip, _held_skip_of

    assert _held_skip(()) == {}
    assert _held_skip({"notify.b", "notify.a"}) == {"skip_services": ["notify.a", "notify.b"]}
    assert _held_skip_of({"skip_services": ["notify.a", 3]}) == ["notify.a"]
    assert _held_skip_of({"skip_services": "notify.a"}) == []
    assert _held_skip_of({}) == []


def test_a_capped_hold_runs_on_to_the_first_quiet_report() -> None:
    """20 W to 290 s, 20 W again at 360 s, 3 W from 380 s: the drum ran to 380 s,
    the end read 360 s and the stored tail was 20 s too long (PR #558 review)."""
    from custom_components.ha_washdata.spin_rhythm import quiet_tail_end_s

    t = [*range(0, 300, 10), 360, *range(380, 610, 10)]
    p = [20.0] * 30 + [20.0] + [3.0] * len(range(380, 610, 10))
    assert quiet_tail_end_s(t, p, 5.0) == 380.0
    p[30] = 3.0  # the report after the capped hold already low: it is the end
    assert quiet_tail_end_s(t, p, 5.0) == 360.0
