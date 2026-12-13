"""PR #558 review, round 24: the findings, each reproduced."""
# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import entity_registry as er

from custom_components.ha_washdata import match_rules
from custom_components.ha_washdata.const import DOMAIN

from tests.test_import_selective import _cyc, _payload, mock_hass, store  # noqa: F401
from tests.test_item_753_cancel import _running


# --- One press of every button on the device stores a finished run --------------------------

async def test_a_device_press_of_finish_and_cancel_stores_a_finished_run(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """``button.press`` on the device presses Finish and Cancel together, in an order
    that varies between restarts: Cancel first stored the run as cancelled."""
    entry, manager, _ = await _running(hass, setup_washdata_entry, freezer)
    reg = er.async_get(hass)
    comp = hass.data["entity_components"]["button"]
    finish = comp.get_entity(reg.async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end"))
    cancel = comp.get_entity(reg.async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_cancel_cycle"))
    ctx = Context()
    for button in (cancel, finish):
        button.async_set_context(ctx)
    await asyncio.gather(cancel.async_press(), finish.async_press())  # Cancel first
    await hass.async_block_till_done()
    stored = manager.profile_store.get_past_cycles()
    assert len(stored) == 1 and stored[-1]["termination_reason"] != "user_cancel"


async def test_cancel_alone_still_cancels(hass: HomeAssistant, setup_washdata_entry, freezer) -> None:
    entry, manager, _ = await _running(hass, setup_washdata_entry, freezer)
    reg = er.async_get(hass)
    comp = hass.data["entity_components"]["button"]
    finish = comp.get_entity(reg.async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end"))
    cancel = comp.get_entity(reg.async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_cancel_cycle"))
    finish.async_set_context(Context())  # an earlier, other Finish call
    await finish.async_press()
    await hass.async_block_till_done()
    entry2_runs = len(manager.profile_store.get_past_cycles())
    _e, _m, _c = entry, manager, None
    for _ in range(40):  # another run
        from tests.test_item_753_cancel import _tick

        await _tick(hass, freezer, 300.0)
    cancel.async_set_context(Context())
    await cancel.async_press()
    await hass.async_block_till_done()
    stored = manager.profile_store.get_past_cycles()
    assert len(stored) == entry2_runs + 1 and stored[-1]["termination_reason"] == "user_cancel"


# --- A length learned from runs since unlabelled promotes nothing ----------------------------

async def test_a_length_learned_from_an_unlabelled_run_promotes_nothing(store) -> None:  # noqa: F811
    """A program made with no length, one 600 s run labelled then unlabelled: its
    learned avg_duration stayed and read as the length entered with the program."""
    store._data["profiles"]["P"] = {"phases": []}
    store._data["past_cycles"] = [_cyc("a", None, 2000, dur=600)]
    for name in ("async_enforce_retention", "async_save", "async_smart_process_history"):
        setattr(store, name, AsyncMock())
    await store.assign_profile_to_cycle("a", "P")
    await store.assign_profile_to_cycle("a", None)
    assert match_rules.programme_length_s(store, "P", store.get_profiles()) is None
    # Labelling a new run does not take that length as the one set by hand either.
    store._data["past_cycles"].append(_cyc("b", None, 2000, dur=400))
    await store.assign_profile_to_cycle("b", "P")
    assert "set_duration" not in store.get_profiles()["P"]


def test_a_length_entered_with_a_program_still_counts() -> None:
    assert match_rules.entered_length({"avg_duration": 5400.0}) == 5400.0
    assert match_rules.entered_length({"avg_duration": 600.0, "set_duration": 7200.0}) == 7200.0
    assert match_rules.entered_length(
        {"avg_duration": 600.0, "min_duration": 600.0, "max_duration": 600.0}
    ) is None


# --- A Replace that inserts nothing reports no replacement and keeps cadence ---------------

async def test_a_replace_row_with_an_unreadable_start_is_refused(store) -> None:  # noqa: F811
    store._data["profiles"]["Cotton 40"] = {"avg_duration": 3600.0}
    store._data["past_cycles"] = [{**_cyc("mine", "Cotton 40", 2000)}]
    on_replace = MagicMock()
    payload = _payload(profiles={"Cotton 40": {"avg_duration": 3600}},
                       past=[{**_cyc("p1", "Cotton 40", 2000), "start_time": {}, "duration": 300}])
    try:
        await store.async_import_data_selective(
            payload, selection={"categories": ["real_cycles"]}, mode="replace",
            cycle_destination="real_history", local_device_type="washing_machine",
            on_replace=on_replace,
        )
    except ValueError:
        pass
    assert [c["id"] for c in store.get_past_cycles()] == ["mine"]
    on_replace.assert_not_called()


async def test_a_replace_whose_insert_fails_reports_no_replacement(store) -> None:  # noqa: F811
    store._data["profiles"]["Cotton 40"] = {"avg_duration": 3600.0}
    store._data["past_cycles"] = [{**_cyc("mine", "Cotton 40", 2000)}]
    on_replace = MagicMock()
    payload = _payload(profiles={"Cotton 40": {"avg_duration": 3600}},
                       past=[_cyc("p3", "Cotton 40", 2100)])
    # The Replace guard probes the first row (round 26), then the real insert fails.
    with patch.object(store, "_add_cycle_data", side_effect=[None, RuntimeError("boom")]):
        summary = await store.async_import_data_selective(
            payload, selection={"categories": ["real_cycles"]}, mode="replace",
            cycle_destination="real_history", local_device_type="washing_machine",
            on_replace=on_replace,
        )
    assert summary["replaced_past_cycles"] is False
    on_replace.assert_not_called()
    assert [c["id"] for c in store.get_past_cycles()] == ["mine"]


async def test_a_replace_that_inserts_still_resets_cadence(store) -> None:  # noqa: F811
    store._data["profiles"]["Cotton 40"] = {"avg_duration": 3600.0}
    store._data["past_cycles"] = [{**_cyc("mine", "Cotton 40", 2000)}]
    on_replace = MagicMock()
    summary = await store.async_import_data_selective(
        _payload(profiles={"Cotton 40": {"avg_duration": 3600}},
                 past=[_cyc("p3", "Cotton 40", 2100)]),
        selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine",
        on_replace=on_replace,
    )
    assert summary["replaced_past_cycles"] is True
    on_replace.assert_called_once()


# --- A short trusted Finish stays in the standby correction's safety scan --------------------

def test_a_short_trusted_finish_filed_interrupted_is_a_stopped_trace() -> None:
    """Under the Completion Minimum a trusted Finish is stored interrupted with
    reason user_finish: out of the clean set, and the cut-trace filter read only
    user and force-stops, so its working trace left the safety scan."""
    from custom_components.ha_washdata.suggestion_engine import (
        _cut_stopped_traces,
        select_clean_cycles,
    )

    from tests.test_item_753_learning import CANCEL, FINISH, STOP_W, _cycle, _trace

    short = _cycle(FINISH, "interrupted", power_data=_trace(3.4))
    done = _cycle(FINISH)
    cancel = _cycle(CANCEL, "interrupted", power_data=_trace(3.4))
    clean, _ = select_clean_cycles([short, done, cancel], stop_threshold_w=STOP_W)
    assert clean == [done]
    assert len(_cut_stopped_traces([short, done, cancel], 4.0)) == 1  # the short one alone


# --- A time grid with a repeated knot is not read ---------------------------------------------

def test_a_repeated_time_grid_knot_gives_no_phase_estimate() -> None:
    import logging

    from custom_components.ha_washdata import progress

    env = {"avg": [10.0, 20.0, 200.0, 10.0], "min": [0.0] * 4, "max": [300.0] * 4,
           "time_grid": [0.0, 30.0, 30.0, 60.0], "target_duration": 60.0}
    assert progress._parse_phase_envelope(env, "P", logging.getLogger(__name__)) is None  # noqa: SLF001


# --- "Stop reminding" over a held repeat is not saved as pending -----------------------------

async def test_stop_reminding_over_a_held_repeat_saves_no_pending_repeat(hass: HomeAssistant) -> None:
    """A repeat held for quiet hours, then "Stop reminding": the dismissal was saved
    with held=True before the queue was cleared, so a restart kept Clean a day for
    a reminder that never goes out."""
    from custom_components.ha_washdata.const import NOTIFY_EVENT_CLEAN

    from tests.test_item_752_standalone_unload_reminder import _enter_clean, _make

    mgr = _make(hass, delay_min=5, repeat=True)
    _enter_clean(mgr)
    mgr._notified_clean_laundry = True
    mgr._quiet_pending_notifications = [{"event_type": NOTIFY_EVENT_CLEAN}]
    mgr._held_reminder_resend = True
    mgr._ensure_unload_action_listener()
    hass.bus.async_fire("mobile_app_notification_action", {"action": mgr._unload_dismiss_action_id})
    await hass.async_block_till_done()
    assert mgr._unload_nag_dismissed is True
    record = mgr._clean_state_record()
    assert record["nag_dismissed"] is True and record["held"] is False
    assert mgr._held_reminder_resend is False


async def test_a_dismissed_record_restores_no_pending_repeat(hass: HomeAssistant) -> None:
    from tests.test_item_752_standalone_unload_reminder import _enter_clean, _make

    mgr = _make(hass, delay_min=5, repeat=True)
    _enter_clean(mgr)
    mgr._notified_clean_laundry = True
    record = {**mgr._clean_state_record(), "notified": True, "held": True, "nag_dismissed": True}
    mgr._is_clean_state = False
    mgr._apply_clean_record(record)
    assert mgr._unload_nag_dismissed is True and mgr._held_reminder_resend is False


# --- Apply announces a fix it cleared and then did not write --------------------------------

async def test_an_apply_that_clears_then_refuses_still_announces_it(hass: HomeAssistant) -> None:
    """A cycle stored while Apply saved the clear: the fix left the list, no setting
    was written (cycles_changed), and the sensor (no polling) kept showing it."""
    from typing import Any

    from custom_components.ha_washdata import ws_api
    from custom_components.ha_washdata.const import CONF_START_THRESHOLD_W, CONF_STOP_THRESHOLD_W

    from tests.test_audit_settings_515_threshold_pair import WM, _entry

    entry = _entry(hass, {CONF_START_THRESHOLD_W: 2.3, CONF_STOP_THRESHOLD_W: 1.8})
    suggestions = {
        CONF_STOP_THRESHOLD_W: {"value": 6.0, "owner": "standby_floor"},
        CONF_START_THRESHOLD_W: {"value": 7.5, "cascade": True},
    }
    manager = MagicMock()
    manager.device_type = WM
    manager.profile_store.get_suggestions.return_value = suggestions
    manager.profile_store.get_locked_suggestions.return_value = []
    manager.profile_store.clear_suggestions = AsyncMock()
    engine = manager.learning_manager.suggestion_engine.for_job.return_value
    engine.generate_standby_floor_suggestions.return_value = {
        k: v for k, v in suggestions.items() if not v.get("cascade")
    }
    engine._with_cascades.side_effect = lambda _proposed: dict(suggestions)

    async def _keep_all(_hass: Any, _mgr: Any, _visible: Any, _updates: dict) -> list[str]:
        return []

    connection = MagicMock()
    with patch.object(ws_api, "_get_manager", return_value=manager), patch.object(
        ws_api, "_record_option_changes", AsyncMock()
    ), patch.object(ws_api, "_drop_unsafe_end_gate_updates", _keep_all), patch.object(
        ws_api, "_end_gate_evidence", return_value=("before",)
    ), patch.object(ws_api, "end_gate_evidence_token", return_value=("after",)):
        await ws_api.ws_apply_suggestions.__wrapped__(
            hass, connection,
            {"id": 1, "entry_id": entry.entry_id,
             "keys": [CONF_STOP_THRESHOLD_W, CONF_START_THRESHOLD_W]},
        )
    assert connection.send_error.call_args.args[1] == "cycles_changed"
    manager.profile_store.clear_suggestions.assert_awaited()
    manager.notify_update.assert_called_once()


# --- The review pass takes the final match's length when the profile has none ---------------

def test_the_review_length_falls_back_to_the_final_match() -> None:
    """An imported envelope with no usable avg_duration: the complete-cycle match
    still had an expected length, and the review pass read the cycle as unmatched."""
    import types

    from custom_components.ha_washdata.learning import review_expected_duration

    profiles = {"Imported": {"avg_duration": None}}
    final = types.SimpleNamespace(best_profile="Imported", expected_duration=1800.0)
    assert review_expected_duration("Imported", "detecting...", None, profiles, final) == 1800.0
    other = types.SimpleNamespace(best_profile="Eco", expected_duration=1800.0)
    assert review_expected_duration("Imported", "detecting...", None, profiles, other) is None
    # A profile average still comes first.
    assert review_expected_duration(
        "Imported", "x", None, {"Imported": {"avg_duration": 3000.0}}, final
    ) == 3000.0


# --- devtools ---------------------------------------------------------------------------------

def _closed_loop():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))
    import closed_loop_eval  # noqa: PLC0415

    return closed_loop_eval


def test_closed_loop_fails_when_no_requested_arm_completed(tmp_path) -> None:
    cl = _closed_loop()
    failed = {"devices": [{"path": "a.json", "dev": "washing_machine", "seeds": 1,
                           "arms": {"shipped": [{"ok": True, "ok50": True, "lab": None,
                                                 "q": False, "ans": False,
                                                 "live_error": True}]}}]}
    with patch.object(cl, "run", return_value=failed):
        assert cl.main(["--arms", "shipped", "--live-commit", "--json",
                        str(tmp_path / "o.json")]) == 1
    assert (tmp_path / "o.json").exists()  # the failed row is kept
    done = {"devices": [{**failed["devices"][0],
                         "arms": {"shipped": [{"ok": True, "ok50": True, "lab": None,
                                               "q": False, "ans": False}]}}]}
    with patch.object(cl, "run", return_value=done):
        assert cl.main(["--arms", "shipped"]) == 0


def test_relabel_records_the_stop_its_finish_was_judged_at() -> None:
    """A legacy row recorded under 5 W, relabelled as a trusted Finish under 2 W:
    the copy kept 5 W, which the idle-evidence reader prefers."""
    from tests.test_suggestion_loop_eval import _hand_end, loop

    c = {**_hand_end(10, "m"), "finish_stop_threshold_w": 5.0}
    out, n = loop.relabel_hand_ends([c], 2.0, 180.0, "quiet")
    assert n == 1 and out[0]["finish_stop_threshold_w"] == 2.0


def test_per_appliance_rejudges_truth_without_the_dropped_duplicates(capsys) -> None:
    """The only later same-programme end came from a duplicate export: the kept
    silent run stayed flagged after the duplicate was dropped, so it left the lag."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))
    import end_gate_eval  # noqa: PLC0415

    dup = end_gate_eval.DUPLICATE_EXPORT_KEYS[0]
    base = {"device_type": "dishwasher", "label": "ECO", "detected": True,
            "detected_count": 1, "active_span_s": 7100.0, "prog_span_s": 7100.0,
            "final_duration_s": 7200.0, "matched_profile": None, "confidence": None}
    rows = [
        {**base, "export": "cycle_data/x.json", "id": "silent", "prog_end_s": 7200.0,
         "active_end_s": 7200.0, "trace_end_s": 14100.0, "end_offset_s": 7400.0,
         "first_end_s": 7400.0},
        {**base, "export": f"cycle_data/{dup}.json", "id": "pumped", "prog_end_s": 14100.0,
         "active_end_s": 14100.0, "trace_end_s": 14100.0, "end_offset_s": 14300.0,
         "first_end_s": 14300.0},
    ]
    aliases = {"x.json": "A", dup: "A"}
    with patch.object(end_gate_eval, "_appliance_aliases", return_value=aliases):
        assert end_gate_eval._mark_truth_uncertain(rows, aliases) == 1  # noqa: SLF001
        end_gate_eval._print_per_appliance(rows)  # noqa: SLF001
    out = capsys.readouterr().out
    assert "0 rows with uncertain dishwasher truth" in out
    assert rows[0]["truth_uncertain"] is True  # the pooled rows keep their own verdict


def test_template_notice_does_not_claim_a_close_that_has_not_happened() -> None:
    """The notice is posted before the close; a failed close was retried later,
    so the notice must not say the issue has already been closed."""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1]
            / ".github/workflows/issue_validator.yml").read_text(encoding="utf-8")
    assert "has been closed automatically" not in text
    # Not even "is being closed": the notice precedes a close that may fail
    # and be retried, so it states the rule only (PR #558 review).
    assert "is being closed automatically" not in text
    assert "Issues opened that way are closed automatically." in text
