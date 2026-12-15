"""PR #558 review, round 25: the findings, each reproduced."""
# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import asyncio

from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import entity_registry as er

from custom_components.ha_washdata import options_predate_unload_switch
from custom_components.ha_washdata.const import DOMAIN

from tests.test_audit_store_import_hygiene import _trace, store  # noqa: F401
from tests.test_import_selective import _cyc
from tests.test_item_753_cancel import _running, _tick


def _buttons(hass: HomeAssistant, entry):
    reg = er.async_get(hass)
    comp = hass.data["entity_components"]["button"]
    finish = comp.get_entity(reg.async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end"))
    cancel = comp.get_entity(reg.async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_cancel_cycle"))
    return finish, cancel


# --- Finish wins one press, not the whole automation ------------------------------------------

async def test_a_later_cancel_in_the_same_automation_still_cancels(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """An automation's actions share one context: Finish, wait for the next run,
    then Cancel. The Cancel stood down because Finish had once used that context."""
    entry, manager, _ = await _running(hass, setup_washdata_entry, freezer)
    finish, cancel = _buttons(hass, entry)
    ctx = Context()
    finish.async_set_context(ctx)
    await finish.async_press()
    await hass.async_block_till_done()
    runs = len(manager.profile_store.get_past_cycles())
    for _ in range(40):  # the next run
        await _tick(hass, freezer, 300.0)
    cancel.async_set_context(ctx)
    await cancel.async_press()
    await hass.async_block_till_done()
    stored = manager.profile_store.get_past_cycles()
    assert len(stored) == runs + 1 and stored[-1]["termination_reason"] == "user_cancel"


async def test_finish_ordered_first_in_one_press_still_wins(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    entry, manager, _ = await _running(hass, setup_washdata_entry, freezer)
    finish, cancel = _buttons(hass, entry)
    ctx = Context()
    for button in (finish, cancel):
        button.async_set_context(ctx)
    await asyncio.gather(finish.async_press(), cancel.async_press())
    await hass.async_block_till_done()
    stored = manager.profile_store.get_past_cycles()
    assert len(stored) == 1 and stored[-1]["termination_reason"] != "user_cancel"


# --- A malformed options_version marker is legacy, not a crash --------------------------------

def test_an_object_valued_options_version_counts_as_legacy() -> None:
    """``{}[:2]`` raises KeyError since Python 3.12 (slices are hashable)."""
    assert options_predate_unload_switch({}) is True
    assert options_predate_unload_switch({"a": 1}) is True
    assert options_predate_unload_switch("3.17") is True
    assert options_predate_unload_switch([3, 17]) is False
    assert options_predate_unload_switch([3, 16]) is True


# --- A standby-band end does not claim it waited out the Off Delay ----------------------------

def test_a_standby_band_end_gets_no_low_power_timeout_alert() -> None:
    from custom_components.ha_washdata.playground import _timeout_alert  # noqa: PLC0415

    matched = {"matched_profile": "Cotton"}
    assert _timeout_alert({**matched, "end_gate": "standby_band"}, 600) is None
    assert _timeout_alert({**matched, "end_gate": "standby_band_loose"}, 600) is None
    quiet = _timeout_alert({**matched, "end_gate": "quiet_wait"}, 600)
    assert quiet is not None and "10 min off-delay" in quiet["detail"]
    assert _timeout_alert({**matched, "end_gate": None}, 600) is not None  # stored before end_gate
    assert _timeout_alert({"matched_profile": None}, 600)["severity"] == "warn"


# --- An overflowing optional sampling interval is dropped, the trace kept ---------------------

async def test_an_overflowing_sampling_interval_is_ignored_on_reference_import(store) -> None:  # noqa: F811
    cid = await store.add_reference_cycle("Cotton", _trace(2000), {"sampling_interval": 10**400})
    assert cid
    stored = store.find_stored_cycle(cid)
    assert stored is not None and "sampling_interval" not in stored


# --- A Boolean is not a programme length ------------------------------------------------------

def test_a_boolean_length_is_no_length() -> None:
    from custom_components.ha_washdata import match_rules  # noqa: PLC0415

    assert match_rules.profile_duration(True) is None
    assert match_rules.profile_duration(False) is None
    assert match_rules.profile_duration(1200) == 1200.0
    assert match_rules.entered_length({"set_duration": True}) is None
    assert match_rules.entered_length({"avg_duration": True}) is None
    assert match_rules.entered_length({"set_duration": True, "avg_duration": 900}) == 900.0


# --- The switch event's programme time leaves out user pauses ---------------------------------

def test_the_switch_programme_time_leaves_out_user_pauses() -> None:
    """A switch at 800 s after a finished 300 s user pause is at 500 s of programme."""
    from datetime import datetime, timedelta, timezone  # noqa: PLC0415

    from custom_components.ha_washdata.playground import _switch_programme_s  # noqa: PLC0415
    from tests.test_issue_541_shape_clock_user_pause import _detector  # noqa: PLC0415

    t0 = datetime(2026, 9, 1, 10, 0, tzinfo=timezone.utc)
    det = _detector()
    det._current_cycle_start = t0  # noqa: SLF001
    now = t0 + timedelta(seconds=800)
    assert _switch_programme_s(det, now, 0.0) == 800.0
    det._user_pause_spans = [(300.0, 300.0)]  # noqa: SLF001
    assert _switch_programme_s(det, now, 0.0) == 500.0
    det._user_pause_spans = []  # noqa: SLF001
    det.set_user_paused(True, t0 + timedelta(seconds=700))  # still paused at the switch
    assert _switch_programme_s(det, now, 0.0) == 700.0
    det2 = _detector()  # no cycle open: the replay offset stands in
    assert _switch_programme_s(det2, now, 42.0) == 42.0


# --- One phone named two ways is one phone ----------------------------------------------------

async def test_a_card_to_the_same_phone_by_its_bare_name_replaced_the_start_card(
    hass: HomeAssistant, freezer
) -> None:
    """Live as ``notify.mobile_app_phone``, Finish as ``mobile_app_phone``: one
    phone. The pre-completion card replaced its start card, yet the handover still
    cleared the tag, removing the pre-completion card."""
    from tests.real_manager import boot, feed, make_entry  # noqa: PLC0415
    from tests.test_issue_553_start_card_cleared import (  # noqa: PLC0415
        _lifecycle,
        _record,
        _until_start_card,
    )

    calls = _record(hass)
    mgr = await boot(hass, make_entry(hass, {
        "notify_live_services": ["notify.mobile_app_phone"],
        "notify_finish_services": ["mobile_app_phone"],
    }))
    await feed(hass, freezer, 500, 900)
    await feed(hass, freezer, 0, 300)
    await mgr.profile_store.create_profile("Cotton", mgr.profile_store.get_past_cycles()[-1]["id"])
    calls.clear()
    tag = mgr._lifecycle_tag  # noqa: SLF001
    await _until_start_card(hass, freezer, calls, tag)
    assert mgr._lifecycle_handover_pending is True  # noqa: SLF001
    mgr._dispatch_notification(  # noqa: SLF001
        "Washer: Less than 5 minutes remaining.",
        event_type="pre_complete",
        extra_vars={"tag": tag, "minutes_left": 5, "minutes": 5},
    )
    await hass.async_block_till_done()
    await feed(hass, freezer, 500, 300)
    assert not _lifecycle(calls, tag)[1], "the pre-completion card was cleared"


# --- A restored held reminder waits for the door, as arrivals do ------------------------------

async def test_a_restored_held_reminder_waits_for_the_door(hass: HomeAssistant) -> None:
    """Unloaded while HA was down, door sensor still unavailable at startup: the
    first expiry tick resent the held reminder before the door could report."""
    from datetime import timedelta  # noqa: PLC0415

    from homeassistant.util import dt as dt_util  # noqa: PLC0415

    from tests.test_item_752_standalone_unload_reminder import (  # noqa: PLC0415
        _enter_clean,
        _make,
        _reminders,
    )

    hass.states.async_set("binary_sensor.door", "unavailable")
    mgr = _make(hass, door="binary_sensor.door", delay_min=5, repeat=True, reset_s=86400)
    _enter_clean(mgr)
    mgr._notified_clean_laundry = True  # noqa: SLF001
    record = {**mgr._clean_state_record(), "notified": True, "held": True}  # noqa: SLF001
    mgr._is_clean_state = False  # noqa: SLF001
    assert mgr._apply_clean_record(record)  # noqa: SLF001
    await hass.async_block_till_done()
    assert mgr._held_reminder_resend is True  # noqa: SLF001
    assert mgr._clean_door_recheck_pending is True  # noqa: SLF001
    now = dt_util.utcnow()
    await mgr._handle_state_expiry(now)  # noqa: SLF001
    assert _reminders(mgr) == 0, "resent before the door reported"
    await mgr._handle_state_expiry(now + timedelta(seconds=601))  # noqa: SLF001
    assert _reminders(mgr) == 1, "the wait is bounded: it goes out once the door stays silent"


async def test_a_cleared_clean_state_drops_the_restored_door_wait(hass: HomeAssistant) -> None:
    """The restored load's door wait outlived it: the next load's arrival waited
    for a door check that belonged to the last one."""
    from tests.test_item_752_standalone_unload_reminder import _make  # noqa: PLC0415

    mgr = _make(hass, door="binary_sensor.door", delay_min=5)
    calls: list[int] = []
    mgr._clean_door_recheck_pending = True  # noqa: SLF001
    mgr._remove_clean_door_recheck = lambda: calls.append(1)  # noqa: SLF001
    mgr._reset_unload_nag_tracking()  # noqa: SLF001
    assert mgr._clean_door_recheck_pending is False  # noqa: SLF001
    assert mgr._remove_clean_door_recheck is None and calls == [1]  # noqa: SLF001



# --- A length copied from a run is not a length entered ---------------------------------------

async def test_a_length_seeded_from_a_cancelled_run_is_not_entered(store) -> None:  # noqa: F811
    """Eco made from a 1000 s Cancel, then unlabelled: the Cancel shapes no
    envelope, so the copied 1000 s read as the length entered with the program, and
    labelling a 300 s run stored it as the length set by hand."""
    from unittest.mock import AsyncMock  # noqa: PLC0415

    from custom_components.ha_washdata import match_rules  # noqa: PLC0415

    cancel = {**_cyc("c", None, 2000, dur=1000), "status": "interrupted",
              "termination_reason": "user_cancel"}
    store._data["past_cycles"] = [cancel]  # noqa: SLF001
    for name in ("async_enforce_retention", "async_save", "async_smart_process_history"):
        setattr(store, name, AsyncMock())
    await store.create_profile("Eco", "c")
    await store.assign_profile_to_cycle("c", None)
    assert match_rules.entered_length(store.get_profiles()["Eco"]) is None
    store._data["past_cycles"].append(_cyc("d", None, 2000, dur=300))  # noqa: SLF001
    await store.assign_profile_to_cycle("d", "Eco")
    assert "set_duration" not in store.get_profiles()["Eco"]


async def test_a_length_entered_by_hand_still_counts(store) -> None:  # noqa: F811
    from custom_components.ha_washdata import match_rules  # noqa: PLC0415

    await store.create_profile_standalone("Eco", avg_duration=1200)
    assert match_rules.entered_length(store.get_profiles()["Eco"]) == 1200.0


async def test_a_standalone_program_from_a_cancelled_run_is_not_entered(store) -> None:  # noqa: F811
    from unittest.mock import AsyncMock  # noqa: PLC0415

    from custom_components.ha_washdata import match_rules  # noqa: PLC0415

    cancel = {**_cyc("c", None, 2000, dur=1000), "status": "interrupted",
              "termination_reason": "user_cancel"}
    store._data["past_cycles"] = [cancel]  # noqa: SLF001
    for name in ("async_enforce_retention", "async_save", "async_smart_process_history"):
        setattr(store, name, AsyncMock())
    await store.create_profile_standalone("Eco", reference_cycle_id="c")
    await store.assign_profile_to_cycle("c", None)
    assert match_rules.entered_length(store.get_profiles()["Eco"]) is None


# --- The promotion's programme length respects the Real-cycles evidence setting ---------------

async def test_excluded_real_cycles_give_no_promotion_length(store) -> None:  # noqa: F811
    """Real cycles excluded, Eco set to 300 s, an older completed 900 s run: the
    promotion read 900 s from past_cycles before the entered length."""
    from custom_components.ha_washdata import match_rules  # noqa: PLC0415
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        EVIDENCE_REFERENCE_CYCLES,
    )

    store._data["profiles"]["Eco"] = {"avg_duration": 300.0, "set_duration": 300.0}  # noqa: SLF001
    store._data["past_cycles"] = [_cyc("old", "Eco", 2000, dur=900)]  # noqa: SLF001
    assert match_rules.programme_length_s(store, "Eco", store.get_profiles()) == 900.0
    store.evidence_sources = [EVIDENCE_REFERENCE_CYCLES]
    assert match_rules.programme_length_s(store, "Eco", store.get_profiles()) == 300.0
    # The underrun display keeps the observed history.
    assert store.get_profile_median_duration("Eco", min_count=1) == 900.0


# --- A completed trusted Finish the clean filter rejects still reaches the pause check ---------

def test_a_completed_finish_out_of_the_clean_set_is_a_stopped_trace() -> None:
    """A trusted Finish stored completed whose trace starts at working power: the
    clean filter rejects it, and the interrupted-only check dropped it too."""
    from custom_components.ha_washdata.suggestion_engine import (  # noqa: PLC0415
        _cut_stopped_traces,
        select_clean_cycles,
    )
    from tests.test_item_753_learning import FINISH, STOP_W, _cycle, _trace  # noqa: PLC0415

    hot = _cycle(FINISH, power_data=[[0.0, 400.0]] + _trace(0.0)[1:])  # starts working
    done = {**_cycle(FINISH), "id": "c-done"}
    clean, _ = select_clean_cycles([hot, done], stop_threshold_w=STOP_W)
    assert clean == [done]
    traces = _cut_stopped_traces([hot, done], 4.0, clean=clean)
    assert len(traces) == 1  # the rejected one, once; the clean one is read as clean
    assert _cut_stopped_traces([hot, done], 4.0) == []  # the end-gate evidence has both


# --- The sidebar choice: a failed save is not kept, a stale form restores nothing -------------

async def test_a_failed_sidebar_save_keeps_the_previous_choice(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    from unittest.mock import patch  # noqa: PLC0415

    from custom_components.ha_washdata import ws_api  # noqa: PLC0415

    await setup_washdata_entry()
    assert ws_api.panel_in_sidebar(hass) is True
    with patch.object(ws_api, "_save_panel_data", side_effect=OSError("disk full")):
        assert await ws_api.async_set_panel_in_sidebar(hass, False) is False
    assert ws_api.panel_in_sidebar(hass) is True  # a later unrelated save cannot persist it


async def test_an_older_form_left_unchanged_does_not_restore_the_sidebar(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    """Two appliance forms open while the panel shows: hidden from the first, then
    only Min Power changed in the second, whose default True brought it back."""
    from homeassistant.data_entry_flow import FlowResultType  # noqa: PLC0415

    from custom_components.ha_washdata.ws_api import panel_in_sidebar  # noqa: PLC0415
    from tests.test_issue_547_sidebar_toggle import _panel  # noqa: PLC0415

    first = await setup_washdata_entry("Washer", power_sensor="sensor.washer_power")
    second = await setup_washdata_entry("Dryer", power_sensor="sensor.dryer_power")
    forms = []
    for entry in (first, second):
        result = await hass.config_entries.options.async_init(entry.entry_id)
        defaults = {
            k.schema: (k.default() if callable(k.default) else k.default)
            for k in result["data_schema"].schema if hasattr(k, "default")
        }
        forms.append((result["flow_id"], defaults))
    (fid_a, def_a), (fid_b, def_b) = forms
    res = await hass.config_entries.options.async_configure(fid_a, {**def_a, "show_in_sidebar": False})
    assert res["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    res = await hass.config_entries.options.async_configure(fid_b, {**def_b, "min_power": 3.0})
    assert res["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    assert panel_in_sidebar(hass) is False
    assert _panel(hass).sidebar_title is None


# --- The sweep reads a notice posted while it ran -------------------------------------------

def test_the_sweep_posts_no_second_notice_an_opened_run_just_posted() -> None:
    """The opened-event run posted its notice after the sweep's first comment read:
    the fresh read had it, yet the sweep still posted a second one."""
    from tests.test_item_766_template_gates import (  # noqa: PLC0415
        FREE_FORM_521,
        GATE,
        MARKER,
        _issue,
        _run,
    )

    out = _run(*GATE, [_issue(720, FREE_FORM_521, before_get={
        "comments": [{"id": 9001, "body": MARKER + " posted by the opened run",
                      "user": {"login": "github-actions[bot]", "type": "Bot"},
                      "author_association": "NONE", "created_at": "2026-12-10T00:00:00Z"}],
    })])
    assert not [w for w in out["writes"] if w["op"] == "createComment"], out["writes"]
    assert out["items"]["720"]["state"] == "closed"


# --- The relabel arm's quiet test leaves out the time HA was down -----------------------------

def test_relabel_quiet_leaves_out_a_restart_gap() -> None:
    """Quiet rows from 1800 s to 2100 s, HA down 1830-2070 s: 60 s observed, under
    the 180 s Off Delay, yet the arm counted 300 s and recorded a trusted Finish."""
    from tests.test_suggestion_loop_eval import _hand_end, loop  # noqa: PLC0415

    gap = {"start_ts": "2026-05-01T08:30:30+00:00", "end_ts": "2026-05-01T08:34:30+00:00",
           "gap_seconds": 240.0}
    c = {**_hand_end(6, "g"), "restart_gaps": [gap]}
    out, n = loop.relabel_hand_ends([c], 2.0, 180.0, "quiet")
    assert n == 0 and out[0] is c
    plain = _hand_end(6, "p")  # the same quiet with no outage still qualifies
    assert loop.relabel_hand_ends([plain], 2.0, 180.0, "quiet")[1] == 1


# --- The relabel gate refuses a result with no completion evidence ---------------------------

def test_the_relabel_gate_refuses_a_result_without_kept() -> None:
    """An older baseline had no ``kept``: read as an empty set, a completion the arm
    lost passed the gate."""
    from tests.test_suggestion_loop_eval import loop  # noqa: PLC0415

    def res(**extra) -> dict:
        return {"device": "d", "device_type": "washing_machine", "relabelled": 1,
                "erased": [], "rounds": [{"applied": {}, "standby_advisory": False}],
                "relabel": "quiet", "promote": True, "inputs": {"source": "x", "code": "c"}, **extra}

    assert loop.compare_relabel([res(kept=["a"], relabel=None)], [res(kept=["a"])]) == []
    bad = loop.compare_relabel([res(relabel=None)], [res(kept=[])])
    assert bad and "kept" in bad[0]
    assert loop.compare_relabel([res(kept=["a"], relabel=None)], [res()])


# --- An imported time grid longer than any build makes is not read ----------------------------

def test_a_grid_longer_than_any_build_is_not_read() -> None:
    """A hand-made import with 100,000 knots reached the phase scan unchanged, its
    temporaries sized by knots times window readings on every estimate."""
    import logging  # noqa: PLC0415

    from custom_components.ha_washdata import progress  # noqa: PLC0415
    from custom_components.ha_washdata.const import MAX_ALIGN_GRID_POINTS  # noqa: PLC0415

    def env(n: int) -> dict:
        return {"avg": [100.0] * n, "min": [0.0] * n, "max": [300.0] * n,
                "time_grid": [float(i) for i in range(n)], "target_duration": float(n - 1)}

    log = logging.getLogger(__name__)
    assert progress._parse_phase_envelope(env(MAX_ALIGN_GRID_POINTS), "P", log) is not None  # noqa: SLF001
    assert progress._parse_phase_envelope(env(MAX_ALIGN_GRID_POINTS + 1), "P", log) is None  # noqa: SLF001
