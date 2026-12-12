# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PR #558 review round 31: one reproducer per fixed finding."""
from __future__ import annotations

import sys
from pathlib import Path

_DEVTOOLS = str(Path(__file__).resolve().parent.parent / "devtools")


def _rowdiff():
    if _DEVTOOLS not in sys.path:
        sys.path.insert(0, _DEVTOOLS)
    import end_gate_rowdiff as rd  # noqa: PLC0415

    return rd


# --- Row diff: a cycle that stops being detected is detection lost, not a new early end ---------

def test_a_run_no_longer_detected_is_detection_lost() -> None:
    """An undetected row counts as early in ``_prog_early``, so the early branch
    claimed it first and reported a false "done" that never happened."""
    rd = _rowdiff()
    row = {"detected": True, "first_end_s": 1100.0, "end_offset_s": 1100.0,
           "final_duration_s": 1100.0, "detected_count": 1, "termination_reason": "timeout",
           "finish_reasons": ["timeout"], "finishes_s": [1100.0], "active_span_s": 1100.0,
           "device_type": "washing_machine", "matched_profile": None, "confidence": None,
           "prog_end_s": 1100.0}
    lost = {**row, "detected": False, "first_end_s": None, "end_offset_s": None,
            "detected_count": 0, "finishes_s": [], "finish_reasons": []}
    assert rd.verdict(row, lost) == "detection lost"
    early = {**row, "first_end_s": 900.0, "end_offset_s": 900.0, "finishes_s": [900.0]}
    assert rd.verdict(row, early) == "new early"


# --- Progress: one bad tail_ref no longer discards every profile's tail evidence ---------------

def test_a_bad_tail_ref_is_skipped_not_fatal() -> None:
    """A profiles-only import kept ``tails5: "bad"``; the int() raised inside the
    loop and the outer guard returned None for the whole device."""
    from custom_components.ha_washdata import progress  # noqa: PLC0415
    from tests.test_issue_541_anticrease_tail_shape import _ref, _Store  # noqa: PLC0415

    good = {"A": _ref(8, 8, 1700.0, (8, 1700.0), 8, 8), "B": _ref(5, 5, 1600.0, (5, 1600.0), 5, 4)}
    assert progress.anticrease_tail_evidence(_Store(good), "washing_machine") == (True, True)
    bad = {**good, "C": {**_ref(6, 6, 1500.0, (6, 1500.0)), "tails5": "bad"}}
    assert progress.anticrease_tail_evidence(_Store(bad), "washing_machine") == (True, True)
    worse = {**good, "D": {**_ref(6, 6, 1500.0, (6, 1500.0)), "n": "x", "hr_with_tail": "y"}}
    assert progress.anticrease_tail_evidence(_Store(worse), "washing_machine") == (True, True)


# --- Suggestions: Cancels do not pull the standby correction's peak check down -----------------

def test_cancels_do_not_withhold_the_standby_correction() -> None:
    """The idle vote skipped Cancels; the working-band peak check took their low
    peaks in its median and withheld the Stop correction."""
    from custom_components.ha_washdata.const import TerminationReason  # noqa: PLC0415
    from tests.test_issue_458_force_stop_suggestions import _clean, _engine, _history  # noqa: PLC0415

    def _cancel(cid: str) -> dict:
        return {"id": cid, "status": "interrupted", "termination_reason": TerminationReason.USER_CANCEL,
                "duration": 120.0, "start_time": "2026-09-21T10:00:00+00:00",
                "power_data": [[0.0, 2.2], [30.0, 4.0], [60.0, 4.0], [120.0, 2.2]]}

    base = _history([_clean(f"c{i}") for i in range(6)])  # 6 clean, 8 force-stopped
    assert _engine(base).generate_standby_floor_suggestions()
    # Twelve Cancels before the last two stops: the last 8 cycles still vote
    # (Cancels say nothing), the last 20 peaks are mostly the Cancels' 4 W.
    with_cancels = base[:-2] + [_cancel(f"x{i}") for i in range(12)] + base[-2:]
    out = _engine(with_cancels).generate_standby_floor_suggestions()
    assert "stop_threshold_w" in out


# --- Profiles: an imported Cancel marked completed does not shape the programme ----------------

def test_an_imported_completed_cancel_does_not_shape_the_profile() -> None:
    """An import kept ``status: completed`` with ``termination_reason: user_cancel``;
    the envelope rebuild learned its partial trace and length."""
    from custom_components.ha_washdata.const import TerminationReason  # noqa: PLC0415
    from custom_components.ha_washdata.profile_store import shapes_profile  # noqa: PLC0415

    run = {"profile_name": "Eco", "status": "completed", "duration": 900.0}
    assert shapes_profile(run, "Eco")
    assert shapes_profile({**run, "termination_reason": TerminationReason.USER_FINISH}, "Eco")
    assert not shapes_profile({**run, "termination_reason": TerminationReason.USER_CANCEL}, "Eco")


# --- Pause: a pause pressed on the ended run does not carry into the next probe ----------------

async def test_a_pause_from_before_the_probe_started_is_cleared_at_the_close(
    hass, setup_washdata_entry
) -> None:
    """A Finish backdates A's end to its last activity, so a pause pressed on A
    after that activity (and before probe B opened) passed ``pause >= ended_at``
    and B showed as paused. The probe owns only a pause from after its own start."""
    from datetime import timedelta  # noqa: PLC0415

    from homeassistant.util import dt as dt_util  # noqa: PLC0415

    from custom_components.ha_washdata.const import DOMAIN, STATE_STARTING  # noqa: PLC0415

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    now = dt_util.utcnow()
    manager.detector.process_reading(250.0, now)
    assert manager.detector.state == STATE_STARTING
    ended_at = now - timedelta(minutes=10)  # A's backdated end
    manager._is_user_paused = True  # noqa: SLF001
    manager._user_pause_start = now - timedelta(minutes=5)  # noqa: SLF001 - on A, before B
    await manager._async_close_cycle_end(None, ended_at=ended_at)  # noqa: SLF001
    assert manager.is_user_paused is False


# --- Promotion: a promoted run is no completed evidence for the next promotion -----------------

from tests.test_import_selective import mock_hass, store  # noqa: E402,F401


def test_a_promoted_run_does_not_lower_the_programme_length(store) -> None:  # noqa: F811
    """A 560 s timeout promoted against a stated 1000 s length then read as the
    programme's completed median, so a 310 s run (31% of 1000) qualified next."""
    from custom_components.ha_washdata import match_rules  # noqa: PLC0415

    promoted = {"id": "p1", "profile_name": "Eco", "status": "completed", "duration": 560.0,
                "termination_reason": "timeout", "status_promoted": "cycle_end",
                "start_time": "2026-12-01T10:00:00+00:00"}
    store._data["past_cycles"] = [promoted]  # noqa: SLF001
    profiles = {"Eco": {"set_duration": 1000.0}}
    assert match_rules.programme_length_s(store, "Eco", profiles) == 1000.0
    finished = {**promoted, "id": "f1", "duration": 980.0}
    finished.pop("status_promoted")
    store._data["past_cycles"] = [promoted, finished]  # noqa: SLF001
    assert match_rules.programme_length_s(store, "Eco", profiles) == 980.0


# --- Import: a Replace of real history re-points the samples it removed ------------------------

import pytest  # noqa: E402


@pytest.mark.asyncio
async def test_a_replace_of_real_history_keeps_a_programme_whose_sample_went(store) -> None:  # noqa: F811
    """Replacing real history with a backup whose Eco row was skipped (legacy
    duration 0) left Eco's sample on a removed cycle; Eco was in no repair set, so
    the next orphan cleanup deleted the programme."""
    from tests.test_import_selective import _cyc, _payload  # noqa: PLC0415

    store._data["profiles"]["Eco"] = {"avg_duration": 3600, "sample_cycle_id": "old_eco"}  # noqa: SLF001
    store._data["profiles"]["Cotton"] = {"avg_duration": 3600, "sample_cycle_id": "old_cot"}  # noqa: SLF001
    store._data["past_cycles"] = [_cyc("old_eco", "Eco", 900), _cyc("old_cot", "Cotton", 1200)]  # noqa: SLF001
    bad_eco = {**_cyc("new_eco", "Eco", 900), "duration": 0}
    payload = _payload(past=[bad_eco, _cyc("new_cot", "Cotton", 1200)])
    await store.async_import_data_selective(
        payload, selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine")
    sid = store.get_profiles()["Eco"].get("sample_cycle_id")
    assert sid is None or store.find_stored_cycle(sid)[0] is not None
    store.cleanup_orphaned_profiles()
    assert "Eco" in store.get_profiles()



# --- Finish: a second press on a run that already finished reports no change ------------------

@pytest.mark.parametrize("state", ["finished", "interrupted", "force_stopped"])
async def test_finish_after_the_run_ended_reports_no_change(hass, setup_washdata_entry, state) -> None:
    """The detector had cleared its cycle start, so ``user_stop`` only reset it,
    yet the manager answered True and the panel said "Cycle finished"."""
    from custom_components.ha_washdata.const import DOMAIN  # noqa: PLC0415

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    det = manager.detector
    det._state = state  # noqa: SLF001
    det._current_cycle_start = None  # noqa: SLF001
    assert await manager.async_terminate_cycle() is False
    assert det.state == state


# --- Cancel: an unreadable sensor keeps the restart lockout ------------------------------------

async def test_cancel_with_the_sensor_unavailable_keeps_the_restart_lockout(
    hass, setup_washdata_entry
) -> None:
    """The last reading was low and the sensor then went unavailable: Cancel read
    the stale low as idle and skipped the lockout, so the same run restarted as a
    new cycle when the sensor came back at 300 W."""
    from homeassistant.util import dt as dt_util  # noqa: PLC0415

    from custom_components.ha_washdata.const import DOMAIN, STATE_RUNNING  # noqa: PLC0415

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    det = manager.detector
    now = dt_util.utcnow()
    det._state = STATE_RUNNING  # noqa: SLF001
    det._current_cycle_start = now  # noqa: SLF001
    det._power_readings = [(now, 400.0), (now, 0.5)]  # noqa: SLF001
    hass.states.async_set(manager.power_sensor_entity_id, "unavailable")
    assert await manager.async_cancel_cycle() is True
    assert det._ignore_power_until_idle is True  # noqa: SLF001


# --- Unload reminder: a requeued held resend keeps the phones it skips across a restart ---------

async def test_a_requeued_held_resend_keeps_its_skipped_phones_across_a_restart(
    hass, setup_washdata_entry, freezer,
) -> None:
    """The resend went into the presence queue skipping the phone an arrival had
    reached, and the exclusions were cleared; the Clean record then restored the
    resend with none, so that phone got the same reminder twice."""
    from custom_components.ha_washdata.const import CONF_NOTIFY_UNLOAD_REPEAT, NOTIFY_EVENT_CLEAN  # noqa: PLC0415
    from tests.test_item_752_unloaded_action import _reminded  # noqa: PLC0415

    _entry, manager, _ = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_UNLOAD_REPEAT: True}
    )
    manager._held_reminder_resend = False  # noqa: SLF001 - it went into the queue
    manager._held_resend_reached = set()  # noqa: SLF001
    manager._pending_notifications = [{  # noqa: SLF001
        "message": "m", "event_type": NOTIFY_EVENT_CLEAN, "extra_vars": {},
        "skip_services": ["notify.mobile_app_ben"],
    }]
    record = manager._clean_state_record()  # noqa: SLF001
    assert record["held"] is True
    assert record["held_reached"] == ["notify.mobile_app_ben"]
    manager._pending_notifications = []  # noqa: SLF001 - the queue does not keep it
    assert manager._apply_clean_record(record)  # noqa: SLF001
    assert manager._held_reminder_resend is True  # noqa: SLF001
    assert manager._held_resend_reached == {"notify.mobile_app_ben"}  # noqa: SLF001


# --- Playground: the discard reasons reach the panel as codes it translates --------------------

def test_the_discarded_alert_carries_its_reason_codes() -> None:
    """``{reasons}`` was the raw code list (``pump_out``), shown verbatim inside an
    otherwise translated sentence."""
    from custom_components.ha_washdata import ghost_rules, playground  # noqa: PLC0415
    from custom_components.ha_washdata.const import DEVICE_TYPE_DISHWASHER  # noqa: PLC0415
    from custom_components.ha_washdata.detector_config import build_detector_config  # noqa: PLC0415
    from tests.test_item568_playground_ghosts import OPTIONS_487, T0  # noqa: PLC0415

    cfg = build_detector_config(OPTIONS_487, {}, DEVICE_TYPE_DISHWASHER)
    sim = playground._DetailSim(  # noqa: SLF001
        {"id": "r31", "start_time": T0.isoformat(), "power_data": [[0.0, 0.5], [30.0, 0.5]]},
        cfg, None, None, OPTIONS_487, None,
    )
    sim.captured.append({"duration": 30.0, "status": "completed"})
    sim.discarded.extend([ghost_rules.DISCARD_PUMP_OUT, ghost_rules.DISCARD_GHOST])
    alert = next(a for a in sim.finalize()["alerts"] if a["code"] == "discarded")
    assert alert["detail_params"]["reason_codes"] == ["ghost", "pump_out"]
    assert alert["detail"] == "Every end in the replay was discarded: ghost, pump-out."
