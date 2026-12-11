"""PR #558 review round 22."""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED
from homeassistant.core import CoreState, HomeAssistant

from custom_components.ha_washdata import blueprint_catalog, match_rules, playground
from custom_components.ha_washdata.const import (
    CONF_DOOR_SENSOR_ENTITY,
    STATE_CLEAN,
    STATE_ENDING,
    STATE_RUNNING,
    TerminationReason,
)
from custom_components.ha_washdata.profile_store import ProfileStore

from .test_import_selective import _cyc, _payload, mock_hass, store  # noqa: F401
from .test_item_725_promotion_length_completed_only import _run as _len_run
from .test_item_725_promotion_length_completed_only import _store as _len_store
from .test_item_746_store_share_marker import _setup as _share_setup
from .test_item_753_cancel import _running, _tick
from .test_item_753_finish import run  # noqa: F401
from .test_store_bridge import bridge  # noqa: F401
from .test_item_760_remind_at_home import (
    ANNA,
    _home_id,
    _move,
    _nags,
    _reminded,
    _restart,
    _tap,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
import end_gate_eval  # noqa: E402

from .test_suggestion_loop_eval import _hand_end  # noqa: E402
from .test_suggestion_loop_eval import loop as sle  # noqa: E402

DOOR = "binary_sensor.washer_door"


# --- Finish reads the sensor now -----------------------------------------------------

def test_a_finish_on_a_drawing_appliance_is_a_plain_hand_end(run) -> None:  # noqa: F811
    """A throttled report can leave the detector's last reading low while the
    appliance draws: the caller's live reading vetoes the trusted Finish."""
    r = run()
    r.feed(500.0, 3600.0)
    r.feed(0.0, 3600.0 + 120)
    end = r.press(3600.0 + 1800, drawing=True)
    assert end["termination_reason"] == TerminationReason.USER


async def test_finish_reads_the_power_sensor_before_trusting_the_quiet(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    _entry, manager, _calls = await _running(hass, setup_washdata_entry, freezer)
    for _ in range(8):  # 4 min under Stop
        await _tick(hass, freezer, 0.0)
    assert manager.detector.state in (STATE_RUNNING, STATE_ENDING)
    # The sampling throttle drops the report: only the sensor's state holds it.
    manager._sampling_interval = 1e6  # noqa: SLF001
    hass.states.async_set("sensor.washer_power", "300", {"unit_of_measurement": "W"})
    await hass.async_block_till_done()
    assert manager.detector._power_readings[-1][1] == 0.0  # noqa: SLF001
    await manager.async_terminate_cycle()
    await hass.async_block_till_done()
    assert manager.profile_store.get_past_cycles()[-1]["termination_reason"] == "user"


# --- Programme length ----------------------------------------------------------------

def test_a_length_set_by_hand_wins_over_runs_that_never_completed() -> None:
    store = _len_store({"Quick": {"avg_duration": 250.0, "set_duration": 900.0}}, [
        _len_run("a", 300.0, "interrupted"), _len_run("b", 320.0, "interrupted"),
    ])
    assert match_rules.programme_length_s(store, "Quick", store.get_profiles()) == 900.0


def test_with_no_length_set_the_natural_ends_still_set_it() -> None:
    store = _len_store({"Quick": {"avg_duration": 250.0}}, [
        _len_run("a", 300.0, "interrupted"), _len_run("b", 320.0, "interrupted"),
    ])
    assert match_rules.programme_length_s(store, "Quick", store.get_profiles()) == 310.0


# --- A Stop change keeps an envelope its rebuild cannot replace ---------------------------

async def test_a_stop_rebuild_that_builds_nothing_keeps_the_saved_envelope(store) -> None:  # noqa: F811
    from unittest.mock import AsyncMock  # pylint: disable=import-outside-toplevel

    from custom_components.ha_washdata.manager import WashDataManager

    store._data["profiles"]["Cotton"] = {"avg_duration": 3600.0}
    env = {"avg": [[0.0, 1.0], [10.0, 2.0]], "target_duration": 3600.0}
    store._data["envelopes"] = {"Cotton": env}

    async def _builds_nothing(name: str) -> bool:
        store._data["envelopes"].pop(name, None)
        return False

    store.async_rebuild_envelope = _builds_nothing  # type: ignore[method-assign]
    store.traced_evidence_profiles = lambda: {"Cotton"}  # type: ignore[method-assign]
    store.async_save = AsyncMock()  # type: ignore[method-assign]
    mgr = types.SimpleNamespace(profile_store=store)
    await WashDataManager._async_rebuild_envelopes_and_save(mgr, traced_only=True)  # type: ignore[arg-type]
    assert store.get_envelope("Cotton") == env
    # A full rebuild (the evidence changed) still drops it.
    store.async_rebuild_all_envelopes = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda: store._data["envelopes"].pop("Cotton", None)
    )
    await WashDataManager._async_rebuild_envelopes_and_save(mgr)  # type: ignore[arg-type]
    assert store.get_envelope("Cotton") is None


# --- Import ----------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["abc", float("nan"), -5.0, 0, "inf"])
async def test_a_real_history_row_with_no_usable_length_is_skipped(store, bad) -> None:  # noqa: F811
    good = _cyc("p1", "Cotton 40", 2000)
    payload = _payload(profiles={"Cotton 40": {"avg_duration": 3600}},
                       past=[good, {**_cyc("p2", "Cotton 40", 2000), "duration": bad}])
    summary = await store.async_import_data_selective(
        payload, selection={"categories": ["profiles", "real_cycles"]},
        cycle_destination="real_history", local_device_type="washing_machine",
    )
    assert [c["meta"]["imported_from"] for c in store.get_past_cycles()] == ["p1"]
    assert summary["real_cycles_imported"] == 1
    assert store.get_profile_median_duration("Cotton 40", min_count=1) == 3600.0


async def test_a_replace_with_no_usable_real_length_keeps_the_history(store) -> None:  # noqa: F811
    store._data["past_cycles"] = [{**_cyc("mine", "Cotton 40", 2000), "id": "mine"}]
    payload = _payload(past=[{**_cyc("p1", "Cotton 40", 2000), "duration": "abc"}])
    with pytest.raises(ValueError):
        await store.async_import_data_selective(
            payload, selection={"categories": ["real_cycles"]}, mode="replace",
            cycle_destination="real_history", local_device_type="washing_machine",
        )
    assert [c["id"] for c in store.get_past_cycles()] == ["mine"]


async def test_a_replace_of_references_refilled_by_either_category_goes_ahead(store) -> None:  # noqa: F811
    """One usable reference and one interrupted real run routed to the references:
    the reference refills the shared list, so the replace is not refused."""
    payload = _payload(
        refs=[_cyc("r1", "Cotton 40", 2000)],
        past=[{**_cyc("p1", "Cotton 40", 2000), "status": "interrupted"}],
    )
    await store.async_import_data_selective(
        payload, selection={"categories": ["reference_cycles", "real_cycles"]}, mode="replace",
        cycle_destination="reference", local_device_type="washing_machine",
    )
    assert len(store._data["reference_cycles"]) == 1  # noqa: SLF001


async def test_a_replace_of_only_interrupted_runs_into_references_is_refused(store) -> None:  # noqa: F811
    store._data["reference_cycles"] = [_cyc("keep", "Cotton 40", 2000)]
    payload = _payload(past=[{**_cyc("p1", "Cotton 40", 2000), "status": "interrupted"}])
    with pytest.raises(ValueError):
        await store.async_import_data_selective(
            payload, selection={"categories": ["reference_cycles", "real_cycles"]}, mode="replace",
            cycle_destination="reference", local_device_type="washing_machine",
        )
    assert [c["id"] for c in store._data["reference_cycles"]] == ["keep"]  # noqa: SLF001


# --- Restored Clean state: an arrival during startup waits for the door ---------------------

@pytest.mark.parametrize(("door", "reminded"), [("on", False), ("off", True)], ids=["open", "closed"])
async def test_an_arrival_while_ha_starts_waits_for_the_restored_door_check(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_storage, door: str, reminded: bool
) -> None:
    hass.states.async_set(DOOR, "off")
    entry, manager, calls = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_DOOR_SENSOR_ENTITY: DOOR}
    )
    await _tap(hass, _home_id(manager, ANNA))

    async def _starting() -> None:
        hass.set_state(CoreState.starting)
        hass.states.async_set(DOOR, door)  # opened (or not) while HA was down

    manager = await _restart(hass, entry, hass_storage, between=_starting)
    await _move(hass, ANNA, "home")  # before HA has started
    hass.set_state(CoreState.running)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STARTED)
    await hass.async_block_till_done()
    assert len(_nags(calls[ANNA])) == (2 if reminded else 1)
    assert (manager.check_state() == STATE_CLEAN) is reminded


# --- Store share: a cancel during a failed lookup ---------------------------------------

async def test_a_lookup_error_after_a_cancel_reports_the_cancel(bridge) -> None:  # noqa: F811
    br, _ps, (c1, _c2) = await _share_setup(bridge)
    asked = {"cancel": False}

    async def _lookup(*_a: Any, **_k: Any) -> dict[str, Any]:
        asked["cancel"] = True  # the user pressed Cancel while it waited
        return {"error": "store_unreachable"}

    br._already_shared = _lookup  # type: ignore[method-assign]  # noqa: SLF001
    res = await br.share_device(
        "Bosch", "WAT28660", "washer", [{"local_cycle_id": c1, "program": "30 Jeans"}],
        should_cancel=lambda: asked["cancel"],
    )
    assert res.get("cancelled") is True


# --- Blueprint versions ----------------------------------------------------------------

def test_trigger_variables_are_compared_in_their_order() -> None:
    a = {"trigger_variables": {"first": 2, "second": "{{ first | default(1) }}"}}
    b = {"trigger_variables": {"second": "{{ first | default(1) }}", "first": 2}}
    assert not blueprint_catalog._same(a, b)  # noqa: SLF001
    assert blueprint_catalog._same(a, json.loads(json.dumps(a)))  # noqa: SLF001


def test_shared_yaml_values_are_compared_once() -> None:
    """Aliases share one object many times over: the comparison walked each
    reference, so a small file took exponential time."""
    def nest() -> list:
        x: list = [1]
        for _ in range(22):
            x = [x, x]
        return x

    t0 = time.monotonic()
    assert blueprint_catalog._same({"action": nest()}, {"action": nest()})  # noqa: SLF001
    assert time.monotonic() - t0 < 0.5


# --- Playground ----------------------------------------------------------------------------

def test_the_replayed_programme_is_not_rebuilt_for_a_length_it_cannot_set(monkeypatch) -> None:
    """Promotion never reads the average once another stored run carries the label,
    so rebuilding that programme without the replayed run was work thrown away."""
    from unittest.mock import MagicMock  # pylint: disable=import-outside-toplevel

    pts = [[float(t), 1500.0] for t in range(0, 401, 10)]
    replayed = {"id": "replayed", "profile_name": "Rinse", "status": "completed",
                "duration": 400.0, "power_data": pts, "start_time": "2026-05-01T08:00:00+00:00"}
    ref = {**replayed, "id": "ref"}
    store = ProfileStore(MagicMock(), "sim")
    store._data["profiles"] = {"Rinse": {"avg_duration": 400.0}}  # noqa: SLF001
    store._data["past_cycles"] = [replayed]  # noqa: SLF001
    store._data["reference_cycles"] = [ref]  # noqa: SLF001
    built: list[int] = []
    monkeypatch.setattr(ProfileStore, "_rebuild_envelope_sync",
                        lambda self, *a, **k: built.append(1))
    sim = types.SimpleNamespace(store=store, cycle=replayed)
    got = playground._DetailSim._profiles_without_replayed(sim, "Rinse")  # noqa: SLF001
    assert built == []
    assert got["Rinse"]["avg_duration"] is None
    assert match_rules.programme_length_s(
        store, "Rinse", lambda: got, exclude_id="replayed"
    ) is None


# --- Harnesses -----------------------------------------------------------------------

def test_a_failed_replay_note_names_the_export_by_its_public_key() -> None:
    path = end_gate_eval.REPO / "cycle_data" / "user-Contributed" / "Jane Doe" / "x.json"
    note = end_gate_eval._failed_note(path, 2)  # noqa: SLF001
    assert "Jane" not in note and "x.json" not in note and "2 replay(s)" in note


def test_a_cadence_gap_lost_to_float_rounding_is_refused() -> None:
    with pytest.raises(ValueError, match="cadence"):
        end_gate_eval._parse_cadence("10000000000000000.1:10000000000000000")  # noqa: SLF001


def test_halt_and_standby_runs_are_stamped_and_refused_by_check(tmp_path) -> None:
    ns = argparse.Namespace(new_entry=False, no_programs=False, as_type=None, export=[],
                            halt_at=0.5, halt_min="20", halt_level="stop", user_pause=False,
                            standby_tail=None)
    assert "halt" in end_gate_eval._arm_stamp(ns, {})  # noqa: SLF001
    ns.halt_at, ns.standby_tail = None, "3"
    assert "standby" in end_gate_eval._arm_stamp(ns, {})  # noqa: SLF001
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"summary": {}, "flags": {}}))
    for row in ({"id": "c1", "halt_start_s": 600.0}, {"id": "c1", "standby_start_s": 900.0}):
        rows = tmp_path / "rows.json"
        rows.write_text(json.dumps([row]))
        with pytest.raises(SystemExit):
            end_gate_eval.main(["--check", str(base), "--rows", str(rows)])


def test_rowdiff_reports_a_lost_detection_not_a_fixed_cut() -> None:
    from devtools import end_gate_rowdiff as rd  # pylint: disable=import-outside-toplevel

    from .test_pr558_review_r17 import _row

    before = _row(detected_count=2, finishes_s=[1800.0, 3800.0], first_end_s=1800.0)
    after = _row(detected=False, detected_count=0, finishes_s=[], first_end_s=None,
                 end_offset_s=None, final_duration_s=None)
    assert rd.verdict(before, after) == "detection lost"
    assert "detection lost" in rd.VERDICTS


def test_relabel_does_not_read_a_length_the_held_out_run_shaped() -> None:
    """The only labelled run shaped the export's learned average: promotion compared
    the run with itself. A length set by hand still counts."""
    c = {**_hand_end(10, "s"), "profile_name": "Quick"}
    learned = {"Quick": {"avg_duration": 29 * 60.0}}
    out, _n = sle.relabel_hand_ends(
        [c], 2.0, 180.0, "quiet", interrupted_min_s=600.0, completion_min_s=3600.0, profiles=learned,
    )
    assert out[0]["status"] == "interrupted"
    stated = {"Quick": {"set_duration": 29 * 60.0}}
    out, _n = sle.relabel_hand_ends(
        [c], 2.0, 180.0, "quiet", interrupted_min_s=600.0, completion_min_s=3600.0, profiles=stated,
    )
    assert out[0]["status"] == "completed"
