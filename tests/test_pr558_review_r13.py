"""PR #558 review round 13: reproducers for the fixes of that round."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from homeassistant.util import dt as dt_util

from custom_components.ha_washdata import ws_api
from custom_components.ha_washdata.const import (
    CONF_START_THRESHOLD_W,
    CONF_STOP_THRESHOLD_W,
    DOMAIN,
    STATE_RUNNING,
    TerminationReason,
)
from custom_components.ha_washdata.cycle_detector import CycleDetector
from tests.test_item_753_finish import WASH_S, _cfg, run  # noqa: F401 - fixture
from tests.test_item_727_user_label_promotes import store  # noqa: F401 - fixture
from tests.test_pr558_review_r12 import _pulsed_quiet


# --- Apply ------------------------------------------------------------------------

async def test_a_cycle_stored_while_a_withdrawal_is_saved_stops_the_write(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch,
) -> None:
    """The evidence token was taken after the withdrawal's save: a cycle stored
    while it was awaited was in the token, so the write went through unjudged."""
    from tests.test_item_720_correction_delivery import FIX_STOP, _seed, _ws

    entry = await setup_washdata_entry(
        options={CONF_STOP_THRESHOLD_W: 1.76, CONF_START_THRESHOLD_W: 3.44}
    )
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    _seed(store, CONF_STOP_THRESHOLD_W, FIX_STOP)
    # An obsolete cascade the check withdraws while it keeps the Stop fix.
    _seed(store, CONF_START_THRESHOLD_W,
          {"value": 4.0, "owner": "standby_floor", "cascade": True})

    async def keep_stop_withdraw_start(_hass, _manager, _visible, _updates):
        return [CONF_START_THRESHOLD_W]

    monkeypatch.setattr(ws_api, "_drop_unsafe_end_gate_updates", keep_stop_withdraw_start)
    real_save = store.async_save
    landed: list[int] = []

    async def save_while_a_cycle_lands(*args: Any, **kwargs: Any) -> None:
        if landed:  # only the withdrawal's save, the first one
            await real_save(*args, **kwargs)
            return
        landed.append(1)
        store.get_past_cycles().append({
            "id": "meanwhile", "status": "completed", "duration": 960.0,
            "start_time": (dt_util.now() - timedelta(minutes=20)).isoformat(),
            "end_time": (dt_util.now() - timedelta(minutes=4)).isoformat(),
            "power_data": [[float(t), 500.0] for t in range(0, 960, 30)],
        })
        await real_save(*args, **kwargs)

    monkeypatch.setattr(store, "async_save", save_while_a_cycle_lands)
    client = await hass_ws_client(hass)
    res = await _ws(client, {
        "type": f"{DOMAIN}/apply_suggestions", "entry_id": entry.entry_id,
        "keys": [CONF_STOP_THRESHOLD_W], "values": {CONF_STOP_THRESHOLD_W: 2.75},
    })
    assert res["success"] is False and res["error"]["code"] == "cycles_changed", res
    assert hass.config_entries.async_get_entry(entry.entry_id).options[CONF_STOP_THRESHOLD_W] == 1.76


# --- Playground and its harnesses --------------------------------------------------

def test_a_replay_that_failed_part_way_says_so(monkeypatch) -> None:
    """A detector error mid-trace stopped the replay quietly; ``finalize`` then
    returned the partial outcome as if the replay had run to the end."""
    from custom_components.ha_washdata.cycle_detector import CycleDetector
    from tests.test_item_727_playground_short_programme import _cycle, _replay, _store

    real = CycleDetector.process_reading
    calls: list[int] = []

    def flaky(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 6:
            raise RuntimeError("boom")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(CycleDetector, "process_reading", flaky)
    replayed = _cycle("replayed", 400.0)
    d = _replay(replayed, _store(replayed, [480.0, 560.0]))
    assert d["outcome"].get("aborted") is True


def test_the_label_loop_does_not_score_an_aborted_replay(monkeypatch) -> None:
    import types

    import sys
    from pathlib import Path

    from custom_components.ha_washdata import playground

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import closed_loop_eval as cl  # noqa: PLC0415

    monkeypatch.setattr(playground, "simulate_cycle_detail", lambda *_a, **_k: {
        "outcome": {"matched_profile": "A", "expected_s": 100.0, "aborted": True},
    })
    mgr = types.SimpleNamespace(
        config_entry=types.SimpleNamespace(data={}, options={}),
        detector=types.SimpleNamespace(config=None),
    )
    assert cl._live_end(None, mgr, {}) is None  # noqa: SLF001


def test_the_fallback_length_is_built_only_when_the_median_is_missing(monkeypatch) -> None:
    """The Playground rebuilt the programme without the replayed run (a full
    envelope build) on every promotable end, even when two other finished runs
    gave the median and the fallback was thrown away."""
    from custom_components.ha_washdata import playground
    from tests.test_item_727_playground_short_programme import _cycle, _replay, _store

    built: list[str] = []
    real = playground._DetailSim._profiles_without_replayed  # noqa: SLF001

    def spy(self, label):
        built.append(label)
        return real(self, label)

    monkeypatch.setattr(playground._DetailSim, "_profiles_without_replayed", spy)  # noqa: SLF001
    replayed = _cycle("replayed", 400.0)
    store = _store(replayed, [480.0, 560.0])
    for c in store._data["past_cycles"][1:]:  # noqa: SLF001
        c["status"] = "completed"
    d = _replay(replayed, store)
    assert "error" not in d
    assert built == []


# --- Detector ---------------------------------------------------------------------

@pytest.mark.parametrize(("field", "value"), [
    ("last_real_reading", "huge"),
    ("last_real_reading", "inf"),
    ("stop_w_seen", "huge"),
    ("quiet_pulse_run", {"a": 1}),
], ids=["reading-huge", "reading-inf", "stop-huge", "pulse-dict"])
def test_bad_finish_evidence_does_not_drop_the_running_cycle(run, field, value) -> None:  # noqa: F811
    """An otherwise good snapshot with a number too big for a float, or a dict where
    a pair belongs, raised past the field checks: the restore reset to off."""
    r = run("washing_machine", matched=False)
    r.feed(500.0, WASH_S)
    snap = r.det.get_state_snapshot()
    stamp = snap.get("last_real_reading") or [r.det._current_cycle_start.isoformat(), 0.0]  # noqa: SLF001
    bad = {"huge": 10**400, "inf": float("inf")}.get(value, value) if isinstance(value, str) else value
    snap[field] = [stamp[0], bad] if field == "last_real_reading" else bad
    det = CycleDetector(_cfg("washing_machine"), lambda *_: None, lambda *_: None)
    assert det.restore_state_snapshot(snap)
    assert det.state == STATE_RUNNING


def test_a_pulse_before_the_stop_was_lowered_is_not_taken_off_the_new_quiet(run) -> None:  # noqa: F811
    """Quiet counts from the first reading under a lowered Stop, but the pulse
    before it was still subtracted, from a window it is not in."""
    r = run("dryer", matched=False)
    _pulsed_quiet(r)
    r.det._config.stop_threshold_w = float(r.det._config.stop_threshold_w) / 2  # noqa: SLF001
    r.feed(0.0, r.t + 190, step=5.0)
    end = r.press(r.t)
    assert end["termination_reason"] == TerminationReason.USER_FINISH


# --- Programmes --------------------------------------------------------------------

async def test_create_with_an_existing_programme_name_is_refused(
    hass, setup_washdata_entry, hass_ws_client,
) -> None:
    """Create with an existing programme's name replaced its hand-set length with
    the run's own, so a short run qualified against itself and was promoted."""
    from tests.test_item_727_user_label_promotes import _add, _get, _real, _rinse

    entry, _mgr, store = await _real(hass, setup_washdata_entry)
    store._data["profiles"]["Eco"] = {"avg_duration": 7200.0}  # noqa: SLF001
    cid = _add(store, _rinse(day=4))
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({
        "type": f"{DOMAIN}/label_cycle", "entry_id": entry.entry_id, "cycle_id": cid,
        "profile_name": "__create_new__", "new_profile_name": "Eco",
    })
    res = await client.receive_json()
    assert res["success"] is False and res["error"]["code"] == "profile_exists", res
    assert _get(store, cid)["status"] == "interrupted"
    assert store._data["profiles"]["Eco"]["avg_duration"] == 7200.0  # noqa: SLF001


async def test_a_programme_deleted_during_the_replace_rebuild_fails_nothing(hass) -> None:
    """A Delete or Rename while the orphan rebuild awaited the executor: the
    import then indexed the gone programme and failed with KeyError after it had
    changed the references in memory."""
    from tests.test_pr558_review_r11 import _import_store, _ref_cycle, _ref_payload

    store = _import_store(hass)
    await store.async_import_data_selective(
        _ref_payload([_ref_cycle("a1", "completed", 3600.0),
                      _ref_cycle("a2", "completed", 3600.0)]),
        selection={"categories": ["profiles", "real_cycles"]},
        cycle_destination="reference", local_device_type="washing_machine",
    )
    real = store.async_rebuild_envelope

    async def rebuild_while_deleted(name, *args, **kwargs):
        if name == "Cotton 40":
            store._data["profiles"].pop("Cotton 40", None)  # noqa: SLF001
        return await real(name, *args, **kwargs)

    store.async_rebuild_envelope = rebuild_while_deleted
    await store.async_import_data_selective(
        _ref_payload([_ref_cycle("e1", "completed", 3600.0, name="Eco")]),
        selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="reference", local_device_type="washing_machine",
    )
    assert [c.get("profile_name") for c in store.get_reference_cycles()] == ["Eco"]


async def test_a_replace_with_only_nameless_references_is_refused(hass) -> None:
    """Every selected reference had a trace but no programme: the guard let the
    replace run (and take a new Undo point), then Step 2 skipped them all."""
    from tests.test_item_754_reference_import_interrupted import _cyc, _payload, _store

    store = _store(hass)
    await store.async_import_data_selective(
        _payload([_cyc("done", "completed", "timeout")]),
        selection={"categories": ["profiles", "real_cycles"]},
        cycle_destination="reference", local_device_type="washing_machine",
    )
    assert len(store.get_reference_cycles()) == 1
    nameless = {**_cyc("nameless", "completed", "timeout"), "profile_name": None}
    payload = _payload([])
    payload["data"]["reference_cycles"] = [nameless]
    with pytest.raises(ValueError):
        await store.async_import_data_selective(
            payload, selection={"categories": ["reference_cycles"]}, mode="replace",
            cycle_destination="reference", local_device_type="washing_machine",
        )
    assert len(store.get_reference_cycles()) == 1


async def test_an_edited_length_is_the_one_the_programme_returns_to(store) -> None:  # noqa: F811
    """An interrupted run already held the sample, so labelling a finished run
    recorded no hand length; the edited 6000 s was dropped on the edit, and when
    the finished run left the programme kept its learned 3600 s."""
    from tests.test_item_727_user_label_promotes import _add, _rinse

    store._data["profiles"]["Quick"] = {"avg_duration": 7200.0}  # noqa: SLF001
    short = _add(store, _rinse(300.0))
    await store.assign_profile_to_cycle(short, "Quick")
    await store.update_profile("Quick", "Quick", avg_duration=6000.0)
    done = _add(store, _rinse(3600.0, status="completed", day=1))
    await store.assign_profile_to_cycle(done, "Quick")
    await store.assign_profile_to_cycle(done, None)
    assert store._data["profiles"]["Quick"]["avg_duration"] == 6000.0  # noqa: SLF001


# --- Config flow ------------------------------------------------------------------

@pytest.mark.parametrize("flow", ["reconfigure", "options"])
async def test_the_newest_history_row_matches_the_saved_value(
    hass, setup_washdata_entry, flow,
) -> None:
    """The flow recorded 4 -> 5 W before writing, outside the options lock: a panel
    save of 6 W landing during that write was then overwritten by the flow's 5 W,
    while the newest history row said 6 W."""
    import asyncio
    from unittest.mock import patch

    from homeassistant.const import CONF_NAME

    from custom_components.ha_washdata.const import (
        CONF_DEVICE_TYPE,
        CONF_MIN_POWER,
        CONF_POWER_SENSOR,
    )

    entry = await setup_washdata_entry(options={CONF_MIN_POWER: 4.0})
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    real = ws_api._record_option_changes  # noqa: SLF001

    async def panel_save(h, e) -> None:
        async with ws_api._entry_options_lock(h, e.entry_id):  # noqa: SLF001
            before = ws_api._options_before(e)  # noqa: SLF001
            h.config_entries.async_update_entry(e, options={**e.options, CONF_MIN_POWER: 6.0})
            await real(h, e, {CONF_MIN_POWER: 6.0}, "user", before=before)

    async def record(h, e, updates, source, **kw):
        await real(h, e, updates, source, **kw)
        if source == "reconfigure":  # a panel save lands right after this row
            h.async_create_task(panel_save(h, e))
            for _ in range(5):
                await asyncio.sleep(0)

    form = {CONF_NAME: "Washer", CONF_DEVICE_TYPE: "washing_machine",
            CONF_POWER_SENSOR: "sensor.washer_power", CONF_MIN_POWER: 5.0}
    with patch.object(ws_api, "_record_option_changes", record):
        if flow == "reconfigure":
            res = await hass.config_entries.flow.async_init(
                DOMAIN, context={"source": "reconfigure", "entry_id": entry.entry_id}
            )
            await hass.config_entries.flow.async_configure(res["flow_id"], form)
        else:
            res = await hass.config_entries.options.async_init(entry.entry_id)
            await hass.config_entries.options.async_configure(res["flow_id"], form)
        await hass.async_block_till_done()
    rows = [r for r in store.get_settings_changelog() if r.get("key") == CONF_MIN_POWER]
    assert rows, store.get_settings_changelog()
    assert rows[0]["new"] == entry.options[CONF_MIN_POWER]


@pytest.mark.parametrize("flow", ["reconfigure", "options"])
async def test_a_min_power_change_under_an_unset_stop_records_the_stop_it_moved(
    hass, setup_washdata_entry, flow,
) -> None:
    """The options flow recorded with ``before`` while HA had not written yet, so the
    recorder read the old options as the new ones and left out the Stop row a Min
    Power change makes under an unset Stop (PR #558 review round 14)."""
    from homeassistant.const import CONF_NAME

    from custom_components.ha_washdata.const import (
        CONF_DEVICE_TYPE,
        CONF_MIN_POWER,
        CONF_POWER_SENSOR,
        CONF_STOP_THRESHOLD_W,
    )

    entry = await setup_washdata_entry(options={CONF_MIN_POWER: 4.0})
    assert CONF_STOP_THRESHOLD_W not in entry.options
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    form = {CONF_NAME: "Washer", CONF_DEVICE_TYPE: "washing_machine",
            CONF_POWER_SENSOR: "sensor.washer_power", CONF_MIN_POWER: 10.0}
    if flow == "reconfigure":
        res = await hass.config_entries.flow.async_init(
            DOMAIN, context={"source": "reconfigure", "entry_id": entry.entry_id}
        )
        await hass.config_entries.flow.async_configure(res["flow_id"], form)
    else:
        res = await hass.config_entries.options.async_init(entry.entry_id)
        await hass.config_entries.options.async_configure(res["flow_id"], form)
    await hass.async_block_till_done()
    assert entry.options[CONF_MIN_POWER] == 10.0
    stop_rows = [r for r in store.get_settings_changelog()
                 if r.get("key") == CONF_STOP_THRESHOLD_W]
    assert stop_rows, store.get_settings_changelog()
