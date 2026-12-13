"""PR #558 review, round 12: the findings, each reproduced."""
# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from custom_components.ha_washdata.const import (
    STATE_ANTI_WRINKLE,
    STATE_RUNNING,
    STATE_STARTING,
    EndGate,
    TerminationReason,
)
from custom_components.ha_washdata.cycle_detector import CycleDetector

from tests.test_item_753_finish import T0, WASH_S, _cfg, run  # noqa: F401 - fixture


# --- Detector -----------------------------------------------------------------------

def test_an_external_end_on_active_power_does_not_hold_off_a_low_power_next_load(run) -> None:  # noqa: F811
    """External End fired during a steady 250 W draw: the anti-wrinkle watch took a
    400 W floor from the running load, and a 300 W next load never started."""
    r = run("dryer", anti_wrinkle_enabled=True)
    r.feed(250.0, WASH_S)
    end = r.press(r.t, gate=EndGate.EXTERNAL)
    assert end["termination_reason"] == TerminationReason.EXTERNAL
    assert r.det.state == STATE_ANTI_WRINKLE
    r.feed(0.0, r.t + 20)
    r.feed(300.0, r.t + 600)
    assert r.det.state in (STATE_STARTING, STATE_RUNNING)


def test_an_external_end_on_a_quiet_tail_keeps_the_floor(run) -> None:  # noqa: F811
    r = run("dryer", anti_wrinkle_enabled=True)
    r.feed(500.0, WASH_S)
    r.feed(0.5, WASH_S + 300)
    r.press(r.t, gate=EndGate.EXTERNAL)
    assert r.det._anticrease_tail_floor_w is not None  # noqa: SLF001


def _pulsed_quiet(r) -> None:
    """165 s quiet around one accepted 20 s pulse, Off Delay 180 s."""
    r.det._config.off_delay = 180  # noqa: SLF001
    r.det._config.min_off_gap = 1200  # noqa: SLF001
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 80)
    r.feed(60.0, r.t + 20)
    r.feed(0.0, r.t + 85, step=5.0)


def test_accepted_pulse_time_survives_a_restart(run) -> None:  # noqa: F811
    r = run("dryer", matched=False)
    _pulsed_quiet(r)
    assert r.det._quiet_pulse_run[1] > 0  # noqa: SLF001 - the pulse was accepted
    snap = r.det.get_state_snapshot()
    ends: list[dict] = []
    det = CycleDetector(_cfg("dryer"), lambda *_: None, ends.append)  # under r's clock
    det._config.off_delay = 180  # noqa: SLF001
    det._config.min_off_gap = 1200  # noqa: SLF001
    assert det.restore_state_snapshot(snap)
    det.user_stop()
    assert ends and ends[0]["termination_reason"] == TerminationReason.USER


def test_quiet_under_a_higher_stop_is_not_quiet_under_a_lowered_one(run) -> None:  # noqa: F811
    """A washer at 6 W for four minutes under a 10 W Stop, then Stop lowered to 4 W
    and one 2 W report: Finish trusted four minutes the new Stop never saw."""
    r = run("washing_machine", matched=False)
    r.det._config.stop_threshold_w = 10.0  # noqa: SLF001
    r.det._config.start_threshold_w = 20.0  # noqa: SLF001
    r.det._config.min_off_gap = 1200  # noqa: SLF001
    r.feed(500.0, WASH_S)
    r.feed(6.0, WASH_S + 240)
    r.det._config.stop_threshold_w = 4.0  # noqa: SLF001
    r.feed(2.0, r.t + 1)
    end = r.press(r.t)
    assert end["termination_reason"] == TerminationReason.USER


def test_an_unchanged_stop_still_trusts_the_quiet(run) -> None:  # noqa: F811
    r = run("washing_machine", matched=False)
    r.det._config.min_off_gap = 1200  # noqa: SLF001
    r.feed(500.0, WASH_S)
    r.feed(0.5, WASH_S + 240)
    end = r.press(r.t)
    assert end["termination_reason"] == TerminationReason.USER_FINISH


def test_an_unmatched_dishwasher_drain_is_no_pump_out(run) -> None:  # noqa: F811
    """No expected length (0): any drain passed "90% of 0" and trusted Finish."""
    r = run("dishwasher", matched=False)
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 400)
    r.det._expected_duration = 0.0  # noqa: SLF001
    r.det._end_spike_seen = True  # noqa: SLF001
    r.det._end_spike_duration = 1800.0  # noqa: SLF001
    end = r.press(r.t)
    assert end["termination_reason"] == TerminationReason.USER


def test_a_programme_end_verdict_is_not_reused_under_a_lowered_ceiling() -> None:
    """A positive verdict read at a 400 W ceiling held for 30 s after the ceiling
    dropped: the memo is keyed on the ceiling as on Stop."""
    det = CycleDetector(_cfg("dryer", anti_wrinkle_enabled=True), lambda *_: None,
                        lambda *_: None)
    det._matched_programme_tail_s = 600.0  # noqa: SLF001
    det._expected_duration = 3600.0  # noqa: SLF001
    det._current_cycle_start = T0  # noqa: SLF001
    det._power_readings = [(T0 + timedelta(seconds=60 * i), 1.0) for i in range(60)]  # noqa: SLF001
    det._anticrease_programme_end_armed = lambda: True  # noqa: SLF001
    now = T0 + timedelta(seconds=3590)
    det._anticrease_programme_event(now, 3590.0)  # noqa: SLF001
    m = det._programme_end_memo  # noqa: SLF001
    assert m is not None
    det._programme_end_memo = (m[0], m[1], None, True, *m[4:])  # noqa: SLF001 - a held positive
    later = now + timedelta(seconds=5)
    assert det._anticrease_programme_event(later, 3595.0) is True  # noqa: SLF001 - served
    det._config.anti_wrinkle_max_power = float(det._config.anti_wrinkle_max_power) / 2  # noqa: SLF001
    det._anticrease_programme_event(later + timedelta(seconds=1), 3596.0)  # noqa: SLF001
    assert det._programme_end_memo[1] == later + timedelta(seconds=1)  # noqa: SLF001 - read again


# --- Cadence -----------------------------------------------------------------------

def test_a_user_label_promotion_never_reached_the_cadence_model() -> None:
    from custom_components.ha_washdata.learning import counts_for_cadence
    base = {"status": "completed", "termination_reason": "timeout"}
    assert counts_for_cadence({**base, "status_promoted": "cycle_end"})
    assert not counts_for_cadence({**base, "status_promoted": "user_label"})


def test_a_held_cadence_of_an_old_sensor_is_not_committed() -> None:
    """Held for sensor A; the sensor became B before the final match returned: the
    commit replaced B's cadence rows with A's summary."""
    from tests.test_pr558_review_r11 import _intervals, _learning
    lm = _learning()
    lm._power_sensor = lambda: "sensor.a"  # noqa: SLF001
    _intervals(lm, 5.0, 40)
    short = {"status": "interrupted", "termination_reason": "timeout", "duration": 420.0}
    lm.close_cycle_cadence(short, hold_key="a")
    lm._power_sensor = lambda: "sensor.b"  # noqa: SLF001
    assert lm.commit_label_held_cadence("a") is False
    assert lm._label_held_cadence == {}  # noqa: SLF001


def test_keepalive_zeroes_alone_do_not_make_finish_trusted(run) -> None:  # noqa: F811
    """The last real report 3.4 W (over Stop), then only injected readings: the
    Off Delay of "quiet" was the manager's, and a trusted Finish counted as a
    below-Stop end for the standby advisory."""
    r = run("washing_machine", matched=False)
    r.det._config.min_off_gap = 1200  # noqa: SLF001
    r.feed(500.0, WASH_S)
    r.feed(3.4, WASH_S + 30)
    while r.t < WASH_S + 300:
        r.det.process_reading(0.0, T0 + timedelta(seconds=r.t), synthetic=True)
        r.t += 10.0
    end = r.press(r.t)
    assert end["termination_reason"] == TerminationReason.USER


def test_a_real_quiet_report_survives_a_restart_for_finish(run) -> None:  # noqa: F811
    r = run("dryer", matched=False)
    r.det._config.min_off_gap = 1200  # noqa: SLF001
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 20)   # a change-only plug's one quiet report
    r.t = WASH_S + 400
    snap = r.det.get_state_snapshot()
    ends: list[dict] = []
    det = CycleDetector(_cfg("dryer"), lambda *_: None, ends.append)
    det._config.min_off_gap = 1200  # noqa: SLF001
    assert det.restore_state_snapshot(snap)
    det.user_stop()
    assert ends and ends[0]["termination_reason"] == TerminationReason.USER_FINISH


# --- Manager -----------------------------------------------------------------------

@pytest.mark.parametrize("traced", [{"Eco"}, set()])
async def test_the_stop_change_rebuild_is_saved(hass, setup_washdata_entry, traced) -> None:
    """The washer rebuild after a Stop change updated the envelopes in memory
    only: with no other write pending, a restart read the old tail back. Round
    13: saved also when nothing was rebuilt. Round 15: only the profiles with
    traced runs are rebuilt (an imported envelope with no runs is kept)."""
    from unittest.mock import AsyncMock

    from custom_components.ha_washdata.const import CONF_STOP_THRESHOLD_W, DOMAIN
    entry = await setup_washdata_entry(
        power_sensor="sensor.plug_power", device_type="washing_machine",
        options={CONF_STOP_THRESHOLD_W: 1.2},
    )
    manager = hass.data[DOMAIN][entry.entry_id]
    calls: list[str] = []

    async def rebuild(name: str, **_kw: Any) -> None:
        calls.append(f"rebuild {name}")

    async def save(**_kw) -> None:
        calls.append("save")

    manager.profile_store.async_traced_evidence_profiles = AsyncMock(return_value=set(traced))
    manager.profile_store.async_rebuild_envelope = rebuild
    manager.profile_store.async_save = save
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_STOP_THRESHOLD_W: 4.0}
    )
    await hass.async_block_till_done()
    assert [c for c in calls if c.startswith("rebuild")] == [f"rebuild {n}" for n in sorted(traced)]
    assert "save" in calls[len(traced):]


# --- Playground --------------------------------------------------------------------

def test_the_replay_keeps_the_hand_set_length_when_no_other_run_shapes_it() -> None:
    """The replayed 420 s run is the only one labelled into a programme set by hand
    to 600 s: live (before the run was stored) read 600 s and promoted it (70%);
    the replay dropped the length and left it interrupted."""
    from unittest.mock import MagicMock

    from custom_components.ha_washdata.profile_store import ProfileStore
    from tests.test_item_727_playground_short_programme import _cycle, _replay

    replayed = {**_cycle("replayed", 420.0), "status": "completed"}
    store = ProfileStore(MagicMock(), "sim")
    store._data["profiles"] = {"Rinse": {"avg_duration": 420.0, "set_duration": 600.0}}  # noqa: SLF001
    store._data["past_cycles"] = [replayed]  # noqa: SLF001
    d = _replay(replayed, store)
    assert "error" not in d
    assert d["outcome"]["status"] == "completed"


# --- Reference import ----------------------------------------------------------------

async def test_a_replace_rebuilds_the_programme_whose_references_it_removed(hass) -> None:
    """A's two references are replaced by an interrupted A trace (skipped) and a
    completed Eco one: A kept the envelope its deleted references built."""
    from tests.test_pr558_review_r11 import _import_store, _ref_cycle, _ref_payload
    store = _import_store(hass)
    await store.async_import_data_selective(
        _ref_payload([_ref_cycle("a1", "completed", 3600.0),
                      _ref_cycle("a2", "completed", 3600.0)]),
        selection={"categories": ["profiles", "real_cycles"]},
        cycle_destination="reference", local_device_type="washing_machine",
    )
    assert "Cotton 40" in store._data["envelopes"]  # noqa: SLF001
    await store.async_import_data_selective(
        _ref_payload([_ref_cycle("a3", "interrupted", 300.0),
                      _ref_cycle("e1", "completed", 3600.0, name="Eco")]),
        selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="reference", local_device_type="washing_machine",
    )
    assert [c.get("profile_name") for c in store.get_reference_cycles()] == ["Eco"]
    assert "Cotton 40" not in store._data["envelopes"]  # noqa: SLF001


# --- Apply: withdrawals --------------------------------------------------------------

async def _apply_stale_fix(hass, setup_washdata_entry, hass_ws_client, monkeypatch, during=None):
    """Apply a Stop correction whose fault is gone (the pass proposes nothing), with
    ``during(manager, entry)`` run while the check is under way."""
    from custom_components.ha_washdata.const import (
        CONF_START_THRESHOLD_W,
        CONF_STOP_THRESHOLD_W,
        DOMAIN,
    )
    from custom_components.ha_washdata.suggestion_engine import SuggestionEngine
    from tests.test_item_720_correction_delivery import FIX_STOP, _seed, _ws
    entry = await setup_washdata_entry(
        options={CONF_STOP_THRESHOLD_W: 1.76, CONF_START_THRESHOLD_W: 2.31}
    )
    manager = hass.data[DOMAIN][entry.entry_id]
    _seed(manager.profile_store, CONF_STOP_THRESHOLD_W, FIX_STOP)
    if during is not None:
        real = SuggestionEngine.for_job

        def for_job(self):
            during(manager, entry)
            return real(self)
        monkeypatch.setattr(SuggestionEngine, "for_job", for_job)
    client = await hass_ws_client(hass)
    res = await _ws(client, {
        "type": f"{DOMAIN}/apply_suggestions", "entry_id": entry.entry_id,
        "keys": [CONF_STOP_THRESHOLD_W], "values": {CONF_STOP_THRESHOLD_W: 2.75},
    })
    return manager, entry, res


async def test_a_replacement_with_the_same_value_survives_the_withdrawal(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch,
) -> None:
    """Analysis replaced the judged 2.75 W entry with a new one of the same value:
    the value comparison deleted the replacement."""
    from custom_components.ha_washdata.const import CONF_STOP_THRESHOLD_W
    from tests.test_item_720_correction_delivery import FIX_STOP, _seed
    replaced: list = []

    def during(manager, _entry):
        _seed(manager.profile_store, CONF_STOP_THRESHOLD_W, FIX_STOP)
        replaced.append(manager.profile_store.get_suggestions()[CONF_STOP_THRESHOLD_W])

    manager, _entry, _res = await _apply_stale_fix(
        hass, setup_washdata_entry, hass_ws_client, monkeypatch, during
    )
    assert manager.profile_store.get_suggestions().get(CONF_STOP_THRESHOLD_W) is replaced[0]


async def test_a_withdrawal_judged_on_a_replaced_store_deletes_nothing(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch,
) -> None:
    """The settings or store changed during the check (a native reconfigure, an
    Undo Import): the correction judged on the old ones was deleted all the same.
    Here the store's data is replaced; the options change takes the same guard."""
    from custom_components.ha_washdata.const import CONF_STOP_THRESHOLD_W

    once: list[int] = []

    def during(manager, _entry):
        if not once:  # once: the check's retry settles on the replaced store
            once.append(1)
            manager.profile_store._data_generation = (  # noqa: SLF001
                getattr(manager.profile_store, "_data_generation", 0) + 1
            )

    manager, _entry, res = await _apply_stale_fix(
        hass, setup_washdata_entry, hass_ws_client, monkeypatch, during
    )
    assert res["success"] is False
    assert CONF_STOP_THRESHOLD_W in manager.profile_store.get_suggestions()


async def test_a_withdrawal_with_nothing_written_is_saved_and_announced(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch,
) -> None:
    from unittest.mock import AsyncMock, MagicMock
    saves = AsyncMock()
    notes = MagicMock()

    def during(manager, _entry):
        manager.profile_store.async_save = saves
        manager.notify_update = notes

    manager, entry, res = await _apply_stale_fix(
        hass, setup_washdata_entry, hass_ws_client, monkeypatch, during
    )
    assert res["success"] and res["result"]["success"] is False
    assert saves.await_count >= 1
    assert notes.called


# --- Store client ------------------------------------------------------------------

async def test_a_device_search_finds_the_cleaned_brand_and_the_raw_one(monkeypatch) -> None:
    """An upload stores ``De’Longhi`` as ``de'longhi``; the saved option keeps the
    curly apostrophe and the search compared it literally. Older entries under the
    raw name are still found."""
    from tests.test_store_client import _client, _Session
    c = _client(_Session())
    rows = [
        {"id": "a", "brand_lc": "de'longhi", "model_lc": "m1", "status": "approved",
         "applianceType": "washing_machine", "favoriteCount": 2},
        {"id": "b", "brand_lc": "de’longhi", "model_lc": "m2", "status": "approved",
         "applianceType": "washing_machine", "favoriteCount": 1},
        {"id": "c", "brand_lc": "bosch", "model_lc": "m3", "status": "approved",
         "applianceType": "washing_machine", "favoriteCount": 5},
    ]

    async def from_index(brand, appliance_type, include_pending, page_size):
        bl = (brand or "").lower()
        return [r for r in rows if not bl or r["brand_lc"] == bl]

    monkeypatch.setattr(c, "_devices_from_index", from_index)
    found = await c.search_devices("De’Longhi", "washing_machine")
    assert [r["id"] for r in found] == ["a", "b"]


# --- Config flow ---------------------------------------------------------------------

@pytest.mark.parametrize("flow", ["reconfigure", "options"])
async def test_a_save_while_the_history_is_written_is_kept(hass, setup_washdata_entry, flow) -> None:
    """Round 11 awaited the history write between the options snapshot and the
    commit: a panel save landing there was reverted by the earlier snapshot."""
    from unittest.mock import patch

    from homeassistant.const import CONF_NAME

    from custom_components.ha_washdata import ws_api
    from custom_components.ha_washdata.const import (
        CONF_DEVICE_TYPE, CONF_MIN_POWER, CONF_OFF_DELAY, CONF_POWER_SENSOR, DOMAIN,
    )
    entry = await setup_washdata_entry(options={CONF_MIN_POWER: 4.0})
    real = ws_api._record_option_changes  # noqa: SLF001

    async def record(h, e, updates, source, **kw):
        if source == "reconfigure":  # a panel save lands while this awaits
            h.config_entries.async_update_entry(e, options={**e.options, CONF_OFF_DELAY: 777})
        await real(h, e, updates, source, **kw)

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
    assert entry.options[CONF_MIN_POWER] == 5.0
    assert entry.options[CONF_OFF_DELAY] == 777
