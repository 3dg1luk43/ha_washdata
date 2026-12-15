"""PR #558 review, round 10 follow-up (review 11): the findings, each reproduced."""
# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import importlib.util
import json
import logging
import sys
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from homeassistant.const import CONF_NAME
from homeassistant.core import HomeAssistant

from custom_components.ha_washdata import spin_rhythm
from custom_components.ha_washdata.const import (
    CONF_DEVICE_TYPE,
    CONF_MIN_POWER,
    CONF_POWER_SENSOR,
    DOMAIN,
    STATE_ANTI_WRINKLE,
    STATE_RUNNING,
    STATE_STARTING,
    TerminationReason,
)
from custom_components.ha_washdata.learning import LearningManager
from custom_components.ha_washdata.profile_store import ProfileStore
from custom_components.ha_washdata.suggestion_engine import SuggestionEngine

from tests.test_item_727_user_label_promotes import store  # noqa: F401 - fixture
from tests.test_item_753_finish import WASH_S, run  # noqa: F401 - fixture

REPO = Path(__file__).resolve().parents[1]


# --- Finish (item 753) ------------------------------------------------------------

def test_an_untrusted_finish_does_not_hold_off_a_low_power_next_load(run) -> None:  # noqa: F811
    """A Finish pressed during a steady 250 W draw set the anti-wrinkle floor to
    400 W (twice the draw, capped): a next load at 300 W reset the exit on every
    reading and went unseen until the 2 h safety exit."""
    r = run("dryer", anti_wrinkle_enabled=True)
    r.feed(250.0, WASH_S)
    end = r.press(r.t)
    assert end["termination_reason"] == TerminationReason.USER
    assert r.det.state == STATE_ANTI_WRINKLE
    r.feed(0.0, r.t + 20)  # the stop lockout clears
    r.feed(300.0, r.t + 600)
    assert r.det.state in (STATE_STARTING, STATE_RUNNING)


def test_a_trusted_finish_keeps_the_tail_floor(run) -> None:  # noqa: F811
    r = run("dryer", anti_wrinkle_enabled=True)
    r.feed(500.0, WASH_S)
    r.feed(0.5, WASH_S + 600)  # quiet under Stop
    end = r.press(r.t)
    assert end["termination_reason"] == TerminationReason.USER_FINISH
    assert r.det._anticrease_tail_floor_w is not None  # noqa: SLF001


def test_pulses_that_left_the_span_list_are_still_not_quiet(run) -> None:  # noqa: F811
    """17 pairs of 20 s quiet and a 20 s pulse with a 350 s Off Delay: 341 s of
    quiet at the press. The oldest pulses had aged out of the span list, so
    Finish counted 361 s and trusted it."""
    r = run("dryer", matched=False)
    r.det._config.off_delay = 350  # noqa: SLF001
    r.det._config.min_off_gap = 1200  # noqa: SLF001
    r.feed(500.0, WASH_S)
    for _ in range(17):
        r.feed(0.0, r.t + 20)
        r.feed(60.0, r.t + 20)
    r.feed(0.0, r.t + 1, step=1.0)
    assert len(r.ends) == 0
    end = r.press(r.t)
    assert end["termination_reason"] == TerminationReason.USER


@pytest.mark.parametrize("at, trusted", [(0.87, False), (0.92, True)])
def test_only_a_terminal_drain_trusts_a_dishwasher_finish(run, at, trusted) -> None:  # noqa: F811
    """A drain at 87% of the expected length can be the pre-rinse drain with a
    drying phase still to come (the tail cap's 0.90 test): it is no proof of the
    pump-out for Finish either."""
    r = run("dishwasher")
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 400)
    r.det._matched_trusted_min_s = None  # noqa: SLF001
    r.det._end_spike_seen = True  # noqa: SLF001
    r.det._end_spike_duration = at * r.det._expected_duration  # noqa: SLF001
    end = r.press(r.t)
    expected = TerminationReason.USER_FINISH if trusted else TerminationReason.USER
    assert end["termination_reason"] == expected


# --- Reference import --------------------------------------------------------------

def _import_store(hass: HomeAssistant) -> ProfileStore:
    with patch("custom_components.ha_washdata.profile_store.WashDataStore"):
        ps = ProfileStore(hass, "e", min_duration_ratio=0.0, max_duration_ratio=3.0)
    ps._store.async_load = AsyncMock(return_value=None)  # noqa: SLF001
    ps._store.async_save = AsyncMock()  # noqa: SLF001
    return ps


def _ref_cycle(cid: str, status: str, duration: Any, name: str = "Cotton 40") -> dict:
    return {
        "id": cid, "profile_name": name, "duration": duration, "status": status,
        "termination_reason": "timeout", "start_time": "2023-01-01T10:00:00+00:00",
        "power_data": [[i * 60.0, 2000.0] for i in range(61)],
    }


def _ref_payload(past: list[dict]) -> dict:
    return {
        "version": 11,
        "device_fingerprint": {"device_type": "washing_machine"},
        "data": {"profiles": {"Cotton 40": {"avg_duration": 3600}}, "past_cycles": past,
                 "reference_cycles": []},
        "entry_data": {}, "entry_options": {},
    }


async def test_a_replace_whose_cycle_has_a_bad_duration_still_refills(hass) -> None:
    """The preflight counted a completed cycle with a usable trace and duration
    "bad"; its insert raised on the duration, so the replace saved an empty
    reference list."""
    store = _import_store(hass)
    await store.async_import_data_selective(
        _ref_payload([_ref_cycle("old", "completed", 3600.0)]),
        selection={"categories": ["profiles", "real_cycles"]},
        cycle_destination="reference", local_device_type="washing_machine",
    )
    assert len(store.get_reference_cycles()) == 1
    await store.async_import_data_selective(
        _ref_payload([
            _ref_cycle("short", "interrupted", 300.0),
            _ref_cycle("bad", "completed", "bad", name="Eco"),
        ]),
        selection={"categories": ["profiles", "real_cycles"]}, mode="replace",
        cycle_destination="reference", local_device_type="washing_machine",
    )
    assert store.get_reference_cycles()


async def test_a_replace_that_inserts_nothing_keeps_the_references(hass) -> None:
    store = _import_store(hass)
    await store.async_import_data_selective(
        _ref_payload([_ref_cycle("old", "completed", 3600.0)]),
        selection={"categories": ["profiles", "real_cycles"]},
        cycle_destination="reference", local_device_type="washing_machine",
    )
    kept = [dict(c) for c in store.get_reference_cycles()]
    with patch.object(ProfileStore, "_add_reference_cycle_nosave", side_effect=RuntimeError):
        await store.async_import_data_selective(
            _ref_payload([_ref_cycle("new", "completed", 3600.0)]),
            selection={"categories": ["profiles", "real_cycles"]}, mode="replace",
            cycle_destination="reference", local_device_type="washing_machine",
        )
    assert [c.get("id") for c in store.get_reference_cycles()] == [c.get("id") for c in kept]


# --- Cadence -----------------------------------------------------------------------

def _load(name: str, rel: str) -> Any:
    sys.path.insert(0, str(REPO / "devtools"))
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_the_churn_replay_leaves_out_a_trusted_finish(tmp_path: Path) -> None:
    """Live close_cycle_cadence never commits a Finish's intervals; the churn walk
    counted them as a cycle end with cadence."""
    from tests.test_suggestion_churn_eval import _export, churn

    doc = _export()
    for c in doc["data"]["past_cycles"][:2]:
        c["termination_reason"] = "user_finish"
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth" / "export.json").write_text(json.dumps(doc))
    rows = churn.run(tmp_path, ("shipped",), None, jobs=1)
    assert rows[0]["cycle_ends"] == 6


def _learning() -> LearningManager:
    store = MagicMock()
    store.get_past_cycles.return_value = []
    lm = LearningManager(MagicMock(), "entry1", store, device_type="washing_machine")
    lm._update_operational_suggestions = MagicMock()  # noqa: SLF001
    return lm


def _intervals(lm: LearningManager, gap_s: float, n: int) -> None:
    now = datetime(2026, 9, 20, 10, 0, tzinfo=timezone.utc)
    for _ in range(n):
        lm.process_power_reading(0.5, now, now - timedelta(seconds=gap_s))
        now += timedelta(seconds=gap_s)


def test_a_second_end_keeps_the_first_ends_held_cadence() -> None:
    """Wash A's final match was still pending when wash B ended: B's end cleared
    A's held intervals, so a promoted A taught nothing."""
    lm = _learning()
    _intervals(lm, 5.0, 40)
    short = {"status": "interrupted", "termination_reason": "timeout", "duration": 420.0}
    lm.close_cycle_cadence(short, hold_key="a")
    _intervals(lm, 5.0, 10)
    lm.close_cycle_cadence({"status": "interrupted", "termination_reason": "user_cancel"})
    assert lm.commit_label_held_cadence("a") is True
    assert lm._sample_interval_model.count == 40  # noqa: SLF001


def test_held_cadence_is_bounded() -> None:
    lm = _learning()
    short = {"status": "interrupted", "termination_reason": "timeout", "duration": 420.0}
    for i in range(20):
        _intervals(lm, 5.0, 5)
        lm.close_cycle_cadence(short, hold_key=f"k{i}")
    assert len(lm._label_held_cadence) <= 4  # noqa: SLF001
    assert lm.commit_label_held_cadence("k19") is True


def test_the_diag_fallback_keeps_a_cycle_end_promotion() -> None:
    diag = _load("wd_analyze_diag", "devtools/analyze_diag.py")
    pts = [[float(t), 500.0] for t in range(0, 600, 10)]
    base = {"status": "completed", "termination_reason": "timeout", "power_data": pts,
            "start_time": "2026-05-01T08:00:00+00:00", "duration": 590.0}
    out = diag._cadence_intervals([  # noqa: SLF001
        {**base, "status_promoted": "cycle_end"},
        {**base, "status_promoted": "user_label"},
    ])
    assert len(out) == 1


# --- Suggestions -------------------------------------------------------------------

async def test_a_manual_analysis_runs_the_corrections_strictly(
    hass: HomeAssistant, setup_washdata_entry: Any
) -> None:
    """A correction scan that raised read as "no correction" and withdrew the
    stored entry while the manual analysis reported success; Apply's own strict
    mode is now the analysis's too. The background refresh runs them strictly as
    well (round 33): it logs a failed pass and keeps the stored correction."""
    entry = await setup_washdata_entry()
    lm = hass.data[DOMAIN][entry.entry_id].learning_manager
    seen: list[bool] = []

    def spy(self: SuggestionEngine) -> dict:
        seen.append(bool(self._raise_check_errors))  # noqa: SLF001
        return {}

    with patch.object(SuggestionEngine, "generate_standby_floor_suggestions", spy), \
            patch.object(SuggestionEngine, "generate_start_threshold_suggestions", spy):
        await lm.async_run_full_analysis()
        assert seen == [True, True]
        seen.clear()
        await lm.async_refresh_suggestions()
        assert seen == [True, True]


# --- Unload reminder ---------------------------------------------------------------

async def test_no_person_id_in_the_info_log(
    hass: HomeAssistant, setup_washdata_entry: Any, freezer: Any, caplog: Any
) -> None:
    from tests.test_item_760_remind_at_home import ANNA, _home_id, _move, _reminded, _tap

    _, manager, _ = await _reminded(hass, setup_washdata_entry, freezer)
    caplog.set_level(logging.INFO, logger="custom_components.ha_washdata")
    caplog.clear()
    await _tap(hass, _home_id(manager, ANNA))
    await _move(hass, ANNA, "home")
    infos = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert infos and not any("person." in m for m in infos), infos


async def test_a_restored_held_reminder_does_not_take_a_repeat_slot(
    hass: HomeAssistant, setup_washdata_entry: Any, freezer: Any
) -> None:
    """Restored with a held reminder on a tick where a repeat was due too: the
    resend counted as the next repeat, so the cap stopped one repeat early."""
    from homeassistant.util import dt as dt_util

    from custom_components.ha_washdata.const import CONF_NOTIFY_UNLOAD_REPEAT
    from tests.test_pr558_review_r6 import ANNA, _away_and_held, _nags

    _, manager, calls = await _away_and_held(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_UNLOAD_REPEAT: True}
    )
    hass.states.async_set(ANNA, "home", {})
    await hass.async_block_till_done()
    sent = len(_nags(calls))
    assert sent == 1
    count = manager._unload_nag_count  # noqa: SLF001
    manager._held_reminder_resend = True  # noqa: SLF001
    manager._last_unload_nag_time = dt_util.utcnow() - timedelta(hours=2)  # noqa: SLF001
    await manager._handle_state_expiry(dt_util.utcnow())  # noqa: SLF001
    await hass.async_block_till_done()
    assert len(_nags(calls)) == sent + 1
    assert manager._unload_nag_count == count  # noqa: SLF001


# --- Playground --------------------------------------------------------------------

def test_the_replay_fallback_length_honours_a_duration_correction() -> None:
    """The only other run has a 600 s trace corrected to 900 s: live learns 900 s
    and a 400 s run stays interrupted (44%); the replay averaged the raw 600 s
    and promoted it (67%)."""
    from tests.test_item_727_playground_short_programme import _cycle, _replay

    replayed = {**_cycle("replayed", 400.0), "status": "completed"}
    other = {**_cycle("other", 600.0), "status": "completed", "manual_duration": 900.0}
    store = ProfileStore(MagicMock(), "sim")
    store._data["profiles"] = {"Rinse": {"avg_duration": 650.0}}  # noqa: SLF001
    store._data["past_cycles"] = [replayed, other]  # noqa: SLF001
    d = _replay(replayed, store)
    assert "error" not in d
    assert d["outcome"]["status"] == "interrupted"


# --- Programme length after an unlabel -----------------------------------------------

async def test_an_unlabelled_promotion_gives_back_the_set_length(store: ProfileStore) -> None:
    """Rinse set to 1200 s by hand; a 700 s run labelled Rinse is promoted (58%)
    and the profile learns 700 s. Unlabelled, the learned 700 s stayed, so a
    500 s run labelled next was promoted against it (71%) instead of staying
    interrupted against 1200 s (42%)."""
    from tests.test_item_727_user_label_promotes import _add, _get, _rinse

    store._data["profiles"]["Rinse"] = {"avg_duration": 1200.0}  # noqa: SLF001
    first = _add(store, _rinse(700.0))
    await store.assign_profile_to_cycle(first, "Rinse")
    assert _get(store, first)["status"] == "completed"
    await store.assign_profile_to_cycle(first, None)
    assert _get(store, first)["status"] == "interrupted"
    second = _add(store, _rinse(500.0, day=1))
    await store.assign_profile_to_cycle(second, "Rinse")
    assert _get(store, second)["status"] == "interrupted"


# --- Settings provenance -------------------------------------------------------------

async def test_reconfigure_records_who_set_the_value(
    hass: HomeAssistant, setup_washdata_entry: Any
) -> None:
    """Min Power set to 4 W by Apply, then 5 W and back to 4 W in Reconfigure: the
    source map still named Apply, and the value matched."""
    entry = await setup_washdata_entry(options={CONF_MIN_POWER: 4.0})
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    await store.async_record_settings_changes(
        [{"key": CONF_MIN_POWER, "old": 5.0, "new": 4.0, "source": "apply_suggestions"}]
    )
    for watts in (5.0, 4.0):
        res = await hass.config_entries.flow.async_init(
            DOMAIN, context={"source": "reconfigure", "entry_id": entry.entry_id}
        )
        res = await hass.config_entries.flow.async_configure(res["flow_id"], {
            CONF_NAME: "Washer", CONF_DEVICE_TYPE: "washing_machine",
            CONF_POWER_SENSOR: "sensor.washer_power", CONF_MIN_POWER: watts,
        })
        assert res["reason"] == "reconfigure_successful"
        await hass.async_block_till_done()
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    src = store.get_settings_sources()[CONF_MIN_POWER]
    assert src["source"] == "user" and src["value"] == 4.0


# --- spin_rhythm ---------------------------------------------------------------------

def test_the_shape_tail_is_measured_on_the_cycle_clock() -> None:
    """Two 1600 s traces quiet from 1200 s whose first reading is at 120 s: the
    shape end is found on the first-reading clock and was subtracted from the
    cycle-clock duration, a 520 s tail instead of 400 s."""
    def member(first: float) -> tuple[list[float], list[float], float]:
        t = np.arange(first, 1601.0, 10.0)
        p = np.where(t < 400, 2200.0, np.where(t < 1200, 150.0, 0.5))
        return t.tolist(), p.tolist(), 1600.0

    ref = spin_rhythm.member_tail_reference([member(120.0), member(120.0)], 1.0)
    base = spin_rhythm.member_tail_reference([member(0.0), member(0.0)], 1.0)
    assert ref is not None and base is not None
    assert ref["median_s"] == pytest.approx(base["median_s"], abs=11.0)


def test_a_reading_without_power_does_not_set_the_tail_origin() -> None:
    """Round 18: a leading ``[0, NaN]`` pair is dropped by the shape finder, which
    then measures from 120 s; the origin still came from it (520 s, not 400 s)."""
    def member() -> tuple[list[float], list[float], float]:
        t = np.arange(120.0, 1601.0, 10.0)
        p = np.where(t < 400, 2200.0, np.where(t < 1200, 150.0, 0.5))
        return [0.0, *t.tolist()], [float("nan"), *p.tolist()], 1600.0

    ref = spin_rhythm.member_tail_reference([member(), member()], 1.0)
    assert ref is not None
    assert ref["median_s"] == pytest.approx(400.0, abs=11.0)


# --- Store bridge --------------------------------------------------------------------

async def test_the_brand_is_read_under_its_cleaned_id() -> None:
    from tests.test_store_client import _client, _Resp, _Session

    s = _Session()
    s.queue_get(_Resp(404, {}))  # no brand under the raw id (r37: read first)
    s.queue_get(_Resp(200, {"name": ".../brands/de'longhi", "fields": {}}))
    c = _client(s)
    assert await c.get_brand("De’Longhi") is not None
    assert s.gets[1][0].endswith("/brands/de%27longhi")


async def test_an_older_raw_brand_id_is_still_found() -> None:
    from tests.test_store_client import _client, _Resp, _Session

    s = _Session()
    s.queue_get(_Resp(200, {"name": ".../brands/de’longhi", "fields": {}}))
    c = _client(s)
    assert await c.get_brand("De’Longhi") is not None
    assert len(s.gets) == 1


async def test_one_cycle_under_two_programs_is_refused_before_upload(hass) -> None:
    from custom_components.ha_washdata.store import StoreBridge

    ps = MagicMock()
    pts = [[float(t), 500.0] for t in range(0, 600, 10)]
    ps.get_past_cycles.return_value = [{"id": "c1", "duration": 590.0}]
    ps.get_reference_cycles.return_value = []
    ps.get_cycle_power_data.return_value = pts
    bridge = StoreBridge.__new__(StoreBridge)
    bridge._hass = hass  # noqa: SLF001
    bridge._ps = ps  # noqa: SLF001
    bridge._already_shared = AsyncMock(return_value=None)  # noqa: SLF001
    client = MagicMock()
    client.upload_device_bundle = AsyncMock()
    bridge._client = client  # noqa: SLF001
    with patch("custom_components.ha_washdata.store.store_account.get_account",
               return_value={"refresh_token": "rt", "uid": "u"}):
        res = await bridge.share_device("Bosch", "X1", "washing_machine", [
            {"local_cycle_id": "c1", "program": "Eco"},
            {"local_cycle_id": "c1", "program": "Cotton"},
        ])
    assert res.get("error")
    client.upload_device_bundle.assert_not_called()
