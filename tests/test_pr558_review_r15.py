# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PR #558 review round 15: reproducers for the fixed findings."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from custom_components.ha_washdata.const import (
    STATE_ANTI_WRINKLE,
    STATE_RUNNING,
    TerminationReason,
)
from custom_components.ha_washdata.profile_store import MatchResult
from tests.test_item_753_finish import run  # noqa: F401 - fixture
from tests.test_item_727_user_label_promotes import (  # noqa: F401 - fixture
    _add,
    _get,
    _rinse,
    store,
)


def _res(name: str) -> MatchResult:
    return MatchResult(
        best_profile=name, confidence=0.95, expected_duration=3000.0, matched_phase=None,
        candidates=[], is_ambiguous=False, ambiguity_margin=0.3,
    )


# --- Profile store ----------------------------------------------------------------

async def test_a_created_programme_keeps_its_length_once_its_only_run_goes(store) -> None:
    """Create with a baseline wrote no ``set_duration``, so once its one run left,
    the no-evidence rebuild had no hand-set length to return to."""
    await store.create_profile_standalone("Long", avg_duration=7200)
    cid = _add(store, _rinse(3000.0, label="Long", status="completed", source="auto_match"))
    await store.async_rebuild_envelope("Long")
    assert store.get_profiles()["Long"]["avg_duration"] != 7200
    store._data["past_cycles"] = [  # noqa: SLF001
        c for c in store._data["past_cycles"] if c.get("id") != cid  # noqa: SLF001
    ]
    await store.async_rebuild_envelope("Long")
    assert store.get_profiles()["Long"]["avg_duration"] == 7200


async def test_bulk_auto_label_skips_a_cancelled_run(store) -> None:
    """A Cancel is never labelled at its end (item 753), but the bulk pass labelled
    it, so it counted toward the programme's statistics."""
    cid = _add(store, _rinse(3000.0, status="interrupted", reason=TerminationReason.USER_CANCEL))
    store.async_match_profile = AsyncMock(return_value=_res("Eco"))
    stats = await store.auto_label_cycles(0.75)
    assert not _get(store, cid).get("profile_name")
    assert stats["skipped"] >= 1


async def test_bulk_auto_label_keeps_a_label_set_during_the_match(store) -> None:
    """The manual check ran before the match's await; a label the user set meanwhile
    was then replaced."""
    cid = _add(store, _rinse(3000.0, status="completed"))

    async def match(*_a: Any, **_k: Any) -> MatchResult:
        stored = next(c for c in store._data["past_cycles"] if c.get("id") == cid)  # noqa: SLF001
        stored["profile_name"] = "Rinse"
        stored["label_source"] = "manual"
        return _res("Eco")

    store.async_match_profile = match
    stats = await store.auto_label_cycles(0.75)  # only the unlabelled run is matched
    after = _get(store, cid)
    assert after["profile_name"] == "Rinse" and after["label_source"] == "manual"
    assert stats.get("relabeled", 0) == 0


async def test_a_stop_change_keeps_an_imported_programmes_only_envelope(
    hass, setup_washdata_entry,
) -> None:
    """A washer's Stop change rebuilt every envelope; one known only by its saved
    envelope (an import without its cycles) has no evidence, so the rebuild deleted
    it and the programme could no longer be matched."""
    from custom_components.ha_washdata.const import (
        CONF_DEVICE_TYPE,
        CONF_STOP_THRESHOLD_W,
        DEVICE_TYPE_WASHING_MACHINE,
        DOMAIN,
    )

    entry = await setup_washdata_entry(options={
        CONF_DEVICE_TYPE: DEVICE_TYPE_WASHING_MACHINE, CONF_STOP_THRESHOLD_W: 2.0,
    })
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    store._data.setdefault("profiles", {})["Imported"] = {"avg_duration": 3600.0}  # noqa: SLF001
    env = {"avg": [[0.0, 500.0], [1800.0, 500.0], [3600.0, 0.0]], "target_duration": 3600.0,
           "cycle_count": 2, "shape_cycle_count": 2}
    store._data.setdefault("envelopes", {})["Imported"] = env  # noqa: SLF001
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_STOP_THRESHOLD_W: 5.0}
    )
    await hass.async_block_till_done()
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    assert store._data.get("envelopes", {}).get("Imported") is not None  # noqa: SLF001


# --- Unload reminder ---------------------------------------------------------------

async def test_clearing_the_people_list_releases_a_held_reminder(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    """Held for presence, then the last person removed: the queue was emptied while
    the reminder counted as sent, so it never went out."""
    from datetime import timedelta

    from custom_components.ha_washdata.const import CONF_NOTIFY_PEOPLE
    from tests.test_pr558_review_r6 import _away_and_held, _jump, _nags

    entry, manager, calls = await _away_and_held(hass, setup_washdata_entry, freezer)
    await _jump(hass, freezer, timedelta(minutes=10))
    assert not _nags(calls)
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_NOTIFY_PEOPLE: []}
    )
    await hass.async_block_till_done()
    await _jump(hass, freezer, timedelta(seconds=90))  # the next expiry tick
    assert len(_nags(calls)) == 1


# --- Finish across a restart ---------------------------------------------------------

def _quiet_then(run: Any, restart_s: float | None) -> Any:  # noqa: F811
    """A washer quiet 10 s after its wash, then (optionally) HA down for
    ``restart_s``, then one quiet report and a Finish."""
    from datetime import timedelta

    from custom_components.ha_washdata.cycle_detector import CycleDetector
    from tests.test_item_753_finish import T0, WASH_S, _cfg

    r = run("washing_machine", matched=False)
    r.det._config.min_off_gap = 1200  # noqa: SLF001
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 20)
    det, ends = r.det, r.ends
    if restart_s is not None:
        snap = r.det.get_state_snapshot()
        r.t += restart_s
        ends = []
        det = CycleDetector(_cfg("washing_machine"), lambda *_: None, ends.append)
        det._config.min_off_gap = 1200  # noqa: SLF001
        assert det.restore_state_snapshot(snap)
    r.t = WASH_S + 320
    det.process_reading(0.0, T0 + timedelta(seconds=r.t))
    r.t = WASH_S + 330
    det.user_stop()
    assert ends
    return ends[0]


def test_a_finish_does_not_count_the_restart_gap_as_quiet(run) -> None:  # noqa: F811
    """10 s of quiet seen, HA down for five minutes, then Finish: the Off Delay
    (180 s) was met only by the minutes HA saw nothing."""
    assert _quiet_then(run, 290)["termination_reason"] == TerminationReason.USER


def test_a_finish_without_a_restart_keeps_the_same_quiet(run) -> None:  # noqa: F811
    assert _quiet_then(run, None)["termination_reason"] == TerminationReason.USER_FINISH


def test_a_finish_keeps_the_quiet_seen_on_both_sides_of_a_short_restart(run) -> None:  # noqa: F811
    assert _quiet_then(run, 20)["termination_reason"] == TerminationReason.USER_FINISH


# --- Standby close on the watchdog tick -------------------------------------------------

def test_a_standby_close_on_the_tick_starts_the_anti_wrinkle_idle_clock() -> None:
    """The tick closed a washer 10 min after its last report but left the reading
    clock there, so a 0 W report a second later credited the whole silence to the
    new watch and ended it at once."""
    from dataclasses import replace
    from datetime import timedelta

    from custom_components.ha_washdata.const import STATE_ANTI_WRINKLE
    from tests.test_item_742_744_standby_tick_silence import T0, _dense, _Run, _washer

    cfg = replace(_washer(2.0), anti_wrinkle_enabled=True, anti_wrinkle_idle_timeout=300.0)
    run = _Run(cfg, expected=600.0)
    _dense(run, 0.0, 150.0, 2000.0)
    _dense(run, 150.0, 330.0, 300.0)
    _dense(run, 330.0, 510.0, 50.0)
    run.report(560.0, 6.2)
    run.report(680.0, 2.5)
    run.ticks_until(3600.0)
    assert run.closed_at is not None
    assert run.det.state == STATE_ANTI_WRINKLE
    run.det.process_reading(0.0, T0 + timedelta(seconds=run.closed_at + 1))
    assert run.det.state == STATE_ANTI_WRINKLE


def test_a_memoised_terminal_event_reads_only_the_new_readings(run) -> None:  # noqa: F811
    """On every reading of a long plateau the memo check walked the whole trace
    from its start to reach the readings added since the last walk."""
    from tests.test_item_753_finish import WASH_S

    class _Trace(list):
        walked = 0

        def __iter__(self):
            _Trace.walked += 1
            return super().__iter__()

    r = run("washing_machine", matched=False)
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 60)
    det = r.det
    assert det._current_cycle_start is not None  # noqa: SLF001
    first = det._terminal_event_so_far()  # noqa: SLF001 - fills the memo
    det._power_readings = _Trace(det._power_readings)  # noqa: SLF001
    _Trace.walked = 0
    assert det._terminal_event_so_far() == first  # noqa: SLF001 - the memo hit
    assert _Trace.walked == 0


@pytest.mark.parametrize(
    ("key", "state"),
    [
        ("stop_lowered_at", STATE_RUNNING),
        ("user_pause_since", STATE_RUNNING),
        ("anticrease_tail_hold_until", STATE_ANTI_WRINKLE),
    ],
)
def test_an_impossible_restored_time_keeps_the_cycle(run, key, state) -> None:  # noqa: F811
    """Month 13 is well formed, so HA's parser raised and the whole restore fell
    back to Off; the field is optional, so it is dropped and the rest restored."""
    from custom_components.ha_washdata.cycle_detector import CycleDetector
    from tests.test_item_753_finish import WASH_S, _cfg

    r = run("washing_machine", matched=False)
    r.feed(500.0, WASH_S / 2)
    snap = {**r.det.get_state_snapshot(), "state": state, key: "2026-13-01T10:00:00+00:00"}
    det = CycleDetector(_cfg("washing_machine"), lambda *_: None, lambda *_: None)
    assert det.restore_state_snapshot(snap)
    assert det.state == state


# --- Playground ------------------------------------------------------------------------

def test_the_replay_fallback_length_reads_a_run_without_a_trace() -> None:
    """The only other run is 450 s with no trace kept: the live rebuild learns
    450 s from its duration and promotes a 400 s run (89%); the replay found no
    envelope, read the unset hand length and kept it interrupted."""
    from unittest.mock import MagicMock

    from custom_components.ha_washdata.profile_store import ProfileStore
    from tests.test_item_727_playground_short_programme import _cycle, _replay

    replayed = {**_cycle("replayed", 400.0), "status": "completed"}
    other = {**_cycle("other", 450.0), "status": "completed"}
    other.pop("power_data")
    store = ProfileStore(MagicMock(), "sim")
    store._data["profiles"] = {"Rinse": {"avg_duration": 2000.0}}  # noqa: SLF001
    store._data["past_cycles"] = [replayed, other]  # noqa: SLF001
    d = _replay(replayed, store)
    assert "error" not in d
    assert d["outcome"]["status"] == "completed"


def test_an_aborted_replay_is_left_out_of_a_batch(monkeypatch) -> None:
    """The tail raised part way: the partial outcome was scored in History and the
    sweep as if the manager had reached it."""
    from unittest.mock import MagicMock

    from custom_components.ha_washdata import playground
    from custom_components.ha_washdata.cycle_detector import CycleDetectorConfig
    from custom_components.ha_washdata.profile_store import ProfileStore
    from tests.test_item_727_playground_short_programme import _cycle

    cycle = {**_cycle("c1", 900.0), "status": "completed"}
    store = ProfileStore(MagicMock(), "sim")
    store._data["profiles"] = {"Rinse": {"avg_duration": 900.0}}  # noqa: SLF001
    store._data["past_cycles"] = [cycle]  # noqa: SLF001
    cfg = CycleDetectorConfig(
        min_power=2.0, off_delay=120, min_off_gap=120, device_type="washing_machine",
        start_threshold_w=3.0, stop_threshold_w=1.5,
    )
    assert len(playground._run_rows(store, [cycle], cfg, None, {}, None)) == 1  # noqa: SLF001

    def boom(self, ts):
        raise RuntimeError("tail failed")

    monkeypatch.setattr(playground._DetailSim, "tail_step", boom)  # noqa: SLF001
    assert playground._run_rows(store, [cycle], cfg, None, {}, None) == []  # noqa: SLF001
