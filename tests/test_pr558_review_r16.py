# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PR #558 review round 16: reproducers for the fixed findings."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from custom_components.ha_washdata.profile_store import raw_cycle_durations


# --- Profile store ----------------------------------------------------------------

def test_the_raw_duration_fallback_skips_an_overflowing_duration() -> None:
    """A JSON integer too big for a float (an imported or hand-edited store) raised
    out of the fallback and so out of the rebuild. Such a correction leaves the run's
    own duration (PR #558 review round 42)."""
    assert raw_cycle_durations(
        [{"manual_duration": 10**400, "duration": 300}, {"duration": 120},
         {"duration": float("inf")}]
    ) == [300.0, 120.0]


# --- Usage line -----------------------------------------------------------------------

def test_a_future_start_bounds_the_usage_cache() -> None:
    """A finished run stamped ahead of the clock (a clock skew, an import) is not
    counted until its start: nothing told the cached counts to refresh then."""
    from custom_components.ha_washdata.usage_stats import usage_next_change

    now = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
    cycles = [
        {"start_time": "2025-10-01T00:00:00+00:00", "status": "completed"},
        {"start_time": "2026-12-11T13:00:00+00:00", "status": "completed"},
    ]
    assert usage_next_change(cycles, now) == datetime(2026, 12, 11, 13, 0, tzinfo=timezone.utc)


# --- Playground ------------------------------------------------------------------------

def test_a_sweep_value_scored_on_fewer_runs_is_not_recommended() -> None:
    """A candidate whose second replay aborted was scored on one run, with no
    split, against a baseline of two with one split: it read as the better value."""
    from custom_components.ha_washdata.playground import finalize_sweep_1d

    out = finalize_sweep_1d(
        "off_delay", "split_rate",
        [{"value": 300, "metric": 0.0,
          "summary": {"cycles": 1, "detected": 1, "split": 0, "early_end": 0}}],
        600,
        {"metric": 0.5, "summary": {"cycles": 2, "detected": 1, "split": 1, "early_end": 0}},
    )
    assert out["best_value"] == 600, out


# --- Unload reminder ---------------------------------------------------------------

async def test_a_waiting_phone_stays_quiet_after_repeats_are_turned_off(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    """Anna asked to be reminded at home, then repeats were turned off: the one-shot
    reminder sent again (a held one released) reached her phone while she waited."""
    from homeassistant.util import dt as dt_util

    from custom_components.ha_washdata.const import CONF_NOTIFY_UNLOAD_REPEAT
    from tests.test_item_760_remind_at_home import ANNA, BEN, _home_id, _nags, _reminded, _tap

    entry, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    await _tap(hass, _home_id(manager, ANNA))
    assert ANNA in manager._active_home_waits()  # noqa: SLF001
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_NOTIFY_UNLOAD_REPEAT: False}
    )
    await hass.async_block_till_done()
    anna, ben = len(_nags(calls[ANNA])), len(_nags(calls[BEN]))
    manager._held_reminder_resend = True  # noqa: SLF001
    await manager._handle_state_expiry(dt_util.utcnow())  # noqa: SLF001
    await hass.async_block_till_done()
    assert len(_nags(calls[BEN])) == ben + 1
    assert len(_nags(calls[ANNA])) == anna


# --- Held cadence (item 725) -----------------------------------------------------------

from tests.test_item_725_completion_by_programme import (  # noqa: E402,F401 - fixture
    _cycle,
    _result,
    manager,
)


def test_a_discarded_pump_out_drops_its_held_cadence(manager) -> None:  # noqa: F811
    """A 200 s dishwasher pump-out right after an end is interrupted only by the
    Completion Minimum, so its intervals were held for a label, and then the end
    was discarded: nothing released them."""
    from collections import deque
    from datetime import timedelta

    from custom_components.ha_washdata.const import TerminationReason
    from custom_components.ha_washdata.time_utils import utc_now

    now = utc_now()
    lm = manager.learning_manager
    lm._pending_intervals = deque([(5.0, now)] * 10)  # noqa: SLF001
    manager._last_cycle_end_time = now - timedelta(seconds=300)  # noqa: SLF001
    manager._ranking_snapshot_cycle_id = "tok"  # noqa: SLF001
    manager._on_cycle_end({  # noqa: SLF001
        "id": "p1", "start_time": (now - timedelta(seconds=200)).isoformat(),
        "duration": 200.0, "status": "interrupted",
        "termination_reason": TerminationReason.TIMEOUT,
        "power_data": [[0.0, 10.0], [100.0, 10.0], [200.0, 0.0]],
    })
    assert lm._label_held_cadence == {}  # noqa: SLF001


async def test_a_failed_cycle_end_drops_its_held_cadence(hass, manager) -> None:  # noqa: F811
    """The label step raised: the held intervals stayed until evicted."""
    from collections import deque
    from datetime import datetime
    from unittest.mock import AsyncMock, patch

    lm = manager.learning_manager
    at = datetime(2026, 5, 1, 8, 7, tzinfo=timezone.utc)
    lm._label_held_cadence = {"tok": (deque([(5.0, at)] * 40), "sensor.p")}  # noqa: SLF001
    manager.profile_store.async_match_profile = AsyncMock(return_value=_result("Rinse"))
    with patch(
        "custom_components.ha_washdata.match_rules.cycle_end_label_verdict",
        side_effect=RuntimeError("boom"),
    ):  # logged and the cycle closed anyway
        await manager._async_process_cycle_end(_cycle(400.0), cycle_token="tok")  # noqa: SLF001
    assert "tok" not in lm._label_held_cadence  # noqa: SLF001


# --- Legacy charts (#548) ---------------------------------------------------------------

@pytest.mark.parametrize("linked", ["base", "folder"])
def test_old_charts_behind_a_link_are_named_not_deleted(tmp_path, caplog, linked) -> None:
    """A linked chart folder was skipped without a word, so charts Home Assistant
    still served stayed with nothing telling the user."""
    import logging
    import os

    from custom_components.ha_washdata.frontend import remove_legacy_svgs

    real = tmp_path / "real"
    (real / "profiles").mkdir(parents=True)
    (real / "profiles" / "profile_a.svg").write_text("<svg/>")
    www = tmp_path / "www"
    www.mkdir()
    if linked == "base":
        os.symlink(real, www / "ha_washdata")
        shown = www / "ha_washdata"
    else:
        (www / "ha_washdata").mkdir()
        os.symlink(real / "profiles", www / "ha_washdata" / "profiles")
        shown = www / "ha_washdata" / "profiles"
    caplog.set_level(logging.WARNING, logger="custom_components.ha_washdata")
    assert remove_legacy_svgs(str(tmp_path)) == 0
    assert (real / "profiles" / "profile_a.svg").exists()
    assert str(shown) in caplog.text


def test_an_empty_linked_folder_stays_quiet(tmp_path, caplog) -> None:
    import logging
    import os

    from custom_components.ha_washdata.frontend import remove_legacy_svgs

    (tmp_path / "real").mkdir()
    (tmp_path / "www").mkdir()
    os.symlink(tmp_path / "real", tmp_path / "www" / "ha_washdata")
    caplog.set_level(logging.WARNING, logger="custom_components.ha_washdata")
    assert remove_legacy_svgs(str(tmp_path)) == 0
    assert "ha_washdata" not in caplog.text


# --- Suggestions ------------------------------------------------------------------------

async def test_a_manual_analysis_runs_the_off_delay_check_strictly(
    hass: Any, setup_washdata_entry: Any
) -> None:
    """A pump's Off Delay goes through the correction check too: a scan that raised
    withdrew the stored value while the manual analysis reported success."""
    from unittest.mock import patch

    from custom_components.ha_washdata.const import DOMAIN
    from custom_components.ha_washdata.learning import LearningManager
    from custom_components.ha_washdata.suggestion_engine import SuggestionEngine

    entry = await setup_washdata_entry()
    lm = hass.data[DOMAIN][entry.entry_id].learning_manager
    seen: list[bool] = []

    def spy(self: SuggestionEngine, *_a: Any) -> dict:
        seen.append(bool(self._raise_check_errors))  # noqa: SLF001
        return {}

    with patch.object(SuggestionEngine, "generate_operational_suggestions", spy), \
            patch.object(LearningManager, "cadence", return_value=(5.0, 5.0)):
        await lm.async_run_full_analysis()
        assert seen == [True]
        seen.clear()
        await lm.async_refresh_suggestions()
        # Strict on a refresh too (PR #558 review round 34): a check that cannot
        # run fails the pass and keeps the stored Off Delay.
        assert seen == [True]


# --- Community store --------------------------------------------------------------------

async def test_a_model_search_finds_both_punctuation_forms(monkeypatch) -> None:
    """Uploads store the model cleaned (``X–100`` as ``x-100``); a search typed with
    the en dash only found the rows from before the cleaning."""
    from tests.test_store_client import _client, _Session

    c = _client(_Session())
    rows = [{"id": "new", "model_lc": "x-100"}, {"id": "old", "model_lc": "x–100"},
            {"id": "other", "model_lc": "y-1"}]

    async def from_index(brand, appliance_type, include_pending, page_size):
        return rows

    monkeypatch.setattr(c, "_devices_from_index", from_index)
    found = await c.search_devices(None, "washing_machine", model_query="X–100")
    assert sorted(r["id"] for r in found) == ["new", "old"]


# --- Detector ---------------------------------------------------------------------------

def test_a_second_finish_while_the_label_is_pending_changes_nothing() -> None:
    """Finish pressed while an ended run waits for its label: the detector was
    reset to Off, so the label that counted the run as finished could not show it."""
    from custom_components.ha_washdata.const import STATE_ENDING, STATE_FINISHED
    from tests.test_item_725_completion_by_programme import _detector, _short_run

    ends: list[dict] = []

    def on_end(cycle: dict) -> None:
        ends.append(cycle)
        det.hold_end_for_label()

    det = _detector(on_end)
    _short_run(det)
    assert det.exposed_state == STATE_ENDING
    det.user_stop()
    assert len(ends) == 1
    assert det.exposed_state == STATE_ENDING
    assert det.count_end_as_finished(datetime.now(timezone.utc)) is True
    assert det.state == STATE_FINISHED


# --- Buttons ----------------------------------------------------------------------------

def test_pause_is_not_offered_while_an_ended_run_waits_for_its_label() -> None:
    """Shown as ending while the label decides, but the run has ended: Pause was
    offered and the press did nothing."""
    from unittest.mock import MagicMock

    from custom_components.ha_washdata.button import WashDataPauseCycleButton
    from custom_components.ha_washdata.const import STATE_ENDING, STATE_INTERRUPTED

    btn = MagicMock()
    btn._manager.check_state = MagicMock(return_value=STATE_ENDING)
    btn._manager.is_user_paused = False
    btn._manager.detector.state = STATE_INTERRUPTED
    assert WashDataPauseCycleButton.available.fget(btn) is False


# --- Blueprints -------------------------------------------------------------------------

def test_a_mapping_key_changed_from_true_to_one_is_not_the_same() -> None:
    from custom_components.ha_washdata.blueprint_catalog import _same

    assert _same({True: "x"}, {1: "x"}) is False
    assert _same({1: {"a": [1]}}, {1: {"a": [1]}}) is True


async def test_a_recording_of_an_older_appliance_stays_under_its_brand() -> None:
    """``De’Longhi`` from before the names were cleaned: its appliance is under the
    raw brand id, while a new recording created ``de'longhi`` and counted there."""
    from custom_components.ha_washdata import store_client as sc
    from tests.test_store_client import _client, _Resp, _Session

    s = _Session()
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))
    d_id = sc.device_id("washer", "De’Longhi", "X1")
    s.queue_get(_Resp(200, {"name": f"projects/p/databases/(default)/documents/devices/{d_id}",
                            "fields": {"brand_lc": {"stringValue": "de’longhi"}}}))
    c = _client(s)
    cid = await c.upload_reference_cycle(
        "refresh", "uid42", "Alice",
        {"applianceType": "washer", "brand": "De’Longhi", "model": "X1", "program": "Cotton 40"},
        [[0, 2000], [60, 100], [120, 0]], {"duration": 3600}, 2,
    )
    assert cid
    writes = [w for url, kw in s.posts if url.endswith(":commit")
              for w in kw["json"]["writes"]]
    names = [w.get("update", {}).get("name", "") or w.get("transform", {}).get("document", "")
             for w in writes]
    assert not any(n.endswith("/brands/de'longhi") or n.endswith("/brands/de%27longhi")
                   for n in names), names
    assert not any(n.endswith(f"/devices/{d_id}") and "update" in w
                   and "brand" in w["update"].get("fields", {})
                   for n, w in zip(names, writes))
    cyc = next(w for w in writes if "/cycles/" in w.get("update", {}).get("name", ""))
    assert cyc["update"]["fields"]["brand_lc"] == {"stringValue": "de’longhi"}


async def test_a_bundle_of_an_older_appliance_reads_its_brand_before_the_name_check() -> None:
    """PR #558 review round 18: a single share resolves the appliance's raw brand id
    first; the bundle preflight checked the cleaned id, found no such brand and
    refused the accented name a single share of the same appliance accepts."""
    from unittest.mock import AsyncMock, patch
    from urllib.parse import unquote

    from custom_components.ha_washdata import store_client as sc
    from tests.test_store_client import _client, _Session

    d_id = sc.device_id("washer", "Café d’Or", "X1")
    docs = {f"devices/{d_id}": {"brand_lc": "café d’or"}, "brands/café d’or": {"brand": "Café d’Or"}}

    async def _fetch(path: str, **_kw):
        return docs.get(unquote(path)), True

    c = _client(_Session())
    up = AsyncMock(return_value={"id": "c1", "created": True})
    with patch.object(c, "ensure_id_token", AsyncMock(return_value="T")), patch.object(
        c, "_fetch_doc", side_effect=_fetch
    ), patch.object(c, "upload_reference_cycle", up):
        out = await c.upload_device_bundle(
            "refresh", "uid", "Alice", {"applianceType": "washer", "brand": "Café d’Or", "model": "X1"},
            [{"program": "Cotton 40", "points": [[0, 1], [60, 0]], "stats": {}, "qc": 2}],
        )
    assert out["ok"] is True and out["cycle_ids"] == ["c1"], out
    assert up.await_count == 1


def test_only_a_profile_its_rebuild_can_learn_from_is_rebuilt_automatically() -> None:
    """PR #558 review round 19: a profile with only interrupted traces kept its
    imported envelope through a profiles-only import, but was selected for the
    Stop-change rebuild, whose evidence filter skips interrupted runs: the rebuild
    deleted the imported curve."""
    from unittest.mock import MagicMock

    from custom_components.ha_washdata.profile_store import ProfileStore

    store = ProfileStore(MagicMock(), "r19")
    pts = [[0.0, 500.0], [60.0, 500.0], [600.0, 0.0]]
    store._data["profiles"] = {"Eco": {}, "Quick": {}}  # noqa: SLF001
    store._data["past_cycles"] = [  # noqa: SLF001
        {"id": "a", "profile_name": "Eco", "status": "interrupted", "duration": 600.0, "power_data": pts},
        {"id": "b", "profile_name": "Quick", "status": "completed", "duration": 600.0, "power_data": pts},
    ]
    assert store.traced_evidence_profiles() == {"Quick"}


def test_a_two_point_trace_is_no_rebuild_evidence() -> None:
    """PR #558 review round 20: a completed reference of two points passed the
    selector, but the envelope build needs three, so the rebuild deleted the
    imported envelope."""
    from unittest.mock import MagicMock

    from custom_components.ha_washdata.profile_store import ProfileStore

    store = ProfileStore(MagicMock(), "r20")
    store._data["profiles"] = {"Eco": {}, "Quick": {}}  # noqa: SLF001
    store._data["past_cycles"] = [  # noqa: SLF001
        {"id": "a", "profile_name": "Eco", "status": "completed", "duration": 300.0,
         "power_data": [[0.0, 100.0], [300.0, 0.0]]},
        {"id": "b", "profile_name": "Quick", "status": "completed", "duration": 600.0,
         "power_data": [[0.0, 500.0], [60.0, 500.0], [600.0, 0.0]]},
    ]
    assert store.traced_evidence_profiles() == {"Quick"}


def test_the_evidence_selector_decodes_one_trace_per_programme(monkeypatch) -> None:
    """PR #558 review round 21: the selector decoded every trace in the history on
    the event loop, later traces of a programme that already qualified too."""
    from unittest.mock import MagicMock

    from custom_components.ha_washdata import profile_store as ps

    store = ps.ProfileStore(MagicMock(), "r21")
    store._data["profiles"] = {"Eco": {}}  # noqa: SLF001
    store._data["past_cycles"] = [  # noqa: SLF001
        {"id": f"c{i}", "profile_name": "Eco", "status": "completed", "duration": 600.0,
         "power_data": [[0.0, 500.0], [60.0, 500.0], [600.0, 0.0]]}
        for i in range(5)
    ]
    calls: list[str] = []
    real = ps.decompress_power_data

    def counting(c):
        calls.append(c["id"])
        return real(c)

    monkeypatch.setattr(ps, "decompress_power_data", counting)
    assert store.traced_evidence_profiles() == {"Eco"}
    assert len(calls) == 1


async def test_an_undo_keeps_the_current_people_whatever_the_restore_point_held(
    hass: Any, setup_washdata_entry: Any
) -> None:
    """PR #558 review round 21 (refused): a pre-0.6.3 restore point with
    ``notify_only_when_home`` off and people set cannot turn the presence check on.
    The people list is a local binding: Undo takes it from the current, already
    migrated options, never from the restore point."""
    from custom_components.ha_washdata import ws_api
    from custom_components.ha_washdata.const import (
        CONF_NOTIFY_ONLY_WHEN_HOME,
        CONF_NOTIFY_PEOPLE,
    )

    entry = await setup_washdata_entry(options={CONF_NOTIFY_PEOPLE: []})
    snapshot = {**entry.options, CONF_NOTIFY_ONLY_WHEN_HOME: False,
                CONF_NOTIFY_PEOPLE: ["person.anna"]}
    await ws_api._async_restore_entry_options(hass, entry, snapshot, legacy=True)  # noqa: SLF001
    assert entry.options.get(CONF_NOTIFY_PEOPLE) == []
    assert CONF_NOTIFY_ONLY_WHEN_HOME not in entry.options
