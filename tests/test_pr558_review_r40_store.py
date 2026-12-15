# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
"""PR #558 review round 40 reproducers (store group, item 805)."""
from __future__ import annotations

import itertools
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.core import HomeAssistant

from custom_components.ha_washdata import learning as learning_mod
from custom_components.ha_washdata import playground
from custom_components.ha_washdata.const import CUT_SHORT_REBUILD_KEY, DOMAIN
from custom_components.ha_washdata.cycle_detector import CycleDetectorConfig, TerminationReason
from custom_components.ha_washdata.learning import MANUAL_ANALYSIS_ATTEMPTS
from custom_components.ha_washdata.profile_store import ProfileStore

from tests.test_item_727_user_label_promotes import DAY0, LIMITS, _add, _get, _rinse

T0 = datetime(2026, 11, 10, 8, tzinfo=timezone.utc)


# ------------------------------------------- a cycle too short to replay (playground)


def test_a_cycle_too_short_to_replay_is_omitted_not_scored() -> None:
    """r40 playground: a trim can leave two readings; the replay needs five and
    returned its empty payload, which History scored as an undetected cycle (and
    Optimise as a split). A replay that ran and detected nothing is still scored."""
    store = ProfileStore(MagicMock(), "r40pg")
    short = {"id": "short", "start_time": "2026-05-01T08:00:00+00:00", "duration": 10.0,
             "status": "completed", "power_data": [[0.0, 1500.0], [10.0, 0.0]]}
    quiet = {"id": "quiet", "start_time": "2026-05-02T08:00:00+00:00", "duration": 600.0,
             "status": "completed",
             "power_data": [[float(t), 0.5] for t in range(0, 601, 60)]}
    store._data["past_cycles"] = [short, quiet]  # noqa: SLF001
    cfg = CycleDetectorConfig(min_power=2.0, off_delay=120, device_type="washing_machine",
                              start_threshold_w=5.0, stop_threshold_w=2.0)
    out = playground.run_playground_history(store, ["short", "quiet"], cfg, None, {}, None, 2)
    assert [r["cycle_id"] for r in out["rows"]] == ["quiet"]
    assert out["rows"][0]["detected"] is False
    assert out["omitted"] == ["short"]
    assert out["summary"]["cycles"] == 1


# ------------------------------------------- Analyse after a discarded correction pass


@pytest.mark.parametrize("moving", [True, False])
async def test_an_analysis_whose_correction_evidence_kept_moving_is_no_success(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any, moving: bool,
) -> None:
    """r40 learning: a label changed during each of a correction pass's scans, so
    ``_run_pass`` discarded it; the options and store generations did not move and
    Analyse reported success with the old count. A stable scan still succeeds."""
    entry = await setup_washdata_entry()
    await hass.async_block_till_done()
    tick = itertools.count()
    token = (lambda _store: (next(tick),)) if moving else (lambda _store: (0,))
    client = await hass_ws_client(hass)
    with patch.object(learning_mod, "end_gate_evidence_token", side_effect=token):
        await client.send_json_auto_id(
            {"type": f"{DOMAIN}/run_suggestion_analysis", "entry_id": entry.entry_id}
        )
        res = await client.receive_json()
    if moving:
        assert res["success"] is False
        assert res["error"]["code"] == "analysis_superseded"
    else:
        assert res["success"] is True
        assert "count" in res["result"]


async def test_the_manual_retry_runs_again_after_a_discarded_correction_pass(
    hass: HomeAssistant, setup_washdata_entry: Any,
) -> None:
    """r40 learning: evidence that moved in one run only is run again, and the
    second run's settled result is reported."""
    entry = await setup_washdata_entry()
    await hass.async_block_till_done()
    lm = hass.data[DOMAIN][entry.entry_id].learning_manager
    calls = {"n": 0}

    def token(_store: Any) -> tuple[Any, ...]:
        calls["n"] += 1
        # The first pass's three scans each see a new status; then it settles.
        return (calls["n"],) if calls["n"] <= 6 else (0,)

    runs: list[int] = []
    orig = lm._async_run_all_passes  # noqa: SLF001

    async def run(*args: Any, **kwargs: Any) -> None:
        runs.append(1)
        await orig(*args, **kwargs)

    with patch.object(learning_mod, "end_gate_evidence_token", side_effect=token), \
            patch.object(lm, "_async_run_all_passes", side_effect=run):
        result = await lm.async_run_full_analysis()
    assert "count" in result
    assert len(runs) == 2 <= MANUAL_ANALYSIS_ATTEMPTS


# ------------------------------------------------- a merge's promotion provenance


@pytest.fixture
def rinse_store(mock_hass: Any) -> ProfileStore:
    with patch("custom_components.ha_washdata.profile_store.WashDataStore"):
        ps = ProfileStore(mock_hass, "e805", min_duration_ratio=0.0, max_duration_ratio=3.0)
        ps._store.async_load = AsyncMock(return_value=None)  # noqa: SLF001
        ps._store.async_save = AsyncMock()  # noqa: SLF001
    ps.device_type = "dishwasher"
    ps.detector_config = LIMITS  # Interrupted 150 s, Completion 900 s
    ps._data["profiles"] = {"Rinse": {}}  # noqa: SLF001
    return ps


@pytest.mark.parametrize("later_promoted", [True, False])
async def test_a_merge_carries_a_later_parts_promotion(
    rinse_store: ProfileStore, later_promoted: bool
) -> None:
    """r40 store: a natural 1000 s run merged with a later run the user's label
    promoted; only the first part's marker was read, so the merged run became the
    programme's length although the corrected median keeps promoted runs out."""
    store = rinse_store
    first = _add(store, _rinse(1000.0, status="completed"))
    later = _add(store, _rinse(400.0))
    _get(store, later)["start_time"] = (DAY0 + timedelta(seconds=1100)).isoformat()
    if later_promoted:
        await store.assign_profile_to_cycle(later, "Rinse")
        assert _get(store, later).get("status_promoted")
    else:
        _get(store, later)["status"] = "completed"  # a natural end, no promotion
    merged = await store.apply_merge_interactive([first, later], "Rinse")
    assert merged
    rec = _get(store, merged)
    assert rec["status"] == "completed"
    assert "status_promoted" not in rec
    assert bool(rec.get("was_promoted")) is later_promoted
    median = store.get_profile_median_duration("Rinse", completed_only=True, min_count=1)
    assert (median is None) is later_promoted


# ------------------------------------------- the corrected median on a legacy trace


def test_the_corrected_median_judges_a_legacy_trace_by_its_span(
    rinse_store: ProfileStore,
) -> None:
    """r40 store: a wholesale import keeps ``(iso, power)`` rows; the corrected
    median could not read their span, judged ``manual_duration`` by the stored
    length and accepted 3000 s on a 600 s trace, which the envelope rejects."""
    store = rinse_store
    start = DAY0
    rows = [[(start + timedelta(seconds=t)).isoformat(), 2000.0 if t < 500 else 0.5]
            for t in range(0, 601, 10)]
    store._data["past_cycles"] = [{  # noqa: SLF001
        "id": "legacy", "profile_name": "Rinse", "status": "completed",
        "termination_reason": TerminationReason.TIMEOUT, "start_time": start.isoformat(),
        "duration": 3600.0, "manual_duration": 3000.0, "power_data": rows,
    }]
    median = store.get_profile_median_duration("Rinse", completed_only=True, min_count=1)
    # 3000 s is 5x the 600 s span: a unit slip, so the stored length counts, as
    # the envelope build (authoritative max(600, 3600)) takes it.
    assert median == 3600.0


# --------------------------------------------- the #531 sweep and a rename meanwhile


def _traced(name: str, i: int, dur: float = 600.0) -> dict[str, Any]:
    return {"id": f"{name}{i}", "profile_name": name, "status": "completed", "duration": dur,
            "start_time": (T0 + timedelta(days=i)).isoformat(),
            "power_data": [[float(t), 1000.0 if t < dur - 100 else 1.0]
                           for t in range(0, int(dur) + 1, 10)]}


async def _dishwasher(hass: HomeAssistant, setup_washdata_entry: Any) -> Any:
    entry = await setup_washdata_entry(device_type="dishwasher", options={"stop_threshold_w": 4.5})
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    store._data.pop(CUT_SHORT_REBUILD_KEY, None)  # noqa: SLF001
    return store


async def test_a_rename_during_the_sweeps_scan_keeps_the_new_owners_template(
    hass: HomeAssistant, setup_washdata_entry: Any
) -> None:
    """r40 store: A (traced) renamed to B and X (an envelope only) renamed to A
    while the sweep decoded its traces: it rebuilt "A", now X with no runs, and
    the no-evidence path deleted X's only template."""
    store = await _dishwasher(hass, setup_washdata_entry)
    x_env = {"target_duration": 600.0, "avg": [[0.0, 1.0], [600.0, 1.0]]}
    store._data["profiles"] = {"A": {}, "X": {}}  # noqa: SLF001
    store._data["envelopes"] = {"X": dict(x_env)}  # noqa: SLF001
    store._data["past_cycles"] = [_traced("A", i) for i in range(3)]  # noqa: SLF001
    real = store.async_traced_evidence_profiles
    renamed: list[bool] = []

    async def listed_then_renamed() -> set[str]:
        names = await real()
        if not renamed:  # the user renames while the traces decode
            renamed.append(True)
            await store.update_profile("A", "B")
            await store.update_profile("X", "A")
        return names

    with patch.object(store, "async_traced_evidence_profiles", side_effect=listed_then_renamed):
        await store.async_rebuild_for_cut_short_rule()
    assert store._data["envelopes"].get("A") == x_env  # noqa: SLF001
    assert "B" in store._data["envelopes"]  # noqa: SLF001  (the runs' profile, rebuilt)
    assert not store.cut_short_rebuild_pending()


async def test_a_reused_name_does_not_inherit_the_sweeps_result(
    hass: HomeAssistant, setup_washdata_entry: Any
) -> None:
    """r40 store: done was keyed by name. A rebuilt; while C's rebuild ran, A was
    renamed Z and C renamed A. C's build was discarded, yet "A" counted as done,
    so the profile now named A was never rebuilt under the rule and the marker
    was set."""
    store = await _dishwasher(hass, setup_washdata_entry)
    store._data["profiles"] = {"A": {}, "C": {}}  # noqa: SLF001
    store._data["envelopes"] = {}  # noqa: SLF001
    store._data["past_cycles"] = (  # noqa: SLF001
        [_traced("A", i) for i in range(3)] + [_traced("C", i, 900.0) for i in range(3, 6)]
    )
    real = store.async_rebuild_envelope
    rebuilt: list[str] = []

    async def rename_during_c(name: str, **kwargs: Any) -> bool:
        rebuilt.append(name)
        if name == "C" and rebuilt.count("C") == 1:
            await store.update_profile("A", "Z")
            await store.update_profile("C", "A")
        return await real(name, **kwargs)

    with patch.object(store, "async_rebuild_envelope", side_effect=rename_during_c):
        await store.async_rebuild_for_cut_short_rule()
    env = store._data["envelopes"].get("A")  # noqa: SLF001
    assert env is not None, rebuilt  # the profile now named A (C's runs) was rebuilt
    assert not store.cut_short_rebuild_pending()


async def test_a_build_a_rename_overtook_does_not_write_the_new_owners_template(
    hass: HomeAssistant, setup_washdata_entry: Any
) -> None:
    """r40 store: A renamed to B and X (an envelope only) renamed to A while A's
    build ran in the executor: the build wrote A's curve over X's template, as
    the name was still there."""
    store = await _dishwasher(hass, setup_washdata_entry)
    x_env = {"target_duration": 600.0, "avg": [[0.0, 1.0], [600.0, 1.0]]}
    store._data["profiles"] = {"A": {}, "X": {}}  # noqa: SLF001
    store._data["envelopes"] = {"X": dict(x_env)}  # noqa: SLF001
    store._data["past_cycles"] = [_traced("A", i) for i in range(3)]  # noqa: SLF001
    real_sync = store._rebuild_envelope_sync  # noqa: SLF001

    def renaming(cycles: Any) -> Any:
        out = real_sync(cycles)
        profiles, envelopes = store._data["profiles"], store._data["envelopes"]  # noqa: SLF001
        profiles["B"] = profiles.pop("A")
        for c in store._data["past_cycles"]:  # noqa: SLF001
            c["profile_name"] = "B"
        profiles["A"] = profiles.pop("X")
        envelopes["A"] = envelopes.pop("X")
        return out

    with patch.object(store, "_rebuild_envelope_sync", side_effect=renaming):
        assert await store.async_rebuild_envelope("A") is False
    assert store._data["envelopes"].get("A") == x_env  # noqa: SLF001
