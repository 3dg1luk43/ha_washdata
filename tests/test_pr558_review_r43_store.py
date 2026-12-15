# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PR #558 review round 43, store group: reproducers for the fixed findings."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

from custom_components.ha_washdata import progress
from custom_components.ha_washdata.const import DEVICE_TYPE_DISHWASHER
from custom_components.ha_washdata.profile_store import ProfileStore
from tests.test_import_selective import _cyc, _payload, mock_hass, store  # noqa: F401 - fixtures


# --- Anomaly marks after a trim -------------------------------------------------------

def _labelled_run(st: ProfileStore) -> dict[str, Any]:
    """One 600 s run of programme P, stored as its sample."""
    cycle = _cyc("c1", "P", 500, dur=600)
    st._data["profiles"]["P"] = {"avg_duration": 600, "sample_cycle_id": "c1"}  # noqa: SLF001
    st._data["past_cycles"] = [cycle]  # noqa: SLF001
    st.async_save = AsyncMock()  # type: ignore[method-assign]
    return cycle


def _marks_near_the_end(_self: Any, _name: str, points: list[Any]) -> list[dict[str, Any]]:
    """Stand-in measure: one mark 60 s before the trace's last reading."""
    last = float(points[-1][0])
    return [{"type": "pause", "start_s": last - 60.0, "end_s": last - 30.0}]


async def test_a_refresh_a_trim_straddled_keeps_the_trims_marks(store) -> None:  # noqa: F811
    """A trim of 120 s from the start while a refresh measured: the refresh wrote
    marks measured on the old time axis over the trimmed run."""
    cycle = _labelled_run(store)
    trims_own = [{"type": "pause", "start_s": 10.0, "end_s": 40.0}]
    collect = store._collect_cycle_artifact_updates  # noqa: SLF001

    def collect_during_a_trim(profiles=None):
        pending = collect(profiles)
        cycle["power_data"] = [
            [t - 120.0, w] for t, w in cycle["power_data"] if t >= 120.0
        ]
        cycle["start_time"] = "2023-01-01T10:02:00+00:00"
        cycle["artifacts"] = trims_own
        return pending

    store._collect_cycle_artifact_updates = collect_during_a_trim  # type: ignore[method-assign]
    with patch.object(ProfileStore, "detect_cycle_artifacts", _marks_near_the_end):
        assert await store.async_refresh_all_cycle_artifacts() == 0
    assert cycle["artifacts"] == trims_own


async def test_a_refresh_of_an_unchanged_run_still_stores_its_marks(store) -> None:  # noqa: F811
    cycle = _labelled_run(store)
    with patch.object(ProfileStore, "detect_cycle_artifacts", _marks_near_the_end):
        assert await store.async_refresh_all_cycle_artifacts() == 1
    assert cycle["artifacts"] == [{"type": "pause", "start_s": 540.0, "end_s": 570.0}]


async def test_a_trim_measures_the_runs_marks_again(store) -> None:  # noqa: F811
    """The marks cached before a trim stayed on the old time axis: the cycle
    detail prefers them, so the graph shaded the wrong stretch."""
    cycle = _labelled_run(store)
    cycle["artifacts"] = [{"type": "pause", "start_s": 540.0, "end_s": 570.0}]
    with (
        patch.object(ProfileStore, "detect_cycle_artifacts", _marks_near_the_end),
        patch.object(store, "async_rebuild_envelope", AsyncMock(return_value=True)),
    ):
        assert await store.trim_cycle_power_data("c1", 120.0, 600.0)
    assert cycle["artifacts"] == [{"type": "pause", "start_s": 420.0, "end_s": 450.0}]


# --- Replace real history --------------------------------------------------------------

async def test_a_replace_keeps_the_review_a_run_ending_meanwhile_queued(store) -> None:  # noqa: F811
    """A run that ended while the Replace rebuilt an envelope queued its review;
    the import's prune of the replaced runs' requests deleted it, and the run
    stayed in history with no review."""
    rebuild = store.async_rebuild_envelope

    async def rebuild_while_a_run_ends(name: str, **kwargs: Any) -> bool:
        if not any(c.get("id") == "live" for c in store._data["past_cycles"]):  # noqa: SLF001
            store._data["past_cycles"].append(  # noqa: SLF001
                {**_cyc("live", "Eco", 800), "start_time": "2026-06-02T00:00:00+00:00"})
            store._data.setdefault("pending_feedback", {})["live"] = {  # noqa: SLF001
                "cycle_id": "live", "detected_profile": "Eco"}
        return await rebuild(name, **kwargs)

    store._data["past_cycles"] = [_cyc("old", "Eco", 900)]  # noqa: SLF001
    store._data["pending_feedback"] = {  # noqa: SLF001
        "old": {"cycle_id": "old", "detected_profile": "Eco"}}
    store.async_rebuild_envelope = rebuild_while_a_run_ends  # type: ignore[method-assign]
    await store.async_import_data_selective(
        _payload(past=[{**_cyc("file", "Eco", 1200), "start_time": "2026-06-01T00:00:00+00:00"}]),
        selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine")
    ids = {c["id"] for c in store._data["past_cycles"]}  # noqa: SLF001
    assert "live" in ids and "old" not in ids
    pending = store._data.get("pending_feedback") or {}  # noqa: SLF001
    assert "live" in pending
    assert "old" not in pending  # the replaced run's request still goes


# --- The #531 cut-off sweep ------------------------------------------------------------

async def test_the_cut_off_sweep_keeps_an_envelope_its_run_cannot_rebuild(store) -> None:  # noqa: F811
    """The only run decodes to three points, two at one offset: listed by the sweep,
    then reduced to two by the build, which deleted the imported envelope."""
    saved = {"time_grid": [0.0, 60.0, 120.0], "avg": [[0.0, 900.0], [60.0, 900.0]]}
    store._data["profiles"]["Eco"] = {"avg_duration": 120}  # noqa: SLF001
    store._data["envelopes"] = {"Eco": saved}  # noqa: SLF001
    store._data["past_cycles"] = [{  # noqa: SLF001
        "id": "r1", "profile_name": "Eco", "duration": 120, "status": "completed",
        "start_time": "2026-06-01T00:00:00+00:00",
        "power_data": [[0.0, 900.0], [0.0, 900.0], [120.0, 900.0]],
    }]
    store.device_type = DEVICE_TYPE_DISHWASHER
    store.async_save = AsyncMock()  # type: ignore[method-assign]
    assert "Eco" in await store.async_traced_evidence_profiles()
    assert await store.async_rebuild_for_cut_short_rule() == 0
    assert store._data["envelopes"].get("Eco") is saved  # noqa: SLF001


async def test_removing_the_last_run_still_drops_the_envelope(store) -> None:  # noqa: F811
    """An ordinary rebuild with no run left keeps no envelope."""
    store._data["profiles"]["Eco"] = {"avg_duration": 120}  # noqa: SLF001
    store._data["envelopes"] = {"Eco": {"time_grid": [0.0]}}  # noqa: SLF001
    assert not await store.async_rebuild_envelope("Eco")
    assert "Eco" not in store._data["envelopes"]  # noqa: SLF001


# --- Label writes move the correction check's token --------------------------------------

async def test_a_new_programme_from_a_run_moves_the_label_token(store) -> None:  # noqa: F811
    store._data["profiles"]["Eco"] = {"avg_duration": 3600}  # noqa: SLF001
    store._data["past_cycles"] = [_cyc("r1", "Eco", 900)]  # noqa: SLF001
    store.async_save = AsyncMock()  # type: ignore[method-assign]
    before = store.label_generation
    await store.create_profile("Eco 2", "r1")
    assert store._data["past_cycles"][0]["profile_name"] == "Eco 2"  # noqa: SLF001
    assert store.label_generation > before


async def test_a_bulk_auto_label_moves_the_label_token(store) -> None:  # noqa: F811
    from custom_components.ha_washdata.profile_store import MatchResult  # noqa: PLC0415

    store._data["profiles"]["Eco"] = {"avg_duration": 3600}  # noqa: SLF001
    store._data["past_cycles"] = [{**_cyc("r1", None, 900), "profile_name": None}]  # noqa: SLF001
    store.async_save = AsyncMock()  # type: ignore[method-assign]
    result = MatchResult(
        best_profile="Eco", confidence=0.95, expected_duration=3600.0,
        matched_phase=None, candidates=[], is_ambiguous=False, ambiguity_margin=0.5,
    )
    before = store.label_generation
    with (
        patch.object(store, "async_match_profile", AsyncMock(return_value=result)),
        patch.object(store, "async_rebuild_envelope", AsyncMock(return_value=True)),
    ):
        stats = await store.auto_label_cycles(confidence_threshold=0.5)
    assert stats["labeled"] == 1
    assert store._data["past_cycles"][0]["profile_name"] == "Eco"  # noqa: SLF001
    assert store.label_generation > before


# --- Imported tail pulse counts ----------------------------------------------------------

class _TailStore:
    def __init__(self, refs: dict[str, dict[str, Any]]) -> None:
        self._refs = refs

    def get_profiles(self) -> dict[str, Any]:
        return {name: {} for name in self._refs}

    def get_envelope(self, name: str) -> dict[str, Any]:
        return {"tail_ref": self._refs[name]}


def test_absurd_imported_pulse_counts_leave_the_valid_tails_their_vote() -> None:
    """Two definition-only imports with 1e308 pulsed tails: the device-wide share
    overflowed and the handler dropped every reference's tail evidence."""
    absurd = {"tails5": 1e308, "pulsed": 1e308}
    valid = {"n": 4, "with_tail": 0, "median_s": 0.0, "tails5": 2, "pulsed": 2}
    st = _TailStore({"A": absurd, "B": dict(absurd), "Eco": valid})
    assert progress.anticrease_tail_evidence(st, "washing_machine") == (True, False)


def test_a_legacy_reference_without_a_member_count_still_votes() -> None:
    st = _TailStore({"A": {"tails5": 2, "pulsed": 1}})
    assert progress.anticrease_tail_evidence(st, "washing_machine") == (True, False)
