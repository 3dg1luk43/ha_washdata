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
"""PR #558 review round 39 reproducers (store group, item 804)."""
from __future__ import annotations

from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from custom_components.ha_washdata.profile_store import ProfileStore
from custom_components.ha_washdata.suggestion_engine import OWNER_STANDBY_FLOOR

from tests.test_audit_2026_11_16_suggestions import _learning, _Store, _sug
from tests.test_import_selective import _cyc, _fresh_store, _payload, _trace
from tests.test_item_727_user_label_promotes import DAY0, LIMITS, _add, _get, _rinse


# ------------------------------------------- a trimmed or merged promotion's length


@pytest.fixture
def rinse_store(mock_hass: Any) -> ProfileStore:
    with patch("custom_components.ha_washdata.profile_store.WashDataStore"):
        ps = ProfileStore(mock_hass, "e804", min_duration_ratio=0.0, max_duration_ratio=3.0)
        ps._store.async_load = AsyncMock(return_value=None)  # noqa: SLF001
        ps._store.async_save = AsyncMock()  # noqa: SLF001
    ps.device_type = "dishwasher"
    ps.detector_config = LIMITS  # Interrupted 150 s, Completion 900 s
    ps._data["profiles"] = {"Rinse": {}}  # noqa: SLF001
    return ps


@pytest.mark.parametrize("edit", [None, "trim", "merge"])
async def test_an_edited_promotion_never_sets_the_next_ones_bar(
    rinse_store: ProfileStore, edit: str | None
) -> None:
    """r39 match_rules: a run the user's label promoted is kept out of its
    programme's length, as it was promoted against it. A trim or merge dropped its
    ``status_promoted`` marker, so the edited run (still completed) became that
    length, and a 500 s run labelled next was promoted against it."""
    store = rinse_store
    first = _add(store, _rinse())  # 400 s, interrupted by the Completion Minimum only
    await store.assign_profile_to_cycle(first, "Rinse")
    assert _get(store, first)["status"] == "completed"
    if edit == "trim":
        assert await store.trim_cycle_power_data(first, 0.0, 330.0)
    elif edit == "merge":
        b = _add(store, _rinse())
        _get(store, b)["start_time"] = (DAY0 + timedelta(seconds=450)).isoformat()
        first = await store.apply_merge_interactive([first, b], "Rinse")
        assert first and _get(store, first)["duration"] < LIMITS.completion_min_seconds
    edited = _get(store, first)
    assert edited["status"] == "completed"
    assert ("status_promoted" in edited) is (edit is None)

    nxt = _add(store, _rinse(220.0 if edit == "trim" else 500.0, day=1))
    await store.assign_profile_to_cycle(nxt, "Rinse")
    assert _get(store, nxt)["status"] == "interrupted"


# --------------------------------------------- an imported review's malformed ranking


@pytest.mark.parametrize("ranking", [7, 7.5, True])
async def test_an_import_as_copy_takes_a_review_with_a_malformed_ranking(
    mock_hass: Any, ranking: Any
) -> None:
    """r39 profile_store: a pending request whose ranking is no list raised in the
    rename of an import as a copy, after the copied programme and the rows were in
    memory. The detected programme still follows the copy."""
    store = _fresh_store(mock_hass)
    store._data["profiles"] = {"Eco": {"avg_duration": 3600.0}}  # noqa: SLF001
    runs = [
        {**_cyc(cid, None, 900, dur=600), "start_time": f"2026-06-0{day}T00:00:00+00:00"}
        for day, cid in ((1, "c1"), (2, "c2"))
    ]
    payload = _payload(
        profiles={"Eco": {"avg_duration": 3000.0}}, past=runs,
        extra={"pending_feedback": {
            "c1": {"cycle_id": "c1", "detected_profile": "Eco", "ranking": ranking},
            "c2": {"cycle_id": "c2", "detected_profile": "Eco",
                   "ranking": [{"name": "Eco"}, 3, {"name": "Other"}]},
        }},
    )
    await store.async_import_data_selective(
        payload, selection={"categories": ["profiles", "real_cycles", "feedback"]},
        conflict_resolutions={"Eco": "import_as_copy"}, cycle_destination="real_history",
        local_device_type="washing_machine",
    )
    by_ranking = {
        "bad" if not isinstance(r.get("ranking"), list) else "list": r
        for r in store.get_pending_feedback().values()
    }
    assert by_ranking["bad"]["detected_profile"] == "Eco (imported)"
    assert by_ranking["bad"]["ranking"] == ranking
    assert by_ranking["list"]["detected_profile"] == "Eco (imported)"
    assert by_ranking["list"]["ranking"] == [{"name": "Eco (imported)"}, 3, {"name": "Other"}]


# ------------------------------------------ a cancelled run in the file's references


def _ref(cid: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": cid, "profile_name": "Eco", "duration": 3600.0, "status": "completed",
        "start_time": "2023-01-01T10:00:00+00:00", "power_data": _trace(1000.0), **extra,
    }


@pytest.mark.parametrize("bad", [
    {"termination_reason": "user_cancel"},
    {"status": "interrupted", "termination_reason": "timeout"},
])
async def test_a_reference_import_skips_a_cancelled_or_interrupted_run(
    mock_hass: Any, bad: dict[str, Any]
) -> None:
    """r39 profile_store: a named reference row with a usable trace and a Cancel
    (or an interrupted status) was stored as a completed run with no end reason, so
    the rebuild learned from it. The real-cycles path skips the same row."""
    store = _fresh_store(mock_hass)
    await store.async_import_data_selective(
        _payload(profiles={"Eco": {"avg_duration": 3600}},
                 refs=[_ref("cancelled", **bad), _ref("done")]),
        selection={"categories": ["profiles", "reference_cycles"]},
        local_device_type="washing_machine",
    )
    refs = store.get_reference_cycles()
    assert [r["meta"]["source"] for r in refs] == ["store:done"]


async def test_a_reference_replace_with_only_a_cancel_keeps_the_references(
    mock_hass: Any,
) -> None:
    """r39 profile_store: the replace guard counted the Cancel as a usable
    reference, then emptied the list for it."""
    store = _fresh_store(mock_hass)
    await store.async_import_data_selective(
        _payload(profiles={"Eco": {"avg_duration": 3600}}, refs=[_ref("done")]),
        selection={"categories": ["profiles", "reference_cycles"]},
        local_device_type="washing_machine",
    )
    assert len(store.get_reference_cycles()) == 1
    with pytest.raises(ValueError):
        await store.async_import_data_selective(
            _payload(profiles={"Eco": {"avg_duration": 3600}},
                     refs=[_ref("cancelled", termination_reason="user_cancel")]),
            selection={"categories": ["profiles", "reference_cycles"]}, mode="replace",
            local_device_type="washing_machine",
        )
    assert [r["meta"]["source"] for r in store.get_reference_cycles()] == ["store:done"]
    # A mixed selection still replaces them with its completed run.
    await store.async_import_data_selective(
        _payload(profiles={"Eco": {"avg_duration": 3600}},
                 refs=[_ref("cancelled", termination_reason="user_cancel"), _ref("new")]),
        selection={"categories": ["profiles", "reference_cycles"]}, mode="replace",
        local_device_type="washing_machine",
    )
    assert [r["meta"]["source"] for r in store.get_reference_cycles()] == ["store:new"]


# ------------------------------------- a correction scan whose evidence moved under it


class _GenStore(_Store):
    """The suggestion store with the statuses' generation a review moves."""

    status_generation = 0
    label_generation = 0
    has_real_profiles = True


async def test_a_correction_scan_a_review_overtook_scans_again(mock_hass: Any) -> None:
    """r39 learning: a review promoted a run while the standby-floor scan ran; the
    scan's proposal (taken without that run) was published all the same."""
    store = _GenStore()
    lm = _learning(mock_hass, store, {})
    calls: list[int] = []

    def _scan() -> dict[str, Any]:
        calls.append(store.status_generation)
        if len(calls) == 1:
            store.status_generation += 1  # the review lands while it scans
            return {"stop_threshold_w": _sug(6.0)}
        return {}  # the promoted run no longer supports it

    mock_hass.async_add_executor_job = AsyncMock(side_effect=lambda fn, *a: fn(*a))
    await lm._run_pass(_scan, OWNER_STANDBY_FLOOR, lm._config_generation)  # noqa: SLF001
    assert calls == [0, 1]
    assert store.suggestions == {}


async def test_a_correction_scan_whose_evidence_keeps_moving_keeps_the_offer(
    mock_hass: Any,
) -> None:
    """r39 learning: evidence that changed during every attempt withdraws nothing
    stored and publishes nothing."""
    store = _GenStore()
    store.set_suggestion("stop_threshold_w", 6.0, reason="r", flags={"owner": OWNER_STANDBY_FLOOR})
    lm = _learning(mock_hass, store, {})

    def _scan() -> dict[str, Any]:
        store.status_generation += 1
        return {}

    mock_hass.async_add_executor_job = AsyncMock(side_effect=lambda fn, *a: fn(*a))
    assert await lm._run_pass(_scan, OWNER_STANDBY_FLOOR, lm._config_generation) is None  # noqa: SLF001
    assert store.suggestions["stop_threshold_w"]["value"] == 6.0
