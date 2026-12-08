"""Register item 581: a cycle the live matcher never committed is still asked about.

At cycle end the manager shows the complete-cycle winner for a cycle that never
committed live, so the review pass is asked about the programme shown, and was
handed that programme's live expected duration: None, since nothing was committed.
``LearningManager._maybe_request_feedback`` reads a missing expected duration as
"no match was made" and returned before any question, so exactly the torn cycles
(an ambiguous winner commits only after ``MATCH_AMBIGUOUS_COMMIT_FACTOR`` x the
persistence wins) went unasked. The profile's own average is the expected length
then (``learning.review_expected_duration``).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.ha_washdata.learning import review_expected_duration
from custom_components.ha_washdata.manager import WashDataManager

_PROFILES = {"Eco 50": {"avg_duration": 9000}, "Cotton 60": {"avg_duration": 8400}}


def _result(profile: str, conf: float, margin: float) -> Any:
    return MagicMock(
        best_profile=profile, confidence=conf, member_confidence=None,
        label_confidence=conf, ambiguity_margin=margin, is_ambiguous=margin < 0.05,
        ranking=[{"name": profile}],
    )


@pytest.fixture
def manager(hass: Any) -> WashDataManager:
    entry = MagicMock()
    entry.entry_id = "e"
    entry.title = "W"
    entry.options = {"power_sensor": "sensor.p"}
    entry.data = {}
    hass.config_entries.async_get_entry = MagicMock(return_value=entry)
    with patch("custom_components.ha_washdata.manager.ProfileStore"), patch(
        "custom_components.ha_washdata.manager.CycleDetector"
    ):
        mgr = WashDataManager(hass, entry)
    ps = mgr.profile_store
    ps.get_suggestions = MagicMock(return_value={})
    ps.get_profiles = MagicMock(return_value=_PROFILES)
    ps.async_add_cycle = AsyncMock()
    ps.async_clear_active_cycle = AsyncMock()
    ps.async_rebuild_envelope = AsyncMock()
    ps.async_save = AsyncMock()
    mgr._run_post_cycle_processing = AsyncMock()
    mgr._learning_confidence = 0.6
    mgr.learning_manager.process_cycle_end = MagicMock()
    return mgr


def _cycle() -> dict[str, Any]:
    return {
        "id": "c1", "start_time": "2026-10-06T08:00:00+00:00",
        "end_time": "2026-10-06T10:20:00+00:00", "duration": 8400.0,
        "status": "completed", "power_data": [[i * 600.0, 1500.0] for i in range(16)],
    }


async def test_a_never_committed_cycle_gets_the_profiles_expected_length(
    hass: Any, manager: WashDataManager
) -> None:
    """Torn live, refused at the end on the margin: the pass can still ask."""
    manager._current_program = "detecting..."
    manager._matched_profile_duration = None
    manager.profile_store.async_match_profile = AsyncMock(
        return_value=_result("Cotton 60", 0.85, margin=0.02)
    )
    cycle = _cycle()
    await manager._async_process_cycle_end(cycle)
    await hass.async_block_till_done()

    assert not cycle.get("profile_name")
    kwargs = manager.learning_manager.process_cycle_end.call_args.kwargs
    assert kwargs["detected_profile"] == "Cotton 60"
    assert kwargs["label_allowed"] is False
    assert kwargs["predicted_duration"] == 8400


async def test_a_committed_cycle_keeps_the_live_expected_length(
    hass: Any, manager: WashDataManager
) -> None:
    manager._current_program = "Cotton 60"
    manager._matched_profile_duration = 8100
    manager.profile_store.async_match_profile = AsyncMock(
        return_value=_result("Cotton 60", 0.85, margin=0.02)
    )
    await manager._async_process_cycle_end(_cycle())
    await hass.async_block_till_done()

    kwargs = manager.learning_manager.process_cycle_end.call_args.kwargs
    assert kwargs["predicted_duration"] == 8100


@pytest.mark.parametrize(
    ("profile", "program", "live", "expected"),
    [
        ("Cotton 60", "Cotton 60", 8100.0, 8100.0),   # committed live: its own figure
        ("Cotton 60", "Cotton 60", None, 8400),        # never committed (item 581)
        ("Cotton 60", "Eco 50", 9000.0, 8400),         # labelled another programme
        ("Gone", "Gone", None, None),                  # no record: nothing to go on
        ("Cotton 60", "Cotton 60", None, None),        # profiles unreadable
    ],
)
def test_review_expected_duration(profile, program, live, expected) -> None:
    profiles = None if expected is None and profile != "Gone" else _PROFILES
    assert review_expected_duration(profile, program, live, profiles) == expected


@pytest.mark.parametrize(
    ("stored", "expected"),
    [("3600", 3600.0), (3600, 3600.0), ("nan", None), (-1, None), (10**400, None), ("x", None)],
)
def test_the_stored_length_is_validated(stored: Any, expected: Any) -> None:
    """PR #558 review: an imported definition can hold ``avg_duration="3600"``;
    returned raw, the review pass divided by a string and the remaining learning
    passes were skipped."""
    profiles = {"Eco": {"avg_duration": stored}}
    assert review_expected_duration("Eco", "Other", None, profiles) == expected
