"""Review of PR #529, round 35a: the Minor findings, each reproduced.

* A hand-picked program Stage 1's lower bound rejected was still read at its
  profile group's score (a sibling's), so a never-scored pick made a deficit.
* A profile deleted while a #530 check matched moved no generation, so the
  trigger could fire naming the deleted profile.
* A door-end dwell expiring while the unload awaited its tasks ended the cycle,
  whose history write is skipped during shutdown: the cycle was lost.
* A settings change merged into another device and merged back carried the
  import mark, so the history merge kept it next to the local original.
"""
from __future__ import annotations

from typing import Any

import pytest


# ── A pick Stage 1's lower bound rejected is no evidence, family or not ──────


def _family_match(rejected: tuple[str, ...]) -> Any:
    from types import SimpleNamespace  # noqa: PLC0415

    return SimpleNamespace(
        best_profile="Eco",
        candidates=[
            {"name": "Eco", "score": 0.9},
            {"name": "__group__Cotton", "group_best_member": "Cotton 40", "score": 0.6},
            {"name": "Quick", "score": 0.5},
            {"name": "Wool", "score": 0.45},
            {"name": "Synthetics", "score": 0.4},
        ],
        min_ratio_rejected=rejected,
    )


def test_a_rejected_pick_is_not_read_at_its_sibling_s_family_score() -> None:
    """Cotton 90 was never scored (the cycle is still under the min ratio of it);
    the Cotton family's row is Cotton 40's score and bounds nothing of it, so it
    must not make a 0.3 deficit. Scored, the family bound stands."""
    from custom_components.ha_washdata.match_rules import selected_program_deficit  # noqa: PLC0415

    families = {"Cotton 40": "Cotton", "Cotton 90": "Cotton"}
    assert selected_program_deficit(_family_match(("Cotton 90",)), "Cotton 90", families) is None
    hit = selected_program_deficit(_family_match(()), "Cotton 90", families)
    assert hit is not None and hit[0] == "Eco" and hit[1] == pytest.approx(0.3)


# ── A profile deleted while a #530 check matches discards that match ─────────


async def test_the_winner_deleted_during_the_check_discards_it(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    """Synthetics is deleted while the check's match runs; the ranking names it as
    what the cycle looks like. The data generation did not move, so the result
    passed every guard and the trigger fired for a profile that no longer exists.
    The narrower profile set revision discards it; the data generation stays (it
    would discard unrelated envelope builds, suggestion passes and Apply all)."""
    from unittest.mock import AsyncMock, patch  # noqa: PLC0415

    from custom_components.ha_washdata.const import PROGRAM_MISMATCH_PERSISTENCE  # noqa: PLC0415

    from .test_issue_530_program_mismatch import (  # noqa: PLC0415
        _check,
        _mismatches,
        _past_half,
        _result,
    )

    _entry, manager, sent, state = await _past_half(hass, setup_washdata_entry, freezer)
    store = manager.profile_store
    generation = store._data_generation  # noqa: SLF001
    wrong = _result("Synthetics", {"Synthetics": 0.9, "Cotton": 0.5})

    async def match_and_delete(*_a: Any, **_k: Any) -> Any:
        await store.delete_profile("Synthetics")
        return wrong

    state.streak = PROGRAM_MISMATCH_PERSISTENCE - 1
    with patch.object(store, "async_match_profile", new=match_and_delete):
        await _check(hass, manager, state.key)
    assert _mismatches(sent) == []
    assert state.streak == 0 and not state.fired
    assert store._data_generation == generation  # noqa: SLF001
    # A check on the profile set as it now stands still counts.
    state.streak = PROGRAM_MISMATCH_PERSISTENCE - 1
    other = _result("Wool", {"Wool": 0.9, "Cotton": 0.5})
    with patch.object(store, "async_match_profile", AsyncMock(return_value=other)):
        await _check(hass, manager, state.key)
    assert len(_mismatches(sent)) == 1


# ── The door-end dwell never ends a cycle while the device unloads ───────────


async def test_a_dwell_expiring_during_the_unload_wait_keeps_the_cycle(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    """The unload awaits its tasks before it cancels the dwell. Expiring there,
    the dwell ended the cycle, whose history write ``_on_cycle_end`` skips while
    shutting down, and no active snapshot was saved for the OFF detector: the
    cycle was lost. It stays open and is saved for the next setup."""
    from datetime import timedelta  # noqa: PLC0415
    from unittest.mock import patch  # noqa: PLC0415

    from homeassistant.util import dt as dt_util  # noqa: PLC0415
    from pytest_homeassistant_custom_component.common import (  # noqa: PLC0415
        async_fire_time_changed,
    )

    from custom_components.ha_washdata.const import STATE_ENDING, STATE_PAUSED  # noqa: PLC0415

    from .test_issue_524_door_ends_cycle import DOOR, OPTS, _paused_washer  # noqa: PLC0415

    manager, ends = await _paused_washer(hass, setup_washdata_entry, freezer, OPTS)
    hass.states.async_set(DOOR, "on")
    await hass.async_block_till_done()
    assert manager._remove_door_end_dwell is not None  # noqa: SLF001
    persist = manager._async_persist_notification_queues  # noqa: SLF001

    async def dwell_expires_meanwhile() -> None:
        freezer.tick(timedelta(seconds=90))
        async_fire_time_changed(hass, dt_util.utcnow())
        await persist()

    with patch.object(manager, "_async_persist_notification_queues", dwell_expires_meanwhile):
        assert await hass.config_entries.async_unload(manager.entry_id)
    assert ends == []
    assert manager.detector.state in (STATE_PAUSED, STATE_ENDING)
    assert manager.profile_store.get_active_cycle() is not None


# ── A settings change merged back from another device is not shown twice ────


async def test_a_change_merged_back_from_another_device_is_kept_once(
    hass: Any, setup_washdata_entry: Any
) -> None:
    """A's settings history merged into B, B exported and merged back into A: the
    returning row is A's own change marked imported, and was appended next to the
    original. The local row stays, unmarked; a change A never made still arrives."""
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        DOMAIN,
        SETTINGS_CHANGELOG_IMPORTED_KEY,
    )

    entry = await setup_washdata_entry()
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    own = {"key": "stop_threshold_w", "old": 2.0, "new": 5.0,
           "timestamp": "2026-11-01T10:00:00+00:00"}
    other = {"key": "off_delay", "old": 180, "new": 300,
             "timestamp": "2026-11-02T10:00:00+00:00"}
    store._data["settings_changelog"] = [dict(own)]  # noqa: SLF001
    payload = {
        "version": 19,
        "entry_id": "device-b",
        "device_fingerprint": {"device_type": "washing_machine"},
        "data": {"settings_changelog": [
            {**own, SETTINGS_CHANGELOG_IMPORTED_KEY: True}, dict(other),
        ]},
        "entry_data": {},
        "entry_options": {},
    }
    await store.async_import_data_selective(
        payload, selection={"categories": ["history_logs"]},
        local_device_type="washing_machine",
    )
    log = store.get_settings_changelog()
    assert [row["key"] for row in log] == ["stop_threshold_w", "off_delay"]
    assert SETTINGS_CHANGELOG_IMPORTED_KEY not in log[0]
    assert log[1][SETTINGS_CHANGELOG_IMPORTED_KEY] is True
