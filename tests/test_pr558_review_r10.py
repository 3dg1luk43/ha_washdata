# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PR #558 review, round 10: reproducers for the findings fixed in that round."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.ha_washdata import match_rules
from custom_components.ha_washdata.profile_store import ProfileStore


def _store() -> ProfileStore:
    store = ProfileStore(MagicMock(), "r10")
    store.async_save = AsyncMock()  # type: ignore[method-assign]
    return store


async def test_dismiss_repairs_a_malformed_suggestion_map() -> None:
    """An import stored ``"suggestions": [1]``: the filtered clear raised on
    ``.items()`` and Dismiss cleared nothing."""
    store = _store()
    store._data["suggestions"] = [1]
    await store.clear_suggestions(keep=lambda _k, _v: True)
    assert store._data["suggestions"] == {}


def test_an_unhashable_imported_cycle_id_still_counts_maintenance() -> None:
    """An imported completed cycle with ``"id": []``: the legacy date scan's cache
    key raised TypeError, so the task read zero cycles."""
    store = _store()
    logged = datetime(2026, 5, 1, tzinfo=timezone.utc)
    store._data["past_cycles"] = [
        {"id": [], "status": "completed", "duration": 3600.0,
         "start_time": (logged + timedelta(days=1)).isoformat()},
    ]
    store.get_lifetime_cycle_count = lambda: 1  # type: ignore[method-assign]
    cycles, _days = store._maintenance_since("filter", {"filter": (logged, {})})
    assert cycles == 1


def test_interrupted_runs_do_not_set_the_programme_length() -> None:
    """A programme set to 7200 s with two 300 s interrupted runs labelled: the
    third is not 55% of their 300 s median. Runs that all stopped short give
    no length at all, so nothing is promoted against them (PR #558 review)."""
    store = _store()
    store._data["profiles"] = {"Eco": {"avg_duration": 7200.0}}
    store._data["past_cycles"] = [
        {"id": f"r{i}", "profile_name": "Eco", "status": "interrupted", "duration": 300.0}
        for i in range(3)
    ]
    length = match_rules.programme_length_s(
        store, "Eco", store.get_profiles(), exclude_id="r2"
    )
    assert length is None


def test_completed_runs_still_set_the_programme_length() -> None:
    store = _store()
    store._data["profiles"] = {"Rinse": {"avg_duration": 7200.0}}
    store._data["past_cycles"] = [
        {"id": "a", "profile_name": "Rinse", "status": "completed", "duration": 480.0},
        {"id": "b", "profile_name": "Rinse", "status": "completed", "duration": 560.0},
        {"id": "c", "profile_name": "Rinse", "status": "interrupted", "duration": 300.0},
    ]
    assert match_rules.programme_length_s(
        store, "Rinse", store.get_profiles(), exclude_id="c"
    ) == pytest.approx(520.0)


def _unused(_: Any) -> None:  # keeps the imports stable as sections are added
    return None


async def test_becoming_a_washer_with_a_new_stop_rebuilds_the_tails(
    hass: Any, setup_washdata_entry: Any
) -> None:
    """One save makes a dryer a washing machine and changes Stop: the rebuild that
    re-finds a washer's quiet tail read the store's old type and was skipped."""
    from unittest.mock import patch

    from custom_components.ha_washdata.const import (
        CONF_DEVICE_TYPE,
        CONF_STOP_THRESHOLD_W,
        DOMAIN,
    )

    entry = await setup_washdata_entry(device_type="dryer", options={CONF_STOP_THRESHOLD_W: 2.0})
    await hass.async_block_till_done()
    mgr = hass.data[DOMAIN][entry.entry_id]
    with patch.object(
        mgr.profile_store, "async_traced_evidence_profiles", new=AsyncMock(return_value={"Cotton"})
    ), patch.object(mgr.profile_store, "async_rebuild_envelope", new=AsyncMock()) as rebuild:
        hass.config_entries.async_update_entry(entry, options={
            **entry.options, CONF_DEVICE_TYPE: "washing_machine", CONF_STOP_THRESHOLD_W: 3.0,
        })
        await hass.async_block_till_done()
    assert mgr.device_type == "washing_machine"
    rebuild.assert_called()
