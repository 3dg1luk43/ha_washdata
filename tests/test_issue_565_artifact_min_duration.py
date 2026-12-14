"""#565: the minimum length of a marked pause, dip or spike is a setting.

With a plug read about every 30 s, two readings of a normal short pause already
span the fixed 25 s pause minimum, so a washer-dryer or dishwasher got two or three
anomaly marks per cycle. ``artifact_min_duration`` (seconds, 0 = the built-in 25 s
pause / 45 s dip / 30 s spike) raises all three minimums.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from custom_components.ha_washdata.const import (
    CONF_ARTIFACT_MIN_DURATION,
    DEFAULT_ARTIFACT_MIN_DURATION,
    DEFAULT_DTW_BANDWIDTH,
    DOMAIN,
)
from custom_components.ha_washdata.profile_store import ProfileStore


def _store(floor):
    store = MagicMock(spec=ProfileStore)
    n, dur = 60, 3600.0
    tg = list(np.linspace(0, dur, n))
    store.get_envelope.return_value = {
        "time_grid": tg, "avg": [1000.0] * n, "min": [700.0] * n, "max": [1300.0] * n,
    }
    store.dtw_bandwidth = DEFAULT_DTW_BANDWIDTH
    store.artifact_min_duration_s = floor
    store._align_to_envelope = ProfileStore._align_to_envelope.__get__(store, ProfileStore)
    store.detect_cycle_artifacts = ProfileStore.detect_cycle_artifacts.__get__(store, ProfileStore)
    return store


def _pause_trace(pause_s: int, step: int = 30) -> list[tuple[float, float]]:
    """A cycle read every ``step`` s with one near-zero pause of ``pause_s``."""
    return [
        (float(t), 5.0 if 1500 <= t <= 1500 + pause_s else 1000.0)
        for t in range(0, 3600, step)
    ]


def test_the_default_keeps_the_built_in_minimums() -> None:
    assert DEFAULT_ARTIFACT_MIN_DURATION == 0
    arts = _store(0).detect_cycle_artifacts("P", _pause_trace(60))
    assert [a["type"] for a in arts] == ["pause"]


def test_a_short_pause_is_not_marked_under_a_longer_minimum() -> None:
    assert _store(120).detect_cycle_artifacts("P", _pause_trace(60)) == []


def test_a_pause_longer_than_the_minimum_is_still_marked() -> None:
    arts = _store(120).detect_cycle_artifacts("P", _pause_trace(180))
    assert [a["type"] for a in arts] == ["pause"]


def test_a_minimum_below_the_built_in_one_does_not_lower_it() -> None:
    """A 10 s setting must not turn a two-reading blip into a mark."""
    assert _store(10).detect_cycle_artifacts("P", _pause_trace(20, step=20)) == []


@pytest.mark.parametrize("raw,expected", [(120, 120.0), ("90", 90.0), (-5, 0.0), ("x", 0.0), (None, 0.0)])
def test_the_store_setting_is_a_non_negative_number(raw, expected) -> None:
    store = ProfileStore(MagicMock(), "e1")
    store.artifact_min_duration_s = raw
    assert store.artifact_min_duration_s == expected


async def test_saving_the_setting_refreshes_the_stored_marks(hass, setup_washdata_entry) -> None:
    entry = await setup_washdata_entry(options={})
    manager = hass.data[DOMAIN][entry.entry_id]
    store = manager.profile_store
    assert store.artifact_min_duration_s == 0.0

    calls: list[object] = []

    def _collect(profiles=None):
        calls.append(profiles)
        return []

    store._collect_cycle_artifact_updates = _collect
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_ARTIFACT_MIN_DURATION: 120}
    )
    await hass.async_block_till_done()
    assert store.artifact_min_duration_s == 120.0
    assert calls == [None]  # every stored cycle, not one profile's

    # Saving other settings leaves the marks alone.
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, "progress_reset_delay": 600}
    )
    await hass.async_block_till_done()
    assert calls == [None]
