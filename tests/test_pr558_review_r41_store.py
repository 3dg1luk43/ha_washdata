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
"""PR #558 review round 41 reproducers (store-maths group, item 807)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.ha_washdata import playground, spin_rhythm
from custom_components.ha_washdata.const import ANTI_CREASE_PROGRAMME_END_PULSE_MAX_S
from custom_components.ha_washdata.cycle_detector import CycleDetectorConfig
from custom_components.ha_washdata.profile_store import ProfileStore

from tests.test_item_727_user_label_promotes import LIMITS, _add, _get, _rinse
from tests.test_pr558_review_r34 import _TailStore

# ------------------------------------------- a split keeps the promotion provenance


@pytest.fixture
def rinse_store(mock_hass: Any) -> ProfileStore:
    with patch("custom_components.ha_washdata.profile_store.WashDataStore"):
        ps = ProfileStore(mock_hass, "e807", min_duration_ratio=0.0, max_duration_ratio=3.0)
        ps._store.async_load = AsyncMock(return_value=None)  # noqa: SLF001
        ps._store.async_save = AsyncMock()  # noqa: SLF001
    ps.device_type = "dishwasher"
    ps.detector_config = LIMITS  # Interrupted 150 s, Completion 900 s
    ps._data["profiles"] = {"Rinse": {}}  # noqa: SLF001
    return ps


@pytest.mark.parametrize("promoted", [True, False])
async def test_a_split_carries_the_parents_promotion(
    rinse_store: ProfileStore, promoted: bool
) -> None:
    """r41 4920256169: a 400 s timeout the user's label promoted, split into two
    pieces of the same programme. The pieces were stored completed with no marker,
    so the programme's completed median read them as its length and a later short
    timeout could be promoted against it. A naturally completed parent's pieces
    stay plain completed runs."""
    store = rinse_store
    cid = _add(store, _rinse(400.0))
    if promoted:
        await store.assign_profile_to_cycle(cid, "Rinse")
        assert _get(store, cid).get("status_promoted")
    else:
        _get(store, cid).update(status="completed", profile_name="Rinse")
    pieces = await store.apply_split_interactive(cid, [
        {"start": 0.0, "end": 200.0, "profile": "Rinse"},
        {"start": 200.0, "end": 400.0, "profile": "Rinse"},
    ])
    assert len(pieces) == 2
    for pid in pieces:
        rec = _get(store, pid)
        assert rec["status"] == "completed"
        assert "status_promoted" not in rec
        assert bool(rec.get("was_promoted")) is promoted
    median = store.get_profile_median_duration("Rinse", completed_only=True, min_count=1)
    assert (median is None) is promoted


# ------------------------- the Playground keeps a tail reference live would keep


def _collapsed_store() -> tuple[ProfileStore, list[dict[str, Any]], dict[str, Any]]:
    """A washer programme whose only run is an import whose three readings share
    offset 0 (no curve can be built of it), beside a carried envelope with a
    valid tail reference."""
    store = ProfileStore(MagicMock(), "r41pg")
    store.device_type = "washing_machine"
    store.energy_mode = "integrated"
    store.stop_threshold_w = 2.0
    cyc = {
        "id": "imp", "start_time": datetime(2026, 12, 1, 8, tzinfo=timezone.utc).isoformat(),
        "duration": 1200.0, "status": "completed", "profile_name": "Cottons",
        "power_data": [[0.0, 50.0], [0.0, 3.0], [0.0, 3.0]],
    }
    store._data["past_cycles"] = [cyc]  # noqa: SLF001
    store._data["profiles"] = {"Cottons": {"avg_duration": 1200.0}}  # noqa: SLF001
    carried = {"n": 4, "with_tail": 4, "median_s": 600.0,
               "hr_with_tail": 4, "hr_median_s": 600.0, "tails5": 0, "pulsed": 0}
    store._data["envelopes"] = {"Cottons": {"tail_ref": carried}}  # noqa: SLF001
    return store, [cyc], carried


def test_a_what_if_stop_keeps_a_tail_ref_the_live_build_keeps() -> None:
    """r41 body profile_store 8772: the live Stop save rebuilds with ``keep_saved``,
    and a build that makes no curve keeps the saved envelope. The Playground's
    what-if Stop rebuilt the tail reference from the same members anyway, so the
    replay counted down with zero-tail figures the live store never stores."""
    store, cycles, carried = _collapsed_store()
    # The live premise: the build makes no curve of these runs (so keep_saved keeps
    # the carried envelope), though it does find members.
    assert store._envelope_members(cycles) is not None  # noqa: SLF001
    assert store._rebuild_envelope_sync(cycles) is None  # noqa: SLF001
    cfg = CycleDetectorConfig(
        min_power=2.0, off_delay=120, device_type="washing_machine",
        start_threshold_w=6.0, stop_threshold_w=2.0,
    )
    view = playground._tail_ref_store(store, cfg, CycleDetectorConfig(  # noqa: SLF001
        min_power=2.0, off_delay=120, device_type="washing_machine",
        start_threshold_w=6.0, stop_threshold_w=5.0,
    ))
    assert view is not store
    assert view.get_envelope("Cottons")["tail_ref"] == carried


# ---------------------------- the matched programme's tail counts must be whole


@pytest.mark.parametrize("ref", [
    {"n": 1.9, "hr_with_tail": 1, "hr_median_s": 300.0},
    {"n": 3, "hr_with_tail": 1.5, "hr_median_s": 300.0},
    {"n": True, "hr_with_tail": 1, "hr_median_s": 300.0},
    {"n": 2, "hr_with_tail": 3, "hr_median_s": 300.0},
], ids=["fractional n", "fractional tails", "boolean n", "more tails than members"])
def test_an_unreadable_matched_tail_count_keeps_the_shape_clock_closed(ref: dict) -> None:
    """r41 body progress 220: the device vote rejects a fractional count, but the
    matched programme's fallback truncated ``n: 1.9`` to 1, read it as a valid
    low count and opened the shape clock's evidence guard. Unreadable data takes
    the conservative path there, as an unreadable median already does."""
    from custom_components.ha_washdata.progress import anticrease_tail_evidence  # noqa: PLC0415

    store = _TailStore({"B": ref})
    assert anticrease_tail_evidence(store, "washing_machine", "B") == (False, True)


@pytest.mark.parametrize("ref,armed", [
    ({"n": 1, "hr_with_tail": 1, "hr_median_s": 300.0}, False),
    ({"n": 3, "hr_with_tail": 1, "hr_median_s": 300.0}, False),
    ({"n": 2.0, "hr_with_tail": 2, "hr_median_s": 300.0}, True),
    ({"hr_median_s": 300.0}, False),
], ids=["one member", "too few tails", "whole float n", "no counts"])
def test_a_readable_matched_tail_count_reads_as_before(ref: dict, armed: bool) -> None:
    """Valid low counts and missing ones stay on the no-habit path."""
    from custom_components.ha_washdata.progress import anticrease_tail_evidence  # noqa: PLC0415

    store = _TailStore({"B": ref})
    assert anticrease_tail_evidence(store, "washing_machine", "B") == (False, armed)


# -------------------------------- a zero-length fragment hides no later pulse


def test_a_zero_length_fragment_does_not_pull_a_pulse_over_the_boundary() -> None:
    """r41 body spin_rhythm 338: a high and a low reading at 29 s, then a pulse
    from 35 to 40 s, counted after 30 s. The 29 s fragment entered the bridge
    history and moved the pulse's start to 29 s, before the boundary: no pulse."""
    t = [0.0, 29.0, 29.0, 35.0, 40.0, 60.0]
    p = [1.0, 50.0, 1.0, 50.0, 1.0, 1.0]
    assert spin_rhythm.short_pulses(t, p, 5.0, ANTI_CREASE_PROGRAMME_END_PULSE_MAX_S, 30.0) == 1
    # A pulse already running at the boundary still keeps its own start.
    t2 = [0.0, 29.0, 31.0, 35.0, 60.0]
    p2 = [1.0, 50.0, 50.0, 1.0, 1.0]
    assert spin_rhythm.short_pulses(t2, p2, 5.0, ANTI_CREASE_PROGRAMME_END_PULSE_MAX_S, 30.0) == 0
