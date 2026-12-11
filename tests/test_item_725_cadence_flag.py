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
"""Register item 725, PR #558 review round 15 (B18): a run a later label
promoted never gave its intervals to the cadence model, and that was known only
from its ``status_promoted`` marker. A trim (or a merge) clears the marker, so
the replay harnesses counted the run after all. The fact is kept on its own.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from custom_components.ha_washdata import learning, match_rules
from custom_components.ha_washdata.const import TerminationReason
from custom_components.ha_washdata.profile_store import ProfileStore


async def test_a_trimmed_run_promoted_by_a_label_still_gave_no_cadence() -> None:
    with patch("custom_components.ha_washdata.profile_store.WashDataStore"):
        store = ProfileStore(MagicMock(), "cad", min_duration_ratio=0.0, max_duration_ratio=2.0)
    store._store.async_save = AsyncMock()
    store.async_rebuild_envelope = AsyncMock()  # type: ignore[method-assign]
    run = {
        "id": "r", "profile_name": "Rinse", "duration": 400.0, "status": "interrupted",
        "termination_reason": TerminationReason.TIMEOUT,
        "start_time": "2026-08-08T10:00:00+00:00", "end_time": "2026-08-08T10:06:40+00:00",
        "max_power": 1500.0, "power_data": [[float(t), 1500.0] for t in range(0, 401, 10)],
    }
    store._data["profiles"] = {"Rinse": {}}
    store._data["past_cycles"] = [run]
    store.detector_config = SimpleNamespace(interrupted_min_seconds=150, completion_min_seconds=600)
    assert store.settle_promotion(run, may_promote=True) == match_rules.PROMOTE
    assert learning.counts_for_cadence(run) is False

    assert await store.trim_cycle_power_data("r", 0.0, 390.0)
    assert "status_promoted" not in run  # the trim makes the promotion final
    assert learning.counts_for_cadence(run) is False
