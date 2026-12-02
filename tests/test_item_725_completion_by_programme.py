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
"""Register item 725: a short programme run to its length is finished, not interrupted.

The Completion Minimum (15 min on dishwashers) filed every cycle under it as
interrupted, so a dishwasher's 6.7 min Rinse never sent a "finished" notification
and was left out of the completed-cycle counts: all 12 Rinse runs on one recorded
dishwasher. Lowering the minimum would also count a cancelled run as finished. The
cycle-end label now decides: labelled with a programme it ran at least half of, the
cycle finished. A cancelled 10.8 min Quick wash (23% of its 48 min) stays
interrupted.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.ha_washdata import match_rules
from custom_components.ha_washdata.const import TerminationReason
from custom_components.ha_washdata.cycle_detector import (
    STATE_FINISHED,
    STATE_INTERRUPTED,
    STATE_OFF,
    CycleDetector,
    CycleDetectorConfig,
)
from custom_components.ha_washdata.manager import WashDataManager

RINSE_S, QUICK_S = 400.0, 2870.0
LIMITS = {"interrupted_min_s": 150, "completion_min_s": 900}


def _ended(duration: float, label: str | None, *, status: str = "interrupted",
           reason: Any = TerminationReason.TIMEOUT) -> dict[str, Any]:
    return {"status": status, "termination_reason": reason, "duration": duration,
            "profile_name": label}


@pytest.mark.parametrize(
    ("cycle", "programme_s", "expected"),
    [
        (_ended(400.0, "Rinse"), RINSE_S, True),                       # the reported case
        (_ended(670.0, "Rinse", reason=TerminationReason.SMART), RINSE_S, True),
        (_ended(250.0, "Rinse"), RINSE_S, True),                       # 0.63 of it
        (_ended(648.0, "Quick wash"), QUICK_S, False),                 # cancelled: 23%
        (_ended(400.0, None), RINSE_S, False),                         # no label
        (_ended(400.0, "Rinse", reason=TerminationReason.TERMINAL_DROP), RINSE_S, False),
        (_ended(400.0, "Rinse", reason=TerminationReason.USER), RINSE_S, False),
        (_ended(400.0, "Rinse", reason=TerminationReason.FORCE_STOPPED), RINSE_S, False),
        (_ended(120.0, "Rinse"), 200.0, False),                        # a false start
        (_ended(950.0, "Rinse"), RINSE_S, False),                      # not the minimum
        (_ended(400.0, "Rinse", status="completed"), RINSE_S, False),  # nothing to do
        (_ended(400.0, "Rinse"), None, False),                         # no length known
        (_ended(400.0, "Rinse"), float("nan"), False),
    ],
)
def test_the_rule(cycle: dict[str, Any], programme_s: Any, expected: bool) -> None:
    assert match_rules.completed_by_programme(cycle, programme_s, **LIMITS) is expected


def test_the_detector_shows_finished_only_from_interrupted() -> None:
    from datetime import datetime, timezone

    det = CycleDetector(
        config=CycleDetectorConfig(min_power=2.0, off_delay=180),
        on_state_change=lambda _o, _n: None, on_cycle_end=lambda _c: None,
    )
    now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
    det._state = STATE_INTERRUPTED
    assert det.count_end_as_finished(now) is True
    assert det.state == STATE_FINISHED
    det._state = STATE_OFF
    assert det.count_end_as_finished(now) is False
    assert det.state == STATE_OFF


# --------------------------------------------------------------------- the manager

def _result(profile: str, conf: float = 0.9) -> Any:
    return MagicMock(
        best_profile=profile, confidence=conf, member_confidence=None,
        label_confidence=conf, ambiguity_margin=0.4, is_ambiguous=False,
        ranking=[{"name": profile}],
    )


@pytest.fixture
def manager(hass: Any) -> WashDataManager:
    entry = MagicMock()
    entry.entry_id = "e725"
    entry.title = "Dishwasher"
    entry.options = {"power_sensor": "sensor.p", "device_type": "dishwasher"}
    entry.data = {}
    hass.config_entries.async_get_entry = MagicMock(return_value=entry)
    with patch("custom_components.ha_washdata.manager.ProfileStore"), patch(
        "custom_components.ha_washdata.manager.CycleDetector"
    ):
        mgr = WashDataManager(hass, entry)
    ps = mgr.profile_store
    ps.get_suggestions = MagicMock(return_value={})
    ps.get_profiles = MagicMock(return_value={
        "Rinse": {"avg_duration": RINSE_S}, "Quick wash": {"avg_duration": QUICK_S},
    })
    ps.async_add_cycle = AsyncMock()
    ps.async_clear_active_cycle = AsyncMock()
    ps.async_rebuild_envelope = AsyncMock()
    ps.async_save = AsyncMock()
    mgr._run_post_cycle_processing = AsyncMock()
    mgr._learning_confidence = 0.6
    mgr.learning_manager.process_cycle_end = MagicMock()
    mgr.detector.config.interrupted_min_seconds = 150
    mgr.detector.config.completion_min_seconds = 900
    mgr._current_program = "detecting..."
    return mgr


def _cycle(duration: float) -> dict[str, Any]:
    return {
        "id": "c1", "start_time": "2026-05-01T08:00:00+00:00", "duration": duration,
        "status": "interrupted", "termination_reason": TerminationReason.TIMEOUT,
        "power_data": [[i * 20.0, 1500.0] for i in range(int(duration // 20))],
    }


async def test_a_labelled_rinse_is_stored_and_shown_as_finished(
    hass: Any, manager: WashDataManager
) -> None:
    manager.profile_store.async_match_profile = AsyncMock(return_value=_result("Rinse"))
    cycle = _cycle(400.0)
    await manager._async_process_cycle_end(cycle)
    await hass.async_block_till_done()
    assert cycle["profile_name"] == "Rinse"
    assert cycle["status"] == "completed"
    stored = manager.profile_store.async_add_cycle.call_args.args[0]
    assert stored["status"] == "completed"
    manager.detector.count_end_as_finished.assert_called_once()


async def test_a_cancelled_long_programme_stays_interrupted(
    hass: Any, manager: WashDataManager
) -> None:
    manager.profile_store.async_match_profile = AsyncMock(return_value=_result("Quick wash"))
    cycle = _cycle(648.0)
    await manager._async_process_cycle_end(cycle)
    await hass.async_block_till_done()
    assert cycle["profile_name"] == "Quick wash"
    assert cycle["status"] == "interrupted"
    manager.detector.count_end_as_finished.assert_not_called()


async def test_an_unlabelled_short_run_stays_interrupted(
    hass: Any, manager: WashDataManager
) -> None:
    manager.profile_store.async_match_profile = AsyncMock(return_value=_result("Rinse", 0.3))
    cycle = _cycle(400.0)
    await manager._async_process_cycle_end(cycle)
    await hass.async_block_till_done()
    assert not cycle.get("profile_name")
    assert cycle["status"] == "interrupted"
    manager.detector.count_end_as_finished.assert_not_called()
