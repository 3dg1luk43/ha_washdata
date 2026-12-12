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
"""Register item 722: the dishwasher drying and pump-out holds need a trusted program.

The detector holds the matcher's per-check best guess whether or not the manager
committed it. The drying-phase protection (defer until 85% of the expected length,
confidence gate bypassed) and the pump-out wait (until expected + 30 min) read that
guess, so a 6.7 min Rinse the matcher only guessed was a 178 min Eco (similarity
0.22, never committed) ran ~96 min past its end on the shipped defaults. Both holds
now require a committed program or a guess at the match threshold (a real Eco not
yet committed, held at 0.658, still needs it). The manager also sets the commit flag
for a hand-picked program and after a restart.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from custom_components.ha_washdata.const import (
    DEVICE_TYPE_DISHWASHER,
    DISHWASHER_END_SPIKE_MIN_PROGRESS,
    STATE_RUNNING,
)
from custom_components.ha_washdata.cycle_detector import (
    STATE_ENDING,
    CycleDetector,
    CycleDetectorConfig,
)
from custom_components.ha_washdata.manager import WashDataManager

ECO_S = 10690.0  # the guessed program: 178 min
RINSE_S = 400.0  # what actually ran
BASE = datetime(2026, 2, 4, 22, 47, tzinfo=timezone.utc)


def _detector() -> tuple[CycleDetector, list[dict[str, Any]]]:
    done: list[dict[str, Any]] = []
    cfg = CycleDetectorConfig(
        min_power=2.0, off_delay=180, min_off_gap=3600, stop_threshold_w=1.2,
        start_threshold_w=3.0, device_type=DEVICE_TYPE_DISHWASHER,
        completion_min_seconds=60, end_energy_threshold=0.05,
        start_energy_threshold=0.01, start_duration_threshold=1.0,
    )
    det = CycleDetector(config=cfg, on_state_change=lambda _o, _n: None, on_cycle_end=done.append)
    return det, done


def _run_rinse(det: CycleDetector, *, committed: bool, quiet_s: float) -> None:
    """A 400 s run, guessed to be Eco at 0.22, then 0 W every 30 s."""
    for t in range(0, int(RINSE_S) + 1, 30):
        det.process_reading(1500.0, BASE + timedelta(seconds=t))
        if t == 300:
            det.set_match_committed(committed)
            det.update_match(("Eco", 0.22, ECO_S, None, False))
    for t in range(int(RINSE_S) + 30, int(RINSE_S + quiet_s) + 1, 30):
        det.process_reading(0.0, BASE + timedelta(seconds=t))


def test_uncommitted_guess_does_not_hold_a_short_cycle() -> None:
    """The reproducer: the end comes after the 60 min quiet wait, not at 85% of Eco."""
    det, done = _detector()
    _run_rinse(det, committed=False, quiet_s=4200.0)
    assert len(done) == 1, f"still {det.state} after 70 min of quiet"
    end = datetime.fromisoformat(str(done[0]["end_time"])) if isinstance(
        done[0]["end_time"], str) else done[0]["end_time"]
    assert (end - BASE).total_seconds() < ECO_S * DISHWASHER_END_SPIKE_MIN_PROGRESS


def test_committed_program_keeps_the_drying_hold() -> None:
    """The protection's own case: a committed long program still defers its end."""
    det, done = _detector()
    _run_rinse(det, committed=True, quiet_s=4200.0)
    assert done == []
    assert det.state == STATE_ENDING


def _ending(committed: bool, similarity: float = 0.22) -> CycleDetector:
    det, _ = _detector()
    det._state = STATE_ENDING
    det._matched_profile = "Eco"
    det._expected_duration = ECO_S
    det._last_match_confidence = similarity
    det._current_cycle_start = BASE
    det.set_match_committed(committed)
    return det


@pytest.mark.parametrize("frac", [0.5, 0.9])
def test_both_dishwasher_holds_need_the_commit(frac: float) -> None:
    """Below 85% the drying hold, between 85% and expected + 30 min the pump-out
    wait: an uncommitted guess opens neither, so the gate does not just move the hold."""
    assert _ending(committed=True)._should_defer_finish(ECO_S * frac) is True
    assert _ending(committed=False)._should_defer_finish(ECO_S * frac) is False


def test_an_uncommitted_guess_at_the_match_threshold_keeps_the_hold() -> None:
    """The corpus case the commit gate alone broke: a real Eco, not yet committed when
    its drying phase began, guessed at 0.658; without the hold it ended 42 min early."""
    det = _ending(committed=False, similarity=0.658)
    assert det._should_defer_finish(8717.0) is True
    thr = det._config.match_confidence_threshold
    assert _ending(committed=False, similarity=thr)._should_defer_finish(8717.0) is True
    assert _ending(committed=False, similarity=thr - 0.01)._should_defer_finish(8717.0) is False


# --------------------------------------------------------------------------- manager

PROGRAM = "Eco"


@pytest.fixture
def manager(hass: HomeAssistant) -> WashDataManager:
    entry = MagicMock()
    entry.entry_id = "test_item_722"
    entry.title = "Dishwasher"
    entry.options = {"power_sensor": "sensor.test_power", "device_type": "dishwasher"}
    entry.data = {}
    hass.config_entries.async_get_entry = MagicMock(return_value=entry)
    with (
        patch("custom_components.ha_washdata.manager.ProfileStore"),
        patch("custom_components.ha_washdata.manager.CycleDetector"),
    ):
        mgr = WashDataManager(hass, entry)
    mgr.profile_store.get_suggestions = MagicMock(return_value={})
    mgr.profile_store.get_past_cycles = MagicMock(return_value=[])
    mgr.profile_store.get_profiles = MagicMock(return_value={PROGRAM: {"avg_duration": ECO_S}})
    mgr.profile_store.get_profile = MagicMock(
        side_effect=lambda n: {"avg_duration": ECO_S} if n == PROGRAM else None
    )
    mgr.profile_store.async_set_armed_program = AsyncMock()
    mgr.profile_store.get_armed_program = MagicMock(return_value=None)
    mgr.profile_store.async_clear_active_cycle = AsyncMock()
    mgr.profile_store.get_last_active_save = MagicMock(return_value=dt_util.now())
    mgr._start_watchdog = MagicMock()
    mgr._maybe_arm_door_end_dwell_if_open = MagicMock()
    mgr._notify_update = MagicMock()
    mgr._update_estimates = MagicMock()
    mgr._update_remaining_only = MagicMock()
    mgr.detector.state = STATE_RUNNING
    return mgr


def _last_commit(mgr: WashDataManager) -> bool:
    return mgr.detector.set_match_committed.call_args_list[-1].args[0]


def test_a_hand_picked_program_is_not_flagged_committed(manager: WashDataManager) -> None:
    """Until a pick lands, the detector still holds the old guess, which the holds
    must judge by its own similarity; the pick's match carries 1.0 once it lands."""
    assert manager.set_manual_program(PROGRAM) is True
    assert _last_commit(manager) is False
    manager.clear_manual_program()
    assert _last_commit(manager) is False


def test_a_pick_keeps_the_hold_once_it_lands() -> None:
    """The manual match tuple's similarity 1.0 clears the threshold uncommitted."""
    det = _ending(committed=False, similarity=1.0)
    assert det._should_defer_finish(ECO_S * 0.5) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("committed", "manual", "expected"),
    [(PROGRAM, False, True), (None, False, False), (None, True, False)],
)
async def test_restart_restores_the_commit_flag(
    manager: WashDataManager, committed: str | None, manual: bool, expected: bool
) -> None:
    """The flag is not in the detector snapshot; the restore path sets it."""
    now = dt_util.now()
    snap = {
        "state": STATE_RUNNING, "sub_state": "Restored",
        "current_cycle_start": now.isoformat(), "power_readings": [],
        "accumulated_energy_wh": 0.0, "time_above": 60.0, "time_below": 0.0,
        "cycle_max_power": 1500.0, "last_active_time": now.isoformat(),
        "expected_duration": ECO_S, "matched_profile": PROGRAM,
        "state_enter_time": now.isoformat(), "manual_program": manual,
        "manual_program_name": PROGRAM if manual else None, "notified_start": True, "start_event_fired": True,
        "is_user_paused": False, "user_pause_start": None,
        "total_user_paused_seconds": 0.0,
        "committed_program": committed, "committed_program_duration": ECO_S,
    }
    manager.profile_store.get_active_cycle = MagicMock(return_value=snap)
    manager.detector.matched_profile = PROGRAM
    manager.detector.expected_duration_seconds = ECO_S
    await manager._attempt_state_restoration()
    assert _last_commit(manager) is expected
