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
"""#541 (PR #558 review): the shape clock read a finished user pause at 0 W as
the programme's quiet. The programme-end event cuts those pauses out (items
511/514); the clock did not, so 300 s paused then 149 s of drum work read a
0 W median over its last 300 s and could close the wash mid-programme."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from custom_components.ha_washdata import const as C
from custom_components.ha_washdata.cycle_detector import CycleDetector, CycleDetectorConfig

T0 = datetime(2026, 9, 1, 10, 0, tzinfo=timezone.utc)


def _detector() -> CycleDetector:
    cfg = CycleDetectorConfig(
        min_power=2.0, off_delay=180, device_type="washing_machine",
        start_threshold_w=3.0, stop_threshold_w=1.2,
        match_interval=C.DEFAULT_PROFILE_MATCH_INTERVAL,
        anti_wrinkle_enabled=True,
    )
    return CycleDetector(cfg, lambda *_: None, lambda *_: None)


def _primed(pause: bool) -> tuple[CycleDetector, datetime]:
    det = _detector()
    rows: list[tuple[datetime, float]] = []
    for s in range(0, 1500, 10):
        rows.append((T0 + timedelta(seconds=s), 2000.0))  # heating
    for s in range(1500, 3000, 10):
        rows.append((T0 + timedelta(seconds=s), 100.0))  # drum
    for s in range(3000, 3300, 10):
        rows.append((T0 + timedelta(seconds=s), 0.0 if pause else 100.0))
    for s in range(3300, 3450, 10):
        rows.append((T0 + timedelta(seconds=s), 100.0))  # drum again
    det._power_readings = rows
    det._current_cycle_start = T0
    det._matched_tail_evidence = (False, False)
    det._expected_duration = 3000.0
    det._match_ambiguous = False
    det._match_prefix_ambiguous_full_shape = False
    det._user_pause_spans = [(3000.0, 300.0)] if pause else []
    det._shape_clock_memo = None
    return det, rows[-1][0]


def test_a_finished_user_pause_is_not_quiet_evidence() -> None:
    det, ts = _primed(pause=True)
    assert det._anticrease_shape_clock(ts, 3150.0) is False


def test_a_quiet_tail_still_opens_the_clock() -> None:
    det = _detector()
    rows = [(T0 + timedelta(seconds=s), 2000.0 if s < 1500 else 100.0) for s in range(0, 3000, 10)]
    rows += [(T0 + timedelta(seconds=s), 0.0) for s in range(3000, 3400, 10)]
    det._power_readings = rows
    det._current_cycle_start = T0
    det._matched_tail_evidence = (False, False)
    det._expected_duration = 3000.0
    det._match_ambiguous = False
    det._match_prefix_ambiguous_full_shape = False
    det._shape_clock_memo = None
    assert det._anticrease_shape_clock(rows[-1][0], 3390.0) is True


def test_a_lowered_stop_threshold_is_read_at_once() -> None:
    """PR #558 review round 10: the verdict was held for EVAL_S whatever the Stop
    Threshold it was read at; an options reload lowering Stop kept a quiet verdict
    the new threshold refuses."""
    det = _detector()
    rows = [(T0 + timedelta(seconds=s), 2000.0 if s < 1500 else 100.0) for s in range(0, 3000, 10)]
    rows += [(T0 + timedelta(seconds=s), 1.0) for s in range(3000, 3400, 10)]
    det._power_readings = rows
    det._current_cycle_start = T0
    det._matched_tail_evidence = (False, False)
    det._expected_duration = 3000.0
    det._match_ambiguous = False
    det._match_prefix_ambiguous_full_shape = False
    det._shape_clock_memo = None
    assert det._anticrease_shape_clock(rows[-1][0], 3390.0) is True
    det._config.stop_threshold_w = 0.3
    assert det._anticrease_shape_clock(rows[-1][0] + timedelta(seconds=1), 3391.0) is False
