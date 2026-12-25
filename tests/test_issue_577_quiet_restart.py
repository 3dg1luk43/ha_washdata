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
"""Issue #577: a resume (the Resume button, or the door closing on a door pause)
restarts the quiet clock. The quiet tallies kept accruing through the pause, so a
pause longer than the end wait ended the cycle on the first quiet reading after
it, before the appliance had restarted."""
from __future__ import annotations

from datetime import timedelta

from homeassistant.util import dt as dt_util

from custom_components.ha_washdata.const import STATE_ANTI_WRINKLE
from custom_components.ha_washdata.cycle_detector import (
    CycleDetector,
    CycleDetectorConfig,
)


def _detector() -> CycleDetector:
    cfg = CycleDetectorConfig(
        min_power=2.0,
        off_delay=600,
        stop_threshold_w=4.0,
        start_threshold_w=5.0,
        completion_min_seconds=60,
    )
    return CycleDetector(cfg, lambda _old, _new: None, lambda _data: None)


def test_a_resume_restarts_the_quiet_clock() -> None:
    det = _detector()
    t = dt_util.utcnow()
    for i in range(20):
        det.process_reading(300.0, t + timedelta(seconds=30 * i))
    det.set_user_paused(True, t + timedelta(seconds=600))
    for i in range(20):
        det.process_reading(0.4, t + timedelta(seconds=630 + 30 * i))
    assert det._time_below_threshold > 500
    det.set_user_paused(False, t + timedelta(seconds=1230))
    assert det._time_below_threshold == 0.0
    assert det._time_below_threshold_gapfree == 0.0


def test_no_quiet_restart_once_the_cycle_has_closed() -> None:
    """ANTI_WRINKLE keeps the idle time it tracks for its true-off."""
    det = _detector()
    det._state = STATE_ANTI_WRINKLE
    det._user_paused = True
    det._time_below_threshold = 123.0
    det.set_user_paused(False)
    assert det._time_below_threshold == 123.0
