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
"""Issue #561: an External End Trigger end must lead into anti-wrinkle.

A washer ended by its external trigger (a microphone hearing the end melody) went
to FINISHED, so the anti-crease tumbling a few minutes later passed the start gate
and opened a ghost cycle that merged with the next load. A Smart Termination or
timeout end of the same run went to ANTI_WRINKLE and absorbed the tumbling.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from custom_components.ha_washdata.const import (
    ANTI_WRINKLE_ELIGIBLE_REASONS,
    EndGate,
    TerminationReason,
)
from custom_components.ha_washdata.cycle_detector import (
    DEVICE_TYPE_DISHWASHER,
    DEVICE_TYPE_DRYER,
    DEVICE_TYPE_WASHER_DRYER,
    DEVICE_TYPE_WASHING_MACHINE,
    STATE_ANTI_WRINKLE,
    STATE_FINISHED,
    STATE_RUNNING,
    CycleDetector,
    CycleDetectorConfig,
)

BASE = datetime(2026, 12, 8, 11, 0, 0, tzinfo=timezone.utc)


def _at(s: float) -> datetime:
    return BASE + timedelta(seconds=s)


def _config(device_type: str, *, anti_wrinkle: bool = True) -> CycleDetectorConfig:
    # The reporter's thresholds (Schulthess WA8190, 0.6.2).
    return CycleDetectorConfig(
        min_power=2.4,
        off_delay=2634,
        min_off_gap=2634,
        device_type=device_type,
        start_threshold_w=3.6,
        stop_threshold_w=2.4,
        start_duration_threshold=32.7,
        start_energy_threshold=0.2,
        anti_wrinkle_enabled=anti_wrinkle,
        anti_wrinkle_max_power=400.0,
        anti_wrinkle_max_duration=3600.0,
    )


def _wash_then_trigger(device_type: str, *, anti_wrinkle: bool = True):
    ended: list[dict] = []
    det = CycleDetector(
        config=_config(device_type, anti_wrinkle=anti_wrinkle),
        on_state_change=lambda _o, _n: None,
        on_cycle_end=ended.append,
    )
    t = 0.0
    # 40 minutes of washing at 30 s cadence, then the final spin settles to 1 W.
    while t <= 2400:
        det.process_reading(450.0 + 40 * ((t // 30) % 3), _at(t))
        t += 30
    assert det.state == STATE_RUNNING
    det.process_reading(1.0, _at(t))
    t += 30
    det.process_reading(1.0, _at(t))
    with patch(
        "custom_components.ha_washdata.cycle_detector.utc_now", return_value=_at(t)
    ):
        det.user_stop(gate=EndGate.EXTERNAL)
    return det, ended, t


def test_external_is_an_anti_wrinkle_eligible_reason() -> None:
    assert TerminationReason.EXTERNAL in ANTI_WRINKLE_ELIGIBLE_REASONS


@pytest.mark.parametrize(
    "device_type",
    [DEVICE_TYPE_WASHING_MACHINE, DEVICE_TYPE_DRYER, DEVICE_TYPE_WASHER_DRYER],
)
def test_external_end_enters_anti_wrinkle_and_absorbs_the_tumbling(device_type) -> None:
    det, ended, t = _wash_then_trigger(device_type)
    assert len(ended) == 1
    assert ended[0]["termination_reason"] == TerminationReason.EXTERNAL
    assert det.state == STATE_ANTI_WRINKLE
    # Anti-crease tumbling 3 min later: 5-70 W bursts for 30 minutes.
    t += 180
    for i in range(60):
        det.process_reading(70.0 if i % 4 == 0 else 5.0, _at(t))
        t += 30
    assert det.state == STATE_ANTI_WRINKLE
    assert len(ended) == 1


def test_external_end_without_anti_wrinkle_still_finishes() -> None:
    det, ended, _t = _wash_then_trigger(DEVICE_TYPE_WASHING_MACHINE, anti_wrinkle=False)
    assert len(ended) == 1
    assert det.state == STATE_FINISHED


def test_external_end_on_a_dishwasher_still_finishes() -> None:
    det, ended, _t = _wash_then_trigger(DEVICE_TYPE_DISHWASHER)
    assert len(ended) == 1
    assert det.state == STATE_FINISHED
