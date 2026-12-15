# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PR #558 review (r13 B25): the Playground's synthetic quiet tail fed its 0 W
readings every 30 s as sensor reports, so they trained the detector's cadence. On a
120 s plug the pause and end gates (three times that cadence) shrank toward 90 s
and the replay could close a cycle earlier than live, where the plug's own reports
(or the watchdog's keepalives, which never train it) leave the cadence at 120 s.
The tail stands in for whatever the plug sent after the recorded trace, so it
advances everything a report does except the cadence estimate.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import MagicMock

from custom_components.ha_washdata import playground
from custom_components.ha_washdata.cycle_detector import CycleDetector, CycleDetectorConfig
from custom_components.ha_washdata.profile_store import ProfileStore

T0 = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)


def _cfg() -> CycleDetectorConfig:
    return CycleDetectorConfig(
        min_power=2.0, off_delay=1800, device_type="washing_machine",
        start_threshold_w=5.0, stop_threshold_w=2.0,
    )


def test_a_reading_that_does_not_train_the_cadence_leaves_it() -> None:
    det = CycleDetector(_cfg(), lambda *_a: None, lambda *_a: None)
    for i in range(12):
        det.process_reading(500.0, T0 + timedelta(seconds=120 * i))
    before = list(det._recent_dts)  # noqa: SLF001
    last = T0 + timedelta(seconds=120 * 11)
    for k in range(1, 6):
        det.process_reading(0.0, last + timedelta(seconds=30 * k), cadence=False)
    assert det._recent_dts == before  # noqa: SLF001
    det.process_reading(0.0, last + timedelta(seconds=270))
    assert det._recent_dts[-1] == 120.0  # noqa: SLF001  (a report still trains it)


def test_the_replay_tail_keeps_the_plugs_own_cadence() -> None:
    pts = [[float(t), 500.0] for t in range(0, 2401, 120)]
    cycle: dict[str, Any] = {
        "id": "c", "start_time": T0.isoformat(), "duration": 2400.0,
        "status": "completed", "power_data": pts,
    }
    store = ProfileStore(MagicMock(), "sim")
    sim = playground._DetailSim(  # noqa: SLF001
        cycle, _cfg(), None, store, {}, None, compute_series=False,
    )
    sim.step(0, sim.n_readings)
    det = sim.detector
    before = list(det._recent_dts)  # noqa: SLF001
    assert before and min(before) == 120.0
    last = sim.readings[-1][0]
    for k in range(1, 8):
        sim.tail_step(last + timedelta(seconds=30 * k))
    assert det._recent_dts == before  # noqa: SLF001
