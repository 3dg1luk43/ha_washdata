# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Register items 742 and 744: the standby band on the watchdog tick (item 611).

The tick (``CycleDetector.check_standby_band``) carried the last reading's level
forward and counted the reading before the 600 s window as part of it. It ran on
every watchdog tick, so two things went wrong whenever the plug had reported
inside the window:

* 742: the boundary reading set the plateau. A Quick Wash whose last programme
  reading (6.2 W) sat just before the window failed the near-stop tier on it, closed
  on the loose tier and was trimmed at 6.82 W: stored 626 of 707 s.
* 744: on a plug reporting every ~2 min the tick ran between every pair of reports
  and skipped the readings path's minimum of 3 readings and its 90% coverage test:
  a 1-3 W soak past a shorter match closed 37.6 min before the programme end.

Fix: the tick runs only once the sensor has sent nothing for a whole window
(``_last_real_reading_time``), so the window holds no reading of the plug's and the
boundary is its last one. A plug that is still reporting is the readings path's.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from custom_components.ha_washdata.const import (
    STANDBY_BAND_WINDOW_S,
    STATE_RUNNING,
    TerminationReason,
)
from custom_components.ha_washdata.cycle_detector import (
    CycleDetector,
    CycleDetectorConfig,
    MatchContext,
)
from custom_components.ha_washdata.detector_config import build_detector_config

T0 = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)


def _washer(stop: float) -> CycleDetectorConfig:
    return CycleDetectorConfig(
        min_power=2.0,
        off_delay=1800,
        device_type="washing_machine",
        stop_threshold_w=stop,
        start_threshold_w=10.0,
        min_off_gap=1800,
        completion_min_seconds=300,
    )


class _Run:
    """A washer detector fed (offset, watts) reports, with a watchdog tick every
    30 s between them, as the manager's watchdog asks the tick."""

    def __init__(self, cfg: CycleDetectorConfig, expected: float) -> None:
        self.ends: list[dict[str, Any]] = []
        self.closed_at: float | None = None
        self.match = MatchContext("Quick", 0.9, expected)
        self.det = CycleDetector(cfg, lambda *_: None, self.ends.append)
        self.t = 0.0

    def report(self, at: float, watts: float) -> None:
        self.ticks_until(at)
        self.det.process_reading(watts, T0 + timedelta(seconds=at))
        if not self.ends:
            self.det.update_match(self.match)
        self.t = at

    def ticks_until(self, until: float) -> None:
        tick = self.t + 30.0
        while tick < until and not self.ends:
            if self.det.check_standby_band(T0 + timedelta(seconds=tick)):
                self.closed_at = tick
            tick += 30.0


def _dense(run: _Run, start: float, end: float, watts: float) -> None:
    at = start
    while at < end:
        run.report(at, watts)
        at += 30.0


def test_the_quick_wash_stores_its_programme() -> None:
    """742: a 6.2 W last programme reading, one standby report (2.5 W on a 2 W
    stop), then silence. HEAD closed it on the loose tier at 2 x expected with a
    6.82 W trim ceiling, which cut the 6.2 W and 3.3 W programme readings (stored
    480 s). Now the tick waits for a window without a report and then judges the
    standby alone: the near-stop tier, trimmed at 3.0 W."""
    run = _Run(_washer(2.0), expected=600.0)
    _dense(run, 0.0, 150.0, 2000.0)
    _dense(run, 150.0, 330.0, 300.0)
    _dense(run, 330.0, 510.0, 50.0)
    run.report(510.0, 3.3)
    run.report(540.0, 3.3)
    run.report(560.0, 6.2)  # the programme's last activity
    run.report(680.0, 2.5)  # the standby, reported once
    run.ticks_until(3600.0)
    assert [e["status"] for e in run.ends] == ["completed"]
    assert run.ends[0]["termination_reason"] == TerminationReason.TIMEOUT
    assert run.closed_at is not None and run.closed_at > 680.0 + STANDBY_BAND_WINDOW_S
    # The programme up to its 6.2 W reading is kept; only the standby is trimmed.
    assert run.ends[0]["duration"] >= 560.0


def test_a_sparse_plug_still_reporting_never_closes_on_the_tick() -> None:
    """744: a soak at 1.5-2.5 W (stop 0.8 W) past a shorter match, reported every
    125 s. Its window never holds a reading 90% of it old, so the readings path
    waits; HEAD's tick closed it 10 min in, between two reports. The programme then
    resumes: one cycle, still running."""
    run = _Run(_washer(0.8), expected=1200.0)
    _dense(run, 0.0, 600.0, 2000.0)
    _dense(run, 600.0, 1500.0, 300.0)
    levels = (1.5, 2.5, 1.8, 2.2, 1.6, 2.4, 1.7, 2.3)
    for k, watts in enumerate(levels):
        run.report(1500.0 + 125.0 * k, watts)
    _dense(run, 1500.0 + 125.0 * len(levels), 2700.0, 300.0)
    assert run.closed_at is None
    assert run.ends == []
    assert run.det.state == STATE_RUNNING


def test_the_held_level_before_a_drop_does_not_close_early() -> None:
    """The window held at 4.5 W from a report before it, then a drop to 2.5 W
    reported inside it: HEAD read the boundary as the window's start and closed on
    the near-stop tier 6 min after the drop. Now not before the drop's report is a
    whole window old."""
    run = _Run(_washer(2.0), expected=800.0)
    _dense(run, 0.0, 600.0, 2000.0)
    _dense(run, 600.0, 900.0, 50.0)
    run.report(900.0, 4.5)
    run.report(1150.0, 2.5)
    run.ticks_until(3600.0)
    assert run.closed_at is not None
    assert run.closed_at > 1150.0 + STANDBY_BAND_WINDOW_S


DRAIN_W = 15.0
STANDBY_W = 1.7  # under Min Power (2.0 W): the watchdog may inject keepalives


def _match_dw() -> tuple[Any, ...]:
    return ("Eco", 0.85, 3600.0, None, False, False, False, False, None, None, 1800.0, 0.0)


def _dishwasher() -> CycleDetector:
    """The item 611 shape: heating, the pump, drying at the standby draw, the
    pump-out at 3300 s, then the standby reported once at 3360 s."""
    cfg = build_detector_config({"min_power": 2.0}, {}, "dishwasher")
    det = CycleDetector(
        cfg, lambda *_: None, lambda _d: None, profile_matcher=lambda _r: _match_dw()
    )
    for at, watts in (
        (0, 2000.0), (600, 50.0), (1500, STANDBY_W), (3300, DRAIN_W), (3360, STANDBY_W)
    ):
        det.process_reading(watts, T0 + timedelta(seconds=at))
        det.update_match(_match_dw())
    return det


def _at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def test_a_silent_plug_closes_one_window_after_its_last_report() -> None:
    det = _dishwasher()
    assert not det.check_standby_band(_at(3360 + STANDBY_BAND_WINDOW_S))
    assert det.check_standby_band(_at(3360 + STANDBY_BAND_WINDOW_S + 30))


def test_a_keepalive_does_not_restart_the_silence() -> None:
    """The watchdog's keepalive repeats the last value; it is not the plug."""
    det = _dishwasher()
    det.process_reading(STANDBY_W, _at(3660), synthetic=True)
    assert det.check_standby_band(_at(3360 + STANDBY_BAND_WINDOW_S + 30))


def test_a_report_restarts_the_silence() -> None:
    det = _dishwasher()
    det.process_reading(STANDBY_W, _at(3660))
    assert not det.check_standby_band(_at(3360 + STANDBY_BAND_WINDOW_S + 30))
    assert det.check_standby_band(_at(3660 + STANDBY_BAND_WINDOW_S + 30))


def test_no_report_seen_means_no_close_on_the_tick() -> None:
    """A detector restored from a snapshot has not heard the sensor yet
    (``_last_real_reading_time`` is None): no close on the tick until it has, and
    then one window after that report (the manager's setup read)."""
    det = _dishwasher()
    restored = CycleDetector(
        build_detector_config({"min_power": 2.0}, {}, "dishwasher"),
        lambda *_: None, lambda _d: None, profile_matcher=lambda _r: _match_dw(),
    )
    assert restored.restore_state_snapshot(det.get_state_snapshot())
    restored.update_match(_match_dw())
    assert restored._last_real_reading_time is None  # noqa: SLF001
    assert not restored.check_standby_band(_at(3360 + 900))
    restored.process_reading(STANDBY_W, _at(3360 + 900))
    assert not restored.check_standby_band(_at(3360 + 900 + STANDBY_BAND_WINDOW_S))
    assert restored.check_standby_band(_at(3360 + 900 + STANDBY_BAND_WINDOW_S + 30))
