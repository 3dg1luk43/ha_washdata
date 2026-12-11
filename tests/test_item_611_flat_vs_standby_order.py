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
"""Item 611 (PR #558 review): in a silent gap the live watchdog asks for the
flat-power stop and then the standby close on every tick, in time order. The
replay ran the one flat-power tick before every standby tick, so a standby
close due earlier in the gap was replayed as the later flat-power stop."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from custom_components.ha_washdata.const import STATE_OFF, STATE_RUNNING
from custom_components.ha_washdata.playground import _DetailSim

T0 = datetime(2026, 11, 6, 13, 0, tzinfo=timezone.utc)


class _Detector:
    def __init__(self, flat_due: datetime, standby_from: datetime) -> None:
        self.state = STATE_RUNNING
        self.calls: list[tuple[str, datetime]] = []
        self._flat_due, self._standby_from = flat_due, standby_from

    def flat_power_due_at(self):
        return self._flat_due if self.state == STATE_RUNNING else None

    def check_flat_power(self, ts):
        self.calls.append(("flat", ts))
        if self.state == STATE_RUNNING and ts >= self._flat_due:
            self.state = STATE_OFF
            return True
        return False

    def check_standby_band(self, ts):
        self.calls.append(("standby", ts))
        if self.state == STATE_RUNNING and ts >= self._standby_from:
            self.state = STATE_OFF
            return True
        return False

    def is_waiting_low_power(self):
        return False


def _sim(det: _Detector) -> _DetailSim:
    sim = object.__new__(_DetailSim)
    sim.detector = det
    sim.watchdog_s = 30.0
    sim._last_real = (T0, 2.0)  # noqa: SLF001
    sim._report = (T0, 2.0)  # noqa: SLF001
    sim.base = T0
    sim.cursor = {}
    sim._sample = lambda _ts: None  # noqa: SLF001
    sim._last_end = None  # noqa: SLF001
    # The live watchdog's own phase: started when the cycle ran, 15 s off the
    # last report here (PR #558 review).
    sim._wd_next = T0 + timedelta(seconds=15)  # noqa: SLF001
    return sim


def test_an_earlier_standby_close_wins() -> None:
    det = _Detector(flat_due=T0 + timedelta(seconds=600), standby_from=T0 + timedelta(seconds=100))
    _sim(det)._watchdog_ticks(T0 + timedelta(seconds=900))  # noqa: SLF001
    assert det.calls[-1] == ("standby", T0 + timedelta(seconds=105))


def test_an_earlier_flat_stop_still_wins() -> None:
    det = _Detector(flat_due=T0 + timedelta(seconds=100), standby_from=T0 + timedelta(seconds=300))
    _sim(det)._watchdog_ticks(T0 + timedelta(seconds=900))  # noqa: SLF001
    assert det.calls[-1] == ("flat", T0 + timedelta(seconds=105))


def test_on_one_tick_the_flat_stop_goes_first() -> None:
    at = T0 + timedelta(seconds=105)
    det = _Detector(flat_due=at, standby_from=at)
    _sim(det)._watchdog_ticks(T0 + timedelta(seconds=900))  # noqa: SLF001
    assert det.calls[-1] == ("flat", at)


def test_the_standby_close_is_on_the_watchdogs_own_phase() -> None:
    """PR #558 review (r15): a 30 s watchdog ticking 5 s after each half minute
    since the standby report, the next report 610 s after it. Live, the tick at
    +605 s closes on the strict 600 s window; the mean phase (+585, +615) checked
    too early and then after the report."""
    det = _Detector(flat_due=T0 + timedelta(hours=1), standby_from=T0 + timedelta(seconds=601))
    sim = _sim(det)
    sim._wd_next = T0 + timedelta(seconds=5)  # noqa: SLF001
    sim._watchdog_ticks(T0 + timedelta(seconds=610))  # noqa: SLF001
    assert det.calls[-1] == ("standby", T0 + timedelta(seconds=605))
    assert det.state == STATE_OFF
