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
"""Register item 753: Finish ("it finished, WashData missed it").

The stored end is always the natural one (the last activity; a dishwasher's
measured drying allowance), never the press. Only a Finish on an appliance that
was quiet at the press (below Stop for the Off Delay; a dishwasher also past its
pump-out or its trusted length) is ``user_finish``, which learning reads as a
finished run; any other Finish is ``user``, today's hand end.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from custom_components.ha_washdata import const as C
from custom_components.ha_washdata.const import (
    STATE_ANTI_WRINKLE,
    STATE_FINISHED,
    STATE_OFF,
    STATE_RUNNING,
    STATE_STARTING,
    EndGate,
    TerminationReason,
)
from custom_components.ha_washdata.cycle_detector import CycleDetector, CycleDetectorConfig

T0 = datetime(2026, 9, 1, 10, 0, tzinfo=timezone.utc)
WASH_S = 3600.0


def _cfg(device_type: str, **extra) -> CycleDetectorConfig:
    return CycleDetectorConfig(
        min_power=2.0,
        off_delay=int(C.DEFAULT_OFF_DELAY),  # 180 s
        device_type=device_type,
        interrupted_min_seconds=150,
        completion_min_seconds=600,
        start_duration_threshold=C.resolve_start_duration_default(device_type),
        min_off_gap=C.resolve_min_off_gap_default(device_type),
        start_energy_threshold=0.2,
        end_energy_threshold=C.DEFAULT_END_ENERGY_THRESHOLD,
        start_threshold_w=3.0,
        stop_threshold_w=1.2,
        match_interval=C.DEFAULT_PROFILE_MATCH_INTERVAL,
        match_confidence_threshold=C.DEFAULT_PROFILE_MATCH_THRESHOLD,
        **extra,
    )


def _match(expected: float):
    return ("Cotton", 0.8, expected, None, False, False, False, False, None, None, None, 0.0, None)


class _Run:
    """A detector fed at a 10 s cadence, with the host clock following the data."""

    def __init__(self, device_type: str = "washing_machine", matched: bool = True, **extra):
        self.ends: list[dict] = []
        self.det = CycleDetector(
            _cfg(device_type, **extra), lambda *_: None, self.ends.append,
            # 2x the wash, so Smart Termination stays out of the way.
            profile_matcher=(lambda _r: _match(2 * WASH_S)) if matched else None,
        )
        self.t = 0.0
        self._clock = patch(
            "homeassistant.util.dt.now", side_effect=lambda: T0 + timedelta(seconds=self.t)
        )
        self._clock.start()

    def feed(self, power: float, until: float, step: float = 10.0) -> None:
        while self.t < until:
            self.det.process_reading(power, T0 + timedelta(seconds=self.t))
            self.t += step

    def press(self, at: float, **kw) -> dict:
        self.t = at
        self.det.user_stop(**kw)
        assert len(self.ends) == 1, self.ends
        return self.ends[0]

    def close(self) -> None:
        self._clock.stop()


@pytest.fixture
def run():
    runs: list[_Run] = []

    def make(*a, **kw) -> _Run:
        runs.append(_Run(*a, **kw))
        return runs[-1]

    yield make
    # Newest first: each clock patch saved the one before it as the original, so
    # stopping them oldest first left a mock of dt_util.now behind for every later
    # test in the process (two runs in one test, PR #558 review round 21).
    for r in reversed(runs):
        r.close()


def test_a_quiet_finish_is_a_finished_run(run) -> None:
    r = run()
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 120)
    end = r.press(WASH_S + 1800)  # 30 min after the wash ended
    assert end["termination_reason"] == TerminationReason.USER_FINISH
    assert end["end_gate"] == EndGate.USER_FINISH
    assert end["status"] == "completed"
    assert end["duration"] == pytest.approx(WASH_S - 10, abs=1)  # its last activity


def test_a_finish_while_drawing_is_a_plain_hand_end(run) -> None:
    r = run()
    r.feed(500.0, WASH_S)
    end = r.press(WASH_S)
    assert end["termination_reason"] == TerminationReason.USER
    assert end["end_gate"] == EndGate.USER_FINISH
    assert end["duration"] >= WASH_S - 10


def test_a_quiet_shorter_than_the_off_delay_is_not_trusted(run) -> None:
    r = run()
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 30)
    end = r.press(WASH_S + 60)  # 70 s after the last activity, Off Delay 180 s
    assert end["termination_reason"] == TerminationReason.USER


def test_the_quiet_runs_from_the_first_low_reading(run) -> None:
    """PR #558 review: a change-only plug's last high reading held until its
    first low one, so the quiet starts there, not at the last activity."""
    r = run()
    r.feed(500.0, WASH_S)
    r.t = WASH_S + 250
    r.det.process_reading(0.0, T0 + timedelta(seconds=r.t))
    end = r.press(WASH_S + 255)  # 255 s after the last high, 5 s after the drop
    assert end["termination_reason"] == TerminationReason.USER


def test_a_finish_in_a_verified_pause_is_not_trusted(run) -> None:
    r = run()
    r.feed(500.0, WASH_S)
    r.det.set_user_paused(True)
    r.det.set_verified_pause(True)
    r.feed(0.0, WASH_S + 600)
    end = r.press(WASH_S + 900)
    assert end["termination_reason"] == TerminationReason.USER


def test_an_unmatched_finish_ends_at_its_last_activity(run) -> None:
    """No expected duration, so no tail cap: before 753 the whole wait was banked."""
    r = run(matched=False)
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 120)
    end = r.press(WASH_S + 2400)
    assert end["duration"] == pytest.approx(WASH_S - 10, abs=1)
    assert end["termination_reason"] == TerminationReason.USER_FINISH


@pytest.mark.parametrize(
    ("spike", "floor", "trusted"),
    [(True, None, True), (False, None, False), (False, 0.5 * WASH_S, True),
     (False, 3 * WASH_S, False)],
    ids=["pump-out", "neither", "past-floor", "under-floor"],
)
def test_a_dishwasher_finish_needs_its_pump_out_or_its_trusted_length(
    run, spike: bool, floor: float | None, trusted: bool
) -> None:
    r = run("dishwasher")
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 120)
    r.det._end_spike_seen = spike  # noqa: SLF001
    # The terminal pump-out: late enough for the tail cap's 0.90 test.
    r.det._end_spike_duration = r.det._expected_duration  # noqa: SLF001
    r.det._matched_trusted_min_s = floor  # noqa: SLF001
    # Past the 7200 s expected end, which caps an unmeasured drying phase.
    end = r.press(2 * WASH_S + 600)
    expected = TerminationReason.USER_FINISH if trusted else TerminationReason.USER
    assert end["termination_reason"] == expected
    assert end["duration"] <= 2 * WASH_S  # the drying allowance, never the press


@pytest.mark.parametrize("quiet", [True, False], ids=["trusted", "drawing"])
def test_a_dryer_finish_goes_into_its_anti_wrinkle_watch(run, quiet: bool) -> None:
    r = run("dryer", anti_wrinkle_enabled=True)
    r.feed(500.0, WASH_S)
    if quiet:
        r.feed(0.0, WASH_S + 600)
    r.press(r.t)
    assert r.det.state == STATE_ANTI_WRINKLE


def test_a_next_load_leaves_the_watch_after_a_finish_while_heating(run) -> None:
    """Final review of 753: a Finish pressed while the heater ran set the tail
    floor to twice the heating power, and every reading under the floor reset
    the exit, so the next load went unseen until the 2 h safety exit."""
    r = run("dryer", anti_wrinkle_enabled=True)
    r.feed(2000.0, WASH_S)
    r.press(r.t)
    assert r.det.state == STATE_ANTI_WRINKLE
    r.feed(2000.0, r.t + 600)
    assert r.det.state in (STATE_STARTING, STATE_RUNNING)


def test_a_press_with_no_cycle_stores_nothing(run) -> None:
    r = run()
    assert r.det.state == STATE_OFF
    r.det.user_stop()
    assert r.ends == []
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 4000)  # ends by itself
    assert len(r.ends) == 1 and r.det.state in (STATE_FINISHED, STATE_OFF)
    r.det.user_stop()
    assert len(r.ends) == 1


def test_the_external_trigger_keeps_its_rule(run) -> None:
    """Register 640: the External End Trigger is a natural end with today's tail rule."""
    r = run(matched=False)
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 120)
    end = r.press(WASH_S + 2400, gate=EndGate.EXTERNAL)
    assert end["termination_reason"] == TerminationReason.EXTERNAL
    assert end["end_gate"] == EndGate.EXTERNAL
    assert end["duration"] >= WASH_S + 2400 - 10  # unmatched: no cap, as before


@pytest.mark.parametrize("press_at, trusted", [(191.0, False), (211.0, True)])
def test_an_accepted_pulse_is_not_quiet_for_the_finish(run, press_at, trusted) -> None:
    """PR #558 review (round 9): 170 s quiet, a 20 s dryer pulse the end gates do not
    count as quiet (#474), then quiet again. Finish wants the Off Delay (180 s) on
    the same clock, so at 191 s it is 171 s of quiet, not trusted; at 211 s it is."""
    r = run("dryer")
    r.feed(500.0, WASH_S)
    r.feed(0.0, WASH_S + 170)
    r.feed(60.0, WASH_S + 190)  # readings at +170 and +180, low again at +190
    r.feed(0.0, WASH_S + 191, step=1.0)
    assert r.det._quiet_pulse_spans  # noqa: SLF001 - the pulse was accepted
    end = r.press(WASH_S + press_at)
    assert (end["termination_reason"] == TerminationReason.USER_FINISH) is trusted
