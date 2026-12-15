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
    # Stated lengths, no labelled run yet: the length is the profile's own.
    ps.get_profile_median_duration = MagicMock(return_value=None)
    ps.get_profile_labeled_count = MagicMock(return_value=0)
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


# ------------------------------------------- the detector's display (review of 725)

def _short_run(det: CycleDetector, seconds: float = 400.0) -> None:
    from datetime import datetime, timedelta, timezone

    base = datetime(2026, 12, 2, 8, 0, tzinfo=timezone.utc)
    for t in range(0, int(seconds) + 1, 10):
        det.process_reading(1500.0, base + timedelta(seconds=t))
    for t in range(int(seconds) + 10, int(seconds) + 1200, 10):
        det.process_reading(0.0, base + timedelta(seconds=t))


def _detector(on_end: Any) -> CycleDetector:
    det = CycleDetector(
        config=CycleDetectorConfig(
            min_power=2.0, off_delay=120, min_off_gap=120, stop_threshold_w=1.0,
            start_threshold_w=3.0, completion_min_seconds=900, interrupted_min_seconds=150,
            device_type="washing_machine", start_energy_threshold=0.01, end_energy_threshold=0.05,
            start_duration_threshold=1.0,
        ),
        on_state_change=lambda _o, _n: None, on_cycle_end=on_end,
    )
    return det


def test_a_decision_inside_the_end_callback_sets_the_terminal_state() -> None:
    """A final match that returns without awaiting labels inside the callback, before
    the detector has moved to Interrupted: the end must still land on Finished."""
    from datetime import datetime, timezone

    holder: dict[str, Any] = {}

    def on_end(cycle: dict[str, Any]) -> None:
        holder["status"] = cycle["status"]
        det.hold_end_for_label()
        det.count_end_as_finished(datetime.now(timezone.utc))

    det = _detector(on_end)
    _short_run(det)
    assert holder["status"] == "interrupted"
    assert det.state == STATE_FINISHED and det.exposed_state == STATE_FINISHED


def test_a_held_end_shows_ending_until_settled() -> None:
    """No automation sees Interrupted before the label decided it."""
    from custom_components.ha_washdata.cycle_detector import STATE_ENDING

    def on_end(_cycle: dict[str, Any]) -> None:
        det.hold_end_for_label()

    det = _detector(on_end)
    _short_run(det)
    assert det.state == STATE_INTERRUPTED
    assert det.exposed_state == STATE_ENDING
    det.settle_end_label()
    assert det.exposed_state == STATE_INTERRUPTED


def test_a_held_end_counted_later_shows_finished() -> None:
    from datetime import datetime, timezone

    def on_end(_cycle: dict[str, Any]) -> None:
        det.hold_end_for_label()

    det = _detector(on_end)
    _short_run(det)
    assert det.count_end_as_finished(datetime.now(timezone.utc)) is True
    assert det.exposed_state == STATE_FINISHED


def test_without_a_hold_the_end_is_shown_as_before() -> None:
    det = _detector(lambda _c: None)
    _short_run(det)
    assert det.exposed_state == STATE_INTERRUPTED


def test_a_start_probe_out_of_the_held_end_returns_to_finished() -> None:
    """A reading at the start threshold during the final match opens a probe that
    would return to Interrupted (item 515) after the cycle was counted finished."""
    from datetime import datetime, timezone

    from custom_components.ha_washdata.cycle_detector import STATE_STARTING

    det = _detector(lambda _c: None)
    now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
    det._state = STATE_STARTING
    det._probe_terminal_from = (STATE_INTERRUPTED, now, "Interrupted")
    det._probe_hidden_state = STATE_INTERRUPTED
    assert det.count_end_as_finished(now) is True
    assert det._probe_terminal_from[0] == STATE_FINISHED
    assert det._probe_hidden_state == STATE_FINISHED


def test_the_length_is_the_underrun_badges_median() -> None:
    """A run counted finished is never badged underrun by the same cycle end."""
    store = MagicMock()
    store.get_profile_median_duration = MagicMock(return_value=550.0)
    assert match_rules.programme_length_s(store, "Rinse", {"Rinse": {"avg_duration": 400.0}}) == 550.0
    store.get_profile_median_duration = MagicMock(return_value=None)
    store.get_profile_labeled_count = MagicMock(return_value=0)
    assert match_rules.programme_length_s(store, "Rinse", {"Rinse": {"avg_duration": 400.0}}) == 400.0
    # Labelled runs, none finished: their average is no programme length.
    store.get_profile_labeled_count = MagicMock(return_value=2)
    assert match_rules.programme_length_s(store, "Rinse", {"Rinse": {"avg_duration": 400.0}}) is None
    cyc = _ended(300.0, "Rinse")
    assert match_rules.completed_by_programme(cyc, 550.0, **LIMITS) is False  # 0.545 < 0.55
    assert match_rules.completed_by_programme(cyc, 540.0, **LIMITS) is True


async def test_a_promoted_run_arms_the_tumble_tracker(
    hass: Any, manager: WashDataManager
) -> None:
    """PR #558 review: the still-tumbling tracker (#478) is armed at the end only
    for a finished status, so a run promoted later never armed it."""
    manager.profile_store.async_match_profile = AsyncMock(return_value=_result("Rinse"))
    cycle = _cycle(400.0)
    with patch.object(manager, "_arm_tumble_tracker") as arm:
        await manager._async_process_cycle_end(cycle)
        await hass.async_block_till_done()
    assert cycle["status"] == "completed"
    arm.assert_called_once_with(cycle, replay=None)


async def test_the_promotion_uses_the_minima_of_the_end(
    hass: Any, manager: WashDataManager
) -> None:
    """PR #558 review: the minima were read again after the final match's await,
    so a save meanwhile judged the end by other settings than it was filed by."""
    async def _match(*_a: Any, **_k: Any) -> Any:
        manager.detector.config.completion_min_seconds = 300
        return _result("Rinse")

    manager.profile_store.async_match_profile = AsyncMock(side_effect=_match)
    cycle = _cycle(400.0)
    await manager._async_process_cycle_end(cycle, end_minima=(150, 900))
    await hass.async_block_till_done()
    assert cycle["status"] == "completed" and cycle["status_promoted"] == "cycle_end"


@pytest.mark.parametrize(("label", "duration", "kept"), [("Rinse", 400.0, True), ("Quick wash", 648.0, False)])
async def test_a_promoted_end_commits_its_held_cadence(
    hass: Any, manager: WashDataManager, label: str, duration: float, kept: bool
) -> None:
    """PR #558 review round 9: the cadence of an end the label promotes is kept
    until the label decides; one that stays interrupted teaches nothing."""
    from collections import deque
    from datetime import datetime, timezone

    lm = manager.learning_manager
    at = datetime(2026, 5, 1, 8, 7, tzinfo=timezone.utc)
    lm._label_held_cadence = {"tok": (deque([(5.0, at)] * 40), "sensor.p")}  # noqa: SLF001
    manager.profile_store.async_match_profile = AsyncMock(return_value=_result(label))
    await manager._async_process_cycle_end(_cycle(duration), cycle_token="tok")
    await hass.async_block_till_done()
    assert (lm._sample_interval_model.count == 40) is kept  # noqa: SLF001
    assert "tok" not in lm._label_held_cadence  # noqa: SLF001


async def test_an_interrupted_end_keeps_the_minima_it_was_filed_by(
    hass: Any, manager: WashDataManager
) -> None:
    """PR #558 review (r10 #12, r16): a later label promoted the run under the
    minima of that day, not those that filed it."""
    manager.profile_store.async_match_profile = AsyncMock(return_value=_result("Rinse", conf=0.1))
    cycle = _cycle(400.0)
    await manager._async_process_cycle_end(cycle, end_minima=(150, 900))
    await hass.async_block_till_done()
    assert cycle["status"] == "interrupted"
    assert cycle["status_minima"] == [150, 900]


def test_a_later_label_judges_the_run_by_the_minima_that_filed_it() -> None:
    from types import SimpleNamespace

    from custom_components.ha_washdata.profile_store import ProfileStore

    store = ProfileStore(MagicMock(), "minima")
    store._data["profiles"] = {"Rinse": {"avg_duration": 180.0}}
    run = {
        "id": "r", "profile_name": "Rinse", "duration": 120.0, "status": "interrupted",
        "termination_reason": TerminationReason.TIMEOUT, "status_minima": [150, 600],
    }
    store._data["past_cycles"] = [run]
    # The Interrupted Minimum was lowered to 90 s after the run ended.
    store.detector_config = SimpleNamespace(interrupted_min_seconds=90, completion_min_seconds=600)
    assert store.settle_promotion(run, may_promote=True) is None
    assert run["status"] == "interrupted"
    del run["status_minima"]  # an older run: today's minima, as before
    assert store.settle_promotion(run, may_promote=True) == match_rules.PROMOTE


async def test_a_tumble_during_the_final_match_counts_for_a_promoted_run(
    hass: Any, manager: WashDataManager
) -> None:
    """PR #558 review (r10 #16, r15 B9): a burst that started and ended while the
    final match ran reached the tumble tracker before it was armed, and was lost."""
    from datetime import timedelta

    from homeassistant.util import dt as dt_util

    from custom_components.ha_washdata import trigger_rules

    cycle = _cycle(400.0)
    end = dt_util.utcnow()
    cycle["end_time"] = end.isoformat()
    manager.detector.config.start_threshold_w = 50.0
    manager.detector.config.stop_threshold_w = 5.0
    manager._current_power = 0.0

    async def _match(*_a: Any, **_k: Any) -> Any:
        manager._track_tumble(300.0, end + timedelta(seconds=2))
        manager._track_tumble(0.0, end + timedelta(seconds=20))
        return _result("Rinse")

    manager.profile_store.async_match_profile = AsyncMock(side_effect=_match)
    manager._hold_tumbles_for_end()
    with patch.object(trigger_rules, "trigger_offered", return_value=True), patch.object(
        manager, "_fire_device_trigger"
    ) as fire:
        await manager._async_process_cycle_end(cycle, end_minima=(150, 900))
        await hass.async_block_till_done()
    assert cycle["status"] == "completed"
    tumbles = [c for c in fire.call_args_list if c.args and c.args[0] == "still_tumbling"]
    assert len(tumbles) == 1 and tumbles[0].kwargs["burst_seconds"] == 18



async def test_a_tumble_during_the_final_match_counts_while_an_older_finish_is_watched(
    hass: Any, manager: WashDataManager
) -> None:
    """PR #558 review round 18: within four hours of an earlier finish its tracker
    is still armed, so the readings during the final match went to it and the
    promoted run replayed an empty buffer."""
    from datetime import timedelta

    from homeassistant.util import dt as dt_util

    from custom_components.ha_washdata import trigger_rules

    cycle = _cycle(400.0)
    end = dt_util.utcnow()
    cycle["end_time"] = end.isoformat()
    manager.detector.config.start_threshold_w = 50.0
    manager.detector.config.stop_threshold_w = 5.0
    manager._current_power = 0.0
    manager._tumble_tracker.arm(end - timedelta(minutes=30), 0.0, 50.0)

    async def _match(*_a: Any, **_k: Any) -> Any:
        manager._track_tumble(300.0, end + timedelta(seconds=2))
        manager._track_tumble(0.0, end + timedelta(seconds=20))
        return _result("Rinse")

    manager.profile_store.async_match_profile = AsyncMock(side_effect=_match)
    manager._hold_tumbles_for_end()
    with patch.object(trigger_rules, "trigger_offered", return_value=True), patch.object(
        manager, "_fire_device_trigger"
    ) as fire:
        await manager._async_process_cycle_end(cycle, end_minima=(150, 900))
        await hass.async_block_till_done()
    assert cycle["status"] == "completed"
    own = [
        c for c in fire.call_args_list
        if c.args and c.args[0] == "still_tumbling" and c.kwargs["minutes_since_finish"] < 1
    ]
    assert len(own) == 1 and own[0].kwargs["burst_seconds"] == 18
    assert manager._end_tumble_buffer is None

def _dryer(on_end: Any, states: list[str] | None = None) -> CycleDetector:
    return CycleDetector(
        config=CycleDetectorConfig(
            min_power=2.0, off_delay=120, min_off_gap=120, stop_threshold_w=1.0,
            start_threshold_w=3.0, completion_min_seconds=900, interrupted_min_seconds=150,
            device_type="dryer", anti_wrinkle_enabled=True,
            start_energy_threshold=0.01, end_energy_threshold=0.05, start_duration_threshold=1.0,
        ),
        on_state_change=lambda _o, n: (states.append(n) if states is not None else None),
        on_cycle_end=on_end,
    )


@pytest.mark.parametrize("when", ["inside the end", "after the end"])
def test_a_promoted_dryer_end_keeps_the_anti_crease_watch(when: str) -> None:
    """PR #558 review (r6): a short dryer run counted finished went to Finished,
    not the anti-crease watch, so its later tumbles could open a cycle."""
    from datetime import datetime, timezone

    from custom_components.ha_washdata.cycle_detector import STATE_ANTI_WRINKLE

    def on_end(_cycle: dict[str, Any]) -> None:
        det.hold_end_for_label()
        if when == "inside the end":
            det.count_end_as_finished(datetime.now(timezone.utc))

    states: list[str] = []
    det = _dryer(on_end, states)
    _short_run(det, seconds=400.0)
    if when == "after the end":
        assert det.state == STATE_INTERRUPTED
        assert det.count_end_as_finished(datetime.now(timezone.utc)) is True
        assert det.state == STATE_ANTI_WRINKLE
    assert STATE_ANTI_WRINKLE in states and STATE_FINISHED not in states


def test_a_held_dryer_end_left_interrupted_has_no_watch() -> None:
    def on_end(_cycle: dict[str, Any]) -> None:
        det.hold_end_for_label()

    det = _dryer(on_end)
    _short_run(det)
    det.settle_end_label()
    assert det.state == STATE_INTERRUPTED


def _held_dryer_end(**cfg: Any) -> tuple[CycleDetector, Any]:
    """A short dryer run whose end waits for its final label."""
    from datetime import datetime, timedelta, timezone

    det = _dryer(lambda _c: det.hold_end_for_label())
    for key, value in cfg.items():
        setattr(det._config, key, value)  # noqa: SLF001
    _short_run(det)
    assert det.state == STATE_INTERRUPTED
    return det, datetime(2026, 12, 2, 8, 0, tzinfo=timezone.utc) + timedelta(seconds=1600)


def test_a_late_promotion_with_anti_wrinkle_turned_off_finishes() -> None:
    """PR #558 review round 19: Anti-Wrinkle turned off while the label waited; the
    promotion still entered the watch with the feature off."""
    det, at = _held_dryer_end()
    det._config.anti_wrinkle_enabled = False  # noqa: SLF001 - the options update in place
    assert det.count_end_as_finished(at) is True
    assert det.state == STATE_FINISHED


def test_a_late_promotion_keeps_a_new_loads_start_probe() -> None:
    """PR #558 review round 19: an 800 W start above the 400 W watch ceiling was
    taken for a tumble and reset, so the new load lost its first reading."""
    from custom_components.ha_washdata.cycle_detector import STATE_STARTING

    det, at = _held_dryer_end()
    det.process_reading(800.0, at)
    assert det.state == STATE_STARTING
    assert det.count_end_as_finished(at) is True
    assert det.state == STATE_STARTING
    assert det._power_readings[0] == (at, 800.0)  # noqa: SLF001
    assert det._probe_terminal_from[0] == STATE_FINISHED  # noqa: SLF001


@pytest.mark.parametrize("when", ["inside the end", "after the end"])
def test_a_promoted_programme_end_close_keeps_its_hold(when: str) -> None:
    """PR #558 review round 19: a programme-end close promoted after the end
    callback entered the watch without the hold the direct path sets."""
    from datetime import datetime, timedelta, timezone

    from custom_components.ha_washdata.const import ANTI_CREASE_PROGRAMME_END_HOLD_S
    from custom_components.ha_washdata.cycle_detector import STATE_ANTI_WRINKLE

    base = datetime(2026, 12, 2, 8, 0, tzinfo=timezone.utc)
    close = base + timedelta(seconds=410)

    def on_end(_cycle: dict[str, Any]) -> None:
        det.hold_end_for_label()
        if when == "inside the end":
            det.count_end_as_finished(close)

    det = _dryer(on_end)
    for t in range(0, 401, 10):
        det.process_reading(1500.0, base + timedelta(seconds=t))
    det._is_anticrease_tail = lambda _ts: True  # noqa: SLF001
    det._anticrease_programme_end_armed = lambda: True  # noqa: SLF001
    assert det._maybe_finalize_anticrease_tail(close) is True  # noqa: SLF001
    if when == "after the end":
        assert det.state == STATE_INTERRUPTED
        det.count_end_as_finished(close + timedelta(seconds=20))
    assert det.state == STATE_ANTI_WRINKLE
    assert det._anticrease_tail_hold_until == close + timedelta(  # noqa: SLF001
        seconds=ANTI_CREASE_PROGRAMME_END_HOLD_S
    )


async def test_an_older_end_settling_leaves_a_newer_ends_tumble_buffer(
    hass: Any, manager: WashDataManager
) -> None:
    """PR #558 review round 19: cycle A still matching when cycle B ended held;
    A settling cleared the buffer B's promotion replays."""
    from datetime import timedelta

    from homeassistant.util import dt as dt_util

    end = dt_util.utcnow()
    older = _cycle(400.0)
    older["end_time"] = (end - timedelta(minutes=5)).isoformat()

    async def _match(*_a: Any, **_k: Any) -> Any:
        manager._hold_tumbles_for_end("B")
        manager._track_tumble(300.0, end + timedelta(seconds=2))
        return _result("Rinse")

    manager.profile_store.async_match_profile = AsyncMock(side_effect=_match)
    await manager._async_process_cycle_end(older, cycle_token="A", end_minima=(150, 900))
    await hass.async_block_till_done()
    assert manager._end_tumble_buffer == [(300.0, end + timedelta(seconds=2))]


def test_a_late_promotion_into_the_watch_keeps_the_restart_lockout() -> None:
    """PR #558 review round 20: an External End armed the 180 s restart lockout;
    the late promotion's reset into the watch cleared it, so the power still on
    could start a cycle before the lockout would have released."""
    from custom_components.ha_washdata.cycle_detector import STATE_ANTI_WRINKLE

    det, at = _held_dryer_end()
    det._ignore_power_until_idle = True  # noqa: SLF001 - armed by the External End
    det._lockout_high_seconds = 30.0  # noqa: SLF001
    assert det.count_end_as_finished(at) is True
    assert det.state == STATE_ANTI_WRINKLE
    assert det._ignore_power_until_idle is True  # noqa: SLF001
    assert det._lockout_high_seconds == 30.0  # noqa: SLF001
    det2, at2 = _held_dryer_end()  # a low report already cleared it: not re-armed
    assert det2.count_end_as_finished(at2) is True
    assert det2._ignore_power_until_idle is False  # noqa: SLF001


async def test_a_promotion_whose_cadence_was_rejected_says_so(
    hass: Any, manager: WashDataManager
) -> None:
    """PR #558 review round 20: the sensor changed during the label wait, the held
    intervals were rejected, and the stored cycle still read as a cadence source."""
    from collections import deque
    from datetime import datetime, timezone

    from custom_components.ha_washdata.learning import counts_for_cadence

    lm = manager.learning_manager
    at = datetime(2026, 5, 1, 8, 7, tzinfo=timezone.utc)
    lm._label_held_cadence = {"tok": (deque([(5.0, at)] * 40), "sensor.old_plug")}  # noqa: SLF001
    manager.profile_store.async_match_profile = AsyncMock(return_value=_result("Rinse"))
    cycle = _cycle(400.0)
    await manager._async_process_cycle_end(cycle, cycle_token="tok")
    await hass.async_block_till_done()
    assert cycle["status"] == "completed"
    assert cycle.get("no_cadence") is True and not counts_for_cadence(cycle)


def test_a_finish_during_a_probe_keeps_the_held_ends_watch() -> None:
    """PR #558 review round 20: a probe opened while the earlier end waited for its
    label; Finish closed the probe, which cleared that end's held watch and its
    pending flag, so its promotion skipped the anti-crease watch."""
    from custom_components.ha_washdata.cycle_detector import STATE_ANTI_WRINKLE, STATE_STARTING

    det, at = _held_dryer_end()
    # The manager holds only an end the Completion Minimum alone made interrupted:
    # a probe's few seconds are under the Interrupted Minimum, so not held.
    det._on_cycle_end = lambda _c: None  # noqa: SLF001
    det.process_reading(300.0, at)
    assert det.state == STATE_STARTING
    det.user_stop()
    assert det.state == STATE_INTERRUPTED
    assert det._end_label_pending is True  # noqa: SLF001
    assert det._held_end_anti_wrinkle is not None  # noqa: SLF001
    assert det.count_end_as_finished(at) is True
    assert det.state == STATE_ANTI_WRINKLE
