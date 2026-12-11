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
"""Register item 753: what learning trusts after a Finish or a Cancel.

A trusted Finish (``user_finish``: the appliance was quiet at the press) is a
finished run; an untrusted one (``user``) keeps today's hand-end treatment; a
Cancel (``user_cancel``, stored interrupted) teaches nothing and asks nothing.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest

from custom_components.ha_washdata import match_rules
from custom_components.ha_washdata.const import DOMAIN, TerminationReason
from custom_components.ha_washdata.learning import LearningManager
from custom_components.ha_washdata.suggestion_engine import (
    _cut_stopped_traces,
    _idle_evidence_w,
    completion_basis_durations,
    select_clean_cycles,
)

FINISH = TerminationReason.USER_FINISH
HAND = TerminationReason.USER
CANCEL = TerminationReason.USER_CANCEL
STOP_W = 2.0


def _trace(tail_w: float, tail_rows: int = 12) -> list[list[float]]:
    """30 min of washing at 400 W, then ``tail_rows`` minutes at ``tail_w``."""
    rows = [[0.0, 0.0]] + [[float(t * 60), 400.0] for t in range(1, 30)]  # a clean start
    rows += [[float((30 + i) * 60), tail_w] for i in range(tail_rows)]
    return rows


def _cycle(reason: str, status: str = "completed", **extra: Any) -> dict[str, Any]:
    start = datetime(2026, 9, 1, 10, 0, tzinfo=timezone.utc)
    return {
        "id": f"c-{reason}-{status}",
        "status": status,
        "termination_reason": reason,
        "start_time": start.isoformat(),
        "end_time": (start + timedelta(minutes=42)).isoformat(),
        "duration": 2520.0,
        "max_power": 400.0,
        "power_data": _trace(0.0),
        **extra,
    }


# ---------------------------------------------------------------------------
# Spec item 6, row by row
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("reason", "clean"), [(FINISH, True), (HAND, False)])
def test_only_a_trusted_finish_is_a_clean_cycle(reason: str, clean: bool) -> None:
    kept, _ = select_clean_cycles([_cycle(reason)], stop_threshold_w=STOP_W)
    assert bool(kept) is clean


def test_a_cancel_is_never_a_clean_cycle() -> None:
    kept, excluded = select_clean_cycles([_cycle(CANCEL, "interrupted")], stop_threshold_w=STOP_W)
    assert kept == [] and excluded == {"interrupted": 1}


@pytest.mark.parametrize(("reason", "by_programme"), [(FINISH, True), (HAND, False), (CANCEL, False)])
def test_completion_by_programme(reason: str, by_programme: bool) -> None:
    """Item 725: a short trusted Finish the Completion Minimum filed interrupted
    may end as its programme; a hand end or a Cancel never does."""
    cycle = _cycle(reason, "interrupted", duration=400.0)
    assert match_rules.interrupted_by_minimum_only(
        cycle, interrupted_min_s=150, completion_min_s=600
    ) is by_programme


def test_a_trusted_finish_is_idle_evidence_below_stop() -> None:
    # Its trace ends at the last activity, so it shows no tail; the reason says
    # it was quiet below Stop for the Off Delay.
    assert _idle_evidence_w(_cycle(FINISH, power_data=_trace(400.0, 0)), STOP_W) == 0.0


def test_an_untrusted_finish_is_read_by_its_tail() -> None:
    assert _idle_evidence_w(_cycle(HAND, power_data=_trace(3.4)), STOP_W) == pytest.approx(3.4)


def test_a_cancel_is_no_idle_evidence() -> None:
    """A Cancel's tail is whatever the user waited through after stopping the
    programme early, not the appliance's idle level."""
    cycle = _cycle(CANCEL, "interrupted", power_data=_trace(3.4))
    assert _idle_evidence_w(cycle, STOP_W) is None


def test_one_finish_one_standby_list() -> None:
    """#458's floor check reads the clean set plus the cut hand stops: a trusted
    Finish is in the clean set, so it is never counted twice."""
    finish, hand = _cycle(FINISH), _cycle(HAND, power_data=_trace(3.4))
    clean, _ = select_clean_cycles([finish, hand], stop_threshold_w=STOP_W)
    cut = _cut_stopped_traces([finish, hand], 4.0)
    assert clean == [finish]
    assert len(cut) == 1  # the hand stop alone


def _learning() -> LearningManager:
    store = MagicMock()
    store.get_past_cycles.return_value = []
    lm = LearningManager(MagicMock(), "entry1", store, device_type="washing_machine")
    lm._update_operational_suggestions = MagicMock()  # noqa: SLF001
    return lm


@pytest.mark.parametrize("reason", [FINISH, HAND])
def test_a_finish_teaches_no_cadence(reason: str) -> None:
    """The intervals up to the press include the wait the user sat through."""
    lm = _learning()
    now = datetime(2026, 9, 20, 10, 0, tzinfo=timezone.utc)
    for _ in range(40):
        lm.process_power_reading(1.0, now, now - timedelta(seconds=300))
        now += timedelta(seconds=300)
    assert lm.close_cycle_cadence(_cycle(reason)) is False
    assert lm._sample_interval_model.count == 0  # noqa: SLF001


def test_a_cancel_is_not_in_the_completion_minimum_basis() -> None:
    """SUGGEST-03 counts labelled interrupted cycles as short programmes; a
    labelled Cancel is a programme stopped early, not a short one."""
    short = {"status": "interrupted", "termination_reason": "timeout",
             "profile_name": "Quick", "duration": 900.0}
    cancel = {**short, "termination_reason": CANCEL, "duration": 300.0}
    assert completion_basis_durations([], [short, cancel]) == [900.0]


# ---------------------------------------------------------------------------
# The review queue
# ---------------------------------------------------------------------------


async def _learning_on_a_real_entry(hass, setup_washdata_entry) -> LearningManager:
    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    lm = hass.data[DOMAIN][entry.entry_id].learning_manager
    lm.request_cycle_verification = Mock()
    return lm


@pytest.mark.parametrize(("reason", "asks"), [(CANCEL, False), (TerminationReason.TIMEOUT, True)])
async def test_a_cancel_queues_no_review(hass, setup_washdata_entry, reason: str, asks: bool) -> None:
    lm = await _learning_on_a_real_entry(hass, setup_washdata_entry)
    cycle = _cycle(reason, "interrupted")
    lm._maybe_request_feedback(  # noqa: SLF001
        cycle, "Cotton", 0.75, 3600.0, label_allowed=False,  # between the two floors
    )
    assert lm.request_cycle_verification.called is asks


def test_a_stopped_trace_drops_its_synthetic_filler() -> None:
    """PR #558 review: the cut kept the watchdog's 0 W filler of a dropout
    between two real readings, which the split check read as a pause; the
    cycles that ended on their own drop it (``_end_gate_evidence``)."""
    from custom_components.ha_washdata.time_utils import SYNTHETIC_OFFSETS_KEY

    rows = [[0.0, 100.0], [60.0, 100.0], [90.0, 0.0], [120.0, 0.0], [150.0, 100.0],
            [210.0, 100.0], [240.0, 0.4]]
    cycle = _cycle(HAND, power_data=rows)
    cycle[SYNTHETIC_OFFSETS_KEY] = [90.0, 120.0]
    (cut,) = _cut_stopped_traces([cycle], 4.0)
    assert [o for o, _p in cut] == [0.0, 60.0, 150.0, 210.0]


def test_a_short_watchdog_end_filed_interrupted_is_still_a_stopped_trace() -> None:
    """PR #558 review round 19: a watchdog end under Completion Minimum is stored
    interrupted with reason force_stopped; the selector read only the status."""
    watchdog = _cycle(TerminationReason.FORCE_STOPPED, "interrupted", power_data=_trace(3.4))
    cancel = _cycle(CANCEL, "interrupted", power_data=_trace(3.4))
    assert len(_cut_stopped_traces([watchdog, cancel], 4.0)) == 1
