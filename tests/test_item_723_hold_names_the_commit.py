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
"""Register item 723(a): the dishwasher holds count a commit only for its program.

Item 722 let a committed program back the drying hold (85% of expected) and the
pump-out wait whatever the similarity. But the detector holds the matcher's
per-check best guess, not the committed program, so a committed 60 min Quick whose
tail guess flipped to a 178 min Eco (similarity 0.30, never committed) was held to
85% of the Eco, ~90 min past the Quick's end. The commit now names its program and
that program's profile-group siblings (Stage 5 picks a member per check); any other
guess needs the match threshold on its own, as an uncommitted one does.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from custom_components.ha_washdata import match_rules
from custom_components.ha_washdata.const import (
    DEVICE_TYPE_DISHWASHER,
    DISHWASHER_END_SPIKE_MIN_PROGRESS,
    DOMAIN,
)
from custom_components.ha_washdata.cycle_detector import (
    STATE_ENDING,
    CycleDetector,
    CycleDetectorConfig,
)

ECO_S = 10690.0  # the tail guess: 178 min
QUICK_S = 3600.0  # the committed program, which is what ran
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


def _ending(guess: str, family: Any, similarity: float = 0.30) -> CycleDetector:
    det, _ = _detector()
    det._state = STATE_ENDING
    det._matched_profile = guess
    det._expected_duration = ECO_S
    det._last_match_confidence = similarity
    det._current_cycle_start = BASE
    det.set_match_committed(True, programme=family)
    return det


def _end_s(cycle: dict[str, Any]) -> float:
    end = cycle["end_time"]
    end = datetime.fromisoformat(end) if isinstance(end, str) else end
    return (end - BASE).total_seconds()


def test_committed_quick_does_not_hold_a_tail_guess_of_eco() -> None:
    """The reproducer: the Quick ends after its quiet wait, not at 85% of the Eco."""
    det, done = _detector()
    for t in range(0, int(QUICK_S) + 1, 30):
        det.process_reading(1500.0, BASE + timedelta(seconds=t))
        if t == 600:
            det.set_match_committed(True, programme=match_rules.committed_family("Quick", {}))
            det.update_match(("Quick", 0.55, QUICK_S, None, False))
        if t == QUICK_S - 300:
            # The guess flips at the tail; the switching rules keep Quick committed.
            det.update_match(("Eco", 0.30, ECO_S, None, False))
    for t in range(int(QUICK_S) + 30, int(QUICK_S) + 5400 + 1, 30):
        det.process_reading(0.0, BASE + timedelta(seconds=t))
    assert len(done) == 1, f"still {det.state} 90 min after the Quick's end"
    assert _end_s(done[0]) < ECO_S * DISHWASHER_END_SPIKE_MIN_PROGRESS


@pytest.mark.parametrize("frac", [0.5, 0.9])
def test_both_holds_need_the_guess_to_be_the_committed_program(frac: float) -> None:
    """Below 85% the drying hold, then the pump-out wait: neither opens for a guess
    the commit does not name, both still do for the committed program itself."""
    assert _ending("Eco", frozenset({"Quick"}))._should_defer_finish(ECO_S * frac) is False
    assert _ending("Eco", frozenset({"Eco"}))._should_defer_finish(ECO_S * frac) is True


def test_a_group_sibling_of_the_committed_member_keeps_the_hold() -> None:
    """Stage 5 picks a member per check: the commit covers the committed member's group."""
    family = match_rules.committed_family(
        "Eco 45", {"Eco family": {"members": ["Eco 45", "Eco 55"]},
                   "Other": {"members": ["Quick", "Rinse"]}},
    )
    assert family == frozenset({"Eco 45", "Eco 55"})
    assert _ending("Eco 55", family)._should_defer_finish(ECO_S * 0.5) is True
    assert _ending("Quick", family)._should_defer_finish(ECO_S * 0.5) is False


def test_a_guess_at_the_match_threshold_holds_whatever_was_committed() -> None:
    """The item-722 arm that keeps a real, not yet committed Eco: unchanged."""
    det = _ending("Eco", frozenset({"Quick"}), similarity=0.658)
    assert det._should_defer_finish(ECO_S * 0.5) is True


def test_a_caller_that_does_not_name_the_program_keeps_the_722_rule() -> None:
    assert _ending("Eco", None)._should_defer_finish(ECO_S * 0.5) is True


def test_committed_family_edge_cases() -> None:
    assert match_rules.committed_family("detecting...", {}) is None
    assert match_rules.committed_family(None, {}) is None
    assert match_rules.committed_family("Eco", None) == frozenset({"Eco"})
    assert match_rules.committed_family("Eco", {"g": "broken", "h": {"members": None}}) == (
        frozenset({"Eco"})
    )


def test_a_reset_forgets_the_committed_program() -> None:
    det = _ending("Eco", frozenset({"Eco"}))
    det.reset()
    assert det._committed_family is None and det._match_committed is False


@pytest.mark.asyncio
async def test_the_manager_names_the_program_and_its_group(hass, setup_washdata_entry) -> None:
    """The manager hands the detector the committed program with its siblings."""
    entry = await setup_washdata_entry("Dishwasher", device_type=DEVICE_TYPE_DISHWASHER)
    manager = hass.data[DOMAIN][entry.entry_id]
    store = manager.profile_store
    for name in ("Eco 45", "Eco 55", "Quick"):
        store._data.setdefault("profiles", {})[name] = {"avg_duration": ECO_S}
    store._data["profile_groups"] = {"Eco family": {"members": ["Eco 45", "Eco 55"]}}

    manager._current_program = "Eco 45"
    manager._sync_detector_commit()
    assert manager.detector._match_committed is True
    assert manager.detector._committed_family == frozenset({"Eco 45", "Eco 55"})

    manager._current_program = "detecting..."
    manager._sync_detector_commit()
    assert manager.detector._match_committed is False
    assert manager.detector._committed_family is None
