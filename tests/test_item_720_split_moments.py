# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Register item 720, PR #558 review (r14): the correction check compared which
(cycle, mode) pairs split, so a matched cycle the settings in force already split
in the model was never reported again, though a lower Off Delay closes the same
pause at waits where the settings in force cannot.

A 240 s pause, 0 W for 110 s and 1.9 W after it, End Energy 0.05 Wh: at Off Delay
180 s the energy window passes until ~215 s into it, at 80 s until its end. A
matched programme whose learned wait is 220-250 s keeps the cycle whole today and
splits it at 80 s.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

from custom_components.ha_washdata.const import (
    CONF_END_ENERGY_THRESHOLD,
    CONF_MIN_OFF_GAP,
    CONF_OFF_DELAY,
    CONF_START_THRESHOLD_W,
    CONF_STOP_THRESHOLD_W,
)
from custom_components.ha_washdata.suggestion_engine import SuggestionEngine

OPTIONS = {
    CONF_STOP_THRESHOLD_W: 5.0, CONF_START_THRESHOLD_W: 6.0, CONF_OFF_DELAY: 180,
    CONF_MIN_OFF_GAP: 300, CONF_END_ENERGY_THRESHOLD: 0.05,
}


def _cycle(cid: str, late_w: float = 1.9) -> dict[str, Any]:
    pts = [[float(t), 1900.0] for t in range(0, 600, 10)]
    pts += [[600.0 + t, 0.0 if t < 110 else late_w] for t in range(0, 240, 10)]
    pts += [[840.0 + t, 400.0] for t in range(0, 300, 10)] + [[1140.0, 0.0]]
    return {
        "id": cid, "profile_name": "Cotton", "status": "completed",
        "termination_reason": "timeout", "duration": 1140.0,
        "start_time": "2026-09-01T10:00:00+00:00", "power_data": pts,
    }


def _engine(cycles: list[dict[str, Any]], *, can_match: bool = True) -> SuggestionEngine:
    store = MagicMock()
    store.get_past_cycles.return_value = cycles
    store.get_profiles.return_value = {}
    store.get_suggestions.return_value = {}
    store.has_real_profiles = can_match
    return SuggestionEngine(None, "entry1", store, device_type="washing_machine").for_job(
        options=dict(OPTIONS)
    )


def test_a_lower_off_delay_closing_a_pause_at_a_later_wait_is_a_split() -> None:
    verdict = _engine([_cycle(f"c{i}") for i in range(3)]).check_correction({CONF_OFF_DELAY: 80})
    assert verdict.ok is False and verdict.reason == "splits" and verdict.splits >= 1


def test_without_a_matchable_profile_only_the_unmatched_wait_counts() -> None:
    eng = _engine([_cycle(f"c{i}") for i in range(3)], can_match=False)
    assert eng.check_correction({CONF_OFF_DELAY: 80}).ok is True


def test_a_pause_both_settings_close_at_every_wait_is_no_new_split() -> None:
    """A pause at 0 W throughout: both close it at any wait up to its end."""
    eng = _engine([_cycle(f"c{i}", late_w=0.0) for i in range(3)])
    assert eng.check_correction({CONF_OFF_DELAY: 170}).ok is True


def test_the_settings_in_force_are_scanned_at_their_own_pulse_ceiling() -> None:
    """PR #558 review round 18: both keyed scans took the judged pulse ceiling, so
    a dryer pause the settings in force break at a 100 W pulse read as one pause
    there too, and a judged ceiling that bridges it was no new matched split."""
    from custom_components.ha_washdata.const import CONF_ANTI_WRINKLE_MAX_POWER

    pts = [(float(t), 1000.0) for t in range(0, 600, 10)]
    pts += [(float(t), 0.0) for t in range(600, 900, 10)]
    pts += [(900.0, 100.0), (910.0, 100.0)]
    pts += [(float(t), 0.0) for t in range(920, 1200, 10)]
    pts += [(float(t), 1000.0) for t in range(1200, 1500, 10)] + [(1500.0, 0.0)]
    options = {
        CONF_STOP_THRESHOLD_W: 5.0, CONF_START_THRESHOLD_W: 6.0, CONF_OFF_DELAY: 120,
        CONF_MIN_OFF_GAP: 600, CONF_END_ENERGY_THRESHOLD: 0.05, CONF_ANTI_WRINKLE_MAX_POWER: 50.0,
    }
    store = MagicMock()
    store.get_past_cycles.return_value = []
    store.get_profiles.return_value = {}
    store.get_suggestions.return_value = {}
    eng = SuggestionEngine(None, "entry1", store, device_type="dryer").for_job(options=dict(options))
    base = {k: v for k, v in options.items() if k != CONF_ANTI_WRINKLE_MAX_POWER}
    judged = {**base, CONF_ANTI_WRINKLE_MAX_POWER: 150.0}
    assert eng._new_matched_split_moments([pts], base, judged) == frozenset({(0, True)})  # noqa: SLF001
    # The same ceiling on both sides: nothing new.
    assert eng._new_matched_split_moments([pts], judged, judged) == frozenset()  # noqa: SLF001
