# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""#578: the program's phases in the live notification.

The panel draws a colour-coded phase timeline, but the phone's live update had a
plain bar and no way to name the phase. Now a ``{phase}`` placeholder fills the
live and Pre-End texts (left out with one separator while no phase is known), a
new phase sends the live update before its interval (within the cap), and a
companion-app phone gets ``progress_segments``: one segment per phase in the
panel's colours, grey for gaps, summing exactly to ``progress_max``."""
from __future__ import annotations

import re
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from homeassistant.core import HomeAssistant
from pytest_homeassistant_custom_component.common import async_mock_service

from custom_components.ha_washdata import notification_rules as rules
from custom_components.ha_washdata.const import (
    CONF_NOTIFY_LIVE_SERVICES,
    CONF_NOTIFY_PRE_COMPLETE_MESSAGE,
    CONF_NOTIFY_REMINDER_MESSAGE,
    DOMAIN,
)

PANEL_JS = (
    Path(__file__).resolve().parent.parent
    / "custom_components" / "ha_washdata" / "www" / "ha-washdata-panel.js"
)
GREY = rules.PHASE_GAP_COLOR
PAL = rules.PHASE_PALETTE
# The issue's example: 13 min, 106 min, 13 min on a 132 min program.
PHASES = [
    {"name": "Wash", "start": 0, "end": 780},
    {"name": "Rinse", "start": 780, "end": 7140},
    {"name": "Spin", "start": 7140, "end": 7920},
]


# --- {phase} while unknown: the placeholder goes with one separator ----------

@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ("{phase} · approx. {minutes} min left", "approx. {minutes} min left"),
        ("approx. {minutes} min left · {phase}", "approx. {minutes} min left"),
        ("{device} - {phase} - {minutes} min", "{device} - {minutes} min"),
        ("{device} | {phase}", "{device}"),
        ("{phase}, {minutes} min", "{minutes} min"),
        ("{device}: {phase}", "{device}"),
        ("{device} {phase}: {minutes}", "{device} {minutes}"),
        ("Now {phase} running", "Now running"),
        ("{device}\n{phase}\n{minutes} min", "{device}\n{minutes} min"),
        ("{phase:>10} · {minutes}", "{minutes}"),
        ("{device} · {phase} | {minutes}", "{device} · {minutes}"),
        ("{phase}", ""),
        # Escaped braces are literal text, not a field.
        ("{{phase}} {phase} · {minutes}", "{{phase}} {minutes}"),
        ("{{x}}: {phase}", "{{x}}"),
        # Nothing to drop, or a template str.format cannot read: unchanged.
        ("{device}: {minutes} min", "{device}: {minutes} min"),
        ("{{phase}} only", "{{phase}} only"),
        ("{phase", "{phase"),
    ],
)
def test_empty_phase_drops_the_placeholder_and_one_separator(
    template: str, expected: str
) -> None:
    assert rules.drop_empty_placeholder(template, "phase") == expected


def test_the_dropped_template_still_formats() -> None:
    out = rules.drop_empty_placeholder("{{x}} {phase} · {minutes:>3} min", "phase")
    assert out.format(minutes=5) == "{x}   5 min"


def test_a_non_string_template_is_returned_as_is() -> None:
    assert rules.drop_empty_placeholder(None, "phase") is None
    assert rules.drop_empty_placeholder(42, "phase") == 42


# --- progress_segments: the phase timeline on the bar's scale ------------------

def _total(segments: list[dict[str, Any]]) -> int:
    return sum(s["length"] for s in segments)


def test_segments_follow_the_ranges_in_the_panel_colours() -> None:
    assert rules.phase_progress_segments(PHASES, 7920, 7920) == [
        {"length": 780, "color": PAL[0]},
        {"length": 6360, "color": PAL[1]},
        {"length": 780, "color": PAL[2]},
    ]


@pytest.mark.parametrize("total", [1, 7, 333, 1001, 4127, 7919, 86_399])
def test_segment_lengths_sum_exactly_to_the_bar(total: int) -> None:
    ranges = [
        {"name": "A", "start": 13.3, "end": 401.7},
        {"name": "B", "start": 401.7, "end": 999.1},
        {"name": "C", "start": 1500.0, "end": 2222.2},
    ]
    segments = rules.phase_progress_segments(ranges, 3000.0, total)
    assert segments is not None
    assert _total(segments) == total
    assert all(isinstance(s["length"], int) and s["length"] > 0 for s in segments)


def test_gaps_and_the_tail_are_grey() -> None:
    ranges = [
        {"name": "Wash", "start": 60, "end": 600},
        {"name": "Spin", "start": 900, "end": 1200},
    ]
    # Span 2000 (the program's expected length) on a 1000-unit bar.
    assert rules.phase_progress_segments(ranges, 2000, 1000) == [
        {"length": 30, "color": GREY},
        {"length": 270, "color": PAL[0]},
        {"length": 150, "color": GREY},
        {"length": 150, "color": PAL[1]},
        {"length": 400, "color": GREY},
    ]


def test_an_overlap_is_clipped_to_the_earlier_range() -> None:
    ranges = [
        {"name": "B", "start": 500, "end": 1000},
        {"name": "A", "start": 0, "end": 600},
        {"name": "C", "start": 700, "end": 900},  # inside B: nothing left
    ]
    assert rules.phase_progress_segments(ranges, 1000, 1000) == [
        {"length": 600, "color": PAL[0]},
        {"length": 400, "color": PAL[1]},
    ]


def test_colours_wrap_around_the_palette() -> None:
    ranges = [{"name": f"P{i}", "start": i * 10, "end": i * 10 + 10} for i in range(20)]
    segments = rules.phase_progress_segments(ranges, 200, 200)
    assert [s["color"] for s in segments] == [PAL[i % len(PAL)] for i in range(20)]


@pytest.mark.parametrize(
    ("ranges", "span", "total"),
    [
        ([], 1000, 1000),
        (None, 1000, 1000),
        ([{"name": "A", "start": 50, "end": 50}], 1000, 1000),
        (PHASES, 0, 7920),
        (PHASES, float("nan"), 7920),
        (PHASES, 7920, 0),
        (PHASES, 7920, "x"),
    ],
)
def test_no_usable_phase_means_no_segments(ranges: Any, span: Any, total: Any) -> None:
    assert rules.phase_progress_segments(ranges, span, total) is None


def test_the_palette_mirrors_the_panel() -> None:
    src = PANEL_JS.read_text(encoding="utf-8")
    block = re.search(r"const _PALETTE = \[(.*?)\];", src, re.S)
    assert block is not None
    assert tuple(re.findall(r"'(#[0-9A-Fa-f]{6})'", block.group(1))) == PAL


# --- the phase edge -------------------------------------------------------------

@pytest.mark.parametrize(
    ("announced", "current", "shown", "due"),
    [
        (("Rinse", 780.0), ("Rinse", 780.0), ("Wash", 0.0), True),
        (("Rinse", 780.0), ("Rinse", 780.0), None, True),
        (("Rinse", 780.0), ("Rinse", 780.0), ("Rinse", 780.0), False),
        # The estimate stepped back over a boundary: not a change.
        (("Rinse", 780.0), ("Wash", 0.0), ("Rinse", 780.0), False),
        # Not announced yet (the trigger reads it after this update).
        (("Wash", 0.0), ("Rinse", 780.0), ("Wash", 0.0), False),
        ((None, None), (None, None), ("Wash", 0.0), False),
    ],
)
def test_phase_update_due(announced: Any, current: Any, shown: Any, due: bool) -> None:
    assert rules.phase_update_due(announced, current, shown) is due


# --- the manager: payload, early update, Pre-End -------------------------------

async def _setup(
    hass: HomeAssistant, setup_washdata_entry: Any, *, phases: bool = True, **options: Any
) -> tuple[Any, list[Any]]:
    calls = async_mock_service(hass, "notify", "mobile_app_phone")
    entry = await setup_washdata_entry(
        options={
            CONF_NOTIFY_LIVE_SERVICES: ["notify.mobile_app_phone"],
            CONF_NOTIFY_PRE_COMPLETE_MESSAGE: "{phase} · {minutes} min left",
            **options,
        }
    )
    mgr = hass.data[DOMAIN][entry.entry_id]
    await mgr.profile_store.create_profile_standalone("Cotton", avg_duration=7920.0)
    if phases:
        await mgr.profile_store.async_set_profile_phase_ranges("Cotton", PHASES)
    mgr.detector._state = "running"
    mgr._cycle_ended_pending = True  # cycle_started went out: the trigger edges run
    mgr._current_program = "Cotton"
    mgr._matched_profile_duration = 7920.0
    mgr._total_duration = 7920.0
    return mgr, calls


def _at(mgr: Any, progress: float) -> None:
    mgr._cycle_progress = progress
    mgr._time_remaining = 7920.0 * (1 - progress / 100.0)


def _live(calls: list[Any]) -> list[Any]:
    return [
        c for c in calls
        if (c.data.get("data") or {}).get("live_update")
        and c.data.get("message") != "clear_notification"
    ]


async def test_live_payload_carries_the_phase_and_its_segments(
    hass: HomeAssistant, setup_washdata_entry: Any
) -> None:
    mgr, calls = await _setup(hass, setup_washdata_entry)
    _at(mgr, 50.0)  # 3960 s into the 7920 s timeline: Rinse
    mgr._check_live_progress_notification()
    await hass.async_block_till_done()
    sent = _live(calls)
    assert len(sent) == 1
    assert sent[0].data["message"] == "Rinse · 66 min left"
    data = sent[0].data["data"]
    assert data["progress_max"] == 7920 and data["progress"] == 3960
    assert data["progress_segments"] == [
        {"length": 780, "color": PAL[0]},
        {"length": 6360, "color": PAL[1]},
        {"length": 780, "color": PAL[2]},
    ]
    assert _total(data["progress_segments"]) == data["progress_max"]


async def test_segments_scale_to_the_bar_and_a_gap_drops_the_placeholder(
    hass: HomeAssistant, setup_washdata_entry: Any
) -> None:
    """The bar runs on the cycle's own length estimate; the segments follow it.
    A point no range covers names no phase, so ``{phase} · `` goes."""
    mgr, calls = await _setup(hass, setup_washdata_entry)
    await mgr.profile_store.async_set_profile_phase_ranges(
        "Cotton", [{"name": "Wash", "start": 0, "end": 3000}]
    )
    mgr._total_duration = 9000.0
    _at(mgr, 60.0)  # 4752 s on the 7920 s timeline: past Wash
    mgr._time_remaining = 3600.0
    mgr._check_live_progress_notification()
    await hass.async_block_till_done()
    sent = _live(calls)
    assert sent[0].data["message"] == "60 min left"
    data = sent[0].data["data"]
    assert data["progress_max"] == 9000
    assert data["progress_segments"] == [
        {"length": 3409, "color": PAL[0]},
        {"length": 5591, "color": GREY},
    ]


async def test_no_phase_ranges_keep_the_plain_bar(
    hass: HomeAssistant, setup_washdata_entry: Any
) -> None:
    mgr, calls = await _setup(hass, setup_washdata_entry, phases=False)
    _at(mgr, 50.0)
    mgr._check_live_progress_notification()
    await hass.async_block_till_done()
    sent = _live(calls)
    assert sent[0].data["message"] == "66 min left"
    assert "progress_segments" not in sent[0].data["data"]


async def test_a_new_phase_sends_the_update_before_its_interval(
    hass: HomeAssistant, setup_washdata_entry: Any, freezer: Any
) -> None:
    mgr, calls = await _setup(hass, setup_washdata_entry)
    _at(mgr, 5.0)  # Wash
    mgr._notify_update()  # the phase_started edge reads Wash
    mgr._check_live_progress_notification()
    await hass.async_block_till_done()
    assert [c.data["message"] for c in _live(calls)] == ["Wash · 126 min left"]

    freezer.tick(timedelta(seconds=60))  # well inside the 300 s interval
    _at(mgr, 50.0)  # Rinse
    mgr._check_live_progress_notification()  # the edge has not read Rinse yet
    await hass.async_block_till_done()
    assert len(_live(calls)) == 1
    mgr._notify_update()  # phase_started: Rinse
    mgr._check_live_progress_notification()
    await hass.async_block_till_done()
    assert [c.data["message"] for c in _live(calls)][-1] == "Rinse · 66 min left"
    assert len(_live(calls)) == 2
    assert mgr._live_notification_sent_count == 2

    # Sent once: the next reading in the same phase waits for the interval.
    freezer.tick(timedelta(seconds=30))
    _at(mgr, 51.0)
    mgr._notify_update()
    mgr._check_live_progress_notification()
    await hass.async_block_till_done()
    assert len(_live(calls)) == 2

    # A step back over the boundary announces nothing and sends nothing.
    _at(mgr, 9.0)
    mgr._notify_update()
    mgr._check_live_progress_notification()
    await hass.async_block_till_done()
    assert len(_live(calls)) == 2


async def test_phase_updates_stay_within_the_cap(
    hass: HomeAssistant, setup_washdata_entry: Any, freezer: Any
) -> None:
    mgr, calls = await _setup(hass, setup_washdata_entry)
    _at(mgr, 5.0)
    mgr._notify_update()
    mgr._check_live_progress_notification()
    await hass.async_block_till_done()
    # The cap leaves one update per phase on top of the interval budget.
    assert mgr._live_notification_cap == mgr._estimate_live_notification_cap() + len(PHASES)

    mgr._live_notification_sent_count = mgr._live_notification_cap
    freezer.tick(timedelta(seconds=60))
    _at(mgr, 50.0)
    mgr._notify_update()
    mgr._check_live_progress_notification()
    await hass.async_block_till_done()
    assert len(_live(calls)) == 1


@pytest.mark.parametrize(
    ("progress", "phases", "expected"),
    [
        (95.0, True, "Spin · about 10 min left"),
        (95.0, False, "about 10 min left"),
    ],
)
async def test_pre_end_alert_fills_phase(
    hass: HomeAssistant,
    setup_washdata_entry: Any,
    progress: float,
    phases: bool,
    expected: str,
) -> None:
    mgr, _calls = await _setup(
        hass,
        setup_washdata_entry,
        phases=phases,
        **{CONF_NOTIFY_REMINDER_MESSAGE: "{phase} · about {minutes} min left"},
    )
    mgr._notify_before_end_minutes = 10
    _at(mgr, progress)
    mgr._dispatch_notification = MagicMock(return_value=True)
    mgr._check_pre_completion_notification()
    args, kwargs = mgr._dispatch_notification.call_args
    assert kwargs["event_type"] == "pre_complete"
    assert args[0] == expected
