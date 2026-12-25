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
"""Issue #575: the curve pre-roll gets its own anchor level (register item 824).

The pre-roll (#430) anchored on ``start_threshold_w``, so a start threshold set
high enough to ignore standby flicker and pump blips lost every run-up below it
(a dryer's ~110 W drum run-up under a 150 W start; a dishwasher's 12-20 W first
fill under a 40 W start). ``curve_preroll_threshold_w`` is that anchor alone:
0 = the start threshold (the default, nothing changes), at or below the stop
threshold = the start threshold (standby would back-date the start into idle
time), above the start threshold = capped at it. The chain break and the window
are untouched.

Based on @kdjkdjkdj's reference implementation, which floored the level at the
stop threshold instead of falling back to the start threshold.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import Mock

import pytest
from homeassistant.core import HomeAssistant

from custom_components.ha_washdata import playground
from custom_components.ha_washdata.const import (
    CONF_CURVE_PREROLL_SECONDS,
    CONF_CURVE_PREROLL_THRESHOLD_W,
    DEFAULT_CURVE_PREROLL_THRESHOLD_W,
    DOMAIN,
)
from custom_components.ha_washdata.cycle_detector import (
    CycleDetector,
    CycleDetectorConfig,
    effective_curve_preroll_threshold_w,
)
from custom_components.ha_washdata.detector_config import build_detector_config

START_W = 150.0
STOP_W = 12.0


def _dt(offset_s: float) -> datetime:
    return datetime(2026, 12, 18, 9, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=offset_s)


# A dryer whose drum run-up (111 W at t=120) sits under the 150 W start threshold;
# the heater comes in at t=180 and the cycle commits on it. 7 W at t=60 is standby
# flicker, above the 12 W stop threshold it is not.
DRYER_RUNUP = [(0, 1.0), (60, 7.0), (120, 111.0)] + [
    (t, 356.0 if t == 180 else 397.0) for t in range(180, 480, 60)
]


def _config(anchor: float | None, *, preroll: float = 300.0) -> CycleDetectorConfig:
    kwargs: dict[str, Any] = {}
    if anchor is not None:
        kwargs["curve_preroll_threshold_w"] = anchor
    return CycleDetectorConfig(
        min_power=5.0,
        off_delay=60,
        completion_min_seconds=600,
        start_duration_threshold=56.0,
        start_energy_threshold=0.5,
        start_threshold_w=START_W,
        stop_threshold_w=STOP_W,
        curve_preroll_seconds=preroll,
        **kwargs,
    )


def _run(config: CycleDetectorConfig, readings=DRYER_RUNUP) -> CycleDetector:
    det = CycleDetector(
        config=config, on_state_change=Mock(), on_cycle_end=Mock(), profile_matcher=None
    )
    for offset, power in readings:
        det.process_reading(power, _dt(offset))
    return det


def _trace(det: CycleDetector) -> tuple[datetime | None, list[tuple[datetime, float]]]:
    return det._current_cycle_start, list(det._power_readings)


# ---------------------------------------------------------------------------
# The anchor rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, START_W),  # default: the start threshold
        (None, START_W),
        ("", START_W),
        ("abc", START_W),
        (float("nan"), START_W),
        (float("inf"), START_W),
        (-5.0, START_W),
        (1.0, START_W),  # inside standby
        (STOP_W, START_W),  # at stop: still standby
        (STOP_W + 0.1, STOP_W + 0.1),  # strictly above stop
        (20.0, 20.0),
        (START_W, START_W),
        (500.0, START_W),  # above start: capped
    ],
)
def test_effective_anchor_rule(value: Any, expected: float) -> None:
    assert effective_curve_preroll_threshold_w(value, START_W, STOP_W) == pytest.approx(expected)


def test_default_is_zero_everywhere() -> None:
    assert DEFAULT_CURVE_PREROLL_THRESHOLD_W == 0.0
    assert CycleDetectorConfig(min_power=5.0, off_delay=60).curve_preroll_threshold_w == 0.0
    assert build_detector_config({}, {}, "dryer").curve_preroll_threshold_w == 0.0
    built = build_detector_config({CONF_CURVE_PREROLL_THRESHOLD_W: 20}, {}, "dryer")
    assert built.curve_preroll_threshold_w == 20.0


# ---------------------------------------------------------------------------
# The detector
# ---------------------------------------------------------------------------


def test_default_is_identical_to_the_start_threshold_anchor() -> None:
    """Unset and 0 both reproduce today's trace: the run-up stays out."""
    unset = _run(_config(None))
    zero = _run(_config(0.0))
    assert _trace(zero) == _trace(unset)
    assert unset._current_cycle_start == _dt(180)
    assert unset._power_readings[0] == (_dt(180), 356.0)


def test_a_lower_anchor_carries_the_run_up() -> None:
    det = _run(_config(20.0))
    assert det._current_cycle_start == _dt(120)
    assert det._power_readings[0] == (_dt(120), 111.0)
    # The 7 W flicker before it is under the anchor and stays out.
    assert all(ts >= _dt(120) for ts, _p in det._power_readings)


def test_the_earliest_reading_at_the_anchor_wins() -> None:
    readings = [(0, 1.0), (60, 98.0), (120, 111.0)] + DRYER_RUNUP[3:]
    det = _run(_config(20.0), readings)
    assert det._current_cycle_start == _dt(60)


@pytest.mark.parametrize("anchor", [1.0, 6.0, STOP_W])
def test_an_anchor_at_or_below_stop_falls_back_to_start(anchor: float) -> None:
    """Not floored at stop (the reference patch): at or below stop is standby."""
    assert _trace(_run(_config(anchor))) == _trace(_run(_config(0.0)))


def test_an_anchor_above_start_is_capped_at_start() -> None:
    """A level above start may not make the pre-roll carry less than today.

    A 160 W probe at t=120 clears the 150 W start; an uncapped 300 W anchor would
    skip it and anchor on the commit.
    """
    readings = [(0, 1.0), (60, 7.0), (120, 160.0), (150, 3.0)] + DRYER_RUNUP[3:]
    default = _run(_config(0.0), readings)
    assert default._current_cycle_start == _dt(120)
    assert _trace(_run(_config(300.0), readings)) == _trace(default)


def test_the_anchor_does_nothing_while_the_pre_roll_is_off() -> None:
    off_default = _run(_config(0.0, preroll=0.0))
    off_anchor = _run(_config(20.0, preroll=0.0))
    assert _trace(off_anchor) == _trace(off_default)
    assert off_anchor._current_cycle_start == _dt(180)


def test_the_chain_break_still_applies() -> None:
    """Only the anchor moved: a run-up more than 90 s before the chain is not carried."""
    readings = [(0, 1.0), (20, 111.0), (140, 5.0)] + DRYER_RUNUP[3:]
    det = _run(_config(20.0), readings)
    assert det._current_cycle_start == _dt(180)


# ---------------------------------------------------------------------------
# Playground
# ---------------------------------------------------------------------------


def test_the_playground_applies_and_reports_the_anchor() -> None:
    base = _config(0.0)
    assert playground.effective_settings(base, None)[CONF_CURVE_PREROLL_THRESHOLD_W] == 0.0

    sim = playground.build_sim_config(base, {CONF_CURVE_PREROLL_THRESHOLD_W: 20.0})
    assert sim.curve_preroll_threshold_w == 20.0
    assert _run(sim)._current_cycle_start == _dt(120)
    assert playground._sim_config_summary(sim)["curve_preroll_threshold_w"] == 20.0

    # The summary reports the level the sim anchored on, not the raw override.
    below_stop = playground.build_sim_config(base, {CONF_CURVE_PREROLL_THRESHOLD_W: 1.0})
    assert playground._sim_config_summary(below_stop)["curve_preroll_threshold_w"] == START_W
    assert playground._sim_config_summary(base)["curve_preroll_threshold_w"] == START_W
    assert CONF_CURVE_PREROLL_THRESHOLD_W in playground.SETTING_KEYS


# ---------------------------------------------------------------------------
# Saving the option (real HA)
# ---------------------------------------------------------------------------


async def _set_options(hass: HomeAssistant, client: Any, entry_id: str, options: dict) -> dict:
    await client.send_json_auto_id({
        "type": f"{DOMAIN}/set_options", "entry_id": entry_id, "options": options,
    })
    res = await client.receive_json()
    await hass.async_block_till_done()
    return res


@pytest.mark.parametrize(
    ("submitted", "stored"),
    [
        (20, 20.0),
        (0, 0.0),
        (-5, 0.0),
        (2.5, 2.5),
        ("", None),
        (None, None),
        ("abc", None),
    ],
)
async def test_set_options_normalises_the_anchor(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any,
    submitted: Any, stored: float | None,
) -> None:
    entry = await setup_washdata_entry(
        device_type="dryer", options={CONF_CURVE_PREROLL_SECONDS: 300.0}
    )
    client = await hass_ws_client(hass)
    res = await _set_options(
        hass, client, entry.entry_id, {CONF_CURVE_PREROLL_THRESHOLD_W: submitted}
    )
    assert res["success"], res
    manager = hass.data[DOMAIN][entry.entry_id]
    if stored is None:
        assert CONF_CURVE_PREROLL_THRESHOLD_W not in entry.options
        assert manager.detector.config.curve_preroll_threshold_w == 0.0
    else:
        assert entry.options[CONF_CURVE_PREROLL_THRESHOLD_W] == stored
        assert manager.detector.config.curve_preroll_threshold_w == stored


async def test_clearing_the_anchor_is_recorded_and_restores_the_default(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any
) -> None:
    entry = await setup_washdata_entry(
        device_type="dryer",
        options={CONF_CURVE_PREROLL_SECONDS: 300.0, CONF_CURVE_PREROLL_THRESHOLD_W: 20.0},
    )
    client = await hass_ws_client(hass)
    res = await _set_options(hass, client, entry.entry_id, {CONF_CURVE_PREROLL_THRESHOLD_W: ""})
    assert res["success"], res
    assert CONF_CURVE_PREROLL_THRESHOLD_W not in entry.options
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    rows = {r["key"]: r for r in store.get_settings_changelog()}
    assert rows[CONF_CURVE_PREROLL_THRESHOLD_W]["old"] == 20.0
    assert rows[CONF_CURVE_PREROLL_THRESHOLD_W]["new"] is None
