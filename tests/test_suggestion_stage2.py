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
"""Stage 2 tests: fixes to the classic suggestion algorithms.

Covers what is left of them after register item 720 retired the end-setting
optimisers (end_energy, Min Off Gap, the batch stop/start thresholds):
  1. off_delay derived from real intra-cycle pauses (pumps and Threshold Devices)
  2. the watchdog interval kept near the update cadence
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

from custom_components.ha_washdata.suggestion_engine import (
    SuggestionEngine,
    _measured_off_delay_floor,
)
from custom_components.ha_washdata.const import (
    CONF_OFF_DELAY,
    CONF_WATCHDOG_INTERVAL,
    DEFAULT_OFF_DELAY,
    DEVICE_TYPE_OTHER,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _engine(cycles: list[dict[str, Any]], device_type: str = "washing_machine") -> SuggestionEngine:
    hass = MagicMock()
    hass.config_entries.async_get_entry.return_value = None
    store = MagicMock()
    store.get_past_cycles.return_value = cycles
    store.get_profiles.return_value = {}
    store.get_suggestions.return_value = {}
    return SuggestionEngine(hass, "entry1", store, device_type=device_type)


def _trace_with_pause(
    peak: float = 1000.0,
    duration: float = 3600.0,
    n: int = 240,
    pause_start_frac: float = 0.5,
    pause_len_s: float = 150.0,
) -> list[list[float]]:
    """Clean shape with one internal pause (power -> 0) that resumes."""
    step = duration / (n - 1)
    ps = pause_start_frac * duration
    pts: list[list[float]] = []
    for i in range(n):
        t = i * step
        frac = i / (n - 1)
        if ps <= t <= ps + pause_len_s:
            p = 0.0
        elif frac < 0.1:
            p = peak * (frac / 0.1)
        elif frac > 0.9:
            p = peak * max(0.0, (1.0 - frac) / 0.1)
        else:
            p = peak
        pts.append([round(t, 1), round(p, 1)])
    return pts


def _cycle(power_data, *, cid="c", profile="Cotton", status="completed", duration=None, **extra):
    if duration is None:
        duration = power_data[-1][0] if power_data else 0.0
    c = {
        "id": cid,
        "status": status,
        "profile_name": profile,
        "duration": duration,
        "power_data": power_data,
        "start_time": "2026-01-01T10:00:00+00:00",
    }
    c.update(extra)
    return c


# ---------------------------------------------------------------------------
# 1. off_delay from pauses
# ---------------------------------------------------------------------------


def test_off_delay_from_pauses_beats_cadence() -> None:
    # 6 cycles, each with a ~150s internal pause. off_delay must exceed the
    # pause (p95 + 60s), which is far larger than cadence*5 (5s*5=25s). A
    # Threshold Device: one of the types that keep the suggestion (item 720).
    cycles = [_cycle(_trace_with_pause(pause_len_s=150.0), cid=f"p{i}") for i in range(6)]
    out = _engine(cycles, device_type=DEVICE_TYPE_OTHER).generate_operational_suggestions(
        p95_dt=5.0, median_dt=5.0
    )
    off = out[CONF_OFF_DELAY]["value"]
    assert off >= 150 + 60 - 30  # ~p95(150)+60, allow sampling granularity
    assert "pause" in out[CONF_OFF_DELAY]["reason"].lower()


def test_no_off_delay_without_traces() -> None:
    # No cycles at all -> no pauses measurable -> nothing proposed (audit
    # 2026-11-16: the cadence fallback raised it with nothing measured).
    out = _engine([], device_type=DEVICE_TYPE_OTHER).generate_operational_suggestions(
        p95_dt=20.0, median_dt=20.0
    )
    assert CONF_OFF_DELAY not in out


def test_off_delay_without_traces_is_left_as_set_on_a_dishwasher() -> None:
    """With no measurement the setting in force stays: the 1800 s prior was
    proposed to dishwashers whose clean history the mid_restart filter had
    emptied and ended their cycles minutes later (audit 2026-11-16)."""
    out = _engine([], device_type="dishwasher").generate_operational_suggestions(
        p95_dt=30.0, median_dt=30.0
    )
    assert CONF_OFF_DELAY not in out


def test_off_delay_measured_floor_honours_lower_device_priors() -> None:
    """Device priors *below* the generic default (pumps, 20s) are not raised."""
    assert _measured_off_delay_floor(20) == 20
    assert _measured_off_delay_floor(1800) == DEFAULT_OFF_DELAY


# ---------------------------------------------------------------------------
# 1b. watchdog interval
# ---------------------------------------------------------------------------


def test_watchdog_tracks_update_cadence_not_a_multiple_of_it() -> None:
    """Watchdog is a tick period, not a threshold: keep it near the cadence.

    It can never cause a false stop (staleness is gated by
    no_update_active_timeout), but every extra second is end-detection lag, so
    the old 3x-p95 multiple was pure latency.
    """
    out = _engine([]).generate_operational_suggestions(p95_dt=60.3, median_dt=30.1)
    wd = out[CONF_WATCHDOG_INTERVAL]["value"]
    # max(ceil(60.3)+1=62, 2*ceil(30.1)+1=63) → 63
    assert wd == 63, f"expected max(ceil(60.3)+1, 2*ceil(30.1)+1), got {wd}"
    # Still above the p95 gap so a normal skipped sample never looks stale.
    assert wd > 60.3
    # Also satisfies reconciler Rule 3a (>= 2 * sampling interval).
    assert wd >= 2 * 31  # 2 * ceil(30.1)


def test_watchdog_never_below_30s() -> None:
    out = _engine([]).generate_operational_suggestions(p95_dt=2.0, median_dt=2.0)
    assert out[CONF_WATCHDOG_INTERVAL]["value"] == 30
