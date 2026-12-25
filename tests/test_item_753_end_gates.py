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
"""Register item 753: every cycle end stores and logs the gate that closed it (0.6.3).

``termination_reason`` stays the coarse value learning and automations read;
``end_gate`` names the exact path, is required at every end site and is logged
once per end ("Cycle ended by <gate>: ...").
"""
from __future__ import annotations

import ast
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest

from custom_components.ha_washdata.const import (
    STATE_OFF,
    EndGate,
    TerminationReason,
)
from custom_components.ha_washdata.cycle_detector import CycleDetector, CycleDetectorConfig

ROOT = Path(__file__).resolve().parent.parent
INTEGRATION = ROOT / "custom_components" / "ha_washdata"
DEVTOOLS = ROOT / "devtools"

SPEC_GATES = {
    "quiet_wait", "quiet_wait_flat_standby", "quiet_wait_pulses", "duration_anchored",
    "standby_band", "standby_band_loose", "smart", "anticrease_finalise", "terminal_drop",
    "duration_cap", "flat_power", "watchdog_zombie", "watchdog_unmatched_ceiling",
    "watchdog_ghost", "watchdog_stale_low_power", "watchdog_stale_active", "replay_flush",
    "door", "external", "user_finish", "user_cancel", "recording", "user_pause_expired",
}


def _at(seconds: float) -> datetime:
    return datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=seconds)


def _detector(**overrides) -> tuple[CycleDetector, Mock]:
    cfg = dict(
        min_power=5.0, off_delay=60, interrupted_min_seconds=150,
        completion_min_seconds=600, start_duration_threshold=0.0,
    )
    cfg.update(overrides)
    ended = Mock()
    det = CycleDetector(config=CycleDetectorConfig(**cfg), on_state_change=Mock(), on_cycle_end=ended)
    return det, ended


def _run(det: CycleDetector, watts: float = 2000.0, seconds: int = 1000) -> None:
    det.process_reading(100.0, _at(0))
    det.process_reading(100.0, _at(10))
    det.process_reading(watts, _at(seconds))


def test_end_gate_values() -> None:
    assert {g.value for g in EndGate} == SPEC_GATES
    assert TerminationReason.USER_FINISH == "user_finish"
    assert TerminationReason.USER_CANCEL == "user_cancel"


def _calls(tree: ast.AST, names: set[str]) -> list[ast.Call]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in names:
                out.append(node)
    return out


def test_every_end_call_names_its_gate() -> None:
    """A new end path cannot skip naming itself: every call passes the keyword."""
    missing = []
    files = [*INTEGRATION.rglob("*.py"), *DEVTOOLS.rglob("*.py")]
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for call in _calls(tree, {"_finish_cycle", "force_end"}):
            func = call.func
            name = func.attr if isinstance(func, ast.Attribute) else func.id
            keyword = "end_gate" if name == "_finish_cycle" else "gate"
            if not any(k.arg in (keyword, None) for k in call.keywords):
                missing.append(f"{path.relative_to(ROOT)}:{call.lineno} {name}")
    assert not missing, missing


def test_watchdog_gates_match_their_branches() -> None:
    """Each manager watchdog force-end passes the gate its own warning names."""
    tree = ast.parse((INTEGRATION / "manager.py").read_text(encoding="utf-8"))
    expected = {
        "Zombie cycle": EndGate.WATCHDOG_ZOMBIE,
        "Unmatched idle cycle": EndGate.WATCHDOG_UNMATCHED_CEILING,
        "Ghost cycle": EndGate.WATCHDOG_GHOST,
        "Low-power state stale": EndGate.WATCHDOG_STALE_LOW_POWER,
    }
    seen: dict[str, str] = {}
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.AsyncFunctionDef | ast.FunctionDef):
            continue
        warning = None
        for node in sorted(
            (n for n in ast.walk(fn) if isinstance(n, ast.Call)), key=lambda n: n.lineno
        ):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "warning" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    warning = arg.value
                elif isinstance(arg, ast.JoinedStr):
                    warning = "".join(
                        v.value for v in arg.values if isinstance(v, ast.Constant)
                    )
            if isinstance(func, ast.Attribute) and func.attr == "force_end" and warning:
                gate = next(k.value for k in node.keywords if k.arg == "gate")
                key = next((k for k in expected if k in warning), warning)
                seen[key] = ast.unparse(gate)
    assert seen == {k: f"EndGate.{v.name}" for k, v in expected.items()}


def test_a_quiet_end_stores_and_logs_its_gate(caplog: pytest.LogCaptureFixture) -> None:
    det, ended = _detector()
    caplog.set_level(logging.INFO, logger="custom_components.ha_washdata.cycle_detector")
    _run(det)
    for i in range(1, 81):
        det.process_reading(0.0, _at(1000 + i))
    data = ended.call_args[0][0]
    assert data["end_gate"] == EndGate.QUIET_WAIT
    assert data["termination_reason"] == TerminationReason.TIMEOUT
    lines = [r.getMessage() for r in caplog.records if "Cycle ended by" in r.getMessage()]
    assert len(lines) == 1
    assert "Cycle ended by quiet_wait: timeout, completed, " in lines[0]
    assert "Cycle Finished" not in caplog.text


def test_force_end_stores_its_gate() -> None:
    det, ended = _detector()
    _run(det, seconds=1200)
    det.force_end(_at(1200), gate=EndGate.WATCHDOG_ZOMBIE)
    data = ended.call_args[0][0]
    assert data["end_gate"] == EndGate.WATCHDOG_ZOMBIE
    assert data["termination_reason"] == TerminationReason.FORCE_STOPPED


def test_force_end_stuck_is_stale_active() -> None:
    det, ended = _detector()
    _run(det, seconds=1200)
    det.force_end_stuck(_at(1200))
    assert ended.call_args[0][0]["end_gate"] == EndGate.WATCHDOG_STALE_ACTIVE


def test_external_end_stores_its_gate() -> None:
    det, ended = _detector()
    _run(det)
    det.user_stop(gate=EndGate.EXTERNAL)
    data = ended.call_args[0][0]
    assert data["end_gate"] == EndGate.EXTERNAL
    assert data["termination_reason"] == TerminationReason.EXTERNAL


def test_a_press_without_a_cycle_logs_nothing(caplog: pytest.LogCaptureFixture) -> None:
    det, ended = _detector()
    caplog.set_level(logging.INFO, logger="custom_components.ha_washdata.cycle_detector")
    assert det.state == STATE_OFF
    det.user_stop()
    det.force_end(_at(0), gate=EndGate.WATCHDOG_GHOST)
    assert not ended.called
    assert "Cycle ended by" not in caplog.text


def test_the_flat_standby_skip_has_its_own_gate() -> None:
    """DETECT-08: the energy gate skipped as a flat standby is not a plain quiet wait."""
    det, ended = _detector(end_energy_threshold=0.01)
    _run(det)
    det._flat_standby_tail = lambda _ts: True  # noqa: SLF001
    # 1.5 W is under Stop (2 W) but integrates past the 0.01 Wh bar over the window.
    for i in range(1, 400):
        det.process_reading(1.5, _at(1000 + 2 * i))
        if ended.called:
            break
    assert ended.called
    assert ended.call_args[0][0]["end_gate"] == EndGate.QUIET_WAIT_FLAT_STANDBY


def test_a_window_of_ignored_pulses_has_its_own_gate() -> None:
    """Every reading in the gate window is a pulse the quiet timers ignore (#474)."""
    det, ended = _detector()
    _run(det)
    det.process_reading(0.0, _at(1001))
    det._in_quiet_pulse = lambda _ts: True  # noqa: SLF001
    for i in range(2, 200):
        det.process_reading(0.0, _at(1000 + i))
        if ended.called:
            break
    assert ended.called
    assert ended.call_args[0][0]["end_gate"] == EndGate.QUIET_WAIT_PULSES


def test_the_duration_anchored_backstop_has_its_own_gate() -> None:
    """An ambiguous match whose quiet wait the energy gate holds open closes at
    ~2x expected through the backstop (#296/#311). The existing test of it ends by
    the plain quiet wait instead (its fluctuating baseline lets the gate pass),
    which the gate made visible."""
    matcher = Mock(side_effect=lambda readings: ("Heavy", 0.9, 3600.0, "Washing", False, True))
    ended = Mock()
    det = CycleDetector(
        config=CycleDetectorConfig(
            min_power=5.0, off_delay=60, interrupted_min_seconds=150,
            completion_min_seconds=600, start_duration_threshold=0.0,
            start_energy_threshold=0.0, start_threshold_w=6.0, stop_threshold_w=4.0,
        ),
        on_state_change=Mock(), on_cycle_end=ended, profile_matcher=matcher,
    )
    det._flat_standby_tail = lambda _ts: False  # noqa: SLF001  (keep the gate shut)
    for t in range(0, 1800, 30):
        det.process_reading(100.0, _at(t))
    assert det._match_ambiguous is True  # noqa: SLF001
    t = 1800
    while not ended.called and t < 9000:
        det.process_reading(3.9, _at(t))  # 3.9 W over 60 s: 0.065 Wh > the 0.05 bar
        t += 30
    assert ended.called
    data = ended.call_args[0][0]
    assert data["end_gate"] == EndGate.DURATION_ANCHORED
    assert data["termination_reason"] == TerminationReason.TIMEOUT
    assert t >= 7200  # 2x the 3600 s expected


# ---------------------------------------------------------------------------
# Task 5: edits, recordings and the Playground
# ---------------------------------------------------------------------------


async def test_a_merge_drops_the_first_parts_gate(hass) -> None:
    """The kept first part's gate no longer says how the merged cycle ended."""
    from unittest.mock import AsyncMock, patch

    from custom_components.ha_washdata.profile_store import ProfileStore

    with patch("custom_components.ha_washdata.profile_store.WashDataStore"):
        store = ProfileStore(hass, "e")
    store._data = {"past_cycles": [], "profiles": {}, "envelopes": {}, "pending_feedback": {}}  # noqa: SLF001
    store.async_save = AsyncMock()
    store.async_rebuild_envelope = AsyncMock()
    t0 = datetime(2026, 8, 1, 10, 0, tzinfo=timezone.utc)

    def part(cid: str, start: datetime, gate: str) -> dict:
        return {
            "id": cid, "start_time": start.isoformat(),
            "end_time": (start + timedelta(seconds=300)).isoformat(), "duration": 300.0,
            "status": "completed", "termination_reason": "timeout", "end_gate": gate,
            "power_data": [[float(i), 100.0] for i in range(0, 301, 30)], "profile_name": None,
        }

    store._data["past_cycles"] = [  # noqa: SLF001
        part("A", t0, EndGate.QUIET_WAIT), part("B", t0 + timedelta(seconds=600), EndGate.SMART),
    ]
    new_id = await store.apply_merge_interactive(["A", "B"], None)
    merged = next(c for c in store.get_past_cycles() if c["id"] == new_id)
    assert "end_gate" not in merged


async def test_a_processed_recording_is_stamped_recording(
    hass, setup_washdata_entry, hass_ws_client
) -> None:
    from custom_components.ha_washdata.const import DOMAIN

    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    manager = hass.data[DOMAIN][entry.entry_id]
    t0 = datetime(2026, 8, 1, 10, 0, tzinfo=timezone.utc)
    manager.recorder._last_run = {  # noqa: SLF001
        "start_time": t0.isoformat(),
        "end_time": (t0 + timedelta(minutes=30)).isoformat(),
        "data": [[(t0 + timedelta(seconds=s)).isoformat(), 400.0] for s in range(0, 1801, 30)],
    }
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({
        "type": f"{DOMAIN}/process_recording", "entry_id": entry.entry_id,
        "profile_name": "Cotton", "save_mode": "new_profile",
    })
    res = await client.receive_json()
    assert res["success"] is True, res
    stored = manager.profile_store.get_past_cycles()[-1]
    assert stored["end_gate"] == EndGate.RECORDING
    assert "termination_reason" not in stored  # _is_recorded_cycle's signature stays


def _sim_cycle() -> dict:
    pts = [[float(t), 500.0] for t in range(0, 1200, 30)] + [[1200.0, 0.0]]
    return {"id": "syn", "start_time": "2026-05-01T08:00:00+00:00", "duration": 1200.0,
            "status": "completed", "power_data": pts}


def test_the_playground_outcome_names_the_gate() -> None:
    from custom_components.ha_washdata import playground

    cfg = CycleDetectorConfig(
        min_power=2.0, off_delay=60, device_type="washing_machine", min_off_gap=60,
        start_threshold_w=3.0, stop_threshold_w=1.5, completion_min_seconds=600,
    )
    d = playground.simulate_cycle_detail(_sim_cycle(), cfg, None, None, {})
    assert d["outcome"]["end_gate"] == EndGate.QUIET_WAIT
    finished = [e for e in d["events"] if e["type"] == "finished"]
    assert finished and finished[-1]["detail"].endswith(" gate=quiet_wait")
    assert finished[-1]["detail"].startswith("reason=timeout ")
    row = playground._detail_to_row({**d, "cycle_id": "syn"})  # noqa: SLF001
    assert row["end_gate"] == "quiet_wait"


def test_a_gate_change_alone_is_no_end_timing_change() -> None:
    from custom_components.ha_washdata import playground

    base = {"cycle_id": "c", "match_correct": True, "termination_reason": "timeout",
            "end_gate": "quiet_wait", "duration_s": 3600.0}
    diff = playground._diff_rows([base], [{**base, "end_gate": "quiet_wait_pulses"}])  # noqa: SLF001
    assert diff["end_timing_changed"] == []


def test_end_gate_eval_counts_ends_per_gate() -> None:
    import sys

    devtools = Path(__file__).resolve().parents[1] / "devtools"
    if str(devtools) not in sys.path:
        sys.path.insert(0, str(devtools))
    import end_gate_eval  # noqa: PLC0415

    rows = [
        {"detected": True, "device_type": "dryer", "end_gate": "smart"},
        {"detected": True, "device_type": "dryer", "end_gate": "quiet_wait"},
        {"detected": True, "device_type": "washing_machine", "end_gate": "quiet_wait"},
        {"detected": False, "device_type": "dryer", "end_gate": None},
    ]
    assert end_gate_eval.gate_counts(rows) == {
        "ALL": {"smart": 1, "quiet_wait": 2},
        "dryer": {"smart": 1, "quiet_wait": 1},
        "washing_machine": {"quiet_wait": 1},
    }
    # Kept out of the --check baseline.
    assert "end_gate" not in str(end_gate_eval._baseline_summary.__code__.co_names)  # noqa: SLF001
