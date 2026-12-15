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
"""PR #558 review round 44 reproducers: the devtools harnesses (item 814)."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
TESTBOX = REPO / "devtools" / "testbox"
sys.path.insert(0, str(REPO / "devtools"))

from tests.test_pr558_review_r36 import _relabel_run, _sle  # noqa: E402

_T0 = datetime(2026, 10, 1, 8, tzinfo=timezone.utc)


# ── min_off_gap_eval: the sizing exit names every minimum ─────────────────────


def test_the_sizing_exit_names_the_bridged_span_minimum(monkeypatch, capsys) -> None:
    """r44 min_off_gap_eval 327: an export with five clean traces and no bridged
    span fails the sizing check, and the exit listed only the cycle and trace
    counts it already met."""
    import min_off_gap_eval  # noqa: PLC0415

    monkeypatch.setattr(min_off_gap_eval, "_paths", lambda _all: ["x.json"])
    monkeypatch.setattr(min_off_gap_eval, "_scan", lambda _job: None)
    assert min_off_gap_eval.main([]) == 2
    err = capsys.readouterr().err
    assert ">= 3 bridged spans" in err, err


# ── suggestion_loop_eval --compare: one device set, one implementation ─────────


def _inputs(**over) -> dict:
    return {"source": "abc", "code": "c0de", "rounds": 4, "legacy": [],
            "keep_locks": False, "idle_hold": False, **over}


def _pair() -> tuple[dict, dict]:
    loop = _sle()
    arm = {**_relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0), "inputs": _inputs()}
    return {**arm, "relabel": None}, arm


def test_the_relabel_gate_refuses_an_arm_device_the_baseline_lacks() -> None:
    """r44 suggestion_loop_eval 2309: a baseline of device A and an arm of A and B
    passed without checking B. The two reports must cover the same devices."""
    loop = _sle()
    base, arm = _pair()
    assert loop.compare_relabel([base], [arm]) == []
    other = {**arm, "device": "e"}
    bad = loop.compare_relabel([base], [arm, other])
    assert bad == ["e: in the arm, missing from the baseline"], bad
    # Reports that cover the same devices keep their per-device checks.
    assert loop.compare_relabel([base, {**base, "device": "e"}], [arm, other]) == []


def test_the_relabel_gate_refuses_reports_from_different_code() -> None:
    """r44 suggestion_loop_eval 1575: a baseline kept from before a detector or
    suggestion change paired with a later arm, as long as the export and flags
    matched. Each report records a source fingerprint; a missing or different one
    is no pair."""
    loop = _sle()
    base, arm = _pair()
    bad = loop.compare_relabel([base], [{**arm, "inputs": _inputs(code="beef")}])
    assert len(bad) == 1 and "code" in bad[0], bad
    no_code = {k: v for k, v in _inputs().items() if k != "code"}
    for b_in, a_in, named in ((no_code, no_code, "baseline and arm"),
                              (_inputs(), no_code, "arm"), (no_code, _inputs(), "baseline")):
        bad = loop.compare_relabel([{**base, "inputs": b_in}], [{**arm, "inputs": a_in}])
        assert len(bad) == 1 and f"the {named} result" in bad[0] and "fingerprint" in bad[0], bad


def test_a_device_result_records_the_source_fingerprint(tmp_path) -> None:
    """The fingerprint covers the integration and the harness: both runs of one
    tree carry the same one, whatever the relabel mode."""
    from tests.test_suggestion_loop_eval import _export  # noqa: PLC0415

    loop = _sle()
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth" / "export.json").write_text(json.dumps(_export()))

    def inputs(relabel) -> dict:
        return loop.DeviceLoop(tmp_path, "synth/export.json", 3, (), False, False,
                               relabel=relabel).result()["inputs"]

    base = inputs(None)
    assert base["code"] == loop.source_fingerprint() and len(base["code"]) == 16
    assert inputs("quiet")["code"] == base["code"]
    files = {p.relative_to(REPO).as_posix() for p in loop._source_files()}  # noqa: SLF001
    assert {"custom_components/ha_washdata/suggestion_engine.py",
            "custom_components/ha_washdata/cycle_detector.py",
            "custom_components/ha_washdata/ml/engine.py",
            "devtools/suggestion_loop_eval.py", "devtools/eval.py"} <= files


# ── suggestion_loop_eval: an abort under the fixed point fails the check ───────


def test_a_cycle_only_the_export_measured_fails_the_fixed_point(monkeypatch) -> None:
    """r44 suggestion_loop_eval 2030: a cycle replayed unmatched under the export's
    options that aborts under the fixed point's was listed as skipped, and the run
    exited 0. It fails; a cycle neither option set could measure stays listed only."""
    loop = _sle()
    measured = {"split": False, "interrupted": False, "force_stopped": False, "lag": 30.0}
    aborted = {"skipped": "the replay aborted on an error"}
    short = {"skipped": "fewer than 2 real readings above the recorded stop threshold"}
    rows = {("initial", 0): measured, ("final", 0): aborted,
            ("initial", 1): short, ("final", 1): short,
            ("initial", 2): aborted, ("final", 2): measured}

    def task(job):
        path, arm, _options, idx = job
        return path, arm, idx, rows[(arm, idx)]

    monkeypatch.setattr(loop, "_unmatched_task", task)
    monkeypatch.setattr(loop, "_replayable", lambda _c: True)
    dev = SimpleNamespace(path="dev", options0={"off_delay": 180}, options={"off_delay": 60},
                          past=[{"id": "lost"}, {"id": "never"}, {"id": "gained"}],
                          unmatched=None)
    loop._unmatched_arm([dev], 1)  # noqa: SLF001
    assert dev.unmatched["unmeasured_added"] == ["lost"]
    assert {s["id"] for s in dev.unmatched["skipped"]} == {"lost", "never", "gained"}
    result = {"device": "d", "keys": {}, "cooldown_leaks": [], "unmatched": dev.unmatched,
              "rounds": [{"cooldown_active_after_expiry": False,
                          "replay": {"idle_above_stop": 0}}]}
    bad = loop.failures([result])
    assert len(bad) == 1 and "lost" in bad[0] and "could not replay" in bad[0], bad


# ── suggestion_loop_eval: a replay tail that raises is unmeasured ──────────────


class _TailRaiseSim:
    """A replay whose recorded trace went through; the synthetic tail's first
    reading, or ``--idle-hold``'s force-end, raises."""

    def __init__(self, cyc, cfg, _view, store, options, _x, compute_series=False,
                 prebuilt=None):
        self.ready, self.n_readings = True, 40
        self.base = _T0
        self.readings = [(_T0 + timedelta(minutes=i), 1500.0) for i in range(40)]
        self.cursor = {"t": 0.0}
        self.captured: list[dict] = []
        self.discarded: list[str | None] = []
        self.cycle_ends: list[dict] = []
        self._aborted = False
        self.config = cfg

        class _Det:
            state = "running"

            def process_reading(self, *_a, **_k) -> None:
                return None

            def _on_state_change(self, _old, _new) -> None:
                return None

            def _on_cycle_end(self, _data: dict) -> None:
                return None

            def force_end(self, *_a, **_k) -> None:
                raise RuntimeError("force end failed")

        self.detector = _Det()

    @property
    def kept(self) -> list[dict]:
        return []

    def step(self, _a, _b) -> None:
        return None

    def tail_step(self, _ts) -> None:
        raise RuntimeError("tail reading failed")

    def run_tail(self) -> None:  # the Playground's own tail catches its errors
        self._aborted = True


def _standby_src() -> dict:
    """A run whose kept tail sits at 5 W: under a 10 W recorded stop, above 2 W."""
    pts = [[t * 60.0, 1500.0] for t in range(40)] + [[2400.0 + t * 60.0, 5.0] for t in range(6)]
    return {"id": "main", "start_time": _T0.isoformat(), "status": "completed",
            "profile_name": "Eco", "power_data": pts}


def _cfg() -> SimpleNamespace:
    return SimpleNamespace(min_power=1.0, stop_threshold_w=2.0, off_delay=180.0,
                           min_off_gap=180.0, interrupted_min_seconds=150.0,
                           completion_min_seconds=600.0)


@pytest.mark.parametrize("idle_hold", [False, True])
def test_a_matched_replay_whose_finish_raises_is_unmeasured(monkeypatch, idle_hold) -> None:
    """r44 suggestion_loop_eval 726: ``run_tail`` calls ``sim.tail_step`` directly
    and ``--idle-hold`` calls ``force_end`` directly, so their error stopped the
    study. The cycle is unmeasured (None), as an abort inside the trace is."""
    loop = _sle()
    monkeypatch.setattr(loop.playground, "_DetailSim", _TailRaiseSim)
    rep = loop.replay_one(_standby_src(), _cfg(), None, None, {}, None, 10.0,
                          idle_hold=idle_hold)
    assert rep is None


def test_an_unmatched_replay_whose_force_end_raises_is_skipped(monkeypatch) -> None:
    """r44 suggestion_loop_eval 670: the unmatched arm's ``--idle-hold`` force-end
    raised out of the worker; the cycle is listed as aborted."""
    loop = _sle()
    dev = SimpleNamespace(
        past=[_standby_src()], s0=60.0, entry_data={}, recorded_stop=10.0, idle_hold=True,
        detector_config=lambda _o: _cfg(),
        match_side=lambda _o: (SimpleNamespace(profile_store=None), None),
    )
    monkeypatch.setitem(loop._DEVICES, "dev", dev)  # noqa: SLF001
    monkeypatch.setattr(loop.playground, "_DetailSim", _TailRaiseSim)
    _p, _a, _i, row = loop._unmatched_task(("dev", "initial", {}, 0))  # noqa: SLF001
    assert "abort" in row.get("skipped", ""), row


# ── suggestion_churn_eval: the operational pass holds a failed Off Delay check ─


def test_the_churn_operational_pass_holds_off_delay_as_live(tmp_path, monkeypatch) -> None:
    """r44 suggestion_churn_eval 321: live's background operational pass runs with
    ``hold_off_delay=True`` (learning.py), so a pump's Off Delay check that cannot
    run keeps the stored Off Delay and the cadence offers still go out. The study
    used a plain strict job and skipped the whole pass."""
    from tests.test_suggestion_churn_eval import _export, churn  # noqa: PLC0415
    from custom_components.ha_washdata.suggestion_engine import SuggestionEngine  # noqa: PLC0415

    (tmp_path / "synth").mkdir()
    (tmp_path / "synth" / "export.json").write_text(json.dumps(_export()))
    offered: list[dict] = []

    def operational(self, _p95, _median):
        if not self._hold_off_delay_on_check_error:  # noqa: SLF001
            raise RuntimeError("the Off Delay check could not run")
        return {"watchdog_interval": {"value": 123, "reason": "cadence"}}

    def gate(_lm, sug, owner=None):
        if owner == churn.OWNER_OPERATIONAL:
            offered.append(sug)

    monkeypatch.setattr(SuggestionEngine, "generate_operational_suggestions", operational)
    monkeypatch.setattr(SuggestionEngine, "generate_standby_floor_suggestions",
                        lambda self, *_a, **_k: {})
    monkeypatch.setattr(SuggestionEngine, "generate_start_threshold_suggestions",
                        lambda self, *_a, **_k: {})
    monkeypatch.setattr(churn.learning.LearningManager, "_apply_suggestions_and_notify", gate)
    monkeypatch.setattr(churn.sle, "apply_all", lambda *_a, **_k: ({}, None))
    row = churn.walk(str(tmp_path), "synth/export.json", "shipped")
    assert row["scan_errors"] == 0, row
    assert offered and all("watchdog_interval" in s for s in offered)


# ── testbox check_recording.sh: cleanup stops a Start whose reply was lost ─────


_FAKE_HACTL = """\
import sys
from pathlib import Path
with open(Path(__file__).with_name("calls.txt"), "a") as fh:
    fh.write(" ".join(sys.argv[1:]) + "\\n")
if sys.argv[1:3] == ["call", "ha_washdata.record_start"]:
    sys.exit(1)  # started on the box, the reply lost
"""


def test_the_recording_check_stops_a_start_whose_reply_was_lost(tmp_path) -> None:
    """r44 check_recording.sh 106: record_start started the recording but its
    reply was lost, so ``hactl`` failed before ``STARTED=1`` and the cleanup left
    the box recording; the next run refused. The cleanup is armed before the
    request (stopping an idle recorder is a no-op)."""
    script = TESTBOX / "check_recording.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    text = script.read_text(encoding="utf-8")
    start = text.index("restore_args() {")
    end = text.index("for w in 310 305 300;", start)
    (tmp_path / "fake_hactl.py").write_text(_FAKE_HACTL)
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "orig_options.json").write_text(json.dumps({"options": {}}))
    driver = (
        "set -euo pipefail\nsleep() { :; }\n"
        f'PY="{sys.executable}"\nHACTL=("$PY" "{tmp_path}/fake_hactl.py")\n'
        f'TMP="{tmp_path}/work"\nENTRY=01ENTRY\nDEVICE=dev1\n'
        'SENSOR=sensor.washdata_power\nORIG_POWER=0\nCHANGED_KEYS="power_sensor"\n'
        "STARTED=0\n" + text[start:end]
    )
    done = subprocess.run(["bash", "-c", driver], capture_output=True, text=True, timeout=60)
    assert done.returncode != 0
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert any(c.startswith("call ha_washdata.record_start") for c in calls), calls
    assert "call ha_washdata.record_stop device_id=dev1" in calls, calls
