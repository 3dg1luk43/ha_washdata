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
"""PR #558 review round 41 reproducers: the devtools harnesses (item 807)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))

from tests.test_pr558_review_r36 import _relabel_run, _sle  # noqa: E402

_T0 = datetime(2026, 10, 1, 8, tzinfo=timezone.utc)


# ── suggestion_loop_eval: an aborted replay is no measurement ──────────────────


class _AbortSim:
    """A replay whose detector emitted one piece, then raised: the real
    ``_DetailSim.step`` catches that and sets ``_aborted`` (playground.py)."""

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
        sim = self

        class _Det:
            state = "off"

            def process_reading(self, *_a, **_k) -> None:
                return None

            def _on_state_change(self, _old, _new) -> None:
                return None

            def _on_cycle_end(self, data: dict) -> None:
                sim.captured.append(data)
                sim.discarded.append(None)
                sim.cycle_ends.append({})

            def force_end(self, *_a, **_k) -> None:
                return None

        self.detector = _Det()

    @property
    def kept(self) -> list[dict]:
        return [c for c, why in zip(self.captured, self.discarded) if why is None]

    def step(self, _a, _b) -> None:
        # One record over 95% of the activity, then the error.
        self.cursor["t"] = 2280.0
        self.detector._on_cycle_end({  # noqa: SLF001
            "duration": 2280.0, "status": "completed", "start_time": _T0.isoformat(),
            "termination_reason": "smart", "power_data": [[0.0, 1500.0], [2280.0, 0.0]],
        })
        self._aborted = True

    def tail_step(self, _ts) -> None:
        return None

    def run_tail(self) -> None:
        return None


def _abort_src() -> dict:
    return {"id": "main", "start_time": _T0.isoformat(), "status": "completed",
            "profile_name": "Eco",
            "power_data": [[t * 60.0, 1500.0 if t < 40 else 0.0] for t in range(45)]}


def _abort_cfg() -> SimpleNamespace:
    return SimpleNamespace(min_power=1.0, stop_threshold_w=2.0, off_delay=180.0,
                           min_off_gap=180.0, interrupted_min_seconds=150.0,
                           completion_min_seconds=600.0)


def test_an_aborted_matched_replay_is_unmeasured(monkeypatch) -> None:
    """r41 suggestion_loop_eval: a replay that raised after emitting one piece
    returned that piece, and the relabel gate could count the run kept whole. It
    is no measurement: ``replay_one`` returns None, which ``assemble`` files as
    unmeasured."""
    loop = _sle()
    monkeypatch.setattr(loop.playground, "_DetailSim", _AbortSim)
    rep = loop.replay_one(_abort_src(), _abort_cfg(), None, None, {}, None, 2.0)
    assert rep is None


def test_an_aborted_unmatched_replay_is_skipped(monkeypatch) -> None:
    """r41 suggestion_loop_eval: the unmatched arm scored ``sim.kept`` of a replay
    that aborted part way, so one partial record read as no split."""
    loop = _sle()
    dev = SimpleNamespace(
        past=[_abort_src()], s0=60.0, entry_data={}, recorded_stop=2.0, idle_hold=False,
        detector_config=lambda _o: _abort_cfg(),
        match_side=lambda _o: (SimpleNamespace(profile_store=None), None),
    )
    monkeypatch.setitem(loop._DEVICES, "dev", dev)  # noqa: SLF001
    monkeypatch.setattr(loop.playground, "_DetailSim", _AbortSim)
    _p, _a, _i, row = loop._unmatched_task(("dev", "initial", {}, 0))  # noqa: SLF001
    assert "abort" in row.get("skipped", ""), row


# ── suggestion_loop_eval: --compare pairs reports of one export and one setup ──


def _inputs(**over) -> dict:
    return {"source": "abc", "code": "c", "rounds": 4, "legacy": [], "keep_locks": False,
            "idle_hold": False, **over}


def test_the_relabel_gate_refuses_reports_from_different_inputs() -> None:
    """r41 suggestion_loop_eval: an export edited between the runs, or another
    ``--idle-hold`` / ``--rounds``, still paired as long as the row keys matched.
    Each report records its source fingerprint and replay settings; a pair that
    differs only in the relabel mode still compares."""
    loop = _sle()
    arm = {**_relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0), "inputs": _inputs()}
    base = {**arm, "relabel": None}
    assert loop.compare_relabel([base], [arm]) == []
    for over in ({"source": "def"}, {"idle_hold": True}, {"rounds": 2},
                 {"legacy": ["confidence"]}, {"keep_locks": True}):
        bad = loop.compare_relabel([base], [{**arm, "inputs": _inputs(**over)}])
        assert len(bad) == 1 and next(iter(over)) in bad[0], (over, bad)
    old = {k: v for k, v in arm.items() if k != "inputs"}
    bad = loop.compare_relabel([base], [old])
    assert len(bad) == 1 and "re-run" in bad[0], bad


def test_a_device_result_records_its_source_and_settings(tmp_path) -> None:
    """The fingerprint is the export's own, taken before the relabel rewrites it:
    the baseline and the relabel arm of one export carry the same one."""
    from tests.test_suggestion_loop_eval import _export  # noqa: PLC0415

    loop = _sle()
    (tmp_path / "synth").mkdir()
    doc = _export()
    (tmp_path / "synth" / "export.json").write_text(json.dumps(doc))

    def inputs(relabel, **kw) -> dict:
        dev = loop.DeviceLoop(tmp_path, "synth/export.json", 3, (), False, False,
                              relabel=relabel, **kw)
        return dev.result()["inputs"]

    base = inputs(None)
    assert base["rounds"] == 3 and base["idle_hold"] is False and base["source"]
    assert inputs("quiet") == base
    assert inputs(None, idle_hold=True) != base
    doc["data"]["past_cycles"][0]["power_data"][3][1] += 1.0
    (tmp_path / "synth" / "export.json").write_text(json.dumps(doc))
    assert inputs(None)["source"] != base["source"]


# ── suggestion_loop_eval: a refused Apply all is judged alike in both outputs ──


def test_apply_all_reports_what_a_refused_apply_offered(monkeypatch) -> None:
    """r41 suggestion_loop_eval: a refused Apply all returned nothing, so the round
    recorded no offer and the relabel gate never saw the correction in it."""
    loop = _sle()

    def visible(_store, _merged, _dtype):
        yield "start_threshold_w", {"value": 3.0, "owner": loop.OWNER_START_THRESHOLD}, 3.0, False

    async def check(_hass, _mgr, _visible, _updates):
        return []

    monkeypatch.setattr(loop.ws_api, "_visible_suggestions", visible)
    monkeypatch.setattr(loop.ws_api, "_drop_unsafe_end_gate_updates", check)
    monkeypatch.setattr(loop.ws_api, "inverted_threshold_pair", lambda *_a: (3.0, 4.0))
    owners: dict = {}
    offered: dict = {}
    updates, refused = loop.apply_all(
        SimpleNamespace(profile_store=None), {}, "washing_machine", owners, offered
    )
    assert updates == {} and refused == (3.0, 4.0)
    assert offered == {"start_threshold_w": 3.0}
    assert owners == {"start_threshold_w": loop.OWNER_START_THRESHOLD}


def _refused_run(owner: str) -> dict:
    run = _relabel_run(owner, 5.0, 3.0)
    run["rounds"] = [{"applied": {}, "refused": [3.0, 4.0],
                      "refused_offers": {"start_threshold_w": [5.0, 3.0]},
                      "owners": {"start_threshold_w": owner}}]
    run["refused"] = [0]
    return run


def test_a_refusal_only_the_arm_hits_fails_the_relabel_gate() -> None:
    """r41 suggestion_loop_eval: the arm's correction left Stop >= Start, Apply all
    wrote nothing, and ``--compare`` passed while the arm's own report listed the
    refusal. A refused offer counts as offered, and a refusal the baseline did not
    hit fails the gate as the single-run report fails it."""
    loop = _sle()
    base = {**_relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0), "relabel": None}
    base["rounds"] = [{"applied": {}, "owners": {}}]
    arm = _refused_run(loop.OWNER_START_THRESHOLD)
    bad = loop.compare_relabel([base], [arm])
    assert any("fire only with relabelled hand ends" in b for b in bad), bad
    assert any("refused" in b for b in bad), bad
    # The baseline wrote the same correction; the arm alone was refused.
    same = {**_relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0), "relabel": None}
    bad = loop.compare_relabel([same], [arm])
    assert [b for b in bad if "refused" in b], bad
    # Both refused alike: the relabel added nothing.
    assert loop.compare_relabel([{**arm, "relabel": None}], [arm]) == []


# ── eval.py: name the result that lacks alias evidence ─────────────────────────


@pytest.mark.parametrize(("base_aok", "new_aok", "named"), [
    (False, True, "BASE"), (True, False, "NEW"), ("mixed", "mixed", "BASE and NEW"),
])
def test_the_alias_warning_names_the_result_without_evidence(base_aok, new_aok, named) -> None:
    """r41 eval.py: BASE with ``aok``, NEW without and no alias map told the
    operator to regenerate BASE."""
    from tests.test_item_557_eval_cache_path_and_alias_precision import _doc  # noqa: PLC0415
    from tests.test_pr558_deferred_batch import _ev, _twin_rows  # noqa: PLC0415

    def rows(aok):
        if aok == "mixed":
            with_, without = _twin_rows(with_aok=True), _twin_rows(with_aok=False)
            return [w if i % 2 else wo for i, (w, wo) in enumerate(zip(with_, without))]
        return _twin_rows(with_aok=aok)

    ev = _ev()
    lines: list[str] = []
    rc = ev.compare(_doc(rows(base_aok)), _doc(rows(new_aok)), out=lines.append)
    assert rc == 1
    warning = next(ln for ln in lines if ln.startswith("WARNING: no alias map"))
    assert warning.endswith(f"(regenerate {named})"), warning
    guard = next(ln for ln in lines if ln.lstrip().startswith("alias_learn_precision@1.0"))
    assert f"FAIL: {named} " in guard, guard


# ── suggestion_churn_eval: a correction scan that fails keeps what is stored ───


def _check_fails(self, *_a, **_k):
    """A correction whose split check cannot run: a default job withholds it
    (``CorrectionVerdict(False, "error")``), a strict one raises."""
    if self._raise_check_errors:  # noqa: SLF001
        raise RuntimeError("the split scan could not run")
    return {}


@pytest.mark.parametrize(("fails", "kept"), [(True, True), (False, False)])
def test_a_failed_churn_correction_scan_keeps_the_pending_correction(
    tmp_path, monkeypatch, fails, kept,
) -> None:
    """r41 suggestion_churn_eval: a pending Stop correction whose split check
    raised was read as "no correction" and withdrawn. The live cycle-end scan is
    strict and keeps it; a scan that runs and finds none still withdraws it."""
    from tests.test_suggestion_churn_eval import _export, churn  # noqa: PLC0415
    from custom_components.ha_washdata.suggestion_engine import SuggestionEngine  # noqa: PLC0415

    (tmp_path / "synth").mkdir()
    (tmp_path / "synth" / "export.json").write_text(json.dumps(_export()))
    sle = churn.sle
    real_manager = sle._manager  # noqa: SLF001
    seen: list[set[str]] = []

    def manager(entry_data, options, path, data):
        seen.append(set(data.get("suggestions") or {}))
        mgr = real_manager(entry_data, options, path, data)
        if len(seen) == 1:
            mgr.profile_store._data["suggestions"] = {  # noqa: SLF001
                "stop_threshold_w": {"value": 1.2, "reason": "seed", "corrective": True,
                                     "owner": churn.OWNER_STANDBY_FLOOR},
            }
        return mgr

    monkeypatch.setattr(sle, "_manager", manager)
    monkeypatch.setattr(sle, "apply_all", lambda *_a, **_k: ({}, None))
    scan = _check_fails if fails else (lambda self, *_a, **_k: {})
    monkeypatch.setattr(SuggestionEngine, "generate_standby_floor_suggestions", scan)
    row = churn.walk(str(tmp_path), "synth/export.json", "shipped")
    assert ("stop_threshold_w" in seen[1]) is kept
    assert row["scan_errors"] == (len(seen) if fails else 0)


# ── testbox check_live_replaces_cards.sh: scoped to its own device ─────────────

_SCRIPT = Path(__file__).resolve().parents[1] / "devtools" / "testbox" / "check_live_replaces_cards.sh"
_ENTRY, _OTHER = "01ENTRY", "01OTHER"
_TITLE = f"WashData #555 check {_ENTRY}"


def _check_source() -> str:
    """The Python the script runs on the capture, as the script holds it."""
    text = _SCRIPT.read_text()
    m = re.search(r"scoped_check\(\) \{\n.*?<<'EOF'\n(.*?)\nEOF\n", text, re.S)
    assert m, "scoped_check heredoc not found"
    return m.group(1)


def _rec(service: str, message: str, title: str | None = None, **data) -> dict:
    return {"service": service, "message": message, "title": title, "data": data or None}


def _own_run() -> list[dict]:
    life, live = f"ha_washdata_{_ENTRY}_lifecycle", f"ha_washdata_{_ENTRY}_live"
    return [
        _rec("plain_testbox", "Test Washer started.", _TITLE),
        _rec("mobile_app_testbox", "Test Washer: No profile matched yet.", _TITLE,
             tag=live, live_update=True),
        _rec("mobile_app_testbox", "Test Washer finished. Duration: 1 min.", _TITLE,
             tag=live, live_update=True),
        _rec("plain_testbox", "Test Washer finished. Duration: 1 min.", _TITLE),
        _rec("mobile_app_testbox", "clear_notification", None, tag=life),
    ]


def _foreign(name: str = "Other Washer") -> list[dict]:
    life = f"ha_washdata_{_OTHER}_lifecycle"
    title = f"WashData: {name}"
    return [
        _rec("mobile_app_testbox", f"{name} started.", title, tag=life),
        _rec("plain_testbox", f"{name} started.", title),
        _rec("mobile_app_testbox", f"{name} finished. Duration: 9 min.", title, tag=life),
        _rec("plain_testbox", f"{name} finished. Duration: 9 min.", title),
    ]


def _run_check(tmp_path: Path, recs: list[dict], mode: str = "check") -> subprocess.CompletedProcess:
    (tmp_path / "config").mkdir(exist_ok=True)
    (tmp_path / "config" / "notify_capture.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in [{"service": "x", "message": "old"}] + recs)
    )
    return subprocess.run(
        [sys.executable, "-", "1", _ENTRY, _TITLE, mode], input=_check_source(),
        cwd=tmp_path, capture_output=True, text=True, timeout=30, check=False,
    )


def test_the_555_box_check_reads_only_its_own_device(tmp_path) -> None:
    """r41 check_live_replaces_cards.sh: another device on the same sensor and
    targets made the check report "the phone got a start card", and its plain
    cards stood in for this device's missing ones."""
    own, other = _own_run(), _foreign()
    mixed = [other[0], own[0], other[1], own[1], other[2], own[2], other[3], own[3], own[4]]
    res = _run_check(tmp_path, mixed)
    assert res.returncode == 0, res.stdout + res.stderr
    # This device's plain cards missing: foreign ones do not stand in.
    no_plain = [r for r in mixed if not (r["service"] == "plain_testbox" and r["title"] == _TITLE)]
    res = _run_check(tmp_path, no_plain)
    assert res.returncode == 1 and "plain target lost its start card" in res.stdout, res.stdout
    # This device's own start card on the phone still fails.
    life = f"ha_washdata_{_ENTRY}_lifecycle"
    start = _rec("mobile_app_testbox", "Test Washer started.", _TITLE, tag=life)
    res = _run_check(tmp_path, [start] + mixed)
    assert res.returncode == 1 and "the phone got a start card" in res.stdout, res.stdout


def test_the_555_box_check_waits_for_its_own_finish(tmp_path) -> None:
    """The finish wait broke on any "finished" line, a foreign device's too."""
    own = _own_run()
    assert _run_check(tmp_path, _foreign() + own[:2], "wait").returncode == 1
    assert _run_check(tmp_path, _foreign() + own[:4], "wait").returncode == 0


def test_the_555_box_check_is_valid_bash() -> None:
    assert subprocess.run(["bash", "-n", str(_SCRIPT)], check=False).returncode == 0
