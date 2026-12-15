"""devtools/suggestion_loop_eval.py: the loop plumbing and the verdicts (audit F10).

The corpus run is the slow test (``test_suggestion_loop_fixed_point.py``); this one
needs no ``cycle_data/``: it pins the classifier, the reading throttle, the legacy
patch's clean-up, and runs the whole loop on a tiny synthetic export so the harness
cannot rot in CI, where the corpus is absent.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from custom_components.ha_washdata import ws_api
from custom_components.ha_washdata.suggestion_engine import SuggestionEngine

_PATH = Path(__file__).resolve().parents[1] / "devtools" / "suggestion_loop_eval.py"
_spec = importlib.util.spec_from_file_location("wd_suggestion_loop_eval", _PATH)
loop = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = loop
_spec.loader.exec_module(loop)


@pytest.mark.parametrize(
    ("values", "changed", "last", "verdict"),
    [
        ([30], [], 0, "stable"),
        ([30, 60], [0], 1, "converged"),
        ([2.0, 1.2, 1.6], [0, 1], 2, "converged"),     # one reversal, then settled
        ([2, 7, 12, 17], [0, 1, 2], 2, "ladder"),       # still climbing at the end
        ([2, 7, 2], [0, 1], 1, "oscillates"),           # back where it started
        ([2.0, 3.0, 2.5], [0, 1], 1, "oscillates"),     # direction flipped, still moving
        ([2, 7, 12], [0, 1], 1, "unsettled"),           # too few applies to call
        ([30, 30.0000001], [0], 1, "stable"),           # float noise is not a change
    ],
)
def test_classify(values, changed, last, verdict):
    assert loop.classify(values, changed, last)["verdict"] == verdict


def test_converged_reports_reversals():
    out = loop.classify([2.0, 1.2, 1.6], [0, 1], 2)
    assert (out["applies"], out["reversals"], out["values"]) == (2, 1, [2.0, 1.2, 1.6])


def test_throttle_drops_fast_high_readings_and_keeps_every_low_one():
    pts = [(0.0, 100.0), (3.0, 100.0), (6.0, 0.5), (7.0, 100.0), (12.0, 100.0), (14.0, 0.2)]
    assert loop._throttle(pts, 5.0, 2.0) == [  # noqa: SLF001
        (0.0, 100.0), (6.0, 0.5), (12.0, 100.0), (14.0, 0.2)
    ]


def test_post_cycle_level_reads_only_a_kept_tail():
    work = [(float(t), 900.0) for t in range(0, 600, 30)]
    # A Smart-Termination tail: the appliance still drawing 0.8 W after the end.
    kept = work + [(600.0 + 10 * i, 0.8) for i in range(12)]
    assert loop.post_cycle_level(kept, recorded_stop=1.5) == pytest.approx(0.8)
    # A trimmed trace ends on its last active reading: nothing to read.
    assert loop.post_cycle_level(work, recorded_stop=1.5) is None
    # A tail at 0 W, or one too short to be a level, says nothing either.
    assert loop.post_cycle_level(work + [(600.0 + 10 * i, 0.0) for i in range(12)], 1.5) is None
    assert loop.post_cycle_level(work + [(600.0, 0.8), (610.0, 0.8)], 1.5) is None


def _result(idle: list[int], fragmented: list[dict] | None = None) -> dict:
    return {
        "device": "d", "keys": {}, "cooldown_leaks": [], "lock_probe": None, "erased": [],
        "fragmented": fragmented or [],
        "rounds": [{"cooldown_active_after_expiry": False, "replay": {"idle_above_stop": n}}
                   for n in idle],
    }


def test_failures_flag_a_split_and_a_stranded_tail():
    """Register item 455: both were only reported, so the fixed-point test passed."""
    assert loop.failures([_result([0, 0])]) == []
    assert loop.failures([_result([2, 2])]) == []  # already there before any apply
    split = loop.failures([_result([0], [{"label": "Jeans 30", "after": [2, "completed"]}])])
    assert len(split) == 1 and "split 1 labelled" in split[0]
    stranded = loop.failures([_result([0, 10])])
    assert len(stranded) == 1 and "0 -> 10" in stranded[0]


def test_failures_flag_an_unmatched_split_and_interrupted_cycle():
    """Item 638: Apply all split dishwasher drying only on an unmatched run, which
    the matched in-sample rounds never showed."""
    clean = _result([0, 0])
    clean["unmatched"] = {"initial": {}, "final": {}, "splits_added": [], "interrupted_added": []}
    assert loop.failures([clean]) == []
    bad = _result([0, 0])
    bad["unmatched"] = {"initial": {}, "final": {}, "splits_added": ["a", "b"],
                        "interrupted_added": ["c"]}
    lines = loop.failures([bad])
    assert any("splits 2 cycle(s) replayed unmatched" in x for x in lines)
    assert any("1 cycle(s) replayed unmatched as interrupted" in x for x in lines)


def test_an_unmatched_split_needs_one_record_covering_the_active_span():
    pts = [(float(t), 500.0) for t in range(0, 3600, 30)]
    assert not loop._unmatched_split([{"duration": 3600.0}], pts, 2.0)  # noqa: SLF001
    assert loop._unmatched_split([{"duration": 3600.0}, {"duration": 60.0}], pts, 2.0)  # noqa: SLF001
    assert loop._unmatched_split([{"duration": 1200.0}], pts, 2.0)  # truncated  # noqa: SLF001


def test_an_unmatched_split_needs_the_record_to_start_with_the_activity():
    """PR #529 review: activity 0-3600 s, the only record kept reopened at 3000 s and
    ran 3600 s on the synthetic quiet tail. Its length passed; only 600 s of the
    activity is in it."""
    from datetime import datetime, timedelta, timezone

    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    pts = [(float(t), 500.0) for t in range(0, 3601, 30)]

    def rec(start_s: float) -> list[dict]:
        return [{"duration": 3600.0, "start_time": (base + timedelta(seconds=start_s)).isoformat()}]

    assert loop._unmatched_split(rec(3000.0), pts, 2.0, base)  # noqa: SLF001
    assert not loop._unmatched_split(rec(0.0), pts, 2.0, base)  # noqa: SLF001
    assert not loop._unmatched_split(rec(300.0), pts, 2.0, base)  # within 10% of the span  # noqa: SLF001
    assert loop._unmatched_split(rec(400.0), pts, 2.0, base)  # noqa: SLF001
    # A record the replay cannot place is judged on its length alone.
    assert not loop._unmatched_split([{"duration": 3600.0}], pts, 2.0, base)  # noqa: SLF001


def test_an_unmatched_split_needs_the_record_to_cover_the_activity():
    """PR #529 review: activity 600-3600 s, the only record opened at 0 s and ran
    2700 s. Its length is 90% of the span and it did not open late, but it covers
    2100 of the 3000 active seconds."""
    from datetime import datetime, timedelta, timezone

    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    pts = [(float(t), 0.5) for t in range(0, 600, 30)]
    pts += [(float(t), 500.0) for t in range(600, 3601, 30)]

    def rec(start_s: float, duration: float) -> list[dict]:
        return [{"duration": duration, "start_time": (base + timedelta(seconds=start_s)).isoformat()}]

    assert loop._unmatched_split(rec(0.0, 2700.0), pts, 2.0, base)  # noqa: SLF001
    assert not loop._unmatched_split(rec(600.0, 3000.0), pts, 2.0, base)  # the span  # noqa: SLF001
    assert not loop._unmatched_split(rec(0.0, 3600.0), pts, 2.0, base)  # and the lead-in  # noqa: SLF001
    assert not loop._unmatched_split(rec(0.0, 3300.0), pts, 2.0, base)  # 90% of it  # noqa: SLF001


def test_legacy_patch_restores_the_shipped_engine():
    gen, keys = SuggestionEngine.generate_detection_suggestions, ws_api._SUGGESTION_KEYS  # noqa: SLF001
    with loop.legacy_patch(("sampling_interval", "confidence")):
        assert "sampling_interval" in ws_api._SUGGESTION_KEYS  # noqa: SLF001
        assert SuggestionEngine.generate_detection_suggestions is not gen
    assert SuggestionEngine.generate_detection_suggestions is gen
    assert ws_api._SUGGESTION_KEYS == keys  # noqa: SLF001


# ------------------------------------------------------------- synthetic device

def _trace(seed: int, minutes_heat: int, minutes_wash: int) -> list[list[float]]:
    """Heat, wash with a 3-minute soak pause, spin, off; 30 s plug with jitter."""
    rng = np.random.default_rng(seed)
    phases = [(minutes_heat, 2000.0), (minutes_wash // 2, 150.0), (3, 0.0),
              (minutes_wash // 2, 150.0), (3, 500.0)]
    pts, t = [[0.0, 0.0]], 15.0
    for minutes, watts in phases:
        for _ in range(minutes * 2):
            w = 0.0 if watts == 0 else max(5.0, watts * (1 + 0.05 * rng.standard_normal()))
            pts.append([round(t, 1), round(w, 1)])
            t += 30.0 + float(rng.uniform(-2, 2))
    pts.append([round(t, 1), 0.0])
    return pts


def _export() -> dict:
    past = []
    for j in range(8):
        name, heat, wash = ("Quick", 8, 20) if j % 2 else ("Long", 15, 40)
        pts = _trace(j, heat, wash)
        past.append({
            "id": f"c{j}", "profile_name": name, "label_source": "manual",
            "status": "completed", "termination_reason": "timeout",
            "start_time": f"2026-01-{j + 1:02d}T08:00:00+00:00",
            "end_time": f"2026-01-{j + 1:02d}T09:30:00+00:00",
            "duration": pts[-1][0], "power_data": pts, "match_confidence": 0.8,
        })
    # Labelled cycles but no profiles: the replay skips the matcher (live does the
    # same without real profiles), which keeps this under the fast tier's budget.
    # The matched path is the slow corpus test's job.
    return {
        "version": 16, "entry_data": {"device_type": "washing_machine", "name": "Synth"},
        "entry_options": {"min_power": 2.0, "off_delay": 180},
        "data": {"profiles": {}, "past_cycles": past, "envelopes": {}},
    }


@pytest.fixture(scope="module")
def synth_results(tmp_path_factory):
    root = tmp_path_factory.mktemp("loop_corpus")
    (root / "synth").mkdir()
    (root / "synth" / "export.json").write_text(json.dumps(_export()))
    return loop.run(root, rounds=3, jobs=1)


def test_loop_runs_end_to_end_on_a_synthetic_device(synth_results):
    assert [r["device"] for r in synth_results] == ["synth/export.json"]
    res = synth_results[0]
    first = res["rounds"][0]
    # Every stored cycle went through the real detector, none was lost or split.
    assert first["replay"]["replayed"] == first["replay"]["stored"] == 8
    assert first["replay"]["splits"] == first["replay"]["lost"] == 0
    # The cadence model was fed (>= 20 committed intervals at ~30 s).
    assert first["cadence"] is not None and 25 < first["cadence"][1] < 35
    # The loop applied something and then stopped at a fixed point.
    assert first["applied"]
    assert res["fixed_point"] is True
    assert loop.failures(synth_results) == []
    # Every replayed cycle has an end lag: its last work to the detected end, which
    # on this 180 s off delay is at least the off delay (#455c: the metric a Smart
    # Termination count stood in for).
    assert len(first["replay"]["lag"]) == 8
    assert all(180 <= v < 1800 for v in first["replay"]["lag"].values()), first["replay"]["lag"]
    assert res["lag_median_s"][0] is not None
    # The unmatched arm replayed every replayable cycle under both option sets.
    um = res["unmatched"]
    assert um["initial"]["cycles"] == um["final"]["cycles"] == 8
    assert um["splits_added"] == [] and um["interrupted_added"] == []


def test_a_muted_key_is_never_applied(synth_results):
    probe = synth_results[0]["lock_probe"]
    assert probe is not None and probe["locked"]
    assert probe["applied"] == []


def test_parallel_replays_give_the_serial_result(synth_results, tmp_path):
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth" / "export.json").write_text(json.dumps(_export()))
    par = loop.run(tmp_path, rounds=3, jobs=2)

    def _strip(rs):
        return json.dumps([
            {**{k: v for k, v in r.items() if k not in ("cpu_s", "rounds")},
             "rounds": [{k: v for k, v in row.items() if k not in ("cpu_s", "memo_hit", "memo_miss")}
                        for row in r["rounds"]]}
            for r in rs
        ], default=str)

    assert _strip(par) == _strip(synth_results)


def test_a_run_leaves_the_process_as_it_found_it(synth_results):
    import logging

    from custom_components.ha_washdata import analysis

    # The fixture ran first: no CRITICAL logger and no memo left behind for the
    # tests that follow (test_ws_contract reads a debug log through caplog).
    assert logging.getLogger("custom_components.ha_washdata").level != logging.CRITICAL
    assert not getattr(analysis.compute_matches_worker, "_loop_eval_memo", False)


def test_a_refused_apply_all_is_a_failure_not_a_fixed_point(tmp_path, monkeypatch):
    # Item 515: the handler refuses an apply that leaves stop >= start and applies
    # nothing. Reading that empty apply as "nothing left to apply" reported a user
    # stuck on the same refusal every time as converged.
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth" / "export.json").write_text(json.dumps(_export()))
    monkeypatch.setattr(loop.ws_api, "inverted_threshold_pair", lambda *_a: (5.0, 6.0))
    res = loop.run(tmp_path, rounds=1, jobs=1)[0]
    assert res["refused"] == [0]
    assert res["fixed_point"] is False
    assert any("refused" in line for line in loop.failures([res]))


def test_admission_counts_the_capped_window_the_replay_uses(tmp_path, monkeypatch):
    """A device whose capped window (CYCLE_CAPS) holds too few replayable cycles is
    not admitted: it would be driven with no work (an endless serial loop, an empty
    rounds list with workers)."""
    (tmp_path / "synth").mkdir()
    (tmp_path / "synth" / "export.json").write_text(json.dumps(_export()))
    assert loop.device_paths(tmp_path)                       # 8 replayable cycles
    monkeypatch.setitem(loop.CYCLE_CAPS, "synth", loop.MIN_REPLAYABLE - 1)
    assert loop.device_paths(tmp_path) == []


def test_a_kept_cycle_still_starts_the_pump_out_window():
    """A stored cycle the loop keeps as is (not replayed) still ended: a replayed
    dishwasher pump-out 43 s after it is discarded, as live discards it. The loop
    used to carry no end across a kept cycle, so it stored the pump-out."""
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    end = datetime(2026, 10, 1, 10, 0, tzinfo=timezone.utc)
    kept = {"id": "main", "start_time": (end - timedelta(hours=3)).isoformat(),
            "end_time": end.isoformat(), "duration": 10800.0, "status": "completed"}
    start = end + timedelta(seconds=43)
    pump = {"start_time": start.isoformat(), "duration": 120.0, "status": "completed",
            "power_data": [[0.0, 20.0], [60.0, 20.0], [120.0, 0.0]]}   # 0.33 Wh
    rep = {"captured": [pump], "ends": [120.0], "base": start, "committed": [],
           "work_end": None}
    store = SimpleNamespace(_add_cycle_data=lambda cd, target, id_pool: target.append(cd))
    cfg = SimpleNamespace(stop_threshold_w=2.0)
    out, _iv, m = loop.assemble(
        [kept, {"id": "p", "power_data": pump["power_data"]}], {1: rep}, store, cfg,
        {}, "dishwasher", (),
    )
    assert m["ghosts"] == 1
    assert [c.get("id") for c in out] == ["main"]


def test_a_kept_cycle_with_naive_times_still_starts_the_pump_out_window():
    """Older stores carry naive timestamps: read as UTC (the Playground's rule), not
    a TypeError when the pump-out gap subtracts one from an aware start."""
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    end = datetime(2026, 10, 1, 10, 0)                       # naive
    kept = {"id": "main", "start_time": (end - timedelta(hours=3)).isoformat(),
            "end_time": end.isoformat(), "duration": 10800.0, "status": "completed"}
    start = end.replace(tzinfo=timezone.utc) + timedelta(seconds=43)
    pump = {"start_time": start.isoformat(), "duration": 120.0, "status": "completed",
            "power_data": [[0.0, 20.0], [60.0, 20.0], [120.0, 0.0]]}
    rep = {"captured": [pump], "ends": [120.0], "base": start, "committed": [],
           "work_end": None}
    store = SimpleNamespace(_add_cycle_data=lambda cd, target, id_pool: target.append(cd))
    out, _iv, m = loop.assemble(
        [kept, {"id": "p", "power_data": pump["power_data"]}], {1: rep}, store,
        SimpleNamespace(stop_threshold_w=2.0), {}, "dishwasher", (),
    )
    assert m["ghosts"] == 1 and [c.get("id") for c in out] == ["main"]


def test_a_corrupt_stored_time_reads_as_none_not_an_abort():
    """``parse_datetime`` raises on a well-formed impossible value; one corrupt kept
    cycle must not end the run for every device."""
    assert loop._parse_utc("2026-13-01T00:00:00") is None
    assert loop._parse_utc("2026-01-01T00:00:00+99:00") is None
    assert loop._stored_end({"end_time": "2026-13-01T00:00:00",
                             "start_time": "2026-10-01T07:00:00+00:00",
                             "duration": 3600.0}).hour == 8


def test_a_length_timedelta_cannot_hold_is_an_unknown_end() -> None:
    start = "2026-10-01T07:00:00+00:00"
    for bad in (1e300, float("inf"), float("nan"), 10**400):
        assert loop._stored_end({"start_time": start, "duration": bad}) is None


class _TwoEndSim:
    """A replay that ends the cycle, then a pump-out the manager discards."""

    def __init__(self, cyc, cfg, _view, store, options, _x, compute_series=False):
        self.ready, self.n_readings = True, 1
        self.cursor = {"t": 0.0}
        self.captured: list[dict] = []
        self.discarded: list[str | None] = []
        self.detector = type("Det", (), {})()
        self.detector._on_cycle_end = self._on_cycle_end  # noqa: SLF001

    def _on_cycle_end(self, data: dict) -> None:
        self.captured.append(data)
        self.discarded.append("pump_out" if data["duration"] < 300 else None)

    def step(self, _a, _b) -> None:
        for t, duration in ((2340.0, 2340.0), (3240.0, 120.0)):
            self.cursor["t"] = t
            self.detector._on_cycle_end({"duration": duration, "status": "completed"})  # noqa: SLF001

    def run_tail(self) -> None:
        return None

    @property
    def kept(self) -> list[dict]:
        return [c for c, why in zip(self.captured, self.discarded) if why is None]


def test_unmatched_end_lag_is_the_kept_cycles_not_a_discarded_pump_out(monkeypatch):
    """PR #529 review: the lag read the LAST end callback, a pump-out the replay
    discards 15 min after the kept cycle ended."""
    from types import SimpleNamespace

    # Last work reading at 29 x 60 = 1740 s; the kept cycle ends at 2340 s.
    src = {"id": "main", "start_time": "2026-10-01T08:00:00+00:00", "status": "completed",
           "power_data": [[t * 60.0, 1500.0 if t < 30 else 0.5] for t in range(40)]}
    dev = SimpleNamespace(
        past=[src], s0=60.0, entry_data={}, recorded_stop=2.0, idle_hold=False,
        detector_config=lambda _o: SimpleNamespace(min_power=1.0, stop_threshold_w=2.0),
        match_side=lambda _o: (SimpleNamespace(profile_store=None), None),
    )
    monkeypatch.setitem(loop._DEVICES, "dev", dev)  # noqa: SLF001
    monkeypatch.setattr(loop.playground, "_DetailSim", _TwoEndSim)
    _path, _arm, _idx, row = loop._unmatched_task(("dev", "initial", {}, 0))  # noqa: SLF001
    assert row["lag"] == 600.0
    assert row["split"] is False


class _TailSim:
    """A replay that records how it was ended: a 0 W tail or a force end."""

    calls: list[str] = []

    def __init__(self, cyc, cfg, _view, store, options, _x, compute_series=False):
        from datetime import datetime, timezone  # noqa: PLC0415

        self.ready, self.n_readings = True, 1
        self.cursor = {"t": 0.0}
        self.readings = [(datetime(2026, 10, 1, 9, tzinfo=timezone.utc), 5.0)]
        self.kept: list[dict] = []
        sim = self

        class _Det:
            _on_cycle_end = None

            def force_end(self, _ts, **_kw) -> None:
                sim.calls.append("force_end")

        self.detector = _Det()

    def step(self, _a, _b) -> None:
        return None

    def run_tail(self) -> None:
        self.calls.append("tail")


@pytest.mark.parametrize(
    ("idle_hold", "tail_w", "expected"),
    [
        (True, 5.0, "force_end"),   # retained 5 W at or above the 2 W stop: held
        (False, 5.0, "tail"),       # without --idle-hold: the 0 W tail, as before
        (True, 1.0, "tail"),        # the retained level is below the stop: it can end
    ],
)
def test_the_unmatched_replay_honours_idle_hold(monkeypatch, idle_hold, tail_w, expected):
    """PR #529 review: the unmatched replay always appended a 0 W tail, so with
    ``--idle-hold`` a retained 5 W standby above a 2 W stop still ended there,
    where ``replay_one`` force-ends it."""
    from types import SimpleNamespace

    # Worked to 1740 s under a 10 W recorded stop, then kept ten minutes at tail_w.
    src = {"id": "main", "start_time": "2026-10-01T08:00:00+00:00", "status": "completed",
           "power_data": [[t * 60.0, 1500.0 if t < 30 else tail_w] for t in range(40)]}
    dev = SimpleNamespace(
        past=[src], s0=60.0, entry_data={}, recorded_stop=10.0, idle_hold=idle_hold,
        detector_config=lambda _o: SimpleNamespace(min_power=1.0, stop_threshold_w=2.0),
        match_side=lambda _o: (SimpleNamespace(profile_store=None), None),
    )
    monkeypatch.setitem(loop._DEVICES, "dev", dev)  # noqa: SLF001
    monkeypatch.setattr(_TailSim, "calls", [])
    monkeypatch.setattr(loop.playground, "_DetailSim", _TailSim)
    loop._unmatched_task(("dev", "initial", {}, 0))  # noqa: SLF001
    assert _TailSim.calls == [expected]


class _ForceEndSim(_TailSim):
    """A replay whose force end stores one record over the whole trace."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        sim = self

        class _Det:
            def _on_cycle_end(self, data: dict) -> None:   # wrapped by the task
                sim.kept.append(data)

            def force_end(self, _ts, **_kw) -> None:
                self._on_cycle_end({"duration": 2400.0, "status": "force_stopped",
                                    "start_time": "2026-10-01T08:00:00+00:00"})

        self.detector = _Det()


def test_an_unmatched_force_end_is_a_failed_completion(monkeypatch):
    """PR #529 review: with ``--idle-hold`` a retained 5 W tail above a 2 W stop is
    force-ended. One record over the whole span is no split, and only
    ``interrupted`` was counted, so the forced end was in neither list."""
    from types import SimpleNamespace

    src = {"id": "main", "start_time": "2026-10-01T08:00:00+00:00", "status": "completed",
           "termination_reason": "smart",
           "power_data": [[t * 60.0, 1500.0 if t < 30 else 5.0] for t in range(40)]}
    dev = SimpleNamespace(
        past=[src], s0=60.0, entry_data={}, recorded_stop=10.0, idle_hold=True,
        detector_config=lambda _o: SimpleNamespace(min_power=1.0, stop_threshold_w=2.0),
        match_side=lambda _o: (SimpleNamespace(profile_store=None), None),
    )
    monkeypatch.setitem(loop._DEVICES, "dev", dev)  # noqa: SLF001
    monkeypatch.setattr(loop.playground, "_DetailSim", _ForceEndSim)
    _p, _a, _i, row = loop._unmatched_task(("dev", "final", {}, 0))  # noqa: SLF001
    assert (row["split"], row["interrupted"], row["force_stopped"]) == (False, False, True)

    def _task(job):
        return job[0], job[1], job[3], {"split": False, "interrupted": False,
                                        "force_stopped": job[1] == "final", "lag": 60.0}

    monkeypatch.setattr(loop, "_unmatched_task", _task)
    lp = SimpleNamespace(path="dev", options0={"a": 1}, options={"a": 2}, past=[src],
                         unmatched=None)
    loop._unmatched_arm([lp], jobs=1)  # noqa: SLF001
    assert lp.unmatched["force_stopped_added"] == ["main"]
    res = _result([0, 0])
    res["unmatched"] = lp.unmatched
    lines = loop.failures([res])
    assert any("force-stops 1 cycle(s) replayed unmatched" in x for x in lines), lines
    # A full-span completed record stays a success.
    monkeypatch.setattr(loop, "_unmatched_task", lambda job: (
        job[0], job[1], job[3], {"split": False, "interrupted": False,
                                 "force_stopped": False, "lag": 60.0}))
    loop._unmatched_arm([lp], jobs=1)  # noqa: SLF001
    assert lp.unmatched["force_stopped_added"] == []
    res["unmatched"] = lp.unmatched
    assert loop.failures([res]) == []


# --------------------------------------------- unmatched arm: measured or skipped

def _kept_alive(real: int, keepalives: int, work_w: float = 1500.0) -> dict:
    """``real`` reports 60 s apart at ``work_w``, then ``keepalives`` watchdog rows."""
    pts = [[60.0 * k, work_w] for k in range(real)]
    pts += [[60.0 * (real + k), work_w] for k in range(keepalives)]
    return {"id": f"r{real}k{keepalives}", "start_time": "2026-10-01T08:00:00+00:00",
            "status": "completed", "termination_reason": "smart", "power_data": pts,
            "synthetic_offsets": [p[0] for p in pts[real:]]}


def test_readiness_counts_real_readings_not_keepalive_rows():
    """PR #529 review: nine real readings and one keepalive row passed the replay's
    readiness (ten rows) and failed the unmatched arm's (nine real ones)."""
    assert not loop._replayable(_kept_alive(loop.MIN_READINGS - 1, 1))  # noqa: SLF001
    assert loop._replayable(_kept_alive(loop.MIN_READINGS, 0))  # noqa: SLF001


def test_a_trace_with_no_active_span_is_unmeasured_not_a_pass():
    """One real reading above the stop has no span to cover: neither split nor whole."""
    pts = [(0.0, 0.5), (60.0, 900.0), (120.0, 0.5)]
    assert loop._unmatched_split([{"duration": 60.0}], pts, 2.0) is None  # noqa: SLF001
    assert loop._unmatched_split([], pts, 2.0) is None  # noqa: SLF001


def test_an_unmeasurable_cycle_is_listed_as_skipped_not_dropped(monkeypatch):
    """PR #529 review: the unmatched task returned None for a cycle it could not
    measure, and the arm dropped it from both summaries without a word. Ten real
    readings, one of them above the 2 W stop: replayable, but no active span."""
    from types import SimpleNamespace

    src = {"id": "flat", "start_time": "2026-10-01T08:00:00+00:00", "status": "completed",
           "termination_reason": "smart",
           "power_data": [[60.0 * k, 900.0 if k == 4 else 0.5] for k in range(10)]}
    whole = dict(_kept_alive(loop.MIN_READINGS, 0), id="whole")
    assert loop._replayable(src) and loop._replayable(whole)  # noqa: SLF001
    dev = SimpleNamespace(past=[src, whole], recorded_stop=2.0)
    monkeypatch.setitem(loop._DEVICES, "dev", dev)  # noqa: SLF001

    def _sim(*_a, **_k):
        raise AssertionError("an unmeasurable cycle is not replayed")

    monkeypatch.setattr(loop.playground, "_DetailSim", _sim)
    _p, _a, _i, row = loop._unmatched_task(("dev", "initial", {}, 0))  # noqa: SLF001
    assert row is not None and "above the recorded stop threshold" in row["skipped"]

    real_task = loop._unmatched_task  # noqa: SLF001

    def _task(job):
        if job[3] == 1:   # the measurable one: a single record over the whole span
            return job[0], job[1], job[3], {"split": False, "interrupted": False, "lag": 60.0}
        return real_task(job)

    monkeypatch.setattr(loop, "_unmatched_task", _task)
    lp = SimpleNamespace(path="dev", options0={"a": 1}, options={"a": 1}, past=[src, whole],
                         unmatched=None)
    loop._unmatched_arm([lp], jobs=1)  # noqa: SLF001
    um = lp.unmatched
    assert um["initial"]["cycles"] == 1 and um["initial"]["splits"] == []
    assert [s["id"] for s in um["skipped"]] == ["flat"]
    assert "above the recorded stop threshold" in um["skipped"][0]["reason"]
    assert um["splits_added"] == [] and um["interrupted_added"] == []



# ---------------------------------------------------------------------------
# Item 753: the relabel arm
# ---------------------------------------------------------------------------


def _hand_end(quiet_rows: int, cid: str = "h") -> dict:
    pts = [[float(t * 60), 400.0] for t in range(30)] + [
        [float((30 + i) * 60), 0.5] for i in range(quiet_rows)
    ]
    return {"id": cid, "status": "completed", "termination_reason": "user",
            "start_time": "2026-05-01T08:00:00+00:00",
            "end_time": f"2026-05-01T08:{29 + quiet_rows:02d}:00+00:00",
            "duration": pts[-1][0], "power_data": pts, "energy_wh": 999.0}


def test_relabel_hand_ends_cuts_a_quiet_hand_end_at_its_last_activity() -> None:
    quiet, busy = _hand_end(10, "q"), _hand_end(1, "b")  # 10 min vs 1 min quiet
    timeout = {**_hand_end(10, "t"), "termination_reason": "timeout"}
    out, n = loop.relabel_hand_ends([quiet, busy, timeout], 2.0, 180.0, "quiet")
    assert n == 1
    q, b, t = out
    assert q["termination_reason"] == "user_finish" and q["end_gate"] == "user_finish"
    assert q["duration"] == 29 * 60.0 and q["power_data"][-1] == [29 * 60.0, 400.0]
    assert q["energy_wh"] == pytest.approx(400.0 * 29 / 60, rel=1e-3)
    assert b is busy and t is timeout
    out_all, n_all = loop.relabel_hand_ends([quiet, busy], 2.0, 180.0, "all")
    assert n_all == 2 and out_all[1]["termination_reason"] == "user_finish"


def _baseline(doc: dict) -> dict:
    """``doc`` as a baseline run: no --relabel-hand-ends (PR #558 review r39)."""
    return {**doc, "relabel": None}


def test_the_relabel_gate_fails_on_a_new_correction_or_erased_cycle() -> None:
    def res(applied: dict, erased: int) -> dict:
        return {"device": "d", "device_type": "washing_machine", "relabelled": 3, "kept": [],
                "relabel": "quiet", "promote": True, "inputs": {"source": "x", "code": "c"},
                "erased": [{}] * erased,
                "rounds": [{"applied": applied, "standby_advisory": False,
                            # Each applied correction names its owner (PR #558 review r37).
                            "owners": {k: loop.OWNER_STANDBY_FLOOR for k in applied
                                       if k in loop.CORRECTION_KEYS}}]}

    assert loop.compare_relabel([_baseline(res({}, 0))], [res({"off_delay": [1, 2]}, 0)]) == []
    bad = loop.compare_relabel([_baseline(res({}, 0))], [res({"stop_threshold_w": [1, 2]}, 1)])
    assert len(bad) == 2


def test_relabel_keeps_a_dishwasher_hand_end_whole() -> None:
    """PR #558 review: a dishwasher's quiet hand end already kept its measured
    drying allowance (``_keep_tail_cap``), as the live Finish does, so the
    relabel does not cut it at the last activity."""
    quiet = _hand_end(10, "q")
    # "all": the quiet arm leaves a dishwasher's hand end alone (round 17).
    out, n = loop.relabel_hand_ends([quiet], 2.0, 180.0, "all", device_type="dishwasher")
    assert n == 1
    (q,) = out
    assert q["termination_reason"] == "user_finish" and q["end_gate"] == "user_finish"
    assert q["duration"] == quiet["duration"] and q["power_data"] == quiet["power_data"]


def test_the_relabel_gate_compares_which_cycles_were_erased() -> None:
    """PR #558 review: one erased cycle each passed, though the arm erased another."""
    def res(ids: list[str]) -> dict:
        return {"device": "d", "device_type": "washing_machine", "relabelled": 3, "kept": [],
                "relabel": "quiet", "promote": True, "inputs": {"source": "x", "code": "c"},
                "erased": [{"id": i} for i in ids], "rounds": [{"applied": {}, "standby_advisory": False}]}

    assert loop.compare_relabel([_baseline(res(["a"]))], [res(["a"])]) == []
    assert len(loop.compare_relabel([_baseline(res(["a"]))], [res(["b"])])) == 1


def test_relabel_measures_the_quiet_from_the_first_quiet_reading() -> None:
    """PR #558 review: live counts the quiet before a Finish from the first reading
    after the last activity; the harness counted from the last active reading, so
    a 600 s step-hold read as 600 s of quiet."""
    c = {
        "id": "q", "termination_reason": "user", "status": "force_stopped",
        "start_time": "2026-05-01T08:00:00+00:00",
        "power_data": [[0.0, 400.0], [600.0, 400.0], [1200.0, 0.0]],
    }
    _out, n = loop.relabel_hand_ends([c], 2.0, 180.0, "quiet")
    assert n == 0
    c2 = {**c, "power_data": [[0.0, 400.0], [600.0, 400.0], [1200.0, 0.0], [1500.0, 0.0]]}
    _out, n = loop.relabel_hand_ends([c2], 2.0, 180.0, "quiet")
    assert n == 1


def test_a_comparison_with_no_paired_device_fails() -> None:
    """PR #558 review: disjoint runs, or a device the arm dropped, passed silently."""
    assert loop.compare_relabel([{"device": "a"}], [{"device": "b"}])


def test_relabel_files_a_finish_under_the_minimum_as_live_does() -> None:
    """PR #558 review round 8: a relabelled hand end cut under the Completion
    Minimum stayed completed, where the live Finish files it interrupted, unless
    its programme label promotes it (item 725); a long one is completed."""
    unlabelled = _hand_end(10, "u")
    labelled = {**_hand_end(10, "l"), "profile_name": "Quick"}
    others = [{"id": f"o{i}", "profile_name": "Quick", "duration": 1800.0,
               "termination_reason": "completed", "status": "completed"} for i in range(2)]
    out, _n = loop.relabel_hand_ends(
        [unlabelled, labelled, *others], 2.0, 180.0, "quiet",
        interrupted_min_s=60.0, completion_min_s=2400.0,
    )
    u, lab = out[0], out[1]
    assert u["duration"] == 29 * 60.0 and u["status"] == "interrupted"
    assert lab["status"] == "completed" and lab["status_promoted"] == "cycle_end"
    out, _n = loop.relabel_hand_ends(
        [unlabelled], 2.0, 180.0, "quiet", interrupted_min_s=60.0, completion_min_s=600.0,
    )
    assert out[0]["status"] == "completed"


def test_relabel_keeps_a_hand_end_with_no_reading_after_the_last_activity() -> None:
    """PR #558 review round 9: a legacy USER export ending on a real active report
    and a synthetic endpoint counted the gap to the press as quiet; live
    ``_finish_trusted`` refuses a Finish with no reading under Stop."""
    c = {
        "id": "a", "termination_reason": "user", "status": "force_stopped",
        "start_time": "2026-05-01T08:00:00+00:00",
        "end_time": "2026-05-01T08:30:15+00:00",
        "power_data": [[0.0, 400.0], [1800.0, 400.0], [1815.0, 0.0]],
        "synthetic_offsets": [1815.0],
    }
    _out, n = loop.relabel_hand_ends([c], 2.0, 10.0, "quiet")
    assert n == 0
    _out, n_all = loop.relabel_hand_ends([c], 2.0, 10.0, "all")
    assert n_all == 1


def test_relabel_keeps_a_dishwasher_s_synthetic_tail_end() -> None:
    """PR #558 review round 12: real readings to 660 s, a stored synthetic end at
    900 s. Quiet mode accepted it by the stored end, then the dishwasher's "whole"
    trace was rebuilt from the real readings only: 660 s, less energy."""
    from custom_components.ha_washdata.time_utils import SYNTHETIC_OFFSETS_KEY
    c = {"id": "d", "status": "completed", "termination_reason": "user",
         "start_time": "2026-05-01T08:00:00+00:00", "end_time": "2026-05-01T08:15:00+00:00",
         "duration": 900.0, "power_data": [[0.0, 400.0], [600.0, 400.0], [660.0, 0.5], [900.0, 0.5]],
         SYNTHETIC_OFFSETS_KEY: [900.0], "energy_wh": 999.0}
    out, n = loop.relabel_hand_ends([c], 2.0, 180.0, "all", device_type="dishwasher")
    assert n == 1
    (d,) = out
    assert d["duration"] == 900.0 and d["power_data"][-1] == [900.0, 0.5]
    assert d.get(SYNTHETIC_OFFSETS_KEY) == [900.0]


def test_apply_all_writes_the_coerced_value_the_handler_writes(monkeypatch):
    """PR #558 review round 13: the handler writes ``_coerce_suggested`` (4 dp) and
    judges that; the harness wrote the raw float, so a kW-scale Stop of 0.00096 was
    judged and written as 0.00096 instead of 0.001."""
    from types import SimpleNamespace

    seen: dict = {}

    def visible(_store, _merged, _dtype):
        yield "stop_threshold_w", {"value": 0.00096}, 0.001, False

    async def check(_hass, _mgr, _visible, updates):
        seen.update(updates)
        return []

    monkeypatch.setattr(loop.ws_api, "_visible_suggestions", visible)
    monkeypatch.setattr(loop.ws_api, "_drop_unsafe_end_gate_updates", check)
    monkeypatch.setattr(loop.ws_api, "inverted_threshold_pair", lambda *_a: None)
    updates, refused = loop.apply_all(SimpleNamespace(profile_store=None), {}, "washing_machine")
    assert refused is None
    assert seen == {"stop_threshold_w": 0.001}
    assert updates == {"stop_threshold_w": 0.001}


def test_relabel_keeps_the_synthetic_readings_inside_the_kept_trace() -> None:
    """PR #558 review round 14: the cut was built from the real readings only, so a
    keepalive zero inside the run went too and the outage read as a steady 400 W:
    more energy than the live Finish stores (it keeps them up to the last activity)."""
    from custom_components.ha_washdata.signal_processing import integrate_cycle_wh

    rows = [[0.0, 400.0], [300.0, 400.0], [360.0, 0.0], [420.0, 0.0], [480.0, 400.0],
            [600.0, 400.0], [660.0, 0.5], [900.0, 0.5]]
    c = {"id": "s", "status": "completed", "termination_reason": "user",
         "start_time": "2026-05-01T08:00:00+00:00", "end_time": "2026-05-01T08:15:00+00:00",
         "duration": 900.0, "power_data": rows, "energy_wh": 999.0,
         loop.SYNTHETIC_OFFSETS_KEY: [360.0, 420.0]}
    out, n = loop.relabel_hand_ends([c], 2.0, 180.0, "quiet")
    assert n == 1
    kept = out[0]["power_data"]
    assert kept == rows[:6]
    assert out[0][loop.SYNTHETIC_OFFSETS_KEY] == [360.0, 420.0]
    assert out[0]["energy_wh"] == round(integrate_cycle_wh(
        np.array([t for t, _p in kept]), np.array([p for _t, p in kept])), 3)


def test_a_promoted_replay_is_stored_as_finished() -> None:
    """PR #558 review round 15: the Playground marks a promotion (item 725) only in
    its end record, and the replay dropped that, so the loop stored the run as
    interrupted where live stores it completed (``status_promoted="cycle_end"``)."""
    from datetime import datetime, timezone
    from types import SimpleNamespace

    start = datetime(2026, 10, 1, 10, 0, tzinfo=timezone.utc)
    trace = [[0.0, 900.0], [200.0, 900.0], [400.0, 0.0]]
    rep = {"captured": [{"start_time": start.isoformat(), "duration": 400.0,
                         "status": "interrupted", "termination_reason": "timeout",
                         "power_data": trace}],
           "ends": [400.0], "base": start, "committed": [], "work_end": None,
           "promoted": [True]}
    store = SimpleNamespace(_add_cycle_data=lambda cd, target, id_pool: target.append(cd))
    out, _iv, m = loop.assemble(
        [{"id": "r", "profile_name": "Rinse", "power_data": trace}], {0: rep}, store,
        SimpleNamespace(stop_threshold_w=2.0), {}, "dishwasher", (),
    )
    assert out[0]["status"] == "completed"
    assert out[0]["status_promoted"] == "cycle_end"
    assert m["interrupted"] == 0


def test_the_quiet_arm_leaves_a_dishwasher_hand_end_alone() -> None:
    """PR #558 review round 17: a dishwasher's Finish is trusted only with a
    terminal pump-out or a matched trusted length, and a stored cycle holds
    neither; the quiet arm relabelled it anyway. It is left as it was ("all"
    stays the upper bound)."""
    quiet = _hand_end(10, "q")
    out, n = loop.relabel_hand_ends([quiet], 2.0, 180.0, "quiet", device_type="dishwasher")
    assert n == 0 and out[0] is quiet


def test_relabel_reads_a_hand_end_in_time_order() -> None:
    """PR #558 review round 18: rows stored out of order were read by position, so
    330 s of quiet measured 50 s and the hand end was skipped."""
    c = {
        "id": "o", "termination_reason": "user", "status": "force_stopped",
        "start_time": "2026-05-01T08:00:00+00:00", "end_time": "2026-05-01T08:06:00+00:00",
        "power_data": [[0.0, 100.0], [20.0, 100.0], [310.0, 0.0], [30.0, 0.0]],
    }
    out, n = loop.relabel_hand_ends([c], 2.0, 100.0, "quiet")
    assert n == 1
    assert out[0]["power_data"] == [[0.0, 100.0], [20.0, 100.0]] and out[0]["duration"] == 20.0


def test_relabel_without_promotion_leaves_a_short_hand_end_interrupted() -> None:
    """PR #558 review round 18: --no-promotion still promoted a relabelled short run
    that ran its programme's length."""
    c = {**_hand_end(10, "s"), "profile_name": "Quick"}
    # Set by hand: an average learned from the run itself is not its length (round 22).
    profiles = {"Quick": {"set_duration": 29 * 60.0}}
    on, _n = loop.relabel_hand_ends(
        [c], 2.0, 180.0, "quiet", interrupted_min_s=600.0, completion_min_s=3600.0, profiles=profiles,
    )
    assert on[0]["status"] == "completed" and on[0]["status_promoted"] == "cycle_end"
    off, _n = loop.relabel_hand_ends(
        [c], 2.0, 180.0, "quiet", interrupted_min_s=600.0, completion_min_s=3600.0,
        profiles=profiles, promote=False,
    )
    assert off[0]["status"] == "interrupted" and "status_promoted" not in off[0]


def test_the_relabel_gate_compares_the_cycles_each_arm_kept() -> None:
    """PR #558 review round 18: a cycle the arm stored interrupted from round zero
    was never in its erased list, and two id-less erased cycles compared equal."""
    def res(kept: list[str], erased: list[dict]) -> dict:
        return {"device": "d", "device_type": "washing_machine", "relabelled": 3, "kept": kept,
                "relabel": "quiet", "promote": True, "inputs": {"source": "x", "code": "c"},
                "erased": erased, "rounds": [{"applied": {}, "standby_advisory": False}]}

    assert loop.compare_relabel([_baseline(res(["a", "b"], []))], [res(["a", "b"], [])]) == []
    assert len(loop.compare_relabel([_baseline(res(["a", "b"], []))], [res(["a"], [])])) == 1
    bad = loop.compare_relabel([_baseline(res([], [{"idx": 1}]))], [res([], [{"idx": 2}])])
    assert len(bad) == 1


def test_relabel_reads_imported_runs_before_the_stated_length() -> None:
    """PR #558 review round 19: the every-list count saw only the export's own runs,
    so an imported reference run left `avg_duration` in play and the run was promoted."""
    c = {**_hand_end(10, "s"), "profile_name": "Quick"}
    ref = {"id": "ref", "profile_name": "Quick", "status": "completed", "duration": 1740.0}
    out, _n = loop.relabel_hand_ends(
        [c], 2.0, 180.0, "quiet", interrupted_min_s=600.0, completion_min_s=3600.0,
        profiles={"Quick": {"avg_duration": 1740.0}}, imported=[ref],
    )
    assert out[0]["status"] == "interrupted"


def test_relabel_leaves_a_hand_end_whose_new_end_is_out_of_range() -> None:
    """PR #558 review round 20: a start near the calendar's end raised
    OverflowError and stopped the whole evaluation."""
    edge = {**_hand_end(10, "e"), "start_time": "9999-12-31T23:59:00+00:00",
            "end_time": None}
    ok = _hand_end(10, "q")
    out, n = loop.relabel_hand_ends([edge, ok], 2.0, 180.0, "all")
    assert out[0] is edge and n == 1
    assert out[1]["termination_reason"] == "user_finish"


def test_a_retained_hand_end_counts_in_the_kept_comparison():
    """PR #558 review round 21: with --no-promotion a relabelled hand end cut under
    the Completion Minimum is interrupted in the arm and completed in the baseline,
    but neither is replayed, so neither reached `kept`: the gate never saw the lost
    completion. A retained row counts with its stored status; replay counts stay
    replay-only."""
    from types import SimpleNamespace

    done = {"id": "h1", "profile_name": "Eco", "status": "completed", "duration": 3600.0}
    cut = {**done, "status": "interrupted"}
    store = SimpleNamespace(_add_cycle_data=lambda cd, target, id_pool: target.append(cd))
    cfg = SimpleNamespace(stop_threshold_w=2.0)
    _out, _iv, m = loop.assemble([done], {}, store, cfg, {}, "washing_machine", ())
    assert m["retained"] == {0: "completed"} and m["outcome"] == {} and m["replayed"] == 0
    assert loop._kept_whole([done], {}, m["retained"]) == ["h1#0"]  # noqa: SLF001
    _out, _iv, m = loop.assemble([cut], {}, store, cfg, {}, "washing_machine", ())
    assert loop._kept_whole([cut], {}, m["retained"]) == []  # noqa: SLF001


def test_the_standby_advisory_reads_the_recorded_stop_changes(monkeypatch):
    """PR #558 review round 21: the device list gives the advisory the Stop
    Threshold changes the settings changelog recorded; the loop's report did not,
    so cycles that ended under an older Stop were read under today's."""
    seen: dict = {}
    marker = [("2026-01-01", 5.0)]
    monkeypatch.setattr(loop, "recorded_stop_changes", lambda store: marker)

    def detect(past, stop, stop_changes=None):
        seen["changes"] = stop_changes
        return None

    monkeypatch.setattr(loop, "detect_standby_above_stop", detect)
    assert loop._standby_advisory_fires(object(), [], 2.0) is False  # noqa: SLF001
    assert seen["changes"] is marker


def test_an_id_less_hand_end_is_not_its_own_labelled_run() -> None:
    """PR #558 review round 21: an id-less legacy hand end, the only Quick run, was
    left in the length view (exclude_id=None): it gave no median, but its count
    blocked the stated-length fallback, so a 180 s run of a 300 s programme stayed
    interrupted."""
    pts = [[float(t * 60), 400.0] for t in range(4)] + [
        [float(t * 60), 0.5] for t in range(4, 15)
    ]
    # Stored interrupted, so it shaped no average: 300 s is the programme's own
    # (round 22: an average the run itself shaped is not its length).
    c = {"id": None, "profile_name": "Quick", "status": "interrupted",
         "termination_reason": "user", "start_time": "2026-05-01T08:00:00+00:00",
         "duration": pts[-1][0], "power_data": pts, "energy_wh": 10.0}
    out, n = loop.relabel_hand_ends(
        [c], 2.0, 180.0, "all", interrupted_min_s=120.0, completion_min_s=600.0,
        profiles={"Quick": {"avg_duration": 300.0}},
    )
    assert n == 1
    assert out[0]["duration"] == 180.0
    assert out[0]["status"] == "completed"


def test_rows_sharing_an_id_stay_apart_in_the_arm_comparison():
    """PR #558 review round 21: two labelled rows with one id collapsed to one
    entry, so one fragmenting in the arm went unseen while the other was kept."""
    past = [{"id": "x", "profile_name": "Eco"}, {"id": "x", "profile_name": "Eco"}]
    kept = loop._kept_whole(past, {0: [1, "completed"], 1: [1, "completed"]}, {})  # noqa: SLF001
    assert len(kept) == 2
    view = loop._arm_view({"erased": [{"id": "x", "idx": 1}], "rounds": [{}]})  # noqa: SLF001
    assert view["erased_ids"] == {loop._row_key("x", 1)}  # noqa: SLF001
    assert loop._row_key("x", 1) in kept  # noqa: SLF001


def test_a_truncated_replay_is_not_kept_whole():
    """PR #558 review round 30: a 1200 s run whose one completed record covers 700 s
    counted as truncated, yet `kept` listed it as ended whole."""
    from datetime import datetime, timezone
    from types import SimpleNamespace

    src = {"id": "t1", "profile_name": "Eco", "status": "completed", "duration": 1200.0,
           "power_data": [[float(t), 500.0] for t in range(0, 1201, 10)] + [[1210.0, 0.0]]}
    cd = {"id": "r1", "status": "completed", "duration": 700.0,
          "start_time": "2026-01-01T10:00:00+00:00",
          "power_data": [[float(t), 500.0] for t in range(0, 701, 10)]}
    rep = {"captured": [cd], "ends": [700.0], "committed": [], "promoted": [],
           "base": datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc), "work_end": None,
           "idle_above_stop": False}
    store = SimpleNamespace(_add_cycle_data=lambda cd, target, id_pool: target.append(cd))
    cfg = SimpleNamespace(stop_threshold_w=2.0)
    _out, _iv, m = loop.assemble([src], {0: rep}, store, cfg, {}, "washing_machine", ())
    assert m["truncated"] == 1 and m["outcome"][0] == [1, "completed"]
    assert loop._kept_whole([src], m["outcome"], m["retained"], m.get("truncated_rows")) == []  # noqa: SLF001


def test_a_late_opened_replay_that_lasts_long_enough_is_still_truncated():
    """PR #558 review round 31: the truncation test read the record's length only.
    A record opened 600 s into a 1000 s activity and run on the quiet tail lasts
    1000 s but covers 400 s of it: truncated, not kept whole."""
    from datetime import datetime, timezone
    from types import SimpleNamespace

    src = {"id": "t2", "profile_name": "Eco", "status": "completed", "duration": 1600.0,
           "power_data": [[float(t), 500.0] for t in range(0, 1001, 10)]
           + [[float(t), 0.0] for t in range(1010, 1601, 10)]}
    cd = {"id": "r2", "status": "completed", "duration": 1000.0,
          "start_time": "2026-01-01T10:10:00+00:00",
          "power_data": [[float(t), 500.0] for t in range(0, 401, 10)]
          + [[float(t), 0.0] for t in range(410, 1001, 10)]}
    rep = {"captured": [cd], "ends": [1600.0], "committed": [], "promoted": [],
           "base": datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc), "work_end": None,
           "idle_above_stop": False}
    store = SimpleNamespace(_add_cycle_data=lambda cd, target, id_pool: target.append(cd))
    cfg = SimpleNamespace(stop_threshold_w=2.0)
    _out, _iv, m = loop.assemble([src], {0: rep}, store, cfg, {}, "washing_machine", ())
    assert m["truncated"] == 1
    assert loop._kept_whole([src], m["outcome"], m["retained"], m.get("truncated_rows")) == []  # noqa: SLF001


def test_coverage_is_measured_at_the_recorded_stop():
    """PR #558 review round 32: the activity window was read at the arm's Stop, so a
    raised Stop shrank it to the loud part, and a replay covering half the recorded
    activity counted as whole."""
    from datetime import datetime, timezone
    from types import SimpleNamespace

    src = {"id": "t3", "profile_name": "Eco", "status": "completed", "duration": 1800.0,
           "power_data": [[float(t), 500.0] for t in range(0, 901, 10)]
           + [[float(t), 3.4] for t in range(910, 1801, 10)] + [[1810.0, 0.0]]}
    cd = {"id": "r3", "status": "completed", "duration": 900.0,
          "start_time": "2026-01-01T10:00:00+00:00",
          "power_data": [[float(t), 500.0] for t in range(0, 901, 10)]}
    rep = {"captured": [cd], "ends": [900.0], "committed": [], "promoted": [],
           "base": datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc), "work_end": None,
           "idle_above_stop": False}
    store = SimpleNamespace(_add_cycle_data=lambda cd, target, id_pool: target.append(cd))
    cfg = SimpleNamespace(stop_threshold_w=5.0)
    _out, _iv, m = loop.assemble(
        [src], {0: rep}, store, cfg, {}, "washing_machine", (), recorded_stop=2.0
    )
    assert m["truncated"] == 1
