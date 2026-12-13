"""Register item 559: ``end_gate_eval`` read a held cycle's bounce or previous piece as its end.

Seen in the #486 live-member study. A confident match holds a fallback end until 80%
of its expected duration (``_should_defer_finish``), and the Playground's quiet tail
(``max(off_delay, min_off_gap) x 1.5 + 5 min``) can run out first. Then the
Playground force-ends the cycle at the tail's end, or, when an earlier piece was
already kept, leaves it open; and ``_end_offset`` took the last ``ending->*``
transition, so a bounce back to RUNNING (``ending->running``) or the previous piece's
close stood in for the end. Live keeps feeding the detector (the watchdog's
keepalives) until the hold releases.

The hold here is a stand-in for the match hold (the detector's own
``_should_defer_finish`` with a fixed release), so the replay needs no store.
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "devtools"))

import end_gate_eval as eg  # noqa: E402

eg._integration()  # noqa: SLF001

from custom_components.ha_washdata import playground  # noqa: E402
from custom_components.ha_washdata.cycle_detector import CycleDetector  # noqa: E402
from custom_components.ha_washdata.detector_config import build_detector_config  # noqa: E402

T0 = datetime(2026, 10, 30, 8, 0, tzinfo=timezone.utc)
OPTIONS = {"min_power": 2.0, "off_delay": 120, "min_off_gap": 120, "stop_threshold_w": 2.0,
           "start_threshold_w": 5.0, "completion_min_seconds": 60, "watchdog_interval": 30}
#: The held run starts here and is held until this much of it has elapsed: an
#: 80% hold on a 75 min programme, past the Playground's 8 min tail.
HELD_START_S = 3000.0
HOLD_S = 3600.0
RELEASE_S = HELD_START_S + HOLD_S


def _ev(t: float, detail: str, **extra: object) -> dict:
    return {"type": "state", "t": t, "detail": detail, **extra}


def test_a_bounce_back_to_running_is_not_the_close():
    end = eg._end_offset  # noqa: SLF001
    assert end([_ev(1, "starting->running"), _ev(9, "paused->ending"),
                _ev(10, "ending->running")]) is None
    assert end([_ev(1, "starting->running"), _ev(9, "paused->ending"),
                _ev(10, "ending->running"), _ev(30, "paused->ending"),
                _ev(40, "ending->finished")]) == 40.0


def test_an_open_last_piece_has_no_close_rather_than_the_previous_pieces():
    end = eg._end_offset  # noqa: SLF001
    assert end([_ev(1, "starting->running"), _ev(10, "ending->finished"),
                _ev(20, "finished->starting"), _ev(21, "starting->running"),
                _ev(30, "running->paused")]) is None
    # A start that never ran opens no piece.
    assert end([_ev(1, "starting->running"), _ev(10, "ending->finished"),
                _ev(20, "finished->starting"), _ev(25, "starting->off")]) == 10.0


def test_every_close_counts_and_a_discarded_one_does_not():
    end = eg._end_offset  # noqa: SLF001
    assert end([_ev(10, "running->anti_wrinkle")]) == 10.0
    assert end([_ev(10, "paused->anti_wrinkle")]) == 10.0
    assert end([_ev(10, "running->finished")]) == 10.0        # Smart Termination from RUNNING
    assert end([_ev(10, "ending->force_stopped")]) == 10.0
    assert end([_ev(5, "ending->off"), _ev(8, "off->starting", discarded=True),
                _ev(9, "starting->running", discarded=True),
                _ev(12, "ending->off", discarded=True)]) == 5.0


@pytest.fixture
def hold(monkeypatch):
    orig = CycleDetector._should_defer_finish  # noqa: SLF001

    def held(self, duration):
        start = self._current_cycle_start  # noqa: SLF001
        if start is not None and (start - T0).total_seconds() >= HELD_START_S and duration < HOLD_S:
            return True
        return orig(self, duration)

    monkeypatch.setattr(CycleDetector, "_should_defer_finish", held)


def _trace(first_piece: bool) -> list[list[float]]:
    pts: list[list[float]] = []
    if first_piece:   # a short run that ends normally, so the Playground keeps a piece
        pts += [[float(t), 500.0] for t in range(0, 900, 30)]
        pts += [[float(t), 0.0] for t in range(900, int(HELD_START_S), 30)]
    s = int(HELD_START_S)
    pts += [[float(t), 500.0] for t in range(s, s + 600, 30)]
    pts += [[float(t), 0.0] for t in range(s + 600, s + 720, 30)]
    pts += [[float(t), 500.0] for t in range(s + 720, s + 1020, 30)]   # back inside 120 s of ENDING
    pts += [[float(t), 0.0] for t in range(s + 1020, s + 1500, 30)]
    return pts


def _both(first_piece: bool) -> tuple[dict, dict]:
    cfg = build_detector_config(OPTIONS, {}, "washing_machine")
    cycle = {"id": "c559", "start_time": T0.isoformat(), "power_data": _trace(first_piece)}
    shipped = playground.simulate_cycle_detail(cycle, cfg, None, None, OPTIONS, compute_series=False)
    return shipped, eg._simulate(cycle, cfg, None, OPTIONS, None)  # noqa: SLF001


def _states(out: dict) -> list[str]:
    return [ev["detail"] for ev in out["events"] if ev["type"] == "state"]


def test_a_held_piece_after_a_kept_one_closes_when_the_hold_releases(hold):
    shipped, harness = _both(first_piece=True)
    # The Playground leaves the held piece open after its bounce: the old rule read
    # the bounce (ending->running) as the end, the previous piece's close without it.
    assert "ending->running" in _states(shipped)
    assert _states(shipped)[-1] == "paused->ending"
    assert eg._end_offset(shipped["events"]) is None  # noqa: SLF001
    assert shipped["outcome"]["detected_count"] == 1
    # The harness keeps the quiet tail going until the hold releases.
    assert eg._end_offset(harness["events"]) == RELEASE_S  # noqa: SLF001
    assert harness["outcome"]["detected_count"] == 2
    assert [ev["t"] for ev in harness["events"] if ev["type"] == "finished"][-1] == RELEASE_S


def test_a_held_single_run_is_not_force_stopped_at_the_tails_end(hold):
    shipped, harness = _both(first_piece=False)
    assert shipped["outcome"]["termination_reason"] == "force_stopped"
    assert eg._end_offset(shipped["events"]) < RELEASE_S - 1200  # noqa: SLF001
    assert harness["outcome"]["termination_reason"] != "force_stopped"
    assert eg._end_offset(harness["events"]) == RELEASE_S  # noqa: SLF001


def test_a_run_the_tail_closes_replays_exactly_as_the_playground():
    for first_piece in (False, True):
        shipped, harness = _both(first_piece)
        assert harness["events"] == shipped["events"]
        assert harness["outcome"] == shipped["outcome"]


def test_the_watchdogs_ghost_end_in_the_tail_still_happens_on_its_tick():
    """Only the tail's own flush is held back: a back-to-back run the watchdog's ghost
    suppressor force-ends on a tail tick (a silent plug, 90 s after the previous end)
    ends there, as in the Playground. Holding that back too moved one corpus close
    by 60 s (a natural end instead) and force-ended the closed run again."""
    opts = {**OPTIONS, "min_off_gap": 1800}
    pts = [[float(t), 500.0] for t in range(0, 900, 30)] + [[float(t), 0.0] for t in range(900, 2760, 30)]
    pts += [[float(t), 500.0] for t in range(2760, 2880, 30)] + [[2880.0, 0.0]]
    cfg = build_detector_config(opts, {}, "washing_machine")
    cycle = {"id": "c559g", "start_time": T0.isoformat(), "power_data": pts}
    shipped = playground.simulate_cycle_detail(cycle, cfg, None, None, opts, compute_series=False)
    harness = eg._simulate(cycle, cfg, None, opts, None)  # noqa: SLF001
    ghost = [ev for ev in shipped["events"] if ev["type"] == "finished"][-1]
    assert "force_stopped" in ghost["detail"] and ghost["t"] > pts[-1][0]
    assert harness["events"] == shipped["events"]
    assert harness["outcome"] == shipped["outcome"]


def test_a_hold_that_never_releases_is_force_ended_at_the_watchdog_limit(monkeypatch):
    monkeypatch.setattr(CycleDetector, "_should_defer_finish", lambda self, d: True)
    _shipped, harness = _both(first_piece=False)
    assert harness["outcome"]["termination_reason"] == "force_stopped"
    last = max(t for t, _p in _trace(False))
    cap = playground._TAIL_VERIFIED_PAUSE_CAP_S  # noqa: SLF001
    assert eg._end_offset(harness["events"]) == last + cap  # noqa: SLF001 - at the deadline


def test_the_held_tail_resumes_from_the_last_tail_reading(monkeypatch):
    """PR #558 review round 8: the Playground's tail moves its cursor 60 s past the
    last reading before its own (held-back) flush, and the extra tail resumed from
    there. Since round 26 the continuation is the watchdog over a silent plug: its
    first tick is the first on its phase after the last tail reading, and the
    keepalives repeat that reading's 0 W."""
    import types  # pylint: disable=import-outside-toplevel  # noqa: F401
    from datetime import timedelta  # pylint: disable=import-outside-toplevel

    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    calls: list = []

    class _Det:
        state = "running"

        def force_end(self, ts, **_kw):
            self.state = "off"

    class _Sim:
        ready = True
        base = t0
        n_readings = 1
        readings = [(t0, 100.0)]
        _aborted = False
        watchdog_s = 60.0

        def __init__(self, *_a):
            self.detector = _Det()
            self.cursor = {"t": 0.0}
            self._wd_next = t0 + timedelta(seconds=15)   # a stale phase, before the tail
            self._last_real = (t0, 100.0)

        def step(self, *_a):
            return None

        def tail_step(self, ts):
            return None

        def run_tail(self):
            self.tail_step(t0 + timedelta(seconds=30))
            self.cursor["t"] = 30.0 + 60.0   # the flush moment, past the tail
            self.detector.force_end(t0 + timedelta(seconds=90))

        def _watchdog_ticks(self, until):
            calls.append((self._wd_next, self._last_real, until))
            self.detector.state = "off"

        def finalize(self):
            return {"ok": True}

    monkeypatch.setattr(playground, "_DetailSim", _Sim)
    assert eg._simulate({}, None, None, {}, None) == {"ok": True}  # noqa: SLF001
    (first_tick, last_real, _until), = calls
    assert first_tick == t0 + timedelta(seconds=75)   # on its phase, after the 30 s reading
    assert last_real == (t0 + timedelta(seconds=30), 0.0)


def test_a_short_watchdog_interval_still_reaches_the_natural_close():
    """PR #558 review r37: with a 2 s watchdog the continuation's one call ran out
    of its 960-tick budget about 960 s past the tail, the keepalives stopped, and a
    15,000 s Min Off Gap cycle was force-ended at the 16,200 s cap instead of
    closing; the 30 s default covers the gap in one call."""
    ends = {}
    for wd in (2, 30):
        opts = {**OPTIONS, "min_off_gap": 15000, "watchdog_interval": wd}
        pts = [[float(t), 500.0] for t in range(0, 900, 30)] + [[900.0, 0.0]]
        cfg = build_detector_config(opts, {}, "washing_machine")
        cycle = {"id": f"c559w{wd}", "start_time": T0.isoformat(), "power_data": pts}
        harness = eg._simulate(cycle, cfg, None, opts, None)  # noqa: SLF001
        assert harness["outcome"]["termination_reason"] != "force_stopped", wd
        ends[wd] = eg._end_offset(harness["events"])  # noqa: SLF001
    assert ends[2] is not None and 870 + 15000 <= ends[2] <= ends[30]  # quiet from 870 s
