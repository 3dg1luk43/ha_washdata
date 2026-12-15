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
"""PR #558 review round 42 reproducers: the devtools harnesses (item 812)."""
from __future__ import annotations

import subprocess
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "devtools"))

_T0 = datetime(2026, 10, 1, 8, tzinfo=timezone.utc)


def _eg():
    import end_gate_eval  # noqa: PLC0415

    end_gate_eval._integration()  # noqa: SLF001
    return end_gate_eval


# ── end_gate_row_trace: the first finish's programme, not the longest piece's ──


def test_the_replay_lists_each_kept_pieces_programme() -> None:
    """r42 end_gate_row_trace: the row's ``matched_profile`` is the longest kept
    piece's (``playground.finalize``). The replay now lists every kept end with
    the programme displayed there, one per ``finished`` event, in order."""
    from tests import test_item_559_end_gate_eval_held_cycle_close as t559  # noqa: PLC0415

    _shipped, harness = t559._both(first_piece=True)  # noqa: SLF001
    finished = [ev["t"] for ev in harness["events"] if ev["type"] == "finished"]
    ends = harness["kept_ends"]
    assert [e["t"] for e in ends] == finished
    assert len(ends) == harness["outcome"]["detected_count"]
    assert all({"program", "expected", "confidence"} <= set(e) for e in ends)


class _Store:
    def get_profiles(self) -> dict:
        return {"Quick": {"avg_duration": 1500.0}, "Eco": {"avg_duration": 7200.0}}

    def get_envelope(self, _name: str) -> dict:
        return {}


def _trace_harness() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        _export_key=lambda _p: "w/export",
        playground=types.SimpleNamespace(_cycle_base_time=lambda _c: _T0),
        _cycle_readings=lambda _c: [(0.0, 500.0), (600.0, 0.0), (3000.0, 0.0)],
    )


def test_the_trace_names_the_first_finishs_programme(monkeypatch, capsys) -> None:
    """r42 end_gate_row_trace 256: a Quick piece that finished first, then a
    longer Eco piece: the report printed Eco's profile beside Quick's finish
    time. The first finish's programme is printed on its own line, and the row
    fields that describe the longest piece are labelled as such."""
    import end_gate_row_trace as rt  # noqa: PLC0415

    monkeypatch.setattr(rt, "_FIRES", [])
    cfg = types.SimpleNamespace(
        stop_threshold_w=2.0, start_threshold_w=5.0, min_power=2.0, off_delay=120,
        min_off_gap=120, anti_wrinkle_enabled=False, anti_wrinkle_max_power=0.0,
    )
    row = {
        "id": "c1", "watchdog_s": 30, "label": "Eco", "matched_profile": "Eco",
        "confidence": 0.9, "first_end_s": 600.0, "prog_end_s": 3000.0,
        "detected_count": 2, "finishes_s": [600.0, 3000.0],
    }
    out = {"events": [], "kept_ends": [
        {"t": 600.0, "program": "Quick", "expected": 1500.0, "confidence": 0.71},
        {"t": 3000.0, "program": "Eco", "expected": 7200.0, "confidence": 0.9},
    ]}
    captured = {"cfg": cfg, "store": _Store(), "cycle": {}, "out": out}
    rt._print_row(  # noqa: SLF001
        _trace_harness(), "w/export.json", "washing_machine", [{}], 0, row, captured,
        900.0, 60,
    )
    text = capsys.readouterr().out
    assert "first finish at 10.00m: programme 'Quick'" in text, text
    assert "profile 'Quick' (first finish)" in text, text
    assert "longest kept piece" in text, text


# ── end_gate_eval: a replay open at the deadline has no measured close ──────────


def test_a_deadline_flush_is_no_measured_close(monkeypatch) -> None:
    """r42 end_gate_eval 1045: a replay still open at the watchdog deadline was
    force-ended there (REPLAY_FLUSH) and that artificial close counted as the
    detector's, adding hours of made-up lag. It is now no close; a replay the
    detector closed keeps its offset."""
    from custom_components.ha_washdata.cycle_detector import CycleDetector  # noqa: PLC0415
    from tests import test_item_559_end_gate_eval_held_cycle_close as t559  # noqa: PLC0415

    eg = _eg()
    _shipped, closed = t559._both(first_piece=False)  # noqa: SLF001
    assert eg._measured_close(closed) == eg._end_offset(closed["events"])  # noqa: SLF001
    assert eg._measured_close(closed) is not None  # noqa: SLF001
    monkeypatch.setattr(CycleDetector, "_should_defer_finish", lambda self, d: True)
    _shipped, held = t559._both(first_piece=False)  # noqa: SLF001
    assert held.get("deadline_flush") is True
    assert eg._end_offset(held["events"]) is not None  # noqa: SLF001 - the flush's own
    assert eg._measured_close(held) is None  # noqa: SLF001


# ── end_gate_eval: --cadence keeps the watchdog rows' marks through the edits ──


def _marked_cycle() -> dict:
    # A watchdog 0 W keepalive at 30 s (marked) inside an active run.
    pts = [[0.0, 100.0], [30.0, 0.0], [60.0, 100.0], [900.0, 100.0], [1200.0, 100.0],
           [1260.0, 0.0], [1500.0, 0.0]]
    return {"power_data": pts, "synthetic_offsets": [30.0]}


def _pts(cycle: dict) -> list[tuple[float, float]]:
    return [(float(t), float(p)) for t, p in cycle["power_data"]]


@pytest.mark.parametrize("at", [0.5, 1.0])
def test_a_halt_keeps_the_watchdog_rows_marked(at) -> None:
    """r42 end_gate_eval 1427: ``--halt-at`` dropped every mark, so ``--cadence``
    sampled the watchdog's 0 W at 30 s as a plug report. The kept rows keep their
    marks (shifted with the rows a mid-cycle halt moves); the plateau is not
    marked."""
    eg = _eg()
    cycle = _marked_cycle()
    halted, h0, h1, _yard = eg._with_halt(  # noqa: SLF001
        cycle, _pts(cycle), 5.0, at, "10", 3.0,
    )
    assert halted.get("synthetic_offsets") == [30.0], halted.get("synthetic_offsets")
    polled = eg._with_cadence(halted, 30.0, 0.0, "c1")  # noqa: SLF001
    assert all(p == 100.0 for t, p in polled["power_data"] if 0.0 <= t < 600.0)
    # A watchdog row the mid-cycle halt moved keeps its mark at its new offset.
    late = {"power_data": [[0.0, 100.0], [600.0, 100.0], [700.0, 0.0], [730.0, 100.0],
                           [1200.0, 100.0], [1260.0, 0.0]], "synthetic_offsets": [700.0]}
    halted, h0, h1, _yard = eg._with_halt(  # noqa: SLF001
        late, _pts(late), 5.0, 0.4, "10", 3.0,
    )
    assert halted["synthetic_offsets"] == [700.0 + (h1 - h0)]
    # A source that does not list its rows stays unknown.
    bare = {"power_data": cycle["power_data"]}
    halted, *_rest = eg._with_halt(bare, _pts(bare), 5.0, at, "10", 3.0)  # noqa: SLF001
    assert "synthetic_offsets" not in halted


def test_a_tumble_tail_keeps_the_watchdog_rows_marked() -> None:
    """r42 end_gate_eval 1427: ``--tumble-tail`` dropped the retained rows' marks
    too, so the polled trace held the watchdog's 0 W as a report."""
    eg = _eg()
    cycle = _marked_cycle()
    tailed = eg._with_tumble_tail(cycle, _pts(cycle), 5.0, 1000.0)  # noqa: SLF001
    assert tailed.get("synthetic_offsets") == [30.0], tailed.get("synthetic_offsets")
    polled = eg._with_cadence(tailed, 30.0, 0.0, "c1")  # noqa: SLF001
    assert all(p == 100.0 for t, p in polled["power_data"] if 0.0 <= t < 600.0)
    bare = {"power_data": cycle["power_data"]}
    assert "synthetic_offsets" not in eg._with_tumble_tail(  # noqa: SLF001
        bare, _pts(bare), 5.0, 1000.0,
    )


# ── end_gate_rowdiff: a format upgrade is no change in pieces ───────────────────


def _legacy_row(**over) -> dict:
    row = {
        "export": "cycle_data/w/export.json", "device_type": "washing_machine", "id": "c1",
        "detected": True, "detected_count": 1, "first_end_s": 600.0, "end_offset_s": 600.0,
        "final_duration_s": 580.0, "termination_reason": "timeout", "active_span_s": 580.0,
        "active_end_s": 580.0, "prog_end_s": 580.0, "prog_span_s": 580.0,
    }
    row.update(over)
    return row


def test_a_row_that_only_adds_the_finish_lists_is_unchanged() -> None:
    """r42 end_gate_rowdiff 97: an older row (one timeout at 600 s) against the
    same row written with ``finish_reasons`` / ``finishes_s`` read as "pieces
    changed", and the same check rejected a matching ablation."""
    import end_gate_rowdiff as rd  # noqa: PLC0415

    old = _legacy_row()
    new = _legacy_row(finish_reasons=["timeout"], finishes_s=[600.0])
    assert rd.verdict(old, new) is None
    assert rd._same(new, old)  # noqa: SLF001
    # Both rows record the lists: a moved later piece still counts.
    two = _legacy_row(detected_count=2, finish_reasons=["timeout", "timeout"],
                      finishes_s=[600.0, 1800.0], end_offset_s=1800.0)
    moved = {**two, "finishes_s": [600.0, 1700.0], "end_offset_s": 1700.0}
    assert rd.verdict(two, moved) == "pieces changed"
    later_reason = {**two, "finish_reasons": ["timeout", "smart"]}
    assert rd.verdict(two, later_reason) == "reason changed"


# ── decisive_margin_eval: undetected is not skipped ─────────────────────────────


def test_no_scored_replay_names_why(monkeypatch, capsys) -> None:
    """r42 decisive_margin_eval 647: every replay ran but none detected a cycle,
    and the CLI said "every replay skipped". It names each count apart and still
    exits 2."""
    import decisive_margin_eval as dme  # noqa: PLC0415

    rows = [{"device_type": "washing_machine", "undetected": True},
            {"device_type": "dryer", "undetected": True},
            {"device_type": "dryer", "skipped": True}]
    monkeypatch.setattr(dme, "_paths", lambda _a: ["x"])
    monkeypatch.setattr(dme, "_map", lambda _fn, _jobs, _n: [rows])
    assert dme.main(["--switching"]) == 2
    err = capsys.readouterr().err
    assert "every replay skipped" not in err, err
    assert "never detected (no cycle started): 2 (dryer 1, washing_machine 1)" in err, err
    assert "replays skipped: 1 (dryer 1)" in err, err


# ── closed_loop_eval: a bad stored duration keeps the replay's ──────────────────


def test_an_unreadable_stored_duration_keeps_the_kept_pieces_length(monkeypatch) -> None:
    """r42 closed_loop_eval 475: ``duration: "bad"`` cleared the kept piece's
    length too, so a 300 s piece of a 600 s trace was not LIVE_SHORT and the arm
    learned the whole export. Each length is parsed on its own."""
    import closed_loop_eval as cl  # noqa: PLC0415

    from custom_components.ha_washdata import playground  # noqa: PLC0415

    mgr = types.SimpleNamespace(
        config_entry=types.SimpleNamespace(data={}, options={}),
        detector=types.SimpleNamespace(config=None),
    )
    out = {"outcome": {"detected": True, "final_duration_s": 300.0,
                       "matched_profile": "A", "expected_s": 600.0}}
    monkeypatch.setattr(playground, "simulate_cycle_detail", lambda *_a, **_k: out)
    monkeypatch.setattr(cl, "_trace_span_s", lambda _c: 600.0)
    for stored in ("bad", None, [1]):
        assert cl._live_end(None, mgr, {"duration": stored}) == cl.LIVE_SHORT, stored  # noqa: SLF001
    out["outcome"]["final_duration_s"] = "bad"
    assert cl._live_end(None, mgr, {"duration": 600.0}) == ("A", 600.0)  # noqa: SLF001


# ── testbox/check_finish_cancel.sh: the box is put back as it was loaded ────────


def test_the_finish_cancel_cleanup_restarts_the_box_it_reconfigured() -> None:
    """r42 check_finish_cancel.sh 160: the cleanup put the YAML files back but the
    box kept the two test automations loaded, and with them the Repairs warning
    (``button.async_sync_force_stop_issue`` reads the loaded automations). Once the
    box has loaded them, the cleanup restarts it; a failing restart does not fail
    a passed check."""
    script = REPO / "devtools" / "testbox" / "check_finish_cancel.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    text = script.read_text(encoding="utf-8")
    body = text.split("restore_config() {", 1)[1].split("\n}\n", 1)[0]
    assert 'restart > /dev/null' in body and "|| " in body, body
    assert "LOADED" in body
    # Marked before the restart that loads them: a restart that fails part way
    # may have loaded them too.
    assert 'LOADED=1\n"${HACTL[@]}" restart > /dev/null\n# HA rotated' in text
