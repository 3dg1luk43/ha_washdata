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
"""PR #558 review round 39 reproducers: the devtools harnesses (item 804)."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))

import end_gate_rowdiff  # noqa: E402

from tests.test_pr558_review_r36 import (  # noqa: E402
    _piece,
    _relabel_run,
    _sle,
    _store_and_cfg,
)

# ── suggestion_loop_eval (r39) ────────────────────────────────────────────────


def _visible_apply(monkeypatch, loop, entries) -> tuple[dict, dict]:
    def visible(_store, _merged, _dtype):
        for key, item in entries:
            yield key, item, item["value"], False

    async def check(_hass, _mgr, _visible, _updates):
        return []

    monkeypatch.setattr(loop.ws_api, "_visible_suggestions", visible)
    monkeypatch.setattr(loop.ws_api, "_drop_unsafe_end_gate_updates", check)
    monkeypatch.setattr(loop.ws_api, "inverted_threshold_pair", lambda *_a: None)
    owners: dict = {}
    updates, _refused = loop.apply_all(
        SimpleNamespace(profile_store=None), {}, "washing_machine", owners
    )
    return updates, owners


def test_a_correction_cascade_is_recorded_as_a_cascade_not_as_no_owner(monkeypatch) -> None:
    """r39 suggestion_loop_eval: #527 lowers Stop and the reconcile cascades Power-Off
    Threshold with no owner. The report copied None, so ``--compare`` asked to re-run
    a valid report; a direct correction keeps its real owner."""
    loop = _sle()
    updates, owners = _visible_apply(monkeypatch, loop, [
        ("stop_threshold_w", {"value": 40.0, "owner": loop.OWNER_START_THRESHOLD}),
        ("power_off_threshold_w", {"value": 24.0, "cascade": True}),
    ])
    assert set(updates) == {"stop_threshold_w", "power_off_threshold_w"}
    assert owners == {
        "stop_threshold_w": loop.OWNER_START_THRESHOLD,
        "power_off_threshold_w": loop.CASCADE_OWNER,
    }
    run = {"device": "d", "device_type": "washing_machine", "kept": [], "erased": [],
           "relabel": None, "promote": True, "inputs": {"source": "x", "code": "c"},
           "rounds": [{"applied": {"stop_threshold_w": [60.0, 40.0],
                                   "power_off_threshold_w": [50.0, 24.0]},
                       "owners": owners}]}
    assert loop.compare_relabel([run], [{**run, "relabel": "quiet"}]) == []
    # An entry with neither an owner nor the cascade flag is still missing metadata.
    old = {**run, "rounds": [{**run["rounds"][0],
                              "owners": {"stop_threshold_w": loop.OWNER_START_THRESHOLD,
                                         "power_off_threshold_w": None}}]}
    assert loop.compare_relabel([old], [{**old, "relabel": "quiet"}]) == [
        "d: no correction owners in the baseline and arm result; re-run it"
    ]


def test_the_relabel_gate_refuses_a_relabelled_baseline() -> None:
    """r39 suggestion_loop_eval: ``--compare quiet.json quiet.json`` passed, since only
    the arm's mode was checked; every difference was then empty. A zero-relabel arm
    is still an arm."""
    loop = _sle()
    arm = _relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0)
    assert arm["relabel"] == "quiet"
    assert loop.compare_relabel([arm], [arm]) == [
        "d: the baseline result ran --relabel-hand-ends (mode 'quiet'); "
        "pass a run without it first"
    ]
    # A baseline from before the mode was recorded cannot show it is one.
    old = {k: v for k, v in arm.items() if k != "relabel"}
    assert loop.compare_relabel([old], [arm]) == [
        "d: the baseline result did not record its --relabel-hand-ends mode; re-run it"
    ]
    base = {**arm, "relabel": None}
    assert loop.compare_relabel([base], [{**arm, "relabelled": 0}]) == []


def test_an_invented_endpoint_does_not_extend_the_activity_a_replay_must_cover() -> None:
    """r39 suggestion_loop_eval 981: real work ends at 100 s; the stored trace keeps a
    marked 10 W synthetic endpoint at 160 s. The coverage check counted it as work,
    so a replay covering all 100 s was reported truncated at a 2 W Stop."""
    loop = _sle()
    start = datetime(2026, 10, 1, 10, 0, tzinfo=timezone.utc)
    src = {"id": "s", "profile_name": "Eco", "status": "completed",
           "power_data": [[float(t), 900.0] for t in range(0, 101, 20)] + [[160.0, 10.0]],
           "synthetic_offsets": [160.0]}
    rep = {"captured": [_piece(start, 100.0, "completed")], "ends": [100.0], "base": start,
           "committed": [], "work_end": None}
    store, cfg = _store_and_cfg()
    _out, _iv, m = loop.assemble([src], {0: rep}, store, cfg, {}, "washing_machine", ())
    assert m["truncated"] == 0 and m["truncated_rows"] == []
    # The same 160 s as a real reading is work the replay left out.
    real = {k: v for k, v in src.items() if k != "synthetic_offsets"}
    _out, _iv, m = loop.assemble([real], {0: rep}, store, cfg, {}, "washing_machine", ())
    assert m["truncated"] == 1


# ── end_gate_rowdiff / end_gate_eval (r39) ────────────────────────────────────


def _row(**kw) -> dict:
    base = {"export": "cycle_data/e", "id": "c1", "device_type": "washing_machine",
            "label": "Cotton", "prog_end_s": 1000.0, "prog_span_s": 1000.0,
            "first_end_s": 1100.0, "end_offset_s": 1100.0, "detected_count": 1,
            "final_duration_s": 1100.0, "termination_reason": "timeout",
            "finish_reasons": ["timeout"], "finishes_s": [1100.0], "detected": True,
            "active_span_s": 1000.0, "active_end_s": 1000.0, "matched_profile": "Cotton",
            "confidence": 0.9, "ac_final_s": None, "aw_entry": None}
    base.update(kw)
    return base


def test_a_restart_change_is_attributed_only_by_an_ablation_that_counts_restarts() -> None:
    """r39 end_gate_rowdiff 256: before 0 anti-wrinkle restarts, after 1, and an older
    ablation row without ``aw_restarts`` matched both, so it was listed under
    ``reverted_by`` and ``kept_by`` at once."""
    b, a = _row(aw_restarts=0), _row(aw_restarts=1)
    assert end_gate_rowdiff.verdict(b, a) == "aw restarts changed"
    old = {k: v for k, v in b.items() if k != "aw_restarts"}
    out = end_gate_rowdiff.compare([b], [a], {"old": [old], "back": [_row(aw_restarts=0)]})
    (c,) = out["changed"]
    assert c["reverted_by"] == ["back"] and c["kept_by"] == []
    # Where the restart count does not tell the pair apart, an older row still counts.
    b2, a2 = _row(), _row(first_end_s=1300.0, end_offset_s=1300.0, finishes_s=[1300.0],
                          final_duration_s=1300.0)
    old2 = {k: v for k, v in b2.items() if k != "aw_restarts"}
    (c2,) = end_gate_rowdiff.compare([b2], [a2], {"old": [old2]})["changed"]
    assert c2["reverted_by"] == ["old"]


def _cut_open(**kw) -> dict:
    """A 1,000 s programme: the first piece closed at 300 s, a later one left open."""
    return _row(first_end_s=300.0, end_offset_s=None, detected_count=1,
                final_duration_s=300.0, finishes_s=[300.0], **kw)


def test_a_cut_stays_a_cut_when_the_last_piece_has_no_close(tmp_path, capsys) -> None:
    """r39 end_gate_eval 2177: a row first finished at 300 s of a 1,000 s programme;
    with the later piece open ``_summarise`` drops it (no close), so the paired cut
    count read a before-only cut and rowdiff no cut at all."""
    eg = end_gate_rowdiff.EG
    closed = _row(first_end_s=300.0, end_offset_s=1100.0, detected_count=2,
                  final_duration_s=800.0, finishes_s=[300.0, 1100.0])
    assert eg._prog_cut(closed) and eg._prog_cut(_cut_open())  # noqa: SLF001
    assert end_gate_rowdiff._cut(_cut_open())  # noqa: SLF001
    # No detected piece is no cut; a whole close is none either.
    assert not eg._prog_cut(_row(detected=False, detected_count=0, first_end_s=None,  # noqa: SLF001
                                 end_offset_s=None, final_duration_s=None))
    assert not eg._prog_cut(_row())  # noqa: SLF001
    b, a = tmp_path / "b.json", tmp_path / "a.json"
    b.write_text(json.dumps([closed]))
    a.write_text(json.dumps([_cut_open()]))
    eg._compare(str(b), str(a))  # noqa: SLF001
    out = capsys.readouterr().out
    assert "paired cuts          before only 0, after only 0" in out


def test_the_per_appliance_cut_count_keeps_an_open_row(capsys) -> None:
    eg = end_gate_rowdiff.EG
    eg._print_per_appliance([_cut_open(), _row(id="c2")])  # noqa: SLF001
    line = next(ln for ln in capsys.readouterr().out.splitlines()
                if ln.startswith("washing_machine"))
    # scope appl n med p90 early open cut unc
    assert line.split()[-2] == "1"
