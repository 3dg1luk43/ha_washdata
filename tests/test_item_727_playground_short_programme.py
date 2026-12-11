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
"""Register item 727(c): the Playground's short-programme finish (item 725).

The manager asks how long the labelled programme usually runs before the cycle is
stored, so that cycle's own length is not in the median. The Playground replays a
STORED cycle, and its own length pulled the median towards itself: a 280 s run of a
programme whose other runs took 480 and 560 s read as 0.58 of 480 (finished) in the
Playground and as 0.54 of 520 (interrupted) live. Its "finished" event also kept
reading ``status=interrupted`` for a run the outcome counted as finished.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from custom_components.ha_washdata import match_rules, playground
from custom_components.ha_washdata.cycle_detector import CycleDetectorConfig
from custom_components.ha_washdata.profile_store import ProfileStore

START = "2026-05-01T08:00:00+00:00"


def _cycle(cid: str, seconds: float, label: str = "Rinse") -> dict[str, Any]:
    pts = [[float(t), 1500.0] for t in range(0, int(seconds) + 1, 10)]
    return {
        "id": cid, "start_time": START, "duration": seconds, "status": "interrupted",
        "profile_name": label, "power_data": pts,
    }


def _store(replayed: dict[str, Any], others: list[float]) -> ProfileStore:
    store = ProfileStore(MagicMock(), "sim")
    store._data["profiles"] = {"Rinse": {"avg_duration": 520.0}}
    # The other runs finished: they set the programme length (PR #558 review).
    store._data["past_cycles"] = [replayed] + [
        {**_cycle(f"other-{i}", s), "status": "completed"} for i, s in enumerate(others)
    ]
    return store


def _replay(replayed: dict[str, Any], store: ProfileStore) -> dict[str, Any]:
    cfg = CycleDetectorConfig(
        min_power=2.0, off_delay=120, min_off_gap=120, device_type="washing_machine",
        start_threshold_w=3.0, stop_threshold_w=1.5, completion_min_seconds=900,
        interrupted_min_seconds=150,
    )
    # The label itself comes from the matcher; what is under test is the length.
    with patch.object(playground._DetailSim, "_label_decision", return_value=("Rinse", "ok")):
        return playground.simulate_cycle_detail(replayed, cfg, None, store, {})


def test_the_replayed_cycle_is_not_in_its_own_median() -> None:
    replayed = _cycle("replayed", 280.0)
    d = _replay(replayed, _store(replayed, [480.0, 560.0]))
    assert "error" not in d
    out = d["outcome"]
    assert out["label_profile"] == "Rinse"
    assert out["status"] == "interrupted"  # 280 s < 0.55 x 520 s, as live decides


@pytest.mark.parametrize("seconds", [300.0, 400.0])
def test_a_promoted_run_reads_completed_in_the_event_log(seconds: float) -> None:
    replayed = _cycle("replayed", seconds)
    d = _replay(replayed, _store(replayed, [480.0, 560.0]))
    assert d["outcome"]["status"] == "completed"
    finished = [e for e in d["events"] if e["type"] == "finished"]
    # The event text may end in " gate=<gate>" (item 753); the status token stays.
    assert finished and "status=completed" in finished[-1]["detail"].split()


def test_the_median_leaves_out_one_cycle_on_request() -> None:
    replayed = _cycle("replayed", 280.0)
    store = _store(replayed, [480.0, 560.0])
    assert store.get_profile_median_duration("Rinse") == 480.0
    assert store.get_profile_median_duration("Rinse", exclude_id="replayed") == 520.0
    assert match_rules.programme_length_s(
        store, "Rinse", store.get_profiles(), exclude_id="replayed"
    ) == 520.0


def test_every_short_piece_of_a_split_replay_is_promoted() -> None:
    """PR #558 review: live judges every stored end, but the replay promoted only
    the longest piece, so a second short run in the same trace read interrupted."""
    pts = [[float(t), 1500.0] for t in range(0, 401, 10)]
    pts += [[float(t), 0.0] for t in range(410, 1600, 10)]
    pts += [[float(t), 1500.0] for t in range(1600, 1991, 10)]
    pts += [[2000.0, 0.0]]
    replayed = {
        "id": "replayed", "start_time": START, "duration": 2000.0,
        "status": "interrupted", "profile_name": "Rinse", "power_data": pts,
    }
    d = _replay(replayed, _store(replayed, [480.0, 560.0]))
    finished = [e for e in d["events"] if e["type"] == "finished"]
    assert len(finished) == 2
    assert all("status=completed" in e["detail"].split() for e in finished)


def test_a_replay_never_writes_the_profile_groups() -> None:
    """PR #558 review: the replay runs in the executor; its group read must not
    rewrite a list holding a deleted profile (it could replace a panel edit)."""
    replayed = _cycle("replayed", 400.0)
    store = _store(replayed, [480.0, 560.0])
    store._data["profile_groups"] = {"G": {"members": ["Rinse", "Gone"]}}
    members = store._data["profile_groups"]["G"]["members"]
    d = _replay(replayed, store)
    assert "error" not in d
    assert store._data["profile_groups"]["G"]["members"] is members
    assert members == ["Rinse", "Gone"]


def test_a_learned_length_taken_from_the_replayed_run_is_not_its_yardstick() -> None:
    """PR #558 review (round 9): the replayed 420 s run is the programme's only
    counted example (stored completed), so the median is empty and the learned
    length the rebuild took from it is 420 s. Live asked before the run was stored
    and had no length to compare: the replay must not certify it with its own."""
    replayed = {**_cycle("replayed", 420.0), "status": "completed"}
    store = ProfileStore(MagicMock(), "sim")
    store._data["profiles"] = {"Rinse": {"avg_duration": 420.0}}
    store._data["past_cycles"] = [replayed]
    d = _replay(replayed, store)
    assert "error" not in d
    assert d["outcome"]["status"] == "interrupted"


def test_a_learned_length_from_other_runs_still_promotes() -> None:
    replayed = {**_cycle("replayed", 420.0), "status": "completed"}
    store = ProfileStore(MagicMock(), "sim")
    store._data["profiles"] = {"Rinse": {"avg_duration": 450.0}}
    store._data["past_cycles"] = [replayed, {**_cycle("other", 480.0), "status": "completed"}]
    d = _replay(replayed, store)
    assert d["outcome"]["status"] == "completed"  # 420 s of the other run's 480 s


@pytest.mark.parametrize("seconds, state", [(400.0, "finished"), (200.0, "interrupted")])
def test_the_replay_timeline_agrees_with_the_promotion(seconds: float, state: str) -> None:
    """PR #558 review (round 9): a promoted end entered Interrupted in the replay's
    state events and samples while its outcome read completed; live shows Finished."""
    replayed = _cycle("replayed", seconds)
    d = _replay(replayed, _store(replayed, [480.0, 560.0]))
    terminal = [
        e["detail"].split("->")[1] for e in d["events"]
        if e["type"] == "state" and e["detail"].split("->")[1] in ("finished", "interrupted")
    ]
    assert terminal and terminal[0] == state
    after = [p["state"] for p in d.get("series") or [] if p["t"] >= seconds]
    assert after and after[-1] in (state, "off")
    assert ({"finished", "interrupted"} - {state}).isdisjoint(after)
