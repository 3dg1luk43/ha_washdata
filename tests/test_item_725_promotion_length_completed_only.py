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
"""Register item 725, PR #558 review (r13 B12, r14, r6 m03): the length a short
run is promoted against comes from finished runs only.

Without two finished runs the length fell back to the profile's average, which
also averages force-stopped and interrupted runs (and the run itself): one
1,200 s run and one 200 s force stop average 700 s, so a 400 s timeout passed
55% and was counted finished. One finished run now sets the length. A programme
with none takes the median of its natural ends (a run under the Completion
Minimum ends naturally and is filed interrupted: item 725's own case), never a
stop or a force end; with no natural end either it has no length, so nothing is
promoted. A programme with no labelled run of its own keeps its stated length.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from custom_components.ha_washdata import match_rules
from custom_components.ha_washdata.profile_store import ProfileStore


def _store(profiles: dict, cycles: list[dict]) -> ProfileStore:
    store = ProfileStore(MagicMock(), "len")
    store.async_save = AsyncMock()  # type: ignore[method-assign]
    store._data["profiles"] = profiles
    store._data["past_cycles"] = cycles
    store.detector_config = SimpleNamespace(  # type: ignore[attr-defined]
        interrupted_min_seconds=150.0, completion_min_seconds=600.0
    )
    return store


def _run(cid: str, duration: float, status: str, **extra) -> dict:
    return {"id": cid, "profile_name": "Quick", "duration": duration, "status": status,
            "termination_reason": "smart", **extra}


def test_one_finished_run_sets_the_length_not_the_mixed_average() -> None:
    store = _store({"Quick": {"avg_duration": 700.0}}, [
        _run("a", 1200.0, "completed"), _run("b", 200.0, "interrupted", termination_reason="user"),
    ])
    assert match_rules.programme_length_s(store, "Quick", store.get_profiles()) == 1200.0


def test_runs_all_under_the_minimum_set_the_length_from_their_natural_ends() -> None:
    """Item 725's case: every run of a short programme ends naturally under the
    Completion Minimum. Withholding a length then let the minimum ratchet up over
    the programme (tests/test_suggestion_loop_fixed_point.py, legacy rule)."""
    store = _store({"Quick": {"avg_duration": 250.0}}, [
        _run("a", 300.0, "interrupted"), _run("b", 320.0, "interrupted"),
        _run("c", 100.0, "interrupted", termination_reason="user"),
        _run("d", 90.0, "force_stopped", termination_reason="force_stopped"),
    ])
    assert match_rules.programme_length_s(store, "Quick", store.get_profiles()) == 310.0


def test_runs_that_were_all_stopped_set_no_length() -> None:
    store = _store({"Quick": {"avg_duration": 700.0}}, [
        _run("a", 300.0, "interrupted", termination_reason="user"),
        _run("b", 320.0, "interrupted", termination_reason="user_cancel"),
    ])
    assert match_rules.programme_length_s(store, "Quick", store.get_profiles()) is None


def test_a_programme_with_no_labelled_run_keeps_its_stated_length() -> None:
    store = _store({"Quick": {"avg_duration": 700.0}}, [])
    assert match_rules.programme_length_s(store, "Quick", store.get_profiles()) == 700.0


def test_a_label_on_a_programme_of_short_stops_promotes_nothing() -> None:
    """The relabel path took the run as named when no length was found."""
    run = _run("c", 400.0, "interrupted", termination_reason="user")
    store = _store({"Quick": {"avg_duration": 700.0}}, [
        _run("a", 300.0, "interrupted", termination_reason="user"), run,
    ])
    assert store.settle_promotion(run, may_promote=True) is None
    assert run["status"] == "interrupted"


def test_a_new_programme_named_from_the_run_still_takes_it_as_named() -> None:
    run = _run("c", 400.0, "interrupted")
    store = _store({"Quick": {}}, [run])
    assert store.settle_promotion(run, may_promote=True) == match_rules.PROMOTE
    assert run["status"] == "completed"


# --- PR #558 review round 18 -------------------------------------------------------

def test_an_imported_reference_run_does_not_set_the_length() -> None:
    """A 200 s reference run shaped `avg_duration`; with no labelled run of the
    user's own the fallback read it, and a 400 s natural end under a 600 s minimum
    was promoted against it."""
    store = _store({"Quick": {"avg_duration": 200.0}}, [])
    store._data["reference_cycles"] = [_run("ref", 200.0, "completed")]
    assert match_rules.programme_length_s(store, "Quick", store.get_profiles()) is None


def test_a_backfilled_force_stop_does_not_set_the_length() -> None:
    store = _store({"Quick": {"avg_duration": 200.0}}, [])
    store._data["backfill_cycles"] = [
        _run("bf", 200.0, "force_stopped", termination_reason="force_stopped"),
    ]
    assert match_rules.programme_length_s(store, "Quick", store.get_profiles()) is None


def test_a_length_set_by_hand_still_counts_beside_imported_runs() -> None:
    store = _store({"Quick": {"avg_duration": 200.0, "set_duration": 700.0}}, [])
    store._data["reference_cycles"] = [_run("ref", 200.0, "completed")]
    assert match_rules.programme_length_s(store, "Quick", store.get_profiles()) == 700.0


# --- PR #558 review round 19 -------------------------------------------------------

def test_a_first_label_beside_an_imported_run_is_not_taken_as_named() -> None:
    """The first-label fallback counted only observed runs: with a reference run
    carrying the label, a 250 s timeout was its own length and was promoted."""
    run = _run("c", 250.0, "interrupted")
    store = _store({"Quick": {}}, [run])
    store._data["reference_cycles"] = [_run("ref", 200.0, "completed")]
    assert store.settle_promotion(run, may_promote=True) is None
    assert run["status"] == "interrupted"


def test_an_unusable_finished_median_falls_back_to_the_natural_ends() -> None:
    """A finished run stored with duration "0" gave a 0 s median, which failed the
    length check and skipped the natural-end median."""
    store = _store({"Quick": {}}, [
        _run("a", "0", "completed"), _run("b", 300.0, "interrupted"),
    ])
    assert match_rules.programme_length_s(store, "Quick", store.get_profiles()) == 300.0


def test_an_untrusted_hand_end_sets_no_length() -> None:
    """PR #558 review round 20: a 650 s Finish pressed while the appliance still ran
    (stored completed, reason user) was the only finished run, so its length let
    a 400 s run pass the 55% test."""
    store = _store({"Quick": {"avg_duration": 650.0}}, [
        _run("a", 650.0, "completed", termination_reason="user"),
    ])
    assert match_rules.programme_length_s(store, "Quick", store.get_profiles()) is None
    store._data["past_cycles"].append(_run("b", 900.0, "completed"))
    assert match_rules.programme_length_s(store, "Quick", store.get_profiles()) == 900.0
