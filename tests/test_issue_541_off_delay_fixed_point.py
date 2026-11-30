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
"""Register item 713 (#541 export): Off Delay oscillated and Apply all split labelled cycles.

The #541 reporter's Miele washer (83 runs, Off Delay 2001 s, Min Off Gap 2741 s, Stop
5 W) idles at ~2 W through mid-wash pauses of 7 to 32 minutes. The operational pass
sizes Off Delay from the p95 of the pauses inside its clean cycles (672 s on the stored
history, 359 s on the history the suggestion loop re-detects), and every end-gate guard
judged it at the unmatched wait, ``max(off_delay, min_off_gap)`` = 2741 s, so it
passed. A matched run waits less: ``CycleDetector._hazard_wait`` and the wait past the
shortening bar both stop at Off Delay, so a wrong match or a pause past the bar ends
there. In the loop's replay all 13 splits under 359 s were such fallback ends (10
after 359-410 s of quiet, 12 on another programme than the label). The pieces then
fed the next sizing: at 359 s split pieces entered the clean cycles with 412-458 s
pauses of their own (p95 299 -> 374 s, so 434 s); at 434 s two of those cycles
stayed whole and the p95 fell back to 302 s (363 s): 2001 -> 359 -> 434 -> 363 ->
434 ..., 9 labelled cycles split. The guards now also judge the matched wait
(``end_gate_split_modes``), so no value that splits a cycle the one in force keeps
whole is offered, and the pass cannot feed on its own splits.

The export is kept gzipped, out of the default corpus the end-gate and eval baselines
were cut on; each test unpacks it into its own temp dir and skips without it.
"""
from __future__ import annotations

import gzip
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from custom_components.ha_washdata.const import (
    CONF_MIN_OFF_GAP,
    CONF_OFF_DELAY,
)
from custom_components.ha_washdata.suggestion_engine import (
    _cycle_readings,
    end_gate_split_modes,
    select_clean_cycles,
)

# Real-data replay: minutes of matcher work per loop round.
pytestmark = [pytest.mark.slow, pytest.mark.heavy]

_REPO = Path(__file__).resolve().parents[1]
_EXPORT = _REPO / "cycle_data" / "github_issues" / "541" / "export.json.gz"
_REL = "github_issues/541/export.json"
_PATH = _REPO / "devtools" / "suggestion_loop_eval.py"
_spec = importlib.util.spec_from_file_location("wd_suggestion_loop_eval_541", _PATH)
loop = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = loop
_spec.loader.exec_module(loop)

needs_export = pytest.mark.skipif(not _EXPORT.is_file(), reason="#541 export not in cycle_data/")

#: The cycle the register names: Pflegeleicht 30°C, pauses of 1571, 451 and 434 s at ~2 W.
_SPLIT_CYCLE = "65180b1054c6"

#: The 20 most recent cycles (10 replayable): ~300 CPU-s per loop round. Before the
#: fix this window splits a labelled cycle (c680705366b0, Koch-/Buntwäsche 40°C) with
#: Off Delay 2001 -> 362 s. The oscillation needs the two cycles whose pieces drive it,
#: the 8th and 25th of 83, so nearly the whole export at ~1015 CPU-s per round, past
#: this tier's 1800 s in one worker: run devtools/suggestion_loop_eval.py on the
#: unpacked export for it.
_CYCLE_CAP = 20


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """The export unpacked into a corpus of its own."""
    out = tmp_path / "corpus" / _REL
    out.parent.mkdir(parents=True)
    out.write_bytes(gzip.decompress(_EXPORT.read_bytes()))
    return tmp_path / "corpus"


def _manager(corpus: Path) -> Any:
    """The device's manager on its stored history and options, no pending suggestions."""
    dev = loop.ev.load_device(corpus, _REL)
    entry_data, options = loop.ev.entry_dicts(dev, {})
    data = dict(loop.ev.base_data(dev))
    data["suggestions"] = {}
    return loop._manager(entry_data, options, loop.ev.public_key(dev.path), data)  # noqa: SLF001


@needs_export
def test_off_delay_is_withheld_where_a_matched_run_would_end_inside_a_pause(corpus: Path) -> None:
    mgr = _manager(corpus)
    eng = mgr.learning_manager.suggestion_engine.for_job()
    options = eng._entry_options()  # noqa: SLF001
    in_force = eng._effective_thresholds(options)  # noqa: SLF001
    assert (in_force[CONF_OFF_DELAY], in_force[CONF_MIN_OFF_GAP]) == (2001, 2741)
    past = mgr.profile_store.get_past_cycles()
    # The pass still sizes one from the measured pauses...
    clean, _excluded = select_clean_cycles(past[-100:], stop_threshold_w=5.0)
    sized = eng._suggest_off_delay_from_pauses(clean, 5.0, 180, options=options)  # noqa: SLF001
    assert sized is not None and sized[0] == 672, sized
    # ...which the unmatched wait (2741 s either way) bridges, and a matched run,
    # waiting only the Off Delay, does not.
    cycle = next(c for c in past if c.get("id") == _SPLIT_CYCLE)
    pts = _cycle_readings(cycle)
    assert pts in eng._end_gate_evidence()  # noqa: SLF001
    args = (5.0,)
    kw = {"device_type": "washing_machine"}
    assert end_gate_split_modes(pts, *args, 2001, 2741, 2.78, **kw) == (False, False)
    assert end_gate_split_modes(pts, *args, 672, 2741, 2.78, **kw) == (False, True)
    evidence = eng._end_gate_evidence()  # noqa: SLF001
    allowed = eng._end_gate_splits(evidence, in_force)  # noqa: SLF001
    new = eng._end_gate_splits(evidence, {**in_force, CONF_OFF_DELAY: 672}) - allowed  # noqa: SLF001
    assert new and all(matched for _i, matched in new), new
    # So the operational pass proposes no Off Delay at all.
    cad = loop.cadence([
        loop.stored_cycle_intervals(c) for c in past if c.get("status") == "completed"
    ])
    assert cad is not None
    assert CONF_OFF_DELAY not in eng.generate_operational_suggestions(*cad)


@needs_export
def test_apply_all_reaches_a_fixed_point_without_splitting_a_labelled_cycle(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(loop.CYCLE_CAPS, "541/export", _CYCLE_CAP)
    jobs = 1 if os.environ.get("PYTEST_XDIST_WORKER") else min(8, os.cpu_count() or 1)
    res = loop.run(corpus, rounds=5, jobs=jobs, lock_probe=False)
    assert [r["device"] for r in res] == [_REL]
    result = res[0]
    assert loop.failures(res) == [], result["keys"]
    assert result["fixed_point"], result["keys"]
    assert not result["fragmented"], result["fragmented"]
    off_delay = result["keys"].get(CONF_OFF_DELAY)
    assert off_delay is None or off_delay["verdict"] in ("stable", "converged"), off_delay
