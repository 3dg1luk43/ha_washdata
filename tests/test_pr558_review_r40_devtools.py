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
"""PR #558 review round 40 reproducers: the devtools harnesses (item 805)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))

import verify  # noqa: E402

from tests.test_hactl_log_stamp import hactl  # noqa: E402
from tests.test_pr558_review_r36 import _relabel_run, _sle  # noqa: E402
from tests.test_pr558_review_r38 import _harness_run  # noqa: E402

# ── suggestion_loop_eval: a correction scan that fails is no "no correction" ──


def _check_fails(self, *_a, **_k):
    """A correction pass whose split check cannot run: a default job withholds
    the proposal (``CorrectionVerdict(False, "error")``), a strict one raises."""
    if self._raise_check_errors:  # noqa: SLF001
        raise RuntimeError("the split scan could not run")
    return {}


@pytest.mark.parametrize("method", [
    "generate_standby_floor_suggestions",
    "generate_start_threshold_suggestions",
    "generate_operational_suggestions",
])
async def test_a_failed_correction_scan_is_an_error_not_no_correction(
    hass, setup_washdata_entry, method,
) -> None:
    """r40 suggestion_loop_eval: ``run_passes`` ran the corrections on a default
    job, which turns a check that raised into a withheld proposal, so the replay
    and ``analyze_diag`` read it as "no correction needed". Live Analyse runs them
    strict and reports the error; the harness now fails the same way, while a scan
    that finds nothing still passes."""
    from custom_components.ha_washdata.const import DOMAIN  # noqa: PLC0415
    from custom_components.ha_washdata.suggestion_engine import SuggestionEngine  # noqa: PLC0415

    loop = _sle()
    entry = await setup_washdata_entry()
    await hass.async_block_till_done()
    mgr = hass.data[DOMAIN][entry.entry_id]
    empty = {n: (lambda self, *_a, **_k: {}) for n in (
        "generate_standby_floor_suggestions", "generate_start_threshold_suggestions",
        "generate_operational_suggestions", "generate_model_suggestions",
        "generate_detection_suggestions",
    )}
    with patch.multiple(SuggestionEngine, **empty):
        # A valid empty result: nothing passed, no error.
        assert loop.run_passes(mgr, (60.0, 30.0)) == {}
    with patch.multiple(SuggestionEngine, **{**empty, method: _check_fails}):
        with pytest.raises(RuntimeError, match="could not run"):
            loop.run_passes(mgr, (60.0, 30.0))


def test_the_relabel_gate_refuses_runs_with_different_promotion_settings() -> None:
    """r40 suggestion_loop_eval: a baseline with item 725 promotion keeps a short
    Rinse completed; an arm run with ``--no-promotion`` leaves it interrupted, and
    ``--compare`` blamed the loss on the relabel. The setting is recorded and a
    mismatched pair is refused."""
    loop = _sle()
    run = {**_relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0), "promote": True}
    base = {**run, "relabel": None}
    assert loop.compare_relabel([base], [run]) == []
    bad = loop.compare_relabel([base], [{**run, "promote": False}])
    assert any("promotion" in b for b in bad), bad
    # A report that did not record it cannot be paired.
    old = {k: v for k, v in run.items() if k != "promote"}
    assert any("promotion" in b for b in loop.compare_relabel([base], [old]))
    assert any("promotion" in b for b in loop.compare_relabel(
        [{k: v for k, v in base.items() if k != "promote"}], [run]))


def test_a_device_result_records_its_promotion_setting() -> None:
    """The per-device result carries the ``--no-promotion`` setting it ran with."""
    loop = _sle()
    for promote in (True, False):
        dev = loop.DeviceLoop.__new__(loop.DeviceLoop)
        dev.__dict__.update({
            "round": 0, "history": [], "trajectory": {}, "initial": {}, "options": {},
            "device_type": "washing_machine", "past": [], "title": "d", "leaks": [],
            "lock_result": None, "legacy": (), "cpu": 0.0, "unmatched": None,
            "relabelled": 0, "relabel_mode": None, "promote": promote, "inputs": {},
        })
        assert dev.result()["promote"] is promote


# ── hactl: a log stamp's own UTC offset ───────────────────────────────────────


def test_a_log_stamp_with_an_offset_is_read_at_that_offset() -> None:
    """r40 hactl: HA 2026.11 writes ``2026-10-25 02:15:00.000+02:00``; the parser
    sliced the offset off and read the repeated DST hour as its later instant
    (01:15 UTC instead of 00:15 UTC)."""
    stamp = hactl._log_stamp("2026-10-25 02:15:00.000+02:00 ERROR x")  # noqa: SLF001
    assert stamp == datetime(2026, 10, 25, 0, 15, tzinfo=timezone.utc)
    stamp = hactl._log_stamp("2026-10-25 02:15:00.000+01:00 ERROR x")  # noqa: SLF001
    assert stamp == datetime(2026, 10, 25, 1, 15, tzinfo=timezone.utc)
    # An offset-free stamp still takes the box zone and the later instant.
    # (In UTC: PEP 495 makes an ambiguous time unequal to every other zone's.)
    stamp = hactl._log_stamp("2026-10-25 02:15:00.000 ERROR x")  # noqa: SLF001
    assert stamp.astimezone(timezone.utc) == datetime(2026, 10, 25, 1, 15, tzinfo=timezone.utc)


async def test_an_error_before_since_is_dropped_by_its_offset(tmp_path, monkeypatch, capsys) -> None:
    """The reused-box check: an error at 00:15 UTC (stamped +02:00) before a run
    that began at 01:00 UTC failed that run's check."""
    log = tmp_path / "home-assistant.log"
    log.write_text(
        "2026-10-25 02:15:00.000+02:00 ERROR old\n"
        "2026-10-25 02:20:00.000+01:00 ERROR new\n"
    )
    monkeypatch.setattr(hactl, "LOG_FILE", log)
    args = argparse.Namespace(since="2026-10-25T01:00:00Z", strict=True)
    assert await hactl.cmd_errors(args) == 1
    out = capsys.readouterr().out
    assert "old" not in out and "new" in out


# ── verify: a process listing that failed is not an idle box ──────────────────


def _no_proc(monkeypatch, tmp_path) -> None:
    real = verify.Path
    monkeypatch.setattr(verify, "Path", lambda p, *a: real(tmp_path / "no-proc") if str(p) == "/proc" else real(p, *a))


def test_a_failed_process_listing_reports_the_box_unavailable(monkeypatch, tmp_path) -> None:
    """r40 verify: with no /proc and ``ps`` failing to start, the listing was
    empty and ``_box_busy`` called the box idle, so ``up.sh --fresh`` could reset
    it under another box check."""
    _no_proc(monkeypatch, tmp_path)

    def _no_ps(*_a, **_k):
        raise FileNotFoundError(2, "No such file or directory", "ps")

    monkeypatch.setattr(verify.subprocess, "run", _no_ps)
    why = verify._box_busy()  # noqa: SLF001
    assert why is not None and "ps" in why


def test_a_failing_ps_reports_the_box_unavailable(monkeypatch, tmp_path) -> None:
    """``ps`` that ran but failed listed nothing: no evidence the box is idle."""
    _no_proc(monkeypatch, tmp_path)
    monkeypatch.setattr(verify.subprocess, "run", lambda argv, **_k: subprocess.CompletedProcess(
        argv, 1, stdout="", stderr="ps: unsupported option"))
    assert verify._box_busy() is not None  # noqa: SLF001


def test_an_empty_process_listing_is_an_idle_box(monkeypatch, tmp_path) -> None:
    _no_proc(monkeypatch, tmp_path)
    monkeypatch.setattr(verify.subprocess, "run", lambda argv, **_k: subprocess.CompletedProcess(
        argv, 0, stdout="", stderr=""))
    assert verify._box_busy() is None  # noqa: SLF001


# ── workflow harness: comment hooks fire after the whole listing ───────────────


def test_a_comment_posted_after_a_paginated_listing_is_not_in_it() -> None:
    """r40 workflow harness: with one comment and ``per_page: 1``, page one fired
    ``after_comments`` and page two returned the new comment in the same
    ``paginate`` call, so a race test saw it one listing early."""
    item = {"number": 1, "body": "", "comments": [{"body": "old"}],
            "after_comments": [{"body": "posted meanwhile"}]}
    out = _harness_run(
        "const all = await github.paginate(github.rest.issues.listComments, "
        "{ owner: 'o', repo: 'r', issue_number: 1, per_page: 1 });"
        "const next = await github.paginate(github.rest.issues.listComments, "
        "{ owner: 'o', repo: 'r', issue_number: 1, per_page: 1 });"
        "core.setOutput('first', all.map(c => c.body).join('|'));"
        "core.setOutput('second', next.map(c => c.body).join('|'));",
        [item],
    )
    assert out["outputs"] == {"first": "old", "second": "old|posted meanwhile"}


def test_a_paginated_listing_is_whole_before_another_run_deletes_it() -> None:
    """``vanish_after_listing`` emptied the item after page one, so page two of
    the same listing came back empty."""
    out = _harness_run(
        "const all = await github.paginate(github.rest.issues.listComments, "
        "{ owner: 'o', repo: 'r', issue_number: 1, per_page: 1 });"
        "core.setOutput('n', String(all.length));",
        [{"number": 1, "body": "", "comments": [{"body": "a"}, {"body": "b"}],
          "vanish_after_listing": True}],
    )
    assert out["outputs"] == {"n": "2"}


def test_a_direct_listing_takes_its_page_before_the_hook() -> None:
    """A direct ``listComments`` stays one page: the hook applies after that page's
    snapshot, so the next listing sees the new comment."""
    out = _harness_run(
        "const one = await github.rest.issues.listComments({ owner: 'o', repo: 'r', issue_number: 1 });"
        "const two = await github.rest.issues.listComments({ owner: 'o', repo: 'r', issue_number: 1 });"
        "core.setOutput('n', [one.data.length, two.data.length].join(','));",
        [{"number": 1, "body": "", "comments": [{"body": "a"}],
          "after_comments": [{"body": "b"}]}],
    )
    assert out["outputs"] == {"n": "1,2"}
