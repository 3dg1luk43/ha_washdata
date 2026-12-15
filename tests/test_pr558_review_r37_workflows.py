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
"""PR #558 review round 37 reproducers: validate_pr.yml and the issue template gate."""
from __future__ import annotations

import pytest

from tests.test_item_766_template_gates import (
    FREE_FORM_521,
    GATE,
    MARKER,
    TEMPLATE,
    _filled,
    _issue,
    _opened,
    _pr,
    _run,
)

PR = "validate_pr.yml"
DESC_MARKER = "<!-- pr-validator-completeness-bot -->"
LINK_MARKER = "<!-- pr-validator-issue-link-bot -->"
CONTRIBUTOR = {"login": "contributor", "type": "User"}
DAILY = {"schedule": "0 11 * * *"}
LABELLED_ISSUE = {"event": "labeled", "label": {"name": "needs accepted issue"},
                  "created_at": "2026-12-01T00:00:00Z"}
CODE = ["custom_components/ha_washdata/manager.py"]
TRANSLATION = ["custom_components/ha_washdata/translations/de.json"]


# --- validate_pr.yml ---------------------------------------------------------------

def test_the_kept_testing_prompt_is_the_template() -> None:
    """r37 4906562292: a body keeping the Testing section's shipped prompt was read
    as "no template" and closed at once instead of getting the five-day grace."""
    body = (
        "## Description\n\nAdds a dryer countdown fix for heater pauses.\n\n## Testing\n\n"
        "<!-- How did you verify this? Include HA version, WashData version and device "
        "type for a bug fix. -->\n\nRan it.\n"
    )
    item = _run(PR, "check-completeness", [_pr(690, body)])["items"]["690"]
    assert item["state"] == "open" and item["labels"] == ["needs description"]


def _stale_unlinked(number: int, **kw) -> dict:
    return _pr(number, _filled().replace("Closes #7", "Closes nothing"),
               labels=["needs accepted issue"], events=[LABELLED_ISSUE], **kw)


@pytest.mark.parametrize("kw", [
    {"files": TRANSLATION},
    {"files": CODE, "fail": {"listFiles": 503}},
], ids=["translation-only now", "file list unreadable"])
def test_the_closer_rechecks_the_translation_exemption(kw: dict) -> None:
    """r37 4906562296: a PR narrowed to translation files after the daily check
    read its files was closed for a missing issue it no longer needs."""
    out = _run(PR, "close-stale", [_stale_unlinked(691, **kw)], payload=DAILY)
    assert out["items"]["691"]["state"] == "open"


def test_the_closer_still_closes_an_overdue_code_pr() -> None:
    out = _run(PR, "close-stale", [_stale_unlinked(692, files=CODE)], payload=DAILY)
    assert out["items"]["692"]["state"] == "closed"


@pytest.mark.parametrize("job,marker,item", [
    ("check-completeness", DESC_MARKER, lambda c: _pr(693, _filled(), comments=c)),
    ("check-issue-link", LINK_MARKER,
     lambda c: _pr(693, _filled(), files=CODE, comments=c)),
], ids=["completeness", "issue-link"])
def test_a_contributor_comment_holding_the_marker_is_not_deleted(job, marker, item) -> None:
    """r37 validate_pr 80: notices were picked by marker text alone, so a
    contributor's comment carrying it went to the delete API."""
    quoted = {"body": f"{marker} quoted", "user": CONTRIBUTOR,
              "author_association": "CONTRIBUTOR"}
    items = [item([quoted])]
    if job == "check-issue-link":
        items.insert(0, {"number": 7, "body": "", "labels": ["accepted"]})
    out = _run(PR, job, items)
    assert f"{marker} quoted" in out["items"]["693"]["comments"]


def test_the_dedupe_keeps_the_bot_notice_over_a_contributor_copy() -> None:
    """r37 validate_pr 80: an older contributor comment carrying the marker was
    kept as "the notice" and the bot's real notice deleted."""
    item = _pr(694, TEMPLATE)
    item["after_comments"] = [{"body": f"{DESC_MARKER} quoted", "user": CONTRIBUTOR}]
    out = _run(PR, "check-completeness", [item])
    comments = out["items"]["694"]["comments"]
    assert f"{DESC_MARKER} quoted" in comments
    assert any("appears incomplete" in c for c in comments)


@pytest.mark.parametrize("job,item", [
    ("check-completeness", lambda c: _pr(695, TEMPLATE, labels=["needs description"],
                                         comments=c)),
    ("check-issue-link",
     lambda c: _pr(695, _filled().replace("Closes #7", "Closes nothing"), files=CODE,
                   labels=["needs accepted issue"], comments=c)),
], ids=["completeness", "issue-link"])
def test_a_duplicate_notice_left_by_a_failed_cleanup_is_removed(job, item) -> None:
    """r37 validate_pr 220/456: a failed dedupe left two notices, and every later
    sweep saw the existing notice and never removed the second."""
    first = _run(PR, job, [item([])])
    notice = first["items"]["695"]["comments"][0]
    single = _run(PR, job, [item([{"body": notice}])])
    assert single["writes"] == []
    out = _run(PR, job, [item([{"body": notice}, {"body": notice}])])
    assert out["items"]["695"]["comments"] == [notice]


def test_a_manual_close_still_waits_for_both_checks() -> None:
    """r37 validate_pr 545: when the daily close failed, a dispatch reran both checks
    but never close-stale (the deleted close_incomplete_prs.yml could be run by
    hand). A dispatch with ``close`` closes, over every PR, after both checks; an
    ordinary one-PR recheck still does not."""
    from tests.test_item_766_template_gates import _wf

    data = _wf(PR)
    close_in = data["on"]["workflow_dispatch"]["inputs"]["close"]
    assert close_in["type"] == "boolean" and close_in["default"] is False
    cond = data["jobs"]["close-stale"]["if"]
    assert "github.event.inputs.close == 'true'" in cond
    assert "github.event.inputs.pr == ''" in cond
    for job in ("check-completeness", "check-issue-link"):
        assert f"needs.{job}.outputs.done == 'true'" in cond
    # Its own group, so a :07/:37 sweep does not cancel it.
    assert "github.event.inputs.close == 'true'" in data["concurrency"]["group"]


# --- issue_validator.yml: the template gate ----------------------------------------

def test_a_contributor_comment_holding_the_marker_is_not_the_notice() -> None:
    """r37 issue_validator 212: a contributor comment carrying the marker counted as
    the notice (none was posted) and could be deleted by the dedupe."""
    issue = _issue(730, FREE_FORM_521, comments=[
        {"body": f"{MARKER} quoted", "user": CONTRIBUTOR,
         "author_association": "CONTRIBUTOR"},
    ])
    out = _run(*GATE, [issue], event="issues", payload=_opened(issue))
    comments = out["items"]["730"]["comments"]
    assert comments[0] == f"{MARKER} quoted"
    assert sum("without using one of our issue templates" in c for c in comments) == 1
    assert out["items"]["730"]["state"] == "closed"


def test_the_issue_dedupe_does_not_delete_the_bot_notice_for_a_contributor_copy() -> None:
    issue = _issue(731, FREE_FORM_521)
    issue["after_comments"] = [{"body": f"{MARKER} quoted", "user": CONTRIBUTOR}]
    out = _run(*GATE, [issue], event="issues", payload=_opened(issue))
    comments = out["items"]["731"]["comments"]
    assert f"{MARKER} quoted" in comments
    assert sum("without using one of our issue templates" in c for c in comments) == 1


def test_a_maintainer_reopen_while_the_notice_posts_keeps_the_issue() -> None:
    """r37 issue_validator 239: the author closed it and a maintainer reopened it
    after the sweep read its events; the last checks before the close did not
    look at events, so the sweep closed it again."""
    reopen = {"events": [
        {"event": "closed", "actor": {"login": "contributor"}, "created_at": "2026-12-10T12:00:00Z"},
        {"event": "reopened", "actor": {"login": "o"}, "created_at": "2026-12-10T12:00:00Z"},
    ]}
    out = _run(*GATE, [_issue(732, FREE_FORM_521, after_notice=reopen)])
    assert out["items"]["732"]["state"] == "open"


def test_the_sweep_removes_a_duplicate_notice_before_closing() -> None:
    """r37 issue_validator 190: two notices from two runs, the cleanup failed; the
    next sweep skipped the cleanup because a notice existed, and closed with both."""
    notice = {"body": f"{MARKER} notice", "created_at": "2026-12-09T09:00:00Z"}
    out = _run(*GATE, [_issue(733, FREE_FORM_521, comments=[notice, dict(notice)])])
    assert out["items"]["733"]["comments"] == [f"{MARKER} notice"]
    assert out["items"]["733"]["state"] == "closed"
    single = _run(*GATE, [_issue(734, FREE_FORM_521, comments=[notice])])
    assert [w["op"] for w in single["writes"]] == ["update"]


# --- issue_validator.yml: a single form heading (r37 4906562288) -----------------

PARTIAL_BUG = "### Describe the Bug\n\nThe washer ends twice per wash since 0.6.2.\n"


def test_a_partial_template_with_its_form_heading_stays_open() -> None:
    """An unlabelled API report keeping only ``### Describe the Bug`` was closed
    as not planned: two headings were needed. One heading the form renders, as it
    renders it, is the template; a generic or hand-cased one still is not."""
    kept = _issue(735, PARTIAL_BUG)
    out = _run(*GATE, [kept], event="issues", payload=_opened(kept))
    assert out["items"]["735"]["state"] == "open" and out["writes"] == []
    for body in ("## Describe the bug\n\nIt breaks.\n", "### Expected Behavior\n\nNo split.\n"):
        free = _issue(736, body)
        out = _run(*GATE, [free], event="issues", payload=_opened(free))
        assert out["items"]["736"]["state"] == "closed", body


def test_the_label_is_restored_from_a_single_form_heading() -> None:
    """The same report got no label back, so every later bug gate skipped it."""
    from tests.test_issue_validator_workflow import _run as _restore_run, _scenario

    res = _restore_run([_scenario("one", PARTIAL_BUG)])["one"]
    assert res["restore"]["addedLabels"] == ["bug"]
    stray = _restore_run([_scenario("stray", "## Describe the bug\n\nIt breaks.\n")])["stray"]
    assert stray["restore"]["addedLabels"] == []
