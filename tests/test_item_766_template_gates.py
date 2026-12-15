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
"""Register item 766: the issue and PR template gates.

* Since 2026-12-02 GitHub blocks ``pull_request_target`` on public repositories by
  default, so every run of validate_pr.yml ended in ``startup_failure`` and no PR
  was checked (PR #559 had no template and stayed open). The validator now sweeps
  the open PRs on a schedule.
* One generic heading ("## Testing" in a PR, "## Expected Behavior" in an issue)
  counted as "the template was used", so a free-form body escaped the close.
* A run lost on GitHub's side (#521: a run with no jobs) left a templateless issue
  open for good. A scheduled sweep catches it.

The shipped github-script text is extracted from the workflow YAML and run by
``devtools/workflow_script_harness.mjs`` against an in-memory repository.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
WF = REPO / ".github" / "workflows"
HARNESS = REPO / "devtools" / "workflow_script_harness.mjs"
NOW = "2026-12-10T12:00:00Z"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="node is required to run the workflow scripts"
)


def _wf(name: str) -> dict:
    data = yaml.safe_load((WF / name).read_text(encoding="utf-8"))
    # PyYAML reads the bare key `on` as True.
    data["on"] = data.pop(True, data.get("on"))
    return data


def _script(name: str, job: str) -> str:
    return _wf(name)["jobs"][job]["steps"][0]["with"]["script"]


def _run(name: str, job: str, items: list[dict], *, event: str = "schedule",
         payload: dict | None = None, env: dict | None = None) -> dict[str, Any]:
    spec = {
        "script": _script(name, job), "eventName": event, "payload": payload or {},
        "owner": "o", "repo": "r", "now": NOW, "items": items, "env": env or {},
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(spec, fh)
        path = fh.name
    try:
        proc = subprocess.run(
            ["node", str(HARNESS), path], capture_output=True, text=True, timeout=60,
            check=False,
        )
    finally:
        Path(path).unlink(missing_ok=True)
    assert proc.returncode == 0, f"harness failed:\n{proc.stderr}"
    return json.loads(proc.stdout)


TEMPLATE = (REPO / ".github" / "pull_request_template.md").read_text(encoding="utf-8")


def _pr(number: int, body: str, **kw: Any) -> dict:
    return {"number": number, "body": body, "pull_request": {"url": "x"}, **kw}


def _filled(body: str = TEMPLATE) -> str:
    return (
        body.replace("Closes #<!-- must already have the `accepted` label -->", "Closes #7")
        .replace("<!-- What problem does this solve, and how? -->",
                 "Fixes the dryer countdown in heater pauses by comparing the same minute.")
        .replace("- [ ] Bug fix", "- [x] Bug fix")
    )


FREE_FORM_559 = (
    "## Problem\nNotification actions are checked with `cv.SCRIPT_SCHEMA` only.\n\n"
    "## Fix\nBoth validation steps now run once.\n\n## Tests\nAdded tests.\n"
)


# --- validate_pr.yml -------------------------------------------------------------

def test_the_pr_validator_does_not_use_pull_request_target() -> None:
    on = _wf("validate_pr.yml")["on"]
    assert "pull_request_target" not in on
    assert "schedule" in on and "workflow_dispatch" in on


def test_a_pr_without_the_template_is_closed() -> None:
    out = _run("validate_pr.yml", "check-completeness", [_pr(559, FREE_FORM_559)])
    assert out["items"]["559"]["state"] == "closed"
    assert any("template was not used" in c for c in out["items"]["559"]["comments"])


def test_a_generic_testing_heading_is_not_the_template() -> None:
    body = "## Description\nAdds a thing.\n\n## Testing\nRan it.\n"
    out = _run("validate_pr.yml", "check-completeness", [_pr(600, body)])
    assert out["items"]["600"]["state"] == "closed"


def test_a_filled_template_passes() -> None:
    out = _run("validate_pr.yml", "check-completeness", [_pr(601, _filled())])
    assert out["items"]["601"] == {"state": "open", "labels": [], "comments": []}


def test_an_unfilled_template_is_warned_once_across_sweeps() -> None:
    first = _run("validate_pr.yml", "check-completeness", [_pr(602, TEMPLATE)])
    item = first["items"]["602"]
    assert item["state"] == "open" and item["labels"] == ["needs description"]
    assert len(item["comments"]) == 1
    again = _run("validate_pr.yml", "check-completeness", [_pr(
        602, TEMPLATE, labels=item["labels"],
        comments=[{"body": item["comments"][0]}],
    )])
    assert again["writes"] == []


def test_owner_and_bot_prs_are_skipped() -> None:
    out = _run("validate_pr.yml", "check-completeness", [
        _pr(603, FREE_FORM_559, user={"login": "o", "type": "User"}),
        _pr(604, "bump", user={"login": "dependabot[bot]", "type": "Bot"}),
        _pr(605, FREE_FORM_559, user={"login": "gitlocalize-app[bot]", "type": "Bot"}),
    ])
    assert out["writes"] == []


def test_a_closed_pr_is_not_swept() -> None:
    out = _run("validate_pr.yml", "check-completeness", [_pr(606, FREE_FORM_559, state="closed")])
    assert out["writes"] == []


def test_the_issue_link_check_runs_over_every_open_pr() -> None:
    accepted = {"number": 7, "body": "", "labels": ["accepted"]}
    out = _run("validate_pr.yml", "check-issue-link", [
        accepted,
        _pr(610, _filled(), files=["custom_components/ha_washdata/manager.py"]),
        _pr(611, _filled().replace("Closes #7", "Closes nothing"),
            files=["custom_components/ha_washdata/manager.py"]),
    ])
    assert out["items"]["610"]["labels"] == []
    assert out["items"]["611"]["labels"] == ["needs accepted issue"]
    assert out["failed"] is None


def test_one_pr_failing_does_not_stop_the_sweep() -> None:
    """A PR whose check throws is reported; the others are still checked."""
    out = _run("validate_pr.yml", "check-completeness", [
        _pr(620, None),  # a null body
        _pr(621, FREE_FORM_559),
    ])
    assert out["items"]["621"]["state"] == "closed"


def test_dispatch_checks_one_pr() -> None:
    out = _run("validate_pr.yml", "check-completeness",
               [_pr(630, FREE_FORM_559), _pr(631, FREE_FORM_559)],
               event="workflow_dispatch", payload={"inputs": {"pr": "630"}})
    assert out["items"]["630"]["state"] == "closed"
    assert out["items"]["631"]["state"] == "open"


# --- issue_validator.yml: the template gate ---------------------------------------

GATE = ("issue_validator.yml", "close-templateless-issues")
MARKER = "<!-- templateless-issue-autoclose -->"
FREE_FORM_521 = (
    "**Environment**\n- Home Assistant 2026.10.4\n- WashData v0.5.9.1\n\n"
    "**What I see**\nHA Core's memory grows by 200 MB per day.\n"
)


def _issue(number: int, body: str, **kw: Any) -> dict:
    return {"number": number, "body": body, "created_at": "2026-12-09T08:00:00Z", **kw}


def _opened(issue: dict, action: str = "opened", sender: str = "contributor") -> dict:
    payload_issue = {
        "number": issue["number"], "body": issue["body"], "state": "open",
        "labels": [{"name": n} for n in issue.get("labels", [])],
        "user": {"login": "contributor", "type": "User"},
        "author_association": "CONTRIBUTOR",
    }
    return {"action": action, "issue": payload_issue, "sender": {"login": sender}}


def test_one_generic_heading_is_not_an_issue_template() -> None:
    issue = _issue(700, "## Expected Behavior\nIt should not leak.\n\nMore text.\n")
    out = _run(*GATE, [issue], event="issues", payload=_opened(issue))
    assert out["items"]["700"]["state"] == "closed"


def test_a_web_form_body_is_kept() -> None:
    body = ("### Describe the Bug\n\nIt splits.\n\n### Device Type\n\nDryer\n\n"
            "### WashData Integration Version\n\n0.6.2\n")
    issue = _issue(701, body)
    out = _run(*GATE, [issue], event="issues", payload=_opened(issue))
    assert out["writes"] == []


def test_a_template_label_alone_keeps_it() -> None:
    issue = _issue(702, FREE_FORM_521, labels=["bug"])
    out = _run(*GATE, [issue], event="issues", payload=_opened(issue))
    assert out["writes"] == []


def test_a_reopen_by_someone_else_is_respected() -> None:
    issue = _issue(703, FREE_FORM_521, comments=[{"body": MARKER + " closed"}])
    out = _run(*GATE, [issue], event="issues",
               payload=_opened(issue, action="reopened", sender="o"))
    assert out["writes"] == []


def test_the_sweep_closes_a_templateless_issue_a_lost_run_left_open() -> None:
    out = _run(*GATE, [_issue(704, FREE_FORM_521)])
    assert out["items"]["704"]["state"] == "closed"
    assert any(MARKER in c for c in out["items"]["704"]["comments"])


def test_the_sweep_leaves_noticed_owned_old_and_template_issues_alone() -> None:
    out = _run(*GATE, [
        _issue(705, FREE_FORM_521,
               comments=[{"body": MARKER + " closed earlier", "created_at": "2026-12-09T09:00:00Z"}],
               events=[{"event": "closed", "created_at": "2026-12-09T09:00:01Z"},
                       {"event": "reopened", "created_at": "2026-12-09T10:00:00Z"}]),
        _issue(706, FREE_FORM_521, author_association="OWNER", user={"login": "o", "type": "User"}),
        _issue(707, FREE_FORM_521, created_at="2026-11-20T08:00:00Z"),
        # Old but updated lately: `since` lists it, the workflow's own age test
        # leaves it (PR #558 review).
        _issue(712, FREE_FORM_521, created_at="2026-11-20T08:00:00Z",
               updated_at="2026-12-09T08:00:00Z"),
        _issue(708, FREE_FORM_521, labels=["feature request"]),
        _issue(709, FREE_FORM_521, user={"login": "x[bot]", "type": "Bot"}),
        _issue(710, FREE_FORM_521, labels=["accepted"]),
        _pr(711, FREE_FORM_559),
    ])
    assert out["writes"] == []


def test_a_close_that_failed_after_an_older_close_is_retried() -> None:
    """PR #558 review round 11: an author reopened an issue closed before; the new
    notice went out and its close failed. The older close made the next sweep
    skip it for good. Only a close after the notice counts."""
    issue = _issue(
        712, FREE_FORM_521,
        comments=[{"body": MARKER + " closed", "created_at": "2026-12-09T10:00:00Z"}],
        events=[{"event": "closed", "created_at": "2026-12-09T09:00:00Z"},
                {"event": "reopened", "created_at": "2026-12-09T09:30:00Z",
                 "actor": {"login": "contributor"}}],
    )
    out = _run(*GATE, [issue])
    assert out["items"]["712"]["state"] == "closed"
    assert len(out["items"]["712"]["comments"]) == 1  # no second notice


def test_a_close_after_the_notice_then_a_reopen_is_left_alone() -> None:
    issue = _issue(
        713, FREE_FORM_521,
        comments=[{"body": MARKER + " closed", "created_at": "2026-12-09T10:00:00Z"}],
        events=[{"event": "closed", "created_at": "2026-12-09T10:00:01Z"},
                {"event": "reopened", "created_at": "2026-12-09T11:00:00Z",
                 "actor": {"login": "contributor"}}],
    )
    assert _run(*GATE, [issue])["writes"] == []


@pytest.mark.parametrize("change", [
    {"labels": ["accepted"]},
    {"body": "### Describe the Bug\n\nx\n\n### Device Type\n\nDryer\n"},
    {"state": "closed"},
], ids=["labelled", "template restored", "closed"])
def test_the_sweep_rechecks_an_issue_before_closing_it(change: dict) -> None:
    """PR #558 review round 11: a label a maintainer added after the sweep listed
    the issue did not stop the close."""
    out = _run(*GATE, [_issue(714, FREE_FORM_521, after_list=change)])
    assert out["writes"] == []


def test_the_issue_gate_runs_on_a_schedule() -> None:
    data = _wf("issue_validator.yml")
    assert "schedule" in data["on"]
    gate = data["jobs"]["close-templateless-issues"]["if"]
    assert "schedule" in gate
    # Every other job keeps to its own events.
    for job in ("restore-template-label", "validate-bug-report"):
        assert "schedule" not in data["jobs"][job]["if"]


def test_the_sweep_retries_a_close_that_failed_after_its_notice() -> None:
    """PR #558 review round 9: the notice went out, the close failed, and every
    later sweep skipped the issue as "noticed before" though it was never closed."""
    out = _run(*GATE, [_issue(712, FREE_FORM_521, comments=[{"body": MARKER + " closed"}])])
    assert out["items"]["712"]["state"] == "closed"
    assert sum(MARKER in c for c in out["items"]["712"]["comments"]) == 1


def test_the_closer_acts_on_labels_this_run_refreshed() -> None:
    """PR #558 review round 9: run on its own at 11:00, the closer read labels from
    the last sweep, and closed a PR whose template was completed, or whose issue was
    linked, after it. It is now a job of the sweep, after both checks."""
    data = _wf("validate_pr.yml")
    close = data["jobs"]["close-stale"]
    assert set(close["needs"]) == {"check-completeness", "check-issue-link"}
    assert "github.event.schedule == '0 11 * * *'" in close["if"]
    assert {"cron": "0 11 * * *"} in data["on"]["schedule"]
    assert not (WF / "close_incomplete_prs.yml").exists()


def test_a_maintainer_reopen_without_a_notice_is_kept() -> None:
    """PR #558 review round 10: a recent template-less issue reopened by a maintainer
    with no bot notice on it (closed by hand, or before the bot ran) was closed by
    the next sweep; the event path leaves such a reopen open."""
    out = _run(*GATE, [_issue(713, FREE_FORM_521, events=[
        {"event": "closed", "actor": {"login": "o"}},
        {"event": "reopened", "actor": {"login": "o"}},
    ])])
    assert out["writes"] == []


def test_the_author_reopening_without_a_notice_is_still_closed() -> None:
    out = _run(*GATE, [_issue(714, FREE_FORM_521, events=[
        {"event": "reopened", "actor": {"login": "contributor"}},
    ], user={"login": "contributor", "type": "User"})])
    assert out["items"]["714"]["state"] == "closed"


@pytest.mark.parametrize("field, version", [
    ("0.6.2", "0.6.2"), ("0.6.2.", "0.6.2"), ("ha_washdata 0.6.2.", "0.6.2"),
    ("v0.6.3-beta.1", "0.6.3-beta.1"), ("0.6.x", None), ("0.6.2.1", "0.6.2.1"),
])
def test_the_version_field_accepts_a_full_stop(field: str, version: str | None) -> None:
    """PR #558 review round 10: "0.6.2." read as no version number."""
    import re

    src = _script("issue_validator.yml", "validate-bug-report")
    pattern = re.search(r"const VERSION_RE = /(.+)/i;", src).group(1)
    m = re.search(pattern, field, re.I)
    assert (m.group(1) if m else None) == version


def test_the_daily_close_is_not_superseded_by_a_sweep() -> None:
    """PR #558 review round 10: one concurrency group let a :07/:37 sweep cancel
    the 11:00 run, the only one that may close."""
    group = _wf("validate_pr.yml")["concurrency"]["group"]
    assert "0 11 * * *" in group


def test_a_pr_with_too_many_references_is_left_alone() -> None:
    """PR #558 review round 10: every reference is one API call on every sweep; a
    body full of them could spend the repository's hourly budget."""
    body = _filled().replace("Closes #7", " ".join(f"#{n}" for n in range(100, 130)))
    out = _run("validate_pr.yml", "check-issue-link", [_pr(720, body, user={"login": "c", "type": "User"})])
    assert out["writes"] == []


# --- PR #558 review round 12 -------------------------------------------------------

def test_a_reopen_just_before_the_sweep_rereads_the_issue_is_kept() -> None:
    """A maintainer closed and reopened the issue after the sweep listed its events
    but before it re-read the issue: the fresh issue was open, the old event list
    showed no reopen, and the sweep closed it."""
    reopen = {"events": [
        {"event": "closed", "actor": {"login": "o"}, "created_at": "2026-12-10T11:59:00Z"},
        {"event": "reopened", "actor": {"login": "o"}, "created_at": "2026-12-10T11:59:30Z"},
    ]}
    out = _run(*GATE, [_issue(715, FREE_FORM_521, before_get=reopen)])
    assert out["writes"] == []


def test_an_issue_a_maintainer_cleared_with_fine_is_kept() -> None:
    """/fine removes the only label; the next sweep found an unlabelled template-less
    issue and closed it."""
    out = _run(*GATE, [_issue(716, FREE_FORM_521, comments=[
        {"body": "/fine", "user": {"login": "o", "type": "User"}, "author_association": "OWNER"},
        {"body": "Cleared by @o - issue marked as fine and queued for review."},
    ])])
    assert out["writes"] == []


def test_the_sweep_still_closes_an_issue_only_the_author_commented_on() -> None:
    out = _run(*GATE, [_issue(717, FREE_FORM_521, comments=[
        {"body": "any news?", "user": {"login": "contributor", "type": "User"},
         "author_association": "CONTRIBUTOR"},
    ])])
    assert out["items"]["717"]["state"] == "closed"


def test_a_pr_whose_template_was_completed_after_the_listing_is_not_closed() -> None:
    """The contributor restored the template after pulls.list returned; the old body
    closed the corrected PR."""
    out = _run("validate_pr.yml", "check-completeness",
               [_pr(640, FREE_FORM_559, after_list={"body": _filled()})])
    assert out["items"]["640"]["state"] == "open"
    assert out["writes"] == []


def test_a_failed_file_listing_leaves_the_pr_unchanged() -> None:
    """A 500 from listFiles dropped the localisation exemption, so a translation PR
    got "needs accepted issue" and a false closure warning."""
    out = _run("validate_pr.yml", "check-issue-link", [_pr(
        641, _filled().replace("Closes #7", "Closes nothing"),
        files=["custom_components/ha_washdata/translations/de.json"],
        fail={"listFiles": 500},
    )])
    assert out["writes"] == []
    assert out["failed"] and "641" in out["failed"]


def test_a_failed_issue_lookup_leaves_the_pr_unchanged() -> None:
    """A 503 on the only accepted issue was taken as "no issue": the PR got
    "needs accepted issue" and a false closure warning."""
    out = _run("validate_pr.yml", "check-issue-link", [
        {"number": 7, "body": "", "labels": ["accepted"], "fail": {"get": 503}},
        _pr(642, _filled(), files=["custom_components/ha_washdata/manager.py"]),
    ])
    assert out["writes"] == []
    assert out["failed"] and "642" in out["failed"]


def test_a_reference_that_is_not_an_issue_still_counts_as_none() -> None:
    out = _run("validate_pr.yml", "check-issue-link", [
        _pr(643, _filled().replace("Closes #7", "Closes #9999"),
            files=["custom_components/ha_washdata/manager.py"]),
    ])
    assert out["items"]["643"]["labels"] == ["needs accepted issue"]
    assert out["failed"] is None


# --- PR #558 review round 13 -------------------------------------------------------

def test_a_failed_comment_listing_changes_nothing() -> None:
    """The harness's `fail` hook covered listComments too late: a 503 there must
    reach the per-PR handler, not close the PR."""
    out = _run("validate_pr.yml", "check-completeness",
               [_pr(650, FREE_FORM_559, fail={"listComments": 503})])
    assert out["writes"] == []
    assert out["failed"] and "650" in out["failed"]


def test_the_closer_leaves_a_pr_with_too_many_references_alone() -> None:
    """The issue-link check skips a PR with over 20 references, so an old label
    stays; the closer then looked them all up, found the one real issue not
    accepted, and closed the PR."""
    refs = " ".join(f"#{n}" for n in range(100, 121))
    labelled = {"event": "labeled", "label": {"name": "needs accepted issue"},
                "created_at": "2026-12-04T12:00:00Z"}
    out = _run("validate_pr.yml", "close-stale", [
        {"number": 7, "body": "", "labels": []},
        _pr(651, _filled().replace("Closes #7", f"Closes #7 {refs}"),
            labels=["needs accepted issue"], events=[labelled]),
    ], payload={"schedule": "0 11 * * *"})
    assert out["items"]["651"]["state"] == "open"


# --- PR #558 review round 14 -------------------------------------------------------

def test_one_failing_issue_does_not_stop_the_sweep() -> None:
    """A 503 on one candidate ended the scheduled sweep: every later templateless
    issue waited six hours for the next run."""
    out = _run(*GATE, [_issue(720, FREE_FORM_521, fail={"listComments": 503}),
                       _issue(721, FREE_FORM_521)])
    assert out["items"]["721"]["state"] == "closed"
    assert out["items"]["720"]["state"] == "open"
    assert out["failed"] and "720" in out["failed"]


def test_a_failed_close_is_reported_and_the_sweep_goes_on() -> None:
    out = _run(*GATE, [_issue(722, FREE_FORM_521, fail={"update": 503}),
                       _issue(723, FREE_FORM_521)])
    assert out["items"]["723"]["state"] == "closed"
    assert out["items"]["722"]["state"] == "open"
    assert sum(MARKER in c for c in out["items"]["722"]["comments"]) == 1
    assert out["failed"] and "722" in out["failed"]


def test_a_label_that_cannot_be_removed_keeps_the_warning() -> None:
    """The harness ignored `fail` on writes, so the exempt-PR path that keeps the
    notice when the label cannot be removed was never exercised."""
    out = _run("validate_pr.yml", "check-issue-link", [_pr(
        660, _filled().replace("Closes #7", "Closes nothing"),
        files=["custom_components/ha_washdata/translations/de.json"],
        labels=["needs accepted issue"],
        comments=[{"body": "<!-- pr-validator-issue-link-bot --> needs an issue"}],
        fail={"removeLabel": 503},
    )])
    assert out["items"]["660"]["labels"] == ["needs accepted issue"]
    assert len(out["items"]["660"]["comments"]) == 1
    assert not [w for w in out["writes"] if w["op"] in ("removeLabel", "deleteComment")]
    assert out["failed"] and "660" in out["failed"]


def test_a_hook_on_an_unlisted_item_waits_for_its_own_listing() -> None:
    """Listing the PRs also ran an issue's `after_list`: the issue turned accepted
    though the listing never returned it, and the PR read it as accepted."""
    out = _run("validate_pr.yml", "check-issue-link", [
        {"number": 7, "body": "", "labels": [], "after_list": {"labels": ["accepted"]}},
        _pr(661, _filled(), files=["custom_components/ha_washdata/manager.py"]),
    ])
    assert out["items"]["661"]["labels"] == ["awaiting maintainer"]


# --- PR #558 review round 15 -------------------------------------------------------

def test_a_deleted_issue_reference_does_not_fail_the_check() -> None:
    """GitHub answers 410 for a deleted issue, permanently. The check failed the PR
    every day, and with it the closer that needs both checks."""
    out = _run("validate_pr.yml", "check-issue-link", [
        {"number": 7, "body": "", "labels": ["accepted"]},
        {"number": 8, "body": "", "fail": {"get": 410}},
        _pr(644, _filled().replace("Closes #7", "Closes #7, see #8"),
            files=["custom_components/ha_washdata/manager.py"]),
    ])
    assert out["failed"] is None
    assert out["items"]["644"]["labels"] == []


def test_the_closer_closes_a_stale_pr_whose_only_issue_was_deleted() -> None:
    labelled = {"event": "labeled", "label": {"name": "needs accepted issue"},
                "created_at": "2026-12-01T00:00:00Z"}
    out = _run("validate_pr.yml", "close-stale", [
        {"number": 8, "body": "", "fail": {"get": 410}},
        _pr(645, "Closes #8", labels=["needs accepted issue"], events=[labelled]),
    ], payload={"schedule": "0 11 * * *"})
    assert out["items"]["645"]["state"] == "closed"


# --- PR #558 review round 16 -------------------------------------------------------

def test_a_completed_pr_whose_label_cannot_be_removed_keeps_its_warning() -> None:
    """The label removal failed quietly and the warning went: the daily closer then
    closed the corrected PR on the label alone."""
    out = _run("validate_pr.yml", "check-completeness", [_pr(
        662, _filled(), labels=["needs description"],
        comments=[{"body": "<!-- pr-validator-completeness-bot --> please fill it in"}],
        fail={"removeLabel": 500},
    )])
    assert len(out["items"]["662"]["comments"]) == 1
    assert out["failed"] and "662" in out["failed"]


def test_an_accepted_pr_whose_label_cannot_be_removed_keeps_its_notice() -> None:
    out = _run("validate_pr.yml", "check-issue-link", [
        {"number": 7, "body": "", "labels": ["accepted"]},
        _pr(663, _filled(), files=["custom_components/ha_washdata/manager.py"],
            labels=["needs accepted issue"],
            comments=[{"body": "<!-- pr-validator-issue-link-bot --> needs an issue"}],
            fail={"removeLabel": 500}),
    ])
    assert len(out["items"]["663"]["comments"]) == 1
    assert out["failed"] and "663" in out["failed"]


def test_a_label_already_gone_still_clears_the_warning() -> None:
    out = _run("validate_pr.yml", "check-completeness", [_pr(
        664, _filled(), labels=["needs description"],
        comments=[{"body": "<!-- pr-validator-completeness-bot --> please fill it in"}],
        fail={"removeLabel": 404},
    )])
    assert out["items"]["664"]["comments"] == []
    assert out["failed"] is None


def test_a_maintainer_comment_just_before_the_reread_keeps_the_issue() -> None:
    """The comments were listed before the issue was read again: a maintainer's
    reply posted in between was not seen and the issue was closed."""
    owner_reply = {"comments": [
        {"body": "Looking into it.", "user": {"login": "o", "type": "User"},
         "author_association": "OWNER"},
    ]}
    out = _run(*GATE, [_issue(718, FREE_FORM_521, before_get=owner_reply)])
    assert out["writes"] == []


# --- PR #558 review round 17 -------------------------------------------------------

def test_a_check_failing_on_one_pr_still_lets_the_others_close() -> None:
    """r17 B29: a failure on one PR failed the whole check job, and close-stale,
    which needed it, was skipped for every stale PR. The checks now name the PRs
    they failed on and the closer skips only those."""
    close = _wf("validate_pr.yml")["jobs"]["close-stale"]
    assert "!cancelled()" in close["if"]
    for job in ("check-completeness", "check-issue-link"):
        assert f"needs.{job}.outputs.done == 'true'" in close["if"]
        env = close["steps"][0]["env"]
        assert f"needs.{job}.outputs.failed" in " ".join(env.values())
    labelled = {"event": "labeled", "label": {"name": "needs description"},
                "created_at": "2026-12-01T00:00:00Z"}
    out = _run("validate_pr.yml", "close-stale", [
        _pr(670, "", labels=["needs description"], events=[labelled]),
        _pr(671, "", labels=["needs description"], events=[labelled]),
    ], payload={"schedule": "0 11 * * *"},
       env={"COMPLETENESS_FAILED": "[670]", "ISSUE_LINK_FAILED": "[]"})
    assert out["items"]["670"]["state"] == "open"
    assert out["items"]["671"]["state"] == "closed"


def test_a_check_names_the_prs_it_failed_on() -> None:
    out = _run("validate_pr.yml", "check-completeness", [_pr(
        672, _filled(), labels=["needs description"],
        comments=[{"body": "<!-- pr-validator-completeness-bot --> please fill it in"}],
        fail={"removeLabel": 500},
    )])
    assert json.loads(out["outputs"]["failed"]) == [672]
    assert out["outputs"]["done"] == "true"


def test_a_trimmed_template_keeps_its_grace_period() -> None:
    """PR #558 review round 19: Description, Testing and one checklist line of the
    template kept, Type of Change and the two marked lines gone, closed at once."""
    body = (
        "Closes #<!-- must already have the `accepted` label -->\n\n## Description\n\n"
        "<!-- What problem does this solve, and how? -->\n\n## Testing\n\n"
        "- [ ] Manually verified\n\n## Checklist\n\n"
        "- [ ] No hardcoded UI strings - user-facing text is in `strings.json` / `translations/`\n"
    )
    out = _run("validate_pr.yml", "check-completeness", [_pr(603, body)])
    item = out["items"]["603"]
    assert item["state"] == "open" and item["labels"] == ["needs description"]


def test_a_link_removed_before_the_reread_is_not_restored() -> None:
    """PR #558 review round 19: the author cleared the body after the sweep listed
    it; the empty re-read fell back to the listed body and its link."""
    accepted = {"number": 7, "body": "", "labels": ["accepted"]}
    out = _run("validate_pr.yml", "check-issue-link", [
        accepted,
        _pr(612, _filled(), files=["custom_components/ha_washdata/manager.py"],
            before_get={"body": None}),
    ])
    assert out["items"]["612"]["labels"] == ["needs accepted issue"]


def test_a_notice_whose_label_was_lost_gets_the_label() -> None:
    """PR #558 review round 20: the notice was posted and addLabels failed (or the
    run was cancelled between them); every later sweep found the notice and never
    added the label close-stale selects by."""
    first = _run("validate_pr.yml", "check-completeness", [_pr(604, TEMPLATE)])
    notice = first["items"]["604"]["comments"][0]
    again = _run("validate_pr.yml", "check-completeness", [_pr(
        604, TEMPLATE, labels=[], comments=[{"body": notice}],
    )])
    assert again["items"]["604"]["labels"] == ["needs description"]


# --- PR #558 review round 32 (maintainer decision 2026-12-13) ----------------------

_LABELLED_DESC = {"event": "labeled", "label": {"name": "needs description"},
                  "created_at": "2026-12-01T00:00:00Z"}
_LABELLED_ISSUE = {"event": "labeled", "label": {"name": "needs accepted issue"},
                   "created_at": "2026-12-01T00:00:00Z"}


def test_the_closer_leaves_a_bot_pr_with_an_inherited_label_alone() -> None:
    """Both checks skip a bot PR without clearing a label an older workflow left,
    so the closer closed it on that label."""
    out = _run("validate_pr.yml", "close-stale", [
        _pr(680, "", user={"login": "renovate[bot]", "type": "Bot"},
            labels=["needs description"], events=[_LABELLED_DESC]),
    ], payload={"schedule": "0 11 * * *"})
    assert out["items"]["680"]["state"] == "open"


def test_the_closer_rechecks_the_template_before_closing() -> None:
    """The template was completed after the daily check: the label was still on,
    and the closer closed the completed PR."""
    out = _run("validate_pr.yml", "close-stale", [
        _pr(681, FREE_FORM_559, labels=["needs description"], events=[_LABELLED_DESC],
            before_get={"body": _filled()}),
    ], payload={"schedule": "0 11 * * *"})
    assert out["items"]["681"]["state"] == "open"


def test_the_closer_leaves_a_pr_that_now_links_an_unaccepted_issue() -> None:
    """An existing issue linked after the daily check waits for the maintainer, as
    the check decides; the closer read it as no issue and closed the PR."""
    out = _run("validate_pr.yml", "close-stale", [
        {"number": 7, "body": "", "labels": []},
        _pr(682, _filled(), labels=["needs accepted issue"], events=[_LABELLED_ISSUE]),
    ], payload={"schedule": "0 11 * * *"})
    assert out["items"]["682"]["state"] == "open"


@pytest.mark.parametrize("job,marker,pr", [
    ("check-completeness", "<!-- pr-validator-completeness-bot -->",
     lambda n: _pr(n, _filled().replace("- [x] Bug fix", "- [ ] Bug fix"))),
    ("check-issue-link", "<!-- pr-validator-issue-link-bot -->",
     lambda n: _pr(n, _filled().replace("Closes #7", "Closes nothing"),
                   files=["custom_components/ha_washdata/manager.py"])),
])
def test_two_runs_at_once_leave_one_notice(job, marker, pr) -> None:
    """A manual sweep during the daily run: both read no notice and both posted
    one. The later post finds the other and keeps only the older."""
    item = pr(683)
    item["after_comments"] = [{"body": f"{marker} the other run's notice"}]
    out = _run("validate_pr.yml", job, [item])
    notices = [c for c in out["items"]["683"]["comments"] if marker in c]
    assert notices == [f"{marker} the other run's notice"]


def test_a_completed_pr_loses_every_copy_of_its_notice() -> None:
    marker = "<!-- pr-validator-completeness-bot -->"
    out = _run("validate_pr.yml", "check-completeness", [_pr(
        684, _filled(), labels=["needs description"],
        comments=[{"body": f"{marker} one"}, {"body": f"{marker} two"}],
    )])
    assert out["items"]["684"]["comments"] == []


@pytest.mark.parametrize("event", ["issues", "schedule"])
def test_an_issue_noticed_by_two_runs_at_once_keeps_one_notice(event: str) -> None:
    """The opened-event run and a sweep both read no notice and both posted one;
    the issue is closed, so no later sweep removed the second (PR #558 review)."""
    issue = _issue(713, FREE_FORM_521)
    issue["after_comments"] = [{"body": f"{MARKER} the other run's notice"}]
    kw = {"event": "issues", "payload": _opened(issue)} if event == "issues" else {}
    out = _run(*GATE, [issue], **kw)
    notices = [c for c in out["items"]["713"]["comments"] if MARKER in c]
    assert notices == [f"{MARKER} the other run's notice"]
    assert out["items"]["713"]["state"] == "closed"
