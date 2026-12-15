"""PR #558 review round 40, the two workflow findings deferred to the maintainer
and fixed at their request (validate_pr.yml 514, issue_validator.yml 264)."""
from __future__ import annotations

import pytest

from tests.test_item_766_template_gates import FREE_FORM_521, GATE, MARKER, _filled, _issue, _pr, _run

pytestmark = pytest.mark.skipif(
    __import__("shutil").which("node") is None, reason="node is needed to run the workflow scripts"
)


def test_a_duplicate_approval_ping_is_cleaned_up_on_the_next_run() -> None:
    """validate_pr.yml 514: two runs each pinged the linked issue and deleting the
    second copy failed; every later run saw a ping, skipped the cleanup, and both
    stayed on the issue for good."""
    ping = "<!-- washdata-pending-approval-ping:pr-660 -->\nwaiting for your approval"
    issue = {"number": 9, "body": "", "labels": [],
             "comments": [{"body": ping}, {"body": ping}]}
    body = _filled().replace("Closes #7", "Closes #9")
    pr = _pr(660, body, files=["custom_components/ha_washdata/manager.py"])
    out = _run("validate_pr.yml", "check-issue-link", [issue, pr])
    assert out["items"]["9"]["comments"] == [ping]
    assert out["failed"] is None


def test_a_single_approval_ping_is_left_alone() -> None:
    ping = "<!-- washdata-pending-approval-ping:pr-661 -->\nwaiting for your approval"
    issue = {"number": 9, "body": "", "labels": [], "comments": [{"body": ping}]}
    body = _filled().replace("Closes #7", "Closes #9")
    pr = _pr(661, body, files=["custom_components/ha_washdata/manager.py"])
    out = _run("validate_pr.yml", "check-issue-link", [issue, pr])
    assert out["items"]["9"]["comments"] == [ping]
    assert not [w for w in out["writes"] if w.get("number") == 9 and w["op"] == "deleteComment"]


def test_an_author_reopen_during_the_sweep_keeps_the_issue() -> None:
    """issue_validator.yml 264: noticed, then closed and reopened by its author while
    the sweep ran; only the first event read looked for a close after the notice,
    so the sweep closed it again."""
    notice = {"body": f"{MARKER} notice", "created_at": "2026-12-09T09:00:00Z"}
    reopen = {"events": [
        {"event": "closed", "actor": {"login": "contributor"}, "created_at": "2026-12-10T12:00:00Z"},
        {"event": "reopened", "actor": {"login": "contributor"}, "created_at": "2026-12-10T12:01:00Z"},
    ]}
    issue = _issue(740, FREE_FORM_521, comments=[notice], after_events=reopen)
    out = _run(*GATE, [issue])
    assert out["items"]["740"]["state"] == "open"


def test_a_noticed_issue_with_no_later_close_is_still_closed() -> None:
    notice = {"body": f"{MARKER} notice", "created_at": "2026-12-09T09:00:00Z"}
    out = _run(*GATE, [_issue(741, FREE_FORM_521, comments=[notice])])
    assert out["items"]["741"]["state"] == "closed"
