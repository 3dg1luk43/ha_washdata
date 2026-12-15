"""PR #558 review round 44: workflow findings (validate_pr.yml, issue_validator.yml,
auto_assign_issues.yml)."""
from __future__ import annotations

import pytest

from tests.test_issue_validator_workflow import _run as _run_issue
from tests.test_issue_validator_workflow import _scenario
from tests.test_item_766_template_gates import (
    FREE_FORM_521,
    GATE,
    MARKER,
    _filled,
    _issue,
    _opened,
    _pr,
    _run,
)

pytestmark = pytest.mark.skipif(
    __import__("shutil").which("node") is None, reason="node is needed to run the workflow scripts"
)

PR = "validate_pr.yml"
DAILY = {"schedule": "0 11 * * *"}
OLD_DESC = {"event": "labeled", "label": {"name": "needs description"},
            "created_at": "2026-12-01T00:00:00Z"}
NEW_DESC = {"event": "labeled", "label": {"name": "needs description"},
            "created_at": "2099-01-01T00:00:00Z"}
CAUTION = (
    "> [!CAUTION]\n"
    "> **Do not open this PR unless your linked issue already carries the `accepted` label.**\n>\n"
    "> WashData does not accept unsolicited code.\n\n"
)


# --- validate_pr.yml ----------------------------------------------------------------


def test_the_kept_caution_is_the_template() -> None:
    """Inline r44: the caution kept with a filled Description and Testing, the rest
    removed, was closed at once as "no template" instead of getting the grace."""
    body = (CAUTION + "## Description\n\nAdds a dryer countdown fix for heater pauses.\n\n"
            "## Testing\n\nRan it on HA 2026.12.\n")
    item = _run(PR, "check-completeness", [_pr(700, body)])["items"]["700"]
    assert item["state"] == "open" and item["labels"] == ["needs description"]


def test_a_template_restored_while_the_comments_are_read_is_not_closed() -> None:
    """r44 validate_pr 121: the author pasted the template back while the bot read
    the PR's comments; it closed the corrected PR."""
    body = "Fixes the dryer countdown.\n"
    item = _run(PR, "check-completeness",
                [_pr(701, body, after_comments_set={"body": _filled()})])["items"]["701"]
    assert item["state"] == "open"


def test_a_free_form_pr_is_still_closed_at_once() -> None:
    item = _run(PR, "check-completeness", [_pr(702, "Fixes the dryer countdown.\n")])["items"]["702"]
    assert item["state"] == "closed"


def test_a_warning_reapplied_after_the_last_label_check_is_not_closed() -> None:
    """r44 validate_pr 884: the label removed and applied again after the last
    label-time read, during the final PR read; the closer used the old time."""
    from tests.test_item_766_template_gates import FREE_FORM_559  # noqa: PLC0415

    out = _run(PR, "close-stale", [
        _pr(703, FREE_FORM_559, labels=["needs description"], events=[OLD_DESC],
            after_events={"events": [OLD_DESC, NEW_DESC]}, after_events_at=3),
    ], payload=DAILY)
    assert out["items"]["703"]["state"] == "open"


# --- issue_validator.yml: a notice from an attempt that never closed -----------------

BUG_HEADINGS = (
    "### Describe the Bug\n\nIt splits.\n\n### WashData Integration Version\n\n0.6.2\n\n"
    "### Logs / Error Evidence\n\nnone\n"
)
NOTICE = {"body": f"{MARKER}\nopened without a template", "created_at": "2026-12-09T09:00:00Z"}


def _notices(item: dict) -> list[str]:
    return [c for c in item["comments"] if MARKER in c]


def test_a_retry_that_keeps_the_issue_withdraws_the_old_notice() -> None:
    """r44 issue_validator 291: the sweep posted a notice, a read failed before the
    close, the author restored the form; the next sweep kept the issue open but
    left the notice telling them to open a new one."""
    out = _run(*GATE, [_issue(704, BUG_HEADINGS, comments=[dict(NOTICE)])])
    item = out["items"]["704"]
    assert item["state"] == "open" and _notices(item) == []


def test_a_notice_followed_by_a_close_stays() -> None:
    closed = {"event": "closed", "actor": {"login": "github-actions[bot]"},
              "created_at": "2026-12-09T09:05:00Z"}
    out = _run(*GATE, [_issue(705, BUG_HEADINGS, comments=[dict(NOTICE)], events=[closed])])
    item = out["items"]["705"]
    assert item["state"] == "open" and len(_notices(item)) == 1


# --- one-line HTML comment openers -------------------------------------------------

SHORT_COMMENT = "<!-->\n" + BUG_HEADINGS


def test_a_one_line_comment_opener_keeps_the_headings_for_restoration() -> None:
    """r44 issue_validator 122: ``<!-->`` ends its HTML block on its own line
    (the line holds ``-->``); the filter looked only after ``<!--`` and hid every
    heading below."""
    res = _run_issue([_scenario("short_comment", SHORT_COMMENT)])["short_comment"]
    assert res["restore"]["addedLabels"] == ["bug"]


def test_a_one_line_comment_opener_does_not_close_the_issue() -> None:
    issue = _issue(706, SHORT_COMMENT)
    out = _run(*GATE, [issue], event="issues", payload=_opened(issue))
    assert out["items"]["706"]["state"] == "open"


def test_a_one_line_comment_opener_is_still_assigned() -> None:
    """r44 auto_assign 77."""
    issue = _issue(707, SHORT_COMMENT)
    out = _run("auto_assign_issues.yml", "assign", [issue], event="issues", payload=_opened(issue))
    assert [w for w in out["writes"] if w["op"] == "addAssignees"]


def test_a_still_templateless_issue_keeps_its_close() -> None:
    out = _run(*GATE, [_issue(708, FREE_FORM_521)])
    assert out["items"]["708"]["state"] == "closed"
