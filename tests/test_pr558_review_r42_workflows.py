"""PR #558 review round 42: workflow findings (validate_pr.yml, issue_validator.yml,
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
    _wf,
)

pytestmark = pytest.mark.skipif(
    __import__("shutil").which("node") is None, reason="node is needed to run the workflow scripts"
)

PR = "validate_pr.yml"
LINK_MARKER = "<!-- pr-validator-issue-link-bot -->"
CODE = ["custom_components/ha_washdata/manager.py"]
DAILY = {"schedule": "0 11 * * *"}
OLD_ISSUE = {"event": "labeled", "label": {"name": "needs accepted issue"},
             "created_at": "2026-12-01T00:00:00Z"}
NEW_ISSUE = {"event": "labeled", "label": {"name": "needs accepted issue"},
             "created_at": "2026-12-15T00:00:00Z"}


def _unlinked(number: int, **kw) -> dict:
    return _pr(number, _filled().replace("Closes #7", "Closes nothing"),
               labels=["needs accepted issue"], files=CODE, events=[OLD_ISSUE], **kw)


# --- validate_pr.yml -------------------------------------------------------------

def test_the_kept_notes_prompt_is_the_template() -> None:
    """Inline r42: a Description plus the Notes section with its shipped prompt was
    closed at once as "no template" instead of getting the five-day warning."""
    body = (
        "## Description\n\nAdds a dryer countdown fix for heater pauses.\n\n"
        "## Notes for reviewers\n\n"
        "<!-- Anything else worth knowing. Screenshots welcome for UI changes. -->\n"
    )
    item = _run(PR, "check-completeness", [_pr(670, body)])["items"]["670"]
    assert item["state"] == "open" and item["labels"] == ["needs description"]


def test_a_warning_reapplied_during_the_lookups_is_not_closed() -> None:
    """r42 validate_pr 797: the label removed and applied again while the files and
    issues were read; the closer closed on the old warning's age."""
    out = _run(PR, "close-stale", [_unlinked(671, after_files={"events": [OLD_ISSUE, NEW_ISSUE]})],
               payload=DAILY)
    assert out["items"]["671"]["state"] == "open"


def test_an_unlinked_pr_past_its_grace_is_still_closed() -> None:
    out = _run(PR, "close-stale", [_unlinked(672)], payload=DAILY)
    assert out["items"]["672"]["state"] == "closed"


def test_a_diff_pushed_during_the_file_check_defers_the_close() -> None:
    """r42 validate_pr 884: a translation-only push after the file listing; the PR
    was closed for not linking an issue."""
    out = _run(PR, "close-stale", [_unlinked(673, after_files={"head_sha": "pushed"})],
               payload=DAILY)
    assert out["items"]["673"]["state"] == "open"


def _late_accept(number: int, notices: int, **kw) -> list[dict]:
    notice = {"body": f"{LINK_MARKER}\nnot yet accepted"}
    return [
        {"number": 7, "body": "", "labels": ["accepted"]},
        _pr(number, _filled(), labels=["needs accepted issue"], files=CODE,
            events=[OLD_ISSUE], comments=[dict(notice) for _ in range(notices)], **kw),
    ]


def test_late_acceptance_clears_every_notice() -> None:
    """r42 validate_pr 850: two notices from overlapping runs; the closer deleted
    only the first, so the PR still said its issue was not accepted."""
    out = _run(PR, "close-stale", _late_accept(674, 2), payload=DAILY)
    item = out["items"]["674"]
    assert item["state"] == "open" and "needs accepted issue" not in item["labels"]
    assert item["comments"] == []


def test_late_acceptance_keeps_the_notice_when_the_label_stays() -> None:
    """r42 validate_pr 844: removeLabel answered 503, the error was swallowed and the
    notice deleted; the PR kept the warning label with no notice explaining it."""
    out = _run(PR, "close-stale", _late_accept(675, 1, fail={"removeLabel": 503}), payload=DAILY)
    item = out["items"]["675"]
    assert item["state"] == "open"
    assert len(item["comments"]) == 1 and LINK_MARKER in item["comments"][0]


def test_a_single_pr_close_dispatch_stays_out_of_the_daily_group() -> None:
    """r42 validate_pr 38: pr=17 with close=true took the daily group and could
    cancel the daily run, then checked only #17 and skipped the closer."""
    group = _wf(PR)["concurrency"]["group"]
    assert "github.event.inputs.close == 'true' && github.event.inputs.pr == ''" in group


# --- issue_validator.yml: label restoration --------------------------------------

BUG_HEADINGS = (
    "### Describe the Bug\n\nIt splits.\n\n### WashData Integration Version\n\n0.6.2\n\n"
    "### Logs / Error Evidence\n\nnone\n"
)


def test_a_crlf_body_keeps_its_headings_after_a_fence() -> None:
    """r42 issue_validator 450: with CRLF line endings the closing fence was never
    recognised and every heading after it was dropped."""
    body = ("Steps:\n```\nlog line\n```\n\n" + BUG_HEADINGS).replace("\n", "\r\n")
    res = _run_issue([_scenario("crlf", body)])["crlf"]
    assert res["restore"]["addedLabels"] == ["bug"]


def test_a_mixed_fence_line_does_not_close_the_fence() -> None:
    """r42 issue_validator 453: ``~~~`` followed by a backtick ended a tilde fence;
    Markdown keeps it open, so the heading after it is still code."""
    body = "~~~\nexample\n~~~`\n### Describe the Bug\n\nquoted\n"
    res = _run_issue([_scenario("mixed", body)])["mixed"]
    assert res["restore"]["addedLabels"] == []


# --- issue_validator.yml: the close gate, and auto_assign_issues.yml -------------

FENCED_ONLY = "Here is what I tried:\n\n```\n### No Device Data Needed\n```\n\nPlease help.\n"


def test_a_fenced_form_heading_does_not_keep_the_issue_open() -> None:
    """r42 auto_assign 61 / issue_validator 103: a free-form issue quoting a form
    heading in a code fence was kept open (and assigned) though label restoration
    ignores the fence, so it was never validated."""
    issue = _issue(742, FENCED_ONLY)
    out = _run(*GATE, [issue], event="issues", payload=_opened(issue))
    assert out["items"]["742"]["state"] == "closed"


def test_a_fenced_form_heading_is_not_assigned() -> None:
    issue = _issue(743, FENCED_ONLY)
    out = _run("auto_assign_issues.yml", "assign", [issue], event="issues", payload=_opened(issue))
    assert not [w for w in out["writes"] if w["op"] == "addAssignees"]


def test_a_real_form_heading_is_still_assigned() -> None:
    issue = _issue(744, "### Describe the Bug\r\n\r\nIt splits.\r\n")
    out = _run("auto_assign_issues.yml", "assign", [issue], event="issues", payload=_opened(issue))
    assert [w for w in out["writes"] if w["op"] == "addAssignees"]


def test_a_restored_form_withdraws_the_notice() -> None:
    """r42 issue_validator 287: the author restored the form after the notice was
    posted; the issue stayed open but the notice still told them to open a new one."""
    issue = _issue(745, FREE_FORM_521, after_notice={"body": BUG_HEADINGS})
    out = _run(*GATE, [issue], event="issues", payload=_opened(issue))
    item = out["items"]["745"]
    assert item["state"] == "open"
    assert not [c for c in item["comments"] if MARKER in c]


def test_a_still_templateless_issue_keeps_its_notice() -> None:
    issue = _issue(746, FREE_FORM_521)
    out = _run(*GATE, [issue], event="issues", payload=_opened(issue))
    item = out["items"]["746"]
    assert item["state"] == "closed"
    assert [c for c in item["comments"] if MARKER in c]


def test_the_fence_helper_is_one_rule_everywhere() -> None:
    """The close gate, the assigner and the label restoration read fences alike."""
    import re
    import textwrap
    from pathlib import Path

    wf = Path(__file__).resolve().parent.parent / ".github" / "workflows"
    copies = []
    for name in ("issue_validator.yml", "auto_assign_issues.yml"):
        text = (wf / name).read_text(encoding="utf-8")
        for m in re.finditer(r"^([ ]*)const withoutFences = text => \{\n.*?^\1\};", text, re.S | re.M):
            copies.append(textwrap.dedent(m.group(0)))
    assert len(copies) == 3
    assert len(set(copies)) == 1
