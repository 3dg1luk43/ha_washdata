"""PR #558 review round 43: workflow findings (validate_pr.yml, issue_validator.yml,
auto_assign_issues.yml, the workflow script harness)."""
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
CODE = ["custom_components/ha_washdata/manager.py"]
DAILY = {"schedule": "0 11 * * *"}
OLD_ISSUE = {"event": "labeled", "label": {"name": "needs accepted issue"},
             "created_at": "2026-12-01T00:00:00Z"}


def _unlinked(number: int, **kw) -> dict:
    return _pr(number, _filled().replace("Closes #7", "Closes nothing"),
               labels=["needs accepted issue"], files=CODE, events=[OLD_ISSUE], **kw)


# --- validate_pr.yml -------------------------------------------------------------


@pytest.mark.parametrize("box", ["- [x] Manually verified", "- [ ] Tests added or updated"])
def test_every_shipped_testing_checkbox_is_the_template(box) -> None:
    """Inline r43: Description and Testing kept with ``Manually verified`` (or
    ``Tests added or updated``) were closed at once as "no template"; only the
    ``./run_tests.sh`` box counted."""
    body = (
        "## Description\n\nAdds a dryer countdown fix for heater pauses.\n\n"
        f"## Testing\n\n{box}\n"
    )
    item = _run(PR, "check-completeness", [_pr(671, body)])["items"]["671"]
    assert item["state"] == "open" and item["labels"] == ["needs description"]


def test_a_generic_testing_heading_alone_is_still_no_template() -> None:
    body = "## Description\n\nAdds a dryer countdown fix.\n\n## Testing\n\nRan it on my washer.\n"
    item = _run(PR, "check-completeness", [_pr(672, body)])["items"]["672"]
    assert item["state"] == "closed"



OLD_DESC = {"event": "labeled", "label": {"name": "needs description"},
            "created_at": "2026-12-01T00:00:00Z"}
LAST_EVENTS_READ = 3  # the label-time check right before the close


def test_a_description_completed_during_the_last_label_check_is_not_closed() -> None:
    """r43 validate_pr 917: the template completed while the closer read the
    label's events for the last time; it judged the PR read before that and closed."""
    from tests.test_item_766_template_gates import FREE_FORM_559  # noqa: PLC0415

    out = _run(PR, "close-stale", [
        _pr(690, FREE_FORM_559, labels=["needs description"], events=[OLD_DESC],
            after_events={"body": _filled()}, after_events_at=LAST_EVENTS_READ),
    ], payload=DAILY)
    assert out["items"]["690"]["state"] == "open"


def test_a_push_during_the_last_label_check_defers_the_close() -> None:
    out = _run(PR, "close-stale", [
        _unlinked(691, after_events={"head_sha": "pushed"}, after_events_at=LAST_EVENTS_READ),
    ], payload=DAILY)
    assert out["items"]["691"]["state"] == "open"

# --- the workflow script harness ---------------------------------------------------


def test_the_harness_keeps_the_fixture_revisions() -> None:
    """r43 harness 58: a fixture's ``head_sha`` was dropped, so a hook setting the
    same revision looked like a push and the close was skipped."""
    out = _run(PR, "close-stale", [_unlinked(680, head_sha="abc", base_sha="b1",
                                            after_files={"head_sha": "abc"})], payload=DAILY)
    assert out["items"]["680"]["state"] == "closed"


# --- issue_validator.yml and auto_assign_issues.yml: what counts as a heading -------

BUG_HEADINGS = (
    "### Describe the Bug\n\nIt splits.\n\n### WashData Integration Version\n\n0.6.2\n\n"
    "### Logs / Error Evidence\n\nnone\n"
)
# Not a fence opener: a backtick opener's info string may not hold a backtick (CommonMark).
FALSE_OPENER = "```sh` is what I ran\n\n" + BUG_HEADINGS
COMMENTED = "Please help.\n\n<!--\n### Describe the Bug\n-->\n"


def test_a_false_fence_opener_keeps_the_headings_for_restoration() -> None:
    """r43 issue_validator 480: a first line of three backticks, ``sh`` and a backtick
    hid every heading after it, so the bug label was not restored."""
    res = _run_issue([_scenario("false_opener", FALSE_OPENER)])["false_opener"]
    assert res["restore"]["addedLabels"] == ["bug"]


def test_a_false_fence_opener_does_not_close_the_issue() -> None:
    """r43 issue_validator 107: the same report was closed as templateless."""
    issue = _issue(750, FALSE_OPENER)
    out = _run(*GATE, [issue], event="issues", payload=_opened(issue))
    assert out["items"]["750"]["state"] == "open"


def test_a_false_fence_opener_is_still_assigned() -> None:
    """r43 auto_assign 62."""
    issue = _issue(751, FALSE_OPENER)
    out = _run("auto_assign_issues.yml", "assign", [issue], event="issues", payload=_opened(issue))
    assert [w for w in out["writes"] if w["op"] == "addAssignees"]


def test_a_real_fence_still_hides_its_headings() -> None:
    body = "```sh\n### Describe the Bug\n```\n\nPlease help.\n"
    res = _run_issue([_scenario("real_fence", body)])["real_fence"]
    assert res["restore"]["addedLabels"] == []


def test_a_heading_in_an_html_comment_is_not_restored() -> None:
    """r43 issue_validator 493: ``### Describe the Bug`` only inside a multi-line HTML
    comment restored the bug label and its completeness check asked for bug fields."""
    res = _run_issue([_scenario("commented", COMMENTED)])["commented"]
    assert res["restore"]["addedLabels"] == []


def test_a_heading_in_an_html_comment_does_not_keep_the_issue_open() -> None:
    issue = _issue(752, COMMENTED)
    out = _run(*GATE, [issue], event="issues", payload=_opened(issue))
    assert out["items"]["752"]["state"] == "closed"


def test_a_heading_in_an_html_comment_is_not_assigned() -> None:
    issue = _issue(753, COMMENTED)
    out = _run("auto_assign_issues.yml", "assign", [issue], event="issues", payload=_opened(issue))
    assert not [w for w in out["writes"] if w["op"] == "addAssignees"]


def test_a_visible_heading_after_a_comment_still_counts() -> None:
    body = "<!-- a note -->\n### Describe the Bug\n\nIt splits.\n"
    res = _run_issue([_scenario("visible", body)])["visible"]
    assert res["restore"]["addedLabels"] == ["bug"]


# --- issue_validator.yml: the notice when the issue is kept after all ---------------

REOPEN = {"events": [
    {"event": "closed", "actor": {"login": "contributor"}, "created_at": "2026-12-10T12:00:00Z"},
    {"event": "reopened", "actor": {"login": "o"}, "created_at": "2026-12-10T12:00:00Z"},
]}


def _notices(item: dict) -> list[str]:
    return [c for c in item["comments"] if MARKER in c]


@pytest.mark.parametrize("late", [{"labels": ["triaged"]}, REOPEN], ids=["triaged", "reopened"])
def test_a_late_keep_decision_withdraws_the_notice(late) -> None:
    """r43 issue_validator 313: a maintainer labelled or reopened the issue after the
    sweep posted its notice; the issue stayed open but the notice still told the
    contributor to open a new one."""
    item = _run(*GATE, [_issue(760, FREE_FORM_521, after_notice=late)])["items"]["760"]
    assert item["state"] == "open"
    assert _notices(item) == []


def test_a_failed_duplicate_cleanup_still_closes() -> None:
    """r43 issue_validator 259/262: the notice posted, then listing comments for the
    duplicate cleanup failed; the close was skipped and the notice sat on an open
    issue."""
    issue = _issue(761, FREE_FORM_521, after_notice={"fail": {"listComments": 503}})
    out = _run(*GATE, [issue], event="issues", payload=_opened(issue))
    item = out["items"]["761"]
    assert item["state"] == "closed" and len(_notices(item)) == 1


def test_a_failed_duplicate_cleanup_still_sees_a_restored_form() -> None:
    issue = _issue(762, FREE_FORM_521,
                   after_notice={"fail": {"listComments": 503}, "body": BUG_HEADINGS})
    out = _run(*GATE, [issue], event="issues", payload=_opened(issue))
    item = out["items"]["762"]
    assert item["state"] == "open" and _notices(item) == []
