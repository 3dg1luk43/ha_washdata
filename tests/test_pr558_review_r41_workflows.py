"""PR #558 review round 41: workflow findings (validate_pr.yml, issue_validator.yml)."""
from __future__ import annotations

import pytest

from tests.test_issue_validator_workflow import _run as _run_issue
from tests.test_issue_validator_workflow import _scenario
from tests.test_item_766_template_gates import _filled, _pr, _run, _wf

pytestmark = pytest.mark.skipif(
    __import__("shutil").which("node") is None, reason="node is needed to run the workflow scripts"
)

_OLD_DESC = {"event": "labeled", "label": {"name": "needs description"},
             "created_at": "2026-12-01T00:00:00Z"}
_OLD_ISSUE = {"event": "labeled", "label": {"name": "needs accepted issue"},
              "created_at": "2026-12-01T00:00:00Z"}
_DAILY = {"schedule": "0 11 * * *"}


def test_a_fenced_example_heading_restores_no_label() -> None:
    """r41 issue_validator.yml: a free-form issue quoting the bug form's heading in
    a code fence got the ``bug`` label, and the completeness check that follows."""
    body = (
        "The form did not load, so I paste what I saw:\n\n"
        "```\n### Describe the Bug\n\nthe panel is blank\n```\n"
    )
    res = _run_issue([_scenario("fenced", body)])["fenced"]
    assert res["restore"]["addedLabels"] == []


def test_the_shipped_testing_checkbox_keeps_the_grace_period() -> None:
    """r41 validate_pr.yml: Description and Testing kept with the template's own
    ``./run_tests.sh`` checkbox was closed at once as if no template was used."""
    body = (
        "## Description\nAdds a thing.\n\n## Testing\n\n"
        "- [x] `./run_tests.sh` passes\n- [ ] Tests added or updated\n"
    )
    out = _run("validate_pr.yml", "check-completeness", [_pr(650, body)])
    item = out["items"]["650"]
    assert item["state"] == "open" and item["labels"] == ["needs description"]


def _issue_link_item(number: int, body: str, **kw) -> dict:
    return _pr(number, body, labels=["needs accepted issue"],
               files=["custom_components/ha_washdata/manager.py"], **kw)


def test_an_explicit_link_is_checked_before_the_reference_cap() -> None:
    """r41 validate_pr.yml 418: ``Closes #7`` plus 20 incidental references left the
    accepted link unchecked and the warning on for good."""
    refs = " ".join(f"#{n}" for n in range(100, 120))
    body = _filled() + f"\n\nRelated: {refs}\n"
    items = [{"number": 7, "body": "", "labels": ["accepted"]}, _issue_link_item(651, body)]
    items += [_pr(n, "") for n in range(100, 120)]
    out = _run("validate_pr.yml", "check-issue-link", items)
    assert "needs accepted issue" not in out["items"]["651"]["labels"]
    assert out["failed"] is None


def test_a_confirmed_accepted_link_survives_a_failed_lookup() -> None:
    """r41 validate_pr.yml 439: #7 accepted, a later reference answering 503
    discarded it; the warning stayed and the closer skipped the PR."""
    body = _filled() + "\n\nSee also #8.\n"
    items = [
        {"number": 7, "body": "", "labels": ["accepted"]},
        {"number": 8, "body": "", "fail": {"get": 503}},
        _issue_link_item(652, body),
    ]
    out = _run("validate_pr.yml", "check-issue-link", items)
    assert "needs accepted issue" not in out["items"]["652"]["labels"]
    assert out["failed"] is None


def test_a_failed_lookup_before_the_accepted_one_does_not_hide_it() -> None:
    body = _filled().replace("Closes #7", "Closes #8, closes #7")
    items = [
        {"number": 7, "body": "", "labels": ["accepted"]},
        {"number": 8, "body": "", "fail": {"get": 503}},
        _issue_link_item(653, body),
    ]
    out = _run("validate_pr.yml", "check-issue-link", items)
    assert "needs accepted issue" not in out["items"]["653"]["labels"]


def test_the_closer_spends_its_budget_on_the_explicit_link_too() -> None:
    refs = " ".join(f"#{n}" for n in range(100, 125))
    body = _filled() + f"\n\nRelated: {refs}\n"
    items = [{"number": 7, "body": "", "labels": ["accepted"]},
             _issue_link_item(654, body, events=[_OLD_ISSUE])]
    items += [_pr(n, "") for n in range(100, 125)]
    out = _run("validate_pr.yml", "close-stale", items, payload=_DAILY)
    assert out["items"]["654"]["state"] == "open"
    assert "needs accepted issue" not in out["items"]["654"]["labels"]


def test_a_description_filled_in_while_the_closer_reads_events_is_not_closed() -> None:
    """r41 validate_pr.yml 777: the closer judged the body it read before its
    second event lookup; the template completed meanwhile was closed."""
    from tests.test_item_766_template_gates import TEMPLATE

    out = _run("validate_pr.yml", "close-stale", [
        _pr(655, TEMPLATE, labels=["needs description"], events=[_OLD_DESC],
            after_events={"body": _filled()}, after_events_at=2),
    ], payload=_DAILY)
    assert out["items"]["655"]["state"] == "open"


def test_a_warning_removed_while_the_closer_reads_events_is_not_closed() -> None:
    from tests.test_item_766_template_gates import TEMPLATE

    out = _run("validate_pr.yml", "close-stale", [
        _pr(656, TEMPLATE, labels=["needs description"], events=[_OLD_DESC],
            after_events={"labels": []}, after_events_at=2),
    ], payload=_DAILY)
    assert out["items"]["656"]["state"] == "open"


def test_a_body_changed_during_the_issue_lookup_defers_the_close() -> None:
    """r41 validate_pr.yml 799: the issue-link rule closed on the body it checked
    although the contributor changed it while the linked issues were read."""
    body = _filled().replace("Closes #7", "Closes #9")
    out = _run("validate_pr.yml", "close-stale", [
        {"number": 7, "body": "", "labels": ["accepted"]},
        # #9 is a PR, not an issue: on the body the closer read, nothing is linked.
        _pr(9, "", after_read={"number": 657, "set": {"body": _filled()}}),
        _issue_link_item(657, body, events=[_OLD_ISSUE]),
    ], payload=_DAILY)
    assert out["items"]["657"]["state"] == "open"


def test_a_single_pr_check_does_not_cancel_the_sweep() -> None:
    """r41 validate_pr.yml 36: a manual check of one PR shared the sweep's
    concurrency group and cancelled it."""
    group = _wf("validate_pr.yml")["concurrency"]["group"]
    assert "inputs.pr" in group
