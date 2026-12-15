"""PR #558 review round 40: workflow findings (validate_pr.yml, issue_validator.yml)."""
from __future__ import annotations

import pytest

from tests.test_item_766_template_gates import _pr, _run

pytestmark = pytest.mark.skipif(
    __import__("shutil").which("node") is None, reason="node is needed to run the workflow scripts"
)


def test_three_kept_template_headings_get_the_grace_period() -> None:
    """r40 validate_pr.yml: Description, Testing and Checklist kept with the
    prompts and Type of Change removed: no TEMPLATE_MARKS line survived, so the
    PR was closed at once as if the template had never been used."""
    body = (
        "## Description\nAdds a thing.\n\n## Testing\nRan it on HA 2026.12.\n\n"
        "## Checklist\n- [x] Tests pass\n"
    )
    out = _run("validate_pr.yml", "check-completeness", [_pr(640, body)])
    item = out["items"]["640"]
    assert item["state"] == "open" and item["labels"] == ["needs description"]


_OLD_DESC = {"event": "labeled", "label": {"name": "needs description"},
             "created_at": "2026-12-01T00:00:00Z"}
_OLD_ISSUE = {"event": "labeled", "label": {"name": "needs accepted issue"},
              "created_at": "2026-12-01T00:00:00Z"}


def test_a_warning_label_applied_again_meanwhile_gets_its_own_grace() -> None:
    """r40 validate_pr.yml: the closer read the label's time, then confirmed the
    label on a fresh read; the label had been removed and applied again in between,
    so the new warning was closed on the old warning's grace."""
    from tests.test_item_766_template_gates import FREE_FORM_559

    again = {"event": "labeled", "label": {"name": "needs description"},
             "created_at": "2099-01-01T00:00:00Z"}
    out = _run("validate_pr.yml", "close-stale", [
        _pr(641, FREE_FORM_559, labels=["needs description"], events=[_OLD_DESC],
            before_get={"events": [_OLD_DESC, again]}),
    ], payload={"schedule": "0 11 * * *"})
    assert out["items"]["641"]["state"] == "open"


def test_an_accepted_issue_linked_during_the_file_listing_keeps_the_pr_open() -> None:
    """r40 validate_pr.yml 772: the closer judged the body it read before the
    file listing; the accepted issue linked while that call ran was not seen."""
    from tests.test_item_766_template_gates import _filled

    out = _run("validate_pr.yml", "close-stale", [
        {"number": 7, "body": "", "labels": ["accepted"]},
        _pr(642, _filled().replace("Closes #7", "Closes #"), labels=["needs accepted issue"],
            events=[_OLD_ISSUE], files=["custom_components/ha_washdata/manager.py"],
            after_files={"body": _filled()}),
    ], payload={"schedule": "0 11 * * *"})
    assert out["items"]["642"]["state"] == "open"
