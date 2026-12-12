"""PR #558 review: the box's error check read a repeated DST hour as the earlier
instant, so lines logged after a ``--since`` in that hour were dropped."""
from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "devtools" / "testbox" / "hactl.py"
_spec = importlib.util.spec_from_file_location("wd_hactl", _PATH)
hactl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hactl)


def test_a_line_in_the_repeated_hour_is_not_dropped() -> None:
    # Prague 2026-10-25: 02:00-03:00 happens twice (00:00-01:00 and 01:00-02:00 UTC).
    since = hactl._parse_since("2026-10-25T01:00:00+00:00")  # noqa: SLF001
    stamp = hactl._log_stamp("2026-10-25 02:15:00.000 ERROR x")  # noqa: SLF001
    assert stamp is not None and since is not None and stamp >= since


def test_an_ordinary_line_is_unchanged() -> None:
    stamp = hactl._log_stamp("2026-12-07 14:00:00.000 ERROR x")  # noqa: SLF001
    assert stamp is not None and stamp.utcoffset().total_seconds() == 3600
