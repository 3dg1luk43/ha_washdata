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


async def test_missing_zone_data_is_a_clear_error(tmp_path, monkeypatch, capsys) -> None:
    """r37: a host without zone data (no system tzdata, no Python ``tzdata``) raised
    ZoneInfoNotFoundError at the first stamped line; the check then said only that
    the log could not be read."""
    import argparse
    from zoneinfo import ZoneInfoNotFoundError

    log = tmp_path / "home-assistant.log"
    log.write_text("2026-12-07 14:00:00.000 ERROR x\n")
    monkeypatch.setattr(hactl, "LOG_FILE", log)

    def _no_zone(_key):  # noqa: ANN001
        raise ZoneInfoNotFoundError("No time zone found with key Europe/Prague")

    monkeypatch.setattr(hactl, "ZoneInfo", _no_zone)
    args = argparse.Namespace(since="2026-12-07T13:00:00Z", strict=False)
    assert await hactl.cmd_errors(args) == 2
    assert "tzdata" in capsys.readouterr().err
