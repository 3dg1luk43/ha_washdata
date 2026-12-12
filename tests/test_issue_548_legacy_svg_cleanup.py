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
"""#548 / GHSA-6c4x-j74c-7523: the 0.4.x SVG charts are removed from ``www/``.

WashData 0.4.x wrote profile and feedback charts into ``<config>/www/ha_washdata``,
which Home Assistant serves at ``/local/`` without a login; 0.5.0 stopped writing
them but left them there. Setup now deletes those generated files, and only them.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from custom_components.ha_washdata.frontend import remove_legacy_svgs

LEGACY = [
    "feedback/comparison_f966709ed57f.svg",
    "preview/preview_abc123.svg",
    "profiles/cleanup_eco.svg",
    "profiles/profile_auto_wash.svg",
]


def _tree(root: Path, files: list[str]) -> Path:
    base = root / "www" / "ha_washdata"
    for rel in files:
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("<svg/>")
    return base


def test_the_old_charts_and_their_folders_are_removed(tmp_path: Path) -> None:
    base = _tree(tmp_path, LEGACY)
    assert remove_legacy_svgs(str(tmp_path)) == 4
    assert not base.exists()
    assert (tmp_path / "www").is_dir()  # www itself is the user's


def test_a_users_own_files_are_kept(tmp_path: Path) -> None:
    base = _tree(tmp_path, [*LEGACY, "profiles/my_notes.txt", "feedback/comparison.png", "mine.svg"])
    assert remove_legacy_svgs(str(tmp_path)) == 4
    assert (base / "profiles" / "my_notes.txt").exists()
    assert (base / "feedback" / "comparison.png").exists()
    assert (base / "mine.svg").exists()
    assert not (base / "preview").exists()


def test_links_are_not_followed(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "profile_keep.svg").write_text("<svg/>")
    base = tmp_path / "www" / "ha_washdata"
    base.mkdir(parents=True)
    os.symlink(outside, base / "profiles")
    assert remove_legacy_svgs(str(tmp_path)) == 0
    assert (outside / "profile_keep.svg").exists()


def test_nothing_there_is_fine(tmp_path: Path) -> None:
    assert remove_legacy_svgs(str(tmp_path)) == 0
    assert remove_legacy_svgs(str(tmp_path / "missing")) == 0


async def test_setup_removes_them(hass: Any, setup_washdata_entry: Any) -> None:
    """Through the real setup path: the files are gone once the entry has loaded."""
    base = _tree(Path(hass.config.config_dir), LEGACY)
    await setup_washdata_entry()
    await hass.async_block_till_done(wait_background_tasks=True)
    assert not base.exists()


def test_an_unlistable_folder_does_not_stop_the_sweep(tmp_path: Path, monkeypatch, caplog) -> None:
    """PR #558 review: a folder that could not be listed ended the whole sweep
    silently, leaving the other folders' charts served without a login."""
    base = _tree(tmp_path, LEGACY)
    real = os.listdir

    def _listdir(path: str) -> list[str]:
        if str(path).endswith("feedback"):
            raise PermissionError("denied")
        return real(path)

    monkeypatch.setattr(os, "listdir", _listdir)
    assert remove_legacy_svgs(str(tmp_path)) == 3
    assert not (base / "preview").exists()
    assert not (base / "profiles").exists()
    assert "Could not list" in caplog.text
