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
"""Issue #442: option writes that bypassed the settings changelog.

``ws_set_options`` recorded a diff before saving and was the only writer that
did, so "Apply all", an import and both store-download paths changed
``entry.options`` invisibly - and the per-setting revert had nothing to revert
to. The reporter's "Apply all" changed nine tunables at once; their previous
values survived only because they happened to have an older diagnostics dump.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.ha_washdata import ws_api
from custom_components.ha_washdata.const import DOMAIN

pytestmark = pytest.mark.asyncio


def _entry(options: dict[str, Any] | None = None) -> MagicMock:
    entry = MagicMock()
    entry.entry_id = "e1"
    entry.data = {"power_sensor": "sensor.power"}
    entry.options = options if options is not None else {"off_delay": 1780, "min_power": 1.2}
    return entry


def _hass() -> tuple[MagicMock, MagicMock]:
    manager = MagicMock()
    manager.profile_store.async_record_settings_changes = AsyncMock()
    manager.profile_store.get_past_cycles.return_value = []
    manager.profile_store.clear_suggestions = AsyncMock()
    manager.profile_store.get_suggestions.return_value = {}
    hass = MagicMock()
    hass.data = {DOMAIN: {"e1": manager}}
    # Apply all's correction check runs in the executor and fails closed (PR #529
    # review): a job that cannot be awaited would refuse every apply.
    hass.async_add_executor_job = AsyncMock(side_effect=lambda fn, *a: fn(*a))
    return hass, manager


def _recorded(manager: MagicMock) -> dict[str, dict[str, Any]]:
    """key -> entry, across every recording call."""
    out: dict[str, dict[str, Any]] = {}
    for call in manager.profile_store.async_record_settings_changes.call_args_list:
        for ch in call.args[0]:
            out[ch["key"]] = ch
    return out


# ---------------------------------------------------------------------------
# The reported path
# ---------------------------------------------------------------------------


async def test_apply_all_suggestions_is_recorded_and_revertible() -> None:
    """The reporter's case: several tunables at once, each with old and new.

    The reporter's keys (Off Delay, Min Power, Min Off Gap) are no longer suggested
    on a washer (register item 720), so three still-suggested keys stand in."""
    entry = _entry({"watchdog_interval": 60, "no_update_active_timeout": 900,
                    "profile_match_min_duration_ratio": 0.3})
    hass, manager = _hass()
    manager.profile_store.get_suggestions.return_value = {
        "watchdog_interval": {"value": 35, "owner": "operational"},
        "no_update_active_timeout": {"value": 1200, "owner": "operational"},
        "profile_match_min_duration_ratio": {"value": 0.2, "owner": "model"},
    }

    ws_fn = ws_api.ws_apply_suggestions.__wrapped__
    with patch.object(ws_api, "_get_entry", return_value=entry):
        await ws_fn(
            hass,
            MagicMock(),
            {
                "id": 1,
                "entry_id": "e1",
                "keys": ["watchdog_interval", "no_update_active_timeout",
                         "profile_match_min_duration_ratio"],
            },
        )

    rec = _recorded(manager)
    assert set(rec) == {"watchdog_interval", "no_update_active_timeout",
                        "profile_match_min_duration_ratio"}
    # old/new must both be present, or "revert to previous value" has no target.
    assert rec["watchdog_interval"]["old"] == 60 and rec["watchdog_interval"]["new"] == 35
    assert (rec["no_update_active_timeout"]["old"] == 900
            and rec["no_update_active_timeout"]["new"] == 1200)
    assert (rec["profile_match_min_duration_ratio"]["old"] == 0.3
            and rec["profile_match_min_duration_ratio"]["new"] == 0.2)
    for ch in rec.values():
        assert ch["timestamp"]


async def test_recording_happens_right_after_the_entry_update() -> None:
    """Recorded once the options are written, against the values before them (PR
    #529 review): a row stamped before Apply's awaited writes dated a Stop change
    before the detector ran with it, and an Apply that stopped before the update
    left a change it never made. The reload the update schedules is in place
    (``async_reload_entry``) and keeps the store the row is written to."""
    entry = _entry({"watchdog_interval": 60})
    hass, manager = _hass()
    manager.profile_store.get_suggestions.return_value = {
        "watchdog_interval": {"value": 35, "owner": "operational"}
    }

    order: list[str] = []
    manager.profile_store.async_record_settings_changes = AsyncMock(
        side_effect=lambda ch: order.append("record")
    )
    hass.config_entries.async_update_entry = MagicMock(
        side_effect=lambda *a, **k: order.append("update")
    )

    ws_fn = ws_api.ws_apply_suggestions.__wrapped__
    with patch.object(ws_api, "_get_entry", return_value=entry):
        await ws_fn(
            hass, MagicMock(), {"id": 1, "entry_id": "e1", "keys": ["watchdog_interval"]}
        )

    assert order.index("update") < order.index("record"), order


async def test_a_changelog_failure_does_not_block_the_apply() -> None:
    """Recording is best-effort: the write it describes must still happen."""
    entry = _entry({"watchdog_interval": 60})
    hass, manager = _hass()
    manager.profile_store.get_suggestions.return_value = {
        "watchdog_interval": {"value": 35, "owner": "operational"}
    }
    manager.profile_store.async_record_settings_changes = AsyncMock(
        side_effect=RuntimeError("disk full")
    )

    ws_fn = ws_api.ws_apply_suggestions.__wrapped__
    with patch.object(ws_api, "_get_entry", return_value=entry):
        await ws_fn(
            hass, MagicMock(), {"id": 1, "entry_id": "e1", "keys": ["watchdog_interval"]}
        )

    saved = hass.config_entries.async_update_entry.call_args.kwargs["options"]
    assert saved["watchdog_interval"] == 35


# ---------------------------------------------------------------------------
# The helper itself, which the other three writers share
# ---------------------------------------------------------------------------


async def test_helper_records_only_genuine_changes() -> None:
    entry = _entry({"off_delay": 180, "min_power": 2.0})
    hass, manager = _hass()

    await ws_api._record_option_changes(
        hass, entry, {"off_delay": 180, "min_power": 1.0}, "test"
    )

    rec = _recorded(manager)
    # The Stop row is the unset Stop Min Power moved (PR #529 review), with the
    # option itself left as it was: no setting the panel lists.
    assert set(rec) == {"min_power", "stop_threshold_w"}, "an unchanged value must not be recorded"
    assert rec["min_power"]["old"] == 2.0 and rec["min_power"]["new"] == 1.0
    assert rec["stop_threshold_w"]["old"] is None and rec["stop_threshold_w"]["new"] is None
    assert ws_api._is_effective_stop_row(rec["stop_threshold_w"])  # noqa: SLF001


async def test_helper_reads_through_to_entry_data() -> None:
    """The effective value can come from entry.data, not options."""
    entry = _entry({})
    entry.data = {"power_sensor": "sensor.power", "min_power": 5.0}
    hass, manager = _hass()

    await ws_api._record_option_changes(hass, entry, {"min_power": 1.0}, "test")

    rec = _recorded(manager)
    assert rec["min_power"]["old"] == 5.0


async def test_helper_is_a_noop_on_empty_updates() -> None:
    entry = _entry()
    hass, manager = _hass()
    await ws_api._record_option_changes(hass, entry, {}, "test")
    manager.profile_store.async_record_settings_changes.assert_not_called()


async def test_helper_never_raises_without_a_manager() -> None:
    entry = _entry()
    hass = MagicMock()
    hass.data = {DOMAIN: {}}
    await ws_api._record_option_changes(hass, entry, {"min_power": 1.0}, "test")


async def _drive_set_options(hass, manager, entry):
    with patch.object(ws_api, "_get_entry", return_value=entry):
        await ws_api.ws_set_options.__wrapped__(
            hass, MagicMock(), {"id": 1, "entry_id": "e1", "options": {"min_power": 3.5}}
        )


async def _drive_apply_suggestions(hass, manager, entry):
    # Min Power is no longer suggested (register item 720): a timing key stands in.
    manager.profile_store.get_suggestions.return_value = {
        "watchdog_interval": {"value": 35, "owner": "operational"}
    }
    with patch.object(ws_api, "_get_entry", return_value=entry):
        await ws_api.ws_apply_suggestions.__wrapped__(
            hass, MagicMock(), {"id": 1, "entry_id": "e1", "keys": ["watchdog_interval"]}
        )


async def _drive_import(hass, manager, entry):
    manager.profile_store.async_import_data = AsyncMock(
        return_value={"entry_options": {"min_power": 3.5}}
    )
    with patch.object(ws_api, "_get_manager", return_value=manager), \
            patch.object(ws_api, "_get_entry", return_value=entry):
        await ws_api.ws_import_config.__wrapped__(
            hass, MagicMock(), {"id": 1, "entry_id": "e1", "json_data": "{}"}
        )


async def _drive_selective_import(hass, manager, entry):
    manager.profile_store.async_import_data_selective = AsyncMock(
        return_value={"settings": {"min_power": 3.5}}
    )
    manager.device_type = "washing_machine"
    with patch.object(ws_api, "_get_manager", return_value=manager), \
            patch.object(ws_api, "_get_entry", return_value=entry):
        await ws_api.ws_import_config_selective.__wrapped__(
            hass, MagicMock(),
            {"id": 1, "entry_id": "e1", "json_data": "{}", "selection": {},
             "mode": "merge", "conflict_resolutions": {},
             "cycle_destination": "reference", "apply_settings": True},
        )


async def _drive_undo_import(hass, manager, entry):
    """Register item 195: the undo puts the pre-import options back."""
    manager.profile_store.async_restore_pre_import_snapshot = AsyncMock(
        return_value={"restored_from": None, "counts": {},
                      "entry_options": {"min_power": 3.5}}
    )
    with patch.object(ws_api, "_get_manager", return_value=manager), \
            patch.object(ws_api, "_get_entry", return_value=entry):
        await ws_api.ws_undo_import.__wrapped__(
            hass, MagicMock(), {"id": 1, "entry_id": "e1"}
        )


async def _drive_store_download(hass, manager, entry):
    with patch.object(ws_api, "_get_entry", return_value=entry):
        applied = await ws_api._apply_store_settings(
            hass, "e1", {"settings": {"min_power": 3.5}}, True
        )
    assert applied == 1


@pytest.mark.parametrize(
    "drive",
    [
        _drive_set_options,
        _drive_apply_suggestions,
        _drive_import,
        _drive_selective_import,
        _drive_undo_import,
        _drive_store_download,
    ],
    ids=["set_options", "apply_suggestions", "import", "selective_import", "undo_import",
         "store_download"],
)
async def test_every_option_writer_records_when_it_writes(drive) -> None:
    """Each of the six `entry.options` writers, driven: the change is recorded
    (old and new) right AFTER `async_update_entry`, against the options read
    before it (PR #529 review: stamped when it took effect). Two of them (store
    download, selective import) had no test of it until this replaced a
    source-text count (audit TESTING-13)."""
    entry = _entry({"min_power": 1.2, "start_threshold_w": 5.0, "stop_threshold_w": 2.0,
                    "watchdog_interval": 60})
    hass, manager = _hass()
    hass.async_add_executor_job = AsyncMock(side_effect=lambda fn, *a: fn(*a))
    order: list[str] = []
    manager.profile_store.async_record_settings_changes = AsyncMock(
        side_effect=lambda ch: order.append("record")
    )
    def update(e: Any, **kwargs: Any) -> None:
        order.append("update")
        if "options" in kwargs:  # as HA does: the old values are gone afterwards
            e.options = kwargs["options"]

    hass.config_entries.async_update_entry = MagicMock(side_effect=update)

    await drive(hass, manager, entry)

    assert "update" in order, "the writer did not write"
    assert "record" in order, "the write was not recorded in the changelog"
    assert order.index("update") < order.index("record"), order
    rec = _recorded(manager)
    key, old, new = _WRITTEN.get(drive.__name__, ("min_power", 1.2, 3.5))
    assert rec[key]["old"] == old
    assert rec[key]["new"] == new
    # 0.6.3: the row says who wrote it (a Settings save is the user's own).
    assert rec[key]["source"] == _EXPECTED_SOURCE[drive.__name__]


# The key a writer changes, when it is not Min Power 1.2 -> 3.5.
_WRITTEN = {"_drive_apply_suggestions": ("watchdog_interval", 60, 35)}

_EXPECTED_SOURCE = {
    "_drive_set_options": "user",
    "_drive_apply_suggestions": "apply_suggestions",
    "_drive_import": "import_config",
    "_drive_selective_import": "import_config_selective",
    "_drive_undo_import": "undo_import",
    "_drive_store_download": "store_download",
}


async def test_no_seventh_option_writer_bypasses_the_helper() -> None:
    """Structural lint, kept on purpose: the behaviour test above covers the six
    known writers, but a NEW writer cannot be found by driving known handlers.

    The count is the contract, and since the PR #448 round-15 review it is a
    clean one: ALL six writers go through `_record_option_changes` (the sixth is
    the import undo, register item 195).
    """
    import inspect

    src = inspect.getsource(ws_api)
    assert src.count("async_update_entry(") == 6, (
        "a new entry.options writer appeared; wire it to _record_option_changes "
        "and add it to test_every_option_writer_records_when_it_writes"
    )
    assert src.count("await _record_option_changes(") == 6, (
        "every option writer records through the helper; no inline copies"
    )
