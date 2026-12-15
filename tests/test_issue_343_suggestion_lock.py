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

"""Issue #343: a per-setting lock so the auto-tuner stops re-suggesting values the
user has rejected (e.g. thresholds that break an anti-crease-tuned device).

Locking a setting persists the choice, drops any pending suggestion for it, and
prevents the surface path from ever re-surfacing it - until the user unlocks it.
Since register item 720 the keys a correction writes (Stop, Start, ...) cannot be
muted, so these tests mute timing settings.
"""

import asyncio
import inspect
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.ha_washdata.profile_store import ProfileStore
from custom_components.ha_washdata.learning import LearningManager


@pytest.fixture
def mock_hass():
    hass = MagicMock()

    async def mock_executor_job(func, *args, **kwargs):
        if inspect.iscoroutinefunction(func):
            return await func(*args, **kwargs)
        return func(*args, **kwargs)

    hass.async_add_executor_job = AsyncMock(side_effect=mock_executor_job)
    hass.async_create_task = lambda coro, *a: asyncio.create_task(coro)
    return hass


@pytest.fixture
def store(mock_hass):
    with patch("custom_components.ha_washdata.profile_store.WashDataStore"):
        s = ProfileStore(mock_hass, "test_entry", min_duration_ratio=0.0, max_duration_ratio=2.0)
        s._store.async_load = AsyncMock(return_value=None)
        s._store.async_save = AsyncMock()
        return s


# ── store ──────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_lock_adds_key_and_drops_pending_suggestion(store):
    store._data["suggestions"] = {"watchdog_interval": {"value": 120}}
    await store.set_suggestion_locked("watchdog_interval", True)
    assert "watchdog_interval" in store.get_locked_suggestions()
    # The pending suggestion for a locked key is removed immediately.
    assert "watchdog_interval" not in store.get_suggestions()


@pytest.mark.asyncio
async def test_unlock_removes_key(store):
    await store.set_suggestion_locked("no_update_active_timeout", True)
    assert "no_update_active_timeout" in store.get_locked_suggestions()
    await store.set_suggestion_locked("no_update_active_timeout", False)
    assert "no_update_active_timeout" not in store.get_locked_suggestions()


def test_get_locked_defaults_empty(store):
    assert store.get_locked_suggestions() == []


# ── learning surface filter ──────────────────────────────────────────────────
@pytest.fixture
def learning(mock_hass):
    entry = MagicMock()
    entry.data = {}
    entry.options = {"watchdog_interval": 30, "no_update_active_timeout": 600}
    mock_hass.config_entries.async_get_entry.return_value = entry
    ps = MagicMock()
    ps.get_past_cycles.return_value = []
    ps.get_suggestion_apply_cycle_count.return_value = 0
    ps.get_locked_suggestions.return_value = ["watchdog_interval"]
    ps.get_suggestions.return_value = {"watchdog_interval": {"value": 120}}
    ps.delete_suggestion = MagicMock()
    mgr = LearningManager(mock_hass, "test_entry", ps, device_type="washing_machine")
    mgr.suggestion_engine.apply_suggestions = MagicMock()
    return mgr


def test_locked_suggestion_is_not_surfaced(learning):
    learning._apply_suggestions_and_notify({
        "watchdog_interval": {"value": 120},          # locked -> must be dropped
        "no_update_active_timeout": {"value": 1200},  # not locked -> surfaced
    })
    learning.profile_store.delete_suggestion.assert_any_call("watchdog_interval")
    # apply_suggestions received only the unlocked key.
    assert learning.suggestion_engine.apply_suggestions.call_count == 1
    surfaced = learning.suggestion_engine.apply_suggestions.call_args.args[0]
    assert "watchdog_interval" not in surfaced
    assert "no_update_active_timeout" in surfaced


def test_all_locked_triggers_save(mock_hass):
    """When every incoming suggestion is locked the in-memory deletions must be
    persisted: delete_suggestion only mutates _data in memory, so without an
    async_save the pruned keys re-appear from disk on HA restart (regression guard)."""
    entry = MagicMock()
    entry.data = {}
    entry.options = {}
    mock_hass.config_entries.async_get_entry.return_value = entry
    ps = MagicMock()
    ps.get_past_cycles.return_value = []
    ps.get_suggestion_apply_cycle_count.return_value = 0
    ps.get_locked_suggestions.return_value = ["watchdog_interval", "no_update_active_timeout"]
    ps.get_suggestions.return_value = {
        "watchdog_interval": {"value": 120}, "no_update_active_timeout": {"value": 1200},
    }
    ps.delete_suggestion = MagicMock()
    ps.async_save = AsyncMock()
    mgr = LearningManager(mock_hass, "test_entry", ps, device_type="washing_machine")
    mgr.suggestion_engine.apply_suggestions = MagicMock()

    created_tasks = []

    def _record(coro, *_a):
        created_tasks.append(coro)
        coro.close()  # recorded, never run: close it so it is not left unawaited

    mock_hass.async_create_task = MagicMock(side_effect=_record)

    mgr._apply_suggestions_and_notify({
        "watchdog_interval": {"value": 120},
        "no_update_active_timeout": {"value": 1200},
    })

    # Both keys deleted in-memory.
    assert ps.delete_suggestion.call_count == 2
    # Nothing to surface, but the deletions go through apply_suggestions with
    # changed=True, which re-derives the cascades of what is left and saves.
    mgr.suggestion_engine.apply_suggestions.assert_called_once_with(
        {}, changed=True, owner=None
    )


@pytest.mark.asyncio
async def test_a_mute_on_a_key_no_longer_suggested_can_be_reset():
    """0.5.8 stopped suggesting several settings; a mute stored on one of them made
    "Reset muted" fail forever ("1 suggestion(s) failed to unlock"), because the WS
    handler only accepted keys the engine still suggests. Unlocking takes any key;
    locking still needs a suggestible one."""
    from custom_components.ha_washdata import ws_api

    store = MagicMock()
    store.get_locked_suggestions = MagicMock(return_value=[])
    store.set_suggestion_locked = AsyncMock()
    manager = MagicMock()
    manager.profile_store = store

    async def _call(key, locked):
        conn = MagicMock()
        with patch.object(ws_api, "_get_manager", return_value=manager):
            await ws_api.ws_set_suggestion_lock.__wrapped__(
                MagicMock(), conn, {"id": 1, "entry_id": "e", "key": key, "locked": locked}
            )
        return conn

    retired = "learning_confidence"
    assert retired not in ws_api._SUGGESTION_KEYS
    conn = await _call(retired, False)
    store.set_suggestion_locked.assert_awaited_once_with(retired, False)
    conn.send_error.assert_not_called()

    conn = await _call(retired, True)
    conn.send_error.assert_called_once()
    assert store.set_suggestion_locked.await_count == 1
