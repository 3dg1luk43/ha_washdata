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
"""PR #558 review round 43 reproducers (manager group, item 813)."""
from __future__ import annotations

import asyncio

import pytest
from homeassistant.core import HomeAssistant

from custom_components.ha_washdata.const import (
    CONF_NOTIFY_RECORDING_WARN_HOURS,
    DOMAIN,
    STATE_OFF,
)

# ── Start Recording: two Starts, one card (body manager.py 13820) ────────────


async def test_two_starts_during_a_cycle_send_one_recording_card(
    hass: HomeAssistant, setup_washdata_entry, freezer, monkeypatch
) -> None:
    """The first Start waited on the dropped cycle's snapshot clear; a second Start
    began the recording meanwhile. The first then found it already recording and
    still sent that recording's card (and reset its timer): the phone got it twice."""
    from tests.test_issue_563_recording_notification import (  # noqa: PLC0415
        _cards, _power, _setup,
    )

    _entry, manager, calls = await _setup(hass, setup_washdata_entry)
    await _power(hass, freezer, 300.0, 90)
    assert manager.detector.state != STATE_OFF
    store = manager.profile_store
    real_clear = store.async_clear_active_cycle
    waiting, release = asyncio.Event(), asyncio.Event()

    async def _held_clear() -> None:
        waiting.set()
        await release.wait()
        await real_clear()

    monkeypatch.setattr(store, "async_clear_active_cycle", _held_clear)
    first = asyncio.ensure_future(manager.async_start_recording())
    await waiting.wait()
    await manager.async_start_recording()  # the detector is off now: it records
    await hass.async_block_till_done()
    token = manager.recorder.recording_token
    assert len(_cards(calls)) == 1
    release.set()
    await first
    await hass.async_block_till_done()

    assert manager.recorder.recording_token == token
    assert len(_cards(calls)) == 1, "the second recording's card went out twice"
    assert manager._remove_recording_timer is not None  # noqa: SLF001


# ── Recording warning across a restart (body manager.py 13646) ───────────────


def _warnings(calls: list) -> list:
    from tests.test_issue_563_recording_notification import _cards  # noqa: PLC0415

    return [c for c in _cards(calls) if "has been recording" in c.data["message"]]


async def _restart(hass: HomeAssistant, entry, freezer, down_s: float):
    """HA stops (the unload writes the recording) and is down ``down_s``."""
    from tests.test_issue_563_recording_notification import _wait  # noqa: PLC0415

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    freezer.tick(down_s)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager.recorder.is_recording
    await _wait(hass, freezer, 61)
    return manager


@pytest.mark.parametrize("card", [True, False])
async def test_a_restart_across_the_warning_mark_still_warns_the_phone(
    hass: HomeAssistant, setup_washdata_entry, freezer, card: bool
) -> None:
    """HA went down 5 min before the warning period ended and came back 5 min after
    it: the restore counted that period as announced, so the phone got no warning
    until the next period. With the card off the warning goes to the Finish phones."""
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_NOTIFY_FINISH_SERVICES, CONF_NOTIFY_LIVE_SERVICES, CONF_NOTIFY_RECORDING,
    )
    from tests.test_issue_563_recording_notification import (  # noqa: PLC0415
        PHONE, _setup, _sidebar, _wait,
    )

    off = {} if card else {
        CONF_NOTIFY_RECORDING: False, CONF_NOTIFY_LIVE_SERVICES: [],
        CONF_NOTIFY_FINISH_SERVICES: [PHONE],
    }
    entry, manager, calls = await _setup(
        hass, setup_washdata_entry, **{CONF_NOTIFY_RECORDING_WARN_HOURS: 1, **off}
    )
    await manager.async_start_recording()
    await hass.async_block_till_done()
    await _wait(hass, freezer, 3300)
    assert _warnings(calls) == []

    manager = await _restart(hass, entry, freezer, 600)

    assert len(_warnings(calls)) == 1, "the missed period's warning never reached the phone"
    assert _sidebar(hass, manager) is not None
    await _wait(hass, freezer, 600)
    assert len(_warnings(calls)) == 1


async def test_a_warning_sent_before_a_restart_is_not_repeated(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """The period announced before the restart: the sidebar comes back, the phone
    is not alerted again."""
    from tests.test_issue_563_recording_notification import (  # noqa: PLC0415
        _setup, _sidebar, _wait,
    )

    entry, manager, calls = await _setup(
        hass, setup_washdata_entry, **{CONF_NOTIFY_RECORDING_WARN_HOURS: 1}
    )
    await manager.async_start_recording()
    await hass.async_block_till_done()
    await _wait(hass, freezer, 3600 + 5)
    assert len(_warnings(calls)) == 1

    manager = await _restart(hass, entry, freezer, 600)

    assert len(_warnings(calls)) == 1, "the announced period was announced again"
    assert _sidebar(hass, manager) is not None


@pytest.mark.parametrize("stored", ["missing", "malformed"])
async def test_a_recording_file_without_the_mark_keeps_the_old_restore(
    hass: HomeAssistant, setup_washdata_entry, freezer, hass_storage, stored: str
) -> None:
    """A file written before the mark existed, or a broken mark: the periods passed
    count as announced, as before (no burst after an upgrade)."""
    from custom_components.ha_washdata.const import STORAGE_KEY  # noqa: PLC0415
    from tests.test_issue_563_recording_notification import (  # noqa: PLC0415
        _setup, _sidebar, _wait,
    )

    entry, manager, calls = await _setup(
        hass, setup_washdata_entry, **{CONF_NOTIFY_RECORDING_WARN_HOURS: 1}
    )
    await manager.async_start_recording()
    await hass.async_block_till_done()
    await _wait(hass, freezer, 3300)
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    data = hass_storage[f"{STORAGE_KEY}.recorder.{entry.entry_id}"]["data"]
    if stored == "missing":
        data.pop("warned_s", None)
    else:
        data["warned_s"] = "soon"
    freezer.tick(600)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]
    await _wait(hass, freezer, 61)

    assert _warnings(calls) == []
    assert _sidebar(hass, manager) is not None
