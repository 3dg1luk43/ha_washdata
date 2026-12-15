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
"""PR #558 review round 44 reproducers (manager group, item 814)."""
from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any

import pytest
from homeassistant.core import HomeAssistant, ServiceCall
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er

from custom_components.ha_washdata.const import (
    DOMAIN,
    STATE_INTERRUPTED,
    STATE_STARTING,
    STATE_USER_PAUSED,
)


# ── Finish that drops a paused probe retires its pause (body ~13360) ─────────


async def test_finish_that_drops_a_paused_probe_retires_its_pause(
    hass: HomeAssistant, freezer
) -> None:
    """The previous cycle waits for its label; a new start probe is paused, then
    Finish hands the probe back to that end. Nothing ended, so no cycle-end close
    retired the probe's pause: the device kept showing user_paused and the saved
    snapshot would bring the paused probe back after a restart."""
    from tests.real_manager import boot, feed, make_entry, record_notify  # noqa: PLC0415

    record_notify(hass)
    mgr = await boot(hass, make_entry(hass, {}))
    await feed(hass, freezer, 500, 30)
    assert mgr.detector.state == STATE_STARTING
    assert await mgr.async_pause_cycle()
    await hass.async_block_till_done()
    assert mgr.check_state() == STATE_USER_PAUSED
    # The probe left an end still waiting for its label (item 725).
    mgr.detector._end_label_pending = True  # noqa: SLF001
    mgr.detector._probe_terminal_from = (STATE_INTERRUPTED, None, "Interrupted")  # noqa: SLF001
    settled: list = []
    mgr.detector.settle_end_label = lambda: settled.append(True)  # type: ignore[method-assign]

    assert await mgr.async_terminate_cycle() is False
    await hass.async_block_till_done()

    assert mgr.detector.state == STATE_INTERRUPTED
    assert mgr.detector.end_label_pending is True and not settled
    assert mgr.last_finish_outcome is None
    assert mgr.is_user_paused is False
    assert mgr.check_state() != STATE_USER_PAUSED
    assert mgr.detector._verified_pause is False  # noqa: SLF001
    snap = mgr.profile_store.get_active_cycle()
    assert not (snap and snap.get("is_user_paused")), snap
    await mgr.async_shutdown()


# ── A failed Resume does not restore the pause of a cycle Cancel ended (body
# ~13263) ──

SWITCH = "switch.washer_plug"


@pytest.mark.parametrize("ended", [True, False], ids=["cancelled", "still-open"])
async def test_a_failed_resume_restores_no_pause_after_cancel_ended_the_run(
    hass: HomeAssistant, setup_washdata_entry: Any, freezer: Any, ended: bool
) -> None:
    """Resume's switch.turn_on is pending when Cancel closes the cycle; turn_on then
    fails. The rollback put the pause back and published user_paused for a run that
    had already ended. With the run still open, the rollback stays."""
    from tests.test_issue_524_door_ends_cycle import OPTS, _paused_washer  # noqa: PLC0415

    opts = {**OPTS, "pause_cuts_power": True, "switch_entity": SWITCH}
    manager, _ends = await _paused_washer(hass, setup_washdata_entry, freezer, opts)

    async def turn_off(_call: ServiceCall) -> None:
        return None

    hass.services.async_register("switch", "turn_off", turn_off)
    assert await manager.async_pause_cycle()
    await hass.async_block_till_done()
    entered, release = asyncio.Event(), asyncio.Event()

    async def turn_on(_call: ServiceCall) -> None:
        entered.set()
        await release.wait()
        raise HomeAssistantError("plug offline")

    hass.services.async_register("switch", "turn_on", turn_on)
    resume = hass.async_create_background_task(manager.async_resume_cycle(), "resume")
    await entered.wait()
    if ended:
        assert await manager.async_cancel_cycle()
        await hass.async_block_till_done()
        assert manager.detector.current_cycle_start is None
    release.set()
    assert await resume is False
    await hass.async_block_till_done()
    state_id = er.async_get(hass).async_get_entity_id(
        "sensor", DOMAIN, f"{manager.entry_id}_washer_state"
    )
    if ended:
        assert manager.is_user_paused is False
        assert manager.detector._verified_pause is False  # noqa: SLF001
        assert hass.states.get(state_id).state != STATE_USER_PAUSED
    else:
        assert manager.is_user_paused is True
        assert hass.states.get(state_id).state == STATE_USER_PAUSED


# ── An arrival into an empty house releases a quiet-held reminder (body
# ~9572) ──

BEN = "person.ben"


@pytest.mark.parametrize(
    "anna", ["not_home", "home", "unavailable"],
    ids=["house-emptied", "anna-home", "tracker-unavailable"],
)
async def test_an_arrival_into_an_emptied_house_releases_the_quiet_held_reminder(
    hass: HomeAssistant, setup_washdata_entry: Any, freezer: Any, anna: str
) -> None:
    """Quiet hours; Anna is home when the reminder falls due, so quiet hours hold it.
    She leaves, and Ben comes home that evening: he got nothing, as the arrival
    released only the presence hold. Held for nobody home, a reminder goes out on
    arrival inside quiet hours too (maintainer decision). With Anna still home,
    or only her tracker unavailable (she may be in bed), quiet hours keep it."""
    from pytest_homeassistant_custom_component.common import (  # noqa: PLC0415
        async_mock_service,
    )

    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_NOTIFY_PEOPLE,
        STATE_CLEAN,
    )
    from tests.test_pr558_review_r6 import (  # noqa: PLC0415
        ANNA,
        POWER,
        UNLOAD,
        _feed,
        _held,
        _nags,
        _quiet_now,
    )

    hass.states.async_set(ANNA, "home", {})
    hass.states.async_set(BEN, "not_home", {})
    calls = async_mock_service(hass, "notify", "mobile_app_phone")
    entry = await setup_washdata_entry(
        power_sensor=POWER,
        options={**UNLOAD, CONF_NOTIFY_PEOPLE: [ANNA, BEN], **_quiet_now()},
    )
    manager = hass.data[DOMAIN][entry.entry_id]
    await _feed(hass, freezer, 500, 900)
    await _feed(hass, freezer, 0, 900)  # Clean; the reminder falls due in quiet hours
    assert manager.check_state() == STATE_CLEAN
    assert _held(manager._quiet_pending_notifications) == 1  # noqa: SLF001
    assert not _nags(calls)

    hass.states.async_set(ANNA, anna, {})
    await hass.async_block_till_done()
    assert not _nags(calls)
    hass.states.async_set(BEN, "home", {})
    await hass.async_block_till_done()
    if anna == "not_home":
        assert len(_nags(calls)) == 1
        manager._flush_quiet_hours_notifications()  # noqa: SLF001
        await hass.async_block_till_done()
        assert len(_nags(calls)) == 1  # no second copy at the window's end
    else:
        assert not _nags(calls)
        assert _held(manager._quiet_pending_notifications) == 1  # noqa: SLF001


# ── An undelivered reminder gets no delivered-card hold (body ~11072) ────────


@pytest.mark.parametrize("delivered", [False, True], ids=["held-only", "delivered"])
async def test_an_undelivered_reminder_does_not_keep_clean_past_the_day(
    hass: HomeAssistant, setup_washdata_entry: Any, freezer: Any, delivered: bool
) -> None:
    """60 min delay, 48 reminders, repeats off; Anna is out, so the reminder is held.
    Queueing it set the "sent" flag: after the day the hold allows, the delivered
    card's window (delay x 49) kept Clean, and Anna got the reminder on arriving
    25 hours after the cycle. A reminder delivered before the limit keeps its
    window (its Unloaded button)."""
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_NOTIFY_UNLOAD_DELAY_MINUTES,
        CONF_NOTIFY_UNLOAD_MAX_REMINDERS,
        STATE_CLEAN,
    )
    from tests.test_pr558_review_r6 import (  # noqa: PLC0415
        ANNA,
        _away_and_held,
        _held,
        _jump,
        _nags,
    )

    _, manager, calls = await _away_and_held(
        hass, setup_washdata_entry, freezer,
        **{CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 60, CONF_NOTIFY_UNLOAD_MAX_REMINDERS: 48},
    )
    await _jump(hass, freezer, timedelta(minutes=61))
    assert _held(manager._pending_notifications) == 1  # noqa: SLF001
    if delivered:
        hass.states.async_set(ANNA, "home", {})
        await hass.async_block_till_done()
        assert len(_nags(calls)) == 1
        hass.states.async_set(ANNA, "not_home", {})
        await hass.async_block_till_done()
    await _jump(hass, freezer, timedelta(hours=24))
    if delivered:
        assert manager.check_state() == STATE_CLEAN  # its Unloaded button stays live
        return
    assert manager.check_state() != STATE_CLEAN
    assert _held(manager._pending_notifications) == 0  # noqa: SLF001
    hass.states.async_set(ANNA, "home", {})
    await hass.async_block_till_done()
    assert not _nags(calls)


# ── Start Recording on a recorder a reload retired (body recorder.py ~366) ───


async def test_start_recording_on_a_retired_recorder_reports_the_reload(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any, freezer: Any
) -> None:
    """Start waits on clearing the running cycle's snapshot; a reload retires the
    idle recorder meanwhile. Start then resumed on the old recorder, which takes no
    readings any more, and the panel said "Recording started"."""
    from tests.test_pr558_review_r6 import POWER, _feed  # noqa: PLC0415

    entry = await setup_washdata_entry(power_sensor=POWER)
    manager = hass.data[DOMAIN][entry.entry_id]
    await _feed(hass, freezer, 500, 120)
    assert manager.detector.state != "off"
    real_clear = manager.profile_store.async_clear_active_cycle

    async def clear_then_reload() -> None:
        await real_clear()
        await manager.recorder.async_flush(retire=True)  # the reload's unload

    manager.profile_store.async_clear_active_cycle = clear_then_reload
    client = await hass_ws_client(hass)
    await client.send_json_auto_id(
        {"type": f"{DOMAIN}/start_recording", "entry_id": entry.entry_id}
    )
    res = await client.receive_json()
    assert res["success"] is False
    assert res["error"]["code"] == "entry_reloaded"
    assert manager.recorder.is_recording is False


# ── Mark Unloaded from a stale tab leaves a newer load alone (body ws_api.py
# ~8230) ──


@pytest.mark.parametrize("stale", [True, False], ids=["stale-tab", "current"])
async def test_mark_unloaded_from_a_stale_tab_leaves_a_newer_load_alone(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any, freezer: Any,
    stale: bool,
) -> None:
    """A tab still shows load A after load B finished: its Mark Unloaded cleared B,
    the panel said "Marked as unloaded", and B was no longer reminded. The panel
    sends the episode it showed; another is refused before anything changes."""
    from pytest_homeassistant_custom_component.common import (  # noqa: PLC0415
        async_mock_service,
    )

    from tests.test_pr558_review_r6 import POWER, UNLOAD, _feed  # noqa: PLC0415

    hass.states.async_set("person.anna", "home", {})
    async_mock_service(hass, "notify", "mobile_app_phone")
    entry = await setup_washdata_entry(power_sensor=POWER, options=UNLOAD)
    manager = hass.data[DOMAIN][entry.entry_id]

    await _feed(hass, freezer, 500, 900)
    await _feed(hass, freezer, 0, 450)
    assert manager.is_clean_state
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({"type": f"{DOMAIN}/get_devices"})
    res = await client.receive_json()
    (dev,) = [d for d in res["result"]["devices"] if d["entry_id"] == entry.entry_id]
    assert dev["unload_pending"] is True
    episode_a = dev["unload_episode"]
    assert episode_a == manager.unload_episode
    if stale:
        # Load B: A was taken out unconfirmed, B ran and now waits.
        manager._clean_state_start += timedelta(hours=2)  # noqa: SLF001
        assert manager.is_clean_state and manager.unload_episode != episode_a
    await client.send_json_auto_id(
        {"type": f"{DOMAIN}/mark_unloaded", "entry_id": entry.entry_id, "episode": episode_a}
    )
    res = await client.receive_json()
    assert res["success"] is True
    if stale:
        assert res["result"] == {"ok": False, "error": "episode_changed"}
        assert manager.is_clean_state
    else:
        assert res["result"] == {"ok": True}
        assert not manager.is_clean_state


# ── resumed_at covers a stall's recovery (body card.js ~1315) ────────────────


async def test_the_state_sensor_says_when_the_last_stall_ended(
    hass: HomeAssistant, setup_washdata_entry: Any
) -> None:
    """The remaining time stands still in a shown stall; only a card that saw the
    stall end counted from there, one opened after it counted from the remaining
    time's pre-stall change (5 min early here). ``resumed_at`` now names the latest
    stand-still's end, a user pause or a stall, also across a restart."""
    from custom_components.ha_washdata.time_utils import utc_now  # noqa: PLC0415

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    det = manager.detector
    state_id = er.async_get(hass).async_get_entity_id(
        "sensor", DOMAIN, f"{entry.entry_id}_washer_state"
    )
    start = utc_now() - timedelta(minutes=40)
    det._current_cycle_start = start  # noqa: SLF001
    det._state = "running"  # noqa: SLF001
    det.set_user_paused(True, start + timedelta(minutes=10))
    det.set_user_paused(False, start + timedelta(minutes=15))
    det._stall_spans = [(20 * 60.0, 10 * 60.0)]  # noqa: SLF001  (ended at +30 min)
    manager._notify_update()  # noqa: SLF001
    await hass.async_block_till_done()
    assert hass.states.get(state_id).attributes.get("resumed_at") == (
        start + timedelta(minutes=30)
    ).isoformat()
    # A stall shown now: no restart yet.
    det._stall_active = True  # noqa: SLF001
    manager._notify_update()  # noqa: SLF001
    await hass.async_block_till_done()
    assert "resumed_at" not in hass.states.get(state_id).attributes
