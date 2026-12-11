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
"""#553: an iPhone "sometimes" never showed the start notification.

The start notification goes out on the lifecycle tag; the first live update of
the cycle starts the Live Activity and, since #446, clears the lifecycle tag so
the start card is not left beside the live one. With a profile stored, that
first live update is the "waiting for a match" card, sent on the first RUNNING
tick: the clear left in the same second as the start card. Push delivery does
not keep two notifications in order, so when the clear landed second the phone
removed the start card as it arrived; when it landed first the card stayed.
The handover now waits until the start card has been on the phone
START_CARD_MIN_VISIBLE_S. Real manager, real ProfileStore and detector, real
notify service.
"""
from __future__ import annotations

from typing import Any

from homeassistant.core import HomeAssistant, ServiceCall
from homeassistant.util import dt as dt_util

from custom_components.ha_washdata.const import START_CARD_MIN_VISIBLE_S

from .real_manager import boot, feed, make_entry

LIVE = {"notify_live_services": ["notify.mobile_app_phone"]}


def _record(hass: HomeAssistant) -> list[tuple[Any, dict[str, Any]]]:
    calls: list[tuple[Any, dict[str, Any]]] = []

    async def _svc(call: ServiceCall) -> None:
        calls.append((dt_util.utcnow(), dict(call.data)))

    hass.services.async_register("notify", "mobile_app_phone", _svc)
    return calls


async def _with_profile(hass: HomeAssistant, freezer, calls: list) -> Any:
    """Boot, run one cycle and name it, so the next cycle has a profile to wait for."""
    mgr = await boot(hass, make_entry(hass, LIVE))
    await feed(hass, freezer, 500, 900)
    await feed(hass, freezer, 0, 300)
    cycles = mgr.profile_store.get_past_cycles()
    assert cycles, "the learning cycle was not stored"
    await mgr.profile_store.create_profile("Cotton", cycles[-1]["id"])
    assert mgr.profile_store.has_real_profiles
    calls.clear()
    return mgr


def _lifecycle(calls: list, tag: str) -> tuple[list, list]:
    """(start-card sends, clears) on the lifecycle tag, as (time, payload)."""
    sends = [
        (t, d) for t, d in calls
        if d.get("data", {}).get("tag") == tag and d.get("message") != "clear_notification"
    ]
    clears = [
        (t, d) for t, d in calls
        if d.get("message") == "clear_notification" and d.get("data", {}).get("tag") == tag
    ]
    return sends, clears


async def _until_start_card(hass: HomeAssistant, freezer, calls: list, tag: str) -> None:
    """Feed load until the start card has gone out (the detector starts first)."""
    for _ in range(20):
        if _lifecycle(calls, tag)[0]:
            return
        await feed(hass, freezer, 500, 30)
    raise AssertionError("no start card")


async def test_the_start_card_stays_a_minute_before_the_live_card_takes_over(
    hass: HomeAssistant, freezer
) -> None:
    calls = _record(hass)
    mgr = await _with_profile(hass, freezer, calls)
    tag = mgr._lifecycle_tag

    await feed(hass, freezer, 500, 600)

    starts, clears = _lifecycle(calls, tag)
    assert len(starts) == 1, calls
    assert any(d.get("data", {}).get("live_update") for _t, d in calls), "no Live Activity"
    # Before #553 the clear left 0.0 s after the start card.
    assert len(clears) == 1, clears
    waited = (clears[0][0] - starts[0][0]).total_seconds()
    assert START_CARD_MIN_VISIBLE_S <= waited <= START_CARD_MIN_VISIBLE_S + 60, waited
    assert mgr._lifecycle_handover_pending is False


async def test_a_card_that_replaced_the_start_card_is_never_cleared(
    hass: HomeAssistant, freezer
) -> None:
    """The pre-completion reminder and the finished card ride the same tag; a
    handover still waiting would delete them."""
    calls = _record(hass)
    mgr = await _with_profile(hass, freezer, calls)
    tag = mgr._lifecycle_tag

    await _until_start_card(hass, freezer, calls, tag)
    assert mgr._lifecycle_handover_pending is True
    mgr._dispatch_notification(
        "Washer: Less than 5 minutes remaining.",
        event_type="pre_complete",
        extra_vars={"tag": tag, "minutes_left": 5, "minutes": 5},
    )
    await hass.async_block_till_done()
    assert mgr._lifecycle_handover_pending is False
    await feed(hass, freezer, 500, 300)

    _starts, clears = _lifecycle(calls, tag)
    assert not clears, clears


async def test_a_waiting_handover_ends_with_the_cycle(
    hass: HomeAssistant, freezer
) -> None:
    calls = _record(hass)
    mgr = await _with_profile(hass, freezer, calls)

    await _until_start_card(hass, freezer, calls, mgr._lifecycle_tag)
    assert mgr._lifecycle_handover_pending is True
    # A settings save mid-cycle is not a boundary: the wait survives it.
    mgr._reset_live_notification_state(keep_activity_started=True)
    assert mgr._lifecycle_handover_pending is True
    # A cycle boundary drops it, so it can never clear the finished card.
    mgr._reset_live_notification_state()
    assert mgr._lifecycle_handover_pending is False
    assert mgr._start_card_sent_at is None


async def test_without_a_start_card_the_handover_is_immediate(
    hass: HomeAssistant, freezer
) -> None:
    """Nothing to show: the #446 handover runs on the first live update, as before."""
    calls = _record(hass)
    mgr = await _with_profile(hass, freezer, calls)
    mgr._notify_start_services = []
    tag = mgr._lifecycle_tag

    await feed(hass, freezer, 500, 60)

    starts, clears = _lifecycle(calls, tag)
    assert not starts
    assert len(clears) == 1, clears


async def test_a_start_card_held_until_someone_is_home_also_waits(
    hass: HomeAssistant, freezer
) -> None:
    """Presence gating holds the start card and the first live update; arriving home
    released both at once and the handover cleared the start card in the same
    breath (the queue's own path, `_flush_pending_notifications`)."""
    calls = _record(hass)
    hass.states.async_set("person.alex", "not_home")
    mgr = await boot(hass, make_entry(hass, {
        **LIVE, "notify_people": ["person.alex"],
    }))
    hass.states.async_set("person.alex", "home")
    await hass.async_block_till_done()
    await feed(hass, freezer, 500, 900)
    await feed(hass, freezer, 0, 300)
    await mgr.profile_store.create_profile("Cotton", mgr.profile_store.get_past_cycles()[-1]["id"])
    hass.states.async_set("person.alex", "not_home")
    await hass.async_block_till_done()
    calls.clear()
    tag = mgr._lifecycle_tag

    await feed(hass, freezer, 500, 300)
    assert not _lifecycle(calls, tag)[0], "nobody is home: the start card waits"
    hass.states.async_set("person.alex", "home")
    await hass.async_block_till_done()

    starts, clears = _lifecycle(calls, tag)
    assert len(starts) == 1, calls
    assert not clears, "cleared on arrival, before anyone could see it"
    await feed(hass, freezer, 500, 120)
    starts, clears = _lifecycle(calls, tag)
    assert len(clears) == 1, clears
    assert (clears[0][0] - starts[0][0]).total_seconds() >= START_CARD_MIN_VISIBLE_S


async def test_a_silent_plug_still_hands_over(hass: HomeAssistant, freezer) -> None:
    """PR #558 review: the waiting clear ran only from the live check, which a
    plug that reports nothing more (a steady draw) never reaches."""
    from datetime import timedelta

    from pytest_homeassistant_custom_component.common import async_fire_time_changed

    calls = _record(hass)
    mgr = await _with_profile(hass, freezer, calls)
    tag = mgr._lifecycle_tag

    await _until_start_card(hass, freezer, calls, tag)
    assert mgr._lifecycle_handover_pending is True
    freezer.tick(timedelta(seconds=START_CARD_MIN_VISIBLE_S + 5))
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()

    _starts, clears = _lifecycle(calls, tag)
    assert len(clears) == 1, clears
    assert mgr._lifecycle_handover_pending is False


async def test_a_card_sent_only_to_other_phones_leaves_the_handover_waiting(
    hass: HomeAssistant, freezer
) -> None:
    """PR #558 review round 8: the pre-completion card went to another phone (the
    finish services), so it replaced no start card; it cancelled the waiting
    handover anyway and the start card stayed beside the live one."""
    calls = _record(hass)
    other: list[dict[str, Any]] = []

    async def _other(call: ServiceCall) -> None:
        other.append(dict(call.data))

    hass.services.async_register("notify", "mobile_app_other", _other)
    mgr = await boot(hass, make_entry(hass, {
        **LIVE, "notify_finish_services": ["notify.mobile_app_other"],
    }))
    await feed(hass, freezer, 500, 900)
    await feed(hass, freezer, 0, 300)
    await mgr.profile_store.create_profile("Cotton", mgr.profile_store.get_past_cycles()[-1]["id"])
    calls.clear()
    tag = mgr._lifecycle_tag

    await _until_start_card(hass, freezer, calls, tag)
    assert mgr._lifecycle_handover_pending is True
    mgr._dispatch_notification(
        "Washer: Less than 5 minutes remaining.",
        event_type="pre_complete",
        extra_vars={"tag": tag, "minutes_left": 5, "minutes": 5},
    )
    await hass.async_block_till_done()
    assert other, "the pre-completion card was not sent to the other phone"
    assert mgr._lifecycle_handover_pending is True
    await feed(hass, freezer, 500, 300)

    _starts, clears = _lifecycle(calls, tag)
    assert len(clears) == 1, clears


async def test_a_card_on_one_phone_leaves_the_other_phones_handover(
    hass: HomeAssistant, freezer
) -> None:
    """PR #558 review (rounds 10-17): start and live cards go to phones A and B,
    the pre-completion card only to A. It replaced A's start card and cancelled
    the waiting clear for both, so B kept its start card beside the live one.
    The clear now goes to B alone."""
    calls = _record(hass)
    b_calls: list[tuple[Any, dict[str, Any]]] = []

    async def _b(call: ServiceCall) -> None:
        b_calls.append((dt_util.utcnow(), dict(call.data)))

    hass.services.async_register("notify", "mobile_app_b", _b)
    phones = ["notify.mobile_app_phone", "notify.mobile_app_b"]
    mgr = await boot(hass, make_entry(hass, {
        "notify_live_services": phones,
        "notify_start_services": phones,
        "notify_finish_services": ["notify.mobile_app_phone"],
    }))
    await feed(hass, freezer, 500, 900)
    await feed(hass, freezer, 0, 300)
    await mgr.profile_store.create_profile("Cotton", mgr.profile_store.get_past_cycles()[-1]["id"])
    calls.clear()
    b_calls.clear()
    tag = mgr._lifecycle_tag

    await _until_start_card(hass, freezer, calls, tag)
    assert _lifecycle(b_calls, tag)[0], "B got no start card"
    assert mgr._lifecycle_handover_pending is True
    mgr._dispatch_notification(
        "Washer: Less than 5 minutes remaining.",
        event_type="pre_complete",
        extra_vars={"tag": tag, "minutes_left": 5, "minutes": 5},
    )
    await hass.async_block_till_done()
    await feed(hass, freezer, 500, 300)

    assert not _lifecycle(calls, tag)[1], "A's pre-completion card was cleared"
    assert len(_lifecycle(b_calls, tag)[1]) == 1, "B kept its start card"
