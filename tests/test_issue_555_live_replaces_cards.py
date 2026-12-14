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
"""#555: Live Progress can replace the start and finish cards.

A phone on the Live Progress list that also gets Start and Finish cards buzzed
three times per cycle with the same news (start card, live card, finished card).
With ``notify_live_replaces_cards`` on, that phone gets no start card and no
finished card: the first live update alerts, and at a finish the live
notification itself becomes the finished message (one alerting update on its own
tag, not cleared afterwards). Every other target keeps its cards. Real manager,
real ProfileStore and detector, real notify services.
"""
from __future__ import annotations

from typing import Any

from homeassistant.core import HomeAssistant, ServiceCall

from custom_components.ha_washdata import notification_rules as notif_rules

from .real_manager import boot, feed, make_entry

PHONE = "notify.mobile_app_phone"  # Start, Finish and Live Progress
OTHER = "notify.mobile_app_b"  # Start and Finish only
CLEAR = "clear_notification"
FINISHED = "Washer finished"


def _record(hass: HomeAssistant) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def _svc(name: str):
        async def _h(call: ServiceCall) -> None:
            calls.append((name, dict(call.data)))
        return _h

    for name in ("mobile_app_phone", "mobile_app_b"):
        hass.services.async_register("notify", name, _svc(name))
    return calls


def _options(on: bool | None) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "notify_start_services": [PHONE, OTHER],
        "notify_finish_services": [PHONE, OTHER],
        "notify_live_services": [PHONE],
        "notify_finish_message": "{device} finished ({status}).",
    }
    if on is not None:
        opts["notify_live_replaces_cards"] = on
    return opts


async def _with_profile(hass: HomeAssistant, freezer, calls: list, on: bool | None, **extra: Any):
    """Boot, run one cycle and name it, so the next cycle has live progress."""
    mgr = await boot(hass, make_entry(hass, {**_options(on), **extra}))
    await feed(hass, freezer, 500, 900)
    await feed(hass, freezer, 0, 300)
    cycles = mgr.profile_store.get_past_cycles()
    assert cycles, "the learning cycle was not stored"
    await mgr.profile_store.create_profile("Cotton", cycles[-1]["id"])
    assert mgr.profile_store.has_real_profiles
    calls.clear()
    return mgr


def _to(calls: list, name: str, tag: str) -> list[dict[str, Any]]:
    """Payloads sent to ``name`` on ``tag``."""
    return [d for n, d in calls if n == name and (d.get("data") or {}).get("tag") == tag]


def _cards(calls: list, name: str, tag: str) -> list[dict[str, Any]]:
    return [d for d in _to(calls, name, tag) if d.get("message") != CLEAR]


def _clears(calls: list, name: str, tag: str) -> list[dict[str, Any]]:
    return [d for d in _to(calls, name, tag) if d.get("message") == CLEAR]


# ── The pure rule ────────────────────────────────────────────────────────────


def test_only_mobile_phones_also_on_the_live_list_are_replaced() -> None:
    services = [PHONE, OTHER, "notify.telegram", "mobile_app_c"]
    live = ["mobile_app_phone", "notify.mobile_app_c", "notify.telegram"]
    assert notif_rules.live_replaced_services(
        services, live, enabled=True, live_card=True
    ) == [PHONE, "mobile_app_c"]
    # Off, or no live card to stand in for the card: nothing is replaced.
    assert notif_rules.live_replaced_services(services, live, enabled=False, live_card=True) == []
    assert notif_rules.live_replaced_services(services, live, enabled=True, live_card=False) == []


# ── Option off: today's payloads ─────────────────────────────────────────────


async def test_option_off_keeps_the_start_and_finished_cards(hass: HomeAssistant, freezer) -> None:
    calls = _record(hass)
    mgr = await _with_profile(hass, freezer, calls, on=None)
    lifecycle, live = mgr._lifecycle_tag, mgr._live_notification_tag
    assert mgr._notify_live_replaces_cards is False

    await feed(hass, freezer, 500, 900)
    first_live = _cards(calls, "mobile_app_phone", live)[0]["data"]
    assert first_live.get("alert_once") is True
    await feed(hass, freezer, 0, 300)

    assert mgr.profile_store.get_past_cycles()[-1]["status"] == "completed"
    phone_cards = _cards(calls, "mobile_app_phone", lifecycle)
    assert [d["message"] for d in phone_cards][0] == "Washer started."
    assert phone_cards[-1]["message"] == "Washer finished (completed)."
    assert _clears(calls, "mobile_app_phone", live), "the live notification was not ended"
    assert not any(
        d["message"].startswith(FINISHED) for d in _to(calls, "mobile_app_phone", live)
    )


# ── Option on ────────────────────────────────────────────────────────────────


async def test_the_live_phone_gets_no_start_card_and_its_first_update_alerts(
    hass: HomeAssistant, freezer
) -> None:
    calls = _record(hass)
    mgr = await _with_profile(hass, freezer, calls, on=True)
    lifecycle, live = mgr._lifecycle_tag, mgr._live_notification_tag

    await feed(hass, freezer, 500, 900)

    assert not _cards(calls, "mobile_app_phone", lifecycle), "the live phone got a start card"
    assert [d["message"] for d in _cards(calls, "mobile_app_b", lifecycle)] == ["Washer started."]
    updates = [d["data"] for d in _cards(calls, "mobile_app_phone", live)]
    assert len(updates) >= 2, updates
    first, *rest = updates
    # The previous cycle's finish stays on this tag, and Android's alert_once
    # would keep the first update quiet over it.
    assert "alert_once" not in first
    assert "silent" not in first and "push" not in first
    for later in rest:
        assert later.get("alert_once") is True
        assert later.get("silent") is True


async def test_a_completed_finish_is_one_alerting_update_on_the_live_tag(
    hass: HomeAssistant, freezer, monkeypatch
) -> None:
    calls = _record(hass)
    mgr = await _with_profile(hass, freezer, calls, on=True)
    lifecycle, live = mgr._lifecycle_tag, mgr._live_notification_tag
    review = [{"action": "WD_REVIEW_X", "title": "It was Cotton"}]
    monkeypatch.setattr(mgr, "_review_actions", lambda _cid: list(review))

    await feed(hass, freezer, 500, 900)
    calls.clear()
    await feed(hass, freezer, 0, 300)

    assert mgr.profile_store.get_past_cycles()[-1]["status"] == "completed"
    on_live = _cards(calls, "mobile_app_phone", live)
    finals = [d for d in on_live if d["message"].startswith(FINISHED)]
    assert [d["message"] for d in finals] == ["Washer finished (completed)."], calls
    assert on_live[-1] is finals[0], "a live update followed the finish"
    data = finals[0]["data"]
    assert data["live_update"] is True
    assert data["actions"] == review
    for key in ("alert_once", "silent", "push", "progress", "progress_max", "chronometer", "when"):
        assert key not in data, key
    assert not _clears(calls, "mobile_app_phone", live), "the finish was cleared off the phone"
    assert not _to(calls, "mobile_app_phone", lifecycle), "a finished card went to the live phone"
    # The phone that is not on the live list keeps its finished card.
    other = _cards(calls, "mobile_app_b", lifecycle)
    assert [d["message"] for d in other] == ["Washer finished (completed)."]
    assert other[0]["data"]["actions"] == review

    # A restart or unload after the finish leaves it on the phone too.
    calls.clear()
    await mgr.async_shutdown()
    await hass.async_block_till_done()
    assert not _clears(calls, "mobile_app_phone", live), calls


async def test_an_interrupted_cycle_still_clears_the_live_notification(
    hass: HomeAssistant, freezer
) -> None:
    calls = _record(hass)
    mgr = await _with_profile(hass, freezer, calls, on=True, completion_min_seconds=600)
    live = mgr._live_notification_tag

    await feed(hass, freezer, 500, 120)
    assert _cards(calls, "mobile_app_phone", live), "no live update"
    await feed(hass, freezer, 0, 300)

    assert mgr.profile_store.get_past_cycles()[-1]["status"] == "interrupted"
    assert _clears(calls, "mobile_app_phone", live), "the live notification stayed"
    assert not any(FINISHED in str(d.get("message")) for _n, d in calls), calls


async def test_without_a_program_there_is_no_live_card_so_the_start_card_stays(
    hass: HomeAssistant, freezer
) -> None:
    """No program yet: live progress has nothing to show, so nothing replaces
    the start and finished cards."""
    calls = _record(hass)
    mgr = await boot(hass, make_entry(hass, _options(True)))
    lifecycle, live = mgr._lifecycle_tag, mgr._live_notification_tag

    await feed(hass, freezer, 500, 900)
    await feed(hass, freezer, 0, 300)

    assert not _cards(calls, "mobile_app_phone", live)
    messages = [d["message"] for d in _cards(calls, "mobile_app_phone", lifecycle)]
    assert messages == ["Washer started.", "Washer finished (completed)."]


async def test_a_finish_held_until_someone_is_home_ends_the_live_card_as_today(
    hass: HomeAssistant, freezer
) -> None:
    """A held finish replaces nothing yet: the live notification is ended at the
    end, and the finished card arrives on the lifecycle tag on arrival."""
    calls = _record(hass)
    hass.states.async_set("person.alex", "home")
    mgr = await _with_profile(hass, freezer, calls, on=True, notify_people=["person.alex"])
    lifecycle, live = mgr._lifecycle_tag, mgr._live_notification_tag

    await feed(hass, freezer, 500, 900)
    hass.states.async_set("person.alex", "not_home")
    await hass.async_block_till_done()
    calls.clear()
    await feed(hass, freezer, 0, 300)

    assert _clears(calls, "mobile_app_phone", live), "the live notification stayed"
    assert not any(FINISHED in str(d.get("message")) for _n, d in calls)
    hass.states.async_set("person.alex", "home")
    await hass.async_block_till_done()
    assert [d["message"] for d in _cards(calls, "mobile_app_phone", lifecycle)] == [
        "Washer finished (completed)."
    ]
