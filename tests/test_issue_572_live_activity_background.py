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
"""#572: a per-device background colour for the iOS Live Activity.

The Lock Screen card showed iOS's default background, which the reporter found
hard to read. ``notify_live_activity_background`` is sent as the companion app's
``background_color`` on the live updates and the #555 final update only: never on
a start or finished card, a clear, or a non-mobile target. No text colour is sent
(iOS picks one that contrasts). Real HA, real manager, schema guard running.
"""
from __future__ import annotations

from typing import Any

import pytest
from homeassistant.core import HomeAssistant
from pytest_homeassistant_custom_component.common import async_mock_service

from custom_components.ha_washdata.const import (
    CONF_NOTIFY_LIVE_ACTIVITY_BACKGROUND,
    DOMAIN,
    NOTIFY_EVENT_FINISH,
    NOTIFY_EVENT_LIVE,
    NOTIFY_EVENT_START,
)

PHONE = "notify.mobile_app_phone"
KEY = "background_color"


async def _manager(
    hass: HomeAssistant, setup_washdata_entry, background: str | None
) -> tuple[Any, list[Any]]:
    calls = async_mock_service(hass, "notify", "mobile_app_phone")
    calls_signal = async_mock_service(hass, "notify", "signal")
    options: dict[str, Any] = {
        "notify_start_services": [PHONE],
        "notify_finish_services": [PHONE, "notify.signal"],
        "notify_live_services": [PHONE],
    }
    if background is not None:
        options[CONF_NOTIFY_LIVE_ACTIVITY_BACKGROUND] = background
    entry = await setup_washdata_entry(options=options)
    mgr = hass.data[DOMAIN][entry.entry_id]
    mgr._test_signal_calls = calls_signal
    return mgr, calls


def _live(mgr: Any) -> None:
    mgr._dispatch_notification(
        "50%",
        event_type=NOTIFY_EVENT_LIVE,
        extra_vars={"tag": mgr._live_notification_tag, "live_update": True, "progress": 50},
    )


async def test_live_update_carries_the_background(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    mgr, calls = await _manager(hass, setup_washdata_entry, "#101820")
    _live(mgr)
    await hass.async_block_till_done()

    assert len(calls) == 1
    data = calls[0].data["data"]
    assert data[KEY] == "#101820"
    assert "text_color" not in data


async def test_start_finish_and_clear_carry_no_background(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    mgr, calls = await _manager(hass, setup_washdata_entry, "#101820")
    mgr._dispatch_notification("started", event_type=NOTIFY_EVENT_START)
    mgr._dispatch_notification("finished", event_type=NOTIFY_EVENT_FINISH)
    mgr._send_tag_clear(mgr._live_notification_tag)
    await hass.async_block_till_done()

    assert [c.data["message"] for c in calls] == ["started", "finished", "clear_notification"]
    for call in calls:
        assert KEY not in (call.data.get("data") or {}), call.data


async def test_the_555_final_update_carries_it_on_the_live_phone_only(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    """The finished message that becomes the live notification's last update keeps
    the activity's background; the Signal copy is a plain card."""
    mgr, calls = await _manager(hass, setup_washdata_entry, "101820")
    mgr._dispatch_notification(
        "finished", event_type=NOTIFY_EVENT_FINISH, live_final_services=[PHONE]
    )
    await hass.async_block_till_done()

    assert len(calls) == 1
    data = calls[0].data["data"]
    assert data["tag"] == mgr._live_notification_tag and data["live_update"] is True
    assert data[KEY] == "#101820"  # the hash added back
    signal = mgr._test_signal_calls
    assert [c.data["message"] for c in signal] == ["finished"]
    assert KEY not in (signal[0].data.get("data") or {})


async def test_unset_leaves_the_live_payload_unchanged(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    mgr, calls = await _manager(hass, setup_washdata_entry, None)
    _live(mgr)
    await hass.async_block_till_done()
    assert KEY not in calls[0].data["data"]


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("#101820", "#101820"),
        ("101820", "#101820"),  # pasted out of a picker without the hash
        ("  #2196F3  ", "#2196F3"),
        ("#abc", "#abc"),
        ("#80FF9800", "#80FF9800"),
        ("black", "black"),  # a CSS colour name, which the companion app accepts
        ("#12345", None),  # malformed hex: not sent
        ("#GGGGGG", None),
        ("rgb(0,0,0)", None),
        ("#black", None),
        ("", None),
        ("   ", None),
    ],
)
async def test_value_normalisation(
    hass: HomeAssistant, setup_washdata_entry, configured: str, expected: str | None
) -> None:
    mgr, calls = await _manager(hass, setup_washdata_entry, configured)
    assert mgr._live_activity_background() == expected
    _live(mgr)
    await hass.async_block_till_done()
    assert calls[0].data["data"].get(KEY) == expected
