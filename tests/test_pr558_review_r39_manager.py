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
"""PR #558 review round 39 reproducers (manager group, item 804)."""
from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import async_fire_time_changed

from custom_components.ha_washdata.const import (
    CONF_NOTIFY_FINISH_SERVICES,
    CONF_NOTIFY_LIVE_SERVICES,
    CONF_NOTIFY_RECORDING,
    CONF_NOTIFY_RECORDING_WARN_HOURS,
    CONF_NOTIFY_UNLOAD_REPEAT,
    STATE_FINISHED,
    STATE_RUNNING,
    STATE_STARTING,
    STATE_USER_PAUSED,
)


# ── Cancel on a paused start probe retires the pause (inline 4912555539) ─────


@pytest.mark.parametrize("from_finished", [False, True], ids=["from-off", "from-finished"])
async def test_cancel_of_a_paused_start_probe_retires_its_pause(
    hass: HomeAssistant, freezer, from_finished: bool
) -> None:
    """Pause pressed on a start probe, then Cancel before it committed: the probe
    went back to Off (or Finished) with no cycle end, and the pause stayed, so the
    device showed user_paused, offered Resume, and the saved snapshot would bring
    the paused probe back after a restart."""
    from tests.real_manager import boot, feed, make_entry, record_notify  # noqa: PLC0415

    record_notify(hass)
    mgr = await boot(hass, make_entry(hass, {}))
    if from_finished:
        await feed(hass, freezer, 500, 900)
        await feed(hass, freezer, 0, 300)
        assert mgr.detector.state == STATE_FINISHED
    await feed(hass, freezer, 500, 30)
    assert mgr.detector.state == STATE_STARTING
    assert await mgr.async_pause_cycle()
    await hass.async_block_till_done()
    assert mgr.check_state() == STATE_USER_PAUSED

    assert await mgr.async_cancel_cycle()
    await hass.async_block_till_done()

    assert mgr.detector.state != STATE_STARTING
    assert mgr.is_user_paused is False
    assert mgr.check_state() != STATE_USER_PAUSED
    assert mgr.detector._verified_pause is False  # noqa: SLF001
    snap = mgr.profile_store.get_active_cycle()
    assert not (snap and snap.get("is_user_paused")), snap
    await mgr.async_shutdown()


# ── A pre-0.6.3 "Stop reminding" leaves a newer load alone (body ~10989) ─────


async def test_a_device_wide_stop_reminding_leaves_a_newer_load_alone(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """A card sent before 0.6.3 carries the device-wide id; one still on a phone
    dismissed whatever load was waiting, also one reminded since under 0.6.3."""
    from tests.test_item_752_unloaded_action import _reminded, _tap  # noqa: PLC0415

    _entry, manager, _ = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_UNLOAD_REPEAT: True}
    )
    await _tap(hass, manager._unload_dismiss_legacy_id)  # noqa: SLF001
    assert manager._unload_nag_dismissed is False  # noqa: SLF001
    await _tap(hass, manager._unload_dismiss_action_id)  # noqa: SLF001
    assert manager._unload_nag_dismissed is True  # noqa: SLF001


async def test_a_load_restored_from_a_0_6_2_record_still_takes_its_old_card(
    hass: HomeAssistant, setup_washdata_entry, freezer
) -> None:
    """The load waiting at the upgrade was reminded with the device-wide id: its
    card still stops the reminders, also after a second restart."""
    from tests.test_item_752_unloaded_action import _reminded, _tap  # noqa: PLC0415

    _entry, manager, _ = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_UNLOAD_REPEAT: True}
    )
    record = manager._clean_state_record()  # noqa: SLF001
    old = {k: record[k] for k in (
        "start", "completed", "notified", "last_nag", "nag_count", "nag_dismissed",
        "program", "detector_state",
    )}  # what 0.6.2 wrote
    assert manager._apply_clean_record(old)  # noqa: SLF001
    assert manager._apply_clean_record(manager._clean_state_record())  # noqa: SLF001
    await _tap(hass, manager._unload_dismiss_legacy_id)  # noqa: SLF001
    assert manager._unload_nag_dismissed is True  # noqa: SLF001


# ── An arrival during a start probe waits for its outcome (body ~11260) ──────


@pytest.mark.parametrize("commits", [False, True], ids=["probe-aborts", "probe-commits"])
async def test_an_arrival_during_a_start_probe_waits_for_its_outcome(
    hass: HomeAssistant, setup_washdata_entry, freezer, commits: bool
) -> None:
    """Anna waits to get home; she arrives while a start probe runs. The probe keeps
    the previous load's Clean state until it commits, and her arrival sent that
    load's reminder into a new one. Held now: an abort reminds her, a commit ends
    the wait."""
    from tests.test_item_760_remind_at_home import (  # noqa: PLC0415
        ANNA,
        _feed,
        _home_id,
        _move,
        _nags,
        _reminded,
        _tap,
    )

    _, manager, calls = await _reminded(hass, setup_washdata_entry, freezer)
    await _tap(hass, _home_id(manager, ANNA))
    await _feed(hass, freezer, 500, 30)
    assert manager.detector.state == STATE_STARTING
    assert manager.is_clean_state

    await _move(hass, ANNA, "home")

    assert len(_nags(calls[ANNA])) == 1, "reminded into a start probe"
    assert ANNA in manager._unload_home_waits  # noqa: SLF001
    if commits:
        await _feed(hass, freezer, 500, 60)
        assert manager.detector.state == STATE_RUNNING
        assert manager._unload_home_waits == {}  # noqa: SLF001
        assert len(_nags(calls[ANNA])) == 1
    else:
        await _feed(hass, freezer, 0, 30)
        assert manager.detector.state != STATE_STARTING
        assert manager.is_clean_state
        assert len(_nags(calls[ANNA])) == 2
        assert ANNA not in manager._unload_home_waits  # noqa: SLF001


# ── A recording started during the last one's save retires its warning (~13182)


@pytest.mark.parametrize("card", [False, True], ids=["card-off", "card-on"])
async def test_a_recording_started_while_the_last_one_saved_retires_its_warning(
    hass: HomeAssistant, setup_washdata_entry, freezer, card: bool
) -> None:
    """Recording A warned (on the Finish phone with the card off), then stopped,
    and B started while A's save was awaited. A's stop left the clean-up to B, and
    B dropped A's phones without clearing them: A's warning, with a Stop that no
    longer works, stayed on the phone and on the sidebar. With the card on, B's
    card replaces A's on the same tag, so nothing clears it."""
    from tests.test_issue_563_recording_notification import (  # noqa: PLC0415
        PHONE,
        _cards,
        _clears,
        _setup,
        _sidebar,
        _wait,
    )

    opts: dict[str, Any] = {
        CONF_NOTIFY_RECORDING: card,
        CONF_NOTIFY_RECORDING_WARN_HOURS: 1,
        CONF_NOTIFY_FINISH_SERVICES: [PHONE],
    }
    if not card:
        opts[CONF_NOTIFY_LIVE_SERVICES] = []
    _entry, manager, calls = await _setup(hass, setup_washdata_entry, **opts)
    await manager.async_start_recording()
    await hass.async_block_till_done()
    await _wait(hass, freezer, 3600 + 5)
    assert [c for c in _cards(calls) if "has been recording" in c.data["message"]]
    assert _sidebar(hass, manager) is not None

    real_stop = manager.recorder.stop_recording

    async def _stop_then_start() -> dict[str, Any]:
        result = await real_stop()
        await manager.async_start_recording()  # B, while A's save is awaited
        return result

    manager.recorder.stop_recording = _stop_then_start
    seen = len(calls)
    await manager.async_stop_recording()
    await hass.async_block_till_done()

    assert manager.recorder.is_recording
    after = calls[seen:]
    if card:
        assert _cards(after), "B's card"
        assert not _clears(after), "a clear could land after B's card"
    else:
        assert _clears(after), "A's warning stayed on the Finish phone"
    assert _sidebar(hass, manager) is None, "A's sidebar warning stayed"


# ── An older held Finish hands the lifecycle tag over (body ~9252) ───────────


async def test_an_older_held_finish_is_handed_over_to_the_live_card(
    hass: HomeAssistant, freezer
) -> None:
    """Nobody home: A ends (its finished card held), B starts (Live replaces cards:
    no start card on the live phone). On arrival the handover cleared the lifecycle
    tag first and A's finished card landed after it, beside B's live card for the
    whole of B. It is cleared once it has been shown the start card's minute."""
    from tests.real_manager import feed  # noqa: PLC0415
    from tests.test_issue_555_live_replaces_cards import (  # noqa: PLC0415
        PHONE,
        _cards,
        _clears,
        _record,
        _to,
        _with_profile,
    )

    calls = _record(hass)
    hass.states.async_set("person.alex", "home")
    mgr = await _with_profile(
        hass, freezer, calls, on=True,
        notify_people=["person.alex"], notify_start_services=[PHONE],
        notify_finish_services=[PHONE],
    )
    lifecycle, live = mgr._lifecycle_tag, mgr._live_notification_tag  # noqa: SLF001
    hass.states.async_set("person.alex", "not_home")
    await hass.async_block_till_done()
    await feed(hass, freezer, 500, 900)  # A
    await feed(hass, freezer, 0, 300)
    assert mgr.profile_store.get_past_cycles()[-1]["status"] == "completed"
    await feed(hass, freezer, 500, 600)  # B
    assert mgr.detector.state == STATE_RUNNING
    assert not _to(calls, "mobile_app_phone", lifecycle), "nothing reached the phone yet"
    calls.clear()

    hass.states.async_set("person.alex", "home")
    await hass.async_block_till_done()
    # The clear waits the minute, so it cannot land before the card (#553).
    assert [d["message"] for d in _to(calls, "mobile_app_phone", lifecycle)] == [
        "Washer finished (completed)."
    ]
    assert _cards(calls, "mobile_app_phone", live), "B's live card"
    await feed(hass, freezer, 500, 120, timers=True)
    freezer.tick(timedelta(seconds=5))
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()

    on_tag = _to(calls, "mobile_app_phone", lifecycle)
    assert on_tag and on_tag[-1].get("message") == "clear_notification", on_tag
    assert _clears(calls, "mobile_app_phone", lifecycle)
    await mgr.async_shutdown()


# ── Repairs: comma-separated ids and known non-button actions (button.py) ────

POWER = "sensor.washer_power"


async def test_a_comma_separated_entity_id_pressing_finish_is_listed(
    hass: HomeAssistant, setup_washdata_entry
) -> None:
    """HA splits ``entity_id: "button.x, button.y"`` when it validates the action,
    but the scan read the raw config's string as one id: the automation pressed
    Finish and Repairs did not name it."""
    from homeassistant.setup import async_setup_component  # noqa: PLC0415

    from custom_components.ha_washdata.button import async_sync_force_stop_issue  # noqa: PLC0415
    from tests.test_item_757_force_stop_repair import _finish_entity  # noqa: PLC0415

    entry = await setup_washdata_entry(power_sensor=POWER)
    finish = _finish_entity(hass, entry)
    assert await async_setup_component(hass, "automation", {"automation": [
        {
            "alias": "Abort the wash",
            "triggers": [{"trigger": "event", "event_type": "abort_wash"}],
            "actions": [{"action": "button.press",
                         "target": {"entity_id": f"button.other, {finish}"}}],
        },
        {
            "alias": "Scalar form",
            "triggers": [{"trigger": "event", "event_type": "abort_wash_2"}],
            "actions": [{"action": "button.press", "entity_id": f"{finish} , button.other"}],
        },
        {
            "alias": "Other buttons",
            "triggers": [{"trigger": "event", "event_type": "other"}],
            "actions": [{"action": "button.press",
                         "target": {"entity_id": "button.other, button.another"}}],
        },
    ]})
    await hass.async_block_till_done()
    assert async_sync_force_stop_issue(hass, entry) == ["Abort the wash", "Scalar form"]


def test_a_templated_literal_non_button_action_is_not_a_press() -> None:
    """``action: "{{ 'light.turn_on' }}"`` on the washer's area renders to a light
    action, yet the template check admitted it and the area matched: Repairs named
    an automation that never presses Finish. A template that can render to
    ``button.press``, or one that is not a fixed set of names, still counts."""
    from custom_components.ha_washdata.button import _presses, _presses_by_scope  # noqa: PLC0415

    scope = {"area_id": {"laundry"}, "floor_id": set(), "label_id": set()}
    needles = {"button.washer_finish"}
    ids = {"button.washer_finish"}

    def _step(action: str, target: dict[str, Any]) -> dict[str, Any]:
        return {"actions": [{"action": action, "target": target}]}

    area = {"area_id": "laundry"}
    named = {"entity_id": "button.washer_finish"}
    for action in (
        "{{ 'light.turn_on' }}",
        "light.turn_{{ 'on' if is_state('sun.sun', 'below_horizon') else 'off' }}",
        "{{ 'light.turn_on' if x else 'switch.turn_off' }}",
    ):
        assert _presses_by_scope(_step(action, area), scope, needles) is False, action
        assert _presses(_step(action, named), ids) is False, action
    for action in (
        "{{ 'button.press' }}",
        "button.{{ 'press' }}",
        "{{ 'light.turn_on' if x else 'button.press' }}",
        "{{ my_action }}",
        "{{ 'light.turn_on' if x else my_action }}",
        "{% if x %}button.press{% else %}light.turn_on{% endif %}",
        "{{ 'light.turn_on' ",  # unparseable: counted
    ):
        assert _presses_by_scope(_step(action, area), scope, needles) is True, action
        assert _presses(_step(action, named), ids) is True, action


# ── Diagnostics: a non-string ``source`` (body diagnostics.py ~85) ───────────


def test_a_non_string_source_is_masked_without_failing_the_download() -> None:
    """A restored settings row with ``"source": []`` raised ``TypeError`` in the
    writer check, and the diagnostics download failed."""
    from custom_components.ha_washdata.diagnostics import _redact  # noqa: PLC0415

    rows = [
        {"key": "stop_threshold_w", "old": 2, "new": 3, "source": []},
        {"key": "stop_threshold_w", "old": 2, "new": 3, "source": {"by": "x"}},
        {"source": ["user"], "timestamp": "2026-12-01T10:00:00+00:00", "value": 3},
    ]
    out = _redact({"settings_changelog": rows})
    assert [r["source"] for r in out["settings_changelog"]] == ["**REDACTED**"] * 3
    kept = _redact([{"key": "stop_threshold_w", "new": 3, "source": "user"}])
    assert kept[0]["source"] == "user"
