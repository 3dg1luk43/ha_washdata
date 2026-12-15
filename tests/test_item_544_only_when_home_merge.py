# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Register item 544: Notify Only When Home merged into the people list (0.6.3).

A set ``notify_people`` now means "notify only when one of these people is home";
the ``notify_only_when_home`` checkbox is retired. The 3.15 -> 3.16 step (and the
one-pass legacy path) keeps every configuration's behaviour: a list the flag left
off is cleared, or moved to the hidden ``notify_action_people`` when legacy
``notify_actions`` still read it for their ``person_*`` variables.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.core import HomeAssistant
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.ha_washdata import async_migrate_entry, diagnostics, ws_api
from custom_components.ha_washdata.const import (
    CONF_NOTIFY_ACTION_PEOPLE,
    CONF_NOTIFY_ACTIONS,
    CONF_NOTIFY_ONLY_WHEN_HOME,
    CONF_NOTIFY_PEOPLE,
    CONF_OFF_DELAY,
    CONF_POWER_SENSOR,
    CONFIG_ENTRY_MINOR_VERSION,
    CONFIG_ENTRY_VERSION,
    DOMAIN,
    NOTIFY_EVENT_FINISH,
    RETIRED_OPTION_KEYS,
)

from .real_manager import POWER, boot, make_entry, record_notify

ALEX = "person.alex"
ACTIONS = [{"action": "script.turn_on", "target": {"entity_id": "script.tell_alex"}}]

def _entry(
    hass: HomeAssistant,
    options: dict[str, Any],
    *,
    minor: int = 15,
    data: dict[str, Any] | None = None,
) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Washer",
        data=data if data is not None else {"name": "Washer"},
        options=dict(options),
        version=3,
        minor_version=minor,
    )
    entry.add_to_hass(hass)
    return entry


# (stored options, people after, hidden people after or None)
CASES = [
    ({CONF_NOTIFY_ONLY_WHEN_HOME: True, CONF_NOTIFY_PEOPLE: [ALEX]}, [ALEX], None),
    ({CONF_NOTIFY_ONLY_WHEN_HOME: True, CONF_NOTIFY_PEOPLE: [ALEX],
      CONF_NOTIFY_ACTIONS: ACTIONS}, [ALEX], None),
    ({CONF_NOTIFY_ONLY_WHEN_HOME: False, CONF_NOTIFY_PEOPLE: [ALEX],
      CONF_NOTIFY_ACTIONS: ACTIONS}, [], [ALEX]),
    ({CONF_NOTIFY_PEOPLE: [ALEX], CONF_NOTIFY_ACTIONS: ACTIONS}, [], [ALEX]),
    ({CONF_NOTIFY_ONLY_WHEN_HOME: False, CONF_NOTIFY_PEOPLE: [ALEX]}, [], None),
    ({CONF_NOTIFY_PEOPLE: [ALEX], CONF_NOTIFY_ACTIONS: []}, [], None),
    ({CONF_NOTIFY_ONLY_WHEN_HOME: True, CONF_NOTIFY_PEOPLE: []}, [], None),
    ({CONF_NOTIFY_ONLY_WHEN_HOME: False}, None, None),
]
IDS = [
    "on", "on_with_actions", "off_with_actions_moves", "absent_with_actions_moves",
    "off_without_actions_clears", "absent_empty_actions_clears", "on_no_people",
    "off_no_people",
]


def _check(entry: MockConfigEntry, stored: dict, people: list | None, hidden: list | None) -> None:
    assert (entry.version, entry.minor_version) == (
        CONFIG_ENTRY_VERSION, CONFIG_ENTRY_MINOR_VERSION,
    ) == (3, 17)  # 3.17 follows (item 752)
    assert CONF_NOTIFY_ONLY_WHEN_HOME not in entry.options
    assert CONF_NOTIFY_ONLY_WHEN_HOME not in entry.data
    if people is not None:
        assert entry.options[CONF_NOTIFY_PEOPLE] == people
    assert entry.options.get(CONF_NOTIFY_ACTION_PEOPLE) == hidden
    # Nothing else moves: the actions and the other settings stay as stored.
    assert entry.options[CONF_OFF_DELAY] == 120
    if CONF_NOTIFY_ACTIONS in stored:
        assert entry.options[CONF_NOTIFY_ACTIONS] == stored[CONF_NOTIFY_ACTIONS]


@pytest.mark.parametrize(("stored", "people", "hidden"), CASES, ids=IDS)
async def test_3_15_to_3_16(hass: HomeAssistant, stored, people, hidden) -> None:
    entry = _entry(
        hass, {CONF_OFF_DELAY: 120, **stored},
        data={"name": "Washer", CONF_NOTIFY_ONLY_WHEN_HOME: True},
    )
    assert await async_migrate_entry(hass, entry) is True
    _check(entry, stored, people, hidden)
    # A stray flag in data was never read: it goes, nothing else in data moves.
    assert dict(entry.data) == {"name": "Washer"}


@pytest.mark.parametrize(("stored", "people", "hidden"), CASES, ids=IDS)
async def test_a_3_11_entry_keeps_its_flag_to_the_3_16_step(
    hass: HomeAssistant, stored, people, hidden
) -> None:
    """The 3.12 step strips retired keys: without its frozen set a 3.11 entry with
    the flag on reached 3.16 with no flag and lost its presence check."""
    entry = _entry(hass, {CONF_OFF_DELAY: 120, **stored}, minor=11)
    assert await async_migrate_entry(hass, entry) is True
    _check(entry, stored, people, hidden)


@pytest.mark.parametrize(("stored", "people", "hidden"), CASES, ids=IDS)
async def test_the_one_pass_path_merges_once(
    hass: HomeAssistant, stored, people, hidden
) -> None:
    entry = _entry(
        hass,
        {CONF_POWER_SENSOR: "sensor.p", "device_type": "washing_machine",
         CONF_OFF_DELAY: 120, **stored},
        minor=5,
    )
    assert await async_migrate_entry(hass, entry) is True
    _check(entry, stored, people if people is not None else [], hidden)


@pytest.mark.parametrize("minor", [5, 11, 15])
async def test_migrating_twice_changes_nothing(hass: HomeAssistant, minor: int) -> None:
    """The merge reads an absent flag as off, so a second pass that ran it would
    clear a list that is on. It runs once, inside the versioned step."""
    entry = _entry(hass, {
        CONF_POWER_SENSOR: "sensor.p", CONF_OFF_DELAY: 120,
        CONF_NOTIFY_ONLY_WHEN_HOME: True, CONF_NOTIFY_PEOPLE: [ALEX],
    }, minor=minor)
    assert await async_migrate_entry(hass, entry) is True
    first = (dict(entry.data), dict(entry.options), entry.version, entry.minor_version)
    assert first[1][CONF_NOTIFY_PEOPLE] == [ALEX]

    assert await async_migrate_entry(hass, entry) is True
    assert (dict(entry.data), dict(entry.options), entry.version, entry.minor_version) == first


@pytest.mark.parametrize(
    ("stored", "warned"),
    [
        ({CONF_NOTIFY_PEOPLE: [ALEX]}, "was cleared"),
        ({CONF_NOTIFY_PEOPLE: [ALEX], CONF_NOTIFY_ACTIONS: ACTIONS}, "old actions keep"),
        ({CONF_NOTIFY_PEOPLE: [ALEX], CONF_NOTIFY_ONLY_WHEN_HOME: True}, None),
    ],
    ids=["cleared", "moved", "kept"],
)
@pytest.mark.parametrize("minor", [5, 15])
async def test_a_cleared_or_moved_list_is_logged(
    hass: HomeAssistant, caplog, stored, warned, minor
) -> None:
    entry = _entry(hass, {CONF_POWER_SENSOR: "sensor.p", **stored}, minor=minor)
    with caplog.at_level(logging.WARNING):
        assert await async_migrate_entry(hass, entry) is True
    lines = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    if warned is None:
        assert not [line for line in lines if "Notify Only When Home" in line]
    else:
        [line] = [line for line in lines if "Notify Only When Home" in line]
        assert warned in line and ALEX not in line  # never the ids (PR #558 review)


# ── Runtime ──────────────────────────────────────────────────────────────────


async def test_a_people_list_alone_holds_notifications(hass: HomeAssistant) -> None:
    calls = record_notify(hass)
    hass.states.async_set(ALEX, "not_home")
    mgr = await boot(hass, make_entry(hass, {CONF_NOTIFY_PEOPLE: [ALEX]}))
    assert mgr._presence_gating is True  # noqa: SLF001

    assert mgr._dispatch_notification("done", event_type=NOTIFY_EVENT_FINISH) is False  # noqa: SLF001
    await hass.async_block_till_done()
    assert calls == []
    assert len(mgr._pending_notifications) == 1  # noqa: SLF001

    hass.states.async_set(ALEX, "home")
    await hass.async_block_till_done()
    assert [c["message"] for c in calls] == ["done"]
    await mgr.async_shutdown()


async def test_no_people_never_holds(hass: HomeAssistant) -> None:
    calls = record_notify(hass)
    mgr = await boot(hass, make_entry(hass))
    assert mgr._presence_gating is False  # noqa: SLF001
    assert mgr._dispatch_notification("done", event_type=NOTIFY_EVENT_FINISH) is True  # noqa: SLF001
    await hass.async_block_till_done()
    assert [c["message"] for c in calls] == ["done"]
    await mgr.async_shutdown()


@pytest.mark.parametrize(("alex", "person"), [("home", ALEX), ("not_home", None)])
async def test_legacy_actions_read_the_hidden_people(
    hass: HomeAssistant, alex: str, person: str | None
) -> None:
    """A migrated list that only named the person in the old actions still does,
    and it holds nothing back."""
    calls = record_notify(hass)
    hass.states.async_set(ALEX, alex, {"friendly_name": "Alex"})
    entry = _entry(hass, {
        CONF_POWER_SENSOR: POWER, "device_type": "washing_machine",
        "notify_finish_services": ["notify.mobile_app_phone"],
        CONF_NOTIFY_ACTIONS: ACTIONS, CONF_NOTIFY_PEOPLE: [ALEX],
        CONF_NOTIFY_ONLY_WHEN_HOME: False,
    }, data={"name": "Washer", CONF_POWER_SENSOR: POWER})
    assert await async_migrate_entry(hass, entry) is True
    assert entry.options[CONF_NOTIFY_ACTION_PEOPLE] == [ALEX]
    mgr = await boot(hass, entry)
    assert mgr._presence_gating is False  # noqa: SLF001

    with patch.object(mgr, "_run_notification_actions", return_value=True) as run:
        assert mgr._dispatch_notification("done", event_type=NOTIFY_EVENT_FINISH) is True  # noqa: SLF001
    await hass.async_block_till_done()
    variables = run.call_args.args[0]
    assert variables["person_entity_id"] == person
    assert variables["person_name"] == ("Alex" if person else None)
    assert [c["message"] for c in calls] == ["done"]
    await mgr.async_shutdown()


async def test_the_presence_list_wins_over_the_hidden_one(hass: HomeAssistant) -> None:
    # The finish notification goes to a registered service, awaited below: an
    # unregistered one failed in a task that CI's teardown caught (PR #558).
    record_notify(hass)
    hass.states.async_set(ALEX, "home", {"friendly_name": "Alex"})
    hass.states.async_set("person.sam", "home", {"friendly_name": "Sam"})
    mgr = await boot(hass, make_entry(hass, {
        CONF_NOTIFY_ACTIONS: ACTIONS, CONF_NOTIFY_PEOPLE: ["person.sam"],
        CONF_NOTIFY_ACTION_PEOPLE: [ALEX],
    }))
    with patch.object(mgr, "_run_notification_actions", return_value=True) as run:
        mgr._dispatch_notification("done", event_type=NOTIFY_EVENT_FINISH)  # noqa: SLF001
    await hass.async_block_till_done()
    assert run.call_args.args[0]["person_entity_id"] == "person.sam"
    await mgr.async_shutdown()


# ── Settings, import, diagnostics, panel ─────────────────────────────────────


async def _save(hass: HomeAssistant, entry: MockConfigEntry, options: dict) -> MagicMock:
    connection = MagicMock()
    with patch.object(ws_api, "_record_option_changes", AsyncMock()):
        await ws_api.ws_set_options.__wrapped__(
            hass, connection, {"id": 1, "entry_id": entry.entry_id, "options": options},
        )
    connection.send_error.assert_not_called()
    return connection


def _migrated(hass: HomeAssistant, **extra: Any) -> MockConfigEntry:
    return _entry(hass, {
        CONF_OFF_DELAY: 120, CONF_NOTIFY_ACTIONS: ACTIONS, CONF_NOTIFY_PEOPLE: [],
        CONF_NOTIFY_ACTION_PEOPLE: [ALEX], **extra,
    }, minor=CONFIG_ENTRY_MINOR_VERSION, data={CONF_POWER_SENSOR: "sensor.power"})


async def test_the_hidden_list_survives_a_save_and_a_revert_of_the_actions(
    hass: HomeAssistant,
) -> None:
    """PR #558 review round 12: Convert or Remove emptied the actions and deleted
    the hidden list with them, so a settings-history Revert brought the actions
    back without their people. The list stays, inert while no action reads it."""
    entry = _migrated(hass)
    await _save(hass, entry, {CONF_OFF_DELAY: 300})
    assert entry.options[CONF_NOTIFY_ACTION_PEOPLE] == [ALEX]

    await _save(hass, entry, {CONF_NOTIFY_ACTIONS: []})
    assert entry.options[CONF_NOTIFY_ACTION_PEOPLE] == [ALEX]
    assert entry.options[CONF_OFF_DELAY] == 300

    await _save(hass, entry, {CONF_NOTIFY_ACTIONS: ACTIONS})  # the Revert
    assert entry.options[CONF_NOTIFY_ACTION_PEOPLE] == [ALEX]


async def test_a_submitted_hidden_list_is_ignored(hass: HomeAssistant) -> None:
    entry = _migrated(hass)
    await _save(hass, entry, {CONF_NOTIFY_ACTION_PEOPLE: ["person.mallory"]})
    assert entry.options[CONF_NOTIFY_ACTION_PEOPLE] == [ALEX]

    fresh = _entry(hass, {CONF_NOTIFY_ACTIONS: ACTIONS}, minor=CONFIG_ENTRY_MINOR_VERSION,
                   data={CONF_POWER_SENSOR: "sensor.power"})
    await _save(hass, fresh, {CONF_NOTIFY_ACTION_PEOPLE: ["person.mallory"]})
    assert CONF_NOTIFY_ACTION_PEOPLE not in fresh.options


async def test_a_stale_panel_cannot_save_the_flag(hass: HomeAssistant) -> None:
    entry = _migrated(hass)
    await _save(hass, entry, {CONF_NOTIFY_ONLY_WHEN_HOME: True, CONF_OFF_DELAY: 90})
    assert CONF_NOTIFY_ONLY_WHEN_HOME not in entry.options
    assert entry.options[CONF_OFF_DELAY] == 90


async def test_get_options_hides_the_hidden_list(hass: HomeAssistant) -> None:
    entry = _migrated(hass)
    sent: dict[str, Any] = {}
    with patch.object(ws_api, "_send_result", side_effect=lambda _c, _i, _n, p: sent.update(p)):
        fn = getattr(ws_api.ws_get_options, "__wrapped__", ws_api.ws_get_options)
        fn(hass, MagicMock(), {"id": 1, "entry_id": entry.entry_id})
    assert CONF_NOTIFY_ACTION_PEOPLE not in sent["options"]
    assert sent["options"][CONF_NOTIFY_ACTIONS] == ACTIONS


async def test_an_old_export_cannot_switch_gating_on(hass: HomeAssistant) -> None:
    """An export from before 0.6.3 carries the flag; people are local bindings, so
    an import never brought them, and the flag is dropped as a retired key."""
    entry = _migrated(hass)
    await ws_api.async_apply_imported_entry_options(
        hass, entry,
        {"entry_options": {CONF_NOTIFY_ONLY_WHEN_HOME: True, CONF_NOTIFY_PEOPLE: ["person.them"],
                           CONF_NOTIFY_ACTION_PEOPLE: ["person.them"], CONF_OFF_DELAY: 300}},
        "import_config",
    )
    assert CONF_NOTIFY_ONLY_WHEN_HOME not in entry.options
    assert entry.options[CONF_NOTIFY_PEOPLE] == []
    assert entry.options[CONF_NOTIFY_ACTION_PEOPLE] == [ALEX]
    assert entry.options[CONF_OFF_DELAY] == 300


def test_the_hidden_list_is_a_local_binding_and_redacted() -> None:
    assert CONF_NOTIFY_ACTION_PEOPLE in ws_api._IMPORT_LOCAL_BINDING_KEYS  # noqa: SLF001
    assert CONF_NOTIFY_ACTION_PEOPLE in diagnostics._SENSITIVE_KEYS  # noqa: SLF001
    assert CONF_NOTIFY_ONLY_WHEN_HOME in RETIRED_OPTION_KEYS


def test_the_panel_s_retired_set_matches() -> None:
    """Settings history hides Revert on a retired key; the panel keeps a copy."""
    src = (Path(__file__).resolve().parents[1] / "custom_components" / "ha_washdata"
           / "www" / "ha-washdata-panel.js").read_text(encoding="utf-8")
    body = re.search(r"const _RETIRED_OPTION_KEYS = new Set\(\[(.*?)\]\);", src, re.S)
    assert body, "the panel's _RETIRED_OPTION_KEYS is gone"
    assert set(re.findall(r"'([a-z_]+)'", body.group(1))) == RETIRED_OPTION_KEYS
    # The checkbox is gone; the people list is the setting.
    assert "key: 'notify_only_when_home'" not in src
