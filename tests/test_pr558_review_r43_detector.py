# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PR #558 review round 43, detector group (register item 813)."""
from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any

import pytest
from homeassistant.core import HomeAssistant, ServiceCall
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er

from custom_components.ha_washdata.const import DOMAIN, STATE_USER_PAUSED

from .test_issue_524_door_ends_cycle import OPTS, POWER, _paused_washer, _tick
from .test_item_753_finish import T0 as T753, run  # noqa: F401 - fixture

# ── Finish: a dishwasher's kept tail keeps the newest throttled report (body
# cycle_detector.py 7328) ──


def test_a_dishwasher_finish_keeps_a_report_newer_than_every_sampled_row(run) -> None:  # noqa: F811
    """100 W sampled at 1000 s, 300 W throttled at 1001 s, Finish at 1002 s, the
    drying cap (1100 s) past the press: the report was dropped because no sampled
    row followed it, so the trace held 100 W to the press and the filed peak
    missed 300 W."""
    r = run("dishwasher")
    r.feed(100.0, 1001.0)  # rows at 0..1000 s
    r.det._matched_terminal_quiet_s = 100.0  # noqa: SLF001  (cap: 1100 s)
    r.det.note_dropped_report(300.0, T753 + timedelta(seconds=1001.0))
    end = r.press(1002.0)
    assert end["duration"] == pytest.approx(1002.0)
    pts = end["power_data"]
    assert [1001.0, 300.0] in pts
    assert pts[-1] == [1002.0, 300.0]
    assert [t for t, _p in pts] == sorted(t for t, _p in pts)
    assert end["max_power"] == pytest.approx(300.0)


# ── Finish / Cancel: a recovered report keeps its own watts (body
# cycle_detector.py 7313) ──


@pytest.mark.parametrize("press", ["finish", "cancel"])
def test_a_recovered_report_is_filed_at_its_watts_after_stop_was_raised(run, press) -> None:  # noqa: F811
    """A 6 W report the throttle dropped under a 1.2 W Stop; Stop raised to 10 W
    (an options reload keeps the detector) before the press. The trace filed it
    at 10 W, a value the sensor never reported."""
    r = run("washing_machine", matched=False)
    r.feed(100.0, 500.0)
    r.feed(0.0, 640.0)
    r.det.note_dropped_report(6.0, T753 + timedelta(seconds=655.0))
    r.det._config.stop_threshold_w = 10.0  # noqa: SLF001
    r.feed(0.0, 700.0)
    r.t = 700.0
    assert (r.det.user_stop() if press == "finish" else r.det.user_cancel()) is True
    end = r.ends[0]
    assert end["duration"] == pytest.approx(655.0)
    assert end["power_data"][-1] == [655.0, 6.0]
    assert end["max_power"] == pytest.approx(100.0)


# ── Resume Cycle: no countdown restart before the power is back (body
# sensor.py 385) ──

SWITCH = "switch.washer_plug"
CUT_OPTS = {**OPTS, "pause_cuts_power": True, "switch_entity": SWITCH}


async def test_a_resume_publishes_resumed_at_only_once_the_power_is_back(
    hass: HomeAssistant, setup_washdata_entry: Any, freezer: Any
) -> None:
    """A power reading lands while Resume's switch.turn_on is pending: the state
    sensor published ``resumed_at`` (a countdown restart) for a resume whose
    turn_on then failed, and nothing republished the paused state."""
    manager, _ends = await _paused_washer(hass, setup_washdata_entry, freezer, CUT_OPTS)

    async def turn_off(_call: ServiceCall) -> None:
        return None

    hass.services.async_register("switch", "turn_off", turn_off)
    assert await manager.async_pause_cycle()
    await _tick(hass, freezer, 120, 0.5)
    state_id = er.async_get(hass).async_get_entity_id(
        "sensor", DOMAIN, f"{manager.entry_id}_washer_state"
    )
    assert hass.states.get(state_id).state == STATE_USER_PAUSED

    entered, release = asyncio.Event(), asyncio.Event()

    async def turn_on(_call: ServiceCall) -> None:
        entered.set()
        await release.wait()
        raise HomeAssistantError("plug offline")

    hass.services.async_register("switch", "turn_on", turn_on)
    resume = hass.async_create_background_task(manager.async_resume_cycle(), "resume")
    await entered.wait()
    await _tick(hass, freezer, 30, 0.6)  # a reading while turn_on is pending
    assert "resumed_at" not in hass.states.get(state_id).attributes
    release.set()
    assert await resume is False
    await hass.async_block_till_done()
    state = hass.states.get(state_id)
    assert state.state == STATE_USER_PAUSED
    assert "resumed_at" not in state.attributes


async def test_a_resume_whose_power_comes_back_publishes_resumed_at(
    hass: HomeAssistant, setup_washdata_entry: Any, freezer: Any
) -> None:
    manager, _ends = await _paused_washer(hass, setup_washdata_entry, freezer, CUT_OPTS)

    async def ok(_call: ServiceCall) -> None:
        return None

    hass.services.async_register("switch", "turn_off", ok)
    hass.services.async_register("switch", "turn_on", ok)
    assert await manager.async_pause_cycle()
    await _tick(hass, freezer, 120, 0.5)
    assert await manager.async_resume_cycle() is True
    await hass.async_block_till_done()
    state_id = er.async_get(hass).async_get_entity_id(
        "sensor", DOMAIN, f"{manager.entry_id}_washer_state"
    )
    assert "resumed_at" in hass.states.get(state_id).attributes
