"""Cancel / Finish during a manual recording (PR #558 review, item 753).

The recorder clears its flag before it awaits the save, so a reading in that
window reaches the detector and can start a new probe. The press was for the
recording: it must not then cancel or finish the cycle that began during the save.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from custom_components.ha_washdata.const import DOMAIN, STATE_OFF, STATE_STARTING

POWER = "sensor.washer_power"
OPTS = {"min_power": 2.0, "stop_threshold_w": 4.0, "start_threshold_w": 5.0, "off_delay": 180}


@pytest.mark.parametrize("cancel", [True, False], ids=["cancel", "finish"])
async def test_press_does_not_end_a_cycle_started_during_the_save(
    hass: HomeAssistant, setup_washdata_entry, freezer, cancel: bool
) -> None:
    entry = await setup_washdata_entry(power_sensor=POWER, options=OPTS)
    manager = hass.data[DOMAIN][entry.entry_id]
    await manager.async_start_recording()
    assert manager.recorder.is_recording
    assert manager.detector.state == STATE_OFF

    real_stop = manager.recorder.stop_recording

    async def stop_with_a_start_in_the_save() -> dict[str, Any]:
        result = await real_stop()
        # A high report lands while the save is awaited.
        freezer.tick(timedelta(seconds=5))
        manager.detector.process_reading(300.0, dt_util.utcnow())
        assert manager.detector.state == STATE_STARTING
        return result

    manager.recorder.stop_recording = stop_with_a_start_in_the_save
    if cancel:
        assert await manager.async_cancel_cycle() is True
    else:
        await manager.async_terminate_cycle()
    await hass.async_block_till_done()

    assert not manager.recorder.is_recording
    assert manager.detector.state == STATE_STARTING
    assert manager.profile_store.get_past_cycles() == []
