# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""#563: a long recording rewrote its whole buffer every five minutes (54 MB per
save, about 15 GB a day). Saves now wait longer as the buffer grows, one at a time,
and are written at shutdown and at entry unload."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.ha_washdata.recorder import CycleRecorder


def _recorder(hass) -> CycleRecorder:
    rec = CycleRecorder(hass, "e563")
    rec._store.async_save = AsyncMock()  # noqa: SLF001
    rec._store.async_delay_save = MagicMock()  # noqa: SLF001
    return rec


async def test_a_short_recording_still_saves_every_five_minutes(hass) -> None:
    rec = _recorder(hass)
    await rec.start_recording()
    rec.process_reading(500.0)
    rec._store.async_delay_save.assert_called_once()  # noqa: SLF001
    assert rec._store.async_delay_save.call_args.args[1] == 300.0  # noqa: SLF001


async def test_a_huge_recording_waits_hours_between_saves(hass) -> None:
    rec = _recorder(hass)
    await rec.start_recording()
    rec._buffer = [("2026-12-01T00:00:00+00:00", 1.0)] * 1_200_000  # noqa: SLF001
    rec.process_reading(500.0)
    delay = rec._store.async_delay_save.call_args.args[1]  # noqa: SLF001
    assert delay >= 4 * 3600
    rec._buffer = [("2026-12-01T00:00:00+00:00", 1.0)] * 10_000_000  # noqa: SLF001
    assert rec.save_delay_s() == 6 * 3600


async def test_the_previous_run_counts_toward_the_wait(hass) -> None:
    """Every save rewrites the last run too: after the 54 MB run stopped, a new
    recording wrote it every five minutes again."""
    rec = _recorder(hass)
    rec._last_run = {"data": [["2026-12-01T00:00:00+00:00", 1.0]] * 1_200_000}  # noqa: SLF001
    await rec.start_recording()
    assert rec.save_delay_s() >= 4 * 3600


async def test_readings_do_not_push_a_pending_save_back(hass) -> None:
    """Each async_delay_save call restarts HA's timer: a plug reporting steadily
    would never save."""
    rec = _recorder(hass)
    await rec.start_recording()
    for _ in range(50):
        rec.process_reading(500.0)
    assert rec._store.async_delay_save.call_count == 1  # noqa: SLF001
    rec._store.async_delay_save.call_args.args[0]()  # HA writes: the data is taken  # noqa: SLF001
    rec.process_reading(500.0)
    assert rec._store.async_delay_save.call_count == 2  # noqa: SLF001


async def test_a_pending_save_is_written_at_unload(hass) -> None:
    rec = _recorder(hass)
    await rec.start_recording()
    rec._store.async_save.reset_mock()  # noqa: SLF001
    await rec.async_flush()
    rec._store.async_save.assert_not_called()  # noqa: SLF001
    rec.process_reading(500.0)
    await rec.async_flush()
    rec._store.async_save.assert_awaited_once()  # noqa: SLF001
    assert rec._store.async_save.call_args.args[0]["buffer"]  # noqa: SLF001


async def test_the_last_power_is_restored_with_the_buffer(hass) -> None:
    rec = _recorder(hass)
    rec._store.async_load = AsyncMock(return_value={  # noqa: SLF001
        "is_recording": True, "start_time": "2026-12-01T00:00:00+00:00",
        "buffer": [["2026-12-01T00:00:00+00:00", 5.0], ["2026-12-01T00:01:00+00:00", 750.0]],
        "last_run": None,
    })
    await rec.async_load()
    assert rec.last_power == 750.0


async def test_a_retired_recorder_schedules_no_save(hass) -> None:
    """After an unload flushed it, an old instance's late save would overwrite the
    file the next setup loaded and keeps recording into."""
    rec = _recorder(hass)
    await rec.start_recording()
    await rec.async_flush(retire=True)
    rec._store.async_delay_save.reset_mock()  # noqa: SLF001
    rec.process_reading(500.0)
    rec._store.async_delay_save.assert_not_called()  # noqa: SLF001
