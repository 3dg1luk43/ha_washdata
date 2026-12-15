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
"""Recorder for raw cycle data in WashData."""
from __future__ import annotations

import asyncio

import copy
import logging
import math
import uuid
from datetime import datetime
from collections.abc import Callable
from typing import Any, cast

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .const import (
    STORAGE_VERSION,
    STORAGE_KEY,
)
from .log_utils import DeviceLoggerAdapter
from .profile_store import StoreRetiredError
from .time_utils import utc_now

_LOGGER = logging.getLogger(__name__)

STORAGE_KEY_RECORDER = f"{STORAGE_KEY}.recorder"


# Buffer saves while recording (audit PLATFORM-18, #563): each save rewrites the
# whole buffer and the previous run, so the wait grows with what they hold. Five
# minutes up to 25,000 samples (about 1 MB), five more per further 25,000, at most
# six hours: a 54 MB recording left running for weeks rewrote itself every five
# minutes, about 15 GB a day. HA writes a pending save at shutdown, so a clean
# restart loses nothing; a crash loses at most the wait. A write that failed is
# retried after the shortest wait, not the full one (PR #558 review).
_SAVE_MIN_DELAY_S = 300.0
_SAVE_MAX_DELAY_S = 6 * 3600.0
_SAVE_SAMPLES_PER_STEP = 25_000
# A retiring write (unload, reload) that failed is tried again this often, this far
# apart: the next setup loads the file, so a failure there loses the buffer.
_RETIRE_WRITE_ATTEMPTS = 3
_RETIRE_RETRY_DELAY_S = 1.0


class RecorderStore(Store[dict[str, Any]]):
    """Store for recorder data with migration support."""

    #: Whether the last write failed. HA logs a failed write and tells its caller
    #: nothing, so the recorder could not shorten the next wait (PR #558 review).
    last_write_failed = False
    #: Called after a failed write; the recorder schedules its retry there, as a
    #: change-only plug may send no further reading to do it (PR #558 review).
    on_write_failed: Callable[[], None] | None = None

    async def _async_write_data(self, *args: Any, **kwargs: Any) -> None:
        try:
            await super()._async_write_data(*args, **kwargs)
        except Exception:
            self.last_write_failed = True
            if self.on_write_failed is not None:
                try:
                    self.on_write_failed()
                except Exception:  # noqa: BLE001 - never mask the write's own error
                    _LOGGER.debug("Recorder retry scheduling failed", exc_info=True)
            raise
        self.last_write_failed = False

    async def _async_migrate_func(
        self,
        old_major_version: int,
        old_minor_version: int,
        old_data: dict[str, Any],
    ) -> dict[str, Any]:
        """Migrate data to the new version."""
        _LOGGER.info(
            "Migrating recorder storage from v%s to v%s",
            old_major_version,
            STORAGE_VERSION,
        )
        # Recorder data schema hasn't changed, simple pass-through is safe
        return old_data


class CycleRecorder:
    """Records raw power data without interference from detection logic."""

    def __init__(self, hass: HomeAssistant, entry_id: str, device_name: str = "") -> None:
        """Initialize the recorder."""
        self._logger = DeviceLoggerAdapter(_LOGGER, device_name)
        self.hass = hass
        self.entry_id = entry_id
        self._store = RecorderStore(hass, STORAGE_VERSION, f"{STORAGE_KEY_RECORDER}.{entry_id}")
        self._store.on_write_failed = self._retry_failed_write

        # State
        self._is_recording = False
        self._start_time: datetime | None = None
        self._buffer: list[tuple[str, float]] = []  # stored as (iso_str, power) for easy json
        self._last_run: dict[str, Any] | None = None
        # A delayed save is scheduled and has not been written yet (#563).
        self._save_pending = False
        self._pending_delay_s = 0.0
        self._last_power: float | None = None
        self._retired = False
        # This recording's id ("" when none): a Cancel confirmation names it, so
        # one opened on an earlier recording never stops the next (PR #558 review).
        self._token = ""
        # Recording seconds up to which the long-recording warning was handled
        # (announced, or skipped by a new period); None when the file predates it.
        # Kept with the recording, so a restart announces only a period it missed
        # (PR #558 review).
        self._warned_s: float | None = None
        # Saves awaited now (Stop, Discard): a retirement waits for them.
        self._saves_running = 0
        # A save cancelled before it finished (a reload cancels a notification
        # Stop waiting behind an earlier write): the file may not hold it, so the
        # next flush writes (PR #558 review).
        self._save_cancelled = False

    @property
    def is_recording(self) -> bool:
        """Return True if recording is active."""
        return self._is_recording

    @property
    def recording_token(self) -> str:
        """The running recording's id, "" when none is running."""
        return self._token if self._is_recording else ""

    @property
    def warned_s(self) -> float | None:
        """Recording seconds up to which the long-recording warning was handled;
        None when unknown (no recording, or a file from before the mark)."""
        return self._warned_s if self._is_recording else None

    def note_warned(self, seconds: float) -> None:
        """The long-recording warning handled up to ``seconds`` of this recording:
        saved within the shortest wait, as a change-only plug may send no reading
        to save it (PR #558 review)."""
        if not self._is_recording or self._retired:
            return
        self._warned_s = max(0.0, float(seconds))
        if not self._save_pending or self._pending_delay_s > _SAVE_MIN_DELAY_S:
            self._store.async_delay_save(self._data, _SAVE_MIN_DELAY_S)
            self._save_pending = True
            self._pending_delay_s = _SAVE_MIN_DELAY_S

    @property
    def start_time(self) -> datetime | None:
        """Return recording start time."""
        return self._start_time

    @property
    def current_duration(self) -> float:
        """Return current recording duration in seconds."""
        if self._start_time:
            return (utc_now() - self._start_time).total_seconds()
        return 0.0

    async def async_load(self) -> None:
        """Load state from storage."""
        data_raw = await self._store.async_load()
        data = data_raw if isinstance(data_raw, dict) else {}
        # Reset to safe defaults before applying loaded values so stale state
        # is never left in place when loaded data omits keys.
        self._is_recording = False
        self._start_time = None
        self._buffer = []
        self._last_run = None
        self._warned_s = None
        if data:
            value = data.get("is_recording", False)
            self._is_recording = value if isinstance(value, bool) else False
            start_iso = data.get("start_time")
            if isinstance(start_iso, str) and start_iso:
                parsed_time = dt_util.parse_datetime(start_iso)
                if parsed_time is not None and getattr(parsed_time, "tzinfo", None) is None:
                    self._logger.warning(
                        "Recorder state loaded naive start_time (%s); treating as invalid", start_iso
                    )
                    self._start_time = None
                else:
                    self._start_time = parsed_time
            if self._is_recording and self._start_time is None:
                self._logger.warning(
                    "Recorder state had is_recording=True with invalid start_time; restoring as not recording"
                )
                self._is_recording = False
            # The recording's own id, kept across a restart: a Stop action on a
            # warning sent before it still names this recording (PR #558 review).
            stored = data.get("token")
            if not self._is_recording:
                self._token = ""
            elif isinstance(stored, str) and stored.isalnum() and 8 <= len(stored) <= 64:
                self._token = stored
            else:
                self._token = uuid.uuid4().hex
            warned = data.get("warned_s")
            if (
                self._is_recording
                and isinstance(warned, (int, float))
                and not isinstance(warned, bool)
                and math.isfinite(warned)
                and warned >= 0
            ):
                self._warned_s = float(warned)
            buffer_raw = data.get("buffer", [])
            sanitized: list[tuple[str, float]] = []
            if isinstance(buffer_raw, list):
                for item in buffer_raw:
                    if not isinstance(item, (list, tuple)) or len(item) != 2:
                        continue
                    key, ts = item[0], item[1]
                    if not isinstance(key, str) or not key:
                        continue
                    if not isinstance(ts, (int, float)):
                        continue
                    sanitized.append((key, float(ts)))
            self._buffer = sanitized
            self._last_power = sanitized[-1][1] if sanitized else None
            last_run_raw = data.get("last_run")
            self._last_run = (
                copy.deepcopy(cast(dict[str, Any], last_run_raw))
                if isinstance(last_run_raw, dict)
                else None
            )
            self._logger.info(
                "Loaded recorder state: recording=%s, samples=%d, has_last_run=%s",
                self._is_recording,
                len(self._buffer),
                self._last_run is not None,
            )

    async def stop_recording(self) -> dict[str, Any]:
        """Stop recording and save data for processing."""
        if not self._is_recording:
            return {}

        self._logger.info("Stopping cycle recording. Total samples: %d", len(self._buffer))
        self._is_recording = False
        self._token = ""
        self._warned_s = None

        # Create output packet
        result: dict[str, Any] = {
            "start_time": self._start_time.isoformat() if self._start_time else None,
            "end_time": dt_util.now().isoformat(),
            "data": copy.deepcopy(self._buffer),
        }

        # Save as last run (persisted)
        self._last_run = copy.deepcopy(result)

        # Clear active state
        self._start_time = None
        self._buffer = []
        await self._async_save()

        return result

    @property
    def last_run(self) -> dict[str, Any] | None:
        """Return the last recorded cycle data."""
        return copy.deepcopy(self._last_run)

    async def clear_last_run(self) -> None:
        """Clear the last recorded run."""
        self._last_run = None
        await self._async_save()

    def _data(self) -> dict[str, Any]:
        """The stored state; a pending delayed save is written by this call."""
        self._save_pending = False
        return {
            "is_recording": self._is_recording,
            "token": self.recording_token,
            "warned_s": self.warned_s,
            "start_time": self._start_time.isoformat() if self._start_time else None,
            "buffer": self._buffer,
            "last_run": self._last_run,
        }

    async def _async_save(self) -> None:
        """Save state to storage now (replaces a pending delayed save)."""
        self._saves_running += 1
        try:
            await self._store.async_save(self._data())
        except asyncio.CancelledError:
            self._save_cancelled = True
            raise
        finally:
            self._saves_running -= 1
        self._save_cancelled = False

    def save_delay_s(self) -> float:
        """Seconds a save waits while recording, by the samples it rewrites (#563)."""
        last = self._last_run.get("data") if isinstance(self._last_run, dict) else None
        n = len(self._buffer) + (len(last) if isinstance(last, (list, tuple)) else 0)
        steps = max(1, -(-n // _SAVE_SAMPLES_PER_STEP))
        return min(_SAVE_MAX_DELAY_S, _SAVE_MIN_DELAY_S * steps)

    async def async_flush(self, *, retire: bool = False) -> None:
        """Write a pending delayed save now (HA stop, entry unload or reload).

        ``retire`` (unload, reload): this instance takes no more readings, so no
        save of it can be scheduled after the next setup loaded the file and
        overwrite what that one records (#563). A retiring recording always
        writes: HA may have taken the data (the flag cleared) and still be writing
        it, and the save queues behind that write, so the file holds the last
        buffer before the next setup reads it (PR #558 review). An active
        recording also always writes at HA stop: HA takes the data before its
        delayed write, so a write that failed cleared the flag and left up to six
        hours of readings unsaved (PR #558 review)."""
        if retire:
            self._retired = True
        # A Stop or Discard whose write failed left the file behind the inactive
        # state, with nothing pending: written too, or the next setup restores
        # the stopped recording or the discarded run (PR #558 review). So is one
        # still writing: this save queues behind it, so the unload returns once
        # the file holds it (PR #558 review), and one the unload cancelled.
        unsaved = (
            getattr(self._store, "last_write_failed", False) is True or self._save_cancelled
        )
        if not (self._save_pending or self._is_recording or unsaved or self._saves_running):
            return
        if not retire:
            await self._async_save()
            return
        # The next setup loads the file: a failed write is tried again with the
        # same snapshot, and the retired instance schedules nothing (PR #558 review).
        # HA's Store lets a raw OSError out (os.makedirs), not only a WriteError it
        # logs: that one is retried too; a cancellation is not caught.
        snapshot = self._data()
        for attempt in range(_RETIRE_WRITE_ATTEMPTS):
            if attempt:
                await asyncio.sleep(_RETIRE_RETRY_DELAY_S)
            try:
                await self._store.async_save(snapshot)
            except Exception:  # noqa: BLE001 - retried, then logged below
                self._logger.debug("Retiring recorder write failed", exc_info=True)
                continue
            if getattr(self._store, "last_write_failed", False) is not True:
                return
        self._logger.warning(
            "Recording could not be saved at unload; readings since the "
            "last save are lost"
        )

    async def start_recording(self, token: str | None = None) -> None:
        """Start a new recording. ``token``: its id, from the caller, which can then
        tell it from a later one if the first save raises (PR #558 review).

        Raises :class:`StoreRetiredError`, changing nothing, once a reload retired
        this recorder (:meth:`async_flush`): it takes no readings, and a Start
        that waited through the reload must not report a recording (PR #558
        review)."""
        if self._retired:
            raise StoreRetiredError
        if self._is_recording:
            self._logger.warning("Recording already in progress")
            return

        self._logger.info("Starting new cycle recording")
        # Previous recordings are kept until explicitly cleared or overwritten

        self._is_recording = True
        self._token = token or uuid.uuid4().hex
        self._warned_s = 0.0
        self._start_time = utc_now()
        self._buffer = []
        self._last_power = None
        await self._async_save()

    def _retry_failed_write(self) -> None:
        """Schedule the short retry of a failed write while recording (PR #558 review).

        A save at stop, clear or retirement replaces it; a retired instance takes
        no more readings, so it schedules none."""
        if not self._is_recording or self._retired:
            return
        self._store.async_delay_save(self._data, _SAVE_MIN_DELAY_S)
        self._save_pending = True
        self._pending_delay_s = _SAVE_MIN_DELAY_S

    def process_reading(self, power: float) -> None:
        """Process a power reading (synchronous to avoid blocking loop)."""
        if not self._is_recording or self._retired:
            return

        now = utc_now()
        # Append to buffer
        self._buffer.append((now.isoformat(), float(power)))
        self._last_power = float(power)

        # One delayed save at a time (#563): each call to async_delay_save pushes
        # the pending write later, so a steady reporter would never save.
        failed = getattr(self._store, "last_write_failed", False) is True
        if not self._save_pending or (failed and self._pending_delay_s > _SAVE_MIN_DELAY_S):
            # Flagged once the save is scheduled, so a failure leaves the next
            # reading to try again (PR #558 review). A long save scheduled while a
            # write was still failing moves to the short retry once the failure is
            # known (PR #558 review).
            delay = _SAVE_MIN_DELAY_S if failed else self.save_delay_s()
            self._store.async_delay_save(self._data, delay)
            self._save_pending = True
            self._pending_delay_s = delay

    @property
    def last_power(self) -> float | None:
        """The last power the recording took, None before its first reading."""
        return self._last_power if self._is_recording else None

