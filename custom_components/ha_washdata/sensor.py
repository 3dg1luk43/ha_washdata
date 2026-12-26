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
"""Sensors for WashData."""

from __future__ import annotations

from asyncio import Task
from datetime import datetime
import hashlib
import logging
import math
from typing import Any

from homeassistant.components.sensor import (
    SensorEntity,
    SensorEntityDescription,
    SensorDeviceClass,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.const import EntityCategory, UnitOfEnergy, UnitOfTime, UnitOfVolume
from homeassistant.helpers import entity_registry
from homeassistant.helpers.dispatcher import (
    async_dispatcher_connect,
    async_dispatcher_send,
)
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.util import dt as dt_util

from .time_utils import utc_now
from .const import (
    WATER_STATUS_OK,
    DOMAIN,
    SIGNAL_WASHER_UPDATE,
    CONF_EXPOSE_DEBUG_ENTITIES,
    CONF_POWER_PROFILE_INTERVAL_MIN,
    DEFAULT_POWER_PROFILE_INTERVAL_MIN,
    DEVICE_TYPE_PUMP,
    STATE_OFF,
    STATE_IDLE,
    STATE_STARTING,
    STATE_RUNNING,
    STATE_PAUSED,
    STATE_USER_PAUSED,
    STATE_ENDING,
    STATE_FINISHED,
    STATE_ANTI_WRINKLE,
    STATE_DELAY_WAIT,
    STATE_INTERRUPTED,
    STATE_FORCE_STOPPED,
    STATE_UNKNOWN,
    STATE_CLEAN,
    TRIGGER_PROGRAM_MISMATCH,
)
from .manager import WashDataManager
from .profile_store import _parse_start_dt, cycle_report_energy_wh
from .trigger_rules import trigger_offered

_LOGGER = logging.getLogger(__name__)

# Last Cycle Start: no run starts at or before it (a 0 stamp is a placeholder).
_EPOCH = datetime(1970, 1, 1, tzinfo=dt_util.UTC)

# The per-profile count sensors' own signal (register item 456). They read only
# the profile summaries and envelopes, which change at a cycle end or a profile
# edit, so rewriting all of them on every live refresh was pure cost (audit
# PERF-01). Sent by WasherProfileSensorManager when the summaries change.
SIGNAL_WASHER_PROFILES_UPDATE = "ha_washdata_profiles_update_{}"


_STATIC_DIAGNOSTIC_SUFFIXES = {
    "debug_info",
    "suggestions",
    "match_confidence",
    "top_candidates",
    "ambiguity",
}


def _profile_count_unique_id(entry_id: str, profile_name: str) -> str:
    """Build deterministic unique_id for a profile count diagnostic sensor."""
    profile_token = hashlib.sha256(profile_name.encode("utf-8")).hexdigest()[:8]
    return f"{entry_id}_profile_count_{profile_token}"


def _expected_diagnostic_unique_ids(manager: WashDataManager, entry: ConfigEntry) -> set[str]:
    """Return expected diagnostic unique_ids for this config entry."""
    expected = {
        f"{entry.entry_id}_debug_info",
        f"{entry.entry_id}_suggestions",
    }

    if entry.options.get(CONF_EXPOSE_DEBUG_ENTITIES):
        expected.update(
            {
                f"{entry.entry_id}_match_confidence",
                f"{entry.entry_id}_top_candidates",
                f"{entry.entry_id}_ambiguity",
            }
        )

    for profile in manager.profile_store.list_profiles():
        profile_name = profile.get("name")
        if isinstance(profile_name, str) and profile_name:
            expected.add(_profile_count_unique_id(entry.entry_id, profile_name))

    return expected


def cleanup_orphaned_diagnostic_entities(
    hass: HomeAssistant, manager: WashDataManager, entry: ConfigEntry
) -> int:
    """Remove stale diagnostic entities for this config entry from entity registry."""
    ent_reg = entity_registry.async_get(hass)
    expected_unique_ids = _expected_diagnostic_unique_ids(manager, entry)

    removed = 0
    entry_prefix = f"{entry.entry_id}_"
    for reg_entry in entity_registry.async_entries_for_config_entry(ent_reg, entry.entry_id):
        unique_id = reg_entry.unique_id or ""
        if not unique_id.startswith(entry_prefix):
            continue

        suffix = unique_id[len(entry_prefix) :]

        # Remove stale pump_runs_today when device type has changed away from pump.
        if suffix == "pump_runs_today" and manager.device_type != DEVICE_TYPE_PUMP:
            ent_reg.async_remove(reg_entry.entity_id)
            removed += 1
            continue
        # #579: the water sensors once the water meter is cleared.
        if suffix in WATER_SENSOR_KEYS and suffix not in _wanted_water_keys(manager):
            ent_reg.async_remove(reg_entry.entity_id)
            removed += 1
            continue

        is_diagnostic_family = (
            suffix in _STATIC_DIAGNOSTIC_SUFFIXES
            or suffix.startswith("profile_count_")
            or suffix == "wash_phase"
        )
        if not is_diagnostic_family:
            continue

        if unique_id not in expected_unique_ids:
            ent_reg.async_remove(reg_entry.entity_id)
            removed += 1

    if removed:
        _LOGGER.info(
            "Removed %s orphaned diagnostic entities for entry %s",
            removed,
            entry.entry_id,
        )
    return removed


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the sensors."""
    manager: WashDataManager = hass.data[DOMAIN][entry.entry_id]

    entities: list[SensorEntity] = [
        WasherStateSensor(manager, entry),
        WasherProgramSensor(manager, entry),
        WasherCurrentPhaseSensor(manager, entry),
        WasherTimeRemainingSensor(manager, entry),
        WasherTotalDurationSensor(manager, entry),
        WasherProgressSensor(manager, entry),
        WasherPowerSensor(manager, entry),
        WasherElapsedTimeSensor(manager, entry),
        WasherDebugSensor(manager, entry),
        WasherSuggestionsSensor(manager, entry),
        WasherCycleCountSensor(manager, entry),
        WasherEnergyTotalSensor(manager, entry),
        WasherTotalCostSensor(manager, entry),
        WasherLastCycleDurationSensor(manager, entry),
        WasherLastCycleEnergySensor(manager, entry),
        WasherLastCycleCostSensor(manager, entry),
        WasherLastCycleStartSensor(manager, entry),
    ]

    # Add pump-specific sensors
    if manager.device_type == DEVICE_TYPE_PUMP:
        entities.append(PumpRunsTodaySensor(manager, entry))

    # Water sensors (#579) only while a water meter is configured.
    entities.extend(_water_sensors(manager, entry))

    # Add debug entities if enabled
    if entry.options.get(CONF_EXPOSE_DEBUG_ENTITIES):
        entities.extend(
            [
                WasherMatchConfidenceSensor(manager, entry),
                WasherTopCandidatesSensor(manager, entry),
                WasherAmbiguitySensor(manager, entry),
            ]
        )

    async_add_entities(entities)
    manager.sensor_add_entities = async_add_entities

    # Reconcile diagnostics at startup so stale unavailable entries are auto-removed.
    cleanup_orphaned_diagnostic_entities(hass, manager, entry)

    # Initialize dynamic profile sensor manager
    profile_sensor_manager = WasherProfileSensorManager(manager, entry, async_add_entities)
    await profile_sensor_manager.async_update()
    entry.async_on_unload(profile_sensor_manager.unsubscribe)


@callback
def async_reconcile_device_type_sensors(
    hass: HomeAssistant, manager: WashDataManager, entry: ConfigEntry
) -> None:
    """Add or drop the pump-only sensor after an in-place device type change.

    Options apply through the update listener without re-running platform setup
    (audit PLATFORM-15), so a washer turned pump never got PumpRunsTodaySensor
    and a pump turned washer kept it until a restart. Removing the registry entry
    also removes the live entity.
    """
    if manager.device_type == DEVICE_TYPE_PUMP and manager.sensor_add_entities is not None:
        entity_id = entity_registry.async_get(hass).async_get_entity_id(
            "sensor", DOMAIN, f"{entry.entry_id}_pump_runs_today"
        )
        if entity_id is None or hass.states.get(entity_id) is None:
            manager.sensor_add_entities([PumpRunsTodaySensor(manager, entry)])
    # #579: the water sensors follow the water meter option the same way: added
    # when a meter is set, removed (below) when it is cleared.
    if manager.sensor_add_entities is not None:
        registry = entity_registry.async_get(hass)
        missing = [
            sensor for sensor in _water_sensors(manager, entry)
            if (eid := registry.async_get_entity_id(
                "sensor", DOMAIN, f"{entry.entry_id}_{sensor.entity_description.key}"
            )) is None or hass.states.get(eid) is None
        ]
        if missing:
            manager.sensor_add_entities(missing)
    cleanup_orphaned_diagnostic_entities(hass, manager, entry)


class WasherBaseSensor(SensorEntity):
    """Base sensor for ha_washdata."""

    _attr_has_entity_name = True
    # Pushed by the manager's update signal. Polling re-wrote every entity every
    # 30 s, idle included (audit PERF-02); only clock-driven values poll.
    _attr_should_poll = False

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize."""
        self._manager = manager
        self._entry = entry
        self._attr_device_info = {
            "identifiers": {(DOMAIN, entry.entry_id)},
            "name": entry.title,
            "manufacturer": "WashData",
        }
        self._attr_unique_id = f"{entry.entry_id}_{self.entity_description.key}"

    async def async_added_to_hass(self) -> None:
        """Register callbacks."""
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass,
                SIGNAL_WASHER_UPDATE.format(self._entry.entry_id),
                self._update_callback,
            )
        )

    @callback
    def _update_callback(self) -> None:
        """Update the sensor."""
        self.async_write_ha_state()


class WasherStateSensor(WasherBaseSensor):
    """Sensor for the washing machine state."""

    # Configuration, not state: the card reads it to find the door sensor (#580)
    # and the water entities with their unit factors and the cycle's start
    # reading (#579), which change at most once per cycle.
    _unrecorded_attributes = frozenset({
        "door_entity",
        "water_meter_entity",
        "water_flow_entity",
        "water_meter_factor",
        "water_flow_factor",
        "water_meter_unit",
        "water_flow_unit",
        "water_start_l",
    })

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the state sensor."""
        self.entity_description = SensorEntityDescription(
            key="washer_state",
            translation_key="washer_state",
            device_class=SensorDeviceClass.ENUM,
            options=[
                STATE_OFF,
                STATE_IDLE,
                STATE_STARTING,
                STATE_RUNNING,
                STATE_PAUSED,
                STATE_USER_PAUSED,
                STATE_ENDING,
                STATE_FINISHED,
                STATE_ANTI_WRINKLE,
                STATE_DELAY_WAIT,
                STATE_INTERRUPTED,
                STATE_FORCE_STOPPED,
                STATE_UNKNOWN,
                STATE_CLEAN,
            ],
        )
        super().__init__(manager, entry)

    @property
    def icon(self) -> str | None:  # type: ignore[override]
        """Return the icon."""
        dtype = self._manager.device_type
        if dtype == "dryer":
            return "mdi:tumble-dryer"
        if dtype == "dishwasher":
            return "mdi:dishwasher"
        if dtype == "pump":
            return "mdi:water-pump"
        return "mdi:washing-machine"

    @property
    def native_value(self):  # type: ignore[override]
        return self._manager.check_state()

    @property
    def extra_state_attributes(self):  # type: ignore[override]
        # No per-reading counter here (audit PLATFORM-07): `samples_recorded`
        # changed on every power reading, so each reading wrote a new state row
        # and a new attribute row to the recorder. The debug sensor keeps it.
        attrs: dict[str, Any] = {
            "current_program_guess": self._manager.current_program,
            "sub_state": self._manager.sub_state,
        }
        if self._manager.device_type == DEVICE_TYPE_PUMP:
            attrs["pump_stuck"] = self._manager.pump_stuck
        # The configured door sensor (#580): static, so the card can show the door
        # from it without a lookup of its own.
        door = getattr(self._manager, "door_sensor_entity", None)
        if isinstance(door, str) and door:
            attrs["door_entity"] = door
        # #579: what the card needs for the live water figures, only when a
        # water entity is configured.
        water = self._manager.water_live_info()
        if water:
            for key, value in water.items():
                if value is not None:
                    attrs[f"water_{key}"] = value
        # Runtime anomaly signal (visible only; never a notification). Present the
        # overrun ratio while a cycle is overrunning its usual duration so users /
        # automations can react without a push.
        anomaly = self._manager.cycle_anomaly
        if anomaly and anomaly != "none":
            attrs["cycle_anomaly"] = anomaly
            attrs["overrun_ratio"] = round(self._manager.overrun_ratio, 2)
        # Envelope position (visible only): where the run maps onto the matched
        # profile's own curve, which is independent of elapsed time and therefore
        # still meaningful when a cycle over- or under-runs its usual duration.
        # Refreshed only during the low-power phases the alignment runs in.
        envelope_position = self._manager.envelope_position
        if envelope_position is not None:
            attrs["envelope_position"] = envelope_position
        # #530: the running cycle does not look like the program picked by hand
        # (the program_mismatch trigger). Visible only; cleared with the pick and
        # at the next cycle.
        if trigger_offered(TRIGGER_PROGRAM_MISMATCH, self._manager.device_type):
            mismatch = getattr(self._manager, "program_mismatch", None)
            attrs["program_mismatch"] = isinstance(mismatch, dict)
            if isinstance(mismatch, dict):
                attrs["program_mismatch_looks_like"] = mismatch.get("looks_like")
        # Post-cycle anomaly data (underrun, energy spike/low) from last completed cycle.
        last_post = self._manager.last_cycle_post_anomaly
        if isinstance(last_post, dict):
            if last_post.get("anomaly") == "underrun":
                attrs["last_cycle_anomaly"] = "underrun"
                if "underrun_ratio" in last_post:
                    attrs["last_cycle_underrun_ratio"] = last_post["underrun_ratio"]
            if "energy_anomaly" in last_post:
                attrs["last_cycle_energy_anomaly"] = last_post["energy_anomaly"]
            if "energy_z_score" in last_post:
                attrs["last_cycle_energy_z_score"] = last_post["energy_z_score"]
        # Surface HA restart gaps recorded during the current cycle so automations
        # can see that the power trace has holes (pure metadata, never a notification).
        gaps = self._manager.restart_gaps
        if gaps:
            attrs["ha_restart_gaps"] = len(gaps)
        # Predictive-maintenance reminders (E2): event types whose cycle threshold
        # has been reached. Automatable by users; never a notification.
        maintenance_due = self._manager.maintenance_due
        if maintenance_due:
            attrs["maintenance_due"] = maintenance_due
        # The "ending" shown while the run that ended waits for its final label
        # (item 725): Finish and Cancel act on nothing there, so the card disables
        # them (PR #558 review).
        # Read as the state shows it: a hidden start probe on that ending keeps it
        # (PR #558 review).
        detector = getattr(self._manager, "detector", None)
        shows = getattr(detector, "shows_pending_end", None)
        if callable(shows) and shows() is True:
            attrs["end_label_pending"] = True
        # When the latest user pause or shown stall ended: a card opened after it
        # counts the remaining time from there, as one that saw it does (PR #558
        # review). Not before a power-cut Resume has its power back.
        resumed_at = getattr(self._manager, "countdown_resumed_at", None)
        if isinstance(resumed_at, datetime):
            attrs["resumed_at"] = resumed_at.isoformat()
        # When the open run started: with ``resumed_at`` the only moments its
        # countdown restarts, so a card opened mid-run counts a reading from before
        # the start from there and never takes a return from an ordinary pause for a
        # restart (PR #558 review).
        started = self._manager.cycle_start_time
        if isinstance(started, datetime) and self._manager.check_state() not in (
            STATE_OFF, STATE_IDLE
        ):
            attrs["started_at"] = started.isoformat()
        return attrs


class WasherProgramSensor(WasherBaseSensor):
    """Sensor for the current program."""

    # The reference-profile curve is a live forecast for energy managers; it is
    # static per profile and has no historical value, so keep it out of the
    # recorder database (still available live via state/templates/WebSocket).
    _unrecorded_attributes = frozenset({"reference_profile"})

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the program sensor."""
        self.entity_description = SensorEntityDescription(
            key="washer_program",
            translation_key="washer_program",
            icon="mdi:file-document-outline",
            device_class=SensorDeviceClass.ENUM,
        )
        super().__init__(manager, entry)

    @property
    def options(self) -> list[str] | None:  # type: ignore[override]
        """Return a list of possible options."""
        profiles = self._manager.profile_store.list_profiles()
        # Include current program if not in profiles (e.g. unknown or special states)
        options = [p["name"] for p in profiles]
        curr = self._manager.current_program
        if curr and curr not in options:
            options.append(curr)
        if "none" not in options:
            options.append("none")
        if "unknown" not in options:
            options.append("unknown")
        return options

    @property
    def native_value(self):  # type: ignore[override]
        return self._manager.current_program

    @property
    def extra_state_attributes(self):  # type: ignore[override]
        profile_name = self._manager.current_program
        if not profile_name or profile_name in ("off", "detecting...", "starting", "unknown"):
            return None

        device_type = self._manager.device_type
        if device_type:
            catalog = self._manager.list_phase_catalog(device_type)
            assigned = self._manager.get_profile_phase_ranges_for_device(
                profile_name,
                device_type,
            )
        else:
            catalog = []
            assigned = []
        catalog_view: list[dict[str, Any]] = [
            {
                "name": p.get("name"),
                "description": p.get("description", ""),
                "is_default": bool(p.get("is_default", False)),
            }
            for p in catalog
        ]

        attrs: dict[str, Any] = {
            "active_phase": self._manager.phase_description,
            "phase_catalog": catalog_view,
            "phase_ranges": assigned,
        }
        # Forward-looking reference power curve of the matched profile (issue
        # #304): a compact `[[offset_s, watts], ...]` shape energy managers can
        # slice by the live progress position to anticipate later load (e.g. a
        # heating spike). Only present once a real profile is matched - the
        # guard above already returns None while detecting/unmatched/off.
        reference = self._manager.profile_store.reference_curve(profile_name)
        if reference:
            attrs["reference_profile"] = reference
        return attrs


class WasherTimeRemainingSensor(WasherBaseSensor):
    """Sensor for estimated time remaining."""

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the time remaining sensor."""
        self.entity_description = SensorEntityDescription(
            key="time_remaining",
            translation_key="time_remaining",
            device_class=SensorDeviceClass.DURATION,
            # Declare the unit statically (not as a state-dependent property) so
            # Home Assistant always sees a duration entity and offers the
            # duration display-format options, even while the appliance is idle
            # and the value is unknown (see issue #261).
            native_unit_of_measurement="min",
            suggested_display_precision=0,
            icon="mdi:timer-sand",
        )
        super().__init__(manager, entry)

    @property
    def native_value(self):  # type: ignore[override]
        if self._manager.check_state() in (
            STATE_OFF, STATE_IDLE, STATE_ANTI_WRINKLE, STATE_DELAY_WAIT
        ):
            return None
        if self._manager.time_remaining is not None:
            return int(self._manager.time_remaining / 60)
        return None


class WasherTotalDurationSensor(WasherBaseSensor):
    """Sensor for total predicted duration."""

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the total duration sensor."""
        self.entity_description = SensorEntityDescription(
            key="total_duration",
            translation_key="total_duration",
            device_class=SensorDeviceClass.DURATION,
            # See WasherTimeRemainingSensor / issue #261: keep the unit static so
            # the duration display-format options are available even while idle.
            native_unit_of_measurement="min",
            suggested_display_precision=0,
            icon="mdi:timer-check-outline",
        )
        super().__init__(manager, entry)

    @property
    def native_value(self):  # type: ignore[override]
        if self._manager.check_state() in (STATE_OFF, STATE_IDLE):  # idle: #452
            return None
        if self._manager.total_duration:
            return int(self._manager.total_duration / 60)
        return None

    # No `last_updated` attribute any more (audit PERF-13): it was stamped on every
    # estimate, so the entity wrote a state_changed event, i.e. one recorder row,
    # every 5 s even while the whole-minute value stood still. An unrecorded
    # attribute would not help: the recorder writes a row for every state_changed.
    # The entity's own `last_changed` says when the total last moved.


def _whole_percent(value: Any) -> int | None:
    """Progress rounded half-up to a whole percent (the card's Math.round)."""
    if value is None:
        return None
    try:
        pct = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(pct):
        return None
    return int(math.floor(pct + 0.5))


class WasherProgressSensor(WasherBaseSensor):
    """Sensor for cycle progress percentage.

    The state is a whole percent (audit PERF-13): as a raw float it changed on
    every estimate, and every state_changed event is a recorder row. The panel
    reads the unrounded figure over the WS API, not from this entity.
    """

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the progress sensor."""
        self.entity_description = SensorEntityDescription(
            key="cycle_progress",
            translation_key="cycle_progress",
            native_unit_of_measurement="%",
            suggested_display_precision=0,
            icon="mdi:progress-clock",
        )
        super().__init__(manager, entry)
        # The projection attributes, refreshed when the shown percent moves.
        self._attrs_key: tuple[Any, ...] | None = None
        self._attrs: dict[str, float] | None = None

    @property
    def native_value(self):  # type: ignore[override]
        return _whole_percent(self._manager.cycle_progress)

    @property
    def extra_state_attributes(self):  # type: ignore[override]
        """Expose the live projected total energy/cost for the running cycle.

        Derived from accumulated energy and the (ML-blended) progress estimate.
        Keys are present only while a projection is available, so the attributes
        stay clean when idle or early in a cycle.

        Refreshed when the shown percent changes or a projection appears or goes,
        not on every estimate: the projection moves with each reading, so it would
        otherwise write the state_changed row the whole-percent state saves.
        """
        projected_wh = self._manager.projected_energy_wh
        projected_cost = self._manager.projected_cost
        key = (self.native_value, projected_wh is None, projected_cost is None)
        if key != self._attrs_key:
            attrs: dict[str, float] = {}
            if projected_wh is not None:
                attrs["projected_energy_kwh"] = round(float(projected_wh) / 1000.0, 3)
            if projected_cost is not None:
                attrs["projected_cost"] = round(float(projected_cost), 2)
            self._attrs_key = key
            self._attrs = attrs or None
        return self._attrs


class WasherPowerSensor(WasherBaseSensor):
    """Sensor for current power usage."""

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the power sensor."""
        self.entity_description = SensorEntityDescription(
            key="current_power",
            translation_key="current_power",
            native_unit_of_measurement="W",
            device_class=SensorDeviceClass.POWER,
            icon="mdi:flash",
        )
        super().__init__(manager, entry)

    @property
    def native_value(self):  # type: ignore[override]
        return self._manager.current_power


class WasherElapsedTimeSensor(WasherBaseSensor):
    """Sensor for elapsed cycle time."""

    # Elapsed time advances with the clock even when a quiet plug sends nothing.
    _attr_should_poll = True

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the elapsed time sensor."""
        self.entity_description = SensorEntityDescription(
            key="elapsed_time",
            translation_key="elapsed_time",
            native_unit_of_measurement="s",
            device_class=SensorDeviceClass.DURATION,
            # Shown in minutes like time remaining / total duration (#232). The
            # native unit stays seconds: HA applies a suggested unit only when the
            # entity is first registered, so an existing entity keeps the unit its
            # history and automations use (no state_class, so no statistics) until
            # its owner picks another one in the entity settings, which HA converts.
            suggested_unit_of_measurement="min",
            suggested_display_precision=0,
            icon="mdi:timer-outline",
        )
        super().__init__(manager, entry)

    @property
    def native_value(self):  # type: ignore[override]
        if self._manager.check_state() in (STATE_OFF, STATE_IDLE):  # idle: #452
            return 0
        start = self._manager.cycle_start_time
        if start:
            # Whole minutes (audit PLATFORM-07): to the second it changed on every
            # state write, one recorder row per power reading. UTC, like every
            # interval (DST).
            delta = utc_now() - dt_util.as_utc(start)
            return int(delta.total_seconds()) // 60 * 60
        return 0


class WasherDebugSensor(WasherBaseSensor):
    """Sensor for internal debug information."""

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        """Initialize the debug sensor."""
        self.entity_description = SensorEntityDescription(
            key="debug_info",
            translation_key="debug_info",
            icon="mdi:bug",
            entity_registry_enabled_default=False,  # Hidden by default
            entity_category=EntityCategory.DIAGNOSTIC,
        )
        super().__init__(manager, entry)

    @property
    def native_value(self):  # type: ignore[override]
        return self._manager.check_state()

    @property
    def extra_state_attributes(self):  # type: ignore[override]
        """Return various internal states for debugging."""
        detector = self._manager.detector
        stats = self._manager.sample_interval_stats
        # pylint: disable=protected-access
        # The confidence comes from the same result as top_candidates and
        # last_match_details (audit MATCH-DECIDE-14), not the committed program's
        # `_last_match_confidence`, which moves only when the switching rules commit
        # or re-confirm the program.
        # That one is still the Match Confidence sensor's state; it is the fallback
        # here only while there is no result to describe.
        last = getattr(self._manager, "_last_match_result", None)
        attrs: dict[str, Any] = {
            "sub_state": detector.sub_state,
            "match_confidence": (
                float(getattr(last, "confidence", 0.0) or 0.0)
                if last is not None
                else getattr(self._manager, "_last_match_confidence", 0.0)
            ),
            "cycle_id": getattr(detector, "_current_cycle_start", None),
            "samples": detector.samples_recorded,
            "energy_accum": getattr(detector, "_energy_since_idle_wh", 0.0),
            "time_below": getattr(detector, "_time_below_threshold", 0.0),
            "sampling_p95": stats.get("p95"),
            "noise_events": len(getattr(self._manager, "_noise_events", [])),
            "top_candidates": self._manager.top_candidates,
            "last_match_details": self._manager.last_match_details,
        }
        return attrs


class WasherMatchConfidenceSensor(WasherBaseSensor):
    """Sensor for profile match confidence."""

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="match_confidence",
            translation_key="match_confidence",
            icon="mdi:chart-bar",
            state_class="measurement",
            native_unit_of_measurement="%",
            entity_category=EntityCategory.DIAGNOSTIC,
        )
        super().__init__(manager, entry)

    @property
    def native_value(self):  # type: ignore[override]
        conf = getattr(self._manager, "_last_match_confidence", 0.0)
        return int(conf * 100)


class WasherTopCandidatesSensor(WasherBaseSensor):
    """Sensor showing top matching candidates."""

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="top_candidates",
            translation_key="top_candidates",
            icon="mdi:format-list-numbered",
            entity_category=EntityCategory.DIAGNOSTIC,
        )
        super().__init__(manager, entry)

    @property
    def native_value(self):  # type: ignore[override]
        candidates = self._manager.top_candidates
        if not candidates:
            return "none"
        # Return simplified string: "Name (Score), Name (Score)"
        return ", ".join([f"{c['name']} ({c['score']:.2f})" for c in candidates[:3]])

    @property
    def extra_state_attributes(self):  # type: ignore[override]
        return {"candidates": self._manager.top_candidates}


class WasherAmbiguitySensor(WasherBaseSensor):
    """Diagnostic sensor for how ambiguous the last profile match was.

    Reports the score margin between the top-1 and top-2 candidates as a
    percentage: a small margin means the matcher could not confidently
    distinguish the best profile from the runner-up.
    """

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="ambiguity",
            translation_key="ambiguity",
            icon="mdi:help-rhombus-outline",
            state_class=SensorStateClass.MEASUREMENT,
            native_unit_of_measurement="%",
            entity_category=EntityCategory.DIAGNOSTIC,
        )
        super().__init__(manager, entry)

    @property
    def native_value(self):  # type: ignore[override]
        margin = self._manager.last_ambiguity_margin
        if margin is None:
            return None
        return round(float(margin) * 100, 1)

    @property
    def extra_state_attributes(self):  # type: ignore[override]
        return {"is_ambiguous": self._manager.match_ambiguity}


class WasherCurrentPhaseSensor(WasherBaseSensor):
    """Sensor for the current detected phase."""

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="current_phase",
            translation_key="current_phase",
            icon="mdi:water-sync",
        )
        super().__init__(manager, entry)

    @property
    def native_value(self):  # type: ignore[override]
        return self._manager.phase_description


class WasherProfileCountSensor(WasherBaseSensor):
    """Diagnostic sensor showing cycle count for a specific profile."""

    def __init__(
        self, manager: WashDataManager, entry: ConfigEntry, profile_name: str, count: int
    ) -> None:
        """Initialize."""
        self._profile_name = profile_name
        self._profile_token = hashlib.sha256(
            profile_name.encode("utf-8")
        ).hexdigest()[:8]
        # We store initial count, but update callback will refresh it
        self._count = count

        self.entity_description = SensorEntityDescription(
            key=f"profile_count_{self._profile_token}",
            translation_key="profile_cycle_count",
            icon="mdi:counter",
            state_class="total",
            entity_category=EntityCategory.DIAGNOSTIC,
        )
        self._attr_translation_placeholders = {"profile_name": profile_name}
        super().__init__(manager, entry)
        # Override unique ID to be profile specific
        self._attr_unique_id = f"{entry.entry_id}_profile_count_{self._profile_token}"

    # One state write reads `available`, `native_value` and
    # `extra_state_attributes`; take one profile snapshot for all three instead of
    # three lookups per write (audit PERF-01).
    _write_snapshot: dict[str, Any] | None = None
    _write_snapshot_valid: bool = False

    def _profile(self) -> dict[str, Any] | None:
        if self._write_snapshot_valid:
            return self._write_snapshot
        return self._manager.profile_store.get_profile(self._profile_name)

    async def async_added_to_hass(self) -> None:
        """Listen to the profiles signal, not the live one (register item 456)."""
        self.async_on_remove(
            async_dispatcher_connect(
                self.hass,
                SIGNAL_WASHER_PROFILES_UPDATE.format(self._entry.entry_id),
                self._update_callback,
            )
        )

    @callback
    def _update_callback(self) -> None:
        """Write state from a single profile snapshot."""
        self._write_snapshot = self._manager.profile_store.get_profile(self._profile_name)
        self._write_snapshot_valid = True
        try:
            self.async_write_ha_state()
        finally:
            self._write_snapshot = None
            self._write_snapshot_valid = False

    @property
    def native_value(self) -> int:  # type: ignore[override]
        """Return the cycle count."""
        # Fetch fresh count from store if available
        profile = self._profile()
        if profile:
            return profile.get("cycle_count", 0)
        return 0

    @property
    def available(self) -> bool:  # type: ignore[override]
        """Return True if profile still exists."""
        return self._profile() is not None

    @property
    def extra_state_attributes(self) -> dict[str, Any] | None:  # type: ignore[override]
        """Return profile statistics."""
        profile = self._profile()
        if not profile:
            return None

        avg_energy = profile.get("avg_energy")
        count = profile.get("cycle_count", 0)
        total_energy = (avg_energy * count) if avg_energy is not None else None
        duration_std_dev = profile.get("duration_std_dev")
        consistency_min = (
            float(duration_std_dev) / 60.0
            if isinstance(duration_std_dev, (int, float))
            else None
        )

        # Helper to format duration
        def _to_min(sec: float) -> int:
            return int(sec / 60) if sec else 0

        # power_profile bucket size (minutes) is configurable (#367); default 15.
        # Clamp to >=1 (get_profile_power_profile returns [] for interval <= 0).
        interval_min = DEFAULT_POWER_PROFILE_INTERVAL_MIN
        try:
            interval_min = int(
                self._entry.options.get(
                    CONF_POWER_PROFILE_INTERVAL_MIN, DEFAULT_POWER_PROFILE_INTERVAL_MIN
                )
            )
        except (TypeError, ValueError, OverflowError):
            interval_min = DEFAULT_POWER_PROFILE_INTERVAL_MIN
        interval_min = max(1, interval_min)

        return {
            "average_consumption_kwh": avg_energy,
            "total_consumption_kwh": total_energy,
            "last_run": profile.get("last_run"),
            "average_length_min": _to_min(profile.get("avg_duration", 0)),
            "min_length_min": _to_min(profile.get("min_duration", 0)),
            "max_length_min": _to_min(profile.get("max_duration", 0)),
            "consistency_min": consistency_min,
            # Average power (W) per configured interval of this profile's learned shape,
            # e.g. [2200, 2200, 800, ...] - the flat array external planners such
            # as tibber_prices' `power_profile` consume to pick the cheapest run
            # window (issue #272). Empty until the profile has a learned envelope.
            # Refreshes with the profile: the envelope is rebuilt on each new
            # labelled cycle, which bumps this sensor's cycle_count state.
            "power_profile": self._manager.profile_store.get_profile_power_profile(
                self._profile_name, interval_s=interval_min * 60.0
            ),
            "power_profile_interval_min": interval_min,
        }


class WasherProfileSensorManager:
    """Manages dynamic profile sensors."""

    def __init__(
        self,
        manager: WashDataManager,
        entry: ConfigEntry,
        async_add_entities: AddEntitiesCallback,
    ) -> None:
        """Initialize."""
        self._manager = manager
        self._entry = entry
        self._async_add_entities = async_add_entities
        self._sensors: dict[str, WasherProfileCountSensor] = {}

        # Determine the signal string. It must match SIGNAL_WASHER_UPDATE from const.py
        # which is "washdata_update_{}"
        self._signal = SIGNAL_WASHER_UPDATE.format(entry.entry_id)
        self._update_task: Task[None] | None = None
        self._pending_update: bool = False
        # The summaries revision last acted on; held, so `is` stays meaningful.
        # Seeded with today's: the sensors about to be created are written from it.
        self._seen_revision: object | None = None
        try:
            self._seen_revision = manager.profile_store.profile_summaries_revision()
        except Exception:  # noqa: BLE001 - None just means "refresh on first notify"
            self._seen_revision = None

        # Every live refresh comes through here; it is turned into the profiles
        # signal only when the profile summaries actually changed.
        self._unsub_dispatcher = async_dispatcher_connect(
            manager.hass,
            self._signal,
            self._update_callback,
        )

        # Handle stale diagnostics that were left in registry by previous naming schemes
        # or profile renames. Run once at initialization instead of on every update.
        cleanup_orphaned_diagnostic_entities(
            self._manager.hass, self._manager, self._entry
        )

    def unsubscribe(self) -> None:
        """Remove the dispatcher subscription."""
        if self._unsub_dispatcher:
            self._unsub_dispatcher()
            self._unsub_dispatcher = None

        # Prevent queued follow-up refreshes after teardown.
        self._pending_update = False
        if self._update_task and not self._update_task.done():
            self._update_task.cancel()
        self._update_task = None

    @callback
    def _update_callback(self) -> None:
        """Handle updates: act only when the profile summaries changed."""
        try:
            revision = self._manager.profile_store.profile_summaries_revision()
        except Exception:  # noqa: BLE001 - a failed check must not freeze the sensors
            revision = object()
        if revision is self._seen_revision:
            return
        self._seen_revision = revision
        async_dispatcher_send(
            self._manager.hass,
            SIGNAL_WASHER_PROFILES_UPDATE.format(self._entry.entry_id),
        )
        if self._update_task and not self._update_task.done():
            self._pending_update = True
            return

        task = self._manager.hass.async_create_task(self.async_update())
        self._update_task = task

        def _clear_update_task(done_task: Task[Any]) -> None:
            if self._update_task is done_task:
                self._update_task = None
                if self._unsub_dispatcher is not None and self._pending_update:
                    self._pending_update = False
                    follow = self._manager.hass.async_create_task(self.async_update())
                    self._update_task = follow
                    follow.add_done_callback(_clear_update_task)

        task.add_done_callback(_clear_update_task)

    async def async_update(self) -> None:
        """Reflect profile changes in sensors."""
        profiles = self._manager.profile_store.list_profiles()
        current_names = {p["name"] for p in profiles}
        existing_names = set(self._sensors.keys())

        # Add new
        new_names = current_names - existing_names
        new_entities: list[SensorEntity] = []
        for name in new_names:
            p_data = self._manager.profile_store.get_profile(name)
            count = p_data.get("cycle_count", 0) if p_data else 0
            sensor = WasherProfileCountSensor(self._manager, self._entry, name, count)
            self._sensors[name] = sensor
            new_entities.append(sensor)

        if new_entities:
            self._async_add_entities(new_entities)

        # Remove old (if profile deleted)
        removed_names = existing_names - current_names

        if removed_names:
            ent_reg = entity_registry.async_get(self._manager.hass)
            for name in removed_names:
                sensor = self._sensors.pop(name)
                # Remove from Entity Registry if registered
                if sensor.entity_id:
                    if ent_reg.async_get(sensor.entity_id):
                        ent_reg.async_remove(sensor.entity_id)
                    else:
                        # Fallback for non-registered entities that were attached.
                        if sensor.hass:
                            try:
                                await sensor.async_remove()
                            except Exception as err:  # pylint: disable=broad-exception-caught
                                _LOGGER.debug(
                                    "Failed to remove sensor '%s' via fallback path: %s",
                                    name,
                                    err,
                                )


class WasherSuggestionsSensor(WasherBaseSensor):
    """Sensor for learned settings suggestions."""

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="suggestions",
            translation_key="suggestions",
            icon="mdi:lightbulb-on-outline",
            entity_category=EntityCategory.DIAGNOSTIC,
        )
        super().__init__(manager, entry)

    def _visible(self) -> dict[str, Any]:
        """What the Settings list shows: the one shared filter (audit 2026-11-16).

        This sensor kept its own key list, which counted a retired key, missed
        others and counted entries already applied by hand, so its badge (and any
        automation on it) stayed on while the panel showed nothing.
        """
        from .ws_api import _visible_suggestions  # noqa: PLC0415 - avoids a module cycle

        entry = self._manager.config_entry
        merged = {**entry.data, **entry.options}
        try:
            rows = _visible_suggestions(
                self._manager.profile_store, merged, self._manager.device_type
            )
        except Exception:  # pylint: disable=broad-exception-caught
            return {}
        return {key: item for key, item, _sug, _cur in rows}

    @property
    def native_value(self):  # type: ignore[override]
        # Kept for the attributes HA reads next in the same state write, so the
        # shared filter runs once per write, not twice (review of PR #529).
        self._visible_rows = self._visible()
        return len(self._visible_rows)

    @property
    def extra_state_attributes(self):  # type: ignore[override]
        visible = self.__dict__.pop("_visible_rows", None)
        if visible is None:
            visible = self._visible()
        count = len(visible)
        applicable_keys = sorted(visible)

        attrs: dict[str, Any] = {
            "has_actionable_suggestions": count > 0,
            "suggestions_count": count,
            "suggested_option_keys": applicable_keys,
            "suggestions": visible,
        }
        return attrs


class PumpRunsTodaySensor(WasherBaseSensor):
    """Sensor reporting how many pump cycles occurred in the last 24 hours.

    Only created when device type is ``pump``.
    """
    # A rolling 24 h count: runs age out with the clock, not with an update.
    _attr_should_poll = True

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="pump_runs_today",
            translation_key="pump_runs_today",
            icon="mdi:counter",
            native_unit_of_measurement="cycles",
        )
        super().__init__(manager, entry)

    @property
    def native_value(self) -> int:  # type: ignore[override]
        return self._manager.pump_runs_today


class WasherCycleCountSensor(WasherBaseSensor):
    """Odometer: how many cycles this appliance has run, ever.

    Reports the monotonic lifetime counter, not ``len(stored history)`` (#414). The
    stored-history number shrinks when the user deletes a record (and was capped at
    200 until 0.5.8), so as a state it was unusable for the thing people build on it:
    an "every N cycles" maintenance schedule, whether WashData's own reminders or an
    external integration's. The old number is still available as the
    ``stored_cycles`` attribute.
    """

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="cycle_count",
            translation_key="cycle_count",
            icon="mdi:counter",
            native_unit_of_measurement="cycles",
            # TOTAL, not TOTAL_INCREASING, even though the odometer only rises on its
            # own. The user can correct it downward (WS set_lifetime_cycle_count ->
            # set_lifetime_cycle_count(force=True)), and TOTAL_INCREASING reads any
            # decrease as a meter reset: correcting 500 down to 300 makes the
            # long-term sum absorb the new reading whole, recording 300 cycles that
            # were never run. TOTAL applies the -200 the correction actually means.
            # No last_reset: the sum accumulates continuously.
            state_class=SensorStateClass.TOTAL,
        )
        super().__init__(manager, entry)

    @property
    def native_value(self) -> int:  # type: ignore[override]
        return self._manager.lifetime_cycle_count

    @property
    def extra_state_attributes(self) -> dict[str, Any] | None:  # type: ignore[override]
        """The retained-history count the state used to report, and how often the
        appliance runs (#542): ``cycles_last_30_days``, ``cycles_last_365_days``,
        ``cycles_per_week_90d``, ``median_days_between_cycles_90d``."""
        return {"stored_cycles": self._manager.cycle_count, **self._manager.usage_attributes()}

    async def async_added_to_hass(self) -> None:
        """Also refresh every hour: the rolling windows move without a cycle, and a
        silent plug sends no power event to refresh on (PR #558 review). An
        unchanged state and attributes write nothing."""
        await super().async_added_to_hass()
        from homeassistant.helpers.event import async_track_time_change  # pylint: disable=import-outside-toplevel

        self.async_on_remove(async_track_time_change(
            self.hass, self._window_refresh, minute=0, second=30
        ))

    @callback
    def _window_refresh(self, _now: Any) -> None:
        # Recompute, not reuse: the cache's hourly deadline can fall a moment
        # after this tick (PR #558 review).
        self._manager.refresh_usage_attributes()
        self.async_write_ha_state()


class WasherEnergyTotalSensor(WasherBaseSensor):
    """Lifetime-accumulating energy meter for the HA Energy dashboard."""

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="energy_total",
            translation_key="energy_total",
            device_class=SensorDeviceClass.ENERGY,
            state_class=SensorStateClass.TOTAL_INCREASING,
            native_unit_of_measurement=UnitOfEnergy.KILO_WATT_HOUR,
            suggested_display_precision=3,
            icon="mdi:lightning-bolt",
        )
        super().__init__(manager, entry)

    @property
    def native_value(self) -> float:  # type: ignore[override]
        return self._manager.lifetime_energy_kwh


class WasherTotalCostSensor(WasherBaseSensor):
    """What every run has cost, in HA's currency (#501 follow-up).

    A running total for long-term statistics: each stored run's cost is added
    once at its end, starting from the costs already on record. TOTAL without
    last_reset, like the cycle count: Last Cycle Cost follows edits to that
    cycle (a delete shows the one before), so a last_reset on it would count a
    run twice. Unknown until a run had a cost.
    """

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="total_cost",
            translation_key="total_cost",
            device_class=SensorDeviceClass.MONETARY,
            state_class=SensorStateClass.TOTAL,
            suggested_display_precision=2,
            icon="mdi:cash-multiple",
        )
        super().__init__(manager, entry)

    @property
    def native_unit_of_measurement(self) -> str | None:  # type: ignore[override]
        # The currency is the unit: a change in HA's general settings shows at
        # the next refresh.
        return self._manager.hass.config.currency

    @property
    def native_value(self) -> float | None:  # type: ignore[override]
        return self._manager.lifetime_cost


def _finite(value: Any) -> float | None:
    """``value`` as a finite float, else None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


class WasherLastCycleSensor(WasherBaseSensor):
    """One figure of the newest stored run (#501): duration, energy or cost.

    Read from the store (``ProfileStore.last_finished_cycle``), not restored, so it
    survives a restart and follows a delete, trim, merge or relabel of that cycle.
    The live refresh fires on every power reading, so the entity writes only when
    its figure or attributes moved.
    """

    # The device page's Diagnostic section; still enabled by default.
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        super().__init__(manager, entry)
        self._written_key: tuple[Any, ...] | None = None

    def _cycle(self) -> dict[str, Any] | None:
        return self._manager.profile_store.last_finished_cycle()

    def _figure(self, cycle: dict[str, Any]) -> float | int | None:
        raise NotImplementedError

    def _write_key(self) -> tuple[Any, ...] | None:
        cycle = self._cycle()
        if cycle is None:
            return None
        return (
            self._figure(cycle), cycle.get("id"), cycle.get("profile_name"),
            cycle.get("status"), cycle.get("start_time"), cycle.get("end_time"),
        )

    async def async_added_to_hass(self) -> None:
        """Remember what the first write (right after this) shows."""
        await super().async_added_to_hass()
        self._written_key = self._write_key()

    @callback
    def _update_callback(self) -> None:
        key = self._write_key()
        if key == self._written_key:
            return
        self._written_key = key
        self.async_write_ha_state()

    @property
    def native_value(self) -> float | int | None:  # type: ignore[override]
        cycle = self._cycle()
        return None if cycle is None else self._figure(cycle)

    @property
    def extra_state_attributes(self) -> dict[str, Any] | None:  # type: ignore[override]
        cycle = self._cycle()
        if cycle is None:
            return None
        return {
            "cycle_id": cycle.get("id"),
            "program": cycle.get("profile_name"),
            "status": cycle.get("status"),
            "started_at": cycle.get("start_time"),
            "ended_at": cycle.get("end_time"),
        }


class WasherLastCycleDurationSensor(WasherLastCycleSensor):
    """How long the last run took, in whole minutes like the other durations."""

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="last_cycle_duration",
            translation_key="last_cycle_duration",
            device_class=SensorDeviceClass.DURATION,
            native_unit_of_measurement=UnitOfTime.MINUTES,
            suggested_display_precision=0,
            icon="mdi:timer-check-outline",
        )
        super().__init__(manager, entry)

    def _figure(self, cycle: dict[str, Any]) -> int | None:
        seconds = _finite(cycle.get("duration"))
        if seconds is None or seconds < 0:
            return None
        return int(math.floor(seconds / 60.0 + 0.5))


class WasherLastCycleEnergySensor(WasherLastCycleSensor):
    """The last run's energy: the figure the panel shows (meter, else integrated).

    No state class: a per-cycle figure is neither a measurement (which the energy
    device class refuses) nor a meter; ``energy_total`` is the meter.
    """

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="last_cycle_energy",
            translation_key="last_cycle_energy",
            device_class=SensorDeviceClass.ENERGY,
            native_unit_of_measurement=UnitOfEnergy.KILO_WATT_HOUR,
            suggested_display_precision=2,
            icon="mdi:lightning-bolt-outline",
        )
        super().__init__(manager, entry)

    def _figure(self, cycle: dict[str, Any]) -> float | None:
        return round(cycle_report_energy_wh(cycle) / 1000.0, 3)


class WasherLastCycleStartSensor(WasherLastCycleSensor):
    """When the last run started, as a timestamp (#501 follow-up).

    Dashboard cards that show "last washed" take an entity whose state is a
    datetime; the other last-cycle sensors only carry it as an attribute.
    """

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="last_cycle_start",
            translation_key="last_cycle_start",
            device_class=SensorDeviceClass.TIMESTAMP,
            icon="mdi:clock-start",
        )
        super().__init__(manager, entry)

    def _figure(self, cycle: dict[str, Any]) -> Any:
        # The store's own reading (`last_finished_cycle` picked the cycle by it):
        # quoted unix seconds too, and a naive stamp as UTC (PR #529 review). A
        # non-finite or out-of-range number reads None there.
        parsed = _parse_start_dt(cycle.get("start_time"))
        if parsed is None:
            return None
        try:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt_util.UTC)
            # Inside the guard: 0001-01-01T00:00+01:00 parses, but is before year 1 in UTC.
            start = dt_util.as_utc(parsed)
        except (OverflowError, ValueError):
            return None
        # No start at or before the epoch, in whichever form it was stored: 0 and
        # "0" are one instant to the store, so both read unknown (PR #529 review).
        return start if start > _EPOCH else None


class WasherLastCycleCostSensor(WasherLastCycleSensor):
    """The cost frozen onto the last run at its end (#426), in HA's currency.

    Unknown when that cycle has none (no price was configured then). No state
    class, for the same reason as the energy sensor.
    """

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="last_cycle_cost",
            translation_key="last_cycle_cost",
            device_class=SensorDeviceClass.MONETARY,
            suggested_display_precision=2,
            icon="mdi:cash",
        )
        super().__init__(manager, entry)
        self._attr_native_unit_of_measurement = manager.hass.config.currency

    def _figure(self, cycle: dict[str, Any]) -> float | None:
        cost = _finite(cycle.get("cost"))
        return None if cost is None else round(cost, 2)

    def _write_key(self) -> tuple[Any, ...] | None:
        # The currency is the unit: a change in HA's general settings shows at the
        # next refresh.
        currency = self._manager.hass.config.currency
        if currency != self._attr_native_unit_of_measurement:
            self._attr_native_unit_of_measurement = currency
        return (currency, super()._write_key())


# Water per cycle (#579): created only while a water meter is configured, the
# cost only while a water price (an entity or a static one) is set too.
WATER_SENSOR_KEYS = frozenset({"last_cycle_water", "last_cycle_water_cost", "total_water"})


def _wanted_water_keys(manager: WashDataManager) -> frozenset[str]:
    if not manager.water_meter_entity:
        return frozenset()
    if manager.water_priced:
        return WATER_SENSOR_KEYS
    return WATER_SENSOR_KEYS - {"last_cycle_water_cost"}


def _water_sensors(manager: WashDataManager, entry: ConfigEntry) -> list[SensorEntity]:
    wanted = _wanted_water_keys(manager)
    classes: tuple[tuple[str, type[SensorEntity]], ...] = (
        ("last_cycle_water", WasherLastCycleWaterSensor),
        ("last_cycle_water_cost", WasherLastCycleWaterCostSensor),
        ("total_water", WasherTotalWaterSensor),
    )
    return [cls(manager, entry) for key, cls in classes if key in wanted]  # type: ignore[call-arg]


class WasherLastCycleWaterSensor(WasherLastCycleSensor):
    """The litres the last run used, from the water meter (#579).

    Unknown when that run has no total (no meter then, a missing reading, a
    meter reset or a meter that did not move: ``water_status`` says which).
    ``water_scope`` says whether the meter measures only this appliance. No
    state class, like the energy figure; ``total_water`` is the meter.
    """

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="last_cycle_water",
            translation_key="last_cycle_water",
            device_class=SensorDeviceClass.WATER,
            native_unit_of_measurement=UnitOfVolume.LITERS,
            suggested_display_precision=1,
            icon="mdi:water",
        )
        super().__init__(manager, entry)

    def _figure(self, cycle: dict[str, Any]) -> float | None:
        if cycle.get("water_status") != WATER_STATUS_OK:
            return None
        litres = _finite(cycle.get("water_l"))
        return None if litres is None else round(litres, 1)

    def _write_key(self) -> tuple[Any, ...] | None:
        cycle = self._cycle()
        if cycle is None:
            return None
        return (cycle.get("water_status"), cycle.get("water_scope"), super()._write_key())

    @property
    def extra_state_attributes(self) -> dict[str, Any] | None:  # type: ignore[override]
        attrs = super().extra_state_attributes
        cycle = self._cycle()
        if attrs is None or cycle is None:
            return attrs
        for key in ("water_status", "water_scope"):
            if cycle.get(key) is not None:
                attrs[key] = cycle.get(key)
        return attrs


class WasherLastCycleWaterCostSensor(WasherLastCycleCostSensor):
    """The water cost frozen onto the last run at its end (#579), in HA's
    currency. Unknown without a water total or a water price."""

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="last_cycle_water_cost",
            translation_key="last_cycle_water_cost",
            device_class=SensorDeviceClass.MONETARY,
            suggested_display_precision=2,
            icon="mdi:water-percent",
        )
        WasherLastCycleSensor.__init__(self, manager, entry)
        self._attr_native_unit_of_measurement = manager.hass.config.currency

    def _figure(self, cycle: dict[str, Any]) -> float | None:
        if cycle.get("water_status") != WATER_STATUS_OK:
            return None
        cost = _finite(cycle.get("water_cost"))
        return None if cost is None else round(cost, 2)


class WasherTotalWaterSensor(WasherBaseSensor):
    """Litres every stored run has used (#579): each run's total is added once
    at its end, starting from the totals already on record. Only increases, so a
    deleted run stays counted, like the energy total."""

    def __init__(self, manager: WashDataManager, entry: ConfigEntry) -> None:
        self.entity_description = SensorEntityDescription(
            key="total_water",
            translation_key="total_water",
            device_class=SensorDeviceClass.WATER,
            state_class=SensorStateClass.TOTAL_INCREASING,
            native_unit_of_measurement=UnitOfVolume.LITERS,
            suggested_display_precision=1,
            icon="mdi:water-outline",
        )
        super().__init__(manager, entry)

    @property
    def native_value(self) -> float | None:  # type: ignore[override]
        return self._manager.profile_store.get_lifetime_water_l()
