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
"""Constants for the WashData integration."""

import math
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

DOMAIN = "ha_washdata"


class TerminationReason(StrEnum):
    """Why a cycle ended. StrEnum members equal their string value, so existing
    string comparisons and JSON serialisation keep working unchanged."""

    TIMEOUT = "timeout"          # low-power off_delay elapsed (normal completion)
    SMART = "smart"              # smart-termination heuristic finished the cycle
    FORCE_STOPPED = "force_stopped"  # watchdog / no-update force end
    # Ended by hand and its length is not a programme length: Finish pressed while
    # the appliance still drew power or before it had been quiet for the Off Delay
    # (register item 753), and every hand end stored before 0.6.3 (intent unknown).
    USER = "user"
    TERMINAL_DROP = "terminal_drop"  # anomalously-early hard cliff-to-0 (opt-in)
    DOOR = "door"                # door held open at the end (#342, #524): natural
    EXTERNAL = "external"        # External End Trigger fired (register 640): natural
    # Item 753: Finish pressed on an appliance already quiet at the press (the end
    # WashData missed); a finished run, stored at its natural end.
    USER_FINISH = "user_finish"
    USER_CANCEL = "user_cancel"  # item 753: Cancel, stored interrupted


class EndGate(StrEnum):
    """Which end path closed a cycle (register item 753), stored as ``end_gate``.

    Finer than :class:`TerminationReason`, which stays the value learning and
    automations read: no learning or end decision reads the gate. Values are
    stable once shipped (never renamed or translated; new ones may be added).
    """

    QUIET_WAIT = "quiet_wait"                    # ENDING fallback, energy gate passed
    QUIET_WAIT_FLAT_STANDBY = "quiet_wait_flat_standby"  # energy gate skipped (DETECT-08)
    QUIET_WAIT_PULSES = "quiet_wait_pulses"      # window held only ignored pulses (#474)
    DURATION_ANCHORED = "duration_anchored"      # duration-anchored finalize
    STANDBY_BAND = "standby_band"                # standby-band finalize, near-stop tier
    STANDBY_BAND_LOOSE = "standby_band_loose"    # standby-band finalize, loose tier
    SMART = "smart"                              # Smart Termination
    ANTICREASE_FINALISE = "anticrease_finalise"  # anti-crease finalise
    TERMINAL_DROP = "terminal_drop"              # terminal-drop fast finalize
    DURATION_CAP = "duration_cap"                # RUNNING / ENDING duration cap
    FLAT_POWER = "flat_power"                    # flat-power stop
    WATCHDOG_ZOMBIE = "watchdog_zombie"          # > 3x expected and > 4 h
    WATCHDOG_UNMATCHED_CEILING = "watchdog_unmatched_ceiling"
    WATCHDOG_GHOST = "watchdog_ghost"            # ghost suppressor (ghost_rules)
    WATCHDOG_STALE_LOW_POWER = "watchdog_stale_low_power"
    WATCHDOG_STALE_ACTIVE = "watchdog_stale_active"  # force_end_stuck
    USER_PAUSE_EXPIRED = "user_pause_expired"    # a user pause past USER_PAUSE_MAX_S (#577)
    REPLAY_FLUSH = "replay_flush"                # a replay that never ended, flushed
    DOOR = "door"                                # door held open at the end
    EXTERNAL = "external"                        # External End Trigger
    USER_FINISH = "user_finish"                  # Finish (button, panel, card, WS)
    USER_CANCEL = "user_cancel"                  # Cancel
    RECORDING = "recording"                      # saved from a manual recording


#: Ends that automations see as ``user``: the door and External End Trigger ends,
#: which carried it until 0.6.1 and are stored under their own reason so the
#: statistics count them as ends the appliance reached, and every hand end (item
#: 753). ``cycle_data.end_gate`` tells a Cancel (``user_cancel``) from a Finish
#: (``user_finish``); ``status`` does not when a short Finish stays interrupted.
AUTOMATION_USER_REASONS = frozenset({
    TerminationReason.DOOR, TerminationReason.EXTERNAL,
    TerminationReason.USER_FINISH, TerminationReason.USER_CANCEL,
})


def automation_termination_reason(reason: Any) -> Any:
    """The ``termination_reason`` an automation sees for a stored one."""
    return TerminationReason.USER.value if reason in AUTOMATION_USER_REASONS else reason


#: Register item 725: a cycle the Completion Minimum alone filed as interrupted ends
#: as a programme when its cycle-end label (or a hand pick) names one it is not an
#: underrun of (``CYCLE_UNDERRUN_ANOMALY_RATIO`` of that programme's median, the
#: underrun badge's own test): a dishwasher's 6.7 min Rinse is not a false start.
#: A cancelled 10.8 min Quick wash (0.37 of its median) stays interrupted. Real
#: completed cycles run as short as 0.13-0.49 of their programme's median, so a
#: short run is never demoted the other way. Only after a natural end (not a
#: watchdog stop, a plug pull, a Cancel or an untrusted hand end); a trusted Finish
#: (``USER_FINISH``: quiet at the press, item 753) is one.
COMPLETION_BY_PROGRAMME_REASONS = frozenset({
    TerminationReason.TIMEOUT, TerminationReason.SMART,
    TerminationReason.DOOR, TerminationReason.EXTERNAL,
    TerminationReason.USER_FINISH,
})

# Completed cycles stay eligible for anti-wrinkle handling only for these
# reasons. A hand end used to be excluded because it could be a cancel; Cancel is
# its own button now (item 753), so a Finish is eligible (the detector also takes
# an untrusted Finish, stored ``user``, by its gate). An External End Trigger end
# is one too (#561): it fires at the programme end, before the anti-crease
# tumbling, which otherwise opened a cycle that merged with the next load.
ANTI_WRINKLE_ELIGIBLE_REASONS = frozenset({
    TerminationReason.TIMEOUT, TerminationReason.SMART,
    TerminationReason.USER_FINISH, TerminationReason.EXTERNAL,
})

# Configuration keys
CONF_POWER_SENSOR = "power_sensor"
CONF_NAME = "name"
CONF_MIN_POWER = "min_power"
CONF_OFF_DELAY = "off_delay"
# Bucket size (minutes) for the per-profile `power_profile` sensor attribute that
# external planners (EMHASS, tibber_prices) consume. Configurable so short sharp
# spikes are not blurred by the fixed 15-min default (#367). Read-time only.
CONF_POWER_PROFILE_INTERVAL_MIN = "power_profile_interval_min"
CONF_NOTIFY_SERVICE = "notify_service"  # Deprecated - kept for migration only
CONF_NOTIFY_ACTIONS = "notify_actions"
CONF_NOTIFY_PEOPLE = "notify_people"
# Retired in 0.6.3 (register item 544): a non-empty notify_people list turns the
# presence check on by itself. Kept for migration only (the 3.15 -> 3.16 step).
CONF_NOTIFY_ONLY_WHEN_HOME = "notify_only_when_home"
# Hidden, written only by the 3.15 -> 3.16 step (item 544): the people of an entry
# whose list fed only the person_entity_id / person_name variables of its legacy
# notify_actions (the presence check was off). Never shown, never imported, ignored
# when a client submits it, and kept when notify_actions is emptied (inert there; a
# settings-history Revert of the actions brings their people back).
CONF_NOTIFY_ACTION_PEOPLE = "notify_action_people"
# Retired by #478: the ha_washdata_* bus events always fire. Kept for migration only.
CONF_NOTIFY_FIRE_EVENTS = "notify_fire_events"
CONF_NOTIFY_EVENTS = "notify_events"  # Deprecated - kept for migration only
CONF_NOTIFY_START_SERVICES = "notify_start_services"
CONF_NOTIFY_FINISH_SERVICES = "notify_finish_services"
CONF_NOTIFY_LIVE_SERVICES = "notify_live_services"
CONF_NOTIFY_CYCLE_TIMERS = "notify_cycle_timers"
CONF_NO_UPDATE_ACTIVE_TIMEOUT = "no_update_active_timeout"
CONF_LOW_POWER_NO_UPDATE_TIMEOUT = "low_power_no_update_timeout"
CONF_SMOOTHING_WINDOW = "smoothing_window"  # Removed in 0.5.8: never read; key kept for old migrations
CONF_SAMPLING_INTERVAL = "sampling_interval"  # Retired in 0.5.9: the device type's default applies; key kept for migration and the panel's resolved defaults
CONF_START_DURATION_THRESHOLD = (
    "start_duration_threshold"  # Debounce for start detection
)
CONF_DEVICE_TYPE = "device_type"
CONF_PROFILE_DURATION_TOLERANCE = "profile_duration_tolerance"  # Never read (audit DOCS-01); key kept for migration


CONF_INTERRUPTED_MIN_SECONDS = "interrupted_min_seconds"  # Internal use only
CONF_PROGRESS_RESET_DELAY = "progress_reset_delay"
CONF_LEARNING_CONFIDENCE = "learning_confidence"
CONF_DURATION_TOLERANCE = "duration_tolerance"  # Retired in 0.5.9: only fed an unread feedback field; key kept for migration
CONF_AUTO_LABEL_CONFIDENCE = "auto_label_confidence"
CONF_AUTO_MAINTENANCE = "auto_maintenance"
CONF_PROFILE_MATCH_INTERVAL = "profile_match_interval"
CONF_PROFILE_MATCH_MIN_DURATION_RATIO = "profile_match_min_duration_ratio"
CONF_PROFILE_MATCH_MAX_DURATION_RATIO = "profile_match_max_duration_ratio"
CONF_WATCHDOG_INTERVAL = "watchdog_interval"  # Derived from sampling_interval
CONF_MATCH_PERSISTENCE = "match_persistence"
CONF_COMPLETION_MIN_SECONDS = "completion_min_seconds"
CONF_NOTIFY_BEFORE_END_MINUTES = "notify_before_end_minutes"
CONF_RUNNING_DEAD_ZONE = "running_dead_zone"  # REMOVED in 0.5.3 — was never wired to detection
CONF_END_REPEAT_COUNT = "end_repeat_count"  # Removed in 0.5.8: the detector never read it; stored values are ignored
CONF_MIN_OFF_GAP = "min_off_gap"  # Minimum gap to separate cycles (seconds)
CONF_START_ENERGY_THRESHOLD = "start_energy_threshold"  # Wh required to confirm start
CONF_END_ENERGY_THRESHOLD = "end_energy_threshold"  # Wh allowed during end candidates
CONF_START_THRESHOLD_W = "start_threshold_w"  # Custom power threshold for STARTING
CONF_STOP_THRESHOLD_W = (
    "stop_threshold_w"  # Custom power threshold for ENDING (hysteresis)
)
CONF_POWER_OFF_THRESHOLD_W = (
    "power_off_threshold_w"  # W; 0 = disabled. Terminal Finished/Clean -> Off when
)  # smoothed power stays below this (must sit below stop_threshold_w when > 0)
CONF_POWER_OFF_DELAY = (
    "power_off_delay"  # Seconds below the power-off threshold before Finished/Clean -> Off
)
CONF_EXPOSE_DEBUG_ENTITIES = "expose_debug_entities"  # Expose detailed debug sensors
CONF_SAVE_DEBUG_TRACES = (
    "save_debug_traces"  # Improve historical cycle data with rich debug info
)
CONF_AUTO_TUNE_NOISE_EVENTS_THRESHOLD = "auto_tune_noise_events_threshold"  # Noise events before auto-tune
CONF_EXTERNAL_END_TRIGGER_ENABLED = "external_end_trigger_enabled"  # Retired in 0.5.9: the trigger is on whenever its entity is set; key kept for migration
CONF_EXTERNAL_END_TRIGGER = "external_end_trigger"  # Binary sensor entity that ends the cycle; set = on
CONF_EXTERNAL_END_TRIGGER_INVERTED = "external_end_trigger_inverted"  # Invert external trigger logic (trigger on OFF)
CONF_ANTI_WRINKLE_ENABLED = "anti_wrinkle_enabled"  # Dryer anti-wrinkle shielding
CONF_ANTI_WRINKLE_MAX_POWER = "anti_wrinkle_max_power"  # W threshold for anti-wrinkle spikes
CONF_ANTI_WRINKLE_MAX_DURATION = "anti_wrinkle_max_duration"  # Seconds to treat as anti-wrinkle
CONF_ANTI_WRINKLE_EXIT_POWER = "anti_wrinkle_exit_power"  # Retired in 0.5.9: fixed at max(DEFAULT_ANTI_WRINKLE_EXIT_POWER, stop_threshold_w); key kept for migration
CONF_ANTI_WRINKLE_IDLE_TIMEOUT = "anti_wrinkle_idle_timeout"  # Seconds below the exit level before anti-wrinkle ends
CONF_DISHWASHER_END_SPIKE_QUIET_RELEASE = "dishwasher_end_spike_quiet_release"  # Dishwasher: sustained-quiet seconds after expected duration that release the end-of-cycle drain wait early (#379)
CONF_SMART_TERMINATION_DURATION_RATIO = "smart_termination_duration_ratio"  # Fraction of the matched profile's expected (mean) duration that Smart Termination requires before it may fire (#393)
CONF_ANTI_CREASE_FINALIZE_RATIO = "anti_crease_finalize_ratio"  # Fraction of the matched profile's expected (mean) duration the anti-crease finalise requires before it may fire (#429)
CONF_CURVE_PREROLL_SECONDS = "curve_preroll_seconds"  # How far back readings from aborted start probes may be carried into a committed cycle's curve; 0 = off (#430)
CONF_CURVE_PREROLL_THRESHOLD_W = "curve_preroll_threshold_w"  # Power level the curve pre-roll anchors on; 0 = start_threshold_w (#575)
CONF_DELAY_START_DETECT_ENABLED = "delay_start_detect_enabled"  # Enable delayed-start detection
CONF_DELAY_CONFIRM_SECONDS = "delay_confirm_seconds"  # Seconds power must stay in standby band before DELAY_WAIT engages
CONF_DELAY_TIMEOUT_HOURS = "delay_timeout_hours"  # Safety timeout (hours) while waiting to start
# Note: the deprecated 0.4.5 drain-spike keys (delay_drain_*) are stripped during
# config migration in __init__.py using raw string literals; no constants needed.


NOTIFY_EVENT_START = "cycle_start"
NOTIFY_EVENT_FINISH = "cycle_finish"
NOTIFY_EVENT_LIVE = "cycle_live"
NOTIFY_EVENT_CLEAN = "cycle_clean"  # Laundry still inside after cycle ends
NOTIFY_EVENT_TIMER = "cycle_timer"  # User-configured mid-cycle countdown timer
NOTIFY_EVENT_RECORDING = "recording"  # Manual recording card and its warning (#563)

# Notification actions run as one queued Script per device (#517): a burst (the
# finished alert and the Live Activity clear) must not drop its second run.
NOTIFY_ACTIONS_MAX_QUEUED = 20

CONF_NOTIFY_TITLE = "notify_title"
CONF_NOTIFY_ICON = "notify_icon"
# Per-device accent colour (#454). One setting, three companion-app keys: `color`
# (Android notification accent), `notification_icon_color` (iOS icon glyph tint) and
# `progress_bar_color` (iOS Live Activity bar). Mobile-only, blank = platform default.
CONF_NOTIFY_ICON_COLOR = "notify_icon_color"
# iOS Live Activity Lock Screen background (#572), sent as `background_color` on the
# live updates and the #555 final update only. Blank = the iOS default. No text
# colour option: iOS picks one that contrasts with the background.
CONF_NOTIFY_LIVE_ACTIVITY_BACKGROUND = "notify_live_activity_background"
CONF_NOTIFY_START_MESSAGE = "notify_start_message"
CONF_NOTIFY_FINISH_MESSAGE = "notify_finish_message"
CONF_NOTIFY_PRE_COMPLETE_MESSAGE = "notify_pre_complete_message"
CONF_NOTIFY_LIVE_INTERVAL_SECONDS = "notify_live_interval_seconds"
CONF_NOTIFY_LIVE_OVERRUN_PERCENT = "notify_live_overrun_percent"
CONF_NOTIFY_LIVE_CHRONOMETER = "notify_live_chronometer"
# Opt-in data keys on the EXISTING live progress notification (#347): keep-on-tap
# (sticky) and a tap target (clickAction). Not new notification types. Mobile-only.
CONF_NOTIFY_LIVE_STICKY = "notify_live_sticky"
CONF_NOTIFY_LIVE_CLICK_ACTION = "notify_live_click_action"
# Silent recurring live updates (#417). iOS alerts on every Live Activity refresh
# unless the update is marked silent, so a 10-minute live interval buzzes the phone
# all cycle long. Mobile-only, and never applied to the update that STARTS the
# activity - that one stays audible (and `silent` has no effect there anyway).
CONF_NOTIFY_LIVE_SILENT = "notify_live_silent"
# #555: on a phone that is also a Live Progress target, the live notification
# stands in for the start and finished cards (its first update alerts; a finish
# turns it into the finished message, left on the phone). Other targets unchanged.
CONF_NOTIFY_LIVE_REPLACES_CARDS = "notify_live_replaces_cards"
CONF_NOTIFY_REMINDER_MESSAGE = "notify_reminder_message"  # Distinct one-time pre-end alert
CONF_NOTIFY_TIMEOUT_SECONDS = "notify_timeout_seconds"  # Auto-dismiss after N seconds (0 = never)
CONF_NOTIFY_CHANNEL = "notify_channel"  # Android channel for status/live/reminder
CONF_NOTIFY_FINISH_CHANNEL = "notify_finish_channel"  # Distinct Android channel for finished/clean
CONF_ENERGY_PRICE_STATIC = "energy_price_static"
CONF_ENERGY_PRICE_ENTITY = "energy_price_entity"
# Dynamic (time-weighted) pricing (#426). With a price *entity* configured, the
# cost of a cycle is integrated against the price in force at each moment instead
# of freezing the single price that happened to be current when the cycle ended.
# Only meaningful for a price entity - a static price has no time dimension, so
# this is a no-op there and the flag is never consulted. Default on: the frozen
# end-of-cycle price is simply wrong for a tariff that moves during the cycle,
# and cost is display-only (no detection, matching or ML input depends on it).
CONF_ENERGY_PRICE_DYNAMIC = "energy_price_dynamic"
DEFAULT_ENERGY_PRICE_DYNAMIC = True
# Water per cycle (#579), read-only and off by default: a cumulative meter gives
# each cycle's litres (and with a price, its water cost), a flow entity the live
# flow. Never read by detection, matching, the end gates or learning. With no
# meter set nothing water-related is stored, shown or created.
CONF_WATER_METER_ENTITY = "water_meter_entity"
CONF_WATER_FLOW_ENTITY = "water_flow_entity"
# The meter measures only this appliance: the panel calls the figure "Water"
# instead of "Household water during this cycle".
CONF_WATER_METER_DEDICATED = "water_meter_dedicated"
DEFAULT_WATER_METER_DEDICATED = False
CONF_WATER_PRICE_ENTITY = "water_price_entity"
# Per m³, or per US gallon when Home Assistant uses US customary units.
CONF_WATER_PRICE_STATIC = "water_price_static"
# Stored per-cycle water fields (#579). `water_status` says why there is no total.
# Only `ok` counts in the statistics, the lifetime total and the sensors; the
# others keep any raw figure for the panel's reason.
WATER_STATUS_OK = "ok"
WATER_STATUS_MISSING = "missing"  # a reading absent or unusable
WATER_STATUS_UNIT = "unit"  # the meter's unit is not a volume
WATER_STATUS_RESET = "reset"  # the meter went back and only two readings exist
WATER_STATUS_NO_CHANGE = "no_change"  # unchanged and its reporting unknown
WATER_STATUS_STALE = "stale"  # the meter had not reported for WATER_METER_STALE_S
WATER_STATUS_IMPLAUSIBLE = "implausible"  # beyond WATER_IMPLAUSIBLE_*: a wrong unit or meter
WATER_STATUS_PURGED = "purged"  # an edited run whose span the recorder no longer holds
WATER_SCOPE_APPLIANCE = "appliance"
WATER_SCOPE_HOUSEHOLD = "household"
WATER_CYCLE_FIELDS = (
    "water_l", "water_status", "water_scope", "water_price", "water_cost", "water_meter",
)
# A meter that had not reported for this long when the run ended may have missed
# its last water (a battery meter reports a few times a day): no total. Long
# enough for a change-only meter through a dishwasher's drying phase.
WATER_METER_STALE_S = 3600.0
# Beyond either, a total is a wrong unit or a swapped meter, not water: kept for
# the panel, left out of the statistics and the lifetime total.
WATER_IMPLAUSIBLE_L_PER_MIN = 30.0
WATER_IMPLAUSIBLE_MAX_L = 5000.0
# A dip this small (or within 0.5 % of the reading) is rounding, not a reset.
WATER_RESET_TOLERANCE_L = 1.0
# The cycle end waits at most this long for the meter's recorder history.
WATER_HISTORY_TIMEOUT_S = 10.0
# Cap on the stored per-cycle price timeline. Entries are deduplicated (a price
# that did not change adds nothing), so an hourly tariff needs a handful and this
# only bites on a template sensor that recomputes every few seconds. Past the cap
# the timeline is coarsened by dropping the smallest price steps, which keeps the
# cost figure within a rounding error of the uncapped one while bounding what a
# cycle adds to the JSON store.
PRICE_TIMELINE_MAX_POINTS = 240
# Prices are rounded to this many decimals before dedup. Currency-per-kWh figures
# are quoted to 4-5 decimals at most; the extra digit keeps sub-cent tariffs exact
# while collapsing the float noise a template sensor emits on every recompute.
PRICE_TIMELINE_PRICE_DECIMALS = 6
# Optional external cumulative energy meter (issue #316). When set, each cycle's
# reported energy is taken from this counter's start->end delta instead of the
# integrated power trace, which systematically under-counts on report-on-change
# plugs. Strictly opt-in: with no entity configured, behaviour is unchanged. The
# integrated value is always still computed and stored (energy_wh) so matching,
# ML and anomaly stats stay internally consistent; the meter only supplies the
# user-facing reported figure (cost, lifetime total, notifications, panel).
CONF_ENERGY_SENSOR = "energy_sensor"
# Peak-rate awareness: when the current price meets/exceeds this threshold, the
# start notification gets an informational tip appended (purely advisory).
CONF_PEAK_RATE_THRESHOLD = "peak_rate_threshold"
CONF_PEAK_RATE_MESSAGE = "peak_rate_message"

# Door sensor & pause
CONF_DOOR_SENSOR_ENTITY = "door_sensor_entity"  # Optional binary_sensor for machine door
# Auto-open dishwashers (AirDry etc.) pop the door at cycle end; a sustained
# door-open then means the cycle finished, not a mid-cycle pause (#342).
CONF_DOOR_OPENS_AT_END = "door_opens_at_end"
CONF_DOOR_END_DWELL_SECONDS = "door_end_dwell_seconds"
DEFAULT_DOOR_OPENS_AT_END = False
DEFAULT_DOOR_END_DWELL_SECONDS = 60  # door must stay open this long to finalize
# In PAUSED a held door ends the cycle only once the run has reached this share of
# its matched programme's expected duration; earlier (or unmatched) it is a pause,
# as before 0.6.1 (#524). PAUSED is where a mid-programme quiet sits, so this is
# what keeps a door opened there to add an item from ending the cycle.
# `devtools/door_end_eval.py` drives `CycleDetector.door_end_due` (expected = the
# leave-one-out mean of the programme) over the PAUSED intervals of a replayed
# detector (a door opened in one before activity resumes, held 60 s while
# quiet). A miss falls back to the pre-0.6.1 pause; an exposed interval is new
# behaviour, so the bar favours few exposures. The figures are gate checks (the
# bar open at each stored end), not live ends, which also need the door held for
# the dwell. Dishwashers at 0.95: the gate open at 88.5% of 165 ends, 4.2% of 95
# mid-cycle PAUSED intervals exposed (2.4% of cycles; 0.9: 98.2% / 24.2%, 13.9%
# of cycles). A washer's door is locked while it runs, so its bar sits lower: at
# 0.75 the gate is open at 93.2% of 206 ends (0.9: 74.3%), 2 of 3 such intervals
# exposed (1.0% of cycles). Past PAUSED a spell is in ENDING, where a held
# door ended the cycle before 0.6.1 too.
DOOR_END_PAUSED_MIN_RATIO = 0.95
DOOR_END_PAUSED_MIN_RATIO_BY_TYPE: dict[str, float] = {
    "washing_machine": 0.75,
    "washer_dryer": 0.75,
}
CONF_PAUSE_CUTS_POWER = "pause_cuts_power"  # Also turn off switch entity when pausing
CONF_SWITCH_ENTITY = "switch_entity"  # Optional switch entity toggled on pause/resume
CONF_NOTIFY_UNLOAD_DELAY_MINUTES = "notify_unload_delay_minutes"  # Minutes before "laundry waiting" nag
CONF_NOTIFY_UNLOAD_MESSAGE = "notify_unload_message"  # Template for the clean-laundry nag message
# Repeat the unload reminder every delay-minutes until the door opens or the user
# taps the notification's "stop reminding" action (opt-in, #374).
CONF_NOTIFY_UNLOAD_REPEAT = "notify_unload_repeat"
# #566: the most unload reminders for one load; 0 = no limit.
CONF_NOTIFY_UNLOAD_MAX_REMINDERS = "notify_unload_max_reminders"
# The unload reminder's on switch (item 752). On by itself it tracks the load after
# every finished cycle, with no door sensor or confirmation entity: each reminder
# carries an "Unloaded" action, and the Mark Unloaded button and service confirm too.
# Folds the retired "Confirm Unload Manually" (CONF_UNLOAD_TRACK_WITHOUT_DOOR) in.
CONF_NOTIFY_UNLOAD_ENABLED = "notify_unload_enabled"
# Manual recording (#563): a phone card while a recording runs (opt-in), and a
# warning when one runs longer than this many hours (0 = never).
CONF_NOTIFY_RECORDING = "notify_recording_enabled"
CONF_NOTIFY_RECORDING_MESSAGE = "notify_recording_message"
CONF_NOTIFY_RECORDING_WARN_HOURS = "notify_recording_warn_hours"
DEFAULT_NOTIFY_UNLOAD_ENABLED = False

# Unload confirmation without a door sensor (#451). Not every machine can have a
# contact sensor on its door (rented flat, steel door, no approval), and the Clean
# state - plus the unload reminder that hangs off it - was reachable only through
# one. Two additions give the same "the load has been taken out" signal:
#   - an entity whose activation means unloaded (a Zigbee button as event.* /
#     sensor.*, an input_button helper, a motion sensor, a scene), and
#   - a plain opt-in for the Mark Unloaded button / ha_washdata.mark_unloaded
#     service, for a setup that confirms from its own automation.
# Either one on its own also enables the Clean state on a device with no door
# sensor; with neither set, behaviour is exactly as before. Since 0.6.3 (item 752)
# the opt-in is the reminder's own switch (CONF_NOTIFY_UNLOAD_ENABLED); the old key
# is retired and folded in by the 3.16 -> 3.17 migration.
CONF_UNLOAD_CONFIRM_ENTITY = "unload_confirm_entity"
CONF_UNLOAD_TRACK_WITHOUT_DOOR = "unload_track_without_door"

# How long after the confirmation entity is first seen - or comes back from
# unavailable/unknown - a transition out of `unknown` is still treated as a replay
# rather than a press (register items 367, 368).
#
# A fresh `event.*` / `button.*` / `input_button.*` sits at `unknown` until it is
# first pressed, so excluding `unknown -> value` outright swallowed the first ever
# press. Accepting it outright is not safe either: a z2m action sensor publishes
# its action as a RETAINED MQTT message, which the broker replays on reconnect,
# and that arrives as exactly the same transition. A restart is already covered by
# the separate `old_state is None` guard, so this window only has to cover the gap
# between our subscription and a late-arriving retained value.
#
# Measured against the reference point rather than guessed: the replay lands within
# seconds of the MQTT connection, and the only cost of the window is a genuine press
# in the first two minutes after the entity appears - which is nearly always
# harmless, because `mark_unloaded` is a no-op unless a Clean state is waiting.
#
# **The residual is real and deliberate.** An entity that sits at `unknown` for
# longer than this window and only then receives its first retained value is
# indistinguishable from a first press: a generic HA state change carries no
# "this was retained" marker, and the whole point of the option is that it accepts
# any entity the user already owns (event, button, input_button, binary_sensor,
# sensor, switch, scene, tag), most of which are not MQTT and have no reconnection
# signal to consult. The guards narrow it to that one shape; the cost of being
# wrong is a cleared unload reminder, never lost data.
UNLOAD_CONFIRM_REPLAY_GRACE_S = 120.0

# Quiet hours (do-not-disturb window). Both hours 0-23; unset/None (or start==end)
# = feature off. When configured, finish-type notifications (finish, clean-laundry
# nag, pre-complete/reminder, milestone) that would fire inside the window are held
# and delivered at the end of the window. Live-progress ticks and the start
# notification are never delayed.
CONF_NOTIFY_QUIET_START_HOUR = "notify_quiet_start_hour"
CONF_NOTIFY_QUIET_END_HOUR = "notify_quiet_end_hour"

# Milestone (cycle-count achievement) notifications. A list of lifetime completed-
# cycle counts; a single milestone notification fires when the device's lifetime
# count crosses one of these values. Empty/malformed list = no-op.
CONF_NOTIFY_MILESTONES = "notify_milestones"
CONF_NOTIFY_MILESTONE_MESSAGE = "notify_milestone_message"

# Optional link to an existing HA device (e.g. the smart plug or appliance).
# When set, the WashData device is exposed as "Connected via <device>" through
# the device registry's via_device relationship. Stores a device registry id.
CONF_LINKED_DEVICE = "linked_device"

DEFAULT_NOTIFY_TITLE = "WashData: {device}"
DEFAULT_NOTIFY_START_MESSAGE = "{device} started."
# "{duration} min", not "{duration}m": a voice assistant read "m" as metres (#93, #117).
# A template the user saved keeps its own text.
DEFAULT_NOTIFY_FINISH_MESSAGE = "{device} finished. Duration: {duration} min."
DEFAULT_NOTIFY_PRE_COMPLETE_MESSAGE = "{device}: Less than {minutes} minutes remaining."
DEFAULT_NOTIFY_REMINDER_MESSAGE = "{device}: about {minutes} minutes left."
DEFAULT_NOTIFY_LIVE_WAITING_MESSAGE = "{device}: No profile matched yet."
DEFAULT_NOTIFY_LIVE_INTERVAL_SECONDS = 300
# #553: the start card stays at least this long before the live activity's handover
# clears it (#446). The first live update leaves on the first running tick, in the
# same second as the start card, and push delivery does not keep the two in order:
# when the clear landed second, an iPhone removed the start card as it arrived.
START_CARD_MIN_VISIBLE_S = 60.0
DEFAULT_NOTIFY_LIVE_OVERRUN_PERCENT = 20
DEFAULT_NOTIFY_LIVE_CHRONOMETER = False
DEFAULT_NOTIFY_LIVE_STICKY = False  # #347: off = today's behaviour (tap dismisses)
DEFAULT_NOTIFY_LIVE_CLICK_ACTION = ""  # #347: empty = no tap target (today's behaviour)
DEFAULT_NOTIFY_LIVE_ACTIVITY_BACKGROUND = ""  # #572: empty = the iOS default
# #417: on by default. A progress refresh is not an alert, and every other app with
# live progress updates silently; the audible per-update buzz was the complaint, not
# the feature. Turn it off to get a sound/vibration on every update again.
DEFAULT_NOTIFY_LIVE_SILENT = True
DEFAULT_NOTIFY_LIVE_REPLACES_CARDS = False  # #555: off = start, live and finished cards
DEFAULT_NOTIFY_TIMEOUT_SECONDS = 0  # 0 = notifications never auto-dismiss
DEFAULT_NOTIFY_CHANNEL = ""  # Empty = omit channel (companion app default)
DEFAULT_NOTIFY_FINISH_CHANNEL = ""  # Empty = reuse status channel
DEFAULT_NOTIFY_UNLOAD_DELAY_MINUTES = 60  # 1 hour before "still waiting" nag notification
DEFAULT_NOTIFY_UNLOAD_MESSAGE = "{device} finished {duration} min ago - laundry is still inside."
DEFAULT_NOTIFY_UNLOAD_REPEAT = False  # opt-in: re-send the unload reminder until dismissed (#374)
DEFAULT_NOTIFY_RECORDING = False  # opt-in phone card while recording (#563)
DEFAULT_NOTIFY_RECORDING_MESSAGE = "{device} is recording: {activity}, {power} W."
# A forgotten recording is warned about after this long, and again each period (#563).
DEFAULT_NOTIFY_RECORDING_WARN_HOURS = 8
# How often a running recording's card is checked: re-sent (silently) only when
# what the appliance is doing changed since the last send (#563).
RECORDING_CARD_CHECK_S = 900.0
# Safety bound on repeat mode (#374). The reminder is meant to run "until the door
# opens", and the in-notification "Stop reminding" button is mobile_app-only - so a
# user whose only notify target is non-mobile has the door sensor as their sole
# escape. If that sensor never reports open (offline, or nobody home), the reminder
# would re-fire forever AND pin the entity in Clean state, blocking the power-based
# Off detection indefinitely. 48 reminders is ~2 days at the 60-minute default,
# past most reminder windows. #566: it is the default of Maximum Reminders
# (CONF_NOTIFY_UNLOAD_MAX_REMINDERS), which sets it per device; 0 removes the
# limit, and the door sensor or a confirmation then ends the wait.
NOTIFY_UNLOAD_REPEAT_MAX_REMINDERS = 48
DEFAULT_NOTIFY_UNLOAD_MAX_REMINDERS = NOTIFY_UNLOAD_REPEAT_MAX_REMINDERS
DEFAULT_PEAK_RATE_MESSAGE = "Running at peak rate ({price}/kWh)."

# Milestone notification defaults.
DEFAULT_NOTIFY_MILESTONES = [50, 100, 500, 1000]
DEFAULT_NOTIFY_MILESTONE_MESSAGE = "{device} has completed {cycle_count} cycles!"

# Defaults
DEFAULT_MIN_POWER = 2.0  # Watts
DEFAULT_OFF_DELAY = 180  # Seconds (3 minutes, safer for 60s polling)
DEFAULT_POWER_PROFILE_INTERVAL_MIN = 15  # power_profile attribute bucket (#367)
DEFAULT_NAME = "Washing Machine"
# Seconds without updates while active before forced stop (publish-on-change sockets)
DEFAULT_NO_UPDATE_ACTIVE_TIMEOUT = 600  # 10 minutes
DEFAULT_SAMPLING_INTERVAL = 30.0  # Seconds
DEFAULT_START_DURATION_THRESHOLD = 5.0  # Seconds (debounce)
DEFAULT_END_ENERGY_THRESHOLD = 0.05  # Wh - Require effectively zero energy to end
DEFAULT_DEVICE_TYPE = "washing_machine"

DEFAULT_INTERRUPTED_MIN_SECONDS = 150  # Internal use only, not exposed

DEFAULT_PROGRESS_RESET_DELAY = 1800  # Seconds (30 minutes state expiry/unload window)

# Power-based Off detection (issue #284; opt-in, default off). Threshold 0 = disabled
# (the enable marker); when > 0 it must sit BELOW stop_threshold_w (beneath the idle/
# standby floor) or it is ignored. The delay is a short debounce that is safe to keep
# small because it only applies in the terminal state (no soak risk there). When enabled,
# power-off owns the terminal -> Off transition and the progress-reset timer no longer
# forces Off (the terminal state persists until the machine is actually switched off).
DEFAULT_POWER_OFF_THRESHOLD_W = 0.0  # Disabled
DEFAULT_POWER_OFF_DELAY = 30  # Seconds
DEFAULT_LEARNING_CONFIDENCE = 0.6  # Minimum confidence to request user verification
DEFAULT_AUTO_LABEL_CONFIDENCE = 0.9  # High confidence auto-label threshold
DEFAULT_AUTO_MAINTENANCE = True  # Enable nightly cleanup by default
DEFAULT_COMPLETION_MIN_SECONDS = 600  # 10 minutes
DEFAULT_NOTIFY_BEFORE_END_MINUTES = 0  # Disabled
DEFAULT_PROFILE_MATCH_INTERVAL = (
    300  # Seconds between profile matching attempts (5 minutes)
)
DEFAULT_PROFILE_MATCH_MIN_DURATION_RATIO = 0.10  # Allow match after 10% of expected duration
# 1.5 = up to 150% of the profile's average duration. Tuned via the precision
# harness in devtools/dtw_ab_eval.py: widening 1.3->1.5 lifts commit-recall
# 71.6%->73.4% for a negligible false-positive change; 1.3 was rejecting normal
# longer-than-average runs (extended/anti-wrinkle variants).
# Stage-1 upper duration gate (register item 311). Raised 1.5 -> 1.8 because at
# 1.5 the gate deleted the TRUE candidate on 14 of 606 corpus folds (2.3%) - a
# cycle that legitimately overran its programme was refused the chance to match
# it at all. Measured against the item-307 kernel, which already penalises
# far-off durations smoothly so the hard gate has less to do: +0.66pp top-1,
# 4 devices better and 0 worse, cluster bootstrap [+0.15,+1.32] P(delta<=0)=0.017.
# Costs ~8% more candidates to score (4.10 -> 4.44 per match, 37 -> 38 ms).
# 2.5 measures slightly higher (+0.83pp) but regresses one device; 1.8 is the
# point at which nothing gets worse.
DEFAULT_PROFILE_MATCH_MAX_DURATION_RATIO = 1.8
# A cycle needs at least this many trace points before its ML health is scored
# (#459). It is the same floor `quality_features` uses before it falls back to a
# `has_trace = 0` row, which no model was trained on.
ML_HEALTH_MIN_TRACE_POINTS = 4
DEFAULT_WATCHDOG_INTERVAL = 30  # Floor; effective default is resolved per device
# A watchdog keepalive closing more than this many ticks was injected late (host
# suspend, loop stall, restart): the interval it closes is unobserved (item 391).
# On time it closes at most two (the first after a real reading), then one.
WATCHDOG_LATE_TICK_FACTOR = 2.5
# as max(this, 2*sampling_interval + 1) - see resolve_watchdog_interval_default (#396).
DEFAULT_MATCH_PERSISTENCE = 3
DEFAULT_END_REPEAT_COUNT = 1  # Removed setting (see CONF_END_REPEAT_COUNT)

# Share of the SHORTEST known profile that the match-interval suggestion is
# allowed to spend before a program can first be committed (#431).  The
# suggestion used to be cadence-only (`median_dt * 10`), so a plug reporting
# every 60 s produced 599 s - longer than DEFAULT_PROFILE_MATCH_INTERVAL itself,
# which makes applying the suggestion strictly worse than never touching the
# setting.  The budget is spent on `match_persistence` consecutive matches, so
# the cap is applied to `interval * persistence` rather than to the interval
# alone; otherwise raising persistence brings the problem straight back.  At the
# default persistence of 3 this is exactly the "shortest / 20" rule the reporter
# proposed (3 / 20 = 0.15).  It bounds only the *suggestion* - a hand-set
# interval is still whatever the user typed.
MATCH_INTERVAL_SUGGESTION_DECISION_FRAC = 0.15

# Absolute floor for the same suggestion, and the one case where the budget rule
# above does NOT hold: a very short program (below ~200 s at the default
# persistence) would cap the interval into a per-second poll, so the floor wins
# and the decision budget then exceeds the fraction.  The suggestion says so
# rather than claiming a bound it did not apply.  Matching is driven by incoming
# readings, so a 10 s interval on a 60 s-reporting plug still only matches per
# reading; the floor costs nothing there.
MATCH_INTERVAL_SUGGESTION_MIN_S = 10

# Issue #430: a cycle's curve begins at the start probe that finally COMMITS.
# Earlier probes that aborted as false starts take their readings with them, so
# on an appliance that probes repeatedly before settling (programme selection,
# door lock, first fill) the first 40-217 s of real activity - up to 17 readings
# on the reporter's dishwashers - is missing from the front of every curve. #403
# makes this more common, not less: the first high reading now earns no evidence
# toward either start gate, so a sparse change-only sensor aborts more probes.
#
# The detector keeps its own small ring buffer rather than reaching into the
# manager's diag_buffer: that one is manager-owned and records RAW readings
# before throttling, while the curve is built from throttled ones, so joining
# the two would splice two different sample populations into one curve.
#
# OFF BY DEFAULT, and it must stay that way. The stored duration is
# ``end_time - _current_cycle_start`` and matching resamples the stored curve, so
# the start pointer has to move back with the curve or the two disagree - which
# means avg_duration shifts. Cycles recorded before and after a change therefore
# carry different durations for the SAME program, widening the envelope and
# moving expected_duration (which arms Smart Termination x0.98 and the #429
# anti-crease ratio) until the old cycles age out of the retention cap.
DEFAULT_CURVE_PREROLL_SECONDS = 0.0  # 0 = off
# Upper bound on the option (the panel's number input offers the same maximum), so
# a mistyped value cannot drag minutes of unrelated standby into a curve. It is
# headroom, not a measurement: the probe runs above were 40-217 s.
CURVE_PREROLL_MAX_SECONDS = 600.0
# A quiet stretch longer than this ends the carry: it separates "the same start,
# probed twice" from "an unrelated blip earlier in the day". Deliberately a
# constant, not an option - it is a property of how appliances probe, and one
# more knob here is one more way to widen a curve by accident.
PREROLL_CHAIN_BREAK_SECONDS = 90.0
# The level the pre-roll anchors on (#575), separate from the level that admits a
# cycle: "is this a real run" (start_threshold_w) and "where does the curve begin"
# are different questions. A start threshold set high enough to ignore standby
# flicker and pump blips can sit above an appliance's run-up (a dishwasher's 12-20 W
# before its circulation pump, a dryer's ~100 W drum run-up under a 150 W start),
# and then the run-up never reaches the curve. 0 = use start_threshold_w, so nothing
# changes unless a device gets its own value. The detector reads it through
# cycle_detector.effective_curve_preroll_threshold_w: a level at or below
# stop_threshold_w is standby (an anchor there would back-date the start into idle
# time) and falls back to start_threshold_w; a level above start is capped at it.
# Only the anchor moves: the chain break and the window stay as they are.
DEFAULT_CURVE_PREROLL_THRESHOLD_W = 0.0  # W, 0 = start_threshold_w

# Matching & Termination Stability
DEFAULT_MATCH_REVERT_RATIO = 0.4  # Drop from peak score to revert to detecting
DEFAULT_DEFER_FINISH_CONFIDENCE = 0.55  # Minimum confidence to defer cycle finish
# Fraction of the matched programme's expected duration below which a confident
# match holds a fallback end (`CycleDetector._should_defer_finish`). Its OWN
# constant, not a user option: since Feb 2026 the detector was fed the matcher's
# Stage-1 `profile_match_min_duration_ratio` (0.10, or 0.05 once the suggestion was
# applied) through a field of the same name, so a confident match only held an end
# below 5-10% of expected - never in practice. Restoring 0.8 is the live fix for
# item 390's split: splits 1.37 -> 1.03% over 295 replayed cycles, early ends
# unchanged, dishwashers byte-identical (audit DETECT-02).
DEFAULT_DEFER_FINISH_RATIO = 0.8

# Runtime overrun anomaly: a *soft, visible* signal (attribute + cycle metadata,
# never a notification) flagged once a running cycle exceeds its matched
# profile's expected duration by this ratio. Distinct from the 300% zombie-kill
# hard limit: this only surfaces "running longer than usual" for the UI. Kept
# below the zombie threshold so it lights up well before any termination.
CYCLE_OVERRUN_ANOMALY_RATIO = 1.5

# Duration-anchored hard-finalize backstop in the ENDING state.  Smart Termination
# is (deliberately) gated on a confident, non-ambiguous match; an ambiguous /
# prefix-ambiguous match therefore skips it and relies on the power+energy fallback
# timeout, which a low standby baseline (below stop_threshold but energetic enough
# to trip the energy gate) can hold open until the 8 h cap / zombie-kill — the
# #296/#311 "finishes hours/1000+ min late" reports.  This SEPARATE backstop
# finalizes a matched cycle that has sat in ENDING well past its expected duration
# AND been genuinely quiet (below stop_threshold) for a sustained span.  It is
# asymmetric (can only ever SHORTEN a stuck wait, never end a cycle early) and the
# sustained-quiet guard is what keeps it from truncating a longer program that was
# mismatched to a shorter profile — a real longer program has high-power phases
# that keep resetting the below-threshold timer, so it never accumulates the
# required continuous quiet.  Sits between CYCLE_OVERRUN_ANOMALY_RATIO (1.5, soft
# visible signal) and the manager's 3x zombie-kill, so it fires well after any
# legitimate overrun but well before the hard kill.
ENDING_HARD_FINALIZE_RATIO = 2.0
ENDING_HARD_FINALIZE_MIN_QUIET_S = 600.0  # continuous sub-threshold span floor

# Cap on how far the RUNNING->PAUSED / PAUSED->ENDING gates may be stretched by
# the p95 sampling cadence (#424/#427).  The gates are 3x a cadence estimate; p95
# is the 2nd-largest of the last 20 intervals, so a publish-on-change plug that
# falls silent at standby drives the estimate onto its own silence and the gates
# grow with it.  ``CycleDetector._gate_cadence`` therefore clamps p95 to this
# multiple of the median interval.  5x is deliberately loose: it is above any
# plausible jitter ratio for a regularly-reporting sensor (whose median equals
# its p95, so the cap never binds and slow meters keep their wide gates) while
# still rejecting the isolated multi-minute holes that caused both reports.
# Caps the pause/end gate cadence at this multiple of the MEDIAN interval
# (items 213/215). Was 5.0; lowered to 2.0 on measurement (register item 300).
#
# The cap only ever binds when p95 >> median - a fast plug that went quiet -
# which is exactly the case it was introduced for. A uniformly slow meter has
# p95 ~= median, so its gate is set by p95 and this value is irrelevant to it:
# a 300 s-cadence meter keeps its 900 s gate at 2.0 exactly as at 5.0, so the
# original rationale is preserved intact. At 5.0 it was under-correcting the
# case it existed for: on #424's dishwasher (median 38.5 s, p95 970 s) it still
# yielded a 578 s pause gate, which was the single largest remaining component
# of that cycle's 17.9 min late finish.
#
# Measured over 246 clean cycles from the whole corpus at 5.0 vs 2.0: 16 cycles
# that never closed within their stored trace now close, ZERO went the other
# way, and exactly one stored duration changed - 302 s shorter, away from the
# un-evidenced expected-duration fallback it had been pinned to. #424 finishes
# 17.9 -> 10.8 min after the appliance; #427 is unaffected (its gate never
# reached the cap).
GATE_CADENCE_MEDIAN_FACTOR = 2.0

# NOTE: STANDBY_BAND_* constants live further down, after the DEVICE_TYPE_*
# definitions they reference (search "Standby-band stuck-in-RUNNING finalize").
# Underrun anomaly: a cycle that finishes in less than this fraction of its
# matched profile's median duration is flagged "underrun" (post-cycle only,
# never a live signal — computed in _async_process_cycle_end after the cycle
# ends). Mutually exclusive with overrun: only set when no runtime anomaly fired.
CYCLE_UNDERRUN_ANOMALY_RATIO = 0.55   # below 55% of expected duration = underrun

# Energy anomaly thresholds: a cycle whose energy deviates by more than this
# many standard deviations from the profile's historical average is flagged
# "energy_spike" or "energy_low". Stored separately from the duration anomaly
# so both can coexist. Requires at least 3 labeled cycles for the reference stats.
ENERGY_ANOMALY_Z_THRESHOLD = 2.5   # |z-score| above this = energy anomaly

# Profile warm-up mode: a newly-created profile with fewer than this many
# labeled cycles skips auto-labeling and always requests manual confirmation.
# Prevents the system from confidently mis-labeling cycles before it has seen
# enough examples of the program. 5 until 0.5.8 (audit UI-26): eight programs
# meant up to 40 confirmations before the first auto-label; the label gates
# (margin, ambiguity, label_confidence) now carry what the extra prompts guarded.
CONF_PROFILE_MIN_WARMUP_CYCLES = 2   # labeled cycles before auto-labelling is enabled

# Review budget per programme (2026-11-03 audit item 1): a cycle the label gate
# refused is queued for review only while its detected programme has fewer than
# this many review requests that are still waiting or were answered without a
# correction (confirmed, dismissed, or relabelled to that same programme). A
# correction does not spend it: the matcher is still pulling other programmes'
# cycles onto this one, which is where an answer helps. Measured with
# `devtools/closed_loop_eval.py --arms shipped` (13 devices, 371 cycles, every
# request answered): no budget 105 questions, top-1 78.2%; this budget 60 questions,
# 78.4% (1: 45, 75.5%; 3: 75, 77.9%; never answering: 69.3%). Half answered
# (`shipped_p50`, answer seeds 0-2): 60 raised instead of 108, 75.1% vs 75.7%.
REVIEW_BUDGET_PER_PROFILE = 2

# Shape drift detection: compares the average power-curve envelope of the
# earliest third of a profile's cycles against the most recent third.
# A Pearson correlation below SHAPE_DRIFT_THRESHOLD signals drift.
SHAPE_DRIFT_THRESHOLD = 0.85          # envelope correlation below this = shape drifting
SHAPE_DRIFT_MIN_CYCLES = 10           # minimum labeled cycles to check drift
SHAPE_DRIFT_RESAMPLE_N = 50           # points for envelope comparison

# Unlabeled-cycle shape clustering (A3): when suggest_coverage_gaps finds
# duration-bucketed clusters of unmatched cycles, it also checks whether the
# power-curve shapes within each bucket are similar enough to suggest a new
# profile.  Uses a normalized cross-correlation on resampled traces.
CLUSTER_SHAPE_SIMILARITY_THRESHOLD = 0.75   # min correlation for shape-similar cluster
CLUSTER_RESAMPLE_N = 50                      # points for pairwise comparison

# Terminal-drop fast finalize (on for TERMINAL_DROP_DEFAULT_ON_DEVICE_TYPES, else
# gated on CONF_ENABLE_ML_MODELS; detector_config.terminal_drop_enabled decides
# for the manager and the Playground). A hard cliff-to-~0 at an elapsed offset EARLIER than this
# device has ever legitimately gone quiet (learned from its own completed
# cycles: a pause, or since #516 a cycle's own end) is an anomaly - almost
# certainly a real stop (plug pulled / cancelled) rather than a soak pause -
# so the cycle is finalized quickly instead of waiting
# out the full soak-bridging min_off_gap (up to 8 min for washers, 1 h for
# dishwashers). Asymmetric like the ML end-guard, but the opposite direction: it
# can only SHORTEN the end wait, and only for anomalously-early drops.
TERMINAL_DROP_OFF_DELAY_SECONDS = 90    # shortened below-threshold wait once terminal
TERMINAL_DROP_MIN_CLEAN_CYCLES = 3      # completed cycles needed before we trust the baseline
TERMINAL_DROP_MIN_QUIET_SPAN_S = 60     # sustained sub-threshold span that counts as a legit quiet period
TERMINAL_DROP_EARLINESS_RATIO = 0.8     # fire only if drop starts < ratio * earliest-ever-quiet offset
TERMINAL_DROP_MIN_PEAK_RATIO = 5.0      # cycle must have been clearly ON (peak >= ratio * stop_threshold)
# Familiarity/novelty gate: an early hard drop is only trusted as terminal when
# the cycle's power level is one this device has produced before.  A very early
# drop (below the matcher's duration gate) can't be confirmed by match
# confidence, so power level is the signal available that early: a cycle peaking
# outside the device's historical peak range (widened by this tolerance) is
# treated as potentially a NEW program and DEFERRED to the proven slow path
# rather than assumed to be a stop.
TERMINAL_DROP_PEAK_FAMILIAR_TOL = 0.4
# Device types that get the terminal-drop finalize whatever the "Apply smart
# models" toggle says (audit ML-08). It is pure statistics, not a model, and only
# dishwashers gain from it: a plug pulled mid-wash closes in 3-4.5 min instead of
# waiting out 70-121 min (and being stored as completed); washers: 0 fires.
# Without the toggle it fires only on a committed, unambiguous match
# (detector_config.terminal_drop_may_fire).
TERMINAL_DROP_DEFAULT_ON_DEVICE_TYPES = frozenset({"dishwasher"})

DEFAULT_AUTO_TUNE_NOISE_EVENTS_THRESHOLD = 3  # Ghost cycles before threshold adjustment

# Anti-wrinkle defaults (advanced; disabled by default)
DEFAULT_ANTI_WRINKLE_ENABLED = False
DEFAULT_ANTI_WRINKLE_MAX_POWER = 400.0  # W
DEFAULT_ANTI_WRINKLE_MAX_DURATION = 60.0  # s
# Quiet level in anti-wrinkle, floored at stop_threshold_w (no longer a setting).
DEFAULT_ANTI_WRINKLE_EXIT_POWER = 0.8  # W
# Quiet gap a machine may leave between two anti-wrinkle pulses before the mode
# ends. Keeps the previous hardcoded behaviour as the default; dryers whose
# pulses sit further apart (a heat-pump dryer measured 130-660 s) need a higher
# value, otherwise the mode drops out after the first pulse and every later one
# surfaces as an aborted false start.
DEFAULT_ANTI_WRINKLE_IDLE_TIMEOUT = 120.0  # s

# Delayed-start detection defaults (disabled by default).
#
# The detector watches for sustained power between stop_threshold_w and
# start_threshold_w (the "standby band"): a machine sitting in that band
# for at least DEFAULT_DELAY_CONFIRM_SECONDS is in delayed-start mode, not
# off and not running. Short menu-navigation peaks above the band are
# ignored because they don't sustain long enough to satisfy the normal
# start-duration gate.
DEFAULT_DELAY_START_DETECT_ENABLED = False
DEFAULT_DELAY_CONFIRM_SECONDS = 60.0  # s - sustained standby before DELAY_WAIT engages
DEFAULT_DELAY_TIMEOUT_HOURS = 8.0  # h - give up waiting after this long

# #565: the shortest pause, dip or spike marked as a cycle anomaly, in seconds.
# 0 keeps the built-in minimums (25 s pause, 45 s dip, 30 s spike); a larger value
# raises all three to it, never lowers them. Two readings of a plug read every 30 s
# already span 25 s, so a normal short pause was marked. Display only.
CONF_ARTIFACT_MIN_DURATION = "artifact_min_duration"
DEFAULT_ARTIFACT_MIN_DURATION = 0

# Pump Monitor settings (pump device type only)
CONF_PUMP_STUCK_DURATION = "pump_stuck_duration"  # Seconds before a running pump is flagged as stuck
DEFAULT_PUMP_STUCK_DURATION = 1800  # 30 min - typical sump pump runs <60 s; 30 min implies motor is jammed
EVENT_PUMP_STUCK = "ha_washdata_pump_stuck"  # Fired when stuck-pump threshold is exceeded
# Discussion #452: a cycle halted on a flat standby-level plateau (an unbalanced
# load, a door warning). Once per stall, display/automation only, never a
# notification (CycleDetector.stalled).
EVENT_CYCLE_STALLED = "ha_washdata_cycle_stalled"
CYCLE_ANOMALY_STALLED = "stalled"  # the state sensor's cycle_anomaly while stalled

# Profile Matching Thresholds
CONF_PROFILE_MATCH_THRESHOLD = "profile_match_threshold"
CONF_PROFILE_UNMATCH_THRESHOLD = "profile_unmatch_threshold"  # Retired in 0.5.9: fixed at DEFAULT_PROFILE_UNMATCH_THRESHOLD; key kept for migration

DEFAULT_PROFILE_MATCH_THRESHOLD = 0.4
DEFAULT_PROFILE_UNMATCH_THRESHOLD = 0.35

CONF_DTW_BANDWIDTH = "dtw_bandwidth"
DEFAULT_DTW_BANDWIDTH = 0.20  # 20% Sakoe-Chiba constraint

# ─── Matching pipeline scoring constants (analysis.py) ────────────────────────
# Previously scattered as magic numbers in analysis.py / profile_store.py.
# Centralised here so the scoring formula is auditable in one place and the
# ambiguity threshold cannot drift between its two call sites.
#
# Core similarity (Stage 2): score = CORR_WEIGHT*max(0,corr) + MAE_WEIGHT*mae_score
# where mae_score = MAE_SCALE / (MAE_SCALE + scaled_mae). See MATCH_MAE_SCALE_MODE
# in analysis.py for how scaled_mae is normalised across device power scales.
# 0.45 tuned via devtools/dtw_ab_eval.py: weighting MAE more (0.6->0.45 corr)
# lifted leave-one-out top-1 74%->79.5% AND the recall/FP net 10.7%->13.7% (FP
# flat), i.e. a genuine discrimination gain, not confidence inflation. 0.35-0.45
# is a broad plateau; 0.45 is best on top-1/MRR.
MATCH_CORR_WEIGHT = 0.45           # MAE weight is (1 - MATCH_CORR_WEIGHT), computed inline
MATCH_MAE_SCALE = 100.0            # half-saturation point of the MAE score curve
# Scale-invariant MAE (5c): the raw MAE is expressed relative to the current
# cycle's peak power before scoring, so the same *proportional* error yields the
# same confidence on a 200 W dishwasher and a 2000 W dryer. Calibrated to be
# behaviour-neutral at MATCH_MAE_REF_PEAK: at that peak scaled_mae == raw mae, so
# existing thresholds keep their meaning. The current cycle's peak is common to
# every candidate in a match, so this does not change candidate ranking.
MATCH_MAE_REF_PEAK = 1000.0        # peak (W) at which scoring matches the legacy formula
MATCH_MAE_PEAK_FLOOR = 50.0        # floor so tiny/idle traces don't explode the ratio
MATCH_KEEP_MIN_SCORE = 0.1         # candidates scoring below this are discarded
# Shortest resampled current-cycle trace the matcher will score. Below this a
# correlation is noise, so both match paths decline rather than return a number
# nobody should act on. Named because the value was duplicated as a bare literal
# in async_match_profile and in the Playground's matcher, and the two drifted:
# the sim scored 5-point stretches that production had already rejected.
MATCH_MIN_RESAMPLED_POINTS = 12
# DTW refinement (Stage 3): blended = DTW_BLEND*core + (1-DTW_BLEND)*dtw_score,
# dtw_score = DIST_SCALE / (DIST_SCALE + scaled_dtw_distance).
MATCH_DTW_BLEND = 0.5
MATCH_DTW_DIST_SCALE = 50.0
MATCH_DTW_REFINE_TOP_N = 5         # DTW is applied to this many top candidates.
                                   # On the shipped path 3 ties 5 and 8 is
                                   # identical to 5; 1 costs -0.92pp mid-cycle
                                   # (audit MR-05).
# Stage-3 DTW modes (config key "dtw_mode"):
#   "legacy" - original: raw sequences, distance / len(current), fixed 50 W scale.
#   "scaled" - both sequences resampled to MATCH_DTW_RESAMPLE_N and the distance
#              expressed relative to the current peak (behaviour-neutral at
#              MATCH_MAE_REF_PEAK), matching the Stage-2 MAE treatment.
#   "ddtw"   - like "scaled" but warps on the first derivative (slope) of the
#              curves, so alignment is driven by shape rather than absolute level.
#   "ensemble" - blend of "scaled" and "ddtw": ENSEMBLE_W*L1 + (1-W)*DDTW. Default.
# Measured on the shipped path (devtools/eval.py, audit MR-05), vs ensemble: DTW off
# -2.16pp mid-cycle top-1 (-3.78 at 25%) but +0.16 at cycle end (n.s.); scaled
# alone -0.32, ddtw alone -0.16. Stage 3 earns its keep mid-cycle only. (The older
# dtw_ab_eval table, off 62.4% ... ensemble 70.7%, predates item 303 and did not
# run the shipped matcher.)
DEFAULT_DTW_MODE = "ensemble"
MATCH_DTW_RESAMPLE_N = 200         # common grid length for "scaled"/"ddtw" DTW
MATCH_DDTW_DIST_SCALE = 30.0       # half-saturation for derivative-DTW distance
MATCH_DTW_ENSEMBLE_W = 0.7         # weight on L1 vs DDTW in "ensemble" mode
# Envelope alignment grid cap: maximum number of time-grid points used by
# compute_envelope_worker. The DTW cost matrix is (n+1)x(m+1)x8 B float64;
# both n and m derive from this cap, so memory is bounded to roughly
# MAX_ALIGN_GRID_POINTS² x 8 B ≈ 32 MB at 2000 — regardless of cycle duration
# or recording density. Without this cap a 4 h cycle at 1 Hz asks for 1.81 GB
# in a single np.full, which OOM-kills Home Assistant (issue #388).
MAX_ALIGN_GRID_POINTS = 2000
# Ambiguity: top1-top2 score gap below this flags the match as ambiguous.
# Once a matched cycle has run past its programme's own expected length by this
# ratio, the fallback end gate stops waiting out the full `min_off_gap` and waits
# only END_GATE_LATE_SECONDS of quiet (register item 306). `min_off_gap` exists to
# bridge mid-cycle soak periods; past the end of the programme there is nothing
# left to bridge, and its default is a blind per-device prior (480 s washer /
# 600 s washer-dryer / 3600 s dishwasher) that almost nobody tunes - 12 of the 27
# real user exports carry an effective end wait of 30-60 min because of it.
# Shorten-only and bounded: the user's explicit `off_delay` stays the floor, so
# only the blind prior shrinks, and it is inert on unmatched cycles.
END_GATE_LATE_RATIO = 1.05
END_GATE_LATE_SECONDS = 300.0

# Device-resolved on a washing machine: see END_GATE_LATE_RATIO_BY_DEVICE
# and resolve_end_gate_late_ratio below, next to the device-type constants.

MATCH_AMBIGUITY_MARGIN = 0.05
# Separate, WIDER margin required before a finished cycle is auto-labelled
# (register item 310). Deliberately NOT the same constant as
# MATCH_AMBIGUITY_MARGIN: that one also gates Smart Termination via the
# detector's `_match_ambiguous`, so widening it there would defer terminations
# and undo the end-lag work of item 306. This one is consulted only where a
# label is recorded.
#
# Auto-labelling is the asymmetric decision - a wrong label silently reshapes the
# profile's avg_duration and therefore every future estimate, while a missed one
# only asks the user. Measured over 606 completed folds (post-item-307):
#   margin  coverage  precision  wrong labels
#    0.05      84.3%      86.3%      69   <- confidence-only, the old behaviour
#    0.08      77.3%      88.7%      52
#    0.10      72.2%      90.0%      43
# 0.08 is the argmax of right - 2 x wrong (a wrong label costing twice a missed
# one) and was independently selected by grouped cross-validation in all five
# held-out device groups. The absolute score is a much weaker guide here:
# AUC 0.625 against the margin's 0.792.
MATCH_LABEL_MIN_MARGIN = 0.08
# Gap between the best and second-best candidate at which a mid-cycle switch may
# skip the persistence wait (register item 305). The absolute score is close to
# useless for this mid-run (AUC 0.535, because a prefix of a long programme looks
# like a finished short one); the top1-top2 margin reaches AUC 0.773. Replayed over
# 594 cycles x 10 checkpoints: 70.4% -> 72.6% end-of-cycle correctness, 16 better /
# 3 worse, McNemar p = 0.0044, at 0.14 displayed switches per cycle against 0.07.
# The sweep is monotone (0.05 -> +6.7pp at 0.27 flips, 0.08 -> +5.1, 0.10 -> +3.0),
# so this is the conservative end of an accuracy/stability trade. Do not retune it
# in isolation: any Stage-2 scoring change rescales the margin along with it.
MATCH_DECISIVE_MARGIN = 0.12
# Issue #530: a hand-picked program the running cycle does not look like
# (match_rules.program_mismatch_tick). While a program is picked by hand the live
# match does not run; a background match on the same profile_match_interval
# cadence ranks the trace without changing anything, and the mismatch is
# established once another program beats the picked one by at least
# PROGRAM_MISMATCH_MIN_MARGIN on PROGRAM_MISMATCH_PERSISTENCE consecutive
# background matches, with at least PROGRAM_MISMATCH_MIN_FRACTION of the picked
# program's usual duration elapsed. A margin, not the confidence (item 305): per
# tick the deficit separates a wrong pick from the right one at AUC 0.89, the
# pick's own score at 0.79. devtools/program_mismatch_eval.py (LOO, 946 labelled
# cycles of 86 devices, a match on the first reading one profile_match_interval
# after the last, as the manager schedules it):
#   margin persist minfrac  false alarm  wrong picks caught  at (median)
#    0.12      3     0.25      7.1%            70.4%            0.33
#    0.15      6     0.50      2.0%            48.6%            0.59
#    0.18      6     0.50      1.3%            38.4%            0.62
#    0.22      6     0.50      0.6%            28.6%            0.62
# False alarm: the cycle's own program picked (once per cycle); 5 of the 12 here
# are on the 437 cycles of single-appliance histories (1.1%), the rest on store
# packages that hold one programme under two names. Caught: every other programme
# of the device picked, one without a template or a learned duration counted as
# missed; 42.6% for the one closest in duration. "At": fraction of the cycle
# elapsed. The false alarms are mid-cycle matcher errors, so no threshold reaches
# zero. 0.18 was chosen when it kept own-history alarms at the strictest row's (3
# of 449, on a replay that matched at fixed interval marks); the two added since
# hover at the bar (0.17-0.20 at one end of a six-match run), which a shift of the
# match times moves across it (0.20 holds 3 of 437 at 33.3% caught).
PROGRAM_MISMATCH_MIN_MARGIN = 0.18
PROGRAM_MISMATCH_PERSISTENCE = 6
PROGRAM_MISMATCH_MIN_FRACTION = 0.5
# The first commit of a live programme (match_rules.decide_switch, Case 1). A winner
# that is AMBIGUOUS on the tick (inside MATCH_AMBIGUITY_MARGIN of the runner-up, or
# flagged by a Stage-5 safeguard) commits only once it has led for this many times
# match_persistence consecutive matches; a clear winner still commits at
# match_persistence. Until 0.5.8 an ambiguous winner committed at match_persistence
# too. Measured alone (devtools/decisive_margin_eval.py --switching --loo, 291
# labelled cycles): first programme shown right on washers 29.8 -> 34.2%,
# dishwashers 90.8 -> 93.1%, washer switches per cycle 1.32 -> 1.12, for a median
# first commit 17.8 -> 19.5 min on washers (dishwashers unchanged at 11.1 min).
# Not "never": a stable winner of an always-close pair must still get a programme
# and an ETA (offline, waiting for a clear tick left 4 washer cycles uncommitted).
MATCH_AMBIGUOUS_COMMIT_FACTOR = 2
# DISPLAY ONLY - never a gate (audit MATCH-DECIDE-15/18). The Status card's
# "Uncertain: X or Y, ~N% sure" figure while the live match is undecided:
# P(the leading guess is the right programme) as a monotone piecewise-linear map
# of the live top1-top2 margin, clamped at both ends. Being monotone, gating on it
# equals gating on the margin, so it adds nothing as a gate and must not become one.
# Fitted by devtools/margin_display_fit.py on devtools/eval.py --mode full, cuts
# 0.1-0.9 (2324 live prefix folds from 48 exports, matcher-produced labels
# excluded): 26% right at margin ~0 rising to 89% past 0.37; leave-one-source-out
# ECE 0.059 (Brier 0.191 vs base rate 0.229). A lone candidate has no runner-up
# (its margin is a 1.0 sentinel) and is right far less often than a real 1.0
# margin, so it gets its own figure.
MATCH_SURE_KNOTS: tuple[tuple[float, float], ...] = (
    (0.007, 0.26), (0.036, 0.41), (0.064, 0.50), (0.099, 0.59),
    (0.159, 0.73), (0.252, 0.84), (0.373, 0.89),
)
MATCH_SURE_SINGLE_CANDIDATE = 0.59
# Prefix-landscape guard (#288): when a non-winning candidate is at least this
# much longer than the matched profile AND has a decent shape score (before Stage-4
# duration penalty), the current trace may be a *prefix* of that longer program
# rather than a completed short one. Ratio chosen so that programmes within ~50% of
# each other (e.g. Quick 46 min vs Eco 60 min, ratio 1.30) do not trigger the guard
# but genuine prefix pairs like Quick 46 vs Normal 88 min (ratio 1.91) always do.
# Since audit LIVE-18 it guards only the dryer anti-crease finalize
# (`MatchResult.is_prefix_ambiguous_full_shape`): at the ENDING gates it was every
# false block at a genuine end.
SMART_TERM_LANDSCAPE_RATIO = 1.5       # candidate must be >= 1.5× the matched duration
SMART_TERM_LANDSCAPE_MIN_SHAPE = 0.40  # minimum shape score (pre-Stage-4) to qualify

# Issue #364: the landscape guard above has three structural false negatives, all
# reproduced by field reports on a multi-programme Miele washer:
#   (1) it needs a longer profile to EXIST in the candidate pool, so an untrained
#       longer programme is uncatchable;
#   (2) it qualifies the longer candidate on its shape score against its FULL
#       envelope, but a trace that is only part-way through a longer programme
#       scores poorly against that programme's whole curve;
#   (3) the 1.5 ratio is knife-edge - on a real 13-programme washer the observed
#       neighbour ratios are 1.12-1.48, so the guard never fires at all.
#
# (a) Prefix scoring (for 2 + 3) was REMOVED in 0.5.8. It re-scored a longer
# candidate against its own curve truncated to the elapsed time and blocked the
# ENDING gates when that beat the winner's shape score by 0.15 (floor 0.40, ratio
# > 1.10, at most 3 scorings per match). #400 took its premise away: Stages 2/3
# now score a running cycle against every candidate's truncated curve, so a longer
# programme whose start explains the trace better mostly wins the match itself.
# Measured on the shipped matcher (devtools/prefix_guard_eval.py --quiet-cuts
# --sweep, leave-one-out, 71 devices): 0 of 713 genuine ends and 0 of the 7 quiet
# split positives (ENDING quiet inside a pause power later resumed from, the only
# moment Smart Termination can split a cycle) at every point of a margin 0-0.15 x
# floor 0-0.60 x ratio 1.0-1.5 grid - their best prefix margin was -0.024. What it
# caught were mid-activity cuts that never reach ENDING, which (b) blocks.
#
# (c) Pause evidence (#424), on the #288 term. It asks whether the trace LOOKS like
# the start of a longer programme, not whether that programme could be quiet right
# now. A longer candidate can only explain a below-`stop_threshold_w` moment if it
# is a programme that pauses below that threshold mid-cycle, so a candidate whose
# stored cycles never once did no longer counts. Any stored pause of this length
# keeps the guard; a programme with no traced evidence keeps it too. (Measured when
# it also fed the ENDING gates: genuine-end fires 186/689 -> 142/689 on the old
# harness, which OR-ed both terms.)
SMART_TERM_PREFIX_MIN_PAUSE_S = 60.0

# (b) Power plausibility (fixes 1, the untrained case, which no candidate-pool guard
# can reach).  Both Smart-Termination paths key on `elapsed >= 0.98 * expected` and
# neither checks whether the appliance is still WORKING, so a mis-matched shorter
# profile finalises a cycle mid-wash.  Compare the trailing mean power against what
# the matched profile itself draws at its own end: if we are drawing several times
# that, this is not the end of anything.
#
# The two windows must cover the same FRACTION of the run, or the comparison is not
# like-for-like.  A fixed 300 s trailing window is 4% of a cotton wash but a third
# of a 15-minute "Spin & Drain", whose trailing mean is then the spin itself while
# its profile tail is the quiet moment after the pump stops - ratios of 45-310x on
# perfectly normal cycle ends.  So the trailing window is
# `expected_duration * SMART_TERM_TAIL_WINDOW_FRAC`, clamped; that alone is strictly
# better at every threshold (e.g. at 4.0x: false blocks 5% -> 3%).
#
# Swept with devtools/prefix_guard_eval.py over the whole cycle_data corpus (19
# devices, 225 labelled cycles, leave-one-out): 114 folds where a shorter profile
# is winning mid-cycle (the #364 split condition) vs 165 genuine cycle ends.
#   ratio  caught      false-blocked
#   3.0    27%         8%
#   3.5    25%         4%   <- shipped, the knee
#   4.0    20%         3%
# 3.0 -> 3.5 halves the false blocks for 2pp of catch, and the reported cases sit
# at 4-8x so they stay caught.  A false block only costs a later finish (the
# power-based fallback timeout still ends the cycle); a miss costs a split cycle.
# ~1 in 5 of the remaining false blocks had a wrong top-1 anyway, where blocking is right.
# Re-measured 2026-10-04 on the shipped matcher (item 483, `--quiet-cuts`): at 3.5x
# it catches 156 of 508 split positives with 0 of 675 false blocks.
SMART_TERM_TAIL_MAX_RATIO = 3.5        # block while trailing mean > this x profile tail
SMART_TERM_TAIL_WINDOW_S = 300.0       # upper clamp on the trailing window
SMART_TERM_TAIL_WINDOW_MIN_S = 60.0    # lower clamp (short programmes)
SMART_TERM_TAIL_MIN_POINTS = 3         # too few samples -> no opinion, do not block
SMART_TERM_TAIL_WINDOW_FRAC = 0.05     # both windows = last 5% of the run

# Number of points in the compact reference-profile curve exposed on the
# `_program` sensor (`profile_store.reference_curve`). Chosen so the resulting
# `[[offset_s, watts], ...]` attribute stays comfortably under ~1 KB regardless
# of cycle length; the raw envelope can be hundreds to thousands of points.
REFERENCE_PROFILE_CURVE_POINTS = 50
# Duration + energy agreement blended into the final score. Shape correlation
# alone cannot separate profiles that differ mainly in duration/energy (a real
# weakness on multi-program washing machines), so the final score is
# (1 - dur_w - en_w)*shape + dur_w*dur_agreement + en_w*energy_agreement, where
# agreement = 1/(1 + |ln(observed/expected)| / scale) is 1.0 on a perfect match.
# Weights 0.22 and scales tuned via devtools/dtw_ab_eval.py (weight x scale grid):
# a SHARPER agreement scale (halved) plus a moderately higher weight separates
# near-duplicate profiles on the same device rather than inflating confidence.
# This lifted the recall/FP net 13.7%->17.4% with the false-positive rate
# actually DROPPING (62.7%->59.9%). Raising weight alone at the old loose scale
# inflated both recall and FP (net-negative), so both knobs move together.
MATCH_DURATION_WEIGHT = 0.22
# Stage-4 duration weight while the cycle is still RUNNING (live match). Mid-cycle
# the duration term compares elapsed time with each candidate's FULL duration, a
# systematic pull toward shorter programmes (80% of 50%-elapsed errors picked a
# shorter one), so it carries less weight there. Measured leave-one-out on the
# shipped path: +0.97pp mid-cycle top-1 [+0.11, +1.86], completed cycles and the
# ambiguity rate unchanged (audit MR-03). The completed-cycle weight stays.
MATCH_DURATION_WEIGHT_IN_PROGRESS = 0.15
# The Stage-1 LOWER duration-ratio gate is skipped for a live match during the first
# this-many seconds of a cycle. Matching starts as soon as the cycle runs, and at
# 5-10 min elapsed/avg_duration is below the 0.10 floor for every programme longer
# than 50-100 min, so only short programmes could compete: the gate removed the
# true programme on 69/114 user folds at 5 min and 35/243 at 10 min. Composed from
# the measured records: 5 min +83/-2, 10 min +63/-6, 15 min +17/-7, 25% of the cycle
# +0/-1 (audit MATCH-CORE-02). From 15 min on the gate stays, where it stops a much
# longer programme stealing the match.
MATCH_MIN_RATIO_GRACE_S = 900.0

# Hazard end gate (audit DETECT-16). Past a match the ENDING fallback waits MARGIN
# x the longest below-stop pause the matched profile's traced evidence ever resumed
# from at or after this quiet's position (less SLACK of the run), never less than
# off_delay and never longer than before. Needs MIN_CYCLES traced cycles: a
# catalogue of one or two runs has not seen the programme's soaks.
# Until 2026-11-03 it was off for an ambiguous match and for a profile under
# MIN_CYCLES. Now an ambiguous match reads the catalogues of every candidate within
# MATCH_AMBIGUITY_MARGIN (a Stage-5 family's members; none while a Stage-5
# safeguard doubts the pick), rescaled onto the matched duration, and a thin
# profile the device's pooled catalogue (`ProfileStore.hazard_pause_catalogue`,
# match element 16); any programme without evidence keeps the old wait. Measured on
# programme truth (end_gate_eval --loo --all-formats, vs a378b5a): 47 ends sooner
# (41 washer, 4 washer-dryer, 2 dishwasher; -358 min: the contender union alone 18 /
# -175, the pool the other 29), 0 later, 0 new early ends or splits; washer lag
# median/mean/p90 11.84/15.64/33.03 -> 11.05/14.42/32.47 min, washer-dryer
# 6.25/8.22/15.75 -> 5.45/7.33/11.35. Switching the gate on for an
# ambiguous match with the matched profile's catalogue alone (the audit arm) ends
# 01KXGA3C a6c7a6a68c08 at the same point: 11 min after its programme, not a split.
END_GATE_HAZARD_MARGIN = 1.25
END_GATE_HAZARD_MIN_CYCLES = 3
END_GATE_HAZARD_POSITION_SLACK = 0.05
# Register item 498: a revoked match (divergence revert, or every candidate
# rejected) leaves an envelope-verified pause with no expected duration, which only
# high power cleared, so a finished cycle sat until the force stop. Released once the
# gap-free quiet reaches END_GATE_HAZARD_MARGIN x the longest below-stop pause the
# revoked programme's traced cycles ever resumed from, never before max(off_delay,
# min_off_gap, ENDING_HARD_FINALIZE_MIN_QUIET_S) (what the unmatched fallback waits
# anyway) and, above that floor, never after this cap: past the corpus's longest
# resumed pause x margin (a 6838 s dishwasher drying phase before its pump-out ->
# 8548 s) and 1.5 h inside the watchdog's 4.5 h silence limit under a verified pause.
ORPHANED_PAUSE_MAX_WAIT_S = 10800.0
# Stage-4 "energy" agreement. By default it compares mean power (W), not Wh:
# cur_energy=mean(curr_arr) vs profile_mean_power. Washing machines and
# washer-dryers compare integrated energy instead (analysis.stage4_energy_mode).
# While elapsed < the template span both modes reduce to the mean ratio, so the
# device choice only acts at cycle end or after an overrun (audit MR-09).
MATCH_ENERGY_WEIGHT = 0.22
MATCH_DURATION_SCALE = 0.175       # ~ln ratio at which duration agreement halves
MATCH_ENERGY_SCALE = 0.25          # ~ln ratio at which energy agreement halves
# At cycle end Stage 4 takes a washer's expected energy from the median of the
# profile's own cycles (analysis.member_energy_reference) once it has this many;
# below it, and mid-cycle, the template's mean power x duration as before. 3 was
# measured slightly worse than 2 (eval.py full, cut 1.0: +3/-4 folds).
MATCH_ENERGY_REF_MIN_CYCLES = 2
# Issue #486: spin/heat rhythm agreement (spin_rhythm.py), a fourth Stage-4 term
# for washers (energy_mode "integrated"): when the last spin ended (the programme
# end, so an anti-crease tail costs nothing), how long the heater ran, and whether
# the intermediate spins are seconds-long spike pairs or sustained ramp+plateau
# spins. Graded against the profile's own member cycles. Completed cycles only:
# mid-cycle 0.2 lifted top-1 at 75% elapsed 59.3 -> 61.8 but moved 67 of 336
# replayed washer ends (mean end lag +0.43 min, end_gate_eval --loo --all-formats).
# Weight 0.35 (eval.py full, whole corpus, cut 1.0): 0.25 +3.25pp, 0.35 +3.98pp,
# 0.45 +3.98pp but label precision -3.3pp. Re-ranking only inside the label
# margin instead of a Stage-4 term was worse (learn-gate precision 31-67%).
MATCH_SPIN_WEIGHT = 0.35
MATCH_SPIN_WEIGHT_IN_PROGRESS = 0.0
# ...but a live MEMBER ranking the end gates do not read (MATCH_MEMBER_LIVE_GUARD:
# they read the single-template pass, which keeps the 0.0 above) takes the term at
# this weight: the displayed programme and the switching rules only. 0.2 vs off:
# eval.py full, whole corpus, top-1 at 75/50/25% elapsed 71.3/64.4/64.6 ->
# 72.0/65.4/65.2 (folds 25/19, 17/7, 10/4; #486 Miele 46.7/36.7/48.9 ->
# 55.6/44.4/54.4); switching replay over 360 washer/dryer cycles, programme right
# first / at cycle end / in the finish notification 51.1/66.7/68.6 ->
# 53.6/69.7/71.1%; end_gate_eval --loo --all-formats: no end moved on the 336
# washer and washer-dryer cycles; eta_eval programme MAE (paired) at 50/75/90%
# 21.5/17.0/11.5 -> 20.7/16.3/11.8 min. 0.35: top-1 +0.3pp more and 71.4/72.2% at
# the end, but first programme 51.4% (Miele 31.1 -> 26.7%) and a later cut piece of
# one already-split cycle ended 1.5 min later.
MATCH_SPIN_WEIGHT_IN_PROGRESS_DISPLAY = 0.2
# Washing machines only: washer-dryers lost 2/2/1 of 64 eval folds and one first-right
# of 20 at 0.2 (their drying phase breaks the rhythm descriptor), dryers have no raw
# trace for it.
MATCH_SPIN_DISPLAY_DEVICE_TYPES = ("washing_machine",)
SPIN_HEAT_FRAC = 0.5                # heater = readings >= this x the trace's peak
SPIN_LEVEL_K = 2.5                  # a spin event reaches this x the drum baseline
SPIN_MIN_MEMBERS_TOP2 = 3           # from this many members, mean of the best two
# Gaussian scales of [ln t_end, ln1p heat_min, ln1p sustained_inter_min,
# spikes per intermediate episode, ln1p final_sustained_min].
SPIN_FEATURE_SCALES = (0.06, 0.3, 0.35, 0.6, 0.2)
# Issue #400: once a RUNNING cycle has outlasted a candidate, that is hard
# evidence against it, and the penalty uses this sharper scale instead of
# MATCH_DURATION_SCALE. Only reached when the caller opts in via
# config["in_progress"]; the final match at cycle end keeps the symmetric term,
# where elapsed IS the cycle's true duration.
#
# Below a candidate's duration the term is deliberately UNCHANGED. Suppressing the
# penalty there ("we simply have not got there yet") was measured and rejected. On
# the shipped path (audit MR-02) it gains +4.65pp top-1 at 50% elapsed but costs
# -6.58pp at 98%, which is where Smart Termination reads the live match; it also
# raises the share of correct matches flagged ambiguous (11.2% -> 13.3%) and costs
# washer-dryers 18.2pp. Near the short programme's end it hands a longer sibling
# full duration agreement, so a dishwasher's 50 deg and 65 deg programmes land
# inside MATCH_AMBIGUITY_MARGIN of each other and Smart Termination is blocked
# (#393 is about finishing on time). The earlier "+0.7pp / -3.7pp at 90%" figures
# came from dtw_ab_eval, which does not run the shipped matcher.
MATCH_DURATION_SCALE_OVERRUN = 0.05
# Issue #400, shape half: while a cycle is running, Stages 2 and 3 score it against
# each candidate TRUNCATED to the elapsed time (reusing the #364 prefix machinery),
# but only while it is still clearly mid-run. Past this fraction of a candidate's
# own span the truncation starts discarding the very thing that separates a short
# programme from its longer sibling at the end - "I have already run longer than
# everything you have shown me". Measured on cycle_data: mid-cycle top-1 62.6% ->
# 71.0% at 0.7; at 0.8 the 90% checkpoint drops and a real dishwasher export loses
# Smart Termination, the same cliff the rejected duration credit fell off.
MATCH_PREFIX_SHAPE_MAX_RATIO = 0.7
# The fewest template samples a truncated prefix may keep and still be correlated
# and warped (analysis._prefix_point_count / prefix_shape_arrays), mirroring the
# matcher's >= 12-sample floor. Named SMART_TERM_PREFIX_MIN_POINTS while the
# removed #364 prefix guard shared it.
MATCH_PREFIX_MIN_POINTS = 12
# Issue #486: a profile with at least MATCH_MEMBER_MIN_CYCLES shape cycles is
# scored on its envelope (or golden) template AND on its most recent
# MATCH_MEMBER_MAX member cycles, nearest-neighbour style, and collapsed to one
# candidate per profile (mean of its best two templates) before the margin is
# read. One averaged curve cannot represent a programme whose heater runs 3 min
# on a full drum of warm water and 17 min on cold: on the #486 Miele the
# 23-cycle Easy Care 40 lost 9 of 23 folds to a 2-cycle profile. Members for
# 2-cycle profiles too was worse (whole corpus -0.5pp at cut 1.0).
MATCH_MEMBER_TEMPLATES = True
# Live too, unlike the rhythm term: at 75/50/25% elapsed they lift top-1
# 59.3/51.3/48.1 -> 67.5/58.6/59.5 (eval.py full, whole corpus; #486 Miele
# 25.6/15.6/17.8 -> 46.7/36.7/47.8). The end gates must not read the member
# scores, though: a profile with 16 member prefixes wins a running cycle far more
# easily than one with a single template (#486: a 1-cycle "Baumwolle 60 mit
# Vorwaesche" and "Jeans 30" were pulled to the 18-23-cycle Easy Care profiles
# and split), and the inflated confidence held a dryer's 80%-of-expected
# deferral past its end. So with MATCH_MEMBER_LIVE_GUARD the worker also scores
# the single-template path and the store hands the end gates THAT ranking as a
# match of its own: winner, confidence, expected duration, margin, #288 verdict
# (ProfileStore._single_template_gate, MatchResult.gate_*); the member ranking's
# own margin stays what the switching rules read. The first guard mixed the two
# (member winner, single confidence, the longer duration, "ambiguous" on any
# disagreement, both prefix verdicts OR'ed): vs members completed-only it ended
# 32 washer/dryer cycles > 1 min later (9 Miele by 5-21 min, 7 losing the
# anti-crease finalise) and 4 earlier. Single ranking whole: end_gate_eval --loo
# --all-formats identical to members completed-only but one cycle (+3.5 min,
# match cadence). Unguarded it was +3 splits and +2 dryer early ends. A contest
# zone (members only within 0.10 of the single-template top) halved the gain.
MATCH_MEMBER_IN_PROGRESS = True
MATCH_MEMBER_LIVE_GUARD = True
# Optional, OFF (MATCH_MEMBER_GATE_CONFIRM): let the end gates follow a CONFIRMED
# member winner instead (ProfileStore._member_gate_confirmed):
# the rankings name different programmes, the member winner is clear by its own
# margin, the single-template path scores it within MATCH_MEMBER_GATE_SINGLE_DELTA
# of its own winner, and the run's rhythm so far agrees with its members at least
# as well (within MATCH_MEMBER_GATE_RHYTHM_DELTA) as with the single winner's.
# Washers only: no other device type has a rhythm reference. end_gate_eval --loo
# --all-formats vs the single ranking whole: 15 washer cycles end 3-20 min sooner
# (Miele anti-crease finalise 44 -> 49 of 98, programme-end lag median/mean/p90
# 24.6/25.7/39.3 -> 24.2/24.9/38.5 min), none later, no new early end or split;
# trusting a longer member winner as well is part of that (never: 3 fewer).
# OFF: it is fragile at the margin. With the live member pre-screen
# (MATCH_MEMBER_LIVE_PRESCREEN) the #486 Miele fb530e305617 (a 1-cycle programme)
# had Pflegeleicht 40 clear by 0.051 instead of 0.019 at 98 min, past that
# profile's expected end, so the confirmation armed the anti-crease finalise and
# split the run (anti-crease EARLY + cut + split vs members completed-only). The
# single ranking whole is what the end gates were calibrated on.
MATCH_MEMBER_GATE_CONFIRM = False
MATCH_MEMBER_GATE_SINGLE_DELTA = 0.05
MATCH_MEMBER_GATE_RHYTHM_DELTA = 0.05
# Not dishwashers: they gained nothing (eval.py full, cut 1.0: 79.0 -> 79.6%) and
# their end gates moved (end_gate_eval --loo --all-formats: 2 more splits, one
# smart end lost, p90 lag 45.7 -> 56.5 min).
MATCH_MEMBER_DEVICE_TYPES = ("washing_machine", "washer_dryer", "dryer")
MATCH_MEMBER_MIN_CYCLES = 3
MATCH_MEMBER_MAX = 16
MATCH_MEMBER_KEEP = 3               # templates per profile kept after Stage 2 (Stage 3 cost)
# Live member-pass cost. Every member of every profile on the full Stage-2 shift
# search made a live match ~4.5x a single-template one (#486 Miele, 77 member
# templates: 116/90/72 vs 25/22/19 ms at 75/50/25% elapsed). Live only - the
# completed-cycle match keeps every member at full resolution: per profile, only
# the MATCH_MEMBER_LIVE_PRESCREEN members with the best cheap pre-score
# (analysis._member_prescores: ~100-point slices at the coarse cross-correlation
# lag, plus the member's own live Stage-4 duration/energy terms, one vectorised
# pass) get Stage 2, on both curves decimated by MATCH_MEMBER_LIVE_DECIM.
# 0 / 1 turn each off. eval.py full, whole corpus, top-1 at 75/50/25% elapsed:
# 67.6/58.6/59.5 -> 68.3/58.7/59.1 (Miele 46.7/36.7/47.8 -> 46.7/36.7/48.9); CPU
# ~3.4-4x -> ~1.8x a single-template match. Rejected: 2 members (Miele 41.1/
# 33.3/42.2), a shape-only pre-score (41.1/31.1/51.1), the K best profiles of the
# single ranking (K=3: 43.3/36.7/43.3 at 2.3x), 8 most recent members (35.6/33.3/
# 41.1), skipping the pass when the single ranking is decisive (barely cheaper).
# The two passes also share one Stage-3 scan (analysis._compute_matches, exact).
MATCH_MEMBER_LIVE_PRESCREEN = 3
MATCH_MEMBER_LIVE_DECIM = 2

# Per-run end expectation (2026-11-03 audit, item 2). Every washer / washer-dryer /
# dryer end gate keyed on one number, the single-template winner's expected
# duration: tail-inclusive and blind to the load. On a live member match the store
# also hands the end gates the gate profile's figure for THIS run
# (analysis.nearest_member_duration -> MatchResult.gate_run_expected ->
# match_rules.GateInputs.run_expected -> MatchContext element 17): the mean
# PROGRAMME duration (spin_rhythm.active_end_s, recorded per member by the envelope
# build as `member_prog_s`; the stored duration where a member has no quiet tail) of
# the RUN_EXPECT_NEAREST members nearest the run in energy over the same elapsed
# stretch (prefix energy, Stage 4 / Stage 5's pair), only with >=
# RUN_EXPECT_MIN_MEMBERS members, each of the nearest within
# RUN_EXPECT_MAX_ENERGY_LOG of the run and their durations within
# RUN_EXPECT_MAX_SPREAD_LOG of each other. Smart Termination's duration bar, the
# late shortening and the finish deferral (RUN_EXPECT_GATES) read it where it is
# SHORTER, never below RUN_EXPECT_FLOOR_RATIO of the profile's, never on an
# ambiguous match (CycleDetector._gate_expected_s); the anti-crease finalise, the
# #399 spin guard, the hazard gate and the hard finalize keep the profile's.
# end_gate_eval --loo --all-formats, programme truth, vs c42472e: 8 cycles end
# sooner (-72.4 min: 6 #427 AEG Eco washes -2..-16 min via Smart Termination, whose
# expected 129-131 min carries kept Smart-Termination tails over ~95 min programmes;
# one AEG dryer -5.5 and one Miele -2.0 via the deferral), none later, no early
# end, split, detected count, label or kept duration changed, Miele anti-crease
# table identical; washing_machine prog lag median/mean 10.87/13.87 ->
# 10.67/13.63, dryer 4.99/4.66 -> 4.95/4.58, dishwashers untouched (no members).
# Coverage is the limit: a per-run figure exists at 97 of 304 washer finishes (the
# gate profile is the label on ~52%, and a wrong profile's members are rarely near
# in energy). Rejected: the members' stored durations instead of their programme
# ends (2 sooner, -19.3 min: kept tails make neighbours disagree), floor 0.60 (the
# same 8, only a wrong-profile Miele deferral -7.0 instead of -2.0), spread 0.20 +
# energy 0.25 (11 sooner, -102.7 min, but Miele 2314861e5794's anti-crease tail
# became a second detected cycle). Offline (labels, members' programme ends,
# P + 3 min): |ln(min(R, mean) / programme)| washers 0.040 vs 0.143 for the mean.
# Not for the ETA: the displayed programme's figure scaling the countdown
# (x R / (expected - tail), eta_eval --all-formats, programme truth) moved the MAE
# at 10/25/50/75/90% 18.5/20.4/20.7/16.2/11.9 -> 18.1/20.7/20.7/16.0/11.8 (dryers
# +0.5 at 25%); only past 50% of expected 18.5/20.4/20.7/16.0/11.9 with dryers +0.3
# at 50% (washers 15.8 -> 15.6 at 75%). Early in a run the prefix energies of all
# members tie, so the nearest two are noise.
RUN_EXPECT_GATES: tuple[str, ...] = ("smart", "late", "defer")
RUN_EXPECT_NEAREST = 2
RUN_EXPECT_MIN_MEMBERS = 3
RUN_EXPECT_MAX_ENERGY_LOG = 0.15
RUN_EXPECT_MAX_SPREAD_LOG = 0.10
RUN_EXPECT_FLOOR_RATIO = 0.80

# Issue #486: remaining time counts down to the PROGRAMME end, not to the end of a
# Miele-style anti-crease tail (base ~3 W, pulses above the Stop Threshold until the
# door opens, up to ~36 min) that every stored duration of such a washer includes.
# The tail is the profile's median quiet time after its programme end
# (spin_rhythm.active_end_s / member_tail_reference, stored on the envelope as
# tail_ref; "after the last spin" read 50-60 min fake tails on washers without
# one), subtracted from
# the remaining time when at least ETA_TAIL_MIN_SHARE of at least
# ETA_TAIL_MIN_MEMBERS members have one and its median is >= ETA_TAIL_MIN_S.
# Progress % and every end gate still read the full expected duration.
# eta_eval --all-formats, LOO, against the programme end: #486 Miele MAE at
# 10/25/50/75/90% 32.6/31.2/28.3/23.7/20.8 -> 26.5/24.5/22.3/17.3/11.9 min (bias
# +16.8..+16.0 -> +2.3..+4.6); all washers 24.7/29.2/27.0/21.1/14.5 ->
# 21.4/25.7/24.5/18.8/11.0; washers without a tail and dryers unchanged.
ETA_PROGRAMME_END = True
ETA_TAIL_DEVICE_TYPES = ("washing_machine", "washer_dryer")
ETA_TAIL_MIN_S = 120.0
ETA_TAIL_MIN_SHARE = 0.5
ETA_TAIL_MIN_MEMBERS = 2

# States
STATE_OFF = "off"
STATE_DELAY_WAIT = "delay_wait"
STATE_IDLE = "idle"
STATE_STARTING = "starting"
STATE_RUNNING = "running"
STATE_PAUSED = "paused"
STATE_USER_PAUSED = "user_paused"
STATE_ENDING = "ending"
STATE_FINISHED = "finished"
STATE_ANTI_WRINKLE = "anti_wrinkle"
STATE_INTERRUPTED = "interrupted"
STATE_FORCE_STOPPED = "force_stopped"

# Register item 757: the Repairs entry (one per device, ``<this>_<entry_id>``) that
# names the automations and scripts pressing Force End Cycle, which means Finish
# since 0.6.3 (item 753). A transition notice: drop it once 0.6.x is old.
FORCE_STOP_ISSUE = "force_stop_is_finish"

# States in which a cycle is in progress: what `binary_sensor.*_running` reports.
# Only `running` used to count, so the sensor turned off during every soak, pause
# and the end wait, and automations that treat "off" as "done" fired mid-cycle
# (audit PLATFORM-06). STARTING is excluded (not yet a confirmed cycle), as is
# ANTI_WRINKLE (the cycle has finished; the drum only tumbles the load).
CYCLE_IN_PROGRESS_STATES = frozenset(
    {STATE_RUNNING, STATE_PAUSED, STATE_USER_PAUSED, STATE_ENDING}
)

STATE_UNKNOWN = "unknown"
STATE_CLEAN = "clean"  # Cycle ended but door not yet opened (laundry still inside)

# A cycle start from one of these owns no update intervals yet, so the manager drops
# the cadence intervals earlier false starts left pending (#458, items 504 and 515).
CADENCE_RESET_FROM_STATES = frozenset({
    STATE_OFF, STATE_UNKNOWN, STATE_DELAY_WAIT,
    STATE_FINISHED, STATE_INTERRUPTED, STATE_FORCE_STOPPED,
})

# Authoritative state -> display color map. Single source of truth for the
# full-screen panel (and any other frontend), surfaced over the WebSocket
# get_constants command so colors are defined in exactly one place. Values are
# CSS colors using Home Assistant theme variables with a hex fallback, so they
# adapt to the active theme. The "recording" key covers the manual recorder state.
STATE_COLORS = {
    STATE_OFF: "var(--state-inactive-color, #9e9e9e)",
    STATE_IDLE: "var(--state-inactive-color, #9e9e9e)",
    STATE_DELAY_WAIT: "var(--secondary-text-color, #757575)",
    STATE_STARTING: "var(--warning-color, #ff9800)",
    STATE_RUNNING: "var(--success-color, #4caf50)",
    STATE_PAUSED: "var(--warning-color, #ff9800)",
    STATE_USER_PAUSED: "var(--warning-color, #ff9800)",
    STATE_ENDING: "var(--info-color, #2196f3)",
    STATE_FINISHED: "var(--success-color, #4caf50)",
    STATE_ANTI_WRINKLE: "var(--info-color, #2196f3)",
    STATE_INTERRUPTED: "var(--error-color, #f44336)",
    STATE_FORCE_STOPPED: "var(--error-color, #f44336)",
    STATE_CLEAN: "var(--teal-color, #009688)",
    STATE_UNKNOWN: "var(--disabled-color, #bdbdbd)",
    "recording": "var(--error-color, #f44336)",
}

# Device Types
DEVICE_TYPE_WASHING_MACHINE = "washing_machine"
DEVICE_TYPE_DRYER = "dryer"
DEVICE_TYPE_WASHER_DRYER = "washer_dryer"
DEVICE_TYPE_DISHWASHER = "dishwasher"
DEVICE_TYPE_PUMP = "pump"
# Full-featured generic type for predictable appliances that don't fit any of the
# named categories. Participates in profile matching/learning like any other
# device type. Ships with neutral/safe defaults; the user tunes from there.
DEVICE_TYPE_GENERIC = "generic"
# Threshold-only bucket. No profile matching. Ships intentionally generic
# defaults; the user must configure thresholds and timeouts themselves.
# Config entries whose stored device_type is no longer supported are migrated
# to this bucket on load (see __init__.py), preserving their tuned options.
DEVICE_TYPE_OTHER = "other"
# Removed in 0.5.9 (maintainer decision 2026-10-19). Kept only for the migration
# that moves an entry on one of them to DEVICE_TYPE_GENERIC: see
# RETIRED_DEVICE_TYPE_OPTIONS below and options_utils.retire_device_type.
DEVICE_TYPE_AIR_FRYER = "air_fryer"
DEVICE_TYPE_BREAD_MAKER = "bread_maker"

# Device types whose Stage-4 "energy agreement" compares INTEGRATED energy
# (mean power x duration) instead of mean power. On these, same-base program
# variants differ mainly in temperature/spin at roughly equal duration, so
# integrated energy (which mean power dilutes) is the right discriminator -
# validated on real store data (washer top-1 +3.4pp, FP down). Other device
# types (dishwasher/dryer/...) keep mean power, because their programs are
# distinguished by duration and integrated energy would conflate the two axes
# (validated: it regresses there). See register item 99 / the cycle-variant
# discrimination spec. Defined from the device-type constants above (not string
# literals) so it can never drift from them.
STAGE4_INTEGRATED_ENERGY_DEVICE_TYPES = (
    DEVICE_TYPE_WASHING_MACHINE,
    DEVICE_TYPE_WASHER_DRYER,
)

DEVICE_TYPES = {
    DEVICE_TYPE_WASHING_MACHINE: "Washing Machine",
    DEVICE_TYPE_DRYER: "Dryer",
    DEVICE_TYPE_WASHER_DRYER: "Washer-Dryer Combo",
    DEVICE_TYPE_DISHWASHER: "Dishwasher",
    DEVICE_TYPE_PUMP: "Pump / Sump Pump",
    DEVICE_TYPE_GENERIC: "Other (Advanced)",
    DEVICE_TYPE_OTHER: "Threshold Device",
}

# 0.5.9: an entry on a removed device type migrates to DEVICE_TYPE_GENERIC (full
# matching and learning), and every setting where the old type ran on a default of
# its own keeps that value as an explicit option, so the detector it runs does not
# change. Only the values that differ from generic's are listed (the rest resolve
# the same): the completion floor and the minimum off gap the config builder took
# from DEVICE_COMPLETION_THRESHOLDS / DEFAULT_MIN_OFF_GAP_BY_DEVICE. A key the user
# has set is kept. Frozen: these are the values the old types shipped with.
RETIRED_DEVICE_TYPE_OPTIONS: dict[str, dict[str, int]] = {
    DEVICE_TYPE_AIR_FRYER: {CONF_COMPLETION_MIN_SECONDS: 300, CONF_MIN_OFF_GAP: 120},
    DEVICE_TYPE_BREAD_MAKER: {CONF_COMPLETION_MIN_SECONDS: 1800, CONF_MIN_OFF_GAP: 600},
}
# What the manager reads when low_power_no_update_timeout is unset.
DEFAULT_LOW_POWER_NO_UPDATE_TIMEOUT = 3600.0
# ...and a floor rather than a default, as (floor, value when unset): the manager's
# low-power silence budget was max(DEFAULT_NO_UPDATE_ACTIVE_TIMEOUT_BY_DEVICE[type],
# low_power_no_update_timeout), so the migrated option is the max of the two,
# whatever the user stored. (The bread maker's 7200 s in that map was never its
# no_update_active_timeout: the manager reads that one with the scalar default.)
RETIRED_DEVICE_TYPE_OPTION_FLOORS: dict[str, dict[str, tuple[float, float]]] = {
    DEVICE_TYPE_BREAD_MAKER: {
        CONF_LOW_POWER_NO_UPDATE_TIMEOUT: (7200.0, DEFAULT_LOW_POWER_NO_UPDATE_TIMEOUT),
    },
}

# Standby-band stuck-in-RUNNING finalize (#296).  Some appliances finish but hold
# a small, flat "anti-crease" / display standby draw that sits ABOVE stop_threshold_w
# (e.g. a ~2.5-3.2 W baseline while stop_threshold is ~1.2 W).  Because power never
# drops below the stop threshold, _time_below_threshold never accumulates, so the
# cycle never reaches PAUSED/ENDING and runs until the 8 h RUNNING cap — and the
# anti-wrinkle handler can't help because entering it requires a completed
# TIMEOUT/SMART finish that never happens (chicken-and-egg).  This detector spots a
# sustained, FLAT, tiny-fraction-of-peak plateau *past* the expected duration and
# finalizes the cycle (as a normal TIMEOUT completion, so an anti-wrinkle-enabled
# washer/dryer still routes into ANTI_WRINKLE afterwards).  Heavily gated so it can
# never end an active low-power phase: it needs a matched profile, elapsed >= 2x
# expected, and the whole recent window flat + below a small fraction of the cycle's
# own peak.  Restricted to wet appliances where a stuck baseline is unambiguously
# anomalous (a pump, a keep-warm hold etc. can be legitimate and are excluded).
STANDBY_BAND_FINALIZE_DEVICE_TYPES = (
    DEVICE_TYPE_WASHING_MACHINE,
    DEVICE_TYPE_WASHER_DRYER,
    DEVICE_TYPE_DRYER,
)
# #518: a dishwasher can idle above its stop threshold too (1.7 W on a 1.2 W stop),
# and then nothing closes the cycle until the power changes. It gets the finalise's
# near-stop tier only, and only once the run has had its programme's terminal event:
# the last run above TERMINAL_EVENT_PEAK_FRAC of the peak is a low-power event
# (<= TERMINAL_EVENT_MAX_PEAK_FRAC) ending at >= DISHWASHER_END_SPIKE_MIN_PROGRESS of
# the expected duration, after a quiet of at least half the matched profile's measured
# terminal quiet (element 11; unmeasured = no finalise). A dishwasher's drying is a
# flat standby-level plateau too, so without that evidence a run matched to a
# shorter programme would be closed before its pump-out. Not in the tuple above:
# that one also arms the stall display and the #399 spin guard.
STANDBY_BAND_TERMINAL_EVENT_DEVICE_TYPES = (DEVICE_TYPE_DISHWASHER,)
# Only past the programme's own expected duration (#445). Was 2.0, which on the
# reporter's 91 min Miele meant 91.5 minutes of idle before the cycle closed:
# that machine sits at 3.2-3.5 W after a programme ends, above its 2.56 W stop
# threshold, so _time_below_threshold never accumulates and this is the ONLY
# path that can end the cycle at all. Measured over 111 clean cycles from the
# whole corpus at 2.0 vs 1.0: no cycle that finished under 2.0 finished any
# differently, and two that never closed within their stored trace now close at
# 103% and 94% of expected. The three plateau conditions below are what make it
# safe - past expected AND >=10 min flat AND <=10% of the cycle's own peak is
# an appliance that has finished, not one still working.
STANDBY_BAND_MIN_RATIO = 1.0          # only past the expected duration
# ...but only for a plateau that IS the #445 shape: sitting at or just above the
# stop threshold, within max(STANDBY_BAND_NEAR_STOP_FACTOR x stop,
# stop + STANDBY_BAND_NEAR_STOP_W). 0.5.7 dropped the ratio for EVERY plateau the
# loose test below accepts - flat and under 10% of the heater peak, i.e. anything
# from a 0 W soak to a 70 W rinse on a 2 kW machine - so a run matched to a shorter
# programme was finalised mid-wash. Replaying the local corpus at 0.5.7 it fired on
# 8 washer cycles (0 at 0.5.6): 2 split, 6 lost 6-31 min of real activity, and none
# of the 8 plateaus sat within a few watts of the stop threshold. The #445 Miele
# (3.2-3.5 W idle on a 2.56 W stop), #458 (2.2 W on 1.76 W) and #427's AEG (0.7 W on
# 0.6 W) all do.
STANDBY_BAND_NEAR_STOP_FACTOR = 2.0
STANDBY_BAND_NEAR_STOP_W = 3.0
# Any other flat low plateau keeps the 0.5.6 gate: twice the expected duration.
STANDBY_BAND_LOOSE_MIN_RATIO = 2.0

# Ceiling on the measured post-activity quiet span a stored cycle may bank
# (register item 297). `profile_terminal_quiet_seconds` is a median over that profile's own
# cycles, so it is already self-limiting; this is the guard against a corrupted
# or hand-edited value licensing an unbounded tail - the one thing the field
# exists to prevent. Not a measurement of drying: 30 min did not cover it
# (register item 469). 01KGM619's Eco dries 4840-4860 s before its pump-out, so
# a run closed without one stored last activity + 1800 s (~8.0k s of an ~11.1k s
# programme). At 2 h: 12 such replays store 10.0-11.3k s, end lag unchanged on
# dishwashers but one cycle (+3 min) and no early end or split moved.
TERMINAL_QUIET_CAP_S = 7200.0
# A measured quiet span is only trusted as a tail allowance when the profile has
# actually shown it repeatedly (register item 297). Measured over 20 real profiles: the two
# dishwashers, which genuinely end in a passive drying phase, scored 20/20 and
# 17/17; every washing-machine profile that produced a value at all did so from
# 1-4 cycles out of 4-12, one of them 2400 s. Below these floors the accessor
# reports None and the caller keeps its previous behaviour.
TERMINAL_QUIET_MIN_OBSERVATIONS = 3
TERMINAL_QUIET_MIN_CONSISTENCY = 0.6
# Store key set by the v12->v13 migration and cleared once the one-time repair
# of banked cycle tails has run (register item 297). The repair itself cannot
# live in the storage migration, which sees only the store payload: deciding
# where a cycle's real activity ended needs `stop_threshold_w`, and that lives
# in entry.options. Same split as the v10->v11 marker-only bump.
BANKED_TAIL_REPAIR_KEY = "_banked_tail_repair_pending"
# Store key set by the v17->v18 migration (and an import of an older export) once
# cycle energies were re-integrated (#498); cleared when every envelope has been
# rebuilt, so `avg_energy` follows the cycles (#495). Rebuilding needs the matcher
# config and can take minutes on a large store, so it runs after setup, not in the
# migration.
CYCLE_ENERGY_REBUILD_KEY = "_cycle_energy_rebuild_pending"
# Store key: a dishwasher store has had the one rebuild under the #531 cut-off rule
# (`profile_store.cut_short_mask`). Absent on every store from before it, so a
# programme that was ending inside its drying stops at the first run after the
# update, not the second; the manager rebuilds every profile with traced evidence in
# the background after setup and sets it. No storage version.
CUT_SHORT_REBUILD_KEY = "_cut_short_rebuild_done"
# The revision of the #531 rule the marker records. A store rebuilt under an older
# one (0.6.1 wrote True) is rebuilt once more: 2 lets runs kept without a trace vote
# and a sibling quiet for most of the time after a run's end (CUT_SHORT_SIBLING_QUIET_SHARE).
CUT_SHORT_RULE_REVISION = 2
# Store key for the one pass that cuts the end wait off history-imported dishwasher
# cycles already labelled before the cut existed (#518). Absent counts as pending,
# so every store that predates it runs the pass once without a storage version;
# the manager sets it False when the pass is done. New labels are cut by the
# envelope rebuild (`ProfileStore._cut_backfill_tails_nosave`), not by this pass.
BACKFILL_TAIL_CUT_KEY = "_backfill_tail_cut_pending"
# Per-cycle field on a cut history-imported cycle (#518, register item 618): the
# readings the cut removed, the length and end it had, and the stop threshold it
# was judged at, so a later pass at another stop threshold can put them back and
# cut again from the full trace. Optional and additive (no storage version): a
# cycle without it is never restored. Written compact (trace_codec), never sent
# to the panel, never shared.
BACKFILL_TAIL_TRACE_KEY = "tail_cut_trace"
# Don't churn a cycle for a few seconds of tail: only rewrite one whose banked
# span is worth correcting. Measured median banking was 12.6 min, so this only
# skips noise.
BANKED_TAIL_REPAIR_MIN_S = 60.0
# A dishwasher's stored end never falls before this fraction of the shortest
# length the user has vouched for in its profile (`manual_duration`, a recorder
# capture, a golden cycle). Shared by the banked-tail repair and the live
# `_keep_tail_cap` (register item 384), so the two store the same duration.
TRUSTED_LENGTH_FLOOR_FRAC = 0.9
# A >= 10 min flat plateau. The watchdog tick (`check_standby_band`) also waits
# this long after the sensor's last report (items 742 / 744), so the window it
# judges holds no reading of the plug's.
STANDBY_BAND_WINDOW_S = 600.0
STANDBY_BAND_MAX_FRACTION = 0.10      # plateau level <= 10% of the cycle's peak
STANDBY_BAND_FLATNESS_FRACTION = 0.03  # window (max-min) <= 3% of the cycle's peak
STANDBY_BAND_FLATNESS_FLOOR_W = 2.0   # absolute flatness floor for low-peak devices

# Issue #296 follow-up: anti-crease ("Knitterschutz") back-to-back handling.
#
# After a wash finishes, some machines (e.g. Miele) hold a low-power tumble tail -
# a constant baseline plus periodic sub-``anti_wrinkle_max_power`` bursts, NO
# heating - until the door is opened.  To the power-off detector this looks like
# continued RUNNING (the bursts recur faster than off_delay and keep reviving the
# cycle out of ENDING), so the cycle never finalises into STATE_ANTI_WRINKLE - the
# state that is designed to absorb the tail and split off the next wash.  If a
# second load is started before the door is opened, the whole sequence
# (wash -> tail -> wash -> tail) merges into one multi-hour "cycle".
#
# Two coordinated mechanisms fix it, BOTH opt-in via ``anti_wrinkle_enabled`` and
# gated to the anti-wrinkle device types (see ``anti_wrinkle_active`` in
# cycle_detector):
#
#  * a proactive finalise (``_is_anticrease_tail`` -> Smart Termination into
#    ANTI_WRINKLE): once a *matched* cycle is past its expected duration AND the
#    recent window shows only the low-power tail, finalise without waiting to reach
#    ENDING through the burst-defeated off_delay path;
#  * a match freeze (``_try_profile_match`` guard) under the SAME condition, so
#    re-matching on the growing flat tail cannot drift the label to a longer
#    near-duplicate profile (which would push expected_duration out and break the
#    finalise gate) - the field failure that breaks Smart Termination.
#
# Gated on ``elapsed >= expected * ratio`` so a legitimate mid-wash low-power phase
# can NEVER trigger it: a washer spends most of its cycle below
# ``anti_wrinkle_max_power`` (only brief heating spikes exceed it), but every
# observed clean cycle's mid-cycle sub-max_power gap ENDS well before its expected
# duration, while the anti-crease tail BEGINS after it.  Also requires a genuinely
# energetic cycle (peak above ``anti_wrinkle_max_power``) so a low-power program
# that never heats is left alone.  Asymmetric (finalise-only, can only shorten the
# wait) and self-correcting (a new wash's heating burst leaves the regime and
# re-arms matching).
# Issue #429: the ratio is per-appliance (CONF_ANTI_CREASE_FINALIZE_RATIO, range
# 0.50-1.00, empty = this default), for the same reason as #393 - and note that
# this is a DIFFERENT gate from CONF_SMART_TERMINATION_DURATION_RATIO, which
# gates Smart Termination rather than the finalise into STATE_ANTI_WRINKLE.
# ``_expected_duration`` is the profile's outlier-filtered arithmetic MEAN, so on
# a sensor-dry program (runtime follows the load, not the clock) a fixed 98% of
# the mean is unreachable for about half the runs by construction, and the path
# built for exactly that tail can never engage. Measured by the reporter on a
# condenser dryer: 15 of 15 matched runs landed at 0.38-0.92 of expected and all
# 15 ended by fallback timeout, 14-39 min (median 27) after the last real
# activity; at 0.75 the finalise fired on all 3 subsequent runs, 6-12 min after.
#
# Left per-appliance rather than re-defaulted, and NOT device-type-resolved,
# because the safe value is a property of the individual machine: the reporter's
# heat-pump dryer has no comparable tumble tail and closes 0.8-1.5 min after its
# last high reading, so the fixed ratio costs it nothing.
#
# LOWER IT ON DRYERS, NOT ON WASHING MACHINES. On a washer this ratio is the
# whole discriminator between the post-wash tail and a mid-wash trough (see the
# rationale above): a washer spends most of its cycle below
# ``anti_wrinkle_max_power``, so the low-power window check cannot tell the two
# apart, and neither can the #364 trailing-power check (``_smart_term_power_
# plausible`` compares against the profile's OWN tail level, which is also low).
# ``_anticrease_spin_pending`` (#399) covers the terminal-spin case but fails
# open when the profile carries no terminal high block.
DEFAULT_ANTI_CREASE_FINALIZE_RATIO = 0.98  # elapsed must reach 98% of expected duration
# The range the panel's number input enforces (min 0.5 / max 1.0), restated here so
# the detector can hold a stored value to it. Nothing else validates the range:
# `import_config` strips only nulls, a selective import writes numbers through, and
# the Playground sanitizer casts to float. A stored 0.0 would make the past-expected
# test `current_duration < expected * 0.0` pass for every non-negative duration, i.e.
# remove the discriminator this gate rests on for washing machines (see above).
ANTI_CREASE_FINALIZE_RATIO_MIN = 0.5
ANTI_CREASE_FINALIZE_RATIO_MAX = 1.0
ANTI_CREASE_CONFIRM_WINDOW_S = 180.0   # recent window that must hold no reading > max_power

# Issue #399: both conditions above look BACKWARDS, so a wash whose final spin
# lands just past 0.98 x expected - preceded by more than the confirm window below
# `anti_wrinkle_max_power` (a delicate/rinse stretch) - was finalised seconds
# before its own spin, and the spin then opened a second cycle record. The guard
# asks the matched profile whether it ends with a high-power block and, if so,
# refuses to finalise until THIS run has produced its counterpart.
#
# Deliberately event-based, not clock-based: blocking merely until elapsed passes
# the profile's own last high sample delays the reported finalise by 16 s and then
# splits the wash anyway, because a run's spin can sit hundreds of seconds later
# than the profile's (load-dependent duration). Asymmetric like the other
# anti-crease guards - it can only ever DELAY a finalise - and bounded by the cap
# below so a program that legitimately skips its spin can never hang.
ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC = 0.90   # profile's last high block must START this
                                            # late in its run to count as terminal;
                                            # a genuinely low-power tail (the #296
                                            # Miele tumble) never arms the guard
ANTI_CREASE_TERMINAL_MATCH_FRAC = 0.5       # live high-power seconds after that
                                            # position, as a fraction of the
                                            # profile's own block, that count as
                                            # "this run has had its spin"
ANTI_CREASE_SPIN_WAIT_MAX_RATIO = 1.25      # never block past this x expected
# Register item 480: the envelope's max band arms the guard when ANY member's last
# block above the level is terminal, and washer spins straddle 400 W (held runs
# peak at 331-394 W, the members that "spin" at 404-437 W). Once the band arms,
# the guard stays armed only when at least this share of the profile's completed
# traced members end with their own terminal block; with fewer members than the
# floor the band (or sample) decides alone, as before.
ANTI_CREASE_SPIN_ARM_MIN_SHARE = 0.5
ANTI_CREASE_SPIN_ARM_MIN_MEMBERS = 2

# Issue #514: after its last heating a dryer can turn its drum for many minutes
# without a pause (a cool-down: 120-160 W on the #478 AEG, 150-230 W on the
# reporter's), then rest near standby between short tumbles until the door opens.
# Both sit under anti_wrinkle_max_power (same motor), so once the clock above had
# opened, the 180 s window finalised inside the cool-down, and on some runs the
# rest of it opened a second cycle. On these device types the window must also be
# at rest for at least half its time: step-hold median at or under REST_FACTOR x
# the anti-wrinkle exit level max(0.8 W, stop_threshold_w), the bar the washer
# programme-end test applies to its tail (QUIET_FACTOR). "Any reading at rest" is
# not enough: a sparse plug catches a drum reversal as one standby reading.
# Delay-only, released at REST_WAIT_MAX_RATIO x expected (programme time), so a
# tail that never rests still closes.
# Offline, 140 dryer / 91 washer-dryer traces, first window accepted after the
# last heating vs the end of the last sustained drum stretch, > 1 min early: 90 /
# 65 as shipped, 15 / 17 with "any reading at or under 2x stop", 4 / 2 with this
# (3 dryer ones are 60 s plug artefacts); REST_FACTOR 1.5 / 2 / 3 / 4: 3 / 4 / 4 /
# 4 on dryers, 2 / 2 / 5 / 6 on washer-dryers. end_gate_eval --loo --all-formats
# --anti-wrinkle force, programme truth: dryers early > 1 / > 5 min 24 / 7 -> 10 /
# 3, splits 4 -> 3 (24 AEG runs now finalise 1.0-5.0 min after the programme end,
# was 8.3 min before to 2.0 after; median lag 3.61 -> 4.0 min); washer-dryers 6 /
# 6 -> 4 / 4, splits 4 -> 4; no run ends earlier or splits more. Washers are left
# out: no cool-down, 40 of 208 corpus washer tails never rest under the bar (a
# low Stop Threshold under a 3 W anti-crease base would wait for the cap), and
# the same replay gains them little (early 13 / 12 -> 11 / 11, splits 12 -> 11).
# Item 741: these three apply as written on the programme-end path only (a
# washer-dryer whose programmes end in a quiet tail). On the clock path (the
# finalise ratio opened the gate) every anti-wrinkle type is tested, against
# standby_near_stop_ceiling of the exit level (max(2 x, + 3 W), which admits that
# 3 W base), held to ENDING_HARD_FINALIZE_RATIO x expected: with item 607's
# boundary credit a washer's rinse, a washer-dryer drying under a short wash match
# and a dryer still cooling at 1.25 x passed the window on a strictly periodic
# plug. Forced-anti-wrinkle replays, early > 1 / > 5 min and cuts: exact 40 s with
# the recorded tails 37 / 31 / 32 -> 22 / 17 / 17, native cadence 32 / 25 / 24 ->
# 16 / 11 / 11; no run that ended on time ends more than 10 min later; the
# shipped settings unchanged.
ANTI_CREASE_REST_DEVICE_TYPES = (DEVICE_TYPE_DRYER, DEVICE_TYPE_WASHER_DRYER)
ANTI_CREASE_REST_FACTOR = 2.0
ANTI_CREASE_REST_WAIT_MAX_RATIO = 1.25

# Audit 2026-11-03 item 9: on a washer whose programmes end in a quiet anti-crease
# tail (#486 Miele: ~3 W base, 5 s drum pulses until the door opens, up to 36 min)
# the finalise above fired at 0.98 x a TAIL-inclusive expected duration and the #399
# guard never armed (the final spin sits at a median 0.73 of that span), so the
# first finish came a median 19.6 min after the programme end, and 59 of 98 runs
# never finalised at all (an ambiguous or #288-flagged match) but timed out after
# the tail. Subtracting the profile's tail from expected split 5 runs: a run's
# programme varies -24..+26% (p5..p95) around its profile's, and 180 s under
# anti_wrinkle_max_power is a rinse as much as a tail. So on such a device the
# finalise opens on the EVENT instead (spin_rhythm.programme_end_quiet): the live
# trace's programme end (active_end_s, the definition tail_ref and the end-gate
# harness's programme truth use) closed by a sustained final spin within
# SPIN_GAP_S, then QUIET_S of tail (time-weighted median at or under QUIET_FACTOR x
# the Stop Threshold, its first QUIET_S under HEAD_FACTOR x it, nothing above
# anti_wrinkle_max_power), once programme time reaches MIN_RATIO x (expected - the
# profile's tail). Armed by MatchContext element 18 (progress.anticrease_programme_
# tail, manager and Playground: the profile's tail, 0.0 when only the device has
# the habit). Armed, the 0.98 x expected clock does not open it at all: it is safe
# only while every stored run carries its whole tail, and replayed against profiles
# built from the runs this path stores (programme + ~5 min) it opened in a rinse on
# 4 of 98 Miele runs, each split. The ambiguity and #288 flags do not apply either
# (the event answers what they ask); confidence, verified pause, stall, the #399
# guard, power plausibility and the 180 s window still do.
# Offline over the 98 Miele traces: pre-end stretches that pass the tail test reach
# 5.5 min without the spin test and stay under 2 min with it (both on truth
# artefacts: a back-to-back pair recorded as one run, pulse holds read as
# programme); QUIET_S 180 / 240 / 300 / 420 s: 0 early each, lag median 3.5 / 4.3 /
# 5.3 / 7.2 min. end_gate_eval --loo --all-formats, programme truth, every row's
# first finish: Miele first finish - programme end median/mean/p90 19.56/20.54/33.49
# -> 5.67/7.92/16.23 min, finalises 39 -> 84, 74 runs sooner (-1269 min), 7 later
# (+33 min: 6 by 1.2-2.5 min where the clock had fired 3-4 min after the programme,
# and 32e43cf42ef8, which the clock had cut 16 min early); early > 1 / > 5 min, cuts,
# short pieces 2/2/1/2 -> 1/1/1/1, pieces 100 -> 99, anti-crease EARLY 0; every
# other export identical. Same replay against profiles built from the runs this
# path stores (68 Miele runs cut at their new finish, -1255 min): 5.55/8.05/15.58
# min, same flags as above, pieces 99. eta_eval (programme truth) unchanged.
ANTI_CREASE_PROGRAMME_END = True
ANTI_CREASE_PROGRAMME_END_DEVICE_TYPES = ("washing_machine", "washer_dryer")
ANTI_CREASE_PROGRAMME_END_QUIET_S = 300.0
ANTI_CREASE_PROGRAMME_END_SPIN_GAP_S = 120.0
ANTI_CREASE_PROGRAMME_END_MIN_RATIO = 0.8
# The tail's time-weighted median bar, x the Stop Threshold. 1.0 missed runs whose
# base reads 6-11 W on a 5 W stop (6fc51f22cf49 then timed out 32.8 min after its
# programme); the rinse drum at 60-80 W is far above either.
ANTI_CREASE_PROGRAMME_END_QUIET_FACTOR = 2.0
# The first QUIET_S after the end must be a tail too (time-weighted median at or
# under this x the Stop Threshold; the drain-down after a spin reads ~16 W for a
# minute): a rinse that a later quiet stretch outweighs is not one.
ANTI_CREASE_PROGRAMME_END_HEAD_FACTOR = 4.0
# After such a finalise the rest of the tail (up to 36 min after the programme end
# on the corpus) is anti-wrinkle's to absorb. For this long only a reading above
# anti_wrinkle_max_power opens the next cycle: neither a burst longer than the
# configured length (a send-on-change plug holds a pulse level for minutes) nor,
# after anti-wrinkle has left on idle (a pulse gap or dropout over its timeout: 5
# of 87 tails, up to 938 s), the tail's next pulses from OFF. Fixed, not the
# profile's tail: once runs end here the stored tails shrink to ~5 min. Cost: a
# next wash without a heater is seen from its first spin.
ANTI_CREASE_PROGRAMME_END_HOLD_S = 2700.0

#: #577: how long a user pause (the Pause button, or the door opened mid-cycle)
#: may hold a cycle open. A pause holds every end gate and the duration cap, so a
#: forgotten one kept a cycle open for 39 days, recording every reading. Past this
#: the run counts as abandoned and ends ``interrupted`` (nothing learns from it, no
#: Finished notification, no Clean state). 24 h leaves an overnight tariff pause
#: (Pause cuts power) whole.
USER_PAUSE_MAX_S = 24 * 3600.0
# The event is re-read at most this often (it walks the whole trace).
ANTI_CREASE_PROGRAMME_END_EVAL_S = 30.0

# Issue #541: the tail found by its own shape. A Miele W1 runs its drum at 100-180 W
# and its final spin at 150-230 W after a 2.3 kW heater, so the heater-relative rule
# (spin_rhythm.active_end_s: the end is the last 60 s window at >= 8% of the heater,
# nothing later above 4%) put the end inside the heater or before the final spin:
# a tail in 19 of the reporter's 83 stored runs, KB30 tail_ref 4/22 with a 0 s
# median, one profile of 16 with a tail, so element 18 stayed unarmed and the
# anti-crease finalise fell back to 0.98 x expected, which closed three soak runs
# 18.5-20.8 min before their programme end (a match to a shorter soak profile,
# mid-rinse). On a washing machine, where the heater-relative rule finds no tail,
# the programme ends with the last stretch above the Stop Threshold lasting
# SHAPE_TAIL_SUSTAIN_S (readings closer than SHAPE_TAIL_BRIDGE_S join; each reading
# holds at most SHAPE_TAIL_HOLD_CAP_S, so a lone report on a change-only plug is no
# stretch), and what follows must read at a time-weighted median at or under it.
# Only tail_ref reads it (the ETA and element 18); the programme ends of element 17
# and the end-gate harness truth stay heater-relative. On the export: 53 of 83 runs
# with a tail, 10 of 22 envelopes with one of their own (120-536 s).
# With the live checks below, end_gate_eval --loo --all-formats --anti-wrinkle force
# against 63538532: the export's anti-crease EARLY 3 -> 0, cut 8 -> 5, prog_early
# 12 -> 9, prog_split 13 -> 10, the soak runs +5.0 / +5.0 / +10.5 min after their
# programme end (were -20.2 / -18.5 / -20.8), dense KB30 / KB60 +27.4 -> +5.0 and
# +63.6 -> +5.1, one run 27.5 min later (8adff5367c2f, its match switched to a
# longer soak profile during the no-pulse wait); the corpus's washers and
# washer-dryers identical (0 of 350 ends moved), and with anti-wrinkle off the
# export identical too. eta_eval: corpus washers within 0.1 min MAE, the export's
# programme MAE at 25-90% 37.1/26.7/24.3/16.5 -> 36.9/26.4/23.6/15.8 min.
SHAPE_TAIL_SUSTAIN_S = 60.0
SHAPE_TAIL_BRIDGE_S = 10.0
SHAPE_TAIL_HOLD_CAP_S = 30.0
# Issue #541, the live event (spin_rhythm.programme_end_quiet). A drum pulse is a
# burst above QUIET_FACTOR x the Stop Threshold that ended within PULSE_MAX_S
# (readings closer than SHAPE_TAIL_BRIDGE_S join), counted from PULSE_SKIP_S after
# the programme end (the spin's run-down is not one). Every dense tail of both Miele
# exports shows MIN_PULSES in its first 5 min (81 of 81), the first ~31-37 s in.
ANTI_CREASE_PROGRAMME_END_PULSE_SKIP_S = 30.0
ANTI_CREASE_PROGRAMME_END_PULSE_MAX_S = 30.0
ANTI_CREASE_PROGRAMME_END_MIN_PULSES = 2
# No reading of the tail (from PULSE_SKIP_S on) above this x the closing spin's
# time-weighted median: an anti-crease turn moves spun laundry, a rinse turn moves
# water. Tails reach 0.47 x at most (#486, p90 0.36; #541 0.33); the rinse turns
# a change-reporting plug saw after an intermediate spin on the #541 washer reached
# 0.69-0.78 x, and armed, those runs finalised 12-26 min early.
ANTI_CREASE_PROGRAMME_END_PULSE_SPIN_FRAC = 0.5
# On a device whose stored tails pulse and a plug too sparse to resolve a pulse, a
# rinse after an intermediate spin reads as quiet as a tail (the #541 washer's
# pre-November plug: 2 W for 5-12 min, late in the programme), so a tail without
# MIN_PULSES is accepted only after this long. The longest such late gap on the
# export is 12.3 min. Not on a device whose tails never pulse (0 of 71 tails on the
# corpus's other washers): required there, it withheld 20 finalises, 0.5-27.5 min.
ANTI_CREASE_PROGRAMME_END_NO_PULSE_QUIET_S = 900.0
# A plug resolves a pulse when at least DENSE_SHARE of the trace's reading
# intervals are at most DENSE_INTERVAL_S. Corpus devices sit at 0.00-0.08 (15-40 s
# plugs) or 0.70-0.98 (3-7 s plugs). On a dense plug an absent pulse is no evidence
# of a rinse (the drum shows), and required there it delayed two single-run #486
# programmes (Feinwaesche 40, Wolle kalt) by 4.5-5 min.
ANTI_CREASE_PROGRAMME_END_DENSE_INTERVAL_S = 10.0
ANTI_CREASE_PROGRAMME_END_DENSE_SHARE = 0.5
# The device's tail pulse habit (tail_ref "tails5" / "pulsed", summed over its
# envelopes, progress.anticrease_tail_evidence): a member tail at least
# TAIL_PULSE_MIN_TAIL_S long counts, pulsed when it shows MIN_PULSES in the
# TAIL_PULSE_WINDOW_S after PULSE_SKIP_S; a habit when HABIT_SHARE of at least
# HABIT_MIN_TAILS such tails pulse. #486 75/76, #541 9/21, #445 Miele 2/2, every
# other corpus washer 0.
TAIL_PULSE_MIN_TAIL_S = 330.0
TAIL_PULSE_WINDOW_S = 300.0
TAIL_PULSE_HABIT_SHARE = 0.25
TAIL_PULSE_HABIT_MIN_TAILS = 2

# Issue #474: a dryer's anti-crease tumble pulses (Miele T220A: ~125 W for 5-10 s
# every ~70 s; #478 AEG TR719A4B: 130-300 W for 6-12 s every ~120 s) are above
# stop_threshold_w, and since DETECT-04 every reading there restarted the quiet
# tally, so Smart Termination and the off_delay/min_off_gap fallback never saw
# enough quiet and the cycle ran to the 8 h cap. On these device types an
# excursion above stop_threshold_w that peaks at or below anti_wrinkle_max_power
# and lasts at most QUIET_PULSE_MAX_S (its first reading to the first reading back
# below stop) leaves the quiet tallies and the last activity where they stood
# before it (its own span is not counted as quiet, the fallback's energy window
# skips it), and it does not resume RUNNING from PAUSED / ENDING. A
# longer or hotter excursion (resumed heating, a fan-only phase) resets as before.
# 30 s is 2.5x the longest pulse in both reports and far below any drying phase;
# a plug polled slower than this cannot show a pulse that short, so it keeps the
# old behaviour. Dryers only: a washer's soak drum turns have the same shape
# mid-wash, and on the 24 washer-dryer corpus cycles the rule moved 3 ends and
# (under the #296 tumble tail) cut 3 stored runs short of their own last turns.
QUIET_PULSE_DEVICE_TYPES = (DEVICE_TYPE_DRYER,)
QUIET_PULSE_MAX_S = 30.0

# Device Type Defaults
# Device Type Defaults (Maps)

DEFAULT_NO_UPDATE_ACTIVE_TIMEOUT_BY_DEVICE = {
    DEVICE_TYPE_DISHWASHER: 14400,  # 4 hours (Drying can be long)
    DEVICE_TYPE_PUMP: DEFAULT_PUMP_STUCK_DURATION + 60,  # Must exceed stuck-alarm threshold so the alarm fires before the watchdog
}

DEFAULT_MAX_DEFERRAL_SECONDS = 14400  # 4 hours max safe deferral

# Issue #43: dishwasher end-of-cycle pump-out handling.
#
# A dishwasher's wash→drying drain wind-down produces brief power spikes mid
# ENDING that, prior to the issue #43 fix, would set _end_spike_seen=True and
# pre-arm Smart Termination - so the cycle closed at 99% of expected, BEFORE
# the real end-of-cycle pump-out at ~99.5% of expected.  The pump-out then
# registered as a brand-new cycle.
#
# Two coordinated thresholds gate the fix.  They MUST agree: the wait window
# in _should_defer_finish (DISHWASHER_END_SPIKE_WAIT_SECONDS) is the upper
# bound for keeping the cycle open without an end spike, and Smart
# Termination's own wait branch in STATE_ENDING uses the SAME constant so the
# two paths release the cycle at the same moment.
#
# A spike at < DISHWASHER_END_SPIKE_MIN_PROGRESS of expected duration is
# ignored for end-spike tracking (the cycle still stays in ENDING via the
# existing long_ending_tail path - this only governs the smart-termination
# pre-arming).
DISHWASHER_END_SPIKE_MIN_PROGRESS = 0.85
# Widened from 300s to 1800s after issue #43 follow-up:
# real-world user reports showed Smart Termination misfiring ~4 min before the
# end-of-cycle pump-out, and the original 5-min escape hatch wasn't generous
# enough to cover that gap before the next reading arrived.  30 min is plenty
# to capture even the latest pump-outs while still guaranteeing the cycle
# closes eventually for dishwashers that have no pump-out at all.
DISHWASHER_END_SPIKE_WAIT_SECONDS = 1800.0
# Minimum reasonable dishwasher cycle duration (seconds).  Even the shortest
# quick programmes take at least 30 min; defer _should_defer_finish for any
# dishwasher whose cycle has not yet crossed this floor, regardless of whether
# a profile match is available yet.
DISHWASHER_MIN_CYCLE_DURATION_S = 1800.0
# Once a dishwasher is in ENDING and power has been sustained-quiet for this
# long, the active cycle is over - only the passive drain/dry tail remains.
# Live re-matching is frozen past this point: continuing to re-match on the
# ever-growing idle tail inflates the observed duration and drifts the Stage-4
# duration-agreement score toward LONGER near-duplicate profiles, which would 
# flip the stored label and stall smart-termination on the ambiguity gate.  
# The active-phase match is complete
# by now, so freezing it preserves the correct program identity.  A real
# resume (mid-cycle soak) sends a high reading that leaves ENDING and re-arms
# matching, so this is self-correcting.
DISHWASHER_MATCH_FREEZE_QUIET_SECONDS = 300.0
# Release the end-of-cycle pump-out wait early once a dishwasher has BOTH reached
# its expected duration AND been sustained-quiet this long afterwards.  This lets a
# cycle that ran slightly shorter than the profile's (drifted-up) average - and whose
# terminal pump-out landed before the drop into ENDING, so no in-ENDING end-spike ever
# armed - finalise near its expected end instead of hanging the full
# DISHWASHER_END_SPIKE_WAIT_SECONDS (30 min) past expected.  Gated on reaching the
# expected duration so a long passive-drying phase that still precedes a genuinely-late
# pump-out (quiet from ~50%-99% of expected) keeps waiting and its real pump-out is
# caught by the end-spike arm first.  Smaller than the 30-min window but large enough
# to confirm a terminal tail rather than an inter-phase gap.
DISHWASHER_END_SPIKE_QUIET_RELEASE_SECONDS = 600.0
# ...but never shorter than this multiple of the matched profile's MEASURED quiet
# before its terminal event (`profile_terminal_quiet_seconds`, match element 11):
# a release after 600 s of quiet is premature on a programme measured to wait
# 934-1810 s before its pump-out, and ended the corpus's "65° full" 12 min early
# (register item 392). Lengthen-only, and bounded by the 30 min spike wait.
# The same margin applies to the longest below-stop pause the profile's traced
# cycles ever resumed from (match element 14, register item 465): element 11 is a
# median that a cycle closed before its pump-out drags down.
DISHWASHER_QUIET_RELEASE_TERMINAL_MARGIN = 1.1

# Confirmation window a dishwasher must spend in ENDING before Smart Termination
# fires.  This is deliberately a FIXED constant and NOT derived from off_delay:
# off_delay must be large (up to ~30 min) to bridge a dishwasher's long passive
# drying "pause" so a single cycle is not split by the fallback timeout, but that
# large value must NOT delay Smart Termination - which ends the cycle near the
# matched profile's expected duration so the finish notification is timely.  A
# previous formula (max(300, off_delay*0.25)) coupled the two: a suggested
# off_delay of 1800-1999 s inflated this window to 450-500 s, and on the sparsely
# sampled near-zero drying tail the eligibility instant could fall in a gap
# between samples, slipping the cycle's end by 20+ min or leaving it to only end
# via the fallback timeout (which snaps the trace back and drops the drying tail)
# or a manual stop.  300 s (the old floor, proven on a hand-tuned production
# dishwasher running off_delay=180) settles transient dips without starving the
# end.  Smart Termination is independently gated on duration >= expected*ratio, so
# a shorter window can never fire it mid-cycle.
DISHWASHER_SMART_TERMINATION_DEBOUNCE_SECONDS = 300.0

# Sustained "true off" (power below stop_threshold_w) window that cancels a
# user-paused STARTING state back to OFF.  A user pause during STARTING is held
# indefinitely (issue #306) waiting for Resume Cycle, but a genuinely paused
# appliance keeps standby power above the stop threshold; sustained power below it
# means the machine was switched off, so without this the detector could stay
# pinned in STARTING forever.  Generous enough not to abort a real pause whose
# standby briefly dips (and well above the issue-#306 test's 10 s hold), while
# bounding the pinned-forever case.
STARTING_PAUSED_TRUE_OFF_TIMEOUT_SECONDS = 300.0

# Upper bound on the washer / washer-dryer Smart-Termination debounce, which is
# otherwise derived as max(180, min_off_gap * 0.5).  At the shipped defaults this
# is 240 s (washing machine, min_off_gap 480) / 300 s (washer-dryer, min_off_gap
# 600) and the cap never bites.  It only bounds the case where a suggested or
# hand-set min_off_gap (e.g. 1800 s) would inflate the quiet-time requirement to
# 15 min, starving end-detection for confident non-ambiguous matches the same way
# the old dishwasher off_delay*0.25 coupling did.  600 s leaves ample headroom for
# a washer's longest legitimate mid-cycle soak trough while capping the pathology.
WASHER_SMART_TERMINATION_DEBOUNCE_MAX_SECONDS = 600.0

# Fraction of the matched profile's expected (mean) duration that Smart Termination
# requires before it may fire (#393).  self._expected_duration is the profile's
# outlier-filtered ARITHMETIC MEAN, so a fixed 0.98 gate against a mean is
# structurally unreachable for appliances whose runtime depends on load, fill level
# or inlet temperature - about half of those cycles are shorter than their own mean
# by construction and can never take the fast path.  Exposed as the per-device
# CONF_SMART_TERMINATION_DURATION_RATIO option (range 0.50-1.00; empty = default).
# The default is device-type-resolved: dishwashers keep the conservative 0.99
# (their programs are fixed, so the spread is small) while everything else keeps
# 0.98.  The dishwasher pump-out relief (0.90 once the terminal pump-out spike is
# confirmed) is combined with the configured value via min(), so the option can
# only ever LOOSEN the gate, never tighten it.
DEFAULT_SMART_TERMINATION_DURATION_RATIO = 0.98

DEFAULT_OFF_DELAY_BY_DEVICE = {
    DEVICE_TYPE_DISHWASHER: 1800,  # 30 min (Drying)
    DEVICE_TYPE_PUMP: 20,  # 20 s (Pumps cut off sharply; no warm-down phase)
}

# Register item 720: the end-setting optimisers are retired. The two corrections
# that rescue a broken device (#458 Stop under the standby draw, #527 Start on a
# steady load's running level) write these keys, and only they (with their
# reconcile cascades) still produce suggestions for them, so a mute here could only
# block a fix: none of them can be muted.
CORRECTION_KEYS = (
    CONF_STOP_THRESHOLD_W,
    CONF_START_THRESHOLD_W,
    CONF_POWER_OFF_THRESHOLD_W,
    CONF_ANTI_WRINKLE_MAX_POWER,
)
# The device types that keep the Off Delay suggestion (item 720): on a pump it is the
# only automatic route below the 180 s default, on a Threshold Device the end
# settings are the whole end model, and the recorded corpus covers neither.
OFF_DELAY_SUGGESTION_TYPES = (DEVICE_TYPE_PUMP, DEVICE_TYPE_OTHER)

# The detector's hard cap on one cycle's wall-clock length (#502): zombie protection
# for a run that never reaches an end. It was a flat 8 h, which cut a real 8.3 h
# wash+dry in two (the drying rest opened a second cycle 9 s later). The cap is now
# the larger of CYCLE_DURATION_CAP_BASE_S and CYCLE_DURATION_CAP_PROGRAMME_FACTOR x
# the device's longest learned programme (`match_rules.cycle_duration_cap_s`), so a
# device whose programmes all run under 5 h 20 min keeps exactly 8 h. Runs the cap
# ended never count as learned (`match_rules.is_duration_cap_stop`), so it cannot
# feed itself. CYCLE_DURATION_CAP_LEGACY_SLACK_S: how far below 8 h a cap stop
# stored before the `duration_capped` mark may end (its end snaps back to the last
# active reading, seconds earlier on a plug reporting every few seconds).
CYCLE_DURATION_CAP_BASE_S = 28800  # 8 h; also the flat cap every older version used
# A longer base per type: a washer-dryer's first wash+dry past 8 h, before anything
# is learned to scale on, was still cut in two (#502). Replaying the corpus with a
# 12 h base for every type moved no cycle end (0/635).
CYCLE_DURATION_CAP_BASE_BY_DEVICE = {
    DEVICE_TYPE_WASHER_DRYER: 43200,  # 12 h
}
CYCLE_DURATION_CAP_PROGRAMME_FACTOR = 1.5
CYCLE_DURATION_CAP_LEGACY_SLACK_S = 60

# Flat-power stop: a stuck-cycle guard ahead of the duration cap. A cycle whose power
# has not moved for FLAT_POWER_STOP_WINDOW_S at or above max(start, stop threshold)
# is not running a programme (a standby above a misconfigured threshold, another
# load on the plug, a frozen plug value): it is force-stopped with its end at the
# start of that flat stretch, and no cycle starts again until the power leaves it
# (`CycleDetector._flat_power_due`). "Not moved": every real reading within
# max(FLAT_POWER_STOP_TOLERANCE_W, FLAT_POWER_STOP_TOLERANCE_FRACTION x the
# stretch's mid-range), a silence carrying the last reading forward (a change-only
# plug reports nothing while flat). Measured with `devtools/flat_power_eval.py` over
# every stored cycle of the corpus (1796 of plausible length, all formats) and the
# raw histories of the start-gate manifest: the longest real stretch at that floor
# and tolerance is 107 min on a dishwasher (1.5-2.1 W drying, #214), 79 min on a
# washer (a Miele's 3.9 W anti-crease tail), 61 min on a dryer (a heat-pump
# compressor at ~540 W), 29 min on a washer-dryer (a heater block); 4 h is 2.2x the
# worst. Washers, dryers, washer-dryers and dishwashers only: an Other (Advanced) or
# Threshold Device may run a constant load for hours (EV charging, a heat pump) and
# a pump has its own stuck alarm.
FLAT_POWER_STOP_DEVICE_TYPES = frozenset({
    DEVICE_TYPE_WASHING_MACHINE,
    DEVICE_TYPE_DRYER,
    DEVICE_TYPE_WASHER_DRYER,
    DEVICE_TYPE_DISHWASHER,
})
FLAT_POWER_STOP_WINDOW_S = 14400  # 4 h
FLAT_POWER_STOP_TOLERANCE_W = 5.0
FLAT_POWER_STOP_TOLERANCE_FRACTION = 0.05
# Longest programme duration the detector accepts as an expected duration and the
# duration cap scales on; anything longer is corrupt data (the corpus holds a 53.8 h
# washer profile). Caps the duration cap at 1.5 x 16 h = 24 h. The detector's bound
# was 6 h (issue #197), which treated every match to a longer wash+dry profile as
# no match at all (#502).
MAX_PLAUSIBLE_PROGRAMME_S = 57600  # 16 h

# Ceiling for the manager's *unmatched* zombie guard (seconds), i.e. the failsafe
# that force-ends a cycle with no learned expected duration (expected == 0). This is
# only a last-resort kill for a stuck FALSE START; the detector already hard-caps any
# cycle at CYCLE_DURATION_CAP_BASE_S or more, and the guard additionally only fires
# when the appliance is effectively idle, the detector's own end wait has run out
# (#502) and no external end trigger is available (issue #404). All values MUST stay
# below CYCLE_DURATION_CAP_BASE_S so the guard remains an *earlier* kill.
# Wet/long appliances get a longer fuse because a genuine wash+dry or long cottons
# programme with no matched profile can legitimately run well past 4h.
DEFAULT_UNMATCHED_WATCHDOG_CEILING = 14400  # 4h scalar fallback
DEFAULT_UNMATCHED_WATCHDOG_CEILING_BY_DEVICE = {
    DEVICE_TYPE_WASHING_MACHINE: 21600,  # 6h (long cottons + pre-wash)
    DEVICE_TYPE_WASHER_DRYER: 25200,  # 7h (combined wash+dry runs 6+h)
    DEVICE_TYPE_DRYER: 21600,  # 6h (anti-crease can extend a long dry)
    DEVICE_TYPE_DISHWASHER: 18000,  # 5h (long eco + silent drying pauses)
}

# Device-specific progress smoothing thresholds (percentage points)
# These control how much backward progress is allowed before heavy damping kicks in
DEVICE_SMOOTHING_THRESHOLDS = {
    DEVICE_TYPE_WASHING_MACHINE: 5.0,  # Can have repeating phases (rinse cycles)
    DEVICE_TYPE_DRYER: 3.0,  # More linear, less phase repetition
    DEVICE_TYPE_WASHER_DRYER: 5.0,  # Combined washer+dryer, use washer defaults
    DEVICE_TYPE_DISHWASHER: 5.0,  # Similar to washing machine with distinct phases
    DEVICE_TYPE_PUMP: 2.0,  # Binary on/off spikes; minimal smoothing needed
    DEVICE_TYPE_GENERIC: 3.0,  # Neutral middle ground for unknown appliance types
}

# Device specific completion thresholds (min run time to be considered a valid "completed" cycle)
# Washers at 5 min: a 10-15 min quick wash, spin or drain programme is recorded
# from its first to its last working reading, which put a nominal 10 min one at
# 9-10 min, under the old 600 s floor (stored interrupted: no finish alert,
# trigger or Clean state). The corpus holds 10.5-16 min washer programmes and an
# 8.3 min one stored interrupted. A config migration (3.13 -> 3.14) moves an entry
# still on the old seeded 600 s to it.
DEVICE_COMPLETION_THRESHOLDS = {
    DEVICE_TYPE_WASHING_MACHINE: 300,  # 5 min
    DEVICE_TYPE_DRYER: 600,  # 10 min
    DEVICE_TYPE_WASHER_DRYER: 300,  # 5 min (same as washer)
    DEVICE_TYPE_DISHWASHER: 900,  # 15 min
    DEVICE_TYPE_PUMP: 5,  # 5 s - pump cycles can be under 30 seconds
}

# Default min_off_gap by device type (seconds)
# If gap between cycles is larger than this, force new cycle.
# If smaller, and we deemed previous as 'ended' but technically could be same,
# we might want to handle that (though strict state machine usually suffices if tuned well).
# Default min_off_gap by device type (seconds)
# Default min_off_gap by device type (seconds)
DEFAULT_MIN_OFF_GAP_BY_DEVICE = {
    DEVICE_TYPE_WASHING_MACHINE: 480,  # 8 min (Soak handling)
    DEVICE_TYPE_DRYER: 300,  # 5 min (Cool down gaps?)
    DEVICE_TYPE_WASHER_DRYER: 600,  # 10 min (longer for combined cycles)
    DEVICE_TYPE_DISHWASHER: 3600,  # 1 hour (Drying pauses)
    DEVICE_TYPE_PUMP: 60,  # 1 min (Pumps can cycle every 3-5 min in heavy rain)
}
DEFAULT_MIN_OFF_GAP = 60  # Scalar fallback

# Default start energy threshold by device type (Wh)
# Filter noise spikes (1000W * 0.01s = 0.002Wh).
# Must be significant enough to imply mechanical work.
DEFAULT_START_ENERGY_THRESHOLDS_BY_DEVICE = {
    DEVICE_TYPE_WASHING_MACHINE: 0.2,  # ~50W for 15s or 200W for 3s
    DEVICE_TYPE_DRYER: 0.5,  # Heater kicks in hard
    DEVICE_TYPE_WASHER_DRYER: 0.3,  # Mix of washer and dryer
    DEVICE_TYPE_DISHWASHER: 0.2,  # Pump/Heater
    DEVICE_TYPE_PUMP: 0.003,  # ~100W motor for ~0.1 s is enough to confirm a pump cycle
}
# Default sampling interval by device type: the manager's reading throttle drops a
# reading that comes sooner than this after the last one kept (low readings always
# pass). 2 s captures a washer's rapid 0<->150 W motor/heater oscillation and, since
# 0.6.1, a dryer's short anti-crease pulses (#474: at 30 s the throttle hid them;
# start_gate_eval: dryer starts unchanged, confirmed 63 -> 23 s median). The start
# debounce follows (resolve_start_duration_default); a dryer keeps its watchdog
# (DEFAULT_WATCHDOG_INTERVAL_BY_DEVICE). Pump and the catch-all types keep their
# values: the corpus holds no raw history of them to measure a change on.
DEFAULT_SAMPLING_INTERVAL_BY_DEVICE = {
    DEVICE_TYPE_WASHING_MACHINE: 2.0,
    DEVICE_TYPE_WASHER_DRYER: 2.0,
    DEVICE_TYPE_DISHWASHER: 2.0,
    DEVICE_TYPE_DRYER: 2.0,
    DEVICE_TYPE_PUMP: 10.0,  # 10s - pump cycles can be <30 s; 30s default would miss them
    # The catch-all types run anything from a 60 s coffee to a 3 h oven, so they must
    # not drop a 3 s plug's readings for 30 s at a time (#493: 5 s gaps between short
    # runs were invisible).
    DEVICE_TYPE_GENERIC: 5.0,
    DEVICE_TYPE_OTHER: 5.0,
}


# Power units Home Assistant's sensor platform accepts (UnitOfPower), as factors to
# watts (#481). Case matters: "mW" is milliwatts, "MW" megawatts. Any other unit,
# or none, reads as watts, as every reading did before.
POWER_UNIT_TO_W: dict[str, float] = {
    "mW": 0.001,
    "W": 1.0,
    "kW": 1000.0,
    "MW": 1_000_000.0,
    "GW": 1_000_000_000.0,
}
# A rate of energy is power too: Home Assistant's Derivative helper turns a kWh
# counter into "kWh/h" (#481). Factors to Wh, and the time unit in hours.
_RATE_ENERGY_TO_WH: dict[str, float] = {"Wh": 1.0, "kWh": 1000.0, "MWh": 1_000_000.0}
_RATE_TIME_IN_H: dict[str, float] = {"s": 1.0 / 3600.0, "min": 1.0 / 60.0, "h": 1.0, "d": 24.0}
# Units of an energy counter (UnitOfEnergy, lowercased): never a power sensor (#481).
ENERGY_UNITS = frozenset({
    "mwh", "wh", "kwh", "gwh", "twh", "j", "kj", "mj", "gj", "cal", "kcal", "mcal", "gcal",
})
ENERGY_DEVICE_CLASSES = frozenset({"energy", "energy_storage"})


def power_unit_scale(unit: Any, min_power: Any = DEFAULT_MIN_POWER) -> float:
    """Factor that turns a power sensor's reading into watts (#481).

    ``unit`` is the sensor's ``unit_of_measurement``. 1.0 for watts, an unknown
    unit or none ("kw" in any case is kilowatts; an energy rate such as the
    Derivative helper's "kWh/h" is power too). A device whose Min Power was evidently set in the sensor's own
    unit keeps raw readings, so a setup made to work on raw kilowatts before
    0.5.9 (thresholds under 1) does not change: below 1 W for a kilowatt (or
    larger) sensor, 1000 W or more for a milliwatt one. Never raises.
    """
    text = unit.strip() if isinstance(unit, str) else ""
    # "kw" is unambiguous (a hand-made template sensor); "mw" is not, so it stays W.
    scale = POWER_UNIT_TO_W.get(text, 1000.0 if text.lower() == "kw" else 1.0)
    energy, slash, per = text.partition("/")
    if slash and energy.strip() in _RATE_ENERGY_TO_WH and per.strip() in _RATE_TIME_IN_H:
        scale = _RATE_ENERGY_TO_WH[energy.strip()] / _RATE_TIME_IN_H[per.strip()]
    try:
        floor = float(min_power)
    except (TypeError, ValueError, OverflowError):
        return scale
    if (scale > 1.0 and floor < 1.0) or (scale < 1.0 and floor >= 1000.0):
        return 1.0
    return scale


def _is_power_unit(text: str) -> bool:
    """A unit ``power_unit_scale`` reads as power: W, kW, ..., or an energy rate."""
    if text in POWER_UNIT_TO_W or text.lower() == "kw":
        return True
    energy, slash, per = text.partition("/")
    return bool(slash) and energy.strip() in _RATE_ENERGY_TO_WH and per.strip() in _RATE_TIME_IN_H


def is_energy_counter(attributes: Any) -> bool:
    """Whether a sensor's attributes prove it counts energy (kWh), not power (#481).

    An energy unit, or an energy device class without a power unit (a power unit
    wins over a device class set wrong on a hand-made template). Only positive
    evidence counts: no attributes (an entity Home Assistant has not loaded yet)
    is not an energy counter.
    """
    if not isinstance(attributes, Mapping):
        return False
    unit = str(attributes.get("unit_of_measurement") or "").strip()
    if unit.lower() in ENERGY_UNITS:
        return True
    device_class = str(attributes.get("device_class") or "").strip().lower()
    return device_class in ENERGY_DEVICE_CLASSES and not _is_power_unit(unit)


def resolve_sampling_interval_default(device_type: str) -> float:
    """Device-resolved default sampling interval (#396).

    Single source of truth for the sampling default, so the manager, the panel
    (via ws_get_options) and the config migration all agree. Wet appliances and,
    since 0.6.1, dryers sample at 2 s; a pump at 10 s, the catch-all types at 5 s;
    the 30 s scalar is only a fallback for an unknown type.
    """
    return DEFAULT_SAMPLING_INTERVAL_BY_DEVICE.get(device_type, DEFAULT_SAMPLING_INTERVAL)


# A dryer keeps the 61 s watchdog its 30 s sampling derived until 0.6.1: at 30 s the
# keepalives through its quiet anti-crease stretches split one #478 AEG cycle and cut
# another 6 min short in `end_gate_eval.py --loo --all-formats` (dryer splits 3 -> 4).
DEFAULT_WATCHDOG_INTERVAL_BY_DEVICE = {DEVICE_TYPE_DRYER: 61}


def resolve_watchdog_interval_default(device_type: str) -> int:
    """Device-resolved watchdog tick default (#396).

    The panel enforces watchdog_interval >= 2*sampling_interval (a publish-on-change
    sensor can skip a sample, so the staleness tick must be coarser than the
    sampling gap). Derived as max(DEFAULT_WATCHDOG_INTERVAL, 2*sampling+1): 30 at
    2, 5 or 10 s sampling, or the type's own value (``DEFAULT_WATCHDOG_INTERVAL_BY_DEVICE``:
    a dryer's 61). Never smaller than the 30 s floor so a fast-sampling device does
    not get an over-aggressive watchdog.
    """
    sampling = resolve_sampling_interval_default(device_type)
    derived = int(max(DEFAULT_WATCHDOG_INTERVAL, 2.0 * sampling + 1.0))
    return max(derived, int(DEFAULT_WATCHDOG_INTERVAL_BY_DEVICE.get(device_type, 0)))


def resolve_min_off_gap_default(device_type: str) -> int:
    """Device-resolved minimum off gap (#445).

    Published to the panel so the number that actually governs the end of a cycle
    is visible. ``CycleDetector`` waits
    ``effective_off_delay = max(off_delay, min_off_gap)``, so an unset
    ``min_off_gap`` silently raises a hand-lowered ``off_delay`` to this blind
    per-device prior - 480 s on a washing machine, 3600 s on a dishwasher. The
    #445 reporter set ``off_delay`` to 180 s, waited 6 minutes, and force-stopped
    three cycles because nothing told them the real wait was 480 s.

    Deliberately published rather than lowered. The prior is there because a long
    quiet stretch inside a cycle must not split it in two, and that is real: a
    corpus sweep over 15 devices' stored cycles found dishwasher quiet-and-resumed
    stretches up to **6791 s**. Only 2 of those 15 devices left ``min_off_gap``
    unset at all, so honouring the lowered ``off_delay`` would be a no-op almost
    everywhere and a cycle-splitting risk on exactly the device class that needs
    the bridge. Showing the number lets the user make that call per appliance.
    """
    return int(DEFAULT_MIN_OFF_GAP_BY_DEVICE.get(device_type, DEFAULT_MIN_OFF_GAP))


def resolve_off_delay_default(device_type: str) -> int:  # noqa: ARG001
    """The off delay a device runs on when it has none set (#445).

    ``DEFAULT_OFF_DELAY`` for every type. ``DEFAULT_OFF_DELAY_BY_DEVICE`` is the
    suggestion engine's FLOOR for a proposed value, not a runtime default: no
    device has ever run on it, because the config flow does not store an off
    delay and the manager falls back to the scalar. Publishing the table here
    made the panel show a dishwasher's unset Off Delay as 1800 s while the
    detector used 180 s - and 180 is the floor of the late ENDING shortening, so
    the difference is not cosmetic. The parameter is kept for the call sites.
    """
    return int(DEFAULT_OFF_DELAY)


def resolve_start_duration_default(device_type: str) -> float:
    """Device-resolved start-debounce default (#396).

    The panel enforces start_duration_threshold >= sampling_interval (a debounce
    shorter than one sample lets a single spike open a cycle). Derived as
    max(DEFAULT_START_DURATION_THRESHOLD, sampling): 5 s at 2 or 5 s sampling, a
    pump's 10 s (until 0.6.1 a dryer's 30 s followed its 30 s sampling).
    """
    sampling = resolve_sampling_interval_default(device_type)
    return max(DEFAULT_START_DURATION_THRESHOLD, sampling)


# Default Smart-Termination duration ratio by device type (#393).  Dishwashers run
# fixed programs (measured spread +4%/+17% around the mean), so the conservative
# 0.99 gate is defensible there; every other type keeps the scalar
# DEFAULT_SMART_TERMINATION_DURATION_RATIO (0.98).  Resolved in the config builder,
# never in the gate, so playground.effective_settings() always sees a real float.
DEFAULT_SMART_TERMINATION_DURATION_RATIO_BY_DEVICE = {
    DEVICE_TYPE_DISHWASHER: 0.99,
}


# ...except on a washing machine, where 1.05 is structurally out of reach
# (register item 355). A washer's programme length is load-adaptive, so a run is
# BELOW its profile's mean duration about half the time by definition: measured
# over the `end_gate_eval.py` corpus the median washer reaches only 0.83 of the
# bar before it stops, against 1.01 for a dishwasher, and the shortening fired on
# 6.8% of washer cycles. That is what left washing machines waiting out the full
# `min_off_gap` - a median 24.74 min after the last activity, against 6.89 for a
# dishwasher. NOT an ambiguity problem, which is what the register used to say;
# item 330 had already fixed that half.
#
# Scoped to the device class rather than lowered globally, because every early
# end in the global sweep was a DISHWASHER: at 0.95 one dishwasher closed 5.58
# min before its last activity (a 30 s 73 W blip after five dead-zero minutes),
# while washing machines showed 0.00% early ends at every ratio tried. Measured
# at 0.90, washers only: median end lag 24.74 -> 16.92 min, early ends 0.00%,
# splits unchanged at 1.90%, dishwashers byte-identical. The cost is 2 cycles of
# 158 losing their auto-label (92.4% -> 91.1%) because ending ~11 min sooner can
# skip a final match tick; they are still stored and offered for confirmation,
# which this codebase already treats as much cheaper than a wrong label (#325).
#
# 2026-11-03: 0.80, the finish-deferral floor (DEFAULT_DEFER_FINISH_RATIO): below
# it a trusted match (confidence >= 0.55) cannot finish anyway, so 0.75 replayed
# byte-identical and a lower bar would reach only the matches the deferral
# distrusts. Programme truth (end_gate_eval --loo --all-formats, vs a378b5a,
# washers only): 0.85 / 0.80 moved 17 / 18 washer ends sooner (-79 / -125 min),
# washer lag median/mean 11.84/15.64 -> 11.75/15.38 / 11.58/15.23 min, 0 new early
# ends or splits. At 0.80 the bar's late wait also replaced a SHORTER hazard wait
# (7 Miele washes 1-3 min later, p90 +0.29), so the gate now takes the shorter of
# the two: with it, 56 ends sooner (-194 min, 1 dishwasher and 1 dryer), 0 later,
# washer 11.84/15.64/33.03 -> 11.48/14.95/32.49, washer-dryer mean 8.22 -> 7.99.
END_GATE_LATE_RATIO_BY_DEVICE = {
    DEVICE_TYPE_WASHING_MACHINE: 0.80,
    DEVICE_TYPE_WASHER_DRYER: 0.80,
}


def resolve_end_gate_late_ratio(device_type: str) -> float:
    """Device-resolved bar for the item-306 ENDING shortening.

    Single source of truth for the detector and the Playground replay, so the
    sim cannot diverge from live the way it did in item 352.
    """
    return END_GATE_LATE_RATIO_BY_DEVICE.get(device_type, END_GATE_LATE_RATIO)


def resolve_smart_termination_duration_ratio_default(device_type: str) -> float:
    """Device-resolved Smart-Termination duration ratio default (#393).

    Single source of truth shared by the manager (config build/reload), the
    Playground fallback config and the panel (via ws_get_options), so the value
    the panel pre-populates always matches the one the detector actually uses:
    0.99 for dishwashers (fixed programs), 0.98 for everything else.
    """
    return DEFAULT_SMART_TERMINATION_DURATION_RATIO_BY_DEVICE.get(
        device_type, DEFAULT_SMART_TERMINATION_DURATION_RATIO
    )

# Profile groups (Stage 5): a group is mapped to its members (and so collapsed into
# one family after every member is scored on its own curve) only when the members'
# minimum pairwise shape similarity is at least this. There is no aggregate
# candidate any more (#400). Similarity is DTW/Sakoe-Chiba on peak-normalised
# envelopes, so it tolerates the duration (longer heating/draining) and amplitude
# (temp/spin) variation between real members. Looser groups stay individual and are
# flagged in the UI. Calibrated on real profiles: genuine temp/spin variants score
# ~0.86-0.95, distinct programs <~0.6.
GROUP_MIN_COHESION = 0.80

# Per-profile terminal signature (`profile_store.compute_profile_terminal_signature`).
# Measured over every export in `cycle_data/` (146 unique dishwasher cycles, 10
# households): a dishwasher's terminal pump-out peaks at a median 1.3% of its own
# cycle peak (p10 0.8%, p90 3.8%) and follows a median 906 s of quiet. Both bounds
# are therefore RELATIVE - a fixed wattage does not survive the range, which is
# exactly why the #399 spin extractor (fixed at `anti_wrinkle_max_power`, 400 W)
# finds no terminal block at all on a dishwasher whose pump-out is 33 W.
# The quiet minimum separates "the event after the drying phase" from an ordinary
# gap inside the wash; 120 s is well under the measured p10 of 624 s.
TERMINAL_EVENT_PEAK_FRAC = 0.004
# #531: a dishwasher's terminal event after a long quiet can be a blip far under
# TERMINAL_EVENT_PEAK_FRAC of its peak: the Bauknecht beeps at 6.3 W after drying at
# 3.3 W, its own standby level, against a 1.97 kW peak (0.3%). After at least
# TERMINAL_BLIP_QUIET_MIN_S of quiet, a reading of TERMINAL_BLIP_RATIO x the quiet's
# level and TERMINAL_BLIP_MIN_W more is one too: the detector's end spike (above
# the Stop Threshold) and `profile_store.cut_short_mask`.
# A run closed inside its programme's quiet phase is a cut-off, not a short run: it
# builds neither the envelope nor the learned length, or every gate that ends a run
# at that length (Smart Termination, the end-spike wait and its quiet release)
# stores the next run as short too and the length only ever shrinks. Cut off = at
# least CUT_SHORT_MIN_RUNS (and CUT_SHORT_MIN_SHARE) of the programme's runs go on
# past its end into TERMINAL_BLIP_QUIET_MIN_S or more of quiet and then show a
# terminal event. Measured with devtools/duration_ratchet_eval.py.
TERMINAL_BLIP_QUIET_MIN_S = 600.0
TERMINAL_BLIP_RATIO = 1.5
TERMINAL_BLIP_MIN_W = 1.0
CUT_SHORT_MIN_RUNS = 3
CUT_SHORT_MIN_SHARE = 0.10
# ...and a sibling's quiet need not begin within TERMINAL_BLIP_QUIET_MIN_S of the
# run's end if it fills more than this share of that time: the Bauknecht's short
# pump-outs (15-31 W, under a minute each) after its last heating break the quiet
# for 13 min, so a run closed before them was counted complete (#531 follow-up).
CUT_SHORT_SIBLING_QUIET_SHARE = 0.5
TERMINAL_QUIET_MIN_S = 120.0
# ...but a gap of 120 s also sits between a dishwasher's own heating blocks
# (120-160 s on 01KGM619), so a cycle closed before its pump-out offered its LAST
# HEATING BLOCK as the terminal event (register item 469). A terminal event is a
# low-power one: over every corpus dishwasher the candidates peak at <= 9.1% of
# their cycle's peak (median 1.3%) or at >= 90% (main activity), nothing between.
# Above this fraction the last run is main activity and the trace has no event.
TERMINAL_EVENT_MAX_PEAK_FRAC = 0.25
# Below this many evidence cycles the medians describe noise, not the programme.
TERMINAL_SIGNATURE_MIN_CYCLES = 3
# Cycles a profile needs before one of them can be called a duration outlier
# (register item 304). Below this there is no established 'usual length' to be
# an outlier from, and calling a program's second cycle an error is nonsense.
SELF_UNMATCHABLE_MIN_CYCLES = 3

# Storage
# v6: backfill ml_review.golden=True for manually-recorded cycles (recorded ==
# golden reference; a single flag, no duplicate "recorded" field).
# v7: re-run that backfill (broadened to the meta.original_samples marker) so
# installs already at v6 that carry unflagged recorded cycles are caught too —
# the v6 step only ran for installs upgrading from below v6.
# v8: re-run again after _is_recorded_cycle gained the structural fallback
# (completed + no max_power/termination_reason) so OLD recordings that carry
# only meta:None — which the marker-only v6/v7 backfill missed — are tagged.
# v9: pre-initialize additive top-level keys (lifetime_energy_wh,
# settings_changelog, maintenance_log) so they are present from first load
# rather than only appearing lazily on first use.
# v11 is a marker-only bump. It introduced a per-phase envelope cache for the
# phase-resolved ETA, removed with that stack in 0.5.8 (register item 411); the
# version stays because a store version can never go back down.
# v12: initialize `backfill_cycles`, the third cycle list (issue #344). Cycles
# recovered from raw power history predating the integration are auto-detected and
# unverified, so they belong in neither `past_cycles` (which feeds lifetime stats, ML
# training labels and the feedback queue, and is retention-evicted oldest-first) nor
# `reference_cycles` (curated community-store templates, golden by construction).
# Additive `setdefault`, so it is idempotent and loses nothing.
# v13: marker-only, arms the one-time banked-tail repair (register item 297).
# v14: marker-only, re-arms it (#424): the v13 pass judged the drying phase at the
# wrong threshold and skipped dishwasher timeout finishes.
# v15: label provenance repair (audit MANAGER-01): cycles the user confirmed or
# corrected in the review queue are stamped `label_source="manual"`, and an answer
# the panel's Auto-label had replaced is put back. Pure data, idempotent.
# v16: review-queue cleanup (register item 433): pending requests the new rule
# would not raise are dropped, without recording an answer. Idempotent.
# v17: drops the state of the ML parts removed in 0.5.8 (the early match commit,
# the quality gate, the matcher weight tuner, and on-device training of every head
# but total_energy): `match_ranking_history`, `matching_config`, and the
# `live_match` / `quality` / `end` / `remaining_time` records in
# `ml_model_versions` / `ml_training_history`. No cycle or label is touched.
# Idempotent.
# v18: re-integrates `energy_wh` of past and backfill cycles from their stored trace
# with the hold integrator (#498: the median gap rule dropped a change-only plug's
# silent heater stretches) and arms `CYCLE_ENERGY_REBUILD_KEY` so every envelope's
# `avg_energy` is rebuilt from the cycles (#495). Idempotent.
# v19: compact traces on disk (`trace_codec`): each stored cycle's `power_data` and
# `debug_data`, and each profile envelope, are written as one string of compact JSON
# text (the 2-space indent was most of a real store), decoded on load, so memory,
# exports and the WS API keep the lists. Every value bit-identical; nothing in
# memory changes. Idempotent.
STORAGE_VERSION = 19
STORAGE_KEY = "ha_washdata"

# Marks a settings-changelog row a selective import brought from another device
# (PR #529 review). Shown in the history like any row; never read as the Stop
# Threshold this appliance's cycles ended under (the standby advisory, item 646).
SETTINGS_CHANGELOG_IMPORTED_KEY = "imported"

# Restore point for "Undo last import" (register item 195): the store as it was before
# the last replace import, in its own file `ha_washdata.<entry_id>.pre_import` so the
# main store's per-save rewrite never carries a second copy. One per device: the next
# replace import overwrites it, an undo consumes it, deleting the device removes it
# (`async_remove_entry` + the orphan sweep in `__init__.py`). The record carries the
# `STORAGE_VERSION` it was taken at, and a restore migrates it forward.
PRE_IMPORT_STORE_SUFFIX = "pre_import"
PRE_IMPORT_STORE_VERSION = 1

# Notifications held by quiet hours / presence when Home Assistant stops or the entry
# unloads, in `ha_washdata.<entry_id>.notify_queue` (audit MANAGER-16). Written at the
# stop, read and deleted once HA has started again; removed with the device.
NOTIFY_QUEUE_STORE_SUFFIX = "notify_queue"

# The last active-cycle snapshot that failed to restore, in
# `ha_washdata.<entry_id>.failed_restore` (register item 266 follow-up): kept for the
# diagnostics download instead of being deleted with the cycle it held. Written only
# on a failure, one per device (the next failure overwrites it), removed with the device.
FAILED_RESTORE_STORE_SUFFIX = "failed_restore"

# ─── Config-entry schema version (NOT the storage version above) ───────────────
# Single source for the config-entry schema: `ConfigFlow.VERSION`/`MINOR_VERSION`, every
# stepwise block in `async_migrate_entry`, and the `minor_version=` the one-pass legacy
# migration writes all read from here. They must move together - a bump that misses one
# leaves an entry a version short, which then re-migrates on every start - and repeating
# the literals in three places is what made that easy to do.
CONFIG_ENTRY_VERSION = 3
CONFIG_ENTRY_MINOR_VERSION = 17

# Notification events
EVENT_CYCLE_STARTED = "ha_washdata_cycle_started"
EVENT_CYCLE_ENDED = "ha_washdata_cycle_ended"

# Signals
SIGNAL_WASHER_UPDATE = "ha_washdata_update_{}"

# Triggers (#478). The manager sends SIGNAL_DEVICE_TRIGGER for its entry with
# ``(trigger_type, variables)`` at the moment each occurrence happens; the device
# triggers (``device_trigger.py``) and the integration triggers (``trigger.py``,
# ``trigger: ha_washdata.<type>``) both listen to it, so the two can never fire
# differently. Option filters live in ``trigger_rules.py``.
SIGNAL_DEVICE_TRIGGER = "ha_washdata_device_trigger_{}"
# hass.data key: {entry_id: number of attached triggers}, so the manager knows
# whether an announcement is worth an immediate snapshot write.
DATA_TRIGGER_LISTENERS = "ha_washdata_trigger_listeners"
TRIGGER_CYCLE_STARTED = "cycle_started"
TRIGGER_PROGRAM_RECOGNISED = "program_recognised"
TRIGGER_PHASE_STARTED = "phase_started"
TRIGGER_FINISHING_SOON = "finishing_soon"
TRIGGER_CYCLE_OVERRUN = "cycle_overrun"
# #530: the running cycle does not look like the program picked by hand
# (match_rules.program_mismatch_tick). Once per cycle and pick.
TRIGGER_PROGRAM_MISMATCH = "program_mismatch"
TRIGGER_CYCLE_PAUSED = "cycle_paused"
TRIGGER_CYCLE_RESUMED = "cycle_resumed"
TRIGGER_CYCLE_STALLED = "cycle_stalled"
TRIGGER_CYCLE_FINISHED = "cycle_finished"
# Any end of a cycle that fired cycle_started, interrupted false starts included,
# so a "while running" automation always gets its off.
TRIGGER_CYCLE_ENDED = "cycle_ended"
TRIGGER_ANTI_WRINKLE_STARTED = "anti_wrinkle_started"
TRIGGER_STILL_TUMBLING = "still_tumbling"
TRIGGER_UNLOAD_PENDING = "unload_pending"
TRIGGER_UNLOADED = "unloaded"
TRIGGER_STATE_CHANGED = "state_changed"
TRIGGER_MAINTENANCE_DUE = "maintenance_due"
TRIGGER_MILESTONE_REACHED = "milestone_reached"
TRIGGER_PUMP_STUCK = "pump_stuck"
DEVICE_TRIGGER_TYPES = (
    TRIGGER_CYCLE_STARTED,
    TRIGGER_PROGRAM_RECOGNISED,
    TRIGGER_PHASE_STARTED,
    TRIGGER_FINISHING_SOON,
    TRIGGER_CYCLE_OVERRUN,
    TRIGGER_PROGRAM_MISMATCH,
    TRIGGER_CYCLE_PAUSED,
    TRIGGER_CYCLE_RESUMED,
    TRIGGER_CYCLE_STALLED,
    TRIGGER_CYCLE_FINISHED,
    TRIGGER_CYCLE_ENDED,
    TRIGGER_ANTI_WRINKLE_STARTED,
    TRIGGER_STILL_TUMBLING,
    TRIGGER_UNLOAD_PENDING,
    TRIGGER_UNLOADED,
    TRIGGER_STATE_CHANGED,
    TRIGGER_MAINTENANCE_DUE,
    TRIGGER_MILESTONE_REACHED,
    TRIGGER_PUMP_STUCK,
)
# The device types with profile matching: a Threshold Device (`other`) never
# recognises a program, so it has no program, phase or time estimate to report.
_MATCHING_DEVICE_TYPES = (
    DEVICE_TYPE_WASHING_MACHINE,
    DEVICE_TYPE_DRYER,
    DEVICE_TYPE_WASHER_DRYER,
    DEVICE_TYPE_DISHWASHER,
    DEVICE_TYPE_PUMP,
    DEVICE_TYPE_GENERIC,
)
# The device types that tumble a load after the program (cycle_detector anti_wrinkle_active).
_TUMBLING_DEVICE_TYPES = (
    DEVICE_TYPE_WASHING_MACHINE,
    DEVICE_TYPE_DRYER,
    DEVICE_TYPE_WASHER_DRYER,
)
# Types offered only for some device types; every other type is offered for all.
# The manager never sends a type its device type is not offered.
DEVICE_TRIGGER_ONLY_FOR = {
    TRIGGER_PROGRAM_RECOGNISED: _MATCHING_DEVICE_TYPES,
    TRIGGER_PHASE_STARTED: _MATCHING_DEVICE_TYPES,
    TRIGGER_FINISHING_SOON: _MATCHING_DEVICE_TYPES,
    TRIGGER_CYCLE_OVERRUN: _MATCHING_DEVICE_TYPES,
    TRIGGER_PROGRAM_MISMATCH: _MATCHING_DEVICE_TYPES,
    TRIGGER_ANTI_WRINKLE_STARTED: _TUMBLING_DEVICE_TYPES,
    TRIGGER_STILL_TUMBLING: _TUMBLING_DEVICE_TYPES,
    TRIGGER_PUMP_STUCK: (DEVICE_TYPE_PUMP,),
}
TRIGGER_FINISHING_SOON_DEFAULT_MINUTES = 10
TRIGGER_CYCLE_OVERRUN_DEFAULT_PERCENT = 20
TRIGGER_STILL_TUMBLING_DEFAULT_MINUTES = 15
# still_tumbling (#478): a burst opens when the power reaches the start threshold
# and closes at or below the stop threshold (the detector's own hysteresis, so a
# standby sitting between the two never counts). Only a burst no longer than this
# is a tumble; tracking stops this long after the finish.
STILL_TUMBLING_MAX_BURST_S = 300.0
STILL_TUMBLING_GIVE_UP_S = 4 * 3600.0
# maintenance_due: how often the due list is re-read between cycle ends (a
# day-interval task falls due at any time of day).
TRIGGER_MAINTENANCE_RECHECK_S = 60.0
# ... and how often it is re-checked while the appliance is idle, when a plug that
# reports only on change sends nothing: as often as the Maintenance due sensor.
TRIGGER_MAINTENANCE_IDLE_CHECK_S = 3600.0

# Learning & Feedback

SERVICE_SUBMIT_FEEDBACK = (
    "ha_washdata.submit_cycle_feedback"  # Service to submit feedback
)

# ─── Feature flags (staged rollout) ───────────────────────────────────────────
# These gate preproduction / ML features so they can be shipped dark and unlocked
# in stages. When a flag is False the corresponding UI *and* logic stay hidden:
# no panel sections render and no background work runs.
#
#   SHOW_ML_LAB           ML Lab comparison tab in the WashData panel.
#   ENABLE_ML_TRAINING    On-device model training loop (Stage 4): scheduled
#                         retraining on the user's own labeled cycles.
#
# Stage 1 (new statistical suggestions) and Stage 2 (fixed classic algorithms)
# are always on - they only improve the existing suggestion engine and add no
# new surfaces, so they need no flag.
SHOW_ML_LAB = True
ENABLE_ML_TRAINING = True
# Frozen off even when a device enables ML models (audit ML-05): replayed on 292
# real cycles the end-guard prevented no premature stop and raised the washer
# median end lag 12.2 -> 17.5 min, every deferral the full 30 min cap.
ENABLE_ML_END_GUARD = False
# Removed in 0.5.8, after being frozen here: the remaining-time regressor (C4,
# audit ML-07: worse than the naive estimate on 7 of 8 installs), the early match
# commit (C2, audit ML-02: 31% of its early commits wrong vs 8.4% for
# persistence) and the quality gate (C3, audit ML-06: fired on 0 of the 12
# auto-label-eligible real cycles), with the matcher weight tuner.

# ─── Community store (online features) ────────────────────────────────────────
# Opt-in browsing/importing/sharing of reference cycles via the WashData Store.
# When the option is off the Store tab and all network calls stay inert.
CONF_ENABLE_ONLINE_FEATURES = "enable_online_features"   # master gate, default False
CONF_STORE_BRAND = "store_brand"                          # declared appliance brand
CONF_STORE_MODEL = "store_model"                          # declared appliance model
DEFAULT_ENABLE_ONLINE_FEATURES = False

# Device-level settings that may be shared/adopted with a device bundle (Stage 3).
# These are recognition/matching thresholds intrinsic to the appliance MODEL (the
# same for everyone with that machine), never environment/plug/identity settings:
# no entity ids, notify services, energy price, sampling cadence, smoothing,
# housekeeping timers, plug-robustness (end_repeat_count) or device-behaviour
# toggles (anti-wrinkle, delay-start). Kept as one editable allow-list so share and
# adopt agree on exactly what travels. All values are plain numbers -> nothing here
# can leak PII or a user's HA topology.
SHAREABLE_SETTING_KEYS: tuple[str, ...] = (
    # Detection / recognition
    CONF_MIN_POWER,
    CONF_START_THRESHOLD_W,
    CONF_STOP_THRESHOLD_W,
    CONF_START_DURATION_THRESHOLD,
    CONF_START_ENERGY_THRESHOLD,
    CONF_COMPLETION_MIN_SECONDS,
    CONF_END_ENERGY_THRESHOLD,
    # (off_delay, min_off_gap, power_off_*, profile_match_interval dropped: they
    # are functions of the SHARER'S plug cadence, not the model - a 94 s plug's
    # 1800 s off_delay is a 30 min end lag on a 1 s plug. Audit STORE-06.)
    # Matching
    CONF_PROFILE_MATCH_THRESHOLD,
    CONF_PROFILE_MATCH_MIN_DURATION_RATIO,
    CONF_PROFILE_MATCH_MAX_DURATION_RATIO,
    # (profile_duration_tolerance dropped: nothing reads it - audit DOCS-01. The
    # unmatch threshold and duration tolerance are no longer settings since
    # 0.5.9; a bundle still carrying them has them dropped.)
    CONF_AUTO_LABEL_CONFIDENCE,
    CONF_LEARNING_CONFIDENCE,
)


# Shared settings the panel bounds to 0-1 (scores and a fraction). Every shareable
# setting is also >= 0 there.
_SHARED_UNIT_INTERVAL_KEYS = frozenset({
    CONF_PROFILE_MATCH_THRESHOLD,
    CONF_AUTO_LABEL_CONFIDENCE,
    CONF_LEARNING_CONFIDENCE,
})


def sanitize_shared_settings(settings: Any) -> dict[str, float]:
    """The allow-listed, finite, numeric subset of a shared settings map.

    Every share/adopt/export site goes through this. A value outside the panel's
    own range is dropped (a match threshold of 5 can never be met by a 0-1 score).
    The duration ratios are also held to the shipped bounds (audit STORE-06):
    25/25 store bundles carried a max ratio below 1.8 (12 at the 1.5 measured to
    delete the true candidate on 2.3% of folds, register item 311), and min ratios
    up to 0.81 forbid any match before 81% of a programme.
    """
    if not isinstance(settings, dict):
        return {}
    out: dict[str, float] = {}
    for key, value in settings.items():
        if key not in SHAREABLE_SETTING_KEYS or isinstance(value, bool):
            continue
        if not isinstance(value, (int, float)):
            continue
        try:
            number = float(value)  # an oversized JSON integer raises here
        except OverflowError:
            continue
        if not math.isfinite(number):
            continue
        if number < 0 or (key in _SHARED_UNIT_INTERVAL_KEYS and number > 1):
            continue
        if key == CONF_PROFILE_MATCH_MAX_DURATION_RATIO:
            value = max(value, DEFAULT_PROFILE_MATCH_MAX_DURATION_RATIO)
        elif key == CONF_PROFILE_MATCH_MIN_DURATION_RATIO:
            value = min(value, DEFAULT_PROFILE_MATCH_MIN_DURATION_RATIO)
        out[str(key)] = value
    return out

# Public Firebase web config for the community store (NOT secret - identifies the
# project; access is enforced by the store's Firestore rules).
STORE_PROJECT_ID = "washdata-store"
STORE_API_KEY = "AIzaSyDzq0MoWdU_21CSohZUhIIV7ZwfWppjcAk"
STORE_WEB_ORIGIN = "https://3dg1luk43.github.io/washdata-store"

# The automation template library (#478): Home Assistant blueprints in their own
# repository, reviewed there, downloaded only while online features are on.
AUTOMATION_LIBRARY_REPO = "https://github.com/3dg1luk43/washdata-automations"
AUTOMATION_LIBRARY_RAW = "https://raw.githubusercontent.com/3dg1luk43/washdata-automations/main"

# Reference-cycle trace format versions this integration can import.
SUPPORTED_CYCLE_SCHEMA_VERSIONS = {1}

# Obfuscated provenance codes stamped on an uploaded cycle (see store.derive_qc).
QC_RECORDING = 1   # pure recorder capture
QC_EDITED = 2      # trimmed/edited from a detected cycle
QC_MANUAL = 3      # a plain detected cycle flagged golden by hand

# ─── On-device ML training (Stage 4) ──────────────────────────────────────────
# Config keys for the scheduled, opt-in retraining loop. All gated behind
# ENABLE_ML_TRAINING; nothing runs and no options render when that flag is False.
CONF_ML_TRAINING_ENABLED = "ml_training_enabled"        # per-device opt-in
# Retired in 0.5.9 (fixed below; the promotion gate guards quality). Kept for migration only.
CONF_ML_TRAINING_HOUR = "ml_training_hour"
CONF_ML_TRAINING_MIN_CYCLES = "ml_training_min_cycles"
CONF_ML_TRAINING_INTERVAL_DAYS = "ml_training_interval_days"

DEFAULT_ML_TRAINING_ENABLED = False
ML_TRAINING_HOUR = 2           # 02:00 local - quiet hour
ML_TRAINING_MIN_CYCLES = 30    # stored cycles before a scheduled run; the manual trigger skips it
ML_TRAINING_INTERVAL_DAYS = 7  # scheduled retrain at most weekly

# Option keys read by NOTHING at runtime. The 3.11 -> 3.12 migration drops them
# from options and data (after converting the two whose value still meant
# something: ``notify_service`` into the per-event lists, #472, and a disabled
# ``external_end_trigger_enabled`` into a cleared entity), and an import or an
# undo-import strips them, so a stray copy can never come back. Retired later:
# ``notify_only_when_home`` (0.6.3, item 544), folded into the people list by the
# 3.15 -> 3.16 step, which the 3.11 -> 3.12 step leaves it for.
RETIRED_OPTION_KEYS = frozenset({
    # Notifications: the pre-0.3 single-service pair (#472), the "Fire HA
    # events" toggle (#478: the bus events always fire).
    CONF_NOTIFY_SERVICE,
    CONF_NOTIFY_EVENTS,
    CONF_NOTIFY_FIRE_EVENTS,
    # 0.5.9 option trim: behaviour fixed at the shipped value.
    CONF_DURATION_TOLERANCE,  # only fed an unread feedback field
    CONF_ANTI_WRINKLE_EXIT_POWER,  # max(0.8 W, stop_threshold_w)
    CONF_PROFILE_UNMATCH_THRESHOLD,  # 0.35
    CONF_SAMPLING_INTERVAL,  # the device type's default (resolve_sampling_interval_default)
    CONF_ML_TRAINING_HOUR,
    CONF_ML_TRAINING_MIN_CYCLES,
    CONF_ML_TRAINING_INTERVAL_DAYS,
    # 0.5.9: the external end trigger is on whenever its entity is set.
    CONF_EXTERNAL_END_TRIGGER_ENABLED,
    # 0.6.3 (item 544): a non-empty notify_people means "only when one is home".
    CONF_NOTIFY_ONLY_WHEN_HOME,
    # 0.6.3 (item 752): "Confirm Unload Manually" is the unload reminder's switch.
    CONF_UNLOAD_TRACK_WITHOUT_DOOR,
    # Leftovers of settings removed earlier that no step stripped.
    CONF_END_REPEAT_COUNT,
    CONF_SMOOTHING_WINDOW,
    CONF_PROFILE_DURATION_TOLERANCE,
    "max_past_cycles",  # retention caps, removed in 0.5.8 (item 463)
    "max_full_traces_per_profile",
    "max_full_traces_unlabeled",
    "enable_phase_matching",  # phase-resolved ETA, removed in 0.5.8
    "auto_merge_gap_seconds",  # auto-merge, removed in 0.4.0
    "auto_merge_lookback_hours",
})

# (The classifier promotion gate - AUC margin, balanced-accuracy margin, minimum
# positives - was removed in 0.5.8 with on-device classifier training: audit ML-11
# measured it promoting worse models on 4-7 held-out positives. Only the
# total_energy regressor is trained on-device now.)

# Per-capability held-out-score history kept across training runs, so the panel
# can show whether a model's fit is improving, steady, or declining over time
# (drift). Compact (one number per capability per run); this caps how many runs
# are retained.
ML_TRAINING_HISTORY_MAX = 30

# Total-energy regressor (standardized_linear), the one head trained on-device.
# It has no shipped baseline; it is only promoted when its held-out mean-absolute
# error on the energy-fraction target beats the naive elapsed/expected
# estimate by at least this relative margin (5% lower MAE) AND beats the model
# already in use, scored on the same held-out cycles (audit ML-12). Trained from
# prefixes of the device's own clean cycles.
ML_TRAINING_REGRESSION_MARGIN = 0.05
ML_TRAINING_MIN_REGRESSION_ROWS = 30  # synthesized prefix rows needed to fit
# Held-out cycles a regressor must be scored on before it can be promoted. The
# 20% holdout rested on ONE cycle for the only real promotion on record (audit
# PROGRESS-16); the split now holds out at least this many when the device has
# twice as many usable cycles, and never promotes on fewer.
ML_TRAINING_MIN_HOLDOUT_CYCLES = 5

# Service + event names for the training loop.
SERVICE_TRIGGER_ML_TRAINING = "trigger_ml_training"
EVENT_ML_TRAINING_COMPLETE = "ha_washdata_ml_training_complete"

# ─── Suggestion quality gates ──────────────────────────────────────────────────
# A suggestion is only stored / surfaced when it clears both thresholds:
#   (a) relative delta >= MIN_SUGGESTION_REL_DELTA  OR
#       absolute delta >= per-key absolute minimum (see _suggestion_min_abs_delta)
# Suggestions that are below BOTH thresholds are deleted so they don't clutter
# the panel with noise (e.g. 0.67 → 0.68).
MIN_SUGGESTION_REL_DELTA = 0.08  # 8% minimum relative change

# After the user applies suggestions, suppress new suggestions for this many
# completed cycles. Prevents the engine from immediately re-suggesting
# slightly-different values based on a single new cycle.
MIN_SUGGESTION_COOLDOWN_CYCLES = 3
# The plug cadence the operational suggestions (watchdog, no-update timeout, match
# interval) are sized from: one (p95, median) summary per cycle that ended on its
# own, over all of its update intervals, and the median over the last this many
# (register item 637). The newest 200 intervals of the newest cycle (its quiet
# tail, mostly) moved them at every cycle end: 107 watchdog, 123 no-update and 68
# match-interval applies over ~720 replayed cycle ends.
CADENCE_RECENT_CYCLES = 10
CADENCE_MIN_INTERVALS = 20
# ...and a suggestion for one of those keys within this share of the value in force
# is not surfaced: a plug reporting every 20 s gives a p95 of 40, 60 or 80 s, and the
# median over 10 cycles flipped between them (live washer watchdog 43/63/83 s).
CADENCE_HOLD_REL = 0.25

# ─── Appliance health & predictive maintenance (Group E) ───────────────────────
# Per-device maintenance-reminder thresholds: a dict {event_type: cycle_threshold}
# persisted via ws_set_options. When the number of completed cycles since the most
# recent maintenance event of a given type reaches its threshold, the event type is
# surfaced (sensor attribute + panel banner). A threshold of 0 (or an absent key)
# disables reminders for that event type.
CONF_MAINTENANCE_REMINDER_CYCLES = "maintenance_reminder_cycles"
DEFAULT_MAINTENANCE_REMINDER_CYCLES = {
    "descale": 30,
    "filter_clean": 50,
    "drum_clean": 100,
}
# Recognised built-in maintenance event types. bearing_service / other default off
# (absent from the default reminder dict) and are opt-in. The last four are the
# device-type presets of discussion #461 (see MAINTENANCE_PRESETS_BY_DEVICE_TYPE).
MAINTENANCE_EVENT_TYPES = (
    "descale",
    "filter_clean",
    "drum_clean",
    "bearing_service",
    "other",
    "salt",
    "rinse_aid",
    "lint_filter",
    "condenser_clean",
)
# Preset defaults per device type (cycles), replacing DEFAULT_MAINTENANCE_REMINDER_CYCLES
# for that type while its reminder config was never saved. None of these can be
# measured from power: they are manufacturer ballparks set on the early side, so the
# reminder comes with headroom. Every type not listed keeps the washer default.
MAINTENANCE_PRESETS_BY_DEVICE_TYPE: dict[str, dict[str, int]] = {
    DEVICE_TYPE_DISHWASHER: {
        # A 1-2 kg softener reservoir lasts ~30-60 cycles at medium-hard water.
        "salt": 30,
        # A ~110-150 ml rinse-aid reservoir at ~3 ml per cycle lasts ~40-50 cycles.
        "rinse_aid": 40,
        # Same 50 as the washer default, so an existing dishwasher's reminder stays put.
        "filter_clean": 50,
    },
    DEVICE_TYPE_DRYER: {
        # Manufacturers say every load; 10 is a backstop for a forgotten filter.
        "lint_filter": 10,
        # Condenser / heat-pump filters: manufacturers suggest every ~20-50 loads.
        "condenser_clean": 30,
    },
}
# Built-in types the reminder editor offers per device type (in this order). Types
# not listed get the original five. A type with a saved positive threshold is shown
# whatever its device type, so no saved reminder ever disappears from the editor.
MAINTENANCE_TYPES_BY_DEVICE_TYPE: dict[str, tuple[str, ...]] = {
    DEVICE_TYPE_DISHWASHER: ("salt", "rinse_aid", "filter_clean", "descale", "other"),
    DEVICE_TYPE_DRYER: ("lint_filter", "condenser_clean", "other"),
}
# The preset types count "since last done" from the moment their reminder is first
# active (a baseline stamped in the store), not from odometer 0: an upgraded
# dishwasher with 300 cycles must not open with "salt due" (#461). The original five
# keep counting from the whole odometer when never logged, exactly as before.
MAINTENANCE_COUNT_FROM_ENABLE_TYPES = frozenset(
    {"salt", "rinse_aid", "lint_filter", "condenser_clean"}
)
# User-defined maintenance tasks (#461), stored per device in the profile store
# ("maintenance_tasks") next to the log entries that reference them. Each has a
# free-text name and an interval in cycles and/or days (0 = off for that axis);
# it is due when either is reached. Ids carry this prefix so they can never collide
# with a built-in type.
MAINTENANCE_CUSTOM_TASK_PREFIX = "custom_"
MAINTENANCE_CUSTOM_TASK_MAX = 20
MAINTENANCE_TASK_NAME_MAX = 60
MAINTENANCE_INTERVAL_CYCLES_MAX = 100000
MAINTENANCE_INTERVAL_DAYS_MAX = 3650
# Programs whose finished cycle marks a task done (#480): per task, at most this
# many, stored as {task_id: [profile names]} under "maintenance_programs".
MAINTENANCE_PROGRAMS_MAX = 20
# A logged maintenance event of a matching type within this many days suppresses
# the "needs maintenance" nag advisory (duration-trend / shape-drift).
MAINTENANCE_RECENT_SUPPRESS_DAYS = 30

# ─── Playground setting presets (sandbox snapshots, per device) ────────────────
# Named snapshots of the Playground control panel's values, stored under the
# "playground_presets" store key. They never touch the live config: publishing a
# value to entry.options is always an explicit, per-setting user action.
PLAYGROUND_PRESET_MAX: int = 30                      # per-device cap (keeps the store small)
PLAYGROUND_PRESET_NAME_MAX: int = 60                 # preset name length cap

# ─── Which cycle categories count as evidence for a profile ────────────────────
# A profile's envelope (its average curve + duration/energy spread) and the matching
# template are built from stored cycles. By default all three categories count. Untick a
# category and it stops shaping profiles - useful when you do not trust imported data -
# without deleting anything: the cycles remain stored, listed and deletable.
#
# This gates *evidence* only (`ProfileStore.iter_evidence_cycles`), never
# `iter_stored_cycles`/`find_stored_cycle`. Profile garbage collection and sample repair
# delete or re-point a profile whose sample cycle resolves to nothing, so they must keep
# seeing every stored cycle: a cycle excluded from evidence is still a stored cycle, and
# gating those lookups would destroy a backfill-only profile the moment someone unticked
# imported history.
CONF_PROFILE_EVIDENCE_SOURCES = "profile_evidence_sources"
EVIDENCE_REAL_CYCLES = "real_cycles"
EVIDENCE_REFERENCE_CYCLES = "reference_cycles"
EVIDENCE_BACKFILL_CYCLES = "backfill_cycles"
# All three match the export taxonomy (`_EXPORT_CATEGORIES`), which the selective
# export/import wizard enumerates per category (register item 129e).
PROFILE_EVIDENCE_SOURCES = (
    EVIDENCE_REAL_CYCLES,
    EVIDENCE_REFERENCE_CYCLES,
    EVIDENCE_BACKFILL_CYCLES,
)
# All three: the pre-setting behaviour, so an upgrade changes nothing.
DEFAULT_PROFILE_EVIDENCE_SOURCES = list(PROFILE_EVIDENCE_SOURCES)

# ─── Historical power-data import (issue #344) ─────────────────────────────────
# An HA history export (or a recorder read) is a *change-based* stream: a steady
# 0 W emits no rows at all, so it cannot be fed to the detector as-is (doing so
# produces multi-day `force_stopped` blobs). `history_import.py` pre-segments the
# stream into activity blocks first; these constants govern that pre-pass.
HISTORY_IMPORT_MAX_BYTES: int = 32 * 1024 * 1024     # staged upload cap (~32 MiB of CSV text)
HISTORY_IMPORT_MAX_ROWS: int = 500_000               # parsed-row cap (≈ a month at 5 s)
HISTORY_IMPORT_CHUNK_BYTES: int = 512 * 1024         # per-WS-message upload chunk (frame cap is 4 MiB)
# Samples replayed per executor job. 4000 was ~1.0 s of GIL per job on a desktop,
# i.e. the #311 freeze pattern on a Pi (audit PLAYGROUND-11); 1000 is ~0.25 s.
HISTORY_IMPORT_CHUNK_SAMPLES: int = 1000
HISTORY_IMPORT_MIN_BLOCK_SAMPLES: int = 20           # floor for the per-block sample gate
HISTORY_IMPORT_MAX_MEDIAN_INTERVAL_S: float = 120.0  # floor for the per-block cadence gate; the
                                                     # effective gate is
                                                     # max(this, 4 x sampling_interval) so a plug
                                                     # that legitimately reports every 60 s is not
                                                     # rejected
HISTORY_IMPORT_EDGE_GAP_S: float = 60.0              # leading samples this far from the block body
                                                     # are hourly-average debris and are trimmed
                                                     # (leading edge ONLY - trimming the trailing
                                                     # edge eats a real cycle's low-power tail)
HISTORY_IMPORT_MAX_BRIDGE_S: float = 300.0           # an `unavailable` hole up to this long inside
                                                     # a block is bridged as a plain gap (Wi-Fi
                                                     # blip, HA restart), not a cut (PLAYGROUND-06)
HISTORY_IMPORT_MAX_BLOCK_SPAN_S: float = 12 * 3600.0 # a block longer than this can only produce the
                                                     # detector's 8 h `force_stopped` blob, so it is
                                                     # reported rather than replayed
HISTORY_IMPORT_DENSIFY_STEP_S: float = 30.0          # cadence of the synthetic samples inserted into
                                                     # a carried-forward *quiet* gap, so the
                                                     # detector's gap-free quiet tally can accrue
                                                     # exactly as it does live
HISTORY_IMPORT_TAIL_STEP_S: float = 30.0             # synthetic quiet-tail cadence used to close the
                                                     # last cycle of a block
HISTORY_IMPORT_MAX_SEGMENTS: int = 60                # candidates surfaced by one scan
HISTORY_IMPORT_MAX_TOTAL_CYCLES: int = 200           # total backfilled cycles kept per device
                                                     # (`backfill_cycles` has no retention pass and
                                                     # the whole store blob is rewritten on every
                                                     # throttled active-cycle save)
HISTORY_IMPORT_RECORDER_MAX_DAYS: int = 3700         # ~10 years. HA's default `purge_keep_days`
                                                     # is 10, but a recorder configured to keep
                                                     # full-resolution states for years is a real
                                                     # setup and must not be capped out of reach.
                                                     # Reaching past what the recorder holds simply
                                                     # returns fewer rows; the real guard is
                                                     # HISTORY_IMPORT_MAX_ROWS, which stops the
                                                     # day-by-day read as soon as enough accrues.
HISTORY_IMPORT_RECORDER_EMPTY_DAY_STOP: int = 30     # consecutive empty days that end the walk.
                                                     # Within the retention window a day always
                                                     # yields at least the carried start-time state,
                                                     # so a run of truly empty days means the
                                                     # recorder has been purged past this point -
                                                     # without this, a 10-year request would issue
                                                     # thousands of pointless queries.
HISTORY_IMPORT_SOURCE: str = "history_import"        # `meta.source` marker on imported cycles


def numeric_option_keys() -> dict[str, type]:
    """Option keys whose compiled default is a number -> that default's type.

    Derived from the ``CONF_X`` / ``DEFAULT_X`` naming pair, so a new numeric
    setting is covered without a list to maintain (audit PLATFORM-13).
    """
    g = globals()
    out: dict[str, type] = {}
    for name, key in g.items():
        if not name.startswith("CONF_") or not isinstance(key, str):
            continue
        default = g.get("DEFAULT_" + name[5:])
        if isinstance(default, (int, float)) and not isinstance(default, bool):
            out[key] = type(default)
    return out


def coerce_numeric_option(value: Any, kind: type) -> float | int | None:
    """``value`` as a finite number of ``kind``'s type, or None if it is not one."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    if kind is int:
        return int(number) if number.is_integer() else number
    return number


def drop_invalid_numeric_options(options: Any) -> tuple[dict[str, Any], list[str]]:
    """``(options without non-numeric numeric settings, the keys dropped)``.

    A non-numeric value for a numeric setting is dropped so its default applies;
    stored, it raised in the manager's constructor and the entry never set up
    again (audit PLATFORM-13, register item 279).
    """
    if not isinstance(options, dict):
        return {}, []
    kinds = numeric_option_keys()
    clean = dict(options)
    dropped: list[str] = []
    for key, kind in kinds.items():
        if key in clean and clean[key] is not None:
            number = coerce_numeric_option(clean[key], kind)
            if number is None:
                clean.pop(key)
                dropped.append(key)
            else:
                clean[key] = number
    return clean, dropped



def device_entry_ids(device: Any, registry: Any = None) -> list[str]:
    """The config entry ids of a device registry entry (#532).

    Home Assistant 2026.8 gave a device a single ``config_entry_id`` and turned
    ``config_entries`` into a compatibility shim, which 2026.10 began logging a
    warning for on every read (removed in 2027.10); older releases only have
    ``config_entries``. It also split every device shared by several entries
    into one device per entry, and
    ``async_get`` on the old id returns a read-only composite whose
    ``config_entry_id`` is only the former primary: with ``registry`` given, the
    entries of the devices split from ``device`` (``composite_device_id``) follow
    it, so a service or trigger naming the old id still finds WashData's.
    Never raises.
    """
    out: list[str] = []
    try:
        entry_id = getattr(device, "config_entry_id", None)
        if isinstance(entry_id, str) and entry_id:
            out.append(entry_id)
        else:
            out.extend(
                e for e in (getattr(device, "config_entries", None) or ())
                if isinstance(e, str) and e
            )
        device_id = getattr(device, "id", None)
        if registry is not None and isinstance(entry_id, str) and isinstance(device_id, str):
            # The registry's own lookup where it has one (it reads its index, and
            # the shape of `registry.devices` changed between releases); else a scan
            # of the entries, iterated, as any mapping access warns since 2026.9
            # (review of PR #529).
            lookup = getattr(registry, "async_get_devices_for_composite_device_id", None)
            if callable(lookup):
                splits = list(lookup(device_id) or ())
            else:
                splits = [
                    split for split in list(getattr(registry, "devices", None) or ())
                    if getattr(split, "composite_device_id", None) == device_id
                ]
            for split in splits:
                split_entry = getattr(split, "config_entry_id", None)
                if isinstance(split_entry, str) and split_entry and split_entry not in out:
                    out.append(split_entry)
    except Exception:  # noqa: BLE001 - a lookup helper must never raise
        return out
    return out
