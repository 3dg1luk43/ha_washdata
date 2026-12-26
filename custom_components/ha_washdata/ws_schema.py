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
"""Type-safe contract for the WashData WebSocket API (Group H1).

This module is the **single source of truth** for the shape of every
``ha_washdata/*`` WebSocket command: its request parameters (:data:`WS_COMMANDS`)
and its response payload (:data:`WS_RESPONSE_TYPES`, one ``TypedDict`` per
command). It is deliberately dependency-free: it imports nothing from Home
Assistant and nothing from :mod:`ws_api`, so it is safe to import from tooling
(``devtools/generate_ws_types.py``), from tests, and from ``ws_api`` itself
without creating an import cycle.

Nothing here runs in the hot path. ``ws_api._send_result`` consults the
registry only when the debug contract flag is on; otherwise this module is
imported once and never touched again.

**Keeping the contract in sync:** ``tests/test_ws_contract.py`` asserts that the
set of commands registered in :mod:`ws_api` matches the keys of
:data:`WS_COMMANDS` exactly, so adding, removing, or renaming a WS command must
be mirrored here or the suite fails.

Convention notes:
- ``TypedDict`` totality is used to express required-vs-optional keys: a class
  with ``total=True`` (the default) means every key is always present in the
  response; ``total=False`` means the response has conditional keys. (Because
  this file uses ``from __future__ import annotations``, per-field
  ``Required``/``NotRequired`` markers cannot be introspected reliably, so
  per-class totality is the mechanism the debug validator reads via
  ``__required_keys__`` / ``__optional_keys__``.)
- A handful of commands splat an upstream summary dict into their response and
  therefore have an open-ended key set; those are listed in
  :data:`WS_OPEN_RESPONSES` so the validator does not flag their extra keys.
"""
from __future__ import annotations

from typing import Any, TypedDict


# ─── Shared / trivial responses ────────────────────────────────────────────────

class SuccessResponse(TypedDict):
    """The common ``{"success": bool}`` acknowledgement."""

    success: bool


class OkResponse(TypedDict):
    """The ``{"ok": bool}`` acknowledgement used by the cycle-control commands."""

    ok: bool


class CancelCycleResponse(OkResponse, total=False):
    """``error`` is ``cycle_changed`` when ``cycle_token`` named another cycle
    (Cancel and Finish). ``outcome`` is ``recording`` when the press only stopped
    a manual recording."""

    error: str
    outcome: str


class TerminateCycleResponse(CancelCycleResponse, total=False):
    """``outcome`` on a press that acted: ``finished`` (the appliance was quiet, a
    finished run), ``ended`` (quiet, but shorter than the Completion Minimum: filed
    interrupted unless its programme's length promotes it), ``stopped`` (a hand
    end: WashData could not confirm the programme had ended, its length is not
    learned) or ``recording`` (only a manual recording was stopped)."""


class MarkUnloadedResponse(OkResponse, total=False):
    """``error`` is ``episode_changed`` when ``episode`` named a load that no
    longer waits while another one does."""

    error: str


# ─── Devices ────────────────────────────────────────────────────────────────────

class MatchUncertainty(TypedDict):
    """The top two of an undecided live match (MATCH-DECIDE-15). Display only.

    ``runner_up`` and ``margin`` are None when only one programme scored.
    ``sure_pct`` is ``match_rules.display_sure_pct``: how often the leading guess
    was right at that margin on the corpus, rounded to 5. Never a gate.
    """

    top: str
    runner_up: str | None
    margin: float | None
    sure_pct: int


class ProgramMismatch(TypedDict):
    """#530: the running cycle does not look like the program picked by hand.

    ``selected`` is the pick, ``looks_like`` the program that fits better and
    ``margin`` by how much (``match_rules.program_mismatch_tick``). Display only.
    """

    selected: str
    looks_like: str | None
    margin: float | None


class WaterLiveInfo(TypedDict):
    """#579: what the panel needs for the live water figures.

    A factor turns the entity's raw state into litres (meter) or L/min (flow);
    None when that entity is unset or its unit is unknown. It holds for the
    ``*_unit`` it was computed from (None: no unit); the panel applies it only
    while the entity still reports that unit. ``start_l`` is the meter in litres
    when the running cycle began; None outside a cycle.
    """

    meter_entity: str | None
    flow_entity: str | None
    meter_factor: float | None
    flow_factor: float | None
    meter_unit: str | None
    flow_unit: str | None
    start_l: float | None


class DeviceInfo(TypedDict):
    """One entry in :class:`GetDevicesResponse`: live state for a device."""

    entry_id: str
    perm: str
    title: str
    detector_state: str
    sub_state: str | None
    current_program: str | None
    time_remaining_s: float | None
    total_duration_s: float | None
    # The matched program's expected length (s): what the phase sensor maps
    # progress onto, so the Status phase timeline can use the same span.
    expected_duration_s: float | None
    current_power_w: float | None
    cycle_progress_pct: float | None
    envelope_position: float | None
    # Set while a cycle runs with no committed program, or with a runner-up within
    # the ambiguity margin; None otherwise. The program sensor keeps `detecting...`.
    match_uncertainty: MatchUncertainty | None
    # [top, runner_up] while a live match is ambiguous or leads by less than
    # MATCH_LABEL_MIN_MARGIN (the cycle would end in a review); None otherwise.
    # The Status card offers both as a manual pick. Display only.
    match_choices: list[str] | None
    # Set once the background check of a hand-picked program finds that another
    # program fits the running cycle clearly better (#530); None otherwise.
    program_mismatch: ProgramMismatch | None
    suggestions_count: int
    suggestion_keys: list[str]
    feedback_count: int
    recording: bool
    is_user_paused: bool
    # A finished load waits to be taken out (item 752): Mark Unloaded applies.
    unload_pending: bool
    # That load's Clean episode (its start, whole seconds), which Mark Unloaded
    # sends back; None when nothing waits.
    unload_episode: int | None
    # The run that ended waits for its final label (item 725): shown as ending,
    # with nothing for Finish or Cancel to act on.
    end_label_pending: bool
    # The open cycle's (and a running recording's) id, which a Cancel confirmation
    # sends back; None when neither runs.
    cycle_token: str | None
    # #579: the live water figures' inputs; None when no water entity is set.
    water: WaterLiveInfo | None
    manual_program: bool
    armed_program: str | None
    options: dict[str, Any]
    # Device-resolved defaults for the cadence/ratio fields whose default varies by
    # device type (#396/#393), so the device-list conflict/suggestion badges can score
    # an unset field against the value the integration would use (matches the Settings tab).
    option_defaults: dict[str, Any]
    # Set by ws_get_devices whenever a manager is loaded: the #445 cause-1
    # advisory, or None when there is no pattern (or the probe failed). Declared
    # because the panel reads it; the handler always assigns one or the other.
    standby_above_stop: dict[str, Any] | None


class GetDevicesResponse(TypedDict):
    devices: list[DeviceInfo]


class GetDeviceCyclesResponse(TypedDict):
    entry_id: str
    cycles: list[dict[str, Any]]
    reference_cycles: list[dict[str, Any]]
    backfill_cycles: list[dict[str, Any]]
    # `total` / `has_more` describe the real (`cycles`) list only.
    total: int
    has_more: bool
    # Reference + backfill, paged on their own `imported_offset` cursor (item 129a).
    imported_total: int
    imported_has_more: bool


# ─── Settings ──────────────────────────────────────────────────────────────────

class GetOptionsResponse(TypedDict):
    options: dict[str, Any]
    # Device-resolved defaults for the cadence settings whose default varies by
    # device type (sampling_interval / watchdog_interval / start_duration_threshold),
    # used by the panel as the render + conflict-check fallback for an unset field (#396).
    defaults: dict[str, Any]


class GetSettingsChangelogResponse(TypedDict):
    # Rows carry ``source`` since 0.6.3 (user, apply_suggestions, store_download,
    # import_config, import_config_selective, import_config_service,
    # undo_import); older rows have none.
    changelog: list[dict[str, Any]]
    # Setting key -> {"source", "timestamp", "value"} of the last recorded write;
    # not capped with the changelog. A missing key, or a "value" that differs from
    # the option in force (a write that records nothing): source unknown.
    sources: dict[str, Any]


# ─── Profiles ──────────────────────────────────────────────────────────────────

class GetProfilesResponse(TypedDict):
    profiles: list[dict[str, Any]]
    profile_health: dict[str, Any]
    profile_trends: dict[str, Any]
    coverage_gaps: dict[str, Any]
    profile_advisories: list[dict[str, Any]]
    profile_terminal: dict[str, Any]
    # Profile name -> observed cycles the matcher labelled with it on its own
    # (STORE-21); shown on imported program cards. Absent names mean 0.
    profile_matcher_counts: dict[str, int]


class CreateProfileResponse(TypedDict):
    success: bool
    name: str


class ProfileGroupInfo(TypedDict):
    name: str
    members: list[str]
    cohesion: float
    cohesive: bool


class GetProfileGroupsResponse(TypedDict):
    groups: list[ProfileGroupInfo]
    min_cohesion: float


class GetProfilePhasesResponse(TypedDict):
    phases: list[dict[str, Any]]


# ─── Maintenance log ───────────────────────────────────────────────────────────

class MaintenanceTask(TypedDict):
    """A user-defined maintenance task (#461). Intervals of 0 are off.

    ``since`` / ``since_cycle_count``: the date and odometer it counts from until
    it is first logged (creation, or when it was last switched back on).
    """

    id: str
    name: str
    cycles: int
    days: int
    since: str
    since_cycle_count: int


class MaintenanceStatusRow(TypedDict):
    """One active reminder and how far along it is (#461).

    ``name`` is the user's text for a custom task and None for a built-in type
    (the panel translates those). ``days_since`` is None without a date to count
    from. Due when either interval (0 = off) is reached.
    """

    id: str
    custom: bool
    name: str | None
    cycles_interval: int
    days_interval: int
    cycles_since: int
    days_since: int | None
    due: bool
    programs: list[str]


class MaintenanceLimits(TypedDict):
    tasks_max: int
    name_max: int
    cycles_max: int
    days_max: int


class UsageWindow(TypedDict):
    """How often the appliance ran over one window (#542, ``usage_stats``)."""

    window_days: int | None
    count: int
    span_days: float
    per_week: float | None
    per_month: float | None
    median_gap_days: float | None


class GetMaintenanceLogResponse(TypedDict):
    log: list[dict[str, Any]]
    due: list[str]
    event_types: list[str]
    reminders: dict[str, int]
    cycles_since: dict[str, int]
    custom_tasks: list[MaintenanceTask]
    status: list[MaintenanceStatusRow]
    programs_available: list[str]
    programs: dict[str, list[str]]
    lifetime_cycle_count: int
    usage: dict[str, UsageWindow]
    limits: MaintenanceLimits


class MaintenanceTaskResponse(TypedDict):
    success: bool
    task: MaintenanceTask


class SetMaintenanceProgramsResponse(TypedDict):
    """The programs that now mark ``task_id`` done when they finish (#480)."""

    success: bool
    task_id: str
    programs: list[str]


class SetLifetimeCycleCountResponse(TypedDict):
    success: bool
    lifetime_cycle_count: int


class AddMaintenanceEventResponse(TypedDict):
    success: bool
    event: dict[str, Any]


# ─── Phase catalog ─────────────────────────────────────────────────────────────

class GetPhaseCatalogResponse(TypedDict):
    phases: list[dict[str, Any]]
    device_type: str | None


# ─── Recording ─────────────────────────────────────────────────────────────────

class _GetRecordingStateBase(TypedDict):
    state: str


class GetRecordingStateResponse(_GetRecordingStateBase, total=False):
    """``state`` is always present; the remaining keys depend on the state."""

    duration_s: int
    sample_count: int
    start_time: str | None
    end_time: str | None


# ─── Feedbacks ─────────────────────────────────────────────────────────────────

class GetFeedbacksResponse(TypedDict):
    feedbacks: list[dict[str, Any]]


class DismissAllFeedbacksResponse(TypedDict):
    success: bool
    dismissed: int


# ─── Diagnostics ───────────────────────────────────────────────────────────────

class GetDiagnosticsResponse(TypedDict):
    stats: dict[str, Any]
    # The last replace import's restore point, ``{created_at, source, counts}``, or
    # None when there is nothing to undo (register item 195).
    import_undo: dict[str, Any] | None


class ClearDebugDataResponse(TypedDict):
    success: bool
    count: int


class ExportConfigResponse(TypedDict):
    json_data: str


class GetExportInventoryResponse(TypedDict):
    manifest: dict[str, Any]


class AnalyzeImportResponse(TypedDict):
    manifest: dict[str, Any]


class ImportConfigSelectiveResponse(TypedDict):
    success: bool
    summary: dict[str, Any]


class ImportConfigResponse(TypedDict):
    success: bool
    # False when the pre-import restore point could not be written (item 195).
    restore_point_saved: bool


class UndoImportResponse(TypedDict):
    success: bool
    # ``{restored_from, counts}``: when the restore point was taken, what it held.
    summary: dict[str, Any]


# ─── Shared constants ──────────────────────────────────────────────────────────

class GetConstantsResponse(TypedDict):
    version: str
    icon_url: str | None
    device_types: list[dict[str, Any]]
    state_colors: dict[str, Any]
    ml_lab_enabled: bool
    ml_training_available: bool
    PROFILE_MIN_WARMUP_CYCLES: Any
    store_online_available: bool
    store_online_enabled: bool
    store_web_origin: str
    store_prefs: dict[str, Any]
    pg_match_defaults: dict[str, Any]


# ─── Suggestions ───────────────────────────────────────────────────────────────

class GetSuggestionsResponse(TypedDict):
    suggestions: list[dict[str, Any]]
    locked_suggestions: list[str]


class _ApplySuggestionsBase(TypedDict):
    success: bool
    applied: list[str]


class ApplySuggestionsResponse(_ApplySuggestionsBase, total=False):
    """``success`` False, with ``applied`` empty, when nothing was written.

    ``changed``: the keys whose suggestion differs from the confirmed ``values``;
    the reply then carries ``suggestions`` and ``locked_suggestions`` as
    ``get_suggestions`` does, for the user to confirm again.
    """

    changed: list[str]
    suggestions: list[dict[str, Any]]
    locked_suggestions: list[str]


class _SetSuggestionLockBase(TypedDict):
    success: bool
    locked_suggestions: list[str]


class SetSuggestionLockResponse(_SetSuggestionLockBase, total=False):
    """``reloaded`` True: a full reload replaced the device during the write, so
    ``locked_suggestions`` is the live device's and the client re-reads it."""

    reloaded: bool


class RunSuggestionAnalysisResponse(TypedDict, total=False):
    """``success`` plus whatever the analysis pass reports (e.g. ``count``)."""

    success: bool
    count: int


# ─── Cycle curve / interactive editing ─────────────────────────────────────────

class _GetCyclePowerDataBase(TypedDict):
    cycle_id: str
    samples: list[list[float]]
    sample_count: int
    decimated: bool
    full_duration_s: float


class GetCyclePowerDataResponse(_GetCyclePowerDataBase, total=False):
    """``cycle_id`` / ``samples`` / ``sample_count`` / ``decimated`` /
    ``full_duration_s`` are always present (the required base); the metadata keys
    are present only when the cycle is found. ``sample_count`` is the stored point
    count and ``decimated`` is True when ``samples`` was thinned below it (#395)."""

    start_time: str | None
    end_time: str | None
    duration: float | None
    profile_name: str | None
    status: str | None
    energy_kwh: float | None
    artifacts: list[dict[str, Any]]
    restart_gaps: list[Any]
    # #579: present only when a water meter measured the run.
    water_l: float
    water_status: str
    water_scope: str
    water_cost: float
    water_price: float
    # Capability keys spread from _cycle_capabilities(cycle, origin). ``is_reference``,
    # ``labelable``, ``editable`` and ``trimmable`` are present for every found cycle;
    # ``cycle_origin`` rides along for a non-``past`` cycle (reference/backfill), so
    # declare them or the WS contract check flags them and the generated
    # ws-types.d.ts omits the fields the panel needs to type.
    is_reference: bool
    labelable: bool
    editable: bool
    trimmable: bool
    cycle_origin: str
    # Spread from `**meta` when the cycle has a matched profile and
    # `expected_curve_for_cycle` succeeds, so it is optional rather than absent:
    # the panel draws the expected curve from it.
    expected: list[list[float]] | None


class GetCycleContextResponse(TypedDict):
    """The power sensor's recorder history around a stored cycle (item 513).

    ``before`` / ``after`` are ``[offset_s, watts | null]`` from the cycle's stored
    start (``before`` offsets are negative; ``after`` starts at ``trace_end_s``);
    a null watt marks an unavailable row. ``reason`` is null when ``available``,
    else one of ``not_found`` / ``not_live`` / ``no_sensor`` / ``no_start`` /
    ``no_history``. Display only: nothing here is part of the cycle until Trim
    moves the end into ``after`` (#536)."""

    cycle_id: str
    available: bool
    reason: str | None
    entity_id: str | None
    before_s: float
    after_s: float
    trace_end_s: float
    after_end_s: float
    # When the next run started (stored or under way), as an offset; Trim may not
    # move the end to it (#536). Null when none follows.
    next_start_s: float | None
    before: list[list[float | None]]
    after: list[list[float | None]]


class AnalyzeSplitResponse(TypedDict):
    segments: list[list[float]]
    split_offsets: list[float]
    samples: list[list[float]]
    sample_count: int
    decimated: bool
    full_duration_s: float


# ─── Profile envelope / member cycles ──────────────────────────────────────────

class ProfileEnvelope(TypedDict):
    avg: list[list[float]]
    min: list[list[float]]
    max: list[list[float]]
    target_duration: float | None
    avg_energy: float | None
    duration_std_dev: float | None
    cycle_count: int


class GetProfileEnvelopeResponse(TypedDict):
    envelope: ProfileEnvelope | None


class GetProfileCyclesResponse(TypedDict):
    cycles: list[dict[str, Any]]


# ─── Panel config + RBAC ───────────────────────────────────────────────────────

class _GetPanelConfigBase(TypedDict):
    panel: dict[str, Any]
    is_admin: bool
    user: dict[str, Any]
    prefs: dict[str, Any]


class GetPanelConfigResponse(_GetPanelConfigBase, total=False):
    """``panel`` / ``is_admin`` / ``user`` / ``prefs`` are always present (the
    required base); ``rbac`` and ``users`` are added for admins only."""

    rbac: dict[str, Any]
    users: list[dict[str, Any]]


# ─── Live match debug ──────────────────────────────────────────────────────────

class GetMatchDebugResponse(TypedDict):
    confidence: float | None
    ambiguous: bool
    candidates: list[dict[str, Any]]


# ─── Live power history ────────────────────────────────────────────────────────

class _GetPowerHistoryBase(TypedDict):
    cycle_active: bool
    cycle_elapsed_s: float
    live: list[list[float]]
    raw: list[list[float]]
    restart_gaps: list[Any]


class GetPowerHistoryResponse(_GetPowerHistoryBase, total=False):
    """Base keys are always present; ``cycle_start_iso`` and ``cycle_token`` only
    while a cycle runs."""

    cycle_start_iso: str
    cycle_token: str


# ─── Logs ──────────────────────────────────────────────────────────────────────

class GetLogsResponse(TypedDict):
    logs: list[dict[str, Any]]


# ─── ML Lab shadow-mode comparison ─────────────────────────────────────────────

class GetMlComparisonResponse(TypedDict, total=False):
    """Two shapes: a disabled report (``enabled=False`` + ``error``) and an
    enabled report; both carry ``cycles``."""

    enabled: bool
    error: str
    cycles: list[dict[str, Any]]
    cycle_count: int
    evaluated_count: int
    model_source: dict[str, Any]
    profile_stats: dict[str, Any]


# ─── On-device ML training ─────────────────────────────────────────────────────

class GetMlTrainingStatusResponse(TypedDict):
    available: bool
    enabled: bool
    running: bool
    last_trained: str | None
    cycle_count: int
    min_cycles: int
    interval_days: int
    hour: int
    on_device_models: dict[str, Any]
    # capability -> {ts, promoted, reason_code, reason_params, reason} of the last
    # training run; the reason fields only when it promoted nothing (audit ML-20).
    last_run: dict[str, Any]


# ─── Playground (F3) ───────────────────────────────────────────────────────────

class PlaygroundPreset(TypedDict):
    """One saved Playground settings snapshot.

    ``values`` holds only keys the Playground offers today; a stored key it no
    longer offers is filtered out on read.
    """

    name: str
    values: dict[str, Any]
    created_at: Any
    updated_at: Any


class GetPlaygroundSettingsResponse(TypedDict):
    """Live effective Playground settings + the device's saved presets.

    ``classic_suggestions`` is filtered to keys the Playground exposes so the
    panel can stage them directly. Every field here is required (total=True) so
    ``_validate_ws_contract()`` can catch a handler that drops one.
    """

    effective: dict[str, Any]
    presets: list[PlaygroundPreset]
    publishable: list[str]
    preset_limit: int
    classic_suggestions: dict[str, Any]


class PlaygroundPresetsResponse(TypedDict):
    """Acknowledgement carrying the post-mutation preset list."""

    success: bool
    presets: list[PlaygroundPreset]


class TaskSnapshot(TypedDict, total=False):
    id: str
    entry_id: str
    kind: str
    label: str
    state: str
    done: int
    total: int
    progress: float | None
    eta_s: float | None
    started_at: float
    updated_at: float
    finished_at: float | None
    error: str | None
    has_result: bool
    result: Any


class CancelTaskResponse(TypedDict):
    cancelled: bool


class StartTaskResponse(TypedDict):
    task_id: str


class StoreDeviceTaskResponse(TypedDict, total=False):
    """A store share (one cycle or a device) or a device download: ``task_id`` once
    it starts, else the reason it did not (``disabled`` offline, ``error`` e.g.
    no_appliance_declared or device_busy). What it did is the task's result."""

    task_id: str
    disabled: bool
    error: str


class HistoryImportBeginResponse(TypedDict):
    """Staging slot opened for a CSV upload (issue #344)."""

    token: str
    max_bytes: int
    chunk_bytes: int


class HistoryImportChunkResponse(TypedDict):
    received_bytes: int
    next_seq: int


class HistoryImportRecorderResponse(TypedDict):
    """Staging slot filled from the recorder instead of an upload."""

    token: str
    rows: int
    entity_id: str
    days: int
    # Oldest day actually queried (ISO date), for "read since <date>".
    start_date: str
    truncated: bool


class SubscribeTasksResponse(TypedDict, total=False):
    """Empty ack for the ``subscribe_tasks`` subscription; the live data arrives
    as ``{"type": "task", "task": TaskSnapshot}`` event messages, not in this
    result."""


# ─── Response-type registry ────────────────────────────────────────────────────

#: Map ``<command>`` (the string after ``ha_washdata/``) -> its response TypedDict.
#: Commands whose response is the trivial ``{"success": True}`` share
#: :class:`SuccessResponse`; the cycle-control commands share :class:`OkResponse`.
class StoreStatusResponse(TypedDict, total=False):
    """Community-store status / identity (no refresh token)."""
    enabled: bool
    connected: bool
    uid: str | None
    name: str | None
    brand: str | None
    model: str | None
    disabled: bool


class StoreItemsResponse(TypedDict, total=False):
    """A list of store docs (devices / profiles / cycles).

    ``error`` (``"store_unreachable"``) means the store could not be read, as opposed
    to an empty ``items`` that really has nothing (audit STORE-09).
    """
    items: list
    error: str
    disabled: bool


class StoreImportResponse(TypedDict, total=False):
    """Result of importing a reference cycle."""
    profile: str
    cycle_id: str
    error: str
    disabled: bool


class StoreUploadResponse(TypedDict, total=False):
    """The ``store_upload_cycle`` task's result: sharing (uploading) a local cycle.
    The command's own reply is a :class:`StoreDeviceTaskResponse` (PR #558 review)."""
    # Cancelled from its task pill before anything was sent, or by an entry unload.
    cancelled: bool
    store_cycle_id: str
    # Already in the store under another name (item 746), or the store refused the
    # upload as a copy it has (PR #558 review): that copy and its program.
    already_shared: bool
    program: str
    error: str
    detail: str | None
    # With error "not_english" (item 751): the name or text the store refused, and its
    # cap; with "no_letter_or_digit" (item 747): the name, which has neither.
    value: str
    max: int
    disabled: bool


class StoreSimpleResponse(TypedDict, total=False):
    """Connect/disconnect acknowledgement + identity/error markers."""
    connected: bool
    uid: str | None
    name: str | None
    brand: str | None
    model: str | None
    error: str
    disabled: bool


class StoreConfirmResponse(TypedDict, total=False):
    """Result of confirming a device (drives community auto-approval)."""
    confirmed: bool
    confirmCount: int
    status: str | None
    error: str
    disabled: bool


class StoreOnlineResponse(TypedDict, total=False):
    """Result of toggling integration-wide online features."""
    enabled: bool
    ok: bool
    error: str
    disabled: bool


class StorePrefsResponse(TypedDict, total=False):
    """Result of setting integration-wide community-store preferences."""
    prefs: dict[str, Any]
    error: str
    disabled: bool


class StoreDeviceProfilesResponse(TypedDict, total=False):
    """Resolved store deviceId + its profiles (for the Share dialog picker)."""
    device_id: str
    items: list
    error: str
    disabled: bool


class StoreCatalogEntryResponse(TypedDict, total=False):
    """One appliance's catalog identity: its brand + device documents, resolved by id.

    ``brand`` / ``device`` are None when that entry is not in the catalog yet (not an
    error -- it just means nobody has contributed it). Backs the settings form's status
    badges without downloading the brand/device lists.
    """
    device_id: str
    brand: dict | None
    device: dict | None
    disabled: bool


class StoreRefreshCatalogResponse(TypedDict, total=False):
    """Acknowledgement that the cached catalog was dropped."""
    ok: bool
    disabled: bool


class StoreUploadDeviceResponse(TypedDict, total=False):
    """Result of sharing a whole-device bundle (multi-profile, multi-cycle): the
    ``store_upload`` task's result."""
    ok: bool
    cycle_ids: list
    # New uploads, cycles the store already had, and the per-item results.
    created: int
    duplicates: int
    results: list
    errors: list
    # Cancelled from its task pill or by an entry unload: cycle_ids is what went up.
    cancelled: bool
    # Cancelled by an unload while the store's reply to a cycle was awaited: that
    # cycle's id, which the store may not have taken (not in cycle_ids).
    unconfirmed: list
    error: str
    detail: str | None
    # With error "not_english" (item 751): the name or text the store refused, and its cap.
    value: str
    max: int
    disabled: bool


class StoreDownloadDeviceResponse(TypedDict, total=False):
    """Result of adopting a whole-device bundle into local reference cycles (the
    ``store_download`` task's result). ``partial`` + ``failed_profiles``: some
    programs' cycles could not be fetched; ``error`` ``"store_unreachable"``: the
    store could not be read, never reported as an empty adopt (audit STORE-09).
    ``settings`` is the bundle's shared settings, ``settings_applied`` how many
    of them were written (only with ``include_settings``)."""
    profiles_adopted: int
    cycles_imported: int
    cycles_skipped: int
    phases_applied: int
    settings: dict
    settings_applied: int
    cancelled: bool
    partial: bool
    failed_profiles: int
    error: str


class GetShareableCyclesResponse(TypedDict, total=False):
    """Recorded/golden reference cycles eligible to share (share-device tree source)
    plus the programs that carry a local phase map."""
    items: list
    phase_programs: list
    all_programs: list


class GetSetupStatusResponse(TypedDict, total=False):
    """Current adoption phase for the setup guidance card."""
    phase: str
    message_key: str
    message_params: dict
    cta_label_key: str
    cta_action: str
    secondary_label_key: str | None
    secondary_action: str | None
    skippable: bool
    dismissible: bool
    step_key: str | None


class BlueprintInput(TypedDict):
    """One blueprint input; ``selector`` is the selector type name (``number``...)."""

    key: str
    name: str
    description: str
    selector: str | None
    has_default: bool


class _BlueprintItemBase(TypedDict):
    id: str
    name: str
    description: str
    author: str
    icon: str
    device_types: list[str]
    min_version: str
    compatible: bool
    tags: list[str]
    source_url: str
    path: str
    yaml: str
    one_click: bool
    inputs: list[BlueprintInput]


class BlueprintItem(_BlueprintItemBase, total=False):
    """A template from the automation library (#478), a Home Assistant blueprint.

    ``path`` is where HA's ``blueprint/save`` puts it (under
    ``blueprints/automation/``); ``one_click`` is true when every input but
    ``washdata_device`` has a default, so the automation can be saved with only
    the device filled in. ``compatible`` is false when the template needs a newer
    WashData than this one. ``icon`` is one of the panel's template icons or empty.
    ``installed`` (administrators only, item 545): ``same`` when HA's copy at
    ``path`` is exactly what saving ``yaml`` would store, ``different`` for any
    other copy, ``none`` for no copy; left out when it could not be judged.
    """

    installed: str


class _BlueprintsListBase(TypedDict):
    blueprints: list[BlueprintItem]


class BlueprintsListResponse(_BlueprintsListBase, total=False):
    """The automation template library. ``disabled``: online features are off, so
    nothing was downloaded. ``error`` (``unreachable``): the download failed;
    ``blueprints`` then holds the last good list, if any."""

    disabled: bool
    error: str


WS_RESPONSE_TYPES: dict[str, type] = {
    "get_devices": GetDevicesResponse,
    "get_device_cycles": GetDeviceCyclesResponse,
    "get_options": GetOptionsResponse,
    "set_options": SuccessResponse,
    "get_settings_changelog": GetSettingsChangelogResponse,
    "get_setup_status": GetSetupStatusResponse,
    "get_profiles": GetProfilesResponse,
    "create_profile": CreateProfileResponse,
    "rename_profile": SuccessResponse,
    "delete_profile": SuccessResponse,
    "get_profile_groups": GetProfileGroupsResponse,
    "save_profile_group": SuccessResponse,
    "rename_profile_group": SuccessResponse,
    "delete_profile_group": SuccessResponse,
    "rebuild_envelopes": StartTaskResponse,
    "get_profile_phases": GetProfilePhasesResponse,
    "set_profile_phases": SuccessResponse,
    "get_maintenance_log": GetMaintenanceLogResponse,
    "add_maintenance_event": AddMaintenanceEventResponse,
    "delete_maintenance_event": SuccessResponse,
    "add_maintenance_task": MaintenanceTaskResponse,
    "update_maintenance_task": MaintenanceTaskResponse,
    "set_maintenance_programs": SetMaintenanceProgramsResponse,
    "delete_maintenance_task": SuccessResponse,
    "set_lifetime_cycle_count": SetLifetimeCycleCountResponse,
    "label_cycle": SuccessResponse,
    "delete_cycle": SuccessResponse,
    "auto_label_cycles": StartTaskResponse,
    "get_phase_catalog": GetPhaseCatalogResponse,
    "create_phase": SuccessResponse,
    "update_phase": SuccessResponse,
    "delete_phase": SuccessResponse,
    "get_recording_state": GetRecordingStateResponse,
    "start_recording": SuccessResponse,
    "stop_recording": SuccessResponse,
    "process_recording": SuccessResponse,
    "discard_recording": SuccessResponse,
    "get_feedbacks": GetFeedbacksResponse,
    "resolve_feedback": SuccessResponse,
    "dismiss_all_feedbacks": DismissAllFeedbacksResponse,
    "get_diagnostics": GetDiagnosticsResponse,
    "reprocess_history": StartTaskResponse,
    "clear_debug_data": ClearDebugDataResponse,
    "wipe_history": SuccessResponse,
    "export_config": ExportConfigResponse,
    "import_config": ImportConfigResponse,
    "get_export_inventory": GetExportInventoryResponse,
    "analyze_import": AnalyzeImportResponse,
    "export_config_selective": ExportConfigResponse,
    "import_config_selective": ImportConfigSelectiveResponse,
    "undo_import": UndoImportResponse,
    "get_constants": GetConstantsResponse,
    "get_suggestions": GetSuggestionsResponse,
    "apply_suggestions": ApplySuggestionsResponse,
    "clear_suggestions": SuccessResponse,
    "set_suggestion_lock": SetSuggestionLockResponse,
    "run_suggestion_analysis": RunSuggestionAnalysisResponse,
    "get_cycle_power_data": GetCyclePowerDataResponse,
    "get_cycle_context": GetCycleContextResponse,
    "trim_cycle": StartTaskResponse,
    "analyze_split": AnalyzeSplitResponse,
    "apply_split": StartTaskResponse,
    "apply_merge": StartTaskResponse,
    "get_profile_envelope": GetProfileEnvelopeResponse,
    "get_profile_cycles": GetProfileCyclesResponse,
    "get_panel_config": GetPanelConfigResponse,
    "set_panel_config": SuccessResponse,
    "set_user_prefs": SuccessResponse,
    "get_match_debug": GetMatchDebugResponse,
    "set_program": SuccessResponse,
    "get_power_history": GetPowerHistoryResponse,
    "get_logs": GetLogsResponse,
    "get_ml_comparison": GetMlComparisonResponse,
    "get_ml_training_status": GetMlTrainingStatusResponse,
    "trigger_ml_training": StartTaskResponse,
    "revert_ml_models": SuccessResponse,
    "set_ml_review": SuccessResponse,
    "pause_cycle": OkResponse,
    "resume_cycle": OkResponse,
    "terminate_cycle": TerminateCycleResponse,
    "cancel_cycle": CancelCycleResponse,
    "mark_unloaded": MarkUnloadedResponse,
    "get_playground_settings": GetPlaygroundSettingsResponse,
    "save_playground_preset": PlaygroundPresetsResponse,
    "delete_playground_preset": PlaygroundPresetsResponse,
    "subscribe_tasks": SubscribeTasksResponse,
    "cancel_task": CancelTaskResponse,
    "get_task_result": TaskSnapshot,
    "start_playground_history": StartTaskResponse,
    "start_playground_sweep": StartTaskResponse,
    "start_playground_cycle_detail": StartTaskResponse,
    "history_import_begin": HistoryImportBeginResponse,
    "history_import_chunk": HistoryImportChunkResponse,
    "history_import_recorder": HistoryImportRecorderResponse,
    "start_history_import_scan": StartTaskResponse,
    "apply_history_import": StartTaskResponse,
    "store_status": StoreStatusResponse,
    "store_connect": StoreSimpleResponse,
    "store_disconnect": StoreSimpleResponse,
    "store_search_devices": StoreItemsResponse,
    "store_get_profiles": StoreItemsResponse,
    "store_get_cycles": StoreItemsResponse,
    "store_confirm_device": StoreConfirmResponse,
    "store_rate_device": StoreOnlineResponse,
    "store_import_cycle": StoreImportResponse,
    "store_upload_cycle": StoreDeviceTaskResponse,
    "store_list_brands": StoreItemsResponse,
    "store_set_online": StoreOnlineResponse,
    "store_set_prefs": StorePrefsResponse,
    "store_get_device_profiles": StoreDeviceProfilesResponse,
    "store_get_catalog_entry": StoreCatalogEntryResponse,
    "store_refresh_catalog": StoreRefreshCatalogResponse,
    "store_upload_device": StoreDeviceTaskResponse,
    "store_download_device": StoreDeviceTaskResponse,
    "get_shareable_cycles": GetShareableCyclesResponse,
    "blueprints/list": BlueprintsListResponse,
}

#: Map a task-registry ``kind`` -> the TypedDict of its finished ``result``
#: (``TaskSnapshot.result`` from ``get_task_result`` / ``subscribe_tasks``). Only
#: kinds whose result the panel reads by key are listed; the rest stay ``Any``.
WS_TASK_RESULT_TYPES: dict[str, type] = {
    "store_download": StoreDownloadDeviceResponse,
    "store_upload": StoreUploadDeviceResponse,
    "store_upload_cycle": StoreUploadResponse,
}

#: Commands whose response splats an upstream summary dict and therefore has an
#: open-ended top-level key set. The debug validator still checks required keys
#: for these but does not flag extra keys.
WS_OPEN_RESPONSES: frozenset[str] = frozenset({
    "run_suggestion_analysis",
    # Task snapshot splats a variant key set (result present only when finished).
    "get_task_result",
})


# ─── Request-parameter contract ────────────────────────────────────────────────

def _p(name: str, type_: str, required: bool = True, **extra: Any) -> dict[str, Any]:
    """Build one request-parameter descriptor.

    ``type_`` is a small vocabulary of type names mirroring the voluptuous
    schema: ``str``, ``int``, ``float``, ``bool``, ``dict``, ``list``,
    ``list[str]``, ``list[float]``, and the nullable ``str|null`` / ``float|null``.
    ``extra`` may carry an ``enum`` list of allowed string values.
    """
    param: dict[str, Any] = {"name": name, "required": required, "type": type_}
    param.update(extra)
    return param


# entry_id is required by nearly every command; a tiny helper keeps it terse.
def _entry() -> dict[str, Any]:
    return _p("entry_id", "str", True)


#: Map ``<command>`` -> ``{"params": [<param descriptor>, ...]}``. Hand-maintained
#: to mirror the voluptuous ``@websocket_command`` schemas in :mod:`ws_api`
#: (the implicit ``type`` discriminator is omitted). This is the source of truth
#: ``devtools/generate_ws_types.py`` reads to emit TS types + Markdown docs.
WS_COMMANDS: dict[str, dict] = {
    "get_devices": {"params": []},
    "get_device_cycles": {"params": [
        _entry(),
        _p("limit", "int", False),
        _p("offset", "int", False),
        _p("imported_offset", "int", False),
    ]},
    "get_options": {"params": [_entry()]},
    "set_options": {"params": [_entry(), _p("options", "dict")]},
    "get_settings_changelog": {"params": [_entry()]},
    "get_setup_status": {"params": [_entry()]},
    "get_profiles": {"params": [_entry()]},
    "create_profile": {"params": [
        _entry(),
        _p("name", "str"),
        _p("reference_cycle", "str|null", False),
        _p("manual_duration_min", "float|null", False),
    ]},
    "rename_profile": {"params": [
        _entry(),
        _p("profile_name", "str"),
        _p("new_name", "str"),
        _p("manual_duration_min", "float|null", False),
    ]},
    "delete_profile": {"params": [
        _entry(),
        _p("profile_name", "str"),
        _p("unlabel_cycles", "bool", False),
    ]},
    "get_profile_groups": {"params": [_entry()]},
    "save_profile_group": {"params": [
        _entry(),
        _p("name", "str"),
        _p("members", "list[str]"),
    ]},
    "rename_profile_group": {"params": [
        _entry(),
        _p("name", "str"),
        _p("new_name", "str"),
    ]},
    "delete_profile_group": {"params": [_entry(), _p("name", "str")]},
    "rebuild_envelopes": {"params": [_entry()]},
    "get_profile_phases": {"params": [_entry(), _p("profile_name", "str")]},
    "set_profile_phases": {"params": [
        _entry(),
        _p("profile_name", "str"),
        _p("phases", "list"),
    ]},
    "get_maintenance_log": {"params": [_entry()]},
    "add_maintenance_event": {"params": [
        _entry(),
        _p("event_type", "str"),
        _p("date", "str|null", False),
        _p("notes", "str", False),
    ]},
    "delete_maintenance_event": {"params": [_entry(), _p("event_id", "str")]},
    "add_maintenance_task": {"params": [
        _entry(),
        _p("name", "str"),
        _p("cycles", "int", False),
        _p("days", "int", False),
    ]},
    "update_maintenance_task": {"params": [
        _entry(),
        _p("task_id", "str"),
        _p("name", "str", False),
        _p("cycles", "int", False),
        _p("days", "int", False),
    ]},
    "delete_maintenance_task": {"params": [_entry(), _p("task_id", "str")]},
    "set_maintenance_programs": {"params": [
        _entry(), _p("task_id", "str"), _p("programs", "list[str]"),
    ]},
    "set_lifetime_cycle_count": {"params": [_entry(), _p("count", "int")]},
    "label_cycle": {"params": [
        _entry(),
        _p("cycle_id", "str"),
        _p("profile_name", "str|null", False),
        _p("new_profile_name", "str|null", False),
    ]},
    "delete_cycle": {"params": [_entry(), _p("cycle_id", "str")]},
    "auto_label_cycles": {"params": [
        _entry(),
        _p("confidence_threshold", "float", False),
    ]},
    "get_phase_catalog": {"params": [_entry(), _p("device_type", "str|null", False)]},
    "create_phase": {"params": [
        _entry(),
        _p("device_type", "str", False),
        _p("name", "str"),
        _p("description", "str", False),
    ]},
    "update_phase": {"params": [
        _entry(),
        _p("phase_id", "str"),
        _p("new_name", "str"),
        _p("description", "str", False),
    ]},
    "delete_phase": {"params": [_entry(), _p("phase_id", "str")]},
    "get_recording_state": {"params": [_entry()]},
    "start_recording": {"params": [_entry()]},
    "stop_recording": {"params": [_entry()]},
    "process_recording": {"params": [
        _entry(),
        _p("profile_name", "str"),
        _p("save_mode", "str", enum=["new_profile", "existing_profile"]),
        _p("head_trim", "float", False),
        _p("tail_trim", "float", False),
    ]},
    "discard_recording": {"params": [_entry()]},
    "get_feedbacks": {"params": [_entry()]},
    "resolve_feedback": {"params": [
        _entry(),
        _p("cycle_id", "str"),
        _p("action", "str", enum=["confirm", "correct", "ignore", "delete"]),
        _p("corrected_profile", "str|null", False),
        _p("corrected_duration_min", "float|null", False),
    ]},
    "dismiss_all_feedbacks": {"params": [_entry()]},
    "get_diagnostics": {"params": [_entry()]},
    "reprocess_history": {"params": [_entry()]},
    "clear_debug_data": {"params": [_entry()]},
    "wipe_history": {"params": [_entry()]},
    "export_config": {"params": [_entry()]},
    "import_config": {"params": [_entry(), _p("json_data", "str")]},
    "get_export_inventory": {"params": [_entry()]},
    "analyze_import": {"params": [_entry(), _p("json_data", "str")]},
    "export_config_selective": {"params": [_entry(), _p("selection", "dict")]},
    "import_config_selective": {"params": [
        _entry(),
        _p("json_data", "str"),
        _p("selection", "dict"),
        _p("mode", "str", False, enum=["merge", "replace"]),
        _p("conflict_resolutions", "dict", False),
        _p("cycle_destination", "str", False, enum=["reference", "real_history"]),
        _p("apply_settings", "bool", False),
    ]},
    "undo_import": {"params": [_entry()]},
    "get_constants": {"params": []},
    "get_suggestions": {"params": [_entry()]},
    "apply_suggestions": {"params": [
        _entry(), _p("keys", "list[str]"), _p("values", "dict", False),
    ]},
    "clear_suggestions": {"params": [_entry()]},
    "set_suggestion_lock": {"params": [_entry(), _p("key", "str"), _p("locked", "bool")]},
    "run_suggestion_analysis": {"params": [_entry()]},
    "get_cycle_power_data": {"params": [_entry(), _p("cycle_id", "str")]},
    "get_cycle_context": {"params": [
        _entry(),
        _p("cycle_id", "str"),
        _p("before_s", "float", False),
        _p("after_s", "float", False),
    ]},
    "trim_cycle": {"params": [
        _entry(),
        _p("cycle_id", "str"),
        _p("start_s", "float"),
        _p("end_s", "float"),
    ]},
    "analyze_split": {"params": [
        _entry(),
        _p("cycle_id", "str"),
        _p("gap_seconds", "int", False),
    ]},
    "apply_split": {"params": [
        _entry(),
        _p("cycle_id", "str"),
        _p("split_offsets", "list[float]"),
        _p("segment_profiles", "list", False),
    ]},
    "apply_merge": {"params": [
        _entry(),
        _p("cycle_ids", "list[str]"),
        _p("target_profile", "str|null", False),
        _p("new_profile_name", "str|null", False),
    ]},
    "get_profile_envelope": {"params": [_entry(), _p("profile_name", "str")]},
    "get_profile_cycles": {"params": [
        _entry(),
        _p("profile_name", "str"),
        _p("limit", "int", False),
    ]},
    "get_panel_config": {"params": []},
    "set_panel_config": {"params": [
        _p("panel", "dict", False),
        _p("rbac", "dict", False),
    ]},
    "set_user_prefs": {"params": [_p("prefs", "dict")]},
    "get_match_debug": {"params": [_entry()]},
    "set_program": {"params": [_entry(), _p("program", "str|null")]},
    "get_power_history": {"params": [_entry(), _p("with_raw", "bool", False)]},
    "get_logs": {"params": [
        _p("level", "str|null", False),
        _p("limit", "int", False),
    ]},
    "get_ml_comparison": {"params": [_entry()]},
    "get_ml_training_status": {"params": [_entry()]},
    "trigger_ml_training": {"params": [_entry()]},
    "revert_ml_models": {"params": [_entry()]},
    "set_ml_review": {"params": [
        _entry(),
        _p("cycle_id", "str"),
        _p("quality", "str", False, enum=["", "bad", "good", "unusable"]),
        _p("golden", "bool", False),
        _p("tags", "list[str]", False),
        _p("notes", "str", False),
    ]},
    "pause_cycle": {"params": [_entry()]},
    "resume_cycle": {"params": [_entry()]},
    "terminate_cycle": {"params": [_entry(), _p("cycle_token", "str|null", False)]},
    "cancel_cycle": {"params": [_entry(), _p("cycle_token", "str|null", False)]},
    "mark_unloaded": {"params": [_entry(), _p("episode", "int|null", False)]},
    "get_playground_settings": {"params": [
        _entry(),
        _p("include_suggestions", "bool", False),
    ]},
    "save_playground_preset": {"params": [
        _entry(),
        _p("name", "str"),
        _p("values", "dict"),
    ]},
    "delete_playground_preset": {"params": [_entry(), _p("name", "str")]},
    "subscribe_tasks": {"params": [_p("entry_id", "str|null", False)]},
    "cancel_task": {"params": [_p("task_id", "str")]},
    "get_task_result": {"params": [_p("task_id", "str")]},
    "start_playground_history": {"params": [
        _entry(),
        _p("cycle_ids", "list[str]", False),
        _p("settings_override", "dict", False),
        _p("count", "int", False),
    ]},
    "start_playground_sweep": {"params": [
        _entry(),
        _p("param", "str"),
        _p("values", "list[float]"),
        _p("objective", "str"),
        _p("cycle_ids", "list[str]", False),
        _p("count", "int", False),
    ]},
    "start_playground_cycle_detail": {"params": [
        _entry(),
        _p("cycle_id", "str"),
        _p("settings_override", "dict", False),
    ]},
    "history_import_begin": {"params": [_entry()]},
    "history_import_chunk": {"params": [
        _entry(),
        _p("token", "str"),
        _p("seq", "int"),
        _p("text", "str"),
    ]},
    "history_import_recorder": {"params": [
        _entry(),
        # Either bound: `start_date` (an ISO local calendar day, what the panel's date
        # picker sends) wins over the legacy `days` count when both are present.
        _p("start_date", "str|null", False),
        _p("days", "int", False),
    ]},
    "start_history_import_scan": {"params": [_entry(), _p("token", "str")]},
    "apply_history_import": {"params": [
        _entry(),
        _p("scan_task_id", "str"),
        _p("accept", "list"),
    ]},
    # Community store (online features)
    "store_status": {"params": [_entry()]},
    "store_connect": {"params": [
        _entry(), _p("refresh_token", "str"), _p("uid", "str"), _p("name", "str|null", False),
    ]},
    "store_disconnect": {"params": [_entry()]},
    "store_search_devices": {"params": [
        _entry(), _p("query", "str|null", False), _p("appliance_type", "str|null", False),
        _p("model_query", "str|null", False), _p("include_pending", "bool", False),
    ]},
    "store_list_brands": {"params": [
        _entry(), _p("query", "str|null", False), _p("include_pending", "bool", False),
    ]},
    "store_get_profiles": {"params": [_entry(), _p("device_id", "str")]},
    "store_get_cycles": {"params": [_entry(), _p("profile_id", "str")]},
    "store_confirm_device": {"params": [_entry(), _p("device_id", "str")]},
    "store_rate_device": {"params": [_entry(), _p("device_id", "str"), _p("rating", "int")]},
    "store_get_device_profiles": {"params": [_entry(), _p("brand", "str"), _p("model", "str"), _p("appliance_type", "str")]},
    "store_get_catalog_entry": {"params": [_entry(), _p("brand", "str"), _p("model", "str"), _p("appliance_type", "str")]},
    "store_refresh_catalog": {"params": [_entry()]},
    "store_set_online": {"params": [_entry(), _p("enabled", "bool")]},
    "store_set_prefs": {"params": [_entry(), _p("prefs", "dict")]},
    "store_import_cycle": {"params": [
        _entry(), _p("cycle_id", "str"),
        _p("target_profile", "str|null", False), _p("new_profile_name", "str|null", False),
    ]},
    "store_upload_cycle": {"params": [
        _entry(), _p("local_cycle_id", "str"), _p("program", "str"), _p("description", "str|null", False),
    ]},
    "store_upload_device": {"params": [_entry(), _p("items", "list"), _p("include_phases", "list", False), _p("include_settings", "bool", False)]},
    "store_download_device": {"params": [_entry(), _p("device_id", "str"), _p("include_settings", "bool", False)]},
    "get_shareable_cycles": {"params": [_entry()]},
    "blueprints/list": {"params": [_p("refresh", "bool", False)]},
}


#: The domain prefix every command name carries on the wire.
WS_PREFIX = "ha_washdata"


def full_command_name(command: str) -> str:
    """``"get_devices"`` -> ``"ha_washdata/get_devices"``."""
    return f"{WS_PREFIX}/{command}"


__all__ = [
    "WS_COMMANDS",
    "WS_RESPONSE_TYPES",
    "WS_TASK_RESULT_TYPES",
    "WS_OPEN_RESPONSES",
    "WS_PREFIX",
    "full_command_name",
]
