# WashData WebSocket API

<!-- AUTO-GENERATED - do not edit; run devtools/generate_ws_types.py -->

This document is generated from `custom_components/ha_washdata/ws_schema.py`. Every command is prefixed with `ha_washdata/` on the wire. Do not edit by hand - run `python3 devtools/generate_ws_types.py`.

**117 commands.**

| Command | Request params | Response type |
| --- | --- | --- |
| `get_devices` | - | `GetDevicesResponse` |
| `get_device_cycles` | entry_id, limit?, offset?, imported_offset? | `GetDeviceCyclesResponse` |
| `get_options` | entry_id | `GetOptionsResponse` |
| `set_options` | entry_id, options | `SuccessResponse` |
| `get_settings_changelog` | entry_id | `GetSettingsChangelogResponse` |
| `get_setup_status` | entry_id | `GetSetupStatusResponse` |
| `get_profiles` | entry_id | `GetProfilesResponse` |
| `create_profile` | entry_id, name, reference_cycle?, manual_duration_min? | `CreateProfileResponse` |
| `rename_profile` | entry_id, profile_name, new_name, manual_duration_min? | `SuccessResponse` |
| `delete_profile` | entry_id, profile_name, unlabel_cycles? | `SuccessResponse` |
| `get_profile_groups` | entry_id | `GetProfileGroupsResponse` |
| `save_profile_group` | entry_id, name, members | `SuccessResponse` |
| `rename_profile_group` | entry_id, name, new_name | `SuccessResponse` |
| `delete_profile_group` | entry_id, name | `SuccessResponse` |
| `rebuild_envelopes` | entry_id | `StartTaskResponse` |
| `get_profile_phases` | entry_id, profile_name | `GetProfilePhasesResponse` |
| `set_profile_phases` | entry_id, profile_name, phases | `SuccessResponse` |
| `get_maintenance_log` | entry_id | `GetMaintenanceLogResponse` |
| `add_maintenance_event` | entry_id, event_type, date?, notes? | `AddMaintenanceEventResponse` |
| `delete_maintenance_event` | entry_id, event_id | `SuccessResponse` |
| `add_maintenance_task` | entry_id, name, cycles?, days? | `MaintenanceTaskResponse` |
| `update_maintenance_task` | entry_id, task_id, name?, cycles?, days? | `MaintenanceTaskResponse` |
| `delete_maintenance_task` | entry_id, task_id | `SuccessResponse` |
| `set_maintenance_programs` | entry_id, task_id, programs | `SetMaintenanceProgramsResponse` |
| `set_lifetime_cycle_count` | entry_id, count | `SetLifetimeCycleCountResponse` |
| `label_cycle` | entry_id, cycle_id, profile_name?, new_profile_name? | `SuccessResponse` |
| `delete_cycle` | entry_id, cycle_id | `SuccessResponse` |
| `auto_label_cycles` | entry_id, confidence_threshold? | `StartTaskResponse` |
| `get_phase_catalog` | entry_id, device_type? | `GetPhaseCatalogResponse` |
| `create_phase` | entry_id, device_type?, name, description? | `SuccessResponse` |
| `update_phase` | entry_id, phase_id, new_name, description? | `SuccessResponse` |
| `delete_phase` | entry_id, phase_id | `SuccessResponse` |
| `get_recording_state` | entry_id | `GetRecordingStateResponse` |
| `start_recording` | entry_id | `SuccessResponse` |
| `stop_recording` | entry_id | `SuccessResponse` |
| `process_recording` | entry_id, profile_name, save_mode, head_trim?, tail_trim? | `SuccessResponse` |
| `discard_recording` | entry_id | `SuccessResponse` |
| `get_feedbacks` | entry_id | `GetFeedbacksResponse` |
| `resolve_feedback` | entry_id, cycle_id, action, corrected_profile?, corrected_duration_min? | `SuccessResponse` |
| `dismiss_all_feedbacks` | entry_id | `DismissAllFeedbacksResponse` |
| `get_diagnostics` | entry_id | `GetDiagnosticsResponse` |
| `reprocess_history` | entry_id | `StartTaskResponse` |
| `clear_debug_data` | entry_id | `ClearDebugDataResponse` |
| `wipe_history` | entry_id | `SuccessResponse` |
| `export_config` | entry_id | `ExportConfigResponse` |
| `import_config` | entry_id, json_data | `ImportConfigResponse` |
| `get_export_inventory` | entry_id | `GetExportInventoryResponse` |
| `analyze_import` | entry_id, json_data | `AnalyzeImportResponse` |
| `export_config_selective` | entry_id, selection | `ExportConfigResponse` |
| `import_config_selective` | entry_id, json_data, selection, mode?, conflict_resolutions?, cycle_destination?, apply_settings? | `ImportConfigSelectiveResponse` |
| `undo_import` | entry_id | `UndoImportResponse` |
| `get_constants` | - | `GetConstantsResponse` |
| `get_suggestions` | entry_id | `GetSuggestionsResponse` |
| `apply_suggestions` | entry_id, keys, values? | `ApplySuggestionsResponse` |
| `clear_suggestions` | entry_id | `SuccessResponse` |
| `set_suggestion_lock` | entry_id, key, locked | `SetSuggestionLockResponse` |
| `run_suggestion_analysis` | entry_id | `RunSuggestionAnalysisResponse` |
| `get_cycle_power_data` | entry_id, cycle_id | `GetCyclePowerDataResponse` |
| `get_cycle_context` | entry_id, cycle_id, before_s?, after_s? | `GetCycleContextResponse` |
| `trim_cycle` | entry_id, cycle_id, start_s, end_s | `StartTaskResponse` |
| `analyze_split` | entry_id, cycle_id, gap_seconds? | `AnalyzeSplitResponse` |
| `apply_split` | entry_id, cycle_id, split_offsets, segment_profiles? | `StartTaskResponse` |
| `apply_merge` | entry_id, cycle_ids, target_profile?, new_profile_name? | `StartTaskResponse` |
| `get_profile_envelope` | entry_id, profile_name | `GetProfileEnvelopeResponse` |
| `get_profile_cycles` | entry_id, profile_name, limit? | `GetProfileCyclesResponse` |
| `get_panel_config` | - | `GetPanelConfigResponse` |
| `set_panel_config` | panel?, rbac? | `SuccessResponse` |
| `set_user_prefs` | prefs | `SuccessResponse` |
| `get_match_debug` | entry_id | `GetMatchDebugResponse` |
| `set_program` | entry_id, program | `SuccessResponse` |
| `get_power_history` | entry_id, with_raw? | `GetPowerHistoryResponse` |
| `get_logs` | level?, limit? | `GetLogsResponse` |
| `get_ml_comparison` | entry_id | `GetMlComparisonResponse` |
| `get_ml_training_status` | entry_id | `GetMlTrainingStatusResponse` |
| `trigger_ml_training` | entry_id | `StartTaskResponse` |
| `revert_ml_models` | entry_id | `SuccessResponse` |
| `set_ml_review` | entry_id, cycle_id, quality?, golden?, tags?, notes? | `SuccessResponse` |
| `set_cycle_program_options` | entry_id, cycle_id, options | `SetCycleProgramOptionsResponse` |
| `pause_cycle` | entry_id | `OkResponse` |
| `resume_cycle` | entry_id | `OkResponse` |
| `terminate_cycle` | entry_id, cycle_token? | `TerminateCycleResponse` |
| `cancel_cycle` | entry_id, cycle_token? | `CancelCycleResponse` |
| `mark_unloaded` | entry_id | `OkResponse` |
| `get_playground_settings` | entry_id, include_suggestions? | `GetPlaygroundSettingsResponse` |
| `save_playground_preset` | entry_id, name, values | `PlaygroundPresetsResponse` |
| `delete_playground_preset` | entry_id, name | `PlaygroundPresetsResponse` |
| `subscribe_tasks` | entry_id? | `SubscribeTasksResponse` |
| `cancel_task` | task_id | `CancelTaskResponse` |
| `get_task_result` | task_id | `TaskSnapshot` |
| `start_playground_history` | entry_id, cycle_ids?, settings_override?, count? | `StartTaskResponse` |
| `start_playground_sweep` | entry_id, param, values, objective, cycle_ids?, count? | `StartTaskResponse` |
| `start_playground_cycle_detail` | entry_id, cycle_id, settings_override? | `StartTaskResponse` |
| `history_import_begin` | entry_id | `HistoryImportBeginResponse` |
| `history_import_chunk` | entry_id, token, seq, text | `HistoryImportChunkResponse` |
| `history_import_recorder` | entry_id, start_date?, days? | `HistoryImportRecorderResponse` |
| `start_history_import_scan` | entry_id, token | `StartTaskResponse` |
| `apply_history_import` | entry_id, scan_task_id, accept | `StartTaskResponse` |
| `store_status` | entry_id | `StoreStatusResponse` |
| `store_connect` | entry_id, refresh_token, uid, name? | `StoreSimpleResponse` |
| `store_disconnect` | entry_id | `StoreSimpleResponse` |
| `store_search_devices` | entry_id, query?, appliance_type?, model_query?, include_pending? | `StoreItemsResponse` |
| `store_list_brands` | entry_id, query?, include_pending? | `StoreItemsResponse` |
| `store_get_profiles` | entry_id, device_id | `StoreItemsResponse` |
| `store_get_cycles` | entry_id, profile_id | `StoreItemsResponse` |
| `store_confirm_device` | entry_id, device_id | `StoreConfirmResponse` |
| `store_rate_device` | entry_id, device_id, rating | `StoreOnlineResponse` |
| `store_get_device_profiles` | entry_id, brand, model, appliance_type | `StoreDeviceProfilesResponse` |
| `store_get_catalog_entry` | entry_id, brand, model, appliance_type | `StoreCatalogEntryResponse` |
| `store_refresh_catalog` | entry_id | `StoreRefreshCatalogResponse` |
| `store_set_online` | entry_id, enabled | `StoreOnlineResponse` |
| `store_set_prefs` | entry_id, prefs | `StorePrefsResponse` |
| `store_import_cycle` | entry_id, cycle_id, target_profile?, new_profile_name? | `StoreImportResponse` |
| `store_upload_cycle` | entry_id, local_cycle_id, program, description? | `StoreDeviceTaskResponse` |
| `store_upload_device` | entry_id, items, include_phases?, include_settings? | `StoreDeviceTaskResponse` |
| `store_download_device` | entry_id, device_id, include_settings? | `StoreDeviceTaskResponse` |
| `get_shareable_cycles` | entry_id | `GetShareableCyclesResponse` |
| `blueprints/list` | refresh? | `BlueprintsListResponse` |

## `ha_washdata/get_devices`

**Request parameters**

_None._

**Response** (`GetDevicesResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `devices` | yes | list[DeviceInfo] |

## `ha_washdata/get_device_cycles`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `limit` | no | int |
| `offset` | no | int |
| `imported_offset` | no | int |

**Response** (`GetDeviceCyclesResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycles` | yes | list[dict[str, any]] |
| `reference_cycles` | yes | list[dict[str, any]] |
| `backfill_cycles` | yes | list[dict[str, any]] |
| `total` | yes | number |
| `has_more` | yes | bool |
| `imported_total` | yes | number |
| `imported_has_more` | yes | bool |

## `ha_washdata/get_options`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetOptionsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `options` | yes | dict[str, any] |
| `defaults` | yes | dict[str, any] |

## `ha_washdata/set_options`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `options` | yes | dict |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/get_settings_changelog`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetSettingsChangelogResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `changelog` | yes | list[dict[str, any]] |
| `sources` | yes | dict[str, any] |

## `ha_washdata/get_setup_status`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetSetupStatusResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `phase` | no | str |
| `message_key` | no | str |
| `message_params` | no | dict |
| `cta_label_key` | no | str |
| `cta_action` | no | str |
| `secondary_label_key` | no | str \| null |
| `secondary_action` | no | str \| null |
| `skippable` | no | bool |
| `dismissible` | no | bool |
| `step_key` | no | str \| null |

## `ha_washdata/get_profiles`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetProfilesResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `profiles` | yes | list[dict[str, any]] |
| `profile_health` | yes | dict[str, any] |
| `profile_trends` | yes | dict[str, any] |
| `coverage_gaps` | yes | dict[str, any] |
| `profile_advisories` | yes | list[dict[str, any]] |
| `profile_terminal` | yes | dict[str, any] |
| `profile_matcher_counts` | yes | dict[str, number] |

## `ha_washdata/create_profile`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `name` | yes | str |
| `reference_cycle` | no | str\|null |
| `manual_duration_min` | no | float\|null |

**Response** (`CreateProfileResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `name` | yes | str |

## `ha_washdata/rename_profile`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `profile_name` | yes | str |
| `new_name` | yes | str |
| `manual_duration_min` | no | float\|null |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/delete_profile`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `profile_name` | yes | str |
| `unlabel_cycles` | no | bool |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/get_profile_groups`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetProfileGroupsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `groups` | yes | list[ProfileGroupInfo] |
| `min_cohesion` | yes | number |

## `ha_washdata/save_profile_group`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `name` | yes | str |
| `members` | yes | list[str] |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/rename_profile_group`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `name` | yes | str |
| `new_name` | yes | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/delete_profile_group`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `name` | yes | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/rebuild_envelopes`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`StartTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | yes | str |

## `ha_washdata/get_profile_phases`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `profile_name` | yes | str |

**Response** (`GetProfilePhasesResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `phases` | yes | list[dict[str, any]] |

## `ha_washdata/set_profile_phases`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `profile_name` | yes | str |
| `phases` | yes | list |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/get_maintenance_log`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetMaintenanceLogResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `log` | yes | list[dict[str, any]] |
| `due` | yes | list[str] |
| `event_types` | yes | list[str] |
| `reminders` | yes | dict[str, number] |
| `cycles_since` | yes | dict[str, number] |
| `custom_tasks` | yes | list[MaintenanceTask] |
| `status` | yes | list[MaintenanceStatusRow] |
| `programs_available` | yes | list[str] |
| `programs` | yes | dict[str, list[str]] |
| `lifetime_cycle_count` | yes | number |
| `usage` | yes | dict[str, UsageWindow] |
| `limits` | yes | MaintenanceLimits |

## `ha_washdata/add_maintenance_event`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `event_type` | yes | str |
| `date` | no | str\|null |
| `notes` | no | str |

**Response** (`AddMaintenanceEventResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `event` | yes | dict[str, any] |

## `ha_washdata/delete_maintenance_event`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `event_id` | yes | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/add_maintenance_task`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `name` | yes | str |
| `cycles` | no | int |
| `days` | no | int |

**Response** (`MaintenanceTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `task` | yes | MaintenanceTask |

## `ha_washdata/update_maintenance_task`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `task_id` | yes | str |
| `name` | no | str |
| `cycles` | no | int |
| `days` | no | int |

**Response** (`MaintenanceTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `task` | yes | MaintenanceTask |

## `ha_washdata/delete_maintenance_task`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `task_id` | yes | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/set_maintenance_programs`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `task_id` | yes | str |
| `programs` | yes | list[str] |

**Response** (`SetMaintenanceProgramsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `task_id` | yes | str |
| `programs` | yes | list[str] |

## `ha_washdata/set_lifetime_cycle_count`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `count` | yes | int |

**Response** (`SetLifetimeCycleCountResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `lifetime_cycle_count` | yes | number |

## `ha_washdata/label_cycle`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_id` | yes | str |
| `profile_name` | no | str\|null |
| `new_profile_name` | no | str\|null |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/delete_cycle`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_id` | yes | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/auto_label_cycles`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `confidence_threshold` | no | float |

**Response** (`StartTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | yes | str |

## `ha_washdata/get_phase_catalog`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `device_type` | no | str\|null |

**Response** (`GetPhaseCatalogResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `phases` | yes | list[dict[str, any]] |
| `device_type` | yes | str \| null |

## `ha_washdata/create_phase`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `device_type` | no | str |
| `name` | yes | str |
| `description` | no | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/update_phase`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `phase_id` | yes | str |
| `new_name` | yes | str |
| `description` | no | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/delete_phase`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `phase_id` | yes | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/get_recording_state`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetRecordingStateResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `state` | yes | str |
| `duration_s` | no | number |
| `sample_count` | no | number |
| `start_time` | no | str \| null |
| `end_time` | no | str \| null |

## `ha_washdata/start_recording`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/stop_recording`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/process_recording`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `profile_name` | yes | str |
| `save_mode` | yes | str ('new_profile', 'existing_profile') |
| `head_trim` | no | float |
| `tail_trim` | no | float |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/discard_recording`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/get_feedbacks`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetFeedbacksResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `feedbacks` | yes | list[dict[str, any]] |

## `ha_washdata/resolve_feedback`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_id` | yes | str |
| `action` | yes | str ('confirm', 'correct', 'ignore', 'delete') |
| `corrected_profile` | no | str\|null |
| `corrected_duration_min` | no | float\|null |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/dismiss_all_feedbacks`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`DismissAllFeedbacksResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `dismissed` | yes | number |

## `ha_washdata/get_diagnostics`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetDiagnosticsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `stats` | yes | dict[str, any] |
| `import_undo` | yes | dict[str, any] \| null |

## `ha_washdata/reprocess_history`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`StartTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | yes | str |

## `ha_washdata/clear_debug_data`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`ClearDebugDataResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `count` | yes | number |

## `ha_washdata/wipe_history`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/export_config`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`ExportConfigResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `json_data` | yes | str |

## `ha_washdata/import_config`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `json_data` | yes | str |

**Response** (`ImportConfigResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `restore_point_saved` | yes | bool |

## `ha_washdata/get_export_inventory`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetExportInventoryResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `manifest` | yes | dict[str, any] |

## `ha_washdata/analyze_import`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `json_data` | yes | str |

**Response** (`AnalyzeImportResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `manifest` | yes | dict[str, any] |

## `ha_washdata/export_config_selective`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `selection` | yes | dict |

**Response** (`ExportConfigResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `json_data` | yes | str |

## `ha_washdata/import_config_selective`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `json_data` | yes | str |
| `selection` | yes | dict |
| `mode` | no | str ('merge', 'replace') |
| `conflict_resolutions` | no | dict |
| `cycle_destination` | no | str ('reference', 'real_history') |
| `apply_settings` | no | bool |

**Response** (`ImportConfigSelectiveResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `summary` | yes | dict[str, any] |

## `ha_washdata/undo_import`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`UndoImportResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `summary` | yes | dict[str, any] |

## `ha_washdata/get_constants`

**Request parameters**

_None._

**Response** (`GetConstantsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `version` | yes | str |
| `icon_url` | yes | str \| null |
| `device_types` | yes | list[dict[str, any]] |
| `state_colors` | yes | dict[str, any] |
| `ml_lab_enabled` | yes | bool |
| `ml_training_available` | yes | bool |
| `PROFILE_MIN_WARMUP_CYCLES` | yes | any |
| `store_online_available` | yes | bool |
| `store_online_enabled` | yes | bool |
| `store_web_origin` | yes | str |
| `store_prefs` | yes | dict[str, any] |
| `pg_match_defaults` | yes | dict[str, any] |
| `cycle_program_options` | yes | CycleProgramOptions |

## `ha_washdata/get_suggestions`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetSuggestionsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `suggestions` | yes | list[dict[str, any]] |
| `locked_suggestions` | yes | list[str] |

## `ha_washdata/apply_suggestions`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `keys` | yes | list[str] |
| `values` | no | dict |

**Response** (`ApplySuggestionsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `applied` | yes | list[str] |
| `changed` | no | list[str] |
| `suggestions` | no | list[dict[str, any]] |
| `locked_suggestions` | no | list[str] |

## `ha_washdata/clear_suggestions`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/set_suggestion_lock`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `key` | yes | str |
| `locked` | yes | bool |

**Response** (`SetSuggestionLockResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `locked_suggestions` | yes | list[str] |
| `reloaded` | no | bool |

## `ha_washdata/run_suggestion_analysis`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`RunSuggestionAnalysisResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | no | bool |
| `count` | no | number |

_Open-ended: additional top-level keys from an upstream summary may be present._

## `ha_washdata/get_cycle_power_data`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_id` | yes | str |

**Response** (`GetCyclePowerDataResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `cycle_id` | yes | str |
| `samples` | yes | list[list[number]] |
| `sample_count` | yes | number |
| `decimated` | yes | bool |
| `full_duration_s` | yes | number |
| `start_time` | no | str \| null |
| `end_time` | no | str \| null |
| `duration` | no | number \| null |
| `profile_name` | no | str \| null |
| `status` | no | str \| null |
| `energy_kwh` | no | number \| null |
| `artifacts` | no | list[dict[str, any]] |
| `restart_gaps` | no | list[any] |
| `is_reference` | no | bool |
| `labelable` | no | bool |
| `editable` | no | bool |
| `trimmable` | no | bool |
| `program_options` | no | list[str] |
| `cycle_origin` | no | str |
| `expected` | no | list[list[number]] \| null |

## `ha_washdata/get_cycle_context`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_id` | yes | str |
| `before_s` | no | float |
| `after_s` | no | float |

**Response** (`GetCycleContextResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `cycle_id` | yes | str |
| `available` | yes | bool |
| `reason` | yes | str \| null |
| `entity_id` | yes | str \| null |
| `before_s` | yes | number |
| `after_s` | yes | number |
| `trace_end_s` | yes | number |
| `after_end_s` | yes | number |
| `next_start_s` | yes | number \| null |
| `before` | yes | list[list[number \| null]] |
| `after` | yes | list[list[number \| null]] |

## `ha_washdata/trim_cycle`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_id` | yes | str |
| `start_s` | yes | float |
| `end_s` | yes | float |

**Response** (`StartTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | yes | str |

## `ha_washdata/analyze_split`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_id` | yes | str |
| `gap_seconds` | no | int |

**Response** (`AnalyzeSplitResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `segments` | yes | list[list[number]] |
| `split_offsets` | yes | list[number] |
| `samples` | yes | list[list[number]] |
| `sample_count` | yes | number |
| `decimated` | yes | bool |
| `full_duration_s` | yes | number |

## `ha_washdata/apply_split`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_id` | yes | str |
| `split_offsets` | yes | list[float] |
| `segment_profiles` | no | list |

**Response** (`StartTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | yes | str |

## `ha_washdata/apply_merge`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_ids` | yes | list[str] |
| `target_profile` | no | str\|null |
| `new_profile_name` | no | str\|null |

**Response** (`StartTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | yes | str |

## `ha_washdata/get_profile_envelope`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `profile_name` | yes | str |

**Response** (`GetProfileEnvelopeResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `envelope` | yes | ProfileEnvelope \| null |

## `ha_washdata/get_profile_cycles`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `profile_name` | yes | str |
| `limit` | no | int |

**Response** (`GetProfileCyclesResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `cycles` | yes | list[dict[str, any]] |

## `ha_washdata/get_panel_config`

**Request parameters**

_None._

**Response** (`GetPanelConfigResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `panel` | yes | dict[str, any] |
| `is_admin` | yes | bool |
| `user` | yes | dict[str, any] |
| `prefs` | yes | dict[str, any] |
| `rbac` | no | dict[str, any] |
| `users` | no | list[dict[str, any]] |

## `ha_washdata/set_panel_config`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `panel` | no | dict |
| `rbac` | no | dict |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/set_user_prefs`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `prefs` | yes | dict |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/get_match_debug`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetMatchDebugResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `confidence` | yes | number \| null |
| `ambiguous` | yes | bool |
| `candidates` | yes | list[dict[str, any]] |

## `ha_washdata/set_program`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `program` | yes | str\|null |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/get_power_history`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `with_raw` | no | bool |

**Response** (`GetPowerHistoryResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `cycle_active` | yes | bool |
| `cycle_elapsed_s` | yes | number |
| `live` | yes | list[list[number]] |
| `raw` | yes | list[list[number]] |
| `restart_gaps` | yes | list[any] |
| `cycle_start_iso` | no | str |
| `cycle_token` | no | str |

## `ha_washdata/get_logs`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `level` | no | str\|null |
| `limit` | no | int |

**Response** (`GetLogsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `logs` | yes | list[dict[str, any]] |

## `ha_washdata/get_ml_comparison`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetMlComparisonResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `enabled` | no | bool |
| `error` | no | str |
| `cycles` | no | list[dict[str, any]] |
| `cycle_count` | no | number |
| `evaluated_count` | no | number |
| `model_source` | no | dict[str, any] |
| `profile_stats` | no | dict[str, any] |

## `ha_washdata/get_ml_training_status`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetMlTrainingStatusResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `available` | yes | bool |
| `enabled` | yes | bool |
| `running` | yes | bool |
| `last_trained` | yes | str \| null |
| `cycle_count` | yes | number |
| `min_cycles` | yes | number |
| `interval_days` | yes | number |
| `hour` | yes | number |
| `on_device_models` | yes | dict[str, any] |
| `last_run` | yes | dict[str, any] |

## `ha_washdata/trigger_ml_training`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`StartTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | yes | str |

## `ha_washdata/revert_ml_models`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/set_ml_review`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_id` | yes | str |
| `quality` | no | str ('', 'bad', 'good', 'unusable') |
| `golden` | no | bool |
| `tags` | no | list[str] |
| `notes` | no | str |

**Response** (`SuccessResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |

## `ha_washdata/set_cycle_program_options`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_id` | yes | str |
| `options` | yes | list[str] |

**Response** (`SetCycleProgramOptionsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `options` | yes | list[str] |

## `ha_washdata/pause_cycle`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`OkResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `ok` | yes | bool |

## `ha_washdata/resume_cycle`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`OkResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `ok` | yes | bool |

## `ha_washdata/terminate_cycle`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_token` | no | str\|null |

**Response** (`TerminateCycleResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `ok` | yes | bool |
| `error` | no | str |
| `outcome` | no | str |

## `ha_washdata/cancel_cycle`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_token` | no | str\|null |

**Response** (`CancelCycleResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `ok` | yes | bool |
| `error` | no | str |

## `ha_washdata/mark_unloaded`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`OkResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `ok` | yes | bool |

## `ha_washdata/get_playground_settings`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `include_suggestions` | no | bool |

**Response** (`GetPlaygroundSettingsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `effective` | yes | dict[str, any] |
| `presets` | yes | list[PlaygroundPreset] |
| `publishable` | yes | list[str] |
| `preset_limit` | yes | number |
| `classic_suggestions` | yes | dict[str, any] |

## `ha_washdata/save_playground_preset`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `name` | yes | str |
| `values` | yes | dict |

**Response** (`PlaygroundPresetsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `presets` | yes | list[PlaygroundPreset] |

## `ha_washdata/delete_playground_preset`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `name` | yes | str |

**Response** (`PlaygroundPresetsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `success` | yes | bool |
| `presets` | yes | list[PlaygroundPreset] |

## `ha_washdata/subscribe_tasks`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | no | str\|null |

**Response** (`SubscribeTasksResponse`)

_Empty object._

## `ha_washdata/cancel_task`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `task_id` | yes | str |

**Response** (`CancelTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `cancelled` | yes | bool |

## `ha_washdata/get_task_result`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `task_id` | yes | str |

**Response** (`TaskSnapshot`)

| Field | Always present | Type |
| --- | --- | --- |
| `id` | no | str |
| `entry_id` | no | str |
| `kind` | no | str |
| `label` | no | str |
| `state` | no | str |
| `done` | no | number |
| `total` | no | number |
| `progress` | no | number \| null |
| `eta_s` | no | number \| null |
| `started_at` | no | number |
| `updated_at` | no | number |
| `finished_at` | no | number \| null |
| `error` | no | str \| null |
| `has_result` | no | bool |
| `result` | no | any |

_Open-ended: additional top-level keys from an upstream summary may be present._

## `ha_washdata/start_playground_history`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_ids` | no | list[str] |
| `settings_override` | no | dict |
| `count` | no | int |

**Response** (`StartTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | yes | str |

## `ha_washdata/start_playground_sweep`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `param` | yes | str |
| `values` | yes | list[float] |
| `objective` | yes | str |
| `cycle_ids` | no | list[str] |
| `count` | no | int |

**Response** (`StartTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | yes | str |

## `ha_washdata/start_playground_cycle_detail`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_id` | yes | str |
| `settings_override` | no | dict |

**Response** (`StartTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | yes | str |

## `ha_washdata/history_import_begin`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`HistoryImportBeginResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `token` | yes | str |
| `max_bytes` | yes | number |
| `chunk_bytes` | yes | number |

## `ha_washdata/history_import_chunk`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `token` | yes | str |
| `seq` | yes | int |
| `text` | yes | str |

**Response** (`HistoryImportChunkResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `received_bytes` | yes | number |
| `next_seq` | yes | number |

## `ha_washdata/history_import_recorder`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `start_date` | no | str\|null |
| `days` | no | int |

**Response** (`HistoryImportRecorderResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `token` | yes | str |
| `rows` | yes | number |
| `entity_id` | yes | str |
| `days` | yes | number |
| `start_date` | yes | str |
| `truncated` | yes | bool |

## `ha_washdata/start_history_import_scan`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `token` | yes | str |

**Response** (`StartTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | yes | str |

## `ha_washdata/apply_history_import`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `scan_task_id` | yes | str |
| `accept` | yes | list |

**Response** (`StartTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | yes | str |

## `ha_washdata/store_status`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`StoreStatusResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `enabled` | no | bool |
| `connected` | no | bool |
| `uid` | no | str \| null |
| `name` | no | str \| null |
| `brand` | no | str \| null |
| `model` | no | str \| null |
| `disabled` | no | bool |

## `ha_washdata/store_connect`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `refresh_token` | yes | str |
| `uid` | yes | str |
| `name` | no | str\|null |

**Response** (`StoreSimpleResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `connected` | no | bool |
| `uid` | no | str \| null |
| `name` | no | str \| null |
| `brand` | no | str \| null |
| `model` | no | str \| null |
| `error` | no | str |
| `disabled` | no | bool |

## `ha_washdata/store_disconnect`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`StoreSimpleResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `connected` | no | bool |
| `uid` | no | str \| null |
| `name` | no | str \| null |
| `brand` | no | str \| null |
| `model` | no | str \| null |
| `error` | no | str |
| `disabled` | no | bool |

## `ha_washdata/store_search_devices`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `query` | no | str\|null |
| `appliance_type` | no | str\|null |
| `model_query` | no | str\|null |
| `include_pending` | no | bool |

**Response** (`StoreItemsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `items` | no | list |
| `error` | no | str |
| `disabled` | no | bool |

## `ha_washdata/store_list_brands`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `query` | no | str\|null |
| `include_pending` | no | bool |

**Response** (`StoreItemsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `items` | no | list |
| `error` | no | str |
| `disabled` | no | bool |

## `ha_washdata/store_get_profiles`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `device_id` | yes | str |

**Response** (`StoreItemsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `items` | no | list |
| `error` | no | str |
| `disabled` | no | bool |

## `ha_washdata/store_get_cycles`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `profile_id` | yes | str |

**Response** (`StoreItemsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `items` | no | list |
| `error` | no | str |
| `disabled` | no | bool |

## `ha_washdata/store_confirm_device`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `device_id` | yes | str |

**Response** (`StoreConfirmResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `confirmed` | no | bool |
| `confirmCount` | no | number |
| `status` | no | str \| null |
| `error` | no | str |
| `disabled` | no | bool |

## `ha_washdata/store_rate_device`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `device_id` | yes | str |
| `rating` | yes | int |

**Response** (`StoreOnlineResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `enabled` | no | bool |
| `ok` | no | bool |
| `error` | no | str |
| `disabled` | no | bool |

## `ha_washdata/store_get_device_profiles`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `brand` | yes | str |
| `model` | yes | str |
| `appliance_type` | yes | str |

**Response** (`StoreDeviceProfilesResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `device_id` | no | str |
| `items` | no | list |
| `error` | no | str |
| `disabled` | no | bool |

## `ha_washdata/store_get_catalog_entry`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `brand` | yes | str |
| `model` | yes | str |
| `appliance_type` | yes | str |

**Response** (`StoreCatalogEntryResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `device_id` | no | str |
| `brand` | no | dict \| null |
| `device` | no | dict \| null |
| `disabled` | no | bool |

## `ha_washdata/store_refresh_catalog`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`StoreRefreshCatalogResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `ok` | no | bool |
| `disabled` | no | bool |

## `ha_washdata/store_set_online`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `enabled` | yes | bool |

**Response** (`StoreOnlineResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `enabled` | no | bool |
| `ok` | no | bool |
| `error` | no | str |
| `disabled` | no | bool |

## `ha_washdata/store_set_prefs`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `prefs` | yes | dict |

**Response** (`StorePrefsResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `prefs` | no | dict[str, any] |
| `error` | no | str |
| `disabled` | no | bool |

## `ha_washdata/store_import_cycle`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `cycle_id` | yes | str |
| `target_profile` | no | str\|null |
| `new_profile_name` | no | str\|null |

**Response** (`StoreImportResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `profile` | no | str |
| `cycle_id` | no | str |
| `error` | no | str |
| `disabled` | no | bool |

## `ha_washdata/store_upload_cycle`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `local_cycle_id` | yes | str |
| `program` | yes | str |
| `description` | no | str\|null |

**Response** (`StoreDeviceTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | no | str |
| `disabled` | no | bool |
| `error` | no | str |

## `ha_washdata/store_upload_device`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `items` | yes | list |
| `include_phases` | no | list |
| `include_settings` | no | bool |

**Response** (`StoreDeviceTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | no | str |
| `disabled` | no | bool |
| `error` | no | str |

## `ha_washdata/store_download_device`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |
| `device_id` | yes | str |
| `include_settings` | no | bool |

**Response** (`StoreDeviceTaskResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `task_id` | no | str |
| `disabled` | no | bool |
| `error` | no | str |

## `ha_washdata/get_shareable_cycles`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `entry_id` | yes | str |

**Response** (`GetShareableCyclesResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `items` | no | list |
| `phase_programs` | no | list |
| `all_programs` | no | list |

## `ha_washdata/blueprints/list`

**Request parameters**

| Param | Required | Type |
| --- | --- | --- |
| `refresh` | no | bool |

**Response** (`BlueprintsListResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `blueprints` | yes | list[BlueprintItem] |
| `disabled` | no | bool |
| `error` | no | str |

# Task results

A command answering `StartTaskResponse` runs as a background task; its outcome arrives as `TaskSnapshot.result` (via `get_task_result` or `subscribe_tasks`). Task kinds with a typed result:

## `store_download` (`StoreDownloadDeviceResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `profiles_adopted` | no | number |
| `cycles_imported` | no | number |
| `cycles_skipped` | no | number |
| `phases_applied` | no | number |
| `settings` | no | dict |
| `settings_applied` | no | number |
| `cancelled` | no | bool |
| `partial` | no | bool |
| `failed_profiles` | no | number |
| `error` | no | str |

## `store_upload` (`StoreUploadDeviceResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `ok` | no | bool |
| `cycle_ids` | no | list |
| `created` | no | number |
| `duplicates` | no | number |
| `results` | no | list |
| `errors` | no | list |
| `cancelled` | no | bool |
| `unconfirmed` | no | list |
| `error` | no | str |
| `detail` | no | str \| null |
| `value` | no | str |
| `max` | no | number |
| `disabled` | no | bool |

## `store_upload_cycle` (`StoreUploadResponse`)

| Field | Always present | Type |
| --- | --- | --- |
| `cancelled` | no | bool |
| `store_cycle_id` | no | str |
| `already_shared` | no | bool |
| `program` | no | str |
| `error` | no | str |
| `detail` | no | str \| null |
| `value` | no | str |
| `max` | no | number |
| `disabled` | no | bool |
