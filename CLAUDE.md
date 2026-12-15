# CLAUDE.md

Rules and traps for working in this repository. The "why" behind a rule is cited as a register item
(`item 316`), a GitHub issue (`#486`, [3dg1luk43/ha_washdata](https://github.com/3dg1luk43/ha_washdata/issues))
or an audit code (`DETECT-01`, `F7`: findings of the 2026-10-02 audit). The register, the
engineering reference (`INTEGRATION_REFERENCE.md` and 14 numbered deep-dives under
`docs/internal/reference/`, e.g. "reference 02" = `02-matching-and-profile-store.md`) and the audit
live in `docs/internal/`, which is **local-only** (gitignored since 0.5.8): a fresh clone or CI has
none of it, and the checks that read it skip themselves. Never move a rule out of this file into it.

## Project

WashData is a Home Assistant custom integration that watches appliances (washing machines, dryers,
washer-dryers, dishwashers, pumps) through smart power plugs: it detects cycles, learns a power
profile per program, matches running cycles to them and estimates time remaining. Integration code
is under `custom_components/ha_washdata/` (module names below are relative to it); harnesses under
`devtools/`; the panel under `custom_components/ha_washdata/www/`.

- Two catch-all types: **Other (Advanced)** (`generic`: full matching and learning, neutral
  defaults) and **Threshold Device** (`other`: threshold-only detection, no matching). Coffee
  machines, EVs, heat pumps and ovens were removed in 0.5.0 and migrate to Threshold Device with
  their tuned options.
- **How a cycle ends.** Power below the Stop Threshold is quiet; the cycle ends when quiet lasts for
  the end wait: max(Off Delay, Min Off Gap) unmatched, between Off Delay and that matched (the
  program's learned pauses decide). Faster finishers can end it sooner: **Smart Termination** (a
  matched cycle near its expected length, after a short debounce), the **terminal-drop finalize**
  (a familiar dishwasher cycle after an anomalously early drop) and the dryer **anti-crease
  finalise** (anti-wrinkle and anti-crease name the same feature). Together these are the **end
  gates**; the state machine's ENDING state is where they run.
- **Vocabulary.** An **envelope** is a profile's learned curve (template) with its spread; a
  **snapshot** is the copy of it the matcher scores. **Nearest-member templates** are a profile's own
  recent cycles scored beside its envelope; **group members** are the profiles in a Stage-5 profile
  group. A **golden** cycle is one the user marked as a reference (`ml_review.golden`). The matcher
  **commits** to a program when it is confident enough to show it; a git commit is always called a
  git commit below.

## Setup and core commands

Requires Python 3.13 (the pinned test Home Assistant installs only there), Node with npm (panel
build and Playwright) and Docker (the box).

```bash
python3.13 -m venv .venv && source .venv/bin/activate && pip install -r requirements-dev.txt
(cd playwright-tests && npm install && npx playwright install chromium)
./devtools/install_hooks.sh             # tracked git hooks (devtools/hooks/pre-commit), once per clone
git submodule update --init             # scripts/ha_integration_translator (never run its translate.py)

./run_tests.sh                          # fast suite, pytest-xdist (~30 s on 4 cores); --serial = one process
./run_tests.sh --slow                   # slow tier, --dist loadgroup (~4.5 min)
./run_tests.sh --e2e                    # Playwright on the readable build (~2 min)
./run_tests.sh --e2e-min                # the same on the minified build
./run_tests.sh --all                    # everything incl. --e2e-min (~13 min); work budgets run in the fast suite (tests/test_perf_budgets.py)
pytest tests/test_cycle_detector.py::test_name -v
python3 -m compileall custom_components/ha_washdata tests/ -q   # syntax check (no linter is enforced)

devtools/verify.sh                      # generated files, docs_check, fast suite, E2E (~3 min)
devtools/verify.sh full                 # pre-push: + slow, E2E min, release_check --skip-tests, end_gate --check, eval gate (~10 min cold; unchanged stages report `cached`)
devtools/verify.sh full --box           # + the real-HA box, last and alone (never by default; the summary names files that need it)
devtools/verify.sh full --no-cache      # every stage regardless of the cache (before a release)
devtools/release_check.sh --full --tag v0.6.3   # release preflight (CI runs it with --tag); also --fix, --skip-tests

node devtools/build_panel.mjs           # REQUIRED after editing www/*.js
node devtools/build_panel.mjs --check   # read-only: fails if the built files are stale
python3 devtools/generate_ws_types.py   # after changing ws_schema.py
python3 devtools/docs_check.py          # doc anchors, constants, register ids, deep-dive identifiers, em-dash ratchet vs code
python3 devtools/sync_translations.py   # after adding/removing HA-layer keys (structure only, network-free)

(cd playwright-tests && npx playwright test [tests/settings.spec.ts] [--ui])
(cd devtools/testbox && ./up.sh --fresh && ./smoke.sh)    # the box: one cycle end-to-end + 22 checks (~4 min)
```

The private recordings are `cycle_data/` (gitignored, on the maintainer's machine only). Tests that
read it skip without it (the session summary counts them); the slow suite, the evals and `smoke.sh`
need it. Measurement harnesses are listed at the end.

## Working rules

- **Done means:** the fast suite passes and generated files are current before a git commit;
  `devtools/verify.sh full` passes before a push (add `--box` when the change needs it, below).
  Report failures with their output; never call a skipped step done.
- **Git:** commit or push only when the user asks. Messages are `type(scope): summary (item N)`,
  as in `git log`. Never `--no-verify`. Never rewrite the MagicMock allow-list with `--update`
  without the user's approval.
- **Every bug fix** gets a reproducer, `tests/test_issue_<GitHub #>_*.py` (or `test_item_<n>_*.py`
  for a register item without an issue).
- **Every user-visible change or fix** gets a CHANGELOG entry (see CHANGELOG below) and a register
  row (see Register).

## Two tiers of test, and what each can prove

`run_tests.sh` is the deterministic tier (frozen time, the `cycle_data/` corpus, pure maths); accuracy
lives there. About a third of its modules build Home Assistant with `MagicMock()`, which accepts any
service call, so code HA rejects can pass every test (item 316: `title: None` killed every
`clear_notification` for months under ten green tests).

- **Keep the autouse guard in `tests/conftest.py`** that replays every recorded service call through
  HA's real schemas. Reintroducing item 316 fails 13 tests because of it. A new notification path
  asserts on the payload and lets the guard run.
- **The box** (`devtools/testbox/`) is a real HA container (`:stable`, pulled on every `up.sh
  --fresh`; `HA_IMAGE_TAG=beta` for beta) with the tree bind-mounted and a notify platform that
  records every payload. It proves delivery, config flow, storage migration, WS API and entity
  wiring; timing there is compressed, so never minute-accuracy. Read `devtools/testbox/README.md`
  first (traps: the hardcoded 30 min dishwasher floor, `interrupted_min_seconds`,
  `profile_match_interval`, and rescaling a seeded export's clock, item 319).
- **If a change is worth the slow suite, ask whether it is also worth the box; if it is, run it
  before pushing.** Run it when the change touches `async_setup_entry` / `async_unload_entry` /
  `async_migrate_entry` ordering or anything they spawn; a service call, notification payload or
  entity attribute (schema-validated, item 316, or needing `async_get_hass()`, item 323:
  notification-action templates only become `Template` objects in a real HA); config-flow steps,
  storage migration against a real `Store`, WS handlers, entity wiring; anything whose failure is
  "it loads and does nothing". Not for pure maths or a panel string. "Running the box" means `up.sh
  --fresh` plus `smoke.sh` (or `verify.sh full --box`); `check_notify_actions.sh` (~1 min) suffices
  for the action path only. Without the recordings, run the synthetic checks and say `smoke.sh` did
  not run. Say in the commit or report that the box ran and what it proved: a slow-suite pass is not
  evidence about any of the above.
- The in-process test HA is pinned to 2026.2.3, the newest that installs on Python 3.13 (item 322);
  the box covers newer HA.
- **CI:** `Checks` (fast suite, every push), `Panel E2E` (panel, translations or specs changed),
  `Real Home Assistant` (synthetic box checks + `log_check.sh` on stable and beta, Mondays). Stay on
  free public runners: no paid or self-hosted runners; heavy jobs path-filtered or weekly.

## Generated files: never hand-edit, always regenerate

| File | Generator | Gate |
|---|---|---|
| `www/ha-washdata-panel.min.js`, `www/ha-washdata-card.min.js`, `www/build-manifest.json` | `node devtools/build_panel.mjs` | `devtools/hooks/pre-commit`, `tests/test_panel_build.py`, CI, `release_check.sh` |
| `www/ws-types.d.ts`, `docs/WS_API.md` | `python3 devtools/generate_ws_types.py` | `tests/test_ws_contract.py` |

- The `.min.js` files and the manifest are committed (users download them). Rebuild and commit them
  **in the same git commit** as the `www/*.js` source. `frontend.py` serves a `.min.js` only while its
  recorded source hash matches, so a missed rebuild degrades to the readable file.
- `devtools/hooks/pre-commit` checks the **staged** tree (the usual miss is committing only the
  source).
- `devtools/` is `"type": "module"`: a new CommonJS script there is `.cjs`.

## Architecture

### Modules (sizes approximate; exact counts in the reference module map)

- **`manager.py`** (~12k lines): orchestrator. Power change -> `CycleDetector`; profile matching every 5 min
  (`profile_match_interval`, halved until the first program commit); entity updates;
  runs ML training and health recompute as executor / `async_create_task` jobs (the
  `task_registry` wiring is in `ws_api.py`).
- **`cycle_detector.py`** (~8k): state machine `OFF -> STARTING -> RUNNING <-> PAUSED -> ENDING ->
  OFF`, thresholds and energy gates, dryer anti-wrinkle, external triggers.
- **`profile_store.py`** (~15k): profiles, cycles, envelopes; orchestrates matching (Stages 1-4 run
  in `analysis.py::compute_matches_worker`, Stage 5 grouping and the `MatchResult` here).
- **`config_flow.py`** (~300): minimal flow (setup, reconfigure, small options). The ~100 tunables
  are edited in the panel and saved through `ws_set_options`.
- **`__init__.py`** (~2k): entry point (`async_setup_entry`), services, config migration. Every
  service needs `services.yaml` and `strings.json` entries **and** a schema in `_SERVICE_SCHEMAS`
  (`tests/test_audit_service_schemas.py`); resolve its device with `_service_manager`.
- **`analysis.py`**: NumPy alignment, correlation, `compute_dtw_lite`. **`signal_processing.py`**:
  resampling, energy integration, time-weighted cost (`integrate_wh_by_price`, `cycle_cost`); no
  filtering, no DTW. **`spin_rhythm.py`** (#486): washer spin/heat events and their agreement with
  a profile; pure, NumPy only, never raises.
- **`progress.py`**: the **single source** of progress, remaining time, phase and projected energy;
  pure, no HA. The manager wraps it and the Playground calls it, so the replay is byte-identical;
  **never fork this math** (`tests/test_progress_module.py`, Playground parity tests). On a washer
  profile with a quiet anti-crease tail (`envelope["tail_ref"]`) only the countdown subtracts it
  (progress %, phases, energy and the end gates keep the full length); the anti-crease finalise on
  such a profile opens only on the observed program end (`spin_rhythm.programme_end_quiet`,
  MatchContext element 18).
- **`match_rules.py`** (audit F7): the manager's post-match rules as pure functions: initial commit
  (an ambiguous winner commits only after `MATCH_AMBIGUOUS_COMMIT_FACTOR` x the persistence wins),
  switches, reverts, the verified pause, the consistency override, the cycle-end label verdict. The
  manager and the Playground both call them; **never re-implement a rule in a caller**
  (`devtools/playground_parity_eval.py` measures it).
- **`notification_rules.py`**: pure notification decisions shared with the Playground; delivery stays
  in the manager.
- **`learning.py`**: feedback, review queue, suggestion lifecycle. Label provenance:
  `profile_store._AUTO_LABEL_SOURCES` lists the sources that mean "the matcher guessed this"; the
  `original_auto_label` checks consult it, so only a label from one of those sources may be
  overwritten as a guess.
- **`phase_catalog.py`**: live phase indexed by the **smoothed progress fraction**, not elapsed.
  (The phase-resolved ETA stack was removed in 0.5.8, audit PROGRESS-01/02.)
- **`suggestion_engine.py`**: suggestions (see "Suggestions" below); `select_clean_cycles()` filters
  mis-detected cycles; `reconcile_suggestions()` keeps coupled values valid.
- **`playground.py`**: executor-safe backend of the Playground tab; never touches HA, **never
  raises** (returns `{"error": ...}`). Replays stored cycles through a fresh real `CycleDetector`,
  the real `ProfileStore.async_match_profile` / `async_verify_alignment` (via `_SimStore`) and
  `match_rules`, with the watchdog's keepalives emulated; history and optimize run as detached,
  registry-tracked tasks chunked across small executor jobs; the outcome carries `would_label` /
  `label_reason`. **Keep replay parity exact**: every replay harness measures it, and replay
  figures from before 0.5.8 / F7 measured other code (items 387a/390).
- **`history_import.py`** (#344): raw power history -> candidate cycles; pure, executor-safe,
  hass-free, never raises. A raw history cannot be fed to one detector (change-based: steady 0 W
  emits no rows), hence `parse_history_csv -> find_activity_blocks -> classify_blocks ->
  densify_quiet_gaps -> ScanRunner/StreamSegmenter`. Locked by tests, do not "simplify": never
  pre-filter isolated sparse samples (deletes the terminal 0 W row), trim only the leading block
  edge, keep `status == "completed"` as the accept default. Replay runs unmatched (Smart
  Termination, dishwasher end spike, dryer anti-crease inert): documented, not a bug.
- **`task_registry.py`**: in-memory registry of long background tasks (progress, ETA, cancel,
  reconnect). **Never tie a multi-second operation to a WS request**; route it through here.
- `recorder.py`, `features.py`, `log_utils.py` (`DeviceLoggerAdapter`), `time_utils.py`, `const.py`
  (every config key and default).
- Entities: `sensor.py` (state, program, time remaining, progress with projected energy/cost, and
  `cycle_anomaly` / `overrun_ratio`: visible only, **never a notification**), `binary_sensor.py`,
  `select.py`, `button.py`.

Per-profile statistics (pure, never raise, via `ws_get_profiles`): `compute_profile_health`,
`compute_profile_trends`, `suggest_coverage_gaps` (rendered on Profiles), `compute_profile_advisories`,
`compute_envelope_conformance`, `detect_cycle_artifacts`, `compute_profile_terminal_signature`.
There is no generic "Recommendations" banner: advisories render per code, and the poor-fit / trend /
shape-drift warnings render only from `profile_advisories` (item 428), so a new code needs its
render path. Profile-group suggestions were measured harmful and deleted; do not re-add them
without `devtools/advisory_usefulness_eval.py` showing them useful. Conformance (level and spread)
complements match confidence (shape correlation).

### Data flow

```
power change -> manager._async_power_changed (sync @callback) -> CycleDetector.process_reading
  -> [match tick] ProfileStore.async_match_profile (executor NumPy) -> match_rules -> detector
  -> one entity refresh per power event
  -> [cycle end] one complete-cycle match + label_verdict -> learning (one coalesced store write, item 456)
```

### Persistence

`homeassistant.helpers.storage.Store` (JSON): profiles, cycle history, phases, `profile_groups`,
`suggestions`, `ml_review`, `ml_model_versions`. Since v19 a stored cycle's
`trace_codec.COMPACT_CYCLE_FIELDS` and every envelope are compact JSON text on disk, encoded and
decoded only by `WashDataStore` (and by imports and the Undo-Import restore point); **never read the
file without `trace_codec.decode_store_payload`**.

**Three cycle lists, three different claims** (mixing them up loses data or fakes provenance):

| | `past_cycles` | `reference_cycles` | `backfill_cycles` |
|---|---|---|---|
| origin | observed live | community-store download, or a config import into references | replayed from raw history (#344) |
| trust | real | reference shape only in a profile with none of your own (`_effective_golden_flags`, STORE-04); quality-gated, deduped | auto-detected, unverified |
| shapes envelopes and matching once labelled | yes | yes | yes |
| lifetime energy and count, ML training, feedback queue | yes | no | no |
| shareable to the community store | labelled and golden, or a manual recording (`meta.source == "recorder"`) | no | never |
| kept | every cycle, full trace (item 463) | all | all (60 per scan, 200 per device) |

**Two views, not interchangeable:**

- `iter_stored_cycles()` / `find_stored_cycle(id)`: **everything**. Every lookup by id goes through
  them; never open-code a union of the lists (GC and sample repair would delete an import-only
  profile whose sample resolves to nothing).
- `iter_evidence_cycles()`: only what `CONF_PROFILE_EVIDENCE_SOURCES` lets shape a profile. Every
  "what does this profile look like" reader uses it: envelope build, matcher snapshot pool (live and
  Playground), `_select_reference_cycle_id`, `has_real_profiles`, and the per-profile statistics fed
  to the detector (pause catalogue, terminal signature, duration resolution).
- **Never gate GC or a lookup on the evidence view.** Usage statistics (lifetime energy, counts) come
  from `past_cycles`, not the evidence view. An empty or unknown selection falls back to all three.

## Matching Pipeline

All scoring constants are in `const.py` ("Matching pipeline scoring constants", `MATCH_*`). Measure a
matcher change with `devtools/eval.py` (leave-one-out on the shipped path, the config a real
manager builds) and end behaviour with `end_gate_eval.py --loo`. `dtw_ab_eval.py` does **not** run
the shipped matcher (MATCH-EVAL-01): it compares prototype variants and scores complete cycles or
fixed prefixes; never cite it for the shipped matcher, the ENDING gate, the prefix guard or
mid-cycle switching (use `end_gate_eval.py`, `prefix_guard_eval.py`, `decisive_margin_eval.py`).
**Every harness a tuning claim rests on must be committed** (item 329).

- **Stage 1, fast reject:** duration ratio outside `[min_duration_ratio, max_duration_ratio]`
  (0.10x-1.8x; some device types override the min). Keep the lower gate (real cycles run as short
  as 0.148x); do not lower the upper default below 1.8 (1.5x deleted true candidates, item 311).
- **Stage 2, similarity:** `MATCH_CORR_WEIGHT * max(0, corr) + (1 - MATCH_CORR_WEIGHT) * mae_score`
  (45% correlation / 55% MAE), MAE relative to the current cycle's peak; below
  `MATCH_KEEP_MIN_SCORE` discarded.
- **Stage 3, DTW-lite** on the top `MATCH_DTW_REFINE_TOP_N` whenever `dtw_bandwidth > 0`;
  `dtw_mode` `scaled` / `ddtw` / `ensemble` (default) / `legacy`.
- **Stage 4, duration and energy agreement.** The Gaussian duration kernel applies to **completed**
  cycles only (item 307; mid-cycle the duration is a prefix). Tune a weight and its scale jointly,
  never the weight alone. Energy agreement uses mean power by default and integrated energy
  (`energy_mode`) on washers and washer-dryers; on a completed integrated-mode match the expected
  energy is `envelope["energy_ref"]` (item 497); mid-cycle keep the template value (the prefix
  variant caused early washer ends). Washers only: the spin-rhythm term (`MATCH_SPIN_WEIGHT`,
  against the envelope's `spin_ref`), skipped unless every candidate has a `spin_ref`; the query's
  events come from the raw trace; `MATCH_SPIN_WEIGHT_IN_PROGRESS` (0.0) in the end gates' ranking
  mid-cycle, `MATCH_SPIN_WEIGHT_IN_PROGRESS_DISPLAY` (0.2, washing machines) in the ranking that drives
  the shown program and switching.
- **Nearest-member templates** (#486, washers, washer-dryers, dryers): members collapse to one
  candidate per profile before the margin is read. **The end gates must not read member scores**
  (`MATCH_MEMBER_LIVE_GUARD`, items 555/567): they get the single-template ranking as
  `MatchResult.gate_*` (`gate_profile`, `gate_confidence`, `gate_ambiguous`, ...) from
  `ProfileStore._single_template_gate`, while `is_ambiguous` stays the member ranking's own margin
  for the switching rules. Both callers go through `match_rules.detector_inputs`; never feed
  `MatchContext` member-based fields. The one member-derived input is element 17
  (`GateInputs.run_expected`: the gate profile's two energy-nearest members' program durations,
  only when they agree, floored at 0.8x the expected duration, never on an ambiguous match), and it
  may only shorten a wait. `MATCH_MEMBER_GATE_CONFIRM` stays off. Live, only
  `MATCH_MEMBER_LIVE_PRESCREEN` members per profile are scored, decimated by
  `MATCH_MEMBER_LIVE_DECIM`.
- **Stage 5, profile groups:** snapshots unchanged; only cohesive groups (`GROUP_MIN_COHESION`)
  map to their member profiles; every member scored on its own curve, `collapse_group_candidates`
  forms the family. **Do not reintroduce an aggregate group snapshot** (one averaged curve per group,
  #400). `_stage5_pick_member` picks by integrated energy. Three safeguards on a group win: the
  top-level ambiguity gate, the member-fit backstop and the overrun guard; the last two set
  `is_ambiguous`, which blocks Smart Termination (item 214) and every label path.
  `_stage5_rerank` (an additive tie-break) was rejected; do not re-add it.

**Confidence and margin.**

- Match confidence is the top candidate's blended score (0-1), a similarity, **not a probability**;
  the UI shows it as "Similarity" (item 718). `is_ambiguous = (top1 - top2) < MATCH_AMBIGUITY_MARGIN`.
- **Prefer the margin for any new gate** (item 305: confidence is near useless mid-cycle).
  `MATCH_DECISIVE_MARGIN` (0.12) lets a switch skip persistence; `MATCH_LABEL_MIN_MARGIN` (0.08) is
  required to auto-label; `MATCH_AMBIGUITY_MARGIN` itself must stay at 0.05 (it gates Smart
  Termination; wider defers ends, item 306).
- On a Stage-5 group win, `confidence` is the group's (the end consumers are calibrated on it);
  anything that **labels or persists** uses `label_confidence = min(confidence,
  member_confidence)` (item 206).
- **Every auto-label goes through `profile_store.label_verdict(result, floor)`**: a winner,
  `label_confidence >= floor` (the caller's auto-label threshold), margin >= `MATCH_LABEL_MIN_MARGIN`,
  and no `is_ambiguous`. Both cycle-end gates and `auto_label_cycles` use it. At cycle end the
  manager runs one complete-cycle match and labels from it (MATCH-DECIDE-02); under ten readings
  there is none and the live match stands in, otherwise the live program is display only. No
  second cycle-end label path.
- The prefix-fit guard was removed (item 491); only `is_prefix_ambiguous_full_shape` (#288,
  anti-crease finalise) remains, composed only by `profile_store._match_prefix_ambiguity`;
  MatchContext element 7 is a retired always-False slot (leave it). Do not re-add a prefix guard
  without `devtools/prefix_guard_eval.py --quiet-cuts --sweep` showing catches where splits happen.

## Suggestions

- `SuggestionEngine` proposes timing values (Watchdog Interval, No-Update Timeout, Match Interval),
  the duration-ratio floors and ceilings and Min Cycle Duration. **The end-setting optimisers
  (values for Off Delay, Min Off Gap, End Energy, Min Power and Stop/Start tuning) are retired**
  (item 720: on the corpus they changed no false "done", cut or merge and made "done" later;
  `devtools/end_setting_suggestion_summary.json`, from `devtools/end_setting_study/` at the
  git commit that added the summary), except the Off Delay suggestion on pumps and Threshold Devices
  (`OFF_DELAY_SUGGESTION_TYPES`), which the corpus does not cover. Do not add a suggestion for an
  end setting unless a committed replay shows it beats leaving the setting alone.
- Two **corrections** stay: #458 (a Stop under the standby draw: raise it) and #527 (a Start on a
  steady load's running level: lower it). Each pass keeps its own guards and then must pass
  `SuggestionEngine.check_correction` (the split model, an analytic stand-in for the end gate: a
  stated stopgap); at write time the pass runs again and only the same values are written.
- The keys a correction writes, `CORRECTION_KEYS` (Stop, Start, Power-Off Threshold, anti-crease
  ceiling), **cannot be muted**; a future Stop/Start suggestion has to change that on purpose.
  Dismiss and the clear after a Settings save keep corrections.
- The `corrective` entry flag means "skip the post-Apply cooldown and the cadence bar" (duration-ratio
  entries carry it too); it is not the correction test (`is_correction_entry`).
- Every surface reads `ws_api._visible_suggestions`.

## ML Subsystem (experimental, gated)

`ml/` runs **alongside** the detection and matching code, never instead of it; NumPy only.
Baselines are trained offline in the maintainer's lab (`/root/ml_washdata`, a separate repository
holding `wash_ml/`; edit it only when asked) and shipped as base64 blobs; on-device training writes
specs into the profile store and never touches the baseline files. Detail: reference 07.

- Flags: `SHOW_ML_LAB` (panel ML insights and the ML Training tab) and `ENABLE_ML_TRAINING` in
  `const.py`; per device `CONF_ENABLE_ML_MODELS` (`ml/engine.py`, `ml_models_enabled(options)`,
  default off) for feeding ML into live decisions.
- **ML end guard:** can only defer an end, never end early; **frozen off by `ENABLE_ML_END_GUARD =
  False`** whatever the option (ML-05). The code stays; its tests patch the flag on.
- **Terminal-drop fast finalize:** statistics, no model; can only **shorten** the wait, only for an
  anomalously early drop on a familiar cycle. Dishwashers get it without the option
  (`TERMINAL_DROP_DEFAULT_ON_DEVICE_TYPES`, ML-08), and on that path only with a committed,
  unambiguous match or a hand-picked program (`detector_config.terminal_drop_may_fire`).
- The `total_energy` regressor (live projected energy) is the only head trained on-device. Removed
  in 0.5.8 and not to be re-added without a replay that beats what each replaced: the ML early
  commit, the quality gate and head, on-device `end` training, the `remaining_time` regressor, the
  matcher weight tuner.
- All inference goes through `engine.resolve_scorer(capability)` / `resolve_regressor(capability,
  store)`; training in `trainer.py` and `training_task.py`, features in `feature_extraction.py`.
  Panel `ml_health` is not gated on `CONF_ENABLE_ML_MODELS`. The ML Training tab lists only
  capabilities with a live consumer; all ML UI belongs there.
- **Promotion** (an on-device model replacing the incumbent) needs all three on the same held-out
  rows: MAE beats the naive baseline by `ML_TRAINING_REGRESSION_MARGIN`, is strictly below the
  incumbent's (ML-12), and at least `ML_TRAINING_MIN_HOLDOUT_CYCLES` held-out cycles. Revert with
  `revert_ml_models`.
- **Lab coupling:** each model's `FEATURE_COLUMNS` and the standardized-logistic math are duplicated
  in `wash_ml/*` and must stay **byte-identical**; `tests/test_ml_models.py` and
  `tests/test_ml_feature_extraction.py` must pass after shipping a new baseline. The integration is
  self-sufficient at test and run time (parity fixtures ship in `ml/`).

## Critical Rules

### Dependencies

**NumPy only** in the runtime, `ml/` included: no SciPy, scikit-learn or other ML libraries (the
offline lab may use them). `manifest.json` lists the runtime requirements; do not add one.

### Datetime and energy

- `dt_util.now()` for aware datetimes (including stored timestamps), never `datetime.now()`. Any
  **interval** uses `time_utils.utc_now()` and `dt_util.as_utc()` (DETECT-01: local stamps are an hour
  off across DST); the detector converts every reading to UTC in `process_reading`; `as_local` only
  for display and quiet hours.
- All time and energy maths is dt-aware (timestamps, not sample counts).
- A **stored** cycle's `energy_wh` (end, add, trim, merge, split, import, migration) goes through
  `signal_processing.integrate_cycle_wh` (#498). End gates, cost and ML features use `integrate_wh(ts,
  power, max_gap_s=...)` with `energy_gap_threshold_s(ts)`. **No inline integral.**

### UI localization

- **No UI strings in Python.** HA-layer strings go in `strings.json`, and `translations/en.json` is
  an identical copy of it (`tests/test_service_contract.py`); keys `step_name.data.field_name`,
  `step_name.description`. Artifact detail from Python returns `detail_key` + `detail_params` with
  the English `detail`.
- **Every user-visible panel string goes through `_t(key, vars, fallback)`**: no raw English in
  templates, `title=`, `placeholder=`, `aria-label=`, settings schema text or tooltips. The English
  goes in `translations/panel/en.json` and as the fallback. Only exception: the brand `'WashData'`.
- `_t()` HTML-escapes every substituted var (UI-21): wrap intended markup in `_html(...)`; use
  `_tText(...)` for sinks that escape themselves or take plain text (toast, confirm, `title` /
  `aria-label` via `_esc`, `textContent`). Pass raw values.
- Plurals: a numeric `count` (else `n`) var selects `key_<category>` via `Intl.PluralRules`, then
  `key_other`, then the plain key. Add `key_one` / `key_other` to `translations/panel/en.json` and
  the categories each language needs (`_few` / `_many` for pl/cs/ru); keep the plain key.
- Settings schema strings resolve from `setting.{key}.label|doc`, `section.{id}.label|intro`,
  `setting_group.{slug}.label`: adding the key to `translations/panel/en.json` is enough.
- **Adding a string:** English first (above); HA-layer keys then `python3
  devtools/sync_translations.py`; then translate the new keys for every language in the same change,
  or say they are English-only (hassfest-safe meanwhile).
- **Never machine-translate, no exceptions.** Never run `translate.py` (in the
  `scripts/ha_integration_translator` submodule) or any machine translator, for any namespace (it
  has produced sports terms for "match" and corrupted the files). Translations are written by
  Claude subagents with domain context, grouped by language family, deep-merged, placeholders kept,
  no em dash, each file's indentation kept. Panel translations are served directly (no bundle);
  community corrections arrive via [GitLocalize](https://gitlocalize.com/repo/10819) as PRs: merge
  them normally.

### CHANGELOG style

- New entries go into the topmost (in-progress) release section of `CHANGELOG.md`.
- Every release opens with the badge row (copy the previous release's; `release_check.sh` fails
  without it): the section becomes the GitHub release that HA's update dialog shows.
- Then `### TL;DR`, a few short bullets, **rewritten as a whole** every time an entry is added.
- Entries: symptom, cause, fix; keep measured numbers, the issue link and `Thanks to @user`; no
  narration.
- **No em dash characters anywhere in the repository** (`docs_check.py` fails if their count rises;
  never add one). `->` and `→` are fine.

### Home Assistant patterns

- `async_update_entry` for entry changes; tunables in `entry.options`, identity in `entry.data` (a
  new entry has `options == {}`).
- Debug entities behind `expose_debug_entities`.
- HA event data is capped at 32 KB: always exclude `power_data`, `debug_data`, `power_trace`.

### Config migration safety

Deterministic, idempotent, never drop user data (cycles, labels, corrections); tests with
old-schema fixtures. Two layers, tested separately:

1. **Config entry migration** (`async_migrate_entry` in `__init__.py`, schema v1->3.17): the
   version is `CONFIG_ENTRY_VERSION` / `CONFIG_ENTRY_MINOR_VERSION` in `const.py`; a bump is that
   constant plus one migration step. `tests/test_migration_harness.py`.
2. **Storage migration** (`WashDataStore._async_migrate_func` in `profile_store.py`, v1->19
   (`STORAGE_VERSION` in `const.py`)). `tests/test_migration_v032.py`; call the migrate function
   directly, not through `ProfileStore.async_load()` (it needs file I/O):

   ```python
   store = WashDataStore(_make_hass(), STORAGE_VERSION, f"{STORAGE_KEY}.test")
   result = await store._async_migrate_func(12, 1, data)
   ```

   Per-version steps are in reference 02 and the register. Recent: v17->v18 re-integrates
   `energy_wh` (#498) and arms `CYCLE_ENERGY_REBUILD_KEY`, which the manager consumes after setup by
   rebuilding every envelope (imports of older exports do the same); v18->v19 writes compact traces
   (`trace_codec`). A storage bump makes older builds refuse the new exports (import refuses a newer
   version): bump only when data must change shape.

## Register (critical)

`docs/internal/register/OPEN.md` is the live tracker (one row per open item: id, status, owner, at
most 300 characters; its detail in a section below the table); read status there rather than
duplicating it here. `ARCHIVE.md` holds closed items (~850 KB: grep it by item number, never read it
whole). `.dev_notes/` is deprecated. Without `docs/internal/` (a fresh clone), say the register
update is pending; do not create the folder.

- **Every fix, feature, constant change, module growth past 100 lines, or resolved naming trap
  updates the register:** a fixed item leaves OPEN.md and gets its full row as `FIXED` with the git
  commit hash, inserted at the top of ARCHIVE.md (newest first; never edit older rows); a new open
  item takes the next free number (unique across both files, `docs_check.py` enforces it); a change
  that closes nothing gets a `FIXED` / `NOTE` row at the top of ARCHIVE.md.
- Update the module map in `docs/internal/INTEGRATION_REFERENCE.md` when a file grows by more than
  100 lines.

## Key Design Conventions

- Async throughout; CPU-heavy NumPy work in executor threads.
- `DeviceLoggerAdapter` for logging in `manager.py` and `profile_store.py`.
- Mark a test `slow` (`pytestmark = pytest.mark.slow` at module level) when it replays
  `cycle_data/`, fans out over many cycles, or takes over 1.5 s. `pytest-timeout`: 60 s fast, 1800 s
  slow.
- Boot a real in-process HA with the `setup_washdata_entry` fixture (`tests/conftest.py`, under
  1 s) instead of a MagicMock hass; a new `hass = MagicMock()` fails
  `tests/test_audit_testing_07_no_new_magicmock_hass.py`.
- Panel features get a Playwright spec (chromium + mobile-chrome). `--e2e-min` runs the minified
  build on port 4568 so a stale readable-source server cannot be reused; it is part of `--all` and
  `release_check.sh`.

## Measurement harnesses (`devtools/`)

| Harness | Measures | Required for |
|---|---|---|
| `eval.py run --mode fast` / `compare A B` | matcher accuracy, leave-one-out on the shipped path; paired deltas, McNemar | any matcher change |
| `end_gate_eval.py --loo --all-formats [--check devtools/end_gate_baseline.json]` | end lag, early ends, splits; `--jobs N`; `--shipped-watchdog`; `--per-appliance` summary; arms `--new-entry`, `--no-programs`, `--as-type`, `--set` / `--export` (all refused with `--check`); `--standby-tail LEVEL [--standby-floor]` (a seeded #458 fault and its fix) | any end-gate change (`--check` exits 1 on a regression; `--write-baseline` re-cuts it after an intended change) |
| `decisive_margin_eval.py --loo [--switching]` | mid-cycle switch bypass, commit/switch accuracy | switching rules |
| `prefix_guard_eval.py --quiet-cuts --sweep` | prefix guard catches at split moments | before re-adding any prefix guard |
| `playground_parity_eval.py --mode replay` | replay vs the real manager | Playground or `match_rules` changes |
| `closed_loop_eval.py --json OUT [--compare A B]` | chronological label loop (oracle / gate / review) | labelling and review rules |
| `suggestion_loop_eval.py` | Apply all repeated per device: fixed point, oscillation, erased cycles, corrections that fire | suggestion changes |
| `suggestion_churn_eval.py [--arm legacy]`, `suggestion_evidence_eval.py` | offers per key over a history (legacy = the 0.6.0 rules); which cycles count as evidence | suggestion changes |
| `eta_eval.py --all-formats`, `energy_projection_eval.py` | first-ETA timing and error; projected energy | progress maths |
| `ml_energy_gate_eval.py`, `terminal_drop_plugpull_eval.py [--rule shipped\|off\|ungated\|guarded\|ml_on]` | `total_energy` promotion gate; dishwasher plug-pull finalize | ML changes |
| `margin_display_fit.py` | the Status card's "~N% sure" knots from an `eval.py` run | when the matcher's margins change |
| `min_off_gap_eval.py`, `door_end_eval.py`, `start_gate_eval.py --history FILE` (or `--manifest`), `lead_in_eval.py`, `extend_end_eval.py --store S --db DB --entity E` | Min Off Gap bounds; door ends; start gates on raw history; stored start vs onset; #536 extension | the gate named |
| `duration_ratchet_eval.py`, `program_mismatch_eval.py --sweep` | learned length shrinking; hand-picked program check | learning and program checks |
| `advisory_usefulness_eval.py` | advisory usefulness | before re-adding profile-group suggestions |
| `dtw_ab_eval.py` | prototype matcher variants, complete cycles or fixed prefixes | never as evidence for the shipped matcher |
| `mqtt_mock_socket.py --source EXPORT [--dry-run --scenario soak --mode silent]` | a mock MQTT plug into a real HA (web UI :8081) | manual end-to-end checks |

Box scripts (`devtools/testbox/`): `smoke.sh` (~4 min), `check_notify_actions.sh` (~1 min),
`check_unload_confirm.sh` (~3 min), `check_finish_cancel.sh` (~3 min), `check_extend_end.sh`
(~2 min), `check_clean_restart.sh` (~8 min), `check_review_actions.sh` (~10 min),
`check_safety_fix.sh` (#458/#527 corrections on a Threshold Device and a pump), `check_recording.sh`
(#563 recording card and warning, ~2 min); drive it with `./hactl.py ws ha_washdata/<command> key=value`.
