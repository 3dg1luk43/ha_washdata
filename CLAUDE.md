# CLAUDE.md

Guidance for Claude Code when working in this repository.

**Detail lives elsewhere on purpose.** `docs/internal/` is **local-only** (gitignored since 0.5.8; a fresh
clone or CI checkout does not have it, and the checks that read it skip themselves). In it,
`INTEGRATION_REFERENCE.md` (+ 14 deep-dives under `docs/internal/reference/`) is the canonical engineering reference: module maps, subsystem
walkthroughs, tuning provenance; the discrepancy/tech-debt register is `docs/internal/register/`. This file holds only the
rules and traps; when you need the "why" or the measured numbers, read the reference.

## Project Overview

WashData is a Home Assistant custom integration that monitors appliances (washing machines, dryers,
washer-dryer combos, dishwashers, pumps) via smart power plugs. It detects
cycles, learns power-consumption profiles per program, and estimates time remaining.

Two catch-all device types: **Other (Advanced)** (`generic`, full matching/learning with neutral
defaults) and **Threshold Device** (`other`, threshold-only detection, no profile matching). Coffee
machines, EVs, heat pumps and ovens were removed in 0.5.0; existing entries migrate to Threshold
Device with tuned options preserved.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Commands

```bash
./run_tests.sh                  # fast suite (default; pytest-xdist, one worker per core up to 8: ~30 s on 4 cores; --serial = one process)
./run_tests.sh --slow           # slow tier on pytest-xdist --dist loadgroup (one group per suggestion-loop device; ~4.5 min on 4 cores)
./run_tests.sh --bench          # none left: work budgets run in the fast suite (tests/test_perf_budgets.py)
./run_tests.sh --e2e            # Playwright E2E (chromium + mobile-chrome, ~2 min)
./run_tests.sh --e2e-min        # same E2E against the minified build (the bytes users download)
./run_tests.sh --all            # everything (~13 min)
devtools/verify.sh              # quick: generated files, docs_check, fast suite, E2E readable (~3 min on 4 cores)
devtools/verify.sh full         # pre-push: + slow suite, E2E min, release_check --skip-tests, end_gate --check, eval.py gate on one dynamically shared core budget; ~10 min cold on this 4C/8T box, ~6.7 min after a Python-only change (E2E/end-gate reported `cached` when their inputs are unchanged since a pass)
devtools/verify.sh full --box   # + the real-HA test box, run last and alone (never by default; the summary names changed files that need it)
devtools/verify.sh full --no-cache   # run every stage regardless of the result cache (use before a release)
devtools/release_check.sh --skip-tests   # every release check except the test suites

pytest tests/test_cycle_detector.py -v
pytest tests/test_cycle_detector.py::test_function_name -v
python3 -m compileall custom_components/ha_washdata tests/ -q   # syntax check

cd playwright-tests && npx playwright test                      # E2E directly
cd playwright-tests && npx playwright test tests/settings.spec.ts
cd playwright-tests && npx playwright test --ui

node devtools/build_panel.mjs           # REQUIRED after editing www/*.js
node devtools/build_panel.mjs --check   # verify only; non-zero if stale
./devtools/install_hooks.sh             # install tracked git hooks (once per clone)

devtools/release_check.sh               # release preflight (what CI runs)
devtools/release_check.sh --fix         # regenerate artifacts instead of failing
devtools/release_check.sh --full --tag v0.5.6
python3 devtools/docs_check.py          # doc anchors/constants/register ids/deep-dive identifiers/em-dash ratchet vs code

python3 devtools/eval.py run --mode fast     # LOO matcher accuracy on the SHIPPED path (audit F1)
python3 devtools/eval.py compare BASE.json NEW.json   # paired deltas, McNemar, guarded metrics
python3 devtools/closed_loop_eval.py --json OUT.json  # chronological label loop: arms oracle / gate (nobody answers reviews) / review; --compare BEFORE AFTER
python3 devtools/end_gate_eval.py --loo      # ENDING fallback-gate lag/early-end/split (item 329); add --all-formats (diagnostics dumps + user-Contributed, item 465) and --shipped-watchdog; --jobs N (default cpu-1, max 8; rows identical to --jobs 1)
python3 devtools/energy_projection_eval.py   # projected-energy accuracy, LOO (audit PROGRESS-04)
python3 devtools/ml_energy_gate_eval.py      # on-device total_energy promotion gate vs naive and incumbent (audit ML-12)
python3 devtools/terminal_drop_plugpull_eval.py   # dishwasher plug-pull fast finalize, LOO (audit ML-08); --rule off|ungated|guarded
python3 devtools/margin_display_fit.py       # fits the Status card's "~N% sure" knots from an eval.py run (MATCH-DECIDE-15)
python3 devtools/eta_eval.py --all-formats   # first-ETA timing + ETA error by elapsed fraction, LOO (item 475)
python3 devtools/decisive_margin_eval.py --loo   # mid-cycle switch bypass, runner-up exposure; --switching: commit/switch accuracy
python3 devtools/end_gate_eval.py --loo --all-formats --check devtools/end_gate_baseline.json   # exit 1 on an end-gate regression
python3 devtools/end_gate_eval.py --all-formats --new-entry --no-programs --per-appliance   # arms: a new entry / new install / --as-type other; scored on each export's own truth; not with --check
python3 devtools/min_off_gap_eval.py         # min_off_gap split/merge bounds (replays UNMATCHED)
python3 devtools/door_end_eval.py            # PAUSED door-end bar (#524): real ends reached vs mid-cycle quiet spells past it
python3 devtools/start_gate_eval.py <diag.json|history.csv|sqlite:db>   # start gates on a raw idle+cycle history (missed/late/phantom)
python3 devtools/lead_in_eval.py               # stored cycle start vs raw onset on the start-gate manifest (#463)
python3 devtools/playground_parity_eval.py --mode replay   # replay vs the real manager: ends/programs that differ (F7)
python3 devtools/suggestion_loop_eval.py     # apply-all loop per device: fixed point / ladder / oscillation / erased cycles (F10)
python3 devtools/suggestion_churn_eval.py    # suggestions offered per key over each history in order; --arm legacy = 0.6.0 rules (item 637)
python3 devtools/suggestion_evidence_eval.py # clean-cycle programme-length exemption + standby advisory, swept and vs 0.6.0
python3 devtools/duration_ratchet_eval.py    # closed loop: does a programme's learned length shrink when runs end early (#531)
python3 devtools/program_mismatch_eval.py --sweep   # hand-picked program check (#530): false alarms vs wrong picks caught, LOO
python3 devtools/extend_end_eval.py --store S --db DB --entity E   # #536 extension rebuilt from a recorder copy vs the stored tails

python3 devtools/mqtt_mock_socket.py --source <export.json>   # mock MQTT plug into a real HA (web UI :8081)
python3 devtools/mqtt_mock_socket.py --dry-run --source <export.json> --scenario soak --mode silent

cd devtools/testbox && ./up.sh --fresh   # real-HA container test box (see its README.md)
cd devtools/testbox && ./smoke.sh        # one cycle end-to-end on real HA + 22 checks (~4 min)
cd devtools/testbox && ./check_notify_actions.sh   # the notification-ACTION delivery path (~1 min)
cd devtools/testbox && ./check_unload_confirm.sh  # unload confirmation button/service/entity (~3 min)
cd devtools/testbox && ./check_extend_end.sh     # Trim extending a cycle's end from the recorder (#536, ~2 min)
cd devtools/testbox && ./check_clean_restart.sh  # the Clean state across a graceful restart and a crash (~8 min, #500)
cd devtools/testbox && ./hactl.py ws ha_washdata/get_profiles entry_id=<id>   # drive it
```

### Two tiers of test, and what each can prove

`devtools/verify.sh full` is the pre-push run (add `--box` when the change needs a real HA, see below). `run_tests.sh` is the fast, deterministic tier: frozen time, the recorded `cycle_data/` corpus, pure
detection/matching/progress maths. It is where accuracy lives. But **about a third of its modules build
Home Assistant with `MagicMock()`**, and a MagicMock accepts any service call - so code Home
Assistant rejects outright used to pass every test (register item 316: `title: None` killed every
`clear_notification` for months while all ten of the tests covering it passed). Two things close
that gap; keep both working:

- `tests/conftest.py` has an **autouse guard** that replays every recorded service call through
  Home Assistant's real schemas. Do not "simplify" it away - reintroducing item 316 fails 13 tests
  because of it. When adding a notification path, assert on the payload *and* let the guard run.
- `devtools/testbox/` is a **real HA container** (HA `:stable`, pulled again on every `up.sh --fresh`, 2026.11.3 at last
  check; `HA_IMAGE_TAG=beta` for the beta; the in-process test HA
  is pinned to 2026.2.3 - the newest Home Assistant and pytest-homeassistant-custom-component that
  install on the Python 3.13 the suite runs on, so that gap cannot be closed from PyPI here, item
  322) with the working tree bind-mounted in and a notify platform that records every delivered
  payload. It proves delivery, config flow, storage migration, WS API and entity wiring, and it
  found three real bugs in its first hours (items 317, 323, and the corrected 320). Timing there is
  compressed, so it proves behaviour, never minute-accuracy. Read `devtools/testbox/README.md`
  first: the traps are the hardcoded 30 min dishwasher floor, `interrupted_min_seconds`,
  `profile_match_interval` and rescaling a seeded export's clock (item 319).

**When a mocked test would not have caught it, reach for the box.** Two classes are invisible to
the unit tier by construction: anything Home Assistant validates (item 316) and anything that needs
a real `hass` to work at all - notification-action templates only become `Template` objects via
`cv.SCRIPT_SCHEMA`, whose `cv.template` resolves the running instance through `async_get_hass()`,
so under a MagicMock the conversion cannot happen and the bug is unreachable (item 323).

**If a change is worth the slow suite, ask whether it is also worth the box - and if it is, run it
before pushing.** Not every change: the box is minutes, not seconds, and running it on pure maths or
a panel string is waste. Run it when the change touches something only a real Home Assistant can
reject or sequence, which is where "all green, still broken" comes from:

- `async_setup` / `async_unload_entry` / `async_migrate_entry` ordering, or anything spawned from
  them. Under a MagicMock every coroutine is fast and nothing else is competing for the loop.
- A service call, notification payload, or entity attribute - anything HA validates against a schema
  (item 316) or that needs `async_get_hass()` (item 323).
- Config-flow steps, storage migration against a real `Store`, WS API handlers, entity wiring.
- Anything whose failure mode is "the integration still loads, it just does nothing".

**CI covers part of this:** `Checks` (tests.yml) runs the fast suite on every push; `Panel E2E` (e2e.yml)
runs Playwright when the panel, its translations or the specs change; `Real Home Assistant` (testbox.yml)
runs the synthetic box checks + `log_check.sh` (deprecated-API reports, errors, tracebacks) on HA stable
and beta every Monday. The slow suite, the evals and `smoke.sh` need the private recordings and stay
local. The repository is public: standard runners cost nothing, the only budget is concurrency.

`smoke.sh` (~4 min) is the default choice; `check_notify_actions.sh` (~1 min) when the change is
only in the notification-action path. Say in the commit or the report that the box ran and what it
proved - a slow-suite pass alone is not evidence about any of the above.

### Generated files - never hand-edit, always regenerate

| File | Generator | Gate |
|------|-----------|------|
| `www/ha-washdata-panel.min.js`, `www/ha-washdata-card.min.js`, `www/build-manifest.json` | `node devtools/build_panel.mjs` | `devtools/hooks/pre-commit`, `tests/test_panel_build.py`, CI, `release_check.sh` |
| `www/ws-types.d.ts`, `docs/WS_API.md` | `python3 devtools/generate_ws_types.py` | `tests/test_ws_contract.py` |

The `.min.js` files and `build-manifest.json` **are committed** - they are what users download.
`frontend.py` serves a `.min.js` only while its recorded source hash matches the source on disk, so a
forgotten rebuild degrades to the readable file rather than serving stale code. After editing
`www/*.js`, rebuild and commit the artifacts **in the same commit**.

Three gates enforce that: `devtools/hooks/pre-commit` -> the **Checks** CI workflow ->
`release_check.sh`. The hook verifies the **staged** tree (materialises staged blobs into a temp dir),
because the usual miss is rebuilding and then committing only the source. `--no-verify` bypasses it.

`devtools/` declares `"type": "module"`, so any new CommonJS script there must be named `.cjs`.

## Architecture

### Core components

- **`manager.py`** (~10.8k lines) - central orchestrator. Power sensor state changes -> `CycleDetector`,
  async profile matching every 5 min, entity updates. Runs its own long jobs (ML training, health
  recompute) as plain executor/`async_create_task` jobs; the `task_registry` wiring lives in `ws_api.py`.
- **`cycle_detector.py`** (~7.2k lines) - state machine `OFF -> STARTING -> RUNNING <-> PAUSED -> ENDING -> OFF`,
  power thresholds + energy gates, dryer anti-wrinkle, external triggers.
- **`profile_store.py`** (~13.4k lines) - learned profiles + matching pipeline orchestration (numeric
  Stages 1-4 run in `analysis.py::compute_matches_worker`; profile_store adds Stage-5 grouping and
  rebuilds the `MatchResult`). (The live_match ranking-snapshot history was removed in 0.5.8 with
  the ML early commit it trained.)
- **`config_flow.py`** (~260 lines) - minimal HA flow (setup, reconfigure, small options flow). The
  ~100 tunables are edited in the **panel** and persisted via `ws_set_options`, not HA flows.
- **`__init__.py`** (~1.7k lines) - entry point, services, config migration. Every registered service
  needs matching entries in `services.yaml` and `strings.json`, **and a schema in `_SERVICE_SCHEMAS`**
  (enforced by `tests/test_audit_service_schemas.py`); resolve its device with `_service_manager`.

**Pure-statistics per-profile heuristics** (no ML, never raise, surfaced via `ws_get_profiles`):
`compute_profile_health`, `compute_profile_trends`,
`suggest_coverage_gaps`, `compute_profile_advisories`, `compute_envelope_conformance`,
`detect_cycle_artifacts`, `compute_profile_terminal_signature`. Detail in reference 02. Two traps:
**there is no generic "Recommendations" banner** - advisories render per code, and since 0.5.8 the
panel's poor-fit / trend / shape-drift warnings render **only** from `profile_advisories` (register
item 428), so the maintenance-log suppression applies; a new code needs its render path too. Coverage
gaps render on Profiles (measured useful, item 432); profile-group *suggestions* were measured harmful
and deleted - do not re-add them without `devtools/advisory_usefulness_eval.py`. Conformance is
complementary to `MatchResult.confidence`: confidence measures shape *correlation*, conformance
measures absolute *level/spread*.

### Supporting modules

- **`analysis.py`** - NumPy coarse-to-fine alignment, correlation scoring, `compute_dtw_lite`.
- **`spin_rhythm.py`** (#486) - washer spin/heat rhythm events and descriptor (heater blocks,
  mechanical events relative to the drum baseline) and their agreement with a profile's members.
  Pure, NumPy only, never raises.
- **`signal_processing.py`** - resampling + shared energy integration (`integrate_wh`,
  `energy_gap_threshold_s`) and the time-weighted cost math (`integrate_wh_by_price`, `cycle_cost`,
  `compact_price_timeline`; #426). No filtering, **no DTW** (that is in `analysis.py`).
- **`progress.py`** - **single source of truth** for progress / remaining-time / phase /
  projected-energy math. Pure, no HA. `manager.py`'s equivalents are thin wrappers and the Playground
  replay calls the same functions, so the what-if replay is byte-identical to the live estimator.
  Locked by `tests/test_progress_module.py` and the Playground parity tests (there is no separate
  golden snapshot file); **never fork this math**. On washers whose profile ends in a quiet
  anti-crease tail (`envelope["tail_ref"]`, `programme_tail_s`, #486) only the countdown subtracts
  it; progress %, phases, energy and the end gates keep the full expected duration, except the
  anti-crease finalise, which on such a profile opens only on the observed programme end
  (`spin_rhythm.programme_end_quiet`: final spin + quiet tail; MatchContext element 18).
- **`notification_rules.py`** - pure notification *decision* predicates shared by `manager.py` and the
  Playground sim. **Delivery stays in the manager**; only thresholds/gating live here.
- **`match_rules.py`** (audit F7) - the manager's post-match rules as pure functions: program
  switching (initial commit, which an ambiguous winner earns only after `MATCH_AMBIGUOUS_COMMIT_FACTOR`
  x persistence wins; decisive-margin switches; persistent switches by a clear or rising challenger;
  divergence/unmatch reverts), the
  envelope verified pause and its releases, the consistency override, the cycle-end label verdict.
  `manager._async_do_perform_matching` and the Playground replay both call them (the alignment await
  stays in the manager), and the detector's dishwasher match freeze calls the pause release too.
  **Never re-implement a rule in either caller**; `devtools/playground_parity_eval.py` measures it.
- **`learning.py`** - feedback system with confidence tracking. Label provenance in
  `profile_store._AUTO_LABEL_SOURCES` (`auto_match`/`auto_label_post`/`auto_label_service`/
  `auto_label_backfill`): anything in that tuple means "the matcher guessed this", which the
  `original_auto_label` preservation checks consult before overwriting.
- **`phase_catalog.py`** - phase labels mapped to time ranges. Live phase is indexed by the
  **smoothed progress fraction** (not raw elapsed), so the readout survives overrun/underrun.
  Separate from phase-*segmented matching* below.
- The 0.5.1 phase-resolved ETA stack (`phase_segmenter.py`, `phase_match.py`, `enable_phase_matching`)
  was **removed** in 0.5.8 (audit PROGRESS-01/02): it never ran (no profile carried `device_type`), and
  revived it missed its own Phase-0 bar on washers. The live phase readout is `phase_catalog.py`.
- **`suggestion_engine.py`** - `select_clean_cycles()` filters mis-detected cycles first;
  `SuggestionEngine` produces suggestions (the ML-calibrated engine was deleted in 0.5.8, item 424);
  `reconcile_suggestions()` enforces cross-parameter invariants.
- **`playground.py`** - headless, executor-safe backend for the Playground tab. Never touches HA,
  **never raises** (returns `{"error": ...}`). Replays stored cycles through a *fresh* real
  `CycleDetector` + the real matcher - no client-side detection copy. History/optimize run as
  detached, registry-tracked background tasks, chunked across small executor jobs. Reference 09.
  **Replay parity is what every replay harness measures, so keep it exact:** the sim runs the real
  `ProfileStore.async_match_profile` / `async_verify_alignment` through a `_SimStore` view and the
  manager's own `match_rules`, and the live watchdog's keepalives are emulated inside silent
  stretches. Before 0.5.8 top-1 differed from live on 26.5% of matches and a silent soak could never
  split (items 387a/390); until audit F7 the sim kept its own matcher copy (188/1180 calls differed)
  and never set the verified pause (17/176 replays ended differently). Replay figures taken before
  either measured a different matcher and different end gates. The outcome carries `would_label` /
  `label_reason` from the cycle-end label verdict.
- **`history_import.py`** (#344) - turns raw power history into candidate cycles. Same contract:
  pure, executor-safe, hass-free, never raises. A raw HA history **cannot** be fed to one detector
  (it is change-based, so steady 0 W emits no rows and the detector force-stops instead), hence the
  pre-segmentation pipeline `parse_history_csv -> find_activity_blocks -> classify_blocks ->
  densify_quiet_gaps -> ScanRunner/StreamSegmenter`. **Three measured constraints locked by tests,
  do not "simplify" them:** never pre-filter isolated sparse samples (it deletes the terminal 0 W row
  marking each cycle end), trim the leading block edge only (a trailing trim eats a real cycle's
  tail), keep `status == "completed"` as the accept default. Replay runs unmatched, so Smart
  Termination / dishwasher end-spike / dryer anti-crease are inert - documented divergence, not a bug.
- **`task_registry.py`** - in-memory per-`hass` registry of long-running background tasks (Playground,
  process history/reprocess, ML training). Progress/ETA/cancel/reconnect-safe, surfaced as header
  activity pills. **Never run a multi-second op tied only to a WS request** - route it through here.
- **`recorder.py`**, **`features.py`**, **`log_utils.py`** (`DeviceLoggerAdapter`), **`time_utils.py`**,
  **`const.py`** (all config keys and defaults).

### Entity platforms

`sensor.py` (state, matched program, time remaining, progress % with live projected energy/cost,
plus a soft `cycle_anomaly`/`overrun_ratio` that is visible-only and **never a notification**),
`binary_sensor.py`, `select.py`, `button.py`.

### Data flow

```
Power sensor change -> manager._async_power_changed (sync @callback) -> CycleDetector.process_reading
  -> [match tick: profile_match_interval, 5 min default, halved until the first commit]
     ProfileStore.async_match_profile (executor-offloaded NumPy) -> match_rules -> detector
  -> one entity refresh per power event
  -> [on cycle end] one complete-cycle match + label_verdict -> learning feedback loop
     (one coalesced store write, item 456)
```

### Data persistence

`homeassistant.helpers.storage.Store` (JSON). Profiles, cycle history, phase catalog, detected
cycles, `profile_groups`, `suggestions`, per-cycle `ml_review`, `ml_model_versions`. Since v19 a
stored cycle's `trace_codec.COMPACT_CYCLE_FIELDS` (`power_data`, `debug_data`, the kept import tail
`tail_cut_trace`, the keepalive list `synthetic_offsets`) and every envelope sit in the file as compact JSON text
(`trace_codec.py`, encoded and decoded only by `WashDataStore`, imports and the restore point);
never read the file directly without `trace_codec.decode_store_payload`.

**Three cycle lists, three different claims about a cycle** - mixing them up loses user data or fakes
provenance:

| | `past_cycles` | `reference_cycles` | `backfill_cycles` |
|---|---|---|---|
| origin | observed live | community-store download | replayed from raw history (#344) |
| trust | real | community download; **reference shape only in a profile with none of your own** (`_effective_golden_flags`, audit STORE-04), quality-gated + content-deduped on download | auto-detected, unverified |
| shapes envelopes + matching once labelled | yes | yes | yes |
| lifetime energy / cycle count, ML training, feedback queue | yes | no | no |
| shareable to the store | golden only | no | never |
| kept | every cycle with its full trace (no retention cap since 0.5.8, item 463) | all | all (capped per import) |

**Two views over those lists, not interchangeable:**

- `iter_stored_cycles()` / `find_stored_cycle(id)` - **everything**. Every "find a cycle by id" lookup
  goes through these. Do **not** open-code a `past + reference` union: profile GC and sample repair
  delete or re-point a profile whose `sample_cycle_id` resolves to nothing, so one forgotten list
  silently destroys an import-only profile.
- `iter_evidence_cycles()` - **only what the user allows to shape a profile**
  (`CONF_PROFILE_EVIDENCE_SOURCES`). Every reader that answers "what does this profile look like"
  goes through it and must agree: envelope build, matcher snapshot pool (live and Playground),
  `_select_reference_cycle_id`, `has_real_profiles`, and the per-profile statistics the detector is
  fed (pause catalogue, terminal signature and spins, duration resolution, unmatchable checks).

**Never gate GC or a lookup on the evidence view.** An excluded cycle is still a stored cycle. Usage
statistics are likewise not evidence. An empty/unknown selection falls back to all three - a setting
must not be able to make every profile unmatchable.

## ML Subsystem (experimental, gated)

`ml/` adds ML **alongside** the proven detection/matching code - it never replaces it. NumPy-only, no
sklearn/torch/scipy at runtime. Baselines are trained offline in the `/root/ml_washdata` lab and
shipped as base64 blobs; on-device training writes specs into the profile store and **never touches
the baseline files**. Full detail in reference 07.

**Feature flags (`const.py`):** `SHOW_ML_LAB` (panel ML insights + the consolidated **ML Training**
tab), `ENABLE_ML_TRAINING`, and the per-device `CONF_ENABLE_ML_MODELS`
(`ml_models_enabled(options)`, default off) which gates feeding ML into live decisions.

**Two gated runtime consumers** of `CONF_ENABLE_ML_MODELS`, plus the energy projection:

1. **ML end-detection guard** - asymmetric anti-premature-stop: can only **defer, never end early**.
   **Frozen off by `ENABLE_ML_END_GUARD = False`** whatever the device option (audit ML-05: 0
   premature ends prevented on 292 replayed cycles, washer median lag +5.3 min). The code stays;
   its tests patch the flag on.
2. **Terminal-drop fast finalize** - pure statistics, no trained model. **Asymmetric, the opposite of
   the end-guard: it can only ever shorten the wait**, and only for an anomalously-early drop on a
   *familiar* cycle (peak within the learned range, else it may be a NEW program and is deferred).
   **Dishwashers get it without the option** (`TERMINAL_DROP_DEFAULT_ON_DEVICE_TYPES`, audit ML-08),
   but on that path only with a committed, unambiguous match or a hand-picked program
   (`detector_config.terminal_drop_may_fire`): ungated it split a real unmatched cycle.

The `total_energy` regressor (live projected energy) is the **only head trained on-device**, and
the one trained head with a live consumer. **Removed in 0.5.8** (maintainer decisions 2026-10-04,
register item 210 moot): the ML early match commit (audit ML-01/02: 31% of its commits wrong) with
its `live_match` model, training head and ranking snapshots; the ML quality gate (ML-06: 0 fires on
eligible cycles) and the quality head's training (ML-10: untrainable on any real install); on-device
training of the `end` head, whose consumer stays frozen (ML-11: the classifier gate promoted worse
models on 4-7 held-out positives); the `remaining_time` regressor with its progress blend and
`ENABLE_ML_REMAINING_TIME` (ML-07: worse than naive on 7 of 8 installs); the matcher weight tuner (MR-10: never
promoted on a real export) with `revert_matching_config` and `matching_config`. Storage v17 drops
their stored state. Do not re-add any of them without a replay that beats what they replaced.

Panel `ml_health` goes through `resolve_scorer` directly and is **not** gated on
`CONF_ENABLE_ML_MODELS` (its "Cycle health" chip and review-queue role were removed in 0.5.8, item 426;
the per-cycle score is still computed, by the shipped quality baseline). The ML Training tab lists
only capabilities with a live consumer.

**Modules:** `engine.py` exposes `resolve_scorer(capability)` (the shipped classifier baselines) and
`resolve_regressor(capability, store)` (on-device regressors). **All ML inference must go through
them** so trained models are actually used. `trainer.py` (ridge fit + spec scoring), `training_task.py`
(prefix dataset + promotion of `total_energy`), `feature_extraction.py`.

**Promotion discipline:** the regressor promotes only when all three hold, on the same held-out
rows: its MAE beats the naive elapsed/expected baseline by `ML_TRAINING_REGRESSION_MARGIN`, it is
strictly below the incumbent model's MAE (audit ML-12), and there are at least
`ML_TRAINING_MIN_HOLDOUT_CYCLES` held-out cycles (PROGRESS-16). Keep all three. (The classifier
AUC/balanced-accuracy gate went with classifier training in 0.5.8.) Revert via `revert_ml_models`.

**Coupling contract with the lab:** each model's `FEATURE_COLUMNS` and the standardized-logistic
scoring math are duplicated in `wash_ml/*` and **must stay byte-identical**.
`tests/test_ml_models.py` + `tests/test_ml_feature_extraction.py` are the gate and must pass after
any promotion. The integration is self-sufficient at test/run time (parity fixtures ship in `ml/`).

## Critical Rules

### Dependencies

**NumPy only** - no SciPy, scikit-learn, or other ML libraries in the runtime, `ml/` included. Verify
`manifest.json` before adding any dependency. (The offline lab may use sklearn/torch; none ships.)

### Datetime and energy

- **Always `dt_util.now()`** for timezone-aware datetimes, never `datetime.now()`. For any
  **interval** (elapsed, `dt`, durations, timers) use `time_utils.utc_now()` and `dt_util.as_utc()`:
  two aware datetimes sharing HA's one ZoneInfo subtract on wall-clock fields, so local stamps are
  an hour off across a DST change (audit DETECT-01: a spring-forward soak split a wash). The
  detector converts every reading to UTC at `process_reading`; keep `as_local` for display and
  quiet-hours only.
- All time/energy calculations must be dt-aware (timestamps, not sample counts).
- Energy integration: a **stored** cycle's `energy_wh` (cycle end, add, trim, merge, split, history
  import, the v18 migration) goes through `signal_processing.integrate_cycle_wh` (each reading held
  to the next, only gaps > 1 h dropped; #498: the median gap rule stored 429 Wh of a 1566 Wh cycle on
  a change-only plug). The end gates, cost weighting and ML features keep `integrate_wh(ts, power,
  max_gap_s=...)` + `energy_gap_threshold_s(ts)`. **Do not reintroduce an inline integral.**

### UI localization

- **No inline UI strings in Python** - labels/descriptions go in `strings.json` and
  `translations/en.json`. Key format `step_name.data.field_name` / `step_name.description`.
- **Every user-visible panel string goes through `_t(key, vars, fallback)`** - no raw English in HTML
  templates, `title=`, `placeholder=`, `aria-label=`, settings schema labels/docs/intros, or tooltips.
  The English value goes in `translations/panel/en.json` as canonical source and as the `_t()`
  fallback. Only exception: the hardcoded `'WashData'` brand name.
- **`_t()` HTML-escapes every substituted var** (audit UI-21: a translated string put typed
  search text into the page raw). Wrap a var that is markup on purpose in `_html(...)`; use
  `_tText(...)` for a sink that escapes itself or is plain text (toast, confirm modal, native
  `confirm()`, `title`/`aria-label` through `_esc`, `textContent`), or the value is escaped twice.
  Pass raw values, not pre-escaped ones.
- **Plurals:** a numeric `count` (else `n`) var selects `key_<category>` via
  `Intl.PluralRules(lang)`, then `key_other`, then the plain key. Add `key_one`/`key_other` to
  `en.json` and every category each language needs (`_few`/`_many` for pl/cs/ru, ...); keep the
  plain key as the fallback.
- Settings schema strings auto-resolve at render time (`setting.{key}.label`, `setting.{key}.doc`,
  `section.{id}.label`, `section.{id}.intro`, `setting_group.{slug}.label`) - adding the key to
  `translations/panel/en.json` is all that is needed.
- Artifact detail strings from Python must return `detail_key` + `detail_params` alongside the English
  `detail` fallback.

**NEVER machine-translate - hard rule, no exceptions.** Do not run `translate.py` (or any machine
translator) for ANY keys, panel or HA-layer. It produces domain-wrong output (sports for "match",
lumber for "logs", CV for "Resume") and has corrupted the translation files before. **ALL**
translations, every language and namespace, are produced by Claude subagents with explicit domain
context (group by language family, deep-merge, preserve placeholders, no em dash).

Panel translations live in `translations/panel/{lang}.json`, served directly by `frontend.py` - **no
build step, no bundle**. `strings.json` = `translations/en.json` for HA keys. After adding/removing
keys, run `python3 devtools/sync_translations.py` (structure sync only: removes deprecated HA-layer
keys, network-free, does not touch `translations/panel/`), then translate new keys via subagents.
English-only new keys in other languages are hassfest-safe in the meantime. Community corrections
arrive via [GitLocalize](https://gitlocalize.com/repo/10819) as PRs; merge them normally.

### CHANGELOG style

- **Every release opens with the badge row** (donate, docs, chat, translate, store; copy it from the
  previous release): the section is pasted as the GitHub release, which Home Assistant's update dialog
  shows. `release_check.sh` fails without it.
- **Then a `### TL;DR`** - a handful of bullets, a few words each. It is
  **rewritten as a whole** every time an entry is added, not appended to: merge and re-cut the bullets.
- **Entries are direct and concise, not stories.** Symptom, cause, fix. Keep measured numbers, the
  issue link, and the `Thanks to @user` credit; cut the narration and the case history.
- **No em dash characters anywhere** (repo-wide rule). `->` and `→` are fine.

### Home Assistant patterns

- `async_update_entry` for config entry modifications.
- Tunables in `entry.options`, identity keys in `entry.data`.
- Debug entities gated behind `expose_debug_entities`.
- **32KB limit on HA event data** - always exclude `power_data`, `debug_data`, `power_trace`.

### Config migration safety

Deterministic and idempotent; never drop user data (cycles, labels, corrections); add tests with
old-schema fixtures. **Two separate layers, tested separately:**

1. **Config entry migration** - `async_migrate_entry` in `__init__.py`, schema v1->3.15. The version
   lives in `const.py` (`CONFIG_ENTRY_VERSION` / `CONFIG_ENTRY_MINOR_VERSION`), which the flow class,
   every stepwise block and the one-pass legacy migration all read: a bump is that constant plus one
   new migration step. Tested in `tests/test_migration_harness.py`.
2. **Storage migration** - `WashDataStore._async_migrate_func` in `profile_store.py`, v1->19
   (`STORAGE_VERSION` in `const.py`). Tested in `tests/test_migration_v032.py`. Call
   `_async_migrate_func(old_version, 1, data)` **directly** - do not go through
   `ProfileStore.async_load()` (needs file I/O).

   ```python
   store = WashDataStore(_make_hass(), STORAGE_VERSION, f"{STORAGE_KEY}.test")
   result = await store._async_migrate_func(12, 1, data)
   ```

   Per-version steps are listed in reference 02 / the register. Recent: v9->v10 `reference_cycles`,
   v10->v11 marker-only (phase-profile cache self-populates on next envelope rebuild), v11->v12
   `backfill_cycles` (additive `setdefault`), v12->v13 marker-only
   (`BANKED_TAIL_REPAIR_KEY` set so the one-time banked-tail duration repair runs once), v13->v14
   marker-only by **assignment** (re-arms that repair after its #424 correction; v13 had already
   cleared the key), v14->v15 pure data repair (review-queue answers stamped `manual`, audit
   MANAGER-01; idempotent), v15->v16 review-queue cleanup (drops pending requests the item-433
   rule would not raise; records no answer; idempotent), v16->v17 drops the state of the ML parts
   removed in 0.5.8 (`match_ranking_history`, `matching_config`, every model record but
   `total_energy`'s; no cycle or label; idempotent), v17->v18 re-integrates past/backfill
   `energy_wh` with `integrate_cycle_wh` (#498; cost follows, meter and lifetime untouched) and arms
   `CYCLE_ENERGY_REBUILD_KEY`, which the manager consumes after setup by rebuilding every envelope
   (#495 `avg_energy`); imports of older exports do the same. v18->v19 compact traces on disk
   (`trace_codec`): `WashDataStore` writes each stored cycle's `power_data`/`debug_data` and each
   envelope as one string of compact JSON text (bit-identical values) and decodes on load, imports
   and the restore point decode too, so memory, exports and the WS API only ever hold the decoded
   values; the step itself only decodes text an older build wrote back.

## Matching Pipeline

All scoring constants live in `const.py` under "Matching pipeline scoring constants" (`MATCH_*`).
Tuning provenance, A/B tables and measured accuracies are in reference 02 and
`devtools/dtw_ab_eval.py` - not repeated here. **`dtw_ab_eval.py` does not run the shipped matcher**
(audit MATCH-EVAL-01: no envelope templates, partial config); measure matcher changes with
`devtools/eval.py`, which drives `ProfileStore.async_match_profile` leave-one-out with the config a
real `WashDataManager` builds, and use `end_gate_eval.py --loo` (in-sample flatters confidence).

**Every harness a tuning claim rests on must be committed.** Item 306's 427-cycle end-lag
measurement was not, so when a review round proposed tightening that same gate there was no way to
judge it and the change shipped on reasoning alone (register item 329: re-measured, it was pure
cost, and the sibling change to the mid-cycle switch bypass was measured actively *worse*).
`dtw_ab_eval.py` scores **complete** cycles only, so it cannot judge the ENDING gate, the prefix
guard, or the mid-cycle switch - a byte-identical result there is not evidence about any of them.
Use `end_gate_eval.py`, `prefix_guard_eval.py` and `decisive_margin_eval.py` for those.

- **Stage 1 - Fast Reject:** duration ratio outside `[min_duration_ratio, max_duration_ratio]`
  (0.10x-1.8x, some device types override the min). The **lower** gate is inert for ranking
  (it never removed a true candidate on the corpus) but is kept because real cycles run as
  short as 0.148x their profile mean; the **upper** one was 1.5x and deleted the true
  candidate on 2.3% of folds (register item 311).
- **Stage 2 - Core Similarity:** `MATCH_CORR_WEIGHT * max(0, corr) + (1 - MATCH_CORR_WEIGHT) * mae_score`
  (45% correlation / 55% MAE). The MAE is expressed **relative to the current cycle's peak**, so the
  same proportional error scores equally on low- and high-power appliances. Below
  `MATCH_KEEP_MIN_SCORE` is discarded.
- **Stage 3 - DTW-lite refinement:** top `MATCH_DTW_REFINE_TOP_N` candidates whenever
  `dtw_bandwidth > 0` (not gated on ambiguity), Sakoe-Chiba band, blended
  `MATCH_DTW_BLEND * core + (1 - blend) * dtw`. `dtw_mode`: `scaled` / `ddtw` / `ensemble` (default)
  / `legacy`.
- **Stage 4 - duration/energy agreement:** `(1 - dur_w - en_w)*shape + dur_w*dur_agreement +
  en_w*energy_agreement`, `agreement = 1/(1 + |ln(observed/expected)|/scale)`. The **duration**
  term instead uses a Gaussian `exp(-0.5 (ln r / scale)^2)` on a **completed** cycle
  (register item 307); energy stays Lorentzian. **The scoping is load-bearing** - mid-cycle
  the observed duration is a prefix, and the sharp kernel costs -6.4pp at 60% elapsed. Weight and scale move
  **together** (a sharper scale with higher weight separates near-duplicates; raising weight alone was
  net-negative). `energy_agreement` uses mean power by default, **integrated energy** for
  `washing_machine`/`washer_dryer` via `energy_mode`. On a **completed** integrated-mode match the
  candidate's expected energy is the median of its own cycles (`envelope["energy_ref"]`, item 497,
  `MATCH_ENERGY_REF_MIN_CYCLES`), not the warped envelope's mean x duration; mid-cycle keeps the
  template value (the prefix variant was measured and caused early washer ends).
  **Washers only (#486):** a fourth term, `MATCH_SPIN_WEIGHT` x the
  spin/heat rhythm agreement (`spin_rhythm.py`: programme end, heater minutes, spike-pair vs
  sustained intermediate spins, final spin), graded against the members' events stored on the
  envelope as `spin_ref`; the other three weights scale by `1 - MATCH_SPIN_WEIGHT`. The query's
  events come from the RAW trace (`spin_trace`; the 5 s grid smears 2 s spikes). Skipped unless
  every candidate has a `spin_ref` (pre-#486 envelopes gain one at their next rebuild). Mid-cycle the
  end gates' ranking keeps it off (`MATCH_SPIN_WEIGHT_IN_PROGRESS` 0.0: 0.2 moved 67 of 336 replayed
  washer ends); the live member ranking that drives the shown program and switching uses
  `MATCH_SPIN_WEIGHT_IN_PROGRESS_DISPLAY` (0.2, washing machines only).
- **Nearest-member templates (#486, washers/washer-dryers/dryers):** a profile with >=
  `MATCH_MEMBER_MIN_CYCLES` shape cycles is scored on its template AND its `MATCH_MEMBER_MAX` most
  recent cycles (`build_match_snapshots` attaches them as `members`); the worker collapses them to
  one candidate per profile (mean of the best two) **before** the margin is read, so the margin is
  always between profiles. **Live, the end gates must not read the member scores**
  (`MATCH_MEMBER_LIVE_GUARD`, register items 555/567): unguarded they added 3 washer splits and 2
  dryer ends > 5 min early, because a profile with many members wins a novel or thinly trained
  programme's prefix; a guard that mixed the two rankings (forced ambiguity on disagreement, the
  longer duration) ended 32 cycles later instead. The worker re-scores the single-template path
  live and the store hands the end gates THAT ranking as a match of its own
  (`ProfileStore._single_template_gate` -> `MatchResult.gate_profile` / `gate_confidence` /
  `gate_expected_duration` / `gate_ambiguous` / `gate_prefix_full_shape`), i.e. what they read with
  members off; `is_ambiguous` stays the member ranking's own margin for the switching rules. The
  manager and the Playground both go through `match_rules.detector_inputs`; never feed
  `MatchContext` member-based fields. The one member-derived input is element 17
  (`GateInputs.run_expected`): the GATE profile's two energy-nearest members' programme
  durations, only when they agree, floored at 0.8x, never on an ambiguous match, and read
  shorten-only by the Smart Termination bar, the late shortening and the deferral. Following a "confirmed" member winner
  (`MATCH_MEMBER_GATE_CONFIRM`) is off: it split a 1-cycle programme at the margin. Live cost:
  only `MATCH_MEMBER_LIVE_PRESCREEN` members per profile (cheap vectorised pre-score) get Stage 2,
  decimated by `MATCH_MEMBER_LIVE_DECIM` (~1.8x a single-template match instead of ~4x).
- **Stage 5 - profile groups (shipped, hierarchical):** the user groups near-duplicate profiles.
  `_grouped_snapshots` returns the snapshots **unchanged** and only maps each **cohesive** group
  (pairwise envelope correlation >= `GROUP_MIN_COHESION`) to its members; loose groups are not mapped
  at all. Every member is scored **on its own curve**, and `collapse_group_candidates` forms the
  family afterwards, keeping the best sibling's record under the `__group__` name. Until #400 this
  method averaged the member curves into one aggregate snapshot; that curve belonged to no member
  (half-height heating block, an energy figure neither reaches) and cost the family the
  program-level match before Stage 5 could choose. **Do not reintroduce the aggregate snapshot.** If
  a group wins,
  `_stage5_pick_member` picks by **integrated-energy agreement** (peak is the flat heating-element
  draw and mean power is diluted by longer hot cycles; integrated energy is what separates
  temperature). Three safeguards, all applied on a group win *before* the result is built: the
  top-level ambiguity gate, the member-fit backstop (`member_fit < 0.55 * best["score"]`), and the
  overrun guard (`current_duration > best_duration * 1.05`). The last two set `is_ambiguous`, which
  blocks Smart Termination (register item 214) and every label path: both cycle-end gates and
  `auto_label_cycles` check `is_ambiguous` as well as `label_confidence` and the margin (item 387b/c;
  until 0.5.8 they read only the last two, so these safeguards never stopped a label).
  **The additive tie-break `_stage5_rerank` was tried and rejected (hurt net, redundant with Stage-4).
  It survives only in `devtools/dtw_ab_eval.py` as a documented negative result - do not re-add it.**
  Design rationale: register item 99 and
  `docs/superpowers/specs/2026-08-14-cycle-variant-discrimination-design.md` (Phase 0.5; gitignored,
  local only).

**Match confidence** = the top candidate's final blended pipeline score (`best["score"]`), 0-1. It is
a similarity score, **not a calibrated probability**. **Ambiguity:**
`is_ambiguous = (top1 - top2) < MATCH_AMBIGUITY_MARGIN`.

**Prefer the margin over the confidence for any new gate** (register item 305): measured over
the corpus, `confidence` predicts correctness at AUC 0.625 on completed cycles and only
**0.535 mid-cycle**, where the margin reaches 0.792 / 0.773. Mid-run the absolute score is
close to useless because a prefix of a long programme resembles a *finished* short one.
Two constants already follow from this and are deliberately separate:
`MATCH_DECISIVE_MARGIN` (0.12) lets a mid-cycle switch skip the persistence wait, and
`MATCH_LABEL_MIN_MARGIN` (0.08) is required before a finished cycle is auto-labelled.
`MATCH_AMBIGUITY_MARGIN` itself must stay at 0.05 because it also reaches the detector and
gates Smart Termination - widening it defers cycle ends (item 306).

**On a Stage-5 group win there are two confidences, and they are not interchangeable.**
`MatchResult.confidence` stays the winning *group's* score, because the end-detection consumers are
calibrated against it. The chosen member's own score is `member_confidence`, and everything that
**labels or persists** must go through `MatchResult.label_confidence` = `min(confidence,
member_confidence)`. Using `confidence` to gate a label is register item 206: the cycle got labelled
with a member the matcher was far less sure of than the number suggested.

**Every auto-label goes through `profile_store.label_verdict(result, floor)`** (margin >=
`MATCH_LABEL_MIN_MARGIN`, not `is_ambiguous`, `label_confidence >= floor`). At cycle end the manager
runs **one complete-cycle match** and labels from it (audit MATCH-DECIDE-02); the last live tick is
a prefix match whose winner differed from the complete one on 17.5% of cycles. The live `program`
is display only. Do not reintroduce a second cycle-end label path.

**Prefix guard (item 491):** the #364 prefix-fit term (`is_prefix_ambiguous`, Stage 6) was removed in
0.5.8: since #400 the matcher already scores a running cycle on each candidate's truncated curve, so
the term never fired at a split moment (0/713 genuine ends, 0/7 quiet positives) and cost half the
matcher's CPU per live match. The only prefix flag left is `is_prefix_ambiguous_full_shape` (#288,
anti-crease finalize only), composed only by `profile_store._match_prefix_ambiguity`; MatchContext
element 7 is a retired always-False slot. Do not re-add a prefix guard without
`devtools/prefix_guard_eval.py --quiet-cuts --sweep` showing catches where splits happen.

## Known Technical Debt

`docs/internal/register/OPEN.md` is the live tracker (one short row per open item, owner, detail
below) - read it there rather than duplicating status here. Closed items and their history are in
`register/ARCHIVE.md` (append-only, ~850 KB: grep it by item number, do not read it whole). The old
`.dev_notes/` folder is deprecated - do not rely on it.

## Internal Reference Documentation

`docs/internal/INTEGRATION_REFERENCE.md` is canonical for the module map and subsystem summaries. The
**discrepancy & tech-debt register** (`docs/internal/register/OPEN.md` + `ARCHIVE.md`, split out in
audit DOCS-03) is the single source of truth for known bugs, dead code, naming traps, and doc
inaccuracies.

**Maintenance rule (critical):** every time a bug is fixed, a feature is added, a constant changes
value, a module grows significantly, or a naming trap is resolved, **update the register**: a fixed
item leaves OPEN.md and gets its full row at the top of ARCHIVE.md as `FIXED` with the commit hash;
a new open item gets the next free id (unique across both files, `docs_check.py` enforces it) and a
row of at most 300 characters in OPEN.md with its detail below; a change that closes nothing gets a
`FIXED`/`NOTE` row at the top of ARCHIVE.md. Update module map line counts if a file grows by >100
lines.

Deep-dives under `docs/internal/reference/` are supplementary; the register is what matters most to
keep current.

## Key Design Conventions

- All HA code is async/await; CPU-intensive NumPy work is offloaded to executor threads.
- Use `DeviceLoggerAdapter` for all logging in `manager.py` and `profile_store.py`.
- `scripts/` is a git submodule (`ha_integration_translator`) - `git submodule update --init`.
- Tests reproduce specific GitHub issues (`test_issue_*.py`) - maintain this pattern for bug fixes.
- Mark new pytest tests `slow` if they replay `cycle_data/` traces, fan out over many cycles, or
  take >1.5s (`pytestmark = pytest.mark.slow` at module level). A real in-process boot through
  `hass.config_entries.async_setup` is under 1 s: use the `setup_washdata_entry` fixture
  (`tests/conftest.py`) rather than a MagicMock hass. `pytest-timeout` is 60 s per fast test and
  1800 s per slow one; a new `hass = MagicMock()` site fails
  `tests/test_audit_testing_07_no_new_magicmock_hass.py` (allow-list, `--update` to rewrite).
- **Playwright E2E** in `playwright-tests/` covers the panel across chromium + mobile-chrome. When
  adding panel features, add or update the matching spec. Minification is a real transform, so
  `--e2e-min` (port 4568, so `reuseExistingServer` cannot hand the run a stale readable-source server)
  is part of `--all` and `release_check.sh`.
