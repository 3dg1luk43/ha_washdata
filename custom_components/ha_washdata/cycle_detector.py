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
"""Cycle detection logic for WashData."""

from __future__ import annotations

import itertools
import logging
import math
import traceback
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any, Callable, cast
import numpy as np

from homeassistant.util import dt as dt_util

from . import match_rules
from .log_utils import DeviceLoggerAdapter
from .time_utils import SYNTHETIC_OFFSETS_KEY, utc_now
from .const import (
    DEFAULT_ANTI_WRINKLE_EXIT_POWER,
    TERMINAL_BLIP_MIN_W,
    TERMINAL_BLIP_QUIET_MIN_S,
    TERMINAL_BLIP_RATIO,
    TERMINAL_EVENT_PEAK_FRAC,
    TERMINAL_EVENT_MAX_PEAK_FRAC,
    TERMINAL_QUIET_MIN_S,
    DISHWASHER_QUIET_RELEASE_TERMINAL_MARGIN,
    ANTI_WRINKLE_ELIGIBLE_REASONS,
    USER_PAUSE_MAX_S,
    EndGate,
    TerminationReason,
    STATE_OFF,
    STATE_DELAY_WAIT,
    STATE_STARTING,
    STATE_RUNNING,
    STATE_PAUSED,
    STATE_ENDING,
    STATE_FINISHED,
    STATE_ANTI_WRINKLE,
    STATE_INTERRUPTED,
    STATE_FORCE_STOPPED,
    STATE_UNKNOWN,
    STATE_IDLE,
    DEVICE_TYPE_WASHING_MACHINE,
    DEVICE_TYPE_DRYER,
    DEVICE_TYPE_WASHER_DRYER,
    DEFAULT_MAX_DEFERRAL_SECONDS,
    DEFAULT_DEFER_FINISH_CONFIDENCE,
    DEFAULT_SMART_TERMINATION_DURATION_RATIO,
    DISHWASHER_END_SPIKE_MIN_PROGRESS,
    DOOR_END_PAUSED_MIN_RATIO,
    DOOR_END_PAUSED_MIN_RATIO_BY_TYPE,
    DISHWASHER_END_SPIKE_QUIET_RELEASE_SECONDS,
    DISHWASHER_END_SPIKE_WAIT_SECONDS,
    DISHWASHER_SMART_TERMINATION_DEBOUNCE_SECONDS,
    SMART_TERM_TAIL_MAX_RATIO,
    SMART_TERM_TAIL_MIN_POINTS,
    SMART_TERM_TAIL_WINDOW_FRAC,
    SMART_TERM_TAIL_WINDOW_MIN_S,
    SMART_TERM_TAIL_WINDOW_S,
    WASHER_SMART_TERMINATION_DEBOUNCE_MAX_SECONDS,
    STARTING_PAUSED_TRUE_OFF_TIMEOUT_SECONDS,
    DISHWASHER_MATCH_FREEZE_QUIET_SECONDS,
    DISHWASHER_MIN_CYCLE_DURATION_S,
    TERMINAL_DROP_OFF_DELAY_SECONDS,
    ENDING_HARD_FINALIZE_RATIO,
    ENDING_HARD_FINALIZE_MIN_QUIET_S,
    GATE_CADENCE_MEDIAN_FACTOR,
    END_GATE_LATE_RATIO,
    resolve_end_gate_late_ratio,
    END_GATE_LATE_SECONDS,
    END_GATE_HAZARD_MARGIN,
    END_GATE_HAZARD_MIN_CYCLES,
    END_GATE_HAZARD_POSITION_SLACK,
    STANDBY_BAND_FINALIZE_DEVICE_TYPES,
    STANDBY_BAND_TERMINAL_EVENT_DEVICE_TYPES,
    STANDBY_BAND_MIN_RATIO,
    STANDBY_BAND_LOOSE_MIN_RATIO,
    STANDBY_BAND_NEAR_STOP_FACTOR,
    STANDBY_BAND_NEAR_STOP_W,
    DEVICE_TYPE_DISHWASHER,
    TERMINAL_QUIET_CAP_S,
    TRUSTED_LENGTH_FLOOR_FRAC,
    STANDBY_BAND_WINDOW_S,
    STANDBY_BAND_MAX_FRACTION,
    STANDBY_BAND_FLATNESS_FRACTION,
    STANDBY_BAND_FLATNESS_FLOOR_W,
    DEFAULT_ANTI_CREASE_FINALIZE_RATIO,
    ANTI_CREASE_FINALIZE_RATIO_MIN,
    ANTI_CREASE_FINALIZE_RATIO_MAX,
    DEFAULT_CURVE_PREROLL_SECONDS,
    DEFAULT_CURVE_PREROLL_THRESHOLD_W,
    CURVE_PREROLL_MAX_SECONDS,
    PREROLL_CHAIN_BREAK_SECONDS,
    ANTI_CREASE_CONFIRM_WINDOW_S,
    ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC,
    ANTI_CREASE_TERMINAL_MATCH_FRAC,
    ANTI_CREASE_SPIN_WAIT_MAX_RATIO,
    ANTI_CREASE_REST_DEVICE_TYPES,
    ANTI_CREASE_REST_FACTOR,
    ANTI_CREASE_REST_WAIT_MAX_RATIO,
    ANTI_CREASE_PROGRAMME_END,
    ANTI_CREASE_PROGRAMME_END_DEVICE_TYPES,
    ANTI_CREASE_PROGRAMME_END_QUIET_S,
    ANTI_CREASE_PROGRAMME_END_SPIN_GAP_S,
    ANTI_CREASE_PROGRAMME_END_MIN_RATIO,
    ANTI_CREASE_PROGRAMME_END_QUIET_FACTOR,
    ANTI_CREASE_PROGRAMME_END_HEAD_FACTOR,
    ANTI_CREASE_PROGRAMME_END_HOLD_S,
    ANTI_CREASE_PROGRAMME_END_EVAL_S,
    ANTI_CREASE_PROGRAMME_END_PULSE_SPIN_FRAC,
    ANTI_CREASE_PROGRAMME_END_NO_PULSE_QUIET_S,
    ANTI_CREASE_PROGRAMME_END_DENSE_INTERVAL_S,
    ANTI_CREASE_PROGRAMME_END_DENSE_SHARE,
    QUIET_PULSE_DEVICE_TYPES,
    QUIET_PULSE_MAX_S,
    RUN_EXPECT_FLOOR_RATIO,
    RUN_EXPECT_GATES,
    MAX_PLAUSIBLE_PROGRAMME_S,
    FLAT_POWER_STOP_DEVICE_TYPES,
    FLAT_POWER_STOP_WINDOW_S,
    FLAT_POWER_STOP_TOLERANCE_W,
    FLAT_POWER_STOP_TOLERANCE_FRACTION,
)
from . import spin_rhythm

#: How often a run past 8 h re-reads the device's longest learned programme (#502).
_CAP_PROVIDER_REFRESH_S = 600.0

# The dishwasher end-spike wait window is shared between two code paths
# (Smart Termination's wait branch and _should_defer_finish's no-end-spike
# branch).  They MUST release the cycle at the same instant - sanity-check
# that the constants module loaded a sensible value rather than allowing the
# paths to silently drift if one was changed and the other forgotten.
if DISHWASHER_END_SPIKE_WAIT_SECONDS <= 0:
    # Runtime check (not assert: asserts are stripped under python -O).
    raise ValueError("DISHWASHER_END_SPIKE_WAIT_SECONDS must be positive")

# Opt-in ML end-detection guard (Stage 6). When the manager injects an
# end-confidence provider (only when the user enabled ML models for the device),
# the cycle-end model can defer a *normal* completion if it judges the current
# low-power event to be a pause rather than the true end. This is intentionally
# asymmetric: it can only *delay* a completion, never end a cycle early, and it
# is bounded, so a wrong model can slow a finish but can neither stop one early
# nor hang the cycle. Force-stop / smart-termination / user paths never consult
# it. Overridable emphasis lives here rather than const.py to keep the guard
# self-contained (it is detector-internal policy, not user configuration).
ML_END_GUARD_MIN_CONFIDENCE = 0.5        # P(true end) below this -> treat as a likely pause
ML_END_GUARD_MAX_DEFER_SECONDS = 1800.0  # cap the extra wait the guard may add (30 min)
# The opt-in ML end-guard / terminal-drop providers rebuild the trace and run
# inference on every ENDING-phase evaluation. During a long quiet tail (e.g. a
# dishwasher's up-to-1h soak) that is wasteful, so recompute at most this often
# (data-clock seconds). Safe to cache: the guard only ever *defers* and terminal
# drop only ever *shortens*, so both tolerate a value up to this window stale.
ML_PROVIDER_THROTTLE_SECONDS = 30.0

#: Half ``match_interval`` until the first commit (audit LIVE-17, register item 404).
#: A module flag so ``devtools/eta_eval.py --pre-404`` can replay the old cadence
#: without touching ``_match_committed``, which the dishwasher end holds read
#: (register item 722).
HALVE_UNCOMMITTED_MATCH_INTERVAL = True
# ENDING energy gate vs a flat standby (audit DETECT-08, item 95 residual). The
# gate's bar is end_energy_threshold x 3600 / off_delay as a MEAN power (1.0 W at
# 180 s, 0.1 W at 1800 s), so a standby sitting between that bar and the stop
# threshold pinned it forever: an unmatched cycle ran to the 8 h cap. A window is
# a flat standby when every reading of the last max(off_delay,
# STANDBY_BAND_WINDOW_S) seconds is above 0 W and the window spans no more than
# max(FLOOR_W, FRAC x its highest reading). The non-zero floor is what keeps the
# gate's one measured catch: a dishwasher's passive drying flickering 0-0.5 W
# for 25 min before its pump-out (Hatton ECO `44d35b4ca01e`).
#
# Two tiers, like the standby band's. Just under stop (every reading >=
# NEAR_STOP_FRAC x stop_threshold_w) is the item-95 shape and ends after the
# un-shortened max(off_delay, min_off_gap). Any other flat window waits
# LOOSE_QUIET_S: flat non-zero phases far under stop DO resume in real cycles.
# Over every stored trace in the corpus (all formats) the resumed flat non-zero
# sub-stop pauses longer than that device's min_off_gap are two, and both sit at
# about half of stop: an 18.9 min washer soak at 2.7-3.0 W on a 6 W stop (it split
# with one tier at min_off_gap, end_gate_eval --shipped-watchdog) and an 80.8 min
# dishwasher drying phase at 0.7-0.9 W on a 1.5 W stop (it split replayed
# unmatched). Neither reaches 0.75 x stop; 2 h is 1.5x the longer one.
#
# Dryers (QUIET_PULSE_DEVICE_TYPES, #474) wait DRYER_QUIET_S instead: a Miele
# resting at 2.5 W on a 5 W stop, unmatched or revoked, waited the 2 h tier after
# every programme. Same rule on the dryer corpus (169 traces, 98 unique, all
# formats): the one resumed flat sub-stop pause longer than the device's
# max(off_delay, min_off_gap) is 27.7 min at 1.0-1.6 W on a 4 W stop (#478 AEG
# `e3222c3320ea`, the compressor straight down and back up, stored as one run);
# 42 min is 1.5x it. The others were standby before anti-crease pulses or between
# separate loads.
ENDING_FLAT_STANDBY_MIN_READINGS = 3
ENDING_FLAT_STANDBY_SPREAD_FRAC = 0.25
ENDING_FLAT_STANDBY_SPREAD_FLOOR_W = 0.2
ENDING_FLAT_STANDBY_NEAR_STOP_FRAC = 0.75
ENDING_FLAT_STANDBY_LOOSE_QUIET_S = 7200.0
ENDING_FLAT_STANDBY_DRYER_QUIET_S = 2520.0
if not 0 < DISHWASHER_END_SPIKE_MIN_PROGRESS < 1:
    raise ValueError("DISHWASHER_END_SPIKE_MIN_PROGRESS must be a fraction in (0, 1)")
from .signal_processing import (
    energy_gap_threshold_s,
    integrate_wh,
    median_fast,
    percentile_linear,
    quiet_run_before,
    TERMINAL_QUIET_SEEN_FRAC,
    terminal_event_end,
    terminal_event_measure,
    terminal_quiet_seen,
)

_LOGGER = logging.getLogger(__name__)

# After a user/external stop the manual-stop lockout swallows the machine's
# spin-down/drain so it is not logged as a fresh cycle. The lockout normally
# clears as soon as power drops to idle. As a safety net, if power instead stays
# at or above the start threshold for longer than any plausible spin-down, the
# device is running a genuinely new (back-to-back) load: release the lockout so
# the new cycle is detected instead of being pinned until the progress-reset
# window expires (issue #267).
STOP_LOCKOUT_RELEASE_SECONDS = 180.0

# Register item 501: how much of start_energy_threshold a standby RE-probe (one
# that began with no reading below stop_threshold_w since the last false start)
# must fill before entities show it as `starting`. Display only: detection never
# reads it. Measured by devtools/start_gate_eval.py (flickers per idle day).
STANDBY_REPROBE_SHOW_ENERGY_FRACTION = 0.5

# Register item 515: a false start out of Finished / Interrupted / Force-Stopped
# returns to that state with its original entry time (as item 504 returns one
# out of DELAY_WAIT), instead of falling to OFF. With it the manager clears the
# cycle end, Clean and the unload nag only when a probe commits (RUNNING), not
# when it begins: a probe that aborted used to lose all three, and a straddling
# standby (#35) probes on almost every reading. The A/B switch for the revert
# checks and `devtools/start_gate_eval.py` (`terminal_lost`).
TERMINAL_PROBE_RETURNS = True

# Discussion #452: two more display-only states, read by `exposed_state` and never
# by detection.
#
# STALLED. A washer that halts mid-cycle (an unbalanced load, a door warning)
# sits at its standby draw, just ABOVE stop_threshold_w, so the cycle never even
# pauses. A stall is a flat run of readings in the standby band's near-stop shape
# (`standby_near_stop_ceiling`, at most STANDBY_BAND_MAX_FRACTION of the cycle's
# peak, spread within the band's flatness limit) that has lasted longer than any
# low stretch the matched programme recorded from that position on
# (END_GATE_HAZARD_MARGIN x the longest in its near-stop pause catalogue, element
# 15; at least STALL_MIN_S) while the programme still owes work: its terminal
# high-power block not yet seen (#399's evidence), or, for a programme without
# one, the run began before STALL_OWES_MAX_POSITION of its expected duration.
# The evidence is the match the run began under (a plateau soon reads to the
# matcher as a finished SHORTER programme) AND the current match (the last tick
# before a real end can be a prefix match of a LONGER one); with no current match
# the first stands. Unmatched (or matched with fewer than
# END_GATE_HAZARD_MIN_CYCLES traced cycles): STALL_UNMATCHED_MIN_S. Shown as
# `paused` with sub-state STALL_SUB_STATE, cleared by the first reading out of
# the band. While shown it reaches detection twice: the anti-crease finalize
# waits (item 511, below), and in the standby-band finalize,
# during a run whose two matches both still owe their terminal high-power block,
# the near-stop tier is held, so the plateau waits for the loose tier
# (STANDBY_BAND_LOOSE_MIN_RATIO x expected) instead of closing a halted wash as
# finished at 1.0x (STALL_HOLDS_STANDBY_BAND, the A/B switch for
# devtools/end_gate_eval.py).
STALL_DEVICE_TYPES = STANDBY_BAND_FINALIZE_DEVICE_TYPES
STALL_MIN_S = 600.0
STALL_UNMATCHED_MIN_S = 1800.0
STALL_OWES_MAX_POSITION = 0.75
STALL_SUB_STATE = "Stalled"
STALL_HOLDS_STANDBY_BAND = True
# Register item 511: a halted programme does not advance. Once a stall is over
# (the wash resumed, or the plug dropped below stop), every duration-based end
# gate (Smart Termination, the hard finalize, the item-306 shortening, the hazard
# gate, the minimum-duration deferral, both standby-band tiers, the anti-crease
# gate and its #399 spin wait) reads the elapsed time LESS that run, from its
# first reading (`_gate_elapsed_s`); the live matcher reads the trace with it cut
# out (`_match_readings`) and the #399 scan offset moves past it. Without that the
# halt carried the clock past each gate's ratio and the resumed wash ended at its
# next quiet. A stall still shown counts as before, so the standby band closes
# a display left on after a real end exactly as the #452 hold above allows (the
# loose tier bounds it), and the anti-crease finalize waits while one is shown. The
# stored duration, the displayed elapsed and the 8 h cap keep the wall clock.
# Excluding the stall in progress as well (the near-stop tier then waited out
# every shown stall) kept 26 more synthetic 45 min halts whole, but held 10 real
# ends with the display left on for 45 min until it went off (up to 57 min late)
# and one left on for twice the programme up to 6 h. The A/B switch for the
# revert checks.
STALL_EXCLUDED_FROM_GATES = True
# Register item 514: progress reads programme time too. Every finished stall
# leaves the elapsed time and the trace the progress estimate reads
# (`progress_elapsed_s` / `progress_trace`, the one input of the manager and the
# Playground replay), as the user pause leaves the elapsed time
# (`manager.net_elapsed_seconds`), and the finished stalls ride in the cycle data
# (`stall_spans`) so the cycle-end label match reads the trace without them
# (`match_rules.final_match_input`). The stall shown now as well
# (STALL_CURRENT_EXCLUDED_FROM_PROGRESS): from the moment it shows, the remaining
# time stops counting down. Measured (`eta_eval --halt-at 0.5 --halt-min 45`, 246
# washer targets): through the halt the ETA fell a median 40.9 min before, 0.5 now;
# its median error 1 / 10 / 30 min after the resume 41.8 / 36.4 / 21.6 -> 13.2 /
# 16.7 / 13.7 min (finished stalls only: 25.0 / 16.7 / 13.7); real corpus 0 of 450
# rows changed. A/B switches for the revert checks.
STALL_EXCLUDED_FROM_PROGRESS = True
STALL_CURRENT_EXCLUDED_FROM_PROGRESS = True
# ...and a finished user pause is programme time stood still too (item 514): the
# gate clock, the #399 scan offset and the live matcher's trace leave it out like
# a finished stall (the union of the two, `_gate_spans`), and it rides in the
# cycle data with them (`halt_spans`). The user pause blocked every finisher
# while it lasted (the verified pause) but the gates read the raw clock after
# the resume, so a pause that cuts the plug's power ended the resumed wash at
# its next quiet. Progress already leaves it out (`manager.net_elapsed_seconds`).
# Measured (`end_gate_eval --halt-at F --halt-min 45 --user-pause`, 258 cycles):
# power cut at 50% / 30% / 90%, splits 48 / 50 / 40 -> 12 / 22 / 33, early ends
# 6 / 5 / 18 -> 5 / 7 / 8 (each new one the unpaused cycle's own end, or a former
# split); paused on the display level, 9 -> 6 and 14 -> 9 (50% / 90%).
USER_PAUSE_EXCLUDED_FROM_GATES = True
# Register item 620: the duration cap (#502) reads programme time too
# (`_cap_elapsed_s`): the wall clock less every finished user pause, and it does
# not fire while one lasts (the watchdog's zombie and unmatched guards and the
# flat-power stop already wait a user pause out). On the wall clock a wash paused
# for hours was force-stopped at the cap, in the pause or after the resume.
# Measured (`end_gate_eval --loo --all-formats --halt-at 0.5 --halt-min 300
# --halt-level 5 --user-pause`, 635 rows): cap stops 66 -> 0 (58 of them
# dishwashers), programme splits 21 -> 8 and early ends > 5 min 16 -> 8, as on the
# unpaused corpus (9 and 8), whose 635 rows are unchanged. A finished stall still
# counts: left out as well, an unmatched washer on a 4-5 W standby with a 2 min
# burst every 40-90 min was never capped (30 h on; 8 h on the wall clock), each
# burst banking the run before it, and that zombie is the cap's case. It would
# have kept 1 of 635 rows whole on the same run as a halt (no --user-pause),
# where the flat-power stop ends 426. The A/B switch for the revert checks.
USER_PAUSE_EXCLUDED_FROM_CAP = True
# Register item 514: a halt is abrupt. A programme winds down to its end (the last
# spin's ramp, then quiet), so the reading before a display left on is low; a halt
# stops the machine where it is. A flat run whose previous reading was at least
# STALL_ABRUPT_PEAK_FRACTION of the cycle's peak (and twice the band's ceiling)
# began straight out of activity (`_stall_run_abrupt`), and when the MATCHED
# programme it began under still owes work, the current match need not agree: the
# plateau soon reads to the matcher as a finished shorter programme, which vetoed
# the display and the near-stop hold above and closed the halted wash 10 min in.
# Unmatched runs are left to the current match (a short programme's real end looks
# the same). Measured (`end_gate_eval --halt-at/--halt-min`, 258 washer,
# washer-dryer and dryer cycles): at 0.10, 45 min halts at 50% shown 196 -> 198,
# closed inside the halt 75 -> 67, splits 79 -> 71 (30%: 76 -> 61; 90%: 130 -> 118),
# early ends unchanged; a display left on after a real end (100%, 45 min and 2x):
# no new stall flag, 2 closes later, both in runs the old gates had split. At 0.05:
# 50% splits 79 -> 54 and 9 more shown, but one more display-on flag and one more
# real end held (+36 min). 0 disables (the A/B switch).
STALL_ABRUPT_PEAK_FRACTION = 0.10
#
# IDLE. Outside a cycle a two-level appliance (display on vs switched off) shows
# `idle` at its standby level and `off` below it. The level is the user's
# power-off threshold (#284) when one is set: idle at or above it, off below it,
# debounced by power_off_delay like the #284 reset itself. Otherwise the learned
# standby level (`learned_standby_level_w`, set by the manager): idle from
# IDLE_OFF_FRACTION of it, off below IDLE_EXIT_FRACTION of that (hysteresis), each
# held IDLE_DEBOUNCE_S, and only once the appliance has been seen below that off
# level outside a cycle since start-up. A level under IDLE_MIN_STANDBY_W, or at
# or above the start threshold, is not clearly separated from off or from a
# start: no idle at all, exactly as before.
IDLE_MIN_STANDBY_W = 2.0
IDLE_OFF_FRACTION = 0.5
IDLE_EXIT_FRACTION = 0.75
IDLE_DEBOUNCE_S = 60.0


def effective_anticrease_finalize_ratio(value: Any) -> float:
    """The ratio the anti-crease gate will actually use for a stored value.

    Only ``ws_set_options`` range-checks this option: ``import_config`` strips
    nulls only, a selective import writes numbers through, and the Playground
    sanitizer just casts to float. So the value is held to its documented range
    here, at every point of use, and anything unusable falls back to the default
    rather than disarming the gate (a stored ``0.0`` would satisfy the
    past-expected test for every duration).

    Shared with the Playground's config summary so the figure the panel shows and
    the figure the gate applies cannot drift apart.
    """
    try:
        ratio = float(value)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_ANTI_CREASE_FINALIZE_RATIO
    if not math.isfinite(ratio):
        return DEFAULT_ANTI_CREASE_FINALIZE_RATIO
    return min(
        ANTI_CREASE_FINALIZE_RATIO_MAX, max(ANTI_CREASE_FINALIZE_RATIO_MIN, ratio)
    )


def effective_smart_termination_ratio(value: Any) -> float:
    """The Smart Termination duration ratio the gate applies: held to the
    documented [0.50, 1.00]. Shared with the Playground's config summary, which
    reported a typed 2.0 that ran as 1.0 (#487). Anything unusable (non-numeric,
    an oversized int, non-finite) falls back to the default, as
    :func:`effective_anticrease_finalize_ratio` does: a NaN would otherwise clamp
    to the loosest 0.50.
    """
    try:
        ratio = float(value)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_SMART_TERMINATION_DURATION_RATIO
    if not math.isfinite(ratio):
        return DEFAULT_SMART_TERMINATION_DURATION_RATIO
    return min(1.0, max(0.5, ratio))


def effective_curve_preroll_seconds(value: Any) -> float:
    """The pre-roll window actually applied for a stored value (0 = off).

    Same reasoning as :func:`effective_anticrease_finalize_ratio`: the detector
    caps the window at ``CURVE_PREROLL_MAX_SECONDS`` wherever it reads it, so the
    summary has to report the capped figure or it describes a sim that did not
    run.
    """
    try:
        window = float(value or 0.0)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(window) or window <= 0:
        return 0.0
    return min(window, CURVE_PREROLL_MAX_SECONDS)


def effective_curve_preroll_threshold_w(value: Any, start_w: Any, stop_w: Any) -> float:
    """The level the curve pre-roll anchors on for a stored value (#575).

    0, unset or invalid means ``start_w``, the one level the pre-roll had before.
    A level at or below ``stop_w`` is standby, and an anchor there would back-date
    the cycle start into idle time, so it also falls back to ``start_w``. A level
    above ``start_w`` is capped at it: the option may only reach lower than the
    start threshold, never make the pre-roll carry less than it did. The detector
    and the Playground summary both read it here, so they report one figure.
    """
    try:
        start = float(start_w)
    except (TypeError, ValueError, OverflowError):
        return math.inf  # no usable level: nothing anchors, nothing is carried
    try:
        level = float(value or 0.0)
        stop = float(stop_w)
    except (TypeError, ValueError, OverflowError):
        return start
    if not (math.isfinite(level) and math.isfinite(stop)) or level <= 0 or level <= stop:
        return start
    return min(level, start)


@dataclass(frozen=True)
class _QuietPulse:
    """An open excursion above stop that may still prove a short pulse (#474).

    ``below`` / ``gapfree`` / ``unobserved`` are the three quiet tallies as they
    stood at the excursion's first reading, that reading's own interval (spent at
    the previous, quiet level) already credited, and ``last_active`` the last
    activity before it. They are put back if the excursion closes as a pulse; see
    :meth:`CycleDetector._opens_quiet_pulse`. ``resume`` records that the first
    reading would have resumed RUNNING from PAUSED or ENDING; that transition is
    made, at ``start``, if the excursion proves not to be a pulse.
    """

    start: datetime
    peak: float
    below: float
    gapfree: float
    unobserved: float
    last_active: datetime | None
    resume: bool = False


def flat_band_holds(lo: float, hi: float) -> bool:
    """Whether readings spanning ``lo``..``hi`` W have not moved (flat-power stop).

    The spread is held to max(FLAT_POWER_STOP_TOLERANCE_W,
    FLAT_POWER_STOP_TOLERANCE_FRACTION x the mid-range). Monotone: a narrower span
    holds whenever a wider one does, so the longest flat run is well defined.
    """
    spread = hi - lo
    return spread <= max(
        FLAT_POWER_STOP_TOLERANCE_W,
        FLAT_POWER_STOP_TOLERANCE_FRACTION * (hi + lo) / 2.0,
    )


class _FlatRun:
    """The longest flat run of REAL readings ending at the latest one.

    Every reading of the run is at or above the floor it was pushed with and the
    run's spread holds :func:`flat_band_holds`. O(1) amortised per reading: a
    reading that breaks the band drops the oldest readings until it holds again
    (monotone queues keep the run's min and max), so the run always starts where
    the longest flat stretch ending now starts. A silence adds nothing, so the
    last reading's level is carried forward until the next one.
    """

    __slots__ = ("_ts", "_maxq", "_minq", "_first", "_next")

    def __init__(self) -> None:
        self._ts: deque[datetime] = deque()
        # (sequence number, power): the run's max / min candidates, oldest first.
        self._maxq: deque[tuple[int, float]] = deque()
        self._minq: deque[tuple[int, float]] = deque()
        self._first = 0  # sequence number of the run's oldest reading
        self._next = 0

    def clear(self) -> None:
        self._ts.clear()
        self._maxq.clear()
        self._minq.clear()
        self._first = self._next

    @property
    def start(self) -> datetime | None:
        return self._ts[0] if self._ts else None

    @property
    def band(self) -> tuple[float, float] | None:
        if not self._ts:
            return None
        return (self._minq[0][1], self._maxq[0][1])

    def push(self, timestamp: datetime, power: float, floor: float) -> None:
        if not math.isfinite(power) or power < floor:
            self.clear()
            return
        if self._ts and timestamp < self._ts[-1]:
            self.clear()
        seq = self._next
        self._next += 1
        self._ts.append(timestamp)
        while self._maxq and self._maxq[-1][1] <= power:
            self._maxq.pop()
        self._maxq.append((seq, power))
        while self._minq and self._minq[-1][1] >= power:
            self._minq.pop()
        self._minq.append((seq, power))
        while not flat_band_holds(self._minq[0][1], self._maxq[0][1]):
            self._ts.popleft()
            if self._maxq[0][0] == self._first:
                self._maxq.popleft()
            if self._minq[0][0] == self._first:
                self._minq.popleft()
            self._first += 1


@dataclass(frozen=True)
class MatchContext:
    """One live match as the detector consumes it (audit DETECT-15).

    Producers build this by name; ``update_match`` still reads the positional
    sequence it always did (``as_sequence``), so a field can no longer be put in
    the wrong slot or left out of one producer. Every field after the first five
    defaults to "no evidence", exactly what a shorter legacy tuple meant.
    """

    profile_name: str | None
    confidence: float
    expected_duration: float
    phase_name: str | None = None
    is_confident_mismatch: bool = False
    is_ambiguous: bool = False
    # Element 7 is retired: it carried the #364 prefix-fit flag, removed in 0.5.8
    # (see const.py). The slot stays (always False) so 8-14 keep their positions.
    # Element 8: the #288 full-shape term (anti-crease finalize only).
    is_prefix_ambiguous_full_shape: bool = False
    tail_power: Any = None            # 9 (#364 power guard)
    terminal_high: Any = None         # 10 (#399 anti-crease spin look-ahead)
    terminal_quiet_s: Any = None      # 11 (item 297 keep-tail cap)
    longest_candidate_s: float = 0.0  # 12 (item 330 fallback bar)
    trusted_min_s: Any = None         # 13 (item 384 trusted-length floor)
    pause_catalogue: Any = None       # 14 (DETECT-16 hazard gate)
    # 15 (#452 stall display): the same catalogue below `standby_near_stop_ceiling`,
    # or a zero-argument callable returning it: read only when a flat run lasts
    # long enough to be judged, so the profile's traces are not walked for it on
    # every cycle (`test_perf_budgets`).
    stall_catalogue: Any = None
    # 16 (hazard end gate): its evidence where element 14 cannot serve, an
    # ambiguous match (every contender's catalogue) or a profile with too few
    # traced cycles (the device's pooled one): `ProfileStore.hazard_pause_catalogue`.
    hazard_catalogue: Any = None
    # 17 (audit item 2): this run's own expected duration from the matched
    # profile's nearest members (`match_rules.GateInputs.run_expected`); the Smart
    # Termination bar, the late shortening and the finish deferral may read it
    # below `expected_duration` (`CycleDetector._gate_expected_s`).
    run_expected_s: Any = None
    # 18 (audit 2026-11-03 item 9): the matched profile's quiet tail after its
    # programme end, 0.0 when only the device has one
    # (`progress.anticrease_programme_tail`). Set, the anti-crease finalise opens
    # only on the programme-end event. None: not armed.
    programme_tail_s: Any = None
    # 19 (#541): the device's tail evidence, ``(pulsed, item9_armed)``
    # (`progress.anticrease_tail_evidence`): whether its stored tails show drum
    # pulses, and whether the heater-relative tails arm this match by themselves (the
    # matched program's own tail or the device's habit). None: no
    # evidence, which reads as item 9 alone (no pulse rule, no clock fallback).
    tail_evidence: Any = None

    def __getitem__(self, index: Any) -> Any:
        return self.as_sequence()[index]

    def __len__(self) -> int:
        return 19

    def as_sequence(self) -> tuple[Any, ...]:
        return (
            self.profile_name, self.confidence, self.expected_duration, self.phase_name,
            self.is_confident_mismatch, self.is_ambiguous, False,
            self.is_prefix_ambiguous_full_shape, self.tail_power, self.terminal_high,
            self.terminal_quiet_s, self.longest_candidate_s, self.trusted_min_s,
            self.pause_catalogue, self.stall_catalogue, self.hazard_catalogue,
            self.run_expected_s,
            self.programme_tail_s,
            self.tail_evidence,
        )


@dataclass
class CycleDetectorConfig:
    """Configuration for cycle detection."""

    min_power: float
    off_delay: int
    device_type: str = DEVICE_TYPE_WASHING_MACHINE
    interrupted_min_seconds: int = 150
    completion_min_seconds: int = 600
    start_duration_threshold: float = 5.0
    start_energy_threshold: float = 0.005
    end_energy_threshold: float = 0.05  # 0.05 Wh (50 mWh) threshold for "still active"
    min_off_gap: int = 60
    start_threshold_w: float = 2.0
    stop_threshold_w: float = 2.0
    # The FINISH-DEFERRAL ratio (`_should_defer_finish`), despite the name: not the
    # matcher's Stage-1 `profile_match_min_duration_ratio`. Built from
    # const.DEFAULT_DEFER_FINISH_RATIO (audit DETECT-02).
    min_duration_ratio: float = 0.8
    # Minimum live-match confidence for a match to be trusted by Smart Termination
    # and the anti-crease gate. Fed from the `profile_match_threshold` option, which
    # up to 0.5.5 was stored and never read - so raising it (the workaround the #288
    # reporter documented) silently did nothing. Default matches the value that was
    # hard-coded at those two sites, so behaviour is unchanged unless the user has
    # deliberately tuned the option.
    match_confidence_threshold: float = 0.4
    # Power-based Off detection (issue #284). Carried on the config so the manager
    # (the single owner of the terminal -> Off transition) can read them live; the
    # detector itself does not act on them. 0 = disabled.
    power_off_threshold_w: float = 0.0
    power_off_delay: float = 30.0
    match_interval: int = 300  # Default profile match interval
    anti_wrinkle_enabled: bool = False
    anti_wrinkle_max_power: float = 400.0
    anti_wrinkle_max_duration: float = 60.0
    # (No anti_wrinkle_exit_power since 0.5.9: the quiet level is
    # max(DEFAULT_ANTI_WRINKLE_EXIT_POWER, stop_threshold_w), see the two readers.)
    anti_wrinkle_idle_timeout: float = 120.0
    # Dishwasher only: sustained-quiet seconds (after reaching expected duration)
    # that release the end-of-cycle pump-out/drain wait early (#379). Defaults to
    # the shipped constant; per-device configurable so a machine with a long silent
    # passive-drying phase before its final drain can absorb profile drift.
    dishwasher_end_spike_quiet_release: float = DISHWASHER_END_SPIKE_QUIET_RELEASE_SECONDS
    # Fraction of the matched profile's expected (mean) duration Smart Termination
    # requires before it may fire (#393). Device-type-resolved in the manager's
    # config builder (0.99 dishwasher / 0.98 other), so this field always carries a
    # real float - never None - which is what playground.effective_settings() relies
    # on. The dishwasher pump-out relief is combined via min(), so a configured value
    # can only loosen the gate.
    smart_termination_duration_ratio: float = DEFAULT_SMART_TERMINATION_DURATION_RATIO
    # Fraction of the matched profile's expected duration the anti-crease finalise
    # requires before it may fire (#429). A DIFFERENT gate from the ratio above:
    # that one gates Smart Termination, this one the finalise into
    # STATE_ANTI_WRINKLE. Scalar default (no device-type resolution) and always a
    # real float, so playground.effective_settings() never sees None.
    anti_crease_finalize_ratio: float = DEFAULT_ANTI_CREASE_FINALIZE_RATIO
    # How far back readings from aborted start probes may be carried into a
    # committed cycle's curve (#430). 0 disables the whole path, which is the
    # default and keeps the stored-duration convention unchanged.
    curve_preroll_seconds: float = DEFAULT_CURVE_PREROLL_SECONDS
    # The level the pre-roll anchors on (#575); 0 = start_threshold_w. Read only
    # through effective_curve_preroll_threshold_w (kept strictly above
    # stop_threshold_w, never above start_threshold_w).
    curve_preroll_threshold_w: float = DEFAULT_CURVE_PREROLL_THRESHOLD_W
    delay_detect_enabled: bool = False
    # Sustained seconds power must stay in the standby band (between
    # stop_threshold_w and start_threshold_w) before DELAY_WAIT engages.
    # Tuned to filter out brief menu-navigation peaks at the start of a
    # delayed program.
    delay_confirm_seconds: float = 60.0
    delay_timeout_seconds: float = 28800.0


    # Add other fields as needed


def trim_zero_readings(
    readings: list[tuple[datetime, float]],
    threshold: float = 0.5,
    trim_start: bool = True,
    trim_end: bool = True,
) -> list[tuple[datetime, float]]:
    """Trim continuous zero/near-zero readings from start and end of cycle.

    Args:
        readings: List of (timestamp, power) tuples
        threshold: Power values below this are considered "zero"
        trim_start: Whether to trim zeros from the beginning
        trim_end: Whether to trim zeros from the end

    Returns:
        Trimmed list
    """
    if not readings:
        return readings

    start_idx = 0
    if trim_start:
        for i, (_, power) in enumerate(readings):
            if power > threshold:
                start_idx = i
                break
        else:
            # All readings are zero - return single point if list not empty
            return readings[:1] if readings else []

    end_idx = len(readings) - 1
    if trim_end:
        # Find last non-zero reading
        found_end = False
        for i in range(len(readings) - 1, -1, -1):
            if readings[i][1] > threshold:
                end_idx = i
                found_end = True
                break

        if not found_end and trim_start:
            # If all zeros and trim_start was checked, it would return early.
            # But if safety fallback needed:
            end_idx = start_idx
        elif not found_end and not trim_start:
             # Trimming end but not start, and all zeros?
             # Keep first point
            end_idx = 0

    # Return trimmed slice (inclusive of end)
    return readings[start_idx : end_idx + 1]


def standby_near_stop_ceiling(stop_threshold_w: float) -> float:
    """Top of the standby band's near-stop shape (#445 / register item 383).

    A plateau at or above the stop threshold and at most this high is an
    appliance sitting at its standby draw, not one doing work. Shared by the
    standby-band finalize, the stall display (#452) and its pause catalogue.
    """
    stop = float(stop_threshold_w)
    return max(STANDBY_BAND_NEAR_STOP_FACTOR * stop, stop + STANDBY_BAND_NEAR_STOP_W)


#: How many of the most recent stored cycles `learned_standby_level_w` reads.
STANDBY_LEVEL_RECENT_CYCLES = 30


def learned_standby_level_w(
    cycles: Any, stop_threshold_w: float, start_threshold_w: float,
    *, stop_changes: Any = None,
) -> float | None:
    """Discussion #452: the standby/display level of a two-level appliance, or None.

    Two measurements the suggestion engine already makes, in order: the level
    every recent cycle was still drawing when it ended (``detect_standby_above_stop``,
    #445), else the resting draw of the clean cycles (``resting_level_w``, item
    455), timed below the near-stop ceiling instead of below stop so that a draw
    just above stop (#452: 4-5 W on a 2.8 W stop) is seen too. None unless the
    level is at least IDLE_MIN_STANDBY_W and below the start threshold, i.e.
    clearly separated from both "off" and a start. Reads the last
    STANDBY_LEVEL_RECENT_CYCLES cycles. Pure, executor-safe, never raises.
    """
    try:
        # Lazy: suggestion_engine imports Home Assistant helpers this module does not need.
        from .suggestion_engine import (  # noqa: PLC0415
            _cycle_readings,
            detect_standby_above_stop,
            resting_level_w,
            select_clean_cycles,
        )

        stop = float(stop_threshold_w)
        start = float(start_threshold_w)
        if not (math.isfinite(stop) and math.isfinite(start)) or stop <= 0:
            return None
        recent = [c for c in list(cycles or [])[-STANDBY_LEVEL_RECENT_CYCLES:] if isinstance(c, dict)]
        adv = detect_standby_above_stop(recent, stop, stop_changes=stop_changes)
        if adv is not None:
            level: float | None = float(adv.get("idle_level", adv["idle_w"]))  # unrounded
        else:
            clean, _excluded = select_clean_cycles(recent, stop_threshold_w=stop)
            points = [p for p in (_cycle_readings(c) for c in clean) if len(p) >= 5]
            level = resting_level_w(points, standby_near_stop_ceiling(stop))
        if level is None or not math.isfinite(level):
            return None
        if level < IDLE_MIN_STANDBY_W or level >= start:
            return None
        return float(level)
    except Exception:  # noqa: BLE001 - a display statistic must never break setup
        return None


def terminal_high_for_guards(
    store: Any,
    config: "CycleDetectorConfig",
    cycle_max_power: Any,
    profile_name: str | None,
) -> tuple[float, ...] | None:
    """Element 10 of the match tuple: the matched profile's last high-power block.

    Two consumers with two different bars, and the bar has to travel with the
    block (register item 351):

    * **anti-crease** (#399) measures against ``anti_wrinkle_max_power``, the
      dryer's "a tumble is below this" level. Only meaningful while anti-wrinkle
      is on, and it returns a TRIPLE.
    * **the standby-band finalise** (#296 / #445) shares the same predicate and
      used to get nothing at all, because element 10 was supplied only when
      anti-wrinkle was enabled and ``DEFAULT_ANTI_WRINKLE_ENABLED`` is False. So
      on a washing machine ``_anticrease_spin_pending`` returned False at once
      and the machine could finalise on the quiet plateau before its final spin,
      recording that spin as a second cycle. The bar here is a share of the
      cycle's own peak, and it is returned as a QUAD so
      ``_high_power_seconds_since`` counts live seconds against the same number.

    **This lives here, module level, because it had two copies.** The manager
    builds the live match tuple and ``playground`` builds the sim's, and
    ``end_gate_eval.py`` drives the detector through the Playground - so an arm
    present in only one of them is invisible to every measurement made with that
    harness, which is exactly how item 352 first measured as a no-op. The copies
    had already drifted in their error handling before they were merged.

    Total by construction: every failure path returns None, which leaves the
    guard exactly as inert as it was. That is the fail-open direction every input
    here takes, and it is also what lets ``playground`` call it directly while
    keeping its own never-raise contract.
    """
    if not profile_name or store is None:
        return None
    try:
        if config.anti_wrinkle_enabled:
            return store.profile_terminal_high_block(
                profile_name, config.anti_wrinkle_max_power
            )
        if config.device_type not in STANDBY_BAND_FINALIZE_DEVICE_TYPES:
            return None
        ceiling = float(cycle_max_power or 0.0) * STANDBY_BAND_MAX_FRACTION
        if ceiling <= 0:
            return None
        block = store.profile_terminal_high_block(profile_name, ceiling)
        if block is None:
            return None
        return (float(block[0]), float(block[1]), float(block[2]), ceiling)
    except Exception:  # noqa: BLE001 - a guard input must never break matching
        return None


def _merge_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """``(at, length)`` spans sorted and merged where they overlap (item 514: a
    stall shown during a user pause is banked by both)."""
    merged: list[tuple[float, float]] = []
    for at, length in sorted(spans):
        if merged and at <= merged[-1][0] + merged[-1][1]:
            a0, n0 = merged[-1]
            merged[-1] = (a0, max(a0 + n0, at + length) - a0)
        else:
            merged.append((at, length))
    return merged


def _immutable_catalogue(raw: Any) -> bool:
    """Whether a pause catalogue can never change in place: exactly
    ``(int, ((number, number), ...))`` built of tuples, the store's form."""
    if type(raw) is not tuple or len(raw) != 2 or type(raw[0]) is not int:
        return False
    pauses = raw[1]
    return (
        type(pauses) is tuple
        and set(map(type, pauses)) <= {tuple}
        and set(map(len, pauses)) <= {2}
        and set(map(type, itertools.chain.from_iterable(pauses))) <= {float, int}
    )


# Programmes whose element 14 the detector keeps sanitised, one entry each
# (`_sanitized_match_catalogue`). Before the first commit the match visits many
# programmes in turn (12 in the first 22 ticks on the tron4r washer), so a few
# shared slots sanitised the big catalogue again each time it came back. An entry
# keeps its catalogue and the sanitised copy alive (~14 MB at 1000 traced washer
# cycles in one programme); the store caches the same catalogue anyway.
_PAUSE_CATALOGUE_MEMO_MAX = 64

# Finish's record of the current quiet run's accepted pulses (PR #558 review): an
# older one dropped is only taken off twice if an outage merge covers it.
_QUIET_PULSE_RUN_SPANS_MAX = 64


class CycleDetector:
    """Detects washing machine cycles based on power usage.

    Implements a robust state machine:
    OFF -> STARTING -> RUNNING <-> PAUSED -> ENDING -> OFF
    """

    def __init__(
        self,
        config: CycleDetectorConfig,
        on_state_change: Callable[[str, str], None],
        on_cycle_end: Callable[[dict[str, Any]], None],
        profile_matcher: (
            Callable[
                [list[tuple[datetime, float]]],
                tuple[str | None, float, float, str | None] | None,
            ]
            | None
        ) = None,
        device_name: str = "",
        end_confidence_provider: (
            Callable[[list[tuple[float, float]], float], float | None] | None
        ) = None,
        terminal_drop_provider: (
            Callable[[list[tuple[float, float]], float], bool | None] | None
        ) = None,
        longest_programme_provider: Callable[[], float] | None = None,
        record_synthetic_offsets: bool = False,
    ) -> None:
        """Initialize the cycle detector.

        ``record_synthetic_offsets``: the finished cycle lists which of its
        ``power_data`` rows are not a sensor report (``SYNTHETIC_OFFSETS_KEY``,
        register item 568). Only the manager sets it: there every other row is a
        report the sensor sent. A replay or a history import feeds rows of unknown
        provenance, so its cycles say nothing.
        """
        self._logger = DeviceLoggerAdapter(_LOGGER, device_name)
        self._config = config
        # The status the last end filed, read by Finish once the reset that
        # follows it has run (PR #558 review).
        self._last_filed_status: str | None = None
        # The latest above-Stop report the throttle dropped (reset per cycle), and
        # its power: the end Finish files (PR #558 review).
        self._dropped_active_at: datetime | None = None
        self._dropped_active_w: float | None = None
        self._on_state_change = on_state_change
        self._on_cycle_end = on_cycle_end
        self._profile_matcher = profile_matcher
        # Opt-in ML end-guard: (points, expected_duration) -> P(true end) or None.
        # Injected by the manager; None disables the guard (existing behavior).
        self._end_confidence_provider = end_confidence_provider
        # Opt-in terminal-drop detector: (points, expected_duration) -> bool.
        # True means the current low-power event is an anomalously-early hard
        # cliff-to-0 (never seen this early on this device), so the cycle may be
        # finalized without waiting out the full soak-bridging min_off_gap.
        # Injected by the manager; None disables it (existing behavior). Opposite
        # asymmetry to the end-guard: it can only ever *shorten* the end wait.
        self._terminal_drop_provider = terminal_drop_provider
        # () -> the device's longest learned programme in seconds (#502), which the
        # duration cap scales on (`_duration_cap_s`). Read only once a run is past
        # its type's base (`match_rules.cycle_duration_cap_base_s`). None: the cap is
        # the base.
        self._longest_programme_provider = longest_programme_provider
        # (cycle start, when read, value): the provider walks the stored cycles, so
        # it is read once per run and then every _CAP_PROVIDER_REFRESH_S.
        self._longest_programme_cache: tuple[datetime, datetime, float] | None = None
        # Throttle caches for the two providers, scoped to the cycle + expectation:
        # (last_reading_ts, expected_duration, cycle_start, result). Reused only
        # within the recompute window when expected_duration and cycle_start match.
        self._ml_end_cache: tuple[datetime, float, datetime, float | None] | None = None
        self._terminal_drop_cache: tuple[datetime, float, datetime, bool] | None = None
        # Cycle duration (s) at which the ML guard first deferred the current
        # ending episode; bounds how long the guard may keep deferring.
        self._ml_defer_start_duration: float | None = None

        # State
        self._state = STATE_OFF
        self._sub_state: str | None = None
        self._ignore_power_until_idle: bool = False
        # Sustained high-power time accrued while the stop lockout is armed; used
        # to release the lockout for a genuinely new back-to-back load (#267).
        self._lockout_high_seconds: float = 0.0

        # Data
        self._power_readings: list[tuple[datetime, float]] = []  # (time, raw_power)
        # The timestamps of the synthetic readings processed (the manager's
        # keepalives), for the finished cycle's SYNTHETIC_OFFSETS_KEY (item 568).
        # Pruned to the readings still held at every reset. `_synthetic_known` is
        # False while the trace holds readings restored from a snapshot that did
        # not record them: that cycle then says nothing.
        self._record_synthetic = bool(record_synthetic_offsets)
        self._synthetic_ts: set[datetime] = set()
        self._synthetic_known = True
        # Rolling pre-cycle readings, so a start that took several probes to
        # commit can recover the readings the aborted probes took with them
        # (#430). Only appended to while no cycle is open, trimmed to
        # curve_preroll_seconds, and cleared at every cycle end - a previous
        # cycle's tail must never be carried into the next cycle's curve.
        self._preroll_buffer: list[tuple[datetime, float]] = []
        self._current_cycle_start: datetime | None = None
        self._last_active_time: datetime | None = None
        # Last reading the POWER SENSOR actually sent, as opposed to one the
        # manager injected to advance the quiet timers. Deliberately not reset per
        # cycle: it describes the sensor, not the run.
        self._last_real_reading_time: datetime | None = None
        # Its power: Finish trusts only quiet the sensor itself reported (PR #558
        # review: injected readings alone made a trusted Finish).
        self._last_real_power: float | None = None
        # The last real reading from before a restart: only Finish reads it, while
        # the sensor has not reported since. ``_last_real_reading_time`` stays None
        # until it does (items 742/744: no standby close on a sensor not yet heard).
        self._real_reading_before_restart: tuple[datetime, float] | None = None
        # Spans HA was down for (snapshot save to restore) and recovered sensor
        # outages: no reading could arrive, so Finish does not count them as quiet
        # (PR #558 review). Newest last.
        self._unobserved_spans: list[tuple[datetime, datetime]] = []
        # When the power sensor's state became unavailable / unknown / non-numeric
        # (register item 266): set by the manager, cleared by the next real
        # reading. Sensor state like the field above, so not reset per cycle.
        self._sensor_outage_since: datetime | None = None
        # Traceback of the last restore_state_snapshot that failed, else None.
        self.restore_error: str | None = None
        self._cycle_max_power: float = 0.0

        # Accumulators (dt-aware)
        self._energy_since_idle_wh: float = 0.0
        self._time_above_threshold: float = 0.0
        self._time_below_threshold: float = 0.0
        # As above, but restarts whenever an outage-sized gap breaks the observed
        # quiet tail, so it counts only quiet WashData actually saw. Used by the
        # dishwasher quiet-release gates so a single low sample after a telemetry
        # dropout can't satisfy them without the quiet having been observed.
        self._time_below_threshold_gapfree: float = 0.0
        # The gap-free quiet a high reading ended, read by the terminal blip (#531).
        self._gapfree_before_high: float = 0.0
        # The part of the current below-threshold run that fell inside a sensor
        # outage and so was NOT added to `_time_below_threshold` (item 266). Only
        # the hazard gate reads it, to place the quiet run's start honestly.
        self._time_below_unobserved: float = 0.0
        # #474: the open excursion that may still prove a short pulse, and the
        # spans [first reading, first reading back below stop) of the pulses the
        # current quiet run has already absorbed (the fallback's energy and flat-
        # standby windows leave their readings out). Not persisted: a restart
        # mid-pulse just lets that pulse reset the tallies as before.
        self._quiet_pulse: _QuietPulse | None = None
        self._quiet_pulse_spans: list[tuple[datetime, datetime]] = []
        # (last activity, seconds): the accepted pulses of the current quiet run.
        self._quiet_pulse_run: tuple[datetime | None, float] = (None, 0.0)
        # Where those pulses were, with the outage already taken off each: a later
        # merge of two outage spans can cover one, and Finish then took it off
        # twice (PR #558 review). The newest ``_QUIET_PULSE_RUN_SPANS_MAX``; not
        # persisted (after a restart a covered pulse is taken off twice again,
        # which only makes Finish wait).
        self._quiet_pulse_run_spans: list[tuple[datetime, datetime, float]] = []
        # The Stop Threshold the last reading was judged under, and when it was
        # last seen lowered: quiet measured under a higher Stop is not quiet under
        # the lower one, so Finish counts its quiet from there (PR #558 review).
        self._stop_w_seen: float | None = None
        self._stop_lowered_at: datetime | None = None
        self._last_process_time: datetime | None = None

        # New State Machine trackers
        self._state_enter_time: datetime | None = None
        self._matched_profile: str | None = None
        self._verified_pause: bool = False
        self._user_paused: bool = False
        # Item 514: when the current user pause began, and the pauses this cycle
        # already resumed from as (seconds from the cycle start, length).
        self._user_pause_since: datetime | None = None
        self._user_pause_spans: list[tuple[float, float]] = []

        self._last_power: float | None = None
        self._time_in_state: float = 0.0

        # Smoothing buffer

        # Adaptive Sampling Tracker
        self._recent_dts: list[float] = []  # Track last 20 dt values
        self._p95_dt: float = 1.0  # Default assumption
        # The cadence as it stood BEFORE the reading currently being processed was
        # folded in. Every gap-vs-outage classification reads this, never _p95_dt:
        # an outage-sized interval that has already widened p95 would raise the very
        # ceiling meant to catch it (a 120 s gap after a 10 s cadence lifts p95 to
        # ~15.5 s -> ceiling 155 s -> the gap passes as observed time).
        self._prior_p95_dt: float = 1.0

        # Profile Matching Tracker
        self._last_match_time: datetime | None = None
        # Whether the manager has committed a program this cycle (set_match_committed),
        # and which names that program covers (None: not named, any guess counts).
        self._match_committed: bool = False
        self._committed_family: frozenset[str] | None = None
        # Register item 725: an end the Completion Minimum alone filed as interrupted
        # waits on the manager's cycle-end label (``hold_end_for_label``): shown as
        # ending until it is counted as finished or settled as interrupted.
        self._end_cb_active: bool = False
        self._end_cb_finish: bool = False
        # An end held for its label that would go into the anti-crease watch once
        # counted finished: (tail floor or None,), else None (PR #558 review).
        self._held_end_anti_wrinkle: tuple[Any, ...] | None = None  # (tail floor, programme-end hold deadline?)
        self._end_hold_requested: bool = False
        self._end_label_pending: bool = False
        self._expected_duration: float = 0.0
        self._last_match_confidence: float = 0.0
        # Element 12: the longest expected duration among the candidates the
        # matcher still considers plausible. An ambiguous match may mean one of
        # them is materially longer than the winner, so "past the expected end"
        # might be "mid-soak in that longer programme" - but only up to THIS
        # duration. Past it there is no longer programme left to be mid-soak in,
        # and the guard's own rationale is spent.
        self._longest_candidate_duration: float = 0.0
        self._end_spike_seen: bool = False
        self._end_spike_duration: float = 0.0  # cycle duration (s) when _end_spike_seen was last set
        self._match_ambiguous: bool = False  # last live match was ambiguous (gates predictive end)
        # The #288 prefix-landscape term (element 8): a much longer candidate with
        # a good full-envelope shape exists. Read only by the anti-crease finalize
        # (see _anticrease_gate_open). The ENDING gates' own prefix flag (#364
        # prefix fit, element 7) was removed in 0.5.8.
        self._match_prefix_ambiguous_full_shape: bool = False
        # Mean power the matched profile draws over the last few % of its own run
        # (profile_store.profile_tail_power). None = no opinion, guard stays inert.
        self._matched_tail_power: float | None = None
        # (start_frac, seconds, start_offset_s) of the matched profile's own terminal
        # high-power block, from profile_store.profile_terminal_high_block. None = the
        # profile has no such block (or we have no opinion) and the guard stays inert
        # (#399). A two-element payload (pre-item-196 snapshot, Playground, older
        # callers) is still accepted and falls back to start_frac x expected.
        self._matched_terminal_high: (
            tuple[float, float] | tuple[float, float, float] | None
        ) = None
        # Element 11 (register item 297): how long the matched profile is MEASURED to stay quiet
        # after its last real activity. Bounds how much of Smart Termination's
        # confirmation delay may be banked into the stored duration. None means the
        # profile has not been measured, and for a DISHWASHER the previous
        # expected-end cap applies. Only a dishwasher gets that far: every other
        # device type returns `_last_active_time` from `_keep_tail_cap` before
        # this element is read at all, because nothing legitimate follows their
        # last activity - so for them the cap can sit EARLIER than expected_end.
        self._matched_terminal_quiet_s: float | None = None
        # Element 13 (register item 384): the shortest length the user has vouched
        # for in the matched profile (a corrected `manual_duration`, a recorder
        # capture, a golden cycle). A dishwasher's kept tail never ends before
        # TRUSTED_LENGTH_FLOOR_FRAC of it - the same floor the banked-tail repair
        # applies - because element 11 can be wrong in the direction that deletes
        # a drying phase. None: nothing vouched, no floor.
        self._matched_trusted_min_s: float | None = None
        # Element 14 (audit DETECT-16): the matched profile's pause catalogue,
        # (traced cycles, ((start_fraction, seconds), ...)), for the hazard end
        # gate. None: no catalogue, the fallback waits as before.
        self._matched_pause_catalogue: tuple[int, tuple[tuple[float, float], ...]] | None = None
        # Programme -> (the last immutable element-14 object handed in for it, its
        # sanitised form) (`_sanitized_match_catalogue`).
        self._pause_catalogue_memo: dict[
            str, tuple[Any, tuple[int, tuple[tuple[float, float], ...]] | None]
        ] = {}
        # Element 16: the hazard gate's evidence for an ambiguous match or a thinly
        # traced profile (`_hazard_evidence`), or its lazy producer. None: element
        # 14's rule alone.
        self._matched_hazard_catalogue: Any = None
        # Element 17 (audit item 2): this run's expected duration from the matched
        # profile's nearest members, or None (`_gate_expected_s`).
        self._matched_run_expected_s: float | None = None
        # Element 18 (audit 2026-11-03 item 9): the matched profile's median quiet
        # tail after its programme end (0.0: only the device has one). Set, the
        # anti-crease finalise opens only on the programme end
        # (`_anticrease_programme_ended`). None: not armed.
        self._matched_programme_tail_s: float | None = None
        # `_anticrease_programme_ended`'s throttle: (cycle start, the reading it
        # last read the trace at, the programme end it found or None, whether that
        # read opened the gate).
        self._programme_end_memo: (
            tuple[Any, datetime, datetime | None, bool, float, float] | None
        ) = None
        # Element 19 (#541): (pulsed, item9_armed), or None (item 9 alone).
        self._matched_tail_evidence: tuple[bool, bool] | None = None
        # `_anticrease_shape_clock`'s throttle: (cycle start, last read, verdict).
        # (cycle start, read at, verdict, Stop Threshold it was read at)
        self._shape_clock_memo: tuple[Any, datetime, bool, float] | None = None
        # Register item 498: the longest pause in the catalogue of every match
        # revoked this cycle, which bounds a verified pause the revoke orphaned
        # (`_release_orphaned_pause`). 0.0: no evidence, the floor applies.
        self._orphaned_pause_evidence_s: float = 0.0
        self._terminal_quiet_memo: tuple[Any, bool] | None = None
        # `_terminal_event_so_far`'s memo (#518): (cycle start, gate spans, readings
        # checked, the last of them, the event threshold, the result).
        self._terminal_event_memo: tuple[Any, int, int, datetime, float, Any] | None = None
        # `_unmatched_end_spike_terminal`'s memo (item 701):
        # ((start, last active, Stop Threshold), result).
        self._unmatched_spike_memo: tuple[tuple[Any, Any, float], bool] | None = None
        # One-shot per cycle, so the held-finalise reason is visible in the log
        # without repeating it on every reading.
        self._anticrease_spin_wait_logged: bool = False
        self._anticrease_rest_wait_logged: bool = False
        # Register item 393a: set while STATE_ANTI_WRINKLE was entered by the #296
        # anti-crease finalise - the level at or under which a reading is that
        # tail's own baseline rather than a burst. None for every other entry.
        self._anticrease_tail_floor_w: float | None = None
        # Audit 2026-11-03 item 9: set when that finalise came from the programme
        # end (`_anticrease_programme_ended`), ANTI_CREASE_PROGRAMME_END_HOLD_S
        # later. Until then a long burst is still the tail (`burst_limit` is not
        # applied in anti-wrinkle, and OFF starts nothing at or under
        # anti_wrinkle_max_power); a reading above it still opens the next cycle.
        self._anticrease_tail_hold_until: datetime | None = None
        self._last_smart_term_block_reason: str | None = None  # #346 diagnostic throttle

        # Anti-wrinkle tracking (dryers only)
        self._anti_wrinkle_candidate_start: datetime | None = None
        self._anti_wrinkle_candidate_peak: float = 0.0
        self._anti_wrinkle_candidate_start_power: float = 0.0
        self._anti_wrinkle_idle_time: float = 0.0  # Track time spent below exit_power while in ANTI_WRINKLE

        # Delayed-start band tracking.
        # _delay_band_start anchors the first reading in the standby band
        # [stop_threshold_w, start_threshold_w) while still in STATE_OFF.
        # _delay_band_seconds mirrors the anchored elapsed time for
        # diagnostics and tests.
        self._delay_band_start: datetime | None = None
        self._delay_band_seconds: float = 0.0
        # _delay_band_peak is purely diagnostic - surfaced in the log line
        # when the transition fires so users can see what their machine's
        # actual standby plateau looked like.
        self._delay_band_peak: float = 0.0
        # _delay_wait_true_off_seconds tracks sustained "true off" (power
        # below stop_threshold_w) inside DELAY_WAIT, so we can drop back to
        # OFF only when the machine has clearly been switched off rather
        # than briefly dipped.
        self._delay_wait_true_off_seconds: float = 0.0
        # _starting_paused_off_since anchors the first below-stop reading while
        # a user-paused STARTING state is held (issue #306). Elapsed time is
        # measured from this anchor, not accumulated per-dt, so a single large
        # (but sub-outage) interval cannot prematurely credit minutes of quiet time.
        self._starting_paused_off_since: datetime | None = None
        # _delay_wait_high_start anchors the first high-power reading
        # observed inside DELAY_WAIT.  We only transition to STARTING
        # when the high-power streak has lasted at least
        # start_duration_threshold real seconds - measured between two
        # consecutive high readings, not from the dt to the previous
        # (low) reading.  This prevents a single isolated spike from
        # tripping STARTING just because the sampling interval is long.
        self._delay_wait_high_start: datetime | None = None
        self._delay_wait_high_power: float | None = None
        # Preserve a delayed-start candidate across a false STARTING probe
        # that drops back into the standby band without the machine truly
        # turning off.
        self._preserve_delay_band_on_off: bool = False
        # Register item 504: when the current STARTING probe came out of DELAY_WAIT,
        # the moment DELAY_WAIT was entered (its timeout anchor). A false start that
        # falls back into the standby band returns to DELAY_WAIT with this anchor
        # instead of to OFF, so a standby that straddles start_threshold_w keeps
        # waiting until a real start, a true off, or the band's own timeout.
        # None for every other probe. In memory only: a probe restored after a
        # restart falls back to OFF as before.
        self._probe_wait_since: datetime | None = None
        # Item 515: when the current probe came out of a terminal state, that state,
        # its entry time and its sub-state, for the false start to return to. None
        # for every other probe; in memory only (a restored probe falls to OFF).
        self._probe_terminal_from: tuple[str, datetime | None, str | None] | None = None
        # Register item 501: a standby that straddles start_threshold_w (#35: 2-22 W
        # around a 4.24 W threshold) re-probes on almost every reading.
        # `_standby_reprobe` is set when a false start falls back into the band
        # (>= stop_threshold_w) or a terminal state reads the band (item 510), and
        # cleared by any reading below it and by entering any state other than
        # OFF/STARTING. A probe that begins while it is set, or out
        # of DELAY_WAIT (a standby by definition), is HIDDEN: it runs exactly as any
        # other, but `exposed_state` keeps showing the state it began in until it
        # has filled STANDBY_REPROBE_SHOW_ENERGY_FRACTION of the energy gate.
        self._standby_reprobe: bool = False
        self._probe_hidden: bool = False
        self._probe_hidden_state: str = STATE_OFF
        self._probe_hidden_sub_state: str | None = None
        # Flat-power stop (FLAT_POWER_STOP_*): the flat run of real readings at or
        # above max(start, stop threshold) that ends at the latest one, and after a
        # stop the (lo, hi) of the run it stopped on. While that is set no cycle
        # starts: every reading inside the band is ignored, the first real one
        # outside it releases the lockout. In memory only: a restart forgets both,
        # so a run restored or restarted on a stuck level waits the window again.
        self._flat_run = _FlatRun()
        self._flat_lockout: tuple[float, float] | None = None
        # Discussion #452, display only (see the STALL_* / IDLE_* constants).
        # Element 15: the matched profile's low stretches below the near-stop
        # ceiling, as element 14's (traced, ((fraction, seconds), ...)).
        self._matched_stall_catalogue: tuple[int, tuple[tuple[float, float], ...]] | None = None
        # The current flat near-stop run: its first reading and its spread.
        self._stall_run_start: datetime | None = None
        self._stall_run_lo: float = 0.0
        self._stall_run_hi: float = 0.0
        self._stall_active: bool = False
        # The match as it stood when the current run began (`_begin_stall_run`):
        # a plateau soon looks like a finished SHORTER programme to the matcher,
        # so the evidence is the pre-plateau match's. And (required seconds,
        # owes work, owes its terminal high-power block), computed from it once.
        self._stall_match: tuple[Any, ...] | None = None
        self._stall_eval: tuple[float, bool, bool] | None = None
        # ...and whether the CURRENT match agrees, re-read after every match.
        self._stall_now: tuple[bool, bool] | None = None
        # Item 514: the current run began straight out of activity.
        self._stall_run_abrupt: bool = False
        # Item 511: the runs this cycle ended while shown as stalled, as (elapsed
        # seconds at the run's first reading, run seconds), in order.
        self._stall_spans: list[tuple[float, float]] = []
        # The learned standby level (`learned_standby_level_w`, set by the
        # manager) and the debounced idle/off class it drives.
        self._standby_level_w: float | None = None
        self._idle_shown: bool = False
        self._idle_candidate_since: datetime | None = None
        # A LEARNED level shows idle only once the appliance has been seen at its
        # off level outside a cycle (held IDLE_DEBOUNCE_S) since start-up: an
        # appliance whose switched-off draw reaches the level would otherwise read
        # idle for ever, and an automation waiting for `off` would never fire.
        self._idle_off_seen: bool = False
        self._idle_off_since: datetime | None = None

    def shows_pending_end(self) -> bool:
        """Whether :meth:`exposed_state` shows the held end that waits for its
        cycle-end label (item 725), a hidden start probe on it included: Finish
        and Cancel act on nothing there (PR #558 review)."""
        state = self._state
        if self._probe_hidden and state == STATE_STARTING:
            state = self._probe_hidden_state
        return state == STATE_INTERRUPTED and self._end_label_pending

    @property
    def exposed_state(self) -> str:
        """The state entities show. Detection never reads this.

        ``state``, except: during a hidden probe the state it began in (item 501:
        a standby that keeps crossing the start threshold otherwise wrote ~500
        off/starting rows a day and fired every automation keyed on
        ``starting``); ``paused`` while the open cycle is stalled (#452); and
        ``idle`` instead of ``off`` while a two-level appliance sits at its
        standby level (#452).
        """
        state = self._state
        if self._probe_hidden and state == STATE_STARTING:
            state = self._probe_hidden_state
        if state == STATE_INTERRUPTED and self._end_label_pending:
            return STATE_ENDING  # item 725: the cycle-end label has not decided yet
        if state == STATE_OFF and self._idle_shown and self._idle_bounds() is not None:
            return STATE_IDLE
        if self._stall_active and state in (STATE_RUNNING, STATE_ENDING):
            return STATE_PAUSED
        return state

    @property
    def exposed_sub_state(self) -> str | None:
        """``sub_state`` to show, matching :attr:`exposed_state`."""
        exposed = self.exposed_state
        if exposed == STATE_IDLE:
            return STATE_IDLE.capitalize()
        if exposed == STATE_ENDING and self._end_label_pending:
            return STATE_ENDING.capitalize()
        if self._stall_active and exposed == STATE_PAUSED:
            return STALL_SUB_STATE
        if self._probe_hidden and self._state == STATE_STARTING:
            return self._probe_hidden_sub_state
        return self._sub_state

    @property
    def stalled(self) -> bool:
        """Whether the open cycle is stalled (#452). Display only."""
        return self._stall_active

    def stall_info(self) -> dict[str, Any] | None:
        """Small, event-safe description of the current stall, or None."""
        if not self._stall_active or self._stall_run_start is None:
            return None
        start = self._current_cycle_start
        last = self._last_process_time or self._stall_run_start
        return {
            "stalled_since": self._stall_run_start.isoformat(),
            "stalled_for_s": round(max(0.0, (last - self._stall_run_start).total_seconds())),
            "elapsed_at_stall_s": (
                round((self._stall_run_start - start).total_seconds()) if start else None
            ),
            "plateau_w": round((self._stall_run_lo + self._stall_run_hi) / 2.0, 2),
            # The match the halt began under when the halt has since cost it.
            "matched_profile": self._matched_profile or (
                self._stall_match[0] if self._stall_match else None
            ),
        }

    def set_standby_level(self, level_w: float | None) -> None:
        """The learned standby level for the idle display (#452); None: none."""
        try:
            level = float(level_w) if level_w is not None else None
        except (TypeError, ValueError, OverflowError):
            level = None
        self._standby_level_w = level if level is not None and math.isfinite(level) else None

    def _idle_bounds(self) -> tuple[float, float, float, bool] | None:
        """``(enter_w, exit_w, debounce_s, off level confirmed)`` of the idle
        display, or None (#452)."""
        cfg = self._config
        start = float(cfg.start_threshold_w)
        pot = cfg.power_off_threshold_w
        if isinstance(pot, (int, float)) and 0.0 < float(pot) < float(cfg.stop_threshold_w):
            # The user's own off level (#284): the same boundary and debounce the
            # power-based Off uses, so a reset to off never shows idle first.
            return (float(pot), float(pot), max(0.0, float(cfg.power_off_delay)), True)
        level = self._standby_level_w
        if level is None or level < IDLE_MIN_STANDBY_W or level >= start:
            return None
        enter = IDLE_OFF_FRACTION * level
        return (enter, IDLE_EXIT_FRACTION * enter, IDLE_DEBOUNCE_S, False)

    def _update_idle(self, timestamp: datetime, power: float) -> None:
        """Debounced idle/off class of the latest real reading (#452). O(1).

        A reading at or above the enter level votes idle, one below the exit
        level votes off, one in between keeps the current class. The class
        changes only once the other vote has held for the debounce, timed from
        its first reading, so an excursion shorter than that never shows.
        """
        bounds = self._idle_bounds()
        if bounds is None:
            self._idle_shown = False
            self._idle_candidate_since = None
            return
        enter, exit_w, debounce, confirmed = bounds
        if power >= enter:
            vote = True
        elif power < exit_w:
            vote = False
        else:
            vote = self._idle_shown
        if power < exit_w and self._state in (
            STATE_OFF, STATE_FINISHED, STATE_INTERRUPTED, STATE_FORCE_STOPPED
        ):
            if self._idle_off_since is None:
                self._idle_off_since = timestamp
            if (timestamp - self._idle_off_since).total_seconds() >= debounce:
                self._idle_off_seen = True
        else:
            self._idle_off_since = None
        if vote and not (confirmed or self._idle_off_seen):
            vote = False  # never seen switched off: not yet known to be two-level
        if vote == self._idle_shown:
            self._idle_candidate_since = None
            return
        if self._idle_candidate_since is None:
            self._idle_candidate_since = timestamp
        if (timestamp - self._idle_candidate_since).total_seconds() >= debounce:
            self._idle_shown = vote
            self._idle_candidate_since = None

    @classmethod
    def _sanitize_stall_catalogue(cls, raw: Any) -> Any:
        """Element 15, keeping only the stretches that can set a stall's wait.

        The near-stop catalogue holds every gap between two drum tumbles; a
        stretch under STALL_MIN_S / END_GATE_HAZARD_MARGIN can never raise the
        wait above STALL_MIN_S, so it is dropped. A callable (the producers' lazy
        form) is kept as is and resolved by :meth:`_resolve_stall_catalogue`.
        """
        if callable(raw):
            return raw
        cat = cls._sanitize_pause_catalogue(raw)
        if cat is None:
            return None
        floor = STALL_MIN_S / END_GATE_HAZARD_MARGIN
        return (cat[0], tuple(p for p in cat[1] if p[1] >= floor))

    @staticmethod
    def _sanitize_stall_spans(raw: Any) -> list[tuple[float, float]]:
        """Item 511's finished stalls from a snapshot: finite, non-negative pairs
        in order; anything else is dropped (an old snapshot has none)."""
        return match_rules.sanitize_stall_spans(raw)

    @classmethod
    def _resolve_stall_catalogue(
        cls, raw: Any
    ) -> tuple[int, tuple[tuple[float, float], ...]] | None:
        """Element 15 as data: a lazy producer is called here, once per run."""
        if callable(raw):
            try:
                raw = raw()
            except Exception:  # noqa: BLE001 - missing evidence, not an error
                return None
        return cls._sanitize_stall_catalogue(raw) if raw is not None else None

    @classmethod
    def _resolve_hazard_catalogue(
        cls, raw: Any
    ) -> tuple[int, tuple[tuple[float, float], ...]] | None:
        """Element 16 as data: a lazy producer (the manager's and the Playground's
        form, like element 15) is called here, only where the hazard gate needs it."""
        if callable(raw):
            try:
                raw = raw()
            except Exception:  # noqa: BLE001 - missing evidence, not an error
                return None
        return cls._sanitize_pause_catalogue(raw) if raw is not None else None

    def _matched_hazard(self) -> tuple[int, tuple[tuple[float, float], ...]] | None:
        """The current match's element 16, resolved once and kept."""
        raw = self._matched_hazard_catalogue
        if callable(raw):
            raw = self._matched_hazard_catalogue = self._resolve_hazard_catalogue(raw)
        return raw

    def _seed_stall_run(self) -> None:
        """Re-derive the flat near-stop run in progress from the trace (#452)."""
        self._clear_stall()
        if self._state not in (STATE_RUNNING, STATE_PAUSED, STATE_ENDING):
            return
        band = self._stall_band()
        if band is None:
            return
        lo = hi = None
        start = None
        for ts, p in reversed(self._power_readings):
            p = float(p)
            if not band[0] <= p <= band[1]:
                break
            nlo = p if lo is None else min(lo, p)
            nhi = p if hi is None else max(hi, p)
            if nhi - nlo > band[2]:
                break
            lo, hi, start = nlo, nhi, ts
        if start is not None and lo is not None and hi is not None:
            # The restored match stands in for the one the run began under.
            self._begin_stall_run(start, lo)
            self._stall_run_hi = hi

    def _gate_spans(self) -> list[tuple[float, float]]:
        """The spans the gates' programme time leaves out, in order and merged:
        every finished stall (item 511) and every finished user pause (item 514)."""
        stalls = self._stall_spans if STALL_EXCLUDED_FROM_GATES else []
        pauses = self._user_pause_spans if USER_PAUSE_EXCLUDED_FROM_GATES else []
        if not pauses:
            return stalls
        if not stalls:
            return pauses
        return _merge_spans([*stalls, *pauses])

    def _gate_elapsed_s(self, timestamp: datetime) -> float:
        """Elapsed seconds the duration-based end gates read (item 511): the
        cycle's wall clock less every finished stall and user pause (item 514).
        0.0 with no cycle open."""
        start = self._current_cycle_start
        if start is None:
            return 0.0
        elapsed = (timestamp - start).total_seconds()
        spans = self._gate_spans()
        if spans:
            elapsed = max(0.0, elapsed - sum(length for _at, length in spans))
        return elapsed

    def _wall_offset_s(self, offset_s: float) -> float:
        """A programme-time offset from the cycle start as wall-clock seconds
        (item 511): each left-out span that began before it moves it later."""
        shift = 0.0
        for at, length in self._gate_spans():
            if offset_s < at - shift:
                break
            shift += length
        return offset_s + shift

    def _match_readings(self) -> list[tuple[datetime, float]]:
        """The trace the live matcher reads (item 511): each finished stall cut
        out and every later reading moved back by it, so the duration, the
        Stage-1 ratio and the in-progress Stage-4 stretch are programme time and
        the shape has no plateau the programme never made. A stall still shown
        stays in, as before: its evidence includes the current match's reading
        of it. The stored trace keeps every reading."""
        return self._cut_readings(self._gate_spans())

    def user_paused_s(self, timestamp: datetime) -> float:
        """Seconds of user pause in the cycle up to ``timestamp``: every finished
        pause and the one still open. The clock :meth:`progress_elapsed_s` expects
        its caller to have taken them out of (the manager's own is net of them;
        the Playground's switch event, PR #558 review). 0.0 with no cycle open."""
        start = self._current_cycle_start
        if start is None:
            return 0.0
        total = sum(n for _at, n in self._user_pause_spans)
        since = self._user_pause_since
        if self._user_paused and since is not None:
            total += max(0.0, (dt_util.as_utc(timestamp) - max(since, start)).total_seconds())
        return total

    def open_user_pause_s(self) -> float:
        """Seconds of the user pause still open that :meth:`_match_readings` spans
        (#530): it leaves out a pause only once the resume banks it, so up to the
        last reading the open one is still in its span. Net of the finished spans
        it overlaps, so the span less this is programme time as banking it there
        would leave it. 0.0 without one, or when the gates keep user pauses."""
        since, start = self._user_pause_since, self._current_cycle_start
        if (
            not USER_PAUSE_EXCLUDED_FROM_GATES or not self._user_paused
            or since is None or start is None or not self._power_readings
        ):
            return 0.0
        begin = max(since, start)
        length = (self._power_readings[-1][0] - begin).total_seconds()
        if length <= 0:
            return 0.0
        spans = self._gate_spans()
        merged = _merge_spans([*spans, ((begin - start).total_seconds(), length)])
        return max(0.0, sum(n for _at, n in merged) - sum(n for _at, n in spans))

    def open_halt_s(self) -> float:
        """Seconds of programme time standing still that :meth:`_match_readings`
        still spans (#530): the open user pause (:meth:`open_user_pause_s`) and
        the stall shown now, which the trace keeps until it is banked but which
        progress already leaves out from its first reading (item 514). Their
        union, net of the finished spans the trace already cuts, so the span
        less this is programme time. 0.0 without either. Never raises."""
        try:
            start = self._current_cycle_start
            if start is None or not self._power_readings:
                return 0.0
            last = self._power_readings[-1][0]
            opened: list[tuple[float, float]] = []
            since = self._user_pause_since
            if USER_PAUSE_EXCLUDED_FROM_GATES and self._user_paused and since is not None:
                begin = max(since, start)
                opened.append(((begin - start).total_seconds(), (last - begin).total_seconds()))
            run = self._stall_run_start
            if (
                STALL_EXCLUDED_FROM_PROGRESS and STALL_CURRENT_EXCLUDED_FROM_PROGRESS
                and self._stall_active and run is not None
            ):
                begin = max(run, start)
                opened.append(((begin - start).total_seconds(), (last - begin).total_seconds()))
            opened = [(at, n) for at, n in opened if n > 0]
            if not opened:
                return 0.0
            spans = self._gate_spans()
            merged = _merge_spans([*spans, *opened])
            return max(0.0, sum(n for _at, n in merged) - sum(n for _at, n in spans))
        except Exception:  # pylint: disable=broad-exception-caught
            return 0.0

    def _cut_readings(
        self, spans: list[tuple[float, float]]
    ) -> list[tuple[datetime, float]]:
        """The trace with ``spans`` cut out, every later reading moved back by them
        (`match_rules.stall_cut_plan`). The trace itself when there is none."""
        start = self._current_cycle_start
        if not spans or start is None:
            return self._power_readings
        readings = self._power_readings
        plan = match_rules.stall_cut_plan(
            [(ts - start).total_seconds() for ts, _p in readings], spans
        )
        return [
            (readings[i][0] - timedelta(seconds=shift), readings[i][1]) if shift
            else readings[i]
            for i, shift in plan
        ]

    def _progress_spans(
        self, timestamp: datetime | None
    ) -> tuple[list[tuple[float, float]], tuple[float, float] | None]:
        """``(finished stalls, the stall shown now as (at, seconds so far) or None)``
        that progress leaves out (item 514)."""
        if not STALL_EXCLUDED_FROM_PROGRESS:
            return [], None
        start, run = self._current_cycle_start, self._stall_run_start
        current = None
        if (
            STALL_CURRENT_EXCLUDED_FROM_PROGRESS and self._stall_active
            and start is not None and run is not None and timestamp is not None
        ):
            current = (
                max(0.0, (run - start).total_seconds()),
                max(0.0, (dt_util.as_utc(timestamp) - run).total_seconds()),
            )
        return list(self._stall_spans), current

    def progress_elapsed_s(self, elapsed_s: float, timestamp: datetime | None) -> float:
        """``elapsed_s`` less the stalled time progress leaves out (item 514).

        ``elapsed_s`` is the caller's own clock: the manager's net of the user
        pause, the Playground's replay offset. ``timestamp`` is now (the stall
        shown at this moment counts up to it)."""
        finished, current = self._progress_spans(timestamp)
        stalled = sum(length for _at, length in finished)
        if current is not None:
            stalled += current[1]
        return max(0.0, float(elapsed_s) - stalled)

    def progress_trace(self, timestamp: datetime | None) -> list[tuple[datetime, float]]:
        """The trace progress reads (item 514): the live matcher's, and with a
        stall shown now everything from its first reading on is left out too.
        A copy, like :meth:`get_power_trace`."""
        finished, current = self._progress_spans(timestamp)
        if current is not None:
            finished = [*finished, (current[0], math.inf)]
        return list(self._cut_readings(finished))

    def _bank_stall(self, timestamp: datetime) -> None:
        """Keep the run that ends at ``timestamp`` if it is shown as stalled."""
        start, run_start = self._current_cycle_start, self._stall_run_start
        if self._stall_active and start is not None and run_start is not None:
            self._stall_spans.append((
                max(0.0, (run_start - start).total_seconds()),
                max(0.0, (timestamp - run_start).total_seconds()),
            ))

    def _clear_stall(self) -> None:
        self._stall_run_start = None
        self._stall_run_lo = self._stall_run_hi = 0.0
        self._stall_active = False
        self._stall_match = None
        self._stall_eval = None
        self._stall_now = None
        self._stall_run_abrupt = False

    def _begin_stall_run(self, timestamp: datetime, power: float) -> None:
        """A new flat near-stop run starts at this reading: snapshot the match."""
        self._stall_run_start = timestamp
        self._stall_run_lo = self._stall_run_hi = power
        self._stall_eval = None
        self._stall_now = None
        # Item 514: straight out of activity, judged on the reading before this
        # one (a restart re-derives it from the restored trace).
        self._stall_run_abrupt = False
        band = self._stall_band() if STALL_ABRUPT_PEAK_FRACTION > 0 else None
        if band is not None:
            prev = next(
                (float(p) for ts, p in reversed(self._power_readings) if ts < timestamp), None
            )
            self._stall_run_abrupt = prev is not None and prev >= max(
                STALL_ABRUPT_PEAK_FRACTION * float(self._cycle_max_power), 2.0 * band[1]
            )
        self._stall_match = (
            self._matched_profile if self._expected_duration > 0 else None,
            float(self._expected_duration),
            self._matched_terminal_high,
            self._matched_stall_catalogue,
        )

    def _stall_evidence(self) -> tuple[float, bool, bool] | None:
        """``(required s, owes work, owes its spin)`` of the current run, or None."""
        if self._stall_run_start is None:
            return None
        if self._stall_eval is None:
            self._stall_eval = self._stall_evaluate()
        return self._stall_eval

    def _stall_holds_standby_band(self) -> bool:
        """Whether the current flat run says the programme is not done (#452).

        Only the strongest evidence holds a finalize: the match the run began
        under ends on a terminal high-power block (#399) this cycle has not
        produced yet. A matcher that re-reads the halt as a finished SHORTER
        programme cannot release it, and the plain position test the display also
        accepts holds nothing (a programme matched to a longer one ends "early"
        every time). Independent of the display's wait: the finalize's own 10 min
        window and expected-duration gate already say "long enough".
        """
        if not STALL_HOLDS_STANDBY_BAND or self._stall_band() is None:
            return False
        evidence = self._stall_evidence()
        if self._stall_abrupt_owes():
            return True  # item 514: an abrupt halt under a match that owes work
        return bool(evidence and evidence[2] and self._stall_now_evidence()[1])

    def _stall_abrupt_owes(self) -> bool:
        """Item 514: the run began straight out of activity under a MATCHED
        programme that still owes work, so the current match's verdict (the
        plateau read as a finished shorter programme) is not needed."""
        if not (self._stall_run_abrupt and self._stall_match and self._stall_match[0]):
            return False
        evidence = self._stall_evidence()
        return bool(evidence and evidence[1])

    def _stall_now_evidence(self) -> tuple[bool, bool]:
        """``(owes work, owes its spin)`` by the CURRENT match, for the current run.

        Both matches must agree before anything shows or holds: the one the run
        began under can be a prefix match of a longer programme (the last live
        tick before a real end differs from the complete match on 17.5% of
        cycles, audit MATCH-DECIDE-02), and the current one can be the halt read
        as a finished shorter programme. Measured with ``end_gate_eval.py
        --halt-at``: requiring both cut real ends held under a 45 min display-on
        tail 15 -> 6 of 258 and kept 28 of the 48 halts the pre-plateau match
        alone kept open. With no current match the pre-plateau verdict stands.
        """
        if self._stall_now is not None:
            return self._stall_now
        start, run_start = self._current_cycle_start, self._stall_run_start
        expected = float(self._expected_duration)
        block = self._matched_terminal_high
        if not (self._matched_profile and expected > 0 and start and run_start):
            evidence = self._stall_evidence()
            now = (bool(evidence and evidence[1]), bool(evidence and evidence[2]))
        elif block is not None and block[0] >= ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC:
            needed = float(block[1]) * ANTI_CREASE_TERMINAL_MATCH_FRAC
            offset_s = float(block[2]) if len(block) >= 3 else float(block[0]) * expected
            ceiling_w = float(block[3]) if len(block) >= 4 else None
            spin = needed > 0 and self._high_power_seconds_since(
                offset_s, ceiling_w=ceiling_w
            ) < needed
            now = (spin, spin)
        else:
            # Programme time (item 511): an earlier stall is not progress.
            position = self._gate_elapsed_s(run_start) / expected
            now = (position < STALL_OWES_MAX_POSITION, False)
        self._stall_now = now
        return now

    def _set_stalled(self, stalled: bool, timestamp: datetime) -> None:
        """Flip the stall flag (one place, so the eval harness can observe it)."""
        if stalled == self._stall_active:
            return
        self._stall_active = stalled
        if stalled:
            self._logger.info(
                "Cycle stalled: flat %.1f-%.1f W (stop %.2f W) for %.0fs, matched %s; "
                "shown as paused (display only, the cycle stays open)",
                self._stall_run_lo,
                self._stall_run_hi,
                self._config.stop_threshold_w,
                (timestamp - (self._stall_run_start or timestamp)).total_seconds(),
                self._matched_profile,
            )
        else:
            self._logger.debug("Cycle no longer stalled at %s", timestamp)

    def _stall_band(self) -> tuple[float, float, float] | None:
        """``(low_w, high_w, flatness_w)`` a stall plateau must sit in, or None."""
        if self._config.device_type not in STALL_DEVICE_TYPES:
            return None
        stop = float(self._config.stop_threshold_w)
        peak = float(self._cycle_max_power)
        if stop <= 0 or peak <= 0:
            return None
        high = min(standby_near_stop_ceiling(stop), peak * STANDBY_BAND_MAX_FRACTION)
        if high < stop:
            return None
        flat = max(STANDBY_BAND_FLATNESS_FLOOR_W, peak * STANDBY_BAND_FLATNESS_FRACTION)
        return (stop, high, flat)

    def _stall_evaluate(self) -> tuple[float, bool, bool]:
        """``(required seconds, owes work, owes its spin)`` for the current run,
        from the match it began under."""
        start = self._current_cycle_start
        run_start = self._stall_run_start
        name, expected, block, cat = self._stall_match or (None, 0.0, None, None)
        if not (name and expected > 0 and start and run_start):
            return (STALL_UNMATCHED_MIN_S, True, False)
        cat = self._resolve_stall_catalogue(cat)
        position = max(0.0, self._gate_elapsed_s(run_start) / expected)  # item 511
        # Owes work: the terminal high-power block (#399) not yet produced, or,
        # for a programme without one, a run that began well before its end.
        owes_spin = False
        if block is not None and block[0] >= ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC:
            needed = float(block[1]) * ANTI_CREASE_TERMINAL_MATCH_FRAC
            offset_s = float(block[2]) if len(block) >= 3 else float(block[0]) * expected
            ceiling_w = float(block[3]) if len(block) >= 4 else None
            owes_spin = needed > 0 and self._high_power_seconds_since(
                offset_s, ceiling_w=ceiling_w
            ) < needed
            owes = owes_spin
        else:
            owes = position < STALL_OWES_MAX_POSITION
        # Ambiguity is not a reason to refuse here: the display only waits, it
        # never shortens anything (unlike the hazard gate this mirrors).
        if cat is None or cat[0] < END_GATE_HAZARD_MIN_CYCLES:
            return (STALL_UNMATCHED_MIN_S, owes, owes_spin)
        later = [d for f, d in cat[1] if f >= position - END_GATE_HAZARD_POSITION_SLACK]
        need = max(STALL_MIN_S, END_GATE_HAZARD_MARGIN * max(later, default=0.0))
        return (need, owes, owes_spin)

    def _update_stall(self, timestamp: datetime, power: float) -> None:
        """Track the flat near-stop run of an open cycle and flag a stall (#452).

        O(1) per reading; the evidence is computed once per run and match.
        """
        band = self._stall_band()
        if band is None or not (band[0] <= power <= band[1]):
            if self._stall_run_start is not None or self._stall_active:
                self._bank_stall(timestamp)  # item 511
                self._set_stalled(False, timestamp)
                self._clear_stall()
            return
        if self._stall_run_start is None:
            self._begin_stall_run(timestamp, power)
        else:
            lo = min(self._stall_run_lo, power)
            hi = max(self._stall_run_hi, power)
            if hi - lo > band[2] and not self._stall_active:
                # Not flat: a new run starts here. A stall already shown stays
                # shown while readings stay in the band.
                self._begin_stall_run(timestamp, power)
            else:
                self._stall_run_lo, self._stall_run_hi = lo, hi
        run_s = (timestamp - self._stall_run_start).total_seconds()
        if self._stall_eval is None and run_s < min(STALL_MIN_S, STALL_UNMATCHED_MIN_S):
            return
        evidence = self._stall_evidence()
        if evidence is not None:
            self._set_stalled(
                run_s >= evidence[0] and evidence[1]
                and (self._stall_now_evidence()[0] or self._stall_abrupt_owes()),
                timestamp,
            )

    def _hide_probe(self, hidden: bool) -> None:
        """Item 501: whether the probe about to begin is hidden. Called BEFORE the
        transition to STARTING, whose callback already refreshes the entities."""
        self._probe_hidden = hidden
        self._probe_hidden_state = self._state
        self._probe_hidden_sub_state = self._sub_state

    def _return_probe_to_terminal(self, timestamp: datetime, power: float) -> None:
        """Item 515: a false start goes back to the terminal state it began in.

        With that state's entry time and sub-state, and without the probe's
        readings, as ``reset()`` leaves a terminal state: no cycle is open, so a
        later force-stop or "Done now" there records nothing. A reading still in
        the band marks the next probe as a standby re-probe (items 501, 510).
        """
        back = self._probe_terminal_from
        if back is None:
            return
        state, entered, sub_state = back
        self._transition_to(state, timestamp)
        if entered is not None:
            self._state_enter_time = entered
            self._time_in_state = max(0.0, (timestamp - entered).total_seconds())
        self._sub_state = sub_state
        self._power_readings = []
        self._prune_synthetic()
        self._current_cycle_start = None
        self._last_active_time = None
        self._cycle_max_power = 0.0
        self._energy_since_idle_wh = 0.0
        self._time_above_threshold = 0.0
        self._standby_reprobe = power >= self._config.stop_threshold_w

    def _show_probe_with_evidence(self) -> None:
        """Item 501: a hidden probe is shown once it has filled part of the energy gate."""
        if self._probe_hidden and self._energy_since_idle_wh >= (
            STANDBY_REPROBE_SHOW_ENERGY_FRACTION * self._config.start_energy_threshold
        ):
            self._probe_hidden = False

    @property
    def _gate_cadence(self) -> float:
        """Cadence the pause/end gates are sized from (#424/#427).

        ``_p95_dt`` is the 2nd-largest of the last 20 intervals by construction,
        so it tracks the worst *gap* rather than the reporting rate. That is the
        right input for the outage ceilings (a gap must be judged against the
        worst gap we consider normal) but the wrong one for the gates below,
        which multiply it by three: once a publish-on-change plug falls silent at
        standby, the only intervals left are the long quiet ones, p95 collapses
        onto them, and each gate becomes ~3x the silence it is supposed to be
        measuring. The accumulator advances one interval per reading, so the
        cycle then needs ~3 more readings - a gate that is set by, and grows
        with, its own input. Measured on the #427 trace: a 297 s sensor silence
        followed by a 481 s keepalive lifted the end gate from 45 s to 1455 s and
        held the cycle in PAUSED for 25.5 min.

        Capping p95 at a multiple of the *median* keeps the estimate robust: a
        genuinely slow sensor reports slowly every time, so its median equals its
        p95 and the cap never binds (a 300 s-cadence meter keeps its 900 s gate);
        a fast sensor that went quiet has a small median, so the isolated holes
        cannot triple the gate. Only these two gates read it - ``_p95_dt`` itself
        is left alone so every outage ceiling keeps the cadence snapshot it was
        tuned against (register items 213, 215).

        The cap alone was not enough, and the reason is worth keeping: it is
        computed over the same 20-interval window it is meant to protect. Once a
        publish-on-change plug falls silent the watchdog's own 0 W keepalives are
        the only readings left, so the median collapses onto the injection spacing
        too and ``5 x median`` stops binding - the gate then grows with our
        injection rate instead of the plug's. Fixed at the source (register item
        289): ``process_reading`` no longer trains the cadence on synthetic
        readings, so this window describes the sensor and nothing else.
        """
        if len(self._recent_dts) < 5:
            return self._p95_dt
        median_dt = median_fast(self._recent_dts)
        return min(self._p95_dt, GATE_CADENCE_MEDIAN_FACTOR * median_dt)

    @property
    def _dynamic_pause_threshold(self) -> float:
        """Calculate dynamic pause threshold based on sampling cadence."""
        # User requirement: T_pause >= 3 * p95_update_interval
        # Default 15s or 3 * p95
        return max(15.0, 3.0 * self._gate_cadence)

    @property
    def _dynamic_end_threshold(self) -> float:
        """Calculate dynamic end candidate threshold."""
        # Keep this generic for pause->ending transitions across all device types.
        base = 3.0 * self._gate_cadence
        # Ensure end threshold is at least 15s greater than pause threshold
        return max(base, self._dynamic_pause_threshold + 15.0)

    def _update_cadence(self, dt: float) -> None:
        """Update rolling cadence statistics."""
        if dt <= 0.1:
            return
        self._recent_dts.append(dt)
        if len(self._recent_dts) > 20:
            self._recent_dts.pop(0)

        # Calculate p95 if enough samples
        if len(self._recent_dts) >= 5:
            # Pure Python, bit-identical to np.percentile (audit PERF-07): on 20
            # values NumPy's call overhead was the detector's top per-sample cost.
            self._p95_dt = percentile_linear(self._recent_dts, 95)
        else:
            self._p95_dt = max(dt, 1.0)

    def refresh_match(self, timestamp: datetime) -> None:
        """Run the match tick now, outside its interval. The manager hands a
        program picked by hand over this way before it judges a door opened in
        PAUSED (#524): the pin's matcher branch answers synchronously."""
        self._try_profile_match(timestamp, force=True)

    def match_frozen(self, timestamp: datetime) -> bool:
        """Whether no match lands now, a pin's included: the anti-crease freeze
        (#296), which ``_try_profile_match`` and ``update_match`` both honour."""
        return bool(self._matched_profile and self._in_anticrease_freeze(timestamp))

    def _try_profile_match(self, timestamp: datetime, force: bool = False) -> None:
        """Attempt to invoke the profile matcher if conditions are met.

        Args:
            timestamp: Current timestamp.
            force: If True, run match immediately regardless of interval.
        """
        if not self._profile_matcher:
            return
        if not self._power_readings:
            return

        # Terminal-tail match freeze (dishwashers): once we are in ENDING with a
        # profile already matched and power has been sustained-quiet, the active
        # cycle is over - only the passive drain/dry tail remains. Re-matching on
        # the growing idle tail inflates the observed duration and drifts the
        # Stage-4 duration-agreement toward a LONGER near-duplicate profile,
        # flipping the label and stalling smart-termination on the ambiguity gate.
        # Keep the active-phase match instead. Self-correcting: a real resume sends
        # a high reading that leaves ENDING, so this guard stops applying.
        if (
            self._state == STATE_ENDING
            and self._config.device_type == "dishwasher"
            and self._matched_profile
            and self._time_below_threshold >= DISHWASHER_MATCH_FREEZE_QUIET_SECONDS
        ):
            # The freeze also stops the manager's match tick, the only place the #375
            # sustained-quiet release ran: a verified pause engaged before the freeze
            # was never released, and every ENDING finalize stayed blocked until the
            # force stop (~8 h on a plug that keeps reporting 0 W; found by the F7
            # parity harness on three TRON4R dishwasher cycles). Run the same rule here.
            if self._verified_pause and not self._user_paused and self._power_readings:
                pause = match_rules.decide_pause_release(
                    verified_pause=True,
                    current_matched=self._matched_profile,
                    current_power=float(self._power_readings[-1][1]),
                    stop_threshold_w=float(self._config.stop_threshold_w),
                    user_paused=False,
                    expected_duration=float(self._expected_duration or 0.0),
                    current_duration=(
                        self._power_readings[-1][0] - self._power_readings[0][0]
                    ).total_seconds(),
                    time_below=self._time_below_threshold_gapfree,
                    program=self._matched_profile,
                )
                for level, msg, args in pause.log:
                    self._logger.log(level, msg, *args)
                self._verified_pause = pause.verified_pause
            return

        # Terminal-tail match freeze (anti-crease, #296): once a washer/dryer with
        # anti-wrinkle enabled is past its expected duration and has settled into
        # the low-power tumble tail, re-matching on the growing flat tail drifts the
        # label toward a LONGER near-duplicate (its expected duration grows), which
        # pushes the anti-crease finalize gate out and breaks Smart Termination -
        # the field failure that merges back-to-back washes.  Keep the good
        # pre-tail match instead.  Self-correcting: a new wash's heating burst above
        # anti_wrinkle_max_power leaves the tail regime, so this stops applying and
        # matching re-arms for the next cycle.
        if self.match_frozen(timestamp):
            return

        # Rate limiting
        if not force and self._last_match_time:
            elapsed = (timestamp - self._last_match_time).total_seconds()
            interval = float(self._config.match_interval)
            if HALVE_UNCOMMITTED_MATCH_INTERVAL and not getattr(self, "_match_committed", True):
                interval /= 2.0
            if elapsed < interval:
                return

        self._last_match_time = timestamp

        # Call the matcher
        try:
            result = self._profile_matcher(self._match_readings())
            # If synchronous result returned, process it.
            # If None returned (async offload), the matcher is responsible for
            # calling update_match later.
            if result:
                self.update_match(result)

        except Exception as e:  # pylint: disable=broad-exception-caught
            self._logger.debug("Profile match failed: %s", e)

    # Maximum reasonable cycle duration accepted by the detector.  Anything
    # longer is rejected as corrupted data and replaced with the
    # _SANITIZE_INVALID_SENTINEL so downstream gates fall through to the
    # unmatched / no-expected-duration path. It was 6 h, which made every match
    # to a longer programme (a 6.8-8 h wash+dry, #502) no match at all here while
    # the manager showed it: no Smart Termination, no zombie killer, and the
    # unmatched idle guard instead.
    _SANITIZE_MAX_EXPECTED_DURATION = float(MAX_PLAUSIBLE_PROGRAMME_S)  # 16 h
    _SANITIZE_INVALID_SENTINEL = 0.0  # 0 == "no valid expected_duration"

    def _sanitize_expected_duration(
        self, raw: Any, *, source: str = "update_match"
    ) -> float:
        """Coerce ``raw`` into a finite float in (0, 16h] or return 0.0.

        The class invariant is that ``self._expected_duration`` is either a
        finite, strictly positive float ≤ 16 hours, or 0.0 meaning "no valid
        expected duration".  Every code path that assigns ``_expected_duration``
        (live profile-match callbacks AND restored snapshots) routes through
        this helper so the gates in STATE_ENDING and ``_should_defer_finish``
        can trust the value without re-validating.

        Emits a DEBUG log line distinguishing the rejection reason - the
        ``<= 0`` and ``> 16h`` markers are part of issue #197's regression
        contract and tests assert on them.
        """
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            self._logger.debug(
                "%s: invalid raw_expected_duration %r, defaulting to 0.0",
                source, raw,
            )
            return self._SANITIZE_INVALID_SENTINEL
        if not math.isfinite(value):
            self._logger.debug(
                "%s: invalid raw_expected_duration %r, defaulting to 0.0",
                source, raw,
            )
            return self._SANITIZE_INVALID_SENTINEL
        if value <= 0:
            self._logger.debug(
                "%s: invalid raw_expected_duration %r (<= 0), defaulting to 0.0",
                source, raw,
            )
            return self._SANITIZE_INVALID_SENTINEL
        if value > self._SANITIZE_MAX_EXPECTED_DURATION:
            self._logger.debug(
                "%s: invalid raw_expected_duration %r (> %.0fh), defaulting to 0.0",
                source, raw, self._SANITIZE_MAX_EXPECTED_DURATION / 3600.0,
            )
            return self._SANITIZE_INVALID_SENTINEL
        return value

    @staticmethod
    def _sanitize_terminal_quiet(raw: Any) -> float | None:
        """Coerce a measured post-activity quiet span into a finite, non-negative
        float, else None (register item 297).

        Same discipline as the two siblings: None means "no opinion", and for a
        DISHWASHER ``_keep_tail_cap`` then behaves exactly as it did before this
        element existed. Other device types never reach that branch - they are
        capped at ``_last_active_time`` higher up - so None changes nothing for
        them either way. Bounded above by ``TERMINAL_QUIET_CAP_S`` so a corrupted
        or hand-edited value cannot license an unbounded tail - the one thing
        this field exists to prevent.
        """
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(value) or value < 0:
            return None
        return min(value, TERMINAL_QUIET_CAP_S)

    @staticmethod
    def _sanitize_programme_tail(raw: Any) -> float | None:
        """Element 18 as a finite non-negative float (0.0: only the device has a
        tail), else None (not armed)."""
        if raw is None or isinstance(raw, bool):
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        return value if math.isfinite(value) and value >= 0 else None

    @staticmethod
    def _sanitize_tail_evidence(raw: Any) -> tuple[bool, bool] | None:
        """Element 19 as ``(pulsed, item9_armed)`` booleans, else None."""
        if isinstance(raw, (tuple, list)) and len(raw) == 2 and all(
            isinstance(x, bool) for x in raw
        ):
            return (raw[0], raw[1])
        return None

    @staticmethod
    def _sanitize_positive(raw: Any) -> float | None:
        """A finite positive float from a snapshot, else None."""
        if raw is None or isinstance(raw, bool):
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        return value if math.isfinite(value) and value > 0.0 else None

    @staticmethod
    def _sanitize_run_expected(raw: Any) -> float | None:
        """Coerce element 17 to a positive duration or None (no per-run expectation)."""
        return CycleDetector._sanitize_trusted_min(raw)

    def _gate_expected_s(self, gate: str) -> float:
        """The expected duration ``gate`` reads (audit item 2): the matched
        profile's, or this run's own from its nearest members when that is
        SHORTER, never below ``RUN_EXPECT_FLOOR_RATIO`` of it, never while the
        match is ambiguous. ``gate`` is one of ``RUN_EXPECT_GATES``. Shorten-only.
        """
        exp = float(self._expected_duration)
        run = self._matched_run_expected_s
        if (
            gate not in RUN_EXPECT_GATES
            or run is None
            or exp <= 0
            or self._match_ambiguous
            or not self._matched_profile
            or not run < exp
        ):
            return exp
        return max(float(run), RUN_EXPECT_FLOOR_RATIO * exp)

    @staticmethod
    def _sanitize_trusted_min(raw: Any) -> float | None:
        """Coerce element 13 to a positive duration or None ("nothing vouched")."""
        if raw is None or isinstance(raw, bool):
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(value) or not 0.0 < value <= CycleDetector._SANITIZE_MAX_EXPECTED_DURATION:
            return None
        return value

    @staticmethod
    def _sanitize_pause_catalogue(
        raw: Any,
    ) -> tuple[int, tuple[tuple[float, float], ...]] | None:
        """Coerce element 14 to ``(traced, ((fraction, seconds), ...))`` or None."""
        try:
            traced, pauses = raw
            out = tuple(
                (float(f), float(d)) for f, d in pauses
                if math.isfinite(float(f)) and math.isfinite(float(d)) and float(d) >= 0
            )
            return (int(traced), out) if int(traced) > 0 else None
        except (TypeError, ValueError, OverflowError):
            return None

    def _sanitized_match_catalogue(
        self, raw: Any, profile_name: Any,
    ) -> tuple[int, tuple[tuple[float, float], ...]] | None:
        """:meth:`_sanitize_pause_catalogue` of ``profile_name``'s element 14,
        memoised on the object.

        Both producers (the manager and the Playground) hand in the store's cached
        catalogue, one object per evidence fingerprint and stop threshold, so the
        same object arrives on every match tick until a cycle joins or leaves the
        profile, a trace is rewritten or the threshold moves, each of which builds
        a new one. Sanitising walked every pause of the profile's traced evidence,
        on the event loop: 1.6 / 28 / 112 ms per tick at 23 / 300 / 1000 cycles
        (since item 601 the store hands in its frontier, a handful of pairs).
        Only a catalogue that cannot change in place is memoised (a tuple of
        ``(int, tuple of (number, number) tuples)``), and the memo holds the
        object, so an identity hit is always the value a fresh sanitise returns.
        The programme only picks the entry: a new object replaces it.
        """
        if not isinstance(profile_name, str):
            return self._sanitize_pause_catalogue(raw)
        memo = self._pause_catalogue_memo
        hit = memo.pop(profile_name, None)
        if hit is not None and hit[0] is raw:
            memo[profile_name] = hit  # most recently used last
            return hit[1]
        out = self._sanitize_pause_catalogue(raw)
        if _immutable_catalogue(raw):
            memo[profile_name] = (raw, out)
            while len(memo) > _PAUSE_CATALOGUE_MEMO_MAX:
                del memo[next(iter(memo))]
        return out

    def _hazard_wait(self, timestamp: datetime, base: float) -> float:
        """The ENDING fallback wait the matched profile's own pauses justify.

        Audit DETECT-16: "no soak left after 1.05x expected" generalised to "no
        soak this programme has ever shown from this position": END_GATE_HAZARD_
        MARGIN x the longest resumed pause its traced evidence began at or after
        this quiet's start (less a slack), clamped to [off_delay, base]. Shorten-
        only, and only with END_GATE_HAZARD_MIN_CYCLES traced cycles of evidence
        (:meth:`_hazard_evidence`: an ambiguous match reads every contender's,
        a thin profile the device's pool); otherwise ``base``. Measured (prototype,
        292 cycles): washer median lag 16.17 -> 12.50 min, early ends 0 -> 0,
        splits unchanged; the 2026-11-03 extension in const.py.
        """
        return self._hazard_wait_for(
            timestamp, base, self._matched_pause_catalogue,
            self._expected_duration, self._match_ambiguous, self._matched_hazard,
        )

    @classmethod
    def _hazard_evidence(cls, cat: Any, ambiguous: bool, ext: Any) -> Any:
        """The catalogue the hazard gate reads, or None (no evidence: ``base``).

        The matched profile's own (element 14) for an unambiguous match with
        END_GATE_HAZARD_MIN_CYCLES traced cycles; otherwise element 16, which the
        producer builds for exactly the cases element 14 cannot serve: an ambiguous
        match (the catalogues of every programme within the ambiguity margin) and
        a thinly traced profile (the device's pooled catalogue). ``ext`` may be
        lazy; it is resolved only here, past element 14.
        """
        if not ambiguous and cat is not None and cat[0] >= END_GATE_HAZARD_MIN_CYCLES:
            return cat
        ext = cls._resolve_hazard_catalogue(ext)
        if ext is not None and ext[0] >= END_GATE_HAZARD_MIN_CYCLES:
            return ext
        return None

    def _hazard_wait_for(
        self, timestamp: datetime, base: float, cat: Any, expected: float, ambiguous: bool,
        ext: Any = None,
    ) -> float:
        """:meth:`_hazard_wait` for a match with these values (register item 469b)."""
        cat = self._hazard_evidence(cat, ambiguous, ext)
        if (
            cat is None
            or not self._matched_profile
            or expected <= 0
            or self._current_cycle_start is None
        ):
            return base
        elapsed = self._gate_elapsed_s(timestamp)  # programme time (item 511)
        # Where the quiet run began. An outage inside it is still part of the run
        # (item 266), or the outage would read as progress and drop the very pause
        # being waited out from `later`.
        quiet_run = self._time_below_threshold + self._time_below_unobserved
        position = max(0.0, (elapsed - quiet_run) / expected)
        later = [d for f, d in cat[1] if f >= position - END_GATE_HAZARD_POSITION_SLACK]
        need = END_GATE_HAZARD_MARGIN * max(later) if later else 0.0
        return max(float(self._config.off_delay), min(float(base), need))

    @staticmethod
    def _sanitize_longest_candidate(raw: Any) -> float:
        """Coerce the longest plausible candidate duration to a usable bound.

        Unlike the three siblings above, "no opinion" is ``0.0`` rather than
        ``None``: the ENDING gate reads a non-positive bound as "no information"
        and keeps the old refusal, which is the safe direction. Not routed
        through ``_sanitize_expected_duration`` because 0.0 is legitimate here
        and that helper logs it as invalid.
        """
        try:
            value = float(raw or 0.0)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if not math.isfinite(value):
            return 0.0
        return value if 0.0 < value <= CycleDetector._SANITIZE_MAX_EXPECTED_DURATION else 0.0

    @staticmethod
    def _sanitize_tail_power(raw: Any) -> float | None:
        """Coerce ``raw`` into a finite, positive float, else None (#364).

        None means "no opinion": ``_smart_term_power_plausible`` then leaves both
        Smart-Termination paths exactly as they behaved before the guard existed.
        """
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            # OverflowError alongside the type errors: `json` keeps an integer
            # literal of any length as an unbounded `int`, and `float()` on one
            # raises rather than returning `inf`, so the non-finite filter below is
            # never reached. Both callers are the reason it matters - the restored
            # state snapshot is hand-editable `.storage` JSON, and
            # `restore_state_snapshot`'s one broad `except` answers a raise with
            # `self.reset()`, which discards the WHOLE restored cycle rather than
            # this one field. "No opinion" is the documented contract; a full reset
            # is not.
            return None
        if not math.isfinite(value) or value <= 0:
            return None
        return value

    @staticmethod
    def _sanitize_terminal_high(
        raw: Any,
    ) -> (
        tuple[float, float]
        | tuple[float, float, float]
        | tuple[float, float, float, float]
        | None
    ):
        """Coerce ``raw`` into a ``(start_frac, seconds)`` pair, a
        ``(start_frac, seconds, start_offset_s)`` triple, or a
        ``(start_frac, seconds, start_offset_s, ceiling_w)`` quad, else None (#399).

        The fourth element is the watts the block was MEASURED against (register
        item 351). Anti-crease measures against ``anti_wrinkle_max_power`` and
        sends a triple; the standby-band path measures against a share of the
        cycle's own peak and must say so, because the live counter has to count
        seconds above the same bar or the two halves compare different things.

        None means "no opinion", which leaves ``_anticrease_spin_pending`` inert and
        the anti-crease finalise exactly as it behaved before the guard existed.

        The arity is PRESERVED rather than normalised (register item 196). A
        two-element payload is what a pre-196 state snapshot, an older caller and
        most tests supply, and it has to keep meaning "no absolute offset, fall back
        to ``start_frac x expected``" - handing it a fabricated 0.0 offset would make
        the guard scan the whole cycle. A malformed third element degrades to the
        pair for the same reason the whole method returns None on garbage: it must
        never be able to disarm a guard that would otherwise arm.
        """
        if raw is None:
            return None
        # A str/bytes is iterable, so `list("11")` is `["1", "1"]` and sanitizes to
        # (1.0, 1.0) - a scalar string silently ARMING the guard off a malformed
        # snapshot, which is the one direction this method promises never to go.
        # Rejected before the iteration so it takes the documented garbage path.
        if isinstance(raw, (str, bytes, bytearray)):
            return None
        try:
            values = list(raw)
        except TypeError:
            return None
        if len(values) not in (2, 3, 4):
            return None
        try:
            start_frac = float(values[0])
            seconds = float(values[1])
        except (TypeError, ValueError, OverflowError):
            # Same reason as _sanitize_tail_power above: an unbounded int raises out
            # of float(), and a raise here costs the whole restored cycle state.
            return None
        if not math.isfinite(start_frac) or not math.isfinite(seconds):
            return None
        if not 0.0 <= start_frac <= 1.0 or seconds <= 0:
            return None
        if len(values) == 2:
            return (start_frac, seconds)
        try:
            start_offset = float(values[2])
        except (TypeError, ValueError, OverflowError):
            return (start_frac, seconds)
        if not math.isfinite(start_offset) or start_offset < 0:
            return (start_frac, seconds)
        if len(values) == 3:
            return (start_frac, seconds, start_offset)
        try:
            ceiling = float(values[3])
        except (TypeError, ValueError, OverflowError):
            return (start_frac, seconds, start_offset)
        # A non-positive or non-finite ceiling degrades to the triple rather than
        # to None: the triple still arms the guard against
        # ``anti_wrinkle_max_power``, and this method must never be able to
        # DISARM a guard that would otherwise arm.
        if not math.isfinite(ceiling) or ceiling <= 0:
            return (start_frac, seconds, start_offset)
        return (start_frac, seconds, start_offset, ceiling)

    def _trailing_mean_power(self, timestamp: datetime, window_s: float) -> float | None:
        """Time-weighted mean power over the trailing ``window_s``, or None when
        there are too few samples to judge.

        Time-weighted (not a plain sample mean) so an irregular reporting cadence -
        a plug that only pushes on change, so quiet stretches are sparse - cannot
        bias the result toward whichever regime happened to sample more often.
        """
        window: list[tuple[datetime, float]] = []
        for ts, power in reversed(self._power_readings):
            if (timestamp - ts).total_seconds() > window_s:
                break
            window.append((ts, float(power)))
        window.reverse()
        # Explicit gap handling (energy-integration rule): a reading held across an
        # unobserved outage would dominate the trapezoid - e.g. a stale 2000 W sample
        # 290 s before a 284 s dropout, then 5 W, integrates to ~1000 W though every
        # observed recent reading is 5 W, wrongly blocking termination. So drop
        # everything up to and including the most recent outage-sized gap and judge
        # only the clean contiguous tail, the same ceiling the standby / anti-crease
        # window scans reject a holed window with.
        if len(window) >= 2:
            # O(1) ceiling from the maintained p95 cadence (mirrors energy_gap_threshold_s
            # = clip(10x cadence, 60, 3600)), NOT _outage_threshold_s() which rebuilds a
            # NumPy array from every reading - this runs on the per-reading ENDING /
            # anti-crease path, same reasoning as the gap-free tally at L1006.
            max_gap = min(3600.0, max(60.0, 10.0 * self._prior_p95_dt))
            cut = 0
            for i in range(1, len(window)):
                if (window[i][0] - window[i - 1][0]).total_seconds() > max_gap:
                    cut = i
            window = window[cut:]
        if len(window) < SMART_TERM_TAIL_MIN_POINTS:
            return None
        span = (window[-1][0] - window[0][0]).total_seconds()
        if span <= 0:
            return None
        energy = 0.0
        for (t0, p0), (t1, p1) in zip(window, window[1:]):
            energy += (p0 + p1) / 2.0 * (t1 - t0).total_seconds()
        return energy / span

    def _smart_term_power_plausible(self, timestamp: datetime) -> bool:
        """Whether the appliance looks like it is actually FINISHING (#364).

        Both Smart-Termination paths fire at ``elapsed >= 0.98 * expected`` and
        neither asks whether the machine is still working.  When the matcher has
        locked onto a shorter look-alike profile that anchor lands mid-wash, the
        cycle is cut in half and the remainder is recorded as a second cycle.

        The test: compare the trailing mean power against what the matched profile
        itself draws at its own end.  Drawing several times that level is proof we
        are not at the end of anything - whatever the clock says.  Unlike the
        prefix-landscape guard this needs no longer profile to exist in the pool,
        so it also covers the reported case where the programme actually running
        was never trained.

        Shorten-only and fail-open: any missing input returns True, leaving
        behaviour identical to before the guard.  A False can only ever *block* an
        early finish - the power-based fallback timeout still ends the cycle.
        """
        tail_power = self._matched_tail_power
        if tail_power is None or tail_power <= 0:
            return True
        mean_power = self._trailing_mean_power(timestamp, self._tail_window_s())
        if mean_power is None:
            return True
        return mean_power <= tail_power * SMART_TERM_TAIL_MAX_RATIO

    def _tail_window_s(self) -> float:
        """Trailing window that covers the same FRACTION of the run as the profile
        tail it is compared against.

        A fixed window is not comparable across programme lengths: 300 s is 4% of a
        cotton wash but a third of a 15-minute spin-and-drain, whose trailing mean
        would then be the spin itself while its profile tail is the quiet moment
        after the pump stops. Measured on the full corpus, making this proportional
        is strictly better at every threshold.
        """
        expected = self._expected_duration
        if expected <= 0:
            return SMART_TERM_TAIL_WINDOW_S
        return min(
            SMART_TERM_TAIL_WINDOW_S,
            max(SMART_TERM_TAIL_WINDOW_MIN_S, expected * SMART_TERM_TAIL_WINDOW_FRAC),
        )

    def update_match(self, result: tuple[Any, ...] | list[Any] | Any) -> None:  # type: ignore[misc]
        """Process a match result (synchronously).

        Can be called by the matcher callback directly or asynchronously.
        """
        # Terminal-tail match freeze (anti-crease, #296).  This is the single sink
        # for ALL match updates - the detector's own _try_profile_match AND the
        # manager's async 5-min matcher (manager.py calls update_match directly).
        # Once a washer/dryer with anti-wrinkle enabled is past its expected
        # duration and has settled into the low-power tumble tail, re-matching on
        # the growing flat tail drifts the label toward a LONGER near-duplicate (or
        # flips it ambiguous), which pushes out expected_duration and would block
        # the anti-crease finalize - the field failure that merges back-to-back
        # washes.  Keep the good pre-tail match instead.  Self-correcting: a new
        # wash's heating burst above anti_wrinkle_max_power leaves the tail regime,
        # so this stops applying and matching re-arms for the next cycle.
        if (
            self._matched_profile
            and self._power_readings
            and self._in_anticrease_freeze(self._power_readings[-1][0])
        ):
            return
        if isinstance(result, MatchContext):
            result = result.as_sequence()
        # Register item 469(b): an ambiguous match in ENDING may not make the end
        # later (see `ambiguous_ending_match_defers`). Like the freezes above, the
        # detector keeps the match it has; a revoke still applies.
        if (
            match_rules.HOLD_AMBIGUOUS_IN_ENDING
            and isinstance(result, (list, tuple))
            and len(result) >= 6
            and result[0] is not None
            and bool(result[5])
            and not bool(result[4])
            and self.ambiguous_ending_match_defers(
                result[2], result[1], result[11] if len(result) >= 12 else 0.0,
                result[13] if len(result) >= 14 else None,
                result[15] if len(result) >= 16 else None,
                profile_name=result[0],
            )
        ):
            self._logger.debug(
                "ENDING: ambiguous match %s not applied, %s kept (item 469)",
                result[0], self._matched_profile,
            )
            return
        # Unpack 5 elements (or 4 for backward compatibility if needed, but wrapper is updated)
        # wrapper returns (name, confidence, duration, phase, is_mismatch)
        # Or MatchResult object if refactored, but currently wrapper returns tuple.

        # Register item 498: what a revoke below discards, kept as the evidence
        # that bounds a verified pause it leaves behind.
        revoked_from = self._matched_profile
        revoked_catalogue = self._matched_pause_catalogue

        is_match_mismatch = False
        match_name: str | None = None
        phase_name: str | None = None
        confidence: float = 0.0
        expected_duration: float = 0.0
        ambiguous: bool = False

        if isinstance(result, (list, tuple)):  # type: ignore[misc]
            result_seq = cast(tuple[Any, ...] | list[Any], result)
            # Optional 6th element: whether the live match is ambiguous
            # (top-1 vs top-2 within MATCH_AMBIGUITY_MARGIN). Used to gate the
            # predictive Smart Termination below.
            if len(result_seq) >= 6:
                ambiguous = bool(result_seq[5])
            if len(result_seq) >= 5:
                (
                    raw_name,
                    raw_confidence,
                    raw_expected_duration,
                    raw_phase_name,
                    raw_mismatch,
                ) = result_seq[:5]
                match_name = str(raw_name) if raw_name is not None else None
                try:
                    confidence = float(raw_confidence)
                    if not math.isfinite(confidence):
                        confidence = 0.0
                        self._logger.debug("update_match: invalid raw_confidence %r, defaulting to 0.0", raw_confidence)
                except (TypeError, ValueError, OverflowError):
                    confidence = 0.0
                    self._logger.debug("update_match: invalid raw_confidence %r, defaulting to 0.0", raw_confidence)
                expected_duration = self._sanitize_expected_duration(
                    raw_expected_duration, source="update_match"
                )
                phase_name = str(raw_phase_name) if raw_phase_name is not None else None
                is_match_mismatch = raw_mismatch if isinstance(raw_mismatch, bool) else bool(raw_mismatch)
            else:
                # Fallback for old signature
                if len(result_seq) >= 4:
                    (
                        raw_name,
                        raw_confidence,
                        raw_expected_duration,
                        raw_phase_name,
                    ) = result_seq[:4]
                    match_name = str(raw_name) if raw_name is not None else None
                    try:
                        confidence = float(raw_confidence)
                        if not math.isfinite(confidence):
                            confidence = 0.0
                            self._logger.debug("update_match: invalid raw_confidence %r, defaulting to 0.0", raw_confidence)
                    except (TypeError, ValueError, OverflowError):
                        confidence = 0.0
                        self._logger.debug("update_match: invalid raw_confidence %r, defaulting to 0.0", raw_confidence)
                    expected_duration = self._sanitize_expected_duration(
                        raw_expected_duration, source="update_match"
                    )
                    phase_name = (
                        str(raw_phase_name) if raw_phase_name is not None else None
                    )
                    is_match_mismatch = False

            # Store confidence + ambiguity for Smart Termination checks
            self._last_match_confidence = confidence or 0.0
            self._match_ambiguous = ambiguous
            # Element 8: the #288 full-shape term. Element 7 (the removed #364
            # prefix-fit flag) is read only as its fallback for a 7-element legacy
            # tuple, which carried the #288 verdict there before #364 split it out.
            self._match_prefix_ambiguous_full_shape = (
                bool(result_seq[7]) if len(result_seq) >= 8
                else bool(result_seq[6]) if len(result_seq) >= 7
                else False
            )
            # Element 9 (#364): the matched profile's own tail power level. Absent
            # or non-finite leaves the power-plausibility guard inert - so a shorter
            # tuple (Playground, older callers, most tests) must CLEAR it, not keep
            # the previous match's value: retaining it would let the guard compare
            # the live tail against the wrong profile and block a valid termination.
            self._matched_tail_power = (
                self._sanitize_tail_power(result_seq[8]) if len(result_seq) >= 9 else None
            )
            # Element 10 (#399): the matched profile's own terminal high-power
            # block. Cleared by a shorter tuple for the same reason as element 9 -
            # keeping the previous profile's block would make the anti-crease guard
            # wait for a spin the newly-matched program does not have.
            self._matched_terminal_high = (
                self._sanitize_terminal_high(result_seq[9]) if len(result_seq) >= 10 else None
            )
            # Element 11 (register item 297): cleared by a shorter tuple for the same reason as
            # elements 9 and 10 - a newly matched programme must not inherit the
            # previous one's tail.
            self._matched_terminal_quiet_s = (
                self._sanitize_terminal_quiet(result_seq[10])
                if len(result_seq) >= 11
                else None
            )
            # Element 12: longest plausible candidate duration (see the attribute's
            # own comment). A shorter tuple clears it, like elements 9-11, so a
            # stale value can never license a shortening for a different match.
            # Coerced quietly, not through _sanitize_expected_duration: 0.0 is a
            # legitimate "no candidate durations to compare" here, and that helper
            # logs it as invalid.
            self._longest_candidate_duration = self._sanitize_longest_candidate(
                result_seq[11] if len(result_seq) >= 12 else 0.0
            )
            # Element 13: cleared by a shorter tuple, like elements 9-12.
            self._matched_trusted_min_s = self._sanitize_trusted_min(
                result_seq[12] if len(result_seq) >= 13 else None
            )
            # Element 14: cleared by a shorter tuple, like elements 9-13.
            self._matched_pause_catalogue = self._sanitized_match_catalogue(
                result_seq[13] if len(result_seq) >= 14 else None, match_name
            )
            # Element 15 (#452): likewise. A run already in progress keeps the
            # match it began under (`_stall_match`).
            self._matched_stall_catalogue = self._sanitize_stall_catalogue(
                result_seq[14] if len(result_seq) >= 15 else None
            )
            # Element 16: likewise; a lazy producer is kept as is (`_matched_hazard`).
            _hz = result_seq[15] if len(result_seq) >= 16 else None
            self._matched_hazard_catalogue = (
                _hz if callable(_hz) else self._sanitize_pause_catalogue(_hz)
            )
            # Element 17 (audit item 2): likewise cleared by a shorter tuple.
            self._matched_run_expected_s = self._sanitize_run_expected(
                result_seq[16] if len(result_seq) >= 17 else None
            )
            # Element 18 (audit 2026-11-03 item 9): likewise.
            self._matched_programme_tail_s = self._sanitize_programme_tail(
                result_seq[17] if len(result_seq) >= 18 else None
            )
            # Element 19 (#541): likewise.
            self._matched_tail_evidence = self._sanitize_tail_evidence(
                result_seq[18] if len(result_seq) >= 19 else None
            )
            self._stall_now = None  # the current match is re-read for a run in progress
        else:
            # Assume MatchResult object or similar (future proofing)
            # But for now wrapper returns tuple
            return

        if is_match_mismatch and self._matched_profile:
            # Confident non-match - revert to detecting if previously matched.
            # The expected duration goes with it, as in reset(): the duration-
            # anchored hard finalize, the dishwasher end-spike arm gate, the
            # keep-tail cap and the manager's zombie killer read it without
            # checking `_matched_profile`, so a revoked programme's length kept
            # steering an unmatched cycle.
            self._matched_profile = None
            self._expected_duration = 0.0
            self._match_ambiguous = False
            self._match_prefix_ambiguous_full_shape = False
            self._matched_tail_power = None
            self._matched_terminal_high = None
            self._matched_terminal_quiet_s = None
            self._matched_trusted_min_s = None
            self._matched_pause_catalogue = None
            self._matched_stall_catalogue = None
            self._matched_hazard_catalogue = None
            self._matched_run_expected_s = None
            self._matched_programme_tail_s = None
            self._matched_tail_evidence = None

        elif match_name:
            # If sanitization rejected the expected_duration, treat the match
            # as invalid: setting _matched_profile while _expected_duration is
            # the 0.0 sentinel would let Smart Termination fire on the
            # `current_duration >= 0` always-true comparison.  Drop both so
            # the cycle stays in detecting/unmatched mode.
            if expected_duration == self._SANITIZE_INVALID_SENTINEL:
                self._logger.debug(
                    "update_match: match %r ignored - expected_duration "
                    "sanitized to invalid sentinel; treating as unmatched",
                    match_name,
                )
                self._matched_profile = None
                self._expected_duration = self._SANITIZE_INVALID_SENTINEL
            else:
                self._matched_profile = match_name
                # Sub-state can be set from phase_name if available
                if phase_name:
                    self._sub_state = phase_name
                # Wrapper provides it
                self._expected_duration = expected_duration

        if revoked_from and not self._matched_profile and revoked_catalogue is not None:
            # Either path above that drops the match (a revoke, or a named match
            # with an unusable duration). Max over the cycle's revokes.
            self._orphaned_pause_evidence_s = max(
                self._orphaned_pause_evidence_s,
                max((d for _f, d in revoked_catalogue[1]), default=0.0),
            )

    def _release_orphaned_pause(self) -> None:
        """Release a verified pause a revoked match left behind (register item 498).

        After a revoke nothing could clear an automatic verified pause but high
        power: the 95%-of-span release needs the match, the #375 release its
        expected duration. So it held every ENDING finisher until the 8 h force stop
        (a plug reporting 0 W) or the watchdog's 4.5 h silence limit (a silent plug).
        The bounded wait is :func:`match_rules.orphaned_pause_wait_s`; a user pause
        is never released. Called on every ENDING reading (watchdog keepalives and
        the Playground's replay included), after this reading's match tick.
        """
        if not self._verified_pause or self._user_paused or self._matched_profile:
            return
        longest = self._orphaned_pause_evidence_s
        pause = match_rules.decide_orphaned_pause_release(
            verified_pause=True,
            user_paused=False,
            current_matched=None,
            time_below=self._time_below_threshold_gapfree,
            wait_s=match_rules.orphaned_pause_wait_s(
                off_delay=self._config.off_delay,
                min_off_gap=self._config.min_off_gap,
                longest_pause_s=longest,
            ),
            longest_pause_s=longest,
        )
        for level, msg, args in pause.log:
            self._logger.log(level, msg, *args)
        self._verified_pause = pause.verified_pause

    def set_verified_pause(self, verified: bool) -> None:
        """Set or clear the verified pause flag."""
        self._verified_pause = verified

    def set_match_committed(
        self, committed: bool, programme: Iterable[str] | None = None
    ) -> None:
        """Mirror whether the caller has committed a program this cycle.

        Until it has, matches run at half ``match_interval`` (audit LIVE-17): at
        the shipped 300 s, 12 resampled points on a 30 s plug need 330 s, so the
        300 s try was empty too and the first commit came a median 25 min in.
        Measured: right programme shown 56.2 -> 61.0% of cycle time, never
        committed 8 -> 4 of 247, +19% matcher CPU. Persistence stays a match
        count, as in the measured arm. The dishwasher drying and pump-out holds
        read it too (register item 722): an uncommitted guess holds only at the
        match threshold. A hand-picked program is not flagged committed; its match
        carries similarity 1.0 once it lands.

        ``programme`` names the committed program: it and its profile-group siblings
        (``match_rules.committed_family``). The holds then count the commit only
        while the guess they read is one of them (register item 723): the guess is
        the matcher's per-check best, so a committed 60 min Quick whose tail guess
        flipped to a 178 min Eco was held to 85% of the Eco. None (a caller that does
        not name it): any guess, as before.
        """
        self._match_committed = bool(committed)
        self._committed_family = (
            frozenset(programme) if self._match_committed and programme is not None else None
        )

    def _commit_backs_guess(self) -> bool:
        """Whether the commit vouches for the guess the detector holds (item 723)."""
        if not getattr(self, "_match_committed", True):
            return False
        family = getattr(self, "_committed_family", None)
        return family is None or self._matched_profile in family

    def set_user_paused(self, paused: bool, timestamp: datetime | None = None) -> None:
        """Mirror the user's Pause Cycle state (set by the manager).

        Kept apart from ``_verified_pause`` on purpose: the envelope auto-pause
        writes that one too, and freezing Smart Termination on it would re-open
        the #375 hang class. Only a USER pause blocks Smart Termination.

        Item 514: a resume banks the pause (from ``timestamp``, now by default)
        as a span the gates' programme time leaves out. A pause start restored
        from a snapshot is kept when the manager re-asserts the pause.
        """
        paused = bool(paused)
        now = dt_util.as_utc(timestamp) if timestamp is not None else utc_now()
        if paused and not self._user_paused:
            if self._user_pause_since is None:
                self._user_pause_since = now
        elif not paused:
            since, start = self._user_pause_since, self._current_cycle_start
            self._user_pause_since = None
            if self._user_paused and since is not None and start is not None:
                begin = max(since, start)
                length = (now - begin).total_seconds()
                if length > 0:
                    self._user_pause_spans = _merge_spans([
                        *self._user_pause_spans,
                        ((begin - start).total_seconds(), length),
                    ])
            if self._user_paused and self._state in (
                STATE_STARTING, STATE_RUNNING, STATE_PAUSED, STATE_ENDING
            ):
                # Not after the cycle closed: ANTI_WRINKLE keeps the idle time
                # it tracks for its true-off.
                self._restart_quiet_after_pause()
        self._user_paused = paused

    def _restart_quiet_after_pause(self) -> None:
        """A resume restarts the quiet clock (#577). The tallies kept accruing
        through the pause, which holds every end gate only while it lasts: a pause
        longer than the end wait ended the cycle on the first quiet reading after
        the Resume (or the door closing), before the appliance had restarted. The
        pause is banked as a span; the wait after it starts from zero."""
        self._time_below_threshold = 0.0
        self._time_below_threshold_gapfree = 0.0
        self._time_below_unobserved = 0.0
        self._quiet_pulse = None
        self._quiet_pulse_spans = []

    def _user_pause_expired(self, timestamp: datetime) -> bool:
        """Whether the open cycle's user pause has lasted past USER_PAUSE_MAX_S
        (#577). Read on the detector's own pause clock, which a restart restores
        with the pause, so a stale restored pause expires on its first reading."""
        since = self._user_pause_since
        return (
            self._user_paused
            and since is not None
            and self._current_cycle_start is not None
            and self._state in (STATE_STARTING, STATE_RUNNING, STATE_PAUSED, STATE_ENDING)
            and (timestamp - since).total_seconds() > USER_PAUSE_MAX_S
        )

    def last_resume(self) -> datetime | None:
        """When the open cycle's latest stand-still ended: a user pause or a shown
        stall, both left out of progress (item 514's banked spans, kept across a
        restart); None while paused or stalled, with no cycle open or none banked.
        A card opened after it counts down from it (PR #558 review)."""
        start = self._current_cycle_start
        spans = [*self._user_pause_spans, *self._stall_spans]
        if start is None or self._user_paused or self._stall_active or not spans:
            return None
        if self._state not in (STATE_RUNNING, STATE_PAUSED, STATE_ENDING):
            return None
        end = max(at + length for at, length in spans)
        return start + timedelta(seconds=end)

    def mark_sensor_unavailable(self, timestamp: datetime) -> None:
        """Start a sensor outage: the power sensor has no usable value (item 266).

        Called by the manager when the sensor's state becomes unavailable, unknown
        or non-numeric. Until the next real reading nothing is observed, so that
        span is not credited as quiet, and a watchdog keepalive inside it takes no
        decision (see ``process_reading``). Idempotent: an ongoing outage keeps
        its first start.
        """
        # No flat run survives an outage: nobody saw the level in it.
        self._flat_run.clear()
        if self._sensor_outage_since is None:
            self._sensor_outage_since = dt_util.as_utc(timestamp)
            in_cycle = self._state in (
                STATE_STARTING, STATE_RUNNING, STATE_PAUSED, STATE_ENDING
            )
            self._logger.log(
                logging.INFO if in_cycle else logging.DEBUG,
                "Power sensor unavailable from %s (state %s): quiet time is not "
                "credited until it reports again",
                self._sensor_outage_since,
                self._state,
            )

    def reset(
        self, target_state: str = STATE_OFF, timestamp: datetime | None = None
    ) -> None:
        """Force reset the detector state to target state.

        ``timestamp`` is the reading that caused the reset. The state entered here
        is timed from it (ANTI_WRINKLE's 2 h exit reads ``_state_enter_time``), so a
        replay with historical timestamps must pass it: stamping the host clock
        left a replayed dryer in ANTI_WRINKLE forever (audit DETECT-10).
        """
        # Item 515: the manager's Off expiry of a terminal state is a display change,
        # not a fresh start. Since false starts return to the terminal state, the
        # standby's re-probe flag (item 501) and the probes' pre-roll readings live
        # there now, as they did in OFF, and carry into it (the cycle end emptied
        # the buffer, so it holds nothing of that cycle).
        idle_carry = (
            TERMINAL_PROBE_RETURNS
            and target_state == STATE_OFF
            and self._state in (STATE_FINISHED, STATE_INTERRUPTED, STATE_FORCE_STOPPED)
        )
        carried = (self._standby_reprobe, self._preroll_buffer) if idle_carry else None
        # The flat-power lockout outlives that expiry the same way: the stuck level
        # is still there once the display shows Off. Any other reset drops it.
        flat_lockout = self._flat_lockout if idle_carry else None
        self._transition_to(
            target_state,
            dt_util.as_utc(timestamp) if timestamp is not None else utc_now(),
        )
        self._power_readings = []
        # #430: the pre-roll buffer is pre-CYCLE context, never cross-cycle. A
        # reset that left it populated would let the previous cycle's tail be
        # spliced into the front of the next cycle's curve.
        self._preroll_buffer = []
        self._current_cycle_start = None
        self._last_active_time = None
        self._cycle_max_power = 0.0
        self._energy_since_idle_wh = 0.0
        self._time_above_threshold = 0.0
        # Only reset time_below_threshold if not transitioning to ANTI_WRINKLE
        # (ANTI_WRINKLE needs to track idle time to determine true-off)
        if target_state != STATE_ANTI_WRINKLE:
            self._time_below_threshold = 0.0
            self._time_below_threshold_gapfree = 0.0
            self._time_below_unobserved = 0.0
        self._quiet_pulse = None
        self._quiet_pulse_spans = []
        self._last_match_time = None
        self._match_committed = False
        self._committed_family = None
        self._matched_profile = None
        # Clear stale match state so the next cycle starts with clean defaults.
        # _expected_duration left at 0 tells the dishwasher end-spike gate that
        # no profile is matched yet; stale non-zero would mis-gate the spike check.
        self._expected_duration = 0.0
        self._last_match_confidence = 0.0
        self._match_ambiguous = False
        self._match_prefix_ambiguous_full_shape = False
        self._matched_tail_power = None
        self._matched_terminal_high = None
        self._matched_terminal_quiet_s = None
        # The pump-out belongs to the run that saw it: cleared on entering ENDING
        # only, a new cycle still PAUSED read it and Finish trusted a mid-programme
        # quiet (PR #558 review).
        self._end_spike_seen = False
        self._end_spike_duration = 0.0
        self._matched_trusted_min_s = None
        self._matched_pause_catalogue = None
        self._matched_stall_catalogue = None
        self._matched_hazard_catalogue = None
        self._matched_run_expected_s = None
        self._matched_programme_tail_s = None
        self._matched_tail_evidence = None
        self._programme_end_memo = None
        self._shape_clock_memo = None
        self._orphaned_pause_evidence_s = 0.0
        # Element 12 belongs with them: its own comment claims a stale value can
        # never license a shortening for a different match, and that was only
        # true of the tuple path. Left here across a reset, a small positive
        # bound survives into the next cycle, where it is neither greater than
        # `_expected_duration` (so the bar is not raised) nor <= 0 (so the "no
        # information" refusal does not fire) - the one combination that lets an
        # ambiguous match shorten `effective_off_delay` on no evidence.
        self._longest_candidate_duration = 0.0
        self._anticrease_spin_wait_logged = False
        self._anticrease_rest_wait_logged = False
        # Per-cycle diagnostic throttle (#346): the "Smart Termination not applied"
        # line only logs when the reason CHANGES. Carrying the previous cycle's
        # reason across a reset swallows the new cycle's very first diagnostic
        # whenever it happens to be blocked for the same reason.
        self._last_smart_term_block_reason = None
        self._ignore_power_until_idle = False  # Reset lockout
        self._lockout_high_seconds = 0.0
        # Clear the verified-pause flag so it can't leak into the next cycle (B6):
        # a stale True would make an early low-power dip look like a verified pause
        # before the first live match of the new cycle runs.
        self._verified_pause = False
        self._anti_wrinkle_candidate_start = None
        self._anti_wrinkle_candidate_peak = 0.0
        self._anti_wrinkle_candidate_start_power = 0.0
        self._anticrease_tail_floor_w = None
        self._anticrease_tail_hold_until = None
        # Reset idle time tracker for anti-wrinkle
        self._anti_wrinkle_idle_time = 0.0
        # Reset delayed-start tracking
        self._delay_band_seconds = 0.0
        self._delay_band_peak = 0.0
        self._delay_wait_true_off_seconds = 0.0
        self._starting_paused_off_since = None
        self._delay_wait_high_start = None
        # Item 501: a forced state is a fresh start, never a standby re-probe.
        self._standby_reprobe = False
        self._probe_hidden = False
        self._probe_wait_since = None
        self._probe_terminal_from = None
        # The reason the last Finish stored (``user_finish`` or ``user``); None
        # when it ended nothing or came from the External End Trigger.
        self.last_user_stop_reason: str | None = None
        # The status that Finish filed the run with (the minima can file it
        # interrupted); the cycle end may still promote it (PR #558 review).
        self.last_user_stop_status: str | None = None
        # The latest report at or above Stop the manager's sampling throttle kept
        # from this cycle: activity for Finish's quiet (PR #558 review).
        self._dropped_active_at: datetime | None = None
        self._dropped_active_w: float | None = None
        if carried is not None:
            self._standby_reprobe, self._preroll_buffer = carried
        self._flat_lockout = flat_lockout
        self._prune_synthetic()

    def _prune_synthetic(self) -> None:
        """Forget synthetic timestamps no held reading carries (item 568); a fresh
        trace is recorded from the start, so its rows are known again."""
        if not self._power_readings:
            self._synthetic_known = True
        if self._synthetic_ts:
            held = {ts for ts, _p in self._power_readings}
            held.update(ts for ts, _p in self._preroll_buffer)
            self._synthetic_ts &= held

    @property
    def state(self) -> str:
        """Return current state."""
        return self._state

    @property
    def end_label_pending(self) -> bool:
        """Whether an ended run waits for its cycle-end label (item 725)."""
        return self._end_label_pending

    @property
    def sub_state(self) -> str | None:
        """Return current sub-state."""
        return self._sub_state

    @property
    def config(self) -> CycleDetectorConfig:
        """Return current configuration."""
        return self._config

    @property
    def matched_profile(self) -> str | None:
        """Return the name of the matched profile, if any."""
        return self._matched_profile

    @property
    def current_cycle_start(self) -> datetime | None:
        """Return the start timestamp of the current cycle."""
        return self._current_cycle_start

    @property
    def samples_recorded(self) -> int:
        """Return the number of power samples recorded in current cycle."""
        return len(self._power_readings)

    @property
    def expected_duration_seconds(self) -> float:
        """Return the expected duration of the current cycle in seconds."""
        return self._expected_duration

    @property
    def match_ambiguous(self) -> bool:
        """Whether the match the detector holds is ambiguous (top-1 vs top-2 within
        ``MATCH_AMBIGUITY_MARGIN``). A program picked by hand never is."""
        return bool(self._match_ambiguous)

    @staticmethod
    def _smart_term_block_reason(
        current_duration: float,
        expected: float,
        smart_ratio: float,
        is_confident: bool,
        ambiguous: bool,
        power_plausible: bool = True,
    ) -> str | None:
        """Why the Smart-Termination fast end-path did NOT fire, for diagnostics.

        Returns None when the gate would pass, or when no expected duration is known
        yet (nothing meaningful to report). Mirrors the gate's conditions in order so
        the first blocking reason is surfaced. Pure and side-effect-free; the
        detector logs the result (throttled to reason changes) - no behaviour
        change (#346, extended with "still_active" for #364).
        """
        if expected <= 0:
            return None
        if current_duration < expected * smart_ratio:
            return "duration_not_reached"
        if not is_confident:
            return "low_confidence"
        if ambiguous:
            return "match_ambiguous"
        if not power_plausible:
            return "still_active"
        return None

    @staticmethod
    def _resolve_smart_ratio(
        device_type: str,
        configured_ratio: float,
        end_spike_seen: bool,
        end_spike_duration: float,
        expected_duration: float,
    ) -> float:
        """Resolve the Smart-Termination duration-ratio gate (#393).

        ``configured_ratio`` is the per-device option, already resolved in the
        config builder to the device-type default (0.99 dishwasher / 0.98 other)
        unless the user tuned it - so it is always a real float here.

        For a dishwasher whose most-recent in-ENDING spike landed at >=90% of the
        expected duration, that spike is the terminal pump-out (not a mid-cycle
        rinse drain): once it is confirmed the gate is loosened to the 0.90
        pump-out relief, because individual cycles can be a few % shorter than the
        rolling average and still terminate cleanly. Keeping the configured gate
        for spikes at <90% prevents premature closes during the passive Dry phase
        that follows the pre-final-rinse drain. The relief is combined with the
        configured value via ``min()`` so a configured ratio can only ever LOOSEN
        the gate, never tighten it. Pure and side-effect-free (unit-testable).
        """
        # Clamp to the documented [0.50, 1.00] range (the WS write path clamps, but a
        # value persisted by an import or an older schema is read here unclamped): a
        # 0.0 would drop the duration floor entirely and let Smart Termination fire the
        # moment its other conditions pass.
        configured_ratio = effective_smart_termination_ratio(configured_ratio)
        if (
            device_type == "dishwasher"
            and end_spike_seen
            and expected_duration > 0
            and end_spike_duration >= expected_duration * 0.90
        ):
            return min(configured_ratio, 0.90)
        return configured_ratio

    def _opens_quiet_pulse(self, power: float, prev_high: bool) -> bool:
        """Whether this reading opens an excursion that may prove a short pulse (#474).

        Only on ``QUIET_PULSE_DEVICE_TYPES`` with a cycle open, on the first
        reading above ``stop_threshold_w`` after a quiet one, at or below
        ``anti_wrinkle_max_power``. Such an excursion that closes within
        ``QUIET_PULSE_MAX_S`` (its first reading back below stop) is an anti-crease
        tumble pulse, and the quiet tallies get back what it reset
        (:meth:`_close_quiet_pulse`): since DETECT-04 Smart Termination needs that
        quiet, and a pulse every ~70 s otherwise kept it under the 120 s debounce,
        and the off_delay / min_off_gap fallback with it, until the 8 h cap. A
        longer or hotter excursion resets as before (:meth:`_reject_quiet_pulse`),
        which keeps DETECT-04's protection against resumed heating or a fan-only
        phase.
        """
        return (
            not prev_high
            and self._config.device_type in QUIET_PULSE_DEVICE_TYPES
            and self._state in (STATE_RUNNING, STATE_PAUSED, STATE_ENDING)
            and power <= float(self._config.anti_wrinkle_max_power)
        )

    def _extend_quiet_pulse(self, timestamp: datetime, power: float) -> None:
        """A later reading above stop: the open pulse stays one only if short and low."""
        pulse = self._quiet_pulse
        if pulse is not None and (
            power > float(self._config.anti_wrinkle_max_power)
            or (timestamp - pulse.start).total_seconds() > QUIET_PULSE_MAX_S
        ):
            self._reject_quiet_pulse(pulse)
            pulse = None
        if pulse is None:
            # This excursion resets the quiet run, and the spans belong to it.
            self._quiet_pulse_spans.clear()
        elif power > pulse.peak:
            self._quiet_pulse = replace(pulse, peak=float(power))

    def _reject_quiet_pulse(self, pulse: _QuietPulse) -> None:
        """The excursion was not a pulse: it resets the quiet run as before #474,
        and resumes RUNNING where its first reading would have."""
        self._quiet_pulse = None
        self._quiet_pulse_spans.clear()
        if pulse.resume and self._state in (STATE_PAUSED, STATE_ENDING):
            self._transition_to(STATE_RUNNING, pulse.start)

    def _close_quiet_pulse(self, timestamp: datetime, unseen: bool) -> bool:
        """First reading back below stop: give a short pulse's quiet back (#474).

        True when the excursion opened by :meth:`_opens_quiet_pulse` closed within
        ``QUIET_PULSE_MAX_S`` on a reading somebody saw (``unseen``: a recorded
        outage in its last interval, or a keepalive that could not read the
        sensor): the three tallies return to where they stood at its first
        reading, so its own span is not counted as quiet either. Otherwise False,
        and the caller credits this reading's interval as usual, on tallies the
        excursion reset.
        """
        pulse = self._quiet_pulse
        if pulse is None:
            return False
        span_s = (timestamp - pulse.start).total_seconds()
        if span_s > QUIET_PULSE_MAX_S or unseen:
            self._reject_quiet_pulse(pulse)
            return False
        self._quiet_pulse = None
        self._time_below_threshold = pulse.below
        self._time_below_threshold_gapfree = pulse.gapfree
        self._time_below_unobserved = pulse.unobserved
        # Not activity either: the stored cycle ends where the programme did, not
        # on the last pulse before the end gate closed (`_finish_cycle`).
        self._last_active_time = pulse.last_active
        keep_s = max(float(self._config.off_delay), STANDBY_BAND_WINDOW_S)
        self._quiet_pulse_spans = [
            sp for sp in self._quiet_pulse_spans
            if (timestamp - sp[1]).total_seconds() <= keep_s
        ]
        self._quiet_pulse_spans.append((pulse.start, timestamp))
        # Every accepted pulse of this quiet run, kept past the span list's window,
        # for Finish's quiet clock (PR #558 review): keyed on the activity the run
        # follows, so real activity starts a new run.
        if self._quiet_pulse_run[0] != pulse.last_active:
            self._quiet_pulse_run = (pulse.last_active, 0.0)
            self._quiet_pulse_run_spans = []
        # Less any outage inside the pulse: Finish takes that off as unobserved
        # already, and counted in both it left 177 of 181 s (PR #558 review).
        unseen_s = self._unseen_in(pulse.start, timestamp, self._unobserved_spans)
        self._quiet_pulse_run = (
            pulse.last_active, self._quiet_pulse_run[1] + max(0.0, span_s - unseen_s)
        )
        self._quiet_pulse_run_spans = [
            *self._quiet_pulse_run_spans, (pulse.start, timestamp, unseen_s)
        ][-_QUIET_PULSE_RUN_SPANS_MAX:]
        self._logger.debug(
            "Short %.0fW pulse (%.0fs) left the quiet timers alone (#474): "
            "quiet %.0fs",
            pulse.peak,
            span_s,
            pulse.below,
        )
        return True

    @staticmethod
    def _unseen_in(
        start: datetime, end: datetime, spans: list[tuple[datetime, datetime]]
    ) -> float:
        """Seconds of ``spans`` inside ``start``-``end``, each span counted."""
        return sum(
            max(0.0, (min(hi, end) - max(lo, start)).total_seconds()) for lo, hi in spans
        )

    def _in_quiet_pulse(self, ts: datetime) -> bool:
        """Whether a reading belongs to a pulse the quiet tallies ignored (#474)."""
        return any(start <= ts < end for start, end in self._quiet_pulse_spans)

    def process_reading(
        self,
        power: float,
        timestamp: datetime,
        synthetic: bool = False,
        observed: bool = True,
        cadence: bool = True,
    ) -> None:
        """Process a new power reading using robust dt-aware logic.

        ``synthetic=True`` marks a reading the *manager* injected rather than one
        the power sensor sent: the watchdog and anti-wrinkle keepalives, which
        exist to advance the quiet timers while a change-only plug says nothing.
        They must keep doing exactly that, so this flag does not change the quiet
        accumulators. What it does change is the two places that reason about what
        the SENSOR did (#424):

        * ``_update_cadence`` is skipped. The cadence estimate feeds
          ``_gate_cadence`` and therefore the pause/end gates, so training it on
          our own injections makes those gates a function of how often we inject -
          see the note on ``_gate_cadence``.
        * **with ``observed=True``**, the gap-free tally treats the interval as
          observed, because the watchdog re-anchored on the sensor's live state
          (``_resync_power_from_state``) before injecting - so the keepalive is a
          moment we looked rather than a hole in the record.

        ``observed=False`` says the sensor state could NOT be read when this
        keepalive was injected (unavailable / unknown / non-finite). The second
        bullet is then false: the interval it closes is a genuine outage, and the
        gap-free tally is reset like any other hole - at ANY step size, since the
        watchdog injects far more often than the outage ceiling.

        A RECORDED outage (``mark_sensor_unavailable``, register item 266) goes
        further, because only it says where the hole began: from its start until
        the next real reading, time is not added to ``_time_below_threshold``
        either, so an outage can no longer run out an end gate. A keepalive inside
        one advances the clock and nothing else - no state-machine step, no
        sample in the trace - so no decision rests on a value nobody read. The
        manager's staleness force-stop still ends a cycle whose sensor stays dead.
        ``observed=False`` alone (a late watchdog tick, item 391) keeps its
        narrower meaning: it resets the gap-free tally only.

        (The `_keep_tail_cap` use this flag was originally added for, register
        item 238, was implemented, measured and reverted: after
        ``_last_active_time`` every reading is below the stop threshold anyway, so
        a plug still reporting cannot separate a drying phase from standby - it
        only shows the plug is chatty. See item 260 for two more that were
        measured and rejected.)
        """
        # Every interval below is a datetime subtraction. Two aware datetimes that
        # share one tzinfo instance - which every `dt_util.now()` stamp does - are
        # subtracted on their WALL-CLOCK fields, so across a DST change dt, elapsed
        # and the stored duration are off by an hour (a spring-forward soak was
        # credited 3960 s of quiet and split the wash; audit DETECT-01). UTC has no
        # transitions, and mixed-zone comparisons elsewhere stay correct.
        timestamp = dt_util.as_utc(timestamp)
        self._note_stop_threshold(timestamp)
        outage_since = self._sensor_outage_since
        if synthetic and self._record_synthetic:
            self._synthetic_ts.add(timestamp)
        if not synthetic:
            self._last_real_reading_time = timestamp
            self._last_real_power = power
            if outage_since is not None:
                # The sensor spoke: the outage is over (item 266). Nothing was
                # observed in it, so Finish does not count it as quiet (PR #558
                # review).
                self._sensor_outage_since = None
                if outage_since < timestamp:
                    self._add_unobserved_span(outage_since, timestamp)
                self._logger.debug(
                    "Power sensor reporting again after %.0fs unavailable; that "
                    "span was not counted as quiet",
                    (timestamp - outage_since).total_seconds(),
                )

        # Calculate dt (needed by the stop lockout below and the state machine).
        dt = 0.0
        if self._last_process_time:
            dt = (timestamp - self._last_process_time).total_seconds()

        # Sanity check for negative dt
        if dt < 0:
            # Logged because this is the one exit from process_reading that leaves
            # NO trace: the accumulators do not advance, `_power_readings` does not
            # grow, and every downstream gate therefore stays silent too. A cycle
            # wedged behind it looks exactly like a cycle whose end gate is simply
            # not satisfied - which is how much of register item 320 was spent.
            self._logger.debug(
                "Ignoring reading %.1fW: timestamp %s is %.1fs before the last "
                "processed reading %s",
                power,
                timestamp,
                -dt,
                self._last_process_time,
            )
            self._last_process_time = timestamp
            return

        # Manual Stop Lockout:
        # If user/external stop forced an end, ignore the machine's spin-down so
        # it is not logged as a new cycle. The lockout clears the moment power
        # drops to idle. As a safety net, if power instead stays high far longer
        # than any plausible spin-down, treat it as a genuinely new back-to-back
        # load and release the lockout so the cycle is detected immediately
        # rather than pinned until the progress-reset window expires (#267).
        if self._ignore_power_until_idle:
            if power < self._config.start_threshold_w:
                self._ignore_power_until_idle = False
                self._lockout_high_seconds = 0.0
                self._logger.debug(
                    "Power dropped below start threshold. Manual stop lockout cleared."
                )
            else:
                self._lockout_high_seconds += dt
                if self._lockout_high_seconds < STOP_LOCKOUT_RELEASE_SECONDS:
                    # Still within the spin-down window - ignore reading.
                    # The reading is withheld from the state machine, but it is
                    # still a real observation of the power level, so record it
                    # (#403): the accumulator below judges each interval against
                    # the previous observation, and a release reading compared to
                    # a pre-stop sample up to the full lockout window old would
                    # lose the credit for its own interval (#267 back-to-back
                    # start whose stop happened in a low-power trough).
                    self._last_process_time = timestamp
                    self._last_power = power
                    return
                self._ignore_power_until_idle = False
                self._lockout_high_seconds = 0.0
                self._logger.info(
                    "Manual stop lockout released after sustained power "
                    "(>= %.1fs at/above start threshold): treating as a new "
                    "cycle (#267).",
                    STOP_LOCKOUT_RELEASE_SECONDS,
                )
                # Fall through: the state machine will start a new cycle.

        # Flat-power lockout: the cycle was stopped on a level the power has not
        # left, so a reading still on it must not start the next one (it would
        # start at once, the level being at or above the start threshold). Only a
        # real reading outside the band releases it; nothing else is touched, as in
        # the manual stop lockout above.
        if self._flat_lockout is not None:
            if synthetic or self._in_flat_lockout(power):
                self._last_process_time = timestamp
                self._last_power = power
                return
            self._logger.info(
                "Power left the flat band (%.1fW outside %.1f-%.1fW): flat-power "
                "lockout released",
                power,
                self._flat_lockout[0],
                self._flat_lockout[1],
            )
            self._flat_lockout = None

        # Snapshot the cadence BEFORE folding this reading in: the gap-free tally
        # below classifies `dt` against a ceiling derived from the cadence, and an
        # outage that has already widened p95 would raise the very threshold that
        # is supposed to catch it (a 120 s gap after a 10 s cadence lifts p95 to
        # ~15.5 s -> ceiling 155 s -> the gap counts as observed quiet).
        self._prior_p95_dt = self._p95_dt
        # Below five intervals `_p95_dt` is just the last interval (or the 1 s
        # default), not a cadence, so nothing can be called outage-sized yet.
        prior_cadence_known = len(self._recent_dts) >= 5
        # Only the SENSOR trains the cadence estimator (#424). The watchdog's 0 W
        # keepalives exist because the plug fell silent, so once it does every
        # interval left in `_recent_dts` is one we manufactured: p95 AND the
        # median both collapse onto the injection spacing, the `5 x median` cap in
        # `_gate_cadence` stops binding, and the pause/end gates - three times that
        # cadence - grow with our own injection rate. Measured on the #424
        # reporter's v0.5.6 cycle: the gate climbed 192 s -> 530 s on injected
        # readings alone, taking the end gate to 1605 s and holding PAUSED for
        # 1060 s. Skipping them leaves the estimate describing the plug, which is
        # the only thing it is supposed to describe; the accumulators below still
        # advance on every reading, synthetic or not.
        # ``cadence=False`` is the Playground's synthetic quiet tail (PR #558 r13):
        # a stand-in for whatever the plug sent after the recorded trace, so it
        # advances everything a report does except this estimate, which stays the
        # plug's own as live (its reports or the keepalives) leaves it.
        if not synthetic and cadence:
            self._update_cadence(dt)
        self._last_process_time = timestamp

        # 1b. Pre-roll buffer (#430): record every reading seen while no cycle is
        # open, so a start that needed several probes can recover what the aborted
        # ones took with them. Cheap and bounded; inert while the option is off.
        self._record_preroll(power, timestamp)

        anti_wrinkle_active = (
            self._config.anti_wrinkle_enabled
            and self._config.device_type in (
                DEVICE_TYPE_WASHING_MACHINE,
                DEVICE_TYPE_DRYER,
                DEVICE_TYPE_WASHER_DRYER,
            )
        )
        if not anti_wrinkle_active:
            # Anti-Wrinkle turned off (an options reload assigns the field in
            # place) ends what only it may hold: a watch it was in, which only the
            # option's own exit could leave (a next load went unseen until the 2 h
            # safety exit), and the programme-end tail hold, which also outlives
            # the watch in OFF and kept a next load under the anti-wrinkle ceiling
            # from starting. Resolved before the thresholds below, so this reading
            # is measured against Start like any other in OFF; the stop lockout
            # above has already run (PR #558 review).
            self._anticrease_tail_hold_until = None
            if self._state == STATE_ANTI_WRINKLE:
                self._transition_to(STATE_OFF, timestamp)

        # 2. Accumulators Update
        # Hysteresis Logic
        if self._state in (STATE_OFF, STATE_DELAY_WAIT, STATE_STARTING, STATE_UNKNOWN):
            threshold = self._config.start_threshold_w
        elif self._state in (STATE_FINISHED, STATE_INTERRUPTED, STATE_FORCE_STOPPED):
            # No cycle is open here either, so a terminal state starts on
            # start_threshold_w like OFF (register item 510). It fell to the stop
            # threshold by omission when these states were added: a display left
            # on above stop probed STARTING on its first reading, a probe that
            # cannot commit (STARTING measures against start_threshold_w), and the
            # manager cleared Finished, Clean and the unload nag on it. The higher
            # of the two, so an inverted pair (stop above start, seen in a
            # contributed export) is not made easier to leave than before.
            threshold = max(self._config.start_threshold_w, self._config.stop_threshold_w)
        else:
            threshold = self._config.stop_threshold_w

        is_high = power >= threshold

        # Last observation carried forward (#403): `dt` is the interval that
        # ENDED at this reading, so the appliance sat at the PREVIOUS sample's
        # level for it, not at this one. With a change-only (send-on-delta)
        # power sensor a low -> high crossing carries the whole idle gap, and
        # crediting it at the new high power let a single blip after minutes of
        # silence satisfy both start gates on the next reading. So the interval
        # only counts as high-power evidence when the previous observation was
        # also at or above the threshold those gates measure against. A densely
        # sampled device is unaffected: there the previous sample is already
        # high and the interval keeps its full credit.
        #
        # This is the same principle the surrounding code already applies - the
        # low branch restarts its gap-free tally rather than credit an outage,
        # DELAY_WAIT and the paused-STARTING anchor (#306) anchor on the first
        # high reading, and `integrate_wh`/`energy_gap_threshold_s` drop
        # outage-sized segments - applied to the one branch that still credited
        # unobserved time. An outage heuristic cannot substitute for it: a
        # 511 s gap on a 70 s idle cadence is legitimate change-only silence,
        # well inside the outage ceiling, and only the credit direction
        # separates it from real high-power time.
        #
        # A reading inside the hysteresis band (>= stop_threshold_w but
        # < start_threshold_w) therefore earns no evidence toward the start
        # gates, which is correct: the band is by definition below the
        # threshold the gates measure against, and it is exactly where a
        # waiting machine idles. The cost is one extra report before
        # confirmation on a band-crossing ramp; no start is lost.
        prev_high = self._last_power is not None and self._last_power >= threshold

        # The part of `dt` inside a recorded sensor outage (item 266, audit
        # DETECT-13): from the outage start - or the previous reading, if later -
        # up to this one. 0.0 whenever the sensor never went unavailable.
        unobserved = 0.0
        if outage_since is not None and dt > 0:
            unobserved = min(dt, max(0.0, (timestamp - outage_since).total_seconds()))
        # Outage-sized interval: clip(10x cadence, 60, 3600) like
        # energy_gap_threshold_s, from the maintained p95 (O(1) in this hot path)
        # as it stood BEFORE this reading, so a gap cannot widen its own ceiling.
        outage_ceiling = min(3600.0, max(60.0, 10.0 * self._prior_p95_dt))

        # Carrying the previous level forward assumes somebody was looking (item
        # 266). Time inside a recorded outage, and a sensor interval the cadence
        # calls an outage, is not high-power evidence either: crediting it let a
        # plug that dropped out mid-heat confirm a start and bank its last power
        # for the whole hole, which the stored energy (`integrate_wh` drops
        # outage-sized segments) never counted. Synthetic keepalives are exempt
        # from the size test for the reason given in the low branch below.
        high_dt = 0.0
        if prev_high:
            high_dt = dt - unobserved
            if not synthetic and prior_cadence_known and dt > outage_ceiling:
                high_dt = 0.0
        # ...and the ENERGY for that interval at the level the appliance actually sat
        # at, which is the same argument applied to the second start gate. Crediting
        # it at the NEW reading's power let a sample barely above the threshold,
        # followed by a spike, bank the spike's power for the whole preceding
        # interval and satisfy start_energy_threshold on its own. Computed here, not
        # at the three use sites, because `self._last_power` is overwritten a few
        # lines below - before the two STARTING seeds further down would read it.
        # The sibling paths already do this: the DELAY_WAIT seed is this same
        # accumulator over its high streak (item 504) and the anti-wrinkle window
        # uses the trapezoid average.
        high_step_wh = (
            (self._last_power or 0.0) * (high_dt / 3600.0) if high_dt > 0 else 0.0
        )

        # #474 (dryers): an excursion above stop that may still prove a short
        # anti-crease pulse. The interval up to its first reading was spent at the
        # previous, quiet level, so it is credited below before the tallies are
        # kept aside; the pulse then resets them like any excursion, and its first
        # reading back below stop puts them back if it stayed short and low.
        opens_pulse = is_high and self._opens_quiet_pulse(power, prev_high)
        if is_high and not opens_pulse:
            self._extend_quiet_pulse(timestamp, power)
        absorbed = not is_high and self._close_quiet_pulse(
            timestamp, unobserved > 0 or (synthetic and not observed)
        )

        # #508: the same rule for the quiet tallies. A low reading after one at or
        # above the threshold closes an interval the appliance spent at that
        # previous level. A change-only plug sends nothing while a draw stays
        # flat, and the watchdog injects nothing at high power (#409), so a 10 min
        # flat 400 W phase ending in a 2 W drum pause reached the detector as one
        # interval, banked whole as quiet: PAUSED at once and the fallback end two
        # keepalives later, splitting the wash. With a cycle open such an interval
        # is quiet for at most one gate cadence (the drop fell somewhere inside a
        # normal reporting interval, as before); the rest of it was the draw.
        # Measured (end_gate_eval --loo --all-formats, 635 cycles): no early end
        # or split moves, 61 ends later by a median 30 s; crediting none of it
        # moved 307 (some Smart Terminations to the timeout, +23 min). STARTING
        # keeps its one-reading false-start abort, which only asks whether power
        # dropped; an unknown cadence (under five intervals) caps nothing, like
        # the outage ceilings.
        quiet_cap = dt
        if (
            prev_high
            and prior_cadence_known
            and self._state in (STATE_RUNNING, STATE_PAUSED, STATE_ENDING)
        ):
            quiet_cap = min(dt, self._gate_cadence)
        if (not is_high and not absorbed) or opens_pulse:
            # Quiet nobody saw is not quiet (item 266). The watchdog keeps
            # injecting while the sensor is unavailable, and crediting those
            # ticks let a dropout that began on a low reading run out the
            # fallback timeout: a washer was closed `completed` mid-wash and the
            # rest recorded as a second cycle. Frozen, not reset, so the quiet
            # observed on either side still counts and `is_waiting_low_power`
            # keeps the manager's staleness force-stop armed for a dead sensor.
            self._time_below_threshold += min(dt - unobserved, quiet_cap)
            self._time_below_unobserved += unobserved
            # Gap-free tally: an outage-sized step is unobserved time, so restart
            # the observed-quiet tally from this sample instead of crediting the
            # gap. Ceiling mirrors energy_gap_threshold_s (clip(10x cadence, 60,
            # 3600)) but reuses the maintained p95 cadence to stay O(1) in this
            # per-reading hot path. Uses the cadence as it stood BEFORE this
            # reading, so a gap cannot widen its own acceptance threshold.
            # A synthetic keepalive is normally not an outage: the watchdog
            # resyncs against the sensor's live state before injecting, so the
            # interval it closes IS observed. This matters because the ceiling is
            # derived from the p95 cadence, which synthetic readings no longer
            # train - without the exemption a 106 s keepalive on a 2 s-cadence
            # plug would look like a 106 s hole and reset the tally on every
            # tick, starving the two consumers that can only ever SHORTEN the
            # wait (the dishwasher end-spike quiet release and the ENDING hard
            # finalize).
            #
            # `observed` is what makes that premise true rather than assumed.
            # `_resync_power_from_state` returns early when the sensor is
            # unavailable / unknown / non-finite, but the watchdog injects anyway
            # - it only checks the silence interval. So during a real telemetry
            # outage every keepalive was exempt and the gap-free tally grew
            # through quiet nobody ever saw, which is exactly what that tally
            # exists not to count. The caller now says whether the sensor state
            # could actually be read, and an unread sensor is an outage.
            # An unread sensor is an outage HOWEVER SHORT each keepalive step
            # is, which is why this is its own clause and not a qualifier on the
            # ceiling test. The watchdog injects once per `watchdog_interval`
            # (floor 30 s, effective 30-60 s) and the ceiling is at least 60 s,
            # so during a real outage every individual `dt` sits under the
            # ceiling - qualifying the ceiling test left the tally accumulating
            # exactly as before, which is the bug this is meant to fix.
            # (`outage_ceiling` is computed once, above the high-power credit.)
            if (
                (synthetic and not observed)
                or unobserved > 0
                or (dt > outage_ceiling and not synthetic)
            ):
                self._time_below_threshold_gapfree = 0.0
            else:
                self._time_below_threshold_gapfree += quiet_cap
        if opens_pulse:
            self._quiet_pulse = _QuietPulse(
                timestamp,
                float(power),
                self._time_below_threshold,
                self._time_below_threshold_gapfree,
                self._time_below_unobserved,
                self._last_active_time,
            )
        if is_high:
            self._time_above_threshold += high_dt
            self._time_below_threshold = 0.0
            # The interval this reading closes was quiet too (the previous reading
            # was low), credited by the tally's own test when observed; a reading
            # that opens a quiet pulse has had it credited above (PR #529 review).
            tail_quiet = (
                dt
                if not opens_pulse and not prev_high and unobserved <= 0
                and not (synthetic and not observed) and dt <= outage_ceiling
                else 0.0
            )
            self._gapfree_before_high = self._time_below_threshold_gapfree + tail_quiet
            self._time_below_threshold_gapfree = 0.0
            self._time_below_unobserved = 0.0
            # Energy for the guarded interval, computed with high_dt above.
            self._energy_since_idle_wh += high_step_wh
            self._last_active_time = timestamp
        else:
            self._time_above_threshold = 0.0

        self._time_in_state += dt

        self._last_power = power
        if power < self._config.stop_threshold_w:
            # Back on the idle floor: the next probe is a fresh one (item 501).
            self._standby_reprobe = False
        if not synthetic:
            # #452 idle display: real readings only (a keepalive is not a level).
            self._update_idle(timestamp, power)
            # Flat-power stop: real readings only too. A keepalive repeats a value
            # the sensor did not send; the run's last reading is carried forward
            # through a silence instead.
            self._track_flat(timestamp, power)

        # A keepalive inside a recorded outage carries no observation, only the
        # clock (item 266). Stepping the state machine on it would hand every
        # finisher a window of the 0 W the manager injects for an unreadable
        # sensor - the anti-crease finalize reads exactly such a window - and
        # write that invented 0 W into the trace and the matcher's input. So it
        # stops here; the next real reading picks up from the frozen tallies.
        if (
            synthetic
            and outage_since is not None
            and self._state in (STATE_STARTING, STATE_RUNNING, STATE_PAUSED, STATE_ENDING)
        ):
            return

        # Flat-power stop, ahead of every end gate: on any reading, a keepalive
        # included (it only advances the clock of the level carried forward).
        if self._flat_power_due(timestamp):
            self._finish_flat_power(timestamp)
            return

        # A user pause past USER_PAUSE_MAX_S (#577): the run was abandoned. Ahead of
        # the states, which all hold a paused cycle open.
        if self._user_pause_expired(timestamp):
            self._logger.warning(
                "User pause held the cycle for %.1f h, past the %.0f h limit: ending "
                "it as interrupted",
                (timestamp - cast(datetime, self._user_pause_since)).total_seconds()
                / 3600.0,
                USER_PAUSE_MAX_S / 3600.0,
            )
            self._finish_cycle(
                timestamp,
                status="interrupted",
                termination_reason=TerminationReason.FORCE_STOPPED,
                end_gate=EndGate.USER_PAUSE_EXPIRED,
            )
            return

        # 3. State Machine

        if self._state in (
            STATE_OFF,
            STATE_FINISHED,
            STATE_INTERRUPTED,
            STATE_FORCE_STOPPED,
            STATE_ANTI_WRINKLE,
        ):
            started_from_anti_wrinkle = False
            tail_floor = (
                self._anticrease_tail_floor_w
                if self._state == STATE_ANTI_WRINKLE
                else None
            )
            if tail_floor is not None:
                # Clamped where it is read (PR #558 review): an options reload
                # lowers anti_wrinkle_max_power in place, and a reading above the
                # new ceiling must reach the exit / start logic below.
                tail_floor = min(tail_floor, float(self._config.anti_wrinkle_max_power))
            if (
                anti_wrinkle_active
                and tail_floor is not None
                and is_high
                and power <= tail_floor
            ):
                # Register item 393a: the #296 tail's own baseline between bursts.
                # It can sit above stop_threshold (the 3.3 W Knitterschutz draw
                # against a ~1.5 W threshold), where it never reset the candidate,
                # so every tail left anti-wrinkle after anti_wrinkle_max_duration.
                self._anti_wrinkle_candidate_start = None
                self._anti_wrinkle_candidate_peak = 0.0
                self._anti_wrinkle_candidate_start_power = 0.0
            elif anti_wrinkle_active and self._state == STATE_ANTI_WRINKLE and is_high:
                if self._anti_wrinkle_candidate_start is None:
                    self._anti_wrinkle_candidate_start = timestamp
                    self._anti_wrinkle_candidate_peak = power
                    self._anti_wrinkle_candidate_start_power = power
                else:
                    self._anti_wrinkle_candidate_peak = max(
                        self._anti_wrinkle_candidate_peak, power
                    )

                candidate_duration = (
                    timestamp - self._anti_wrinkle_candidate_start
                ).total_seconds()
                # Register item 393a: after the #296 finalise the tail is a train of
                # sub-max-power drum bursts, and a send-on-change plug can skip the
                # baseline between two of them (the reporter's 20 Knitterschutz
                # tails all hold 60-111 s without a reading under stop_threshold),
                # so the configured burst length opened a second cycle on the tail
                # itself. The finalise accepted ANTI_CREASE_CONFIRM_WINDOW_S of such
                # readings as tail; leaving it on duration takes a burst longer than
                # that. A next wash's heating still leaves at once on the power test.
                burst_limit = float(self._config.anti_wrinkle_max_duration)
                if tail_floor is not None:
                    burst_limit = max(burst_limit, ANTI_CREASE_CONFIRM_WINDOW_S)
                # Audit 2026-11-03 item 9: a finalise at the programme end leaves
                # the whole tail to absorb, and a send-on-change plug skips the base
                # between pulses for minutes (#486 bca48d5907b7: 3.5 min of 14-83 W,
                # which opened a phantom cycle from the tail). Within the hold only
                # the power test opens the next one.
                hold = self._anticrease_tail_hold_until
                exceeds = (
                    self._anti_wrinkle_candidate_peak
                    > self._config.anti_wrinkle_max_power
                    or power > self._config.anti_wrinkle_max_power
                    or (
                        candidate_duration > burst_limit
                        and not (
                            tail_floor is not None
                            and hold is not None
                            and timestamp < hold
                        )
                    )
                )

                if exceeds:
                    candidate_start = self._anti_wrinkle_candidate_start
                    candidate_peak = self._anti_wrinkle_candidate_peak
                    candidate_start_power = self._anti_wrinkle_candidate_start_power
                    self._anti_wrinkle_candidate_start = None
                    self._anti_wrinkle_candidate_peak = 0.0
                    self._anti_wrinkle_candidate_start_power = 0.0
                    self._transition_to(STATE_STARTING, timestamp)
                    started_from_anti_wrinkle = True
                    self._anticrease_tail_hold_until = None
                    self._current_cycle_start = candidate_start or timestamp

                    # Preserve the anti-wrinkle candidate window instead of dropping ramp-up samples.
                    if candidate_start and candidate_start < timestamp:
                        start_power = candidate_start_power if candidate_start_power > 0 else power
                        self._power_readings = [(candidate_start, start_power), (timestamp, power)]
                        interval_s = (timestamp - candidate_start).total_seconds()
                        avg_power = (start_power + power) / 2.0
                        self._energy_since_idle_wh = max(0.0, avg_power * (interval_s / 3600.0))
                    else:
                        self._power_readings = [(timestamp, power)]
                        # Guarded interval (#403): the gap between anti-wrinkle
                        # tumbles was spent at the previous (idle) level.
                        self._energy_since_idle_wh = high_step_wh

                    self._cycle_max_power = max(candidate_peak, power)
            elif self._state != STATE_ANTI_WRINKLE:
                self._anti_wrinkle_candidate_start = None
                self._anti_wrinkle_candidate_peak = 0.0
                self._anti_wrinkle_candidate_start_power = 0.0

            if self._state == STATE_ANTI_WRINKLE:
                # Track time in idle. Quiet is below 0.8 W OR the stop threshold,
                # whichever is higher (the exit power was a setting until 0.5.9 and
                # only ever mattered above stop). Not a "true off" level below stop (#285 #296 #325):
                # after 33 of 139 corpus washer/dryer cycles the appliance idled
                # between the 0.8 W default and its stop threshold, which would hold
                # anti-wrinkle (and with it Clean and the unload reminder) for the
                # 2 h cap. The #296 tail's baseline above stop is the tail floor's job.
                effective_exit = max(DEFAULT_ANTI_WRINKLE_EXIT_POWER, self._config.stop_threshold_w)
                if power < effective_exit:
                    # Low-power gap invalidates any burst candidate collected while in anti-wrinkle.
                    self._anti_wrinkle_candidate_start = None
                    self._anti_wrinkle_candidate_peak = 0.0
                    self._anti_wrinkle_candidate_start_power = 0.0
                    self._anti_wrinkle_idle_time += dt
                    anti_wrinkle_end_threshold = max(
                        self._dynamic_end_threshold,
                        float(self._config.anti_wrinkle_idle_timeout),
                    )
                    if self._anti_wrinkle_idle_time >= anti_wrinkle_end_threshold:
                        self._transition_to(STATE_OFF, timestamp)
                        return
                else:
                    # Reset idle timer when power rises (burst detected)
                    self._anti_wrinkle_idle_time = 0.0

                # Exit conditions:
                # 1. Idle duration exceeded (handled above), OR
                # 2. Safety timeout (2 hours in anti-wrinkle), OR
                # 3. External trigger (user_stop, external triggers handled by manager)
                if (
                    self._state_enter_time
                    and (timestamp - self._state_enter_time).total_seconds() > 7200
                ):
                    # Safety timeout: 2 hours in anti-wrinkle
                    self._transition_to(STATE_OFF, timestamp)
                return

            # Audit 2026-11-03 item 9: anti-wrinkle left on idle inside the tail of
            # a programme-end finalise (a pulse gap or a plug dropout longer than
            # the idle timeout: 5 of 87 #486 tails, up to 938 s). The tail's next
            # pulses are not a new cycle; only a reading above
            # anti_wrinkle_max_power starts one until the hold is over.
            hold = self._anticrease_tail_hold_until
            if hold is not None and self._state == STATE_OFF and not started_from_anti_wrinkle:
                if timestamp < hold and power <= float(self._config.anti_wrinkle_max_power):
                    return
                self._anticrease_tail_hold_until = None

            # Delayed-start "standby band" detection (only from STATE_OFF).
            #
            # A machine in delayed-start mode sits in a power band between
            # the off-noise floor (stop_threshold_w) and the cycle-start
            # threshold (start_threshold_w) - display, electronics, the
            # occasional anti-damp tumble - for minutes to hours.  We
            # track anchored elapsed time while power is in that band; once
            # it crosses delay_confirm_seconds we transition to DELAY_WAIT.
            #
            # Brief high-power excursions (menu navigation, button presses)
            # don't break the candidate: they fall through to the normal
            # start logic below, and unless they sustain for
            # start_duration_threshold they get aborted as a false start
            # and we re-enter the band on the next reading.  Excursions
            # below stop_threshold_w (machine momentarily idle on the noise
            # floor) DO reset the candidate, because that's the same
            # signal we use to define "off".
            if (
                self._config.delay_detect_enabled
                and self._state == STATE_OFF
                and not started_from_anti_wrinkle
                and self._config.stop_threshold_w < self._config.start_threshold_w
            ):
                in_band = (
                    self._config.stop_threshold_w
                    <= power
                    < self._config.start_threshold_w
                )
                if in_band:
                    if self._delay_band_start is None:
                        self._delay_band_start = timestamp
                        self._delay_band_seconds = 0.0
                    else:
                        self._delay_band_seconds = (
                            timestamp - self._delay_band_start
                        ).total_seconds()
                    self._delay_band_peak = max(self._delay_band_peak, power)
                    if self._delay_band_seconds >= self._config.delay_confirm_seconds:
                        self._logger.info(
                            "Delayed start detected: standby band held for %.0fs "
                            "(peak %.1fW, current %.1fW) → DELAY_WAIT",
                            self._delay_band_seconds,
                            self._delay_band_peak,
                            power,
                        )
                        self._transition_to(STATE_DELAY_WAIT, timestamp)
                        return
                    # Stay in OFF while we accumulate evidence - do not
                    # fall through to the high-power start logic, the
                    # reading is below threshold by definition.
                    return
                elif power < self._config.stop_threshold_w:
                    # Machine genuinely idle: forget any band history.
                    self._delay_band_start = None
                    self._delay_band_seconds = 0.0
                    self._delay_band_peak = 0.0
                    self._preserve_delay_band_on_off = False
                # power >= start_threshold_w: fall through to the normal
                # start path below.  If it turns out to be a brief peak,
                # STATE_STARTING will abort it as a false start and we'll
                # re-enter the band check on the next sample without
                # losing accumulated time (we don't reset on a high
                # excursion - most users' "menu navigation" peaks last
                # less than a sample interval anyway).

            terminal = self._state in (
                STATE_FINISHED, STATE_INTERRUPTED, STATE_FORCE_STOPPED
            )
            if terminal and not is_high and power >= self._config.stop_threshold_w:
                # Item 510: a terminal state holds through the standby band instead
                # of probing on it, so the band reading marks the next probe as a
                # standby re-probe (item 501), as the band probe's abort used to.
                self._standby_reprobe = True

            if is_high and not started_from_anti_wrinkle:
                # Transition to STARTING
                self._preserve_delay_band_on_off = self._delay_band_start is not None
                self._hide_probe(
                    self._standby_reprobe and (self._state == STATE_OFF or terminal)
                )
                back = (
                    (self._state, self._state_enter_time, self._sub_state)
                    if terminal and TERMINAL_PROBE_RETURNS
                    else None
                )
                self._transition_to(STATE_STARTING, timestamp)
                self._probe_terminal_from = back  # item 515
                self._current_cycle_start = timestamp
                self._power_readings = [(timestamp, power)]
                # Seed from the guarded interval (#403), not raw dt: this seed
                # OVERWRITES the accumulator (it has to - entering STARTING from
                # a terminal state carries the previous cycle's total), so an
                # unguarded seed would reinstate the idle gap the accumulator
                # just declined to credit.
                self._energy_since_idle_wh = high_step_wh
                self._cycle_max_power = power
                self._apply_curve_preroll(timestamp, power)
                self._show_probe_with_evidence()
            # NOTE: terminal-state expiry (Finished/Interrupted/Force-Stopped -> Off)
            # is owned solely by the manager (WashDataManager._handle_state_expiry),
            # which has a wall-clock timer that also fires when a change-only power
            # sensor stops reporting, plus the opt-in power-based Off (issue #284).
            # The detector used to auto-expire here after a hardcoded 30 min, but that
            # duplicated the manager timer (a weaker, per-reading subset) and left the
            # manager's bookkeeping (progress, clean overlay, notifications) dangling.
            # ANTI_WRINKLE -> Off is handled by its own idle/timeout logic above.

        elif self._state == STATE_DELAY_WAIT:
            if power >= self._config.start_threshold_w:
                # Power is in cycle-start territory.  Require at least
                # two consecutive high readings spanning
                # start_duration_threshold real seconds before committing
                # to STARTING, so a single isolated spike (a heavy menu
                # interaction, an anti-damp pulse briefly crossing the
                # threshold) doesn't false-trigger.  We anchor on the
                # FIRST high reading instead of accumulating dt, because
                # dt to the previous (low) reading is unrelated to how
                # long the high power has actually persisted.
                self._delay_wait_true_off_seconds = 0.0
                if self._delay_wait_high_start is None:
                    self._delay_wait_high_start = timestamp
                    self._delay_wait_high_power = power
                    # Item 504: the streak's energy from here, credited per guarded
                    # interval by the accumulator above (#403), seeds the probe.
                    # The previous reading was not high, so nothing before the
                    # anchor is lost.
                    self._energy_since_idle_wh = 0.0
                else:
                    elapsed_high = (
                        timestamp - self._delay_wait_high_start
                    ).total_seconds()
                    if elapsed_high >= self._config.start_duration_threshold:
                        # Debug, like any other probe: since item 504 a straddling
                        # standby probes from here hundreds of times a day.
                        self._logger.debug(
                            "Delayed start: probing (power %.1fW sustained ≥ %.1fW for %.0fs)",
                            power,
                            self._config.start_threshold_w,
                            elapsed_high,
                        )
                        self._hide_probe(True)  # out of a standby (item 501)
                        wait_since = self._state_enter_time or timestamp
                        self._transition_to(STATE_STARTING, timestamp)
                        self._probe_wait_since = wait_since  # item 504
                        start_timestamp = self._delay_wait_high_start or timestamp
                        start_power = self._delay_wait_high_power or power
                        self._current_cycle_start = start_timestamp
                        self._power_readings = [(start_timestamp, start_power)]
                        # `_energy_since_idle_wh` already holds the streak's energy
                        # (item 504). It was `start_power * elapsed`, which credited
                        # the first high reading's level for the whole window: a
                        # 22 W blip then 5 W for 20 s banked 0.15 of a 0.2 Wh gate,
                        # and once false starts return here every standby probe
                        # started that way (max aborted probe 0.53 -> 0.78 of the
                        # gate on #35).
                        if timestamp != start_timestamp:
                            self._power_readings.append((timestamp, power))
                        self._cycle_max_power = max(start_power, power)
                        # #430: the buffer records in DELAY_WAIT too, so the
                        # readings between the anchor and this confirmation exist
                        # and would otherwise be dropped - the curve would span the
                        # confirmation window with two points. Never moves the
                        # anchor forward (see _apply_curve_preroll), and is a no-op
                        # while the option is off, which is the default.
                        self._apply_curve_preroll(timestamp, power)
                        self._show_probe_with_evidence()
            else:
                # Power dropped back below start threshold - clear the
                # high-power streak anchor so the next high reading
                # starts a fresh confirmation window.
                self._delay_wait_high_start = None
                self._delay_wait_high_power = None
                if power < self._config.stop_threshold_w:
                    # Power near zero: machine genuinely turned off, not
                    # just waiting.
                    self._delay_wait_true_off_seconds += dt
                    if self._delay_wait_true_off_seconds >= 30.0:
                        self._logger.info(
                            "Delayed start cancelled: power dropped to off (%.1fW) for %.0fs",
                            power,
                            self._delay_wait_true_off_seconds,
                        )
                        self._transition_to(STATE_OFF, timestamp)
                        return
                else:
                    self._delay_wait_true_off_seconds = 0.0

                # Safety timeout
                if (
                    self._state_enter_time
                    and (timestamp - self._state_enter_time).total_seconds()
                    >= self._config.delay_timeout_seconds
                ):
                    self._logger.info(
                        "Delayed start timeout after %.0fh → OFF",
                        self._config.delay_timeout_seconds / 3600.0,
                    )
                    self._transition_to(STATE_OFF, timestamp)

        elif self._state == STATE_STARTING:
            self._power_readings.append((timestamp, power))
            self._cycle_max_power = max(self._cycle_max_power, power)

            if is_high:
                # Power back up - clear any accumulated "true off" hold time.
                self._starting_paused_off_since = None

            self._show_probe_with_evidence()  # item 501

            if self._time_above_threshold >= self._config.start_duration_threshold:
                if self._energy_since_idle_wh >= self._config.start_energy_threshold:
                    self._transition_to(STATE_RUNNING, timestamp)

            # Abort if power drops below threshold before confirmation.
            # Skip the abort when the user has explicitly paused the cycle
            # (issue #306): a user pause sets verified_pause=True, which signals
            # that the low power is intentional, not a false start.
            if not is_high and self._time_below_threshold > 1.0:  # 1s grace period
                if getattr(self, "_verified_pause", False):
                    # User pause holds; wait for Resume Cycle (issue #306).  But a
                    # genuinely paused appliance keeps standby power above the stop
                    # threshold - sustained power *below* it means the machine was
                    # switched off, so fall back to OFF rather than pinning STARTING
                    # forever.
                    if power < self._config.stop_threshold_w:
                        # An outage-sized gap since the last reading is NOT observed
                        # quiet (the machine may still be paused, we just lost
                        # telemetry): reset anchor so only genuinely-sampled
                        # sustained-off time can cancel a paused STARTING.
                        if dt > self._outage_threshold_s():
                            self._starting_paused_off_since = None
                        elif self._starting_paused_off_since is None:
                            # First below-stop reading: anchor the timestamp.
                            # Don't credit the preceding dt interval — we only
                            # know the device is off *now*, not how long before
                            # this sample it went quiet.
                            self._starting_paused_off_since = timestamp
                        observed_off_s = (
                            (timestamp - self._starting_paused_off_since).total_seconds()
                            if self._starting_paused_off_since is not None
                            else 0.0
                        )
                        if observed_off_s >= STARTING_PAUSED_TRUE_OFF_TIMEOUT_SECONDS:
                            self._logger.info(
                                "Paused STARTING cancelled: power off (%.1fW) for "
                                "%.0fs → OFF",
                                power,
                                observed_off_s,
                            )
                            self._transition_to(STATE_OFF, timestamp)
                            return
                    else:
                        # Power recovered — clear the off anchor.
                        self._starting_paused_off_since = None
                else:
                    # False start
                    self._logger.debug(
                        "False start detected: power dropped after %.2fs",
                        self._time_above_threshold,
                    )
                    # Do NOT reset _delay_band_* here — _transition_to(STATE_OFF) will
                    # preserve the band via _preserve_delay_band_on_off if it was set
                    # at STARTING entry (line 838), so a brief high-power peak (menu
                    # navigation) doesn't restart the delayed-start accumulation from zero.
                    # Item 501: back in the band, not on the idle floor, so the next
                    # probe is a standby re-probe and is not shown until it has evidence.
                    self._standby_reprobe = power >= self._config.stop_threshold_w
                    wait_since = self._probe_wait_since
                    waited_s = (
                        (timestamp - wait_since).total_seconds()
                        if wait_since is not None
                        else 0.0
                    )
                    if self._probe_terminal_from is not None:
                        # Item 515: out of Finished / Interrupted / Force-Stopped, back
                        # there whatever the power: a probe that never committed ends
                        # nothing, and the manager's expiry still owns the way to OFF.
                        self._return_probe_to_terminal(timestamp, power)
                    elif (
                        wait_since is not None
                        and self._standby_reprobe
                        and waited_s < self._config.delay_timeout_seconds
                    ):
                        # Item 504: a probe out of DELAY_WAIT that falls back into the
                        # band goes back to waiting, keeping DELAY_WAIT's timeout
                        # anchor. Back to OFF lost it, and on a standby straddling
                        # start_threshold_w the band (OFF only) re-armed DELAY_WAIT a
                        # minute later: off <-> waiting ~16 times per idle day on
                        # #35. A drop below stop_threshold_w still ends the wait,
                        # and so does the timeout, checked here because on such a
                        # standby this abort may be the only in-band reading.
                        self._transition_to(STATE_DELAY_WAIT, timestamp)
                        self._state_enter_time = wait_since
                        self._time_in_state = max(0.0, waited_s)
                    else:
                        if wait_since is not None and self._standby_reprobe:
                            self._logger.info(
                                "Delayed start timeout after %.0fh → OFF",
                                self._config.delay_timeout_seconds / 3600.0,
                            )
                        self._transition_to(STATE_OFF, timestamp)

        elif self._state == STATE_RUNNING:
            self._power_readings.append((timestamp, power))
            self._cycle_max_power = max(self._cycle_max_power, power)
            self._update_stall(timestamp, power)  # #452, display + standby-band hold

            # Anti-crease finalize (#296): a matched cycle past its expected
            # duration that has settled into the low-power tumble tail is done -
            # finalize into anti-wrinkle now instead of letting the periodic
            # bursts keep reviving RUNNING until a second wash merges in.
            if self._maybe_finalize_anticrease_tail(timestamp):
                return

            # Use dynamic threshold
            thresh = self._dynamic_pause_threshold
            if self._time_below_threshold >= thresh:
                self._try_profile_match(timestamp, force=True)  # Refine match on pause
                self._transition_to(STATE_PAUSED, timestamp)

            # Periodic profile matching
            self._try_profile_match(timestamp)

            # Standby-band stuck finalize (#296): an appliance holding a flat
            # low standby draw ABOVE stop_threshold never accumulates
            # _time_below_threshold, so it never reaches PAUSED/ENDING.  Detect
            # the plateau and finalize as a normal completion (so anti-wrinkle
            # still engages).  Cheaply gated on being well past expected before
            # the window scan runs.
            if self._maybe_finalize_standby_band(timestamp, power):
                return

            # Max duration safety: 8 h, or longer for a device with long programmes
            # (#502).
            if self._past_duration_cap(timestamp):
                self._finish_cycle(
                    timestamp,
                    end_gate=EndGate.DURATION_CAP,
                    status="force_stopped",
                    termination_reason=TerminationReason.FORCE_STOPPED,
                    duration_capped=True,
                )

        elif self._state == STATE_PAUSED:
            self._power_readings.append((timestamp, power))
            self._update_stall(timestamp, power)  # #452

            # Anti-crease finalize (#296) - see the RUNNING branch.
            if self._maybe_finalize_anticrease_tail(timestamp):
                return

            if is_high:
                # Resume to RUNNING, unless this is a dryer pulse that may still
                # prove short (#474): the next reading decides, and a short one
                # leaves the quiet run (and this state) as it was.
                pulse = self._quiet_pulse
                if pulse is None:
                    self._transition_to(STATE_RUNNING, timestamp)
                elif pulse.start == timestamp:
                    self._quiet_pulse = replace(pulse, resume=True)
            else:
                # Periodic profile matching during pause
                self._try_profile_match(timestamp)

                thresh = self._dynamic_end_threshold
                if self._time_below_threshold >= thresh:
                    self._transition_to(STATE_ENDING, timestamp)

        elif self._state == STATE_ENDING:
            self._power_readings.append((timestamp, power))
            self._update_stall(timestamp, power)  # #452

            # Hard cap: ENDING must not run longer than RUNNING's safety limit.
            # Without this a standby baseline can hold the state open indefinitely.
            if self._past_duration_cap(timestamp):
                self._finish_cycle(
                    timestamp,
                    end_gate=EndGate.DURATION_CAP,
                    status="force_stopped",
                    termination_reason=TerminationReason.FORCE_STOPPED,
                    duration_capped=True,
                )
                return

            # Anti-crease finalize (#296) - see the RUNNING branch.  Fires ahead of
            # the is_high end-spike handling so a sub-max_power tail burst finalizes
            # into anti-wrinkle instead of reviving RUNNING.
            if self._maybe_finalize_anticrease_tail(timestamp):
                return

            if is_high:
                # Standby-band finalize (#296/#445) from ENDING too (DETECT-03). A
                # run that dipped long enough to reach ENDING and THEN settled on a
                # flat standby above stop_threshold keeps every reading "high":
                # after 120 s in state each one is kept below as a terminal spike
                # and returns, resetting the quiet timer, so neither the fallback
                # nor the RUNNING-only plateau check could ever end it - the 8 h
                # force-stop did. Same predicate and trim as RUNNING.
                if self._maybe_finalize_standby_band(timestamp, power):
                    return

                # Programme time: a stall is not progress (item 511).
                current_duration = self._gate_elapsed_s(timestamp)

                is_dishwasher = self._config.device_type == "dishwasher"

                # Issue #43: only treat this as a *terminal* end spike (which then
                # pre-arms Smart Termination) when it occurs near the end of the
                # expected cycle.  Mid-cycle spikes - e.g. the dishwasher
                # wash→drying drain wind-down at ~50% of expected duration - must
                # not arm smart termination, otherwise the cycle finishes at 99%
                # of expected *before* the real end-of-cycle pump-out, and that
                # pump-out is then misread as a brand-new cycle.  Without a
                # matched profile (expected==0) the gating is bypassed so the
                # legacy "any spike counts" behaviour is preserved for unmatched
                # cycles (relied on by the dishwasher unmatched-cap path).
                # #487: and only on a reading that looks like a terminal event, at
                # the level the profile's terminal quiet is measured at. A Siemens
                # dries at 0.7-1.0 W; with Stop at 1.0 W one 1.0 W sample counted as
                # "high" here while terminal_quiet_seen (strict >) called it quiet,
                # so it armed the spike, the 0.90 ratio relief let Smart Termination
                # through, and the cycle ended before its real pump-out.
                spike_floor = max(
                    float(self._config.stop_threshold_w),
                    TERMINAL_EVENT_PEAK_FRAC * float(self._cycle_max_power),
                )
                if (
                    power > spike_floor
                    or (
                        power > float(self._config.stop_threshold_w)
                        and self._is_terminal_blip(timestamp, power)
                    )
                ) and (
                    self._expected_duration <= 0
                    or current_duration
                    >= self._expected_duration * DISHWASHER_END_SPIKE_MIN_PROGRESS
                ) and self._spike_follows_terminal_quiet(timestamp):
                    self._end_spike_seen = True
                    self._end_spike_duration = current_duration
                    self._logger.debug(
                        "End spike detected (power high in ENDING state, "
                        "%.0fs/%.0fs)",
                        current_duration,
                        self._expected_duration,
                    )
                else:
                    self._logger.debug(
                        "Spike in ENDING not counted as the end spike (%.1f W, "
                        "floor %.1f W; %.0fs, needs %.0f%% of expected %.0fs)",
                        power,
                        spike_floor,
                        current_duration,
                        DISHWASHER_END_SPIKE_MIN_PROGRESS * 100,
                        self._expected_duration,
                    )

                # Sanity check: if expected_duration is unreasonable (>6 hours), use fallback.
                # Deliberately still 6 h, not _SANITIZE_MAX_EXPECTED_DURATION (#502): a
                # 6-16 h expected duration reached this branch as 0.0 until then, and
                # takes the same fallback now.
                max_reasonable = 21600.0  # 6 hours
                effective_expected = self._expected_duration

                if effective_expected <= 0 or effective_expected > max_reasonable:
                    # Fallback: use current duration + buffer if we've run > 3 hours
                    # (Assumes any cycle over 3 hours running is near completion when in ENDING)
                    if current_duration > 10800:  # 3 hours
                        effective_expected = current_duration * 0.99  # Always past threshold
                        self._logger.debug(
                            "End spike check using fallback: expected_duration=%ds is unreasonable, "
                            "using current_duration=%ds as reference",
                            int(self._expected_duration), int(current_duration)
                        )

                past_expected = (
                    effective_expected > 0
                    and current_duration >= (effective_expected * 0.98)
                )

                # If ENDING has already lasted long enough, treat any power burst as
                # terminal (applies to all device types). Dishwashers additionally check
                # proximity to the expected duration.
                long_ending_tail = self._time_in_state >= 120.0
                terminal_spike = long_ending_tail

                if is_dishwasher:
                    near_expected = (
                        effective_expected > 0
                        and current_duration >= (effective_expected * 0.90)
                    )
                    terminal_spike = near_expected or long_ending_tail

                # A dryer pulse that may still prove short (#474) does not resume
                # the run either, so ENDING (and its time in state) survives the
                # pulses. One that outlasts QUIET_PULSE_MAX_S or tops
                # anti_wrinkle_max_power gets what the rules below decide for its
                # first reading (`_reject_quiet_pulse`).
                pulse = self._quiet_pulse
                if pulse is not None:
                    if (
                        pulse.start == timestamp
                        and not terminal_spike
                        and not past_expected
                    ):
                        self._quiet_pulse = replace(pulse, resume=True)
                    return

                if terminal_spike:
                    self._logger.debug(
                        "End spike kept in ENDING (duration %.0fs/%.0fs, time_in_ending %.0fs)",
                        current_duration,
                        effective_expected,
                        self._time_in_state,
                    )
                    return

                if past_expected:
                    self._logger.debug(
                        "End spike ignored for state transition (past expected duration %.0fs/%.0fs)",
                        current_duration, effective_expected
                    )
                    # Stay in ENDING, the spike is recorded but doesn't resume cycle
                else:
                    # Resume -> RUNNING (spike is genuine mid-cycle activity)
                    self._transition_to(STATE_RUNNING, timestamp)
            else:
                # Periodic profile matching during ending
                self._try_profile_match(timestamp)
                # A verified pause a revoke orphaned is released after a bounded
                # quiet, so the fallback below can end the cycle (item 498).
                self._release_orphaned_pause()

                # --- SMART TERMINATION CHECK ---
                # If we have a confident profile match and duration meets expectations,
                # we terminate early (after appropriate debounce), ignoring long arbitrary timeouts.
                if self._matched_profile:
                    start_time = self._current_cycle_start or timestamp
                    # Programme time (item 511): the halt itself carried the clock
                    # past the ratio, so the resumed wash ended at its next quiet.
                    current_duration = self._gate_elapsed_s(timestamp)

                    # --- ROBUSTNESS UPGRADE ---
                    # 1. Require higher duration ratio for Smart path
                    # 2. Require debounce to be measured FROM entry into ENDING state

                    # Per-appliance configurable gate (#393): the ratio is resolved
                    # in the config builder to the device-type default (0.99
                    # dishwasher / 0.98 other) unless the user tuned it, and the
                    # dishwasher pump-out relief is folded in via a pure helper so
                    # the gate logic stays unit-testable (see _resolve_smart_ratio).
                    smart_ratio = self._resolve_smart_ratio(
                        self._config.device_type,
                        self._config.smart_termination_duration_ratio,
                        getattr(self, "_end_spike_seen", False),
                        getattr(self, "_end_spike_duration", 0.0),
                        self._expected_duration,
                    )

                    is_confident_match = (
                        getattr(self, "_last_match_confidence", 0.0)
                        >= self._config.match_confidence_threshold
                    )
                    # Compute the #364 power-plausibility once per reading and reuse it
                    # for the diagnostic reason and the gate below - the helper walks the
                    # trailing window, so calling it two/three times per reading is waste.
                    _power_plausible = self._smart_term_power_plausible(timestamp)

                    # Gate the predictive end on match certainty.
                    # _match_ambiguous: top-1 vs top-2 score gap is too small to
                    # trust the matched profile's expected duration - fall through
                    # to the power-based fallback timeout instead. (The #364
                    # prefix-fit flag that also blocked here - "a longer candidate
                    # explains this trace better" - was removed in 0.5.8: since
                    # #400 the live matcher scores that prefix itself, and the flag
                    # never fired at a split moment on the corpus. See const.py.)
                    # Surface why the fast end-path is (not) firing, throttled to
                    # reason changes so a stuck cycle's cause is visible in the log
                    # without spamming every reading. Pure diagnostic (#346).
                    # Audit item 2: this run's own expected duration where its
                    # nearest members put it shorter (`_gate_expected_s`).
                    _smart_expected = self._gate_expected_s("smart")
                    _block_reason = self._smart_term_block_reason(
                        current_duration,
                        _smart_expected,
                        smart_ratio,
                        is_confident_match,
                        self._match_ambiguous,
                        _power_plausible,
                    )
                    if _block_reason != self._last_smart_term_block_reason:
                        self._last_smart_term_block_reason = _block_reason
                        if _block_reason is not None:
                            self._logger.debug(
                                "Smart Termination not applied (%s): dur=%.0fs/%.0fs conf=%.2f "
                                "ambiguous=%s trailing_power=%s profile_tail=%s",
                                _block_reason,
                                current_duration,
                                _smart_expected * smart_ratio,
                                getattr(self, "_last_match_confidence", 0.0),
                                self._match_ambiguous,
                                self._trailing_mean_power(timestamp, self._tail_window_s()),
                                self._matched_tail_power,
                            )

                    if (
                        current_duration >= (_smart_expected * smart_ratio)
                        and is_confident_match
                        and not self._match_ambiguous
                        # A user pause is authoritative: every other finisher honours
                        # it, and the paused time itself pushes elapsed past the
                        # ratio, so a washer paused near its end was finished by
                        # Smart Termination while the plug sat at 0 W (DETECT-05).
                        and not getattr(self, "_user_paused", False)
                        # #364: the clock says "done", but if we are still drawing
                        # several times what this profile draws at its own end, the
                        # match is a shorter look-alike and we are mid-wash. Block;
                        # the power-based fallback timeout decides instead.
                        and _power_plausible
                    ):
                        # Dynamic confirmation window
                        if self._config.device_type == "dishwasher":
                            # Fixed - NOT off_delay-derived.  off_delay is sized to
                            # bridge the long drying "pause", but must not delay the
                            # end; see DISHWASHER_SMART_TERMINATION_DEBOUNCE_SECONDS.
                            smart_debounce = DISHWASHER_SMART_TERMINATION_DEBOUNCE_SECONDS
                        elif self._config.device_type in (
                            DEVICE_TYPE_WASHING_MACHINE,
                            DEVICE_TYPE_WASHER_DRYER,
                        ):
                            # Washing machines and washer-dryers have soak and
                            # rinse gaps that can dip for several minutes between
                            # programme phases.  Require quiet time equal to half
                            # the soak-bridging min_off_gap before committing
                            # Smart Termination, so a near-duplicate profile
                            # doesn't cut a long cycle short during a mid-cycle
                            # power trough.  Bounded above so a large suggested /
                            # hand-set min_off_gap can't inflate the quiet-time
                            # requirement and starve end-detection (see
                            # WASHER_SMART_TERMINATION_DEBOUNCE_MAX_SECONDS).
                            smart_debounce = min(
                                WASHER_SMART_TERMINATION_DEBOUNCE_MAX_SECONDS,
                                max(180.0, self._config.min_off_gap * 0.5),
                            )
                        else:
                            smart_debounce = 120.0

                        # Quiet time, not time in ENDING, for everything but a
                        # dishwasher: a wash that resumes after > 120 s in ENDING
                        # stays in ENDING, so `_time_in_state` had the debounce
                        # pre-paid by washing time and Smart fired on the next dip,
                        # turning the final spin into a second cycle (DETECT-04;
                        # 0/295 corpus cycles move). A dishwasher keeps state time,
                        # or every pump-out would add up to 300 s.
                        if self._config.device_type == "dishwasher":
                            _smart_quiet = self._time_in_state
                        else:
                            _smart_quiet = min(
                                self._time_in_state, self._time_below_threshold
                            )
                        if _smart_quiet >= smart_debounce:
                            # --- END SPIKE WAIT PERIOD (Dishwashers) ---
                            # Dishwashers should see the real end-of-cycle
                            # pump-out (which arms _end_spike_seen via the 85%
                            # progress gate) before Smart Termination fires -
                            # otherwise the pump-out arrives AFTER the cycle
                            # has already closed and registers as a brand-new
                            # "ghost" cycle.  User reports (issue #43) showed
                            # the original 5-min past_wait_period escape hatch
                            # closing the cycle ~4 min before the real pump-out
                            # at ~99.5% of expected.  Widen the escape hatch
                            # substantially (DISHWASHER_END_SPIKE_WAIT_SECONDS,
                            # currently 30 min past expected) so it cannot
                            # short-circuit a pump-out that fires within a
                            # reasonable window around expected end, but still
                            # guarantees the cycle terminates eventually for
                            # dishwashers that have no pump-out at all.
                            end_spike_seen = getattr(self, "_end_spike_seen", False)
                            # Release the pump-out wait once EITHER the cycle has run
                            # DISHWASHER_END_SPIKE_WAIT_SECONDS past its expected
                            # duration OR it has already reached its expected duration
                            # AND power has since stayed sustained-quiet for
                            # DISHWASHER_END_SPIKE_QUIET_RELEASE_SECONDS.  The second arm
                            # closes cycles that finish shorter than the profile's
                            # (drifted-up) average and whose terminal pump-out lands
                            # *before* the drop into ENDING, so no in-ENDING end-spike
                            # ever arms - without it they hang to the fallback timeout
                            # (~30-44 min late) and their label can even drift to a longer
                            # near-duplicate profile.  It is gated on
                            # ``current_duration >= expected`` so it can NOT fire during a
                            # long passive-drying phase that precedes a genuinely-late
                            # pump-out (e.g. an ECO cycle quiet from 50%-99% of expected):
                            # while still short of expected the cycle keeps waiting, and a
                            # real pump-out at ~99% arms the end-spike first.  Takes the
                            # SOONER of the two anchors, so it can only ever shorten the
                            # wait, never extend it.
                            _spike_wait = self._dishwasher_end_spike_wait_s()
                            past_wait_period = current_duration >= (
                                self._expected_duration + _spike_wait
                            ) or (
                                current_duration >= self._expected_duration
                                and self._time_below_threshold_gapfree
                                >= self._dishwasher_quiet_release_s()
                            )
                            if (
                                self._config.device_type == "dishwasher"
                                and not end_spike_seen
                                and not past_wait_period
                            ):
                                self._logger.debug(
                                    "Waiting for end spike (duration %.0fs, "
                                    "expected %.0fs + %.0fs wait)",
                                    current_duration,
                                    self._expected_duration,
                                    _spike_wait,
                                )
                                return  # Don't finish yet, wait for spike

                            self._logger.info(
                                "Smart Termination: Profile '%s' match confirmed (duration %.0fs, "
                                "conf %.2f, spike_seen=%s), ending.",
                                self._matched_profile,
                                current_duration,
                                getattr(self, "_last_match_confidence", 0.0),
                                end_spike_seen,
                            )
                            # Keep tail when smart terminating (matches profile
                            # duration), but only as far as the program can
                            # actually reach - see _keep_tail_cap (#424).
                            self._finish_cycle(
                                timestamp,
                                end_gate=EndGate.SMART,
                                status="completed",
                                termination_reason=TerminationReason.SMART,
                                keep_tail=True,
                                tail_cap=self._keep_tail_cap(start_time),
                            )
                            return

                    # --- DURATION-ANCHORED HARD FINALIZE (backstop) ---
                    # Separate safety net for a matched cycle whose Smart
                    # Termination is blocked (ambiguous / prefix-ambiguous match)
                    # and whose fallback energy gate is held open by a low standby
                    # baseline: without this it sits in ENDING until the 8 h cap /
                    # zombie-kill (#296/#311).  Fires only well past the expected
                    # duration AND after a long *continuous* sub-threshold span, so
                    # it can never truncate a longer program mismatched to a shorter
                    # profile (a real longer program has high-power phases that keep
                    # resetting the quiet timer) — asymmetric, shorten-only.  Not
                    # for user-paused cycles.
                    required_quiet = max(
                        self._ending_hard_finalize_quiet_s(),
                        float(max(self._config.off_delay, self._config.min_off_gap)),
                    )
                    # Require the required_quiet tail to be actually SAMPLED (no
                    # outage-sized gap): otherwise a telemetry outage that inflated
                    # _time_below_threshold could finalize an active cycle early.
                    # Walk in reverse so we can capture the boundary reading (the
                    # first reading outside the window) — an outage right before the
                    # window would be invisible if we only passed in-window timestamps.
                    quiet_ts: list[datetime] = []
                    _boundary_q: datetime | None = None
                    for _ts, _ in reversed(self._power_readings):
                        if (timestamp - _ts).total_seconds() <= required_quiet:
                            quiet_ts.append(_ts)
                        elif quiet_ts:
                            _boundary_q = _ts
                            break
                    if _boundary_q is not None:
                        quiet_ts.append(_boundary_q)
                    if (
                        self._expected_duration > 0
                        and current_duration
                        >= self._expected_duration * ENDING_HARD_FINALIZE_RATIO
                        and self._time_below_threshold >= required_quiet
                        and not self._verified_pause
                        and not self._window_has_outage_gap(quiet_ts)
                    ):
                        self._logger.info(
                            "Duration-anchored finalize: cycle in ENDING at %.0fs "
                            "(%.1fx expected %.0fs), quiet %.0fs - Smart Termination "
                            "was blocked (ambiguous=%s); finalizing.",
                            current_duration,
                            current_duration / self._expected_duration,
                            self._expected_duration,
                            self._time_below_threshold,
                            self._match_ambiguous,
                        )
                        self._finish_cycle(
                            timestamp,
                            end_gate=EndGate.DURATION_ANCHORED,
                            status="completed",
                            termination_reason=TerminationReason.TIMEOUT,
                            keep_tail=False,
                        )
                        return

                # --- FALLBACK TIMEOUT CHECK ---
                # Rule: To separate cycles, we must wait at least min_off_gap.
                effective_off_delay = self._hazard_wait(
                    timestamp, max(self._config.off_delay, self._config.min_off_gap)
                )

                # Progress-aware shortening (register item 306). `min_off_gap` is
                # there to bridge mid-cycle soak periods; once the run is past the
                # matched programme's OWN expected length there is no soak left to
                # bridge, so continuing to wait out a blind per-device prior just
                # reports the end late.
                #
                # Measured on `devtools/end_gate_eval.py`, which IS committed.
                # **`cycle_data/` is not**, so every n below depends on the local
                # corpus and two different counts get quoted: cycles REPLAYED,
                # and the subset that reached an ENDING exit, which is the only
                # one that yields a lag and is what the harness table's `n`
                # column reports. Current corpus: 273 replayed, 263 measured.
                # Figures attributed below to "211/221" predate the #445 / #427 /
                # #424 reporter exports being added mid-PR-#448, when the same
                # corpus was 221 replayed / 211 measured. They are the same
                # harness over a smaller corpus, not a drift.
                #
                # Re-cut on the current corpus (`--no-shortening` vs shipped,
                # paired over 273 cycles): median end lag 13.43 -> 12.00 min
                # overall and 27.50 -> 26.00 for washing machines, dishwasher p90
                # 33.50 -> 19.70, and early ends (1.14% / 0.00%) and splits
                # (2.66%) **identical in every scope**. It moves 32 of 273
                # cycles: it buys little because it reaches few, and it costs
                # nothing. Item 306's original figures (427 cycles, washing
                # machines 12.9 -> 7.5 min, splits 3.75%) came from a harness
                # that was never committed and **do not reproduce**; the safety
                # half reproduces exactly. Treat the 427-cycle numbers as
                # unverified; register item 329 holds that reconciliation, taken
                # on the 211-measured corpus. Re-cut anything new with
                # `end_gate_eval.py` rather than a throwaway script.
                #
                # Asymmetric and bounded, in the same spirit as _keep_tail_cap: it
                # can only ever shorten, keeps the user's explicit `off_delay` as
                # the floor (only the blind prior shrinks), and is inert when
                # nothing matched. The bar it waits for is DEVICE-RESOLVED, not a
                # fixed 1.05x (register item 355): `resolve_end_gate_late_ratio`
                # returns 0.80 for `washing_machine` / `washer_dryer` (the finish-
                # deferral floor; 0.90 until 2026-11-03) and `END_GATE_LATE_RATIO`
                # (1.05) for everything else - so on a washer
                # the shortening starts BEFORE the expected end. That is the point:
                # a washer's programme is load-adaptive, so a run sits below its
                # profile mean about half the time by definition and the median
                # washer reaches only 0.83 of a 1.05 bar, which put the rule out of
                # reach for the device type that needed it most. Early ends stayed
                # at 0.00% for washers at every ratio measured; the dishwashers,
                # which do produce early ends below 1.0, keep 1.05.
                # Gated on the SAME guard Smart Termination respects. The rule
                # keys on `_expected_duration`, so it must not fire while the
                # matcher says that duration is in doubt: an ambiguous match may
                # mean a much longer look-alike is still plausible, and then "past
                # the expected end" may really be "mid-soak in a longer programme".
                # Without this the fallback timeout walks straight through and
                # re-opens the #288 split-cycle bug - caught by
                # test_smart_termination_blocked_by_ambiguous_match, where a 450 s
                # soak dip sits right at the short profile's end.
                # NOT also gated on `_last_match_confidence >=
                # match_confidence_threshold`, and that is deliberate, not an
                # oversight - the paragraph above says "the SAME guard Smart
                # Termination respects" and means the ambiguity flag.
                # Smart Termination does check confidence, because it ENDS a cycle
                # early on a prediction; this rule only shortens a wait that is
                # already past the programme's own expected end, so the asymmetry
                # is intended. Adding the check was tried (PR #448 round 6) and
                # measured on `devtools/end_gate_eval.py` over 221 replayed real
                # cycles (211 of them measurable, the pre-reporter-export corpus
                # described above): it moves **2 of them**, delaying one by 10.5
                # min and one by 21 min, while early ends (1.42% / 0.00% at the >1
                # and >5 min marks) and splits (3.32%) stay **exactly** where they
                # were. It
                # prevented no split and no early end - pure cost, so it was
                # reverted. The corpus carries only 4 matched cycles under 0.4
                # confidence, so it cannot prove the guard harmless either; the
                # exposure is real (cycle `7c4598310016` is a 3h37m wash matched at
                # 0.372 to a profile named "1:07", i.e. running the shortened gate
                # for over two hours) and it still did not split. Re-run the
                # harness before re-litigating this.
                if (
                    self._matched_profile
                    and self._expected_duration > 0
                    and self._current_cycle_start is not None
                ):
                    _elapsed = self._gate_elapsed_s(timestamp)  # item 511
                    # The bar this run has to clear. Normally the matched
                    # programme's own expected end; while the matcher still thinks
                    # a materially LONGER programme is plausible, that longer one's
                    # end instead (register item 330).
                    #
                    # Blocking outright on the ambiguity flags - which is what
                    # this did until item 330 - was costing almost every cycle the
                    # shortening. Measured on `devtools/end_gate_eval.py`: of the
                    # 94 cycles that ever pass 1.05x their own expected duration,
                    # **84 (89%) were blocked by an ambiguity flag**, so the rule
                    # reached 4.7% of cycles (10 of the 211 measurable on the
                    # pre-reporter-export corpus) and the median cycle still
                    # waited out the full `min_off_gap`.
                    #
                    # The flags were not wrong, they were too coarse. They exist to
                    # protect `_expected_duration` against "this is really a prefix
                    # of something longer" (#288 / #364) - a statement about
                    # DURATION, not about which label wins. (Only `_match_ambiguous`
                    # is left: the #364 prefix-fit flag was removed in 0.5.8.)
                    # Two programmes that score within the ambiguity margin and
                    # run the same length leave "past the expected end" true
                    # either way. So instead of
                    # refusing, raise the bar to the longest duration still in
                    # play: past THAT, no candidate is left for this to be a
                    # mid-soak of, which is exactly the condition the guard was
                    # standing in for.
                    #
                    # Absent information keeps the OLD refusal. A caller that does
                    # not send element 12 (an older Playground, most tests, any
                    # short tuple) leaves `_longest_candidate_duration` at 0.0,
                    # and an ambiguous match with no candidate durations to
                    # compare must block exactly as it did before - otherwise the
                    # #288 split-cycle reproduction
                    # `test_smart_termination_blocked_by_ambiguous_match` walks
                    # straight through, which is how the first draft of this was
                    # caught.
                    #
                    # The bar is `_fallback_shortening_bar` (one implementation
                    # with the item-469b ENDING hold): None, i.e. blocked, for an
                    # ambiguous match with no candidate durations. The bound
                    # itself is derived from the FULL pre-collapse candidate
                    # population, so a longer candidate ranked sixth or lower
                    # cannot hide from the bar - which it could when this read
                    # `MatchResult.candidates`, i.e. `candidates[:5]`.
                    _bar_s = self._fallback_shortening_bar(
                        self._gate_expected_s("late"),
                        self._match_ambiguous,
                        self._longest_candidate_duration,
                    )
                    # Device-resolved (register item 355): 1.05 is out of reach
                    # for a load-adaptive washer, which reaches a median 0.83 of
                    # its EXPECTED duration before it stops.
                    #
                    # **But never against a RAISED bar.** When the match is
                    # ambiguous and a longer candidate exists, `_bar` is no longer
                    # the expected duration - it is the longest plausible
                    # programme, and it was raised precisely to say "a much longer
                    # look-alike is still on the table, so past the expected end
                    # does not mean done". Discounting that by 0.80 would shorten
                    # the wait 20% BEFORE the candidate it represents could even
                    # finish, and on the shipped washer defaults that drops the
                    # wait from `min_off_gap` to `max(off_delay, 300)` - one quiet
                    # interval away from finalising mid-programme and recording the
                    # rest as a second cycle, which is #288. The item-355 measurement
                    # was taken against the expected duration and says nothing about
                    # this case, so a raised bar keeps the original 1.05.
                    #
                    # Shorten-only against the hazard wait too: a hazard wait under
                    # END_GATE_LATE_SECONDS is the profile's own evidence that no
                    # pause that long is left from here, and swapping it for the
                    # late wait at the bar ended cycles LATER (7 Miele washes by
                    # 1-3 min at the 0.80 bar; with the min, 0 later and 45 ends
                    # 0.5-3 min sooner, end_gate_eval --loo --all-formats).
                    if _bar_s is not None and _elapsed >= _bar_s:
                        effective_off_delay = min(effective_off_delay, max(
                            self._config.off_delay,
                            min(self._config.min_off_gap, END_GATE_LATE_SECONDS),
                        ))

                # Energy gate always looks back off_delay seconds by default;
                # overridden below for the dishwasher cap case so the window
                # is consistent with the shortened effective_off_delay.
                gate_window = self._config.off_delay

                # Dishwasher-specific: after a terminal end spike (pump-out), an
                # unmatched cycle doesn't need to wait the full min_off_gap (up to
                # 9000s) before closing. Cap at 30 min so cycle 3 ends cleanly
                # ~30 min after the pump-out rather than sitting open for hours.
                # Only while the last activity looks like that pump-out (item 701).
                if (
                    self._config.device_type == "dishwasher"
                    and not self._matched_profile
                    and self._end_spike_seen
                    and self._unmatched_end_spike_terminal()
                ):
                    effective_off_delay = min(effective_off_delay, 1800)
                    gate_window = effective_off_delay

                # Opt-in terminal-drop fast finalize (asymmetric, shorten-only):
                # a hard cliff-to-~0 sustained for TERMINAL_DROP_OFF_DELAY_SECONDS
                # that began earlier than this device has ever legitimately gone
                # quiet is almost certainly a real stop (plug pulled / cancelled),
                # not a soak.  Finalize now instead of waiting out the full
                # soak-bridging min_off_gap.  Only consulted when there is a longer
                # wait to shorten and the provider is wired (ML/anomaly opt-in);
                # the energy/defer gates are bypassed because the sustained sub-
                # threshold span already proves the appliance is off, and the
                # anomaly check has ruled out a legitimate early pause.
                if (
                    self._terminal_drop_provider is not None
                    and not self._verified_pause
                    and effective_off_delay > TERMINAL_DROP_OFF_DELAY_SECONDS
                    and self._time_below_threshold >= TERMINAL_DROP_OFF_DELAY_SECONDS
                    and self._is_terminal_drop()
                ):
                    start_time = self._current_cycle_start or timestamp
                    current_duration = (timestamp - start_time).total_seconds()
                    self._logger.info(
                        "Terminal drop: anomalously-early power cliff after %.0fs "
                        "(device never quiet this early) - finalizing without the "
                        "full %.0fs soak wait.",
                        current_duration,
                        effective_off_delay,
                    )
                    self._finish_cycle(
                        timestamp,
                        end_gate=EndGate.TERMINAL_DROP,
                        status="interrupted",
                        termination_reason=TerminationReason.TERMINAL_DROP,
                        keep_tail=False,
                    )
                    return

                if self._time_below_threshold >= effective_off_delay:

                    # Walk from the tail — readings are chronological so we can
                    # break as soon as we exceed the gate window (O(window) not O(n)).
                    recent_window = []
                    for r in reversed(self._power_readings):
                        if (timestamp - r[0]).total_seconds() <= gate_window:
                            # Not the pulses the quiet timers ignored (#474).
                            if not self._in_quiet_pulse(r[0]):
                                recent_window.append(r)
                        else:
                            break
                    recent_window.reverse()

                    if not recent_window:
                        # Check deferred finish for matched profiles
                        start_time = self._current_cycle_start or timestamp
                        current_duration = self._gate_elapsed_s(timestamp)  # item 511

                        if self._should_defer_finish(current_duration):
                            return

                        # For dishwashers, use the timeout timestamp as end_time
                        # (keep_tail=True) so that the stored cycle duration includes
                        # the passive drying phase.  Without this, end_time snaps back
                        # to _last_active_time which may be set by a terminal drain
                        # spike mid-ENDING, producing a falsely short cycle duration.
                        keep_tail = self._config.device_type == "dishwasher"
                        self._finish_cycle(
                            timestamp,
                            end_gate=EndGate.QUIET_WAIT_PULSES,
                            status="completed",
                            keep_tail=keep_tail,
                            tail_cap=self._keep_tail_cap(start_time),
                        )
                        return

                    # Compute energy in recent window
                    recent_ts = np.array([r[0].timestamp() for r in recent_window])
                    recent_p = np.array([r[1] for r in recent_window])
                    max_gap_s = energy_gap_threshold_s(recent_ts)
                    recent_e = integrate_wh(recent_ts, recent_p, max_gap_s=max_gap_s)

                    energy_ok = recent_e <= self.config.end_energy_threshold
                    flat_skip = False
                    if not energy_ok and self._flat_standby_tail(timestamp):
                        # DETECT-08: the window's energy is a flat standby, not
                        # activity. Never before the full un-shortened wait, so a
                        # flat sub-stop phase the item-306 / hazard shortening
                        # would otherwise cut is still bridged by min_off_gap;
                        # far under stop, not before 2 h (see the constants).
                        self._logger.debug(
                            "Energy gate skipped: %.4fWh is a flat standby "
                            "after %.0fs quiet",
                            recent_e,
                            self._time_below_threshold,
                        )
                        energy_ok = True
                        flat_skip = True
                    if energy_ok:
                        start_time = self._current_cycle_start or timestamp
                        current_duration = self._gate_elapsed_s(timestamp)  # item 511

                        if self._should_defer_finish(current_duration):
                            return

                        keep_tail = self._config.device_type == "dishwasher"
                        self._finish_cycle(
                            timestamp,
                            end_gate=(
                                EndGate.QUIET_WAIT_FLAT_STANDBY
                                if flat_skip
                                else EndGate.QUIET_WAIT
                            ),
                            status="completed",
                            keep_tail=keep_tail,
                            tail_cap=self._keep_tail_cap(start_time),
                        )
                    else:

                        self._logger.debug(
                            "Cycle ending prevented by energy gate: %.4fWh > %.4fWh",
                            recent_e,
                            self._config.end_energy_threshold,
                        )

    def _record_preroll(self, power: float, timestamp: datetime) -> None:
        """Buffer a reading seen before a cycle commits (#430).

        Only while no cycle is open - once RUNNING, ``_power_readings`` is the
        curve and this buffer would just duplicate it. STARTING counts as "not
        open": a probe in STARTING may still abort, and those are precisely the
        readings worth keeping.

        Bounded by ``curve_preroll_seconds`` (itself capped at
        ``CURVE_PREROLL_MAX_SECONDS``), so the buffer holds seconds of data, not
        an unbounded history.
        """
        window = effective_curve_preroll_seconds(self._config.curve_preroll_seconds)
        if window <= 0:
            # Option off: keep the buffer empty rather than paying to fill one
            # nothing will read, and so that enabling it mid-run cannot splice in
            # readings from before the option was turned on.
            if self._preroll_buffer:
                self._preroll_buffer = []
            return
        if self._state not in (
            STATE_OFF,
            STATE_STARTING,
            STATE_DELAY_WAIT,
            STATE_UNKNOWN,
        ) and not (
            # Item 515: a false start out of a terminal state returns there, not to
            # OFF; it keeps recording as OFF did, so the next probe can still chain
            # it. The buffer is empty there until a probe (the cycle end reset it).
            self._preroll_buffer
            and self._state in (STATE_FINISHED, STATE_INTERRUPTED, STATE_FORCE_STOPPED)
        ):
            return
        self._preroll_buffer.append((timestamp, float(power)))
        cutoff = timestamp - timedelta(seconds=window)
        # Readings arrive in order, so the stale prefix is contiguous.
        drop = 0
        for ts, _p in self._preroll_buffer:
            if ts < cutoff:
                drop += 1
            else:
                break
        if drop:
            del self._preroll_buffer[:drop]

    def _preroll_for_commit(
        self, timestamp: datetime, power: float
    ) -> list[tuple[datetime, float]]:
        """Readings to prepend to a cycle committing at ``timestamp`` (#430).

        Walks the buffer backwards from the commit and stops at the first quiet
        gap longer than ``PREROLL_CHAIN_BREAK_SECONDS`` - "the same start, probed
        twice" rather than "an unrelated blip earlier". Then anchors on the
        EARLIEST reading in that chain that is at or above the anchor level
        (``start_threshold_w``, or ``curve_preroll_threshold_w`` when set, #575):
        anchoring on the window edge instead would drag standby into the curve
        and move the cycle start to a moment the appliance was not yet doing
        anything.

        Returns [] whenever there is nothing to add, so the caller's fast path is
        a single emptiness test.
        """
        window = effective_curve_preroll_seconds(self._config.curve_preroll_seconds)
        if window <= 0 or not self._preroll_buffer:
            return []

        # Everything strictly before this commit, most recent first.
        prior = [(ts, p) for ts, p in self._preroll_buffer if ts < timestamp]
        if not prior:
            return []

        chain: list[tuple[datetime, float]] = []
        next_ts = timestamp
        for ts, p in reversed(prior):
            if (next_ts - ts).total_seconds() > PREROLL_CHAIN_BREAK_SECONDS:
                break
            chain.append((ts, p))
            next_ts = ts
        if not chain:
            return []
        chain.reverse()  # chronological

        # #575: only the anchor level is configurable; the chain and the window
        # above are the same whatever it is.
        threshold = effective_curve_preroll_threshold_w(
            self._config.curve_preroll_threshold_w,
            self._config.start_threshold_w,
            self._config.stop_threshold_w,
        )
        anchor = next(
            (i for i, (_ts, p) in enumerate(chain) if p >= threshold), None
        )
        if anchor is None:
            return []  # the chain is all standby - nothing of this cycle in it
        return chain[anchor:]

    def _apply_curve_preroll(self, timestamp: datetime, power: float) -> None:
        """Prepend buffered pre-commit readings to the freshly-started cycle (#430).

        Moves ``_current_cycle_start`` back with them, and that is not optional:
        the stored duration is ``end_time - _current_cycle_start`` while matching
        resamples ``_power_readings``, so a curve that started earlier than the
        pointer would describe a different run from the one whose duration is
        recorded. The two existing back-anchors (the anti-wrinkle candidate
        window and the DELAY_WAIT high-start anchor) move the pointer for exactly
        the same reason.

        **Record-only: this must never make a cycle easier to START.**
        ``_energy_since_idle_wh`` is deliberately left alone. Despite the name it
        is not the cycle's energy - the stored figure is integrated from
        ``power_data`` at persistence, so it picks the pre-roll up for free - it
        is the accumulator the STARTING -> RUNNING gate reads
        (``>= start_energy_threshold``). Feeding it the pre-roll would let an
        aborted probe's energy be re-spent on the next probe's start gate, so two
        blips that each failed the gate could together pass it: exactly the
        phantom cycle #403 was fixed to prevent. The same argument covers
        ``_time_above_threshold``, which is likewise untouched.

        ``_cycle_max_power`` IS updated, because that is a property of the run
        being recorded (it gates the anti-crease path), not of admitting it.
        """
        preroll = self._preroll_for_commit(timestamp, power)
        if not preroll:
            return

        start_ts = preroll[0][0]
        # Callers do not all commit with the pointer at ``timestamp``. The
        # DELAY_WAIT confirmation has already back-anchored it to its first
        # sustained-high reading, and a pre-roll window shorter than
        # ``start_duration_threshold`` would otherwise move that pointer FORWARD
        # and shorten the delayed start. So keep whatever the caller anchored
        # before the chain, and only ever move the pointer earlier.
        earlier = [(ts, p) for ts, p in self._power_readings if ts < start_ts]
        self._power_readings = [*earlier, *preroll, (timestamp, power)]
        self._current_cycle_start = min(
            start_ts, self._current_cycle_start or start_ts
        )
        self._cycle_max_power = max(p for _ts, p in self._power_readings)
        self._logger.debug(
            "Curve pre-roll: carried %d reading(s) covering %.0fs from aborted "
            "start probe(s) into this cycle (start moved back to %s).",
            len(preroll),
            (timestamp - start_ts).total_seconds(),
            start_ts.isoformat(),
        )

    def _transition_to(self, new_state: str, timestamp: datetime) -> None:
        """Handle state transitions."""
        if self._state == new_state:
            return

        old_state = self._state
        self._state = new_state
        self._state_enter_time = timestamp
        if new_state not in (STATE_INTERRUPTED, STATE_STARTING):
            self._end_label_pending = False  # item 725: that end is no longer shown
        self._time_in_state = 0.0
        self._sub_state = new_state.capitalize()  # Default substate

        # Bound each ENDING episode's ML-guard deferral independently: clear the
        # tracker whenever we are not in ENDING (e.g. on resume back to RUNNING).
        if new_state != STATE_ENDING:
            self._ml_defer_start_duration = None

        # Item 501: hiding is per probe, and a re-probe only follows a false start
        # straight back in OFF (any other state means the standby run is over).
        if new_state != STATE_STARTING:
            self._probe_hidden = False
            self._probe_wait_since = None  # item 504: per probe, like the hiding
            self._probe_terminal_from = None  # item 515, likewise
        if new_state not in (STATE_OFF, STATE_STARTING):
            self._standby_reprobe = False
        if new_state not in (STATE_RUNNING, STATE_PAUSED, STATE_ENDING):
            self._quiet_pulse = None  # #474: so do its pulses
            self._quiet_pulse_spans = []
            self._clear_stall()  # #452: a stall belongs to one open cycle
            self._stall_spans = []  # item 511
            self._user_pause_spans = []  # item 514
            self._user_pause_since = None

        # Reset energy accumulator on transition to OFF
        if new_state == STATE_OFF:
            self._energy_since_idle_wh = 0.0
            # Also reset idle time tracker when leaving ANTI_WRINKLE
            self._anti_wrinkle_idle_time = 0.0
            if not self._preserve_delay_band_on_off:
                self._delay_band_start = None
                self._delay_band_seconds = 0.0
                self._delay_band_peak = 0.0
            self._delay_wait_true_off_seconds = 0.0
            self._delay_wait_high_start = None
            self._delay_wait_high_power = None
            self._preserve_delay_band_on_off = False
            # Clear the paused-STARTING true-off accumulator so a later STARTING
            # cycle cannot inherit stale hold time and finalize to OFF prematurely
            # (this path is also reached via the paused-STARTING cancellation).
            self._starting_paused_off_since = None

        # Reset end spike tracker when entering ENDING state
        if new_state == STATE_ENDING:
            self._end_spike_seen = False
            self._end_spike_duration = 0.0
        elif new_state == STATE_DELAY_WAIT:
            # Band-accumulation tracker already played its role getting us
            # here; reset it so a future OFF→band cycle starts fresh.
            self._delay_band_start = None
            self._delay_band_seconds = 0.0
            self._delay_band_peak = 0.0
            self._delay_wait_true_off_seconds = 0.0
            self._delay_wait_high_start = None
            self._delay_wait_high_power = None
            self._sub_state = "Waiting to Start"
            self._preserve_delay_band_on_off = False
            # Like OFF: a false start returning here (item 504) leaves no energy.
            self._energy_since_idle_wh = 0.0
        elif new_state == STATE_ANTI_WRINKLE:
            self._anti_wrinkle_candidate_start = None
            self._anti_wrinkle_candidate_peak = 0.0
            self._anti_wrinkle_candidate_start_power = 0.0
            self._anti_wrinkle_idle_time = 0.0  # Reset idle time when entering ANTI_WRINKLE
            self._sub_state = "Anti-Wrinkle"
        elif new_state == STATE_STARTING:
            # Reset idle time if exiting ANTI_WRINKLE to STARTING (high-power burst resumed)
            self._anti_wrinkle_idle_time = 0.0
            # Fresh STARTING cycle: never inherit a prior cycle's true-off hold.
            self._starting_paused_off_since = None
        elif new_state == STATE_RUNNING:
            self._delay_band_start = None
            self._delay_band_seconds = 0.0
            self._delay_band_peak = 0.0
            self._preserve_delay_band_on_off = False

        self._logger.debug("Transition: %s -> %s at %s", old_state, new_state, timestamp)
        self._on_state_change(old_state, new_state)

    def _ml_end_confidence(self) -> float | None:
        """P(the current low-power event is the true end) from the opt-in ML guard.

        Builds the offset-second trace from the current cycle's readings and asks
        the injected provider. Returns None when there is no provider, no cycle
        start, or the provider declines (ML off / unmatched / model unavailable),
        so the caller keeps the existing power/energy-based behavior.
        """
        provider = self._end_confidence_provider
        start = self._current_cycle_start
        if provider is None or start is None or not self._power_readings:
            return None
        # Throttle: reuse the last result within the recompute window, but only when
        # it was computed for THIS cycle and the same expected_duration (which can
        # change under overrun) — otherwise recompute.
        now_ts = self._power_readings[-1][0]
        exp = float(self._expected_duration)
        cache = self._ml_end_cache
        if (
            cache is not None
            and cache[1] == exp
            and cache[2] == start
            and (now_ts - cache[0]).total_seconds() < ML_PROVIDER_THROTTLE_SECONDS
        ):
            return cache[3]
        points = [
            ((ts - start).total_seconds(), float(power))
            for ts, power in self._power_readings
        ]
        try:
            result = provider(points, exp)
        except Exception:  # noqa: BLE001 - ML must never break detection
            result = None
        self._ml_end_cache = (now_ts, exp, start, result)
        return result

    def _flat_standby_tail(self, timestamp: datetime) -> bool:
        """Whether the ENDING quiet is a flat standby the energy gate must not pin.

        DETECT-08. A sampled (no outage hole) window of the last
        max(off_delay, STANDBY_BAND_WINDOW_S) seconds whose readings are all above
        0 W and within max(ENDING_FLAT_STANDBY_SPREAD_FLOOR_W,
        ENDING_FLAT_STANDBY_SPREAD_FRAC x the highest) of each other, after
        max(off_delay, min_off_gap) of quiet when every reading is at least
        ENDING_FLAT_STANDBY_NEAR_STOP_FRAC x stop_threshold_w, else after
        ENDING_FLAT_STANDBY_LOOSE_QUIET_S (ENDING_FLAT_STANDBY_DRYER_QUIET_S on a
        dryer, #474). A window reaching back past the start
        of the quiet holds an above-stop reading and so is not flat.
        """
        quiet = self._time_below_threshold
        base_wait = float(max(self._config.off_delay, self._config.min_off_gap))
        if quiet < base_wait:
            return False
        span = max(float(self._config.off_delay), STANDBY_BAND_WINDOW_S)
        powers: list[float] = []
        window_ts: list[datetime] = []
        boundary: datetime | None = None
        for ts, p in reversed(self._power_readings):
            if (timestamp - ts).total_seconds() <= span:
                if self._in_quiet_pulse(ts):
                    continue  # a pulse the quiet timers ignored (#474)
                powers.append(float(p))
                window_ts.append(ts)
            else:
                boundary = ts
                break
        if boundary is None or len(powers) < ENDING_FLAT_STANDBY_MIN_READINGS:
            return False
        lo, hi = min(powers), max(powers)
        if lo <= 0.0:
            return False
        if (hi - lo) > max(
            ENDING_FLAT_STANDBY_SPREAD_FLOOR_W, ENDING_FLAT_STANDBY_SPREAD_FRAC * hi
        ):
            return False
        near_stop = lo >= ENDING_FLAT_STANDBY_NEAR_STOP_FRAC * float(
            self._config.stop_threshold_w
        )
        loose_quiet = (
            ENDING_FLAT_STANDBY_DRYER_QUIET_S
            if self._config.device_type in QUIET_PULSE_DEVICE_TYPES
            else ENDING_FLAT_STANDBY_LOOSE_QUIET_S
        )
        if not near_stop and quiet < max(base_wait, loose_quiet):
            return False
        return not self._window_has_outage_gap([boundary, *window_ts])

    def _window_has_outage_gap(self, window_ts: list[datetime]) -> bool:
        """Whether a 'sustained window' contains a data-outage-sized hole.

        The span + coverage checks in the standby / anti-crease window scans accept
        e.g. three readings spanning the window even if a long unobserved gap sits
        between them (a sensor dropout, or a sparse burst next to one old reading).
        Finalizing on such a window could wrongly cut an active cycle, so reject it.
        The gap ceiling is the sensor's own data-driven outage threshold
        (``energy_gap_threshold_s`` over the full trace), so a change-only sensor's
        legitimately-sparse stable stretches (tens of seconds between reports) are
        NOT rejected while a genuine dropout is.
        """
        if len(window_ts) < 2:
            return True  # too few points to trust as a sustained window
        max_gap = self._outage_threshold_s()
        ordered = sorted(t.timestamp() for t in window_ts)
        return any((b - a) > max_gap for a, b in itertools.pairwise(ordered))

    def _outage_threshold_s(self) -> float:
        """Sensor-adaptive gap ceiling (seconds): intervals longer than this are
        treated as telemetry outages, not observed quiet. Data-driven from the
        trace's own cadence (`energy_gap_threshold_s`), so a change-only sensor's
        sparse-but-real stable stretches are not mistaken for a dropout.
        """
        all_ts = np.array(
            [r[0].timestamp() for r in self._power_readings], dtype=float
        )
        return energy_gap_threshold_s(all_ts)

    def _standby_band_plateau(
        self, timestamp: datetime, held: bool = False
    ) -> float | None:
        """The stuck plateau's highest reading, or None when the cycle is not stuck.

        ``held``: asked on the watchdog tick (:meth:`check_standby_band`), with the
        last reading's level carried forward to ``timestamp``.

        Whether a RUNNING cycle is stuck on a flat standby plateau (#296).

        Returns True only when ALL of the following hold, so this can never end
        an active low-power phase:

        * the device is a wet appliance where a stuck baseline is unambiguously
          anomalous (``STANDBY_BAND_FINALIZE_DEVICE_TYPES``), or a dishwasher
          that has had its programme's terminal event (#518,
          ``STANDBY_BAND_TERMINAL_EVENT_DEVICE_TYPES``: near-stop tier only);
        * a profile is matched and elapsed >= ``STANDBY_BAND_MIN_RATIO`` x the
          expected duration (well past when it should have ended);
        * not user-paused;
        * the most recent >= ``STANDBY_BAND_WINDOW_S`` of readings are ALL at or
          below ``STANDBY_BAND_MAX_FRACTION`` of the cycle's own peak power AND
          span no more than ``STANDBY_BAND_FLATNESS_FRACTION`` of the peak (a flat
          plateau, not fluctuating activity).

        The expensive window scan runs only after the cheap duration gate passes,
        so normal cycles never pay for it.
        """
        needs_event = self._config.device_type in STANDBY_BAND_TERMINAL_EVENT_DEVICE_TYPES
        if self._config.device_type not in STANDBY_BAND_FINALIZE_DEVICE_TYPES and not needs_event:
            return None
        if not (self._matched_profile and self._expected_duration > 0):
            return None
        start = self._current_cycle_start
        if start is None:
            return None
        current_duration = self._gate_elapsed_s(timestamp)  # item 511
        if current_duration < self._expected_duration * STANDBY_BAND_MIN_RATIO:
            return None
        # Item 611: not an envelope pause past a dishwasher's terminal event. Only
        # the sustained-quiet release (#375) ends that pause, and a standby above
        # the Stop Threshold never accrues quiet, so the pause held every standby
        # close: 57 of 214 held-standby replays stayed open until the door on a
        # silent plug. The pump-out and a whole window of standby after it are the
        # evidence the programme ended; a user pause still holds. Item 743: on the
        # readings path too (it was the watchdog tick only), so a plug that keeps
        # re-reporting its standby closes like a silent one. After the duration
        # gate: the event scan is the dearer of the two (PR #558 review).
        if getattr(self, "_verified_pause", False) and not (
            needs_event and not self._user_paused and self._terminal_event_seen(timestamp)
        ):
            return None
        # #399 interaction, load-bearing since the gate above dropped from 2.0x to
        # 1.0x expected (#445): a washer can sit quiet below anti_wrinkle_max_power
        # for minutes BEFORE its final spin, and that quiet is a flat sub-10%-of-peak
        # plateau like any other. Finalising there is exactly the failure #399 fixed
        # - the spin then arrives and opens a second cycle record. Defer while the
        # matched profile still owes this run its terminal high-power block. Shares
        # the predicate with the anti-crease finalise so the two release together,
        # and it fails open on every missing input (no profile block, non-terminal
        # block, past the ANTI_CREASE_SPIN_WAIT_MAX_RATIO cap), so an appliance that
        # never spins - the #445 Miele, which has no terminal block at all - is not
        # delayed by it.
        #
        # **This used to be inert on the devices it exists for (register item
        # 351).** `_anticrease_spin_pending` needs element 10, and the manager
        # supplied it only when `anti_wrinkle_enabled` was true -
        # `DEFAULT_ANTI_WRINKLE_ENABLED` is False, so on a washer the predicate
        # returned False immediately and none of the above happened. Measured on
        # the 273-cycle replay corpus: the band fired 14 times, 11 with the guard
        # inert, and 6 of those 11 had a reading above `min_power` still ahead,
        # i.e. would split. `terminal_high_for_guards` (module level in this file,
        # shared by the manager's live match tuple and the Playground's sim tuple
        # since round 31 - it used to be two hand-copies) now arms it for
        # `STANDBY_BAND_FINALIZE_DEVICE_TYPES` against a share of the cycle's own
        # peak - the same `STANDBY_BAND_MAX_FRACTION` used below, so the rule is
        # "wait while the profile still owes a block above the plateau you are
        # sitting on" and there is no new tunable. The bar travels WITH the block
        # as element 4, because `_high_power_seconds_since` has to count live
        # seconds above the same number.
        #
        # Measured end to end on `devtools/end_gate_eval.py`: washing-machine
        # splits 4.49% -> 1.90%, median end lag 26.00 -> 24.74 min (it does not
        # cost time - a cycle that used to split now finishes once), match rate
        # 89.7% -> 92.4%, early ends unchanged at 0.00%, dishwashers identical.
        # A ceiling of 0.15 caught the 6th split too but deferred 10 of the 11
        # firings, and a deferral with no spin ahead waits out
        # ANTI_CREASE_SPIN_WAIT_MAX_RATIO (1.25x expected, ~32 min on a 2:09
        # wash), so it bought the last split for three long waits. 0.10 was the
        # maintainer's call.
        if self._anticrease_spin_pending(timestamp):
            return None
        peak = float(self._cycle_max_power)
        if peak <= 0:
            return None

        level_ceiling = peak * STANDBY_BAND_MAX_FRACTION
        # Walk the tail; readings are chronological so we can break once outside
        # the window (O(window), not O(n)).
        window: list[float] = []
        window_ts: list[datetime] = []
        oldest_in_window: datetime | None = None
        saw_older = False  # a reading older than the window exists -> full coverage
        _standby_boundary_ts: datetime | None = None
        boundary_p = 0.0
        for ts, p in reversed(self._power_readings):
            if (timestamp - ts).total_seconds() <= STANDBY_BAND_WINDOW_S:
                window.append(float(p))
                window_ts.append(ts)
                oldest_in_window = ts
            else:
                saw_older = True
                _standby_boundary_ts = ts  # boundary: last reading before the window
                boundary_p = float(p)
                break
        # The plateau must actually SPAN the required window (data exists from
        # before it), not just a couple of recent samples, and have enough points
        # to judge.  `saw_older` (rather than an exact span >= WINDOW check) is
        # robust to sample phase/granularity: with e.g. 30 s sampling the oldest
        # in-window reading is typically only ~570-599 s old, which an exact check
        # would wrongly reject.  A coverage sanity (oldest >= 90% of the window)
        # plus an adjacent-gap check (``_window_has_outage_gap``) guard against a
        # sparse burst of samples sitting next to one old reading across a dropout.
        if held:
            # Item 611, the watchdog tick on a silent plug: the last reading's level
            # holds to `timestamp` (a change-only plug says nothing while it holds a
            # flat standby) and the reading before the window holds into its start,
            # so that reading's level is part of the window. The tick asks only
            # after a whole window without a report (items 742 / 744), so that
            # reading is the plug's last one and the window holds at most the
            # watchdog's keepalives at its level. Only the gaps between real
            # readings are judged; the silence after the last one is what the
            # tick stands in for, as the keepalives it replaces did.
            real = [_standby_boundary_ts, *window_ts] if _standby_boundary_ts else []
            if not saw_older or (len(real) >= 2 and self._window_has_outage_gap(real)):
                return None
            window.append(boundary_p)
        elif (
            oldest_in_window is None
            or not saw_older
            or len(window) < 3
            or (timestamp - oldest_in_window).total_seconds()
            < STANDBY_BAND_WINDOW_S * 0.9
            or self._window_has_outage_gap(
                [_standby_boundary_ts, *window_ts]
                if _standby_boundary_ts is not None
                else window_ts
            )
        ):
            return None
        hi = max(window)
        lo = min(window)
        if hi > level_ceiling:
            return None  # a real active reading in the window - not standby
        flatness_limit = max(
            STANDBY_BAND_FLATNESS_FLOOR_W, peak * STANDBY_BAND_FLATNESS_FRACTION
        )
        if (hi - lo) > flatness_limit:
            return None  # fluctuating - still doing work
        # Two tiers. At or just above the stop threshold is the #445 shape - an
        # appliance whose standby the end gates cannot see - and it closes at the
        # expected duration. Anything else that passed the loose test above (a 0 W
        # soak, a 60 W rinse; flat and under 10% of a heater peak) waits for twice
        # the expected duration, as it did before 0.5.7. See the constants.
        stop = float(self._config.stop_threshold_w)
        near_stop_ceiling = standby_near_stop_ceiling(stop)
        # The level the tiers test, kept for the stored cycle (PR #529 review).
        self._standby_band_level = float(np.median(window))
        if (
            stop > 0
            and self._standby_band_level >= stop
            and hi <= near_stop_ceiling
            # #452: a halt says the programme is not done (it stopped on its
            # standby draw before its end), so the near-stop tier waits; the
            # loose tier below still bounds it at STANDBY_BAND_LOOSE_MIN_RATIO x
            # expected.
            and not self._stall_holds_standby_band()
            # #518: a dishwasher's drying is this same plateau, so only a run that
            # has had its terminal event is past it (the pump-out it dries for).
            and (not needs_event or self._terminal_event_seen(timestamp))
        ):
            self._standby_band_near_stop = True
            return hi
        if needs_event:
            return None  # #518: the near-stop tier only
        if current_duration >= self._expected_duration * STANDBY_BAND_LOOSE_MIN_RATIO:
            self._standby_band_near_stop = False
            return hi
        return None

    def _terminal_event_seen(self, timestamp: datetime) -> bool:
        """Has this dishwasher run had its programme's terminal event? (#518)

        The pump-out after the drying phase, read the way the matched profile's
        terminal signature reads it (``terminal_event_measure`` at its thresholds):
        the last run above ``TERMINAL_EVENT_PEAK_FRAC`` of the cycle's peak is a
        low-power event (``TERMINAL_EVENT_MAX_PEAK_FRAC``), after a quiet of at
        least ``TERMINAL_QUIET_SEEN_FRAC`` x the profile's measured terminal quiet
        (element 11, as ``terminal_quiet_seen``), and it ended at or after
        ``DISHWASHER_END_SPIKE_MIN_PROGRESS`` of the expected duration, the bar
        the ENDING end spike arms at. Its end, not its start: on a machine that
        dries with a fan (#424's Beko, 15-20 W on a 1.97 kW peak) the run above
        the threshold is the whole fan-drying phase and the pump-out, and begins
        at ~59% of the programme. And it ended a whole ``STANDBY_BAND_WINDOW_S``
        before ``timestamp``, so the plateau the window judges is all standby after
        it: a standby above the event threshold would otherwise run on as part of
        the event, and a pump-out inside the near-stop band (a 9.6 W stop) would
        pass for standby and be trimmed off the stored cycle. Fails closed: with
        no measured quiet there is no event to recognise, and the standby-band
        finalise does not fire.

        On a run still drying the last run is its main activity (a heating block
        or the wash's own drain right after it), so a drying plateau past a
        SHORTER matched programme's expected end is not taken for the standby
        after the pump-out.
        """
        quiet = self._matched_terminal_quiet_s
        expected = float(self._expected_duration or 0.0)
        if not quiet or expected <= 0:
            return False
        found = self._terminal_event_so_far()
        if found is None:
            return False
        gap, at = found
        return (
            gap >= TERMINAL_QUIET_SEEN_FRAC * float(quiet)
            and at >= expected * DISHWASHER_END_SPIKE_MIN_PROGRESS
            and at <= self._gate_elapsed_s(timestamp) - STANDBY_BAND_WINDOW_S
        )

    def _unmatched_end_spike_terminal(self) -> bool:
        """May an unmatched dishwasher's end spike cap the fallback wait? (item 701)

        Unmatched, every ENDING reading over the end-spike floor arms the spike
        once ENDING is 120 s old, a drain a few minutes after the last rinse too,
        and the 30 min cap then split a longer drying quiet that ``min_off_gap``
        was set to bridge. The cap now also needs the run's last activity to look
        like the pump-out: a low-power event, not main activity, after
        ``TERMINAL_BLIP_QUIET_MIN_S`` or more of quiet (the drying it ends).
        Asked at the terminal signature's level (:meth:`_terminal_event_so_far`)
        and at the Stop Threshold, either answering yes, as
        ``terminal_quiet_seen`` asks (#424): a pump-out that dips under the
        signature's level mid-run reads as main activity there. A resume that
        heats or a drain shortly after the wash keeps the full wait.
        Lengthen-only.
        """
        found = self._terminal_event_so_far()
        if found is not None and found[0] >= TERMINAL_BLIP_QUIET_MIN_S:
            return True
        start, last = self._current_cycle_start, self._last_active_time
        if start is None or last is None:
            return False
        # A reading under the Stop Threshold cannot change the answer; a new
        # threshold (an options reload mid-cycle) can.
        stop = float(self._config.stop_threshold_w)
        memo = self._unmatched_spike_memo
        if memo is not None and memo[0] == (start, last, stop):
            return memo[1]
        pts = [
            ((ts - start).total_seconds(), float(p))
            for ts, p in self._power_readings
            if ts <= last
        ]
        i = len(pts) - 1
        while i > 0 and pts[i - 1][1] > stop:
            i -= 1
        result = bool(pts) and (
            max(p for _o, p in pts[i:])
            <= TERMINAL_EVENT_MAX_PEAK_FRAC * float(self._cycle_max_power)
            and quiet_run_before(pts, pts[-1][0], stop) >= TERMINAL_BLIP_QUIET_MIN_S
        )
        self._unmatched_spike_memo = ((start, last, stop), result)
        return result

    def _terminal_event_so_far(self) -> tuple[float, float] | None:
        """``(quiet before, programme-time offset of its end)`` of this run's
        terminal event, or None (see :meth:`_terminal_event_seen`).

        On programme time (`_cut_readings` of the gate spans, item 511/514), like
        the expected duration it is compared with. Memoised: a reading at or below
        the event threshold cannot change the answer (the event, its quiet and the
        peak stay where they are), so a long plateau costs one walk, not one per
        reading.
        """
        start = self._current_cycle_start
        readings = self._power_readings
        if start is None or not readings:
            return None
        n = len(readings)
        spans = self._gate_spans()
        memo = self._terminal_event_memo
        if (
            memo is not None
            and memo[0] == start
            and memo[1] == len(spans)
            and 0 < memo[2] <= n
            and readings[memo[2] - 1][0] == memo[3]
            # A slice: islice walks the whole prefix to reach the new readings.
            and all(float(p) <= memo[4] for _ts, p in readings[memo[2]:])
        ):
            self._terminal_event_memo = (*memo[:2], n, readings[-1][0], *memo[4:])
            return memo[5]
        pts = [
            ((ts - start).total_seconds(), float(p)) for ts, p in self._cut_readings(spans)
        ]
        measure = terminal_event_measure(
            pts, TERMINAL_EVENT_PEAK_FRAC, TERMINAL_QUIET_MIN_S, TERMINAL_EVENT_MAX_PEAK_FRAC
        )
        result: tuple[float, float] | None = None
        if measure is not None and len(measure) == 5:
            gap, seconds, _watts, _frac, position = measure
            span = pts[-1][0] - pts[0][0]
            result = (float(gap), pts[0][0] + float(position) * span + float(seconds))
        threshold = max(p for _o, p in pts) * TERMINAL_EVENT_PEAK_FRAC if pts else 0.0
        self._terminal_event_memo = (start, len(spans), n, readings[-1][0], threshold, result)
        return result

    def check_standby_band(self, timestamp: datetime) -> bool:
        """Watchdog tick: the standby-band finalise without a reading (item 611);
        True if it closed the cycle.

        A change-only plug reports nothing while it holds a flat standby, and the
        watchdog injects a keepalive only for a level at or below Min Power, after
        ``off_delay`` of silence, so a standby above Min Power never closed and one
        below waited for that silence first (#518: 10 min of it before the 10 min
        window). The tick reads only the clock: the last reading's level, carried
        forward. Where the readings path asks (RUNNING, or ENDING on a level at or
        above the stop threshold), never in a recorded sensor outage.

        Items 742 / 744: only once the sensor has sent nothing for a whole
        ``STANDBY_BAND_WINDOW_S`` (``_last_real_reading_time``: a keepalive never
        moves it). The window then holds no reading of the plug's, so the reading
        before it is the plug's last one and step-hold proves the whole window at
        its level. A plug still reporting is the readings path's (its minimum of
        3 readings and 90% coverage): on a 120 s plug the tick ran between every
        pair of reports and closed a 1-3 W soak 37.6 min before the programme end
        (744), and the boundary reading of a window with readings of its own set
        the plateau level and the trim ceiling, which stored a Quick Wash at 626
        of 707 s (742). Costs: a plateau re-reported within the last window waits
        for the readings path; a plug reporting every ~200-600 s gets no standby
        close on the tick (the state before item 611); a plug slower than the
        window still reaches the tick between two reports (no median-gap term: on
        a change-only plug ``_recent_dts`` is long by construction and would delay
        the silent-plug close); after a restart the manager's setup read is a real
        reading, so a restored silent cycle waits one more window. Never set
        (None): no close on the tick.
        """
        timestamp = dt_util.as_utc(timestamp)
        if self._last_process_time is not None and timestamp <= self._last_process_time:
            return False
        if self._sensor_outage_since is not None or not self._power_readings:
            return False
        last_real = self._last_real_reading_time
        if last_real is None or (timestamp - last_real).total_seconds() <= STANDBY_BAND_WINDOW_S:
            return False  # the window keeps a reading 600 s old: strictly more
        # A finished user pause is not standby time: the level a change-only plug
        # reported at the pause was carried over it, and the first tick after the
        # Resume closed the cycle before the plug spoke again. As the flat-power
        # stop, the window starts at the resume (PR #558 review).
        if self._user_pause_spans and self._current_cycle_start is not None:
            resumed = self._current_cycle_start + timedelta(
                seconds=max(at + n for at, n in self._user_pause_spans)
            )
            if (timestamp - resumed).total_seconds() <= STANDBY_BAND_WINDOW_S:
                return False
        power = float(self._power_readings[-1][1])
        if power < float(self._config.stop_threshold_w):
            return False  # below stop the keepalives reach the readings path
        if self._state not in (STATE_RUNNING, STATE_ENDING):
            return False
        if not self._maybe_finalize_standby_band(timestamp, power, held=True):
            return False
        # The watch that follows starts here: the next reading must not credit it
        # the silence before the close (PR #558 review). The last real reading's
        # time is left alone.
        self._last_process_time = timestamp
        return True

    def _maybe_finalize_standby_band(
        self, timestamp: datetime, power: float, held: bool = False
    ) -> bool:
        """Finish the cycle when it is stuck on a standby plateau; True if it did.

        Called from RUNNING on every reading and from ENDING on every above-stop
        reading (DETECT-03), and on the watchdog tick (``held``,
        :meth:`check_standby_band`); `_standby_band_plateau` holds every gate.
        """
        plateau_hi = self._standby_band_plateau(timestamp, held=held)
        if plateau_hi is None:
            return False
        near_stop = bool(getattr(self, "_standby_band_near_stop", False))
        level = getattr(self, "_standby_band_level", None)
        start_time = self._current_cycle_start or timestamp
        current_duration = (timestamp - start_time).total_seconds()
        # The plateau sits ABOVE stop_threshold, so it keeps advancing
        # _last_active_time and the default keep_tail=False trim would NOT
        # remove it - inflating the stored duration/energy with minutes of
        # standby. Snap the end back to the last reading above the PLATEAU
        # and drop only the plateau run. This used to snap back to the last
        # reading above 10% of the cycle's peak, which cut every lower-power
        # phase after the last heating burst - 31 min of a Miele's rinse and
        # spin in one replayed cycle.
        trim_ceiling = plateau_hi + max(0.5, 0.1 * plateau_hi)
        # A dishwasher's finalise here needed its terminal pump-out (#518): never
        # trim back past it. A pump-out within the ceiling of a low standby
        # (8.3 W over 7.9 W, Stop Threshold 4 W) otherwise stored the cycle at
        # 5190 s instead of 8450 s, its drying and the pump-out cut. Only the
        # stored end moves; when the finalise fires does not.
        floor_ts: datetime | None = None
        if self._config.device_type in STANDBY_BAND_TERMINAL_EVENT_DEVICE_TYPES:
            event = self._terminal_event_so_far()
            if event is not None:
                floor_ts = start_time + timedelta(seconds=self._wall_offset_s(event[1]))
        plateau_start_idx = None
        for i in range(len(self._power_readings) - 1, -1, -1):
            ts_i, p_i = self._power_readings[i]
            if float(p_i) > trim_ceiling or (floor_ts is not None and ts_i <= floor_ts):
                plateau_start_idx = i
                break
        if (
            plateau_start_idx is not None
            and plateau_start_idx < len(self._power_readings) - 1
        ):
            self._power_readings = self._power_readings[: plateau_start_idx + 1]
            self._last_active_time = self._power_readings[-1][0]
            current_duration = (self._last_active_time - start_time).total_seconds()
        self._logger.info(
            "Standby-band finalize (%s): flat plateau ~%.1fW (peak %.0fW) held "
            "past expected %.0fs - appliance finished but holds a standby "
            "draw above stop_threshold; finalizing (plateau trimmed, "
            "duration %.0fs).",
            self._state,
            power if level is None else level,
            self._cycle_max_power,
            self._expected_duration,
            current_duration,
        )
        self._finish_cycle(
            timestamp,
            end_gate=EndGate.STANDBY_BAND if near_stop else EndGate.STANDBY_BAND_LOOSE,
            status="completed",
            termination_reason=TerminationReason.TIMEOUT,
            keep_tail=False,
            # Only the near-stop tier is a standby: the loose one also closes a
            # 0 W soak or a 60 W rinse stuck past twice the expected duration, so
            # its level is kept apart. Both are the plateau median the tiers
            # tested, not the current sample.
            standby_band_w=level if near_stop else None,
            loose_plateau_w=None if near_stop else level,
        )
        return True

    def _anticrease_gate_open(self, timestamp: datetime) -> bool:
        """Core anti-crease gate (#296): everything except the current power level
        and the low-power-window check.  Shared by the match freeze
        (``_in_anticrease_freeze``) and the finalise (``_is_anticrease_tail``).

        True only when a genuinely energetic, confidently-matched cycle for an
        anti-wrinkle device is PAST its expected duration - the discriminator that
        separates the post-wash anti-crease tail from a mid-wash low-power trough
        (a washer spends most of its cycle below ``anti_wrinkle_max_power``, but a
        mid-wash trough is always BEFORE the expected duration, the tail after it).

        That "past expected" fraction is per-appliance since #429
        (``anti_crease_finalize_ratio``, default 0.98). **Lowering it trades away
        exactly the guarantee in the paragraph above**, so it is meant for dryers
        whose sensor-dry runtime follows the load and whose tumble tail would
        otherwise sit until the fallback timeout. Nothing downstream can stand in
        for it on a washer: the low-power window check cannot separate a trough
        from a tail (both are below ``anti_wrinkle_max_power`` by definition),
        ``_smart_term_power_plausible`` compares the trailing mean against the
        matched profile's OWN tail level, which is equally low, and
        ``_anticrease_spin_pending`` fails open when the profile carries no
        terminal high block.

        A washer whose programmes end in a quiet anti-crease tail (element 18 set)
        does not use that fraction at all: it opens only on the observed programme
        end (``_anticrease_programme_ended``, audit 2026-11-03 item 9), an event on
        the trace (final spin, then minutes at the tail's base level), not a clock.
        """
        if not self._config.anti_wrinkle_enabled:
            return False
        if self._config.device_type not in (
            DEVICE_TYPE_WASHING_MACHINE,
            DEVICE_TYPE_DRYER,
            DEVICE_TYPE_WASHER_DRYER,
        ):
            return False
        if getattr(self, "_verified_pause", False):
            return False
        if not (self._matched_profile and self._expected_duration > 0):
            return False
        if self._last_match_confidence < self._config.match_confidence_threshold:
            return False
        if self._cycle_max_power <= float(self._config.anti_wrinkle_max_power):
            return False  # never a hot/energetic cycle - leave low-power programs alone
        # Cheap clock test first, so the trailing-power scan below is skipped for the
        # whole mid-wash phase (it only matters once we are past-expected).
        start = self._current_cycle_start
        if start is None:
            return False
        current_duration = self._gate_elapsed_s(timestamp)  # programme time, item 511
        # Held to the documented 0.50-1.00 range on READ, not at construction: the
        # manager assigns this field directly on an options reload, and the value can
        # arrive from an import or the Playground, neither of which range-checks it.
        # A stored 0.0 would satisfy the test below for every duration and hand the
        # gate a mid-wash trough.
        finalize_ratio = effective_anticrease_finalize_ratio(
            self._config.anti_crease_finalize_ratio
        )
        if self._anticrease_programme_end_armed():
            # Audit 2026-11-03 item 9: on a washer whose programmes end in a quiet
            # tail only the observed programme end opens it
            # (`_anticrease_programme_ended`), not the clock below. That clock is
            # safe there only while every stored run carries its whole tail: with
            # the runs this path stores (programme + ~5 min) the profiles shrink
            # and 0.98 x expected opened in a rinse on 4 of 98 replayed Miele runs
            # (a shrunk Baumwolle 60, a tail-less Wolle kalt), each then split.
            # The two flags below do not apply either: they ask whether "past
            # expected" means past the wash, which the event answers on the trace
            # itself, and most #486 Miele ticks are ambiguous between programmes
            # that all end in the same tail (59 of 98 runs never finalised; keeping
            # them, an earlier variant finalised 53 runs instead of 82).
            if not self._anticrease_programme_ended(timestamp, current_duration):
                return False
        elif current_duration < self._expected_duration * finalize_ratio:
            return False
        # The #288 full-shape verdict only (the wider #364 prefix-fit flag never
        # reached this gate, and was removed in 0.5.8): a false block here
        # disables the finalise AND the match freeze, and because
        # the tumble bursts recur faster than off_delay neither the fallback timeout
        # nor ENDING_HARD_FINALIZE can close the cycle - that is the #296 hang.
        elif self._match_ambiguous or self._match_prefix_ambiguous_full_shape:
            return False
        # #364: "past expected" only means "past the wash" when expected belongs to
        # the RIGHT profile. A whole washer wash phase sits below
        # anti_wrinkle_max_power, so with a mis-matched shorter profile this gate
        # would open mid-wash. Requiring the trailing power to look like this
        # profile's own tail restores the guarantee the ratio alone used to give.
        if not self._smart_term_power_plausible(timestamp):
            return False
        return True

    def _anticrease_programme_end_armed(self) -> bool:
        """Whether the finalise opens only on the programme end (element 18 set:
        the matched profile, or at least the device, ends in a quiet tail)."""
        return (
            ANTI_CREASE_PROGRAMME_END
            and self._config.device_type in ANTI_CREASE_PROGRAMME_END_DEVICE_TYPES
            and self._matched_programme_tail_s is not None
        )

    def _anticrease_programme_ended(
        self, timestamp: datetime, current_duration: float
    ) -> bool:
        """The clock half of ``_anticrease_gate_open`` when armed: the programme-end
        event (``_anticrease_programme_event``), or, on a device the shape rule
        alone arms, the quiet-trace clock (``_anticrease_shape_clock``, #541)."""
        if self._anticrease_programme_event(timestamp, current_duration):
            return True
        return self._anticrease_shape_clock(timestamp, current_duration)

    def _anticrease_shape_clock(self, timestamp: datetime, current_duration: float) -> bool:
        """#541: on a device armed by the tail's shape alone (element 19: item 9
        does not arm it), the 0.98 x expected clock the arming replaced, where the
        event cannot read the trace at all and only on a quiet one.

        A Miele W1's final spin reads under 8% of its heater, so the heater-relative
        live end (``spin_rhythm.active_end_s``) is None on most of its runs and the
        event never fires; without this, arming by the shape's ``tail_ref`` lost the
        finalise HEAD's clock made on time (three runs on the reporter's
        change-reporting plug, 2-9 min later). Opens past ``finalize ratio`` x
        expected, on an unambiguous match, when the trace's heater-relative end is
        None and its last ``ANTI_CREASE_PROGRAMME_END_QUIET_S`` read at a
        time-weighted median at or under ``ANTI_CREASE_PROGRAMME_END_QUIET_FACTOR``
        x the Stop Threshold: no drum running, so not mid-rinse, where that clock
        closed three soak runs 18.5-20.8 min early. A match item 9 arms (its
        program's or the device's heater-relative tails) keeps its event-only rule
        (on the #486 Miele the clock opened in a rinse hold, item 9).
        Read at most every ``ANTI_CREASE_PROGRAMME_END_EVAL_S``; a reading above
        ``anti_wrinkle_max_power`` ends a held verdict.
        """
        evidence = self._matched_tail_evidence
        if evidence is None or evidence[1]:
            return False
        ratio = effective_anticrease_finalize_ratio(self._config.anti_crease_finalize_ratio)
        if self._expected_duration <= 0 or current_duration < self._expected_duration * ratio:
            return False
        if self._match_ambiguous or self._match_prefix_ambiguous_full_shape:
            return False
        readings = self._power_readings
        if len(readings) < 3:
            return False
        if float(readings[-1][1]) > float(self._config.anti_wrinkle_max_power):
            self._shape_clock_memo = None
            return False
        start = self._current_cycle_start
        memo = self._shape_clock_memo
        stop_w = float(self._config.stop_threshold_w)
        # Held only at the Stop Threshold it was read at: an options reload changes
        # it in place (PR #558 review).
        if (
            memo is not None and memo[0] == start and memo[3] == stop_w
            and timestamp < memo[1] + timedelta(seconds=ANTI_CREASE_PROGRAMME_END_EVAL_S)
        ):
            return memo[2]
        # A finished user pause is not the programme's quiet: cut out as in
        # `_anticrease_programme_event` (items 511/514), or a pause at 0 W then a
        # short stretch of drum work read as a quiet window mid-programme.
        spans = (
            sorted(self._user_pause_spans) if USER_PAUSE_EXCLUDED_FROM_GATES else []
        )
        src = self._cut_readings(spans) if spans else readings
        t0 = src[0][0]
        offsets = np.array([(ts - t0).total_seconds() for ts, _p in src], dtype=float)
        watts = np.array([float(p) for _ts, p in src], dtype=float)
        last = float(offsets[-1])
        ok = False
        if last >= ANTI_CREASE_PROGRAMME_END_QUIET_S and spin_rhythm.active_end_s(
            offsets, watts
        ) is None:
            median = spin_rhythm.tw_median(
                offsets, watts, last - ANTI_CREASE_PROGRAMME_END_QUIET_S, last
            )
            ok = median is not None and median <= ANTI_CREASE_PROGRAMME_END_QUIET_FACTOR * stop_w
        self._shape_clock_memo = (start, timestamp, ok, stop_w)
        if ok:
            self._logger.debug(
                "Anti-crease clock on a quiet trace: '%s' (expected %.0fs, elapsed %.0fs).",
                self._matched_profile, self._expected_duration, current_duration,
            )
        return ok

    def _anticrease_programme_event(
        self, timestamp: datetime, current_duration: float
    ) -> bool:
        """Whether the programme ended at least ``ANTI_CREASE_PROGRAMME_END_QUIET_S``
        ago and the run has been in its anti-crease tail since (audit 2026-11-03
        item 9): the event half of ``_anticrease_programme_ended``.

        Element 18 (``progress.anticrease_programme_tail``) is the matched
        profile's tail, 0.0 when only the device has the habit. Not before
        programme time reaches ``ANTI_CREASE_PROGRAMME_END_MIN_RATIO`` x that
        profile's programme (expected less its tail). The event itself is
        ``spin_rhythm.programme_end_quiet`` on the trace so far: the end closed on
        a sustained final spin, then a stretch at or under the Stop Threshold
        (time-weighted median) with nothing above ``anti_wrinkle_max_power``.

        The trace is read at most every ``ANTI_CREASE_PROGRAMME_END_EVAL_S``, and
        not again before a found end is ``..._QUIET_S`` old; a read's verdict holds
        until the next one (never past a reading above ``anti_wrinkle_max_power``).
        """
        tail = self._matched_programme_tail_s
        if tail is None or not self._anticrease_programme_end_armed():
            return False
        programme = self._expected_duration - tail
        if programme <= 0 or current_duration < programme * ANTI_CREASE_PROGRAMME_END_MIN_RATIO:
            return False
        readings = self._power_readings
        ceiling = float(self._config.anti_wrinkle_max_power)
        if readings and float(readings[-1][1]) > ceiling:
            # Activity again: a held positive verdict ends here, or the next low
            # reading inside its re-read interval returned it and held the gate
            # open (and match updates frozen) through a resumed wash.
            self._programme_end_memo = None
            return False
        if len(readings) < 8:
            return False
        start = self._current_cycle_start
        memo = self._programme_end_memo
        # Read at the current Stop Threshold only (PR #558 review): see the shape clock.
        # And at the current ceiling: a verdict read under a higher one may have
        # passed a reading the lowered ceiling rejects.
        if (
            memo is not None and memo[0] == start
            and memo[4] == float(self._config.stop_threshold_w) and memo[5] == ceiling
        ):
            _start, last_read, end_ts, ok, _stop, _ceiling = memo
            # An end found, its tail still short: read again when it can be long
            # enough. Otherwise every EVAL_S, and a positive read holds until then:
            # the 180 s window of `_is_anticrease_tail` passes or fails with the
            # phase of a sparse plug's readings, so a verdict held only at the read
            # instant finished 20 of the 98 Miele runs 0.2-12.3 min later (median
            # first-finish lag 6.62 -> 7.39 min). A reading above the ceiling has
            # already returned False above.
            due = (
                end_ts + timedelta(seconds=ANTI_CREASE_PROGRAMME_END_QUIET_S)
                if end_ts is not None and not ok
                else last_read + timedelta(seconds=ANTI_CREASE_PROGRAMME_END_EVAL_S)
            )
            if timestamp < due:
                return ok
        # A finished user pause is not the programme's quiet: it is cut out (later
        # readings moved back), or a pause just after the final spin read as the
        # quiet tail on the first reading after the resume, finalising before the
        # rinse and spin that followed and splitting the wash (end_gate_eval --loo
        # --all-formats --halt-at 0.8/0.9 --halt-min 10 --user-pause, washers and
        # washer-dryers: splits 23 -> 22 / 26 -> 24, early > 1 min 23 -> 22 /
        # 24 -> 22, 11 and 10 of 350 ends moved; unpaused runs read the same input).
        spans = (
            sorted(self._user_pause_spans) if USER_PAUSE_EXCLUDED_FROM_GATES else []
        )
        src = self._cut_readings(spans) if spans else readings
        t0 = src[0][0]
        stop = float(self._config.stop_threshold_w)
        offsets = [(ts - t0).total_seconds() for ts, _p in src]
        # #541: on a device whose stored tails pulse (element 19), read by a plug too
        # sparse to resolve a pulse, a quiet stretch without pulses may be a rinse
        # whose drum the plug cannot see: it waits for NO_PULSE_QUIET_S. On a dense
        # plug the drum would show, and an absent pulse is no evidence.
        pulsed = bool(self._matched_tail_evidence and self._matched_tail_evidence[0])
        sparse = pulsed and len(offsets) > 1 and float(np.mean(
            np.diff(np.asarray(offsets, dtype=float)) <= ANTI_CREASE_PROGRAMME_END_DENSE_INTERVAL_S
        )) < ANTI_CREASE_PROGRAMME_END_DENSE_SHARE
        found = spin_rhythm.programme_end_quiet(
            offsets,
            [float(p) for _ts, p in src],
            stop * ANTI_CREASE_PROGRAMME_END_QUIET_FACTOR,
            ceiling,
            ANTI_CREASE_PROGRAMME_END_SPIN_GAP_S,
            head_s=ANTI_CREASE_PROGRAMME_END_QUIET_S,
            head_w=stop * ANTI_CREASE_PROGRAMME_END_HEAD_FACTOR,
            pulse_spin_frac=ANTI_CREASE_PROGRAMME_END_PULSE_SPIN_FRAC,
            need_pulses=pulsed and sparse,
            no_pulse_quiet_s=ANTI_CREASE_PROGRAMME_END_NO_PULSE_QUIET_S,
        )
        end_ts = None
        if found is not None:
            # Back on the wall clock: each pause that began before it moves it later.
            off = (t0 - start).total_seconds() + found[0] if start is not None else found[0]
            shift = 0.0
            for at, length in spans:
                if off < at - shift:
                    break
                shift += length
            end_ts = (start or t0) + timedelta(seconds=off + shift)
        ok = found is not None and found[1] >= ANTI_CREASE_PROGRAMME_END_QUIET_S
        self._programme_end_memo = (start, timestamp, end_ts, ok, stop, ceiling)
        if not ok:
            return False
        self._logger.debug(
            "Programme end seen: '%s' ended at %.0fs, anti-crease tail for %.0fs "
            "(expected %.0fs incl. a %.0fs tail).",
            self._matched_profile, found[0], found[1], self._expected_duration, tail,
        )
        return True

    def _in_anticrease_freeze(self, timestamp: datetime) -> bool:
        """Whether match updates should be frozen (#296): the anti-crease gate is
        open AND the most recent reading is in the low-power regime (at or below
        ``anti_wrinkle_max_power``).

        Deliberately lighter than ``_is_anticrease_tail`` - it does NOT wait for the
        full ``ANTI_CREASE_CONFIRM_WINDOW_S``, so the confident pre-tail match is
        preserved from the instant the cycle crosses its expected duration in a
        low-power state, before the window accrues.  Without this a match that
        degrades to ambiguous within the first window's worth of tail would
        deadlock both the freeze and the finalise (both require an unambiguous
        match).  Self-correcting: a heating burst above ``anti_wrinkle_max_power``
        leaves the regime and re-arms matching.
        """
        if not self._power_readings:
            return False
        if float(self._power_readings[-1][1]) > float(
            self._config.anti_wrinkle_max_power
        ):
            return False
        return self._anticrease_gate_open(timestamp)

    def _is_anticrease_tail(self, timestamp: datetime) -> bool:
        """Whether a matched, past-expected cycle has settled into the anti-crease
        tumble tail (#296) - the trigger for the finalise into STATE_ANTI_WRINKLE.

        Miele-style "Knitterschutz": after the wash proper ends, the machine holds
        a constant baseline plus periodic sub-``anti_wrinkle_max_power`` tumble
        bursts (no heating) until the door is opened.  Because those bursts recur
        faster than off_delay they keep reviving the cycle out of ENDING, so the
        normal power-off path never finalises it and STATE_ANTI_WRINKLE - which is
        built to absorb the tail and split off the next wash - never engages.
        Recognising the tail lets us finalise into anti-wrinkle directly.

        Requires the core gate (``_anticrease_gate_open``) AND that the most recent
        >= ``ANTI_CREASE_CONFIRM_WINDOW_S`` of readings are ALL at or below
        ``anti_wrinkle_max_power`` (we are in the low-power tail, clear of the final
        spin and not mid-heating).  The expensive window scan runs only after the
        cheap gate passes, so normal cycles never pay for it.
        """
        if not self._anticrease_gate_open(timestamp):
            return False
        # Item 511: a stalled wash is halted, not in its tumble tail (the #296
        # bursts leave the stall band, so a real tail never shows as stalled). The
        # standby band's loose tier still bounds the plateau.
        if STALL_EXCLUDED_FROM_GATES and self._stall_active:
            return False
        # #399: only the finalise, never _anticrease_gate_open. A false block in the
        # shared gate would also kill the match freeze, and because the tumble bursts
        # recur faster than off_delay neither the fallback timeout nor
        # ENDING_HARD_FINALIZE could then close the cycle - that is the #296 hang.
        if self._anticrease_spin_pending(timestamp):
            return False
        # Item 741: which path opened the gate, asked once. Armed, the programme
        # end opened it; otherwise the clock (elapsed >= finalize ratio x expected).
        armed = self._anticrease_programme_end_armed()
        max_power = float(self._config.anti_wrinkle_max_power)
        # Walk the tail; readings are chronological so we can break once outside the
        # window (O(window), not O(n)).
        window: list[float] = []
        window_ts: list[datetime] = []
        oldest_in_window: datetime | None = None
        saw_older = False
        _ac_boundary_ts: datetime | None = None
        boundary_p = 0.0
        for ts, p in reversed(self._power_readings):
            if (timestamp - ts).total_seconds() <= ANTI_CREASE_CONFIRM_WINDOW_S:
                window.append(float(p))
                window_ts.append(ts)
                oldest_in_window = ts
            else:
                saw_older = True
                _ac_boundary_ts = ts  # boundary: last reading before the window
                boundary_p = float(p)
                break
        # The low-power tail must actually SPAN the window (data exists from before
        # it) and have enough points to judge - not just a couple of recent samples.
        # ``saw_older`` plus a coverage sanity and an adjacent-gap check
        # (``_window_has_outage_gap``) is robust to sample phase/granularity while
        # rejecting a dropout-sized hole (mirrors _standby_band_plateau).
        #
        # Item 607: the window has to show a whole tail, not a sample count. The
        # reading just before it is the level at its start (step-hold), so when that
        # one is under max_power as well the whole window is tail at any cadence.
        # The 90% coverage test alone never passed on a plug reporting every 37,
        # 40, 50 or 70-90 s (its oldest reading inside the window sat 140-160 s
        # back, under the 162 s bar), and the finalise waited for another path.
        # Only adds windows with more tail than the 90% test accepts; the gap
        # check below still rejects a hole between that reading and the window.
        boundary_in_tail = _ac_boundary_ts is not None and boundary_p <= max_power
        if (
            oldest_in_window is None
            or not saw_older
            or len(window) + int(boundary_in_tail) < 3
            or (
                not boundary_in_tail
                and (timestamp - oldest_in_window).total_seconds()
                < ANTI_CREASE_CONFIRM_WINDOW_S * 0.9
            )
            or self._window_has_outage_gap(
                [_ac_boundary_ts, *window_ts]
                if _ac_boundary_ts is not None
                else window_ts
            )
            # A recorded outage (the sensor unavailable, HA down) inside the window
            # is not rest: nothing was seen there, however short it was against the
            # gap bar (PR #558 review). Defers the finalise to one observed window.
            or self._sensor_outage_since is not None
            or any(
                hi > (_ac_boundary_ts or oldest_in_window) and lo < timestamp
                for lo, hi in self._unobserved_spans
            )
            # Nor is a user pause: the appliance was stopped, not resting between
            # tumbles. Defers the finalise to one window after the Resume (PR #558
            # review; end_gate_eval --user-pause: fewer early ends, no new split).
            or self._user_pause_in_window(_ac_boundary_ts or oldest_in_window)
        ):
            return False
        if max(window) > max_power:
            return False  # a heating / high-spin reading in the window - still washing
        if self._anticrease_rest_pending(
            timestamp, window_ts, window, _ac_boundary_ts, boundary_p,
            armed=armed, span=ANTI_CREASE_CONFIRM_WINDOW_S,
        ):
            return False
        return True

    def _user_pause_in_window(self, since: datetime) -> bool:
        """Whether a user pause, open or finished, reaches past ``since``."""
        if not USER_PAUSE_EXCLUDED_FROM_GATES:
            return False
        if self._user_paused:
            return True
        start = self._current_cycle_start
        if start is None:
            return False
        return any(
            start + timedelta(seconds=at + length) > since
            for at, length in self._user_pause_spans
        )

    def _anticrease_rest_pending(
        self,
        timestamp: datetime,
        window_ts: list[datetime],
        window: list[float],
        boundary_ts: datetime | None,
        boundary_p: float,
        *,
        armed: bool,
        span: float,
    ) -> bool:
        """Whether a run past its expected duration is still working, not in its
        anti-crease tail, so the finalise must wait (#514, item 741).

        After the last heating a dryer can turn its drum for many minutes without a
        pause (120-230 W on the corpus and the reporter's), then rest near standby
        between short tumbles until the door opens. Both stay under
        ``anti_wrinkle_max_power`` (same motor), so the 180 s window alone
        finalised inside the cool-down, and the rest of it then outlasted
        anti-wrinkle's burst length and opened a second cycle. What separates the
        two is the rest: the tail spends most of its time at its base, the
        cool-down almost none (a drum reversal a sparse plug catches is a single
        reading, which is why "any reading at rest" is not enough). So at least
        half the window (step-hold time-weighted median) must sit at or under the
        rest bar.

        Two paths, told apart by ``armed`` (``_anticrease_programme_end_armed``):

        * Programme end (``armed``, a washer or washer-dryer whose programmes end
          in a quiet tail): only a washer-dryer is tested (a washer's programme
          end already reads the tail's own rest), the bar is
          ``ANTI_CREASE_REST_FACTOR`` x the anti-wrinkle exit level
          (``max(DEFAULT_ANTI_WRINKLE_EXIT_POWER, stop_threshold_w)``, the bar the
          washer programme-end test applies) and the hold ends at
          ``ANTI_CREASE_REST_WAIT_MAX_RATIO`` x expected.
        * Clock (the finalise ratio opened the gate, no programme end seen): every
          anti-wrinkle type is tested, the bar is ``standby_near_stop_ceiling`` of
          the exit level (max(2 x, + 3 W), so a 3 W anti-crease base on a sub-watt
          Stop Threshold rests) and the hold ends at ``ENDING_HARD_FINALIZE_RATIO``
          x expected (item 741). There the 180 s window passed a washer's
          150-350 W rinse and spin, a washer-dryer's drying under a short wash
          match and a dryer's cool-down still running at 1.25 x on a strictly
          periodic plug (item 607 counts the reading before the window): 17-23 new
          early ends per replayed 37-120 s arm with anti-wrinkle forced on. Cost:
          a tail whose base sits above the bar, or a drum that never rests, now
          finalises at 2 x expected instead of 1.25 x (a dryer) or 180 s after the
          spin (a washer); no replayed real tail does.

        Delay-only and bounded like the #399 guard (programme time, item 511).
        ``span``: the window the finalise accepted, which the median is taken over.
        """
        if armed:
            if self._config.device_type not in ANTI_CREASE_REST_DEVICE_TYPES:
                return False
        elif self._config.device_type not in (
            DEVICE_TYPE_WASHING_MACHINE, DEVICE_TYPE_DRYER, DEVICE_TYPE_WASHER_DRYER,
        ):
            return False
        expected = self._expected_duration
        if expected <= 0:
            return False
        # Item 741: the clock path holds to ENDING_HARD_FINALIZE_RATIO (above).
        cap = ANTI_CREASE_REST_WAIT_MAX_RATIO if armed else ENDING_HARD_FINALIZE_RATIO
        if self._gate_elapsed_s(timestamp) >= expected * cap:
            return False
        exit_w = max(DEFAULT_ANTI_WRINKLE_EXIT_POWER, float(self._config.stop_threshold_w))
        rest_w = (
            ANTI_CREASE_REST_FACTOR * exit_w if armed else standby_near_stop_ceiling(exit_w)
        )
        t0 = timestamp - timedelta(seconds=span)
        ts_list = list(reversed(window_ts))
        p_list = list(reversed(window))
        if boundary_ts is not None:
            ts_list.insert(0, boundary_ts)
            p_list.insert(0, boundary_p)
        median = spin_rhythm.tw_median(
            np.asarray([(ts - t0).total_seconds() for ts in ts_list], dtype=float),
            np.asarray(p_list, dtype=float),
            0.0,
            span,
        )
        if median is None or median <= rest_w:
            return False
        if not self._anticrease_rest_wait_logged:
            self._anticrease_rest_wait_logged = True
            self._logger.debug(
                "Finalize held, no rest in the anti-crease window yet: '%s' "
                "median %.1fW over the last %.0fs, rest at or under %.1fW "
                "(elapsed %.0fs of %.0fs expected).",
                self._matched_profile, median, span, rest_w,
                self._gate_elapsed_s(timestamp), expected,
            )
        return True

    def _anticrease_spin_pending(self, timestamp: datetime) -> bool:
        """Whether the matched profile still owes this run a terminal high-power
        event - i.e. the anti-crease finalise must wait (#399).

        ``_is_anticrease_tail``'s two conditions both look backwards: past expected,
        and quiet for the confirm window. A programme whose final spin lands just
        past 0.98 x expected, after a long sub-``anti_wrinkle_max_power`` rinse
        stretch, satisfies both while the spin is still ahead - so the wash was
        finalised into anti-wrinkle and the spin opened a SECOND cycle record.

        The profile carries the missing information: where its own last high-power
        block sits and how long it runs. If that block is terminal (starts at or
        after ``ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC`` of the profile) and this run
        has not yet produced a comparable amount of high-power time at or after the
        same position, the spin is still ahead.

        Deliberately compares EVENTS, not clock positions: mapping the profile's
        last high sample onto elapsed time and clearing there delays the reported
        finalise by 16 s and then splits the wash anyway, because a run's spin can
        arrive hundreds of seconds later than the profile's (the same
        load-dependent duration spread behind #393).

        Delay-only and bounded: never blocks past
        ``ANTI_CREASE_SPIN_WAIT_MAX_RATIO`` x expected, and fails open on any
        missing input, so it cannot reproduce the #296 hang. The cap reads the
        gates' programme time (item 511).
        """
        block = self._matched_terminal_high
        if block is None:
            return False
        start_frac, block_seconds = block[0], block[1]
        if start_frac < ANTI_CREASE_TERMINAL_HIGH_MIN_FRAC:
            return False  # the profile's tail is genuinely low-power (#296 shape)
        expected = self._expected_duration
        start = self._current_cycle_start
        if expected <= 0 or start is None:
            return False
        current_duration = self._gate_elapsed_s(timestamp)
        if current_duration >= expected * ANTI_CREASE_SPIN_WAIT_MAX_RATIO:
            return False  # cap: waited long enough, let the finalise through
        needed = block_seconds * ANTI_CREASE_TERMINAL_MATCH_FRAC
        if needed <= 0:
            return False
        # Register item 196: scan from the block's ABSOLUTE offset on the profile's
        # own grid when the store supplied one (element 3). `start_frac` is measured
        # against the quiet-TRIMMED span - it has to be, or a capture's idle tail
        # disarms the terminal gate above - while `expected` is the profile's
        # avg_duration, which tracks the UNTRIMMED span. Their product is therefore a
        # systematically LATE offset, and a late offset means the run's own spin sits
        # BEFORE the scan window and is never counted, so the hold ran out the
        # ANTI_CREASE_SPIN_WAIT_MAX_RATIO cap instead of releasing on the event. Over
        # 36 real armed profile/cycle pairs the product recognised the spin 3 times
        # and the absolute offset 14, with zero cases in either where the credited
        # seconds exceeded the run's own terminal block (so no new premature-release
        # exposure). The fallback keeps a pre-196 payload - an old state snapshot, the
        # Playground, older callers - behaving exactly as before.
        offset_s = float(block[2]) if len(block) >= 3 else start_frac * expected
        # Element 4, when the store sent one, is the watts the block was measured
        # against. Count the live seconds above the SAME bar or the two halves
        # describe different things (register item 351).
        ceiling_w = float(block[3]) if len(block) >= 4 else None
        seen = self._high_power_seconds_since(offset_s, ceiling_w=ceiling_w)
        if seen >= needed:
            return False
        if not self._anticrease_spin_wait_logged:
            self._anticrease_spin_wait_logged = True
            self._logger.debug(
                "Finalize held, terminal high-power block still owed: '%s' ends "
                "with a %.0fs block above %.0fW at %.0f%% of its run (scanning "
                "from %.0fs); this cycle has %.0fs of it so far (elapsed %.0fs of "
                "%.0fs expected).",
                self._matched_profile,
                block_seconds,
                (
                    float(self._config.anti_wrinkle_max_power)
                    if ceiling_w is None
                    else ceiling_w
                ),
                start_frac * 100.0,
                offset_s,
                seen,
                current_duration,
                expected,
            )
        return True

    def _high_power_seconds_since(
        self, offset_s: float, ceiling_w: float | None = None
    ) -> float:
        """Seconds this cycle has spent above ``ceiling_w`` at or after ``offset_s``
        from its start (#399); ``anti_wrinkle_max_power`` when None.

        The caller supplies the ceiling so both halves of the comparison use one
        bar: the profile's block was measured against it too. The standby-band
        path passes a share of the cycle's own peak (register item 351), the
        anti-crease path passes nothing and keeps the dryer's tumble level.

        Walks the readings backwards and stops at the offset, so the scan is bounded
        by the tail of the trace rather than its whole length. Each reading covers
        the interval up to the following one, which matches how the profile's own
        block length is measured.

        Two corrections to that per-interval credit, both of which decide whether the
        guard releases:

        * An outage-sized interval is unobserved time, not high-power time. Counting
          it in full let a silent plug bank minutes of "spin" it never reported,
          satisfy ``seen >= needed`` and release the finalise before the real
          terminal spin - the #399 failure, reached by a different route. Same
          treatment (and the same p95-derived ceiling) the tail scan at
          ``_smart_term_tail_stats`` and the gap-free quiet tally already apply.
          Deliberately NOT ``_outage_threshold_s()``, which rebuilds a NumPy array
          from every reading; this runs on the per-reading anti-crease path.
        * When ``offset_s`` falls inside an interval, only the part after the offset
          counts. Breaking out of the loop dropped that remainder entirely, and the
          offset is ``start_frac * expected``, so a boundary reading is the norm
          rather than an edge case.
        """
        start = self._current_cycle_start
        if start is None or not self._power_readings:
            return 0.0
        if self._stall_spans or self._user_pause_spans:
            # The offset is on the profile's grid: programme time (items 511, 514).
            offset_s = self._wall_offset_s(offset_s)
        ceiling = (
            float(self._config.anti_wrinkle_max_power)
            if ceiling_w is None
            else float(ceiling_w)
        )
        max_gap = min(3600.0, max(60.0, 10.0 * self._prior_p95_dt))
        total = 0.0
        readings = self._power_readings
        for i in range(len(readings) - 1, -1, -1):
            ts, power = readings[i]
            elapsed = (ts - start).total_seconds()
            if i + 1 >= len(readings):
                continue  # last reading covers no interval yet
            next_elapsed = (readings[i + 1][0] - start).total_seconds()
            if next_elapsed <= offset_s:
                break  # this interval ends at or before the offset, as do all earlier ones
            interval = next_elapsed - elapsed
            if interval > max_gap:
                if elapsed < offset_s:
                    break
                continue  # unobserved time, not evidence of anything
            if float(power) > ceiling:
                # Credit only the portion at or after the offset.
                total += next_elapsed - max(elapsed, offset_s)
        return total

    def _anticrease_tail_floor(self, timestamp: datetime) -> float:
        """The anti-wrinkle tail floor (register item 393a): twice the lowest reading
        of the last ``ANTI_CREASE_CONFIRM_WINDOW_S``, never under the anti-wrinkle
        exit level. Read before ``_finish_cycle`` clears the readings."""
        return max(
            DEFAULT_ANTI_WRINKLE_EXIT_POWER,
            float(self._config.stop_threshold_w),
            2.0 * min(
                (
                    float(p)
                    for ts, p in self._power_readings
                    if (timestamp - ts).total_seconds() <= ANTI_CREASE_CONFIRM_WINDOW_S
                ),
                default=0.0,
            ),
        )

    def _maybe_finalize_anticrease_tail(self, timestamp: datetime) -> bool:
        """Finalise a cycle that has entered the anti-crease tail into
        STATE_ANTI_WRINKLE (#296).  Returns True if the cycle was finalised.

        Shared by the RUNNING / PAUSED / ENDING branches so the finalise fires no
        matter which state a burst left the detector in.  Uses Smart Termination
        (in ``ANTI_WRINKLE_ELIGIBLE_REASONS``) so ``_finish_cycle`` routes into
        STATE_ANTI_WRINKLE, which then absorbs the tail and splits off any next
        wash on its first heating burst above ``anti_wrinkle_max_power``.
        """
        if not self._is_anticrease_tail(timestamp):
            return False
        start_time = self._current_cycle_start or timestamp
        current_duration = (timestamp - start_time).total_seconds()
        # Audit 2026-11-03 item 9: opened by the programme-end event rather than
        # the tail-inclusive expected end; the rest of the tail is still ahead.
        at_programme_end = self._anticrease_programme_end_armed()
        self._logger.info(
            "Anti-crease finalize: matched '%s' %s (expected %.0fs, elapsed %.0fs), "
            "settled into the low-power tumble tail — finalizing into anti-wrinkle.",
            self._matched_profile,
            "at its programme end" if at_programme_end else "past expected",
            self._expected_duration,
            current_duration,
        )
        self._finish_cycle(
            timestamp,
            end_gate=EndGate.ANTICREASE_FINALISE,
            status="completed",
            termination_reason=TerminationReason.SMART,
            keep_tail=True,
            # Capped like the three sibling keep_tail finishes (#424). This path can
            # fire on a window of *watchdog* keepalives: a change-only plug that has
            # gone silent emits nothing, the injected 0 W readings satisfy the "all
            # at or below anti_wrinkle_max_power" window, and `timestamp` is then
            # the moment the watchdog noticed rather than the moment the appliance
            # stopped - post-cycle standby banked as cycle time, which feeds
            # avg_duration and self-amplifies.
            #
            # The tumble tail itself is never cut into, which is why this is safe
            # here: an anti-crease baseline sits ABOVE stop_threshold
            # (const.py:811-812, a ~2.5-3.2 W draw against a ~1.2 W threshold), so
            # every one of those readings refreshes `_last_active_time`, and for a
            # non-dishwasher `_keep_tail_cap` returns exactly that - the last
            # tumble. A real tail therefore loses only the trailing quiet gap
            # between its last reading and this finalize, which is time the
            # appliance drew nothing, and a tail of genuinely-0 W readings is
            # dropped at `_last_active_time`.
            #
            # NB: the cap is no longer `max(expected_end, _last_active_time)` and
            # so is NOT bounded below by the expected end - on a washer or dryer
            # the stored end can now land earlier than the matched profile's
            # expected duration. Shorten-only still holds; "never earlier than
            # expected_end" no longer does, and this paragraph used to claim it.
            tail_cap=self._keep_tail_cap(start_time),
        )
        # The tail floor (register item 393a) is set by _finish_cycle, capped at
        # anti_wrinkle_max_power (items 560, 753); writing it again here undid the cap.
        hold_until = timestamp + timedelta(seconds=ANTI_CREASE_PROGRAMME_END_HOLD_S)
        if self._state == STATE_ANTI_WRINKLE and at_programme_end:
            self._anticrease_tail_hold_until = hold_until
        elif at_programme_end and self._held_end_anti_wrinkle is not None:
            # Promoted after the end callback, the same hold (PR #558 review).
            self._held_end_anti_wrinkle = (self._held_end_anti_wrinkle[0], hold_until)
        return True

    def _is_terminal_drop(self) -> bool:
        """Whether the current low-power event is an anomalously-early hard drop.

        Mirrors ``_ml_end_confidence``: builds the offset-second trace from the
        current cycle's readings and asks the injected terminal-drop provider.
        Returns ``False`` when there is no provider, no cycle start, or the
        provider declines/raises (ML off / too little history / not anomalous),
        so the caller keeps the proven soak-bridging end-detection.
        """
        provider = self._terminal_drop_provider
        start = self._current_cycle_start
        if provider is None or start is None or not self._power_readings:
            return False
        # Throttle: reuse within the window, scoped to this cycle + expected_duration.
        now_ts = self._power_readings[-1][0]
        exp = float(self._expected_duration)
        cache = self._terminal_drop_cache
        if (
            cache is not None
            and cache[1] == exp
            and cache[2] == start
            and (now_ts - cache[0]).total_seconds() < ML_PROVIDER_THROTTLE_SECONDS
        ):
            return cache[3]
        points = [
            ((ts - start).total_seconds(), float(power))
            for ts, power in self._power_readings
        ]
        try:
            result = bool(provider(points, exp))
        except Exception:  # noqa: BLE001 - ML must never break detection
            result = False
        self._terminal_drop_cache = (now_ts, exp, start, result)
        return result

    def _should_defer_finish(self, duration: float) -> bool:
        """Check if we should defer termination based on expected duration."""
        # Check explicit verified pause override from manager
        if getattr(self, "_verified_pause", False):
            self._logger.debug("Deferring cycle finish: Verified pause active")
            return True

        # Dishwasher minimum-duration floor: even without a matched profile (e.g.
        # first cycle of a program, or the 5-min matcher hasn't fired yet) a
        # dishwasher cycle should never end before it has crossed the minimum
        # reasonable programme duration.  This prevents a dip during the fill or
        # early wash phase from being read as the end of a complete cycle.
        #
        # A MATCHED profile overrides the blanket constant with its own learned
        # length, because the constant is a stand-in for exactly the knowledge a
        # match supplies - as this comment's own "even without a matched profile"
        # says. Blanket, it is wrong for real hardware: the community catalogue
        # carries a 6.0 min Smeg "Delay- prewash", which a 30 min floor defers by
        # half an hour. The floor still applies unmatched, and a matched profile
        # can only ever LOWER it (`min`), never license a longer deferral - the
        # 39.4 min Electrolux "Rapido" already clears it and is unaffected.
        #
        # Gated on a TRUSTED match, not merely a present one. This floor is an
        # anti-premature-end guard, so the risk is the opposite way round from
        # the ENDING fallback gate (item 329, where a confidence check measured
        # as pure cost): getting this wrong ends a dishwasher during its fill or
        # early-wash dip and records the rest of the programme as a second
        # cycle, which is the expensive failure. A low-confidence match to a
        # short look-alike is exactly how that happens, so it does not get to
        # lower the bar; nor does an ambiguous one. (It also honoured the #364
        # prefix-fit flag until that was removed in 0.5.8.) No-op on the whole
        # corpus either way - every corpus dishwasher profile is over 90 minutes.
        _dw_floor = DISHWASHER_MIN_CYCLE_DURATION_S
        if (
            self._matched_profile
            and self._expected_duration > 0
            and self._last_match_confidence >= self._config.match_confidence_threshold
            and not self._match_ambiguous
        ):
            _dw_floor = min(_dw_floor, float(self._expected_duration))
        if self._config.device_type == "dishwasher" and duration < _dw_floor:
            self._logger.debug(
                "Deferring dishwasher cycle end: elapsed %.0fs < minimum %.0fs",
                duration,
                _dw_floor,
            )
            return True

        if not self._matched_profile or self._expected_duration <= 0:
            return False

        # Safety: Don't defer forever
        if duration > (self._expected_duration + DEFAULT_MAX_DEFERRAL_SECONDS):
            self._logger.warning(
                "Deferral limit exceeded (%.0fs > expected %.0f + %s), allowing finish",
                duration,
                self._expected_duration,
                DEFAULT_MAX_DEFERRAL_SECONDS,
            )
            return False

        # Opt-in ML end-guard (asymmetric anti-premature-stop, bounded). If the
        # cycle-end model judges this low-power event to be more likely a pause
        # than the true end, defer the normal completion - but only for a bounded
        # extra window, so a wrong model can delay, never hang, the cycle. As the
        # low-power run lengthens the model's confidence rises, so a genuine end
        # is released once the model agrees or the cap is reached.
        if (
            self._end_confidence_provider is not None
            and self._last_match_confidence >= DEFAULT_DEFER_FINISH_CONFIDENCE
        ):
            confidence = self._ml_end_confidence()
            if confidence is not None and confidence < ML_END_GUARD_MIN_CONFIDENCE:
                if self._ml_defer_start_duration is None:
                    self._ml_defer_start_duration = duration
                if (duration - self._ml_defer_start_duration) < ML_END_GUARD_MAX_DEFER_SECONDS:
                    self._logger.debug(
                        "Deferring cycle finish: ML end-guard (P(true end)=%.2f < %.2f)",
                        confidence,
                        ML_END_GUARD_MIN_CONFIDENCE,
                    )
                    return True
            elif confidence is not None:
                # Model is confident this is the true end -> stop ML-deferring.
                self._ml_defer_start_duration = None

        # Dishwasher passive drying protection:
        # Dishwashers can have 2+ hour passive drying phases at near-0W.  A terminal
        # drain spike that fires early in the ENDING state (e.g. at 120 min of a
        # 233-min ECO cycle) resets _time_below_threshold, and the subsequent 60-min
        # silence timeout would otherwise end the cycle at ~180 min - well before the
        # real finish.  Defer until the cycle reaches the late-phase threshold (the
        # same one used by the end-spike arm gate, so both move together) so that
        # smart termination can catch the true end (~99% of expected) instead.
        # Confidence may be low this early, so the normal confidence gate is
        # bypassed here for a committed program; an uncommitted guess needs the
        # match threshold (register item 722). The detector holds the matcher's
        # per-check best guess whether or not the caller committed it: ungated, a
        # 6.7 min Rinse guessed at similarity 0.22 to be a 178 min Eco was held to
        # 85% of the Eco (~96 min late), and the pump-out wait below then to its end
        # + 30 min. Commit alone cut a real, not yet committed Eco held at 0.658 (an
        # early end 42 min before its programme end and a split, end_gate_eval).
        # The commit counts only for the program it names (or a group sibling of
        # it): a committed Quick does not vouch for a tail guess of Eco (item 723).
        # No ambiguity test, unlike the floor above: dropping this hold is the risky
        # direction, and an Eco torn between two long variants still needs it.
        dw_hold = (
            self._config.device_type == "dishwasher"
            and self._matched_profile
            and self._expected_duration > 0
            and (
                self._commit_backs_guess()
                or self._last_match_confidence >= self._config.match_confidence_threshold
            )
        )
        if (
            dw_hold
            and duration
            < (self._expected_duration * DISHWASHER_END_SPIKE_MIN_PROGRESS)
        ):
            self._logger.debug(
                "Deferring cycle finish: dishwasher drying phase protection "
                "(%.0fs < %.0f%% of expected %.0fs, profile: %s, conf %.2f)",
                duration,
                DISHWASHER_END_SPIKE_MIN_PROGRESS * 100,
                self._expected_duration,
                self._matched_profile,
                self._last_match_confidence,
            )
            return True

        # Issue #43: dishwasher end-spike wait protection.  Once past the 85%
        # passive-drying gate above, we still keep the cycle deferred until
        # the real end-of-cycle pump-out fires (sets _end_spike_seen=True via
        # the 85% progress gate in STATE_ENDING) or we cross the
        # smart-termination wait window (expected + 30 min) - whichever comes
        # first.  Shares DISHWASHER_END_SPIKE_WAIT_SECONDS with Smart
        # Termination's wait branch so the two paths release the cycle at the
        # same instant.  Beyond the wait window, Smart Termination's
        # past_wait_period kicks in and finalises; below it, the fallback
        # timeout's energy gate is the safety net for cycles whose pump-out
        # never arrives.
        # Mirrors the STATE_ENDING pump-out wait so both paths release together
        # (that one needs a confident match past 99% of expected; this one also the
        # item-722 gate above).
        # Keep deferring while we are still inside the wait window, UNLESS the cycle
        # has already reached its expected duration and has since been sustained-quiet
        # for DISHWASHER_END_SPIKE_QUIET_RELEASE_SECONDS - in which case any terminal
        # pump-out has already happened, so a cycle that finished slightly short of the
        # profile's (drifted-up) average is released here instead of hanging to
        # expected + 30 min.  The ``duration >= expected`` gate keeps a long
        # passive-drying phase that still precedes a late pump-out deferred.
        quiet_released = (
            duration >= self._expected_duration
            and self._time_below_threshold_gapfree
            >= self._dishwasher_quiet_release_s()
        )
        if (
            dw_hold
            and not self._end_spike_seen
            and duration
            < (self._expected_duration + self._dishwasher_end_spike_wait_s())
            and not quiet_released
        ):
            # Report the gap-free tally: that is what `quiet_released` above reads,
            # and after a telemetry outage the two diverge - logging the plain one
            # would show quiet time that played no part in the decision.
            self._logger.debug(
                "Deferring cycle finish: dishwasher waiting for end-of-cycle "
                "pump-out (%.0fs < expected %.0fs + %.0fs wait, observed quiet "
                "%.0fs of %.0fs needed, profile: %s)",
                duration,
                self._expected_duration,
                self._dishwasher_end_spike_wait_s(),
                self._time_below_threshold_gapfree,
                self._dishwasher_quiet_release_s(),
                self._matched_profile,
            )
            return True

        # If matched profile, enforce min duration ratio
        ratio = self._config.min_duration_ratio

        # --- STRICTER DEFERRAL ---
        # If we are NOT in a verified pause, but power has been low for a long time (ENDING state),
        # we only defer if we are VERY confident this profile is correct.
        # This prevents hanging on too-long profiles that matched early but are now diverging.
        if self._last_match_confidence < DEFAULT_DEFER_FINISH_CONFIDENCE:
            self._logger.debug(
                "Not deferring finish: confidence %.2f too low for unverified pause (profile: %s)",
                self._last_match_confidence,
                self._matched_profile,
            )
            return False

        # Primary check: Is duration significantly below expectation? (Audit item
        # 2: this run's own expectation where its nearest members put it shorter.)
        _defer_expected = self._gate_expected_s("defer")
        if duration < (_defer_expected * ratio):
            self._logger.debug(
                "Deferring cycle finish: duration %.0fs < %.0f%% of expected %.0fs (profile: %s, confidence %.2f)",
                duration,
                ratio * 100,
                _defer_expected,
                self._matched_profile,
                self._last_match_confidence,
            )
            return True

        # (A "ratio to 1 + profile_duration_tolerance" window used to follow, but both
        # of its branches returned False - the tolerance changed nothing here.)
        return False

    def _fallback_shortening_bar(
        self, expected: float, ambiguous: bool, longest: float
    ) -> float | None:
        """Elapsed seconds from which the ENDING fallback shortens, None when blocked.

        The item 306/330/355 bar for a match with these values: ``expected`` at the
        device's late ratio, or, while the match is ambiguous, the longest candidate
        at the plain ``END_GATE_LATE_RATIO`` when that is longer, and blocked when
        there are no candidate durations to compare (see the gate in
        ``process_reading``). Shared by that gate and
        :meth:`ambiguous_ending_match_defers`, so the two cannot disagree.
        """
        bar = float(expected)
        raised = False
        if ambiguous:
            if longest > bar:
                bar = float(longest)
                raised = True
            elif longest <= 0.0:
                return None
        ratio = (
            END_GATE_LATE_RATIO
            if raised
            else resolve_end_gate_late_ratio(self._config.device_type)
        )
        return ratio * bar

    def _ending_wait_left_s(
        self, expected: float, ambiguous: bool, longest: float, confidence: float, cat: Any,
        ext: Any = None, late_expected: float | None = None,
        defer_expected: float | None = None,
    ) -> float:
        """Seconds until the ENDING fallback would finish under continued quiet, for
        a match with these values (register item 469b).

        The fallback gate in ``process_reading``, run forward: the hazard wait
        before the shortening bar, the shorter of it and the late wait after it,
        then
        ``_should_defer_finish``'s duration floor, which needs the confidence. The
        energy gate and Smart Termination are left out: neither depends on which
        programme is matched in a way an ambiguous tick changes, except that the
        ambiguity blocks Smart Termination (see the caller).
        """
        now = self._power_readings[-1][0]
        elapsed = self._gate_elapsed_s(now)  # the gate's own clock (item 511)
        quiet = float(self._time_below_threshold)
        hazard = self._hazard_wait_for(
            now, max(self._config.off_delay, self._config.min_off_gap), cat, expected, ambiguous,
            ext,
        )
        left = max(0.0, hazard - quiet)
        bar = self._fallback_shortening_bar(
            expected if late_expected is None else late_expected, ambiguous, longest
        )
        if bar is not None and elapsed + left >= bar:
            short = min(hazard, max(
                self._config.off_delay,
                min(self._config.min_off_gap, END_GATE_LATE_SECONDS),
            ))
            left = max(0.0, short - quiet, bar - elapsed)
        if confidence >= DEFAULT_DEFER_FINISH_CONFIDENCE:
            floor = expected if defer_expected is None else defer_expected
            left = max(left, floor * float(self._config.min_duration_ratio) - elapsed)
        return left

    def ambiguous_ending_match_defers(
        self, expected: Any, confidence: Any, longest: Any, catalogue: Any = None,
        hazard_catalogue: Any = None, *, profile_name: str | None = None,
    ) -> bool:
        """Would an AMBIGUOUS match with these values make this ENDING wait longer?

        Register item 469(b). A tick in ENDING matches a trace that ends in its idle
        tail, which reads as the prefix of a longer programme pausing, so its top-1
        drifts longer and ties with its runner-up. Applied as is, a shorter match
        interval (what "Apply all" suggests) let such a tick defer the end: 01KXGA3C
        62f39dfc34f4, a 29 min wool wash, waited 23.2 min instead of 6.7 min at an
        87 s interval. ``update_match`` refuses such a match when this says the
        fallback would finish later with it (:meth:`_ending_wait_left_s` for both),
        or as late when the current match is clear (only the ambiguous one blocks
        Smart Termination). Not "a longer programme": the shortening bar is not
        monotone in the expected duration. A match to the LONGEST candidate does
        not raise it, so it can end sooner than a shorter ambiguous one whose bar
        the longest raised (01KBWSV8 1dbc19ccba79 / daea1437efcc: 6.7 min applied,
        23-25 min held), and a shorter one can raise it (01KXGA3C 9c2624675652).
        A dishwasher's drying and pump-out waits follow the expected duration
        alone, so there a longer one is refused outright.

        False outside ENDING or without a matched programme: nothing to keep.
        ``profile_name`` (the incoming match's) only lets ``catalogue`` reuse
        its sanitised form (`_sanitized_match_catalogue`).
        """
        if (
            self._state != STATE_ENDING
            or not self._matched_profile
            or self._expected_duration <= 0
            or self._current_cycle_start is None
            or not self._power_readings
        ):
            return False
        try:
            new_expected = float(expected)
            new_confidence = float(confidence or 0.0)
            new_longest = float(longest or 0.0)
        except (TypeError, ValueError, OverflowError):
            return True
        if not (math.isfinite(new_expected) and new_expected > 0):
            return True  # would unmatch the cycle: the unshortened fallback
        if (
            self._config.device_type == DEVICE_TYPE_DISHWASHER
            and new_expected > self._expected_duration
        ):
            return True
        new_left = self._ending_wait_left_s(
            new_expected, True, new_longest, new_confidence,
            self._sanitized_match_catalogue(catalogue, profile_name), hazard_catalogue,
        )
        old_left = self._ending_wait_left_s(
            self._expected_duration, self._match_ambiguous,
            self._longest_candidate_duration, self._last_match_confidence,
            self._matched_pause_catalogue, self._matched_hazard,
            late_expected=self._gate_expected_s("late"),
            defer_expected=self._gate_expected_s("defer"),
        )
        if new_left > old_left + 1.0:
            return True
        return not self._match_ambiguous and new_left >= old_left - 1.0

    def _dishwasher_quiet_release_s(self) -> float:
        """Sustained quiet past expected that releases the pump-out wait (#379).

        The configured value - raised to DISHWASHER_QUIET_RELEASE_TERMINAL_MARGIN x
        the matched profile's measured quiet before its terminal event while this
        run has NOT yet been through that quiet (register item 392). The release
        exists for a pump-out that already happened or never comes; a run still
        short of the quiet its programme always has before the pump-out has not
        reached that point. A run that has been through it - #424's Beko and the
        Hatton ECO, whose element-11 event sits mid-cycle - keeps the configured
        value (or the item-465 floor below). Lengthen-only; the 30 min spike wait
        still bounds the whole wait.

        Also never shorter than the same margin x the longest below-stop pause
        the profile's traced evidence ever came back from (element 14, register
        item 465), whether or not the run has been through its terminal quiet.
        Element 11 is a MEDIAN over the profile's last events, and a cycle closed
        before its pump-out contributes the wrong event: on 01KGM619's Eco half
        the stored cycles end on their last heating block (100-160 s gap), the
        rest on a pump-out 4840-4860 s after it, so the median lands at 2500 s,
        a quiet no cycle has. 1.1 x that released 6 of 6 pump-out cycles 6-11 min
        before their pump-out, and each stored ~8.1k s instead of ~11.1k s, which
        drags `avg_duration`, and with it the next release, earlier. A pause the
        programme has resumed from says "activity can still follow a quiet this
        long" directly. No position filter: the release is only asked past the
        expected end, and the catalogue's fractions are of each cycle's own span,
        which is longer than `expected` on exactly the cycles that kept their
        pump-out. Lengthen-only, bounded by the same spike wait.
        """
        base = max(
            float(self._config.dishwasher_end_spike_quiet_release),
            self._resumed_pause_release_s(),
        )
        quiet = self._matched_terminal_quiet_s
        if not (self._matched_profile and quiet) or not self._power_readings:
            return base
        now = self._power_readings[-1][0]
        if self._spike_follows_terminal_quiet(now, latest=True):
            return base
        return max(base, DISHWASHER_QUIET_RELEASE_TERMINAL_MARGIN * float(quiet))

    def _resumed_pause_release_s(self) -> float:
        """Margin x the longest pause the matched profile resumed from, else 0.

        Read from the hazard gate's catalogue (element 14) with its evidence bar
        (END_GATE_HAZARD_MIN_CYCLES traced cycles). See
        :meth:`_dishwasher_quiet_release_s` (register item 465).
        """
        cat = self._matched_pause_catalogue
        if (
            cat is None
            or cat[0] < END_GATE_HAZARD_MIN_CYCLES
            or not cat[1]
            or not self._matched_profile
        ):
            return 0.0
        return DISHWASHER_QUIET_RELEASE_TERMINAL_MARGIN * max(d for _f, d in cat[1])

    def _is_terminal_blip(self, timestamp: datetime, power: float) -> bool:
        """A reading over the Stop Threshold that stands out of a long quiet (#531).

        The Bauknecht in #531 dries 53 min at 3.3 W (its own standby level, under a
        4.5 W Stop Threshold) and beeps at 6.3 W at the real end, 0.3% of its 1.97 kW
        peak, so the peak-fraction floor never counted it and every run waited the
        whole spike window past it. After at least ``TERMINAL_BLIP_QUIET_MIN_S`` of
        readings under the threshold, ``TERMINAL_BLIP_RATIO`` x their median and
        ``TERMINAL_BLIP_MIN_W`` more is the terminal event too. Asked only for a
        reading that already clears the threshold, so it walks the quiet rarely.

        Only on a matched run (the progress gate then holds it to the programme's
        end; unmatched, the end spike also shortens the wait to 30 min, which a
        drying blip must not do), and only after observed quiet: the gap-free
        quiet this reading ended (``_time_below_threshold_gapfree`` before it was
        reset, which an outage or an unobserved keepalive already resets) must
        reach ``TERMINAL_BLIP_QUIET_MIN_S`` (PR #529 review). The readings give
        the quiet's level.
        """
        if not self._matched_profile or float(self._expected_duration or 0.0) <= 0:
            return False
        if self._gapfree_before_high < TERMINAL_BLIP_QUIET_MIN_S:
            return False
        stop = float(self._config.stop_threshold_w)
        quiet: list[float] = []
        quiet_start: datetime | None = None
        # The level of the stretch that qualified: no further back than the
        # gap-free tally reaches. The tally restarts at every quiet step it does
        # not count as observed (an outage-sized sensor step, an unread
        # keepalive, recorded unobserved time), so older readings across one
        # never set the level (PR #529 review). That is its record of which steps
        # were observed: a keepalive that read the sensor is one whatever its
        # length, so the walk takes no cadence ceiling of its own there (a 106 s
        # keepalive step on a 10 s plug left 10 s of quiet, PR #529 review).
        since = timestamp - timedelta(seconds=self._gapfree_before_high + 0.001)
        # The step this reading closes is the one the tally does not restart at
        # (it is kept out of the quiet instead): a sensor step the cadence calls
        # an outage is no quiet right before the blip.
        outage_ceiling = min(3600.0, max(60.0, 10.0 * self._prior_p95_dt))
        for ts, pw in reversed(self._power_readings):
            if ts >= timestamp:
                continue
            if ts < since or float(pw) >= stop:
                break
            if quiet_start is None and (timestamp - ts).total_seconds() > outage_ceiling:
                break
            quiet.append(float(pw))
            quiet_start = ts
        if quiet_start is None or (timestamp - quiet_start).total_seconds() < TERMINAL_BLIP_QUIET_MIN_S:
            return False
        level = float(np.median(quiet))
        return power >= max(TERMINAL_BLIP_RATIO * level, level + TERMINAL_BLIP_MIN_W)

    def _spike_follows_terminal_quiet(
        self, timestamp: datetime, *, latest: bool = False
    ) -> bool:
        """May this ENDING spike be the dishwasher's terminal pump-out? (item 392)

        True unless the matched profile's quiet before its terminal event has been
        measured (element 11) and this run has not yet been through it - asked
        with the same `terminal_quiet_seen` the keep-tail cap and the banked-tail
        repair use. On the corpus's "65° full" (934 s measured, 17/17 cycles) a
        24 W fan blip 211 s after the last heating armed the end at 85% of
        expected, and Smart Termination closed the cycle 12 min before the real
        pump-out. Only ever withholds the arm, so it can delay an end, never
        bring one forward; every other device type, and an unmeasured profile,
        is unaffected.
        """
        quiet = self._matched_terminal_quiet_s
        start = self._current_cycle_start
        if (
            self._config.device_type != DEVICE_TYPE_DISHWASHER
            or not self._matched_profile
            or not quiet
            or start is None
            or not self._power_readings
        ):
            return True
        # Memoised per reading: the release asks this on every ENDING reading past
        # the expected end, and the answer only changes when a reading arrives.
        key = (len(self._power_readings), timestamp, latest)
        hit = self._terminal_quiet_memo
        if hit is not None and hit[0] == key:
            return hit[1]
        pts = [((ts - start).total_seconds(), float(pw)) for ts, pw in self._power_readings]
        last_off = (timestamp - start).total_seconds()
        if latest:
            # "Has the run been through it by now?": measured from the last
            # activity, not from a spike that has not happened.
            last_active = self._last_active_time
            if last_active is None:
                return True
            last_off = (last_active - start).total_seconds()
        seen = terminal_quiet_seen(
            pts,
            last_off,
            self._config.stop_threshold_w,
            float(quiet),
            TERMINAL_EVENT_PEAK_FRAC,
        )
        self._terminal_quiet_memo = (key, seen)
        return seen

    def _dishwasher_end_spike_wait_s(self) -> float:
        """Grace past the expected end while waiting for the terminal pump-out.

        Capped at the programme's OWN expected length - the same ``min()`` shape
        register item 331 gave ``DISHWASHER_MIN_CYCLE_DURATION_S``, for the same
        reason. A flat 1800 s is 20% of a 150 min ECO cycle but **five times** a
        6 min Smeg "Delay- prewash", and the community catalogue carries exactly
        that programme. Asymmetric: the cap can only ever SHORTEN the wait, never
        extend it, so no cycle waits longer than it does today.

        A no-op across the maintainer's corpus, where every dishwasher profile is
        >90 min and the cap therefore never binds (register item 357). Unmatched
        cycles keep the flat constant: with no expected duration there is nothing
        to be proportional to.
        """
        expected = float(self._expected_duration or 0.0)
        if expected <= 0:
            return DISHWASHER_END_SPIKE_WAIT_SECONDS
        return min(DISHWASHER_END_SPIKE_WAIT_SECONDS, expected)

    def _ending_hard_finalize_quiet_s(self) -> float:
        """Continuous sub-threshold span the ENDING backstop requires.

        Same cap, same reason: 600 s of required quiet is a third of a 30 min
        programme and longer than a 6 min one, which would disarm the backstop
        entirely on a short programme - the opposite of what a safety net is for.
        The ``off_delay`` / ``min_off_gap`` floor is applied by the caller and is
        unaffected.
        """
        expected = float(self._expected_duration or 0.0)
        if expected <= 0:
            return ENDING_HARD_FINALIZE_MIN_QUIET_S
        return min(ENDING_HARD_FINALIZE_MIN_QUIET_S, expected)

    def _keep_tail_cap(self, start_time: datetime) -> datetime | None:
        """Latest end time a *kept* tail may claim (#424).

        The paths that keep their tail do so because the tail can be real cycle
        time: a dishwasher's near-0 W passive drying phase sits between the last
        drain spike and the actual end of the programme (issue #43), so snapping
        back to ``_last_active_time`` would store a falsely short cycle. But they
        fire on accumulated quiet time, and on a publish-on-change plug that wait
        is minutes of *post-appliance* standby - which stamping ``timestamp`` as
        the end time banked as cycle time.

        Measured on the #424 reporter's dishwasher: every cycle that ended via
        `timeout` stored a 0-29 s tail (237-239 min, matching the appliance), and
        every cycle that ended via `smart` stored a 96-1239 s tail (240-260 min),
        with ``_last_active_time`` unchanged across the whole history - only the
        termination path differed. It also self-amplifies, because the inflated
        duration feeds ``avg_duration``, which raises ``expected_duration``,
        which delays the next Smart Termination further (the second reporter's
        profile had already drifted 63 -> 70.5 min).

        The cap used to be the matched profile's **expected end**. That is the
        mean of these same stored durations, so it moved with the thing it was
        bounding: a banked tail raised ``avg_duration``, the higher average
        allowed a longer tail, and the reported end drifted later every run.
        Measured over 375 cycles from 16 devices, smart-terminated cycles banked a
        median **12.6 min** of post-appliance time (washing machines **22.7 min**,
        p90 40.4 min) against ~0 min for every other termination path, and the
        profiles carried a mean **+5.3%** duration inflation as a result - on the
        #427 reporter's washer, +20.2 min on a 108 min programme, which is also
        why their ETA read 131 min for a ~105 min wash.

        So anchor on the last real activity instead. Where a passive phase can
        legitimately follow it, allow only what this programme has been
        **measured** to do (``profile_terminal_quiet_seconds``, element 11) - a
        statistic taken from the traces, not from the stored durations, so it
        cannot be inflated by the tail it bounds, and gated on having been seen
        repeatedly rather than once.

        **Only a dishwasher has a passive terminal phase.** Every other type ends
        on activity - a washer's spin, a dryer's drum - which ``_last_active_time``
        already marks, so there is nothing legitimate to bank after it. That is
        not a new assumption: the fallback-timeout path beside this one has always
        read ``keep_tail = device_type == "dishwasher"``. Smart Termination was
        the one path that kept a tail for every type, which is exactly where the
        22.7 min washing-machine median came from.

        Within the dishwasher case, two sub-cases, and the difference matters:

        * the run produced its terminal pump-out (``_end_spike_seen``).
          ``_last_active_time`` already sits on it, so that IS the end.
        * it did not, so the programme ended in its passive drying phase. Allow up
          to the profile's measured quiet span past the last activity.

        Falls back to the old expected-end cap when that span has not been
        measured, rather than truncating a drying phase on no evidence - the
        measured corpus shows the pump-out missing in a substantial minority of
        runs on some machines, and in those runs the drying IS the tail. Still
        asymmetric and shorten-only; still None for an unmatched cycle.
        """
        if self._expected_duration <= 0:
            return None
        expected_end = start_time + timedelta(seconds=self._expected_duration)
        last_active = self._last_active_time
        if last_active is None:
            return expected_end
        if self._config.device_type != DEVICE_TYPE_DISHWASHER:
            return last_active
        cap = self._dishwasher_tail_cap(start_time, expected_end, last_active)
        # Never before the length the user has vouched for (register item 384),
        # the floor `ProfileStore.async_repair_banked_tails` applies, so live and
        # the repair store the same duration. Element 11 is measured from the
        # profile's own traces, and on a machine that dries silently AFTER its
        # last activity it reads the pre-drying pause instead: the Hatton ECO
        # export stores 230-235 min (one corrected to 234), and without this the
        # cap snapped three of its four cycles to their last activity at ~120 min.
        # Lengthen-only, and only for a run that has itself lasted that long: a
        # cancelled or short run never reaches the floor, and lifting its cap
        # would bank its whole post-appliance wait (#424). Same outcome as the
        # repair, which never lengthens a cycle.
        trusted = self._matched_trusted_min_s
        if trusted and self._power_readings:
            floor = start_time + timedelta(seconds=TRUSTED_LENGTH_FLOOR_FRAC * trusted)
            if cap < floor <= self._power_readings[-1][0]:
                return floor
        return cap

    def _terminal_spike_seen(self) -> bool:
        """An end spike late enough to be the terminal pump-out: from 90% of the
        expected length (see :meth:`_dishwasher_tail_cap`). Finish reads the same
        test (PR #558 review): an 87% drain can be the pre-rinse one. No expected
        length (unmatched), no test: any drain passed 90% of 0."""
        return (
            self._expected_duration > 0
            and bool(getattr(self, "_end_spike_seen", False))
            and getattr(self, "_end_spike_duration", 0.0) >= self._expected_duration * 0.90
        )

    def _dishwasher_tail_cap(
        self, start_time: datetime, expected_end: datetime, last_active: datetime
    ) -> datetime:
        """The dishwasher half of :meth:`_keep_tail_cap`, before the trusted floor."""
        # Only a spike LATE enough to be the terminal pump-out licenses snapping
        # the stored end back to the last activity. `_end_spike_seen` is set from
        # DISHWASHER_END_SPIKE_MIN_PROGRESS (0.85), but this file does not treat
        # every such spike as terminal: `_resolve_smart_ratio` relaxes its gate
        # only at `>= expected * 0.90`, because below that the spike can be the
        # pre-final-rinse drain with a passive Dry phase still to come. Capping
        # at `last_active` for an 87% drain cuts that drying off, which lowers
        # `avg_duration`, which makes the NEXT Smart Termination fire earlier -
        # the error compounds in the direction that splits cycles. Same 0.90
        # test here, so a pre-rinse drain falls through to the measured quiet
        # span or the expected-end fallback below.
        if self._terminal_spike_seen():
            return last_active
        quiet = self._matched_terminal_quiet_s
        if quiet is None:
            return max(expected_end, last_active)
        # ...and if the drying ALREADY happened, adding the allowance on top
        # counts the same quiet twice. The 0.90 test above only catches a spike
        # late enough to be unambiguously terminal; a pump-out at 85-90% of
        # expected falls through it, and on a machine that dries BEFORE its final
        # drain that banks a second drying period into the stored duration, which
        # feeds `avg_duration` - the exact drift item 297 exists to remove.
        # `ProfileStore.async_repair_banked_tails` has always asked the trace this
        # question; this path did not, so the same cycle got one duration live and
        # another when the repair re-judged it. Same helper, same 0.5 bar, so the
        # two cannot drift again (register item 347).
        #
        # And it has to ask at the threshold the allowance was MEASURED at (#424):
        # see `terminal_quiet_seen` for the Beko that banked 10 min on every cycle
        # because this test ran at the stop threshold while the statistic it
        # guards is taken at a fraction of the cycle's peak.
        if self._current_cycle_start is not None and self._power_readings:
            _start = self._current_cycle_start
            _pts = [
                ((ts - _start).total_seconds(), float(pw))
                for ts, pw in self._power_readings
            ]
            _last_off = (last_active - _start).total_seconds()
            if terminal_quiet_seen(
                _pts,
                _last_off,
                self._config.stop_threshold_w,
                float(quiet),
                TERMINAL_EVENT_PEAK_FRAC,
            ):
                # ...at the terminal event, which may sit below the stop
                # threshold and so after `last_active` (register item 384).
                return _start + timedelta(
                    seconds=terminal_event_end(_pts, _last_off, TERMINAL_EVENT_PEAK_FRAC)
                )
        return last_active + timedelta(seconds=min(quiet, TERMINAL_QUIET_CAP_S))

    def _finish_cycle(
        self,
        timestamp: datetime,
        status: str = "completed",
        termination_reason: str = TerminationReason.TIMEOUT,
        keep_tail: bool = False,
        tail_cap: datetime | None = None,
        duration_capped: bool = False,
        flat_power_w: float | None = None,
        standby_band_w: float | None = None,
        loose_plateau_w: float | None = None,
        *,
        end_gate: EndGate,
        drawing: bool = False,
    ) -> None:
        """Finalize cycle.

        Args:
            timestamp: Time of completion
            status: Cycle status string
            termination_reason: Reason for termination
            end_gate: The end path that closed it (register item 753), stored as
                ``end_gate`` and logged. Required, so no end path goes unnamed.
            keep_tail: If True, use current timestamp as end time and preserve
                       trailing zero readings (e.g. Smart Termination).
                       If False (default), snap back to last active time and trim
                       trailing zeros (e.g. Timeout).
            tail_cap: Latest end time a kept tail may claim. Ignored when
                      ``keep_tail`` is False or when it is not earlier than
                      ``timestamp``; readings past it are dropped so the stored
                      trace and the stored duration stay consistent.
        """

        self._last_filed_status = None
        # Capture data before reset
        readings = self._power_readings
        # Finish counted a report the sampling throttle dropped as activity, so the
        # stored end is never before it, and that report is in the trace at its
        # power (PR #558 review). Kept through the trailing trim, which drops a
        # reading AT Stop. A kept tail (a dishwasher's drying allowance) that
        # already reaches past it keeps its end and takes the report in time order
        # (a later kept reading follows it, or none and the tail ends at the
        # press; none already at its instant). Cancel stores its end at the last
        # activity too, so the same (round 41). Its own watts, even under a Stop
        # raised since; Stop only for a report with none usable (round 43).
        dropped_end: tuple[datetime, float] | None = None
        dropped = self._dropped_active_at
        if (
            end_gate in (EndGate.USER_FINISH, EndGate.USER_CANCEL)
            and dropped is not None and dropped <= timestamp
        ):
            level = self._dropped_active_w
            if level is None or not math.isfinite(level) or level < 0.0:
                level = float(self._config.stop_threshold_w)
            dropped_end = (dropped, level)
        if keep_tail:
            end_time = timestamp
            capped = tail_cap is not None and tail_cap < end_time
            if capped:
                end_time = tail_cap
                if dropped_end is not None and end_time < dropped_end[0]:
                    end_time = dropped_end[0]
                readings = [r for r in readings if r[0] <= end_time]
            last_active = self._last_active_time
            if dropped_end is not None and (
                dropped_end[0] == end_time
                or (
                    last_active is not None and last_active < dropped_end[0] < end_time
                    # Past every kept reading, it is held to the end: the press,
                    # the sensor's last word; never to a cap, which would bank
                    # the drying allowance at its draw.
                    and (not capped or any(t > dropped_end[0] for t, _p in readings))
                    and all(t != dropped_end[0] for t, _p in readings)
                )
            ):
                readings = sorted([*readings, dropped_end], key=lambda r: r[0])
            else:
                dropped_end = None
        else:
            end_time = self._last_active_time or timestamp
            if dropped_end is not None and end_time < dropped_end[0]:
                end_time = dropped_end[0]
                readings = sorted([*readings, dropped_end], key=lambda r: r[0])
            else:
                dropped_end = None
            if self._config.device_type in QUIET_PULSE_DEVICE_TYPES:
                # Pulses the quiet timers ignored (#474) sit after the last
                # activity and above stop, where the trailing trim keeps them.
                # Without such pulses every later reading is below stop and
                # trimmed anyway, so this cuts nothing else.
                readings = [r for r in readings if r[0] <= end_time]

        if not self._current_cycle_start:
            self.reset(timestamp=timestamp)
            return

        duration = (end_time - self._current_cycle_start).total_seconds()

        # "Interrupted" logic (short cycle etc)
        if duration < self._config.interrupted_min_seconds:
            status = "interrupted"
        elif duration < self._config.completion_min_seconds:
            status = "interrupted"
        self._last_filed_status = status

        # Trim leading/trailing zero readings for cleaner data
        # If we keep tail, we explicitly do NOT trim end zeros
        trimmed_readings = trim_zero_readings(
            readings,
            threshold=self._config.stop_threshold_w,
            trim_end=not keep_tail,
        )

        # Ensure power_data covers the full duration until end_time
        # (especially important for manual recordings or drying phases with no sensor updates)
        final_readings = list(trimmed_readings)
        if dropped_end is not None and (
            not final_readings or final_readings[-1][0] < dropped_end[0]
        ):
            final_readings.append(dropped_end)
        invented_end: datetime | None = None
        if final_readings:
            last_t, last_p = final_readings[-1]
            if last_t < end_time:
                # Not at ACTIVE power when a capped tail ends past the last kept
                # sample: interpolation would read the whole drying allowance (up
                # to TERMINAL_QUIET_CAP_S) as full draw, in the stored trace and in
                # every envelope built from it. Readings past a cap at or after
                # `_last_active_time` are quiet by construction, so the first of
                # them is a real observation of this level - the rule the
                # banked-tail repair applies to the same point (register item 384).
                if last_p >= self._config.stop_threshold_w:
                    later = next(
                        (p for t, p in self._power_readings if t > end_time), None
                    )
                    if later is not None and later < self._config.stop_threshold_w:
                        last_p = later
                final_readings.append((end_time, last_p))
                invented_end = end_time

        # A recovered throttled report is in the trace, so in its filed peak too;
        # the live peak the end gates read stays as it was (PR #558 review).
        filed_peak = float(self._cycle_max_power)
        if dropped_end is not None and dropped_end in final_readings:
            filed_peak = max(filed_peak, float(dropped_end[1]))

        start_ts = self._current_cycle_start.timestamp()
        # Store timestamps in canonical UTC (#369). Reading timestamps arrive from
        # dt_util.now() (HA-local-aware) while trim/split paths emit UTC, which left
        # past_cycles with a mix of offsets. Normalizing here (instant-preserving)
        # keeps stored cycles consistent and safe for cross-device/store transfer.
        cycle_data: dict[str, Any] = {
            "start_time": dt_util.as_utc(self._current_cycle_start).isoformat(),
            "end_time": dt_util.as_utc(end_time).isoformat(),
            "duration": duration,
            "max_power": filed_peak,
            "status": status,
            "termination_reason": termination_reason,
            "power_data": [[round(t.timestamp() - start_ts, 1), p] for t, p in final_readings],
        }
        if self._record_synthetic and self._synthetic_known:
            # Item 568: the rows the sensor did not send (the keepalives, the end
            # point added above), so a replay can tell a plug re-reporting an
            # unchanged value from a silent one. Same offsets as `power_data`.
            synthetic = self._synthetic_ts
            cycle_data[SYNTHETIC_OFFSETS_KEY] = [
                round(t.timestamp() - start_ts, 1)
                for t, _p in final_readings
                if t in synthetic or t == invented_end
            ]
        spans = [
            [round(at, 1), round(n, 1)]
            for at, n in _merge_spans([*self._stall_spans, *self._user_pause_spans])
            if at < duration
        ]
        if spans:
            # Item 514: the finished stalls and user pauses, so the cycle-end label
            # match reads the trace in programme time (`match_rules.final_match_input`).
            cycle_data["halt_spans"] = spans
        if duration_capped:
            # #502: a run the duration cap ended never counts as a learned
            # programme length (`match_rules.is_duration_cap_stop`), so a cap stop
            # labelled into a programme cannot lengthen the next cap.
            cycle_data["duration_capped"] = True
        elif status == "force_stopped":
            # Said explicitly, so a long force stop of another kind (the unmatched
            # guard, a user force-end) is not read as a legacy cap stop by length.
            cycle_data["duration_capped"] = False
        if flat_power_w is not None:
            # The flat-power stop: like a cap stop, never a learned programme
            # length (`match_rules.is_flat_power_stop`). The level it stopped on is
            # kept for diagnostics (a standby above the start threshold shows here).
            cycle_data["flat_power_stop"] = True
            cycle_data["flat_power_w"] = round(float(flat_power_w), 2)
        if standby_band_w is not None and math.isfinite(float(standby_band_w)):
            # The standby-band finalize (#445): the appliance finished but held this
            # draw above the stop threshold, and the plateau is trimmed off the
            # trace, so the level is kept here. It is the one TIMEOUT end that did
            # not see the power below stop (`detect_standby_above_stop`, #525).
            # Unrounded: the advisory compares it with the threshold, and a 2.564 W
            # median over a 2.561 W threshold rounded to 2.56 W read as below it.
            cycle_data["standby_band_w"] = float(standby_band_w)
        if loose_plateau_w is not None and math.isfinite(float(loose_plateau_w)):
            # The same finalize on its loose tier (a flat plateau past twice the
            # expected duration): not a standby, and only below the threshold
            # does it show the power going there (`_idle_evidence_w`). Unrounded
            # for the same comparison.
            cycle_data["loose_plateau_w"] = float(loose_plateau_w)
        stop_w = float(self._config.stop_threshold_w)
        if math.isfinite(stop_w):
            # The Stop Threshold the finish was decided under (PR #529 review). The
            # stored end can be the last active reading, from before a change of it
            # the finish followed, so the settings history at ``end_time`` can name
            # another one (``suggestion_engine._stop_at_end``).
            cycle_data["finish_stop_threshold_w"] = stop_w

        cycle_data["end_gate"] = end_gate
        pressed = ""
        if end_gate == EndGate.USER_FINISH and timestamp > end_time:
            pressed = f", pressed {(timestamp - end_time).total_seconds() / 60:.1f} min after the stored end"
        self._logger.info(
            "Cycle ended by %s: %s, %s, %.1f min, program %s, quiet %.0f s%s",
            end_gate, termination_reason, status, duration / 60,
            self._matched_profile or "none", self._time_below_threshold, pressed,
        )
        # Register item 725: the manager may decide during this call (its final
        # match can return without awaiting), before the terminal state is set.
        self._end_cb_active = True
        self._end_cb_finish = False
        self._end_hold_requested = False
        try:
            self._on_cycle_end(cycle_data)
        finally:
            self._end_cb_active = False

        # A Finish is a finished run whether trusted or not (item 753): a dryer
        # pressed during its anti-crease tumbles keeps the watch, so the next
        # tumble does not open a cycle.
        anti_wrinkle_end = (
            termination_reason in ANTI_WRINKLE_ELIGIBLE_REASONS
            or end_gate == EndGate.USER_FINISH
        ) and self._anti_wrinkle_applies()
        target = STATE_FINISHED
        if status == "interrupted" and not self._end_cb_finish:
            target = STATE_INTERRUPTED
        elif status == "force_stopped":
            target = STATE_FORCE_STOPPED
        elif anti_wrinkle_end and (status == "completed" or self._end_cb_finish):
            # Counted finished inside the end (item 725) is finished too (PR #558).
            target = STATE_ANTI_WRINKLE

        # Set before the transition, whose callback refreshes the entities.
        self._end_label_pending = target == STATE_INTERRUPTED and self._end_hold_requested
        self._end_hold_requested = False
        # Register item 560: every entry into anti-wrinkle gets the item-393a tail
        # floor, not only the #296 finalise. After an ordinary end (a timeout, Smart
        # Termination) the anti-crease tail is still ahead, and its first two
        # readings over the exit level more than anti_wrinkle_max_duration apart (a
        # send-on-change plug, a plug back from a dropout) opened a second cycle on
        # the tail itself. A next wash's heating still leaves at once: the floor is
        # capped at anti_wrinkle_max_power, since a Finish pressed while the heater
        # ran read twice the heating power and held the next load off (item 753).
        # A Finish pressed while the appliance still drew (``user``, untrusted) shows
        # no tail to take a floor from: its readings are the running load, and a
        # 250 W draw set a 400 W floor that held a 300 W next load off for the 2 h
        # safety exit. The ordinary exit level and burst length apply (PR #558 review).
        # The same for an External End fired while the appliance still drew, by the
        # last reading or by the sensor's own state (``drawing``: a report the
        # sampling throttle dropped, PR #558 review).
        untrusted_finish = (
            end_gate == EndGate.USER_FINISH and termination_reason == TerminationReason.USER
        )
        active_external = end_gate == EndGate.EXTERNAL and (
            drawing
            or (
                bool(self._power_readings)
                and float(self._power_readings[-1][1]) >= float(self._config.stop_threshold_w)
            )
        )
        held_watch = (
            target == STATE_INTERRUPTED and self._end_label_pending and anti_wrinkle_end
        )
        aw_floor = (
            min(
                self._anticrease_tail_floor(timestamp),
                float(self._config.anti_wrinkle_max_power),
            )
            if (target == STATE_ANTI_WRINKLE or held_watch)
            and not (untrusted_finish or active_external)
            else None
        )
        self.reset(target_state=target, timestamp=timestamp)
        if aw_floor is not None and self._state == STATE_ANTI_WRINKLE:
            self._anticrease_tail_floor_w = aw_floor
        # Counted finished after the end, it enters the watch then (PR #558 review).
        self._held_end_anti_wrinkle = (aw_floor,) if held_watch else None

    def _anti_wrinkle_applies(self) -> bool:
        """Anti-Wrinkle is on, for a type that has the watch."""
        return bool(self._config.anti_wrinkle_enabled) and self._config.device_type in (
            DEVICE_TYPE_WASHING_MACHINE,
            DEVICE_TYPE_DRYER,
            DEVICE_TYPE_WASHER_DRYER,
        )

    # Stub methods for compatibility or simpler logic
    def hold_end_for_label(self) -> None:
        """Item 725: show the interrupted end being finished as ending until the
        manager's cycle-end label settles it (``count_end_as_finished`` or
        ``settle_end_label``). Only from inside the cycle-end callback."""
        if self._end_cb_active:
            self._end_hold_requested = True

    def settle_end_label(self) -> None:
        """Item 725: the cycle-end label kept the end interrupted; show it so."""
        self._end_hold_requested = False
        self._end_label_pending = False
        self._held_end_anti_wrinkle = None

    def count_end_as_finished(self, timestamp: datetime) -> bool:
        """Show the cycle that just ended as Finished, not Interrupted (item 725).

        The manager's cycle-end label found that the Completion Minimum alone filed
        it as interrupted (``match_rules.completed_by_programme``). Inside the
        cycle-end callback it sets the terminal state about to be entered; after
        it, while still in that state, or in a start probe that would return to it
        (item 515). False when the detector has moved on.
        """
        self._end_hold_requested = False
        self._end_label_pending = False
        if self._end_cb_active:
            self._end_cb_finish = True
            return True
        watch, self._held_end_anti_wrinkle = self._held_end_anti_wrinkle, None
        back = self._probe_terminal_from
        probing = (
            self._state == STATE_STARTING and back is not None and back[0] == STATE_INTERRUPTED
        )
        # The options can change while the label waits; and a start above the
        # watch's ceiling is a new load, not a tumble: its probe is kept, returning
        # to Finished (PR #558 review). So is a probe the user paused: the pause and
        # its Resume belong to it (PR #558 review).
        if watch is not None and (
            not self._anti_wrinkle_applies()
            or (probing and self._user_paused)
            or (
                probing
                and max((float(p) for _t, p in self._power_readings), default=0.0)
                > float(self._config.anti_wrinkle_max_power)
            )
        ):
            watch = None
        if watch is not None and (
            self._state == STATE_INTERRUPTED
            or (self._state == STATE_STARTING and back is not None and back[0] == STATE_INTERRUPTED)
        ):
            # A finished end with anti-wrinkle on goes into the watch, as a natural
            # end does; a start probe out of it was its first tumble (PR #558 review).
            # A hand or External End's restart lockout runs on as it was: the reset
            # would clear it, the direct path arms it after its reset (PR #558 review).
            lockout = (self._ignore_power_until_idle, self._lockout_high_seconds)
            self.reset(target_state=STATE_ANTI_WRINKLE, timestamp=timestamp)
            if lockout[0]:
                self._ignore_power_until_idle, self._lockout_high_seconds = lockout
            if watch[0] is not None and self._state == STATE_ANTI_WRINKLE:
                self._anticrease_tail_floor_w = watch[0]
            if len(watch) > 1 and self._state == STATE_ANTI_WRINKLE:
                self._anticrease_tail_hold_until = watch[1]
            return True
        if self._state == STATE_INTERRUPTED:
            self._transition_to(STATE_FINISHED, timestamp)
            return True
        if self._state == STATE_STARTING and back is not None and back[0] == STATE_INTERRUPTED:
            self._probe_terminal_from = (STATE_FINISHED, back[1], STATE_FINISHED.capitalize())
            if self._probe_hidden_state == STATE_INTERRUPTED:
                self._probe_hidden_state = STATE_FINISHED
                self._probe_hidden_sub_state = STATE_FINISHED.capitalize()
            return True
        return False

    def force_end(self, timestamp: datetime, *, gate: EndGate) -> None:
        """Force the cycle to end immediately; ``gate`` names who forced it (item 753)."""
        if self._state != STATE_OFF:
            self._finish_cycle(
                dt_util.as_utc(timestamp),
                status="force_stopped",
                termination_reason=TerminationReason.FORCE_STOPPED,
                keep_tail=False,  # Force stop usually implies snap back to reality
                end_gate=gate,
            )
            self._ignore_power_until_idle = False

    def user_stop(self, *, gate: EndGate = EndGate.USER_FINISH, drawing: bool = False) -> bool:
        """Finish pressed (register item 753), or the External End Trigger.

        Finish means "it finished, WashData missed it": the stored end is the
        natural one, never the press (a dishwasher keeps its measured drying
        allowance, ``_keep_tail_cap``; anything else ends at its last activity),
        matched or not. Pressed on an appliance already quiet
        (:meth:`_finish_trusted`) it is ``user_finish``, a finished run; otherwise
        ``user``, a hand end whose length learning does not trust.

        ``gate=EndGate.EXTERNAL`` (register 640) keeps its own rule: stored under
        ``TerminationReason.EXTERNAL``, a natural end in the statistics, the tail
        kept to the trigger and capped only below Stop (audit DETECT-06).
        Nothing while an ended run waits for its label (item 725): it has ended,
        and a reset would hide the Finished the label can still give it (PR #558
        review). ``drawing``: the power sensor reads at or above Stop now (a report
        the sampling throttle dropped), so the press is no finished run whatever
        the readings say (PR #558 review); on an External End it takes no tail
        floor and no tail cap from a quiet last reading.

        Returns whether it ended a cycle: a probe handed back to an end still
        waiting for its label, or a state with no cycle (an anti-crease watch, a
        delayed-start wait) only resets, and the press must not read "Cycle
        finished" (PR #558 review).
        """
        self.last_user_stop_reason = None
        self.last_user_stop_status = None
        if self._state == STATE_OFF or (
            self._state == STATE_INTERRUPTED and self._end_label_pending
        ):
            return False
        now = utc_now()
        back = self._probe_terminal_from
        if (
            self._state == STATE_STARTING and self._end_label_pending
            and back is not None and back[0] == STATE_INTERRUPTED
        ):
            # A probe out of an end still waiting for its label is no run yet:
            # it goes back to that end, which keeps its held watch and its wait
            # (PR #558 review). As Cancel does with a probe.
            last_w = self._power_readings[-1][1] if self._power_readings else 0.0
            self._return_probe_to_terminal(now, last_w)
            self._arm_stop_lockout(now)
            return False
        ended = self._current_cycle_start is not None
        start = self._current_cycle_start or now
        if gate == EndGate.EXTERNAL:
            below_stop = not drawing and bool(self._power_readings) and (
                self._power_readings[-1][1] < self._config.stop_threshold_w
            )
            self._finish_cycle(
                now,
                status="completed",
                termination_reason=TerminationReason.EXTERNAL,
                keep_tail=True,
                tail_cap=self._keep_tail_cap(start) if below_stop else None,
                end_gate=gate,
                drawing=drawing,
            )
        else:
            reason = (
                TerminationReason.USER_FINISH
                if not drawing and self._finish_trusted(now)
                else TerminationReason.USER
            )
            cap = (
                self._keep_tail_cap(start)
                if self._config.device_type == DEVICE_TYPE_DISHWASHER
                else None
            )
            self._finish_cycle(
                now,
                status="completed",
                termination_reason=reason,
                keep_tail=cap is not None,
                tail_cap=cap,
                end_gate=gate,
            )
            if ended:
                # What the press stored, for the Finish reply (PR #558 review).
                self.last_user_stop_reason = reason
                self.last_user_stop_status = self._last_filed_status
        self._arm_stop_lockout(now)
        return ended

    def _note_stop_threshold(self, timestamp: datetime) -> None:
        """Remember the Stop Threshold this reading is judged under, and when it
        was lowered (an options reload assigns it in place)."""
        try:
            stop = float(self._config.stop_threshold_w)
        except (TypeError, ValueError):
            return
        if self._stop_w_seen is not None and stop < self._stop_w_seen:
            self._stop_lowered_at = timestamp
            # Quiet counts from here, so a pulse before it is in no window Finish
            # reads: not taken off it either (PR #558 review). One still open now is
            # over-counted, the safe direction.
            self._quiet_pulse_run = (self._quiet_pulse_run[0], 0.0)
            self._quiet_pulse_run_spans = []
        self._stop_w_seen = stop

    def note_dropped_report(self, power: float, timestamp: datetime) -> None:
        """A report the manager's sampling throttle kept from :meth:`process_reading`
        (PR #558 review). One at or above Stop during a cycle is activity: Finish's
        quiet restarts after it, as it would had the reading arrived. Nothing else
        reads it (the end gates keep their throttled view)."""
        if self._state not in (STATE_RUNNING, STATE_PAUSED, STATE_ENDING):
            return
        try:
            if float(power) < float(self._config.stop_threshold_w):
                return
        except (TypeError, ValueError):
            return
        ts = dt_util.as_utc(timestamp)
        if self._dropped_active_at is None or ts > self._dropped_active_at:
            self._dropped_active_at = ts
            self._dropped_active_w = float(power)
            # Finish's quiet restarts after it, so an accepted pulse of this quiet
            # run before it is in no window Finish reads, as on a lowered Stop
            # (PR #558 review). One still open now is over-counted, the safe way.
            run_from, _pulse_s = self._quiet_pulse_run
            if run_from is not None and ts > run_from:
                self._quiet_pulse_run = (run_from, 0.0)
                self._quiet_pulse_run_spans = []

    def _finish_trusted(self, now: datetime) -> bool:
        """Whether a Finish at ``now`` describes a finished run (register item 753).

        The appliance must be quiet: its last reading below Stop, nothing at or
        above Stop for the Off Delay from the first low reading (an accepted short
        pulse's span not counted, as in the end gates), and no verified pause (a programme or user
        pause is not an end). A dishwasher can be quiet for an hour of silent
        drying before its pump-out, so it also needs that pump-out seen (a spike
        from 90% of the expected length, as the tail cap reads it) or the matched
        programme's trusted length reached.
        """
        readings = self._power_readings
        last_active = self._last_active_time
        if not readings or last_active is None or self._verified_pause:
            return False
        if readings[-1][1] >= self._config.stop_threshold_w:
            return False
        # The sensor itself reported the quiet: its last report came after the
        # last activity and below Stop. Injected readings alone (a keepalive, a
        # no-update zero) are the manager's assumption, not a quiet appliance.
        real_at, real_w = self._last_real_reading_time, self._last_real_power
        if real_at is None and self._real_reading_before_restart is not None:
            real_at, real_w = self._real_reading_before_restart
        if (
            real_at is None or real_w is None or real_at <= last_active
            or real_w >= self._config.stop_threshold_w
        ):
            return False
        # Stop lowered since the last reading: nothing has been read under it yet.
        self._note_stop_threshold(now)
        # The quiet starts at the first reading after the last activity: a
        # change-only plug's high reading held until that one (#508).
        quiet_from = last_active
        for ts, _p in reversed(readings):
            if ts <= last_active:
                break
            quiet_from = ts
        # Quiet read under a higher Stop is not quiet under this one: it counts
        # from the first reading under the lowered Stop (PR #558 review).
        if self._stop_lowered_at is not None and self._stop_lowered_at > quiet_from:
            quiet_from = self._stop_lowered_at
        # A report at or above Stop the throttle dropped: the quiet starts at the
        # first reading after it, none yet at the press (PR #558 review).
        dropped = self._dropped_active_at
        if dropped is not None and dropped >= quiet_from:
            quiet_from = next((ts for ts, _p in readings if ts > dropped), now)
        # A short pulse the end gates accepted (#474) is not quiet for them, so not
        # for Finish either; the quiet on both sides of it counts (PR #558 review).
        # Every pulse of this quiet run, including those aged out of the span list.
        quiet_s = (now - quiet_from).total_seconds()
        run_from, pulse_s = self._quiet_pulse_run
        own_run = run_from is not None and run_from == last_active
        if own_run:
            quiet_s -= pulse_s
        # Nor is the time HA was down, or the sensor had no value: no reading
        # could arrive (PR #558 review). An outage still open counts to the press.
        spans = list(self._unobserved_spans)
        if self._sensor_outage_since is not None and self._sensor_outage_since < now:
            spans.append((self._sensor_outage_since, now))
        window = [
            (max(gap_from, quiet_from), min(gap_to, now)) for gap_from, gap_to in spans
        ]
        for lo, hi in window:
            if hi > lo:
                quiet_s -= (hi - lo).total_seconds()
        if own_run:
            # A pulse a later outage merge covered was taken off as a pulse and
            # again as unobserved: once is enough (PR #558 review).
            for p_from, p_to, unseen_then in self._quiet_pulse_run_spans:
                counted = (p_to - p_from).total_seconds() - unseen_then
                covered = self._unseen_in(p_from, p_to, window) - unseen_then
                quiet_s += max(0.0, min(counted, covered))
        if quiet_s < float(self._config.off_delay):
            return False
        if self._config.device_type != DEVICE_TYPE_DISHWASHER:
            return True
        if self._terminal_spike_seen():
            return True
        floor = self._matched_trusted_min_s
        start = self._current_cycle_start
        if floor is None or start is None:
            return False
        cap = self._keep_tail_cap(start)
        end = min(now, cap) if cap is not None else last_active
        return (end - start).total_seconds() >= float(floor)

    def user_cancel(self, drawing: bool = False) -> bool:
        """Cancel pressed: "I stopped it early" (register item 753).

        Acts only on a live cycle (STARTING, RUNNING, PAUSED, ENDING), so a press
        after the end never closes an anti-crease watch or a finished state;
        returns whether it ended one. A probe that never committed is dropped like
        a false start (back to the terminal state it left, item 515). Otherwise stored ``interrupted`` / ``user_cancel`` at its
        last activity: no finish notification, no Clean state, not learned from.
        The restart lockout is Finish's, since the drum may still turn, unless the
        appliance is observed idle at the press (its last reading below Stop and the
        sensor, ``drawing``, not reading at or above it): a change-only plug's next
        report is then the next load (PR #558 review).
        """
        if self._state not in (STATE_STARTING, STATE_RUNNING, STATE_PAUSED, STATE_ENDING):
            self._logger.info("Cancel pressed with no cycle running (%s): nothing to cancel", self._state)
            return False
        now = utc_now()
        idle = bool(self._power_readings) and (
            self._power_readings[-1][1] < self._config.stop_threshold_w
        )
        if self._state == STATE_STARTING and self._probe_terminal_from is not None:
            # Item 515: a probe out of Finished / Interrupted / Force-Stopped goes
            # back there, as when it falls back by itself.
            self._logger.info(
                "Cancel pressed on a probe out of %s: back there", self._probe_terminal_from[0]
            )
            last_w = self._power_readings[-1][1] if self._power_readings else 0.0
            self._return_probe_to_terminal(now, last_w)
        elif self._state == STATE_STARTING:
            self._logger.info("Cancel pressed before the cycle started: dropped")
            self.reset(timestamp=now)
        else:
            self._finish_cycle(
                now,
                status="interrupted",
                termination_reason=TerminationReason.USER_CANCEL,
                keep_tail=False,
                end_gate=EndGate.USER_CANCEL,
            )
        if drawing or not idle:
            self._arm_stop_lockout(now)
        return True

    def _arm_stop_lockout(self, now: datetime) -> None:
        """No restart while the power is still high after a hand or door end."""
        # Prevent immediate restart if power is still high
        self._ignore_power_until_idle = True
        # Anchor the lockout clock to this stop instant. The next reading's
        # dt is measured from the last processed sample, which predates the
        # stop, so without this the high-power accumulator would count the
        # pre-stop gap and release the lockout early (#267).
        self._lockout_high_seconds = 0.0
        self._last_process_time = now

    def door_end_due(self, timestamp: datetime) -> bool:
        """Whether a door held open in PAUSED is the end of the run (#524).

        Only once programme time has reached ``DOOR_END_PAUSED_MIN_RATIO`` (per
        device type) of the matched programme's expected duration, and never
        while user-paused or while the match is ambiguous (its expected duration
        may be a shorter look-alike's, the reason Smart Termination waits too).
        Unmatched, or earlier, the door is a pause, as before 0.6.1: PAUSED is
        also where a mid-programme quiet sits.
        """
        expected = float(self._expected_duration or 0.0)
        if (
            not self._matched_profile
            or expected <= 0
            or self._user_paused
            or self._match_ambiguous
        ):
            return False
        ratio = DOOR_END_PAUSED_MIN_RATIO_BY_TYPE.get(
            self._config.device_type, DOOR_END_PAUSED_MIN_RATIO
        )
        return self._gate_elapsed_s(timestamp) >= ratio * expected

    def door_end(self) -> None:
        """Finish the cycle on a door held open at its end (#342, #524).

        A natural end, not a hand stop: stored as the fallback timeout stores one
        (a dishwasher keeps its drying tail up to ``_keep_tail_cap``, anything
        else ends at its last active reading), under ``TerminationReason.DOOR``
        (automations still see ``user``: ``automation_termination_reason``).
        The manager calls it only with the power below the Stop Threshold. The
        restart lockout is ``user_stop``'s, which this path used until 0.6.1.
        """
        if self._state == STATE_OFF:
            return
        now = utc_now()
        self._finish_cycle(
            now,
            end_gate=EndGate.DOOR,
            status="completed",
            termination_reason=TerminationReason.DOOR,
            keep_tail=self._config.device_type == "dishwasher",
            tail_cap=self._keep_tail_cap(self._current_cycle_start or now),
        )
        self._arm_stop_lockout(now)


    def get_power_trace(self) -> list[tuple[datetime, float]]:
        """Return the current power trace."""
        return list(self._power_readings)

    def _restore_synthetic(self, raw: Any) -> None:
        """The restored trace's synthetic timestamps (item 568). A snapshot that
        holds readings but no list (written before it) leaves them unknown."""
        self._synthetic_ts = set()
        if not isinstance(raw, list):
            self._synthetic_known = not self._power_readings
            return
        for item in raw:
            try:
                parsed = dt_util.parse_datetime(item) if isinstance(item, str) else None
            except (TypeError, ValueError, OverflowError):
                parsed = None
            if parsed is None:
                continue
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt_util.now().tzinfo)
            self._synthetic_ts.add(dt_util.as_utc(parsed))
        self._synthetic_known = True

    def get_state_snapshot(self) -> dict[str, Any]:
        """Get a snapshot of the current state for persistence."""
        saved_at = utc_now()
        # An outage still open is saved as a span to the snapshot: the restart's
        # own span starts there, so a Finish after the restore deducts both and
        # neither overlaps (PR #558 review).
        unobserved = list(self._unobserved_spans)
        if self._sensor_outage_since is not None and self._sensor_outage_since < saved_at:
            unobserved.append((self._sensor_outage_since, saved_at))
        return {
            "state": self._state,
            "sub_state": self._sub_state,
            "current_cycle_start": (
                self._current_cycle_start.isoformat()
                if self._current_cycle_start
                else None
            ),
            "power_readings": [(t.isoformat(), p) for t, p in self._power_readings],
            # Item 568: which of them the manager injected (None: unknown), so a
            # cycle restored across a restart still says which rows are reports.
            "synthetic_readings": (
                [t.isoformat() for t, _p in self._power_readings if t in self._synthetic_ts]
                if self._record_synthetic and self._synthetic_known
                else None
            ),
            "accumulated_energy_wh": self._energy_since_idle_wh,
            "time_above": self._time_above_threshold,
            "time_below": self._time_below_threshold,
            "time_below_gapfree": self._time_below_threshold_gapfree,
            "cycle_max_power": self._cycle_max_power,
            "last_active_time": (
                self._last_active_time.isoformat() if self._last_active_time else None
            ),
            "expected_duration": self._expected_duration,
            "matched_profile": self._matched_profile,
            "state_enter_time": (
                self._state_enter_time.isoformat() if self._state_enter_time else None
            ),
            "end_spike_seen": self._end_spike_seen,
            "end_spike_duration": self._end_spike_duration,
            "match_ambiguous": self._match_ambiguous,
            "match_prefix_ambiguous_full_shape": self._match_prefix_ambiguous_full_shape,
            "matched_tail_power": self._matched_tail_power,
            "matched_terminal_high": self._matched_terminal_high,
            "matched_terminal_quiet_s": self._matched_terminal_quiet_s,
            "matched_trusted_min_s": self._matched_trusted_min_s,
            # Element 14. A dishwasher restored into its terminal-tail match freeze
            # never re-matches, so without it the item-465 release floor was gone
            # for the rest of the cycle (the hazard gate only lost a shortening).
            # The store's frontier (item 601): a handful of pairs, which answer
            # every reader as the full list did, so the restore needs no store. A
            # snapshot written before it holds the full list and restores as is.
            "matched_pause_catalogue": (
                [
                    self._matched_pause_catalogue[0],
                    [list(p) for p in self._matched_pause_catalogue[1]],
                ]
                if self._matched_pause_catalogue is not None
                else None
            ),
            # Element 16 once resolved (a frontier of a few pairs); a producer not
            # yet called is not, so a restore loses at most a shortening.
            "matched_hazard_catalogue": (
                [
                    self._matched_hazard_catalogue[0],
                    [list(p) for p in self._matched_hazard_catalogue[1]],
                ]
                if isinstance(self._matched_hazard_catalogue, tuple)
                else None
            ),
            # Element 17 (audit item 2); an older snapshot restores None.
            "matched_run_expected_s": self._matched_run_expected_s,
            # Element 18: a run restored into its match freeze never re-matches.
            "matched_programme_tail_s": self._matched_programme_tail_s,
            # Element 19 (#541); an older snapshot restores None (item 9 alone).
            "matched_tail_evidence": (
                list(self._matched_tail_evidence)
                if self._matched_tail_evidence is not None else None
            ),
            "longest_candidate_duration": self._longest_candidate_duration,
            "ml_defer_start_duration": self._ml_defer_start_duration,
            # Without it a restart dropped the confidence to 0.0: Smart Termination
            # was then blocked as low_confidence, and a dishwasher restored into
            # its terminal-tail match freeze could never re-match (DETECT-09).
            "last_match_confidence": self._last_match_confidence,
            # Register item 393a: the #296 tail's baseline and the idle clock of
            # the anti-wrinkle state. Without the floor a restart mid-tail fell
            # back to the configured burst length, which splits the tail again.
            "anticrease_tail_floor_w": self._anticrease_tail_floor_w,
            "anticrease_tail_hold_until": (
                self._anticrease_tail_hold_until.isoformat()
                if self._anticrease_tail_hold_until else None
            ),
            "anti_wrinkle_idle_time": self._anti_wrinkle_idle_time,
            # Item 511: the stalls already over, which the end gates' clock
            # excludes (the one in progress is re-derived from the trace).
            "stall_spans": [[at, length] for at, length in self._stall_spans],
            # Item 514: the user pauses already resumed from, and the current one.
            "user_pause_spans": [[at, length] for at, length in self._user_pause_spans],
            "user_pause_since": (
                self._user_pause_since.isoformat() if self._user_pause_since else None
            ),
            # PR #558 review: the accepted pulse time of the current quiet run and
            # the Stop history Finish reads; without them a restart counted the
            # pulses as quiet and forgot a lowered Stop.
            "quiet_pulse_run": (
                [self._quiet_pulse_run[0].isoformat(), self._quiet_pulse_run[1]]
                if self._quiet_pulse_run[0] is not None else None
            ),
            "stop_w_seen": self._stop_w_seen,
            "last_real_reading": self._last_real_reading_for_snapshot(),
            "stop_lowered_at": (
                self._stop_lowered_at.isoformat() if self._stop_lowered_at else None
            ),
            # The latest above-Stop report the throttle dropped: Finish's quiet
            # starts after it across a restart too (PR #558 review).
            "dropped_active_at": (
                self._dropped_active_at.isoformat() if self._dropped_active_at else None
            ),
            "dropped_active_w": self._dropped_active_w,
            "snapshot_at": saved_at.isoformat(),
            "unobserved_spans": [
                [a.isoformat(), b.isoformat()] for a, b in unobserved
            ],
        }

    @property
    def in_anticrease_tail(self) -> bool:
        """STATE_ANTI_WRINKLE entered by the #296 anti-crease finalise (item 393a)."""
        return (
            self._state == STATE_ANTI_WRINKLE
            and self._anticrease_tail_floor_w is not None
        )

    @property
    def anticrease_hold_pending(self) -> bool:
        """OFF inside a programme-end finalise's tail hold (audit 2026-11-03 item 9):
        anti-wrinkle left on idle, and the tail's next pulses must not start a cycle."""
        return self._state == STATE_OFF and self._anticrease_tail_hold_until is not None

    def get_elapsed_seconds(self) -> float:
        """Return seconds elapsed in current cycle."""
        if self._current_cycle_start:
            return (utc_now() - self._current_cycle_start).total_seconds()
        return 0.0

    def is_waiting_low_power(self) -> bool:
        """Return True if we are pending end/pause due to low power."""
        return (
            self._state in (STATE_RUNNING, STATE_PAUSED, STATE_ENDING)
            and self._time_below_threshold > 0
        )

    def restore_terminal_state(
        self, state: str, entered_at: datetime | None = None
    ) -> bool:
        """Put an idle detector back in the terminal state a restart lost (#500).

        Only from OFF and only into FINISHED / INTERRUPTED / FORCE_STOPPED. No
        state-change callback, as in :meth:`restore_state_snapshot`: the cycle
        ended before the restart, so nothing is transitioning. Returns True when
        applied.
        """
        if self._state != STATE_OFF or state not in (
            STATE_FINISHED, STATE_INTERRUPTED, STATE_FORCE_STOPPED
        ):
            return False
        self._state = state
        self._sub_state = state.capitalize()
        self._state_enter_time = (
            dt_util.as_utc(entered_at) if entered_at is not None else utc_now()
        )
        self._time_in_state = 0.0
        self._standby_reprobe = False
        return True

    def ordinary_end_pending(self, power: float, grace_s: float = 0.0) -> bool:
        """True while a drop below the stop threshold is still inside the quiet
        this detector's own end path waits for (#502).

        The manager's unmatched idle guard defers to it: on the #502 washer-dryer
        the plug fell to 0 W at the programme's end, 7 h 55 min in, and the guard
        force-ended the cycle 24 s later, so a run the ENDING fallback was about to
        close as ``completed`` was stored ``force_stopped``. The wait is the
        longest an unmatched quiet needs (``max(off_delay, min_off_gap)`` and the
        PAUSED -> ENDING threshold), plus ``grace_s``. A standby draw at or above
        the stop threshold never counts: the detector cannot end that one itself,
        and the guard is what does.
        """
        if self._state not in (STATE_RUNNING, STATE_PAUSED, STATE_ENDING):
            return False
        try:
            low = float(power) < float(self._config.stop_threshold_w)
        except (TypeError, ValueError, OverflowError):
            return False
        if not low:
            return False
        wait = max(
            float(self._config.off_delay),
            float(self._config.min_off_gap),
            float(self._dynamic_end_threshold),
        )
        return self._time_below_threshold < wait + max(0.0, float(grace_s))

    def _duration_cap_s(self, timestamp: datetime) -> float:
        """This run's hard cap on its length (#502), in programme time (item 620).

        :func:`match_rules.cycle_duration_cap_s` on the device's longest learned
        programme. Not on the match's expected duration: that is the profile's
        average, which counts cap stops. A provider that raises reads as no
        programme, so the cap falls back to the base.
        """
        provider = self._longest_programme_provider
        device_type = self._config.device_type
        if provider is None or self._current_cycle_start is None:
            return match_rules.cycle_duration_cap_s(0.0, device_type)
        cache = self._longest_programme_cache
        if (
            cache is None
            or cache[0] != self._current_cycle_start
            or (timestamp - cache[1]).total_seconds() >= _CAP_PROVIDER_REFRESH_S
        ):
            try:
                longest = float(provider() or 0.0)
            except Exception:  # pylint: disable=broad-exception-caught
                longest = 0.0
            cache = (self._current_cycle_start, timestamp, longest)
            self._longest_programme_cache = cache
        return match_rules.cycle_duration_cap_s(cache[2], device_type)

    def _past_duration_cap(self, timestamp: datetime) -> bool:
        """Whether this run has outlived :meth:`_duration_cap_s`.

        The cap is never below the type's base
        (:func:`match_rules.cycle_duration_cap_base_s`), so the provider is only
        consulted past that.
        """
        if not self._current_cycle_start:
            return False
        if USER_PAUSE_EXCLUDED_FROM_CAP and self._user_paused:
            return False  # item 620: a user pause holds the cycle open while it lasts
        elapsed = self._cap_elapsed_s(timestamp)
        if elapsed <= match_rules.cycle_duration_cap_base_s(self._config.device_type):
            return False
        cap = self._duration_cap_s(timestamp)
        if elapsed <= cap:
            return False
        self._logger.warning(
            "Cycle ran %.1f h (%.1f h wall clock), past its %.1f h duration cap; "
            "force-stopping",
            elapsed / 3600.0,
            (timestamp - self._current_cycle_start).total_seconds() / 3600.0,
            cap / 3600.0,
        )
        return True

    def _cap_elapsed_s(self, timestamp: datetime) -> float:
        """The clock the duration cap reads (item 620): the cycle's wall clock less
        every finished user pause. Finished stalls count (see
        USER_PAUSE_EXCLUDED_FROM_CAP). 0.0 with no cycle open."""
        start = self._current_cycle_start
        if start is None:
            return 0.0
        elapsed = (timestamp - start).total_seconds()
        if USER_PAUSE_EXCLUDED_FROM_CAP and self._user_pause_spans:
            elapsed = max(0.0, elapsed - sum(n for _at, n in self._user_pause_spans))
        return elapsed

    # --- Flat-power stop (FLAT_POWER_STOP_*) -----------------------------------

    def _flat_floor_w(self) -> float:
        """The level a flat run must hold: the higher of the start and stop
        thresholds, i.e. a level that keeps a cycle open AND would start one."""
        return max(float(self._config.start_threshold_w), float(self._config.stop_threshold_w))

    def _track_flat(self, timestamp: datetime, power: float) -> None:
        """Fold one real reading into the flat run (every state, so a run on a
        stuck level covers the reading a cycle started on)."""
        if self._config.device_type not in FLAT_POWER_STOP_DEVICE_TYPES:
            return
        try:
            self._flat_run.push(timestamp, float(power), self._flat_floor_w())
        except (TypeError, ValueError, OverflowError):
            self._flat_run.clear()

    def _in_flat_lockout(self, power: float) -> bool:
        """Whether ``power`` is still on the level the last flat-power stop ended."""
        band = self._flat_lockout
        if band is None:
            return False
        try:
            p = float(power)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(p) or p < self._flat_floor_w():
            return False
        return flat_band_holds(min(band[0], p), max(band[1], p))

    def _flat_power_since(self) -> datetime | None:
        """Where the open cycle went flat: the flat run's first reading, not before
        the cycle's start. None when there is no open cycle or no run."""
        run_start = self._flat_run.start
        start = self._current_cycle_start
        if run_start is None or start is None:
            return None
        return max(run_start, start)

    def flat_power_due_at(self) -> datetime | None:
        """When the flat-power stop fires if the power does not move, else None.

        Washers, dryers, washer-dryers and dishwashers only
        (``FLAT_POWER_STOP_DEVICE_TYPES``), in RUNNING / PAUSED / ENDING, never
        while a pause is verified (a user pause or the envelope's, as the zombie
        killer) or the sensor is in a recorded outage. Matched or not: no real
        programme holds one level that long (``devtools/flat_power_eval.py``).
        """
        if self._config.device_type not in FLAT_POWER_STOP_DEVICE_TYPES:
            return None
        if self._state not in (STATE_RUNNING, STATE_PAUSED, STATE_ENDING):
            return None
        if getattr(self, "_verified_pause", False) or self._sensor_outage_since is not None:
            return None
        since = self._flat_power_since()
        if since is None:
            return None
        due = since + timedelta(seconds=FLAT_POWER_STOP_WINDOW_S)
        # A finished user pause is not flat time: held 4 h on the display level,
        # it force-stopped the cycle on the first tick after the resume and the
        # resumed wash became a second cycle (end_gate_eval --loo --all-formats
        # --halt-at 0.5 --halt-min 300 --halt-level 5 --user-pause, 635 rows:
        # flat stops 38 -> 2, splits 9.23% -> 3.62%, early ends unchanged). The
        # window restarts at the resume; where the stored cycle ends does not move.
        if self._user_pause_spans and self._current_cycle_start is not None:
            resumed = self._current_cycle_start + timedelta(
                seconds=max(at + n for at, n in self._user_pause_spans)
            )
            due = max(due, resumed + timedelta(seconds=FLAT_POWER_STOP_WINDOW_S))
        return due

    def _flat_power_due(self, timestamp: datetime) -> bool:
        due = self.flat_power_due_at()
        return due is not None and timestamp >= due

    def check_flat_power(self, timestamp: datetime) -> bool:
        """Watchdog tick: the flat-power stop without a reading; True if it stopped.

        A change-only plug reports nothing while its power is flat, so without a
        tick the stop would wait for the next report. The tick reads only the
        clock: the level is the last real reading, carried forward.
        """
        timestamp = dt_util.as_utc(timestamp)
        if self._last_process_time is not None and timestamp < self._last_process_time:
            return False
        if not self._flat_power_due(timestamp):
            return False
        self._finish_flat_power(timestamp)
        return True

    def _finish_flat_power(self, timestamp: datetime) -> None:
        """Force-stop a cycle stuck on one level; see FLAT_POWER_STOP_WINDOW_S.

        The stored cycle ends where the power went flat, so it keeps none of the
        stuck level beyond that first reading, and it is marked
        ``flat_power_stop`` so it never counts as a learned programme length
        (``match_rules.longest_programme_s``). The level is then locked out: a
        reading on it would start the next cycle at once.
        """
        since = self._flat_power_since()
        band = self._flat_run.band
        if since is None or band is None:
            return
        lo, hi = band
        start = self._current_cycle_start or since
        self._power_readings = [r for r in self._power_readings if r[0] <= since]
        self._last_active_time = since
        self._logger.warning(
            "Power flat at %.1f-%.1fW for %.1f h (since %.1f h into the cycle): not "
            "a programme; force-stopping the cycle where it went flat, and no new "
            "cycle starts until the power leaves that level",
            lo,
            hi,
            (timestamp - since).total_seconds() / 3600.0,
            (since - start).total_seconds() / 3600.0,
        )
        self._finish_cycle(
            timestamp,
            end_gate=EndGate.FLAT_POWER,
            status="force_stopped",
            termination_reason=TerminationReason.FORCE_STOPPED,
            keep_tail=False,
            flat_power_w=(lo + hi) / 2.0,
        )
        self._lock_flat_band(band)

    def _lock_flat_band(self, band: tuple[float, float] | None) -> None:
        """After a stop on a stuck level: no cycle starts until a real reading leaves
        ``band`` (``_in_flat_lockout``). Shared by the flat-power stop and
        :meth:`force_end_stuck`; called after the stop's reset, which drops any
        earlier lockout. None: nothing to lock (the level was below the floor)."""
        self._flat_run.clear()
        self._flat_lockout = band

    def force_end_stuck(self, timestamp: datetime) -> None:
        """Force-end a cycle whose sensor fell silent on its last level, and lock
        that level out like the flat-power stop.

        The manager's high-power staleness branch: a silent or frozen plug still
        shows the value it last sent, which would start the next cycle on its next
        report. The band is the flat run ending at the last real reading (that
        reading at least), so it exists only on the flat-power stop's device types
        and at or above its floor; anything else ends as :meth:`force_end` does.
        """
        band = (
            self._flat_run.band
            if self._state in (STATE_STARTING, STATE_RUNNING, STATE_PAUSED, STATE_ENDING)
            else None
        )
        self.force_end(timestamp, gate=EndGate.WATCHDOG_STALE_ACTIVE)
        if band is not None:
            self._logger.info(
                "Stopped on a silent sensor at %.1f-%.1fW: no new cycle starts until "
                "the power leaves that level",
                band[0],
                band[1],
            )
            self._lock_flat_band(band)

    def _last_real_reading_for_snapshot(self) -> list[Any] | None:
        """The last real reading, or the one from before a restart while the sensor
        has not reported since, as ``[iso, watts]``."""
        if self._last_real_reading_time is not None and self._last_real_power is not None:
            return [self._last_real_reading_time.isoformat(), self._last_real_power]
        if self._real_reading_before_restart is not None:
            at, watts = self._real_reading_before_restart
            return [at.isoformat(), watts]
        return None

    @staticmethod
    def _restored_stamped_value(
        raw: Any, *, signed: bool = False
    ) -> tuple[datetime | None, float]:
        """A snapshot's ``[iso time, number]`` pair (``quiet_pulse_run``,
        ``last_real_reading``); an older or malformed one is ``(None, 0.0)``, so it
        never costs the cycle the rest of the snapshot (PR #558 review). Negative
        only when ``signed``: a reading in watts can be (a plug at -0.2 W), a
        pulse length cannot."""
        if not isinstance(raw, (list, tuple)) or len(raw) < 2:
            return (None, 0.0)
        at = CycleDetector._restored_time(raw[0])
        try:
            secs = float(raw[1]) if at else 0.0
        except (TypeError, ValueError, OverflowError):
            return (None, 0.0)
        if at is None or not math.isfinite(secs) or (secs < 0 and not signed):
            return (None, 0.0)
        return (at, secs)

    @staticmethod
    def _restored_time(raw: Any) -> datetime | None:
        """A snapshot's ISO time as UTC; an older or malformed one is None, so it
        never costs the cycle the rest of the snapshot (PR #558 review). The UTC
        conversion is guarded too: year 1 at +01:00 parses, then underflows."""
        if not isinstance(raw, str):
            return None
        try:
            at = dt_util.parse_datetime(raw)
            return dt_util.as_utc(at) if at is not None else None
        except (TypeError, ValueError, OverflowError):
            return None

    def _add_unobserved_span(self, start: datetime, end: datetime) -> None:
        """Record a span nothing was observed in (a recovered sensor outage), at
        most eight kept: past that the two oldest merge, as on a restore."""
        spans = sorted([*self._unobserved_spans, (start, end)])
        while len(spans) > 8:
            spans[0:2] = [(spans[0][0], max(spans[0][1], spans[1][1]))]
        self._unobserved_spans = spans

    def _restored_unobserved_spans(
        self, snapshot: dict[str, Any], readings: list[tuple[datetime, float]]
    ) -> list[tuple[datetime, datetime]]:
        """The snapshot's spans plus this restart's: from the save (else the last
        reading) to now. At most eight: past that the two oldest merge, so the
        quiet seen between them counts as unseen too. Dropping one would count its
        downtime as quiet (PR #558 review); merging only makes Finish wait."""
        spans: list[tuple[datetime, datetime]] = []
        raw = snapshot.get("unobserved_spans")
        for pair in raw if isinstance(raw, list) else []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                a, b = self._restored_time(pair[0]), self._restored_time(pair[1])
                if a is not None and b is not None and a < b:
                    spans.append((a, b))
        since = self._restored_time(snapshot.get("snapshot_at"))
        if since is None and readings:
            since = readings[-1][0]
        back = utc_now()
        if since is not None and since < back:
            spans.append((since, back))
        spans.sort()
        while len(spans) > 8:
            spans[0:2] = [(spans[0][0], max(spans[0][1], spans[1][1]))]
        return spans

    def restore_state_snapshot(self, snapshot: dict[str, Any]) -> bool:
        """Restore state from snapshot; False when it could not be restored.

        A snapshot that raises leaves the detector OFF (never half-restored) and is
        logged with its traceback. The caller keeps the snapshot for diagnostics
        instead of deleting it (register item 266 follow-up): until then a restore
        that raised lost the running cycle with one ERROR line and no record.
        """
        try:
            self._state = snapshot.get("state", STATE_OFF)
            self._sub_state = snapshot.get("sub_state")
            # Not persisted (item 501): a restored probe is shown.
            self._standby_reprobe = False
            # Not persisted either: the restart is unobserved time, so the flat run
            # starts again at the first reading after it (flat-power stop).
            self._flat_run.clear()
            self._flat_lockout = None
            self._probe_hidden = False
            self._energy_since_idle_wh = snapshot.get("accumulated_energy_wh", 0.0)
            self._time_above_threshold = snapshot.get("time_above", 0.0)
            self._time_below_threshold = snapshot.get("time_below", 0.0)
            self._quiet_pulse = None  # #474: not persisted (see __init__)
            self._quiet_pulse_spans = []
            # Old snapshots lack the gap-free tally, and the plain value they do
            # carry may already include outage-sized intervals — the exact
            # contamination this field exists to exclude — so it must NOT be used
            # as the fallback. 0.0 is also the honest value on a restore in
            # general: the restart itself is unobserved time (the manager records
            # it as a restart gap), so no quiet observed before it still counts.
            self._time_below_threshold_gapfree = float(
                snapshot.get("time_below_gapfree", 0.0) or 0.0
            )
            # Not persisted: the restart's own gap is in neither tally either.
            self._time_below_unobserved = 0.0
            self._cycle_max_power = snapshot.get("cycle_max_power", 0.0)
            # Sanitize via the same helper as update_match so the class
            # invariant on _expected_duration holds across restarts and the
            # gates in STATE_ENDING / _should_defer_finish can trust the value.
            # If sanitization rejects the snapshot's expected_duration, also
            # clear the matched_profile so we don't restore a half-valid state
            # where Smart Termination can fire on _expected_duration == 0.0.
            restored_match = snapshot.get("matched_profile")
            sanitized_expected = self._sanitize_expected_duration(
                snapshot.get("expected_duration", 0.0),
                source="restore_state_snapshot",
            )
            if (
                restored_match is not None
                and sanitized_expected == self._SANITIZE_INVALID_SENTINEL
            ):
                self._logger.debug(
                    "restore_state_snapshot: dropping matched_profile %r "
                    "because expected_duration sanitized to invalid sentinel",
                    restored_match,
                )
                self._matched_profile = None
            else:
                self._matched_profile = restored_match
            self._expected_duration = sanitized_expected
            self._end_spike_seen = snapshot.get("end_spike_seen", False)
            self._end_spike_duration = float(snapshot.get("end_spike_duration", 0.0))
            self._match_ambiguous = snapshot.get("match_ambiguous", False)
            # A pre-#364 snapshot has no narrow flag: fall back to the old single
            # `match_prefix_ambiguous` (the #364 prefix-fit flag, removed in 0.5.8,
            # and before #364 the #288 verdict itself) so a restart cannot loosen
            # the anti-crease gate. Newer snapshots no longer write that key.
            self._match_prefix_ambiguous_full_shape = snapshot.get(
                "match_prefix_ambiguous_full_shape",
                snapshot.get("match_prefix_ambiguous", False),
            )
            self._matched_tail_power = self._sanitize_tail_power(
                snapshot.get("matched_tail_power")
            )
            self._matched_terminal_high = self._sanitize_terminal_high(
                snapshot.get("matched_terminal_high")
            )
            self._matched_terminal_quiet_s = self._sanitize_terminal_quiet(
                snapshot.get("matched_terminal_quiet_s")
            )
            self._matched_trusted_min_s = self._sanitize_trusted_min(
                snapshot.get("matched_trusted_min_s")
            )
            self._matched_pause_catalogue = self._sanitize_pause_catalogue(
                snapshot.get("matched_pause_catalogue")
            )
            self._matched_hazard_catalogue = self._sanitize_pause_catalogue(
                snapshot.get("matched_hazard_catalogue")
            )
            self._matched_run_expected_s = self._sanitize_run_expected(
                snapshot.get("matched_run_expected_s")
            )
            self._matched_programme_tail_s = self._sanitize_programme_tail(
                snapshot.get("matched_programme_tail_s")
            )
            self._matched_tail_evidence = self._sanitize_tail_evidence(
                snapshot.get("matched_tail_evidence")
            )
            self._programme_end_memo = None
            self._shape_clock_memo = None
            # Unconditionally, because the hazard is the value already on the
            # object, not the one in the snapshot: this restores the ambiguity
            # flags the ENDING gate reads, so leaving the bound untouched pairs
            # them with whatever a previous cycle left behind. A snapshot written
            # before this key existed yields 0.0, i.e. the old refusal.
            self._longest_candidate_duration = self._sanitize_longest_candidate(
                snapshot.get("longest_candidate_duration")
            )
            self._ml_defer_start_duration = snapshot.get("ml_defer_start_duration")
            try:
                self._last_match_confidence = float(
                    snapshot.get("last_match_confidence") or 0.0
                )
            except (TypeError, ValueError, OverflowError):
                self._last_match_confidence = 0.0
            # Item 393a. Meaningful only in the tail; an older snapshot (or any
            # other state) yields None / 0.0, i.e. the configured burst length.
            # The burst candidate is not restored: the restart broke the run.
            in_tail = self._state == STATE_ANTI_WRINKLE
            self._anticrease_tail_floor_w = (
                self._sanitize_positive(snapshot.get("anticrease_tail_floor_w"))
                if in_tail else None
            )
            self._anti_wrinkle_idle_time = (
                self._sanitize_positive(snapshot.get("anti_wrinkle_idle_time")) or 0.0
                if in_tail else 0.0
            )
            self._anticrease_tail_hold_until = (
                self._restored_time(snapshot.get("anticrease_tail_hold_until"))
                if self._state in (STATE_ANTI_WRINKLE, STATE_OFF)
                else None
            )
            self._anti_wrinkle_candidate_start = None
            self._anti_wrinkle_candidate_peak = 0.0
            self._anti_wrinkle_candidate_start_power = 0.0

            # Restore state enter time and recompute time_in_state from it
            enter_time = snapshot.get("state_enter_time")
            if enter_time:
                try:
                    self._state_enter_time = dt_util.parse_datetime(enter_time)
                    if self._state_enter_time:
                        if self._state_enter_time.tzinfo is None:
                            self._state_enter_time = self._state_enter_time.replace(
                                tzinfo=dt_util.now().tzinfo
                            )
                        self._state_enter_time = dt_util.as_utc(self._state_enter_time)
                        elapsed = (utc_now() - self._state_enter_time).total_seconds()
                        self._time_in_state = max(0.0, elapsed)
                except Exception: # pylint: disable=broad-exception-caught
                    self._logger.warning("Failed to parse state enter time")

            start = snapshot.get("current_cycle_start")
            self._current_cycle_start = None
            if start:
                try:
                    dt_start = dt_util.parse_datetime(start)
                    if dt_start and dt_start.tzinfo is None:
                        # Fix Naive Timestamp (Legacy Data)
                        dt_start = dt_start.replace(tzinfo=dt_util.now().tzinfo)
                        self._logger.warning("Restored Naive start_time, assuming local: %s", dt_start)
                    self._current_cycle_start = dt_util.as_utc(dt_start) if dt_start else None
                except Exception:  # pylint: disable=broad-exception-caught
                    self._logger.warning("Failed to parse start time: %s", start)

            readings = snapshot.get("power_readings", [])
            self._power_readings = []

            # Detect naive readings once
            has_naive_readings = False

            for r in readings:
                if isinstance(r, (list, tuple)):
                    reading = cast(list[Any] | tuple[Any, ...], r)
                    if len(reading) < 2:
                        continue
                    try:
                        t = dt_util.parse_datetime(str(reading[0]))
                        if t:
                            if t.tzinfo is None:
                                t = t.replace(tzinfo=dt_util.now().tzinfo)
                                has_naive_readings = True
                            value = float(reading[1])
                            if math.isfinite(value):
                                self._power_readings.append((dt_util.as_utc(t), value))
                    except (TypeError, ValueError, OverflowError) as exc:
                        self._logger.debug("Skipping malformed power reading %s: %s", r, exc)

            if has_naive_readings:
                self._logger.warning(
                    "Restored %d power readings with Naive timestamps (fixed to local)",
                    len(self._power_readings),
                )
            self._restore_synthetic(snapshot.get("synthetic_readings"))

            # Restore last active
            last_active = snapshot.get("last_active_time")
            if last_active:
                dt_last = dt_util.parse_datetime(last_active)
                if dt_last and dt_last.tzinfo is None:
                    dt_last = dt_last.replace(tzinfo=dt_util.now().tzinfo)
                self._last_active_time = dt_util.as_utc(dt_last) if dt_last else None
            else:
                self._last_active_time = self._current_cycle_start
            # #452: a stall survives a restart from the restored trace (element
            # 15 is not persisted: the next match tick supplies it again).
            self._stall_spans = self._sanitize_stall_spans(snapshot.get("stall_spans"))
            self._user_pause_spans = self._sanitize_stall_spans(
                snapshot.get("user_pause_spans")
            )
            self._user_pause_since = self._restored_time(snapshot.get("user_pause_since"))
            self._seed_stall_run()
            self._quiet_pulse_run = self._restored_stamped_value(snapshot.get("quiet_pulse_run"))
            self._quiet_pulse_run_spans = []  # not persisted (see __init__)
            real_at, real_w = self._restored_stamped_value(
                snapshot.get("last_real_reading"), signed=True
            )
            self._real_reading_before_restart = (real_at, real_w) if real_at is not None else None
            self._unobserved_spans = self._restored_unobserved_spans(
                snapshot, list(self._power_readings)
            )
            seen = snapshot.get("stop_w_seen")
            try:
                seen_w = (
                    float(seen)
                    if isinstance(seen, (int, float)) and not isinstance(seen, bool)
                    else None
                )
            except OverflowError:
                seen_w = None
            self._stop_w_seen = seen_w if seen_w is not None and math.isfinite(seen_w) else None
            self._stop_lowered_at = self._restored_time(snapshot.get("stop_lowered_at"))
            self._dropped_active_at = self._restored_time(snapshot.get("dropped_active_at"))
            self._dropped_active_w = (
                self._sanitize_positive(snapshot.get("dropped_active_w"))
                if self._dropped_active_at is not None
                else None
            )

        except Exception:  # pylint: disable=broad-exception-caught
            self.restore_error = traceback.format_exc()
            self._logger.warning(
                "Could not restore the active-cycle snapshot (state %r, cycle start "
                "%r); starting from OFF",
                snapshot.get("state") if isinstance(snapshot, dict) else None,
                snapshot.get("current_cycle_start") if isinstance(snapshot, dict) else None,
                exc_info=True,
            )
            self.reset()
            return False
        self.restore_error = None
        return True