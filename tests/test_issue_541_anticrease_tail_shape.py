# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""#541: a washer's anti-crease tail found by its own shape, and the live checks
that keep the armed programme-end finalise from closing a rinse.

A Miele W1 runs its drum at 100-180 W and its final spin at 150-230 W after a
2.3 kW heater. ``spin_rhythm.active_end_s`` ends a programme at its last 60 s
window at >= 8% of the heater and accepts a tail only with nothing later above 4%,
so on the reporter's export it found a tail in 19 of 83 runs, element 18 never
armed, and the anti-crease finalise fell back to 0.98 x expected: three soak runs,
matched to a shorter soak profile, were closed 18.5-20.8 min early, mid-rinse.

The fix (V4): on a washing machine ``tail_ref`` also reads the tail by its shape;
the live event refuses a tail with a reading above half the closing spin's level
(a rinse turn) and, on a device whose tails pulse read by a sparse plug, one
without drum pulses for 15 min; where only the shape arms the device and the
event cannot read the trace, the clock it replaced opens on a quiet trace only.
"""
from __future__ import annotations

import gzip
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from custom_components.ha_washdata import progress
from custom_components.ha_washdata import spin_rhythm as sr
from custom_components.ha_washdata.const import (
    ANTI_CREASE_PROGRAMME_END_HEAD_FACTOR,
    ANTI_CREASE_PROGRAMME_END_NO_PULSE_QUIET_S,
    ANTI_CREASE_PROGRAMME_END_PULSE_SPIN_FRAC,
    ANTI_CREASE_PROGRAMME_END_QUIET_FACTOR,
    ANTI_CREASE_PROGRAMME_END_QUIET_S,
    ANTI_CREASE_PROGRAMME_END_SPIN_GAP_S,
    STATE_ANTI_WRINKLE,
    STATE_ENDING,
    STATE_PAUSED,
    STATE_RUNNING,
)
from custom_components.ha_washdata.cycle_detector import (
    CycleDetector,
    CycleDetectorConfig,
    MatchContext,
)
from custom_components.ha_washdata.profile_store import ProfileStore

STOP = 5.0
BASE = datetime(2026, 11, 20, 8, 0, 0, tzinfo=timezone.utc)
INTER_END = 2520.0     # the intermediate spin stops here
SPIN_END = 4200.0      # the final spin stops here: the programme end


def _w1(t: float, *, spin_w: float = 175.0, rinse_turns: bool = False,
        tail: str = "pulses") -> float:
    """A wash shaped like the reporter's W1: 10 min of heater, the drum at 70 W, a
    2 min intermediate spin, a rinse, a 5 min final spin holding at ``spin_w`` (175 W
    is under 8% of the heater), then the tail: a ~1 W base with a 3 s 50 W pulse
    every 30 s. ``rinse_turns``: the rinse as a change-reporting plug saw it, a 2 W
    base with a 7 s 140 W drum turn every minute."""
    if t < 600:
        return 2300.0
    if t < 2400:
        return 2.0 if int(t) % 20 < 4 else 70.0
    if t < INTER_END:
        return 450.0 if t < 2430 and int(t / 6) % 2 == 0 else 200.0
    if t < SPIN_END - 300:
        if rinse_turns:
            return 140.0 if int(t) % 60 < 7 else 2.0
        return 2.0 if int(t) % 20 < 4 else 70.0
    if t < SPIN_END:
        return 450.0 if t < SPIN_END - 180 and int(t / 6) % 2 == 0 else spin_w
    if tail == "pulses":
        return 50.0 if int(t - SPIN_END) % 30 < 3 else 1.0
    if tail == "flat":
        return 1.0
    return 80.0            # a drum still running: no tail


def _trace(until: float, step: float = 3.0, **kw: Any) -> tuple[list[float], list[float]]:
    t, p = [], []
    x = 0.0
    while x <= until:
        t.append(x)
        p.append(_w1(x, **kw))
        x += step
    return t, p


def _peq(t: list[float], p: list[float], **kw: Any) -> tuple[float, float] | None:
    return sr.programme_end_quiet(
        t, p, STOP * ANTI_CREASE_PROGRAMME_END_QUIET_FACTOR, 400.0,
        ANTI_CREASE_PROGRAMME_END_SPIN_GAP_S,
        head_s=ANTI_CREASE_PROGRAMME_END_QUIET_S,
        head_w=STOP * ANTI_CREASE_PROGRAMME_END_HEAD_FACTOR,
        pulse_spin_frac=ANTI_CREASE_PROGRAMME_END_PULSE_SPIN_FRAC,
        no_pulse_quiet_s=ANTI_CREASE_PROGRAMME_END_NO_PULSE_QUIET_S,
        **kw,
    )


# --- the tail by its shape ------------------------------------------------------


def test_the_heater_relative_rule_misses_the_w1_tail_and_the_shape_finds_it() -> None:
    t, p = _trace(SPIN_END + 1800.0)
    assert sr.active_end_s(t, p) is None        # the reported bug
    end = sr.active_end_s(t, p, STOP)
    assert end is not None and abs(end - SPIN_END) <= 6.0
    assert sr.quiet_tail_end_s(t, p, STOP) == end


def test_no_tail_is_no_tail() -> None:
    t, p = _trace(SPIN_END + 30.0)
    assert sr.active_end_s(t, p, STOP) is None
    t, p = _trace(SPIN_END + 1800.0, tail="drum")
    assert sr.active_end_s(t, p, STOP) is None


def test_a_change_only_plug_reporting_a_pulse_does_not_end_the_programme_late() -> None:
    """Each pulse a 50 W report and the drop back 20 s later, then nothing for 100 s:
    two pulses stay two pulses, not one stretch of activity."""
    t, p = _trace(SPIN_END)
    # The trace ends on the first pulse's 50 W report: its drop 20 s later, as for
    # every pulse below (else step-hold reads 140 s of drum, PR #558 review).
    t.append(SPIN_END + 20.0)
    p.append(1.0)
    x = SPIN_END + 120.0
    for _ in range(15):
        t += [x, x + 20.0]
        p += [50.0, 1.0]
        x += 120.0
    end = sr.active_end_s(t, p, STOP)
    assert end is not None and SPIN_END <= end <= SPIN_END + 30.0


def test_a_tail_the_heater_relative_rule_finds_is_kept_as_it_is() -> None:
    t = [float(i * 10) for i in range(400)]
    p = [2000.0 if x < 2400 else (60.0 if x < 3300 else 1.0) for x in t]
    first = sr.active_end_s(t, p)
    assert first is not None and sr.active_end_s(t, p, STOP) == first


def test_the_profile_learns_the_tail_and_keeps_the_heater_relative_figures() -> None:
    members = []
    for minutes in (25.0, 30.0, 35.0):
        t, p = _trace(SPIN_END + minutes * 60.0)
        members.append((t, p, t[-1]))
    old = sr.member_tail_reference(members)
    assert old["with_tail"] == 0 and old["hr_with_tail"] == 0
    assert old["tails5"] == 0 and old["pulsed"] == 0          # no Stop: no pulse count
    ref = sr.member_tail_reference(members, STOP)
    assert ref["n"] == 3 and ref["with_tail"] == 3
    assert 29 * 60 <= ref["median_s"] <= 31 * 60
    assert ref["hr_with_tail"] == 0 and ref["hr_median_s"] == 0.0
    assert ref["tails5"] == 3 and ref["pulsed"] == 3
    flat = [(t, [1.0 if x >= SPIN_END else w for x, w in zip(t, p)], d) for t, p, d in members]
    assert sr.member_tail_reference(flat, STOP)["pulsed"] == 0


def test_only_a_washing_machine_reads_the_tail_by_its_shape() -> None:
    store = SimpleNamespace(stop_threshold_w=STOP, device_type="washing_machine")
    assert ProfileStore._shape_tail_w(store) == STOP  # noqa: SLF001
    for device_type in ("dryer", "washer_dryer", "dishwasher"):
        store.device_type = device_type
        assert ProfileStore._shape_tail_w(store) is None  # noqa: SLF001
    store.device_type, store.stop_threshold_w = "washing_machine", None
    assert ProfileStore._shape_tail_w(store) is None  # noqa: SLF001


# --- element 19 -------------------------------------------------------------------


class _Store:
    def __init__(self, refs: dict[str, dict[str, Any]]) -> None:
        self._refs = refs

    def get_profiles(self) -> dict[str, Any]:
        return dict.fromkeys(self._refs)

    def get_envelope(self, name: str) -> dict[str, Any]:
        return {"tail_ref": self._refs[name]}


def _ref(n: int, with_tail: int, median: float, hr: tuple[int, float] | None,
         tails5: int = 0, pulsed: int = 0) -> dict[str, Any]:
    out = {"n": n, "with_tail": with_tail, "median_s": median, "tails5": tails5, "pulsed": pulsed}
    if hr is not None:
        out["hr_with_tail"], out["hr_median_s"] = hr
    return out


def test_tail_evidence_tells_the_three_kinds_of_device_apart() -> None:
    # #486-like: heater-relative tails everywhere, and they pulse.
    miele = _Store({"A": _ref(8, 8, 1700.0, (8, 1700.0), 8, 8),
                    "B": _ref(5, 5, 1600.0, (5, 1600.0), 5, 4)})
    assert progress.anticrease_tail_evidence(miele, "washing_machine") == (True, True)
    # #541-like: only the shape finds most tails (one profile of three has a
    # heater-relative one, as on the export: 1 of 16); 4 of 10 pulse.
    w1 = _Store({"A": _ref(22, 14, 130.0, (4, 0.0), 7, 3),
                 "B": _ref(3, 3, 335.0, (2, 165.0), 2, 1),
                 "C": _ref(4, 3, 238.0, (0, 0.0), 1, 0)})
    assert progress.anticrease_tail_evidence(w1, "washing_machine") == (True, False)
    assert progress.anticrease_tail_evidence(w1, "washing_machine", "A") == (True, False)
    # A match to B: item 9 arms it by B's own heater-relative tail (element 18's
    # profile half), so the shape rule's quiet-trace clock stays out of it.
    assert progress.anticrease_tail_evidence(w1, "washing_machine", "B") == (True, True)
    assert progress.anticrease_tail_evidence(w1, "washing_machine", "missing") == (True, False)
    # A washer that ends in plain standby: tails, never a pulse.
    plain = _Store({"A": _ref(10, 8, 300.0, (8, 300.0), 6, 0)})
    assert progress.anticrease_tail_evidence(plain, "washing_machine") == (False, True)
    # An envelope from before #541: its figures are the heater-relative ones.
    legacy = _Store({"A": {"n": 4, "with_tail": 4, "median_s": 900.0}})
    assert progress.anticrease_tail_evidence(legacy, "washing_machine") == (False, True)
    assert progress.anticrease_tail_evidence(miele, "dryer") is None
    assert progress.anticrease_tail_evidence(object(), "washing_machine") is None


# --- the live event -----------------------------------------------------------------


def test_rinse_turns_after_an_intermediate_spin_are_not_the_tail() -> None:
    """A change-reporting plug sees the rinse after an intermediate spin as a 2 W
    base with 140 W turns; without the ceiling it read as the tail (on the export,
    armed, three runs finalised 12-26 min early)."""
    t, p = _trace(INTER_END + 420.0, rinse_turns=True)
    loose = sr.programme_end_quiet(
        t, p, STOP * ANTI_CREASE_PROGRAMME_END_QUIET_FACTOR, 400.0,
        ANTI_CREASE_PROGRAMME_END_SPIN_GAP_S, head_s=ANTI_CREASE_PROGRAMME_END_QUIET_S,
        head_w=STOP * ANTI_CREASE_PROGRAMME_END_HEAD_FACTOR,
    )
    assert loose is not None and loose[0] < INTER_END + 60.0
    assert _peq(t, p) is None
    t, p = _trace(SPIN_END + 420.0, spin_w=200.0)
    found = _peq(t, p)
    assert found is not None and abs(found[0] - SPIN_END) <= 60.0


def test_a_sparse_plug_on_a_pulsing_device_waits_for_pulses_or_15_min() -> None:
    """15 s readings and a flat tail: on a device whose tails pulse, a quiet stretch
    without pulses may be a rinse the plug cannot see. Without the evidence (a
    washer whose tails never pulse) the event fires as before."""
    early = SPIN_END + 420.0
    t, p = _trace(early, step=15.0, spin_w=200.0, tail="flat")
    assert _peq(t, p) is not None
    assert _peq(t, p, need_pulses=True) is None
    late = SPIN_END + ANTI_CREASE_PROGRAMME_END_NO_PULSE_QUIET_S + 60.0
    t, p = _trace(late, step=15.0, spin_w=200.0, tail="flat")
    assert _peq(t, p, need_pulses=True) is not None
    # With the pulses the tail is accepted at once.
    t, p = _trace(early, step=3.0, spin_w=200.0)
    assert _peq(t, p, need_pulses=True) is not None


# --- the detector ---------------------------------------------------------------------


def _config() -> CycleDetectorConfig:
    return CycleDetectorConfig(
        min_power=5.0, off_delay=150, device_type="washing_machine",
        stop_threshold_w=STOP, start_threshold_w=STOP,
        anti_wrinkle_enabled=True, anti_wrinkle_max_power=400.0,
        anti_wrinkle_max_duration=60.0,
    )


def _replay(*, step: float, expected: float, tail_s: float | None,
            evidence: tuple[bool, bool] | None, until: float, **kw: Any) -> float | None:
    """Seconds into the run the detector entered anti-wrinkle, or None."""
    states: list[tuple[float, str]] = []
    clock = {"t": 0.0}
    det = CycleDetector(config=_config(),
                        on_state_change=lambda _o, n: states.append((clock["t"], n)),
                        on_cycle_end=lambda _d: None)
    t = 0.0
    while t <= until:
        clock["t"] = t
        det.process_reading(_w1(t, **kw), BASE + timedelta(seconds=t))
        if det.state in (STATE_RUNNING, STATE_PAUSED, STATE_ENDING):
            det.update_match(MatchContext(
                profile_name="Soak", confidence=0.7, expected_duration=expected,
                programme_tail_s=tail_s, tail_evidence=evidence,
            ))
        t += step
    return next((x for x, s in states if s == STATE_ANTI_WRINKLE), None)


def test_a_soak_matched_to_a_shorter_profile_is_not_closed_mid_rinse() -> None:
    """The reporter's soak runs: the match's expected ends inside the rinse. Unarmed
    (HEAD on this washer) the 0.98 x expected clock finalised there; armed by the
    tail's shape the event waits for the final spin. Since item 741 the unarmed
    clock asks for the tail's rest too, so it waits past the rinse as well; with the
    rest test answering "rests" it closes mid-rinse as before."""
    expected = 3600.0          # 0.98 x expected = 58.8 min, the rinse runs to 65 min
    unarmed = _replay(step=3.0, expected=expected, tail_s=None, evidence=None,
                      until=SPIN_END + 900.0, spin_w=200.0)
    assert unarmed is not None and unarmed >= SPIN_END
    with patch.object(CycleDetector, "_anticrease_rest_pending", return_value=False):
        no_rest_test = _replay(step=3.0, expected=expected, tail_s=None, evidence=None,
                               until=SPIN_END + 900.0, spin_w=200.0)
    assert no_rest_test is not None and no_rest_test < SPIN_END - 300.0
    armed = _replay(step=3.0, expected=expected, tail_s=0.0, evidence=(True, False),
                    until=SPIN_END + 900.0, spin_w=200.0)
    assert armed is not None and SPIN_END + ANTI_CREASE_PROGRAMME_END_QUIET_S <= armed
    assert armed <= SPIN_END + 420.0


def test_where_only_the_shape_arms_and_the_event_is_blind_the_clock_opens_on_quiet() -> None:
    """A 15 s plug and a 175 W final spin: the heater-relative live end never reads
    this trace. Armed by the shape alone the clock HEAD used still finalises, once
    the trace is quiet; armed by item 9 (the #486 rule) it never does."""
    expected = SPIN_END + 120.0
    at = _replay(step=15.0, expected=expected, tail_s=0.0, evidence=(True, False),
                 until=SPIN_END + 1200.0)
    assert at is not None and SPIN_END + ANTI_CREASE_PROGRAMME_END_QUIET_S <= at
    assert at <= SPIN_END + 480.0
    assert _replay(step=15.0, expected=expected, tail_s=0.0, evidence=(True, True),
                   until=SPIN_END + 1200.0) is None


def test_element_19_survives_a_snapshot() -> None:
    det = CycleDetector(_config(), lambda _o, _n: None, lambda _d: None)
    det.process_reading(200.0, BASE)
    det.process_reading(2100.0, BASE + timedelta(seconds=30))
    det.update_match(MatchContext("P", 0.7, 3600.0, programme_tail_s=0.0,
                                  tail_evidence=(True, False)))
    other = CycleDetector(_config(), lambda _o, _n: None, lambda _d: None)
    other.restore_state_snapshot(det.get_state_snapshot())
    assert other._matched_tail_evidence == (True, False)  # noqa: SLF001
    det.update_match(MatchContext("P", 0.7, 3600.0, tail_evidence="junk"))
    assert det._matched_tail_evidence is None  # noqa: SLF001


def test_both_producers_send_element_19() -> None:
    """The manager and the Playground build element 19 with the same function."""
    root = Path(__file__).resolve().parents[1] / "custom_components" / "ha_washdata"
    for name in ("manager.py", "playground.py"):
        assert "anticrease_tail_evidence(" in (root / name).read_text(encoding="utf-8"), name


# --- the reporter's export (cycle_data/, maintainer-local) --------------------------

_REPO = Path(__file__).resolve().parent.parent
_EXPORT = _REPO / "cycle_data" / "github_issues" / "541" / "export.json.gz"
_SOAK = ("91cfd05ecba5", "66027bdb81cb", "7af881ac9f3c")
_DENSE_KB = ("e4e6bd329d64", "20aebe559860")


@pytest.mark.slow
@pytest.mark.skipif(not _EXPORT.exists(), reason="reporter export not in cycle_data/")
def test_the_reporters_soak_runs_are_not_closed_early(tmp_path, monkeypatch) -> None:
    """LOO, anti-wrinkle on (as the reporter tried it): the three soak runs HEAD
    closed 18.5-20.8 min early stay one cycle with no early anti-crease finalise;
    the dense KB30 / KB60 runs finalise within 6 min of their programme end (HEAD:
    +27.4 / +63.6 min)."""
    path = tmp_path / "export.json"
    with gzip.open(_EXPORT, "rb") as src, path.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    sys.path.insert(0, str(_REPO / "devtools"))
    import end_gate_eval  # noqa: E402  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr(end_gate_eval, "_export_key", lambda _p: "github_issues/541")
    end_gate_eval._setup_replay(False, False)  # noqa: SLF001
    cycles = json.loads(path.read_text(encoding="utf-8"))["data"]["past_cycles"]
    want = {i for i, c in enumerate(cycles) if str(c.get("id"))[:12] in _SOAK + _DENSE_KB}
    rows = {r["id"]: r for _ci, r in end_gate_eval._replay_export(  # noqa: SLF001
        path, False, True, only=frozenset(want), all_formats=True, anti_wrinkle="force",
    )}
    for cid in _SOAK:
        row = rows[cid]
        assert row["detected_count"] == 1 and not row["ac_early"], row
        assert row["first_end_s"] is not None and row["first_end_s"] >= row["prog_end_s"] - 60.0, row
    for cid in _DENSE_KB:
        row = rows[cid]
        assert row["ac_final_s"] is not None, row
        assert row["first_end_s"] - row["prog_end_s"] <= 360.0, row


@pytest.mark.parametrize("t, p, pulses", [
    # PR #558 review (round 9): one burst reported every 20 s is 45 s long, no pulse.
    ([0, 20, 40, 45], [20, 20, 20, 0], 0),
    ([0, 5, 10, 45], [20, 20, 20, 0], 0),
    # A sparse plug's genuine burst of at most 30 s still counts.
    ([0, 15, 25], [60, 60, 3], 1),
    ([0, 20, 40, 55, 70], [60, 3, 60, 60, 3], 2),
    # The second burst runs 40 s (40 -> 80): only the first is a pulse.
    ([0, 20, 40, 60, 80], [60, 3, 60, 60, 3], 1),
])
def test_a_sparse_report_does_not_shorten_a_burst(t, p, pulses) -> None:
    assert sr.short_pulses(t, p, 10.0, 30.0) == pulses


def test_the_pulse_habit_does_not_depend_on_the_row_order() -> None:
    """PR #558 review round 10: the end finders sort the trace, the pulse count read
    the last ROW as the latest reading; an import keeping its list order moved one
    quiet reading earlier and the same member lost its pulse habit."""
    t, p = _trace(SPIN_END + 250, step=3.0)
    t.append(SPIN_END + 400)
    p.append(1.0)
    ordered = sr.member_tail_reference([(t, p, t[-1])], quiet_w=STOP)
    t2, p2 = t[:-1], p[:-1]
    t2.insert(len(t2) - 20, t[-1])
    p2.insert(len(p2) - 20, p[-1])
    shuffled = sr.member_tail_reference([(t2, p2, t[-1])], quiet_w=STOP)
    assert ordered["pulsed"] == 1
    assert shuffled == ordered


def _sparse_tail_trace() -> tuple[list[float], list[float]]:
    t = [float(x) for x in range(0, 561, 10)]
    p = [2300.0 if x < 200 else 200.0 for x in t]
    t += [590.0, 650.0, 710.0]
    p += [100.0, 100.0, 100.0]
    t += [float(x) for x in range(770, 1001, 10)]
    p += [1.0] * (len(t) - len(p))
    return t, p


def test_sparse_activity_after_the_end_is_not_the_tail() -> None:
    """PR #558 review round 10: 100 W read at 590, 650 and 710 s, quiet from 770.
    Each capped hold looked like a short burst, so the end landed at 620 s and the
    120 s of drum after it counted as tail."""
    t, p = _sparse_tail_trace()
    assert sr.quiet_tail_end_s(t, p, 5.0) is None


def test_short_pulses_after_the_end_are_still_a_tail() -> None:
    t, p = _trace(SPIN_END + 600, step=3.0)
    end = sr.quiet_tail_end_s(t, p, STOP)
    assert end is not None and abs(end - SPIN_END) < 10
