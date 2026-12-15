# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PR #558 review (r15): a Playground what-if Stop Threshold must read the washer
tail references at that threshold, as the live store rebuilds them when it is
saved (#541). The replay changed the detector's Stop and kept reading the
envelopes built at the stored one, so a 3 W quiet plateau that qualifies as a tail
at 5 W was no tail in the replay's countdown and end gate.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

from custom_components.ha_washdata import playground, progress, spin_rhythm
from custom_components.ha_washdata.const import CONF_STOP_THRESHOLD_W
from custom_components.ha_washdata.cycle_detector import CycleDetectorConfig
from custom_components.ha_washdata.profile_store import ProfileStore

START = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc).isoformat()


def _cycle(cid: str) -> dict[str, Any]:
    # 10 min of drum at 50 W, then 10 min of a 3 W plateau: over 4% of the drum, so
    # the heater-relative rule finds no tail and only the Stop Threshold decides.
    pts = [[float(t), 50.0 if t < 600 else 3.0] for t in range(0, 1201, 10)]
    return {
        "id": cid, "start_time": START, "duration": 1200.0, "status": "completed",
        "profile_name": "Cottons", "power_data": pts,
    }


def _store() -> ProfileStore:
    store = ProfileStore(MagicMock(), "sim")
    store.device_type = "washing_machine"
    store.energy_mode = "integrated"
    store.stop_threshold_w = 2.0
    cycles = [_cycle("a"), _cycle("b"), _cycle("c")]
    store._data["past_cycles"] = cycles  # noqa: SLF001
    store._data["profiles"] = {"Cottons": {"avg_duration": 1200.0}}  # noqa: SLF001
    members = store._envelope_members(cycles)[1]  # noqa: SLF001
    store._data["envelopes"] = {  # noqa: SLF001
        "Cottons": {"tail_ref": spin_rhythm.member_tail_reference(members, 2.0)},
    }
    return store


def _sim(store: ProfileStore, override: dict[str, Any] | None) -> Any:
    cfg = CycleDetectorConfig(
        min_power=2.0, off_delay=120, device_type="washing_machine",
        start_threshold_w=3.0, stop_threshold_w=2.0,
    )
    return playground._DetailSim(  # noqa: SLF001
        _cycle("replayed"), cfg, override, store, {}, None, compute_series=False,
    )


def test_the_stored_tail_ref_has_no_tail_at_two_watts() -> None:
    ref = _store().get_envelope("Cottons")["tail_ref"]
    assert ref is None or ref["with_tail"] == 0


def test_an_overridden_stop_reads_the_tail_at_that_stop() -> None:
    store = _store()
    sim = _sim(store, {CONF_STOP_THRESHOLD_W: 5.0})
    ref = sim.store.get_envelope("Cottons")["tail_ref"]
    assert ref is not None and ref["with_tail"] == 3
    assert progress.programme_tail_s(sim.store, "Cottons", "washing_machine") > 0
    # The stored envelope is left as it was.
    stored = store.get_envelope("Cottons")["tail_ref"]
    assert stored is None or stored["with_tail"] == 0


def test_an_unchanged_stop_reads_the_stored_envelope() -> None:
    store = _store()
    sim = _sim(store, {CONF_STOP_THRESHOLD_W: 2.0})
    assert sim.store.get_envelope("Cottons") is store.get_envelope("Cottons")
    assert _sim(store, None).store.get_envelope("Cottons") is store.get_envelope("Cottons")


def test_a_zero_stop_reads_no_shape_tail_as_live_builds_none() -> None:
    """PR #558 review round 18: at 0 W the live store finds no tail by its shape,
    but the replay kept the stored envelope built at the base Stop."""
    store = _store()
    store.stop_threshold_w = 5.0
    members = store._envelope_members(store._data["past_cycles"])[1]  # noqa: SLF001
    store._data["envelopes"]["Cottons"]["tail_ref"] = spin_rhythm.member_tail_reference(members, 5.0)  # noqa: SLF001
    assert store.get_envelope("Cottons")["tail_ref"]["with_tail"] == 3
    cfg = CycleDetectorConfig(
        min_power=2.0, off_delay=120, device_type="washing_machine",
        start_threshold_w=6.0, stop_threshold_w=5.0,
    )
    sim = playground._DetailSim(  # noqa: SLF001
        _cycle("replayed"), cfg, {CONF_STOP_THRESHOLD_W: 0.0}, store, {}, None, compute_series=False,
    )
    ref = sim.store.get_envelope("Cottons")["tail_ref"]
    assert ref == spin_rhythm.member_tail_reference(members, None)
    assert ref is None or ref["with_tail"] == 0
