# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PR #558 review round 42, store group: reproducers for the fixed findings."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from custom_components.ha_washdata.const import (
    CONF_OFF_DELAY,
    CONF_WATCHDOG_INTERVAL,
    DOMAIN,
)
from custom_components.ha_washdata.profile_store import ProfileStore, raw_cycle_durations
from custom_components.ha_washdata.suggestion_engine import (
    CorrectionVerdict,
    SuggestionEngine,
)
from tests.test_import_selective import _cyc, _payload, mock_hass, store  # noqa: F401 - fixtures


# --- Profile duration without an envelope ------------------------------------------

@pytest.mark.parametrize("bad", ["bad", float("nan"), -5, 10**400], ids=["text", "nan", "negative", "overflow"])
def test_an_unusable_correction_falls_back_to_the_stored_length(bad: Any) -> None:
    """A correction no length reads from dropped the whole run: an only run left the
    profile's average where it was."""
    assert raw_cycle_durations([{"duration": 600, "manual_duration": bad}]) == [600.0]


def test_a_valid_correction_still_wins() -> None:
    assert raw_cycle_durations([{"duration": 600, "manual_duration": 900}]) == [900.0]


# --- Replace real history -------------------------------------------------------------

_START = "2026-06-01T00:00:00+00:00"


async def _seed_local_run(store: ProfileStore) -> str:  # noqa: F811
    """One local 300.0 s run at ``_START`` with a pending review; its id."""
    seed = _payload(past=[{**_cyc("seed", "Eco", 900, dur=300.0), "start_time": _START}])
    await store.async_import_data_selective(
        seed, selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine")
    local_id = store._data["past_cycles"][0]["id"]  # noqa: SLF001
    store._data["pending_feedback"] = {  # noqa: SLF001
        local_id: {"cycle_id": local_id, "detected_profile": "Eco"},
    }
    return local_id


async def test_a_replace_drops_a_local_review_a_new_run_took_the_id_of(store) -> None:  # noqa: F811
    """A backup row with no id, another trace at the same start, 300 s: normalised to
    300.0 it hashes to the local run's id, and the local review stayed on it."""
    local_id = await _seed_local_run(store)
    row = {**_cyc(None, "Eco", 1500, dur=300), "start_time": _START}
    row.pop("id")
    await store.async_import_data_selective(
        _payload(past=[row]), selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine")
    assert [c["id"] for c in store._data["past_cycles"]] == [local_id]  # noqa: SLF001
    assert local_id not in (store._data.get("pending_feedback") or {})  # noqa: SLF001


async def test_a_replace_keeps_the_review_of_a_run_the_file_brings_back(store) -> None:  # noqa: F811
    """The file's row under the same id is the same run: its review stays."""
    local_id = await _seed_local_run(store)
    row = {**_cyc(local_id, "Eco", 900, dur=300.0), "start_time": _START}
    await store.async_import_data_selective(
        _payload(past=[row]), selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine")
    assert [c["id"] for c in store._data["past_cycles"]] == [local_id]  # noqa: SLF001
    assert local_id in (store._data.get("pending_feedback") or {})  # noqa: SLF001


# --- Minimum Anomaly Length (#565) ----------------------------------------------------

def _artifact_store(hass: Any) -> tuple[ProfileStore, dict[str, Any]]:
    st = ProfileStore(hass, "r42")
    cycle = {"id": "c1", "profile_name": "P"}
    st._data["past_cycles"] = [cycle]  # noqa: SLF001
    st.async_save = AsyncMock()  # type: ignore[method-assign]
    st.artifact_min_duration_s = 30.0
    return st, cycle


async def test_a_refresh_the_minimum_changed_under_stores_no_marks(hass) -> None:
    """Lowered to 30 s and set back to 90 s while the first refresh ran: its 60 s
    mark was stored although the current minimum excludes it."""
    st, cycle = _artifact_store(hass)

    def collect(profiles=None):
        st.artifact_min_duration_s = 90.0  # saved again while this one ran
        return [(cycle, [{"type": "pause", "start": 100.0, "end": 160.0}])]

    st._collect_cycle_artifact_updates = collect  # type: ignore[method-assign]
    assert await st.async_refresh_all_cycle_artifacts() == 0
    assert "artifacts" not in cycle


async def test_a_cycle_end_refresh_the_minimum_changed_under_stores_no_marks(hass) -> None:
    st, cycle = _artifact_store(hass)

    def collect(profiles=None):
        st.artifact_min_duration_s = 90.0
        return [(cycle, [{"type": "pause", "start": 100.0, "end": 160.0}])]

    st._collect_cycle_artifact_updates = collect  # type: ignore[method-assign]
    stats = await st.async_post_cycle_refresh(["P"])
    assert stats["refreshed_artifacts"] == 0
    assert "artifacts" not in cycle


async def test_a_refresh_on_the_current_minimum_still_stores_its_marks(hass) -> None:
    st, cycle = _artifact_store(hass)
    marks = [{"type": "pause", "start": 100.0, "end": 160.0}]
    st._collect_cycle_artifact_updates = lambda profiles=None: [(cycle, marks)]  # type: ignore[method-assign]
    assert await st.async_refresh_all_cycle_artifacts() == 1
    assert cycle["artifacts"] == marks


# --- Programme tail (end gate input) --------------------------------------------------

class _TailStore:
    def __init__(self, ref: dict[str, Any]) -> None:
        self._env = {"tail_ref": ref}

    def get_profiles(self) -> dict[str, Any]:
        return {"P": {}}

    def get_envelope(self, _name: str) -> dict[str, Any]:
        return self._env


@pytest.mark.parametrize("median", [float("nan"), "nan", float("inf")])
def test_a_non_finite_tail_median_is_unreadable(median: Any) -> None:
    """``float("nan")`` passed and read as "no tail habit", which let the shape clock
    run; ``"bad"`` took the conservative unreadable path."""
    from custom_components.ha_washdata.progress import anticrease_tail_evidence

    ref = {"n": 8, "hr_with_tail": 8, "hr_median_s": median}
    out = anticrease_tail_evidence(_TailStore(ref), "washing_machine", "P")
    assert out is not None and out[1] is True


def test_a_finite_short_tail_median_is_still_a_vote_against_a_habit() -> None:
    from custom_components.ha_washdata.progress import anticrease_tail_evidence

    ref = {"n": 8, "hr_with_tail": 8, "hr_median_s": 30.0}
    out = anticrease_tail_evidence(_TailStore(ref), "washing_machine", "P")
    assert out is not None and out[1] is False


# --- Cadence suggestions beside a failed Off Delay check -------------------------------

_PAUSES = (90, "Sized to outlast real pauses", "suggestion.reason.off_delay_pauses", {})
_HELD = {
    "value": 75, "reason": "Sized to outlast real pauses",
    "reason_key": "suggestion.reason.off_delay_pauses", "reason_params": {},
    "owner": "operational",
}


def _boom(self: SuggestionEngine, _values: Any) -> CorrectionVerdict:
    if self._raise_check_errors:  # noqa: SLF001
        raise RuntimeError("split scan failed")
    return CorrectionVerdict(False, "error")


async def _pump(hass: Any, setup_washdata_entry: Any, monkeypatch: Any) -> Any:
    entry = await setup_washdata_entry(device_type="pump", options={CONF_OFF_DELAY: 180})
    await hass.async_block_till_done()
    lm = hass.data[DOMAIN][entry.entry_id].learning_manager
    lm.profile_store._data.setdefault("suggestions", {})[CONF_OFF_DELAY] = dict(_HELD)  # noqa: SLF001
    monkeypatch.setattr(SuggestionEngine, "generate_standby_floor_suggestions", lambda self: {})
    monkeypatch.setattr(SuggestionEngine, "generate_start_threshold_suggestions", lambda self: {})
    monkeypatch.setattr(
        SuggestionEngine, "_suggest_off_delay_from_pauses", lambda self, *a, **k: _PAUSES
    )
    monkeypatch.setattr(SuggestionEngine, "check_correction", _boom)
    return lm


async def test_a_refresh_keeps_the_cadence_when_only_the_off_delay_check_raises(
    hass: Any, setup_washdata_entry: Any, monkeypatch: Any
) -> None:
    """The strict job raised out of the whole operational pass, so the Watchdog
    Interval it had already worked out was never published."""
    lm = await _pump(hass, setup_washdata_entry, monkeypatch)
    with patch.object(lm, "cadence", return_value=(100.0, 40.0)):
        await lm.async_refresh_suggestions()
        await hass.async_block_till_done()
    stored = lm.profile_store.get_suggestions() or {}
    assert (stored.get(CONF_WATCHDOG_INTERVAL) or {}).get("value") == 101
    assert (stored.get(CONF_OFF_DELAY) or {}).get("value") == 75  # kept as it was


async def test_a_cycle_end_pass_keeps_the_cadence_when_only_the_off_delay_check_raises(
    hass: Any, setup_washdata_entry: Any, monkeypatch: Any
) -> None:
    lm = await _pump(hass, setup_washdata_entry, monkeypatch)
    with patch.object(lm, "cadence", return_value=(100.0, 40.0)):
        lm._update_operational_suggestions()  # noqa: SLF001
        await hass.async_block_till_done()
    stored = lm.profile_store.get_suggestions() or {}
    assert (stored.get(CONF_WATCHDOG_INTERVAL) or {}).get("value") == 101
    assert (stored.get(CONF_OFF_DELAY) or {}).get("value") == 75


async def test_a_manual_analysis_still_reports_the_failed_off_delay_check(
    hass: Any, setup_washdata_entry: Any, monkeypatch: Any
) -> None:
    lm = await _pump(hass, setup_washdata_entry, monkeypatch)
    with patch.object(lm, "cadence", return_value=(100.0, 40.0)), \
            pytest.raises(RuntimeError, match="split scan failed"):
        await lm.async_run_full_analysis()
