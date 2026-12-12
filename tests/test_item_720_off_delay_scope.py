# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Register item 720: the Off Delay suggestion stays on pumps and Threshold Devices only.

On a pump it is the only automatic route below the 180 s default, on a Threshold
Device the end settings are the whole end model, and the recorded corpus behind
retiring it everywhere else covers neither. Not while a correction is pending (fix
first, tune after), and judged by the split check instead of the joint one.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from custom_components.ha_washdata.const import CONF_OFF_DELAY, CONF_STOP_THRESHOLD_W
from custom_components.ha_washdata.suggestion_engine import (
    CorrectionVerdict,
    SuggestionEngine,
    is_live_suggestion,
)

_PAUSES = (75, "Sized to outlast real pauses", "suggestion.reason.off_delay_pauses", {})
_FIX = {"value": 2.75, "owner": "standby_floor", "corrective": True}


def _engine(device_type: str, stored: dict[str, Any] | None = None) -> SuggestionEngine:
    store = MagicMock()
    store.get_past_cycles.return_value = []
    store.get_profiles.return_value = {}
    store.get_suggestions.return_value = dict(stored or {})
    return SuggestionEngine(None, "e", store, device_type=device_type).for_job(options={})


@pytest.mark.parametrize("device_type, offered", [
    ("pump", True), ("other", True), ("washing_machine", False), ("dishwasher", False),
    ("dryer", False), ("washer_dryer", False), ("generic", False),
])
def test_only_pumps_and_threshold_devices_get_it(monkeypatch, device_type, offered) -> None:
    eng = _engine(device_type)
    monkeypatch.setattr(eng, "_suggest_off_delay_from_pauses", lambda *a, **k: _PAUSES)
    monkeypatch.setattr(eng, "check_correction", lambda values: CorrectionVerdict(True, "ok"))
    assert (CONF_OFF_DELAY in eng.generate_operational_suggestions(10.0, 5.0)) is offered


def test_not_while_a_correction_is_pending(monkeypatch) -> None:
    eng = _engine("pump", {CONF_STOP_THRESHOLD_W: _FIX})
    monkeypatch.setattr(eng, "_suggest_off_delay_from_pauses", lambda *a, **k: _PAUSES)
    assert CONF_OFF_DELAY not in eng.generate_operational_suggestions(10.0, 5.0)


def test_one_that_splits_a_cycle_is_withheld(monkeypatch) -> None:
    eng = _engine("pump")
    monkeypatch.setattr(eng, "_suggest_off_delay_from_pauses", lambda *a, **k: _PAUSES)
    monkeypatch.setattr(eng, "check_correction", lambda values: CorrectionVerdict(False, "splits", 1))
    assert CONF_OFF_DELAY not in eng.generate_operational_suggestions(10.0, 5.0)


@pytest.mark.parametrize("device_type, live", [("pump", True), ("other", True), ("washing_machine", False)])
def test_a_stored_one_is_live_only_where_it_is_offered(device_type, live) -> None:
    entry = {"value": 75, "owner": "operational"}
    assert is_live_suggestion(CONF_OFF_DELAY, entry, {CONF_OFF_DELAY: entry}, device_type) is live


def test_a_stored_one_is_not_live_beside_a_correction() -> None:
    entry = {"value": 75, "owner": "operational"}
    stored = {CONF_OFF_DELAY: entry, CONF_STOP_THRESHOLD_W: _FIX}
    assert is_live_suggestion(CONF_OFF_DELAY, entry, stored, "pump") is False


async def test_a_refresh_that_withdraws_a_correction_offers_the_off_delay(
    hass: Any, setup_washdata_entry: Any, monkeypatch: Any
) -> None:
    """PR #558 review (round 9, B17): a pump's stored Stop correction made obsolete
    by a manual Stop. One refresh withdraws it and offers the pause-based Off Delay
    in the same run, rather than holding it back until the next one."""
    from unittest.mock import patch

    from custom_components.ha_washdata.const import DOMAIN

    entry = await setup_washdata_entry(device_type="pump", options={CONF_OFF_DELAY: 180})
    await hass.async_block_till_done()
    lm = hass.data[DOMAIN][entry.entry_id].learning_manager
    lm.profile_store._data.setdefault("suggestions", {})[CONF_STOP_THRESHOLD_W] = dict(_FIX)  # noqa: SLF001
    monkeypatch.setattr(SuggestionEngine, "generate_standby_floor_suggestions", lambda self: {})
    monkeypatch.setattr(SuggestionEngine, "generate_start_threshold_suggestions", lambda self: {})
    monkeypatch.setattr(SuggestionEngine, "_suggest_off_delay_from_pauses", lambda self, *a, **k: _PAUSES)
    monkeypatch.setattr(SuggestionEngine, "check_correction", lambda self, values: CorrectionVerdict(True, "ok"))
    with patch.object(lm, "cadence", return_value=(10.0, 5.0)):
        await lm.async_refresh_suggestions()
    stored = lm.profile_store.get_suggestions() or {}
    assert CONF_STOP_THRESHOLD_W not in stored
    assert (stored.get(CONF_OFF_DELAY) or {}).get("value") == 75


def test_an_off_delay_cascade_follows_the_off_delay_rule() -> None:
    """PR #558 review round 21: a stored Off Delay entry marked cascade (an import,
    an older store) took the cascade branch first and was listed on a washer and
    beside a pending correction. No pass cascades Off Delay; the type rule holds."""
    entry = {"value": 120, "cascade": True}
    assert is_live_suggestion(CONF_OFF_DELAY, entry, {CONF_OFF_DELAY: entry}, "washing_machine") is False
    assert is_live_suggestion(CONF_OFF_DELAY, entry, {CONF_OFF_DELAY: entry}, "pump") is True
