# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PR #558 review round 44, detector-data group (register item 814)."""
from __future__ import annotations

import asyncio
import os
from datetime import timedelta
from typing import Any
from unittest.mock import patch

import pytest
from homeassistant.const import CONF_NAME
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.exceptions import HomeAssistantError

from custom_components.ha_washdata import blueprint_catalog as bc
from custom_components.ha_washdata import frontend as wd_frontend
from custom_components.ha_washdata import spin_rhythm, ws_api
from custom_components.ha_washdata.const import CONF_MIN_POWER, TerminationReason
from tests.test_import_selective import _cyc, mock_hass, store  # noqa: F401 - fixtures
from tests.test_item_753_finish import T0 as T753, WASH_S, run  # noqa: F401 - fixture
from tests.test_pr558_review_r42_detector import _ha_hide_left_on_disk
from tests.test_pr558_review_r43_community_config import _TEMPLATE, _form_defaults, _item

# ── 1. cycle_detector.py 7828: a pulse an outage merge covers counts once ─────


@pytest.mark.parametrize(("press_at", "trusted"), [(207, False), (208, True)])
def test_a_pulse_a_merged_outage_covers_is_taken_off_finish_once(  # noqa: F811
    run, press_at: int, trusted: bool,
) -> None:
    """Off Delay 180 s on a dryer. An outage at +20-22 s, a 5 s pulse at +30-35 s,
    then eight 1 s outages: the ninth span merges the two oldest into +20-41 s,
    which covers the pulse. Finish at +208 s has 208 - 28 = 180 s of quiet, but
    it also took the pulse off again: 175 s, not trusted."""
    r = run("dryer", matched=False)
    r.det._config.off_delay = 180  # noqa: SLF001
    r.feed(500.0, WASH_S)
    at = lambda s: T753 + timedelta(seconds=WASH_S + s)  # noqa: E731
    outages = {20: 22, **{40 + 10 * k: 41 + 10 * k for k in range(8)}}
    s = 0
    while s < press_at:
        r.t = WASH_S + s
        if s in outages:
            r.det.mark_sensor_unavailable(at(s))
            s = outages[s]
            continue
        r.det.process_reading(60.0 if 30 <= s < 35 else 0.0, at(s))
        s += 1
    spans = r.det._unobserved_spans  # noqa: SLF001
    assert len(spans) == 8 and spans[0] == (at(20), at(41))
    assert r.det._quiet_pulse_run[1] == 5.0  # noqa: SLF001 - the pulse was accepted
    assert not r.ends
    end = r.press(WASH_S + press_at)
    assert (end["termination_reason"] == TerminationReason.USER_FINISH) is trusted


# ── 2. spin_rhythm.py 266: a zero-length hold bridges no quiet gap ────────────


def _tail_trace(dup: bool) -> tuple[list[float], list[float]]:
    """A 600 s drum, quiet from 600 s; a 10 s burst at 616 s; quiet to 1100 s.
    ``dup``: a high reading at 608 s with a quiet one at the same second."""
    t = [float(x) for x in range(0, 600, 10)]
    p = [500.0] * len(t)
    t.append(600.0)
    p.append(0.0)
    if dup:
        t += [608.0, 608.0]
        p += [500.0, 0.0]
    t += [616.0, 626.0]
    p += [500.0, 0.0]
    for x in range(636, 1101, 10):
        t.append(float(x))
        p.append(0.0)
    return t, p


def test_a_reading_held_for_no_time_bridges_no_quiet_gap() -> None:
    """The 608 s reading lasts no time, yet it bridged the drum's end (600 s) to
    the burst (616 s): the programme ended at 626 s instead of 600 s."""
    assert spin_rhythm.quiet_tail_end_s(*_tail_trace(dup=False), 10.0) == 600.0
    assert spin_rhythm.quiet_tail_end_s(*_tail_trace(dup=True), 10.0) == 600.0


def test_a_reading_held_for_some_time_still_bridges() -> None:
    t, p = _tail_trace(dup=False)
    i = t.index(616.0)
    t[i:i] = [608.0, 609.0]
    p[i:i] = [500.0, 0.0]
    assert spin_rhythm.quiet_tail_end_s(t, p, 10.0) == 626.0


# ── 3. profile_store.py 8410: a trace trimmed under six readings loses its marks


async def test_a_trim_to_five_readings_clears_the_old_marks(store) -> None:  # noqa: F811
    """A 600 s run at 10 s with a mark at 200-250 s, trimmed to 0-40 s: five
    readings pass the trim, too few to measure, and the old mark stayed."""
    from unittest.mock import AsyncMock  # noqa: PLC0415

    cycle = _cyc("c1", "P", 500, dur=600)
    cycle["artifacts"] = [{"type": "pause", "start_s": 200.0, "end_s": 250.0}]
    store._data["profiles"]["P"] = {"avg_duration": 600, "sample_cycle_id": "c1"}  # noqa: SLF001
    store._data["past_cycles"] = [cycle]  # noqa: SLF001
    store.async_save = AsyncMock()  # type: ignore[method-assign]
    with patch.object(store, "async_rebuild_envelope", AsyncMock(return_value=True)):
        assert await store.trim_cycle_power_data("c1", 0.0, 40.0)
    assert len(store.get_cycle_power_data("c1")) == 5
    assert "artifacts" not in cycle


# ── 4. profile_store.py 4122: a rollback after a wipe brings back no old row ──


async def test_a_failed_write_after_a_wipe_restores_no_row_an_older_write_evicted(store) -> None:  # noqa: F811
    """An option edit's cap evicted the oldest row and its save was still
    pending when Wipe History cleared the log; a count correction's save then
    failed and put that evicted row into the wiped history."""
    rows = [{"key": f"k{i}", "old": 0, "new": i, "timestamp": f"2026-12-01T10:{i:02d}:00+00:00"}
            for i in range(store.SETTINGS_CHANGELOG_MAX)]
    store._data["settings_changelog"] = list(rows)  # noqa: SLF001
    gate = asyncio.Event()
    calls: list[int] = []

    async def save() -> None:
        calls.append(1)
        if len(calls) == 1:
            await gate.wait()
        raise OSError("disk")

    with patch.object(store, "async_save", save):
        edit = asyncio.ensure_future(store.async_record_settings_changes(
            [{"key": "edit", "old": 1, "new": 2, "timestamp": "2026-12-02T10:00:00+00:00"}]))
        await asyncio.sleep(0)
        store._data["settings_changelog"] = []  # noqa: SLF001 - Wipe History meanwhile
        store._data["settings_sources"] = {}  # noqa: SLF001
        with pytest.raises(OSError):
            await store.async_record_settings_changes(
                [{"key": "count", "old": 1, "new": 2, "timestamp": "2026-12-02T10:01:00+00:00"}])
        assert store._data["settings_changelog"] == []  # noqa: SLF001
        gate.set()
        with pytest.raises(OSError):
            await edit
    assert store._data["settings_changelog"] == []  # noqa: SLF001


# ── 5. profile_store.py 4674: marks measured on superseded bands are dropped ──


async def test_a_refresh_a_rebuild_straddled_keeps_the_marks_on_the_new_bands(store) -> None:  # noqa: F811
    """A refresh measured on the old bands while a cycle end rebuilt them and its
    own refresh stored marks on the new ones: the older refresh replaced them.
    Its result is dropped and measured again on the current bands."""
    from unittest.mock import AsyncMock  # noqa: PLC0415

    cycle = _cyc("c1", "P", 500, dur=600)
    store._data["profiles"]["P"] = {"avg_duration": 600, "sample_cycle_id": "c1"}  # noqa: SLF001
    store._data["past_cycles"] = [cycle]  # noqa: SLF001
    store._data["envelopes"] = {"P": {"v": 1}}  # noqa: SLF001
    store.async_save = AsyncMock()  # type: ignore[method-assign]
    newer = [{"type": "pause", "start_s": 300.0, "end_s": 330.0}]
    calls: list[Any] = []

    def collect(profiles=None):  # noqa: ANN001, ANN202
        calls.append(profiles)
        if len(calls) == 1:
            store._data["envelopes"]["P"] = {"v": 2}  # noqa: SLF001 - rebuilt meanwhile
            cycle["artifacts"] = newer  # that cycle end's own refresh
            return [(cycle, [{"type": "spike", "start_s": 100.0, "end_s": 140.0}])]
        return []  # measured again on the current bands: nothing to change

    store._collect_cycle_artifact_updates = collect  # type: ignore[method-assign]
    await store.async_refresh_all_cycle_artifacts()
    assert cycle["artifacts"] == newer
    assert calls == [None, frozenset({"P"})]


async def test_a_refresh_on_unchanged_bands_still_stores_its_marks(store) -> None:  # noqa: F811
    from unittest.mock import AsyncMock  # noqa: PLC0415

    cycle = _cyc("c1", "P", 500, dur=600)
    store._data["past_cycles"] = [cycle]  # noqa: SLF001
    store._data["envelopes"] = {"P": {"v": 1}}  # noqa: SLF001
    store.async_save = AsyncMock()  # type: ignore[method-assign]
    marks = [{"type": "spike", "start_s": 100.0, "end_s": 140.0}]
    store._collect_cycle_artifact_updates = lambda profiles=None: [(cycle, marks)]  # type: ignore[method-assign]
    assert await store.async_refresh_all_cycle_artifacts() == 1
    assert cycle["artifacts"] == marks


# ── 6. config_flow.py 407: an untouched name with edge spaces renames nothing ─


async def test_a_sidebar_only_submit_keeps_a_rename_made_meanwhile(
    hass: HomeAssistant, setup_washdata_entry,
) -> None:
    """The form opened on "Laundry " (a trailing space), another form renamed the
    appliance to Utility, and this one saved only the sidebar box: the stripped
    name differed from the unstripped one it opened with, so Laundry came back."""
    entry = await setup_washdata_entry()
    hass.config_entries.async_update_entry(entry, title="Laundry ")
    res = await hass.config_entries.options.async_init(entry.entry_id)
    form = _form_defaults(res)
    assert form[CONF_NAME] == "Laundry "
    hass.config_entries.async_update_entry(entry, title="Utility")
    res = await hass.config_entries.options.async_configure(
        res["flow_id"], {**form, "show_in_sidebar": not form["show_in_sidebar"]})
    assert res["type"] is FlowResultType.CREATE_ENTRY
    assert entry.title == "Utility"

    # A deliberate edit is still written, without its edge spaces.
    res = await hass.config_entries.options.async_init(entry.entry_id)
    res = await hass.config_entries.options.async_configure(
        res["flow_id"], {**_form_defaults(res), CONF_NAME: "  Garage  "})
    assert res["type"] is FlowResultType.CREATE_ENTRY
    assert entry.title == "Garage"


# ── 7. config_flow.py 413: the baseline is what the form shows ────────────────


async def test_the_baseline_is_taken_after_the_panel_config_load(
    hass: HomeAssistant, setup_washdata_entry,
) -> None:
    """Another save set Min Power 5 W while the form waited for the panel config,
    so it showed 5 W against a 4 W baseline; a later save set 6 W, and submitting
    the untouched form wrote 5 W back."""
    entry = await setup_washdata_entry(options={CONF_MIN_POWER: 4.0})
    real = ws_api.async_load_panel_config

    async def _load_while_another_flow_saves(h: HomeAssistant) -> Any:
        hass.config_entries.async_update_entry(entry, options={**entry.options, CONF_MIN_POWER: 5.0})
        return await real(h)

    with patch.object(ws_api, "async_load_panel_config", side_effect=_load_while_another_flow_saves):
        res = await hass.config_entries.options.async_init(entry.entry_id)
    form = _form_defaults(res)
    assert form[CONF_MIN_POWER] == 5.0
    hass.config_entries.async_update_entry(entry, options={**entry.options, CONF_MIN_POWER: 6.0})
    res = await hass.config_entries.options.async_configure(res["flow_id"], form)
    assert res["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    assert entry.options[CONF_MIN_POWER] == 6.0


# ── 8. frontend.py 878: a retry leaves a newer hide set in HA ─────────────────


async def test_an_unchanged_submit_keeps_a_hide_set_in_ha_after_a_failed_removal(
    hass: HomeAssistant, setup_washdata_entry, monkeypatch,
) -> None:
    """Ticking Show dropped HA's own hide, but HA's settings refused the write.
    The administrator then hid WashData again in HA's panel editor, and an
    untouched Options submit retried the removal over that newer hide."""
    entry = await setup_washdata_entry()
    store = await _ha_hide_left_on_disk(hass, monkeypatch)
    res = await hass.config_entries.options.async_init(entry.entry_id)
    form = _form_defaults(res)
    assert form["show_in_sidebar"] is False

    class WriteError(HomeAssistantError):
        pass

    with patch("homeassistant.helpers.storage.WriteError", WriteError), patch.object(
        store, "_async_write_data", side_effect=WriteError("disk full")
    ):
        res = await hass.config_entries.options.async_configure(
            res["flow_id"], {**form, "show_in_sidebar": True})
    assert res["errors"] == {"base": "unknown"}
    assert ws_api.sidebar_apply_pending(hass)
    assert wd_frontend.ha_sidebar_override(hass) is None

    hass.data["t_panels_config"][wd_frontend.PANEL_URL_PATH] = {"show_in_sidebar": False}
    res = await hass.config_entries.options.async_init(entry.entry_id)
    form = _form_defaults(res)
    assert form["show_in_sidebar"] is False
    res = await hass.config_entries.options.async_configure(res["flow_id"], form)
    assert res["type"] is FlowResultType.CREATE_ENTRY
    assert wd_frontend.ha_sidebar_override(hass) is False
    assert not ws_api.sidebar_apply_pending(hass)

    # Ticking Show in WashData is a newer choice: it still drops HA's hide.
    res = await hass.config_entries.options.async_init(entry.entry_id)
    res = await hass.config_entries.options.async_configure(
        res["flow_id"], {**_form_defaults(res), "show_in_sidebar": True})
    assert res["type"] is FlowResultType.CREATE_ENTRY
    assert wd_frontend.ha_sidebar_override(hass) is None


# ── 9. blueprint_catalog.py 358: a directory leaks no descriptor ──────────────


def test_a_directory_at_the_installed_path_leaks_no_descriptor(tmp_path, monkeypatch) -> None:
    """``os.open`` succeeds on a directory and ``os.fdopen`` raised before the
    regular-file check, leaving the descriptor open: one per list request."""
    (tmp_path / bc.INSTALL_DIR / "done.yaml").mkdir(parents=True)
    opened: list[int] = []
    real_open = os.open

    def _open(*a: Any, **kw: Any) -> int:
        fd = real_open(*a, **kw)
        opened.append(fd)
        return fd

    monkeypatch.setattr(bc.os, "open", _open)
    state = bc.installed_state(str(tmp_path), _item(_TEMPLATE % "[{action: notify.notify}]"))
    monkeypatch.undo()
    assert state is None
    assert opened
    leaked = []
    for fd in opened:
        try:
            os.fstat(fd)
        except OSError:
            continue
        leaked.append(fd)
        os.close(fd)
    assert not leaked
