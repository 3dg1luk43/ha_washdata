# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PR #558 review round 42, detector group (register item 812)."""
from __future__ import annotations

from typing import Any

from custom_components.ha_washdata.button import _presses, _presses_by_scope

FINISH = "button.washer_finish"
SCOPE: dict[str, set[str]] = {"area_id": {"laundry"}, "floor_id": set(), "label_id": set()}
NEEDLES = {FINISH}


# ── Repairs: a Jinja comment makes an action name a template (body button.py 272) ──


def test_an_action_name_with_a_jinja_comment_is_a_press() -> None:
    """HA reads ``{#`` as a template delimiter, so ``button.{# note #}press``
    renders to ``button.press``; both scans rejected it before parsing."""
    step = {"actions": [{"action": "button.{# note #}press", "target": {"entity_id": FINISH}}]}
    assert _presses(step, {FINISH}) is True
    scoped = {"actions": [{"action": "button.{# note #}press", "target": {"area_id": "laundry"}}]}
    assert _presses_by_scope(scoped, SCOPE, NEEDLES) is True


def test_a_commented_other_action_is_still_not_a_press() -> None:
    step = {"actions": [{"action": "light.{# note #}turn_on", "target": {"entity_id": FINISH}}]}
    assert _presses(step, {FINISH}) is False


# ── Repairs: repeat.for_each is data, not an action (body button.py 425) ──


def _repeat(sequence: list[dict[str, Any]]) -> dict[str, Any]:
    return {"actions": [{"repeat": {
        "for_each": [{"action": "button.press", "target": {"area_id": "laundry"}},
                     {"action": "button.press", "target": {"entity_id": FINISH}}],
        "sequence": sequence,
    }}]}


def test_a_press_shaped_for_each_item_is_not_a_press() -> None:
    config = _repeat([{"delay": 5}])
    assert _presses(config, {FINISH}) is False
    assert _presses_by_scope(config, SCOPE, NEEDLES) is False


def test_a_press_in_the_repeat_sequence_is_still_listed() -> None:
    config = _repeat([{"action": "button.press", "target": {"entity_id": FINISH}}])
    assert _presses(config, {FINISH}) is True
    scoped = _repeat([{"action": "button.press", "target": {"area_id": "laundry"}}])
    assert _presses_by_scope(scoped, SCOPE, NEEDLES) is True


# ── Finish / Cancel: the filed peak includes a recovered throttled report (body
# cycle_detector.py 7337) ──

from datetime import timedelta  # noqa: E402

import pytest  # noqa: E402

from tests.test_item_753_finish import T0 as T753, run  # noqa: E402,F401 - fixture


@pytest.mark.parametrize("press", ["finish", "cancel"])
def test_the_filed_peak_includes_a_recovered_throttled_report(run, press) -> None:  # noqa: F811
    """A washer peaks at 100 W; the throttle drops a 500 W report at 655 s. The
    end keeps that report in the trace, but filed ``max_power`` 100 W."""
    r = run("washing_machine", matched=False)
    r.feed(100.0, 500.0)
    r.feed(0.0, 640.0)
    r.det.note_dropped_report(500.0, T753 + timedelta(seconds=655.0))
    r.feed(0.0, 700.0)
    r.t = 700.0
    assert (r.det.user_stop() if press == "finish" else r.det.user_cancel()) is True
    end = r.ends[0]
    assert max(p for _t, p in end["power_data"]) == pytest.approx(500.0)
    assert end["max_power"] == pytest.approx(500.0)


def test_a_cancel_without_a_dropped_report_keeps_the_live_peak(run) -> None:  # noqa: F811
    r = run("washing_machine", matched=False)
    r.feed(100.0, 500.0)
    r.feed(0.0, 700.0)
    r.t = 700.0
    assert r.det.user_cancel() is True
    assert r.ends[0]["max_power"] == pytest.approx(100.0)


# ── Options form: the sidebar box shows what the sidebar does (body config_flow.py
# 355) ──


async def _ha_hide_left_on_disk(hass, monkeypatch):  # noqa: ANN001, ANN202
    """HA's own panel settings still hide WashData (its removal never reached the
    disk before a restart), while WashData's saved choice is Show."""
    from homeassistant.components import frontend as ha_frontend  # noqa: PLC0415
    from homeassistant.helpers.storage import Store  # noqa: PLC0415

    from custom_components.ha_washdata import frontend as wd_frontend  # noqa: PLC0415

    monkeypatch.setattr(ha_frontend, "DATA_PANELS_CONFIG", "t_panels_config", raising=False)
    monkeypatch.setattr(ha_frontend, "DATA_PANELS_STORE", "t_panels_store", raising=False)
    store = Store(hass, 1, "t_frontend_panels")
    saved = {wd_frontend.PANEL_URL_PATH: {"show_in_sidebar": False}}
    await store.async_save(saved)
    hass.data["t_panels_config"] = {k: dict(v) for k, v in saved.items()}
    hass.data["t_panels_store"] = store
    return store


def _sidebar_default(result) -> bool:  # noqa: ANN001
    return next(
        k.default() for k in result["data_schema"].schema
        if getattr(k, "schema", None) == "show_in_sidebar"
    )


async def test_the_form_shows_the_sidebar_has_own_hide(
    hass, setup_washdata_entry, monkeypatch
) -> None:
    """A restart after HA's panel settings refused the removal of its hide: the
    form showed Show (WashData's choice), the link stayed hidden, and submitting
    the form unchanged did not retry. The form shows the link hidden; ticking
    Show writes it and drops HA's hide."""
    from homeassistant.helpers.storage import Store  # noqa: PLC0415

    from custom_components.ha_washdata.ws_api import panel_in_sidebar  # noqa: PLC0415

    entry = await setup_washdata_entry()
    assert panel_in_sidebar(hass) is True
    await _ha_hide_left_on_disk(hass, monkeypatch)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _sidebar_default(result) is False
    defaults = {
        k.schema: (k.default() if callable(k.default) else k.default)
        for k in result["data_schema"].schema if hasattr(k, "default")
    }
    await hass.config_entries.options.async_configure(
        result["flow_id"], {**defaults, "show_in_sidebar": True}
    )
    await hass.async_block_till_done()
    on_disk = await Store(hass, 1, "t_frontend_panels").async_load()
    assert on_disk == {}


async def test_without_has_own_hide_the_form_shows_washdatas_choice(
    hass, setup_washdata_entry
) -> None:
    entry = await setup_washdata_entry()
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _sidebar_default(result) is True
    hass.config_entries.options.async_abort(result["flow_id"])


# ── Card finish time: the state sensor says when the run started (body
# ha-washdata-card.js 1309) ──


async def test_the_state_sensor_says_when_the_run_started(hass, setup_washdata_entry) -> None:
    """A card opened mid-run read a return to running as a countdown restart: it
    could not tell an ordinary pause it never saw from the start. The state
    sensor now gives the run's start (``started_at``), beside ``resumed_at``."""
    from datetime import timedelta  # noqa: PLC0415

    from homeassistant.helpers import entity_registry as er  # noqa: PLC0415

    from custom_components.ha_washdata.const import DOMAIN  # noqa: PLC0415
    from custom_components.ha_washdata.time_utils import utc_now  # noqa: PLC0415

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    det = manager.detector
    state_id = er.async_get(hass).async_get_entity_id("sensor", DOMAIN, f"{entry.entry_id}_washer_state")
    start = utc_now() - timedelta(minutes=40)
    det._current_cycle_start = start  # noqa: SLF001
    det._state = "paused"  # noqa: SLF001
    manager._notify_update()  # noqa: SLF001
    await hass.async_block_till_done()
    assert hass.states.get(state_id).attributes.get("started_at") == start.isoformat()
    det._state = "off"  # noqa: SLF001
    det._current_cycle_start = None  # noqa: SLF001
    manager._notify_update()  # noqa: SLF001
    await hass.async_block_till_done()
    assert "started_at" not in hass.states.get(state_id).attributes
