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
"""PR #558 review round 43 reproducers: the community store, the options form,
the sidebar and the automation library (item 813)."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import yaml
from homeassistant.const import CONF_NAME
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType

from custom_components.ha_washdata import blueprint_catalog as bc
from custom_components.ha_washdata import frontend as wd_frontend
from custom_components.ha_washdata import ws_api
from custom_components.ha_washdata.const import (
    CONF_DEVICE_TYPE,
    CONF_MIN_POWER,
    CONF_POWER_SENSOR,
)
from custom_components.ha_washdata.profile_store import ProfileStore
from custom_components.ha_washdata.store import StoreBridge
from tests.test_pr558_review_r39_community import _creates, _HookSession
from tests.test_pr558_review_r42_detector import _ha_hide_left_on_disk, _sidebar_default
from tests.test_store_bridge import BASE
from tests.test_store_client import _Resp, _client

# ── 2. store.py 593: a failed marker save stays pending ───────────────────────


async def test_a_failed_marker_save_is_written_at_retirement(hass: HomeAssistant) -> None:
    """The store took the recording, then the local save of its share marker
    raised. The marker stayed in memory only, with nothing pending, so a reload
    lost it and a renamed program could share the recording again."""
    ps = ProfileStore(hass, "r43_marker")
    await ps.async_add_cycle({
        "start_time": BASE.isoformat(), "duration": 3600, "status": "completed",
        "profile_name": "Cotton 40", "power_data": [[i * 60.0, 900.0] for i in range(61)],
    })
    await ps.async_save()
    cid = ps.get_past_cycles()[0]["id"]
    br = StoreBridge(hass, ps)

    with patch.object(ps._store, "async_save", side_effect=OSError("disk full")):  # noqa: SLF001
        await br._mark_shared([(cid, "s1", "p1", "Cotton 40")])  # noqa: SLF001
    await ps.async_retire()

    reloaded = ProfileStore(hass, "r43_marker")
    await reloaded.async_load()
    share = (reloaded.find_stored_cycle(cid)[0] or {}).get("store_share") or {}
    assert share.get("cycle_id") == "s1"


# ── 3. store_client.py 1967: a cancel during the last refused create ──────────

_PTS = [[0.0, 900.0], [60.0, 900.0], [120.0, 0.0]]
_DEVICE = {"applianceType": "washer", "brand": "Bosch", "model": "WAT"}


def _refused_last(flag: dict[str, bool], counted: _Resp, cancel: bool):  # noqa: ANN202
    """The counted cycle create is answered with ``counted``; the user cancels
    while the child-only retry, the last request, is pending, and it is refused."""
    def hook(_url, writes):  # noqa: ANN001
        if not _creates(writes, "cycles"):
            return None
        if len(writes) > 1:
            return counted
        flag["on"] = cancel
        return _Resp(403, "PERMISSION_DENIED")
    return hook


@pytest.mark.parametrize(
    ("counted", "unconfirmed"),
    [(_Resp(403, "PERMISSION_DENIED"), False), (_Resp(503, "UNAVAILABLE"), True)],
)
@pytest.mark.parametrize("cancel", [True, False])
async def test_a_cancel_during_the_last_refused_create_reads_cancelled(
    counted: _Resp, unconfirmed: bool, cancel: bool,
) -> None:
    flag = {"on": False}
    s = _HookSession(_refused_last(flag, counted, cancel))
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))
    c = _client(s)
    res = await c.upload_device_bundle(
        "rt", "u1", None, dict(_DEVICE),
        [{"program": "Cotton 40", "points": _PTS, "stats": {}, "qc": 3}],
        should_cancel=lambda: flag["on"],
    )
    assert not res["ok"] and res["cycle_ids"] == [], res
    if cancel:
        assert res.get("cancelled") is True and res["errors"] == [], res
    else:
        # Nobody cancelled: the refusal stays the reason.
        assert not res.get("cancelled") and res["errors"], res
    # A counted create with no answer may be in the store: its id is kept for the
    # caller's share marker either way.
    assert bool(res["results"][0]) is unconfirmed, res


# ── 4. config_flow.py 362: a refused Show stays ticked under HA's own hide ────


def _form_defaults(res: dict[str, Any]) -> dict[str, Any]:
    return {
        k.schema: (k.default() if callable(k.default) else k.default)
        for k in res["data_schema"].schema if hasattr(k, "default")
    }


async def test_a_refused_show_under_has_own_hide_stays_ticked(
    hass: HomeAssistant, setup_washdata_entry, monkeypatch,
) -> None:
    """HA's own setting hides WashData while WashData's saved choice is already
    Show. Ticking Show failed to reach the disk; the form compared the saved
    choice (Show) with the submitted one, read the failure as "saved, not
    applied" and redisplayed Hide. The refused Show stays, and resubmitting it
    writes it and drops HA's hide."""
    from homeassistant.helpers.storage import Store  # noqa: PLC0415

    entry = await setup_washdata_entry()
    assert ws_api.panel_in_sidebar(hass) is True
    await _ha_hide_left_on_disk(hass, monkeypatch)
    res = await hass.config_entries.options.async_init(entry.entry_id)
    assert _sidebar_default(res) is False
    form = _form_defaults(res)

    with patch.object(ws_api, "_save_panel_data", side_effect=OSError("disk full")):
        res = await hass.config_entries.options.async_configure(
            res["flow_id"], {**form, "show_in_sidebar": True})
    assert res["errors"] == {"base": "unknown"}
    assert _sidebar_default(res) is True, "the refused Show stays"

    res = await hass.config_entries.options.async_configure(res["flow_id"], _form_defaults(res))
    assert res["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    assert await Store(hass, 1, "t_frontend_panels").async_load() == {}


# ── 5. config_flow.py 374: a sidebar-only submit keeps another flow's sensor ──


async def test_a_sidebar_only_submit_keeps_a_sensor_changed_meanwhile(
    hass: HomeAssistant, setup_washdata_entry,
) -> None:
    """While this form's sidebar choice was being saved, another flow changed the
    power sensor; the form's write put its own, older sensor back. Only the fields
    this form changed are written, and a deliberate change still is."""
    hass.states.async_set("sensor.other_power", "0", {"unit_of_measurement": "W"})
    hass.states.async_set("sensor.third_power", "0", {"unit_of_measurement": "W"})
    entry = await setup_washdata_entry(options={CONF_MIN_POWER: 4.0})
    res = await hass.config_entries.options.async_init(entry.entry_id)
    form = _form_defaults(res)
    assert form[CONF_POWER_SENSOR] == "sensor.washer_power"
    real = ws_api.async_set_panel_in_sidebar

    async def _set_while_another_flow_writes(*a: Any, **kw: Any) -> bool:
        hass.config_entries.async_update_entry(entry, options={
            **entry.options, CONF_POWER_SENSOR: "sensor.other_power", CONF_MIN_POWER: 6.0})
        return await real(*a, **kw)

    with patch.object(ws_api, "async_set_panel_in_sidebar", side_effect=_set_while_another_flow_writes):
        res = await hass.config_entries.options.async_configure(
            res["flow_id"], {**form, "show_in_sidebar": False})
    assert res["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    assert entry.options[CONF_POWER_SENSOR] == "sensor.other_power"
    assert entry.options[CONF_MIN_POWER] == 6.0

    # A field this form did change is written, the others are left as they are.
    res = await hass.config_entries.options.async_init(entry.entry_id)
    form = _form_defaults(res)
    hass.config_entries.async_update_entry(entry, options={**entry.options, CONF_MIN_POWER: 7.0})
    res = await hass.config_entries.options.async_configure(
        res["flow_id"], {**form, CONF_POWER_SENSOR: "sensor.third_power"})
    assert res["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    assert entry.options[CONF_POWER_SENSOR] == "sensor.third_power"
    assert entry.options[CONF_MIN_POWER] == 7.0
    assert entry.options[CONF_DEVICE_TYPE] == form[CONF_DEVICE_TYPE]
    assert entry.title == form[CONF_NAME]


# ── 6. frontend.py 935: a missing read-back is no proof of a save ─────────────


async def test_a_missing_read_back_keeps_has_sidebar_save_owed(hass: HomeAssistant, monkeypatch) -> None:
    """HA's panel settings had never reached the disk, and the write that should
    put them there failed (HA's Store logs it and returns). The read-back found no
    file and counted that as saved: the save was no longer owed, and HA's other
    panel settings were lost at the next restart. A saved empty mapping still
    counts."""
    from homeassistant.components import frontend as ha_frontend  # noqa: PLC0415
    from homeassistant.helpers.storage import Store  # noqa: PLC0415

    monkeypatch.setattr(ha_frontend, "DATA_PANELS_CONFIG", "t_panels_config", raising=False)
    monkeypatch.setattr(ha_frontend, "DATA_PANELS_STORE", "t_panels_store", raising=False)
    store = Store(hass, 1, "t_frontend_panels_r43")
    hass.data["t_panels_config"] = {"energy": {"title": "Power"}}
    hass.data["t_panels_store"] = store
    hass.data[wd_frontend._HA_OVERRIDE_SAVE_OWED_KEY] = True  # noqa: SLF001

    with patch.object(store, "_async_write_data", side_effect=OSError("disk full")), \
            patch("homeassistant.helpers.storage.WriteError", OSError):
        assert await wd_frontend.async_persist_ha_sidebar_override(hass) is False
    assert hass.data.get(wd_frontend._HA_OVERRIDE_SAVE_OWED_KEY)  # noqa: SLF001

    hass.data["t_panels_config"] = {}
    assert await wd_frontend.async_persist_ha_sidebar_override(hass) is True
    assert not hass.data.get(wd_frontend._HA_OVERRIDE_SAVE_OWED_KEY)  # noqa: SLF001
    assert await Store(hass, 1, "t_frontend_panels_r43").async_load() == {}


# ── 7. blueprint_catalog.py 292: shared aliases are bounded before Blueprint ──

_TEMPLATE = """\
blueprint:
  name: Done
  domain: automation
  input:
    washdata_device:
      name: Device
      selector:
        device: {}
triggers:
  - trigger: state
    entity_id: sensor.x
actions: %s
"""


def _alias_bomb(levels: int, fan: int = 10) -> str:
    """``levels`` lists of ``fan`` references to the one before: tiny as text, and
    ``fan ** levels`` values for a walk that follows every alias."""
    refs = ["l0: &l0 [{action: notify.notify}]"]
    for i in range(1, levels + 1):
        refs.append(f"l{i}: &l{i} [" + ", ".join([f"*l{i - 1}"] * fan) + "]")
    return "variables:\n" + "\n".join("  " + r for r in refs) + "\n" + _TEMPLATE % f"*l{levels}"


def _item(text: str) -> dict[str, Any]:
    return {"path": f"{bc.INSTALL_DIR}/done.yaml", "yaml": text, "source_url": ""}


@pytest.mark.parametrize("side", ["library", "installed"])
def test_a_template_full_of_shared_aliases_is_not_walked(tmp_path, side: str) -> None:
    """Home Assistant's ``Blueprint(...)`` collects the ``!input`` tags by walking
    every alias again: ten levels of ten references is ten billion visits, which
    held the Automation Library for every template. Such a template is not
    judged; the others keep theirs."""
    bomb = _alias_bomb(10)
    plain = _TEMPLATE % "[{action: notify.notify}]"
    folder = tmp_path / bc.INSTALL_DIR
    folder.mkdir()
    (folder / "done.yaml").write_text(bomb if side == "installed" else plain, encoding="utf-8")
    walked: list[Any] = []

    from homeassistant.util import yaml as yaml_util  # noqa: PLC0415

    def _extract(data: Any) -> set[str]:
        walked.append(data)
        if len(walked) > 4:
            raise AssertionError("walked")
        return {"washdata_device"}

    with patch.object(yaml_util, "extract_inputs", side_effect=_extract):
        state = bc.installed_state(str(tmp_path), _item(bomb if side == "library" else plain))
    assert all("l10" not in (d.get("variables") or {}) for d in walked), "the bomb was walked"
    assert state is None


def test_a_template_with_a_few_shared_aliases_is_still_judged(tmp_path) -> None:
    text = _alias_bomb(2, fan=3)
    folder = tmp_path / bc.INSTALL_DIR
    folder.mkdir()
    (folder / "done.yaml").write_text(text, encoding="utf-8")
    assert yaml.safe_load(text.replace("!input", ""))  # a valid document
    assert bc.installed_state(str(tmp_path), _item(text)) == "same"
