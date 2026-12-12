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
"""Item 545: is this template version already installed?

The Automations tab judged it from HA's ``blueprint/list``, which returns only a
blueprint's metadata (name, description, source_url, inputs), so a new version
that changed only its triggers, actions or an input's default read as installed
and was never saved: the user kept the old one. An administrator's
``ha_washdata/blueprints/list`` now says per template whether HA's copy is
exactly what saving that template stores, compared through Home Assistant's own
``blueprint/save`` and blueprint schema.
"""
from __future__ import annotations

import json
import os

import yaml
from homeassistant.setup import async_setup_component

from custom_components.ha_washdata import blueprint_catalog, store_account
from custom_components.ha_washdata.const import AUTOMATION_LIBRARY_RAW, DOMAIN

META = {"device_types": ["dryer"], "min_version": "0.5.9", "tags": ["smart plug"], "icon": "plug"}
V1 = """blueprint:
  name: "WashData: cut the plug"
  description: >-
    Cuts the plug.


    Needs WashData 0.5.9 or newer.
  domain: automation
  author: Alex
  source_url: https://github.com/3dg1luk43/washdata-automations/blob/main/automation/good.yaml
  input:
    washdata_device:
      name: Dryer
      selector:
        device:
          filter:
            - integration: ha_washdata
    timing:
      name: Timing
      input:
        wait: {name: Wait, default: 5, selector: {number: {min: 0, max: 60}}}
        plug: {name: Plug, selector: {entity: {domain: switch}}}
triggers:
  - trigger: ha_washdata.cycle_finished
    target:
      device_id: !input washdata_device
actions:
  - action: switch.turn_off
    target:
      entity_id: !input plug
"""
# The next version: the same metadata, the plug now turned on again later.
V2_ACTIONS = V1.replace(
    "      entity_id: !input plug\n",
    "      entity_id: !input plug\n  - delay: {minutes: !input wait}\n"
    "  - action: switch.turn_on\n    target:\n      entity_id: !input plug\n",
)
V2_DEFAULT = V1.replace("default: 5,", "default: 10,")
PATH = f"{blueprint_catalog.INSTALL_DIR}/good.yaml"


async def _setup(hass, setup_washdata_entry, aioclient_mock, tmp_path) -> None:
    await setup_washdata_entry()
    hass.config.config_dir = str(tmp_path)
    assert await async_setup_component(hass, "automation", {})
    await store_account.async_set_online(hass, True)
    _serve(aioclient_mock, V1)


def _serve(aioclient_mock, text: str) -> None:
    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{AUTOMATION_LIBRARY_RAW}/catalog.json", text=json.dumps({"good": META}))
    aioclient_mock.get(f"{AUTOMATION_LIBRARY_RAW}/automation/good.yaml", text=text)


async def _ws(client, msg: dict) -> dict:
    await client.send_json_auto_id(msg)
    res = await client.receive_json()
    assert res["success"], res
    return res["result"]


async def _item(hass, client, *, new_download: bool = False) -> dict:
    if new_download:
        hass.data.pop(blueprint_catalog._CACHE_KEY, None)
    result = await _ws(client, {"type": f"{DOMAIN}/blueprints/list"})
    [item] = result["blueprints"]
    return item


async def _save(client, item: dict, *, override: bool = False) -> None:
    """What the panel sends (``_bpRun``)."""
    msg = {"type": "blueprint/save", "domain": "automation", "path": item["path"],
           "yaml": item["yaml"], "source_url": item["source_url"]}
    if override:
        msg["allow_override"] = True
    await _ws(client, msg)


async def test_a_new_version_with_the_same_metadata_is_another_version(
    hass, setup_washdata_entry, hass_ws_client, aioclient_mock, tmp_path
) -> None:
    await _setup(hass, setup_washdata_entry, aioclient_mock, tmp_path)
    client = await hass_ws_client(hass)

    item = await _item(hass, client)
    assert item["installed"] == "none"
    await _save(client, item)
    assert (await _item(hass, client))["installed"] == "same"

    for text in (V2_ACTIONS, V2_DEFAULT):
        # Everything blueprint/list shows is unchanged: the old check said "same".
        new_bp = yaml.load(text, Loader=blueprint_catalog._TemplateLoader)["blueprint"]
        old_bp = yaml.load(V1, Loader=blueprint_catalog._TemplateLoader)["blueprint"]
        assert {k: new_bp[k] for k in ("name", "description", "source_url")} == {
            k: old_bp[k] for k in ("name", "description", "source_url")}
        assert [(k, "default" in v) for k, v in blueprint_catalog.iter_inputs(new_bp["input"])] == [
            (k, "default" in v) for k, v in blueprint_catalog.iter_inputs(old_bp["input"])]
        _serve(aioclient_mock, text)
        item = await _item(hass, client, new_download=True)
        assert item["installed"] == "different", text
        await _save(client, item, override=True)
        assert (await _item(hass, client))["installed"] == "same"
        # Back to V1 for the next round.
        _serve(aioclient_mock, V1)
        await _save(client, await _item(hass, client, new_download=True), override=True)


async def test_a_copy_edited_by_hand_or_broken_is_another_version(
    hass, setup_washdata_entry, hass_ws_client, aioclient_mock, tmp_path
) -> None:
    await _setup(hass, setup_washdata_entry, aioclient_mock, tmp_path)
    client = await hass_ws_client(hass)
    await _save(client, await _item(hass, client))
    file = tmp_path / "blueprints" / "automation" / PATH
    saved = file.read_text(encoding="utf-8")
    # The file HA wrote is not the text it was given (selectors normalised), yet
    # it reads as this version.
    assert saved != V1
    file.write_text(saved.replace("switch.turn_off", "switch.toggle"), encoding="utf-8")
    assert (await _item(hass, client))["installed"] == "different"
    file.write_text("blueprint: [\n", encoding="utf-8")
    assert (await _item(hass, client))["installed"] == "different"
    file.write_text("x: " + "y" * blueprint_catalog.INSTALLED_MAX_BYTES, encoding="utf-8")
    assert (await _item(hass, client))["installed"] == "different"
    os.remove(file)
    assert (await _item(hass, client))["installed"] == "none"


async def test_only_an_administrator_is_told_and_the_cache_is_untouched(
    hass, setup_washdata_entry, hass_ws_client, hass_read_only_access_token, aioclient_mock, tmp_path
) -> None:
    await _setup(hass, setup_washdata_entry, aioclient_mock, tmp_path)
    admin = await hass_ws_client(hass)
    await _save(admin, await _item(hass, admin))
    assert (await _item(hass, admin))["installed"] == "same"
    reader = await hass_ws_client(hass, hass_read_only_access_token)
    assert "installed" not in await _item(hass, reader)
    cached = hass.data[blueprint_catalog._CACHE_KEY]["data"]["blueprints"]
    assert all("installed" not in b for b in cached)


def test_a_path_outside_the_library_folder_is_never_read(tmp_path) -> None:
    item = blueprint_catalog.describe("good", V1, META)
    (tmp_path / "secret.yaml").write_text(V1, encoding="utf-8")
    for path in ("../secret.yaml", "secret.yaml", "ha_washdata/../secret.yaml", "/etc/passwd"):
        assert blueprint_catalog.installed_state(str(tmp_path), {**item, "path": path}) is None
    assert blueprint_catalog.installed_state(str(tmp_path), item) == "none"
    # A template HA's schema refuses is not judged.
    bad = {**item, "yaml": V1.replace("domain: automation", "domain: [x]")}
    assert blueprint_catalog.installed_state(str(tmp_path), bad) is None


def test_a_value_that_changed_type_is_another_version(tmp_path) -> None:
    """PR #558 review round 9: Python's ``True == 1`` read an action value changed
    from true to 1 (or 0 to false) as installed, so the update was never offered."""
    with_bool = V1.replace("      entity_id: !input plug\n", "      entity_id: !input plug\n    continue_on_error: true\n")
    with_int = with_bool.replace("continue_on_error: true", "continue_on_error: 1")
    target = tmp_path / PATH
    target.parent.mkdir(parents=True)
    target.write_text(with_bool, encoding="utf-8")
    assert blueprint_catalog.installed_state(str(tmp_path), blueprint_catalog.describe("good", with_bool, META)) == "same"
    assert blueprint_catalog.installed_state(str(tmp_path), blueprint_catalog.describe("good", with_int, META)) == "different"


def test_an_installed_copy_that_is_not_utf8_is_another_version(tmp_path) -> None:
    """PR #558 review round 18: a readable file HA cannot decode read as unknown,
    while one with invalid YAML reads as different."""
    target = tmp_path / PATH
    target.parent.mkdir(parents=True)
    target.write_bytes(V1.encode("utf-8") + b"\n# \xff\xfe\n")
    assert blueprint_catalog.installed_state(str(tmp_path), blueprint_catalog.describe("good", V1, META)) == "different"


async def test_a_file_over_the_byte_cap_in_two_byte_characters_is_not_parsed(
    hass, setup_washdata_entry, hass_ws_client, aioclient_mock, tmp_path
) -> None:
    """PR #558 review round 20: the cap counted characters, so 140,000 two-byte
    characters (280 KB) passed a 256 KiB limit and reached the parser."""
    await _setup(hass, setup_washdata_entry, aioclient_mock, tmp_path)
    client = await hass_ws_client(hass)
    await _save(client, await _item(hass, client))
    file = tmp_path / "blueprints" / "automation" / PATH
    saved = file.read_text(encoding="utf-8")
    pad = "# " + "é" * (blueprint_catalog.INSTALLED_MAX_BYTES // 2 + 9000) + "\n"
    file.write_text(saved + pad, encoding="utf-8")
    assert len(saved + pad) <= blueprint_catalog.INSTALLED_MAX_BYTES
    assert (await _item(hass, client))["installed"] == "different"


def test_reordered_variables_are_another_version() -> None:
    """PR #558 review round 21: HA renders a variables action in mapping order, so
    swapping two variables can change what the second one reads; other mappings
    stay order-free."""
    same = blueprint_catalog._same  # noqa: SLF001
    lib = {"action": [{"variables": {"first": 2, "second": "{{ first | default(1) }}"}}]}
    swapped = {"action": [{"variables": {"second": "{{ first | default(1) }}", "first": 2}}]}
    assert not same(swapped, lib)
    assert same({"a": 1, "b": 2}, {"b": 2, "a": 1})


def test_a_self_referencing_template_is_left_unjudged(tmp_path, monkeypatch) -> None:
    """PR #558 review round 21: a comparison that recursed without end raised out of
    the item, and the whole list lost its installed states."""
    target = tmp_path / PATH
    target.parent.mkdir(parents=True)
    target.write_text(V1, encoding="utf-8")

    def recurse(*_a):
        raise RecursionError

    monkeypatch.setattr(blueprint_catalog, "_same", recurse)
    assert blueprint_catalog.installed_state(
        str(tmp_path), blueprint_catalog.describe("good", V1, META)
    ) is None
