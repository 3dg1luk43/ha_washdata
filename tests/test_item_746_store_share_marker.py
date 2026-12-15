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
"""Item 746: one recording shared twice after a rename.

A store cycle's id hashes its program id, so sharing a recording again after renaming
its program ("Jeans 30" -> "30 Jeans") or the appliance (Bosch -> Siemens, washer ->
washer-dryer) made a second store copy: 44 copies from 13 users, each identical by trace
(store audit 2026-12-03). The bridge now records where a cycle was shared and refuses a
copy under another id while that store cycle exists. A cycle shared before 0.6.3 under a
name with accents carries an id made by the old rule (item 747); it is looked up once so
the upgrade does not share it again.
"""
from datetime import timedelta
from unittest.mock import MagicMock

import pytest

from custom_components.ha_washdata import store_client as sc
from custom_components.ha_washdata.store_client import StoreClient, device_id, profile_id
from custom_components.ha_washdata.store_client import STORE_UNREACHABLE
from tests.test_store_bridge import BASE, FakeClient, bridge  # noqa: F401  (fixture)


def _real_id(meta, points):
    """The id the real client gives this upload (content hash of the program id)."""
    p = profile_id(device_id(meta["applianceType"], meta["brand"], meta["model"]), meta["program"])
    return sc.store_cycle_id(p, points)


class _Client(FakeClient):
    def __init__(self):
        super().__init__()
        self.uploads = 0
        self.exists = True
        self.existing = None  # when set, only these ids exist
        self.exists_calls = []

    async def upload_reference_cycle(self, rt, uid, name, meta, points, stats, qc, may_publish=None, _intended=None, return_status=False):
        self.uploads += 1
        self.uploaded = {"meta": meta}
        return _real_id(meta, points)

    async def upload_device_bundle(self, rt, uid, name, device_meta, items, should_cancel=None, committed=None, committed_duplicates=None, may_publish=None):
        self.uploaded_bundle = {"items": items}
        ids = [_real_id({**device_meta, "program": it["program"]}, it["points"]) for it in items]
        return {"ok": True, "cycle_ids": ids, "created": len(ids), "duplicates": 0, "errors": [], "results": ids}

    async def cycle_exists(self, cid):
        self.exists_calls.append(cid)
        if self.existing is not None:
            return cid in self.existing
        return self.exists


async def _setup(bridge, program="Jeans 30"):  # noqa: F811
    br, ps, _hass = bridge
    br._client = _Client()
    await br.connect("refresh", "u1", "Alice")
    for start in (0, 1):
        t0 = BASE + timedelta(days=start)
        await ps.async_add_cycle({
            "start_time": t0.isoformat(), "duration": 3600, "status": "completed",
            "profile_name": program,
            "power_data": [((t0 + timedelta(seconds=i * 60)).isoformat(), 900.0 + start) for i in range(61)],
        })
    return br, ps, [c["id"] for c in ps.get_past_cycles()]


def _pid(program, brand="Bosch", model="WAT28660", kind="washer"):
    return profile_id(device_id(kind, brand, model), program)


async def test_bridge_predicts_the_id_the_client_uploads_under():
    """The check compares ids without uploading, so its id must be the upload's."""
    s = MagicMock()
    c = StoreClient(MagicMock(), project_id="washdata-store", api_key="KEY", session=s)

    async def _token(_rt):
        return "T"
    c.ensure_id_token = _token

    async def _ok(*_a, **_k):
        return (True, True)
    c._commit_create_ex = _ok
    pts = [[0.0, 812.34], [60.4, 100.06], [120.0, 0.0]]
    meta = {"applianceType": "washer", "brand": "Bosch", "model": "WAT28660", "program": "Cotton 40"}
    assert await c.upload_reference_cycle("rt", "u1", "A", meta, pts, {}, 2) == _real_id(meta, pts)


async def test_share_records_where_the_cycle_went(bridge):  # noqa: F811
    br, ps, (cid, _) = await _setup(bridge)
    res = await br.share_cycle(cid, "Jeans 30", "Bosch", "WAT28660", "washer")
    cyc, _ = ps.find_stored_cycle(cid)
    assert res == {"store_cycle_id": cyc["store_share"]["cycle_id"]}
    assert cyc["store_share"]["profile_id"] == _pid("Jeans 30") and cyc["store_share"]["program"] == "Jeans 30"
    ps._store.async_save.assert_awaited()


async def test_reshare_under_a_renamed_program_is_refused(bridge):  # noqa: F811
    br, ps, (cid, _) = await _setup(bridge)
    first = (await br.share_cycle(cid, "Jeans 30", "Bosch", "WAT28660", "washer"))["store_cycle_id"]
    res = await br.share_cycle(cid, "30 Jeans", "Bosch", "WAT28660", "washer")
    assert res == {"store_cycle_id": first, "already_shared": True, "program": "Jeans 30"}
    assert br._client.uploads == 1
    assert br._client.exists_calls == [first]


async def test_reshare_after_renaming_the_appliance_is_refused(bridge):  # noqa: F811
    br, ps, (cid, _) = await _setup(bridge)
    await br.share_cycle(cid, "Jeans 30", "Bosch", "WAT28660", "washer")
    for brand, model, kind in (("Siemens", "WAT28660", "washer"), ("Bosch", "WAT 28660/01", "washer"),
                               ("Bosch", "WAT28660", "washer_dryer")):
        res = await br.share_cycle(cid, "Jeans 30", brand, model, kind)
        assert res.get("already_shared") is True, (brand, model, kind)
    assert br._client.uploads == 1


async def test_same_program_reshare_is_allowed_without_a_lookup(bridge):  # noqa: F811
    """Same store id: the upload is an idempotent no-op, so it is neither blocked nor
    costs a read."""
    br, ps, (cid, _) = await _setup(bridge)
    await br.share_cycle(cid, "Jeans 30", "Bosch", "WAT28660", "washer")
    res = await br.share_cycle(cid, "jeans 30 ", "Bosch", "WAT28660", "washer")
    assert "already_shared" not in res and br._client.uploads == 2
    assert br._client.exists_calls == []


async def test_store_copy_gone_allows_sharing_again(bridge):  # noqa: F811
    br, ps, (cid, _) = await _setup(bridge)
    await br.share_cycle(cid, "Jeans 30", "Bosch", "WAT28660", "washer")
    br._client.exists = False  # deleted or removed in the store
    res = await br.share_cycle(cid, "30 Jeans", "Bosch", "WAT28660", "washer")
    cyc, _ = ps.find_stored_cycle(cid)
    assert res == {"store_cycle_id": cyc["store_share"]["cycle_id"]}
    assert cyc["store_share"]["profile_id"] == _pid("30 Jeans")


async def test_store_unreachable_keeps_the_refusal(bridge):  # noqa: F811
    """No upload, and said as unreachable: an unanswered lookup is not the store
    confirming the copy (PR #558 review), as for the old-id lookup."""
    br, ps, (cid, _) = await _setup(bridge)
    await br.share_cycle(cid, "Jeans 30", "Bosch", "WAT28660", "washer")
    br._client.exists = None
    res = await br.share_cycle(cid, "30 Jeans", "Bosch", "WAT28660", "washer")
    assert res == {"error": STORE_UNREACHABLE} and br._client.uploads == 1
    cyc, _ = ps.find_stored_cycle(cid)
    assert cyc["store_share"]["program"] == "Jeans 30"  # the marker stays


async def test_device_share_skips_cycles_already_shared_elsewhere(bridge):  # noqa: F811
    br, ps, (c1, c2) = await _setup(bridge)
    await br.share_cycle(c1, "Jeans 30", "Bosch", "WAT28660", "washer")
    res = await br.share_device("Bosch", "WAT28660", "washer", [
        {"local_cycle_id": c1, "program": "30 Jeans"},
        {"local_cycle_id": c2, "program": "30 Jeans"},
    ])
    assert len(br._client.uploaded_bundle["items"]) == 1  # only c2 went up
    assert res["duplicates"] == 1 and res["created"] == 1
    cyc2, _ = ps.find_stored_cycle(c2)
    # Only real uploads are listed: the panel reports cycle_ids as shared.
    assert res["cycle_ids"] == [cyc2["store_share"]["cycle_id"]]
    assert cyc2["store_share"]["profile_id"] == _pid("30 Jeans") and cyc2["store_share"]["program"] == "30 Jeans"


async def test_device_share_of_only_already_shared_cycles_reports_duplicates(bridge):  # noqa: F811
    br, ps, (c1, _) = await _setup(bridge)
    first = (await br.share_cycle(c1, "Jeans 30", "Bosch", "WAT28660", "washer"))["store_cycle_id"]
    res = await br.share_device("Bosch", "WAT28660", "washer", [{"local_cycle_id": c1, "program": "30 Jeans"}])
    assert res == {"ok": True, "cycle_ids": [first], "created": 0, "duplicates": 1, "errors": []}


# ── cycles shared before 0.6.3 (no marker; accented names used the old id rule) ──

def _legacy_id(br, ps, cid, program):
    """The id a pre-0.6.3 share of this cycle got: the old program id + same points."""
    from custom_components.ha_washdata.store import _downsample
    pts = ps.get_cycle_power_data(cid)
    down = _downsample([[p[0], p[1]] for p in pts])
    return sc.store_cycle_id(sc.legacy_profile_id("washer", "Bosch", "WAT28660", program), down)


async def test_pre_upgrade_share_under_the_old_id_is_not_shared_again(bridge):  # noqa: F811
    br, ps, (cid, _) = await _setup(bridge, "Feinwäsche")
    old = _legacy_id(br, ps, cid, "Feinwäsche")
    assert sc.legacy_profile_id("washer", "Bosch", "WAT28660", "Feinwäsche").endswith("__feinwa-sche")
    br._client.existing = {old}
    res = await br.share_cycle(cid, "Feinwäsche", "Bosch", "WAT28660", "washer")
    assert res == {"store_cycle_id": old, "already_shared": True, "program": "Feinwäsche"}
    assert br._client.uploads == 0
    cyc, _ = ps.find_stored_cycle(cid)
    assert cyc["store_share"]["cycle_id"] == old  # recorded: the next share costs no lookup
    br._client.exists_calls.clear()
    res2 = await br.share_device("Bosch", "WAT28660", "washer", [{"local_cycle_id": cid, "program": "Feinwäsche"}])
    assert res2["duplicates"] == 1 and br._client.exists_calls == [old]


async def test_pre_upgrade_name_never_shared_uploads_under_the_new_id(bridge):  # noqa: F811
    # Since item 751 the store takes this name only into a program it already has; the
    # fake client does not check names (tests/test_item_751_store_english_names.py does).
    br, ps, (cid, _) = await _setup(bridge, "Feinwäsche")
    br._client.existing = set()
    res = await br.share_cycle(cid, "Feinwäsche", "Bosch", "WAT28660", "washer")
    assert "already_shared" not in res and br._client.uploads == 1
    cyc, _ = ps.find_stored_cycle(cid)
    assert cyc["store_share"]["profile_id"].endswith("__feinwasche")


async def test_plain_ascii_names_cost_no_lookup(bridge):  # noqa: F811
    """Old and new rule agree on such names, so a re-upload collides as before."""
    br, ps, (cid, _) = await _setup(bridge)
    await br.share_cycle(cid, "Jeans 30", "Bosch", "WAT28660", "washer")
    assert br._client.exists_calls == []


async def test_pre_upgrade_lookup_unreachable_uploads_nothing(bridge):  # noqa: F811
    """PR #558 review: the old-id lookup unanswered (None) let the upload go ahead,
    which makes a second copy when the old one exists. It blocks, as a marker's
    lookup does."""
    br, ps, (cid, _) = await _setup(bridge, "Feinwäsche")
    br._client.exists = None
    res = await br.share_cycle(cid, "Feinwäsche", "Bosch", "WAT28660", "washer")
    assert res == {"error": "store_unreachable"} and br._client.uploads == 0
    res2 = await br.share_device("Bosch", "WAT28660", "washer", [{"local_cycle_id": cid, "program": "Feinwäsche"}])
    assert res2 == {"error": "store_unreachable"}
    assert not hasattr(br._client, "uploaded_bundle")
    cyc, _ = ps.find_stored_cycle(cid)
    assert not cyc.get("store_share")


async def _share_refusal(hass, client, command: str) -> str | None:
    """The refusal code of a queued share: the request's error for one cycle; for a
    bundle, a registry task now (PR #558 review), its result's ``error``."""
    import asyncio  # pylint: disable=import-outside-toplevel

    from custom_components.ha_washdata import task_registry

    res = await client.receive_json()
    if command == "store_upload_cycle":
        assert res["success"] is False
        return res["error"]["code"]
    assert res["success"] is True
    task = task_registry.get_registry(hass).get(res["result"]["task_id"])
    for _ in range(200):
        if task.state != task_registry.STATE_RUNNING:
            break
        await asyncio.sleep(0)
    assert task.state == task_registry.STATE_DONE
    return (task.result or {}).get("error")


# One cycle no longer queues behind the lock (PR #558 review round 27: it
# answers "device_busy"), so only a bundle can wait through a change.
@pytest.mark.parametrize("command", ["store_upload_device"])
async def test_a_share_that_waited_through_a_reload_shares_nothing(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch, command
):
    """PR #558 review round 8: a share queued behind a long write (Process History)
    ran on the retired manager after a reload, with the selection read before."""
    import asyncio  # pylint: disable=import-outside-toplevel
    import types  # pylint: disable=import-outside-toplevel

    from custom_components.ha_washdata import store as store_mod, ws_api
    from custom_components.ha_washdata.const import (
        CONF_STORE_BRAND, CONF_STORE_MODEL, DOMAIN,
    )

    entry = await setup_washdata_entry(options={
        CONF_STORE_BRAND: "Bosch", CONF_STORE_MODEL: "WAT28660",
    })
    monkeypatch.setattr(store_mod, "online_features_enabled", lambda _hass: True)
    old = hass.data[DOMAIN][entry.entry_id]
    calls: list[str] = []

    async def _share(*_a, **_k):
        calls.append("shared")
        return {"ok": True}

    monkeypatch.setattr(old.store_bridge, "share_cycle", _share)
    monkeypatch.setattr(old.store_bridge, "share_device", _share)
    client = await hass_ws_client(hass)
    body = {"type": f"{DOMAIN}/{command}", "entry_id": entry.entry_id}
    body.update(
        {"local_cycle_id": "c1", "program": "Jeans 30"} if command == "store_upload_cycle"
        else {"items": []}
    )
    async with ws_api._entry_write_lock(hass, entry.entry_id):  # noqa: SLF001
        await client.send_json_auto_id(body)
        for _ in range(5):
            await asyncio.sleep(0)
        # The reload: a new manager takes the entry's slot.
        hass.data[DOMAIN][entry.entry_id] = types.SimpleNamespace(
            store_bridge=old.store_bridge, config_entry=entry,
        )
    try:
        reason = await _share_refusal(hass, client, command)
    finally:
        hass.data[DOMAIN][entry.entry_id] = old
    assert calls == []
    assert reason == "entry_reloaded"


# One cycle no longer queues behind the lock (PR #558 review round 27: it
# answers "device_busy"), so only a bundle can wait through a change.
@pytest.mark.parametrize("command", ["store_upload_device"])
async def test_a_share_whose_appliance_changed_while_it_waited_shares_nothing(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch, command
):
    """PR #558 review round 12: confirmed for model A, queued behind Process History;
    a settings save (no reload of the manager) set model B, and the cycles went up
    under B."""
    import asyncio  # pylint: disable=import-outside-toplevel

    from custom_components.ha_washdata import store as store_mod, ws_api
    from custom_components.ha_washdata.const import (
        CONF_STORE_BRAND, CONF_STORE_MODEL, DOMAIN,
    )

    entry = await setup_washdata_entry(options={
        CONF_STORE_BRAND: "Bosch", CONF_STORE_MODEL: "WAT28660",
    })
    monkeypatch.setattr(store_mod, "online_features_enabled", lambda _hass: True)
    mgr = hass.data[DOMAIN][entry.entry_id]
    calls: list[tuple] = []

    async def _share(*a, **_k):
        calls.append(a)
        return {"ok": True}

    monkeypatch.setattr(mgr.store_bridge, "share_cycle", _share)
    monkeypatch.setattr(mgr.store_bridge, "share_device", _share)
    client = await hass_ws_client(hass)
    body = {"type": f"{DOMAIN}/{command}", "entry_id": entry.entry_id}
    body.update(
        {"local_cycle_id": "c1", "program": "Jeans 30"} if command == "store_upload_cycle"
        else {"items": []}
    )
    real_target = ws_api._store_share_target  # noqa: SLF001
    swapped: list[int] = []

    def target(h, eid):
        t = real_target(h, eid)
        if swapped and t is not None:
            return (*t[:3], "WAT99999", t[4])
        return t

    monkeypatch.setattr(ws_api, "_store_share_target", target)
    async with ws_api._entry_write_lock(hass, entry.entry_id):  # noqa: SLF001
        await client.send_json_auto_id(body)
        for _ in range(5):
            await asyncio.sleep(0)
        swapped.append(1)  # the settings save: model B
    assert await _share_refusal(hass, client, command) == "share_target_changed"
    assert calls == []


@pytest.mark.asyncio
async def test_a_reload_during_the_upload_keeps_the_marker(bridge):  # noqa: F811
    """PR #558 review (r10): the entry reloaded while the upload ran. The marker went
    to the retired store, whose save writes nothing, so the replacement never
    learned where the cycle went and a rename could share it again."""
    import copy
    from unittest.mock import AsyncMock, patch

    from custom_components.ha_washdata.const import DOMAIN
    from custom_components.ha_washdata.profile_store import ProfileStore

    br, ps, cids = await _setup(bridge)
    hass = bridge[2]
    with patch("custom_components.ha_washdata.profile_store.WashDataStore"):
        live = ProfileStore(hass, ps.entry_id, min_duration_ratio=0.0, max_duration_ratio=3.0)
    live._store.async_save = AsyncMock()
    live._data = copy.deepcopy(ps._data)
    upload = br._client.upload_reference_cycle

    async def _reload_meanwhile(*a, **k):
        ps._retired = True  # the old entry unloaded during the upload ...
        hass.data.setdefault(DOMAIN, {})[ps.entry_id] = MagicMock(profile_store=live)
        return await upload(*a, **k)  # ... and its replacement loaded

    br._client.upload_reference_cycle = _reload_meanwhile
    res = await br.share_cycle(cids[0], "Jeans 30", "Bosch", "WAT28660", "washer")
    assert res.get("store_cycle_id")
    cycle, _origin = live.find_stored_cycle(cids[0])
    assert cycle.get("store_share", {}).get("cycle_id") == res["store_cycle_id"]
    live._store.async_save.assert_awaited()


async def test_a_bundle_upload_cancelled_while_it_waited_shares_nothing(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch
):
    """PR #558 review round 18: cancelled from its task pill while Process History
    held the lock, the queued bundle still went up once the lock opened."""
    import asyncio  # pylint: disable=import-outside-toplevel

    from custom_components.ha_washdata import store as store_mod, task_registry, ws_api
    from custom_components.ha_washdata.const import (
        CONF_STORE_BRAND, CONF_STORE_MODEL, DOMAIN,
    )

    entry = await setup_washdata_entry(options={
        CONF_STORE_BRAND: "Bosch", CONF_STORE_MODEL: "WAT28660",
    })
    monkeypatch.setattr(store_mod, "online_features_enabled", lambda _hass: True)
    mgr = hass.data[DOMAIN][entry.entry_id]
    calls: list[str] = []

    async def _share(*_a, **_k):
        calls.append("shared")
        return {"ok": True}

    monkeypatch.setattr(mgr.store_bridge, "share_device", _share)
    client = await hass_ws_client(hass)
    reg = task_registry.get_registry(hass)
    async with ws_api._entry_write_lock(hass, entry.entry_id):  # noqa: SLF001
        await client.send_json_auto_id({
            "type": f"{DOMAIN}/store_upload_device", "entry_id": entry.entry_id, "items": [],
        })
        res = await client.receive_json()
        task = reg.get(res["result"]["task_id"])
        assert reg.cancel(task.id)
    for _ in range(200):
        if task.state != task_registry.STATE_RUNNING:
            break
        await asyncio.sleep(0)
    assert calls == []
    assert task.state == task_registry.STATE_CANCELLED


async def test_a_bundle_cancelled_mid_upload_stops_between_items() -> None:
    from unittest.mock import AsyncMock, MagicMock  # pylint: disable=import-outside-toplevel

    from custom_components.ha_washdata.store_client import StoreClient

    client = StoreClient(MagicMock(), "pid", "key")
    client.ensure_id_token = AsyncMock(return_value="T")
    client._english_skips = AsyncMock(return_value={})  # noqa: SLF001
    client.upload_reference_cycle = AsyncMock(return_value={"id": "c1", "created": True})
    items = [{"program": "Cotton", "points": [[0, 1.0]]}, {"program": "Eco", "points": [[0, 1.0]]}]
    res = await client.upload_device_bundle(
        "rt", "u1", None, {"applianceType": "washer", "brand": "Bosch", "model": "WAT"},
        items, should_cancel=lambda: client.upload_reference_cycle.await_count >= 1,
    )
    assert client.upload_reference_cycle.await_count == 1
    assert res["cancelled"] is True and res["cycle_ids"] == ["c1"]
    assert res["results"] == ["c1", None]


async def test_an_unload_mid_bundle_keeps_the_markers_of_what_went_up(bridge):  # noqa: F811
    """PR #558 review round 19: an entry unload cancels the share task mid-bundle;
    the items the store already took lost their markers, so a renamed program
    could share them again."""
    import asyncio  # pylint: disable=import-outside-toplevel

    br, ps, (c1, c2) = await _setup(bridge)

    async def _first_then_unload(rt, uid, name, device_meta, items, should_cancel=None, committed=None, committed_duplicates=None, may_publish=None):
        first = _real_id({**device_meta, "program": items[0]["program"]}, items[0]["points"])
        if committed is not None:
            committed.append(first)
        raise asyncio.CancelledError

    br._client.upload_device_bundle = _first_then_unload  # noqa: SLF001
    with pytest.raises(asyncio.CancelledError):
        await br.share_device("Bosch", "WAT28660", "washer", [
            {"local_cycle_id": c1, "program": "Jeans 30"},
            {"local_cycle_id": c2, "program": "Jeans 30"},
        ])
    cyc1, _ = ps.find_stored_cycle(c1)
    cyc2, _ = ps.find_stored_cycle(c2)
    assert cyc1["store_share"]["profile_id"] == _pid("Jeans 30")
    assert not cyc2.get("store_share")


async def test_a_bundle_records_each_item_as_the_store_takes_it() -> None:
    from unittest.mock import AsyncMock, MagicMock  # pylint: disable=import-outside-toplevel

    from custom_components.ha_washdata.store_client import StoreClient

    client = StoreClient(MagicMock(), "pid", "key")
    client.ensure_id_token = AsyncMock(return_value="T")
    client._english_skips = AsyncMock(return_value={})  # noqa: SLF001
    committed: list = []
    seen: list = []

    async def _upload(*_a, **_k):
        seen.append(list(committed))
        return {"id": f"c{len(seen)}", "created": True}

    client.upload_reference_cycle = _upload
    items = [{"program": "Cotton", "points": [[0, 1.0]]}, {"program": "Eco", "points": [[0, 1.0]]}]
    await client.upload_device_bundle(
        "rt", "u1", None, {"applianceType": "washer", "brand": "Bosch", "model": "WAT"},
        items, committed=committed,
    )
    assert seen == [[], ["c1"]] and committed == ["c1", "c2"]


async def test_an_unload_mid_bundle_reports_what_went_up(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch
):
    """PR #558 review round 19: the unload finished the share task cancelled with no
    result, so the cycles the store already took were reported as nothing."""
    import asyncio  # pylint: disable=import-outside-toplevel

    from custom_components.ha_washdata import store as store_mod, task_registry
    from custom_components.ha_washdata.const import (
        CONF_STORE_BRAND, CONF_STORE_MODEL, DOMAIN,
    )

    entry = await setup_washdata_entry(options={
        CONF_STORE_BRAND: "Bosch", CONF_STORE_MODEL: "WAT28660",
    })
    monkeypatch.setattr(store_mod, "online_features_enabled", lambda _hass: True)
    mgr = hass.data[DOMAIN][entry.entry_id]
    halfway = asyncio.Event()

    async def _share(*_a, committed=None, **_k):
        if committed is not None:
            committed.extend(["s1", None])
        halfway.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(mgr.store_bridge, "share_device", _share)
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({
        "type": f"{DOMAIN}/store_upload_device", "entry_id": entry.entry_id, "items": [],
    })
    res = await client.receive_json()
    reg = task_registry.get_registry(hass)
    task = reg.get(res["result"]["task_id"])
    await asyncio.wait_for(halfway.wait(), 5)
    await asyncio.gather(*reg.cancel_entry_tasks(entry.entry_id), return_exceptions=True)
    assert task.state == task_registry.STATE_CANCELLED
    assert (task.result or {}).get("cycle_ids") == ["s1"]


async def test_a_bundle_cancelled_while_it_is_prepared_stops_there(bridge):  # noqa: F811
    """PR #558 review round 19: cancelled during the existing-copy lookups, the
    preparation still looked up every item, and an all-duplicate bundle then
    finished as a success."""
    br, _ps, (c1, c2) = await _setup(bridge)
    await br.share_cycle(c1, "Jeans 30", "Bosch", "WAT28660", "washer")
    await br.share_cycle(c2, "Jeans 30", "Bosch", "WAT28660", "washer")
    br._client.exists_calls.clear()  # noqa: SLF001
    asked: list[int] = []

    def _cancel() -> bool:
        asked.append(1)
        return len(br._client.exists_calls) >= 1  # noqa: SLF001

    res = await br.share_device("Bosch", "WAT28660", "washer", [
        {"local_cycle_id": c1, "program": "30 Jeans"},
        {"local_cycle_id": c2, "program": "30 Jeans"},
    ], should_cancel=_cancel)
    assert res.get("cancelled") is True
    assert len(br._client.exists_calls) == 1  # noqa: SLF001


async def test_a_bundle_cancelled_during_its_name_checks_reports_the_cancel() -> None:
    """PR #558 review round 20: a cancel during a name lookup went on checking the
    other items, and a refusal after it was shown instead of the cancel."""
    from unittest.mock import AsyncMock, MagicMock  # pylint: disable=import-outside-toplevel

    from custom_components.ha_washdata.store_client import StoreClient

    client = StoreClient(MagicMock(), "pid", "key")
    client.ensure_id_token = AsyncMock(return_value="T")
    checks: list[int] = []

    async def _skips(*_a, **_k):
        checks.append(1)
        return None if len(checks) == 2 else {}

    client._english_skips = _skips  # noqa: SLF001
    client.upload_reference_cycle = AsyncMock()
    items = [{"program": "Cotton", "points": [[0, 1.0]]}, {"program": "Eco", "points": [[0, 1.0]]}]
    res = await client.upload_device_bundle(
        "rt", "u1", None, {"applianceType": "washer", "brand": "Bosch", "model": "WAT"},
        items, should_cancel=lambda: len(checks) >= 1,
    )
    assert res.get("cancelled") is True and len(checks) == 1
    assert client.upload_reference_cycle.await_count == 0
