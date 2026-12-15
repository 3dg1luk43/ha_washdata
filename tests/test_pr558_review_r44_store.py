# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PR #558 review round 44, store group: reproducers for the fixed findings."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

import pytest

from custom_components.ha_washdata import store_account
from tests.test_pr558_review_r39_community import _creates, _HookSession, _NoReply
from tests.test_store_bridge import bridge  # noqa: F401 - fixture
from tests.test_store_client import _Resp, _Session, _client

_TOKEN = _Resp(200, {"id_token": "T", "expires_in": "3600"})


# --- 1. Confirm Device asks for consent before it signs in ----------------------------

async def test_a_confirm_queued_behind_the_lock_sends_nothing_after_an_opt_out(
    bridge,  # noqa: F811
) -> None:
    """Online features turned off while Confirm waited for the client lock: the
    queued call still exchanged the refresh token before its first consent check."""
    br, _ps, hass = bridge
    s = _Session()
    s.queue_post(_TOKEN)
    br._client = _client(s)  # noqa: SLF001
    await store_account.async_set_account(hass, {"refresh_token": "rt", "uid": "u1"})
    lock = br._client.write_lock  # noqa: SLF001
    await lock.acquire()
    task = asyncio.create_task(br.confirm_device("d1"))
    for _ in range(5):
        await asyncio.sleep(0)
    store_account._data(hass)["online_enabled"] = False  # noqa: SLF001
    lock.release()
    assert await task == {"error": "not_connected"}
    assert s.posts == [] and s.gets == []


async def test_a_confirm_made_before_an_opt_out_stands_without_its_read_back() -> None:
    """Consent withdrawn while the confirmation was committed: the read-back of the
    device still went out. The confirmation made is kept."""
    state = {"ok": True}

    def hook(_url, writes):  # noqa: ANN001
        if any("/confirmations/" in w.get("update", {}).get("name", "") for w in writes):
            state["ok"] = False
        return None

    s = _HookSession(hook)
    s.queue_post(_TOKEN)
    c = _client(s)
    res = await c.confirm_device("rt", "u1", "d1", may_publish=lambda: state["ok"])
    assert res is not None and res["confirmed"] is True
    assert s.gets == []


# --- 2. A queued share is bound to the account that asked for it ----------------------

@pytest.mark.parametrize("command", ["store_upload_cycle", "store_upload_device"])
async def test_a_share_queued_through_an_account_switch_shares_nothing(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch, command,  # noqa: ANN001
) -> None:
    """Reconnected under another Store account while the share waited for the
    write lock (Process History): it went up under the new account."""
    from custom_components.ha_washdata import store as store_mod, task_registry, ws_api
    from custom_components.ha_washdata.const import CONF_STORE_BRAND, CONF_STORE_MODEL, DOMAIN

    entry = await setup_washdata_entry(options={
        CONF_STORE_BRAND: "Bosch", CONF_STORE_MODEL: "WAT28660",
    })
    monkeypatch.setattr(store_mod, "online_features_enabled", lambda _hass: True)
    await store_account.async_load(hass)
    await store_account.async_set_account(hass, {"refresh_token": "rt1", "uid": "u1"})
    mgr = hass.data[DOMAIN][entry.entry_id]
    calls: list[Any] = []

    async def _share(*a, **_k):  # noqa: ANN002, ANN003
        calls.append(a)
        return {"ok": True, "cycle_ids": ["x"], "store_cycle_id": "x"}

    monkeypatch.setattr(mgr.store_bridge, "share_cycle", _share)
    monkeypatch.setattr(mgr.store_bridge, "share_device", _share)
    real_lock = ws_api._write_lock_unless_cancelled  # noqa: SLF001

    @contextlib.asynccontextmanager
    async def _switch_while_waiting(h, eid, task):  # noqa: ANN001, ANN202
        # The administrator reconnects as someone else while the share waits.
        await store_account.async_set_account(h, {"refresh_token": "rt2", "uid": "u2"})
        async with real_lock(h, eid, task) as held:
            yield held

    monkeypatch.setattr(ws_api, "_write_lock_unless_cancelled", _switch_while_waiting)
    client = await hass_ws_client(hass)
    body: dict[str, Any] = {"type": f"{DOMAIN}/{command}", "entry_id": entry.entry_id}
    body.update(
        {"local_cycle_id": "c1", "program": "Jeans 30"} if command == "store_upload_cycle"
        else {"items": []}
    )
    await client.send_json_auto_id(body)
    res = await client.receive_json()
    assert res["success"] is True, res
    task = task_registry.get_registry(hass).get(res["result"]["task_id"])
    for _ in range(200):
        if task.state != task_registry.STATE_RUNNING:
            break
        await asyncio.sleep(0)
    assert calls == []
    assert (task.result or {}).get("error") == "store_account_changed"
    assert "rt1" not in repr(task.snapshot(include_result=True))


@pytest.mark.parametrize("command", ["store_upload_cycle", "store_upload_device"])
async def test_a_share_under_the_same_account_still_goes_up(
    hass, setup_washdata_entry, hass_ws_client, monkeypatch, command,  # noqa: ANN001
) -> None:
    from custom_components.ha_washdata import store as store_mod, task_registry
    from custom_components.ha_washdata.const import CONF_STORE_BRAND, CONF_STORE_MODEL, DOMAIN

    entry = await setup_washdata_entry(options={
        CONF_STORE_BRAND: "Bosch", CONF_STORE_MODEL: "WAT28660",
    })
    monkeypatch.setattr(store_mod, "online_features_enabled", lambda _hass: True)
    await store_account.async_load(hass)
    await store_account.async_set_account(hass, {"refresh_token": "rt1", "uid": "u1"})
    mgr = hass.data[DOMAIN][entry.entry_id]
    calls: list[Any] = []

    async def _share(*a, **_k):  # noqa: ANN002, ANN003
        calls.append(a)
        return {"ok": True, "cycle_ids": ["x"], "store_cycle_id": "x"}

    monkeypatch.setattr(mgr.store_bridge, "share_cycle", _share)
    monkeypatch.setattr(mgr.store_bridge, "share_device", _share)
    client = await hass_ws_client(hass)
    body: dict[str, Any] = {"type": f"{DOMAIN}/{command}", "entry_id": entry.entry_id}
    body.update(
        {"local_cycle_id": "c1", "program": "Jeans 30"} if command == "store_upload_cycle"
        else {"items": []}
    )
    await client.send_json_auto_id(body)
    res = await client.receive_json()
    task = task_registry.get_registry(hass).get(res["result"]["task_id"])
    for _ in range(200):
        if task.state != task_registry.STATE_RUNNING:
            break
        await asyncio.sleep(0)
    assert len(calls) == 1 and "error" not in (task.result or {})


# --- 3. A lost reply to a counted create refreshes the parent counts ------------------

_BUILT = "2026-12-01T00:00:00.000Z"
_DEV = "washer__bosch__wat"


def _parent(coll: str, rid: str, field: str, value: int, stamp: str) -> _Resp:
    return _Resp(200, {
        "name": f"projects/p/databases/(default)/documents/{coll}/{rid}",
        "fields": {field: {"integerValue": str(value)}},
        "updateTime": stamp,
    })


async def _indexed_rows(c, monkeypatch) -> tuple[dict, dict]:  # noqa: ANN001
    index = {
        "generatedAt": _BUILT,
        "brands": [{"id": "bosch", "brand_lc": "bosch", "status": "approved", "cycleCount": 4}],
        "devices": [{"id": _DEV, "brand": "Bosch", "model": "WAT", "brand_lc": "bosch",
                     "model_lc": "wat", "applianceType": "washer", "status": "pending",
                     "cycleCount": 0}],
    }

    async def _index():  # noqa: ANN202
        return index

    async def _delta(*_a):  # noqa: ANN002, ANN202
        return []

    monkeypatch.setattr(c, "_catalog_index", _index)
    monkeypatch.setattr(c, "_index_delta", _delta)
    dev = next(r for r in await c.search_devices("Bosch", "washer", include_pending=True)
                if r["id"] == _DEV)
    brand = next(r for r in await c.list_brands("bosch") if r["id"] == "bosch")
    return dev, brand


async def _lost_reply_create(s: _Session, c) -> tuple[bool, bool]:  # noqa: ANN001
    s.queue_post(_NoReply())                                  # cycle + counters: no answer
    s.queue_post(_Resp(409, {"error": {"status": "ALREADY_EXISTS"}}))  # retry: it exists
    counters = [
        c._counter_bump("profiles/p1", "cycleCount", "lastCycleId", "c1"),  # noqa: SLF001
        c._counter_bump(f"devices/{_DEV}", "cycleCount", "lastCycleId", "c1"),  # noqa: SLF001
        c._counter_bump("brands/bosch", "cycleCount", "lastCycleId", "c1"),  # noqa: SLF001
    ]
    return await c._commit_create_ex("tok", "cycles/c1", {"a": 1}, counters=counters)  # noqa: SLF001


async def test_a_lost_counted_reply_reads_the_indexed_parents_counts(monkeypatch) -> None:  # noqa: ANN001
    """The counted commit landed but its reply was lost; the retry found the
    recording. The indexed appliance kept showing no recordings."""
    s = _Session()
    s.queue_get(_parent("devices", _DEV, "cycleCount", 1, "2026-12-02T10:00:00.250000Z"))
    s.queue_get(_parent("brands", "bosch", "cycleCount", 5, "2026-12-02T10:00:00.250000Z"))
    c = _client(s)
    gen = c._cache_gen  # noqa: SLF001
    assert await _lost_reply_create(s, c) == (True, False)
    assert c.last_create_unconfirmed() is True
    assert c._cache_gen > gen, "the catalogue cache was not dropped"  # noqa: SLF001
    read = [url for url, _kw in s.gets]
    assert any(f"/devices/{_DEV}" in u for u in read) and any("/brands/bosch" in u for u in read)
    assert not any("/profiles/" in u for u in read), "a programme list is read live"
    dev, brand = await _indexed_rows(c, monkeypatch)
    assert dev["cycleCount"] == 1 and brand["cycleCount"] == 5


async def test_a_lost_reply_whose_parents_did_not_move_adds_nothing(monkeypatch) -> None:  # noqa: ANN001
    """The recording was already in the store: the counted commit failed, and the
    parents' documents predate the index. No local increment."""
    s = _Session()
    s.queue_get(_parent("devices", _DEV, "cycleCount", 0, "2026-11-30T10:00:00Z"))
    s.queue_get(_parent("brands", "bosch", "cycleCount", 4, "2026-11-30T10:00:00Z"))
    c = _client(s)
    assert await _lost_reply_create(s, c) == (True, False)
    dev, brand = await _indexed_rows(c, monkeypatch)
    assert dev["cycleCount"] == 0 and brand["cycleCount"] == 4


async def test_a_definite_duplicate_reads_no_parent() -> None:
    s = _Session()
    s.queue_post(_Resp(409, {"error": {"status": "ALREADY_EXISTS"}}))
    c = _client(s)
    bump = c._counter_bump(f"devices/{_DEV}", "cycleCount", "lastCycleId", "c1")  # noqa: SLF001
    assert await c._commit_create_ex("tok", "cycles/c1", {}, counters=[bump]) == (True, False)  # noqa: SLF001
    assert s.gets == []


# --- 4. The brand badge of an appliance stored under the curly brand ------------------

class _RouteSession(_Session):
    """GETs answered by document path; anything else is a 404."""

    def __init__(self, docs: dict[str, dict[str, Any]]) -> None:
        super().__init__()
        self.docs = docs

    def get(self, url, **kw):  # noqa: ANN001, ANN003
        self.gets.append((url, kw))
        for path, doc in self.docs.items():
            if url.endswith("/documents/" + path):
                return _Resp(200, doc)
        return _Resp(404, {})


def _doc(path: str, **fields: str) -> dict[str, Any]:
    return {"name": f"projects/p/databases/(default)/documents/{path}",
            "fields": {k: {"stringValue": v} for k, v in fields.items()}}


async def test_a_straight_typed_brand_shows_the_curly_brands_badge() -> None:
    from urllib.parse import quote

    curly = "de’longhi"
    dev_id = "washer__de-longhi__x1"
    s = _RouteSession({
        f"devices/{dev_id}": _doc(f"devices/{dev_id}", brand="De’Longhi", brand_lc=curly,
                                  model="X1", status="pending"),
        f"brands/{quote(curly, safe='')}": _doc(f"brands/{curly}", brand="De’Longhi",
                                                status="approved"),
    })
    c = _client(s)
    out = await c.catalog_entry("De'Longhi", "X1", "washer")
    assert out["device"] and out["device"]["id"] == dev_id
    assert out["brand"] and out["brand"]["status"] == "approved"


async def test_a_brand_found_directly_reads_no_second_brand() -> None:
    dev_id = "washer__bosch__wat"
    s = _RouteSession({
        f"devices/{dev_id}": _doc(f"devices/{dev_id}", brand_lc="bosch", model="WAT"),
        "brands/bosch": _doc("brands/bosch", brand="Bosch", status="approved"),
    })
    c = _client(s)
    out = await c.catalog_entry("Bosch", "WAT", "washer")
    assert out["brand"]["status"] == "approved"
    assert sum("/brands/" in u for u, _kw in s.gets) == 1
