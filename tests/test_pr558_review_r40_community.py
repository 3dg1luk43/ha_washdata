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
"""PR #558 review round 40 reproducers: the community store (item 805)."""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from custom_components.ha_washdata import store_account
from custom_components.ha_washdata.profile_store import ProfileStore
from custom_components.ha_washdata.store import StoreBridge
from tests.test_pr558_review_r39_community import (
    _PTS,
    _HookSession,
    _NoReply,
    _creates,
    _ReadCancels,
)
from tests.test_store_bridge import BASE, FakeClient, bridge  # noqa: F401 - fixture
from tests.test_store_client import _Resp, _Session, _client, _cycle_write

_TOKEN = _Resp(200, {"id_token": "T", "expires_in": "3600"})


def _counted_cycle(writes: list[dict[str, Any]]) -> bool:
    return _creates(writes, "cycles") and len(writes) > 1


def _child_only_cycle(writes: list[dict[str, Any]]) -> bool:
    return _creates(writes, "cycles") and len(writes) == 1


# ── 1. a conflict on the retry of an unanswered counted create ───────────────

@pytest.mark.parametrize(
    ("counted", "created", "duplicates"),
    [
        # The counted commit had no answer; the retry's conflict may be its own write.
        (_NoReply, 1, 0),
        (lambda: _Resp(503, "UNAVAILABLE"), 1, 0),
        # A conflict on the first attempt: the store already had it.
        (lambda: _Resp(409, "ALREADY_EXISTS"), 0, 1),
    ],
)
async def test_a_retry_conflict_after_no_reply_is_not_a_duplicate(
    counted, created: int, duplicates: int,  # noqa: ANN001
) -> None:
    def hook(_url, writes):  # noqa: ANN001
        if _counted_cycle(writes):
            return counted()
        if _child_only_cycle(writes):
            return _Resp(409, "ALREADY_EXISTS")
        return None

    s = _HookSession(hook)
    s.queue_post(_TOKEN)
    c = _client(s)
    dups: set[int] = set()
    res = await c.upload_device_bundle(
        "rt", "u1", None, {"applianceType": "washer", "brand": "Bosch", "model": "WAT"},
        [{"program": "Cotton 40", "points": _PTS, "stats": {}, "qc": 3}],
        committed_duplicates=dups,
    )
    assert len(res["cycle_ids"]) == 1, res
    assert res["results"] == res["cycle_ids"], "the id stays for the local marker"
    assert (res["created"], res["duplicates"]) == (created, duplicates), res
    assert dups == ({0} if duplicates else set())


# ── 2. a legacy space in the stored brand id keeps the appliance's parent ────

def _device_doc(brand_lc: str) -> _Resp:
    return _Resp(200, {"name": ".../devices/washer__acme-home__x1",
                       "fields": {"brand_lc": {"stringValue": brand_lc}}})


@pytest.mark.parametrize(
    ("device", "brand_lc"),
    [
        # Shared before the names were cleaned, under a non-breaking space.
        (_device_doc("acme home"), "acme home"),
        # Not in the store yet: the cleaned brand id.
        (_Resp(404, {}), "acme home"),
    ],
)
async def test_a_plain_space_brand_finds_an_appliance_stored_under_a_legacy_space(
    device: _Resp, brand_lc: str,
) -> None:
    s = _Session()
    s.queue_post(_TOKEN)
    s.queue_get(device)
    c = _client(s)
    out = await c.upload_reference_cycle(
        "rt", "u1", None,
        {"applianceType": "washer", "brand": "ACME Home", "model": "X1",
         "program": "Eco", "sampleIntervalSec": 60},
        _PTS, {}, 3,
    )
    assert out, c.last_error()
    assert any("/devices/" in url for url, _kw in s.gets), "the appliance was not looked up"
    assert _cycle_write(s)["update"]["fields"]["brand_lc"] == {"stringValue": brand_lc}


# ── 3. a straight-typed brand finds appliances stored under a curly one ──────

_LEGACY = {"id": "washer__de-longhi__x1", "brand": "De’Longhi", "model": "X1",
           "applianceType": "washer", "status": "approved", "favoriteCount": 1}
_NEW = {"id": "washer__de-longhi__x2", "brand": "De'Longhi", "model": "X2",
        "applianceType": "washer", "status": "approved", "favoriteCount": 2}


@pytest.mark.parametrize("typed", ["De'Longhi", "De’Longhi"])
async def test_the_indexed_search_matches_a_legacy_brand_by_its_cleaned_form(
    typed: str, monkeypatch,  # noqa: ANN001
) -> None:
    c = _client(_Session())
    index = {
        "generatedAt": "2026-12-01T00:00:00.000Z",
        "brands": [{"id": "de’longhi", "brand_lc": "de’longhi", "status": "approved"},
                   {"id": "de'longhi", "brand_lc": "de'longhi", "status": "approved"},
                   {"id": "dyson", "brand_lc": "dyson", "status": "approved"}],
        "devices": [{**_LEGACY, "brand_lc": "de’longhi", "model_lc": "x1"},
                    {**_NEW, "brand_lc": "de'longhi", "model_lc": "x2"}],
    }

    async def _index():  # noqa: ANN202
        return index

    async def _delta(*_a):  # noqa: ANN002, ANN202
        return []

    monkeypatch.setattr(c, "_catalog_index", _index)
    monkeypatch.setattr(c, "_index_delta", _delta)
    found = await c.search_devices(typed, "washer")
    assert sorted(r["id"] for r in found) == sorted([_LEGACY["id"], _NEW["id"]])


def _query_rows(rows: list[dict[str, Any]], coll: str) -> _Resp:
    return _Resp(200, [
        {"document": {"name": f".../{coll}/{r['id']}",
                      "fields": {k: {"stringValue": v} for k, v in r.items() if k != "id"}}}
        for r in rows
    ])


class _DirectStore(_Session):
    """No search index: every list is a Firestore query, answered by its filter."""

    def get(self, url, **kw):  # noqa: ANN001, ANN003
        self.gets.append((url, kw))
        return _Resp(404, {})

    def post(self, url, **kw):  # noqa: ANN001, ANN003
        self.posts.append((url, kw))
        q = (kw.get("json") or {}).get("structuredQuery") or {}
        coll = q["from"][0]["collectionId"]
        filters = [f["fieldFilter"] for f in q["where"]["compositeFilter"]["filters"]
                   if "fieldFilter" in f]
        if coll == "brands":
            low = next(f["value"]["stringValue"] for f in filters
                       if f["op"] == "GREATER_THAN_OR_EQUAL")
            brands = [{"id": b, "brand_lc": b} for b in ("de’longhi", "de'longhi", "dyson")]
            return _query_rows([b for b in brands if b["id"].startswith(low)], "brands")
        bl = next(f["value"]["stringValue"] for f in filters
                  if f["field"]["fieldPath"] == "brand_lc")
        devices = [{**_LEGACY, "brand_lc": "de’longhi"}, {**_NEW, "brand_lc": "de'longhi"}]
        return _query_rows([
            {k: v for k, v in d.items() if k != "favoriteCount"}
            for d in devices if d["brand_lc"] == bl
        ], "devices")


@pytest.mark.parametrize("typed", ["De'Longhi", "De’Longhi"])
async def test_the_direct_search_matches_a_legacy_brand_by_its_cleaned_form(typed: str) -> None:
    s = _DirectStore()
    c = _client(s)
    found = await c.search_devices(typed, "washer")
    assert sorted(r["id"] for r in found) == sorted([_LEGACY["id"], _NEW["id"]])


async def test_a_brand_with_nothing_to_clean_reads_no_brand_list() -> None:
    s = _DirectStore()
    c = _client(s)
    await c.search_devices("Dyson", "washer")
    assert [kw["json"]["structuredQuery"]["from"][0]["collectionId"] for _u, kw in s.posts] \
        == ["devices"]


# ── 4. a marker the store confirms gone is cleared on disk ───────────────────

class _GoneThenFails(FakeClient):
    async def cycle_exists(self, cid):  # noqa: ANN001
        return False

    async def upload_reference_cycle(self, *a, **k):  # noqa: ANN002, ANN003
        return None

    def last_error(self):
        return "quota"


class _Unanswered(_GoneThenFails):
    async def cycle_exists(self, cid):  # noqa: ANN001
        return None


@pytest.mark.parametrize(("client", "kept"), [(_GoneThenFails, False), (_Unanswered, True)])
async def test_a_marker_cleared_for_a_gone_copy_is_saved(hass, client, kept: bool) -> None:  # noqa: ANN001
    """The store said the old copy is gone and the upload then failed: the clear
    was in memory only, so after a restart the marker came back."""
    ps = ProfileStore(hass, f"r40_clear_{kept}")
    await ps.async_add_cycle({
        "start_time": BASE.isoformat(), "duration": 3600, "status": "completed",
        "profile_name": "Cotton 40", "power_data": [[i * 60.0, 900.0] for i in range(61)],
    })
    cid = ps.get_past_cycles()[0]["id"]
    ps.set_cycle_store_share(cid, {"cycle_id": "old", "profile_id": "p0", "program": "Cotton"})
    await ps.async_save()
    hass.data[store_account._DATA_KEY] = {  # noqa: SLF001
        "store": MagicMock(async_save=AsyncMock()),
        "data": {"online_enabled": True, "account": {"refresh_token": "rt", "uid": "u1"}},
    }
    br = StoreBridge(hass, ps)
    br._client = client()  # noqa: SLF001
    res = await br.share_cycle(cid, "Cotton 40", "Bosch", "WAT", "washer")
    assert res.get("error"), res

    reloaded = ProfileStore(hass, f"r40_clear_{kept}")
    await reloaded.async_load()
    share = (reloaded.find_stored_cycle(cid)[0] or {}).get("store_share")
    assert (share is not None) is kept, share


# ── 5. consent is asked before each lookup ───────────────────────────────────

class _CountingLookups(FakeClient):
    def __init__(self) -> None:
        super().__init__()
        self.lookups = 0
        self.on_lookup = None

    async def cycle_exists(self, cid):  # noqa: ANN001
        self.lookups += 1
        if self.on_lookup:
            self.on_lookup()
        return True


def _online_off(hass: Any) -> None:
    store_account._data(hass)["online_enabled"] = False  # noqa: SLF001


async def _marked_cycles(bridge, n: int) -> tuple[Any, Any, Any, list[str]]:  # noqa: ANN001, F811
    br, ps, hass = bridge
    hass.data[store_account._DATA_KEY]["data"]["account"] = {  # noqa: SLF001
        "refresh_token": "rt", "uid": "u1"}
    for day in range(n):
        await ps.async_add_cycle({
            "start_time": BASE.replace(day=1 + day).isoformat(), "duration": 3600,
            "status": "completed", "profile_name": "Cotton 40",
            "power_data": [[i * 60.0, 900.0 + day] for i in range(61)],
        })
    cids = [c["id"] for c in ps.get_past_cycles()]
    for cid in cids:  # shared before under another name: each share looks it up
        ps.set_cycle_store_share(cid, {"cycle_id": f"old-{cid}", "profile_id": "p0",
                                       "program": "Cotton"})
    br._client = _CountingLookups()  # noqa: SLF001
    return br, ps, hass, cids


async def test_a_single_share_opted_out_while_downsampling_looks_nothing_up(bridge) -> None:  # noqa: F811
    br, _ps, hass, (cid,) = await _marked_cycles(bridge, 1)
    run = hass.async_add_executor_job.side_effect

    async def _exec(func, *a, **k):  # noqa: ANN001, ANN002, ANN003
        _online_off(hass)
        return await run(func, *a, **k)

    hass.async_add_executor_job = AsyncMock(side_effect=_exec)
    res = await br.share_cycle(cid, "Cotton 40", "Bosch", "WAT", "washer")
    assert res == {"error": "not_connected"}
    assert br._client.lookups == 0  # noqa: SLF001


async def test_a_bundle_opted_out_during_a_lookup_looks_nothing_more_up(bridge) -> None:  # noqa: F811
    br, _ps, hass, cids = await _marked_cycles(bridge, 2)
    br._client.on_lookup = lambda: _online_off(hass)  # noqa: SLF001
    res = await br.share_device(
        "Bosch", "WAT", "washer", [{"local_cycle_id": c, "program": "Cotton 40"} for c in cids])
    assert res == {"error": "not_connected"}
    assert br._client.lookups == 1  # noqa: SLF001


_BUNDLE = ({"applianceType": "washer", "brand": "Müller", "model": "X1"},
           [{"program": "Vorwäsche", "points": _PTS, "stats": {}, "qc": 3}])


async def test_a_bundle_opted_out_during_sign_in_reads_nothing() -> None:
    consent = {"on": True}

    def hook(url, _writes):  # noqa: ANN001
        if "securetoken" in url:
            consent["on"] = False
            return _Resp(200, {"id_token": "T", "expires_in": "3600"})
        return None

    s = _HookSession(hook)
    c = _client(s)
    res = await c.upload_device_bundle(
        "rt", "u1", None, {**_BUNDLE[0], "brand": "De'Longhi"}, _BUNDLE[1],
        should_cancel=lambda: False, may_publish=lambda: consent["on"],
    )
    assert res.get("error") == "not_connected" and not res.get("cancelled"), res
    assert s.gets == []


async def test_a_bundle_opted_out_during_an_english_lookup_reads_no_more() -> None:
    flag = {"on": False}
    s = _ReadCancels(flag)
    c = _client(s)
    res = await c.upload_device_bundle(
        "rt", "u1", None, *_BUNDLE,
        should_cancel=lambda: False, may_publish=lambda: not flag["on"],
    )
    assert res.get("error") == "not_connected" and not res.get("cancelled"), res
    assert len(s.gets) == 1
    assert not any(":commit" in url for url, _kw in s.posts)


async def test_a_cancel_during_an_english_lookup_still_reads_cancelled() -> None:
    flag = {"on": False}
    s = _ReadCancels(flag)
    c = _client(s)
    res = await c.upload_device_bundle(
        "rt", "u1", None, *_BUNDLE,
        should_cancel=lambda: flag["on"], may_publish=lambda: not flag["on"],
    )
    assert res.get("cancelled") is True and "error" not in res, res

