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
"""PR #558 review round 39 reproducers: the community store (item 804)."""
from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any

import pytest

from custom_components.ha_washdata import store_account
from custom_components.ha_washdata.profile_store import ProfileStore
from tests.test_store_bridge import BASE, bridge  # noqa: F401 - fixture
from tests.test_store_client import _Resp, _Session, _client

_NULL = {"nullValue": None}
_ALICE = {"stringValue": "Alice Realname"}


class _HookSession(_Session):
    """``hook(url, writes)`` runs as each request is posted (a user action during
    it); a response it returns answers that request."""

    def __init__(self, hook=None):  # noqa: ANN001
        super().__init__()
        self.hook = hook

    def post(self, url, **kw):  # noqa: ANN001, ANN003
        resp = self.hook(url, (kw.get("json") or {}).get("writes") or []) if self.hook else None
        if resp is not None:
            self.posts.append((url, kw))
            return resp
        return super().post(url, **kw)


def _creates(writes: list[dict[str, Any]], coll: str) -> bool:
    return any(f"/documents/{coll}/" in w.get("update", {}).get("name", "")
               and w.get("currentDocument") == {"exists": False} for w in writes)


def _cycle_names(session: _Session) -> list[tuple[int, Any]]:
    """(writes in the commit, uploaderName) of each cycle create sent, in order."""
    out = []
    for url, kw in session.posts:
        writes = (kw.get("json") or {}).get("writes") or []
        if url.endswith(":commit") and _creates(writes, "cycles"):
            cyc = next(w for w in writes if "/cycles/" in w["update"]["name"])
            out.append((len(writes), cyc["update"]["fields"]["uploaderName"]))
    return out


def _name_off(hass: Any) -> None:
    """The user turns off ``share_name`` (what async_set_prefs does in memory)."""
    data = store_account._data(hass)  # noqa: SLF001
    data["prefs"] = {**store_account.get_prefs(hass), "share_name": False}


async def _real_bridge(bridge, hook, cycles: int = 1):  # noqa: ANN001, F811
    br, ps, hass = bridge
    s = _HookSession(hook)
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))
    br._client = _client(s)  # noqa: SLF001
    await store_account.async_set_account(
        hass, {"refresh_token": "rt", "uid": "u1", "name": "Alice Realname"})
    await store_account.async_set_prefs(hass, {"share_name": True})
    for day in range(cycles):
        t0 = BASE + timedelta(days=day)
        await ps.async_add_cycle({
            "start_time": t0.isoformat(), "duration": 3600, "status": "completed",
            "profile_name": "Cotton 40",
            "power_data": [[i * 60.0, 1000.0 + day] for i in range(61)],
        })
    return br, ps, hass, s, [c["id"] for c in ps.get_past_cycles()]


# ── 1. display-name consent holds at each cycle send (store.py 4912555583) ─────

async def test_a_single_share_drops_a_name_withdrawn_during_its_writes(bridge) -> None:  # noqa: F811
    """share_name turned off while the program was created: the cycle went out
    with the name captured before the upload."""
    box: dict[str, Any] = {}

    def hook(_url, writes):  # noqa: ANN001
        if _creates(writes, "profiles"):
            _name_off(box["hass"])

    br, _ps, hass, s, (cid,) = await _real_bridge(bridge, hook)
    box["hass"] = hass
    res = await br.share_cycle(cid, "Cotton 40", "Bosch", "WAT", "washer", sample_interval_sec=60)
    assert res.get("store_cycle_id"), res
    assert _cycle_names(s) == [(4, _NULL)]


async def test_the_child_only_retry_drops_a_name_withdrawn_meanwhile(bridge) -> None:  # noqa: F811
    box: dict[str, Any] = {}

    def hook(_url, writes):  # noqa: ANN001
        if _creates(writes, "cycles") and len(writes) > 1:
            _name_off(box["hass"])
            return _Resp(403, "PERMISSION_DENIED")
        return None

    br, _ps, hass, s, (cid,) = await _real_bridge(bridge, hook)
    box["hass"] = hass
    res = await br.share_cycle(cid, "Cotton 40", "Bosch", "WAT", "washer", sample_interval_sec=60)
    assert res.get("store_cycle_id"), res
    assert _cycle_names(s) == [(4, _ALICE), (1, _NULL)]


async def test_a_bundle_keeps_the_name_until_it_is_withdrawn(bridge) -> None:  # noqa: F811
    box: dict[str, Any] = {}

    def hook(_url, writes):  # noqa: ANN001
        if _creates(writes, "cycles"):
            _name_off(box["hass"])

    br, _ps, hass, s, cids = await _real_bridge(bridge, hook, cycles=2)
    box["hass"] = hass
    res = await br.share_device(
        "Bosch", "WAT", "washer", [{"local_cycle_id": c, "program": "Cotton 40"} for c in cids])
    assert res.get("created") == 2, res
    assert _cycle_names(s) == [(4, _ALICE), (4, _NULL)]


# ── 2. confirm_device: the device's approval is published first ──────────────

async def test_a_promoted_device_is_approved_locally_before_the_brand_step() -> None:
    s = _Session()
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))  # token
    s.queue_post(_Resp(200, {}))                                        # confirm
    s.queue_get(_Resp(200, {"name": ".../devices/d1", "fields": {
        "confirmCount": {"integerValue": "5"}, "status": {"stringValue": "pending"},
        "brand_lc": {"stringValue": "bosch"}}}))
    s.queue_get(_Resp(200, {"name": ".../config/site", "fields": {
        "confirmThreshold": {"integerValue": "5"}}}))
    s.queue_post(_Resp(200, {}))                                        # promote + credit
    c = _client(s)
    seen: dict[str, Any] = {}

    async def _brand(_token, brand_lc, _may=None):  # noqa: ANN001
        # A slow brand lookup: an approved-only search now must see the device.
        seen["override"] = c._status_overrides.get("d1", ("",))[0]  # noqa: SLF001
        seen["gen"] = c._cache_gen  # noqa: SLF001

    gen0 = c._cache_gen  # noqa: SLF001
    c._maybe_promote_brand = _brand  # noqa: SLF001
    res = await c.confirm_device("refresh", "u1", "d1")
    assert res["status"] == "approved"
    assert seen["override"] == "approved"
    # The confirm drops the cache once; the approval drops it again before the brand.
    assert seen["gen"] >= gen0 + 2


# ── 4. an unconfirmed create stays unconfirmed across the retry decision ─────

class _NoReply(_Resp):
    async def __aenter__(self):
        raise TimeoutError


@pytest.mark.parametrize(
    ("counted", "retry", "stop_before_retry", "unknown"),
    [
        (_Resp(503, "UNAVAILABLE"), None, True, True),
        (_NoReply(), _Resp(403, "PERMISSION_DENIED"), False, True),
        (_Resp(503, "UNAVAILABLE"), _Resp(403, "PERMISSION_DENIED"), False, True),
        (_Resp(403, "PERMISSION_DENIED"), _Resp(403, "PERMISSION_DENIED"), False, False),
        (_Resp(403, "PERMISSION_DENIED"), None, True, False),
    ],
)
async def test_an_unanswered_counted_create_stays_unconfirmed(
    counted, retry, stop_before_retry: bool, unknown: bool,  # noqa: ANN001
) -> None:
    """The counted commit's outcome is unknown (a 503, a timeout): a stop before the
    child-only retry, or a definite refusal of the retry, does not prove it failed.
    Two definite refusals leave nothing unconfirmed."""
    s = _Session()
    s.queue_post(counted)
    if retry is not None:
        s.queue_post(retry)
    c = _client(s)
    answers = iter([True, not stop_before_retry])
    ok = await c._commit_create_ex(  # noqa: SLF001
        "tok", "cycles/c1", {"a": 1}, counters=[{"x": 1}], may_publish=lambda: next(answers),
    )
    assert ok == (False, False)
    assert len(s.posts) == (1 if stop_before_retry else 2)
    assert c.last_create_unconfirmed() is unknown


# ── 5. a cancel stops the preflight lookups ──────────────────────────────────

_META = {"applianceType": "washer", "brand": "De'Longhi", "model": "X1",
         "program": "Vorwäsche", "sampleIntervalSec": 60}
_PTS = [[0.0, 900.0], [60.0, 900.0], [120.0, 0.0]]


def _cancel_on_token(flag: dict[str, bool]):  # noqa: ANN202
    def hook(url, _writes):  # noqa: ANN001
        if "securetoken" in url:
            flag["on"] = True
            return _Resp(200, {"id_token": "T", "expires_in": "3600"})
        return None
    return hook


class _ReadCancels(_Session):
    """Signs in, then answers every read with an existing document; the user
    cancels while the first read is answered."""

    def __init__(self, flag: dict[str, bool]) -> None:
        super().__init__()
        self.flag = flag
        self.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))

    def get(self, url, **kw):  # noqa: ANN001, ANN003
        self.flag["on"] = True
        self.gets.append((url, kw))
        return _Resp(200, {"name": "projects/p/databases/(default)/documents/x/y", "fields": {}})


async def test_a_bundle_cancelled_during_sign_in_reads_nothing() -> None:
    flag = {"on": False}
    s = _HookSession(_cancel_on_token(flag))
    c = _client(s)
    res = await c.upload_device_bundle(
        "rt", "u1", None, {"applianceType": "washer", "brand": "De'Longhi", "model": "X1"},
        [{"program": "Eco", "points": _PTS, "stats": {}, "qc": 3}],
        should_cancel=lambda: flag["on"],
    )
    assert res.get("cancelled") is True
    assert s.gets == []


async def test_a_bundle_cancelled_during_an_english_lookup_reads_no_more() -> None:
    """Brand, appliance and program all outside the English rule: the brand exists
    (read), and the user cancels while that read is answered."""
    flag = {"on": False}
    s = _ReadCancels(flag)
    c = _client(s)
    res = await c.upload_device_bundle(
        "rt", "u1", None, {"applianceType": "washer", "brand": "Müller", "model": "X1"},
        [{"program": "Vorwäsche", "points": _PTS, "stats": {}, "qc": 3}],
        should_cancel=lambda: flag["on"],
    )
    assert res.get("cancelled") is True
    assert len(s.gets) == 1


async def test_a_single_share_cancelled_during_sign_in_reads_nothing() -> None:
    flag = {"on": False}
    s = _HookSession(_cancel_on_token(flag))
    c = _client(s)
    out = await c.upload_reference_cycle(
        "rt", "u1", None, dict(_META), _PTS, {}, 3, may_publish=lambda: not flag["on"],
    )
    assert out is None
    assert s.gets == []


async def test_a_single_share_cancelled_during_an_english_lookup_reads_no_more() -> None:
    flag = {"on": False}
    s = _ReadCancels(flag)
    c = _client(s)
    out = await c.upload_reference_cycle(
        "rt", "u1", None, {**_META, "brand": "Müller"}, _PTS, {}, 3,
        may_publish=lambda: not flag["on"],
    )
    assert out is None
    assert len(s.gets) == 1


# ── 6. a save cancelled behind another write is repeated at retirement ───────

async def test_a_save_cancelled_behind_another_write_lands_at_retirement(hass) -> None:
    """Unload cancelled a share while its marker's save waited for the Store's write
    lock: nothing was written and retirement had nothing pending, so the reloaded
    store had no marker and a renamed program could share the cycle again."""
    ps = ProfileStore(hass, "r39_marker")
    await ps.async_add_cycle({
        "start_time": BASE.isoformat(), "duration": 3600, "status": "completed",
        "profile_name": "Cotton 40", "power_data": [[i * 60.0, 900.0] for i in range(61)],
    })
    await ps.async_save()
    cid = ps.get_past_cycles()[0]["id"]
    ps.set_cycle_store_share(cid, {"cycle_id": "s1", "profile_id": "p1", "program": "Cotton 40"})

    lock = ps._store._write_lock  # noqa: SLF001 - another write holds the Store
    await lock.acquire()
    task = asyncio.create_task(ps.async_save())
    for _ in range(5):
        await asyncio.sleep(0)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    lock.release()
    await ps.async_retire()

    reloaded = ProfileStore(hass, "r39_marker")
    await reloaded.async_load()
    assert (reloaded.find_stored_cycle(cid)[0] or {}).get("store_share", {}).get("cycle_id") == "s1"
