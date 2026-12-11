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
"""Item 745: uploads from Home Assistant left the store's counters behind.

The store audit of 2026-12-03 found 313 of 1,738 cycles uncounted, 110 programs showing
"0 recordings" while having some, and brands not auto-approving: the integration created
brands, devices, programs and cycles without the parent counter +1 the website sends in
the same commit, and approved devices without crediting the brand. The store rules accept
a +1 only alongside the new child it names (lastCycleId, lastProfileId, lastDeviceId,
lastApprovedDeviceId).
"""
import json
from unittest.mock import MagicMock

from custom_components.ha_washdata import store_client as sc
from custom_components.ha_washdata.store_client import StoreClient


class _Resp:
    def __init__(self, status=200, body=None):
        self.status = status
        self._body = body if body is not None else {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def json(self, **kw):
        return self._body

    async def text(self):
        return json.dumps(self._body) if not isinstance(self._body, str) else self._body


class _Session:
    def __init__(self):
        self.posts, self.gets = [], []
        self._post_queue, self._get_queue = [], []

    def queue_post(self, resp):
        self._post_queue.append(resp)

    def queue_get(self, resp):
        self._get_queue.append(resp)

    def post(self, url, **kw):
        self.posts.append((url, kw))
        return self._post_queue.pop(0) if self._post_queue else _Resp(200, {})

    def get(self, url, **kw):
        self.gets.append((url, kw))
        return self._get_queue.pop(0) if self._get_queue else _Resp(200, {})


META = {"applianceType": "washer", "brand": "Bosch", "model": "WAT28660", "program": "Cotton 40"}
PTS = [[0, 2000], [60, 100], [120, 0]]
D_ID = sc.device_id("washer", "Bosch", "WAT28660")
P_ID = sc.profile_id(D_ID, "Cotton 40")
C_ID = sc.trace_hash(P_ID, PTS)


def _client(session):
    return StoreClient(MagicMock(), project_id="washdata-store", api_key="KEY", session=session)


def _commits(session):
    return [kw["json"]["writes"] for url, kw in session.posts if url.endswith(":commit")]


def _commit_creating(session, coll):
    """The commits whose first write creates a doc in `coll`."""
    return [w for w in _commits(session) if f"/documents/{coll}/" in w[0].get("update", {}).get("name", "")]


def _bump(write):
    """(parent path, counter field, link field, linked child id) of a counter write."""
    upd = write["update"]
    (link, val), = upd["fields"].items()
    (tr,) = write["updateTransforms"]
    assert write["updateMask"] == {"fieldPaths": [link]}
    assert tr["increment"] == {"integerValue": "1"}
    assert write["currentDocument"] == {"exists": True}
    return upd["name"].split("/documents/", 1)[1], tr["fieldPath"], link, val["stringValue"]


async def test_each_create_carries_its_parent_counters_in_the_same_commit():
    s = _Session()
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))
    c = _client(s)
    res = await c.upload_reference_cycle("rt", "u1", "Alice", META, PTS, {}, 2, return_status=True)
    assert res == {"id": C_ID, "created": True}

    (brand,) = _commit_creating(s, "brands")
    assert len(brand) == 1  # a brand has no parent

    (dev,) = _commit_creating(s, "devices")
    assert [_bump(w) for w in dev[1:]] == [("brands/bosch", "deviceCount", "lastDeviceId", D_ID)]

    (prof,) = _commit_creating(s, "profiles")
    assert [_bump(w) for w in prof[1:]] == [(f"devices/{D_ID}", "profileCount", "lastProfileId", P_ID)]

    (cyc,) = _commit_creating(s, "cycles")
    assert [_bump(w) for w in cyc[1:]] == [
        (f"profiles/{P_ID}", "cycleCount", "lastCycleId", C_ID),
        (f"devices/{D_ID}", "cycleCount", "lastCycleId", C_ID),
        ("brands/bosch", "cycleCount", "lastCycleId", C_ID),
    ]


async def test_existing_child_is_not_counted_again_and_not_retried():
    """Re-sharing the same trace: the cycle already exists, so the commit (and with it
    every counter) is refused as ALREADY_EXISTS, and nothing is retried."""
    s = _Session()
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))
    for _ in range(4):  # brand, device + bump, profile + bump, cycle + bumps: all exist
        s.queue_post(_Resp(409, {"error": {"status": "ALREADY_EXISTS"}}))
    c = _client(s)
    res = await c.upload_reference_cycle("rt", "u1", "Alice", META, PTS, {}, 2, return_status=True)
    assert res == {"id": C_ID, "created": False}
    assert len(_commits(s)) == 4  # one commit per doc, no counter-less retry


async def test_refused_counters_fall_back_to_the_plain_create():
    """A counter the rules refuse (e.g. a parent doc gone) must not block the share:
    the child is created alone, as the website's batch fallback does."""
    s = _Session()
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))
    s.queue_post(_Resp(200, {}))                                               # brand
    s.queue_post(_Resp(200, {}))                                               # device + bump
    s.queue_post(_Resp(200, {}))                                               # profile + bump
    s.queue_post(_Resp(403, {"error": {"status": "PERMISSION_DENIED"}}))       # cycle + bumps
    s.queue_post(_Resp(200, {}))                                               # cycle alone
    c = _client(s)
    res = await c.upload_reference_cycle("rt", "u1", "Alice", META, PTS, {}, 2, return_status=True)
    assert res == {"id": C_ID, "created": True}
    cyc_commits = _commit_creating(s, "cycles")
    assert len(cyc_commits) == 2 and len(cyc_commits[0]) == 4 and len(cyc_commits[1]) == 1


def _confirm_session(dev_fields, brand_fields=None, threshold="5"):
    s = _Session()
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))  # token
    s.queue_post(_Resp(200, {}))                                        # confirm commit
    s.queue_get(_Resp(200, {"name": ".../devices/d1", "fields": dev_fields}))
    s.queue_get(_Resp(200, {"name": ".../config/site", "fields": {"confirmThreshold": {"integerValue": threshold}}}))
    if brand_fields is not None:
        s.queue_get(_Resp(200, {"name": ".../brands/bosch", "fields": brand_fields}))
    return s


async def test_promotion_credits_the_brand_and_then_approves_it():
    s = _confirm_session(
        {"confirmCount": {"integerValue": "5"}, "status": {"stringValue": "pending"},
         "brand_lc": {"stringValue": "bosch"}},
        brand_fields={"status": {"stringValue": "pending"}, "approvedDeviceCount": {"integerValue": "5"}},
    )
    s.queue_post(_Resp(200, {}))  # promote + credit
    s.queue_post(_Resp(200, {}))  # brand status flip
    c = _client(s)
    res = await c.confirm_device("rt", "u1", "d1")
    assert res["status"] == "approved"
    promote, flip = _commits(s)[1:]
    assert promote[0]["update"]["fields"]["status"] == {"stringValue": "approved"}
    assert _bump(promote[1]) == ("brands/bosch", "approvedDeviceCount", "lastApprovedDeviceId", "d1")
    assert flip[0]["update"]["name"].endswith("/documents/brands/bosch")
    assert flip[0]["update"]["fields"]["status"] == {"stringValue": "approved"}


async def test_brand_below_threshold_stays_pending():
    s = _confirm_session(
        {"confirmCount": {"integerValue": "5"}, "status": {"stringValue": "pending"},
         "brand_lc": {"stringValue": "bosch"}},
        brand_fields={"status": {"stringValue": "pending"}, "approvedDeviceCount": {"integerValue": "2"}},
    )
    s.queue_post(_Resp(200, {}))  # promote + credit
    c = _client(s)
    assert (await c.confirm_device("rt", "u1", "d1"))["status"] == "approved"
    assert len(_commits(s)) == 2  # confirm, promote+credit; no brand flip


async def test_refused_brand_credit_still_promotes_the_device_and_checks_the_brand():
    """The device is promoted alone, and a brand that already qualifies is still
    approved (website parity: it checks after every device promotion)."""
    s = _confirm_session(
        {"confirmCount": {"integerValue": "5"}, "status": {"stringValue": "pending"},
         "brand_lc": {"stringValue": "bosch"}},
        brand_fields={"status": {"stringValue": "pending"}, "approvedDeviceCount": {"integerValue": "6"}},
    )
    s.queue_post(_Resp(403, {"error": {"status": "PERMISSION_DENIED"}}))  # promote + credit
    s.queue_post(_Resp(200, {}))                                          # promote alone
    s.queue_post(_Resp(200, {}))                                          # brand status flip
    c = _client(s)
    assert (await c.confirm_device("rt", "u1", "d1"))["status"] == "approved"
    promote_alone, flip = _commits(s)[-2:]
    assert len(promote_alone) == 1 and promote_alone[0]["updateMask"] == {"fieldPaths": ["status"]}
    assert flip[0]["update"]["name"].endswith("/documents/brands/bosch")


async def test_a_later_confirm_of_an_approved_device_retries_the_brand_flip():
    """r16 B25: a brand flip that failed when its device was promoted is retried by
    the next confirmation of that device, without a second device approval or a
    second approvedDeviceCount credit."""
    s = _confirm_session(
        {"confirmCount": {"integerValue": "7"}, "status": {"stringValue": "approved"},
         "brand_lc": {"stringValue": "bosch"}},
        brand_fields={"status": {"stringValue": "pending"}, "approvedDeviceCount": {"integerValue": "5"}},
    )
    s.queue_post(_Resp(200, {}))  # brand status flip
    c = _client(s)
    assert (await c.confirm_device("rt", "u1", "d1"))["status"] == "approved"
    confirm, flip = _commits(s)
    assert len(flip) == 1 and flip[0]["updateMask"] == {"fieldPaths": ["status"]}
    assert flip[0]["update"]["name"].endswith("/documents/brands/bosch")
    assert "updateTransforms" not in flip[0]


async def test_a_confirm_skips_the_brand_read_once_this_client_approved_it():
    s = _confirm_session(
        {"confirmCount": {"integerValue": "7"}, "status": {"stringValue": "approved"},
         "brand_lc": {"stringValue": "bosch"}},
    )
    c = _client(s)
    c._brand_status_overrides["bosch"] = ("approved", "2026-12-11T00:00:00Z")  # noqa: SLF001
    assert (await c.confirm_device("rt", "u1", "d1"))["status"] == "approved"
    assert len(_commits(s)) == 1 and len(s.gets) == 2  # device + config, no brand read


async def test_a_brand_flip_on_retry_drops_the_cached_catalogue():
    """PR #558 review round 19: the retried brand flip left a cached pending brand
    in the catalogue cache, so the settings badge kept reading pending."""
    s = _confirm_session(
        {"confirmCount": {"integerValue": "7"}, "status": {"stringValue": "approved"},
         "brand_lc": {"stringValue": "bosch"}},
        brand_fields={"status": {"stringValue": "pending"}, "approvedDeviceCount": {"integerValue": "5"}},
    )
    s.queue_post(_Resp(200, {}))  # brand status flip
    c = _client(s)
    dropped: list[int] = []
    real = c._invalidate_catalog_cache  # noqa: SLF001

    def _spy() -> None:
        dropped.append(len(_commits(s)))
        real()

    c._invalidate_catalog_cache = _spy  # noqa: SLF001
    await c.confirm_device("rt", "u1", "d1")
    assert len(_commits(s)) == 2 and dropped[-1] == 2  # after the flip
