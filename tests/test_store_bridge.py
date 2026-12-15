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
"""Phase E: StoreBridge orchestration (connect/import/share/catalog) with a fake client."""
import asyncio
import inspect
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.ha_washdata import store_account
from custom_components.ha_washdata.profile_store import ProfileStore
from custom_components.ha_washdata.store import StoreBridge, _cycle_upload_stats


def _trace(peak: int, n: int = 40, step: int = 60) -> list[list[int]]:
    """A store trace that clears the import quality bar (>= 30 points, audit STORE-03)."""
    return [[i * step, peak if i < n - 2 else (100 if i == n - 2 else 0)] for i in range(n)]

BASE = datetime(2023, 1, 1, 10, 0, 0, tzinfo=timezone.utc)


def test_cycle_upload_stats_omits_unknown_energy():
    """energy_wh is uploaded only when known+positive so a missing/zero value can't
    drag the community store's per-program energy average down (B8)."""
    pts = [[0.0, 1000.0], [60.0, 1000.0]]
    # Known positive energy -> present.
    known = _cycle_upload_stats({"energy_wh": 800.0, "duration": 3600.0}, pts)
    assert known["energy_wh"] == 800.0
    assert known["duration"] == 3600.0 and known["peak_w"] == 1000.0
    # Absent energy -> field omitted entirely (not sent as 0).
    missing = _cycle_upload_stats({"duration": 3600.0}, pts)
    assert "energy_wh" not in missing
    # Explicit zero energy -> also omitted.
    zero = _cycle_upload_stats({"energy_wh": 0.0}, pts)
    assert "energy_wh" not in zero
    # Non-numeric energy -> omitted, never raises.
    bad = _cycle_upload_stats({"energy_wh": "oops"}, pts)
    assert "energy_wh" not in bad


class FakeClient:
    def __init__(self):
        # The real client is shared install-wide, so the bridge wraps each upload and its
        # last_error() read in one critical section; the fake needs the same lock object.
        self.write_lock = asyncio.Lock()
        self.token = "TOK"
        self.uploaded = None
        self.cycle = None
        self.confirmed = None
        self.rated = None
        self.last_refresh_token = None
        self.token_uid = "u1"  # the uid the token endpoint returns (audit STORE-18)
    async def ensure_id_token(self, rt):
        self.last_refresh_token = rt  # record so tests can assert the token is forwarded
        return self.token
    def last_error(self):
        return None
    def last_refusal(self):
        return None
    def last_create_unconfirmed(self):
        return False
    def verified_uid(self, rt):
        return self.token_uid if rt == self.last_refresh_token else None
    async def get_cycle(self, cid):
        return self.cycle
    async def cycle_exists(self, cid):
        # This fake uploads under a fixed id, not the content hash the bridge predicts,
        # so a re-share looks like a copy elsewhere (item 746); "gone" lets it proceed.
        return False
    async def search_devices(self, brand, appliance_type, model_query=None, include_pending=False):
        self.last_search = {"brand": brand, "appliance_type": appliance_type, "model_query": model_query, "include_pending": include_pending}
        return [{"id": "d1", "brand": "Bosch", "status": "pending", "confirmCount": 2}]
    async def list_brands(self, q, include_pending=True):
        self.last_brands = {"q": q, "include_pending": include_pending}
        return [{"id": "bosch", "brand": "Bosch", "status": "approved"}]
    async def get_profiles(self, did, include_pending=True):
        self.last_get_profiles = {"did": did, "include_pending": include_pending}
        return getattr(self, "profiles", [{"id": "p1", "program": "Cotton 40"}])
    async def device_profiles(self, brand, model, appliance_type):
        self.last_device_profiles = {"brand": brand, "model": model, "appliance_type": appliance_type}
        return {"device_id": f"{appliance_type}__{brand.lower()}__{model.lower()}", "items": [{"id": "p1", "program": "Cotton 40"}]}
    async def get_cycles(self, pid):
        return getattr(self, "cycles", [{"id": "c1"}])
    async def get_device_quality(self, did):
        return {"avg": 4.5, "count": 2}
    async def confirm_device(self, rt, uid, did, may_publish=None):
        self.confirmed = {"rt": rt, "uid": uid, "did": did}
        return {"confirmed": True, "confirmCount": 3, "status": "pending"}
    async def rate_device(self, rt, uid, did, rating):
        self.rated = {"rt": rt, "uid": uid, "did": did, "rating": rating}
        return True
    async def upload_reference_cycle(self, rt, uid, name, meta, points, stats, qc, may_publish=None, _intended=None, return_status=False):
        self.uploaded = {"uid": uid, "name": name() if callable(name) else name, "meta": meta, "points": points, "stats": stats, "qc": qc}
        return "newcycle"
    async def upload_device_bundle(self, rt, uid, name, device_meta, items, should_cancel=None, committed=None, committed_duplicates=None, may_publish=None):
        self.uploaded_bundle = {"rt": rt, "uid": uid, "name": name() if callable(name) else name, "device_meta": device_meta, "items": items}
        return {"ok": True, "cycle_ids": [f"c{i}" for i in range(len(items))], "errors": []}
    async def get_device_bundle(self, device_id, include_pending=True):
        return getattr(self, "bundle", {"device_id": device_id, "profiles": []})
    async def bump_downloads(self, store_ids):
        self.bumped_downloads = list(store_ids or [])
        return None
    async def bump_analytics(self, metric, count=1):
        self.bumped_analytics = (metric, count)
        return None


@pytest.fixture
def bridge():
    hass = MagicMock()
    hass.data = {}
    fake = MagicMock()
    fake.async_save = AsyncMock()
    hass.data[store_account._DATA_KEY] = {"store": fake, "data": {"online_enabled": True, "account": {}}}

    async def _exec(func, *a, **k):
        return await func(*a, **k) if inspect.iscoroutinefunction(func) else func(*a, **k)

    hass.async_add_executor_job = AsyncMock(side_effect=_exec)
    hass.async_create_task = lambda coro, *a: asyncio.create_task(coro)
    # Mirror real hass: schedule the coroutine so fire-and-forget telemetry runs
    # (and doesn't leak a "coroutine was never awaited" warning).
    hass.async_create_background_task = lambda coro, *a, **k: asyncio.create_task(coro)
    with patch("custom_components.ha_washdata.profile_store.WashDataStore"):
        ps = ProfileStore(hass, "e", min_duration_ratio=0.0, max_duration_ratio=3.0)
        ps._store.async_load = AsyncMock(return_value=None)
        ps._store.async_save = AsyncMock()
        br = StoreBridge(hass, ps)
        br._client = FakeClient()
        yield br, ps, hass


@pytest.mark.asyncio
async def test_connect_persists_account_globally(bridge):
    br, ps, hass = bridge
    res = await br.connect("refresh", "u1", "Alice")
    assert res["connected"] is True and res["uid"] == "u1"
    # connect() must forward the SUPPLIED refresh token to the client for validation.
    assert br._client.last_refresh_token == "refresh"
    # Account lives in the integration-wide store, NOT the per-device ProfileStore.
    assert store_account.get_account(hass)["refresh_token"] == "refresh"
    assert ps.get_store_account() == {}


@pytest.mark.asyncio
async def test_connect_rejects_bad_token(bridge):
    br, ps, hass = bridge
    br._client.token = None
    res = await br.connect("bad", "u1", "Alice")
    assert res == {"error": "token_invalid"}
    assert store_account.get_account(hass) == {}


@pytest.mark.asyncio
async def test_status_reads_global(bridge):
    br, ps, hass = bridge
    await br.connect("refresh", "u1", "Alice")
    st = br.status()
    assert st["enabled"] is True and st["connected"] is True and st["uid"] == "u1"
    assert "refresh_token" not in st


@pytest.mark.asyncio
async def test_list_brands_and_search_passthrough(bridge):
    br, ps, hass = bridge
    await br.list_brands("bo", include_pending=True)
    assert br._client.last_brands == {"q": "bo", "include_pending": True}
    await br.search_devices("bosch", "washer", model_query="wat", include_pending=True)
    assert br._client.last_search["model_query"] == "wat" and br._client.last_search["include_pending"] is True


@pytest.mark.asyncio
async def test_confirm_and_rate_require_connection(bridge):
    br, ps, hass = bridge
    assert await br.confirm_device("d1") == {"error": "not_connected"}
    assert await br.rate_device("d1", 4) == {"error": "not_connected"}


@pytest.mark.asyncio
async def test_confirm_and_rate_when_connected(bridge):
    br, ps, hass = bridge
    await br.connect("refresh", "u1", "Alice")
    res = await br.confirm_device("d1")
    assert res["confirmCount"] == 3 and br._client.confirmed["uid"] == "u1"
    assert await br.rate_device("d1", 4) == {"ok": True}
    assert br._client.rated["rating"] == 4


@pytest.mark.asyncio
async def test_device_profiles_maps_type(bridge):
    br, ps, hass = bridge
    res = await br.device_profiles("Bosch", "WAT", "washing_machine")
    # HA washing_machine -> catalog washer before resolving the deviceId.
    assert br._client.last_device_profiles["appliance_type"] == "washer"
    assert res["device_id"].startswith("washer__") and res["items"][0]["program"] == "Cotton 40"


@pytest.mark.asyncio
async def test_import_cycle_adds_reference(bridge):
    br, ps, hass = bridge
    br._client.cycle = {
        "id": "storecyc", "program_lc": "cotton-40", "createdAt": "2026-01-01T00:00:00Z",
        "importable": _trace(2000),
        "trace": {"points": [[0, 2000]], "sampleIntervalSec": 60},
    }
    res = await br.import_cycle("storecyc", new_profile_name="Cotton 40")
    assert res["profile"] == "Cotton 40"
    refs = ps.get_reference_cycles()
    assert len(refs) == 1 and refs[0]["meta"]["source"] == "store:storecyc"
    assert ps.get_past_cycles() == []  # isolation preserved
    # The full importable waveform must be persisted (not truncated/wrong): all three
    # samples survive the store round-trip.
    stored = ps.get_cycle_power_data(refs[0]["id"])
    assert [[round(o), round(w)] for o, w in stored] == _trace(2000)


@pytest.mark.asyncio
async def test_import_cycle_unsupported_schema(bridge):
    br, ps, hass = bridge
    br._client.cycle = {"id": "x", "importable": None}
    res = await br.import_cycle("x")
    assert res == {"error": "unsupported_schema"}


@pytest.mark.asyncio
async def test_share_cycle_requires_connection(bridge):
    br, ps, hass = bridge
    res = await br.share_cycle("local1", "Cotton 40", "Bosch", "WAT", "washer")
    assert res == {"error": "not_connected"}


@pytest.mark.asyncio
async def test_share_cycle_maps_washing_machine_to_washer(bridge):
    br, ps, hass = bridge
    await br.connect("refresh", "u1", "Alice")
    await ps.async_add_cycle({
        "start_time": BASE.isoformat(), "duration": 3600, "status": "completed",
        "profile_name": "Cotton 40",
        "power_data": [((BASE + timedelta(seconds=i * 60)).isoformat(), 1000.0) for i in range(61)],
    })
    local_id = ps.get_past_cycles()[0]["id"]
    # HA device type is washing_machine; the catalog only knows washer.
    await br.share_cycle(local_id, "Cotton 40", "Bosch", "WAT", "washing_machine", sample_interval_sec=60)
    assert br._client.uploaded["meta"]["applianceType"] == "washer"


@pytest.mark.asyncio
async def test_share_cycle_uploads_with_derived_qc(bridge):
    br, ps, hass = bridge
    await br.connect("refresh", "u1", "Alice")
    await ps.async_add_cycle({
        "start_time": BASE.isoformat(),
        "duration": 3600,
        "status": "completed",
        "profile_name": "Cotton 40",
        "power_data": [((BASE + timedelta(seconds=i * 60)).isoformat(), 1000.0) for i in range(61)],
    })
    local_id = ps.get_past_cycles()[0]["id"]
    res = await br.share_cycle(local_id, "Cotton 40", "Bosch", "WAT28660", "washer", sample_interval_sec=60)
    assert res == {"store_cycle_id": "newcycle"}
    up = br._client.uploaded
    assert up["uid"] == "u1" and up["qc"] == 3  # plain detected golden -> manual
    assert up["meta"]["brand"] == "Bosch" and up["meta"]["program"] == "Cotton 40"
    assert len(up["points"]) >= 2


@pytest.mark.asyncio
async def test_share_device_forwards_items(bridge):
    br, ps, hass = bridge
    await br.connect("refresh", "u1", "Alice")  # sets the global account
    await ps.async_add_cycle({
        "start_time": BASE.isoformat(), "duration": 3600, "status": "completed",
        "profile_name": "Cotton 40",
        "power_data": [[i * 60.0, 1000.0] for i in range(61)],
    })
    cid = ps.get_past_cycles()[0]["id"]
    res = await br.share_device(
        "Bosch", "WAT28", "washing_machine",
        [{"local_cycle_id": cid, "program": "Cotton 40"}],
    )
    assert res.get("ok") is True
    up = br._client.uploaded_bundle
    # HA washing_machine maps to the store's washer type; item carries the program + trace.
    assert up["device_meta"] == {"applianceType": "washer", "brand": "Bosch", "model": "WAT28"}
    assert len(up["items"]) == 1
    assert up["items"][0]["program"] == "Cotton 40" and up["items"][0]["points"]


@pytest.mark.asyncio
async def test_share_device_requires_connection(bridge):
    br, ps, hass = bridge
    res = await br.share_device("Bosch", "WAT28", "washer", [{"local_cycle_id": "x", "program": "P"}])
    assert res == {"error": "not_connected"}


@pytest.mark.asyncio
async def test_download_device_adopts_bundle(bridge):
    br, ps, hass = bridge
    br._client.bundle = {"device_id": "d1", "profiles": [
        {"id": "p1", "program": "Cotton 40", "cycles": [
            {"id": "c1", "importable": _trace(2000), "createdAt": "t",
             "trace": {"sampleIntervalSec": 60}},
        ]},
        {"id": "p2", "program": "Eco 50", "cycles": [
            {"id": "c2", "importable": _trace(1500), "createdAt": "t",
             "trace": {"sampleIntervalSec": 60}},
        ]},
    ]}
    res = await br.download_device("d1")
    assert res == {"profiles_adopted": 2, "cycles_imported": 2, "cycles_skipped": 0, "phases_applied": 0, "settings": {}}
    refs = ps.get_reference_cycles()
    assert {r["profile_name"] for r in refs} == {"Cotton 40", "Eco 50"}
    assert ps.get_past_cycles() == []  # real data untouched


@pytest.mark.asyncio
async def test_download_device_is_idempotent(bridge):
    br, ps, hass = bridge
    br._client.bundle = {"device_id": "d1", "profiles": [
        {"id": "p1", "program": "Cotton 40", "cycles": [
            {"id": "c1", "importable": _trace(2000), "createdAt": "t",
             "trace": {"sampleIntervalSec": 60}},
        ]},
    ]}
    first = await br.download_device("d1")
    assert first == {"profiles_adopted": 1, "cycles_imported": 1, "cycles_skipped": 0, "phases_applied": 0, "settings": {}}
    # Re-downloading the same device must not duplicate the already-imported cycle.
    second = await br.download_device("d1")
    assert second == {"profiles_adopted": 0, "cycles_imported": 0, "cycles_skipped": 0, "phases_applied": 0, "settings": {}}
    assert len(ps.get_reference_cycles()) == 1


@pytest.mark.asyncio
async def test_share_device_attaches_phases(bridge):
    br, ps, hass = bridge
    await br.connect("refresh", "u1", "Alice")
    await ps.async_add_cycle({
        "start_time": BASE.isoformat(), "duration": 3600, "status": "completed",
        "profile_name": "Cotton 40",
        "power_data": [[i * 60.0, 1000.0] for i in range(61)],
    })
    cid = ps.get_past_cycles()[0]["id"]
    ps._data.setdefault("profiles", {}).setdefault("Cotton 40", {})
    await ps.async_set_profile_phase_ranges("Cotton 40", [{"name": "Wash", "start": 0, "end": 600}])
    res = await br.share_device(
        "Bosch", "WAT28", "washing_machine",
        [{"local_cycle_id": cid, "program": "Cotton 40"}],
        include_phases=["Cotton 40"],
    )
    assert res.get("ok") is True
    item = br._client.uploaded_bundle["items"][0]
    assert item["phases"] == [{"name": "Wash", "start": 0.0, "end": 600.0}]
    assert item["phaseSourceCycleId"]  # non-empty deterministic id


@pytest.mark.asyncio
async def test_share_device_omits_phases_when_not_requested(bridge):
    br, ps, hass = bridge
    await br.connect("refresh", "u1", "Alice")
    await ps.async_add_cycle({
        "start_time": BASE.isoformat(), "duration": 3600, "status": "completed",
        "profile_name": "Cotton 40", "power_data": [[i * 60.0, 1000.0] for i in range(61)],
    })
    cid = ps.get_past_cycles()[0]["id"]
    ps._data.setdefault("profiles", {}).setdefault("Cotton 40", {})
    await ps.async_set_profile_phase_ranges("Cotton 40", [{"name": "Wash", "start": 0, "end": 600}])
    await br.share_device("Bosch", "WAT28", "washer", [{"local_cycle_id": cid, "program": "Cotton 40"}])
    assert "phases" not in br._client.uploaded_bundle["items"][0]


@pytest.mark.asyncio
async def test_download_device_applies_phases(bridge):
    br, ps, hass = bridge
    br._client.bundle = {"device_id": "d1", "profiles": [
        {"id": "p1", "program": "Cotton 40", "phases": [{"name": "Rinse", "start": 0, "end": 300}],
         "cycles": [
            {"id": "c1", "importable": _trace(2000), "createdAt": "t",
             "trace": {"sampleIntervalSec": 60}},
         ]},
    ]}
    res = await br.download_device("d1", "washer")
    assert res["profiles_adopted"] == 1 and res["phases_applied"] == 1
    ranges = ps.get_profile_phase_ranges("Cotton 40")
    assert ranges == [{"name": "Rinse", "start": 0.0, "end": 300.0, "description": ""}]
    # The label was reconciled into the custom-phase catalog.
    assert any(p.get("name", "").casefold() == "rinse" for p in ps.list_phase_catalog("washer"))


@pytest.mark.asyncio
async def test_share_device_carries_settings(bridge):
    br, ps, hass = bridge
    await br.connect("refresh", "u1", "Alice")
    await ps.async_add_cycle({
        "start_time": BASE.isoformat(), "duration": 3600, "status": "completed",
        "profile_name": "Cotton 40", "power_data": [[i * 60.0, 1000.0] for i in range(61)],
    })
    cid = ps.get_past_cycles()[0]["id"]
    res = await br.share_device(
        "Bosch", "WAT28", "washer", [{"local_cycle_id": cid, "program": "Cotton 40"}],
        settings={"off_delay": 180, "start_threshold_w": 12.0},
    )
    assert res.get("ok") is True
    assert br._client.uploaded_bundle["device_meta"]["settings"] == {"off_delay": 180, "start_threshold_w": 12.0}


@pytest.mark.asyncio
async def test_download_device_returns_settings(bridge):
    br, ps, hass = bridge
    br._client.bundle = {"device_id": "d1", "settings": {"off_delay": 180}, "profiles": [
        {"id": "p1", "program": "Cotton 40", "cycles": [
            {"id": "c1", "importable": _trace(2000), "createdAt": "t",
             "trace": {"sampleIntervalSec": 60}},
        ]},
    ]}
    res = await br.download_device("d1", "washer")
    assert res["settings"] == {"off_delay": 180}
    assert res["profiles_adopted"] == 1


@pytest.mark.asyncio
async def test_get_profiles_browses_pending_inclusively(bridge):
    """The device list the browse is opened from is pending-inclusive, so the program
    list under it must be too. Approved-only showed "No shared programs for this
    appliance yet" on a device whose own chip advertised several."""
    br, _ps, _hass = bridge
    items = await br.get_profiles("dishwasher__ikea__tallboda")
    assert [i["id"] for i in items] == ["p1"]
    assert br._client.last_get_profiles == {
        "did": "dishwasher__ikea__tallboda", "include_pending": True,
    }


@pytest.mark.asyncio
async def test_a_bundle_saves_once_and_rebuilds_each_program_once(bridge):
    """Audit STORE-10: every cycle used to rebuild its envelope and rewrite the
    whole store (40 saves for a 40-cycle bundle)."""
    br, ps, hass = bridge
    br._client.bundle = {"device_id": "d1", "profiles": [
        {"id": "p1", "program": "Cotton 40", "cycles": [
            {"id": f"c{i}", "importable": _trace(2000 + i), "createdAt": "t"} for i in range(3)
        ]},
        {"id": "p2", "program": "Eco 50", "cycles": [
            {"id": "c9", "importable": _trace(1500), "createdAt": "t"},
        ]},
    ]}
    ps._store.async_save.reset_mock()
    with patch.object(ps, "async_rebuild_envelope", AsyncMock()) as rebuild:
        seen = []
        res = await br.download_device("d1", progress=lambda d, t: seen.append((d, t)))
    assert res["cycles_imported"] == 4
    assert ps._store.async_save.await_count == 1
    assert sorted(c.args[0] for c in rebuild.await_args_list) == ["Cotton 40", "Eco 50"]
    assert seen[0] == (0, 4) and seen[-1] == (3, 4)


@pytest.mark.asyncio
async def test_a_cancelled_download_keeps_what_it_imported(bridge):
    br, ps, hass = bridge
    br._client.bundle = {"device_id": "d1", "profiles": [
        {"id": "p1", "program": "Cotton 40", "cycles": [
            {"id": f"c{i}", "importable": _trace(2000 + i), "createdAt": "t"} for i in range(3)
        ]},
    ]}
    calls = {"n": 0}

    def _cancel() -> bool:
        calls["n"] += 1
        return calls["n"] > 2

    res = await br.download_device("d1", should_cancel=_cancel)
    assert res["cancelled"] is True and res["cycles_imported"] == 2
    assert len(ps.get_reference_cycles()) == 2


# ── audit STORE-18: the stored uid is the token's, never the caller's ───────────

@pytest.mark.asyncio
async def test_connect_stores_the_uid_the_token_belongs_to(bridge):
    br, ps, hass = bridge
    br._client.token_uid = "real-uid"
    res = await br.connect("refresh", "someone-else", "Alice")
    assert res["uid"] == "real-uid"
    assert store_account.get_account(hass)["uid"] == "real-uid"


@pytest.mark.asyncio
async def test_connect_refuses_a_token_without_a_verified_uid(bridge):
    br, ps, hass = bridge
    br._client.token_uid = None
    assert await br.connect("refresh", "u1", "Alice") == {"error": "token_invalid"}
    assert store_account.get_account(hass) == {}


# ── audit STORE-14: the uploader name is published only on opt-in ───────────────

@pytest.mark.asyncio
async def test_shared_cycles_carry_no_name_unless_the_user_opted_in(bridge):
    br, ps, hass = bridge
    await br.connect("refresh", "u1", "Alice Realname")
    await ps.async_add_cycle({
        "start_time": BASE.isoformat(), "duration": 3600, "status": "completed",
        "profile_name": "Cotton 40", "power_data": [[i * 60.0, 1000.0] for i in range(61)],
    })
    cid = ps.get_past_cycles()[0]["id"]
    item = [{"local_cycle_id": cid, "program": "Cotton 40"}]
    assert store_account.get_prefs(hass)["share_name"] is False
    await br.share_cycle(cid, "Cotton 40", "Bosch", "WAT", "washer", sample_interval_sec=60)
    await br.share_device("Bosch", "WAT", "washer", item)
    assert br._client.uploaded["name"] is None
    assert br._client.uploaded_bundle["name"] is None
    await store_account.async_set_prefs(hass, {"share_name": True})
    await br.share_cycle(cid, "Cotton 40", "Bosch", "WAT", "washer", sample_interval_sec=60)
    await br.share_device("Bosch", "WAT", "washer", item)
    assert br._client.uploaded["name"] == "Alice Realname"
    assert br._client.uploaded_bundle["name"] == "Alice Realname"


# ── audit STORE-09: an unreachable store is an error, not "nothing new" ─────────

_OK_PROG = {"id": "p1", "program": "Cotton 40", "cycles": [
    {"id": "c1", "importable": _trace(2000), "createdAt": "t"},
]}
_FAILED_PROG = {"id": "p2", "program": "Eco 50", "cycles": [], "cycles_unavailable": True}


@pytest.mark.asyncio
async def test_an_unreachable_store_is_an_error_not_an_empty_download(bridge):
    br, ps, hass = bridge
    br._client.bundle = {"device_id": "d1", "settings": {}, "profiles": [], "error": "store_unreachable"}
    assert await br.download_device("d1") == {"error": "store_unreachable"}
    assert ps.get_reference_cycles() == []


@pytest.mark.asyncio
async def test_an_unread_program_is_not_reported_as_already_on_the_device(bridge):
    br, ps, hass = bridge
    br._client.bundle = {"device_id": "d1", "profiles": [_OK_PROG]}
    await br.download_device("d1")
    # Re-download: the readable program is already here, the other one failed.
    br._client.bundle = {"device_id": "d1", "failed_profiles": 1, "profiles": [_OK_PROG, _FAILED_PROG]}
    res = await br.download_device("d1")
    assert res["error"] == "store_unreachable" and res["failed_profiles"] == 1


@pytest.mark.asyncio
async def test_a_partly_read_bundle_imports_what_it_got_and_says_so(bridge):
    br, ps, hass = bridge
    br._client.bundle = {"device_id": "d1", "failed_profiles": 1, "profiles": [_OK_PROG, _FAILED_PROG]}
    res = await br.download_device("d1")
    assert res["cycles_imported"] == 1 and res["partial"] is True and res["failed_profiles"] == 1
    assert "error" not in res
    assert len(ps.get_reference_cycles()) == 1


@pytest.mark.asyncio
async def test_browse_reads_pass_an_unreachable_store_through(bridge):
    br, ps, hass = bridge
    br._client.profiles = None
    br._client.cycles = None
    assert await br.get_profiles("d") is None
    assert await br.get_cycles("p") is None
    br._client.profiles = []
    br._client.cycles = []
    assert await br.get_profiles("d") == []
    assert await br.get_cycles("p") == []


@pytest.mark.asyncio
async def test_ws_browse_tells_an_unreachable_store_from_an_empty_one():
    from custom_components.ha_washdata import ws_api

    manager = MagicMock()
    conn = MagicMock()
    for result, expected in ((None, {"items": [], "error": "store_unreachable"}), ([], {"items": []})):
        manager.store_bridge.get_profiles = AsyncMock(return_value=result)
        manager.store_bridge.get_cycles = AsyncMock(return_value=result)
        with patch.object(ws_api, "_store_ctx", return_value=(manager, {})):
            await ws_api.ws_store_get_profiles.__wrapped__(
                MagicMock(), conn, {"id": 1, "entry_id": "e", "device_id": "d"})
            assert conn.send_result.call_args.args == (1, expected)
            await ws_api.ws_store_get_cycles.__wrapped__(
                MagicMock(), conn, {"id": 2, "entry_id": "e", "profile_id": "p"})
            assert conn.send_result.call_args.args == (2, expected)


# ── audit STORE-20: browse rows are slimmed for a 120 px sparkline ──────────────

@pytest.mark.asyncio
async def test_browse_cycles_drop_importable_and_downsample_the_trace(bridge):
    br, ps, hass = bridge
    pts = [[i * 5.0, 2000.0 if i == 1234 else 10.0] for i in range(5000)]
    br._client.cycles = [{
        "id": "c1", "stats": {"peak_w": 2000.0}, "uploaderName": None, "downloads": 3,
        "trace": {"points": pts, "sampleIntervalSec": 5}, "importable": pts,
    }]
    hass.async_add_executor_job.reset_mock()
    row = (await br.get_cycles("p1"))[0]
    assert hass.async_add_executor_job.await_count == 1  # off the event loop
    assert "importable" not in row
    spark = row["trace"]["points"]
    assert len(spark) == 200 and row["trace"]["sampleIntervalSec"] == 5
    assert max(w for _o, w in spark) == 2000.0  # the peak survives (LTTB)
    assert spark[0] == [0.0, 10.0] and spark[-1] == [pts[-1][0], 10.0]
    assert {k: row[k] for k in ("id", "stats", "uploaderName", "downloads")} == {
        "id": "c1", "stats": {"peak_w": 2000.0}, "uploaderName": None, "downloads": 3,
    }
    assert "importable" in br._client.cycles[0]  # the client's rows are not mutated


@pytest.mark.asyncio
async def test_browse_cycles_never_raise_on_an_untyped_trace(bridge):
    br, ps, hass = bridge
    br._client.cycles = [
        {"id": "a", "trace": {"points": [[0, 1], {"o": 1, "w": 2}, ["x", 3], [5], None,
                                         [float("nan"), 4], [60, 2]]}},
        {"id": "b", "trace": "garbage", "importable": None},
        {"id": "c"},
    ]
    rows = await br.get_cycles("p1")
    assert rows[0]["trace"]["points"] == [[0.0, 1.0], [60.0, 2.0]]
    assert rows[1] == {"id": "b", "trace": "garbage"}
    assert rows[2] == {"id": "c"}
