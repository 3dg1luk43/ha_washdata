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
"""Item 751: names and descriptions in the community store are written in English.

The store held programs and models in a dozen scripts, with emoji and odd symbols, which
other users could neither read nor search. A NEW brand, appliance or program now needs
printable ASCII plus the degree sign (curly quotes, dashes, odd spaces, the ellipsis and
"℃" are cleaned first, which never changes the store id); the store's rules enforce the
same. Recordings can still be added to an entry that already exists under any name: its
create is skipped, since the rules refuse even that. The fixture is shared with the
store repo, whose lib/english.js is tested against the same vectors.
"""
import json
from pathlib import Path

import pytest

from custom_components.ha_washdata import store_client as sc
from tests.test_store_bridge import FakeClient, bridge  # noqa: F401  (fixture)
from tests.test_store_client import _client, _Resp, _Session
from tests.test_item_746_store_share_marker import _setup

VECTORS = json.loads((Path(__file__).parent / "fixtures" / "store_id_vectors.json").read_text("utf-8"))["english"]
PTS = [[0, 2000], [60, 100], [120, 0]]


def _meta(**kw):
    return {"applianceType": "washer", "brand": "Bosch", "model": "WAT28660",
            "program": "Cotton 40", "sampleIntervalSec": 60, **kw}


def _writes(session):
    """Every document a commit wrote, as {path suffix: fields}, plus counter transforms."""
    out = {}
    for url, kw in session.posts:
        if url.endswith(":commit"):
            for w in kw["json"]["writes"]:
                name = w.get("update", {}).get("name") or w.get("transform", {}).get("document", "")
                key = "/".join(name.split("/documents/", 1)[-1].split("/")[:2])
                out.setdefault(key, []).append(w)
    return out


def _session(*gets):
    s = _Session()
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))
    for g in gets:
        s.queue_get(g)
    return s


@pytest.mark.parametrize("raw,clean", sorted(VECTORS["names"].items()))
def test_name_matches_the_store(raw, clean):
    assert sc.english_name(raw, 60) == clean
    if clean is not None:  # cleaning never moves a name to another store id
        assert sc.normalize_token(clean) == sc.normalize_token(raw)


@pytest.mark.parametrize("raw,clean", sorted(VECTORS["texts"].items()))
def test_text_matches_the_store(raw, clean):
    assert sc.english_text(raw, 1000) == clean


async def test_new_program_outside_the_rule_is_refused_before_any_write():
    s = _session(_Resp(404, {}))  # the program does not exist yet
    c = _client(s)
    res = await c.upload_reference_cycle("rt", "u1", "A", _meta(program="Feinwäsche"), PTS, {}, 2, return_status=True)
    assert res == {"id": None, "created": False}
    assert c.last_refusal() == {"error": "not_english", "value": "Feinwäsche", "max": 60}
    assert [u for u, _ in s.posts if u.endswith(":commit")] == []
    assert len(s.gets) == 1 and s.gets[0][0].endswith("/profiles/washer__bosch__wat28660__feinwasche")


async def test_existing_program_outside_the_rule_still_takes_a_recording():
    """Its create is skipped (with its counter bump); brand, appliance and cycle as before."""
    s = _session(_Resp(200, {"name": "x/profiles/p", "fields": {}}))
    c = _client(s)
    res = await c.upload_reference_cycle("rt", "u1", "A", _meta(program="Feinwäsche"), PTS, {}, 2, return_status=True)
    assert res["id"] and res["created"] is True and c.last_refusal() is None
    written = _writes(s)
    creates = {k for k, v in written.items() for w in v if w.get("currentDocument") == {"exists": False}}
    assert not any(k.startswith("profiles/") for k in creates)  # only the cycle's count bump
    assert {"brands/bosch", "devices/washer__bosch__wat28660"} <= creates
    assert not any("profileCount" in str(w) for w in written["devices/washer__bosch__wat28660"])
    assert any(k.startswith("cycles/") for k in written)


async def test_unreachable_store_fails_with_a_translatable_code():
    """PR #558 review round 9: the panel showed the English detail in every locale."""
    c = _client(_session(_Resp(503, {})))
    res = await c.upload_reference_cycle("rt", "u1", "A", _meta(model="Серия 6"), PTS, {}, 2, return_status=True)
    assert res == {"id": None, "created": False}
    assert c.last_refusal() == {"error": sc.STORE_UNREACHABLE} and "reach" in c.last_error()


async def test_english_names_cost_no_read_and_are_stored_cleaned():
    s = _session()
    c = _client(s)
    res = await c.upload_reference_cycle(
        "rt", "u1", "A", _meta(brand="De’Longhi", program="Eco – 40", description="Don’t overload…"),
        PTS, {}, 2, return_status=True)
    # One read only: a brand the cleaning changes looks up its appliance, which may
    # be under the raw brand from before the cleaning (PR #558 review round 16).
    d_id = sc.device_id("washer", "De'Longhi", "WAT28660")
    assert res["id"] and [u.rsplit("/", 2)[-2:] for u, _ in s.gets] == [["devices", d_id]]
    written = _writes(s)
    brand = written[f"brands/{sc.brand_id("De'Longhi")}"][0]["update"]["fields"]["brand"]
    prof = next(w for k, v in written.items() if k.startswith("profiles/") for w in v if "update" in w)
    assert brand == {"stringValue": "De'Longhi"}
    assert prof["update"]["fields"]["program"] == {"stringValue": "Eco - 40"}
    assert prof["update"]["fields"]["description"] == {"stringValue": "Don't overload..."}


@pytest.mark.parametrize("meta,value,cap", [
    (_meta(description="Läuft 2 Stunden"), "Läuft 2 Stunden", 2000),
    (_meta(phases=[{"name": "Spülen", "start": 0, "end": 0.5}]), "Spülen", 60),
    (_meta(brand="Беко"), "Беко", 40),
])
async def test_description_phase_and_brand_are_checked_on_a_new_entry(meta, value, cap):
    c = _client(_session(_Resp(404, {})))
    await c.upload_reference_cycle("rt", "u1", "A", meta, PTS, {}, 2)
    assert c.last_refusal() == {"error": "not_english", "value": value, "max": cap}


async def test_an_unnamed_phase_is_still_shared():
    s = _session()
    c = _client(s)
    meta = _meta(phases=[{"name": "", "start": 0, "end": 0.5}, {"name": "Spin", "start": 0.5, "end": 1}])
    assert await c.upload_reference_cycle("rt", "u1", "A", meta, PTS, {}, 2) and s.gets == []


async def test_bundle_is_refused_before_any_write():
    s = _session(_Resp(404, {}))
    c = _client(s)
    items = [{"program": "Cotton 40", "points": PTS, "stats": {}, "qc": 2},
             {"program": "Хлопок 60", "points": PTS, "stats": {}, "qc": 2}]
    res = await c.upload_device_bundle("rt", "u1", "A", {"applianceType": "washer", "brand": "Bosch", "model": "WAT28660"}, items)
    assert res["ok"] is False and res["error"] == "not_english" and res["value"] == "Хлопок 60"
    assert res["results"] == [None, None]
    assert [u for u, _ in s.posts if u.endswith(":commit")] == []


async def test_bundle_reads_an_existing_entry_once():
    s = _session(_Resp(200, {"name": "x/profiles/p", "fields": {}}))
    c = _client(s)
    items = [{"program": "Feinwäsche", "points": PTS, "stats": {}, "qc": 2},
             {"program": "Feinwäsche", "points": [[0, 1800], [60, 90], [120, 0]], "stats": {}, "qc": 2}]
    res = await c.upload_device_bundle("rt", "u1", "A", {"applianceType": "washer", "brand": "Bosch", "model": "WAT28660"}, items)
    assert res["ok"] is True and res["created"] == 2
    assert len(s.gets) == 1


class _Refusing(FakeClient):
    async def upload_reference_cycle(self, *a, **k):
        return None

    async def upload_device_bundle(self, rt, uid, name, device_meta, items, should_cancel=None, committed=None, committed_duplicates=None, may_publish=None):
        return {"ok": False, "error": "not_english", "value": "Хлопок", "max": 60, "cycle_ids": [],
                "created": 0, "duplicates": 0, "errors": ["not English"], "results": [None] * len(items)}

    def last_refusal(self):
        return {"error": "not_english", "value": "Хлопок", "max": 60}


async def test_bridge_passes_the_refusal_to_the_panel_and_marks_nothing(bridge):  # noqa: F811
    br, ps, (cid, _) = await _setup(bridge, "Хлопок")
    br._client = _Refusing()
    res = await br.share_cycle(cid, "Хлопок", "Bosch", "WAT28660", "washer")
    assert res == {"error": "not_english", "value": "Хлопок", "max": 60}
    res = await br.share_device("Bosch", "WAT28660", "washer", [{"local_cycle_id": cid, "program": "Хлопок"}])
    assert res["error"] == "not_english" and res["value"] == "Хлопок"
    cyc, _ = ps.find_stored_cycle(cid)
    assert "store_share" not in cyc


async def test_an_existing_brand_with_a_reserved_character_is_read_encoded():
    """PR #558 review: the brand id is raw text, so a '#' in it cut the read URL."""
    # The appliance is read first (a spaced brand may be stored under a legacy
    # space, PR #558 review): not in the store.
    s = _session(_Resp(404, {}), _Resp(200, {"name": "x/brands/b", "fields": {}}))
    c = _client(s)
    await c.upload_reference_cycle("rt", "u1", "A", _meta(brand="Müller #1"), PTS, {}, 2, return_status=True)
    assert len(s.gets) > 1 and s.gets[1][0].endswith("/brands/m%C3%BCller%20%231")
