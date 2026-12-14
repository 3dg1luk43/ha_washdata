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
"""#556: a cycle's program options (Extra rinse first), set by hand per cycle.

Washers, washer-dryers and dishwashers offer options such as an extra rinse. The
user flags them on a stored cycle; the flag is a separate list from the review
tags (those say what went wrong), stored as ``program_options`` from the fixed
vocabulary in ``const.CYCLE_PROGRAM_OPTIONS``. Display only: matching, learning,
envelopes, ETA, suggestions and the end gates never read it.

Locked here: the WS command (stores, replaces, clears, drops unknown keys, refuses
an unknown cycle and a device type that does not offer options), the read paths
that carry it to the panel, the store's save/load round trip, the export and every
import path, that matching scores a flagged cycle exactly as an unflagged one, and
that the community-store upload never sends it.
"""
from __future__ import annotations

import ast
import copy
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.core import HomeAssistant

import custom_components.ha_washdata  # noqa: F401  (import before the loader: phcc ships its own custom_components)
from custom_components.ha_washdata import store as store_bridge
from custom_components.ha_washdata.const import (
    CYCLE_PROGRAM_OPTION_DEVICE_TYPES,
    CYCLE_PROGRAM_OPTIONS,
    CYCLE_PROGRAM_OPTIONS_KEY,
    DOMAIN,
)
from custom_components.ha_washdata.profile_store import ProfileStore

BASE = datetime(2026, 5, 1, 8, 0, tzinfo=timezone.utc)
KEY = CYCLE_PROGRAM_OPTIONS_KEY
COMPONENT = Path(__file__).resolve().parents[1] / "custom_components" / "ha_washdata"


def _trace(peak: float, dur: float = 3600.0, n: int = 121) -> list[list[float]]:
    """A washer-like shape: a heating block, an oscillating wash, a spin spike."""
    pts = []
    for i in range(n):
        t = i * dur / (n - 1)
        frac = t / dur
        if frac < 0.25:
            p = peak
        elif frac < 0.85:
            p = 0.15 * peak * (1.0 + 0.5 * math.sin(i / 2.0))
        elif frac < 0.95:
            p = 0.4 * peak
        else:
            p = 2.0
        pts.append([round(t, 1), round(p, 1)])
    return pts


def _cycle(profile: str | None, *, peak: float = 2000.0, dur: float = 3600.0,
           day: int = 0, cid: str | None = None) -> dict[str, Any]:
    start = BASE + timedelta(days=day)
    cyc: dict[str, Any] = {
        "profile_name": profile,
        "duration": dur,
        "status": "completed",
        "start_time": start.isoformat(),
        "end_time": (start + timedelta(seconds=dur)).isoformat(),
        "power_data": _trace(peak, dur),
        "energy_wh": 800.0,
    }
    if cid is not None:
        cyc["id"] = cid
    return cyc


async def _send(client: Any, payload: dict[str, Any]) -> dict[str, Any]:
    await client.send_json_auto_id(payload)
    return await client.receive_json()


def test_vocabulary_and_device_types() -> None:
    assert CYCLE_PROGRAM_OPTIONS == ("extra_rinse",)
    assert CYCLE_PROGRAM_OPTION_DEVICE_TYPES == frozenset(
        {"washing_machine", "washer_dryer", "dishwasher"}
    )


# ---------------------------------------------------------------------------
# The WS command, over a real Home Assistant WebSocket session
# ---------------------------------------------------------------------------


async def _washer_with_cycle(hass: HomeAssistant, setup_washdata_entry: Any,
                             device_type: str = "washing_machine") -> tuple[Any, ProfileStore, str]:
    entry = await setup_washdata_entry("Machine", device_type=device_type)
    store: ProfileStore = hass.data[DOMAIN][entry.entry_id].profile_store
    await store.async_add_cycle(_cycle("Cotton 40"))
    return entry, store, store.get_past_cycles()[-1]["id"]


async def test_ws_stores_replaces_and_clears(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any
) -> None:
    entry, store, cid = await _washer_with_cycle(hass, setup_washdata_entry)
    client = await hass_ws_client(hass)
    msg = {"type": f"{DOMAIN}/set_cycle_program_options", "entry_id": entry.entry_id,
           "cycle_id": cid}

    res = await _send(client, {**msg, "options": ["extra_rinse"]})
    assert res["success"], res
    assert res["result"] == {"success": True, "options": ["extra_rinse"]}
    cycle, _origin = store.find_stored_cycle(cid)
    assert cycle[KEY] == ["extra_rinse"]

    # Unknown keys are dropped, duplicates collapse; the list is replaced, not merged.
    res = await _send(client, {**msg, "options": ["prewash", "extra_rinse", "extra_rinse"]})
    assert res["success"], res
    assert res["result"]["options"] == ["extra_rinse"]
    assert cycle[KEY] == ["extra_rinse"]

    # Only unknown keys: nothing is left, so the field goes.
    res = await _send(client, {**msg, "options": ["prewash"]})
    assert res["success"] and res["result"]["options"] == []
    assert KEY not in cycle

    await _send(client, {**msg, "options": ["extra_rinse"]})
    res = await _send(client, {**msg, "options": []})
    assert res["success"] and res["result"]["options"] == []
    assert KEY not in cycle


async def test_ws_refuses_an_unknown_cycle_and_a_bad_payload(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any
) -> None:
    entry, _store, _cid = await _washer_with_cycle(hass, setup_washdata_entry)
    client = await hass_ws_client(hass)
    res = await _send(client, {"type": f"{DOMAIN}/set_cycle_program_options",
                               "entry_id": entry.entry_id, "cycle_id": "nope",
                               "options": ["extra_rinse"]})
    assert not res["success"] and res["error"]["code"] == "not_found"

    res = await _send(client, {"type": f"{DOMAIN}/set_cycle_program_options",
                               "entry_id": entry.entry_id, "cycle_id": "nope",
                               "options": "extra_rinse"})
    assert not res["success"] and res["error"]["code"] == "invalid_format"


async def test_ws_refuses_a_device_type_without_program_options(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any
) -> None:
    entry, store, cid = await _washer_with_cycle(hass, setup_washdata_entry, "dryer")
    client = await hass_ws_client(hass)
    res = await _send(client, {"type": f"{DOMAIN}/set_cycle_program_options",
                               "entry_id": entry.entry_id, "cycle_id": cid,
                               "options": ["extra_rinse"]})
    assert not res["success"] and res["error"]["code"] == "not_supported"
    assert KEY not in store.find_stored_cycle(cid)[0]


async def test_ws_reaches_imported_cycles_through_the_stored_lookup(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any
) -> None:
    """A lookup by id goes through ``find_stored_cycle``: a history-imported
    (backfill) cycle can carry options as a real one can."""
    entry, store, _cid = await _washer_with_cycle(
        hass, setup_washdata_entry, "dishwasher"
    )
    store.get_backfill_cycles().append(_cycle("Eco", day=3, cid="bf1"))
    client = await hass_ws_client(hass)
    res = await _send(client, {"type": f"{DOMAIN}/set_cycle_program_options",
                               "entry_id": entry.entry_id, "cycle_id": "bf1",
                               "options": ["extra_rinse"]})
    assert res["success"], res
    assert store.find_stored_cycle("bf1")[0][KEY] == ["extra_rinse"]


async def test_read_paths_carry_the_options_to_the_panel(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any
) -> None:
    entry, store, cid = await _washer_with_cycle(hass, setup_washdata_entry)
    await store.set_cycle_program_options(cid, ["extra_rinse"])
    client = await hass_ws_client(hass)
    eid = entry.entry_id

    consts = (await _send(client, {"type": f"{DOMAIN}/get_constants"}))["result"]
    assert consts["cycle_program_options"] == {
        "options": ["extra_rinse"],
        "device_types": sorted(CYCLE_PROGRAM_OPTION_DEVICE_TYPES),
    }

    page = (await _send(client, {"type": f"{DOMAIN}/get_device_cycles", "entry_id": eid}))["result"]
    row = next(c for c in page["cycles"] if c["id"] == cid)
    assert row[KEY] == ["extra_rinse"]

    detail = (await _send(client, {"type": f"{DOMAIN}/get_cycle_power_data",
                                   "entry_id": eid, "cycle_id": cid}))["result"]
    assert detail[KEY] == ["extra_rinse"]

    # A cycle without options reads as an empty list in the detail.
    await store.async_add_cycle(_cycle("Cotton 40", day=1))
    other = store.get_past_cycles()[-1]["id"]
    detail = (await _send(client, {"type": f"{DOMAIN}/get_cycle_power_data",
                                   "entry_id": eid, "cycle_id": other}))["result"]
    assert detail[KEY] == []


# ---------------------------------------------------------------------------
# Persistence: the store's save/load, the export and every import path
# ---------------------------------------------------------------------------


async def test_survives_the_store_save_load_round_trip(hass: HomeAssistant) -> None:
    store = ProfileStore(hass, "e556")
    await store.async_load()
    await store.async_add_cycle(_cycle("Cotton 40"))
    cid = store.get_past_cycles()[-1]["id"]
    assert await store.set_cycle_program_options(cid, ["extra_rinse"]) == ["extra_rinse"]
    await store.async_flush_saves()

    reloaded = ProfileStore(hass, "e556")
    await reloaded.async_load()
    assert reloaded.find_stored_cycle(cid)[0][KEY] == ["extra_rinse"]


async def test_set_refuses_an_unknown_cycle(hass: HomeAssistant) -> None:
    store = ProfileStore(hass, "e556b")
    await store.async_load()
    with pytest.raises(ValueError):
        await store.set_cycle_program_options("missing", ["extra_rinse"])


async def test_survives_a_wholesale_export_and_import(hass: HomeAssistant) -> None:
    source = ProfileStore(hass, "src")
    await source.async_load()
    await source.async_add_cycle(_cycle("Cotton 40"))
    cid = source.get_past_cycles()[-1]["id"]
    await source.set_cycle_program_options(cid, ["extra_rinse"])
    payload = json.loads(json.dumps(source.export_data({"device_type": "washing_machine"})))

    target = ProfileStore(hass, "dst")
    await target.async_load()
    await target.async_import_data(payload)
    assert target.find_stored_cycle(cid)[0][KEY] == ["extra_rinse"]


def _payload(past: list[dict[str, Any]], device_type: str = "washing_machine",
             backfill: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "version": 19,
        "device_fingerprint": {"device_type": device_type},
        "data": {
            "profiles": {"Cotton 40": {"avg_duration": 3600}},
            "past_cycles": past,
            "reference_cycles": [],
            "backfill_cycles": backfill or [],
        },
        "entry_data": {},
        "entry_options": {},
    }


@pytest.fixture
def mem_store(mock_hass: Any) -> ProfileStore:
    """conftest's ``mock_hass`` (executor jobs inline), no file I/O."""
    with patch("custom_components.ha_washdata.profile_store.WashDataStore"):
        ps = ProfileStore(mock_hass, "e", min_duration_ratio=0.0, max_duration_ratio=3.0)
        ps._store.async_load = AsyncMock(return_value=None)  # noqa: SLF001
        ps._store.async_save = AsyncMock()  # noqa: SLF001
    return ps


@pytest.mark.parametrize("destination", ["real_history", "reference"])
async def test_selective_import_carries_it(mem_store: ProfileStore, destination: str) -> None:
    flagged = {**_cycle("Cotton 40", cid="a1"), KEY: ["extra_rinse", "prewash"]}
    plain = _cycle("Cotton 40", day=1, peak=1800.0, cid="a2")
    await mem_store.async_import_data_selective(
        _payload([flagged, plain]),
        selection={"categories": ["profiles", "real_cycles"]},
        cycle_destination=destination,
        local_device_type="washing_machine",
    )
    pool = (mem_store.get_past_cycles() if destination == "real_history"
            else mem_store.get_reference_cycles())
    assert len(pool) == 2
    # Unknown keys are dropped on the way in, an absent list stays absent.
    assert sorted((c.get(KEY) or []) for c in pool) == [[], ["extra_rinse"]]
    assert sum(KEY in c for c in pool) == 1


async def test_selective_import_carries_it_on_history_imports(mem_store: ProfileStore) -> None:
    flagged = {**_cycle("Cotton 40", cid="b1"), KEY: ["extra_rinse"]}
    await mem_store.async_import_data_selective(
        _payload([], backfill=[flagged]),
        selection={"categories": ["backfill_cycles"]},
        local_device_type="washing_machine",
    )
    assert [c.get(KEY) for c in mem_store.get_backfill_cycles()] == [["extra_rinse"]]


async def test_a_foreign_device_types_options_stay_behind(mem_store: ProfileStore) -> None:
    """Another appliance type's cycles land as references only, without its options
    (the vocabulary is per device type, like the trim and length markers)."""
    flagged = {**_cycle("Cotton 40", cid="c1"), KEY: ["extra_rinse"]}
    await mem_store.async_import_data_selective(
        _payload([flagged], device_type="dishwasher"),
        selection={"categories": ["profiles", "real_cycles"]},
        local_device_type="dryer",
    )
    refs = mem_store.get_reference_cycles()
    assert len(refs) == 1 and KEY not in refs[0]


# ---------------------------------------------------------------------------
# Display only: matching does not read it, the store upload does not send it
# ---------------------------------------------------------------------------


def _two_programs() -> list[dict[str, Any]]:
    cycles = []
    for i in range(3):
        cycles.append(_cycle("Cotton 40", peak=2000.0 + 20 * i, day=i, cid=f"c{i}"))
        cycles.append(_cycle("Quick 30", peak=900.0 + 15 * i, dur=1800.0, day=10 + i, cid=f"q{i}"))
    return cycles


async def _rank(store: ProfileStore) -> tuple[Any, ...]:
    await store.async_rebuild_all_envelopes()
    envelopes = json.dumps(store._data.get("envelopes"), sort_keys=True, default=str)  # noqa: SLF001
    query = _trace(2010.0)
    done = await store.async_match_profile(query, 3600.0)
    live = await store.async_match_profile(query[:60], 1770.0, in_progress=True)
    return (
        envelopes,
        done.best_profile, done.confidence, done.ambiguity_margin,
        [(r.get("name"), r.get("score")) for r in done.ranking],
        live.best_profile, live.confidence,
        [(r.get("name"), r.get("score")) for r in live.ranking],
    )


async def test_matching_scores_a_flagged_cycle_as_an_unflagged_one(
    mem_store: ProfileStore,
) -> None:
    mem_store._data["profiles"] = {  # noqa: SLF001
        "Cotton 40": {"avg_duration": 3600.0, "sample_cycle_id": "c0"},
        "Quick 30": {"avg_duration": 1800.0, "sample_cycle_id": "q0"},
    }
    mem_store._data["past_cycles"] = _two_programs()  # noqa: SLF001
    before = await _rank(mem_store)
    assert before[1] == "Cotton 40"

    for cyc in mem_store.get_past_cycles():
        await mem_store.set_cycle_program_options(cyc["id"], list(CYCLE_PROGRAM_OPTIONS))
    assert all(c[KEY] == ["extra_rinse"] for c in mem_store.get_past_cycles())
    assert await _rank(mem_store) == before


_DISPLAY_ONLY_READERS = {"const.py", "profile_store.py", "ws_api.py", "ws_schema.py"}


def test_only_the_display_paths_name_the_field() -> None:
    """No detector, matcher, progress, learning, suggestion or ML module reads it.
    In the store only the setter and the import carry touch it."""
    pattern = re.compile(r"program_options|CYCLE_PROGRAM_OPTION")
    hits = sorted(
        str(p.relative_to(COMPONENT))
        for p in COMPONENT.rglob("*.py")
        if pattern.search(p.read_text(encoding="utf-8"))
    )
    assert set(hits) <= _DISPLAY_ONLY_READERS, hits

    src = (COMPONENT / "profile_store.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = [
        node
        for top in tree.body
        for node in ([top] if not isinstance(top, ast.ClassDef) else top.body)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    users = {
        f.name
        for f in funcs
        if pattern.search("\n".join(src.splitlines()[f.lineno - 1:f.end_lineno]))
    }
    assert users == {
        "normalize_program_options",
        "_put_program_options",
        "set_cycle_program_options",
        "_add_reference_cycle_nosave",
        "async_import_data_selective",
    }, users


def test_the_store_upload_does_not_send_it() -> None:
    cyc = {**_cycle("Cotton 40", cid="u1"), KEY: ["extra_rinse"]}
    stats = store_bridge._cycle_upload_stats(cyc, cyc["power_data"])  # noqa: SLF001
    assert KEY not in json.dumps(stats)
    plain = copy.deepcopy(cyc)
    plain.pop(KEY)
    assert stats == store_bridge._cycle_upload_stats(plain, plain["power_data"])  # noqa: SLF001
    assert store_bridge.derive_qc(cyc) == store_bridge.derive_qc(plain)
