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
"""Register item 754: an exported interrupted cycle imported as a reference.

The real-cycles-to-reference import stored every selected cycle as
``completed``, so an interrupted one (a false start, a plug pull, a Cancel)
shaped the profile's envelope. It is skipped now; real-history imports keep it,
as they keep its status.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

from custom_components.ha_washdata.profile_store import ProfileStore


def _store(hass) -> ProfileStore:
    with patch("custom_components.ha_washdata.profile_store.WashDataStore"):
        ps = ProfileStore(hass, "e", min_duration_ratio=0.0, max_duration_ratio=3.0)
    ps._store.async_load = AsyncMock(return_value=None)  # noqa: SLF001
    ps._store.async_save = AsyncMock()  # noqa: SLF001
    return ps


def _cyc(cid: str, status: str, reason: str) -> dict:
    return {
        "id": cid, "profile_name": "Cotton 40", "duration": 3600.0, "status": status,
        "termination_reason": reason, "start_time": "2023-01-01T10:00:00+00:00",
        "power_data": [[i * 60.0, 2000.0] for i in range(61)],
    }


def _payload(past: list[dict]) -> dict:
    return {
        "version": 11,
        "device_fingerprint": {"device_type": "washing_machine"},
        "data": {"profiles": {"Cotton 40": {"avg_duration": 3600}}, "past_cycles": past,
                 "reference_cycles": []},
        "entry_data": {}, "entry_options": {},
    }


async def test_an_interrupted_cycle_is_not_imported_as_a_reference(hass) -> None:
    store = _store(hass)
    payload = _payload([
        _cyc("done", "completed", "timeout"),
        _cyc("cancelled", "interrupted", "user_cancel"),
        _cyc("pulled", "interrupted", "timeout"),
    ])
    summary = await store.async_import_data_selective(
        payload, selection={"categories": ["profiles", "real_cycles"]},
        cycle_destination="reference", local_device_type="washing_machine",
    )
    refs = store.get_reference_cycles()
    assert len(refs) == 1
    assert all(r.get("status") == "completed" for r in refs)
    assert summary["reference_cycles_imported"] == 1


async def test_real_history_keeps_an_interrupted_cycle_as_interrupted(hass) -> None:
    store = _store(hass)
    payload = _payload([_cyc("cancelled", "interrupted", "user_cancel")])
    await store.async_import_data_selective(
        payload, selection={"categories": ["profiles", "real_cycles"]},
        cycle_destination="real_history", local_device_type="washing_machine",
    )
    past = store.get_past_cycles()
    assert [c["status"] for c in past] == ["interrupted"]


async def test_a_replace_with_only_interrupted_cycles_keeps_the_references(hass) -> None:
    """PR #558 review: the replace guard read every selected cycle as usable,
    then Step 3 skipped the interrupted ones, so the wipe refilled nothing."""
    import pytest

    store = _store(hass)
    await store.async_import_data_selective(
        _payload([_cyc("done", "completed", "timeout")]),
        selection={"categories": ["profiles", "real_cycles"]},
        cycle_destination="reference", local_device_type="washing_machine",
    )
    assert len(store.get_reference_cycles()) == 1
    with pytest.raises(ValueError):
        await store.async_import_data_selective(
            _payload([_cyc("cancelled", "interrupted", "user_cancel")]),
            selection={"categories": ["profiles", "real_cycles"]}, mode="replace",
            cycle_destination="reference", local_device_type="washing_machine",
        )
    assert len(store.get_reference_cycles()) == 1


async def test_a_replaced_programme_with_no_usable_trace_loses_its_old_envelope(hass) -> None:
    """PR #558 review round 14: a replace removed Cotton 40's references, the file
    carried no envelope and its Cotton 40 trace was interrupted (skipped), yet the
    rebuild left every programme the file defines alone: the envelope built from
    the removed references stayed in matching."""
    store = _store(hass)
    await store.async_import_data_selective(
        _payload([_cyc("done", "completed", "timeout")]),
        selection={"categories": ["profiles", "real_cycles"]},
        cycle_destination="reference", local_device_type="washing_machine",
    )
    assert "Cotton 40" in store._data["envelopes"]  # noqa: SLF001
    payload = _payload([
        _cyc("cancelled", "interrupted", "user_cancel"),
        {**_cyc("eco", "completed", "timeout"), "profile_name": "Eco"},
    ])
    payload["data"]["profiles"]["Eco"] = {"avg_duration": 3600}
    await store.async_import_data_selective(
        payload, selection={"categories": ["profiles", "real_cycles"]}, mode="replace",
        cycle_destination="reference", local_device_type="washing_machine",
    )
    assert not [r for r in store.get_reference_cycles() if r.get("profile_name") == "Cotton 40"]
    assert "Cotton 40" not in store._data["envelopes"]  # noqa: SLF001
    assert "Eco" in store._data["envelopes"]  # noqa: SLF001


async def test_a_replace_never_leaves_a_sample_pointing_at_a_removed_reference(hass) -> None:
    """PR #558 review round 15: the replace removed the programme's references and
    its rebuild found nothing to shape it (real runs only), but the sample repair
    walked only the programmes the file defined: the sample kept naming the removed
    reference, and the next orphan cleanup deleted the programme."""
    store = _store(hass)
    await store.async_import_data_selective(
        _payload([_cyc("done", "completed", "timeout")]),
        selection={"categories": ["profiles", "real_cycles"]},
        cycle_destination="reference", local_device_type="washing_machine",
    )
    old = store.get_profiles()["Cotton 40"].get("sample_cycle_id")
    assert old and store.find_stored_cycle(old)[0] is not None
    store.evidence_sources = ("real_cycles",)
    assert store.evidence_sources == ("real_cycles",)
    await store.async_import_data_selective(
        _payload([_cyc("cancelled", "interrupted", "user_cancel"),
                  _cyc("done2", "completed", "timeout")]),
        selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="reference", local_device_type="washing_machine",
    )
    sid = store.get_profiles()["Cotton 40"].get("sample_cycle_id")
    assert sid is None or store.find_stored_cycle(sid)[0] is not None
    assert store.cleanup_orphaned_profiles() == 0
    assert "Cotton 40" in store.get_profiles()


async def test_a_programme_renamed_during_the_replace_rebuild_is_still_repaired(hass) -> None:
    """PR #558 review round 21: the replace removed Cotton 40's references and its
    file trace was interrupted (skipped). Renamed to Cotton C while Eco's rebuild
    awaited, both repair loops looked for Cotton 40 by name and missed it: Cotton C
    kept the removed reference as its sample and the old envelope, and the next
    orphan cleanup deleted it. The repairs follow the programme through a rename."""
    store = _store(hass)
    await store.async_import_data_selective(
        _payload([_cyc("done", "completed", "timeout")]),
        selection={"categories": ["profiles", "real_cycles"]},
        cycle_destination="reference", local_device_type="washing_machine",
    )
    payload = _payload([
        _cyc("cancelled", "interrupted", "user_cancel"),
        {**_cyc("eco", "completed", "timeout"), "profile_name": "Eco"},
    ])
    payload["data"]["profiles"]["Eco"] = {"avg_duration": 3600}
    original = store.async_rebuild_envelope
    renamed: list[str] = []

    async def rebuild(name: str, *a, **kw):
        if not renamed and "Cotton 40" in store._data["profiles"]:  # noqa: SLF001
            renamed.append(name)
            await store.update_profile("Cotton 40", "Cotton C")
        return await original(name, *a, **kw)

    with patch.object(store, "async_rebuild_envelope", side_effect=rebuild):
        await store.async_import_data_selective(
            payload, selection={"categories": ["profiles", "real_cycles"]}, mode="replace",
            cycle_destination="reference", local_device_type="washing_machine",
        )
    assert renamed == ["Eco"]
    assert "Cotton C" not in store._data["envelopes"]  # noqa: SLF001
    sid = store.get_profiles()["Cotton C"].get("sample_cycle_id")
    assert sid is None or store.find_stored_cycle(sid)[0] is not None
    assert store.cleanup_orphaned_profiles() == 0
    assert "Cotton C" in store.get_profiles()
