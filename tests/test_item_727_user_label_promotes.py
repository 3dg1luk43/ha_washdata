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
"""Register item 727a: a short run you label yourself counts as finished.

Item 725 promoted a run that only the Completion Minimum made interrupted, but only
from the cycle-end label. A run saved as Interrupted and labelled later by the user
stayed Interrupted, and an interrupted run never shapes an envelope, so a programme
whose runs all ended under the minimum (a 7 min Rinse) was never learned. A label
the user sets (relabel, review answer, create a profile from it) now promotes such a
run, marked ``status_promoted``; taking the label back, or naming a programme it is
an underrun of, makes it interrupted again. Matcher guesses never promote, nothing
is swept, and the odometer, lifetime energy and notifications never follow.
"""
from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from homeassistant.const import EVENT_CALL_SERVICE
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import async_capture_events

from custom_components.ha_washdata import match_rules
from custom_components.ha_washdata.const import (
    DOMAIN,
    EVENT_CYCLE_ENDED,
    TerminationReason,
)
from custom_components.ha_washdata.learning import LearningManager
from custom_components.ha_washdata.manager import WashDataManager
from custom_components.ha_washdata.profile_store import ProfileStore

from tests.test_item_725_completion_by_programme import (  # noqa: F401 - fixture
    _cycle as _ended_cycle,
    _result,
    manager,
)

LIMITS = SimpleNamespace(interrupted_min_seconds=150, completion_min_seconds=900)
DAY0 = dt_util.utcnow().replace(microsecond=0) - timedelta(days=5)


def _rinse(
    dur: float = 400.0,
    *,
    label: str | None = None,
    status: str = "interrupted",
    reason: Any = TerminationReason.TIMEOUT,
    day: int = 0,
    source: str | None = None,
) -> dict[str, Any]:
    """A dishwasher's short rinse: pump, heat, circulate, a sub-watt tail."""
    start = DAY0 + timedelta(days=day)
    pts = []
    for t in range(0, int(dur) + 1, 10):
        if t < 60:
            p = 5.0
        elif t < 0.6 * dur:
            p = 2000.0
        elif t < dur - 60:
            p = 40.0
        else:
            p = 0.5
        pts.append([float(t), p])
    cyc: dict[str, Any] = {
        "start_time": start.isoformat(),
        "end_time": (start + timedelta(seconds=dur)).isoformat(),
        "duration": dur, "status": status, "termination_reason": reason,
        "profile_name": label, "power_data": pts, "energy_wh": 150.0,
    }
    if source:
        cyc["label_source"] = source
    return cyc


def _add(store: ProfileStore, cycle: dict[str, Any]) -> str:
    """Stored as the cycle end stores it (an interrupted trace loses its tail)."""
    store._add_cycle_data(cycle)  # noqa: SLF001
    return str(cycle["id"])


def _get(store: ProfileStore, cid: str) -> dict[str, Any]:
    found, _ = store.find_stored_cycle(cid)
    assert found is not None
    return found


@pytest.fixture
def store(mock_hass: Any) -> ProfileStore:
    with patch("custom_components.ha_washdata.profile_store.WashDataStore"):
        ps = ProfileStore(mock_hass, "e727", min_duration_ratio=0.0, max_duration_ratio=3.0)
        ps._store.async_load = AsyncMock(return_value=None)  # noqa: SLF001
        ps._store.async_save = AsyncMock()  # noqa: SLF001
    ps.device_type = "dishwasher"
    ps.detector_config = LIMITS
    # Eco has a run of its own (a 3000 s programme); Rinse has none yet.
    eco = _add(ps, _rinse(3000.0, label="Eco", status="completed", day=-3))
    ps._data["profiles"] = {  # noqa: SLF001
        "Rinse": {}, "Eco": {"avg_duration": 3000.0, "sample_cycle_id": eco},
    }
    return ps


# ------------------------------------------------------------------- the pure rule

MARKED = {"status": "completed", "status_promoted": "user_label",
          "termination_reason": "timeout", "duration": 400.0}
UNMARKED = {"status": "interrupted", "termination_reason": "timeout", "duration": 400.0}
MIN = {"interrupted_min_s": 150, "completion_min_s": 900}


@pytest.mark.parametrize(
    ("cycle", "programme", "kwargs", "expected"),
    [
        ({**UNMARKED, "profile_name": "Rinse"}, 400.0, {"may_promote": True, **MIN},
         match_rules.PROMOTE),
        ({**UNMARKED, "profile_name": "Rinse"}, 400.0, {"may_promote": False, **MIN}, None),
        ({**UNMARKED, "profile_name": "Rinse"}, 400.0, {"may_promote": True}, None),
        ({**UNMARKED, "profile_name": "Rinse"}, 1000.0, {"may_promote": True, **MIN}, None),
        ({**UNMARKED, "profile_name": "Rinse", "termination_reason": "user"}, 400.0,
         {"may_promote": True, **MIN}, None),
        ({**MARKED, "profile_name": "Rinse"}, 400.0, {"may_promote": False}, None),
        ({**MARKED, "profile_name": "Eco"}, 3000.0, {"may_promote": True, **MIN},
         match_rules.REVERT),
        ({**MARKED, "profile_name": None}, None, {"may_promote": False}, match_rules.REVERT),
        # The same label again never reverts, however the median moved.
        ({**MARKED, "profile_name": "Rinse"}, 3000.0, {"may_promote": True, "keep": True},
         None),
        # Under today's minimum or not, the marker is the proof.
        ({**MARKED, "profile_name": "Rinse"}, 400.0,
         {"may_promote": True, "interrupted_min_s": 150, "completion_min_s": 300}, None),
    ],
)
def test_the_rule(cycle: dict[str, Any], programme: Any, kwargs: dict[str, Any],
                  expected: str | None) -> None:
    assert match_rules.promotion_change(cycle, programme, **kwargs) == expected


def test_the_cycle_end_rule_shares_the_length_test() -> None:
    assert match_rules.reaches_programme_length(221.0, 400.0) is True  # 0.55 of it
    assert match_rules.reaches_programme_length(219.0, 400.0) is False
    assert match_rules.reaches_programme_length(400.0, None) is False


# ------------------------------------------------------------------ the hand label

async def test_a_hand_label_promotes_and_the_envelope_learns_it(store: ProfileStore) -> None:
    cid = _add(store, _rinse())
    odometer = store.get_lifetime_cycle_count()
    energy = store.get_lifetime_energy_wh()
    assert "Rinse" not in store._data.get("envelopes", {})  # noqa: SLF001

    await store.assign_profile_to_cycle(cid, "Rinse")

    cyc = _get(store, cid)
    assert cyc["status"] == "completed"
    assert cyc["status_promoted"] == "user_label"
    env = store._data["envelopes"]["Rinse"]  # noqa: SLF001
    assert env.get("shape_cycle_count", env.get("cycle_count")) == 1
    assert store.get_profiles()["Rinse"]["avg_duration"] == pytest.approx(400.0, abs=60)
    assert store.get_lifetime_cycle_count() == odometer
    assert store.get_lifetime_energy_wh() == energy


async def test_the_same_label_again_promotes_a_run_labelled_before(
    store: ProfileStore,
) -> None:
    """No sweep: a run labelled before the update counts once its label is picked."""
    cid = _add(store, _rinse(label="Rinse", source="manual"))
    store.get_profiles()["Rinse"] = {"avg_duration": 400.0, "sample_cycle_id": cid}
    await store.async_rebuild_envelope("Rinse")
    assert _get(store, cid)["status"] == "interrupted"

    await store.assign_profile_to_cycle(cid, "Rinse")
    assert _get(store, cid)["status"] == "completed"


async def test_the_same_label_never_reverts(store: ProfileStore) -> None:
    cid = _add(store, _rinse())
    await store.assign_profile_to_cycle(cid, "Rinse")
    # Longer Rinse runs arrive: the median moves past this run's reach.
    for day in (1, 2):
        await store.assign_profile_to_cycle(
            _add(store, _rinse(1000.0, status="completed", day=day)), "Rinse"
        )
    await store.assign_profile_to_cycle(cid, "Rinse")
    assert _get(store, cid)["status"] == "completed"


async def test_an_underrun_of_two_other_runs_stays_interrupted(store: ProfileStore) -> None:
    for day in (1, 2):
        await store.assign_profile_to_cycle(
            _add(store, _rinse(1000.0, status="completed", day=day)), "Rinse"
        )
    cid = _add(store, _rinse(400.0))  # 0.4 of the 1000 s median
    await store.assign_profile_to_cycle(cid, "Rinse")
    cyc = _get(store, cid)
    assert cyc["status"] == "interrupted"
    assert "status_promoted" not in cyc


async def test_a_cancelled_run_stays_interrupted(store: ProfileStore) -> None:
    cid = _add(store, _rinse(reason=TerminationReason.USER))
    await store.assign_profile_to_cycle(cid, "Rinse")
    assert _get(store, cid)["status"] == "interrupted"


async def test_unlabel_and_a_relabel_it_does_not_reach_revert(store: ProfileStore) -> None:
    cid = _add(store, _rinse())
    await store.assign_profile_to_cycle(cid, "Rinse")
    generation = store.status_generation

    await store.assign_profile_to_cycle(cid, "Eco")  # 400 s of a 3000 s programme
    cyc = _get(store, cid)
    assert cyc["status"] == "interrupted" and "status_promoted" not in cyc
    assert store.status_generation == generation + 1
    assert "Rinse" not in store._data.get("envelopes", {})  # noqa: SLF001

    await store.assign_profile_to_cycle(cid, "Rinse")
    assert _get(store, cid)["status"] == "completed"
    await store.assign_profile_to_cycle(cid, None)
    cyc = _get(store, cid)
    assert cyc["status"] == "interrupted" and "status_promoted" not in cyc


async def test_a_relabel_to_another_programme_it_reaches_keeps_it(
    store: ProfileStore,
) -> None:
    store.get_profiles()["Quick rinse"] = {"avg_duration": 450.0}
    cid = _add(store, _rinse())
    await store.assign_profile_to_cycle(cid, "Rinse")
    await store.assign_profile_to_cycle(cid, "Quick rinse")
    assert _get(store, cid)["status"] == "completed"


async def test_deleting_the_programme_reverts(store: ProfileStore) -> None:
    cid = _add(store, _rinse())
    await store.assign_profile_to_cycle(cid, "Rinse")
    await store.delete_profile("Rinse")
    cyc = _get(store, cid)
    assert cyc["status"] == "interrupted" and "status_promoted" not in cyc


async def test_a_deleted_programme_that_keeps_its_labels_keeps_the_status(
    store: ProfileStore,
) -> None:
    cid = _add(store, _rinse())
    await store.assign_profile_to_cycle(cid, "Rinse")
    await store.delete_profile("Rinse", unlabel_cycles=False)
    assert _get(store, cid)["status"] == "completed"


def _match(best: str) -> MagicMock:
    return MagicMock(
        best_profile=best, label_confidence=0.95, confidence=0.95,
        ambiguity_margin=0.5, is_ambiguous=False, ranking=[],
    )


async def test_matcher_auto_labels_never_promote(store: ProfileStore) -> None:
    cid = _add(store, _rinse())
    with patch.object(store, "async_match_profile", AsyncMock(return_value=_match("Rinse"))), \
         patch("custom_components.ha_washdata.profile_store.label_verdict",
               return_value=("Rinse", "ok")):
        stats = await store.auto_label_cycles(confidence_threshold=0.8)
    assert stats["labeled"] == 1
    cyc = _get(store, cid)
    assert cyc["profile_name"] == "Rinse" and cyc["status"] == "interrupted"


async def test_an_auto_label_overwrite_takes_back_a_cycle_end_promotion(
    store: ProfileStore,
) -> None:
    cyc = _rinse(label="Rinse", status="completed", source="auto_match")
    cyc["status_promoted"] = "cycle_end"
    cid = _add(store, cyc)
    with patch.object(store, "async_match_profile", AsyncMock(return_value=_match("Eco"))), \
         patch("custom_components.ha_washdata.profile_store.label_verdict",
               return_value=("Eco", "ok")):
        stats = await store.auto_label_cycles(confidence_threshold=0.8, overwrite=True)
    assert stats["relabeled"] == 1
    cyc = _get(store, cid)
    assert cyc["profile_name"] == "Eco" and cyc["status"] == "interrupted"
    assert "status_promoted" not in cyc


async def test_a_cycle_end_promotion_reverts_on_unlabel(store: ProfileStore) -> None:
    cyc = _rinse(label="Rinse", status="completed", source="auto_match")
    cyc["status_promoted"] = "cycle_end"
    cid = _add(store, cyc)
    await store.assign_profile_to_cycle(cid, None)
    assert _get(store, cid)["status"] == "interrupted"


async def test_an_unmarked_completed_run_never_reverts(store: ProfileStore) -> None:
    """A 0.6.3 development install's 725 promotion carries no marker."""
    cid = _add(store, _rinse(label="Rinse", status="completed", source="auto_match"))
    await store.assign_profile_to_cycle(cid, None)
    assert _get(store, cid)["status"] == "completed"


async def test_merge_and_trim_drop_the_marker(store: ProfileStore) -> None:
    first = _add(store, _rinse())
    await store.assign_profile_to_cycle(first, "Rinse")
    trimmed = _get(store, first)
    assert await store.trim_cycle_power_data(first, 0.0, 330.0)
    assert trimmed["status"] == "completed" and "status_promoted" not in trimmed
    # Still kept out of Rinse's length (PR #558 review round 39); deleted, so the
    # next run is Rinse's first again.
    assert trimmed["was_promoted"] == "user_label"
    assert await store.delete_cycle(first)

    a = _add(store, _rinse(day=1))
    await store.assign_profile_to_cycle(a, "Rinse")
    b = _add(store, _rinse(day=1))
    _get(store, b)["start_time"] = (DAY0 + timedelta(days=1, seconds=600)).isoformat()
    new_id = await store.apply_merge_interactive([a, b], "Rinse")
    merged = _get(store, new_id)
    assert merged["status"] == "completed" and "status_promoted" not in merged
    assert merged["was_promoted"] == "user_label"
    await store.assign_profile_to_cycle(new_id, None)
    assert merged["status"] == "completed"


async def test_without_the_detector_config_nothing_is_promoted(store: ProfileStore) -> None:
    store.detector_config = None
    cid = _add(store, _rinse())
    await store.assign_profile_to_cycle(cid, "Rinse")
    assert _get(store, cid)["status"] == "interrupted"
    marked = _rinse(label="Rinse", status="completed", day=1)
    marked["status_promoted"] = "user_label"
    mid = _add(store, marked)
    await store.assign_profile_to_cycle(mid, None)
    assert _get(store, mid)["status"] == "interrupted"


async def test_creating_a_programme_from_the_run_promotes_it(store: ProfileStore) -> None:
    cid = _add(store, _rinse(label="Eco", source="auto_match"))
    await store.create_profile("Rinse", cid)
    cyc = _get(store, cid)
    assert cyc["status"] == "completed" and cyc["label_source"] == "manual"
    assert cyc["original_auto_label"] == "Eco"
    assert "Rinse" in store._data["envelopes"]  # noqa: SLF001

    other = _add(store, _rinse(day=1))
    await store.create_profile_standalone("Short", reference_cycle_id=other)
    cyc = _get(store, other)
    assert cyc["profile_name"] == "Short" and cyc["label_source"] == "manual"
    assert cyc["status"] == "completed"
    assert "Short" in store._data["envelopes"]  # noqa: SLF001


async def test_the_caches_that_ignore_status_follow(store: ProfileStore) -> None:
    """Labelled before the update: the label again changes no count, id or length."""
    done = _add(store, _rinse(1200.0, status="completed"))
    cid = _add(store, _rinse(day=1, label="Rinse", source="manual"))
    assert store.last_finished_cycle()["id"] == done
    fingerprint = store._terminal_quiet_fingerprint("Rinse")  # noqa: SLF001
    await store.assign_profile_to_cycle(cid, "Rinse")
    assert store.last_finished_cycle()["id"] == cid
    assert store._terminal_quiet_fingerprint("Rinse") != fingerprint  # noqa: SLF001


# ------------------------------------------------------------------ review answers

def _pending(store: ProfileStore, cid: str, detected: str) -> None:
    store._data["pending_feedback"] = {cid: {  # noqa: SLF001
        "cycle_id": cid, "detected_profile": detected, "confidence": 0.7,
        "estimated_duration": 400.0, "actual_duration": 400.0,
        "created_at": DAY0.isoformat(),
    }}


@pytest.mark.parametrize("confirm", [True, False])
async def test_a_review_answer_promotes(
    store: ProfileStore, mock_hass: Any, confirm: bool
) -> None:
    cid = _add(store, _rinse(label="Eco" if not confirm else None))
    _pending(store, cid, "Rinse" if confirm else "Eco")
    lm = LearningManager(mock_hass, "e727", store)
    with patch("custom_components.ha_washdata.learning.async_dispatcher_send"):
        if confirm:
            assert await lm.async_submit_cycle_feedback(cid, True)
        else:
            assert await lm.async_submit_cycle_feedback(
                cid, False, corrected_profile="Rinse"
            )
    cyc = _get(store, cid)
    assert cyc["profile_name"] == "Rinse" and cyc["status"] == "completed"
    assert "Rinse" in store._data["envelopes"]  # noqa: SLF001


@pytest.mark.parametrize(("source", "expected"), [("manual", "completed"),
                                                  ("auto_match", "interrupted")])
async def test_a_duration_only_answer_settles_under_the_users_label_only(
    store: ProfileStore, mock_hass: Any, source: str, expected: str
) -> None:
    store.get_profiles()["Rinse"] = {"avg_duration": 420.0}
    cid = _add(store, _rinse(label="Rinse", source=source))
    _pending(store, cid, "Rinse")
    lm = LearningManager(mock_hass, "e727", store)
    with patch("custom_components.ha_washdata.learning.async_dispatcher_send"):
        assert await lm.async_submit_cycle_feedback(cid, False, corrected_duration=420.0)
    assert _get(store, cid)["status"] == expected


async def test_a_longer_corrected_duration_still_promotes(
    store: ProfileStore, mock_hass: Any
) -> None:
    """PR #558 review round 31: the review wrote the corrected duration first, so a
    correction past the Completion Minimum (950 s, filed under 900 s) read as "not
    interrupted by the minimum" and the run stayed interrupted, while a shorter
    correction promoted. Why it was interrupted is the filed run's question."""
    store.get_profiles()["Rinse"] = {"avg_duration": 1000.0}
    cid = _add(store, _rinse(label="Rinse", source="manual"))
    _pending(store, cid, "Rinse")
    lm = LearningManager(mock_hass, "e727", store)
    with patch("custom_components.ha_washdata.learning.async_dispatcher_send"):
        assert await lm.async_submit_cycle_feedback(cid, False, corrected_duration=950.0)
    cyc = _get(store, cid)
    assert cyc["duration"] == 950.0
    assert cyc["status"] == "completed"


async def test_labelling_a_promoted_run_still_marks_it_reviewed(
    store: ProfileStore, mock_hass: Any
) -> None:
    cid = _add(store, _rinse())
    await store.assign_profile_to_cycle(cid, "Rinse")
    lm = LearningManager(mock_hass, "e727", store)
    with patch("custom_components.ha_washdata.learning.async_dispatcher_send"):
        assert await lm.async_resolve_pending_from_label(cid, "Rinse") is True
    assert (_get(store, cid).get("ml_review") or {}).get("reviewed_at")


# --------------------------------------------------------- the cycle end (item 725)

async def test_the_cycle_end_promotion_carries_its_marker(
    hass: Any, manager: WashDataManager  # noqa: F811
) -> None:
    manager.profile_store.async_match_profile = AsyncMock(return_value=_result("Rinse"))
    cycle = _ended_cycle(400.0)
    await manager._async_process_cycle_end(cycle)  # noqa: SLF001
    await hass.async_block_till_done()
    stored = manager.profile_store.async_add_cycle.call_args.args[0]
    assert stored["status"] == "completed"
    assert stored["status_promoted"] == "cycle_end"


async def test_a_cycle_end_that_stays_interrupted_has_no_marker(
    hass: Any, manager: WashDataManager  # noqa: F811
) -> None:
    manager.profile_store.async_match_profile = AsyncMock(return_value=_result("Quick wash"))
    cycle = _ended_cycle(648.0)
    await manager._async_process_cycle_end(cycle)  # noqa: SLF001
    await hass.async_block_till_done()
    assert cycle["status"] == "interrupted" and "status_promoted" not in cycle


# ------------------------------------------------------------- a real Home Assistant

def _device_id(hass: HomeAssistant, entry: Any) -> str:
    device = dr.async_get(hass).async_get_device(identifiers={(DOMAIN, entry.entry_id)})
    assert device is not None
    return device.id


async def _real(hass: HomeAssistant, setup_washdata_entry: Any) -> tuple[Any, Any, Any]:
    entry = await setup_washdata_entry(title="Dishwasher", device_type="dishwasher")
    mgr = hass.data[DOMAIN][entry.entry_id]
    store = mgr.profile_store
    assert store.detector_config is mgr.detector.config
    cfg = mgr.detector.config
    assert cfg.interrupted_min_seconds < 400 < cfg.completion_min_seconds
    store._data.setdefault("profiles", {})["Rinse"] = {}  # noqa: SLF001
    return entry, mgr, store


async def test_the_panel_relabel_promotes_without_a_notification(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any
) -> None:
    entry, mgr, store = await _real(hass, setup_washdata_entry)
    cid = _add(store, _rinse(day=4))
    odometer, energy = mgr.lifetime_cycle_count, mgr.lifetime_energy_kwh
    usage = mgr.usage_attributes()["cycles_last_30_days"]
    calls = async_capture_events(hass, EVENT_CALL_SERVICE)
    ended = async_capture_events(hass, EVENT_CYCLE_ENDED)

    client = await hass_ws_client(hass)
    await client.send_json_auto_id({
        "type": f"{DOMAIN}/label_cycle", "entry_id": entry.entry_id,
        "cycle_id": cid, "profile_name": "Rinse",
    })
    assert (await client.receive_json())["success"]
    await hass.async_block_till_done()

    assert _get(store, cid)["status"] == "completed"
    assert "Rinse" in store._data["envelopes"]  # noqa: SLF001
    assert mgr.usage_attributes()["cycles_last_30_days"] == usage + 1
    assert (mgr.lifetime_cycle_count, mgr.lifetime_energy_kwh) == (odometer, energy)
    assert not ended
    assert not [c for c in calls
                if c.data.get("domain") in ("notify", "persistent_notification")]

    await client.send_json_auto_id({
        "type": f"{DOMAIN}/label_cycle", "entry_id": entry.entry_id,
        "cycle_id": cid, "profile_name": None,
    })
    assert (await client.receive_json())["success"]
    assert _get(store, cid)["status"] == "interrupted"
    assert mgr.usage_attributes()["cycles_last_30_days"] == usage


async def test_the_panel_create_new_promotes(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any
) -> None:
    entry, _mgr, store = await _real(hass, setup_washdata_entry)
    cid = _add(store, _rinse(day=4))
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({
        "type": f"{DOMAIN}/label_cycle", "entry_id": entry.entry_id, "cycle_id": cid,
        "profile_name": "__create_new__", "new_profile_name": "Pre-rinse",
    })
    assert (await client.receive_json())["success"]
    assert _get(store, cid)["status"] == "completed"


async def test_the_services_promote_and_revert(
    hass: HomeAssistant, setup_washdata_entry: Any
) -> None:
    entry, _mgr, store = await _real(hass, setup_washdata_entry)
    device_id = _device_id(hass, entry)
    cid = _add(store, _rinse(day=4))
    await hass.services.async_call(
        DOMAIN, "label_cycle",
        {"device_id": device_id, "cycle_id": cid, "profile_name": "Rinse"},
        blocking=True,
    )
    assert _get(store, cid)["status"] == "completed"
    await hass.services.async_call(
        DOMAIN, "label_cycle", {"device_id": device_id, "cycle_id": cid}, blocking=True,
    )
    assert _get(store, cid)["status"] == "interrupted"

    await hass.services.async_call(
        DOMAIN, "create_profile",
        {"device_id": device_id, "profile_name": "Pre-rinse", "reference_cycle_id": cid},
        blocking=True,
    )
    cyc = _get(store, cid)
    assert cyc["profile_name"] == "Pre-rinse" and cyc["status"] == "completed"


async def test_a_set_length_is_kept_for_the_first_run(store: ProfileStore) -> None:
    """PR #558 review: a program with a length you set and no sample took the
    first run's duration before the check, so a 400 s run of a 3600 s program
    was compared with itself and counted as finished."""
    store._data["profiles"]["Rinse"] = {"avg_duration": 3600.0}  # noqa: SLF001
    cid = _add(store, _rinse())
    await store.assign_profile_to_cycle(cid, "Rinse")
    assert _get(store, cid)["status"] == "interrupted"


async def test_the_same_label_again_keeps_comparing_with_the_set_length(
    store: ProfileStore,
) -> None:
    """PR #558 review, round 4: the first label seeded the program with the
    underrun's 400 s, so naming the same program again compared the run with its
    own length and counted it as finished. A run the set length leaves
    interrupted keeps that length on the program."""
    store._data["profiles"]["Rinse"] = {"avg_duration": 3600.0}  # noqa: SLF001
    cid = _add(store, _rinse())
    await store.assign_profile_to_cycle(cid, "Rinse")
    await store.assign_profile_to_cycle(cid, "Rinse")
    assert _get(store, cid)["status"] == "interrupted"
    assert store._data["profiles"]["Rinse"]["avg_duration"] == 3600.0  # noqa: SLF001
