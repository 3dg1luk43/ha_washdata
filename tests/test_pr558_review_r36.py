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
"""PR #558 review round 36 reproducers."""
from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))

import end_gate_rowdiff  # noqa: E402


def test_every_rowdiff_verdict_has_a_report_order() -> None:
    """r36 end_gate_rowdiff: "close lost" / "close regained" were missing from
    VERDICTS, so the report's sort raised KeyError on such a row."""
    returned = set(re.findall(r'return "([^"]+)"', inspect.getsource(end_gate_rowdiff.verdict)))
    assert {"close lost", "close regained"} <= returned
    assert returned <= set(end_gate_rowdiff.VERDICTS)


def test_a_spaced_box_script_path_after_an_sh_directory_is_rejoined(tmp_path) -> None:
    """r36 verify.py 358: ``bash "/tmp/wash.sh checkout/devtools/testbox/smoke.sh"``
    read ``/tmp/wash.sh`` as a whole driver script (it ends in .sh) although no
    such file exists, so the running box script went unseen."""
    import verify  # noqa: PLC0415

    script = tmp_path / "wash.sh checkout" / "devtools" / "testbox" / "smoke.sh"
    script.parent.mkdir(parents=True)
    script.write_text("#!/bin/bash\n")
    argv = verify._ps_argv(f"bash {script}")  # noqa: SLF001
    assert argv == ["bash", str(script)]


def test_a_label_added_while_the_notice_posts_keeps_the_issue_open() -> None:
    """r36 issue_validator 233: a maintainer's triage label added while the sweep
    posted its notice did not stop the close; the last read before it came first."""
    from tests.test_item_766_template_gates import FREE_FORM_521, GATE, _issue, _run  # noqa: PLC0415

    out = _run(*GATE, [_issue(724, FREE_FORM_521, after_notice={"labels": ["bug"]})])
    assert out["items"]["724"]["state"] == "open"
    plain = _run(*GATE, [_issue(725, FREE_FORM_521)])
    assert plain["items"]["725"]["state"] == "closed"


# ── suggestion_loop_eval (r36) ────────────────────────────────────────────────


def _sle():
    import suggestion_loop_eval as loop  # noqa: PLC0415

    return loop


def _store_and_cfg():
    from types import SimpleNamespace  # noqa: PLC0415

    store = SimpleNamespace(_add_cycle_data=lambda cd, target, id_pool: target.append(cd))
    return store, SimpleNamespace(stop_threshold_w=2.0)


def _piece(start, duration: float, status: str = "interrupted", watts: float = 900.0) -> dict:
    trace = [[0.0, watts], [duration / 2, watts], [duration, 0.0]]
    return {"start_time": start.isoformat(), "duration": duration, "status": status,
            "termination_reason": "timeout", "power_data": trace}


def test_a_retained_cancel_is_not_kept_whole() -> None:
    """A labelled import stored completed with ``user_cancel`` is kept out of the
    replay, but the retained branch counted it as a whole, completed run."""
    loop = _sle()
    cancel = {"id": "c", "profile_name": "Eco", "status": "completed",
              "termination_reason": "user_cancel"}
    finish = {**cancel, "id": "f", "termination_reason": "user_finish"}
    kept = loop._kept_whole([cancel, finish], {}, {0: "completed", 1: "completed"})  # noqa: SLF001
    assert kept == ["f#1"]


def test_readings_at_stop_count_in_the_matched_coverage() -> None:
    """Stop 2 W: 100 W to 100 s, then 2 W to 500 s is active to 500 s for the
    work end; the coverage check read only the first 100 s, so a 100 s record
    passed as whole."""
    from datetime import datetime, timezone  # noqa: PLC0415

    loop = _sle()
    start = datetime(2026, 10, 1, 10, 0, tzinfo=timezone.utc)
    src = {"id": "s", "profile_name": "Eco", "status": "completed",
           "power_data": [[float(t), 100.0] for t in range(0, 101, 20)]
           + [[float(t), 2.0] for t in range(120, 501, 20)]}
    rep = {"captured": [_piece(start, 100.0, "completed")], "ends": [100.0], "base": start,
           "committed": [], "work_end": None}
    store, cfg = _store_and_cfg()
    _out, _iv, m = loop.assemble([src], {0: rep}, store, cfg, {}, "washing_machine", ())
    assert m["truncated"] == 1 and m["truncated_rows"] == [0]


def test_a_discarded_promoted_end_commits_no_held_cadence() -> None:
    """A ghost the assembly discards kept its replay promotion flag, so its held
    cadence was committed; live drops the held cadence of a discarded end."""
    from datetime import datetime, timezone  # noqa: PLC0415

    loop = _sle()
    start = datetime(2026, 10, 1, 10, 0, tzinfo=timezone.utc)
    ghost = _piece(start, 30.0, watts=1.0)
    rep = {"captured": [ghost], "ends": [30.0], "base": start, "committed": [[30.0, 30.0]],
           "work_end": None, "promoted": [True], "held": [[30.0, 30.0]],
           "cadence_eligible": [True], "promote_as_source": {0: True}}
    store, cfg = _store_and_cfg()
    _out, intervals, m = loop.assemble(
        [{"id": "g", "profile_name": "Eco", "power_data": ghost["power_data"]}], {0: rep},
        store, cfg, {}, "washing_machine", (),
    )
    assert m["ghosts"] == 1 and intervals == []


def test_the_primary_is_chosen_under_the_source_programme() -> None:
    """A 250 s piece the replay promoted under its own short programme outranked a
    500 s piece the source programme completes; it was then demoted and the 500 s
    piece never reselected, so the row's primary stayed interrupted."""
    from datetime import datetime, timedelta, timezone  # noqa: PLC0415

    loop = _sle()
    start = datetime(2026, 10, 1, 10, 0, tzinfo=timezone.utc)
    short, long_ = _piece(start, 250.0), _piece(start + timedelta(seconds=1000), 500.0)
    rep = {"captured": [short, long_], "ends": [250.0, 1500.0], "base": start,
           "committed": [], "work_end": None, "promoted": [True, False],
           "held": [[30.0], [40.0]], "cadence_eligible": [True, True],
           "promote_as_source": {0: False, 1: True}}
    store, cfg = _store_and_cfg()
    src = {"id": "p", "profile_name": "Long", "power_data": [[0.0, 900.0], [1500.0, 0.0]]}
    _out, intervals, m = loop.assemble([src], {0: rep}, store, cfg, {}, "washing_machine", ())
    assert m["outcome"][0] == [2, "completed"]
    assert intervals == [[40.0]]


def _relabel_run(owner: str, before: float, after: float) -> dict:
    return {"device": "d", "device_type": "washing_machine", "kept": [], "erased": [],
            "relabel": "quiet", "promote": True, "inputs": {"source": "x", "code": "c"},  # r41
            "rounds": [{"applied": {"start_threshold_w": [before, after]},
                        "owners": {"start_threshold_w": owner}}]}


def test_corrections_on_one_key_are_told_apart_by_owner() -> None:
    """The baseline lowers Start for #527, the arm raises it for #458: one key in
    both, so the gate passed although the arm fires a different correction."""
    loop = _sle()
    base = [{**_relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0), "relabel": None}]
    arm = [_relabel_run(loop.OWNER_STANDBY_FLOOR, 5.0, 8.0)]
    bad = loop.compare_relabel(base, arm)
    assert any("fire only with relabelled hand ends" in b for b in bad)
    assert loop.compare_relabel(base, [_relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0)]) == []


def test_a_relabelled_dryer_is_not_cut_at_an_anti_crease_pulse() -> None:
    """Stop 2 W, a 20 W pulse closing within 10 s after quiet: the live detector
    keeps the last activity before it (#474), the relabel arm cut at the pulse and
    banked the quiet before it as programme time."""
    loop = _sle()
    pts = [[float(t), 2000.0] for t in range(0, 601, 30)] + [
        [float(t), 0.0] for t in range(630, 800, 30)
    ] + [[800.0, 20.0]] + [[float(t), 0.0] for t in range(810, 1001, 30)]
    c = {"id": "d", "status": "completed", "termination_reason": "user",
         "start_time": "2026-05-01T08:00:00+00:00", "end_time": "2026-05-01T08:16:30+00:00",
         "duration": pts[-1][0], "power_data": pts, "energy_wh": 999.0}
    for mode in ("quiet", "all"):
        out, n = loop.relabel_hand_ends([c], 2.0, 180.0, mode, "dryer", pulse_max_w=60.0)
        assert n == 1 and out[0]["duration"] == 600.0, mode
    # A hotter excursion is work, as live: cut there.
    hot = {**c, "power_data": [[t, 200.0 if t == 800.0 else p] for t, p in pts]}
    out, _n = loop.relabel_hand_ends([hot], 2.0, 180.0, "all", "dryer", pulse_max_w=60.0)
    assert out[0]["duration"] == 800.0


def test_a_correction_without_recorded_owners_asks_for_a_re_run() -> None:
    loop = _sle()
    old = {**_relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0), "relabel": None}
    del old["rounds"][0]["owners"]
    bad = loop.compare_relabel([old], [_relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0)])
    assert bad == ["d: no correction owners in the baseline result; re-run it"]


def test_apply_all_reports_the_owner_of_each_written_key(monkeypatch) -> None:
    from types import SimpleNamespace  # noqa: PLC0415

    loop = _sle()

    def visible(_store, _merged, _dtype):
        yield "stop_threshold_w", {"value": 3.0, "owner": loop.OWNER_STANDBY_FLOOR}, 3.0, False
        yield "off_delay", {"value": 200, "owner": loop.OWNER_OPERATIONAL}, 200, False

    async def check(_hass, _mgr, _visible, updates):
        updates.pop("off_delay")
        return ["off_delay"]

    async def withdraw(*_a):
        return None

    monkeypatch.setattr(loop.ws_api, "_visible_suggestions", visible)
    monkeypatch.setattr(loop.ws_api, "_drop_unsafe_end_gate_updates", check)
    monkeypatch.setattr(loop.ws_api, "_withdraw_judged", withdraw)
    monkeypatch.setattr(loop.ws_api, "inverted_threshold_pair", lambda *_a: None)
    owners: dict = {}
    updates, _refused = loop.apply_all(
        SimpleNamespace(profile_store=None), {}, "washing_machine", owners
    )
    assert updates == {"stop_threshold_w": 3.0}
    assert owners == {"stop_threshold_w": loop.OWNER_STANDBY_FLOOR}


# ── store / store_client / ws_api cancellation (r36) ──────────────────────────

from tests.test_import_selective import mock_hass  # noqa: E402,F401
from tests.test_store_bridge import bridge  # noqa: E402,F401


@pytest.mark.parametrize("cancelled", [True, False])
async def test_a_cancel_during_a_lookup_that_finds_a_copy_reads_cancelled(
    bridge, cancelled  # noqa: F811
) -> None:
    """The lookup found an earlier copy after the user cancelled: the share closed
    as "already shared" instead of cancelled."""
    from tests.test_item_746_store_share_marker import _setup  # noqa: PLC0415

    br, _ps, (c1, _c2) = await _setup(bridge)
    flag = {"on": False}

    async def _lookup(*_a, **_k):
        flag["on"] = cancelled
        return {"cycle_id": "abc", "program": "Jeans 30"}

    br._already_shared = _lookup  # noqa: SLF001
    res = await br.share_cycle(
        c1, "Jeans 30", "Bosch", "WAT28660", "washer", should_cancel=lambda: flag["on"]
    )
    if cancelled:
        assert res == {"cancelled": True}
    else:
        assert res["already_shared"] is True and res["store_cycle_id"] == "abc"


async def test_a_cancel_during_a_bundle_items_lookups_sends_nothing_and_reads_cancelled() -> None:
    """Cancel a one-cycle bundle while its item looks its names up: the item's own
    writes asked consent only, so the cycle still went up and the task read done."""
    from tests.test_item_745_store_counters import (  # noqa: PLC0415
        META, PTS, _client, _commits, _Resp, _Session,
    )

    s = _Session()
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))
    c = _client(s)
    flag = {"on": False, "calls": 0}
    real = c._english_skips  # noqa: SLF001

    async def _lookup(*a, **k):
        flag["calls"] += 1
        if flag["calls"] == 2:  # the item's own lookup, after the preflight's
            flag["on"] = True
        return await real(*a, **k)

    c._english_skips = _lookup  # noqa: SLF001
    dev = {k: META[k] for k in ("applianceType", "brand", "model")}
    res = await c.upload_device_bundle(
        "rt", "u1", "A", dev, [{"program": "Cotton 40", "points": PTS}],
        should_cancel=lambda: flag["on"], may_publish=lambda: True,
    )
    assert flag["calls"] >= 2
    assert res.get("cancelled") is True and not res["cycle_ids"]
    assert "error" not in res and res["errors"] == []
    assert _commits(s) == []


async def test_an_unload_does_not_count_an_unacknowledged_cycle_as_uploaded(
    hass, hass_ws_client, setup_washdata_entry, monkeypatch,
) -> None:
    """The unload cancelled the bundle while the store's reply to a cycle create was
    awaited: that cycle's id was counted as uploaded, though the store may never
    have taken it. It stays marked for dedupe, reported apart."""
    import asyncio  # noqa: PLC0415
    from unittest.mock import AsyncMock, MagicMock  # noqa: PLC0415

    from custom_components.ha_washdata import store as store_mod, task_registry  # noqa: PLC0415
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_STORE_BRAND, CONF_STORE_MODEL, DOMAIN,
    )
    from custom_components.ha_washdata.store_client import StoreClient  # noqa: PLC0415

    client = StoreClient(MagicMock(), "pid", "key")
    client.ensure_id_token = AsyncMock(return_value="T")
    client._english_skips = AsyncMock(return_value={})  # noqa: SLF001
    calls = {"n": 0}

    async def _upload(*_a, _intended=None, **_k):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"id": "c1", "created": True}
        _intended.append("c2")
        raise asyncio.CancelledError

    client.upload_reference_cycle = _upload
    committed: list = []
    unconfirmed: set = set()
    with pytest.raises(asyncio.CancelledError):
        await client.upload_device_bundle(
            "rt", "u1", None, {"applianceType": "washer", "brand": "Bosch", "model": "WAT"},
            [{"program": "Cotton", "points": [[0, 1.0]]}, {"program": "Eco", "points": [[0, 1.0]]}],
            committed=committed, committed_unconfirmed=unconfirmed,
        )
    assert committed == ["c1", "c2"] and unconfirmed == {1}

    entry = await setup_washdata_entry(options={CONF_STORE_BRAND: "Bosch", CONF_STORE_MODEL: "WAT28660"})
    monkeypatch.setattr(store_mod, "online_features_enabled", lambda _hass: True)
    mgr = hass.data[DOMAIN][entry.entry_id]
    halfway = asyncio.Event()

    async def _share(*_a, committed=None, committed_unconfirmed=None, **_k):
        committed.extend(["s1", "s2"])
        committed_unconfirmed.add(1)
        halfway.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(mgr.store_bridge, "share_device", _share)
    ws = await hass_ws_client(hass)
    await ws.send_json_auto_id({"type": f"{DOMAIN}/store_upload_device",
                                "entry_id": entry.entry_id, "items": []})
    task = task_registry.get_registry(hass).get((await ws.receive_json())["result"]["task_id"])
    await asyncio.wait_for(halfway.wait(), 5)
    reg = task_registry.get_registry(hass)
    await asyncio.gather(*reg.cancel_entry_tasks(entry.entry_id), return_exceptions=True)
    assert task.result["cycle_ids"] == ["s1"] and task.result["created"] == 1
    assert task.result["unconfirmed"] == ["s2"]


# ── playground (r36 2350) ─────────────────────────────────────────────────────


async def test_an_explicit_sweep_selection_with_no_cycle_left_sweeps_nothing(
    hass, setup_washdata_entry, monkeypatch,
) -> None:
    """The first 50 ids asked for were gone: the empty selection reached the
    baseline and each point as "no ids", which both read as recent history."""
    from custom_components.ha_washdata import playground, task_registry, ws_api  # noqa: PLC0415
    from custom_components.ha_washdata.const import DOMAIN  # noqa: PLC0415

    entry = await setup_washdata_entry()
    mgr = hass.data[DOMAIN][entry.entry_id]
    mgr.profile_store._data["past_cycles"] = [  # noqa: SLF001
        {"id": "real", "status": "completed", "duration": 600.0, "power_data": []}
    ]
    called: list = []
    monkeypatch.setattr(playground, "sweep_baseline", lambda *a, **k: called.append(a) or {})
    monkeypatch.setattr(playground, "run_playground_sweep", lambda *a, **k: called.append(a) or {})
    reg = task_registry.get_registry(hass)
    task = reg.create(entry.entry_id, "pg_sweep", "x")
    ids = [f"gone{i}" for i in range(playground.MAX_BATCH_CYCLES)] + ["real"]
    await ws_api._pg_sweep_task(  # noqa: SLF001
        hass, task, entry.entry_id, "off_delay", [60.0, 120.0], "match_accuracy", ids,
    )
    assert called == []
    assert task.state == task_registry.STATE_ERROR and task.error == "no cycles"


# ── progress (r36 255) ────────────────────────────────────────────────────────


@pytest.mark.parametrize("tails5,pulsed", [(2, True), (2, 1.5), (2.5, 1), (True, True)])
def test_a_boolean_or_fractional_pulse_count_is_no_pulse_habit(tails5, pulsed) -> None:
    """``int(True)`` is 1: an imported ``tails5: 2, pulsed: true`` claimed pulsed
    tails. The same reference's heater-relative tails still count."""
    from custom_components.ha_washdata.progress import anticrease_tail_evidence  # noqa: PLC0415
    from tests.test_pr558_review_r34 import _TailStore  # noqa: PLC0415

    store = _TailStore({"A": {"tails5": tails5, "pulsed": pulsed, "n": 2,
                              "hr_with_tail": 2, "hr_median_s": 300.0}})
    assert anticrease_tail_evidence(store, "washing_machine") == (False, True)
    # Whole counts, a float one included, still make the habit.
    ok = _TailStore({"A": {"tails5": 2.0, "pulsed": 1, "n": 2,
                           "hr_with_tail": 2, "hr_median_s": 300.0}})
    assert anticrease_tail_evidence(ok, "washing_machine") == (True, True)


# ── learning (r36 1861) ───────────────────────────────────────────────────────


async def test_a_restored_review_answer_reads_the_length_the_run_was_filed_with(
    mock_hass,  # noqa: F811
) -> None:
    """A 400 s run filed interrupted (Completion Minimum 900 s), its length later
    corrected to 950 s, then a review restored from an export answered with a
    950 s programme: the answer read 950 s as the filed length, so the run stayed
    interrupted where a direct label promotes it."""
    from unittest.mock import patch  # noqa: PLC0415

    from custom_components.ha_washdata.learning import LearningManager  # noqa: PLC0415
    from tests.test_item_727_user_label_promotes import (  # noqa: PLC0415
        _add, _get, _pending, _rinse, store as _store_fixture,
    )

    ps = _store_fixture.__wrapped__(mock_hass)
    ps.get_profiles()["Rinse"] = {"avg_duration": 950.0}
    cyc = _rinse(400.0, label="Eco", source="manual")
    cyc.update(duration=950.0, manual_duration=950.0, filed_duration=400.0)
    cid = _add(ps, cyc)
    _pending(ps, cid, "Eco")
    lm = LearningManager(mock_hass, "e727", ps)
    with patch("custom_components.ha_washdata.learning.async_dispatcher_send"):
        assert await lm.async_submit_cycle_feedback(cid, False, corrected_profile="Rinse")
    got = _get(ps, cid)
    assert got["profile_name"] == "Rinse" and got["status"] == "completed"


# ── profile_store (r36 11930) ─────────────────────────────────────────────────


@pytest.mark.parametrize("pinned", [True, False])
def test_a_programme_with_only_a_cancel_trace_is_reported_unmatchable(
    pinned, mock_hass  # noqa: F811
) -> None:
    """A programme created from a cancelled run pins it as its sample; the matcher
    skips it (a Cancel is never a template), but the advisory took the sample and
    said nothing."""
    from tests.test_issue_400_label_provenance import _cycle, store as _fixture  # noqa: PLC0415

    st = _fixture.__wrapped__(mock_hass)
    cancel = {**_cycle("c1", 2000, dur=1800, profile="Quick"),
              "termination_reason": "user_cancel"}
    st._data["profiles"] = {"Quick": {"avg_duration": 1800,  # noqa: SLF001
                                      "sample_cycle_id": "c1" if pinned else None}}
    st._data["past_cycles"] = [cancel]  # noqa: SLF001
    assert "Quick" in st.unmatchable_profiles()
    # A valid fallback run keeps it out of the warning.
    st._data["past_cycles"].append(_cycle("ok", 2000, dur=1800, profile="Quick"))  # noqa: SLF001
    assert "Quick" not in st.unmatchable_profiles()


# ── profile_store (r36 14920) ─────────────────────────────────────────────────


async def test_a_local_review_does_not_follow_its_id_to_another_run(mock_hass) -> None:  # noqa: F811
    """Replace without the file's reviews: two file runs at one start, 300 and
    300.0 s. The first takes the id the second carried, so the local review of the
    second run stayed on the first."""
    from tests.test_import_selective import _cyc, _payload, store as _fixture  # noqa: PLC0415

    st = _fixture.__wrapped__(mock_hass)
    start = "2026-06-01T00:00:00+00:00"
    probe = _payload(past=[{**_cyc("probe", "Eco", 900, dur=300.0), "start_time": start}])
    await st.async_import_data_selective(
        probe, selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine")
    taken = st._data["past_cycles"][0]["id"]  # noqa: SLF001 - the id 300.0 hashes to
    st._data["pending_feedback"] = {  # noqa: SLF001 - a review of the run under ``taken``
        taken: {"cycle_id": taken, "detected_profile": "Eco"}
    }
    first = {**_cyc("legacy_first", "Eco", 900, dur=300), "start_time": start}
    second = {**_cyc(taken, "Eco", 900, dur=300.0), "start_time": start}
    await st.async_import_data_selective(
        _payload(past=[first, second]), selection={"categories": ["real_cycles"]},
        mode="replace", cycle_destination="real_history", local_device_type="washing_machine")
    by_id = {c["id"]: c for c in st._data["past_cycles"]}  # noqa: SLF001
    assert by_id[taken]["meta"]["imported_from"] == "legacy_first"
    assert taken not in (st._data.get("pending_feedback") or {})  # noqa: SLF001


# ── button Repairs (r36 85, 263) ──────────────────────────────────────────────


async def test_moving_the_device_into_a_pressed_area_raises_the_repair(
    hass, setup_washdata_entry, freezer,
) -> None:
    """An automation presses every button in Laundry; the device moved there and
    Repairs said nothing: an area move fires no reload, only a registry update."""
    from homeassistant.helpers import area_registry as ar
    from homeassistant.helpers import device_registry as dr
    from homeassistant.helpers import entity_registry as er
    from homeassistant.helpers import issue_registry as ir
    from homeassistant.util import dt as dt_util
    from pytest_homeassistant_custom_component.common import async_fire_time_changed

    from custom_components.ha_washdata.button import async_sync_force_stop_issue
    from custom_components.ha_washdata.const import DOMAIN, FORCE_STOP_ISSUE
    from tests.test_pr558_review_r32 import _automations

    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    finish = er.async_get(hass).async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end")
    reg = er.async_get(hass).async_get(finish)
    laundry = ar.async_get(hass).async_create("Laundry")
    await _automations(hass, [{"action": "button.press", "target": {"area_id": laundry.id}}])
    assert async_sync_force_stop_issue(hass, entry) == []
    issue = f"{FORCE_STOP_ISSUE}_{entry.entry_id}"
    dr.async_get(hass).async_update_device(reg.device_id, area_id=laundry.id)
    await hass.async_block_till_done()
    freezer.tick(5)
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue) is not None
    # Moved out again: cleared the same way.
    dr.async_get(hass).async_update_device(reg.device_id, area_id=None)
    await hass.async_block_till_done()
    freezer.tick(5)
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue) is None


async def test_a_templated_whole_target_naming_finish_is_listed(hass, setup_washdata_entry) -> None:
    """``target: "{{ {'entity_id': 'button.x_finish'} }}"``: both scans read a
    mapping target only, so the press was missed."""
    from homeassistant.helpers import entity_registry as er

    from custom_components.ha_washdata.button import async_sync_force_stop_issue
    from custom_components.ha_washdata.const import DOMAIN
    from tests.test_pr558_review_r32 import _automations

    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    finish = er.async_get(hass).async_get_entity_id("button", DOMAIN, f"{entry.entry_id}_force_end")
    await _automations(hass, [
        {"action": "button.press", "target": "{{ {'entity_id': '" + finish + "'} }}"},
        {"action": "button.press", "target": "{{ {'entity_id': 'button.doorbell'} }}"},
    ])
    assert async_sync_force_stop_issue(hass, entry) == ["A0"]


# ── recorder token across a restart (r36 manager 13293) ───────────────────────


async def test_a_restored_recording_keeps_its_token(hass) -> None:
    """A restart restored the same recording under a new token: the Stop action on
    a warning sent before it failed the token check until another warning came."""
    from custom_components.ha_washdata.recorder import CycleRecorder  # noqa: PLC0415

    saved: dict = {}
    rec = CycleRecorder(hass, "e1", "Washer")

    async def _save(data):
        saved.clear()
        saved.update(data)

    rec._store.async_save = _save  # noqa: SLF001
    await rec.start_recording()
    token = rec.recording_token
    assert token

    async def _load():
        return dict(saved)

    again = CycleRecorder(hass, "e1", "Washer")
    again._store.async_load = _load  # noqa: SLF001
    await again.async_load()
    assert again.is_recording and again.recording_token == token
    # A distinct recording still gets its own.
    await again.stop_recording()
    await again.start_recording()
    assert again.recording_token not in ("", token)
    # A stored token that is not one keeps the old fallback: a fresh id.
    saved["token"] = {"x": 1}
    third = CycleRecorder(hass, "e1", "Washer")
    third._store.async_load = _load  # noqa: SLF001
    await third.async_load()
    assert third.recording_token and isinstance(third.recording_token, str)


# ── Finish outcome (r36 manager 13008) ────────────────────────────────────────


async def test_a_quiet_finish_filed_interrupted_does_not_read_finished(
    hass, setup_washdata_entry, freezer, hass_ws_client,
) -> None:
    """A quiet Finish on a run shorter than the Completion Minimum: stored
    ``user_finish`` but interrupted, and the reply said "Cycle finished"."""
    from homeassistant.util import dt as dt_util  # noqa: PLC0415
    from pytest_homeassistant_custom_component.common import (  # noqa: PLC0415
        async_fire_time_changed, async_mock_service,
    )

    from custom_components.ha_washdata.const import DOMAIN, STATE_OFF  # noqa: PLC0415
    from tests import test_item_753_cancel as t753  # noqa: PLC0415

    async_mock_service(hass, "notify", "mobile_app_phone")
    opts = {**t753.OPTS, "completion_min_seconds": 3600, "min_off_gap": 900}
    entry = await setup_washdata_entry(power_sensor=t753.POWER, options=opts)
    manager = hass.data[DOMAIN][entry.entry_id]
    for i in range(40):
        await t753._tick(hass, freezer, 300.0 + 40 * (i % 3))  # noqa: SLF001
    for _ in range(8):  # 4 min quiet: past the Off Delay, short of the end wait
        await t753._tick(hass, freezer, 0.0)  # noqa: SLF001
    assert manager.detector.state != STATE_OFF
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({"type": f"{DOMAIN}/terminate_cycle",
                                    "entry_id": entry.entry_id})
    assert (await client.receive_json())["result"] == {"ok": True, "outcome": "ended"}
    await hass.async_block_till_done()
    freezer.tick(1)
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()
    stored = manager.profile_store.get_past_cycles()[-1]
    assert stored["termination_reason"] == "user_finish" and stored["status"] == "interrupted"


# ── Finish after a throttled active report (r36 inline 4905949385) ────────────


async def _set_power(hass, freezer, seconds: float, watts: float) -> None:
    from homeassistant.util import dt as dt_util  # noqa: PLC0415
    from pytest_homeassistant_custom_component.common import async_fire_time_changed  # noqa: PLC0415

    from tests import test_item_753_cancel as t753  # noqa: PLC0415

    freezer.tick(seconds)
    hass.states.async_set(t753.POWER, str(watts), {"unit_of_measurement": "W"})
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()


@pytest.mark.parametrize("throttled_high", [True, False])
async def test_a_throttled_active_report_restarts_finishs_quiet(
    hass, setup_washdata_entry, freezer, throttled_high,
) -> None:
    """Low for 160 s, a 100 W report inside the sampling interval (dropped by the
    throttle before the detector saw it), low again: Finish at 200 s stored a
    trusted ``user_finish`` on 30 s of quiet."""
    from pytest_homeassistant_custom_component.common import async_mock_service  # noqa: PLC0415

    from custom_components.ha_washdata.const import DOMAIN  # noqa: PLC0415
    from tests import test_item_753_cancel as t753  # noqa: PLC0415

    async_mock_service(hass, "notify", "mobile_app_phone")
    opts = {**t753.OPTS, "min_off_gap": 900}
    entry = await setup_washdata_entry(power_sensor=t753.POWER, options=opts)
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager._sampling_interval > 1.0  # noqa: SLF001 - a washer's 2 s
    for i in range(40):
        await _set_power(hass, freezer, 30, 300.0 + 40 * (i % 3))
    for i in range(6):  # 0 .. 150 s quiet, each a real report
        await _set_power(hass, freezer, 30, 0.1 * (1 + i % 2))
    await _set_power(hass, freezer, 1, 100.0 if throttled_high else 0.3)  # 151 s
    await _set_power(hass, freezer, 9, 0.4)  # 160 s
    await _set_power(hass, freezer, 40, 0.1)  # 200 s
    assert await manager.async_terminate_cycle()
    await hass.async_block_till_done()
    want = "user" if throttled_high else "user_finish"
    assert manager.profile_store.get_past_cycles()[-1]["termination_reason"] == want


def test_a_recovered_outage_is_not_anti_crease_rest() -> None:
    """r36 cycle_detector: a 250 s outage in the tail (under the 300 s gap bar of a
    30 s plug) let the reading before it stand in for the whole 180 s window, so
    the finalise fired 30 s after the sensor came back. Nothing was seen in the
    outage: the window has to be observed after it."""
    from datetime import timedelta

    from custom_components.ha_washdata.const import ANTI_CREASE_CONFIRM_WINDOW_S
    from custom_components.ha_washdata.cycle_detector import (
        STATE_ANTI_WRINKLE,
        CycleDetector,
    )
    from tests.test_item_607_anticrease_window_cadence import (
        BASE, EXPECTED, WASH_END, _config, _wash,
    )

    step, out_from, out_to = 30.0, WASH_END + 60.0, WASH_END + 310.0
    ended: list[dict] = []
    states: list[tuple[float, str]] = []
    cur = [0.0]
    det = CycleDetector(
        config=_config(),
        on_state_change=lambda _o, n: states.append((cur[0], n)),
        on_cycle_end=ended.append,
    )
    match = ("P", 0.9, EXPECTED, None, False, False, False, False, 60.0, None)
    t, k, marked = 0.0, 0, False
    while t < WASH_END + 1500.0:
        cur[0] = t
        if out_from <= t < out_to:
            if not marked:
                det.mark_sensor_unavailable(BASE + timedelta(seconds=t))
                marked = True
        else:
            power = _wash(t) if t < WASH_END else (60.0 if k % 2 else 3.3)
            det.process_reading(power, BASE + timedelta(seconds=t))
        if not ended:
            det.update_match(match)
        t += step
        k += 1
    finalised = [t for t, s in states if s == STATE_ANTI_WRINKLE]
    assert finalised
    assert finalised[0] > out_to + ANTI_CREASE_CONFIRM_WINDOW_S
