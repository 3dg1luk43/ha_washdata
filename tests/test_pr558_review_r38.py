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
"""PR #558 review round 38 reproducers."""
from __future__ import annotations

from datetime import timedelta

import pytest

from tests.test_item_753_finish import T0 as T753, run  # noqa: F401 - fixture


@pytest.mark.parametrize("restart", [False, True])
def test_finish_files_the_end_at_a_throttled_active_report(run, restart: bool) -> None:  # noqa: F811
    """r38 cycle_detector: an unmatched washer runs 500 s, then reports 200 W at
    650 s, a report the sampling throttle dropped. Finish counted it for its quiet,
    but stored the end at the last processed activity (490 s), under the 600 s
    Completion Minimum: filed interrupted."""
    r = run("washing_machine", matched=False)
    r.feed(500.0, 500.0)
    r.feed(0.0, 640.0)
    r.det.note_dropped_report(200.0, T753 + timedelta(seconds=650.0))
    r.feed(0.0, 900.0)
    if restart:
        from custom_components.ha_washdata.cycle_detector import (  # noqa: PLC0415
            CycleDetector,
        )

        fresh = CycleDetector(r.det._config, lambda *_: None, r.ends.append)  # noqa: SLF001
        assert fresh.restore_state_snapshot(r.det.get_state_snapshot())
        r.det = fresh
    end = r.press(900.0)
    assert end["status"] == "completed"
    assert end["duration"] == pytest.approx(650.0)
    last_t, last_p = end["power_data"][-1]
    assert last_t == pytest.approx(650.0)
    assert last_p == pytest.approx(200.0)


from tests.test_import_selective import mock_hass, store  # noqa: E402,F401


@pytest.mark.parametrize("keep_saved", [True, False])
async def test_a_stop_only_rebuild_of_a_programme_with_no_runs_keeps_its_envelope(
    store, keep_saved: bool  # noqa: F811
) -> None:
    """r38 profile_store: the Stop sweep listed Eco with runs; a rename moved them
    off and gave the name to an envelope-only programme meanwhile. Its Stop-only
    rebuild found no runs and deleted that programme's only template. An ordinary
    rebuild with no runs left still removes it."""
    store._data.setdefault("profiles", {})["Eco"] = {"avg_duration": 3600.0}
    store._data.setdefault("envelopes", {})["Eco"] = {
        "avg": [[0, 100.0]], "target_duration": 3600.0}
    store._data["past_cycles"] = []
    assert await store.async_rebuild_envelope("Eco", keep_saved=keep_saved) is False
    assert ("Eco" in store._data["envelopes"]) is keep_saved


async def test_a_retiring_recording_retries_a_failed_write(hass) -> None:
    """r38 recorder: one failed write at a reload left the file with the older
    buffer, and the next setup loaded that: the readings since were gone. The
    retiring write is retried with the same snapshot, and schedules nothing."""
    from unittest.mock import patch  # noqa: PLC0415

    from homeassistant.helpers.storage import Store  # noqa: PLC0415
    from homeassistant.util.file import WriteError  # noqa: PLC0415

    from custom_components.ha_washdata import recorder as rec_mod  # noqa: PLC0415

    real = Store._async_write_data
    calls = {"n": 0}

    async def _flaky(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        calls["n"] += 1
        if calls["n"] == 1:
            raise WriteError("transient")
        return await real(self, *args, **kwargs)

    rec = rec_mod.CycleRecorder(hass, "r38_rec")
    await rec.start_recording()
    for w in (500.0, 510.0, 520.0):
        rec.process_reading(w)
    with patch.object(Store, "_async_write_data", _flaky), patch.object(
        rec_mod, "_RETIRE_RETRY_DELAY_S", 0.0
    ):
        await rec.async_flush(retire=True)
    assert calls["n"] == 2
    assert rec._store.last_write_failed is False  # noqa: SLF001
    assert rec._store._data is None, "nothing scheduled"  # noqa: SLF001
    assert len((await rec._store.async_load())["buffer"]) == 3


# ── store share: a create with no reply (r38 store.py 4910250951) ─────────────

from tests.test_store_bridge import bridge  # noqa: E402,F401 - fixture


@pytest.mark.parametrize("unknown", [True, False])
async def test_a_single_share_with_no_reply_keeps_an_unconfirmed_marker(
    bridge, unknown: bool,  # noqa: F811
) -> None:
    """The store took the cycle but the create and its retry timed out: the share
    failed with no marker, so a share under a renamed programme made a second copy.
    An explicit refusal before or at the create keeps none."""
    from tests.test_item_746_store_share_marker import _setup  # noqa: PLC0415

    br, ps, (c1, _c2) = await _setup(bridge)

    async def _upload(*_a, _intended=None, **_k):  # noqa: ANN001, ANN003
        _intended.append("sent-id")
        return None

    br._client.upload_reference_cycle = _upload  # noqa: SLF001
    br._client.last_create_unconfirmed = lambda: unknown  # noqa: SLF001
    res = await br.share_cycle(c1, "Jeans 30", "Bosch", "WAT28660", "washer")
    assert res.get("error") == "upload_failed"
    share = ps.find_stored_cycle(c1)[0].get("store_share")
    if unknown:
        assert share["cycle_id"] == "sent-id"
    else:
        assert not share


async def test_the_client_reports_a_create_with_no_reply_as_unconfirmed() -> None:
    from tests.test_store_client import _Resp, _Session, _client  # noqa: PLC0415

    class _NoReply(_Resp):
        async def __aenter__(self):
            raise TimeoutError

    s = _Session()
    c = _client(s)
    s.queue_post(_NoReply())
    assert await c._commit_create_ex("tok", "cycles/c1", {"a": 1}) == (False, False)  # noqa: SLF001
    assert c.last_create_unconfirmed() is True
    s.queue_post(_Resp(403, "PERMISSION_DENIED"))
    assert await c._commit_create_ex("tok", "cycles/c2", {"a": 1}) == (False, False)  # noqa: SLF001
    assert c.last_create_unconfirmed() is False
    # The counted commit went unanswered and consent was gone before the retry.
    s.queue_post(_NoReply())
    gone = iter([True, False])
    assert await c._commit_create_ex(  # noqa: SLF001
        "tok", "cycles/c3", {"a": 1}, counters=[{"x": 1}], may_publish=lambda: next(gone),
    ) == (False, False)
    assert c.last_create_unconfirmed() is True


async def test_a_bundle_item_with_no_reply_is_marked_not_counted() -> None:
    """The bundle path: the item's id lands in results as unconfirmed, for the
    bridge's marker, and is not counted as uploaded."""
    from unittest.mock import MagicMock  # noqa: PLC0415

    from custom_components.ha_washdata.store_client import StoreClient  # noqa: PLC0415

    c = StoreClient(MagicMock(), project_id="p", api_key="k", session=MagicMock())

    async def _token(_rt):  # noqa: ANN001
        return "tok"

    async def _upload(*_a, _intended=None, **_k):  # noqa: ANN001, ANN003
        _intended.append("sent-id")
        c._create_unconfirmed = True  # noqa: SLF001
        c._last_error = "cycles create error: timeout"  # noqa: SLF001
        return {"id": None, "created": False}

    c.ensure_id_token = _token
    c.upload_reference_cycle = _upload
    async def _brand(_raw, b_id, _d_id):  # noqa: ANN001
        return b_id, False

    async def _skips(_docs, _known, **_k):  # noqa: ANN001, ANN003
        return []

    c._appliance_brand_id = _brand  # noqa: SLF001
    c._english_skips = _skips  # noqa: SLF001
    unconfirmed: set[int] = set()
    res = await c.upload_device_bundle(
        "rt", "uid", "me", {"applianceType": "washer", "brand": "Bosch", "model": "X"},
        [{"program": "Eco", "points": [[0, 1.0]], "stats": {}, "qc": 3}],
        committed_unconfirmed=unconfirmed,
    )
    assert res["cycle_ids"] == [] and res["results"] == ["sent-id"]
    assert unconfirmed == {0}


def test_a_replay_that_never_starts_is_not_scored(tmp_path, monkeypatch, capsys) -> None:
    """r38 decisive_margin_eval: every reading under Start leaves the detector OFF;
    no piece was discarded, so the row was scored, with a finish notification
    verdict for a cycle that sent none."""
    from tests.test_audit_match_decide_11_decisive_margin_loo import _export  # noqa: PLC0415
    from tests.test_pr558_review_r34 import _dme  # noqa: PLC0415

    dme = _dme()
    path = tmp_path / "export.json"
    _export(path)
    pg = dme._eg().playground  # noqa: SLF001
    monkeypatch.setattr(pg, "simulate_cycle_detail", lambda *_a, **_k: {
        "outcome": {"detected": False, "detected_count": 0, "status": None}, "events": []})
    rows = dme._switching_rows((str(path), False, False))  # noqa: SLF001
    assert rows and all(r.get("undetected") for r in rows)
    dme._print_switching(rows, False)  # noqa: SLF001
    assert "never detected" in capsys.readouterr().out


# ── suggestion_loop_eval relabel (r38 4910250975, 1444) ──────────────────────


@pytest.mark.timeout(10)
def test_a_nan_reading_leaves_the_hand_end_as_stored() -> None:
    """A legacy trace with a "nan" watt value: neither below nor at Stop, so the
    activity scan never advanced and the relabel run hung."""
    from tests.test_suggestion_loop_eval import _hand_end, loop  # noqa: PLC0415

    c = _hand_end(6, "n")
    c["power_data"][31][1] = float("nan")
    out, n = loop.relabel_hand_ends([c], 2.0, 180.0, "quiet")
    assert n == 0 and out[0] is c


def test_a_restart_gap_inside_a_pulse_is_taken_off_quiet_once() -> None:
    """Quiet from 301 s, a pulse 401-420 s, HA down 404-409 s inside it, the press
    at 500 s: the live Finish counts 199 - 19 = 180 s (the gap is inside the
    pulse), over a 178 s Off Delay; the arm took both off (175 s) and refused."""
    from tests.test_suggestion_loop_eval import loop  # noqa: PLC0415

    pts = [[float(t), 1000.0] for t in range(0, 301, 30)]
    pts += [[301.0, 0.5], [350.0, 0.5], [401.0, 100.0], [403.0, 100.0],
            [410.0, 100.0], [420.0, 0.5], [460.0, 0.5], [500.0, 0.5]]
    c = {"id": "u", "status": "completed", "termination_reason": "user",
         "start_time": "2026-05-01T08:00:00+00:00", "end_time": "2026-05-01T08:08:20+00:00",
         "duration": 500.0, "power_data": pts, "energy_wh": 99.0,
         "restart_gaps": [{"start_ts": "2026-05-01T08:06:44+00:00",
                           "end_ts": "2026-05-01T08:06:49+00:00", "gap_seconds": 5.0}]}
    out, n = loop.relabel_hand_ends([c], 2.0, 178.0, "quiet", "dryer", pulse_max_w=400.0)
    assert n == 1 and out[0]["termination_reason"] == "user_finish"
    # Just under the Off Delay with the gap outside the pulse: still refused.
    c2 = {**c, "id": "u2", "restart_gaps": [{"start_ts": "2026-05-01T08:07:20+00:00",
                                             "end_ts": "2026-05-01T08:07:25+00:00",
                                             "gap_seconds": 5.0}]}
    assert loop.relabel_hand_ends([c2], 2.0, 178.0, "quiet", "dryer", pulse_max_w=400.0)[1] == 0


def test_a_history_batch_replays_and_omits_from_one_capped_list() -> None:
    """r38 playground: [missing, A, B] with a batch of 2 replayed A and B but
    reported omissions from [missing, A]: two rows and one omitted id."""
    from types import SimpleNamespace  # noqa: PLC0415
    from unittest.mock import patch  # noqa: PLC0415

    from custom_components.ha_washdata import playground  # noqa: PLC0415

    store = SimpleNamespace(get_past_cycles=lambda: [{"id": "A"}, {"id": "B"}])
    seen: list[list[str]] = []

    def _rows(_store, selected, *_a, **_k):  # noqa: ANN001
        seen.append([c["id"] for c in selected])
        return [{"cycle_id": c["id"]} for c in selected]

    with patch.object(playground, "_run_rows", _rows), patch.object(
        playground, "finalize_history", lambda rows, _b, _o, omitted: (rows, omitted)
    ):
        rows, omitted = playground.run_playground_history(
            store, ["missing", "A", "B"], None, None, None, None, 2)
    assert seen == [["A"]]
    assert [r["cycle_id"] for r in rows] == ["A"] and omitted == ["missing"]


def test_more_tails_than_members_is_no_pulse_habit() -> None:
    """r38 progress: an import's ``n: 2, tails5: 3, pulsed: 3`` claimed three
    pulsed tails from two members; the sparse-plug gate then waited for pulses
    the device was never shown to make. Its heater-relative half still counts."""
    from custom_components.ha_washdata.progress import anticrease_tail_evidence  # noqa: PLC0415
    from tests.test_pr558_review_r34 import _TailStore  # noqa: PLC0415

    bad = _TailStore({"A": {"tails5": 3, "pulsed": 3, "n": 2,
                            "hr_with_tail": 2, "hr_median_s": 300.0}})
    assert anticrease_tail_evidence(bad, "washing_machine") == (False, True)
    ok = _TailStore({"A": {"tails5": 2, "pulsed": 2, "n": 2,
                           "hr_with_tail": 2, "hr_median_s": 300.0}})
    assert anticrease_tail_evidence(ok, "washing_machine") == (True, True)


# ── A7: a finished user pause is not anti-crease rest (r33 4903799042) ───────


@pytest.mark.parametrize("paused", [True, False])
def test_a_finished_user_pause_is_not_rest_in_the_anticrease_window(paused: bool) -> None:
    """A matched dryer past its expected length still cools down at 120 W. The user
    pauses it (0 W reports 200 s and 80 s before the next report), and the first
    120 W report after Resume finalised into anti-wrinkle: the window read the
    paused time as rest. Measured on the corpus (end_gate_eval --user-pause): fewer
    early ends, no new split. Without a pause the cool-down holds the same way."""
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        STATE_ANTI_WRINKLE, STATE_ENDING, STATE_PAUSED, STATE_RUNNING,
    )
    from custom_components.ha_washdata.cycle_detector import (  # noqa: PLC0415
        CycleDetector, CycleDetectorConfig, MatchContext,
    )

    base = T753
    states: list[str] = []
    cfg = CycleDetectorConfig(
        min_power=5.0, off_delay=600, device_type="dryer", stop_threshold_w=5.0,
        start_threshold_w=5.0, anti_wrinkle_enabled=True, anti_wrinkle_max_power=400.0,
        anti_wrinkle_max_duration=60.0, min_off_gap=900,
    )
    det = CycleDetector(config=cfg, on_state_change=lambda _o, n: states.append(n),
                        on_cycle_end=lambda _c: None)
    open_states = (STATE_RUNNING, STATE_PAUSED, STATE_ENDING)

    def feed(t: float, w: float) -> None:
        ts = base + timedelta(seconds=t)
        det.process_reading(w, ts)
        if det.state in open_states:
            det.update_match(MatchContext(profile_name="Cotton dry", confidence=0.8,
                                          expected_duration=3000.0))

    t = 0.0
    while t < 3400.0:
        feed(t, 2000.0 if t < 2900.0 else 120.0)
        t += 30.0
    if paused:
        det.set_user_paused(True, base + timedelta(seconds=3400.0))
        det.set_verified_pause(True)
        feed(3400.0, 0.0)
        feed(3520.0, 0.0)
        det.set_user_paused(False, base + timedelta(seconds=3600.0))
        det.set_verified_pause(False)
    else:
        for s in range(3400, 3600, 30):
            feed(float(s), 120.0)
    feed(3600.0, 120.0)
    assert STATE_ANTI_WRINKLE not in states
    assert det.state in open_states


# ── profile_store golden template vs a Cancel (r38 11964) ─────────────────────


def _trace(level: float) -> list[list[float]]:
    return [[float(t), level + (5.0 if t % 120 == 0 else 0.0)] for t in range(0, 1800, 30)]


async def test_a_cancel_pointer_falls_back_to_the_golden_run(store) -> None:  # noqa: F811
    """A legacy completed Cancel pinned golden became the saved sample (nearest the
    average); the snapshot dropped it but fell back to the first completed run,
    a non-golden one, while the golden pin kept the envelope off."""
    golden = {"golden": True}
    store._data.setdefault("profiles", {})["Eco"] = {
        "avg_duration": 1790.0, "sample_cycle_id": "cx"}
    store._data["past_cycles"] = [
        {"id": "n1", "profile_name": "Eco", "status": "completed", "duration": 1500.0,
         "start_time": "2026-12-01T10:00:00+00:00", "power_data": _trace(100.0)},
        {"id": "g1", "profile_name": "Eco", "status": "completed", "duration": 1500.0,
         "start_time": "2026-12-02T10:00:00+00:00", "power_data": _trace(300.0),
         "ml_review": dict(golden)},
        {"id": "cx", "profile_name": "Eco", "status": "completed", "duration": 1790.0,
         "termination_reason": "user_cancel", "start_time": "2026-12-03T10:00:00+00:00",
         "power_data": _trace(900.0), "ml_review": dict(golden)},
    ]
    assert store._select_reference_cycle_id("Eco", 1790.0) == "g1"  # noqa: SLF001
    snaps = [s for s in store.build_match_snapshots(30.0) if s["name"] == "Eco"]
    assert snaps and 250.0 < sum(snaps[0]["sample_power"]) / len(snaps[0]["sample_power"]) < 350.0


# ── profile_store settings history: two failed saves (r38 4058) ───────────────


async def test_two_overlapping_failed_settings_saves_keep_every_saved_row(store) -> None:  # noqa: F811
    """An option edit and a count correction overlap and both saves fail, in that
    order: each cap had evicted an old row, and the rollbacks left 49 of 50."""
    import asyncio  # noqa: PLC0415
    from unittest.mock import patch  # noqa: PLC0415

    rows = [{"key": f"k{i}", "old": 0, "new": i, "timestamp": f"2026-12-01T10:{i:02d}:00+00:00"}
            for i in range(store.SETTINGS_CHANGELOG_MAX)]
    store._data["settings_changelog"] = list(rows)
    gates = {"a": asyncio.Event(), "b": asyncio.Event()}
    order: list[str] = []

    async def save():
        name = "a" if not order else "b"
        order.append(name)
        await gates[name].wait()
        raise OSError("disk")

    with patch.object(store, "async_save", save):
        ta = asyncio.ensure_future(store.async_record_settings_changes(
            [{"key": "edit", "old": 1, "new": 2, "timestamp": "2026-12-02T10:00:00+00:00"}]))
        await asyncio.sleep(0)
        tb = asyncio.ensure_future(store.async_record_settings_changes(
            [{"key": "count", "old": 1, "new": 2, "timestamp": "2026-12-02T10:01:00+00:00"}]))
        await asyncio.sleep(0)
        gates["a"].set()
        with pytest.raises(OSError):
            await ta
        gates["b"].set()
        with pytest.raises(OSError):
            await tb
    assert sorted(r["key"] for r in store._data["settings_changelog"]) == sorted(
        r["key"] for r in rows)


def test_diagnostics_keep_the_settings_writer() -> None:
    """r38 diagnostics: a recorded Stop change exported its value and time but not
    its writer: every field named ``source`` was masked. A known writer code in a
    settings record survives; any other ``source`` stays masked."""
    from custom_components.ha_washdata.diagnostics import _redact  # noqa: PLC0415

    row = {"key": "stop_threshold_w", "old": 2, "new": 3, "source": "apply_suggestions",
           "timestamp": "2026-12-01T10:00:00+00:00"}
    entry = {"source": "user", "timestamp": "2026-12-01T10:00:00+00:00", "value": 3}
    out = _redact({"settings_changelog": [row], "settings_sources": {"stop_threshold_w": entry},
                   "meta": {"source": "recorder"}, "other": {"source": "user"}})
    assert out["settings_changelog"][0]["source"] == "apply_suggestions"
    assert out["settings_sources"]["stop_threshold_w"]["source"] == "user"
    assert out["meta"]["source"] == "**REDACTED**"
    assert out["other"]["source"] == "**REDACTED**"
    odd = _redact([{**row, "source": "my_house_script"}])
    assert odd[0]["source"] == "**REDACTED**"
    # The value of a sensitive setting stays masked whatever its writer.
    sens = _redact([{"key": "power_sensor", "old": "sensor.a", "new": "sensor.b", "source": "user"}])
    assert sens[0]["new"] == "**REDACTED**" and sens[0]["source"] == "user"


async def test_a_merge_moves_the_selected_runs_review_onto_its_id(mock_hass) -> None:  # noqa: F811
    """r38 profile_store: Merge with the file's reviews, two file runs at one start
    (300 and 300.0 s), only the first ticked. It takes the id the unticked twin
    carried; the twin's request blocked the move and stayed on the imported row,
    so answering it labelled the run with the wrong review."""
    from tests.test_import_selective import _cyc, _payload, store as _fixture  # noqa: PLC0415

    start = "2026-06-01T00:00:00+00:00"
    probe_store = _fixture.__wrapped__(mock_hass)
    await probe_store.async_import_data_selective(
        _payload(past=[{**_cyc("probe", "Eco", 900, dur=300.0), "start_time": start}]),
        selection={"categories": ["real_cycles"]}, mode="replace",
        cycle_destination="real_history", local_device_type="washing_machine")
    taken = probe_store._data["past_cycles"][0]["id"]  # noqa: SLF001
    st = _fixture.__wrapped__(mock_hass)
    first = {**_cyc("legacy_first", "Eco", 900, dur=300), "start_time": start}
    second = {**_cyc(taken, "Eco", 900, dur=300.0), "start_time": start}
    pending = {
        "legacy_first": {"cycle_id": "legacy_first", "detected_profile": "First"},
        taken: {"cycle_id": taken, "detected_profile": "Second"},
    }
    await st.async_import_data_selective(
        _payload(past=[first, second], extra={"pending_feedback": pending}),
        selection={"categories": ["real_cycles", "feedback"], "real_cycle_ids": ["legacy_first"]},
        mode="merge", cycle_destination="real_history", local_device_type="washing_machine")
    assert [c["id"] for c in st._data["past_cycles"]] == [taken]  # noqa: SLF001
    req = (st._data.get("pending_feedback") or {}).get(taken)  # noqa: SLF001
    assert req == {"cycle_id": taken, "detected_profile": "First"}


def _row_trace():
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import end_gate_row_trace as rt  # noqa: PLC0415

    return rt


@pytest.mark.parametrize("flag", [["--events", "-1"], ["--cadence", "0"], ["--cadence", ""]])
def test_the_row_trace_rejects_a_bad_limit_or_cadence_at_parse(flag) -> None:
    """r38 end_gate_row_trace: ``--events -1`` printed all but the first event and
    ``--cadence 0`` stopped with a traceback after the replay set up (an empty one
    ran the dense default). Both now exit 2 through argparse."""
    with pytest.raises(SystemExit) as exc:
        _row_trace()._parse(["x", "y", *flag])  # noqa: SLF001
    assert exc.value.code == 2


def test_events_zero_prints_no_events() -> None:
    """r38 end_gate_row_trace: ``shown[-0:]`` is the whole list."""
    rt = _row_trace()
    assert rt._last(list(range(5)), 0) == []  # noqa: SLF001
    assert rt._last(list(range(5)), 2) == [3, 4]  # noqa: SLF001


@pytest.mark.parametrize("stored", [float("inf"), "inf", float("nan")])
def test_a_non_finite_stored_length_is_missing_not_a_short_piece(monkeypatch, stored) -> None:
    """r38 closed_loop_eval: an infinite stored duration made every kept piece
    "another length" (LIVE_SHORT); NaN skipped the trace-span stand-in. Both now
    read as missing, so the trace's span decides."""
    import sys  # noqa: PLC0415
    import types  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import closed_loop_eval as cl  # noqa: PLC0415

    from custom_components.ha_washdata import playground  # noqa: PLC0415

    mgr = types.SimpleNamespace(
        config_entry=types.SimpleNamespace(data={}, options={}),
        detector=types.SimpleNamespace(config=None),
    )
    out = {"outcome": {"detected": True, "final_duration_s": 3600.0,
                       "matched_profile": "A", "expected_s": 3600.0}}
    monkeypatch.setattr(playground, "simulate_cycle_detail", lambda *_a, **_k: out)
    monkeypatch.setattr(cl, "_trace_span_s", lambda _c: 3600.0)
    assert cl._live_end(None, mgr, {"duration": stored}) == ("A", 3600.0)  # noqa: SLF001
    monkeypatch.setattr(cl, "_trace_span_s", lambda _c: 1200.0)
    assert cl._live_end(None, mgr, {"duration": stored}) == cl.LIVE_SHORT  # noqa: SLF001


@pytest.mark.parametrize("cadence", ["dense", "silent", "keepalive"])
def test_the_standby_head_keeps_its_synthetic_markers(cadence) -> None:
    """r38 end_gate_eval: with a dense or silent standby tail, a watchdog 0 W row in
    the kept head lost its marker, so a later ``--cadence`` pass read it as a plug
    report. The head's markers stay in every mode; a source without the list keeps
    the old dense/silent footing (provenance unknown)."""
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import end_gate_eval as eg  # noqa: PLC0415

    pts = [(0.0, 100.0), (30.0, 0.0), (120.0, 100.0), (600.0, 100.0), (660.0, 0.0)]
    cycle = {"power_data": [[t, p] for t, p in pts], "synthetic_offsets": [30.0]}
    out, _t0, _t1 = eg._with_standby_tail(  # noqa: SLF001
        cycle, pts, 5.0, 1.0, 10.0, cadence, False, lambda _a, _b: [], "washing_machine",
    )
    assert 30.0 in out["synthetic_offsets"]
    bare = {"power_data": [[t, p] for t, p in pts]}
    out, _t0, _t1 = eg._with_standby_tail(  # noqa: SLF001
        bare, pts, 5.0, 1.0, 10.0, cadence, False, lambda _a, _b: [], "washing_machine",
    )
    assert ("synthetic_offsets" in out) == (cadence == "keepalive")


def test_the_unmatched_arm_counts_a_reading_at_stop_as_work() -> None:
    """r38 suggestion_loop_eval: the matched arm counts readings at Stop as work
    (``>=``, as the work end does), the unmatched arm did not (``>``), so a trace
    working at Stop was measured in one arm and skipped in the other."""
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "devtools"))
    import suggestion_loop_eval as loop  # noqa: PLC0415

    pts = [(float(t), 2.0) for t in range(0, 1200, 30)] + [(1300.0, 1.0)]
    assert loop._unmatched_span(pts, 2.0) == (0.0, 1170.0)  # noqa: SLF001
    assert loop._unmatched_span([(t, 1.9) for t, _p in pts], 2.0) is None  # noqa: SLF001


def test_the_relabel_gate_refuses_an_arm_that_did_not_relabel() -> None:
    """r38 suggestion_loop_eval: the same baseline JSON as both arguments passed
    the gate, though neither run relabelled. The report records the mode and the
    arm must have run ``quiet`` or ``all``; a zero count is still a valid arm."""
    from tests.test_pr558_review_r36 import _relabel_run, _sle  # noqa: PLC0415

    loop = _sle()
    base = {**_relabel_run(loop.OWNER_START_THRESHOLD, 5.0, 3.0), "relabel": None}
    bad = loop.compare_relabel([base], [base])
    assert bad == ["d: the arm result did not run --relabel-hand-ends (mode None); re-run it"]
    old = {k: v for k, v in base.items() if k != "relabel"}
    assert loop.compare_relabel([base], [old])
    arm = {**base, "relabel": "quiet", "relabelled": 0}
    assert loop.compare_relabel([base], [arm]) == []


async def test_a_sidebar_choice_the_disk_refused_stays_on_the_form(hass, setup_washdata_entry) -> None:
    """r38 config_flow: unticked the sidebar and the write did not reach the disk.
    The error form showed the old choice, so submitting it again changed nothing.
    The submitted choice and its baseline stay; a choice that reached the disk but
    failed to apply keeps the saved-choice retry."""
    from unittest.mock import patch  # noqa: PLC0415

    from homeassistant.const import CONF_NAME  # noqa: PLC0415
    from homeassistant.data_entry_flow import FlowResultType  # noqa: PLC0415

    from custom_components.ha_washdata import ws_api  # noqa: PLC0415
    from custom_components.ha_washdata.const import (  # noqa: PLC0415
        CONF_DEVICE_TYPE, CONF_MIN_POWER, CONF_POWER_SENSOR,
    )

    entry = await setup_washdata_entry(options={CONF_MIN_POWER: 4.0})
    res = await hass.config_entries.options.async_init(entry.entry_id)
    shown = {str(k): k.default() for k in res["data_schema"].schema}["show_in_sidebar"]
    form = {CONF_NAME: "Washer", CONF_DEVICE_TYPE: "washing_machine",
            CONF_POWER_SENSOR: "sensor.washer_power", CONF_MIN_POWER: 5.0,
            "show_in_sidebar": not shown}

    async def refused(_hass, _shown, **_k):
        return False

    with patch.object(ws_api, "async_set_panel_in_sidebar", refused):
        res = await hass.config_entries.options.async_configure(res["flow_id"], form)
    assert res["errors"] == {"base": "unknown"}
    defaults = {str(k): k.default() for k in res["data_schema"].schema}
    assert defaults["show_in_sidebar"] is (not shown)
    res = await hass.config_entries.options.async_configure(res["flow_id"], defaults)
    assert res["type"] == FlowResultType.CREATE_ENTRY
    assert ws_api.panel_in_sidebar(hass) is (not shown)

    # Saved but not applied: the form shows the saved choice, as before.
    res = await hass.config_entries.options.async_init(entry.entry_id)

    async def saved_not_applied(h, s, **_k):
        # Saved: published, as the real setter does before it applies (r40).
        ws_api._panel_data(h).setdefault("panel", {})["show_in_sidebar"] = s  # noqa: SLF001
        h.data[ws_api._SIDEBAR_APPLY_PENDING_KEY] = True  # noqa: SLF001
        return False

    with patch.object(ws_api, "async_set_panel_in_sidebar", saved_not_applied):
        res = await hass.config_entries.options.async_configure(
            res["flow_id"], {**form, "show_in_sidebar": shown})
    assert res["errors"] == {"base": "unknown"}
    defaults = {str(k): k.default() for k in res["data_schema"].schema}
    assert defaults["show_in_sidebar"] is ws_api.panel_in_sidebar(hass)


def test_an_event_payload_shaped_like_a_press_is_not_one() -> None:
    """r38 button: an automation watching Finish fires an event whose
    ``event_data`` looks like a press; the reference scan counted it and Repairs
    named an automation that never presses the button. A press in ``choose`` counts."""
    from custom_components.ha_washdata.button import _presses  # noqa: PLC0415

    ids = {"button.washer_finish"}
    press = {"action": "button.press", "target": {"entity_id": "button.washer_finish"}}
    watcher = {
        "triggers": [{"trigger": "state", "entity_id": "button.washer_finish"}],
        "actions": [{"event": "x", "event_data": press}],
    }
    assert _presses(watcher, ids) is False
    assert _presses({"triggers": [press], "conditions": [press], "variables": press}, ids) is False
    nested = {"actions": [{"choose": [{"conditions": [], "sequence": [press]}]}]}
    assert _presses(nested, ids) is True


@pytest.mark.parametrize("marker, predates", [
    ([3, 17], False), ((3, 18), False), ([3, 17.0], False), ([4, 0], False),
    ([3, 17.5], True), (["3", "17"], True), ([True, 17], True), ([3, 16], True),
])
def test_a_fractional_options_version_takes_the_legacy_path(marker, predates) -> None:
    """r38 __init__: ``[3, 17.5]`` truncated to 3.17, so an import that would fold
    the old reminder rule took the modern path and left it off."""
    from custom_components.ha_washdata import options_predate_unload_switch  # noqa: PLC0415

    assert options_predate_unload_switch(marker) is predates


def test_a_split_relative_box_path_after_a_dot_sh_directory_reads_busy(tmp_path, monkeypatch) -> None:
    """r38 verify: without /proc, ``bash 'wash.sh checkout/devtools/testbox/smoke.sh'``
    started from the checkout's parent is not on disk from the verifier's directory,
    and the ``.sh`` guess took ``wash.sh`` as the whole operand: the box stage could
    reset an active box. A fragment ending in devtools/testbox/ is read as the split
    path (busy); a driver script given a box script stays apart."""
    from tests.test_pr558_deferred_batch import _verify  # noqa: PLC0415

    verify = _verify()
    monkeypatch.chdir(tmp_path)
    argv = verify._ps_argv("bash wash.sh checkout/devtools/testbox/smoke.sh --reuse")  # noqa: SLF001
    assert argv == ["bash", "wash.sh checkout/devtools/testbox/smoke.sh", "--reuse"]
    assert verify._box_script_of(argv) == "smoke.sh"  # noqa: SLF001
    driver = verify._ps_argv("bash /tmp/driver.sh ./check_finish_cancel.sh")  # noqa: SLF001
    assert verify._box_script_of(driver) is None  # noqa: SLF001


async def test_cancel_clears_the_start_card_on_a_start_only_phone(hass, freezer) -> None:
    """r38 manager: phone A gets Start cards but no Live Progress. Cancel files the
    run interrupted, so no finished card replaces the start card, and the clear
    went to the live list only: "cycle started" stayed on phone A."""
    from tests.real_manager import boot, feed, make_entry  # noqa: PLC0415

    calls: list[tuple[str, dict]] = []

    def _svc(name):
        async def _h(call):
            calls.append((name, dict(call.data)))
        return _h

    for name in ("mobile_app_a", "mobile_app_phone"):
        hass.services.async_register("notify", name, _svc(name))
    entry = make_entry(hass, {
        "notify_start_services": ["notify.mobile_app_a"],
        "notify_finish_services": ["notify.mobile_app_phone"],
        "notify_live_services": [],
    })
    mgr = await boot(hass, entry)
    lifecycle = mgr._lifecycle_tag  # noqa: SLF001
    await feed(hass, freezer, 500, 300)
    assert any(n == "mobile_app_a" and (d.get("data") or {}).get("tag") == lifecycle
               and d.get("message") != "clear_notification" for n, d in calls), calls
    calls.clear()
    assert await mgr.async_cancel_cycle()
    await hass.async_block_till_done()
    assert mgr.profile_store.get_past_cycles()[-1]["status"] == "interrupted"
    assert ("mobile_app_a", {"message": "clear_notification", "data": {"tag": lifecycle}}) in [
        (n, {"message": d.get("message"), "data": {"tag": (d.get("data") or {}).get("tag")}})
        for n, d in calls
    ], calls
    await mgr.async_shutdown()


def test_the_manager_reads_its_fallback_text_from_the_english_catalogue(tmp_path) -> None:
    """r38 manager: the recording warning, unload actions and timer texts kept an
    English copy in Python (UI_STRING_FALLBACKS and inline defaults). The fallback
    is now the shipped English catalogue, read once; no copy stays in the code."""
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from custom_components.ha_washdata import manager as mgr  # noqa: PLC0415

    root = Path(mgr.__file__).parent
    errors = json.loads((root / "translations" / "en.json").read_text(encoding="utf-8"))
    errors = errors["options"]["error"]
    loaded = mgr._english_ui_strings()  # noqa: SLF001 - what setup loads off the loop
    assert set(loaded) == set(mgr._UI_STRING_KEYS)  # noqa: SLF001
    import ast  # noqa: PLC0415

    tree = ast.parse((root / "manager.py").read_text(encoding="utf-8"))
    docs = {
        id(node.body[0].value) for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and node.body and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    literals = {
        n.value for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
    }
    for key in mgr._UI_STRING_KEYS:  # noqa: SLF001
        assert loaded[key] == errors[key]
        # "running" / "idle" are also state values in the code.
        if not key.startswith("recording_activity_"):
            assert errors[key] not in literals, key
    # An unreadable catalogue never raises: the key stands in.
    broken = tmp_path / "en.json"
    broken.write_text("{", encoding="utf-8")
    table = mgr._english_ui_strings(broken)  # noqa: SLF001
    assert table["unload_done_action_title"] == "unload_done_action_title"


async def test_has_sidebar_override_removal_is_saved_before_success(hass, monkeypatch) -> None:
    """r38 frontend: dropping HA's own sidebar hide was a delayed save, so a crash
    in that window brought the hide back after WashData reported the change
    applied, and resubmitting the same choice did not retry. The removal is saved
    and read back first; a refused write leaves the change pending, and the retry
    writes it. HA's other panel settings stay."""
    from unittest.mock import MagicMock, patch  # noqa: PLC0415

    from homeassistant.components import frontend as ha_frontend  # noqa: PLC0415
    from homeassistant.exceptions import HomeAssistantError  # noqa: PLC0415
    from homeassistant.helpers.storage import Store  # noqa: PLC0415

    from custom_components.ha_washdata import frontend as wd_frontend  # noqa: PLC0415
    from custom_components.ha_washdata import ws_api  # noqa: PLC0415

    monkeypatch.setattr(ha_frontend, "DATA_PANELS_CONFIG", "t_panels_config", raising=False)
    monkeypatch.setattr(ha_frontend, "DATA_PANELS_STORE", "t_panels_store", raising=False)
    monkeypatch.setattr(ha_frontend, "async_register_built_in_panel", MagicMock())
    store = Store(hass, 1, "t_frontend_panels")
    saved = {wd_frontend.PANEL_URL_PATH: {"show_in_sidebar": False, "title": "Laundry"}}
    await store.async_save(saved)
    hass.data["t_panels_config"] = {k: dict(v) for k, v in saved.items()}
    hass.data["t_panels_store"] = store
    hass.data[wd_frontend.PANEL_REGISTERED_KEY] = True
    hass.data[wd_frontend.PANEL_KWARGS_KEY] = {"component_name": "custom"}
    await ws_api.async_load_panel_config(hass)

    class WriteError(HomeAssistantError):
        pass

    with patch("homeassistant.helpers.storage.WriteError", WriteError), patch.object(
        store, "_async_write_data", side_effect=WriteError("disk full")
    ):
        assert not await ws_api.async_set_panel_in_sidebar(hass, True)
    assert ws_api.sidebar_apply_pending(hass)
    assert await ws_api.async_set_panel_in_sidebar(hass, True, retry=True)
    assert not ws_api.sidebar_apply_pending(hass)
    on_disk = await Store(hass, 1, "t_frontend_panels").async_load()
    assert on_disk == {wd_frontend.PANEL_URL_PATH: {"title": "Laundry"}}


@pytest.mark.parametrize("bad", [float("nan"), "NaN", float("inf"), "-inf"])
def test_a_phase_with_a_non_finite_bound_is_dropped(bad) -> None:
    """r38 store_client: ``float()`` took "NaN", so the phase was kept and the
    profile create failed the store's bound check."""
    from custom_components.ha_washdata.store_client import store_phase  # noqa: PLC0415

    assert store_phase({"name": "Wash", "start": bad, "end": 0.5}) is None
    assert store_phase({"name": "Wash", "start": 0.1, "end": bad}) is None
    assert store_phase({"name": "Wash", "start": 0.1, "end": 0.5}) == {
        "name": "Wash", "start": 0.1, "end": 0.5}


def test_a_retired_correction_entry_does_not_hide_a_pumps_off_delay() -> None:
    """r38 learning: a stored ``min_power`` entry with a correction owner (retired,
    item 720) counted as a pending correction, so the purge deleted the pump's
    valid Off Delay with it. A live correction still holds Off Delay back."""
    from custom_components.ha_washdata import suggestion_engine as se  # noqa: PLC0415

    off = {"value": 120, "owner": se.OWNER_OPERATIONAL}
    stale = {"min_power": {"value": 3.0, "owner": se.OWNER_STANDBY_FLOOR}, "off_delay": off}
    assert se.is_live_suggestion("off_delay", off, stale, "pump") is True
    live = {"stop_threshold_w": {"value": 3.0, "owner": se.OWNER_STANDBY_FLOOR}, "off_delay": off}
    assert se.is_live_suggestion("off_delay", off, live, "pump") is False


def test_a_form_only_heading_alone_is_still_assigned() -> None:
    """r38 auto_assign_issues: an unlabelled API issue with only ``### Describe the
    Bug`` is kept by the close gate (a form-only heading) and gets its ``bug``
    label back, which does not run the assigner again: it stayed unassigned. A
    generic heading alone still is not assigned."""
    from tests.test_item_766_template_gates import _issue, _opened, _run  # noqa: PLC0415

    def assigned(issue) -> bool:
        out = _run("auto_assign_issues.yml", "assign", [issue], event="issues", payload=_opened(issue))
        return bool([w for w in out["writes"] if w["op"] == "addAssignees"])

    assert assigned(_issue(724, "### Describe the Bug\n\nIt splits.\n"))
    assert not assigned(_issue(725, "### Expected Behavior\n\nIt should not leak.\n"))
    assert not assigned(_issue(726, "## describe the bug\n\nIt splits.\n"))


def test_the_assigner_and_the_close_gate_share_the_form_headings() -> None:
    """r38: the assigner's form-only headings are the close gate's, so an issue the
    gate keeps on one is assigned."""
    import re  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    wf = Path(__file__).resolve().parent.parent / ".github" / "workflows"

    def headings(name: str) -> list[str]:
        text = (wf / name).read_text(encoding="utf-8")
        block = re.search(r"const FORM_HEADINGS = \[(.*?)\];", text, re.S).group(1)
        return re.findall(r"'([^']+)'", block)

    assert headings("auto_assign_issues.yml") == headings("issue_validator.yml")


def _harness_run(script: str, items: list[dict]) -> dict:
    import json  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    harness = Path(__file__).resolve().parent.parent / "devtools" / "workflow_script_harness.mjs"
    spec = {"script": script, "eventName": "schedule", "payload": {}, "owner": "o",
            "repo": "r", "now": "2026-12-10T00:00:00Z", "items": items}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(spec, fh)
    try:
        proc = subprocess.run(["node", str(harness), fh.name], capture_output=True,
                              text=True, timeout=60, check=False)
    finally:
        Path(fh.name).unlink(missing_ok=True)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_the_harness_reads_since_as_an_instant() -> None:
    """r38 workflow harness: ``since`` was compared as text, so an issue updated
    half a second before a ``.500Z`` cutoff was listed."""
    out = _harness_run(
        "const r = await github.rest.issues.listForRepo({ state: 'open', "
        "since: '2026-12-03T12:00:00.500Z' });"
        "core.setOutput('n', r.data.map(i => i.number).join(','));",
        [{"number": 1, "body": "", "updated_at": "2026-12-03T12:00:00Z"},
         {"number": 2, "body": "", "updated_at": "2026-12-03T12:00:01Z"}],
    )
    assert out["outputs"]["n"] == "2"


def test_deleting_a_comment_another_run_removed_is_a_404() -> None:
    """r38 workflow harness: a delete of a comment already gone succeeded in the
    stub, so dropping a workflow's 404 tolerance still passed. It is a 404 now,
    and the PR validator's cleanup tolerates it."""
    out = _harness_run(
        "try { await github.rest.issues.deleteComment({ owner: 'o', repo: 'r', comment_id: 999 }); "
        "core.setOutput('status', 'ok'); } catch (e) { core.setOutput('status', String(e.status)); }",
        [{"number": 1, "body": ""}],
    )
    assert out["outputs"]["status"] == "404"
    from tests.test_item_766_template_gates import TEMPLATE, _filled, _pr, _run  # noqa: PLC0415

    first = _run("validate_pr.yml", "check-completeness", [_pr(602, TEMPLATE)])
    notice = first["items"]["602"]["comments"][0]
    out = _run("validate_pr.yml", "check-completeness", [_pr(
        602, _filled(), labels=["needs description"], comments=[{"body": notice}],
        vanish_after_listing=True,
    )])
    assert out["failed"] is None
    assert out["items"]["602"]["comments"] == []


def test_the_harness_lists_comments_one_page_at_a_time() -> None:
    """r38 workflow harness: ``listComments`` returned every comment, so a workflow
    that dropped ``paginate`` for one call still saw a maintainer's comment 101 in
    the harness, though GitHub returns 100. A direct call is one page now."""
    comments = [{"body": f"c{i}"} for i in range(100)] + [
        {"body": "/fine", "user": {"login": "o", "type": "User"}, "author_association": "OWNER"}]
    out = _harness_run(
        "const one = await github.rest.issues.listComments({ owner: 'o', repo: 'r', issue_number: 1, per_page: 100 });"
        "const all = await github.paginate(github.rest.issues.listComments, { owner: 'o', repo: 'r', issue_number: 1, per_page: 100 });"
        "const dflt = await github.rest.issues.listComments({ owner: 'o', repo: 'r', issue_number: 1 });"
        "core.setOutput('n', [one.data.length, all.length, dflt.data.length].join(','));"
        "core.setOutput('owner', String(all.some(c => c.author_association === 'OWNER')));",
        [{"number": 1, "body": "", "comments": comments}],
    )
    assert out["outputs"] == {"n": "100,101,30", "owner": "true"}


# ── the box: the English fallbacks were read in the event loop (r38 M21) ──────


def test_importing_the_manager_opens_no_file() -> None:
    """The box: HA imported manager.py inside the event loop (a lazy import in
    setup), and the import read translations/en.json there: "Detected blocking
    call to read_text". The fallbacks load off the loop at setup instead."""
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    root = Path(__file__).resolve().parents[1]
    probe = (
        "import sys\n"
        "seen = []\n"
        "sys.addaudithook(lambda ev, a: seen.append(str(a[0])) if ev == 'open' else None)\n"
        "import custom_components.ha_washdata.manager\n"
        "print([p for p in seen if p.endswith('en.json')])\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], cwd=root, capture_output=True, text=True,
        check=True, timeout=60,
    ).stdout.strip().splitlines()[-1]
    assert out == "[]", out


async def test_setup_loads_the_english_fallbacks(hass, setup_washdata_entry) -> None:
    """The fallbacks the import no longer reads are there once an entry is set up."""
    from custom_components.ha_washdata import manager as mgr  # noqa: PLC0415

    mgr.UI_STRING_FALLBACKS.clear()
    await setup_washdata_entry()
    assert set(mgr.UI_STRING_FALLBACKS) == set(mgr._UI_STRING_KEYS)  # noqa: SLF001
