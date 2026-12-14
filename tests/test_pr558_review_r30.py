# WashData - Home Assistant integration for appliance cycle monitoring via smart plugs.
# Copyright (C) 2026 Lukas Bandura
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PR #558 review round 30 reproducers."""
from __future__ import annotations

import pytest

from custom_components.ha_washdata.const import TerminationReason
from tests.test_import_selective import mock_hass, store  # noqa: F401
from tests.test_store_bridge import bridge  # noqa: F401


async def test_a_single_share_cancelled_while_it_waits_for_the_client_lock_sends_nothing(
    bridge,  # noqa: F811
) -> None:
    """Another appliance's upload held the client lock; the single share's cancel only
    set a flag, and when the lock opened the recording was published anyway."""
    import asyncio

    from tests.test_item_746_store_share_marker import _setup

    br, _ps, (c1, _c2) = await _setup(bridge)
    flag: list[int] = []
    async with br._client.write_lock:  # noqa: SLF001
        job = asyncio.ensure_future(br.share_cycle(
            c1, "Jeans 30", "Bosch", "WAT28660", "washer", should_cancel=lambda: bool(flag),
        ))
        for _ in range(5):
            await asyncio.sleep(0)
        assert not job.done()
        flag.append(1)
        res = await asyncio.wait_for(job, 3)
    assert res.get("cancelled") is True
    assert br._client.uploads == 0  # noqa: SLF001


def test_an_imported_cancel_kept_completed_is_not_the_last_finished_run(store) -> None:  # noqa: F811
    store._data["past_cycles"] = [
        {"id": "a", "status": "completed", "start_time": "2026-12-01T10:00:00+00:00", "duration": 3600},
        {"id": "b", "status": "completed", "termination_reason": TerminationReason.USER_CANCEL,
         "start_time": "2026-12-02T10:00:00+00:00", "duration": 600},
    ]
    assert store.last_finished_cycle()["id"] == "a"


async def test_deleting_or_creating_a_programme_moves_the_label_generation(store) -> None:  # noqa: F811
    """Delete and recreate during Apply's check left the correction token equal."""
    g0 = store.label_generation
    await store.create_profile_standalone("Eco", avg_duration=3600.0)
    g1 = store.label_generation
    await store.delete_profile("Eco")
    assert g0 < g1 < store.label_generation


async def test_a_reference_imported_without_a_duration_seeds_a_run_derived_length(
    store,  # noqa: F811
) -> None:
    """The insert seeded the new programme's length from the 7200 s trace, but with
    no ``duration`` on the record it was left looking entered by hand."""
    from tests.test_import_selective import _payload, _trace

    ref = {"id": "r1", "profile_name": "Eco", "status": "completed",
           "start_time": "2023-01-01T10:00:00+00:00", "power_data": _trace(900, dur=7200)}
    await store.async_import_data_selective(
        _payload(refs=[ref]), selection={"categories": ["reference_cycles"]},
        local_device_type="washing_machine",
    )
    prof = store._data["profiles"]["Eco"]
    assert prof.get("avg_duration", 0) > 0
    assert prof.get("duration_from_run") is True


async def test_a_cancel_kept_completed_does_not_become_a_reference(store) -> None:  # noqa: F811
    """A same-device export can keep ``completed`` beside ``user_cancel``: imported into
    references it was stored as a completed run and shaped the envelope."""
    from tests.test_import_selective import _cyc, _payload

    cancel = {**_cyc("p1", "Eco", 900), "termination_reason": TerminationReason.USER_CANCEL}
    run = _cyc("p2", "Eco", 900)
    run["start_time"] = "2023-01-02T10:00:00+00:00"
    await store.async_import_data_selective(
        _payload(past=[cancel, run]), selection={"categories": ["real_cycles"]},
        cycle_destination="reference", local_device_type="washing_machine",
    )
    imported = [(c.get("meta") or {}).get("imported_from") or c.get("store_cycle_id")
                for c in store.get_reference_cycles()]
    assert len(store.get_reference_cycles()) == 1, imported
    with pytest.raises(ValueError):
        await store.async_import_data_selective(
            _payload(past=[cancel]), selection={"categories": ["real_cycles"]}, mode="replace",
            cycle_destination="reference", local_device_type="washing_machine",
        )
    assert len(store.get_reference_cycles()) == 1, "a Cancel-only Replace keeps what is there"


def test_the_programme_median_judges_a_correction_by_the_trace_span(store) -> None:  # noqa: F811
    """A 1000 s run with ``manual_duration`` 2000 and a 200 s trace: the envelope
    rejects the correction against the span and learns 1000 s, the promotion median
    accepted it against the stored length and used 2000 s."""
    base = {"profile_name": "Eco", "status": "completed",
            "start_time": "2026-12-01T10:00:00+00:00"}
    store._data["past_cycles"] = [
        {**base, "id": "a", "duration": 1000.0, "manual_duration": 2000.0,
         "power_data": [[0.0, 500.0], [100.0, 500.0], [200.0, 0.0]]},
        {**base, "id": "b", "duration": 1000.0},
        # A summary-only row keeps the stored-length basis.
        {**base, "id": "c", "duration": 1000.0, "manual_duration": 1200.0},
    ]
    assert store.get_profile_median_duration("Eco", completed_only=True) == 1000.0


def test_a_named_pipe_at_the_installed_path_is_not_read(tmp_path) -> None:
    """``open()`` on a FIFO blocks until a writer appears: the catalogue job hung
    before the byte cap applied."""
    import os
    import threading

    from custom_components.ha_washdata import blueprint_catalog
    from tests.test_item_545_blueprint_installed_version import META, PATH, V1

    target = tmp_path / PATH
    target.parent.mkdir(parents=True)
    os.mkfifo(target)
    out: list = []
    th = threading.Thread(target=lambda: out.append(blueprint_catalog.installed_state(
        str(tmp_path), blueprint_catalog.describe("good", V1, META))), daemon=True)
    th.start()
    th.join(3)
    if th.is_alive():  # unblock the reader so the test process can exit
        fd = os.open(target, os.O_WRONLY | os.O_NONBLOCK)
        os.close(fd)
        th.join(3)
        pytest.fail("installed_state blocked on a named pipe")
    assert out == [None]


@pytest.mark.asyncio
async def test_a_bundle_whose_only_item_could_not_reach_the_store_says_so() -> None:
    """The preflight passed, then the first item's lookup timed out: the bundle kept
    only the English error text, so the panel showed it instead of its connection
    message."""
    from tests.test_store_client import _client, _Session

    c = _client(_Session())

    async def _token(*_a, **_k):
        return "tok"

    async def _brand(*_a, **_k):
        return ("bosch", False)

    async def _skips(*_a, **_k):
        return set()

    async def _upload(*_a, **_k):
        c._refusal = {"error": "store_unreachable"}  # noqa: SLF001
        c._last_error = "could not reach the store"  # noqa: SLF001
        return {"id": None, "created": False}

    c.ensure_id_token = _token
    c._appliance_brand_id = _brand  # noqa: SLF001
    c._english_skips = _skips  # noqa: SLF001
    c.upload_reference_cycle = _upload
    res = await c.upload_device_bundle(
        "rt", "uid", None, {"applianceType": "washer", "brand": "Bosch", "model": "X"},
        [{"program": "Eco"}],
    )
    assert res.get("error") == "store_unreachable"
    assert res["cycle_ids"] == [] and res["ok"] is False


@pytest.mark.asyncio
async def test_a_counted_create_is_stamped_with_the_store_commit_time() -> None:
    """The overlay stamped the bump with the time HA got the reply: an index built
    between the commit and that reply already counted it, and the bump added it again."""
    from tests.test_store_client import _client, _Resp, _Session

    sess = _Session()
    sess.queue_post(_Resp(200, {"writeResults": [{}], "commitTime": "2026-12-12T10:00:00.250000Z"}))
    c = _client(sess)
    bump = c._counter_bump("devices/washer__bosch__wat", "cycleCount", "lastCycleId", "c1")  # noqa: SLF001
    ok, created = await c._commit_create_ex("tok", "cycles/c1", {"a": 1}, counters=[bump])  # noqa: SLF001
    assert ok and created
    rel = "devices/washer__bosch__wat"
    assert c._count_bumps[rel] == [("2026-12-12T10:00:00.250000Z", "cycleCount")]  # noqa: SLF001
    rows = {"washer__bosch__wat": {"cycleCount": 5}}
    c._with_count_bumps("devices", rows, "2026-12-12T10:00:01Z", set())  # noqa: SLF001
    assert rows["washer__bosch__wat"]["cycleCount"] == 5


async def test_stop_reminding_from_an_earlier_load_leaves_the_next_one_alone(
    hass, setup_washdata_entry, freezer,
) -> None:
    """"Stop reminding" had one id per device: a tap on load A's card dismissed load
    B's reminder (one held for someone's arrival never went out)."""
    from datetime import timedelta

    from custom_components.ha_washdata.const import CONF_NOTIFY_UNLOAD_REPEAT
    from tests.test_item_752_unloaded_action import _reminded, _tap

    _entry, manager, _ = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_UNLOAD_REPEAT: True}
    )
    old_stop = manager._unload_dismiss_action_id  # noqa: SLF001
    manager._clean_state_start = manager._clean_state_start + timedelta(hours=2)  # noqa: SLF001
    await _tap(hass, old_stop)
    assert manager._unload_nag_dismissed is False  # noqa: SLF001
    await _tap(hass, manager._unload_dismiss_action_id)  # noqa: SLF001
    assert manager._unload_nag_dismissed is True  # noqa: SLF001


async def test_action_labels_come_from_the_english_catalogue_when_the_language_fails(
    hass, setup_washdata_entry, monkeypatch,
) -> None:
    """A failed translation load left the labels to English copies kept in Python."""
    from homeassistant.helpers import translation

    from custom_components.ha_washdata.const import DOMAIN

    real = translation.async_get_translations

    async def _get(hass_, language, category, integrations=None, *a, **k):
        if category == "options" and integrations and DOMAIN in integrations:
            if language != "en":
                raise RuntimeError("catalogue unreadable")
            return {f"component.{DOMAIN}.options.error.unload_done_action_title": "Unloaded (catalogue)"}
        return await real(hass_, language, category, integrations, *a, **k)

    monkeypatch.setattr(translation, "async_get_translations", _get)
    hass.config.language = "de"
    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager._timer_ui_strings["unload_done_action_title"] == "Unloaded (catalogue)"  # noqa: SLF001


def test_the_last_resort_labels_match_strings_json() -> None:
    """The copies used only when no catalogue loads at all stay the catalogue's English."""
    import json
    from pathlib import Path

    from custom_components.ha_washdata import manager as mgr

    errors = json.loads(
        (Path(mgr.__file__).parent / "strings.json").read_text(encoding="utf-8")
    )["options"]["error"]
    table = mgr._english_ui_strings()  # noqa: SLF001 - what setup loads off the loop
    assert table
    for key, text in table.items():
        assert errors[key] == text, key


async def test_finish_while_the_ended_run_waits_for_its_label_reports_no_change(
    hass, setup_washdata_entry,
) -> None:
    """The detector ignores Finish while an ended run waits for its label, yet the
    command answered ok and the panel said "Cycle finished"."""
    from custom_components.ha_washdata.const import DOMAIN, STATE_INTERRUPTED

    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    manager = hass.data[DOMAIN][entry.entry_id]
    det = manager.detector
    det._state = STATE_INTERRUPTED  # noqa: SLF001
    det._end_label_pending = True  # noqa: SLF001
    assert await manager.async_terminate_cycle() is False
    det._end_label_pending = False  # noqa: SLF001
    det._state = "off"  # noqa: SLF001
    assert await manager.async_terminate_cycle() is False


async def test_phones_a_held_reminder_already_reached_survive_a_restart(
    hass, setup_washdata_entry, freezer,
) -> None:
    """An arrival delivered the held reminder to one phone; a restart before the
    resend lost that, and the resend reached that phone a second time."""
    from custom_components.ha_washdata.const import CONF_NOTIFY_UNLOAD_REPEAT
    from tests.test_item_752_unloaded_action import _reminded

    _entry, manager, _ = await _reminded(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_UNLOAD_REPEAT: True}
    )
    manager._held_reminder_resend = True  # noqa: SLF001
    manager._held_resend_reached = {"notify.mobile_app_ben"}  # noqa: SLF001
    record = manager._clean_state_record()  # noqa: SLF001
    manager._held_resend_reached = set()  # noqa: SLF001
    assert manager._apply_clean_record(record)  # noqa: SLF001
    assert manager._held_resend_reached == {"notify.mobile_app_ben"}  # noqa: SLF001


def _dense_phase_case():
    import math

    n = 2000
    tg = [float(i * 30) for i in range(n)]
    avg = [1500.0 + 400.0 * math.sin(i / 7.0) if 200 < i < 1800 else 120.0 for i in range(n)]
    pts = lambda ys: [[t, y] for t, y in zip(tg, ys)]  # noqa: E731
    env = {"time_grid": tg, "target_duration": tg[-1], "updated": "dense",
           "avg": pts(avg), "min": pts([a * 0.8 for a in avg]),
           "max": pts([a * 1.2 for a in avg]), "std": pts([10.0] * n)}
    # A plug reporting ten times a second: 601 readings in the 60 s window.
    trace = [(30000.0 + k / 10.0, 1500.0 + 300.0 * math.sin(k / 37.0)) for k in range(601)]
    return env, trace


def test_the_phase_scan_bounds_its_memory_on_a_dense_window() -> None:
    """2,000 candidates x 601 readings built ~29 MB of band matrices at once."""
    import tracemalloc
    from unittest.mock import MagicMock

    from custom_components.ha_washdata import progress as P

    env, trace = _dense_phase_case()
    store = MagicMock()
    store.get_envelope.return_value = env
    P.estimate_phase_progress(store, trace, 30060.0, "Dense")  # parse cached outside
    tracemalloc.start()
    try:
        P.estimate_phase_progress(store, trace, 30060.0, "Dense")
        _cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 12_000_000, peak


def test_the_blocked_phase_scan_gives_the_same_answer(monkeypatch) -> None:
    from unittest.mock import MagicMock

    from custom_components.ha_washdata import progress as P

    env, trace = _dense_phase_case()
    store = MagicMock()
    store.get_envelope.return_value = env
    blocked = P.estimate_phase_progress(store, trace, 30060.0, "Dense")
    monkeypatch.setattr(P, "_PHASE_SCAN_BLOCK_CELLS", 10**12, raising=False)
    whole = P.estimate_phase_progress(store, trace, 30060.0, "Dense")
    assert blocked is not None and blocked == whole


def test_a_late_label_does_not_put_an_older_cycles_cadence_over_a_newer_one() -> None:
    """A waited for its final label while B completed on the same sensor; A's
    promotion then replaced B's intervals in the cadence model."""
    from datetime import datetime, timedelta, timezone

    from tests.test_pr558_review_r11 import _learning

    lm = _learning()
    lm._power_sensor = lambda: "sensor.a"  # noqa: SLF001

    def _feed(start: datetime, gap: float, n: int) -> None:
        now = start
        for _ in range(n):
            lm.process_power_reading(0.5, now, now - timedelta(seconds=gap))
            now += timedelta(seconds=gap)

    t0 = datetime(2026, 9, 20, 10, 0, tzinfo=timezone.utc)
    _feed(t0, 5.0, 40)
    lm.close_cycle_cadence(
        {"status": "interrupted", "termination_reason": "timeout", "duration": 420.0},
        hold_key="a",
    )
    _feed(t0 + timedelta(hours=2), 2.0, 40)
    assert lm.close_cycle_cadence({"status": "completed", "termination_reason": "timeout"})
    newer = list(lm._sample_interval_model._samples)  # noqa: SLF001
    assert lm.commit_label_held_cadence("a") is False
    assert list(lm._sample_interval_model._samples) == newer  # noqa: SLF001


async def test_a_starting_cycle_has_its_own_cancel_token_kept_into_running(
    hass, setup_washdata_entry,
) -> None:
    """The token was minted only at running: two starts both read "", so a Cancel
    confirmed on the first dropped the second; one that reached running read as
    another cycle."""
    from custom_components.ha_washdata.const import (
        DOMAIN, STATE_OFF, STATE_RUNNING, STATE_STARTING,
    )

    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    manager = hass.data[DOMAIN][entry.entry_id]
    det = manager.detector

    def _to(old: str, new: str) -> None:
        det._state = new  # noqa: SLF001
        manager._on_state_change(old, new)  # noqa: SLF001

    _to(STATE_OFF, STATE_STARTING)
    first = manager.active_cycle_token
    assert first
    _to(STATE_STARTING, STATE_OFF)
    assert manager.active_cycle_token == ""
    _to(STATE_OFF, STATE_STARTING)
    second = manager.active_cycle_token
    assert second and second != first
    _to(STATE_STARTING, STATE_RUNNING)
    assert manager.active_cycle_token == second


async def test_finish_that_stops_a_recording_reports_it_did_something(
    hass, setup_washdata_entry,
) -> None:
    """The no-change answer must not swallow a Finish that stopped a recording
    (the detector is off while one runs)."""
    from custom_components.ha_washdata.const import DOMAIN

    entry = await setup_washdata_entry(power_sensor="sensor.washer_power")
    manager = hass.data[DOMAIN][entry.entry_id]
    await manager.async_start_recording()
    assert await manager.async_terminate_cycle() is True
    assert not manager.recorder.is_recording
