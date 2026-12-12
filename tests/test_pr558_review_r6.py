"""PR #558 review, round 6, each reproduced.

* Apply judged each selected correction key against a fresh proposal, but only
  the whole proposal had passed the split check: a cascade selected alone was
  written unjudged. The written subset is checked again (0.6.2's rule).
* The correction check took its job snapshot (``for_job``) inside the executor
  job, reading the config entry and states off the loop.
* An unload reminder held for presence or quiet hours lost its load: the Clean
  hold ran out at delay x 49 from the Clean start and the purge took the held
  reminder with it. Held now, at most a day; delivery restarts the clock, and
  each held repeat replaces the last instead of piling up for the arrival.
* Turning the reminder off left a held one to arrive later.
"""
from __future__ import annotations

import threading
from datetime import timedelta
from typing import Any

import pytest
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    async_fire_time_changed,
    async_mock_service,
)

from custom_components.ha_washdata.const import (
    CONF_NOTIFY_ACTIONS,
    CONF_NOTIFY_FINISH_SERVICES,
    CONF_NOTIFY_PEOPLE,
    CONF_NOTIFY_QUIET_END_HOUR,
    CONF_NOTIFY_QUIET_START_HOUR,
    CONF_NOTIFY_UNLOAD_DELAY_MINUTES,
    CONF_NOTIFY_UNLOAD_ENABLED,
    CONF_NOTIFY_UNLOAD_MESSAGE,
    CONF_NOTIFY_UNLOAD_REPEAT,
    CONF_PROGRESS_RESET_DELAY,
    CONF_START_THRESHOLD_W,
    CONF_STOP_THRESHOLD_W,
    DOMAIN,
    NOTIFY_EVENT_CLEAN,
    STATE_CLEAN,
)
from custom_components.ha_washdata.suggestion_engine import (
    OWNER_STANDBY_FLOOR,
    CorrectionVerdict,
    SuggestionEngine,
)


def _sug(value: float, **extra: Any) -> dict[str, Any]:
    return {"value": value, "reason": "r", **extra}


async def _apply_cascade_alone(
    hass: Any, setup_washdata_entry: Any, hass_ws_client: Any, monkeypatch: Any,
    check: Any, keys: tuple[str, ...] = (CONF_START_THRESHOLD_W,),
) -> tuple[Any, dict[str, Any]]:
    entry = await setup_washdata_entry(options={
        CONF_START_THRESHOLD_W: 2.3, CONF_STOP_THRESHOLD_W: 1.8,
    })
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    store.set_suggestion(
        CONF_STOP_THRESHOLD_W, 6.0, reason="r",
        flags={"owner": OWNER_STANDBY_FLOOR, "corrective": True},
    )
    store.set_suggestion(CONF_START_THRESHOLD_W, 7.5, reason="r", flags={"cascade": True})
    monkeypatch.setattr(
        SuggestionEngine, "generate_standby_floor_suggestions",
        lambda self: {CONF_STOP_THRESHOLD_W: _sug(6.0, corrective=True)},
    )
    monkeypatch.setattr(
        SuggestionEngine, "_with_cascades",
        lambda self, proposed: {**proposed, CONF_START_THRESHOLD_W: _sug(7.5, cascade=True)},
    )
    monkeypatch.setattr(SuggestionEngine, "check_correction", check)
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({
        "type": f"{DOMAIN}/apply_suggestions", "entry_id": entry.entry_id,
        "keys": list(keys),
    })
    res = await client.receive_json()
    await hass.async_block_till_done()
    return entry, res


async def test_both_passes_written_together_are_judged_as_one(
    hass: Any, setup_washdata_entry: Any, hass_ws_client: Any, monkeypatch: Any
) -> None:
    """Round 9: each correction pass checked its own proposal, and Stop from one
    with Start from the other were written together unchecked as a pair."""
    from custom_components.ha_washdata.suggestion_engine import OWNER_START_THRESHOLD

    entry = await setup_washdata_entry(options={
        CONF_START_THRESHOLD_W: 12.0, CONF_STOP_THRESHOLD_W: 1.8,
    })
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    store.set_suggestion(CONF_STOP_THRESHOLD_W, 6.0, reason="r",
                         flags={"owner": OWNER_STANDBY_FLOOR, "corrective": True})
    store.set_suggestion(CONF_START_THRESHOLD_W, 8.0, reason="r",
                         flags={"owner": OWNER_START_THRESHOLD, "corrective": True})
    monkeypatch.setattr(SuggestionEngine, "generate_standby_floor_suggestions",
                        lambda self: {CONF_STOP_THRESHOLD_W: _sug(6.0, corrective=True)})
    monkeypatch.setattr(SuggestionEngine, "generate_start_threshold_suggestions",
                        lambda self: {CONF_START_THRESHOLD_W: _sug(8.0, corrective=True)})
    monkeypatch.setattr(SuggestionEngine, "_with_cascades", lambda self, proposed: dict(proposed))

    def check(self: Any, values: dict[str, Any]) -> CorrectionVerdict:
        ok = len(values) < 2  # each alone passes; the pair splits a cycle
        return CorrectionVerdict(ok, "ok" if ok else "splits", 0 if ok else 1)

    monkeypatch.setattr(SuggestionEngine, "check_correction", check)
    client = await hass_ws_client(hass)
    await client.send_json_auto_id({
        "type": f"{DOMAIN}/apply_suggestions", "entry_id": entry.entry_id,
        "keys": [CONF_STOP_THRESHOLD_W, CONF_START_THRESHOLD_W],
    })
    res = await client.receive_json()
    await hass.async_block_till_done()
    assert not (res["result"].get("applied") or [])
    assert entry.options[CONF_STOP_THRESHOLD_W] == 1.8


async def test_a_correction_subset_is_judged_as_written(
    hass: Any, setup_washdata_entry: Any, hass_ws_client: Any, monkeypatch: Any
) -> None:
    """The Start cascade alone, without its Stop, would split a cycle: withdrawn."""
    def check(self: Any, values: dict[str, Any]) -> CorrectionVerdict:
        ok = CONF_STOP_THRESHOLD_W in values
        return CorrectionVerdict(ok, "ok" if ok else "splits", 0 if ok else 1)

    entry, res = await _apply_cascade_alone(
        hass, setup_washdata_entry, hass_ws_client, monkeypatch, check
    )
    assert CONF_START_THRESHOLD_W not in (res["result"].get("applied") or [])
    assert entry.options[CONF_START_THRESHOLD_W] == 2.3


async def test_a_check_that_cannot_run_applies_and_deletes_nothing(
    hass: Any, setup_washdata_entry: Any, hass_ws_client: Any, monkeypatch: Any
) -> None:
    """Round 8: a correction check that raised read as a failed check, so Apply
    deleted the selected correction and wrote the rest; it aborts instead."""
    real = SuggestionEngine.check_correction

    def _boom(self: Any) -> Any:
        raise RuntimeError("scan failed")

    monkeypatch.setattr(SuggestionEngine, "_end_gate_evidence", _boom)
    # The Stop without its Start cascade: an end-gate change, so the scan runs.
    entry, res = await _apply_cascade_alone(
        hass, setup_washdata_entry, hass_ws_client, monkeypatch, real,
        keys=(CONF_STOP_THRESHOLD_W,),
    )
    assert res["success"] is False
    assert res["error"]["code"] == "end_gate_check_failed"
    assert entry.options[CONF_STOP_THRESHOLD_W] == 1.8
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    assert CONF_STOP_THRESHOLD_W in store.get_suggestions()


async def test_a_replacement_correction_is_kept_when_the_judged_one_is_withdrawn(
    hass: Any, setup_washdata_entry: Any, hass_ws_client: Any, monkeypatch: Any
) -> None:
    """Round 8: analysis replaced the selected 6 W Stop with 6.5 W during the
    check; withdrawing the 6 W deleted the 6.5 W entry by key. It stays."""
    real_for_job = SuggestionEngine.for_job

    def for_job(self: Any) -> Any:
        # Analysis lands on the loop after the selection was read: 6.5 W now.
        self.profile_store.set_suggestion(
            CONF_STOP_THRESHOLD_W, 6.5, reason="r",
            flags={"owner": OWNER_STANDBY_FLOOR, "corrective": True},
        )
        monkeypatch.setattr(
            SuggestionEngine, "generate_standby_floor_suggestions",
            lambda engine: {CONF_STOP_THRESHOLD_W: _sug(6.5, corrective=True)},
        )
        return real_for_job(self)

    monkeypatch.setattr(SuggestionEngine, "for_job", for_job)
    entry, res = await _apply_cascade_alone(
        hass, setup_washdata_entry, hass_ws_client, monkeypatch,
        lambda self, values: CorrectionVerdict(True, "ok", 0),
        keys=(CONF_STOP_THRESHOLD_W,),
    )
    assert CONF_STOP_THRESHOLD_W not in ((res.get("result") or {}).get("applied") or [])
    assert entry.options[CONF_STOP_THRESHOLD_W] == 1.8
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    assert store.get_suggestions()[CONF_STOP_THRESHOLD_W]["value"] == 6.5


async def test_the_job_snapshot_is_taken_on_the_loop(
    hass: Any, setup_washdata_entry: Any, hass_ws_client: Any, monkeypatch: Any
) -> None:
    loop_thread = threading.get_ident()
    seen: list[int] = []
    real = SuggestionEngine.for_job

    def for_job(self: Any) -> Any:
        seen.append(threading.get_ident())
        return real(self)

    monkeypatch.setattr(SuggestionEngine, "for_job", for_job)

    def check(self: Any, values: dict[str, Any]) -> CorrectionVerdict:
        return CorrectionVerdict(True, "ok", 0)

    await _apply_cascade_alone(hass, setup_washdata_entry, hass_ws_client, monkeypatch, check)
    assert seen and all(t == loop_thread for t in seen)


async def test_an_older_baseline_refresh_does_not_replace_a_newer_one(
    hass: Any, setup_washdata_entry: Any, monkeypatch: Any
) -> None:
    """A refresh superseded while it ran (a label bumps the status generation and
    schedules another) published last and stayed: nothing schedules for that key
    again. Only the newest scheduled refresh publishes now."""
    from custom_components.ha_washdata import manager as mgr_mod

    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    monkeypatch.setattr(mgr_mod, "terminal_drop_baseline_for", lambda c, s: ("old", "old"))
    newer = (99, 99)
    manager._terminal_drop_refresh_n = newer  # noqa: SLF001
    manager._terminal_drop_cache = (newer, "new", "new")  # noqa: SLF001
    await manager._async_refresh_terminal_drop_baseline((0, 0))  # noqa: SLF001
    assert manager._terminal_drop_cache == (newer, "new", "new")  # noqa: SLF001


async def test_a_status_change_serves_no_baseline_until_the_refresh(
    hass: Any, setup_washdata_entry: Any
) -> None:
    """Round 9: a status change (a promotion undone) can leave the cached baseline
    built on runs that no longer count; it was served until the refresh landed. A
    new cycle alone still serves the one-cycle-stale baseline."""
    entry = await setup_washdata_entry()
    manager = hass.data[DOMAIN][entry.entry_id]
    store = manager.profile_store
    n = len(store.get_past_cycles())
    gen = store.status_generation
    manager._schedule_terminal_drop_refresh = lambda key: None  # noqa: SLF001 - the refresh never lands
    manager._terminal_drop_cache = ((n - 1, gen), "stale", "range")  # noqa: SLF001
    assert manager._terminal_drop_baseline() == ("stale", "range")  # noqa: SLF001
    manager._terminal_drop_cache = ((n, gen - 1), "stale", "range")  # noqa: SLF001
    assert manager._terminal_drop_baseline() == (None, None)  # noqa: SLF001


# ─── Held unload reminders ────────────────────────────────────────────────────

POWER = "sensor.plug_power"
ANNA = "person.anna"
UNLOAD = {
    "min_power": 2.0,
    "off_delay": 60,
    "min_off_gap": 60,
    "watchdog_interval": 30,
    "completion_min_seconds": 300,
    CONF_PROGRESS_RESET_DELAY: 600,
    CONF_NOTIFY_UNLOAD_ENABLED: True,
    CONF_NOTIFY_UNLOAD_DELAY_MINUTES: 5,
    CONF_NOTIFY_FINISH_SERVICES: ["notify.mobile_app_phone"],
    CONF_NOTIFY_UNLOAD_MESSAGE: "NAG {duration}",
    CONF_NOTIFY_PEOPLE: [ANNA],
}


async def _feed(hass: Any, freezer: Any, watts: float, seconds: int) -> None:
    t = 0
    while t < seconds:
        freezer.tick(timedelta(seconds=30))
        hass.states.async_set(POWER, str(watts), {"unit_of_measurement": "W"}, force_update=True)
        async_fire_time_changed(hass, dt_util.utcnow())
        await hass.async_block_till_done()
        t += 30


async def _jump(hass: Any, freezer: Any, delta: timedelta) -> None:
    freezer.tick(delta)
    async_fire_time_changed(hass, dt_util.utcnow())
    await hass.async_block_till_done()


def _nags(calls: list[Any]) -> list[Any]:
    return [c for c in calls if str(c.data.get("message", "")).startswith("NAG")]


def _held(queue: list[dict[str, Any]]) -> int:
    return sum(1 for n in queue if n.get("event_type") == NOTIFY_EVENT_CLEAN)


async def _away_and_held(
    hass: Any, setup_washdata_entry: Any, freezer: Any, **extra: Any
) -> tuple[Any, Any, list[Any]]:
    """Anna is out; the load is Clean and its first reminder is held."""
    hass.states.async_set(ANNA, "not_home", {})
    calls = async_mock_service(hass, "notify", "mobile_app_phone")
    entry = await setup_washdata_entry(power_sensor=POWER, options={**UNLOAD, **extra})
    await _feed(hass, freezer, 500, 900)
    await _feed(hass, freezer, 0, 450)
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager.check_state() == STATE_CLEAN
    assert not _nags(calls)
    return entry, manager, calls


async def test_a_held_reminder_keeps_its_load_until_delivered(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    _, manager, calls = await _away_and_held(hass, setup_washdata_entry, freezer)
    await _jump(hass, freezer, timedelta(hours=5))  # past delay x 49 = 245 min
    assert manager.check_state() == STATE_CLEAN
    assert _held(manager._pending_notifications) == 1

    hass.states.async_set(ANNA, "home", {})
    await hass.async_block_till_done()
    assert len(_nags(calls)) == 1
    assert (dt_util.utcnow() - manager._last_unload_nag_time).total_seconds() < 5
    await _jump(hass, freezer, timedelta(minutes=2))
    assert manager.check_state() == STATE_CLEAN  # its buttons stay live a while


async def test_a_held_reminder_lets_go_after_a_day(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    _, manager, _ = await _away_and_held(hass, setup_washdata_entry, freezer)
    await _jump(hass, freezer, timedelta(hours=25))
    assert manager.check_state() != STATE_CLEAN


@pytest.mark.parametrize("hold", ["presence", "quiet hours"])
async def test_held_repeats_replace_each_other(
    hass: Any, setup_washdata_entry: Any, freezer: Any, hold: str
) -> None:
    extra: dict[str, Any] = {CONF_NOTIFY_UNLOAD_REPEAT: True}
    if hold == "quiet hours":
        hour = dt_util.as_local(dt_util.utcnow()).hour
        extra.update({
            CONF_NOTIFY_PEOPLE: [],
            CONF_NOTIFY_QUIET_START_HOUR: hour,
            CONF_NOTIFY_QUIET_END_HOUR: (hour + 3) % 24,
        })
    _, manager, calls = await _away_and_held(hass, setup_washdata_entry, freezer, **extra)
    await _feed(hass, freezer, 0, 1200)  # four more repeats due
    queue = (
        manager._pending_notifications if hold == "presence"
        else manager._quiet_pending_notifications
    )
    assert _held(queue) == 1
    if hold == "presence":
        hass.states.async_set(ANNA, "home", {})
        await hass.async_block_till_done()
    else:
        manager._flush_quiet_hours_notifications()
        await hass.async_block_till_done()
    assert len(_nags(calls)) == 1


async def test_turning_the_reminder_off_drops_a_held_one(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    entry, manager, calls = await _away_and_held(hass, setup_washdata_entry, freezer)
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_NOTIFY_UNLOAD_ENABLED: False}
    )
    await hass.async_block_till_done()
    assert _held(manager._pending_notifications) == 0
    hass.states.async_set(ANNA, "home", {})
    await hass.async_block_till_done()
    assert not _nags(calls)


async def test_an_actions_only_delivery_restarts_the_clock(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    """Round 7: delivered by notification actions alone (no notify service), a
    held reminder returned before the clock was restarted, so the load could be
    let go right after it arrived."""
    ran = async_mock_service(hass, "test", "unload_action")
    _, manager, _ = await _away_and_held(
        hass, setup_washdata_entry, freezer,
        **{
            CONF_NOTIFY_FINISH_SERVICES: [],
            CONF_NOTIFY_ACTIONS: [
                {"action": "test.unload_action", "data": {"message": "{{ message }}"}}
            ],
        },
    )
    await _jump(hass, freezer, timedelta(hours=5))
    assert manager.check_state() == STATE_CLEAN

    hass.states.async_set(ANNA, "home", {})
    await hass.async_block_till_done()
    assert [c for c in ran if str(c.data.get("message", "")).startswith("NAG")]
    assert (dt_util.utcnow() - manager._last_unload_nag_time).total_seconds() < 5
    await _jump(hass, freezer, timedelta(minutes=2))
    assert manager.check_state() == STATE_CLEAN


# ─── Round 9: one held reminder across both holds; held across a restart ──────


def _quiet_now() -> dict[str, Any]:
    hour = dt_util.as_local(dt_util.utcnow()).hour
    return {CONF_NOTIFY_QUIET_START_HOUR: hour, CONF_NOTIFY_QUIET_END_HOUR: (hour + 3) % 24}


async def test_an_arrival_in_quiet_hours_delivers_the_one_held_reminder(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    """Round 9 (maintainer decision): with nobody home the reminder waits for an
    arrival, and the arrival delivers it, inside quiet hours too; quiet hours do
    not keep a second copy for their end."""
    _, manager, calls = await _away_and_held(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_UNLOAD_REPEAT: True}, **_quiet_now()
    )
    await _feed(hass, freezer, 0, 1200)  # more repeats due, all inside quiet hours
    assert _held(manager._pending_notifications) == 1
    assert _held(manager._quiet_pending_notifications) == 0
    hass.states.async_set(ANNA, "home", {})
    await hass.async_block_till_done()
    assert len(_nags(calls)) == 1
    manager._flush_quiet_hours_notifications()
    await hass.async_block_till_done()
    assert len(_nags(calls)) == 1


async def test_a_reminder_moving_between_holds_leaves_no_copy(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    """Held for nobody home, then quiet hours with someone home: one copy, in the
    quiet-hours hold."""
    _, manager, calls = await _away_and_held(hass, setup_washdata_entry, freezer, **_quiet_now())
    assert _held(manager._pending_notifications) == 1
    manager._is_any_notify_person_home = lambda: True  # Anna is back, unseen yet
    manager._dispatch_notification("NAG again", event_type=NOTIFY_EVENT_CLEAN)
    assert _held(manager._pending_notifications) == 0
    assert _held(manager._quiet_pending_notifications) == 1


async def test_a_held_reminder_survives_a_restart(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    """Round 9: a one-shot reminder parked by quiet hours was recorded as sent,
    and the parked copy was not saved: after a restart it never arrived."""
    entry, manager, calls = await _away_and_held(
        hass, setup_washdata_entry, freezer, **{CONF_NOTIFY_PEOPLE: []}, **_quiet_now()
    )
    await _feed(hass, freezer, 0, 900)  # the reminder falls due inside quiet hours
    assert _held(manager._quiet_pending_notifications) == 1
    assert not _nags(calls)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager.check_state() == STATE_CLEAN
    await _jump(hass, freezer, timedelta(seconds=90))  # the next expiry tick
    assert _held(manager._quiet_pending_notifications) == 1
    manager._flush_quiet_hours_notifications()
    await hass.async_block_till_done()
    assert len(_nags(calls)) == 1


async def test_a_delivered_held_reminder_is_not_sent_again_after_a_restart(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    entry, manager, calls = await _away_and_held(hass, setup_washdata_entry, freezer)
    await _feed(hass, freezer, 0, 600)
    assert _held(manager._pending_notifications) == 1
    assert manager.profile_store.get_clean_state()["held"] is True
    hass.states.async_set(ANNA, "home", {})
    await hass.async_block_till_done()
    assert len(_nags(calls)) == 1
    # What a restart reads: HA does not unload the entry on a restart, so only the
    # write-through counts.
    assert manager.profile_store.get_clean_state()["held"] is False


async def test_a_reminder_held_past_the_reset_delay_survives_a_restart(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    """PR #558 review round 21: a reminder held for nobody home keeps its load past
    the reset delay, but after a restart the held copy is gone, so the restore read
    no hold and cleared Clean before the resend tick. The saved hold counts."""
    entry, manager, calls = await _away_and_held(hass, setup_washdata_entry, freezer)
    await _feed(hass, freezer, 0, 600)
    assert _held(manager._pending_notifications) == 1
    await _jump(hass, freezer, timedelta(hours=5))
    assert manager.check_state() == STATE_CLEAN
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]
    assert manager.check_state() == STATE_CLEAN
    await _jump(hass, freezer, timedelta(seconds=90))  # the resend tick holds it again
    assert _held(manager._pending_notifications) == 1
    hass.states.async_set(ANNA, "home", {})
    await hass.async_block_till_done()
    assert len(_nags(calls)) == 1


async def test_a_held_reminder_dropped_by_the_switch_goes_out_when_it_is_back_on(
    hass: Any, setup_washdata_entry: Any, freezer: Any
) -> None:
    """PR #558 review round 21: switching reminders off dropped the held one-shot
    but left it recorded as sent, so switching them back on before the load was
    let go never sent it. It is owed again, once."""
    entry, manager, calls = await _away_and_held(hass, setup_washdata_entry, freezer)
    await _feed(hass, freezer, 0, 600)
    assert _held(manager._pending_notifications) == 1
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_NOTIFY_UNLOAD_ENABLED: False}
    )
    await hass.async_block_till_done()
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_NOTIFY_UNLOAD_ENABLED: True}
    )
    await hass.async_block_till_done()
    manager = hass.data[DOMAIN][entry.entry_id]
    await _jump(hass, freezer, timedelta(seconds=90))  # the next tick holds it again
    hass.states.async_set(ANNA, "home", {})
    await hass.async_block_till_done()
    assert len(_nags(calls)) == 1
