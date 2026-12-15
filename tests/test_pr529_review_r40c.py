"""Review of PR #529, round 40c: Apply and the store lifecycle, each reproduced.

* A confirmed suggestion another client dismissed before Apply read the list was
  skipped: Apply saved the rest and the panel said the suggestions were applied.
* (A stored Min Power suggestion that moved a kW sensor's scale: Min Power is no
  longer suggested, register item 720; those tests are gone.)
* A manual analysis the unload does not cancel resumed after a reload, saved
  the retired store over the file the replacement had loaded and replied
  success from the retired manager.
"""
from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

from homeassistant.core import HomeAssistant

from custom_components.ha_washdata import task_registry

from custom_components.ha_washdata.const import (
    CONF_NO_UPDATE_ACTIVE_TIMEOUT,
    CONF_OFF_DELAY,
    CONF_WATCHDOG_INTERVAL,
    DOMAIN,
    STORAGE_KEY,
)
from custom_components.ha_washdata.suggestion_engine import OWNER_OPERATIONAL


def _suggest(store: Any, key: str, value: Any) -> None:
    store.set_suggestion(key, value, reason="r", flags={"owner": OWNER_OPERATIONAL})


async def _apply(
    hass: HomeAssistant, client: Any, entry_id: str, keys: list[str],
    values: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": f"{DOMAIN}/apply_suggestions", "entry_id": entry_id, "keys": keys,
    }
    if values is not None:
        payload["values"] = values
    await client.send_json_auto_id(payload)
    res = await client.receive_json()
    await hass.async_block_till_done()
    return res


async def test_a_confirmed_suggestion_no_longer_offered_refuses_apply(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any
) -> None:
    """The preview showed Watchdog Interval and the no-update timeout; another
    client dismissed the timeout before Apply read the list. Apply saved the
    watchdog alone and reported success. Refused: nothing written or cleared, the
    list as it stands returned. Without confirmed values (an older panel) it
    applies as before."""
    entry = await setup_washdata_entry(options={CONF_OFF_DELAY: 60, CONF_WATCHDOG_INTERVAL: 30})
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    client = await hass_ws_client(hass)
    _suggest(store, CONF_WATCHDOG_INTERVAL, 45)

    res = await _apply(
        hass, client, entry.entry_id, [CONF_WATCHDOG_INTERVAL, CONF_NO_UPDATE_ACTIVE_TIMEOUT],
        {CONF_WATCHDOG_INTERVAL: 45, CONF_NO_UPDATE_ACTIVE_TIMEOUT: 600},
    )
    assert res["success"], res
    result = res["result"]
    assert result["success"] is False and result["applied"] == []
    assert result["changed"] == [CONF_NO_UPDATE_ACTIVE_TIMEOUT]
    assert [s["key"] for s in result["suggestions"]] == [CONF_WATCHDOG_INTERVAL]
    assert entry.options[CONF_WATCHDOG_INTERVAL] == 30
    assert CONF_WATCHDOG_INTERVAL in store.get_suggestions()

    res = await _apply(
        hass, client, entry.entry_id, [CONF_WATCHDOG_INTERVAL, CONF_NO_UPDATE_ACTIVE_TIMEOUT]
    )
    assert res["result"] == {"success": True, "applied": [CONF_WATCHDOG_INTERVAL]}, res


async def test_an_analysis_that_outlives_its_entry_writes_nothing(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_ws_client: Any,
    hass_storage: dict[str, Any],
) -> None:
    """A manual analysis is awaited by its WS handler, so a reload does not
    cancel it. Resumed after the reload, its pass changed a suggestion and saved
    the retired store at once (the unload had closed the save window) over the
    replacement's newer data, and the reply said success. Now the retired store
    writes nothing and the reply says the analysis was superseded."""
    entry = await setup_washdata_entry(options={CONF_WATCHDOG_INTERVAL: 30})
    old = hass.data[DOMAIN][entry.entry_id]
    started, release = asyncio.Event(), asyncio.Event()

    async def slow_passes(*, raise_errors: bool = False) -> None:
        started.set()
        await release.wait()
        # What a pass does once it resumes: store a suggestion and save.
        _suggest(old.profile_store, CONF_WATCHDOG_INTERVAL, 99)
        await old.profile_store.async_save()

    client = await hass_ws_client(hass)
    with patch.object(old.learning_manager, "_async_run_all_passes", side_effect=slow_passes):
        await client.send_json_auto_id(
            {"type": f"{DOMAIN}/run_suggestion_analysis", "entry_id": entry.entry_id}
        )
        await asyncio.wait_for(started.wait(), 5)
        assert await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done()
        new = hass.data[DOMAIN][entry.entry_id]
        assert new is not old
        _suggest(new.profile_store, CONF_WATCHDOG_INTERVAL, 45)
        await new.profile_store.async_save()

        release.set()
        res = await asyncio.wait_for(client.receive_json(), 5)
    await hass.async_block_till_done()

    assert res["success"] is False and res["error"]["code"] == "analysis_superseded", res
    on_disk = hass_storage[f"{STORAGE_KEY}.{entry.entry_id}"]["data"]
    assert on_disk["suggestions"][CONF_WATCHDOG_INTERVAL]["value"] == 45


async def test_what_a_cancelled_task_saves_during_the_unload_still_lands(
    hass: HomeAssistant, setup_washdata_entry: Any, hass_storage: dict[str, Any],
) -> None:
    """The store is retired after the unload drains the tracked tasks: a task
    that saves as it is cancelled still writes (before the replacement loads),
    and nothing it saves later does."""
    entry = await setup_washdata_entry(options={CONF_WATCHDOG_INTERVAL: 30})
    store = hass.data[DOMAIN][entry.entry_id].profile_store
    started = asyncio.Event()

    async def tracked() -> None:
        try:
            started.set()
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            _suggest(store, CONF_WATCHDOG_INTERVAL, 45)
            await store.async_save()
            raise

    reg = task_registry.get_registry(hass)
    job = reg.create(entry.entry_id, "test", "test")
    reg.link_asyncio_task(job.id, hass.async_create_background_task(tracked(), "r40c"))
    await asyncio.wait_for(started.wait(), 5)

    assert await hass.config_entries.async_unload(entry.entry_id)
    key = f"{STORAGE_KEY}.{entry.entry_id}"
    assert hass_storage[key]["data"]["suggestions"][CONF_WATCHDOG_INTERVAL]["value"] == 45

    _suggest(store, CONF_WATCHDOG_INTERVAL, 99)
    await store.async_save()
    store.coalesce_saves()
    await store.async_save()
    store.coalesce_saves(0)
    await store.async_flush_saves()
    assert hass_storage[key]["data"]["suggestions"][CONF_WATCHDOG_INTERVAL]["value"] == 45
