"""#580: the state sensor names the configured door sensor, so the card can show the door.

`door_entity` is configuration, not state: present only while a door sensor is set,
and kept out of the recorder.
"""

from __future__ import annotations

from homeassistant.helpers import entity_registry as er

from custom_components.ha_washdata.const import CONF_DOOR_SENSOR_ENTITY, DOMAIN
from custom_components.ha_washdata.sensor import WasherStateSensor

DOOR = "binary_sensor.washer_door"


def _state_attrs(hass, entry) -> dict:
    entity_id = er.async_get(hass).async_get_entity_id(
        "sensor", DOMAIN, f"{entry.entry_id}_washer_state"
    )
    assert entity_id is not None
    return dict(hass.states.get(entity_id).attributes)


async def test_door_entity_follows_the_option(hass, setup_washdata_entry) -> None:
    hass.states.async_set(DOOR, "off")
    entry = await setup_washdata_entry(options={CONF_DOOR_SENSOR_ENTITY: DOOR})
    assert _state_attrs(hass, entry)["door_entity"] == DOOR

    options = {k: v for k, v in entry.options.items() if k != CONF_DOOR_SENSOR_ENTITY}
    hass.config_entries.async_update_entry(entry, options=options)
    await hass.async_block_till_done()
    hass.data[DOMAIN][entry.entry_id].notify_update()
    await hass.async_block_till_done()
    assert "door_entity" not in _state_attrs(hass, entry)

    await hass.config_entries.async_unload(entry.entry_id)


async def test_no_door_entity_without_a_door_sensor(hass, setup_washdata_entry) -> None:
    entry = await setup_washdata_entry()
    assert "door_entity" not in _state_attrs(hass, entry)
    await hass.config_entries.async_unload(entry.entry_id)


def test_door_entity_is_not_recorded() -> None:
    assert "door_entity" in WasherStateSensor._unrecorded_attributes
