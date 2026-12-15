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
"""Config flow for WashData integration."""
from __future__ import annotations

import logging
from typing import Any

import voluptuous as vol

from homeassistant import config_entries
from homeassistant.config_entries import ConfigFlowResult
from homeassistant.const import CONF_NAME
from homeassistant.helpers import selector

from .const import (
    DOMAIN,
    CONFIG_ENTRY_MINOR_VERSION,
    CONFIG_ENTRY_VERSION,
    CONF_POWER_SENSOR,
    CONF_MIN_POWER,
    CONF_DEVICE_TYPE,
    DEFAULT_NAME,
    DEFAULT_MIN_POWER,
    DEFAULT_DEVICE_TYPE,
    DEVICE_TYPES,
    is_energy_counter,
)


_LOGGER = logging.getLogger(__name__)


def _device_type_options(
    current: str | None = None,  # pylint: disable=unused-argument
) -> list[str]:
    """Build the device-type dropdown option keys."""
    return list(DEVICE_TYPES)


def _resolve_options_first(
    entry: config_entries.ConfigEntry, key: str, default: Any = None
) -> Any:
    """Resolve a config value options-first (then data), matching WashDataManager.

    Reading data-first would surface the creation-time value and, after the 3.6
    device-type remap (which updates only options), a value no longer in
    DEVICE_TYPES.
    """
    return entry.options.get(key, entry.data.get(key, default))


def _power_sensor_error(hass: Any, entity_id: Any) -> str | None:
    """``power_sensor_energy`` when the chosen sensor is an energy counter (#481).

    A kWh counter never reads as power, so every cycle would go undetected. Only
    positive evidence refuses: a sensor Home Assistant has not loaded is accepted.
    """
    states = getattr(hass, "states", None)
    state = states.get(entity_id) if states is not None and isinstance(entity_id, str) else None
    if state is not None and is_energy_counter(getattr(state, "attributes", None)):
        return "power_sensor_energy"
    return None


_STRUCTURAL_KEYS = (CONF_DEVICE_TYPE, CONF_POWER_SENSOR, CONF_MIN_POWER)


def _merge_structural_options(
    entry: config_entries.ConfigEntry, user_input: dict[str, Any],
    at_open: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge the three structural tunables into the existing options.

    Only the structural fields are merged; ``entry.data`` (identity keys, name)
    is deliberately NOT spread in. Also strip identity/data-only keys that legacy
    entries may have leaked into options (e.g. ``CONF_NAME`` from the old
    data-spread bug) so they don't persist there.

    ``at_open``: the values the form opened with. A field left as it opened keeps
    the entry's current value: another flow or a panel save may have changed it
    since, and a form opened for the sidebar box put the old one back (PR #558
    review).
    """
    preserved = {k: v for k, v in entry.options.items() if k != CONF_NAME}
    merged = dict(preserved)
    for key in _STRUCTURAL_KEYS:
        if at_open is not None and key in preserved and user_input[key] == at_open.get(key):
            continue
        merged[key] = user_input[key]
    return merged


def _structural_at_open(entry: config_entries.ConfigEntry) -> dict[str, Any]:
    """The structural values a fresh form shows (see :func:`_structural_schema`)."""
    return {
        CONF_NAME: entry.title,
        CONF_DEVICE_TYPE: _resolve_options_first(entry, CONF_DEVICE_TYPE, DEFAULT_DEVICE_TYPE),
        CONF_POWER_SENSOR: _resolve_options_first(entry, CONF_POWER_SENSOR, ""),
        CONF_MIN_POWER: _resolve_options_first(entry, CONF_MIN_POWER, DEFAULT_MIN_POWER),
    }


async def _record_structural_changes(
    hass: Any,
    entry: config_entries.ConfigEntry,
    new_options: dict[str, Any],
    before: dict[str, Any] | None = None,
) -> None:
    """Record the structural fields this flow changes in the settings history, as a
    hand edit: otherwise the source map kept naming an earlier writer of the same
    value (Min Power 4 W by Apply, then 5 W and back to 4 W here; PR #558 review).
    Under the options lock (PR #558 review). ``before`` (read just before the write)
    only once the options are written: the reconfigure flow writes first; the options
    flow records before HA writes its result, and with ``before`` the recorder read
    the old options as the new ones (a Min Power change lost its Stop row)."""
    # pylint: disable-next=import-outside-toplevel
    from .ws_api import _record_option_changes

    await _record_option_changes(
        hass, entry, {k: new_options[k] for k in _STRUCTURAL_KEYS if k in new_options}, "reconfigure",
        before=before,
    )


def _structural_schema(
    entry: config_entries.ConfigEntry, submitted: dict[str, Any] | None = None
) -> vol.Schema:
    """Shared structural form (name, device type, power sensor, min power) for the
    reconfigure and options flows.

    Resolves options-first to mirror WashDataManager (which reads
    ``options.get(..., data.get(...))``). Reading data-first would show the
    creation-time value and, after the 3.6 device-type remap (which updates only
    options), a value no longer in DEVICE_TYPES.
    """
    shown = submitted or {}
    current_device_type = shown.get(CONF_DEVICE_TYPE) or _resolve_options_first(
        entry, CONF_DEVICE_TYPE, DEFAULT_DEVICE_TYPE
    )
    return vol.Schema(
        {
            vol.Required(
                CONF_NAME,
                default=shown.get(CONF_NAME, entry.title),
            ): str,
            vol.Required(
                CONF_DEVICE_TYPE,
                default=current_device_type,
            ): selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=_device_type_options(current_device_type),
                    mode=selector.SelectSelectorMode.DROPDOWN,
                    translation_key="device_type",
                )
            ),
            vol.Required(
                CONF_POWER_SENSOR,
                default=shown.get(CONF_POWER_SENSOR)
                or _resolve_options_first(entry, CONF_POWER_SENSOR, ""),
            ): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="sensor"),
            ),
            vol.Optional(
                CONF_MIN_POWER,
                default=shown.get(CONF_MIN_POWER)
                if shown.get(CONF_MIN_POWER) is not None
                else _resolve_options_first(entry, CONF_MIN_POWER, DEFAULT_MIN_POWER),
            ): vol.Coerce(float),
        }
    )



STEP_USER_DATA_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_NAME, default=DEFAULT_NAME): str,
        vol.Required(
            CONF_DEVICE_TYPE, default=DEFAULT_DEVICE_TYPE
        ): selector.SelectSelector(
            selector.SelectSelectorConfig(
                options=_device_type_options(),
                mode=selector.SelectSelectorMode.DROPDOWN,
                translation_key="device_type",
            )
        ),
        vol.Required(CONF_POWER_SENSOR): selector.EntitySelector(
            selector.EntitySelectorConfig(domain="sensor"),
        ),
        vol.Optional(CONF_MIN_POWER, default=DEFAULT_MIN_POWER): vol.Coerce(float),
    }
)


class ConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):  # pylint: disable=abstract-method
    """Handle a config flow for WashData."""

    # Single source in const.py; the migration blocks in __init__.py read the same two.
    VERSION = CONFIG_ENTRY_VERSION
    MINOR_VERSION = CONFIG_ENTRY_MINOR_VERSION

    def __init__(self) -> None:
        """Initialize the config flow."""
        self._user_input: dict[str, Any] = {}

    def _get_schema(
        self, user_input: dict[str, Any] | None = None  # pylint: disable=unused-argument
    ) -> vol.Schema:
        """Get the configuration schema."""
        return STEP_USER_DATA_SCHEMA

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None  # pylint: disable=unused-argument
    ) -> ConfigFlowResult:
        """Handle the initial step."""
        errors: dict[str, str] = {}
        if user_input is None:
            return self.async_show_form(
                step_id="user", data_schema=self._get_schema(), errors=errors
            )

        try:
            if user_input[CONF_MIN_POWER] <= 0:
                errors[CONF_MIN_POWER] = "invalid_power"
            if sensor_error := _power_sensor_error(self.hass, user_input.get(CONF_POWER_SENSOR)):
                errors[CONF_POWER_SENSOR] = sensor_error
        except Exception:  # pylint: disable=broad-exception-caught
            _LOGGER.exception("Unexpected exception")
            errors["base"] = "unknown"

        if errors:
            return self.async_show_form(
                step_id="user", data_schema=self._get_schema(user_input), errors=errors
            )

        self._user_input = user_input
        return self.async_create_entry(title=self._user_input[CONF_NAME], data=self._user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Handle reconfigure flow to change sensor, device type, or name."""
        entry = self._get_reconfigure_entry()
        errors: dict[str, str] = {}

        if user_input is not None:
            try:
                if user_input[CONF_MIN_POWER] <= 0:
                    errors[CONF_MIN_POWER] = "invalid_power"
                if sensor_error := _power_sensor_error(
                    self.hass, user_input.get(CONF_POWER_SENSOR)
                ):
                    errors[CONF_POWER_SENSOR] = sensor_error
            except Exception:  # pylint: disable=broad-exception-caught
                _LOGGER.exception("Unexpected exception")
                errors["base"] = "unknown"

            if not errors:
                # pylint: disable-next=import-outside-toplevel
                from .ws_api import _entry_options_lock, _options_before

                async with _entry_options_lock(self.hass, entry.entry_id):
                    # Merged and written with nothing awaited between, under the
                    # lock a panel save takes; the history row after (PR #558 review).
                    before = _options_before(entry)
                    new_options = _merge_structural_options(entry, user_input)
                    # NB: intentionally do NOT write entry.data here: post-3.6 the
                    # structural fields live in options and the display name is
                    # carried by the entry title (see
                    # test_reconfigure_saves_and_aborts_on_valid_input). Update only
                    # (audit PLATFORM-15): the entry's update listener already
                    # reloads in place (sensor swap included, item 61);
                    # async_update_reload_and_abort ALSO scheduled a full
                    # unload/setup, which interrupted a running cycle and raced the
                    # in-place reload.
                    if entry.state is config_entries.ConfigEntryState.LOADED:
                        self.hass.config_entries.async_update_entry(
                            entry, title=user_input[CONF_NAME], options=new_options
                        )
                        result = self.async_abort(reason="reconfigure_successful")
                    else:
                        # Not loaded (a failed setup, often what the reconfigure is
                        # fixing): the update listener is registered only by a
                        # successful setup, so nothing would apply the options until
                        # a restart. Reload instead.
                        result = self.async_update_reload_and_abort(
                            entry, title=user_input[CONF_NAME], options=new_options,
                            reason="reconfigure_successful",
                        )
                    await _record_structural_changes(self.hass, entry, new_options, before)
                return result

        schema = _structural_schema(entry)

        return self.async_show_form(
            step_id="reconfigure",
            data_schema=schema,
            errors=errors,
        )

    @staticmethod
    def async_get_options_flow(
        config_entry: config_entries.ConfigEntry,
    ) -> config_entries.OptionsFlow:
        """Create the options flow."""
        return OptionsFlowHandler(config_entry)


class OptionsFlowHandler(config_entries.OptionsFlow):
    """Minimal options flow -- a stub that redirects users to the WashData panel.

    All settings (detection, matching, timing, notifications, profiles, cycles,
    diagnostics) are available in the full-screen WashData panel accessible via
    the panel icon in the HA sidebar. This form handles only the three structural
    fields that are quickest to change via the HA integrations UI.
    """

    def __init__(self, config_entry: config_entries.ConfigEntry) -> None:
        """Initialize options flow."""
        self._config_entry = config_entry
        # The sidebar choice this form showed (#547), set when it is built.
        self._sidebar_at_open: bool | None = None
        # The name and structural fields it first showed: only a field changed
        # from these is written (PR #558 review).
        self._structural_at_open: dict[str, Any] | None = None

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show the minimal options form."""
        entry = self._config_entry
        errors: dict[str, str] = {}

        # pylint: disable-next=import-outside-toplevel
        from .ws_api import (
            async_load_panel_config,
            async_set_panel_in_sidebar,
            panel_in_sidebar,
            sidebar_apply_pending,
        )

        # A sidebar edit stays on a redisplayed form unless this submission saved it.
        keep_edit = True
        if user_input is not None:
            if user_input.get(CONF_MIN_POWER, 0) <= 0:
                errors[CONF_MIN_POWER] = "invalid_power"
            if sensor_error := _power_sensor_error(self.hass, user_input.get(CONF_POWER_SENSOR)):
                errors[CONF_POWER_SENSOR] = sensor_error
            if not errors:
                # #547: one setting for all WashData devices, kept with the panel's
                # own config, never in this entry's options. Written when this form
                # changed it: another appliance's form may have changed it since
                # this one opened (PR #558 review). Or when a saved choice failed
                # to apply: submitting it again retries it (PR #558 review).
                # The retry writes the saved choice, not this form's: another form
                # may have saved one since this one opened (PR #558 review).
                # The saved choice is read under the save lock (PR #558 review).
                shown = user_input.get("show_in_sidebar")
                applied = True
                saved: list[bool] = []
                if isinstance(shown, bool) and shown != self._sidebar_at_open:
                    applied = await async_set_panel_in_sidebar(self.hass, shown, saved=saved)
                elif isinstance(shown, bool) and sidebar_apply_pending(self.hass):
                    applied = await async_set_panel_in_sidebar(self.hass, shown, retry=True)
                if not applied:
                    errors["base"] = "unknown"  # the sidebar did not change (PR #558 review)
                    # Decided by this submission's own write: a pending flag can be
                    # an earlier choice's, and the saved choice may already equal
                    # this one while HA's own setting hides the panel. Saved (failed
                    # only to apply), the saved choice is this one and shows;
                    # refused, it stays (PR #558 review).
                    keep_edit = saved != [True]
            if not errors:
                raw_name = user_input.get(CONF_NAME, "")
                new_name = str(raw_name).strip()
                # pylint: disable-next=import-outside-toplevel
                from .ws_api import _entry_options_lock, _options_before

                async with _entry_options_lock(self.hass, entry.entry_id):
                    # Written first, then recorded against the snapshot taken just
                    # before, as the reconfigure flow does: the history row is
                    # stamped when the options are in force (PR #558 review).
                    # Under the lock a panel save takes.
                    before = _options_before(entry)
                    self.hass.config_entries.async_update_entry(
                        entry, options=_merge_structural_options(
                            entry, user_input, self._structural_at_open
                        )
                    )
                    await _record_structural_changes(self.hass, entry, entry.options, before)
                    # Read after that await: a write landing during it is kept.
                    new_options = dict(entry.options)
                opened_name = (self._structural_at_open or {}).get(CONF_NAME)
                # The name as submitted against the one shown: stripped, an untouched
                # "Laundry " read as an edit and undid a rename made meanwhile (PR
                # #558 review). Stripped only once it is an edit.
                if new_name and new_name != entry.title and raw_name != opened_name:
                    # HA convention: the entry title carries the display name; do NOT
                    # write it into entry.data (matches the reconfigure flow).
                    self.hass.config_entries.async_update_entry(entry, title=new_name)
                return self.async_create_entry(title="", data=new_options)

        await async_load_panel_config(self.hass)
        # After that await: the form shows what is read after it, and a baseline
        # from before let an untouched field overwrite a save made meanwhile (PR
        # #558 review).
        if self._structural_at_open is None:
            self._structural_at_open = _structural_at_open(entry)
        # A sidebar edit kept back by another field's error stays on the form, and
        # its baseline stays the one it was edited against, so the resubmit still
        # writes it (PR #558 review); so does one the disk refused, which left the
        # old choice saved (PR #558 review). Otherwise the default is the saved
        # choice: an untouched box never undoes another form's change, and a
        # resubmit retries a choice that was saved but failed to apply.
        shown = (user_input or {}).get("show_in_sidebar")
        edited = (
            isinstance(shown, bool) and keep_edit
            and self._sidebar_at_open is not None and shown != self._sidebar_at_open
        )
        if not edited:
            # What the sidebar does: HA's own saved setting wins over WashData's
            # choice, so a hide whose removal was lost to a restart shows as hidden
            # and ticking Show writes it again (PR #558 review).
            # pylint: disable-next=import-outside-toplevel
            from .frontend import ha_sidebar_override

            override = ha_sidebar_override(self.hass)
            self._sidebar_at_open = (
                override if override is not None else panel_in_sidebar(self.hass)
            )
        # An error keeps what was typed: HA rebuilds the form from these defaults
        # (PR #558 review).
        schema = _structural_schema(entry, user_input).extend({
            vol.Required(
                "show_in_sidebar", default=shown if edited else self._sidebar_at_open
            ): bool,
        })

        return self.async_show_form(step_id="init", data_schema=schema, errors=errors)
