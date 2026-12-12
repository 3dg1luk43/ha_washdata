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
"""Item 750: a store id kept capitals from symbols such as "℃" and "™".

Both normalizers lowercased before NFKD, which expands "40℃" to "40°C" and "™" to "TM", so
"40℃" and "40°C" were two programs and one live appliance id held "TM". They lowercase
again after NFKD now; the shared fixture (item 747) carries these names too.
"""
from custom_components.ha_washdata import store_client as sc


def test_symbols_that_expand_to_capitals_are_lowercased():
    assert sc.normalize_token("40℃") == sc.normalize_token("40°C") == "40-c"
    assert sc.normalize_token("TurboWash™360") == "turbowashtm360"
    assert sc.device_id("washer", "LG", "TurboWash™360") == "washer__lg__turbowashtm360"
