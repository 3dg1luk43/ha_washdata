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
"""Register item 753 (PR #558 review): the anti-crease finalise wrote the
uncapped tail floor back after ``_finish_cycle`` had capped it at
``anti_wrinkle_max_power``, so a 250 W tail plateau gave a 500 W floor and a
next wash heating at 450 W never reached the anti-wrinkle exit."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from custom_components.ha_washdata.const import STATE_ANTI_WRINKLE, STATE_RUNNING, STATE_STARTING

from tests.test_item_753_finish import WASH_S, _Run


def test_the_finalise_keeps_the_capped_floor() -> None:
    r = _Run("dryer", anti_wrinkle_enabled=True, anti_wrinkle_max_power=400.0)
    try:
        r.feed(2000.0, WASH_S)
        r.feed(250.0, WASH_S + 300)
        ts = datetime(2026, 9, 1, 10, 0, tzinfo=timezone.utc) + timedelta(seconds=r.t)
        with patch.object(type(r.det), "_is_anticrease_tail", return_value=True):
            assert r.det._maybe_finalize_anticrease_tail(ts)
        assert r.det.state == STATE_ANTI_WRINKLE
        assert r.det._anticrease_tail_floor_w == 400.0
        r.feed(450.0, r.t + 900)
        assert r.det.state in (STATE_STARTING, STATE_RUNNING)
    finally:
        r.close()
