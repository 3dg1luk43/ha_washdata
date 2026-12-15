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
"""PR #558 review round 42 reproducers: the community store (item 812)."""
from __future__ import annotations

from tests.test_item_745_store_counters import _commits, _confirm_session
from tests.test_pr558_review_r41_community import (
    _APPROVED, _BRAND_DUE, _PENDING_AT_THRESHOLD, _OptOutOnRead,
)
from tests.test_store_client import _Resp, _Session, _client


def _config_reads(session: _Session) -> list[str]:
    return [url for url, _kw in session.gets if url.endswith("/config/site")]


# ── 1. confirmation: no Store read after an opt-out ──────────────────────────

async def test_an_opt_out_during_the_brand_read_sends_no_config_read() -> None:
    """The config read that failed earlier left no cache: the brand step must not
    send a fresh one once consent is gone."""
    consent = {"on": True}
    s = _Session()
    s.queue_get(_Resp(200, {"name": ".../brands/bosch", "fields": _BRAND_DUE}))
    _OptOutOnRead(s, consent, n=1)  # off while the brand is read
    c = _client(s)
    await c._maybe_promote_brand("T", "bosch", lambda: consent["on"])  # noqa: SLF001
    assert _config_reads(s) == [], s.gets
    assert _commits(s) == []


async def test_a_confirmation_whose_config_read_failed_reads_nothing_after_an_opt_out() -> None:
    """End to end: the threshold read failed (nothing cached), the device is
    promoted with its credit, consent goes while the brand is read."""
    consent = {"on": True}
    s = _Session()
    s.queue_post(_Resp(200, {"id_token": "T", "expires_in": "3600"}))  # token
    s.queue_post(_Resp(200, {}))                                        # confirmation
    s.queue_get(_Resp(200, {"name": ".../devices/d1", "fields": _PENDING_AT_THRESHOLD}))
    s.queue_get(_Resp(503, {}))                                         # config: failed
    s.queue_post(_Resp(200, {}))                                        # promote + credit
    s.queue_get(_Resp(200, {"name": ".../brands/bosch", "fields": _BRAND_DUE}))
    _OptOutOnRead(s, consent, n=3)  # off while the brand is read
    c = _client(s)
    res = await c.confirm_device("rt", "u1", "d1", may_publish=lambda: consent["on"])
    assert res is not None and res["status"] == "approved", res  # what went up stands
    assert len(_config_reads(s)) == 1, s.gets  # the failed one only
    assert len(s.gets) == 3
    assert len(_commits(s)) == 2  # confirmation, promote + credit; no brand flip


async def test_an_opt_out_during_the_read_back_sends_no_config_read() -> None:
    """The confirmation's own threshold read is a follow-up too: an opt-out while
    the device is read back stops it; the confirmation's result stands."""
    for dev in (_PENDING_AT_THRESHOLD, _APPROVED):
        consent = {"on": True}
        s = _confirm_session(dev, brand_fields=_BRAND_DUE)
        _OptOutOnRead(s, consent, n=1)  # off while the device is read back
        c = _client(s)
        res = await c.confirm_device("rt", "u1", "d1", may_publish=lambda: consent["on"])
        assert res == {"confirmed": True,
                       "confirmCount": int(dev["confirmCount"]["integerValue"]),
                       "status": dev["status"]["stringValue"]}, res
        assert _config_reads(s) == [], s.gets
        assert len(s.gets) == 1 and len(_commits(s)) == 1
