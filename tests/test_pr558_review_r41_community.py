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
"""PR #558 review round 41 reproducers: the community store (item 807)."""
from __future__ import annotations

from typing import Any

import pytest

from custom_components.ha_washdata import store_account
from tests.test_item_745_store_counters import _commits, _confirm_session
from tests.test_pr558_review_r39_community import _creates, _HookSession, _NoReply, _real_bridge
from tests.test_pr558_review_r40_community import _BUNDLE, _online_off
from tests.test_store_bridge import bridge  # noqa: F401 - fixture
from tests.test_store_client import _Resp, _client

_PENDING_AT_THRESHOLD = {"confirmCount": {"integerValue": "5"},
                         "status": {"stringValue": "pending"},
                         "brand_lc": {"stringValue": "bosch"}}
_APPROVED = {"confirmCount": {"integerValue": "7"}, "status": {"stringValue": "approved"},
             "brand_lc": {"stringValue": "bosch"}}
_BRAND_DUE = {"status": {"stringValue": "pending"}, "approvedDeviceCount": {"integerValue": "6"}}


class _OptOutOnRead:
    """A ``_confirm_session`` whose ``n``-th read turns consent off as it is answered."""

    def __init__(self, session: Any, consent: dict[str, bool], n: int = 1) -> None:
        self.s, self.consent, self.n = session, consent, n
        real = session.get

        def _get(url, **kw):  # noqa: ANN001, ANN003
            if len(session.gets) + 1 == self.n:
                consent["on"] = False
            return real(url, **kw)

        session.get = _get


# ── 1. confirm_device: no promotion write after an opt-out ───────────────────

@pytest.mark.parametrize(
    ("dev", "brand"),
    [
        # A pending device reaching the threshold: promote + credit, fallback, brand.
        (_PENDING_AT_THRESHOLD, _BRAND_DUE),
        # An approved device: the brand flip retry (r16 B25).
        (_APPROVED, _BRAND_DUE),
    ],
)
async def test_an_opt_out_during_a_confirmation_sends_no_promotion(dev, brand) -> None:  # noqa: ANN001
    consent = {"on": True}
    s = _confirm_session(dev, brand_fields=brand)
    _OptOutOnRead(s, consent, n=1)  # off while the device is read back
    c = _client(s)
    res = await c.confirm_device("rt", "u1", "d1", may_publish=lambda: consent["on"])
    # The confirmation already went out: its result stands.
    assert res is not None and res["confirmed"] is True, res
    assert res["confirmCount"] == int(dev["confirmCount"]["integerValue"])
    assert len(_commits(s)) == 1, _commits(s)  # the confirmation only


async def test_an_opt_out_after_a_refused_credit_sends_no_fallback() -> None:
    consent = {"on": True}
    s = _confirm_session(_PENDING_AT_THRESHOLD, brand_fields=_BRAND_DUE)
    real_post = s.post

    def _post(url, **kw):  # noqa: ANN001, ANN003
        writes = (kw.get("json") or {}).get("writes") or []
        if len(writes) == 2 and "updateMask" in writes[0]:  # promote + credit
            consent["on"] = False
            s.posts.append((url, kw))
            return _Resp(403, {"error": {"status": "PERMISSION_DENIED"}})
        return real_post(url, **kw)

    s.post = _post
    c = _client(s)
    res = await c.confirm_device("rt", "u1", "d1", may_publish=lambda: consent["on"])
    assert res is not None and res["status"] == "pending", res
    assert len(_commits(s)) == 2  # confirmation, promote + credit; no fallback, no brand


async def test_an_opt_out_during_sign_in_sends_no_confirmation() -> None:
    consent = {"on": True}

    def hook(url, _writes):  # noqa: ANN001
        if "securetoken" in url:
            consent["on"] = False
            return _Resp(200, {"id_token": "T", "expires_in": "3600"})
        return None

    s = _HookSession(hook)
    c = _client(s)
    assert await c.confirm_device("rt", "u1", "d1", may_publish=lambda: consent["on"]) is None
    assert _commits(s) == []


async def test_the_bridge_confirmation_asks_for_live_consent(bridge) -> None:  # noqa: F811
    """End to end: online features turned off while the confirmation's device
    read was answered; no promotion write follows."""
    br, _ps, hass = bridge
    s = _confirm_session(_PENDING_AT_THRESHOLD, brand_fields=_BRAND_DUE)
    real = s.get

    def _get(url, **kw):  # noqa: ANN001, ANN003
        _online_off(hass)
        return real(url, **kw)

    s.get = _get
    br._client = _client(s)  # noqa: SLF001
    await store_account.async_set_account(hass, {"refresh_token": "rt", "uid": "u1"})
    res = await br.confirm_device("d1")
    assert res.get("confirmed") is True, res
    assert len(_commits(s)) == 1


# ── 3. a cancel during a failed sign-in reads as the cancel ──────────────────

def _failing_sign_in(flag: dict[str, bool], cancel: bool):  # noqa: ANN202
    def hook(url, _writes):  # noqa: ANN001
        if "securetoken" in url:
            flag["on"] = cancel
            return _Resp(400, {"error": {"message": "TOKEN_EXPIRED"}})
        return None
    return hook


@pytest.mark.parametrize("cancel", [True, False])
async def test_a_bundle_cancelled_during_a_failed_sign_in_reads_cancelled(cancel: bool) -> None:
    flag = {"on": False}
    c = _client(_HookSession(_failing_sign_in(flag, cancel)))
    res = await c.upload_device_bundle(
        "rt", "u1", None, *_BUNDLE, should_cancel=lambda: flag["on"])
    if cancel:
        assert res.get("cancelled") is True and res["errors"] == [], res
    else:
        # Nobody cancelled: the sign-in failure stays the reason.
        assert not res.get("cancelled") and "sign-in" in res["errors"][0], res


@pytest.mark.parametrize("cancel", [True, False])
async def test_a_single_share_cancelled_during_a_failed_sign_in_reads_cancelled(
    bridge, cancel: bool,  # noqa: F811
) -> None:
    flag = {"on": False}
    br, _ps, _hass, s, (cid,) = await _real_bridge(bridge, _failing_sign_in(flag, cancel))
    s._post_queue.clear()  # noqa: SLF001 - the hook answers the sign-in
    res = await br.share_cycle(cid, "Cotton 40", "Bosch", "WAT", "washer",
                               should_cancel=lambda: flag["on"])
    if cancel:
        assert res == {"cancelled": True}, res
    else:
        assert res.get("error") == "upload_failed" and "sign-in" in str(res.get("detail")), res


# ── 4. a single share of a cycle the store already had says so ───────────────

@pytest.mark.parametrize(
    ("counted", "retry", "expect"),
    [
        # A confirmed new create keeps the success message.
        (lambda: _Resp(200, {}), None, "shared"),
        # The store refused the first write as already there: a duplicate.
        (lambda: _Resp(409, "ALREADY_EXISTS"), None, "already"),
        # No answer, then the retry found it: maybe this upload's own write, read as
        # shared as the bundle reads it (round 40).
        (_NoReply, lambda: _Resp(409, "ALREADY_EXISTS"), "shared"),
    ],
)
async def test_a_single_share_reports_what_the_store_answered(
    bridge, counted, retry, expect: str,  # noqa: ANN001, F811
) -> None:
    def hook(_url, writes):  # noqa: ANN001
        if _creates(writes, "cycles"):
            return counted() if len(writes) > 1 else retry()
        return None

    br, ps, _hass, _s, (cid,) = await _real_bridge(bridge, hook)
    res = await br.share_cycle(cid, "Cotton 40", "Bosch", "WAT", "washer")
    store_id = res.get("store_cycle_id")
    assert store_id, res
    if expect == "already":
        assert res == {"store_cycle_id": store_id, "already_shared": True,
                       "program": "Cotton 40"}, res
    else:
        assert res == {"store_cycle_id": store_id}, res
    # Every outcome keeps the local marker.
    share = (ps.find_stored_cycle(cid)[0] or {}).get("store_share") or {}
    assert share.get("cycle_id") == store_id
