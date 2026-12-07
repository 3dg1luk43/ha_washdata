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
"""Item 747: store ids from Home Assistant and from the website must be identical.

Until 0.6.3 ``normalize_token`` turned accents into '-' and dropped non-Latin letters,
while the store's ``lib/ids.js`` strips the accent and keeps every letter: "Vorwäsche"
was ``vorwa-sche`` here and ``vorwasche`` there, one program under two ids (93 programs
in the HA form, 3 already split, store audit 2026-12-03). The fixture is the same file
the store repo tests (test/fixtures/store_id_vectors.json), generated from lib/ids.js.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from custom_components.ha_washdata import store_client as sc
from custom_components.ha_washdata.store_client import StoreClient

VECTORS = json.loads((Path(__file__).parent / "fixtures" / "store_id_vectors.json").read_text("utf-8"))


@pytest.mark.parametrize("name,token", sorted(VECTORS["tokens"].items()))
def test_token_matches_the_store(name, token):
    assert sc.normalize_token(name) == token


@pytest.mark.parametrize("row", VECTORS["ids"], ids=lambda r: r["program"])
def test_device_and_profile_ids_match_the_store(row):
    d = sc.device_id(row["applianceType"], row["brand"], row["model"])
    assert d == row["device_id"]
    assert sc.profile_id(d, row["program"]) == row["profile_id"]


def test_the_reported_splits_now_converge():
    assert sc.normalize_token("+Vorwäsche") == sc.normalize_token("Vorwasche") == "vorwasche"
    assert sc.normalize_token("Spülen") == "spulen"
    assert sc.normalize_token("Bawełna") == "bawełna"


@pytest.mark.parametrize("field,value", [("program", "🌡️"), ("model", "---"), ("brand", "!!")])
async def test_name_without_letters_or_digits_is_refused(field, value):
    """Such a name has an empty token, so every one of them would share one id."""
    session = MagicMock()
    c = StoreClient(MagicMock(), project_id="washdata-store", api_key="KEY", session=session)

    async def _token(_rt):
        return "T"
    c.ensure_id_token = _token
    meta = {"applianceType": "washer", "brand": "Bosch", "model": "WAT28660", "program": "Cotton 40", field: value}
    res = await c.upload_reference_cycle("rt", "u1", "A", meta, [[0, 1], [60, 0]], {}, 2, return_status=True)
    assert res == {"id": None, "created": False}
    assert "letter or digit" in (c.last_error() or "")
    # PR #558 review: a code and the name for the panel's own message, not English.
    assert c.last_refusal() == {"error": "no_letter_or_digit", "value": value}
    session.post.assert_not_called()


async def test_a_bundle_with_a_name_without_letters_is_refused_before_any_write():
    """PR #558 review: refused as a whole with the panel's code, as a name not in
    English is (item 751), instead of English text per item."""
    session = MagicMock()
    c = StoreClient(MagicMock(), project_id="washdata-store", api_key="KEY", session=session)

    async def _token(_rt):
        return "T"
    c.ensure_id_token = _token
    items = [{"program": "Cotton 40", "cycles": []}, {"program": "!!!", "cycles": []}]
    res = await c.upload_device_bundle(
        "rt", "u1", "A", {"applianceType": "washer", "brand": "Bosch", "model": "WAT28660"}, items,
    )
    assert res["ok"] is False and res["error"] == "no_letter_or_digit" and res["value"] == "!!!"
    session.post.assert_not_called()
