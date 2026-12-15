"""Discussion #562: ``trace_codec`` parsed compact store text with ``orjson``
imported directly instead of Home Assistant's own loader, so it would not follow
a JSON backend Core swaps in. It now reads with ``homeassistant.util.json``'s
``json_loads``, as it already writes with Core's ``json_bytes``."""
from __future__ import annotations

from homeassistant.util import json as ha_json

from custom_components.ha_washdata import trace_codec


def test_the_codec_reads_with_home_assistants_loader() -> None:
    assert trace_codec._json_loads is ha_json.json_loads  # noqa: SLF001


def test_a_compact_field_still_round_trips() -> None:
    value = [[0.0, 1.5], [30.0, -0.0], [60.0, 2]]
    text = trace_codec.encode_value(value)
    assert isinstance(text, str)
    assert trace_codec.decode_value(text, list) == value
    assert trace_codec.decode_value("not json", list) == "not json"
