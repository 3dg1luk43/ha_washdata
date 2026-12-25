"""#581: the derived Start / Stop Threshold defaults carry no float noise.

`default_stop_threshold_w(3)` was ``3 * 0.6 = 1.7999999999999998`` and the Playground
showed that verbatim; `default_start_threshold_w(12.3)` was 13.530000000000001.
"""

from __future__ import annotations

import pytest

from custom_components.ha_washdata.const import CONF_MIN_POWER
from custom_components.ha_washdata.detector_config import (
    build_detector_config,
    default_start_threshold_w,
    default_stop_threshold_w,
)


@pytest.mark.parametrize(
    ("min_power", "expected"),
    [(3, 1.8), (6, 3.6), (9, 5.4), (12.3, 7.38)],
)
def test_default_stop_threshold_is_rounded(min_power: float, expected: float) -> None:
    value = default_stop_threshold_w(min_power)
    assert value == expected
    assert repr(value) == repr(expected)


@pytest.mark.parametrize(
    ("min_power", "expected"),
    [(3, 4.0), (6, 7.0), (9, 10.0), (12.3, 13.53)],
)
def test_default_start_threshold_is_rounded(min_power: float, expected: float) -> None:
    value = default_start_threshold_w(min_power)
    assert value == expected
    assert repr(value) == repr(expected)


def test_built_config_uses_the_rounded_defaults() -> None:
    cfg = build_detector_config({CONF_MIN_POWER: 3}, {}, "dishwasher")
    assert repr(cfg.stop_threshold_w) == "1.8"
    cfg = build_detector_config({CONF_MIN_POWER: 12.3}, {}, "washing_machine")
    assert repr(cfg.start_threshold_w) == "13.53"
