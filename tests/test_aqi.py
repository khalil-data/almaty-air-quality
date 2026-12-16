import math

import pandas as pd
import pytest

from airq.aqi import aqi, aqi_series, category, truncate


@pytest.mark.parametrize(
    ("conc", "expected"),
    [
        (0.0, 0),
        (9.0, 50),
        (9.1, 51),
        (35.4, 100),
        (35.5, 101),
        (55.4, 150),
        (55.5, 151),
        (125.4, 200),
        (125.5, 201),
        (225.4, 300),
        (225.5, 301),
        (325.4, 500),
        (400.0, 500),
    ],
)
def test_breakpoint_edges(conc, expected):
    assert aqi(conc) == expected


def test_truncates_instead_of_rounding():
    # 9.09 truncates to 9.0 (Good); rounding would give 9.1 (Moderate).
    assert truncate(9.09) == 9.0
    assert aqi(9.09) == 50


def test_mid_band_interpolation():
    # (100 - 51) / (35.4 - 9.1) * (20 - 9.1) + 51 = 71.3 -> 71
    assert aqi(20.0) == 71


def test_categories():
    assert category(5) == "Good"
    assert category(30) == "Moderate"
    assert category(40) == "Unhealthy for Sensitive Groups"
    assert category(100) == "Unhealthy"
    assert category(200) == "Very Unhealthy"
    assert category(300) == "Hazardous"


def test_missing_and_negative_give_none():
    assert aqi(math.nan) is None
    assert aqi(-1) is None
    assert category(math.nan) is None


def test_series_keeps_missing():
    out = aqi_series(pd.Series([12.0, None]))
    assert out.iloc[0] == 56
    assert pd.isna(out.iloc[1])
