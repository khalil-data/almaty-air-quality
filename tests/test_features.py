import numpy as np
import pandas as pd

from airq import features


def _daily(n: int = 40) -> pd.DataFrame:
    days = pd.date_range("2024-01-01", periods=n, freq="D")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "pm25": np.arange(1, n + 1, dtype=float),
            "temp_c": rng.normal(0, 5, n),
            "temp_min_c": rng.normal(-5, 5, n),
            "rh_pct": rng.uniform(40, 90, n),
            "wind_ms": rng.uniform(0, 3, n),
            "pressure_hpa": rng.normal(1015, 5, n),
        },
        index=days,
    )


def test_lags_line_up():
    f = features.build_features(_daily())
    row = f.loc["2024-01-10"]
    assert row["pm_today"] == 10
    assert row["pm_lag1"] == 9
    assert row["pm_same_weekday"] == 4  # 2024-01-04, the same weekday as the target 01-11
    assert row[features.TARGET] == 11
    assert row["pm_roll3"] == 9


def test_no_feature_sees_the_target_day():
    base = features.build_features(_daily())
    changed = _daily()
    changed.loc["2024-01-11":, :] = changed.loc["2024-01-11":, :] * 100
    after = features.build_features(changed)
    cols = features.FEATURES
    pd.testing.assert_frame_equal(base.loc[:"2024-01-10", cols], after.loc[:"2024-01-10", cols])


def test_calendar_is_for_tomorrow():
    f = features.build_features(_daily())
    # 2024-01-05 is a Friday; the target day is Saturday.
    assert f.loc["2024-01-05", "weekend_next"] == 1
    assert f.loc["2024-01-06", "weekend_next"] == 1
    assert f.loc["2024-01-07", "weekend_next"] == 0


def test_daily_frame_keeps_missing_days_as_rows():
    pm = pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-01", "2024-01-03"]).date, "pm25": [5.0, 7.0]}
    )
    w = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]).date,
            "temp_c": [1.0, 2.0, 3.0],
        }
    )
    d = features.daily_frame(pm, w)
    assert len(d) == 3
    assert np.isnan(d.loc["2024-01-02", "pm25"])
    f = features.build_features(d)
    assert np.isnan(f.loc["2024-01-03", "pm_lag1"])


def test_model_rows_drop_unusable_days():
    d = _daily()
    d.loc["2024-01-20", "pm25"] = np.nan
    rows = features.model_rows(features.build_features(d))
    assert pd.Timestamp("2024-01-19") not in rows.index  # target missing
    assert pd.Timestamp("2024-01-20") not in rows.index  # today missing
    assert rows[features.TARGET].notna().all()
