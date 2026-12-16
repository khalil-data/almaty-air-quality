import numpy as np
import pandas as pd

from airq import analysis


def _daily(values: list[float], start: str = "2024-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(values), freq="D", name="date")
    return pd.DataFrame({"pm25": values, "temp_c": -5.0, "wind_ms": 0.5}, index=idx)


def test_episodes_split_on_missing_days():
    d = _daily([80, 90, np.nan, 100, 10, 120])
    ep = analysis.episodes(d, level=75)
    assert len(ep) == 3
    assert ep.iloc[0]["peak_day_pm25"] == 120
    assert ep["days"].tolist() == [1, 1, 2]


def test_who_by_year_counts_only_measured_days():
    d = _daily([10, 20, np.nan, 30])
    row = analysis.who_by_year(d).iloc[0]
    assert row["complete_days"] == 3
    assert row["days_above_who_24h"] == 2
    assert row["share_above_who_24h_pct"] == 66.7


def test_shoulder_window_hits_both_switch_dates():
    idx = pd.DatetimeIndex(["2024-03-15", "2024-04-15", "2024-07-01", "2024-10-20"])
    assert analysis.shoulder(idx).tolist() == [False, True, False, True]


def test_pct_converts_log_points():
    assert np.isclose(analysis.pct(np.log(1.5)), 50.0)


def test_heating_effect_recovers_a_known_gap():
    rng = np.random.default_rng(3)
    idx = pd.date_range("2021-01-01", "2024-12-31", freq="D")
    temp = 12 - 14 * np.cos(2 * np.pi * idx.day_of_year / 365.25) + rng.normal(0, 3, len(idx))
    daily = pd.DataFrame(
        {
            "temp_c": temp,
            "wind_ms": rng.uniform(0.2, 2, len(idx)),
            "rh_pct": rng.uniform(30, 90, len(idx)),
            "pressure_hpa": rng.normal(1015, 6, len(idx)),
        },
        index=idx,
    )
    heating = analysis.is_heating(pd.Series(idx, index=idx)).to_numpy()
    log_pm = 2.5 + 0.4 * heating - 0.03 * daily["temp_c"] + rng.normal(0, 0.2, len(idx))
    daily["pm25"] = np.exp(log_pm)
    effect = analysis.heating_effect(analysis.prepare_daily(daily))["weather"]
    assert effect.ci_low < 0.4 < effect.ci_high


def test_official_benchmark_difference():
    who = pd.DataFrame(
        {"year": [2023, 2024], "complete_days": [300, 340], "mean_pm25": [25.9, 24.1]}
    )
    official = pd.DataFrame({"year": [2024], "pm25_official": [30.0]})
    out = analysis.official_benchmark(who, official)
    assert out["difference"].tolist() == [-5.9]
