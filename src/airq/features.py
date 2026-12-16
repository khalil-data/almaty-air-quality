"""Features for the next-day forecast.

Every feature on row t uses only what is known by the end of day t: today's and past
PM2.5, today's observed weather, and the calendar of tomorrow. Tomorrow's weather is left
out on purpose; using observed weather from the future would flatter the model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from airq.clean import is_heating

WEATHER_FEATURES = ["temp_c", "temp_min_c", "rh_pct", "wind_ms", "pressure_hpa"]
LAG_FEATURES = ["pm_today", "pm_lag1", "pm_lag2", "pm_same_weekday", "pm_roll3", "pm_roll7"]
CHANGE_FEATURES = ["temp_change", "pressure_change"]
CALENDAR_FEATURES = ["dow_sin", "dow_cos", "doy_sin", "doy_cos", "heating_next", "weekend_next"]
FEATURES = LAG_FEATURES + WEATHER_FEATURES + CHANGE_FEATURES + CALENDAR_FEATURES
TARGET = "pm_next"


def daily_frame(pm_daily: pd.DataFrame, weather_daily: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar day, with gaps kept as NaN rather than dropped.

    Dropping missing days would make 'yesterday' silently mean 'the last day we have'.
    """
    pm = pm_daily.assign(date=pd.to_datetime(pm_daily["date"])).set_index("date")["pm25"]
    days = pd.date_range(pm.index.min(), pm.index.max(), freq="D", name="date")
    w = weather_daily.assign(date=pd.to_datetime(weather_daily["date"])).set_index("date")
    out = pd.DataFrame(index=days)
    out["pm25"] = pm.reindex(days)
    return out.join(w.reindex(columns=WEATHER_FEATURES), how="left")


def cyclical(values: pd.Series | np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    angle = 2 * np.pi * np.asarray(values, dtype=float) / period
    return np.sin(angle), np.cos(angle)


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy()
    pm = df["pm25"]
    df["pm_today"] = pm
    df["pm_lag1"] = pm.shift(1)
    df["pm_lag2"] = pm.shift(2)
    # Tomorrow's weekday one week earlier: t + 1 - 7.
    df["pm_same_weekday"] = pm.shift(6)
    df["pm_roll3"] = pm.rolling(3, min_periods=2).mean()
    df["pm_roll7"] = pm.rolling(7, min_periods=4).mean()
    df["temp_change"] = df["temp_c"].diff()
    df["pressure_change"] = df["pressure_hpa"].diff()

    nxt = df.index + pd.Timedelta(days=1)
    df["dow_sin"], df["dow_cos"] = cyclical(nxt.day_of_week, 7)
    df["doy_sin"], df["doy_cos"] = cyclical(nxt.day_of_year, 365.25)
    df["heating_next"] = is_heating(pd.Series(nxt)).astype(int).to_numpy()
    df["weekend_next"] = (nxt.day_of_week >= 5).astype(int)
    df[TARGET] = pm.shift(-1)
    return df


def model_rows(features: pd.DataFrame) -> pd.DataFrame:
    """Rows where the target, today's PM2.5 and the same-weekday value all exist.

    Both baselines need those, so every model is scored on exactly the same days.
    """
    need = [TARGET, "pm_today", "pm_same_weekday"]
    return features.dropna(subset=need)
