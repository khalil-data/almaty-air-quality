"""Turn raw OpenAQ and weather records into clean hourly and daily tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from airq import config

FLAG_OK = "ok"
FLAG_IMPOSSIBLE = "impossible"
FLAG_SPIKE = "spike"
FLAG_STUCK = "stuck"
FLAG_MISSING = "missing"


def to_hourly(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw archive rows to one row per station-hour.

    OpenAQ labels each hourly average with the end of the hour. Shifting back one hour
    labels it with the start, so 08:00 means 08:00 to 09:00, the way people read a clock.
    Clarity sensors report every 17 minutes or so: rounding up to the hour first puts a
    reading at 08:37 into the 08:00 hour, and the hour's readings are then averaged.
    """
    if raw.empty:
        return pd.DataFrame(columns=["location_id", "time_utc", "pm25_raw"])
    end = pd.to_datetime(raw["datetime"], utc=True, format="ISO8601")
    df = pd.DataFrame(
        {
            "location_id": raw["location_id"].astype(int),
            "time_utc": end.dt.ceil("h") - pd.Timedelta(hours=1),
            "pm25_raw": pd.to_numeric(raw["value"], errors="coerce"),
        }
    )
    # Several readings, two sensors or a re-upload can share an hour: their mean stands for it.
    return (
        df.groupby(["location_id", "time_utc"], as_index=False)["pm25_raw"]
        .mean()
        .sort_values(["location_id", "time_utc"])
        .reset_index(drop=True)
    )


def complete_grid(hourly: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Reindex every station onto a full hourly grid so gaps become visible rows."""
    grid = pd.date_range(start, end, freq="h", inclusive="left")
    frames = []
    for loc, grp in hourly.groupby("location_id"):
        g = grp.set_index("time_utc").reindex(grid)
        g.index.name = "time_utc"
        g["location_id"] = loc
        frames.append(g.reset_index())
    return pd.concat(frames, ignore_index=True)[["location_id", "time_utc", "pm25_raw"]]


def flag_spikes(values: pd.Series, ratio: float = 4.0, floor: float = 100.0) -> pd.Series:
    """An hour far above both neighbours is a spike: real smoke builds up over hours.

    The floor keeps ordinary jumps in clean air (5 to 25) from being flagged.
    """
    prev, nxt = values.shift(1), values.shift(-1)
    neighbour_max = pd.concat([prev, nxt], axis=1).max(axis=1)
    return (values > floor) & (values > ratio * neighbour_max)


def flag_stuck(values: pd.Series, run: int = 8) -> pd.Series:
    """Eight or more identical non-zero hours in a row point to a frozen instrument."""
    changed = values.ne(values.shift()).cumsum()
    run_length = values.groupby(changed).transform("size")
    return (run_length >= run) & values.notna() & (values > 0)


def apply_flags(hourly: pd.DataFrame) -> pd.DataFrame:
    df = hourly.copy()
    df["flag"] = FLAG_OK
    df.loc[df["pm25_raw"].isna(), "flag"] = FLAG_MISSING
    impossible = (df["pm25_raw"] < config.PM25_MIN) | (df["pm25_raw"] > config.PM25_MAX)
    df.loc[impossible, "flag"] = FLAG_IMPOSSIBLE

    candidate = df["pm25_raw"].where(df["flag"] == FLAG_OK)
    for _, idx in df.groupby("location_id").groups.items():
        series = candidate.loc[idx]
        df.loc[idx[flag_spikes(series).to_numpy()], "flag"] = FLAG_SPIKE
        df.loc[idx[flag_stuck(series).to_numpy()], "flag"] = FLAG_STUCK

    df["pm25"] = df["pm25_raw"].where(df["flag"] == FLAG_OK).clip(lower=0)
    return df


def add_local_time(df: pd.DataFrame, col: str = "time_utc") -> pd.DataFrame:
    out = df.copy()
    local = out[col].dt.tz_convert(config.TZ)
    out["time_local"] = local
    out["date"] = local.dt.date
    out["hour"] = local.dt.hour
    out["month"] = local.dt.month
    out["year"] = local.dt.year
    out["weekday"] = local.dt.day_of_week
    return out


def is_heating(dates: pd.Series) -> pd.Series:
    """True from 15 October to 15 April inclusive."""
    d = pd.to_datetime(dates)
    md = d.dt.month * 100 + d.dt.day
    start = config.HEATING_START[0] * 100 + config.HEATING_START[1]
    end = config.HEATING_END[0] * 100 + config.HEATING_END[1]
    return (md >= start) | (md <= end)


def season(months: pd.Series) -> pd.Series:
    names = {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Spring",
        4: "Spring",
        5: "Spring",
        6: "Summer",
        7: "Summer",
        8: "Summer",
        9: "Autumn",
        10: "Autumn",
        11: "Autumn",
    }
    return months.map(names)


def daily_pm25(hourly: pd.DataFrame, min_hours: int = config.MIN_HOURS_PER_DAY) -> pd.DataFrame:
    """Daily mean per station, kept only when enough hours are valid."""
    g = hourly.groupby(["location_id", "date"])["pm25"]
    daily = g.agg(pm25="mean", pm25_max="max", valid_hours="count").reset_index()
    daily["complete"] = daily["valid_hours"] >= min_hours
    daily.loc[~daily["complete"], ["pm25", "pm25_max"]] = np.nan
    return daily


def weather_daily(weather: pd.DataFrame) -> pd.DataFrame:
    """Daily weather in local days. Wind direction is averaged as a vector."""
    w = add_local_time(weather)
    rad = np.deg2rad(w["wind_dir_deg"])
    w["u"] = -w["wind_ms"] * np.sin(rad)
    w["v"] = -w["wind_ms"] * np.cos(rad)
    agg = w.groupby("date").agg(
        temp_c=("temp_c", "mean"),
        temp_min_c=("temp_c", "min"),
        rh_pct=("rh_pct", "mean"),
        wind_ms=("wind_ms", "mean"),
        pressure_hpa=("pressure_hpa", "mean"),
        u=("u", "mean"),
        v=("v", "mean"),
        obs=("temp_c", "count"),
    )
    if "blh_m" in w:
        agg["blh_m"] = w.groupby("date")["blh_m"].mean()
    if "source" in w:
        # fetch takes each day whole from one source, so the first row speaks for the day.
        agg["source"] = w.groupby("date")["source"].first()
    agg["wind_dir_deg"] = (np.rad2deg(np.arctan2(-agg["u"], -agg["v"])) + 360) % 360
    # Three-hourly reports give eight a day; fewer than six leaves the daily mean biased.
    agg.loc[agg["obs"] < 6, ["temp_c", "temp_min_c", "rh_pct", "wind_ms", "pressure_hpa"]] = np.nan
    return agg.drop(columns=["u", "v"]).reset_index()
