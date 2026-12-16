"""Tableau extracts: long, tidy, one grain per file, with coordinates on every row."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from airq.aqi import aqi_series, category_series
from airq.clean import is_heating, season


def _period(dates: pd.Series) -> pd.Series:
    return pd.Series(is_heating(dates).to_numpy(), index=dates.index).map(
        {True: "Heating season", False: "Non-heating"}
    )


def hourly_extract(hourly: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    h = hourly.merge(stations[["location_id", "name", "lat", "lon"]], on="location_id")
    out = pd.DataFrame(
        {
            "station_id": h["location_id"],
            "station": h["name"],
            "lat": h["lat"],
            "lon": h["lon"],
            "datetime_local": h["time_local"].astype(str).str[:19],
            "date": h["date"].astype(str),
            "year": h["year"],
            "month": h["month"],
            "hour": h["hour"],
            "weekday": pd.to_datetime(h["date"]).dt.day_name(),
            "season": season(h["month"]),
            "period": _period(pd.to_datetime(h["date"])),
            "pm25": h["pm25"].round(1),
            "quality_flag": h["flag"],
        }
    )
    return out


def daily_extract(
    daily: pd.DataFrame, weather: pd.DataFrame, stations: pd.DataFrame
) -> pd.DataFrame:
    d = daily.merge(stations[["location_id", "name", "lat", "lon"]], on="location_id")
    d = d.merge(weather, on="date", how="left")
    dates = pd.to_datetime(d["date"])
    return pd.DataFrame(
        {
            "station_id": d["location_id"],
            "station": d["name"],
            "lat": d["lat"],
            "lon": d["lon"],
            "date": dates.dt.date.astype(str),
            "year": dates.dt.year,
            "month": dates.dt.month,
            "weekday": dates.dt.day_name(),
            "period": _period(dates),
            "pm25": d["pm25"].round(1),
            "pm25_max_hour": d["pm25_max"].round(1),
            "valid_hours": d["valid_hours"],
            "aqi": aqi_series(d["pm25"]),
            "aqi_category": category_series(d["pm25"]),
            "above_who_24h": (d["pm25"] > 15).where(d["pm25"].notna()),
            "temp_c": d["temp_c"].round(1),
            "wind_ms": d["wind_ms"].round(2),
            "rh_pct": d["rh_pct"].round(0),
        }
    )


def monthly_extract(daily_ex: pd.DataFrame) -> pd.DataFrame:
    g = daily_ex.dropna(subset=["pm25"]).groupby(
        ["station_id", "station", "lat", "lon", "year", "month"]
    )
    out = g.agg(
        mean_pm25=("pm25", "mean"),
        complete_days=("pm25", "size"),
        days_above_who_24h=("above_who_24h", "sum"),
        mean_temp_c=("temp_c", "mean"),
    ).reset_index()
    out["month_start"] = pd.to_datetime(
        dict(year=out["year"], month=out["month"], day=1)
    ).dt.date.astype(str)
    return out.round(1)


def forecast_extract(pred: pd.DataFrame) -> pd.DataFrame:
    out = pred.reset_index().rename(columns={"date": "target_date"})
    out["target_date"] = out["target_date"].dt.date.astype(str)
    return out.round(1)


def write_all(out_dir: Path, frames: dict[str, pd.DataFrame]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, frame in frames.items():
        path = out_dir / f"{name}.csv"
        frame.to_csv(path, index=False, encoding="utf-8")
        written.append(path)
    return written
