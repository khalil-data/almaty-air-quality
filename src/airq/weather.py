"""Weather for Almaty.

Default: NOAA Integrated Surface Database (ISD), station 36870 "Almaty", observed every
three hours. NOAA retired ISD after 24 August 2025 and no longer serves it from the NCEI
website; the frozen archive stays on AWS, which is where it is read from. Days that ISD
misses come from Open-Meteo's reanalysis archive, which is modelled rather than measured,
so every row keeps a `source` column saying which one it is.
"""

from __future__ import annotations

import io
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from airq import config
from airq.http import Http

WEATHER_COLUMNS = ["temp_c", "dewpoint_c", "rh_pct", "wind_ms", "wind_dir_deg", "pressure_hpa"]


def _isd_value(field: pd.Series, missing: str, scale: float) -> pd.Series:
    """ISD packs value and quality code as 'value,quality'. Keep values that passed QC."""
    parts = field.fillna(f"{missing},9").astype(str).str.split(",", expand=True)
    value, quality = parts[0], parts[1]
    ok = (value != missing) & quality.isin(["0", "1", "4", "5", "9", "A", "C", "I", "M", "P", "R"])
    return pd.to_numeric(value.where(ok), errors="coerce") / scale


def relative_humidity(temp_c: pd.Series, dewpoint_c: pd.Series) -> pd.Series:
    """Magnus formula. Accurate to about 1 % RH in the range Almaty sees."""
    a, b = 17.625, 243.04
    return 100 * np.exp(a * dewpoint_c / (b + dewpoint_c) - a * temp_c / (b + temp_c))


ISD_REQUIRED = ("DATE", "WND", "TMP", "DEW", "SLP")


class NotIsdError(ValueError):
    """The bytes are not an ISD CSV file: an HTML page, an error message or nothing."""


def parse_isd(raw: bytes | None) -> pd.DataFrame:
    if not raw or not raw.strip():
        raise NotIsdError("empty response")
    head = raw[:300].lstrip().lower()
    if head.startswith((b"<", b"{")):
        raise NotIsdError("got HTML or JSON, not CSV")
    try:
        df = pd.read_csv(io.BytesIO(raw), dtype=str)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise NotIsdError(f"unreadable CSV ({exc})") from exc
    missing = [c for c in ISD_REQUIRED if c not in df.columns]
    if missing:
        raise NotIsdError(f"no {', '.join(missing)} column")
    wnd = df["WND"].fillna("999,9,9,9999,9").str.split(",", expand=True)
    direction = pd.to_numeric(wnd[0].where((wnd[0] != "999") & (wnd[1] != "9")), errors="coerce")
    speed_ok = (wnd[3] != "9999") & ~wnd[4].isin(["2", "3", "6", "7"])
    speed = pd.to_numeric(wnd[3].where(speed_ok), errors="coerce") / 10
    # Gusts above 30 m/s are typos in synoptic reports for a sheltered valley city.
    speed = speed.where(speed <= 30)
    out = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(df["DATE"], utc=True),
            "temp_c": _isd_value(df["TMP"], "+9999", 10),
            "dewpoint_c": _isd_value(df["DEW"], "+9999", 10),
            "wind_ms": speed,
            "wind_dir_deg": direction,
            "pressure_hpa": _isd_value(df["SLP"], "99999", 10),
        }
    )
    # A few rows carry sentinel values with a passing QC code; no Almaty reading is near 70 °C.
    for col in ("temp_c", "dewpoint_c"):
        out.loc[out[col].abs() > 70, col] = np.nan
    out["rh_pct"] = relative_humidity(out["temp_c"], out["dewpoint_c"]).clip(0, 100)
    out = out.drop_duplicates("time_utc").sort_values("time_utc").reset_index(drop=True)
    return out[["time_utc", *WEATHER_COLUMNS]]


def isd_year(
    http: Http, station: str, year: int, sources: tuple[str, ...] = (config.ISD_ARCHIVE,)
) -> pd.DataFrame | None:
    """One year of ISD, from the first source that sends a file that parses.

    A source can answer with an HTML page and status 200, so a file only counts once it
    parses. A bad file is dropped from the cache, or every later run would trip on it too.
    """
    for base in sources:
        url = f"{base}/{year}/{station}.csv"
        try:
            raw = http.get_bytes(url, not_found_ok=True)
        except (requests.RequestException, RuntimeError) as exc:
            print(f"  weather: {url} failed ({exc.__class__.__name__}), trying the next source")
            continue
        if raw is None:
            continue
        try:
            return parse_isd(raw)
        except NotIsdError as exc:
            http.forget(url)
            print(f"  weather: {url} is not an ISD file ({exc}), trying the next source")
    return None


def fetch_isd(
    http: Http,
    station: str = config.WEATHER_STATION_ID,
    start: date | None = None,
    end: date | None = None,
) -> pd.DataFrame:
    start = start or config.STUDY_START
    end = end or config.STUDY_END
    frames = []
    for year in range(start.year, end.year + 1):
        frame = isd_year(http, station, year)
        if frame is not None:
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["time_utc", *WEATHER_COLUMNS])
    df = pd.concat(frames, ignore_index=True)
    lo = pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=1)
    hi = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=2)
    return df[(df["time_utc"] >= lo) & (df["time_utc"] < hi)].reset_index(drop=True)


OPEN_METEO_VARS = {
    "temperature_2m": "temp_c",
    "dew_point_2m": "dewpoint_c",
    "relative_humidity_2m": "rh_pct",
    "wind_speed_10m": "wind_ms",
    "wind_direction_10m": "wind_dir_deg",
    # Sea-level pressure, the same quantity as ISD's SLP, so both sources share one scale.
    "pressure_msl": "pressure_hpa",
    "boundary_layer_height": "blh_m",
}


def parse_open_meteo(payload: dict) -> pd.DataFrame:
    hourly = payload["hourly"]
    df = pd.DataFrame({new: hourly.get(old) for old, new in OPEN_METEO_VARS.items()})
    df.insert(0, "time_utc", pd.to_datetime(hourly["time"], utc=True))
    return df


def fetch_open_meteo(
    http: Http, start: date | None = None, end: date | None = None
) -> pd.DataFrame:
    start = start or config.STUDY_START
    end = end or config.STUDY_END
    # Almaty days start at 18:00 or 19:00 UTC the day before, so ask for one day each side.
    params = {
        "latitude": config.ALMATY_LAT,
        "longitude": config.ALMATY_LON,
        "start_date": (start - timedelta(days=1)).isoformat(),
        "end_date": (end + timedelta(days=1)).isoformat(),
        "hourly": ",".join(OPEN_METEO_VARS),
        "wind_speed_unit": "ms",
        "timezone": "GMT",
    }
    return parse_open_meteo(json.loads(http.get_bytes(config.OPEN_METEO_ARCHIVE, params)))


def local_dates(times: pd.Series) -> pd.Series:
    return pd.to_datetime(times, utc=True).dt.tz_convert(config.TZ).dt.date


def isd_days(isd: pd.DataFrame, min_obs: int = 6) -> set[date]:
    """Local days with enough ISD temperature reports to trust a daily mean."""
    if isd.empty:
        return set()
    counts = isd.dropna(subset=["temp_c"]).groupby(local_dates(isd["time_utc"])).size()
    return set(counts[counts >= min_obs].index)


def combine(isd: pd.DataFrame, modelled: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Measured ISD weather where it is good enough, Open-Meteo for every other day."""
    keep = isd_days(isd)
    parts = []
    if not isd.empty:
        parts.append(isd[local_dates(isd["time_utc"]).isin(keep)].assign(source="isd"))
    if not modelled.empty:
        day = local_dates(modelled["time_utc"])
        fill = (~day.isin(keep)) & (day >= start) & (day <= end)
        parts.append(modelled[fill].assign(source="open-meteo"))
    if not parts:
        return pd.DataFrame(columns=["time_utc", *WEATHER_COLUMNS, "source"])
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values("time_utc").reset_index(drop=True)


def missing_days(weather: pd.DataFrame, start: date, end: date) -> list[date]:
    have = isd_days(weather)
    return [d.date() for d in pd.date_range(start, end) if d.date() not in have]


def day_ranges(days: list[date]) -> list[tuple[date, date]]:
    """Collapse sorted days into runs of consecutive days."""
    runs: list[tuple[date, date]] = []
    for d in sorted(days):
        if runs and d - runs[-1][1] == timedelta(days=1):
            runs[-1] = (runs[-1][0], d)
        else:
            runs.append((d, d))
    return runs
