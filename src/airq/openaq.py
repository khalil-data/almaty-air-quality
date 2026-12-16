"""OpenAQ access.

Station discovery uses the v3 API (needs a key). Older measurements come from the OpenAQ
open data archive on AWS, which holds the same records as daily files, needs no key and
is not rate limited. The archive stops updating at some point for each station; the days
after its last file come from the v3 measurements endpoint instead.
"""

from __future__ import annotations

import gzip
import io
import json
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd

from airq import config
from airq.http import Http

S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
LOCATION_COLUMNS = [
    "location_id",
    "name",
    "provider",
    "is_monitor",
    "lat",
    "lon",
    "parameters",
    "first_utc",
    "last_utc",
]


def parse_locations(payload: dict) -> pd.DataFrame:
    """Flatten a /v3/locations response into one row per location."""
    rows = []
    for loc in payload.get("results", []):
        params = sorted({s["parameter"]["name"] for s in loc.get("sensors", [])})
        coords = loc.get("coordinates") or {}
        first = (loc.get("datetimeFirst") or {}).get("utc")
        last = (loc.get("datetimeLast") or {}).get("utc")
        rows.append(
            {
                "location_id": loc["id"],
                "name": loc.get("name"),
                "provider": (loc.get("provider") or {}).get("name"),
                "is_monitor": bool(loc.get("isMonitor")),
                "lat": coords.get("latitude"),
                "lon": coords.get("longitude"),
                "parameters": ",".join(params),
                "first_utc": first,
                "last_utc": last,
            }
        )
    return pd.DataFrame(rows, columns=LOCATION_COLUMNS)


def find_locations(http: Http, bbox: tuple[float, float, float, float]) -> pd.DataFrame:
    """Every OpenAQ location inside the box, across all pages."""
    frames = []
    page = 1
    while True:
        params = {"bbox": ",".join(map(str, bbox)), "limit": 1000, "page": page}
        payload = json.loads(http.get_bytes(f"{config.OPENAQ_API}/locations", params, cache=False))
        frame = parse_locations(payload)
        frames.append(frame)
        if len(frame) < 1000:
            break
        page += 1
    return pd.concat(frames, ignore_index=True) if frames else parse_locations({})


def parse_s3_listing(xml_bytes: bytes) -> tuple[list[str], str | None]:
    root = ET.fromstring(xml_bytes)
    keys = [el.text or "" for el in root.findall("s3:Contents/s3:Key", S3_NS)]
    token = root.findtext("s3:NextContinuationToken", default=None, namespaces=S3_NS)
    return keys, token


def archive_keys(http: Http, location_id: int, year: int) -> list[str]:
    prefix = f"records/csv.gz/locationid={location_id}/year={year}/"
    keys: list[str] = []
    token: str | None = None
    while True:
        params: dict[str, object] = {"list-type": 2, "prefix": prefix}
        if token:
            params["continuation-token"] = token
        page, token = parse_s3_listing(http.get_bytes(config.OPENAQ_ARCHIVE + "/", params))
        keys.extend(page)
        if not token:
            return keys


def key_date(key: str) -> date:
    stamp = key.rsplit("-", 1)[-1].split(".")[0]
    return date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8]))


def parse_archive_file(raw: bytes) -> pd.DataFrame:
    text = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    return pd.read_csv(io.BytesIO(text), encoding="utf-8")


def fetch_archive(
    http: Http,
    location_id: int,
    start: date | None = None,
    end: date | None = None,
    parameter: str | Sequence[str] = config.PM25_PARAMETER,
    workers: int = 16,
) -> pd.DataFrame:
    """All records of the given parameters for one location between two dates, inclusive."""
    wanted = [parameter] if isinstance(parameter, str) else list(parameter)
    start = start or config.STUDY_START
    end = end or config.STUDY_END
    keys = [
        k
        for year in range(start.year, end.year + 1)
        for k in archive_keys(http, location_id, year)
        if start <= key_date(k) <= end
    ]

    def load(key: str) -> pd.DataFrame:
        return parse_archive_file(http.get_bytes(f"{config.OPENAQ_ARCHIVE}/{key}"))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = list(pool.map(load, keys))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df[df["parameter"].isin(wanted)].reset_index(drop=True)


ARCHIVE_COLUMNS = [
    "location_id",
    "sensors_id",
    "location",
    "datetime",
    "lat",
    "lon",
    "parameter",
    "units",
    "value",
]


def last_local_day(raw: pd.DataFrame) -> date | None:
    """The last Almaty calendar day with a reading in archive-shaped rows."""
    if raw.empty:
        return None
    hour_end = pd.to_datetime(raw["datetime"], utc=True, format="ISO8601")
    start = (hour_end - pd.Timedelta(hours=1)).dt.tz_convert(config.TZ)
    return start.dt.date.max()


def location_meta(api: Http, location_id: int) -> dict:
    payload = json.loads(api.get_bytes(f"{config.OPENAQ_API}/locations/{location_id}", cache=False))
    frame = parse_locations(payload)
    if frame.empty:
        return {"location": str(location_id), "lat": None, "lon": None}
    row = frame.iloc[0]
    return {"location": row["name"], "lat": row["lat"], "lon": row["lon"]}


def parse_sensor_id(payload: dict, parameter: str = config.PM25_PARAMETER) -> int | None:
    """The first sensor at a location that measures `parameter`."""
    for sensor in payload.get("results", []):
        if (sensor.get("parameter") or {}).get("name") == parameter:
            return int(sensor["id"])
    return None


def parse_measurements(
    payload: dict, location_id: int, sensor_id: int, meta: dict, parameter: str
) -> pd.DataFrame:
    """A /v3/sensors/{id}/measurements page in the same shape as the archive files.

    The archive stamps each hourly mean with the end of its hour, so the API rows get
    `datetimeTo` too. clean.to_hourly then treats both sources the same way.
    """
    rows = []
    for m in payload.get("results", []):
        period = m.get("period") or {}
        hour_end = (period.get("datetimeTo") or {}).get("utc")
        if hour_end is None:
            hour_start = (period.get("datetimeFrom") or {}).get("utc")
            if hour_start is None:
                continue
            hour_end = (pd.Timestamp(hour_start) + pd.Timedelta(hours=1)).isoformat()
        rows.append(
            {
                "location_id": location_id,
                "sensors_id": sensor_id,
                "location": meta.get("location"),
                "datetime": hour_end,
                "lat": meta.get("lat"),
                "lon": meta.get("lon"),
                "parameter": parameter,
                "units": (m.get("parameter") or {}).get("units"),
                "value": m.get("value"),
            }
        )
    return pd.DataFrame(rows, columns=ARCHIVE_COLUMNS)


def utc_bounds(start: date, end: date) -> tuple[str, str]:
    """Midnight to midnight in Almaty, written in UTC the way the API expects."""
    lo = pd.Timestamp(start, tz=config.TZ).tz_convert("UTC")
    hi = pd.Timestamp(end + timedelta(days=1), tz=config.TZ).tz_convert("UTC")
    return lo.strftime("%Y-%m-%dT%H:%M:%SZ"), hi.strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_api(
    api: Http,
    location_id: int,
    start: date,
    end: date,
    meta: dict | None = None,
    parameter: str | Sequence[str] = config.PM25_PARAMETER,
    limit: int = 1000,
) -> pd.DataFrame:
    """Hourly readings from the v3 API for the days the archive does not cover yet."""
    wanted = [parameter] if isinstance(parameter, str) else list(parameter)
    sensors = json.loads(
        api.get_bytes(f"{config.OPENAQ_API}/locations/{location_id}/sensors", cache=False)
    )
    date_from, date_to = utc_bounds(start, end)
    frames = [pd.DataFrame(columns=ARCHIVE_COLUMNS)]
    for name in wanted:
        sensor = parse_sensor_id(sensors, name)
        if sensor is None:
            continue
        meta = meta or location_meta(api, location_id)
        page = 1
        while True:
            params = {
                "datetime_from": date_from,
                "datetime_to": date_to,
                "limit": limit,
                "page": page,
            }
            url = f"{config.OPENAQ_API}/sensors/{sensor}/measurements"
            payload = json.loads(api.get_bytes(url, params, cache=False))
            frames.append(parse_measurements(payload, location_id, sensor, meta, name))
            if len(payload.get("results", [])) < limit:
                break
            page += 1
    return pd.concat([f for f in frames if not f.empty] or frames[:1], ignore_index=True)


def station_ids(locations: pd.DataFrame | None = None) -> list[int]:
    """The stations behind the headline numbers: the reference monitor and nothing else.

    Low-cost sensors are handled apart, in airq.sensors, and never mixed into these results.
    """
    return [config.REFERENCE_LOCATION_ID]


def low_cost_locations(
    locations: pd.DataFrame | None, providers: Sequence[str] = config.LOW_COST_PROVIDERS
) -> pd.DataFrame:
    """Every low-cost PM2.5 location from the given networks, however short its record."""
    if locations is None or locations.empty:
        return pd.DataFrame(columns=LOCATION_COLUMNS)
    has_pm = locations["parameters"].fillna("").str.split(",").apply(lambda p: "pm25" in p)
    keep = locations["provider"].isin(providers) & has_pm & ~locations["is_monitor"].astype(bool)
    keep &= locations["location_id"] != config.REFERENCE_LOCATION_ID
    return locations[keep].sort_values("location_id").reset_index(drop=True)
