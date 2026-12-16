"""Paths, places and thresholds shared by every step of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo


def find_root(start: Path | None = None) -> Path:
    """Walk up from `start` to the folder that holds pyproject.toml.

    Notebooks run from notebooks/, scripts from the root: both must find the same data.
    """
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / "pyproject.toml").exists():
            return folder
    return here


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def external(self) -> Path:
        return self.root / "data" / "external"

    @property
    def sql(self) -> Path:
        return self.root / "sql"

    @property
    def db(self) -> Path:
        return self.root / "data" / "airq.sqlite"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def figures(self) -> Path:
        return self.root / "reports" / "figures"

    @property
    def tables(self) -> Path:
        return self.root / "reports" / "tables"

    @property
    def tableau(self) -> Path:
        return self.root / "tableau"

    @property
    def metrics(self) -> Path:
        return self.root / "reports" / "metrics.json"


def paths(root: Path | None = None) -> Paths:
    return Paths(root or find_root())


TZ = "Asia/Almaty"


def last_complete_day(now: datetime | None = None) -> date:
    """Yesterday in Almaty. Today is still filling in, so it would show up as a gap."""
    now = now or datetime.now(ZoneInfo(TZ))
    return now.astimezone(ZoneInfo(TZ)).date() - timedelta(days=1)


STUDY_START = date(2020, 9, 1)
# Moves forward every day. `fetch` records the end it actually used in
# data/processed/window.json, and every later step reads it, so one run stays consistent.
STUDY_END = last_complete_day()

# lon_min, lat_min, lon_max, lat_max: the order the OpenAQ v3 bbox filter expects.
ALMATY_BBOX = (76.70, 43.10, 77.10, 43.40)
ALMATY_LAT = 43.2389
ALMATY_LON = 76.8897

REFERENCE_LOCATION_ID = 8876
PM25_PARAMETER = "pm25"
RH_PARAMETER = "relativehumidity"

# Low-cost networks in the box. Their readings stay apart from the reference results.
LOW_COST_PROVIDERS = ("AirGradient", "Clarity")
# The first Clarity sensors went up in late April 2024.
SENSOR_START = date(2024, 4, 1)
# Winter 2025-26 for the district view, meteorological winter in local dates.
WINTER_START = date(2025, 12, 1)
WINTER_END = date(2026, 2, 28)
# A sensor goes on the map only with this many complete winter days, about a third of
# the winter, so one cold snap cannot decide its rank.
WINTER_MIN_DAYS = 30
# Pairs a low-cost sensor with the reference monitor only within this distance.
NEAR_REFERENCE_KM = 5.0

# Almaty-city synoptic station, 2.2 km from the reference monitor (NOAA ISD id).
WEATHER_STATION_ID = "36870099999"

OPENAQ_API = "https://api.openaq.org/v3"
OPENAQ_ARCHIVE = "https://openaq-data-archive.s3.amazonaws.com"
# ISD ends on 24 August 2025, when NOAA retired it in favour of GHCNh. NCEI no longer
# serves the files over HTTPS (it answers with an HTML page); the NOAA Open Data copy on
# AWS still holds every year up to that date.
ISD_ARCHIVE = "https://noaa-global-hourly-pds.s3.amazonaws.com"
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"

# WHO 2021 air quality guidelines for PM2.5, µg/m³.
WHO_24H = 15.0
WHO_ANNUAL = 5.0
# WHO interim target 1 (24-hour), used to define a pollution episode.
WHO_IT1_24H = 75.0

# Almaty's district heating normally runs from mid-October to mid-April.
HEATING_START = (10, 15)
HEATING_END = (4, 15)

# A day counts only when at least 18 of its 24 hours are valid (75 %).
MIN_HOURS_PER_DAY = 18

# Hourly values outside this range cannot come from a working PM2.5 monitor. The monitor
# reads a few µg/m³ below zero in clean air, so small negatives are noise, not faults.
PM25_MIN = -5.0
PM25_MAX = 1000.0
