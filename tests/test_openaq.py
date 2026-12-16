import json
from datetime import UTC, date, datetime

import pandas as pd
import requests

from airq import clean, config, openaq, weather

META = {"location": "Almaty-8876", "lat": 43.252855, "lon": 76.93118}


def load(fixtures, name):
    return json.loads((fixtures / name).read_text(encoding="utf-8"))


def test_last_complete_day_is_yesterday_in_almaty():
    # 20:00 UTC on 1 March 2026 is already 01:00 on 2 March in Almaty (UTC+5).
    assert config.last_complete_day(datetime(2026, 3, 1, 20, tzinfo=UTC)) == date(2026, 3, 1)
    assert config.last_complete_day(datetime(2026, 3, 1, 10, tzinfo=UTC)) == date(2026, 2, 28)


def test_api_rows_match_the_archive_shape(fixtures):
    rows = openaq.parse_measurements(
        load(fixtures, "openaq_measurements_fixture.json"), 8876, 25903, META, "pm25"
    )
    assert list(rows.columns) == openaq.ARCHIVE_COLUMNS
    hourly = clean.to_hourly(rows)
    # Hour starts, the same convention as the archive after clean.to_hourly.
    assert hourly["time_utc"].dt.strftime("%H:%M").tolist() == ["19:00", "20:00", "21:00"]
    assert hourly["pm25_raw"].tolist() == [41.0, 44.5, 47.0]


def test_api_and_archive_line_up(fixtures):
    archive = pd.read_csv(fixtures / "openaq_archive_fixture.csv")
    api = openaq.parse_measurements(
        load(fixtures, "openaq_measurements_fixture.json"), 8876, 25903, META, "pm25"
    )
    both = clean.to_hourly(pd.concat([archive, api], ignore_index=True))
    assert both["time_utc"].is_monotonic_increasing
    assert both["location_id"].unique().tolist() == [8876]


def test_last_local_day(fixtures):
    archive = pd.read_csv(fixtures / "openaq_archive_fixture.csv")
    expected = (
        (pd.to_datetime(archive["datetime"], utc=True) - pd.Timedelta(hours=1))
        .dt.tz_convert(config.TZ)
        .dt.date.max()
    )
    assert openaq.last_local_day(archive) == expected
    assert openaq.last_local_day(pd.DataFrame()) is None


def test_sensor_lookup(fixtures):
    assert openaq.parse_sensor_id(load(fixtures, "openaq_sensors_fixture.json")) == 25903
    assert openaq.parse_sensor_id(load(fixtures, "openaq_sensors_fixture.json"), "no2") is None


def test_utc_bounds_cover_whole_almaty_days():
    assert openaq.utc_bounds(date(2025, 11, 15), date(2025, 11, 16)) == (
        "2025-11-14T19:00:00Z",
        "2025-11-16T19:00:00Z",
    )


class FakeApi:
    def __init__(self, fixtures, per_page):
        self.sensors = (fixtures / "openaq_sensors_fixture.json").read_bytes()
        rows = load(fixtures, "openaq_measurements_fixture.json")["results"]
        self.pages = [rows[i : i + per_page] for i in range(0, len(rows), per_page)]
        self.calls = []

    def get_bytes(self, url, params=None, cache=True, not_found_ok=False):
        self.calls.append((url, dict(params or {})))
        if url.endswith("/sensors"):
            return self.sensors
        page = self.pages[params["page"] - 1] if params["page"] <= len(self.pages) else []
        return json.dumps({"results": page}).encode()


def test_fetch_api_walks_every_page(fixtures):
    api = FakeApi(fixtures, per_page=2)
    rows = openaq.fetch_api(api, 8876, date(2025, 11, 15), date(2025, 11, 15), META, limit=2)
    assert len(rows) == 3
    pages = [p["page"] for url, p in api.calls if "measurements" in url]
    assert pages == [1, 2]
    assert all("/sensors/25903/" in url for url, _ in api.calls if "measurements" in url)


FIRST = "https://first-source.example/isd"


class FlakyHttp:
    def __init__(self, isd_bytes):
        self.isd = isd_bytes
        self.urls = []
        self.forgotten = []

    def get_bytes(self, url, params=None, cache=True, not_found_ok=False):
        self.urls.append(url)
        if url.startswith(FIRST):
            raise requests.ConnectionError("down")
        return self.isd

    def forget(self, url, params=None):
        self.forgotten.append(url)


def test_isd_falls_back_to_the_mirror(fixtures):
    http = FlakyHttp((fixtures / "isd_fixture.csv").read_bytes())
    sources = (FIRST, config.ISD_ARCHIVE)
    frame = weather.isd_year(http, config.WEATHER_STATION_ID, 2024, sources)
    assert frame is not None and len(frame) > 0
    assert http.urls[0].startswith(FIRST)
    assert http.urls[1].startswith(config.ISD_ARCHIVE)


def test_empty_location_list_keeps_its_columns():
    assert list(openaq.parse_locations({}).columns) == openaq.LOCATION_COLUMNS
    assert openaq.station_ids(openaq.parse_locations({})) == [config.REFERENCE_LOCATION_ID]
    assert openaq.low_cost_locations(openaq.parse_locations({})).empty


def test_headline_uses_the_reference_monitor_only():
    locs = pd.DataFrame(
        {
            "location_id": [8876, 2812561, 6158096, 6175723, 999],
            "name": ["Almaty", "CHP", "№182 mektep-gimnaziya", "№107 mektep", "Other"],
            "provider": ["AirNow", "Clarity", "AirGradient", "AirGradient", "PurpleAir"],
            "is_monitor": [True, False, False, False, False],
            "parameters": ["pm25", "pm25", "pm25,relativehumidity", "pm25", "pm25"],
            "first_utc": ["2020-04-09T17:00:00Z"] * 5,
            # Short records count too: the winter map needs sensors installed in 2026.
            "last_utc": ["2025-11-14T11:00:00Z", "2025-10-15T06:00:00Z"]
            + ["2020-04-20T00:00:00Z"] * 3,
        }
    )
    assert openaq.station_ids(locs) == [8876]
    low = openaq.low_cost_locations(locs)
    assert low["location_id"].tolist() == [2812561, 6158096, 6175723]


def test_fetch_api_skips_parameters_the_location_lacks(fixtures):
    api = FakeApi(fixtures, per_page=10)
    rows = openaq.fetch_api(
        api, 8876, date(2025, 11, 15), date(2025, 11, 15), META, ("pm25", "relativehumidity")
    )
    assert rows["parameter"].unique().tolist() == ["pm25"]
