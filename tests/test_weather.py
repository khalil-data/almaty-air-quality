from datetime import date

import pandas as pd
import pytest

from airq import config, weather

FIRST = "https://first-source.example/isd"
SOURCES = (FIRST, config.ISD_ARCHIVE)


class SourceHttp:
    """The first source answers with `live`, the AWS archive with `mirror`; None is a 404."""

    def __init__(self, live, mirror):
        self.answers = {FIRST: live, config.ISD_ARCHIVE: mirror}
        self.urls = []
        self.forgotten = []

    def get_bytes(self, url, params=None, cache=True, not_found_ok=False):
        self.urls.append(url)
        base = FIRST if url.startswith(FIRST) else config.ISD_ARCHIVE
        return self.answers[base]

    def forget(self, url, params=None):
        self.forgotten.append(url)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        b"",
        b"   \n",
        b'{"error": "rate limited"}',
        b"STATION,DATE\n1,2024-01-01\n",
        b"one\ntwo\nthree\nfour,five\n",
    ],
)
def test_parse_isd_rejects_anything_but_isd_csv(raw):
    with pytest.raises(weather.NotIsdError):
        weather.parse_isd(raw)


def test_parse_isd_rejects_an_html_error_page(fixtures):
    with pytest.raises(weather.NotIsdError, match="HTML"):
        weather.parse_isd((fixtures / "isd_error_page.html").read_bytes())


def test_bad_live_file_falls_back_to_the_mirror_and_leaves_the_cache(fixtures):
    html = (fixtures / "isd_error_page.html").read_bytes()
    good = (fixtures / "isd_fixture.csv").read_bytes()
    http = SourceHttp(live=html, mirror=good)
    frame = weather.isd_year(http, config.WEATHER_STATION_ID, 2025, SOURCES)
    assert frame is not None and frame["temp_c"].notna().any()
    assert [u.startswith(FIRST) for u in http.urls] == [True, False]
    # The error page must not stay cached, or the next run would read it again.
    assert len(http.forgotten) == 1 and http.forgotten[0].startswith(FIRST)


def test_a_bad_archive_file_gives_an_empty_frame_not_a_crash(fixtures):
    html = (fixtures / "isd_error_page.html").read_bytes()
    http = SourceHttp(live=None, mirror=html)
    frame = weather.fetch_isd(http, start=date(2025, 1, 1), end=date(2025, 1, 2))
    assert frame.empty
    assert list(frame.columns) == ["time_utc", *weather.WEATHER_COLUMNS]


def _hourly(start, end, temp, step="h"):
    times = pd.date_range(start, end, freq=step, tz="UTC", inclusive="left")
    df = pd.DataFrame({"time_utc": times})
    for col in weather.WEATHER_COLUMNS:
        df[col] = temp
    return df


def test_open_meteo_fills_only_the_days_isd_lacks():
    # ISD every three hours for two Almaty days, then nothing.
    isd = _hourly("2025-08-22T19:00", "2025-08-24T19:00", 20.0, step="3h")
    modelled = _hourly("2025-08-22T19:00", "2025-08-27T19:00", 99.0)
    start, end = date(2025, 8, 23), date(2025, 8, 27)
    w = weather.combine(isd, modelled, start, end)
    days = w.assign(day=weather.local_dates(w["time_utc"])).groupby("day")["source"].unique()
    assert days.loc[date(2025, 8, 23)].tolist() == ["isd"]
    assert days.loc[date(2025, 8, 24)].tolist() == ["isd"]
    assert days.loc[date(2025, 8, 25)].tolist() == ["open-meteo"]
    assert (w.loc[w["source"] == "isd", "temp_c"] == 20.0).all()
    assert weather.missing_days(w, start, end) == []


def test_missing_days_and_ranges():
    isd = _hourly("2025-08-22T19:00", "2025-08-23T19:00", 20.0, step="3h")
    gaps = weather.missing_days(isd, date(2025, 8, 23), date(2025, 8, 26))
    assert gaps == [date(2025, 8, 24), date(2025, 8, 25), date(2025, 8, 26)]
    days = [date(2025, 8, 25), date(2025, 8, 26), date(2025, 9, 1)]
    assert weather.day_ranges(days) == [
        (date(2025, 8, 25), date(2025, 8, 26)),
        (date(2025, 9, 1), date(2025, 9, 1)),
    ]
