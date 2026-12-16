import numpy as np
import pandas as pd

from airq import clean, openaq, weather


def _raw(fixtures):
    raw = pd.read_csv(fixtures / "openaq_archive_fixture.csv")
    return raw[raw["parameter"] == "pm25"]


def test_to_hourly_labels_hour_start_and_averages_duplicates(fixtures):
    hourly = clean.to_hourly(_raw(fixtures))
    first = hourly["time_utc"].iloc[0]
    # 01:00+06:00 marks the end of the hour 00:00-01:00 local, i.e. 18:00 UTC the day before.
    assert first == pd.Timestamp("2023-12-31T18:00:00Z")
    assert (
        hourly.loc[hourly["time_utc"] == first + pd.Timedelta(hours=1), "pm25_raw"].item() == 43.0
    )
    assert hourly["time_utc"].is_unique


def test_complete_grid_exposes_gaps(fixtures):
    hourly = clean.to_hourly(_raw(fixtures))
    start = pd.Timestamp("2023-12-31T18:00:00Z")
    grid = clean.complete_grid(hourly, start, start + pd.Timedelta(hours=8))
    assert len(grid) == 8
    assert grid["pm25_raw"].isna().sum() == 8 - len(hourly)


def test_flags_impossible_and_clips_noise(fixtures):
    flagged = clean.apply_flags(clean.to_hourly(_raw(fixtures)))
    by_raw = flagged.set_index("pm25_raw")
    assert by_raw.loc[-40.0, "flag"] == clean.FLAG_IMPOSSIBLE
    assert np.isnan(by_raw.loc[-40.0, "pm25"])
    assert by_raw.loc[-2.0, "flag"] == clean.FLAG_OK
    assert by_raw.loc[-2.0, "pm25"] == 0.0


def test_spike_needs_both_neighbours_far_below():
    values = pd.Series([20.0, 600.0, 25.0, 150.0, 160.0, 30.0])
    flags = clean.flag_spikes(values)
    assert flags.tolist() == [False, True, False, False, False, False]


def test_clean_air_jumps_are_not_spikes():
    assert not clean.flag_spikes(pd.Series([2.0, 30.0, 3.0])).any()


def test_stuck_run_flagged_but_zeros_are_not():
    stuck = pd.Series([10.0] * 8 + [11.0])
    assert clean.flag_stuck(stuck).sum() == 8
    assert not clean.flag_stuck(pd.Series([0.0] * 10)).any()
    assert not clean.flag_stuck(pd.Series([10.0] * 7 + [11.0])).any()


def test_daily_mean_requires_18_hours():
    hours = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    df = pd.DataFrame({"location_id": 1, "time_utc": hours, "pm25": 10.0})
    df.loc[30:, "pm25"] = np.nan  # second UTC day keeps only 6 hours
    df = clean.add_local_time(df.assign(pm25_raw=df["pm25"]))
    daily = clean.daily_pm25(df)
    assert daily["complete"].sum() == 1
    assert daily.loc[~daily["complete"], "pm25"].isna().all()


def test_heating_season_boundaries():
    dates = pd.Series(
        pd.to_datetime(
            ["2024-10-14", "2024-10-15", "2025-01-10", "2025-04-15", "2025-04-16", "2025-07-01"]
        )
    )
    assert clean.is_heating(dates).tolist() == [False, True, True, True, False, False]


def test_local_time_follows_2024_clock_change():
    # Almaty moved from UTC+6 to UTC+5 on 1 March 2024.
    utc = pd.Series(pd.to_datetime(["2024-02-01T12:00Z", "2024-04-01T12:00Z"], utc=True))
    local = clean.add_local_time(pd.DataFrame({"time_utc": utc}))
    assert local["hour"].tolist() == [18, 17]


def test_isd_parsing_handles_missing_codes(fixtures):
    w = weather.parse_isd((fixtures / "isd_fixture.csv").read_bytes())
    assert w["temp_c"].tolist()[:2] == [-2.7, 1.0]
    assert np.isnan(w["temp_c"].iloc[2])
    assert w["wind_ms"].tolist()[:2] == [2.0, 0.0]
    assert np.isnan(w["wind_ms"].iloc[2])  # 51 m/s is a typo, not a storm
    assert np.isnan(w["pressure_hpa"].iloc[1])
    assert 70 < w["rh_pct"].iloc[0] < 90


def test_open_meteo_parsing(fixtures):
    import json

    w = weather.parse_open_meteo(json.loads((fixtures / "open_meteo_fixture.json").read_text()))
    assert list(w.columns[:3]) == ["time_utc", "temp_c", "dewpoint_c"]
    assert w["blh_m"].tolist() == [85, 70]
    assert str(w["time_utc"].dt.tz) == "UTC"


def test_weather_daily_averages_wind_direction_as_vector():
    times = pd.date_range("2024-06-01T00:00Z", periods=8, freq="3h")
    w = pd.DataFrame(
        {
            "time_utc": times,
            "temp_c": 20.0,
            "dewpoint_c": 10.0,
            "rh_pct": 50.0,
            "wind_ms": 2.0,
            "wind_dir_deg": [350, 10] * 4,
            "pressure_hpa": 1010.0,
        }
    )
    daily = clean.weather_daily(w)
    direction = daily["wind_dir_deg"].dropna().iloc[0]
    # The local day holds seven of the eight reports, so the mean leans a little toward 350.
    assert min(direction, 360 - direction) < 5  # north, not the arithmetic mean of 180


def test_locations_and_station_choice(fixtures):
    import json

    locs = openaq.parse_locations(
        json.loads((fixtures / "openaq_locations_fixture.json").read_text())
    )
    assert set(locs["location_id"]) == {8876, 1}
    assert openaq.station_ids(locs) == [8876]
    assert openaq.station_ids(None) == [8876]


def test_s3_listing_and_key_dates(fixtures):
    keys, token = openaq.parse_s3_listing((fixtures / "s3_listing_fixture.xml").read_bytes())
    assert token == "abc"
    assert [openaq.key_date(k).isoformat() for k in keys] == ["2024-01-01", "2024-01-02"]
