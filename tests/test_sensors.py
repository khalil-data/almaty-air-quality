from datetime import date

import numpy as np
import pandas as pd
import pytest

from airq import cli, config
from airq import sensors as lc


def test_epa_correction_matches_the_published_formula():
    out = lc.epa_correction(pd.Series([100.0, 10.0, 0.0]), pd.Series([50.0, 90.0, np.nan]))
    assert out.iloc[0] == pytest.approx(0.524 * 100 - 0.0862 * 50 + 5.75)
    assert out.iloc[1] == pytest.approx(0.524 * 10 - 0.0862 * 90 + 5.75)
    assert np.isnan(out.iloc[2])


def test_correction_never_goes_below_zero():
    assert lc.epa_correction(pd.Series([0.0]), pd.Series([100.0])).iloc[0] == 0


def _raw(loc, start, hours, pm, rh=None):
    end = pd.date_range(start, periods=hours, freq="h", tz="UTC") + pd.Timedelta(hours=1)
    rows = [
        {"location_id": loc, "datetime": t.isoformat(), "parameter": "pm25", "value": v}
        for t, v in zip(end, pm, strict=True)
    ]
    if rh is not None:
        rows += [
            {
                "location_id": loc,
                "datetime": t.isoformat(),
                "parameter": "relativehumidity",
                "value": v,
            }
            for t, v in zip(end, rh, strict=True)
        ]
    return pd.DataFrame(rows)


def test_each_sensor_gets_its_own_grid():
    raw = pd.concat([_raw(1, "2025-12-01", 3, [10, 11, 12]), _raw(2, "2026-01-01", 2, [20, 21])])
    h = lc.hourly(raw)
    assert h.groupby("location_id").size().to_dict() == {1: 3, 2: 2}


def test_sensor_humidity_comes_first_then_the_city():
    raw = pd.concat(
        [
            _raw(1, "2025-12-01", 2, [40, 40], rh=[80, 80]),
            _raw(2, "2025-12-01", 2, [40, 40]),
        ]
    )
    times = pd.date_range("2025-12-01", periods=2, freq="h", tz="UTC")
    city = pd.Series([50.0, 50.0], index=times)
    out = lc.correct(lc.hourly(raw), city).set_index("location_id")
    assert out.loc[1, "rh_source"].tolist() == ["sensor", "sensor"]
    assert out.loc[2, "rh_source"].tolist() == ["city", "city"]
    assert out.loc[1, "pm25"].iloc[0] == pytest.approx(0.524 * 40 - 0.0862 * 80 + 5.75)
    assert out.loc[2, "pm25"].iloc[0] == pytest.approx(0.524 * 40 - 0.0862 * 50 + 5.75)


def test_distance_from_the_reference():
    d = lc.distance_km(pd.Series([43.252855]), pd.Series([76.93118]), 43.252855, 76.93118)
    assert d.iloc[0] == pytest.approx(0, abs=1e-9)
    one_degree = lc.distance_km(pd.Series([44.0]), pd.Series([77.0]), 43.0, 77.0)
    assert one_degree.iloc[0] == pytest.approx(111.2, rel=0.01)


def _stations():
    return pd.DataFrame(
        {
            "location_id": [1, 2, 3],
            "name": ["Near", "Far", "Short"],
            "provider": ["Clarity", "Clarity", "AirGradient"],
            "lat": [43.25, 43.35, 43.20],
            "lon": [76.93, 76.80, 76.95],
            "distance_to_reference_km": [0.5, 14.0, 6.0],
        }
    )


def _daily(loc, start, values):
    dates = pd.date_range(start, periods=len(values)).date
    return pd.DataFrame(
        {
            "location_id": loc,
            "date": dates,
            "pm25": values,
            "pm25_uncorrected": np.asarray(values) * 2,
            "impossible_hours": 0,
            "complete": True,
        }
    )


def test_bias_pairs_days_with_the_reference():
    ref = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=40).date, "pm25": 20.0})
    d = pd.concat(
        [
            _daily(1, "2025-01-01", [22.0] * 40),
            _daily(2, "2025-01-01", [10.0] * 40),
            _daily(3, "2025-01-01", [30.0] * 10),  # too few paired days to judge
        ]
    )
    b = lc.bias(d, ref, _stations()).set_index("location_id")
    assert set(b.index) == {1, 2}
    assert b.loc[1, "corrected_bias"] == pytest.approx(2.0)
    assert b.loc[1, "corrected_ratio"] == pytest.approx(1.1)
    assert b.loc[1, "uncorrected_ratio"] == pytest.approx(2.2)
    rows = lc.bias_summary(b.reset_index())
    scopes = {r["scope"]: r for r in rows}
    assert scopes["all"]["sensors"] == 2
    assert scopes["within 5 km"]["sensors"] == 1
    only_near = lc.bias_summary(b.reset_index().head(1))
    assert [r["scope"] for r in only_near] == ["all"]


def test_winter_ranks_sensors_and_drops_short_records():
    d = pd.concat(
        [
            _daily(1, "2025-12-01", [40.0] * 45),
            _daily(2, "2025-12-01", [10.0] * 45),
            _daily(3, "2025-12-01", [90.0] * 20),
            _daily(2, "2025-11-01", [500.0] * 30),  # before winter
        ]
    )
    w = lc.winter(d, _stations().drop(columns=[]), min_days=30)
    assert w["name"].tolist() == ["Near", "Far"]
    assert w["rank"].tolist() == [1, 2]
    assert w.loc[0, "share_above_who_24h_pct"] == 100
    assert w.loc[1, "share_above_who_24h_pct"] == 0
    assert (w["data_class"] == "low-cost, indicative").all()
    s = lc.winter_summary(w)
    assert s["sensor_days"] == 90 and s["sensor_days_above_who_24h"] == 45
    assert s["worst"][0]["name"] == "Near" and s["cleanest"][0]["name"] == "Far"
    assert date(2025, 12, 1) == config.WINTER_START


def test_csv_files_are_utf8(tmp_path):
    path = tmp_path / "names.csv"
    cli._write_csv(pd.DataFrame({"name": ["№182 mektep-gimnaziya", "Qapparov köşesı"]}), path)
    text = path.read_bytes().decode("utf-8")
    assert "№182 mektep-gimnaziya" in text and "köşesı" in text
    assert cli._read_csv(path)["name"].iloc[0] == "№182 mektep-gimnaziya"


def test_summary_lists_low_cost_sensors_apart():
    lines = cli._sensor_lines(None)
    assert "Low-cost sensors (indicative only)" in lines


def test_readings_inside_one_hour_become_one_hourly_mean():
    # Clarity stamps readings every 17 minutes or so; all three belong to 08:00-09:00 UTC.
    raw = pd.DataFrame(
        {
            "location_id": 1,
            "datetime": ["2025-01-01T08:17:00Z", "2025-01-01T08:34:00Z", "2025-01-01T08:51:00Z"],
            "parameter": "pm25",
            "value": [10.0, 20.0, 30.0],
        }
    )
    h = lc.hourly(raw)
    assert len(h) == 1
    assert h["time_utc"].iloc[0] == pd.Timestamp("2025-01-01T08:00Z")
    assert h["pm25_raw"].iloc[0] == 20.0


def test_a_day_with_an_impossible_hour_is_dropped_whole():
    # Values vary hour to hour so the stuck-sensor rule stays out of the way.
    pm = [20.0 + i % 5 for i in range(47)] + [1500.0]
    raw = _raw(1, "2025-12-01T19:00", 48, pm, rh=[50.0] * 48)
    d = lc.daily(lc.correct(lc.hourly(raw), pd.Series(dtype=float)))
    assert d["complete"].tolist() == [True, False]
    assert np.isnan(d["pm25"].iloc[1])


def test_local_calibration_recovers_a_known_line():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2025-01-01", periods=60).date
    ref_values = rng.uniform(5, 80, len(dates))
    ref = pd.DataFrame({"date": dates, "pm25": ref_values})
    rows = []
    for loc in (1, 2, 3):
        rows.append(
            pd.DataFrame(
                {
                    "location_id": loc,
                    "date": dates,
                    # Sensors read 1.25x the reference plus 4, the kind of bias seen here.
                    "pm25_uncorrected": 1.25 * ref_values + 4,
                    "pm25": 0.6 * ref_values,
                    "complete": True,
                    "complete_uncorrected": True,
                }
            )
        )
    st = pd.DataFrame(
        {
            "location_id": [1, 2, 3],
            "provider": "Clarity",
            "distance_to_reference_km": [1.0, 2.0, 3.0],
        }
    )
    # A fourth, failing sensor reads noise unrelated to the monitor.
    rows.append(
        pd.DataFrame(
            {
                "location_id": 4,
                "date": dates,
                "pm25_uncorrected": rng.uniform(0, 300, len(dates)),
                "pm25": 1.0,
                "complete": True,
                "complete_uncorrected": True,
            }
        )
    )
    st = pd.concat(
        [
            st,
            pd.DataFrame(
                {"location_id": [4], "provider": "Clarity", "distance_to_reference_km": [4.0]}
            ),
        ]
    )
    st["name"] = st["location_id"].map({1: "A", 2: "B", 3: "C", 4: "Broken"})
    c = lc.calibrate(pd.concat(rows), ref, st)
    assert [s["name"] for s in c["left_out"]] == ["Broken"]
    assert c["sensors"] == 3 and c["paired_days"] == 180
    assert c["slope"] == pytest.approx(0.8, abs=1e-3)
    assert c["intercept"] == pytest.approx(-3.2, abs=1e-2)
    assert c["r2"] == pytest.approx(1.0)
    assert c["mae_calibrated_leave_one_sensor_out"] == pytest.approx(0, abs=1e-6)


def test_gradient_reports_latitude_and_height():
    n = 30
    lat = np.linspace(43.1, 43.4, n)
    w = pd.DataFrame(
        {
            "name": [f"s{i}" for i in range(n)],
            "lat": lat,
            # Height falls northward with some scatter, as it does on real ground.
            "elevation_m": 2000 - 3000 * (lat - 43.1) + np.random.default_rng(1).normal(0, 20, n),
            "mean_pm25": 10 + 100 * (lat - 43.1),
            "mean_pm25_uncorrected": 20 + 180 * (lat - 43.1),
        }
    )
    g = lc.gradient(w)
    assert g["latitude_rho"] == 1.0 and g["latitude_rho_uncorrected"] == 1.0
    assert g["elevation_rho"] < -0.9
    assert -1 <= g["elevation_partial_rho"] <= 1
    assert g["elevation_rho_without_highest"] < -0.9
    assert g["rank_agreement_rho"] == 1.0
