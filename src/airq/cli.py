"""`python -m airq <command>`: each step reads the files the step before it wrote."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from airq import (
    analysis,
    checks,
    clean,
    config,
    db,
    elevation,
    export,
    features,
    forecast,
    openaq,
    plots,
)
from airq import sensors as lc
from airq import weather as wx
from airq.http import Http

P = config.paths()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str, ensure_ascii=False), encoding="utf-8")


def _api_key() -> str | None:
    try:
        from dotenv import load_dotenv

        load_dotenv(P.root / ".env")
    except ImportError:
        pass
    return os.environ.get("OPENAQ_API_KEY") or None


# ---------------------------------------------------------------- window
def _window_path() -> Path:
    return P.processed / "window.json"


def use_window(window: dict) -> None:
    """Point every later step at the dates the data was actually fetched for."""
    config.STUDY_START = date.fromisoformat(window["start"])
    config.STUDY_END = date.fromisoformat(window["end"])


def load_window() -> dict | None:
    raw_window = _read_json(P.raw / "window.json")
    window = raw_window or _read_json(_window_path())
    if window:
        use_window(window)
    return window or None


# ---------------------------------------------------------------- fetch
def _print_locations(locations: pd.DataFrame) -> None:
    print(f"OpenAQ locations in the Almaty box: {len(locations)}")
    for provider, n in locations["provider"].fillna("unknown").value_counts().items():
        print(f"  {provider}: {n}")
    ref = locations[locations["location_id"] == config.REFERENCE_LOCATION_ID]
    for _, r in ref.iterrows():
        print(
            f"  reference {r['location_id']} {r['name']} ({r['provider']}), "
            f"last report {r['last_utc']}"
        )


def _write_csv(frame: pd.DataFrame, path: Path, **kwargs) -> None:
    # Explicit UTF-8 so names such as "№182 mektep-gimnaziya" survive on any Windows code page.
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", **kwargs)


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", **kwargs)


def _fetch_station(
    http: Http,
    api: Http | None,
    loc: int,
    start: date,
    end: date,
    parameters: tuple[str, ...] = (config.PM25_PARAMETER,),
    last_report: date | None = None,
    quiet: bool = False,
) -> tuple[pd.DataFrame, int, int]:
    """Archive first, then the API for the days after the archive's last file.

    `last_report` is the location's last reading according to OpenAQ. When the archive
    already reaches it, the API has nothing newer and is not asked.
    """
    df = openaq.fetch_archive(http, loc, start, end, parameters)
    last = openaq.last_local_day(df)
    n_archive = len(df)
    if not quiet:
        print(f"  location {loc}: {n_archive:,} hourly records from the archive, last day {last}")
    after = last + timedelta(days=1) if last else start
    stop = min(end, last_report) if last_report else end
    if after > stop:
        return df, n_archive, 0
    if api is None:
        if not quiet:
            print(f"  location {loc}: no API key, so {after} to {stop} is left out")
        return df, n_archive, 0
    meta = None
    if not df.empty:
        first = df.iloc[0]
        meta = {"location": first["location"], "lat": first["lat"], "lon": first["lon"]}
    recent = openaq.fetch_api(api, loc, after, stop, meta, parameters)
    if not quiet:
        print(f"  location {loc}: {len(recent):,} hourly records from the API, {after} to {stop}")
    both = pd.concat([df, recent], ignore_index=True) if not df.empty else recent
    return both, n_archive, len(recent)


def _api(key: str | None) -> Http | None:
    return Http(headers={"X-API-Key": key}, min_interval=1.1) if key else None


def _fetch_weather(http: Http, source: str, start: date, end: date) -> pd.DataFrame:
    """Measured ISD weather, with Open-Meteo filling the days ISD lacks. Never raises."""
    isd = pd.DataFrame(columns=["time_utc", *wx.WEATHER_COLUMNS])
    modelled = isd.copy()
    if source in ("auto", "isd"):
        isd = wx.fetch_isd(http, start=start, end=end)
    gaps = wx.missing_days(isd, start, end)
    if source == "open-meteo" or (source == "auto" and gaps):
        lo, hi = (start, end) if source == "open-meteo" else (gaps[0], gaps[-1])
        try:
            modelled = wx.fetch_open_meteo(http, lo, hi)
        except (requests.RequestException, RuntimeError, KeyError, ValueError) as exc:
            print(f"  weather: Open-Meteo failed ({exc.__class__.__name__}), gaps stay empty")
    w = wx.combine(isd, modelled, start, end)
    days = w.assign(day=wx.local_dates(w["time_utc"])).groupby("source")["day"].nunique()
    still = wx.missing_days(w, start, end)
    print(
        f"  weather: NOAA ISD {int(days.get('isd', 0))} days, "
        f"Open-Meteo {int(days.get('open-meteo', 0))} days, none {len(still)} days"
    )
    return w


def cmd_fetch(args: argparse.Namespace) -> None:
    P.raw.mkdir(parents=True, exist_ok=True)
    http = Http(cache_dir=P.raw / "cache")
    api = _api(_api_key())
    start = config.STUDY_START
    end = args.end or config.last_complete_day()

    locations = None
    if api is not None:
        locations = openaq.find_locations(api, config.ALMATY_BBOX)
        _write_csv(locations, P.raw / "locations.csv")
        _print_locations(locations)
    else:
        print("No OPENAQ_API_KEY in .env: archive only.")

    # Only the reference monitor feeds the headline results. Files left by older runs
    # that fetched other stations here would otherwise slip into the clean step.
    for old in P.raw.glob("openaq_*.csv"):
        old.unlink()
    ref = config.REFERENCE_LOCATION_ID
    df, _, _ = _fetch_station(http, api, ref, start, end)
    if df.empty:
        sys.exit(f"No PM2.5 from reference monitor {ref} between {start} and {end}.")
    _write_csv(df, P.raw / f"openaq_{ref}.csv")
    last_reference_day = openaq.last_local_day(df)

    # Stop at the last day the reference monitor reported, so a silent monitor does not
    # turn into a run of empty days at the end of the window.
    if last_reference_day and last_reference_day < end:
        print(
            f"Reference monitor {ref} has no data after {last_reference_day}: "
            f"the window ends there, not on {end}."
        )
        end = last_reference_day
    window = {"start": str(start), "end": str(end), "weather": args.weather}
    _write_json(P.raw / "window.json", window)
    use_window(window)

    w = _fetch_weather(http, args.weather, start, end)
    for old in P.raw.glob("weather_*.csv"):
        old.unlink()
    _write_csv(w, P.raw / "weather.csv")


# ---------------------------------------------------------------- clean
def _stations(raw_frames: dict[int, pd.DataFrame]) -> pd.DataFrame:
    meta = _read_csv(P.raw / "locations.csv") if (P.raw / "locations.csv").exists() else None
    rows = []
    for loc, raw in raw_frames.items():
        row = {
            "location_id": loc,
            "name": raw["location"].iloc[0],
            "provider": None,
            "lat": float(raw["lat"].iloc[0]),
            "lon": float(raw["lon"].iloc[0]),
        }
        if meta is not None and loc in set(meta["location_id"]):
            m = meta.set_index("location_id").loc[loc]
            row.update(name=m["name"], provider=m["provider"])
        if loc == config.REFERENCE_LOCATION_ID and not row["provider"]:
            row["provider"] = "AirNow"
        row["is_reference"] = int(loc == config.REFERENCE_LOCATION_ID)
        rows.append(row)
    return pd.DataFrame(rows)


def cmd_clean(args: argparse.Namespace) -> None:
    ref_file = P.raw / f"openaq_{config.REFERENCE_LOCATION_ID}.csv"
    if not ref_file.exists():
        sys.exit("No raw data. Run: python -m airq fetch")
    raw_frames = {config.REFERENCE_LOCATION_ID: _read_csv(ref_file)}
    start = pd.Timestamp(config.STUDY_START, tz=config.TZ).tz_convert("UTC")
    end = pd.Timestamp(config.STUDY_END + timedelta(days=1), tz=config.TZ).tz_convert("UTC")

    hourly = pd.concat([clean.to_hourly(r) for r in raw_frames.values()], ignore_index=True)
    hourly = clean.complete_grid(hourly, start, end)
    hourly = clean.add_local_time(clean.apply_flags(hourly))
    daily = clean.daily_pm25(hourly)

    weather_raw = _read_csv(P.raw / "weather.csv")
    weather_raw["time_utc"] = pd.to_datetime(weather_raw["time_utc"], utc=True)
    weather_daily = clean.weather_daily(weather_raw)
    weather_daily = weather_daily[
        (weather_daily["date"] >= config.STUDY_START) & (weather_daily["date"] <= config.STUDY_END)
    ]

    P.processed.mkdir(parents=True, exist_ok=True)
    P.tables.mkdir(parents=True, exist_ok=True)
    _write_csv(hourly, P.processed / "hourly_pm25.csv")
    _write_csv(daily, P.processed / "daily_pm25.csv")
    _write_csv(weather_daily.round(2), P.processed / "weather_daily.csv")
    _write_csv(_stations(raw_frames), P.processed / "stations.csv")
    _write_json(_window_path(), _read_json(P.raw / "window.json"))

    _write_csv(checks.monthly_coverage(hourly), P.tables / "coverage_monthly.csv")
    _write_csv(checks.yearly_coverage(hourly), P.tables / "coverage_yearly.csv")
    _write_csv(checks.flag_counts(hourly), P.tables / "quality_flags.csv")
    # The headline audit covers the reference monitor, the station every result rests on.
    ref = config.REFERENCE_LOCATION_ID
    audit = checks.audit_summary(
        hourly[hourly["location_id"] == ref], daily[daily["location_id"] == ref]
    )
    _write_json(P.tables / "audit.json", audit)
    print(
        f"Clean: reference monitor {ref}, {len(hourly):,} hours, "
        f"{int(daily['complete'].sum()):,} of {len(daily):,} days complete"
    )


def load_processed() -> dict[str, pd.DataFrame]:
    hourly = _read_csv(P.processed / "hourly_pm25.csv")
    hourly["time_utc"] = pd.to_datetime(hourly["time_utc"], utc=True)
    hourly["time_local"] = hourly["time_utc"].dt.tz_convert(config.TZ)
    hourly["date"] = pd.to_datetime(hourly["date"]).dt.date
    daily = _read_csv(P.processed / "daily_pm25.csv", parse_dates=["date"])
    daily["date"] = daily["date"].dt.date
    weather = _read_csv(P.processed / "weather_daily.csv", parse_dates=["date"])
    weather["date"] = weather["date"].dt.date
    stations = _read_csv(P.processed / "stations.csv")
    return {"hourly": hourly, "daily": daily, "weather_daily": weather, "stations": stations}


def reference_daily(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    ref = data["daily"][data["daily"]["location_id"] == config.REFERENCE_LOCATION_ID]
    return features.daily_frame(ref, data["weather_daily"])


# ---------------------------------------------------------------- db
def cmd_db(_args: argparse.Namespace) -> None:
    data = load_processed()
    frames = {
        "stations": data["stations"],
        "hourly": data["hourly"].assign(
            time_utc=data["hourly"]["time_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            time_local=data["hourly"]["time_local"].astype(str).str[:19],
            date=data["hourly"]["date"].astype(str),
        ),
        "daily": data["daily"].assign(
            date=data["daily"]["date"].astype(str), complete=data["daily"]["complete"].astype(int)
        ),
        "weather_daily": data["weather_daily"].assign(
            date=data["weather_daily"]["date"].astype(str)
        ),
    }
    if P.db.exists():
        P.db.unlink()
    with db.connect(P.db) as con:
        db.create_schema(con, P.sql)
        db.load_tables(con, frames)
        results = db.run_queries(con, P.sql, P.tables)
    con.close()
    for name, df in results.items():
        print(f"  {name}: {len(df)} rows -> reports/tables/sql_{name}.csv")


# ---------------------------------------------------------------- analyze
def cmd_analyze(_args: argparse.Namespace) -> None:
    data = load_processed()
    ref_hourly = data["hourly"][data["hourly"]["location_id"] == config.REFERENCE_LOCATION_ID]
    daily = reference_daily(data)
    reg = analysis.prepare_daily(daily)

    effects = analysis.heating_effect(reg)
    weekend = analysis.weekday_effect(reg)
    who = analysis.who_by_year(daily)
    month = analysis.monthly_profile(ref_hourly)
    grid = analysis.hour_by_month(ref_hourly)
    by_period = analysis.hour_by_season(ref_hourly)
    weekday = analysis.weekday_profile(daily)
    worst = analysis.episodes(daily)
    coefs = analysis.weather_coefficients(reg)

    t = P.tables
    effects_df = pd.DataFrame([e.as_dict() for e in effects.values()])
    _write_csv(effects_df, t / "heating_effect.csv")
    coefs.to_csv(t / "regression_coefficients.csv", encoding="utf-8")
    _write_csv(who, t / "who_by_year.csv")
    _write_csv(month, t / "monthly_profile.csv")
    grid.to_csv(t / "hour_by_month.csv", encoding="utf-8")
    by_period.to_csv(t / "hour_by_period.csv", encoding="utf-8")
    weekday.to_csv(t / "weekday_profile.csv", encoding="utf-8")
    _write_csv(worst, t / "worst_episodes.csv")
    official_csv = P.external / "stat_gov_kz_pm25.csv"
    if official_csv.exists():
        bench = analysis.official_benchmark(who, _read_csv(official_csv))
        _write_csv(bench, t / "official_benchmark.csv")
        print(bench.to_string(index=False))

    f = P.figures
    plots.monthly_profile(month, f / "monthly_profile.png")
    plots.hour_month_heatmap(grid, f / "hour_month_heatmap.png")
    plots.who_exceedance(who, f / "who_exceedance.png")
    plots.heating_effect(effects_df, f / "heating_effect.png")
    plots.weekday_profile(weekday, f / "weekday_profile.png")
    plots.coverage_heatmap(_read_csv(t / "coverage_monthly.csv"), f / "data_coverage.png")

    complete = daily["pm25"].dropna()
    hp = by_period.loc["Heating season"]
    _write_json(
        t / "analysis.json",
        {
            "complete_days": len(complete),
            "mean_pm25": round(float(complete.mean()), 1),
            "share_days_above_who_24h_pct": round(
                100 * float((complete > config.WHO_24H).mean()), 1
            ),
            "days_above_who_24h": int((complete > config.WHO_24H).sum()),
            "days_above_75": int((complete > config.WHO_IT1_24H).sum()),
            "mean_x_who_annual": round(float(complete.mean()) / config.WHO_ANNUAL, 1),
            "worst_month": int(month.loc[month["mean"].idxmax(), "month"]),
            "worst_month_mean": float(month["mean"].max()),
            "best_month": int(month.loc[month["mean"].idxmin(), "month"]),
            "best_month_mean": float(month["mean"].min()),
            "heating_peak_hour": int(hp.idxmax()),
            "heating_peak_hour_mean": float(hp.max()),
            "heating_trough_hour": int(hp.idxmin()),
            "heating_trough_hour_mean": float(hp.min()),
            "heating_effect": {k: e.as_dict() for k, e in effects.items()},
            "weekend_effect": weekend.as_dict(),
            "worst_episode": worst.iloc[0].to_dict() if len(worst) else None,
            "who_by_year": who.to_dict(orient="records"),
            # Gaps in 2021-22 fall mostly in summer, which pushes all-period means up. The
            # calendar year with the most complete days is the fairest single-year view.
            "best_covered_year": who.loc[who["complete_days"].idxmax()].to_dict(),
        },
    )
    print("Analyze: reference monitor only; tables in reports/tables, figures in reports/figures")


# ---------------------------------------------------------------- forecast
def cmd_forecast(_args: argparse.Namespace) -> None:
    data = load_processed()
    rows = features.model_rows(features.build_features(reference_daily(data)))
    pred = forecast.backtest(rows)
    metrics = forecast.score(pred)
    folds = forecast.score_by_fold(pred)
    pred.to_csv(P.tables / "forecast_predictions.csv", encoding="utf-8")
    _write_csv(metrics, P.tables / "forecast_metrics.csv")
    _write_csv(folds, P.tables / "forecast_folds.csv")

    models = metrics[metrics["model"].isin(["ridge", "gradient_boosting"])]
    best = models.loc[models["mae"].idxmin()]
    plots.forecast_window(
        pred, best["model"], best["mae_vs_persistence_pct"], P.figures / "forecast_vs_actual.png"
    )
    _write_json(
        P.tables / "forecast.json",
        {
            "rows": len(rows),
            "folds": int(pred["fold"].nunique()),
            "test_days": len(pred),
            "test_start": pred.index.min().date(),
            "test_end": pred.index.max().date(),
            "best_model": best["model"],
            "metrics": metrics.to_dict(orient="records"),
            "folds_detail": folds.to_dict(orient="records"),
        },
    )
    print(metrics.to_string(index=False))


# ---------------------------------------------------------------- export
def cmd_export(_args: argparse.Namespace) -> None:
    data = load_processed()
    hourly = export.hourly_extract(data["hourly"], data["stations"])
    daily = export.daily_extract(data["daily"], data["weather_daily"], data["stations"])
    frames = {
        "stations": data["stations"],
        "hourly": hourly,
        "daily": daily,
        "monthly": export.monthly_extract(daily),
    }
    pred_path = P.tables / "forecast_predictions.csv"
    if pred_path.exists():
        pred = _read_csv(pred_path, parse_dates=["date"]).set_index("date")
        frames["forecast"] = export.forecast_extract(pred)
    for path in export.write_all(P.tableau, frames):
        print(f"  {path.relative_to(P.root)}")


# ---------------------------------------------------------------- low-cost sensors
def _sensor_dir() -> Path:
    return P.raw / "sensors"


def _locations(api: Http | None) -> pd.DataFrame | None:
    path = P.raw / "locations.csv"
    if path.exists():
        return _read_csv(path)
    if api is None:
        return None
    locations = openaq.find_locations(api, config.ALMATY_BBOX)
    _write_csv(locations, path)
    return locations


def _local_day(utc: object) -> date | None:
    stamp = pd.to_datetime(utc, utc=True, errors="coerce")
    return None if pd.isna(stamp) else stamp.tz_convert(config.TZ).date()


def cmd_sensors_fetch(args: argparse.Namespace) -> None:
    """Every AirGradient and Clarity location in the box, PM2.5 and humidity."""
    http = Http(cache_dir=P.raw / "cache")
    api = _api(_api_key())
    locations = _locations(api)
    if locations is None:
        print("No locations.csv and no OPENAQ_API_KEY: low-cost sensors skipped.")
        return
    low = openaq.low_cost_locations(locations)
    start = config.SENSOR_START
    end = args.end or config.last_complete_day()
    out = _sensor_dir()
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("openaq_*.csv.gz"):
        old.unlink()
    params = (config.PM25_PARAMETER, config.RH_PARAMETER)
    print(f"Low-cost locations to fetch: {len(low)} ({start} to {end})")
    fetched = []
    for _, loc in low.iterrows():
        lid = int(loc["location_id"])
        df, n_archive, n_api = _fetch_station(
            http, api, lid, start, end, params, _local_day(loc["last_utc"]), quiet=True
        )
        n_pm = int((df["parameter"] == config.PM25_PARAMETER).sum()) if len(df) else 0
        last = openaq.last_local_day(df)
        print(
            f"  {loc['provider']:<11} {lid:>8} {str(loc['name']).strip()[:40]:<40} "
            f"PM2.5 records {n_pm:>6,} (archive {n_archive:,}, API {n_api:,}), last day {last}"
        )
        if n_pm:
            _write_csv(df, out / f"openaq_{lid}.csv.gz")
            fetched.append(loc["provider"])
    counts = pd.Series(fetched, dtype=str).value_counts().to_dict()
    print(f"Low-cost locations with PM2.5: {len(fetched)} of {len(low)} {counts}")

    # Clarity sends no humidity to OpenAQ, so its correction uses the city reading.
    city = _fetch_weather(http, "auto", start, end)
    _write_csv(city, out / "city_weather.csv")
    _write_json(out / "window.json", {"start": str(start), "end": str(end)})


def _elevations(st: pd.DataFrame) -> pd.Series:
    """Ground height per sensor, cached, since a location does not move between runs."""
    path = _sensor_dir() / "elevation.csv"
    known = (
        _read_csv(path) if path.exists() else pd.DataFrame(columns=["location_id", "lat", "lon"])
    )
    merged = st[["location_id", "lat", "lon"]].merge(
        known, on=["location_id", "lat", "lon"], how="left"
    )
    if "elevation_m" not in merged or merged["elevation_m"].isna().any():
        try:
            merged["elevation_m"] = elevation.heights(Http(cache_dir=P.raw / "cache"), merged)
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            print(f"  elevation: SRTM tiles failed ({exc.__class__.__name__}), heights left out")
            return pd.Series(np.nan, index=st.index)
        _write_csv(merged, path)
    return pd.Series(merged["elevation_m"].to_numpy(), index=st.index)


def cmd_sensors(_args: argparse.Namespace) -> None:
    """Clean, correct, compare with the reference, and map winter 2025-26."""
    files = sorted(_sensor_dir().glob("openaq_*.csv.gz"))
    if not files:
        print("No low-cost sensor files. Run: python -m airq sensors-fetch")
        return
    raw = pd.concat([_read_csv(f) for f in files], ignore_index=True)
    locations = lc.with_coordinates(_read_csv(P.raw / "locations.csv"), raw)
    city_path = _sensor_dir() / "city_weather.csv"
    city = lc.city_rh(_read_csv(city_path)) if city_path.exists() else pd.Series(dtype=float)

    corrected = lc.correct(lc.hourly(raw), city)
    daily = lc.daily(corrected)
    ref_station = _read_csv(P.processed / "stations.csv").iloc[0].to_dict()
    st = lc.stations(locations, daily, ref_station)
    st["elevation_m"] = _elevations(st)
    ref_daily = load_processed()["daily"]
    ref_daily = ref_daily[ref_daily["location_id"] == config.REFERENCE_LOCATION_ID]
    bias = lc.bias(daily, ref_daily, st)
    winter = lc.winter(daily, st)
    calibration = lc.calibrate(daily, ref_daily, st)

    flags = checks.flag_counts(corrected)
    rh_source = corrected[corrected["flag"] == clean.FLAG_OK]["rh_source"].value_counts()
    _write_csv(st, P.processed / "sensors_stations.csv")
    _write_csv(daily.round(2), P.processed / "sensors_daily.csv")
    _write_csv(flags, P.tables / "sensors_quality_flags.csv")
    _write_csv(bias, P.tables / "sensor_bias.csv")
    bias_rows = lc.bias_summary(bias)
    _write_csv(pd.DataFrame(bias_rows), P.tables / "sensor_bias_summary.csv")
    _write_csv(winter, P.tables / "sensors_winter.csv")
    _write_csv(winter, P.tableau / "sensors_winter.csv")
    if len(winter) >= 2:
        plots.sensors_winter_map(winter, ref_station, P.figures / "sensors_winter_map.png")
        plots.sensors_gradient(winter, P.figures / "sensors_winter_gradient.png")

    ok = corrected["flag"].eq(clean.FLAG_OK)
    summary = {
        "label": "Low-cost sensors (indicative only)",
        "correction": "PM2.5 = 0.524 x raw - 0.0862 x RH + 5.75",
        "correction_source": lc.EPA_SOURCE,
        "locations": len(st),
        "by_provider": st["provider"].value_counts().to_dict(),
        "first_day": str(st["first_day"].min()),
        "last_day": str(st["last_day"].max()),
        "sensor_hours": len(corrected),
        "valid_hours_pct": round(100 * float(ok.mean()), 1),
        "flagged_impossible": int(corrected["flag"].eq(clean.FLAG_IMPOSSIBLE).sum()),
        "flagged_spike": int(corrected["flag"].eq(clean.FLAG_SPIKE).sum()),
        "flagged_stuck": int(corrected["flag"].eq(clean.FLAG_STUCK).sum()),
        "humidity_from_sensor_hours": int(rh_source.get("sensor", 0)),
        "humidity_from_city_hours": int(rh_source.get("city", 0)),
        "humidity_missing_hours": int(rh_source.get("", 0)),
        "bias_vs_reference": bias_rows,
        "clarity_calibration": calibration,
        "elevation_source": elevation.SRTM_SOURCE,
        "winter": lc.winter_summary(winter),
    }
    _write_json(P.tables / "sensors.json", summary)
    print(
        f"Sensors: {summary['locations']} locations {summary['by_provider']}, "
        f"{summary['valid_hours_pct']}% of sensor-hours valid"
    )
    if bias_rows:
        print(pd.DataFrame(bias_rows).to_string(index=False))
    if calibration.get("formula"):
        print(f"Clarity calibration: {calibration['formula']}, R² {calibration['r2']}")
    print(
        f"Winter map: {summary['winter'].get('sensors', 0)} sensors with "
        f"{config.WINTER_MIN_DAYS}+ complete days -> tableau/sensors_winter.csv"
    )


# ---------------------------------------------------------------- notebooks
def cmd_notebooks(_args: argparse.Namespace) -> None:
    """Re-run every notebook in place, so its tables match the latest data."""
    import nbformat
    from nbclient import NotebookClient

    if sys.platform == "win32":
        import asyncio

        # The kernel's messaging layer needs the selector loop; the Windows default
        # (Proactor) works but warns on every notebook.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    for path in sorted((P.root / "notebooks").glob("*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        NotebookClient(
            nb, timeout=900, resources={"metadata": {"path": str(path.parent)}}
        ).execute()
        # Run timestamps and machine details would change on every run; drop them.
        for cell in nb.cells:
            cell.metadata.pop("execution", None)
        nb.metadata = {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        }
        nbformat.write(nb, path)
        print(f"  {path.relative_to(P.root)}")


# ---------------------------------------------------------------- all
def _weather_block(window: dict, days_in_window: int) -> dict:
    wd = _read_csv(P.processed / "weather_daily.csv").dropna(subset=["temp_c"])
    source = wd["source"] if "source" in wd else pd.Series(window.get("weather", "isd"), wd.index)
    modelled = sorted(date.fromisoformat(d) for d in wd.loc[source == "open-meteo", "date"])
    return {
        "mode": window.get("weather", "auto"),
        "first_day": wd["date"].min() if len(wd) else None,
        "last_day": wd["date"].max() if len(wd) else None,
        "days_in_window": days_in_window,
        "days_with_weather": len(wd),
        "days_isd_measured": int((source == "isd").sum()),
        "days_open_meteo_modelled": int((source == "open-meteo").sum()),
        "days_without_weather": days_in_window - len(wd),
        "open_meteo_ranges": [[str(a), str(b)] for a, b in wx.day_ranges(modelled)],
    }


def build_metrics() -> dict:
    audit = _read_json(P.tables / "audit.json")
    an = _read_json(P.tables / "analysis.json")
    fc = _read_json(P.tables / "forecast.json")
    stations = _read_csv(P.processed / "stations.csv")
    hourly_cov = _read_csv(P.tables / "coverage_yearly.csv")
    by_model = {m["model"]: m for m in fc["metrics"]}
    best = by_model[fc["best_model"]]
    window = _read_json(_window_path())
    days_in_window = (config.STUDY_END - config.STUDY_START).days + 1
    ref = stations[stations["is_reference"] == 1].iloc[0]
    return {
        "headline_station": {
            "location_id": int(ref["location_id"]),
            "name": ref["name"],
            "provider": ref["provider"],
            "role": "reference",
            "note": "Every headline number, regression and forecast uses this monitor only.",
        },
        "study_window": {
            "start": str(config.STUDY_START),
            "end": str(config.STUDY_END),
            "time_zone": config.TZ,
        },
        "weather": _weather_block(window, days_in_window),
        "stations": stations.to_dict(orient="records"),
        "data_quality": {**audit, "coverage_by_year": hourly_cov.to_dict(orient="records")},
        "findings": {
            "mean_pm25": an["mean_pm25"],
            "mean_x_who_annual_guideline": an["mean_x_who_annual"],
            "share_days_above_who_24h_pct": an["share_days_above_who_24h_pct"],
            "days_above_who_24h": an["days_above_who_24h"],
            "days_above_75": an["days_above_75"],
            "complete_days": an["complete_days"],
            "worst_month": an["worst_month"],
            "worst_month_mean": an["worst_month_mean"],
            "best_month": an["best_month"],
            "best_month_mean": an["best_month_mean"],
            "heating_peak_hour": an["heating_peak_hour"],
            "heating_peak_hour_mean": an["heating_peak_hour_mean"],
            "heating_trough_hour": an["heating_trough_hour"],
            "heating_trough_hour_mean": an["heating_trough_hour_mean"],
            "heating_effect": an["heating_effect"],
            "weekend_effect": an["weekend_effect"],
            "worst_episode": an["worst_episode"],
            "best_covered_year": an["best_covered_year"],
        },
        "who_by_year": an["who_by_year"],
        "forecast": {
            "target": "next-day mean PM2.5",
            "validation": f"rolling origin, {fc['folds']} expanding-window folds",
            "test_days": fc["test_days"],
            "test_start": fc["test_start"],
            "test_end": fc["test_end"],
            "best_model": fc["best_model"],
            "best_mae": best["mae"],
            "best_gain_vs_persistence_pct": best["mae_vs_persistence_pct"],
            "models": by_model,
            "folds": fc["folds_detail"],
        },
        "low_cost_sensors": _read_json(P.tables / "sensors.json") or None,
    }


def _effect_text(e: dict) -> str:
    return f"{round(e['pct']):+d}% [{round(e['pct_low'])}, {round(e['pct_high'])}]"


def _ranges_text(ranges: list[list[str]]) -> str:
    return ", ".join(a if a == b else f"{a} to {b}" for a, b in ranges) or "none"


def _sensor_lines(s: dict | None) -> list[str]:
    if not s:
        return ["", "Low-cost sensors (indicative only)", "  none processed"]
    by = ", ".join(f"{k} {v}" for k, v in s["by_provider"].items())
    lines = [
        "",
        "Low-cost sensors (indicative only)",
        f"  Locations     {s['locations']} ({by}), {s['first_day']} to {s['last_day']}",
        f"  Quality       {s['valid_hours_pct']}% of sensor-hours valid; "
        f"{s['flagged_impossible']} impossible, {s['flagged_spike']} spikes, "
        f"{s['flagged_stuck']} stuck",
        f"  Correction    {s['correction']}; humidity from the sensor "
        f"{s['humidity_from_sensor_hours']:,} h, city {s['humidity_from_city_hours']:,} h, "
        f"missing {s['humidity_missing_hours']:,} h",
    ]
    for b in s["bias_vs_reference"]:
        lines.append(
            f"  Bias vs 8876  {b['provider']} ({b['scope']}): {b['sensors']} sensors, "
            f"{b['paired_days']} paired days, sensor/reference {b['median_uncorrected_ratio']} "
            f"raw, {b['median_corrected_ratio']} EPA-corrected, r {b['median_r']}"
        )
    c = s.get("clarity_calibration") or {}
    if c.get("formula"):
        lines.append(
            f"  Calibration   Clarity, {c['sensors']} sensors {c['scope']}, {c['paired_days']} "
            f"days: {c['formula']}, R² {c['r2']}; MAE raw {c['mae_raw']}, EPA {c['mae_epa']}, "
            f"calibrated {c['mae_calibrated']} ({c['mae_calibrated_leave_one_sensor_out']} "
            "leaving each sensor out)"
        )
    w = s["winter"]
    if w.get("sensors"):
        g = w["gradient"]
        lines += [
            f"  Winter        {w['window']}: {w['sensors']} sensors with "
            f"{w['min_complete_days']}+ complete days, {w['sensor_days']} sensor-days",
            f"  Sensor means  median {w['median_sensor_mean']} to "
            f"{w['median_sensor_mean_uncorrected']} µg/m³ (EPA-corrected to raw)",
            f"  WHO 24h       {w['share_sensor_days_above_who_24h_pct']}% to "
            f"{w['share_sensor_days_above_who_24h_pct_uncorrected']}% of "
            f"{w['sensor_days']} sensor-days above 15 µg/m³ (EPA-corrected to raw)",
            f"  Gradient      Spearman rho with latitude {g['latitude_rho']} "
            f"({g['latitude_rho_uncorrected']} raw), with elevation "
            f"{g.get('elevation_rho', 'n/a')} ({g.get('elevation_rho_uncorrected', 'n/a')} raw); "
            f"partial: elevation {g.get('elevation_partial_rho', 'n/a')}, "
            f"latitude {g.get('latitude_partial_rho', 'n/a')}",
            f"  Without top   leaving out {g.get('highest_sensor_left_out', 'n/a')}: elevation "
            f"{g.get('elevation_rho_without_highest', 'n/a')}, latitude "
            f"{g.get('latitude_rho_without_highest', 'n/a')}",
            f"  Rank match    corrected vs raw ranking, Spearman rho {g['rank_agreement_rho']}",
            "  Worst         "
            + "; ".join(f"{r['name'].strip()} {r['mean_pm25']}" for r in w["worst"]),
            "  Cleanest      "
            + "; ".join(f"{r['name'].strip()} {r['mean_pm25']}" for r in w["cleanest"]),
        ]
    return lines


def summary_text(m: dict) -> str:
    f, fc, q, w = m["findings"], m["forecast"], m["data_quality"], m["study_window"]
    he, wx_, hs = f["heating_effect"], m["weather"], m["headline_station"]
    month = plots.MONTH_NAMES
    lines = [
        "ALMATY PM2.5: SUMMARY",
        f"Headline station: {hs['location_id']} ({hs['provider']}, {hs['role']})",
        f"Window        {w['start']} to {w['end']} ({w['time_zone']})",
        f"Weather       NOAA ISD measured {wx_['days_isd_measured']} days, Open-Meteo modelled "
        f"{wx_['days_open_meteo_modelled']} days, none {wx_['days_without_weather']} days "
        f"(of {wx_['days_in_window']})",
        f"Modelled days {_ranges_text(wx_['open_meteo_ranges'])}",
        f"Coverage      {q['valid_hours_pct']}% of hours valid, "
        f"{q['complete_days']} of {q['days_in_window']} days complete",
        f"Flags         {q['flagged_impossible']} impossible, {q['flagged_spike']} spikes, "
        f"{q['flagged_stuck']} stuck",
        f"Mean PM2.5    {f['mean_pm25']} µg/m³ "
        f"({f['mean_x_who_annual_guideline']}x the WHO annual guideline)",
        f"WHO 24h       {f['days_above_who_24h']} of {f['complete_days']} days above 15 µg/m³ "
        f"({f['share_days_above_who_24h_pct']}%)",
        f"Best year     {int(f['best_covered_year']['year'])}: mean "
        f"{f['best_covered_year']['mean_pm25']} µg/m³, "
        f"{int(f['best_covered_year']['days_above_who_24h'])} of "
        f"{int(f['best_covered_year']['complete_days'])} days above 15 µg/m³",
        f"Worst month   {month[f['worst_month'] - 1]} ({f['worst_month_mean']}) "
        f"vs best {month[f['best_month'] - 1]} ({f['best_month_mean']})",
        f"Heating       raw {_effect_text(he['raw'])}, weather-adjusted "
        f"{_effect_text(he['weather'])}, switch window {_effect_text(he['shoulder'])}",
        f"Weekend       {_effect_text(f['weekend_effect'])}",
        f"Forecast      {fc['test_days']} test days, {fc['validation']}",
    ]
    for name, r in fc["models"].items():
        lines.append(
            f"  {name:<18} MAE {r['mae']:>6}  RMSE {r['rmse']:>6}  "
            f"vs persistence {r['mae_vs_persistence_pct']:+.1f}%"
        )
    lines += _sensor_lines(m.get("low_cost_sensors"))
    return "\n".join(lines)


def cmd_all(args: argparse.Namespace) -> None:
    steps = (
        cmd_fetch,
        cmd_clean,
        cmd_db,
        cmd_analyze,
        cmd_forecast,
        cmd_export,
        cmd_sensors_fetch,
        cmd_sensors,
    )
    for step in steps:
        print(f"\n== {step.__name__.removeprefix('cmd_').replace('_', '-')}")
        step(args)
    cmd_summary(args)


def cmd_summary(_args: argparse.Namespace) -> None:
    m = build_metrics()
    _write_json(P.metrics, m)
    print("\n" + summary_text(m))
    print("\nWritten: reports/metrics.json")


COMMANDS = {
    "fetch": cmd_fetch,
    "clean": cmd_clean,
    "db": cmd_db,
    "analyze": cmd_analyze,
    "forecast": cmd_forecast,
    "export": cmd_export,
    "sensors-fetch": cmd_sensors_fetch,
    "sensors": cmd_sensors,
    "notebooks": cmd_notebooks,
    "summary": cmd_summary,
    "all": cmd_all,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="airq", description="Almaty PM2.5 pipeline")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument(
        "--weather",
        choices=["auto", "isd", "open-meteo"],
        default="auto",
        help="auto (default): NOAA ISD where it has the day, Open-Meteo for the rest",
    )
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=None,
        help="last day to fetch, YYYY-MM-DD (default: yesterday in Almaty)",
    )
    args = parser.parse_args(argv)
    if args.command not in ("fetch", "all"):
        load_window()
    if hasattr(sys.stdout, "reconfigure"):
        # PowerShell's default code page cannot print µ, ³ or №.
        sys.stdout.reconfigure(encoding="utf-8")
    COMMANDS[args.command](args)
