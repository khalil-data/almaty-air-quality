"""Low-cost sensors: Clarity and AirGradient PM2.5 across Almaty.

These readings are indicative. They go through the same checks as the reference monitor,
then a humidity correction, and their bias against the reference is measured where the
two overlap. Nothing here feeds the headline results, which rest on monitor 8876 alone.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from scipy import stats

from airq import clean, config

# US-wide correction for Plantower sensors, fitted against regulatory monitors:
# Barkjohn, Gantt and Clements (2021), Atmos. Meas. Tech. 14, 4617-4637.
EPA_SLOPE = 0.524
EPA_RH = -0.0862
EPA_INTERCEPT = 5.75
EPA_SOURCE = (
    "Barkjohn, Gantt and Clements (2021), Atmos. Meas. Tech. 14, 4617-4637, "
    "doi:10.5194/amt-14-4617-2021"
)
LABEL = "low-cost, indicative"
MIN_PAIRED_DAYS = 30
# A sensor whose daily readings barely move with the monitor is failing, not biased, and
# no straight line can fix it. Such sensors stay out of the calibration fit.
MIN_TRACKING_R = 0.5


def epa_correction(pm25: pd.Series, rh: pd.Series) -> pd.Series:
    """PM2.5 = 0.524 x raw - 0.0862 x RH + 5.75, never below zero.

    Optical sensors count swollen water droplets as particles, so humid air reads high.
    Without a humidity reading the hour stays uncorrected and drops out (NaN).
    """
    corrected = EPA_SLOPE * pm25 + EPA_RH * rh + EPA_INTERCEPT
    return corrected.clip(lower=0)


def distance_km(lat: pd.Series, lon: pd.Series, lat0: float, lon0: float) -> pd.Series:
    """Great-circle distance, accurate to metres at city scale."""
    lat1, lon1 = np.radians(lat.astype(float)), np.radians(lon.astype(float))
    lat2, lon2 = np.radians(lat0), np.radians(lon0)
    a = (
        np.sin((lat1 - lat2) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon1 - lon2) / 2) ** 2
    )
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _param_hourly(raw: pd.DataFrame, parameter: str, name: str) -> pd.DataFrame:
    rows = raw[raw["parameter"] == parameter]
    return clean.to_hourly(rows).rename(columns={"pm25_raw": name})


def hourly(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per sensor-hour from its first to its last report, with gaps as rows.

    A sensor's own span sets its grid: a sensor installed in 2026 is not 'missing' in 2024.
    """
    pm = _param_hourly(raw, config.PM25_PARAMETER, "pm25_raw")
    rh = _param_hourly(raw, config.RH_PARAMETER, "rh_sensor")
    frames = []
    for loc, grp in pm.groupby("location_id"):
        grid = pd.date_range(grp["time_utc"].min(), grp["time_utc"].max(), freq="h")
        g = grp.set_index("time_utc")[["pm25_raw"]].reindex(grid)
        g.index.name = "time_utc"
        g["location_id"] = loc
        frames.append(g.reset_index())
    if not frames:
        return pd.DataFrame(columns=["location_id", "time_utc", "pm25_raw", "rh_sensor"])
    out = pd.concat(frames, ignore_index=True)
    out = out.merge(rh, on=["location_id", "time_utc"], how="left")
    return out[["location_id", "time_utc", "pm25_raw", "rh_sensor"]]


def city_rh(weather: pd.DataFrame) -> pd.Series:
    """Hourly city humidity, filled across short gaps (ISD reports every three hours)."""
    if weather.empty:
        return pd.Series(dtype=float)
    w = weather.assign(time_utc=pd.to_datetime(weather["time_utc"], utc=True))
    s = w.groupby("time_utc")["rh_pct"].mean()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"))
    return s.interpolate(limit=3, limit_area="inside")


def correct(hourly_rows: pd.DataFrame, city: pd.Series) -> pd.DataFrame:
    """Flag bad hours with the reference rules, then apply the humidity correction.

    The sensor's own humidity comes first. Clarity reports none to OpenAQ, so it takes the
    city reading for the same hour.
    """
    df = clean.apply_flags(hourly_rows)
    own = df["rh_sensor"].where(df["rh_sensor"].between(0, 100))
    from_city = df["time_utc"].map(city) if len(city) else pd.Series(np.nan, index=df.index)
    df["rh_pct"] = own.fillna(from_city)
    df["rh_source"] = np.where(own.notna(), "sensor", np.where(from_city.notna(), "city", ""))
    df["pm25_uncorrected"] = df["pm25"]
    df["pm25"] = epa_correction(df["pm25_uncorrected"], df["rh_pct"])
    return clean.add_local_time(df)


def daily(corrected: pd.DataFrame) -> pd.DataFrame:
    """Daily means per sensor, corrected and not, under the same 18-hour rule.

    One extra rule for low-cost sensors: a day with any impossible hour is dropped whole.
    A failing sensor that reads 1,500 one hour also reads 400 the next, and 400 passes
    every hourly check.
    """
    corr = clean.daily_pm25(corrected)
    raw = clean.daily_pm25(corrected.assign(pm25=corrected["pm25_uncorrected"]))
    out = corr.merge(
        raw[["location_id", "date", "pm25", "complete"]].rename(
            columns={"pm25": "pm25_uncorrected", "complete": "complete_uncorrected"}
        ),
        on=["location_id", "date"],
    )
    keys = ["location_id", "date"]
    faults = corrected["flag"].eq(clean.FLAG_IMPOSSIBLE).groupby([corrected[k] for k in keys])
    out = out.merge(faults.sum().rename("impossible_hours").reset_index(), on=keys, how="left")
    faulty = out["impossible_hours"] > 0
    out.loc[faulty, ["complete", "complete_uncorrected"]] = False
    out.loc[faulty, ["pm25", "pm25_max", "pm25_uncorrected"]] = np.nan
    rh = corrected.groupby(keys)["rh_pct"].mean().rename("rh_pct")
    return out.merge(rh.reset_index(), on=keys, how="left")


def with_coordinates(locations: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Fill a missing name or position from the records themselves."""
    first = raw.groupby("location_id")[["location", "lat", "lon"]].first()
    out = locations.set_index("location_id")
    out["name"] = out["name"].fillna(first["location"])
    out["lat"] = out["lat"].fillna(first["lat"])
    out["lon"] = out["lon"].fillna(first["lon"])
    return out.reset_index()


def stations(locations: pd.DataFrame, daily_rows: pd.DataFrame, ref: dict) -> pd.DataFrame:
    seen = daily_rows.groupby("location_id")["date"].agg(first_day="min", last_day="max")
    done = daily_rows[daily_rows["complete"]].groupby("location_id").size().rename("complete_days")
    s = locations.set_index("location_id")[["name", "provider", "lat", "lon"]].copy()
    s["name"] = s["name"].astype(str).str.strip()
    s = s.join(seen, how="inner").join(done).fillna({"complete_days": 0})
    s["complete_days"] = s["complete_days"].astype(int)
    s["distance_to_reference_km"] = distance_km(s["lat"], s["lon"], ref["lat"], ref["lon"]).round(1)
    s["data_class"] = LABEL
    return s.reset_index()


def bias(
    sensor_daily: pd.DataFrame, reference_daily: pd.DataFrame, st: pd.DataFrame
) -> pd.DataFrame:
    """Each sensor against the reference monitor on days both have a complete record."""
    ref = reference_daily.dropna(subset=["pm25"])[["date", "pm25"]].rename(
        columns={"pm25": "reference"}
    )
    pairs = sensor_daily[sensor_daily["complete"]].merge(ref, on="date")
    rows = []
    for loc, g in pairs.groupby("location_id"):
        g = g.dropna(subset=["pm25", "pm25_uncorrected"])
        if len(g) < MIN_PAIRED_DAYS:
            continue
        rows.append(
            {
                "location_id": loc,
                "paired_days": len(g),
                "reference_mean": g["reference"].mean(),
                "uncorrected_mean": g["pm25_uncorrected"].mean(),
                "corrected_mean": g["pm25"].mean(),
                "uncorrected_bias": (g["pm25_uncorrected"] - g["reference"]).mean(),
                "corrected_bias": (g["pm25"] - g["reference"]).mean(),
                "uncorrected_ratio": g["pm25_uncorrected"].mean() / g["reference"].mean(),
                "corrected_ratio": g["pm25"].mean() / g["reference"].mean(),
                "corrected_mae": (g["pm25"] - g["reference"]).abs().mean(),
                "r": g["pm25"].corr(g["reference"]),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    meta = st[["location_id", "name", "provider", "distance_to_reference_km"]]
    return meta.merge(out, on="location_id").round(3)


def bias_summary(b: pd.DataFrame, near_km: float = config.NEAR_REFERENCE_KM) -> list[dict]:
    """Per network: medians across sensors, for all sensors and for those near the monitor."""
    rows = []
    if b.empty:
        return rows
    for provider, g in b.groupby("provider"):
        near = g[g["distance_to_reference_km"] <= near_km]
        for scope, part in (("all", g), (f"within {near_km:g} km", near)):
            # A near subset that holds every sensor would only repeat the row above.
            if part.empty or (scope != "all" and len(part) == len(g)):
                continue
            rows.append(
                {
                    "provider": provider,
                    "scope": scope,
                    "sensors": len(part),
                    "paired_days": int(part["paired_days"].sum()),
                    "median_uncorrected_ratio": round(float(part["uncorrected_ratio"].median()), 2),
                    "median_corrected_ratio": round(float(part["corrected_ratio"].median()), 2),
                    "median_uncorrected_bias": round(float(part["uncorrected_bias"].median()), 1),
                    "median_corrected_bias": round(float(part["corrected_bias"].median()), 1),
                    "median_r": round(float(part["r"].median()), 2),
                }
            )
    return rows


def winter(
    sensor_daily: pd.DataFrame,
    st: pd.DataFrame,
    start: date = config.WINTER_START,
    end: date = config.WINTER_END,
    min_days: int = config.WINTER_MIN_DAYS,
) -> pd.DataFrame:
    """Winter mean per sensor, ranked from worst to cleanest."""
    d = sensor_daily[
        sensor_daily["complete"] & (sensor_daily["date"] >= start) & (sensor_daily["date"] <= end)
    ].dropna(subset=["pm25"])
    g = d.groupby("location_id")["pm25"]
    out = pd.DataFrame(
        {
            "complete_days": g.size(),
            "mean_pm25": g.mean(),
            "median_pm25": g.median(),
            "mean_pm25_uncorrected": d.groupby("location_id")["pm25_uncorrected"].mean(),
            "days_above_who_24h": g.apply(lambda s: int((s > config.WHO_24H).sum())),
            "days_above_who_24h_uncorrected": d.groupby("location_id")["pm25_uncorrected"].apply(
                lambda s: int((s > config.WHO_24H).sum())
            ),
        }
    ).reset_index()
    out = out[out["complete_days"] >= min_days]
    out["share_above_who_24h_pct"] = 100 * out["days_above_who_24h"] / out["complete_days"]
    out["share_above_who_24h_pct_uncorrected"] = (
        100 * out["days_above_who_24h_uncorrected"] / out["complete_days"]
    )
    cols = ["location_id", "name", "provider", "lat", "lon", "elevation_m"]
    meta = st[[c for c in cols if c in st] + ["distance_to_reference_km"]]
    out = meta.merge(out, on="location_id")
    out = out.sort_values("mean_pm25", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out["winter"] = f"{start} to {end}"
    out["data_class"] = LABEL
    rounding = {"mean_pm25": 1, "median_pm25": 1, "mean_pm25_uncorrected": 1}
    shares = {"share_above_who_24h_pct": 1, "share_above_who_24h_pct_uncorrected": 1}
    return out.round({**rounding, **shares})


def _fit(x: pd.Series, y: pd.Series) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    r2 = 1 - ((y - (intercept + slope * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return float(slope), float(intercept), float(r2)


def calibrate(
    sensor_daily: pd.DataFrame,
    reference_daily: pd.DataFrame,
    st: pd.DataFrame,
    provider: str = "Clarity",
    near_km: float = config.NEAR_REFERENCE_KM,
) -> dict:
    """Local straight-line calibration of one network's raw daily means against 8876.

    Only sensors within `near_km` of the monitor are used, so the fit learns how the sensor
    reads, not how air differs across town. The fit is scored twice: on the days it was
    fitted to, and leaving each sensor out in turn, which is how it would do on a sensor
    it has never seen.
    """
    near = st[(st["provider"] == provider) & (st["distance_to_reference_km"] <= near_km)]
    ref = reference_daily.dropna(subset=["pm25"])[["date", "pm25"]].rename(
        columns={"pm25": "reference"}
    )
    # Raw completeness, so the fit does not depend on which hours had a humidity reading.
    pairs = sensor_daily[
        sensor_daily["complete_uncorrected"] & sensor_daily["location_id"].isin(near["location_id"])
    ].merge(ref, on="date")
    pairs = pairs.dropna(subset=["pm25_uncorrected", "reference"])
    tracking = pairs.groupby("location_id").apply(
        lambda g: g["pm25_uncorrected"].corr(g["reference"]), include_groups=False
    )
    dropped = tracking[tracking < MIN_TRACKING_R]
    pairs = pairs[~pairs["location_id"].isin(dropped.index)]
    left_out = [
        {
            "location_id": int(loc),
            "name": str(near.set_index("location_id").loc[loc, "name"]),
            "r": round(float(r), 2),
        }
        for loc, r in dropped.items()
    ]
    if pairs["location_id"].nunique() < 2:
        return {"provider": provider, "sensors": int(pairs["location_id"].nunique())}
    x, y = pairs["pm25_uncorrected"], pairs["reference"]
    slope, intercept, r2 = _fit(x, y)
    held_out = []
    for loc in pairs["location_id"].unique():
        train, test = pairs[pairs["location_id"] != loc], pairs[pairs["location_id"] == loc]
        b, a, _ = _fit(train["pm25_uncorrected"], train["reference"])
        held_out.append((a + b * test["pm25_uncorrected"] - test["reference"]).abs())
    held = pd.concat(held_out)
    epa = pairs.dropna(subset=["pm25"])
    return {
        "provider": provider,
        "scope": f"within {near_km:g} km of 8876",
        "sensors": int(pairs["location_id"].nunique()),
        "paired_days": len(pairs),
        "formula": f"reference = {intercept:.2f} + {slope:.3f} x raw",
        "slope": round(slope, 3),
        "intercept": round(intercept, 2),
        "r2": round(r2, 2),
        "mae_raw": round(float((x - y).abs().mean()), 1),
        "mae_epa": round(float((epa["pm25"] - epa["reference"]).abs().mean()), 1),
        "mae_calibrated": round(float((intercept + slope * x - y).abs().mean()), 1),
        "mae_calibrated_leave_one_sensor_out": round(float(held.mean()), 1),
        "reference_mean": round(float(y.mean()), 1),
        "min_tracking_r": MIN_TRACKING_R,
        "left_out": left_out,
    }


def gradient(w: pd.DataFrame) -> dict:
    """How winter means line up with latitude and with ground height.

    Spearman ranks are used because a few very clean mountain sensors would dominate a
    straight-line fit. Each check runs on corrected and on raw means: a ranking that holds
    under both does not depend on the correction.
    """
    out: dict[str, float | int | None] = {"sensors": len(w)}
    for col, tag in (("mean_pm25", ""), ("mean_pm25_uncorrected", "_uncorrected")):
        rho, p = stats.spearmanr(w["lat"], w[col])
        out[f"latitude_rho{tag}"] = round(float(rho), 2)
        out[f"latitude_p{tag}"] = float(p)
        if "elevation_m" in w and w["elevation_m"].notna().sum() >= 10:
            e = w.dropna(subset=["elevation_m"])
            rho, p = stats.spearmanr(e["elevation_m"], e[col])
            out[f"elevation_rho{tag}"] = round(float(rho), 2)
            out[f"elevation_p{tag}"] = float(p)
    if "elevation_m" in w and w["elevation_m"].notna().sum() >= 10:
        e = w.dropna(subset=["elevation_m"])
        ranks = e[["lat", "elevation_m", "mean_pm25"]].rank()
        out["latitude_vs_elevation_rho"] = round(float(ranks["lat"].corr(ranks["elevation_m"])), 2)
        # Partial rank correlation: each variable with the other one held fixed.
        for var, other in (("elevation_m", "lat"), ("lat", "elevation_m")):
            ry = ranks["mean_pm25"] - np.poly1d(np.polyfit(ranks[other], ranks["mean_pm25"], 1))(
                ranks[other]
            )
            rx = ranks[var] - np.poly1d(np.polyfit(ranks[other], ranks[var], 1))(ranks[other])
            name = "elevation" if var == "elevation_m" else "latitude"
            out[f"{name}_partial_rho"] = round(float(np.corrcoef(rx, ry)[0, 1]), 2)
        # The highest sensor (Medeu, at the mountain foot) is far cleaner than the rest; the
        # ranking should not lean on it alone.
        rest = e.drop(index=e["elevation_m"].idxmax())
        out["highest_sensor_left_out"] = str(e.loc[e["elevation_m"].idxmax(), "name"])
        out["elevation_rho_without_highest"] = round(
            float(stats.spearmanr(rest["elevation_m"], rest["mean_pm25"])[0]), 2
        )
        out["latitude_rho_without_highest"] = round(
            float(stats.spearmanr(rest["lat"], rest["mean_pm25"])[0]), 2
        )
        out["elevation_min_m"] = float(e["elevation_m"].min())
        out["elevation_max_m"] = float(e["elevation_m"].max())
    out["rank_agreement_rho"] = round(
        float(stats.spearmanr(w["mean_pm25"], w["mean_pm25_uncorrected"])[0]), 2
    )
    return out


def winter_summary(w: pd.DataFrame, top: int = 5) -> dict:
    if w.empty:
        return {"sensors": 0}
    days = int(w["complete_days"].sum())
    above = int(w["days_above_who_24h"].sum())
    above_raw = int(w["days_above_who_24h_uncorrected"].sum())

    def named(rows: pd.DataFrame) -> list[dict]:
        cols = ["location_id", "name", "provider", "mean_pm25", "mean_pm25_uncorrected"]
        cols += ["complete_days"] + (["elevation_m"] if "elevation_m" in rows else [])
        return rows[cols].to_dict(orient="records")

    raw_rank = w.sort_values("mean_pm25_uncorrected", ascending=False)
    return {
        "window": w["winter"].iloc[0],
        "sensors": len(w),
        "by_provider": w["provider"].value_counts().to_dict(),
        "sensor_days": days,
        "sensor_days_above_who_24h": above,
        "share_sensor_days_above_who_24h_pct": round(100 * above / days, 1),
        "sensor_days_above_who_24h_uncorrected": above_raw,
        "share_sensor_days_above_who_24h_pct_uncorrected": round(100 * above_raw / days, 1),
        "median_sensor_mean": round(float(w["mean_pm25"].median()), 1),
        "median_sensor_mean_uncorrected": round(float(w["mean_pm25_uncorrected"].median()), 1),
        "highest_sensor_mean": float(w["mean_pm25"].max()),
        "lowest_sensor_mean": float(w["mean_pm25"].min()),
        "highest_sensor_mean_uncorrected": float(w["mean_pm25_uncorrected"].max()),
        "lowest_sensor_mean_uncorrected": float(w["mean_pm25_uncorrected"].min()),
        "worst": named(w.head(top)),
        "cleanest": named(w.tail(top).iloc[::-1]),
        "worst_uncorrected_ids": raw_rank["location_id"].head(top).tolist(),
        "cleanest_uncorrected_ids": raw_rank["location_id"].tail(top).iloc[::-1].tolist(),
        "gradient": gradient(w),
        "min_complete_days": config.WINTER_MIN_DAYS,
    }
