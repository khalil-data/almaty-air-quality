"""Patterns, WHO comparison, the heating season effect and the weekday effect."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from airq import config
from airq.clean import is_heating

HAC_LAGS = 7


@dataclass(frozen=True)
class Effect:
    """A log-point coefficient turned into a percent change with a 95 % interval."""

    name: str
    coef: float
    ci_low: float
    ci_high: float
    pct: float
    pct_low: float
    pct_high: float
    p_value: float
    n_days: int

    def as_dict(self) -> dict[str, float | int | str]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def pct(log_points: float) -> float:
    return 100 * (np.exp(log_points) - 1)


def prepare_daily(daily: pd.DataFrame) -> pd.DataFrame:
    """Complete days with weather, plus the calendar fields the regressions use."""
    df = daily.dropna(subset=["pm25", "temp_c", "wind_ms", "rh_pct"]).copy()
    df = df[df["pm25"] > 0]
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df = df.sort_index()
    df["log_pm"] = np.log(df["pm25"])
    df["heating"] = is_heating(pd.Series(df.index, index=df.index)).astype(int)
    df["weekend"] = (df.index.day_of_week >= 5).astype(int)
    df["year"] = df.index.year
    df["month"] = df.index.month
    df["dow"] = df.index.day_of_week
    df["temp_sq"] = df["temp_c"] ** 2
    return df


def _effect(model, term: str, name: str) -> Effect:
    coef = float(model.params[term])
    lo, hi = (float(x) for x in model.conf_int().loc[term])
    return Effect(
        name, coef, lo, hi, pct(coef), pct(lo), pct(hi), float(model.pvalues[term]), int(model.nobs)
    )


def fit_hac(formula: str, data: pd.DataFrame):
    """OLS with Newey-West errors: smog lasts days, so residuals are autocorrelated."""
    return smf.ols(formula, data=data).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})


WEATHER_TERMS = "temp_c + temp_sq + wind_ms + rh_pct + pressure_hpa"


def heating_effect(df: pd.DataFrame) -> dict[str, Effect]:
    """Three estimates of how much higher PM2.5 runs when the heating is on.

    raw:       heating dummy and year only, the gap a casual chart would show.
    weather:   adds temperature (with a square term), wind, humidity and pressure, so cold
               still air is not credited to the boilers.
    shoulder:  only days within 30 days of the 15 October and 15 April switch dates, where
               weather on each side of the switch is similar.
    """
    raw = fit_hac("log_pm ~ heating + C(year)", df)
    weather = fit_hac(f"log_pm ~ heating + {WEATHER_TERMS} + C(year) + C(dow)", df)
    shoulder_days = shoulder(df.index)
    sh = fit_hac(f"log_pm ~ heating + {WEATHER_TERMS} + C(year) + C(dow)", df[shoulder_days])
    return {
        "raw": _effect(raw, "heating", "Heating season, no controls"),
        "weather": _effect(weather, "heating", "Heating season, weather controls"),
        "shoulder": _effect(sh, "heating", "Heating switch, +/-30 days only"),
    }


def shoulder(index: pd.DatetimeIndex, window: int = 30) -> np.ndarray:
    out = np.zeros(len(index), dtype=bool)
    for year in sorted(set(index.year)):
        for month, day in (config.HEATING_START, config.HEATING_END):
            switch = pd.Timestamp(year, month, day)
            out |= np.abs((index - switch).days) <= window
    return out


def weekday_effect(df: pd.DataFrame) -> Effect:
    model = fit_hac(f"log_pm ~ weekend + {WEATHER_TERMS} + C(year) + C(month)", df)
    return _effect(model, "weekend", "Weekend vs weekday, weather and month controls")


def weather_coefficients(df: pd.DataFrame) -> pd.DataFrame:
    model = fit_hac(f"log_pm ~ heating + {WEATHER_TERMS} + C(year) + C(dow)", df)
    terms = ["heating", "temp_c", "temp_sq", "wind_ms", "rh_pct", "pressure_hpa"]
    ci = model.conf_int().loc[terms]
    return pd.DataFrame(
        {
            "coef": model.params[terms],
            "ci_low": ci[0],
            "ci_high": ci[1],
            "p_value": model.pvalues[terms],
        }
    ).round(4)


def monthly_profile(hourly: pd.DataFrame) -> pd.DataFrame:
    """Mean of complete-month values by calendar month, across all years."""
    g = hourly.dropna(subset=["pm25"]).groupby("month")["pm25"]
    return g.agg(mean="mean", median="median", p90=lambda s: s.quantile(0.9)).round(1).reset_index()


def hour_by_season(hourly: pd.DataFrame) -> pd.DataFrame:
    h = hourly.dropna(subset=["pm25"])
    heating = np.where(is_heating(pd.Series(h["date"])).to_numpy(), "Heating season", "Non-heating")
    return (
        h.assign(period=heating).groupby(["period", "hour"])["pm25"].mean().round(1).unstack("hour")
    )


def hour_by_month(hourly: pd.DataFrame) -> pd.DataFrame:
    h = hourly.dropna(subset=["pm25"])
    return h.groupby(["month", "hour"])["pm25"].mean().round(1).unstack("hour")


def weekday_profile(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.dropna(subset=["pm25"]).copy()
    d["heating"] = is_heating(pd.Series(d.index, index=d.index)).to_numpy()
    out = d.groupby([d["heating"], d.index.day_of_week])["pm25"].mean().round(1).unstack(0)
    out.columns = ["Non-heating" if not c else "Heating season" for c in out.columns]
    out.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    return out


def who_by_year(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    d["year"] = d.index.year
    g = d.groupby("year")
    out = pd.DataFrame(
        {
            "days_in_window": g.size(),
            "complete_days": g["pm25"].count(),
            "days_above_who_24h": g["pm25"].apply(lambda s: int((s > config.WHO_24H).sum())),
            "days_above_75": g["pm25"].apply(lambda s: int((s > config.WHO_IT1_24H).sum())),
            "mean_pm25": g["pm25"].mean().round(1),
        }
    )
    out["share_above_who_24h_pct"] = (100 * out["days_above_who_24h"] / out["complete_days"]).round(
        1
    )
    out["annual_mean_x_who"] = (out["mean_pm25"] / config.WHO_ANNUAL).round(1)
    return out.reset_index()


def episodes(daily: pd.DataFrame, level: float = config.WHO_IT1_24H, top: int = 10) -> pd.DataFrame:
    """Runs of consecutive complete days above `level`. A missing day ends a run."""
    above = daily["pm25"] > level
    run_id = (above != above.shift()).cumsum()
    rows = []
    for _, grp in daily[above].groupby(run_id[above]):
        rows.append(
            {
                "start": grp.index.min().date(),
                "end": grp.index.max().date(),
                "days": len(grp),
                "mean_pm25": round(float(grp["pm25"].mean()), 1),
                "peak_day_pm25": round(float(grp["pm25"].max()), 1),
                "mean_temp_c": round(float(grp["temp_c"].mean()), 1) if "temp_c" in grp else None,
                "mean_wind_ms": round(float(grp["wind_ms"].mean()), 2)
                if "wind_ms" in grp
                else None,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return (
        out.sort_values(["peak_day_pm25", "days"], ascending=False).head(top).reset_index(drop=True)
    )


def official_benchmark(who: pd.DataFrame, official: pd.DataFrame) -> pd.DataFrame:
    """Our yearly means next to the Bureau of National Statistics figure for Almaty.

    `official` needs two columns: year and pm25_official (µg/m³).
    """
    out = who[["year", "complete_days", "mean_pm25"]].merge(official, on="year", how="inner")
    out["difference"] = (out["mean_pm25"] - out["pm25_official"]).round(1)
    return out
