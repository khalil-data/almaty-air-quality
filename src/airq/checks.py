"""Data quality report: what share of each month we actually observed, and what we threw out."""

from __future__ import annotations

import pandas as pd

from airq.clean import FLAG_MISSING, FLAG_OK


def monthly_coverage(flagged: pd.DataFrame) -> pd.DataFrame:
    """Share of valid hours per station per calendar month (local time)."""
    df = flagged.assign(
        valid=flagged["flag"].eq(FLAG_OK),
        month_start=flagged["time_local"].dt.strftime("%Y-%m"),
    )
    out = (
        df.groupby(["location_id", "month_start"])
        .agg(hours=("valid", "size"), valid_hours=("valid", "sum"))
        .reset_index()
    )
    out["coverage_pct"] = (100 * out["valid_hours"] / out["hours"]).round(1)
    return out


def yearly_coverage(flagged: pd.DataFrame) -> pd.DataFrame:
    df = flagged.assign(valid=flagged["flag"].eq(FLAG_OK))
    out = df.groupby(["location_id", "year"]).agg(
        hours=("valid", "size"), valid_hours=("valid", "sum")
    )
    out["coverage_pct"] = (100 * out["valid_hours"] / out["hours"]).round(1)
    return out.reset_index()


def flag_counts(flagged: pd.DataFrame) -> pd.DataFrame:
    counts = flagged.groupby(["location_id", "flag"]).size().unstack(fill_value=0)
    counts["total_hours"] = counts.sum(axis=1)
    reported = counts["total_hours"] - counts.get(FLAG_MISSING, 0)
    counts["missing_pct"] = (100 * counts.get(FLAG_MISSING, 0) / counts["total_hours"]).round(1)
    dropped = counts.drop(
        columns=["total_hours", "missing_pct", FLAG_OK, FLAG_MISSING], errors="ignore"
    ).sum(axis=1)
    counts["dropped_pct_of_reported"] = (100 * dropped / reported).round(2)
    return counts.reset_index()


def audit_summary(flagged: pd.DataFrame, daily: pd.DataFrame) -> dict[str, float | int]:
    fc = flag_counts(flagged)
    total = int(fc["total_hours"].sum())
    valid = int(flagged["flag"].eq(FLAG_OK).sum())
    return {
        "hours_in_window": total,
        "valid_hours": valid,
        "valid_hours_pct": round(100 * valid / total, 1),
        "flagged_impossible": int(flagged["flag"].eq("impossible").sum()),
        "flagged_spike": int(flagged["flag"].eq("spike").sum()),
        "flagged_stuck": int(flagged["flag"].eq("stuck").sum()),
        "complete_days": int(daily["complete"].sum()),
        "days_in_window": len(daily),
    }
