"""US EPA Air Quality Index for PM2.5, using the breakpoints in force since 6 May 2024."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# (C_low, C_high, I_low, I_high, category). Concentrations in µg/m³, 24-hour average.
BREAKPOINTS: tuple[tuple[float, float, int, int, str], ...] = (
    (0.0, 9.0, 0, 50, "Good"),
    (9.1, 35.4, 51, 100, "Moderate"),
    (35.5, 55.4, 101, 150, "Unhealthy for Sensitive Groups"),
    (55.5, 125.4, 151, 200, "Unhealthy"),
    (125.5, 225.4, 201, 300, "Very Unhealthy"),
    (225.5, 325.4, 301, 500, "Hazardous"),
)
CATEGORIES = [b[4] for b in BREAKPOINTS]


def truncate(conc: float) -> float:
    """EPA truncates PM2.5 to one decimal before the lookup; it does not round."""
    return math.floor(conc * 10 + 1e-9) / 10


def aqi(conc: float) -> int | None:
    if conc is None or (isinstance(conc, float) and math.isnan(conc)) or conc < 0:
        return None
    c = truncate(conc)
    for c_lo, c_hi, i_lo, i_hi, _ in BREAKPOINTS:
        if c <= c_hi:
            # Values between two breakpoints (e.g. 9.05 before truncation) cannot occur after
            # truncation, so the first band whose top is at or above c is the right one.
            return round((i_hi - i_lo) / (c_hi - c_lo) * (c - c_lo) + i_lo)
    return 500


def category(conc: float) -> str | None:
    if aqi(conc) is None:
        return None
    c = truncate(conc)
    return next((b[4] for b in BREAKPOINTS if c <= b[1]), CATEGORIES[-1])


def aqi_series(conc: pd.Series) -> pd.Series:
    return conc.map(lambda c: aqi(c) if pd.notna(c) else np.nan).astype("Float64")


def category_series(conc: pd.Series) -> pd.Series:
    return conc.map(lambda c: category(c) if pd.notna(c) else None)
