"""Charts for the README. Each title states the finding, using numbers from the data."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, patheffects
from matplotlib.colors import LinearSegmentedColormap

from airq import config

# The same navy and blue scale as kamal-khalil.com, so the repo and the site match.
NAVY = "#06152c"
INK = "#071a33"
BLUE = "#0b4f8a"
MID = "#3b6fa8"
SKY = "#5ca9ee"
SOFT = "#b9cbe2"
PAPER = "#f5f9ff"
GRID = "#dbe6f2"
MUTED = "#41679b"
SEQUENTIAL = LinearSegmentedColormap.from_list("almaty_navy", [PAPER, "#79c7ff", MID, BLUE, NAVY])
MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

SOURCE_PM = "Source: OpenAQ archive, US EPA AirNow monitor 8876, Almaty"
SOURCE_PM_WX = SOURCE_PM + "; NOAA ISD station 36870, Open-Meteo for days it lacks"

_FONT_DIR = config.find_root() / "assets" / "fonts"
for _font in sorted(_FONT_DIR.glob("*.ttf")):
    font_manager.fontManager.addfont(str(_font))
_HAS_BRAND_FONTS = any(_FONT_DIR.glob("SpaceGrotesk-*.ttf"))
BODY_FONT = "Space Grotesk" if _HAS_BRAND_FONTS else "DejaVu Sans"
MONO_FONT = "DM Mono" if any(_FONT_DIR.glob("DMMono-*.ttf")) else "DejaVu Sans Mono"

plt.rcParams.update(
    {
        "font.family": BODY_FONT,
        "font.size": 10,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "axes.edgecolor": SOFT,
        "axes.labelcolor": MUTED,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "ytick.left": False,
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.25,
    }
)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep file properties clean of library version strings.
    fig.savefig(path, facecolor=PAPER, metadata={"Software": None})
    plt.close(fig)
    return path


def _subtitle(ax: plt.Axes, text: str) -> None:
    ax.text(0, 1.025, text, transform=ax.transAxes, color=MUTED, fontsize=9.5, va="bottom")


def _source(fig: plt.Figure, text: str) -> None:
    # Placed after layout so it always sits under the lowest label, whatever the chart.
    renderer = fig.canvas.get_renderer()
    bottom = fig.get_tightbbox(renderer).y0 / fig.get_figheight()
    left = fig.axes[0].get_position().x0
    fig.text(
        left,
        bottom - 0.03,
        text.upper(),
        family=MONO_FONT,
        color=MUTED,
        fontsize=7.2,
        ha="left",
        va="top",
    )


def _who_line(ax: plt.Axes, label_x: float, label_y: float = config.WHO_24H) -> None:
    ax.axhline(config.WHO_24H, color=NAVY, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(
        label_x,
        label_y,
        "WHO 24-h guideline, 15 µg/m³",
        color=NAVY,
        fontsize=8.5,
        ha="center",
        va="bottom",
    )


def _month_color(month: int) -> str:
    if month in (11, 12, 1, 2, 3):
        return BLUE
    if month in (10, 4):
        return SKY
    return SOFT


def monthly_profile(profile: pd.DataFrame, path: Path) -> Path:
    worst = profile.loc[profile["mean"].idxmax()]
    best = profile.loc[profile["mean"].idxmin()]
    ratio = worst["mean"] / best["mean"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    months = profile["month"].astype(int)
    ax.bar(months, profile["mean"], color=[_month_color(m) for m in months], width=0.72)
    _who_line(ax, 7.0, label_y=19)
    for m, v in zip(months, profile["mean"], strict=True):
        ax.text(m, v + 1, f"{v:.0f}", ha="center", fontsize=8.5, color=NAVY)
    ax.set_xticks(range(1, 13), MONTHS)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Mean PM2.5, µg/m³")
    ax.set_title(
        f"{MONTH_NAMES[int(worst['month']) - 1]} air carries {ratio:.0f}x the PM2.5 of "
        f"{MONTH_NAMES[int(best['month']) - 1]} air",
        pad=26,
    )
    _subtitle(
        ax,
        "Mean hourly PM2.5 by calendar month. Dark: full heating months; light blue: "
        "months the heating switches on or off.",
    )
    _source(fig, f"{SOURCE_PM}, {config.STUDY_START:%b %Y} to {config.STUDY_END:%b %Y}")
    return _save(fig, path)


def hour_month_heatmap(grid: pd.DataFrame, path: Path) -> Path:
    peak_month, peak_hour = np.unravel_index(np.nanargmax(grid.to_numpy()), grid.shape)
    peak = grid.to_numpy()[peak_month, peak_hour]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    im = ax.imshow(grid.to_numpy(), aspect="auto", cmap=SEQUENTIAL, origin="upper")
    ax.set_yticks(range(len(grid.index)), [MONTHS[m - 1] for m in grid.index])
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}:00" for h in range(0, 24, 2)])
    ax.tick_params(length=0)
    ax.set_xlabel("Hour of day, Almaty local time (hour starting)")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    bar.set_label("Mean PM2.5, µg/m³", color=MUTED)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0)
    month_name = MONTH_NAMES[grid.index[peak_month] - 1]
    ax.set_title(
        f"Winter smog peaks in the afternoon: {month_name} at "
        f"{int(grid.columns[peak_hour]):02d}:00 averages {peak:.0f} µg/m³",
        pad=26,
    )
    _subtitle(ax, "Mean PM2.5 by month and hour of day, all years pooled")
    _source(fig, SOURCE_PM)
    return _save(fig, path)


def who_exceedance(who: pd.DataFrame, path: Path) -> Path:
    full = who[who["complete_days"] >= 200]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(who))
    colors = [BLUE if d >= 200 else SOFT for d in who["complete_days"]]
    ax.bar(x, who["share_above_who_24h_pct"], color=colors, width=0.6)
    for xi, share, above, days in zip(
        x,
        who["share_above_who_24h_pct"],
        who["days_above_who_24h"],
        who["complete_days"],
        strict=True,
    ):
        ax.text(
            xi,
            share + 1.5,
            f"{share:.0f}%\n{int(above)} of {int(days)} days",
            ha="center",
            fontsize=8.5,
            color=NAVY,
        )
    ax.set_xticks(x, who["year"].astype(int).astype(str))
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of measured days above 15 µg/m³, %")
    ax.set_title(
        f"Even in the cleanest full year, {full['share_above_who_24h_pct'].min():.0f}% of days "
        "break the WHO daily limit",
        pad=26,
    )
    _subtitle(
        ax,
        "Days with mean PM2.5 above the WHO 2021 24-hour guideline. Pale bars: "
        "years with under 200 measured days.",
    )
    _source(fig, SOURCE_PM + "; WHO Global Air Quality Guidelines 2021")
    return _save(fig, path)


def heating_effect(effects: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 3.0))
    y = np.arange(len(effects))[::-1]
    colors = [SOFT] + [BLUE] * (len(effects) - 1)
    for yi, (_, r), c in zip(y, effects.iterrows(), colors, strict=True):
        ax.hlines(yi, r["pct_low"], r["pct_high"], color=c, linewidth=2.5)
        ax.plot(r["pct"], yi, "o", color=c, markersize=9, markeredgecolor=PAPER, markeredgewidth=2)
        ax.text(
            r["pct_high"] + 4,
            yi,
            f"+{r['pct']:.0f}%  ({r['pct_low']:.0f} to {r['pct_high']:.0f})",
            va="center",
            fontsize=9,
            color=NAVY,
        )
    ax.set_yticks(y, effects["name"].str.replace("+/-", "±", regex=False))
    ax.tick_params(axis="y", colors=NAVY)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(0, effects["pct_low"].min()) - 5, effects["pct_high"].max() * 1.45)
    ax.set_xlabel("PM2.5 in heating season vs outside it, % difference (95% HAC interval)")
    weather = effects.iloc[1]
    ax.set_title(f"Same weather, heating on: PM2.5 is {weather['pct']:.0f}% higher", pad=26)
    _subtitle(ax, "Log-linear regression of daily PM2.5, Newey-West errors with a 7-day lag")
    _source(fig, SOURCE_PM_WX)
    return _save(fig, path)


def weekday_profile(profile: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(7)
    for col, color in (("Heating season", BLUE), ("Non-heating", SKY)):
        ax.plot(
            x,
            profile[col],
            color=color,
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor=PAPER,
            markeredgewidth=1.5,
        )
        ax.text(6.15, profile[col].iloc[-1], col, color=NAVY, va="center", fontsize=9)
    ax.set_xticks(x, profile.index)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.3, 7.6)
    ax.set_ylim(0, None)
    ax.set_ylabel("Mean daily PM2.5, µg/m³")
    h = profile["Heating season"]
    gap = 100 * (h[["Sat", "Sun"]].mean() / h.iloc[:5].mean() - 1)
    direction = "lower" if gap < 0 else "higher"
    ax.set_title(
        f"No weekend break in winter: weekends run {abs(gap):.0f}% {direction} than weekdays",
        pad=26,
    )
    _subtitle(
        ax,
        "Mean of complete days by day of week. Weather is not held constant here; "
        "the regression does that.",
    )
    _source(fig, SOURCE_PM)
    return _save(fig, path)


def forecast_window(pred: pd.DataFrame, model: str, gain_pct: float, path: Path) -> Path:
    last = pred[pred["fold"] == pred["fold"].max()]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.fill_between(last.index, last["actual"], color=SOFT, alpha=0.55, linewidth=0)
    ax.plot(last.index, last["actual"], color=MID, linewidth=1.2, label="Actual")
    ax.plot(
        last.index,
        last["persistence"],
        color=NAVY,
        linewidth=1.2,
        linestyle=(0, (2, 2)),
        label="Persistence (tomorrow = today)",
    )
    ax.plot(
        last.index,
        last[model],
        color=BLUE,
        linewidth=2.2,
        label=model.replace("_", " ").capitalize(),
    )
    ax.set_ylabel("Daily mean PM2.5, µg/m³")
    legend = ax.legend(frameon=False, loc="upper left", ncols=3, fontsize=9)
    for text in legend.get_texts():
        text.set_color(NAVY)
    ax.set_ylim(0, last[["actual", "persistence", model]].max().max() * 1.35)
    ax.set_title(
        f"Next-day forecast: {gain_pct:.0f}% lower error than persistence across all folds",
        pad=26,
    )
    _subtitle(
        ax,
        f"Last test window, {last.index.min():%d %b %Y} to {last.index.max():%d %b %Y}. "
        "Days without a complete measurement are skipped.",
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
    ax.tick_params(axis="x", length=0)
    _source(fig, SOURCE_PM_WX)
    return _save(fig, path)


def coverage_heatmap(coverage: pd.DataFrame, path: Path) -> Path:
    c = coverage.assign(
        year=coverage["month_start"].str[:4].astype(int),
        month=coverage["month_start"].str[5:].astype(int),
    )
    grid = c.pivot_table(index="year", columns="month", values="coverage_pct")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    im = ax.imshow(grid.to_numpy(), aspect="auto", cmap=SEQUENTIAL, vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(grid.to_numpy()):
        if not np.isnan(v):
            ax.text(
                j,
                i,
                f"{v:.0f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if v > 55 else NAVY,
            )
    ax.set_yticks(range(len(grid.index)), grid.index)
    ax.set_xticks(range(len(grid.columns)), [MONTHS[m - 1] for m in grid.columns])
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    bar.set_label("Valid hours, %", color=MUTED)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0)
    yearly = c.groupby("year").apply(
        lambda g: g["valid_hours"].sum() / g["hours"].sum() * 100, include_groups=False
    )
    ax.set_title(
        f"Coverage ranges from {yearly.min():.0f}% of hours in {yearly.idxmin()} "
        f"to {yearly.max():.0f}% in {yearly.idxmax()}",
        pad=26,
    )
    _subtitle(ax, "Share of hours with a valid reading per month, reference monitor 8876")
    _source(fig, SOURCE_PM)
    return _save(fig, path)


def third_ratio(winter: pd.DataFrame, by: str) -> tuple[float, float]:
    """Median winter mean of the top third by `by` over the bottom third, corrected and raw."""
    ordered = winter.sort_values(by)
    n = len(ordered) // 3
    low, high = ordered.head(n), ordered.tail(n)
    return (
        float(high["mean_pm25"].median() / low["mean_pm25"].median()),
        float(high["mean_pm25_uncorrected"].median() / low["mean_pm25_uncorrected"].median()),
    )


SOURCE_SENSORS = "Source: OpenAQ, AirGradient and Clarity low-cost sensors; EPA humidity correction"


def sensors_winter_map(winter: pd.DataFrame, reference: dict, path: Path) -> Path:
    """Winter mean per sensor, placed by coordinates. No basemap: positions are enough."""
    # A paper-coloured outline keeps labels readable where they cross a dot.
    halo = [patheffects.withStroke(linewidth=3, foreground=PAPER)]
    fig, ax = plt.subplots(figsize=(9, 7.6))
    w = winter.sort_values("mean_pm25")
    points = ax.scatter(
        w["lon"],
        w["lat"],
        c=w["mean_pm25"],
        cmap=SEQUENTIAL,
        vmin=0,
        s=70,
        edgecolors=NAVY,
        linewidths=0.6,
        zorder=3,
    )
    ax.scatter(
        [reference["lon"]],
        [reference["lat"]],
        marker="s",
        s=80,
        facecolors="none",
        edgecolors=NAVY,
        linewidths=1.4,
        zorder=4,
    )
    ax.annotate(
        "Reference monitor 8876\n(silent since 14 Nov 2025)",
        (reference["lon"], reference["lat"]),
        xytext=(8, -18),
        textcoords="offset points",
        fontsize=8,
        color=NAVY,
        path_effects=halo,
    )
    worst, cleanest = winter.head(3), winter.tail(3)
    for _, r in pd.concat([worst, cleanest]).iterrows():
        ax.annotate(
            f"{r['name'].strip()} {r['mean_pm25']:.0f}",
            (r["lon"], r["lat"]),
            xytext=(7, 5),
            textcoords="offset points",
            fontsize=8,
            color=INK,
            path_effects=halo,
            zorder=5,
        )
    # One degree of longitude is shorter than one of latitude this far north.
    ax.set_aspect(1 / np.cos(np.radians(config.ALMATY_LAT)))
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(False)
    bar = fig.colorbar(points, ax=ax, shrink=0.7, pad=0.02)
    bar.set_label("Winter mean PM2.5, µg/m³", color=MUTED)
    bar.outline.set_visible(False)
    north, south = third_ratio(winter, "lat")
    ax.set_title(
        f"Winter 2025-26: the northern third of sensors read {north:.1f}x "
        "the PM2.5 of the southern third",
        pad=44,
    )
    _subtitle(
        ax,
        f"Mean PM2.5 at {len(winter)} low-cost sensors, December to February, EPA-corrected "
        f"({south:.1f}x on raw readings).\nIndicative, not reference grade. North is up.",
    )
    fig.tight_layout()
    _source(fig, SOURCE_SENSORS)
    return _save(fig, path)


def sensors_gradient(winter: pd.DataFrame, path: Path) -> Path | None:
    """Winter mean against ground height. Each bar runs from EPA-corrected to raw."""
    w = winter.dropna(subset=["elevation_m"])
    if len(w) < 10:
        return None
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.vlines(
        w["elevation_m"], w["mean_pm25"], w["mean_pm25_uncorrected"], color=SOFT, linewidth=1.2
    )
    ax.scatter(w["elevation_m"], w["mean_pm25_uncorrected"], s=22, color=MID, zorder=3, label="Raw")
    ax.scatter(w["elevation_m"], w["mean_pm25"], s=26, color=NAVY, zorder=4, label="EPA-corrected")
    _who_line(ax, label_x=float(w["elevation_m"].quantile(0.85)))
    ax.set_xlabel("Ground height at the sensor, m (SRTM)")
    ax.set_ylabel("Winter mean PM2.5, µg/m³")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper right")
    # Heights cluster low with a few mountain sites, so thirds are taken by count, not by metres.
    low_third, _ = third_ratio(w.assign(neg=-w["elevation_m"]), "neg")
    ax.set_title(
        f"Winter 2025-26: the lowest third of sensors read {low_third:.1f}x "
        "the PM2.5 of the highest third",
        pad=30,
    )
    _subtitle(
        ax,
        f"{len(w)} low-cost sensors, December to February. Each bar spans the EPA-corrected and "
        "raw winter mean. Indicative only.",
    )
    fig.tight_layout()
    _source(fig, SOURCE_SENSORS + "; heights from NASA SRTM")
    return _save(fig, path)
