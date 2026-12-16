"""Ground height for each sensor, from NASA SRTM tiles on AWS (no key needed).

Almaty climbs from about 600 m in the north to over 1,500 m at the mountain foot, so
height and latitude move together. Having both lets the analysis ask which one tracks
winter smog more closely.
"""

from __future__ import annotations

import gzip
import math

import numpy as np
import pandas as pd

from airq.http import Http

SRTM_TILES = "https://elevation-tiles-prod.s3.amazonaws.com/skadi"
SRTM_SOURCE = "NASA SRTM 1 arc-second, Mapzen terrain tiles on AWS"


def tile_name(lat: float, lon: float) -> str:
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    la, lo = math.floor(lat), math.floor(lon)
    return f"{ns}{abs(la):02d}{ew}{abs(lo):03d}"


def parse_hgt(raw: bytes) -> np.ndarray:
    """A .hgt tile: square grid of big-endian 16-bit heights, north row first."""
    data = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    grid = np.frombuffer(data, dtype=">i2")
    side = math.isqrt(grid.size)
    if side * side != grid.size:
        raise ValueError(f"not a square .hgt tile ({grid.size} values)")
    return grid.reshape(side, side).astype(float)


def sample(grid: np.ndarray, lat: float, lon: float) -> float:
    """Height at a point, bilinear between the four nearest grid posts.

    -32768 marks a void in SRTM; a point next to one gets no height rather than a wrong one.
    """
    side = grid.shape[0] - 1
    row = (math.floor(lat) + 1 - lat) * side
    col = (lon - math.floor(lon)) * side
    r0, c0 = min(int(row), side - 1), min(int(col), side - 1)
    dr, dc = row - r0, col - c0
    cells = grid[r0 : r0 + 2, c0 : c0 + 2]
    if (cells <= -32768).any():
        return float("nan")
    top = cells[0, 0] * (1 - dc) + cells[0, 1] * dc
    bottom = cells[1, 0] * (1 - dc) + cells[1, 1] * dc
    return float(top * (1 - dr) + bottom * dr)


def heights(http: Http, points: pd.DataFrame) -> pd.Series:
    """Height in metres for every row with lat and lon, indexed like `points`."""
    out = pd.Series(np.nan, index=points.index, dtype=float)
    tiles: dict[str, np.ndarray | None] = {}
    for idx, row in points.dropna(subset=["lat", "lon"]).iterrows():
        lat, lon = float(row["lat"]), float(row["lon"])
        name = tile_name(lat, lon)
        if name not in tiles:
            raw = http.get_bytes(f"{SRTM_TILES}/{name[:3]}/{name}.hgt.gz", not_found_ok=True)
            tiles[name] = parse_hgt(raw) if raw else None
        grid = tiles[name]
        if grid is not None:
            out[idx] = round(sample(grid, lat, lon))
    return out
