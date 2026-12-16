import gzip

import numpy as np
import pandas as pd
import pytest

from airq import elevation


def _tile(side=3):
    # Height rises by 10 m per row going south and 1 m per column going east.
    grid = np.array([[r * 10 + c for c in range(side)] for r in range(side)], dtype=">i2")
    return gzip.compress(grid.tobytes())


def test_tile_names():
    assert elevation.tile_name(43.25, 76.93) == "N43E076"
    assert elevation.tile_name(43.99, 77.01) == "N43E077"


def test_bilinear_sample_between_posts():
    grid = elevation.parse_hgt(_tile())
    # The tile's middle row sits at 43.5 N; its west edge at 76 E.
    assert elevation.sample(grid, 43.5, 76.0) == pytest.approx(10)
    # Half a cell south and half a cell east of that corner.
    assert elevation.sample(grid, 43.75, 76.25) == pytest.approx(5.5)


def test_voids_give_no_height():
    grid = elevation.parse_hgt(_tile())
    grid[0, 0] = -32768
    assert np.isnan(elevation.sample(grid, 43.99, 76.01))


def test_heights_read_each_tile_once():
    class TileHttp:
        calls = 0

        def get_bytes(self, url, params=None, cache=True, not_found_ok=False):
            TileHttp.calls += 1
            return _tile()

    points = pd.DataFrame({"lat": [43.75, 43.5, None], "lon": [76.25, 76.5, 76.5]})
    h = elevation.heights(TileHttp(), points)
    assert TileHttp.calls == 1
    assert h.iloc[0] == 6  # 5.5 rounds to even
    assert np.isnan(h.iloc[2])
