"""Guarantees of the map generators, and that layered tiles still join without seams."""

import numpy as np
import pytest

from tilegen import Renderer, Style
from tilegen.layouts import assemble_blob, blob47
from tilegen.mapgen import caves, clean_levels, is_connected, island, label, render_levels
from tilegen.render import composite


@pytest.mark.parametrize("seed", range(8))
def test_caves_guarantees(seed):
    g = caves(40, 60, seed)
    floor = g == 1
    assert floor.any()
    assert is_connected(floor), "all floor must be one region"
    assert not floor[0].any() and not floor[-1].any() and not floor[:, 0].any() and not floor[:, -1].any()


@pytest.mark.parametrize("seed", range(8))
def test_island_guarantees(seed):
    g = island(40, 60, seed, thresholds=(0.4, 0.5, 0.65), min_area=5)
    assert (g[[0, -1], :] == 0).all() and (g[:, [0, -1]] == 0).all(), "border is water"
    for k in range(1, int(g.max()) + 1):
        _, sizes = label(g >= k)
        assert min(sizes[1:]) >= 5, f"no level-{k} patch smaller than min_area"


def test_same_seed_same_map():
    assert np.array_equal(island(30, 40, 9), island(30, 40, 9))
    assert np.array_equal(caves(30, 40, 9), caves(30, 40, 9))
    assert not np.array_equal(caves(30, 40, 9), caves(30, 40, 10))


def test_clean_levels_fills_small_lake():
    g = np.zeros((9, 9), np.int32)
    g[2:7, 2:7] = 1
    g[4, 4] = 0  # a one-cell lake inside the island
    out = clean_levels(g, min_area=3)
    assert out[4, 4] == 1


def test_layered_tiles_match_direct_render():
    """Stacking transparent blob47 tiles per layer gives exactly the directly drawn map."""
    levels = island(16, 22, 3, thresholds=(0.4, 0.55, 0.7), min_area=2)
    colors = [(227, 201, 138), (92, 168, 70), (47, 122, 58)]
    rs = [Renderer(Style(tile=16, seed=i, terrain=c, background=(58, 120, 184)))
          for i, c in enumerate(colors)]
    direct = render_levels(levels, rs)

    img = rs[0].background(*levels.shape)
    for k, r in enumerate(rs, 1):
        sheet, mapping = blob47(r, rgba=True)
        img = composite(img, assemble_blob(sheet, mapping, (levels >= k).astype(np.uint8)))
    assert np.array_equal(img, direct)
