"""Tiles assembled into a map must match the map drawn in one piece, pixel for pixel."""

import numpy as np
import pytest

from tilegen import Renderer, Style
from tilegen.layouts import (BLOB_MASKS, assemble_blob, assemble_wang, blob47, random_map,
                             reduce_mask, wang16)


def test_blob_has_47_shapes():
    assert len(BLOB_MASKS) == 47
    assert reduce_mask(255) == 255 and reduce_mask(2) == 0


@pytest.mark.parametrize("tile", [16, 32, 48])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_seamless(tile, seed):
    r = Renderer(Style(tile=tile, seed=seed))
    grid = random_map(12, 16, seed)
    direct = r.render_map(grid)

    sheet, mapping = blob47(r)
    assert np.array_equal(assemble_blob(sheet, mapping, grid)[..., :3], direct)

    sheet, mapping = wang16(r)
    h = tile // 2
    assert np.array_equal(assemble_wang(sheet, mapping, grid)[..., :3], direct[h:-h, h:-h])


def test_odd_tile_rejected():
    with pytest.raises(ValueError):
        Renderer(Style(tile=15))
