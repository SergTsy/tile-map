"""Tiles cut from a painted kit: right count, and neighbouring borders agree."""

from pathlib import Path

import numpy as np

from tilegen.kit import atlas_from_kit, kit_guide
from tilegen.tiles34 import CLIFF_FIRST, TILE_COUNT, Painter34, cliff_id, load_style

STYLE = Path(__file__).resolve().parent.parent / "styles" / "highland-procedural.json"


def _tile(atlas, i, T=64):
    r, c = divmod(i, 8)
    return atlas[r * T:(r + 1) * T, c * T:(c + 1) * T].astype(int)


def test_kit_atlas_and_seams():
    st, _ = load_style(STYLE)
    guide = kit_guide(Painter34(st))
    # disturb the kit so cells no longer match by accident, as a painted kit would
    rng = np.random.default_rng(0)
    noisy = np.clip(guide.astype(int) + rng.integers(-25, 26, guide.shape), 0, 255).astype(np.uint8)
    atlas = atlas_from_kit(noisy)
    assert atlas.shape[0] * atlas.shape[1] // (64 * 64) >= TILE_COUNT
    mid = _tile(atlas, cliff_id("top", "mid"))
    left = _tile(atlas, cliff_id("top", "left"))
    right = _tile(atlas, cliff_id("top", "right"))
    # a cliff middle next to itself and next to its ends: border columns continue smoothly
    for a, b in ((mid, mid), (left, mid), (mid, right)):
        jump = np.abs(a[:, -1, :3] - b[:, 0, :3]).mean()
        inside = np.abs(a[:, -2, :3] - a[:, -1, :3]).mean()
        assert jump <= inside * 2 + 4
