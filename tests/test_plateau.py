"""3/4 plateau maps: shape guarantees, seamless tiles, and valid Tiled files."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from tilegen.layouts import BLOB_MASKS
from tilegen.materials import make_tileable
from tilegen.plateau import generate, is_walk_connected
from tilegen.tilemap import build
from tilegen.tiles34 import TILE_COUNT, TOP_FIRST, Painter34, Style34, load_style, tile_layers

STYLE = Path(__file__).resolve().parent.parent / "styles" / "highland-procedural.json"


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("c", [1, 2])
def test_plateau_guarantees(seed, c):
    p = generate(18, 26, seed, levels=2, cliff_rows=c, scale=9)
    H, cl, cr = p.height, p.cliff, p.cliff_row
    assert is_walk_connected(p), "every walkable cell must be reachable"
    assert (H[[0, -1], :] == 0).all() and (H[:, [0, -1]] == 0).all(), "border is ground"
    for k in (1, 2):
        assert (H >= k).sum() >= 8, f"level {k} is on the map"
    for y, x in zip(*np.nonzero((cl > 0) & (cr == 0))):
        k = cl[y, x]
        assert H[y - 1, x] >= k, "a cliff hangs under its plateau"
        for i in range(c):
            assert cl[y + i, x] == k and cr[y + i, x] == i, "cliff has full height"
            assert H[y + i, x] == k - 1, "cliff stands on the level below"
    for y, x in zip(*np.nonzero(cl > 0)):  # no cliff right beside the top of its own level
        k = cl[y, x]
        for xx in (x - 1, x + 1):
            assert not (H[y, xx] >= k), "cliff beside its own plateau top"
    for k in (1, 2):  # no plateau part thinner than 2 cells
        P = H >= k
        full = P[:-1, :-1] & P[1:, :-1] & P[:-1, 1:] & P[1:, 1:]
        cover = np.zeros_like(P)
        for dy in (0, 1):
            for dx in (0, 1):
                cover[dy:dy + full.shape[0], dx:dx + full.shape[1]] |= full
        assert not (P & ~cover).any()


def test_same_seed_same_plateau():
    a, b = generate(18, 26, 5), generate(18, 26, 5)
    assert np.array_equal(a.height, b.height) and np.array_equal(a.stairs, b.stairs)


def test_top_tiles_seamless():
    """Plateau tops assembled from the atlas match the plateau drawn in one piece."""
    st, _ = load_style(STYLE)
    painter = Painter34(st)
    atlas = painter.atlas()
    p = generate(14, 20, 2, levels=1, scale=8)
    T = st.tile
    direct = painter.top_canvas((p.height >= 1).astype(np.uint8))
    ids = dict(tile_layers(p))["top_1"]
    built = np.zeros_like(direct)
    for y, x in zip(*np.nonzero(ids >= 0)):
        r, c = divmod(int(ids[y, x]), 8)
        built[y * T:(y + 1) * T, x * T:(x + 1) * T] = atlas[r * T:(r + 1) * T, c * T:(c + 1) * T]
    assert np.array_equal(built, direct)


def test_make_tileable_wraps():
    rng = np.random.default_rng(0)
    img = rng.random((64, 64, 3)) * 255
    t = make_tileable(np.cumsum(img, axis=0) % 255)
    wrap = np.abs(t[0] - t[-1]).mean()
    inner = np.abs(np.diff(t, axis=0)).mean()
    assert wrap <= inner * 1.5


def test_tiled_files(tmp_path):
    p, atlas, layers = build(STYLE, tmp_path, seed=3, rows=16, cols=22)
    tsx = ET.parse(tmp_path / "tileset.tsx").getroot()
    assert int(tsx.get("tilecount")) >= TILE_COUNT  # fixed tiles plus this map's shadow tiles
    img = tsx.find("image")
    assert (int(img.get("width")), int(img.get("height"))) == (atlas.shape[1], atlas.shape[0])
    wang = tsx.find("wangsets/wangset")
    assert wang.get("type") == "mixed" and len(wang.findall("wangtile")) == len(BLOB_MASKS) == 47
    tmx = ET.parse(tmp_path / "map.tmx").getroot()
    assert (int(tmx.get("width")), int(tmx.get("height"))) == (22, 16)
    lay = tmx.findall("layer")
    assert [l.get("name") for l in lay] == ["ground", "decor_0", "shadows_0", "cliffs_1", "top_1", "decor_1",
                                            "shadows_1", "cliffs_2", "top_2", "decor_2"]
    for l in lay:
        gids = [int(v) for v in l.find("data").text.replace("\n", "").split(",")]
        assert len(gids) == 22 * 16 and max(gids) <= int(tsx.get("tilecount")) and min(gids) >= 0
    for name in ("tileset.png", "map.json", "preview.png"):
        assert (tmp_path / name).exists()


def test_decor_keeps_map_walkable(tmp_path):
    """Obstacles never cut a path; stairs and their landings stay clear."""
    import json
    from tilegen.plateau import Plateau
    for seed in range(6):
        build(STYLE, tmp_path, seed=seed, rows=18, cols=26, decor_density=0.5)
        info = json.loads((tmp_path / "map.json").read_text())
        H, cl, st = (np.array(info[k]) for k in ("height", "cliff", "stairs"))
        walk = np.array(info["walkable"]).astype(bool)
        blocked = (cl == 0) & ~walk
        assert blocked.any(), "dense decoration placed some obstacles"
        # treat obstacle cells as cliffs and check the walkable graph again
        p = Plateau(H, np.where(blocked, 99, cl), np.zeros_like(H), st.astype(bool), info["cliff_rows"], info["levels"])
        assert is_walk_connected(p)
        assert not (blocked & st.astype(bool)).any()


def test_verify_report(tmp_path):
    """Every build writes the automatic checks; shadows are exact and stay off cliff faces."""
    import json
    build(STYLE, tmp_path, seed=2, rows=16, cols=22)
    r = json.loads((tmp_path / "verify.json").read_text())
    assert r["shadows"]["ok"] and r["walkable"]["ok"] and r["tiles"]["ok"]
    assert (tmp_path / "verify.png").exists()


def test_seam_detector_finds_real_seams_only():
    from tilegen.shadows import soften
    from tilegen.verify import seam_report
    T = 64
    rng = np.random.default_rng(3)
    for name, r in (("rock-like", 4), ("leaf-like", 2)):
        raw = np.stack([soften(rng.random((T, T)), r) for _ in range(3)], -1)
        raw = (raw - raw.min()) / (raw.max() - raw.min()) * 160 + 50
        t = make_tileable(raw)
        broken = np.roll(t, (T // 3, T // 2), axis=(0, 1))
        seam = np.concatenate([np.concatenate([t, broken], 1)] * 2, 0)
        clean = np.concatenate([np.concatenate([t, t], 1)] * 2, 0)
        assert len(seam_report(seam, T)) > 0, f"a broken {name} joint is found"
        assert len(seam_report(clean, T)) == 0, f"a seamless {name} repeat is not flagged"
