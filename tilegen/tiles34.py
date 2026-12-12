"""Tiles for 3/4 plateau maps, painted with materials.

Atlas layout (tile ids):
  0          ground
  1..47      plateau top, blob47 (one per neighbour mask, see layouts.BLOB_MASKS)
  48..63     cliff: row kind (top, mid, bottom, single) x end kind (left, mid, right, single)
  64..67     stairs: row kind (top, mid, bottom, single)
  68..75     decoration (see decor.DECOR_NAMES); 68..71 walk-over, 72..75 obstacles
  76..       shadows, cut from the map's own shadow picture (see shadows.py), per map

Top tiles are cut from a canvas that also holds the neighbouring cells, like the flat tilesets,
so borders and outlines join exactly. Textures repeat with the tile period, so the cliff face
under a plateau's lip continues straight into the cliff tile below it.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .layouts import BLOB_MASKS, NEIGHBOURS, neighbour_mask
from .materials import hex_rgb, load_reference, material, sample_color
from .render import Renderer, Style

ROW_KINDS = ["top", "mid", "bottom", "single"]
END_KINDS = ["left", "mid", "right", "single"]
GROUND_ID = 0
TOP_FIRST = 1
CLIFF_FIRST = TOP_FIRST + len(BLOB_MASKS)          # 48
STAIR_FIRST = CLIFF_FIRST + 16                     # 64
BASE_COUNT = STAIR_FIRST + 4                       # 68: tiles painted from the style or kit
DECOR_FIRST = BASE_COUNT                           # 68
SHADOW_FIRST = DECOR_FIRST + 8                     # 76
TILE_COUNT = SHADOW_FIRST                          # fixed tiles; shadow tiles are added per map


def cliff_id(row_kind: str, end_kind: str) -> int:
    return CLIFF_FIRST + ROW_KINDS.index(row_kind) * 4 + END_KINDS.index(end_kind)


def stair_id(row_kind: str) -> int:
    return STAIR_FIRST + ROW_KINDS.index(row_kind)


@dataclass
class Style34:
    tile: int = 64
    margin: float = 0.04
    corner_radius: float = 0.14
    wobble: float = 0.0
    scallop: float = 0.05
    scallop_count: int = 4
    edge_width: float = 0.22       # leafy border inside the plateau edge, share of the tile
    outline: tuple = (31, 90, 26)
    outline_width: int = 2
    glow: float = 0.12             # lighter line just inside the border
    lip_shadow: float = 0.35       # darkening of the cliff right under the lip
    cliff_outline: tuple = (90, 55, 20)
    end_shade: float = 0.25        # darker cliff sides at the ends
    foot: float = 0.16             # grass fringe at the foot of a cliff, share of the tile
    stair_width: float = 0.72
    stair_risers: bool = True      # draw step edges; turn off when the stairs texture has them
    seed: int = 1
    textures: dict = field(default_factory=dict)  # name -> T x T RGB float arrays


def load_style(path) -> tuple:
    """Read style.json; return (Style34 with textures, the raw json dict)."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    T = data.get("tile", 64)
    ref = None
    if data.get("reference"):
        ref_path = Path(data["reference"])
        ref = load_reference(ref_path if ref_path.is_absolute() else base / ref_path)
    seed = data.get("seed", 1)
    mats = data.get("materials", {})
    defaults = {
        "top_fill": {"color": "#72e033", "noise": 0.05},
        "top_edge": {"color": "#3fae2a", "noise": 0.18, "grain": 16},
        "cliff": {"color": "#d99a45", "noise": 0.2, "grain": 6},
        "stairs": {"color": "#62c936", "noise": 0.1},
        "ground": {"color": "#4f9a3a", "noise": 0.08},
    }
    tex = {}
    for i, (name, fallback) in enumerate(defaults.items()):
        axes = (0,) if name == "stairs" else (0, 1)
        tex[name] = material(mats.get(name, fallback), (T, T), ref, seed + i, base, axes)
    shape = data.get("shape", {})
    colors = data.get("colors", {})
    style = Style34(
        tile=T, seed=seed, textures=tex,
        outline=tuple(sample_color(colors.get("outline", "#1f5a1a"), ref, "#1f5a1a")),
        cliff_outline=tuple(sample_color(colors.get("cliff_outline", "#5a3712"), ref, "#5a3712")),
        **{k: v for k, v in shape.items() if k in Style34.__dataclass_fields__ and k not in
           ("tile", "seed", "textures", "outline", "cliff_outline")})
    return style, data


class Painter34:
    def __init__(self, st: Style34):
        self.st = st
        T = st.tile
        self.ew = max(2, int(round(st.edge_width * T)))

        def shape(extra_px: float) -> Renderer:
            # the same outline, moved inwards by extra_px: borders become nested shapes instead
            # of erosions, so every pixel depends only on its own cell and its 8 neighbours
            return Renderer(Style(tile=T, margin=st.margin + extra_px / T, corner_radius=st.corner_radius,
                                  wobble=st.wobble, scallop=st.scallop, scallop_count=st.scallop_count,
                                  outline_width=0, rim_width=0, shadow=0, seed=st.seed))

        self.shape = shape(0)
        self.shape_outline = shape(st.outline_width)
        self.shape_inner = shape(self.ew)
        self.shape_glow = shape(self.ew + max(1, T // 32))
        self.edge0 = int(round(self.shape.edge0))

    # ---------------------------------------------------------------- plateau top

    def top_canvas(self, grid: np.ndarray) -> np.ndarray:
        """RGBA picture of a plateau level over the whole grid (transparent outside)."""
        st, T = self.st, self.st.tile
        M = self.shape.mask(grid)
        H, W = M.shape
        rows, cols = grid.shape
        tx = st.textures
        yy, xx = np.arange(H) % T, np.arange(W) % T
        fill = tx["top_fill"][np.ix_(yy, xx)]
        edge = tx["top_edge"][np.ix_(yy, xx)]
        cliff = tx["cliff"][np.ix_(yy, xx)]

        img = np.zeros((H, W, 3))
        inside_outline = self.shape_outline.mask(grid) & M
        inner = self.shape_inner.mask(grid) & inside_outline
        img[M] = st.outline
        img[inside_outline] = edge[inside_outline]
        img[inner] = fill[inner]
        glow = inner & ~self.shape_glow.mask(grid)
        img[glow] *= 1 + st.glow

        # cliff face showing under the lip: below the plateau shape, inside its own cells
        cells = np.kron(np.asarray(grid, bool), np.ones((T, T), bool))
        above = np.maximum.accumulate(M.reshape(rows, T, W), axis=1).reshape(H, W)
        under = cells & ~M & above
        img[under] = cliff[under] * (1 - st.lip_shadow)

        alpha = np.where(M | under, 255, 0)
        return np.dstack([np.clip(img, 0, 255), alpha]).astype(np.uint8)

    def top_tiles(self) -> list:
        T = self.st.tile
        out = []
        for m in BLOB_MASKS:
            g = np.zeros((5, 5), np.uint8)
            g[2, 2] = 1
            for bit, dr, dc in NEIGHBOURS:
                if m & bit:
                    g[2 + dr, 2 + dc] = 1
            out.append(self.top_canvas(g)[2 * T:3 * T, 2 * T:3 * T])
        return out

    # ---------------------------------------------------------------- cliffs and stairs

    def cliff_tile(self, row_kind: str, end_kind: str) -> np.ndarray:
        st, T = self.st, self.st.tile
        img = st.textures["cliff"].copy()
        y = np.arange(T)[:, None] + 0.5
        x = np.arange(T)[None, :] + 0.5
        alpha = np.ones((T, T), bool)

        if row_kind in ("top", "single"):  # shadow under the lip, continuing the top tile's
            k = np.clip(y / (0.6 * T), 0, 1)
            k = k * k * (3 - 2 * k)
            img *= ((1 - st.lip_shadow) + st.lip_shadow * k)[..., None]

        e = self.edge0
        r = 0.25 * T
        bottom = row_kind in ("bottom", "single")
        for side in ("left", "right"):
            if end_kind not in (side, "single"):
                continue
            xs = x if side == "left" else T - x
            alpha &= xs >= e
            band = (xs >= e) & (xs < e + 0.14 * T)
            img[np.broadcast_to(band, (T, T))] *= 1 - st.end_shade
            edge_line = (xs >= e) & (xs < e + 2)
            img[np.broadcast_to(edge_line, (T, T))] = st.cliff_outline
            if bottom:  # round the lower corner
                cx, cy = e + r, T - r
                corner = (xs < cx) & (y > cy)
                alpha &= ~corner | ((xs - cx) ** 2 + (y - cy) ** 2 <= r * r)

        if bottom:  # grass growing at the foot, with a bumpy top line
            f = st.foot * T
            n = st.scallop_count
            top_line = T - f + 0.35 * f * (1 - np.abs(np.sin(np.pi * n * x / T)))
            grass = y >= top_line
            edge = st.textures["top_edge"]
            g2 = np.broadcast_to(grass, (T, T)) & alpha
            img[g2] = edge[g2]
            rim = np.broadcast_to((y >= top_line) & (y < top_line + 2), (T, T)) & alpha
            img[rim] = st.outline
            # ragged lower edge: the grass ends in tufts over the ground, not on a straight line
            ragged = T - 1 - 0.12 * T * (0.5 + 0.5 * np.abs(np.sin(np.pi * (n + 1) * x / T)))
            alpha &= np.broadcast_to(y < ragged, (T, T))
        a = np.where(alpha, 255, 0)
        return np.dstack([np.clip(img, 0, 255), a]).astype(np.uint8)

    def stair_tile(self, row_kind: str) -> np.ndarray:
        st, T = self.st, self.st.tile
        base = self.cliff_tile(row_kind, "mid").astype(float)
        w = int(round(st.stair_width * T))
        x0 = (T - w) // 2
        tex = st.textures["stairs"]
        # stretch the stair texture across the stair width (rows keep their vertical period)
        idx = (np.arange(w) * T / w).astype(int)
        steps = tex[:, idx]
        # each tile holds two steps: darker riser at the bottom of each step
        y = np.arange(T)
        riser = ((y % (T // 2)) >= (T // 2 - max(3, T // 12)))[:, None, None]
        if st.stair_risers:
            steps = np.where(riser, steps * 0.62, steps)
        base[:, x0:x0 + w, :3] = steps
        base[:, x0:x0 + 2, :3] = st.outline
        base[:, x0 + w - 2:x0 + w, :3] = st.outline
        base[:, x0:x0 + w, 3] = 255
        if row_kind in ("bottom", "single"):  # the lowest step fades onto the ground below
            fade = np.clip((T - 1 - np.arange(T)) / (0.1 * T), 0, 1)[:, None]
            base[:, x0:x0 + w, 3] = 255 * fade
        return np.clip(base, 0, 255).astype(np.uint8)

    def ground_tile(self) -> np.ndarray:
        T = self.st.tile
        g = self.st.textures["ground"]
        return np.dstack([np.clip(g, 0, 255), np.full((T, T), 255)]).astype(np.uint8)

    # ---------------------------------------------------------------- atlas

    def atlas(self, columns: int = 8) -> np.ndarray:
        T = self.st.tile
        tiles = [self.ground_tile()] + self.top_tiles()
        tiles += [self.cliff_tile(r, e) for r in ROW_KINDS for e in END_KINDS]
        tiles += [self.stair_tile(r) for r in ROW_KINDS]
        assert len(tiles) == BASE_COUNT
        rows = -(-len(tiles) // columns)
        sheet = np.zeros((rows * T, columns * T, 4), np.uint8)
        for i, t in enumerate(tiles):
            r, c = divmod(i, columns)
            sheet[r * T:(r + 1) * T, c * T:(c + 1) * T] = t
        return sheet


# -------------------------------------------------------------------- map -> tile ids


def tile_layers(p, decor: np.ndarray | None = None) -> list:
    """[(layer name, 2D array of tile ids, -1 = empty)] in drawing order:
    ground, decor_0, then per level k: cliffs_k, top_k, decor_k.
    Shadow layers are added afterwards by shadows.add_shadows (after each decor_k)."""
    rows, cols = p.height.shape
    c = p.cliff_rows

    def decor_layer(k):
        if decor is None:
            return []
        on_level = (p.height == k) & (p.cliff == 0)
        return [(f"decor_{k}", np.where(on_level & (decor >= 0), DECOR_FIRST + decor, -1).astype(np.int32))]

    layers = [("ground", np.full((rows, cols), GROUND_ID, np.int32))] + decor_layer(0)
    top_index = {m: TOP_FIRST + i for i, m in enumerate(BLOB_MASKS)}
    for k in range(1, p.levels + 1):
        cl = np.full((rows, cols), -1, np.int32)
        for y, x in zip(*np.nonzero(p.cliff == k)):
            i = p.cliff_row[y, x]
            row_kind = "single" if c == 1 else ("top" if i == 0 else "bottom" if i == c - 1 else "mid")
            if p.stairs[y, x]:
                cl[y, x] = stair_id(row_kind)
                continue
            left = x > 0 and p.cliff[y, x - 1] == k
            right = x < cols - 1 and p.cliff[y, x + 1] == k
            end = "mid" if left and right else "left" if right else "right" if left else "single"
            cl[y, x] = cliff_id(row_kind, end)
        top = np.full((rows, cols), -1, np.int32)
        P = (p.height >= k).astype(np.uint8)
        for y, x in zip(*np.nonzero(P)):
            top[y, x] = top_index[neighbour_mask(P, y, x)]
        layers += [(f"cliffs_{k}", cl), (f"top_{k}", top)] + decor_layer(k)
    return layers


def full_atlas(base: np.ndarray, T: int, decor_tiles: list, columns: int = 8) -> np.ndarray:
    """Append the decoration tiles to a 68-tile atlas (from the painter or a kit)."""
    assert len(decor_tiles) == SHADOW_FIRST - DECOR_FIRST
    rows = -(-TILE_COUNT // columns)
    sheet = np.zeros((rows * T, columns * T, 4), np.uint8)
    sheet[:base.shape[0], :base.shape[1]] = base[:rows * T]
    for j, t in enumerate(decor_tiles):
        r, c = divmod(DECOR_FIRST + j, columns)
        sheet[r * T:(r + 1) * T, c * T:(c + 1) * T] = t
    return sheet


def draw_layers(atlas: np.ndarray, layers: list, T: int, columns: int = 8) -> np.ndarray:
    """Preview image: lay every layer's tiles over each other."""
    from .render import composite
    rows, cols = layers[0][1].shape
    img = np.zeros((rows * T, cols * T, 3), np.uint8)
    for _, ids in layers:
        over = np.zeros((rows * T, cols * T, 4), np.uint8)
        for y, x in zip(*np.nonzero(ids >= 0)):
            r, c = divmod(int(ids[y, x]), columns)
            over[y * T:(y + 1) * T, x * T:(x + 1) * T] = atlas[r * T:(r + 1) * T, c * T:(c + 1) * T]
        img = composite(img, over)
    return img
