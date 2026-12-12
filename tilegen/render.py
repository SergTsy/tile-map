"""Draws terrain on a grid of cells, and cuts tiles out of it.

Each cell is split into four quadrants. A quadrant's shape depends only on three cells: the two
side neighbours next to it and the diagonal one between them. Quadrants are drawn for one
orientation and mirrored for the other three, so every border between quadrants and between
tiles lines up by construction. Tiles are cut from a canvas that also holds the neighbouring
quadrants, so outlines and shadows that cross a border match the neighbour exactly.
"""

from dataclasses import dataclass, field

import numpy as np

from .noise import fractal_noise


@dataclass
class Style:
    tile: int = 16                         # tile size in pixels (even)
    margin: float = 0.25                   # empty band at an open side, as a share of the tile
    corner_radius: float = 0.2             # rounding of outer corners, share of the tile
    wobble: float = 0.06                   # how much open edges wave, share of the tile
    scallop: float = 0.0                   # depth of round bumps along open edges (leaves), share
    scallop_count: int = 4                 # bumps per tile side
    terrain: tuple = (92, 168, 70)         # base colour of the terrain
    background: tuple = (70, 56, 44)       # base colour under the terrain
    outline: tuple | None = None           # edge colour; None means a darker terrain colour
    outline_width: int = 1
    rim_width: int = 2                     # lighter or darker band just inside the edge
    rim_shade: float = -0.18               # brightness change of the rim (-1..1)
    shadow: int = 2                        # drop shadow on the background, pixels down
    texture: float = 0.07                  # strength of the noise texture (0..1)
    grain: int = 8                         # noise lattice cells per tile (bigger = finer)
    seed: int = 1
    extra: dict = field(default_factory=dict)


def _wave(t: np.ndarray, style: Style, phases: np.ndarray) -> np.ndarray:
    """Open-edge offset in pixels along a side.

    Only cosines of whole multiples of the tile: periodic, and symmetric around the middle of
    the tile, so mirrored quadrants and neighbouring tiles meet at the same depth.
    """
    T = style.tile
    m = style.margin * T
    if style.scallop > 0:  # round bumps: deepest between bumps, same depth at every tile corner
        m = m + style.scallop * T * (1 - np.abs(np.sin(np.pi * style.scallop_count * t)))
    if style.wobble <= 0:
        return np.full_like(t, m, dtype=float) if np.ndim(m) == 0 else m.astype(float)
    w = np.zeros_like(t, dtype=float)
    for k, a in zip((1, 2, 3), phases):
        w += a * np.cos(2 * np.pi * k * t)
    w -= np.cos(0) * phases.sum()  # zero at the tile corners, so corners always meet at depth m
    return m + style.wobble * T * w / (np.abs(phases).sum() or 1)


def _quadrant(a: int, b: int, c: int, style: Style, phases) -> np.ndarray:
    """Mask of the top-left quadrant of a terrain cell.

    a: terrain continues up (N), b: terrain continues left (W), c: the up-left corner (NW).
    Pixel (0, 0) is the outer corner of the cell; the cell centre is at (h, h).
    """
    T = style.tile
    h = T // 2
    y, x = np.mgrid[0:h, 0:h] + 0.5
    my = _wave(y / T, style, phases)  # depth of a vertical open edge at height y
    mx = _wave(x / T, style, phases)
    m0 = float(_wave(np.zeros(1), style, phases)[0])  # edge depth at the tile corners

    if a and b and c:
        return np.ones((h, h), bool)
    if a and b:  # inner corner: only the corner is cut away
        return x * x + y * y >= m0 * m0
    if a:
        return x >= my
    if b:
        return y >= mx
    mask = (x >= my) & (y >= mx)
    r = style.corner_radius * T
    cx = cy = m0 + r
    corner = (x < cx) & (y < cy)
    round_ok = (x - cx) ** 2 + (y - cy) ** 2 <= r * r
    return mask & (~corner | round_ok)


class Renderer:
    def __init__(self, style: Style):
        if style.tile % 2:
            raise ValueError("tile size must be even")
        self.s = style = self._fit(style)
        rng = np.random.default_rng(style.seed)
        self.phases = rng.uniform(-1, 1, 3)
        T = style.tile
        self.tex_terrain = fractal_noise(T, rng, base_cells=style.grain)
        self.tex_back = fractal_noise(T, rng, base_cells=style.grain)
        self._cache = {}

    @staticmethod
    def _fit(style: Style) -> Style:
        """Shrink rounding and wobble so the shape near a cell's centre lines never depends on
        cells two steps away. Needed for the corner (wang16) layout, whose tile borders run
        through cell centres; edge effects reach `reach` pixels across them."""
        from dataclasses import replace
        T = style.tile
        h = T / 2
        reach = max(style.outline_width + style.rim_width, style.shadow) + 1
        m0 = style.margin * T
        sc = min(style.scallop * T, max(0.0, h - reach - m0))
        room = h - reach - m0 - sc
        if room < 0:
            raise ValueError(f"margin too large for tile {T}: reduce margin, outline or rim")
        r = min(style.corner_radius * T, room)
        wob = min(style.wobble * T, room / 2, max(0.0, (m0 - 1) / 2))
        return replace(style, corner_radius=r / T, wobble=wob / T, scallop=sc / T)

    @property
    def edge0(self) -> float:
        """Depth of an open edge at a tile corner, in pixels (where neighbouring shapes meet)."""
        return float(_wave(np.zeros(1), self.s, self.phases)[0])

    def _q(self, a, b, c):
        key = (bool(a), bool(b), bool(c))
        if key not in self._cache:
            self._cache[key] = _quadrant(*key, self.s, self.phases)
        return self._cache[key]

    def mask(self, grid: np.ndarray) -> np.ndarray:
        """Terrain mask in pixels for a whole grid of 0/1 cells (outside the grid counts as 0)."""
        T = self.s.tile
        h = T // 2
        g = np.pad(np.asarray(grid, bool), 1)
        rows, cols = g.shape[0] - 2, g.shape[1] - 2
        out = np.zeros((rows * T, cols * T), bool)
        for r in range(rows):
            for c in range(cols):
                if not g[r + 1, c + 1]:
                    continue
                n, s_ = g[r, c + 1], g[r + 2, c + 1]
                w, e = g[r + 1, c], g[r + 1, c + 2]
                nw, ne = g[r, c], g[r, c + 2]
                sw, se = g[r + 2, c], g[r + 2, c + 2]
                y0, x0 = r * T, c * T
                out[y0:y0 + h, x0:x0 + h] = self._q(n, w, nw)
                out[y0:y0 + h, x0 + h:x0 + T] = self._q(n, e, ne)[:, ::-1]
                out[y0 + h:y0 + T, x0:x0 + h] = self._q(s_, w, sw)[::-1, :]
                out[y0 + h:y0 + T, x0 + h:x0 + T] = self._q(s_, e, se)[::-1, ::-1]
        return out

    def cells(self, grid: np.ndarray) -> np.ndarray:
        """Pixel mask of the terrain cells themselves (whole squares)."""
        T = self.s.tile
        return np.kron(np.asarray(grid, bool), np.ones((T, T), bool))

    def paint(self, mask: np.ndarray, cells: np.ndarray | None = None, origin=(0, 0),
              rgba: bool = False) -> np.ndarray:
        """Colour a mask. `origin` is the pixel position of mask[0, 0] in world space,
        so textures keep repeating with the tile period wherever the region was cut from.
        With rgba=True the background is transparent and the shadow is black at 30% opacity,
        so layers can be stacked on top of each other."""
        s = self.s
        T = s.tile
        H, W = mask.shape
        yy = (np.arange(H) + origin[0]) % T
        xx = (np.arange(W) + origin[1]) % T
        tt = self.tex_terrain[np.ix_(yy, xx)]
        tb = self.tex_back[np.ix_(yy, xx)]

        def shade(color, amount):
            col = np.array(color, float)
            return col * (1 + amount[..., None]) if np.ndim(amount) else col * (1 + amount)

        img = np.empty((H, W, 3))
        img[:] = shade(s.background, (tb - 0.5) * 2 * s.texture)
        shadow = np.zeros_like(mask)
        if s.shadow > 0:
            shadow[s.shadow:, :] = mask[:-s.shadow, :]
            if cells is not None:
                shadow &= cells  # keep shadows inside terrain cells, so empty cells stay plain
            shadow &= ~mask
            img[shadow] *= 0.7
        img[mask] = shade(s.terrain, (tt - 0.5) * 2 * s.texture)[mask]

        inner = _erode(mask, s.outline_width)
        if s.rim_width > 0:
            rim = inner & ~_erode(inner, s.rim_width)
            img[rim] *= 1 + s.rim_shade
        if s.outline_width > 0:
            edge = mask & ~inner
            outline = s.outline if s.outline is not None else tuple(v * 0.55 for v in s.terrain)
            img[edge] = outline
        img = np.clip(img, 0, 255).astype(np.uint8)
        if not rgba:
            return img
        alpha = np.where(mask, 255, np.where(shadow, SHADOW_ALPHA, 0)).astype(np.uint8)
        img[~mask] = 0
        return np.dstack([img, alpha])

    def region(self, grid: np.ndarray, y0: int, x0: int, size: int, rgba: bool = False) -> np.ndarray:
        """Paint the whole grid with padding, then cut a size x size square at pixel (y0, x0)."""
        pad = max(self.s.outline_width + self.s.rim_width, self.s.shadow) + 1
        img = self.render_map(grid, rgba)
        assert pad <= y0 and pad <= x0, "region needs room for edge effects"
        return img[y0:y0 + size, x0:x0 + size]

    def render_map(self, grid: np.ndarray, rgba: bool = False) -> np.ndarray:
        """Paint a whole map directly (used to check that assembled tiles are seamless)."""
        return self.paint(self.mask(grid), self.cells(grid), rgba=rgba)

    def background(self, rows: int, cols: int) -> np.ndarray:
        """Opaque background texture only, for the bottom of a layered map."""
        return self.paint(np.zeros((rows * self.s.tile, cols * self.s.tile), bool))


SHADOW_ALPHA = 77  # black at about 30%, the same darkening as the opaque shadow


def composite(bottom: np.ndarray, top: np.ndarray) -> np.ndarray:
    """Lay an RGBA image over an RGB one (integer maths, so results are exact and repeatable)."""
    a = top[..., 3:4].astype(np.uint32)
    out = (top[..., :3].astype(np.uint32) * a + bottom.astype(np.uint32) * (255 - a) + 127) // 255
    return out.astype(np.uint8)


def _erode(mask: np.ndarray, r: int) -> np.ndarray:
    """Square erosion by r pixels; pixels beyond the array count as terrain."""
    out = mask.copy()
    for _ in range(r):
        p = np.pad(out, 1, constant_values=True)
        out = (p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
               & p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:])
    return out
