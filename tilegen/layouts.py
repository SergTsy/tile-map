"""Tileset layouts: which tile goes where in the sheet, and how a map picks it.

blob47: one tile per cell, chosen by its 8 neighbours (the 3x3 "minimal" set, 47 shapes plus an
        empty tile). Bits: N=1, NE=2, E=4, SE=8, S=16, SW=32, W=64, NW=128. A corner bit counts
        only when both sides next to it are set.
wang16: one tile per grid vertex (a "dual grid"), chosen by the four cells around it.
        Bits: top-left=1, top-right=2, bottom-left=4, bottom-right=8.
"""

import numpy as np

from .render import Renderer

N, NE, E, SE, S, SW, W, NW = 1, 2, 4, 8, 16, 32, 64, 128
# (bit, row offset, column offset) inside a 3x3 neighbourhood
NEIGHBOURS = [(N, -1, 0), (NE, -1, 1), (E, 0, 1), (SE, 1, 1),
              (S, 1, 0), (SW, 1, -1), (W, 0, -1), (NW, -1, -1)]


def reduce_mask(mask: int) -> int:
    """Drop corner bits whose two sides are not both set."""
    for corner, a, b in ((NE, N, E), (SE, S, E), (SW, S, W), (NW, N, W)):
        if mask & corner and not (mask & a and mask & b):
            mask &= ~corner
    return mask


BLOB_MASKS = sorted({reduce_mask(m) for m in range(256)})  # 47 shapes
assert len(BLOB_MASKS) == 47


def neighbour_mask(grid: np.ndarray, r: int, c: int) -> int:
    rows, cols = grid.shape
    m = 0
    for bit, dr, dc in NEIGHBOURS:
        rr, cc = r + dr, c + dc
        if 0 <= rr < rows and 0 <= cc < cols and grid[rr, cc]:
            m |= bit
    return reduce_mask(m)


def _sheet(tiles: list, columns: int, tile: int) -> np.ndarray:
    rows = -(-len(tiles) // columns)
    sheet = np.zeros((rows * tile, columns * tile, 4), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, columns)
        cell = sheet[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile]
        if t.shape[2] == 4:
            cell[:] = t
        else:
            cell[..., :3] = t
            cell[..., 3] = 255
    return sheet


def blob47(renderer: Renderer, columns: int = 8, rgba: bool = False):
    """Return (sheet RGBA array, mapping). mapping['tiles'][str(mask)] = [col, row];
    mapping['empty'] is the plain background tile."""
    T = renderer.s.tile
    tiles, index = [], {}
    for m in BLOB_MASKS:
        g = np.zeros((5, 5), np.uint8)
        g[2, 2] = 1
        for bit, dr, dc in NEIGHBOURS:
            if m & bit:
                g[2 + dr, 2 + dc] = 1
        index[str(m)] = divmod(len(tiles), columns)[::-1]
        tiles.append(renderer.region(g, 2 * T, 2 * T, T, rgba))
    empty = divmod(len(tiles), columns)[::-1]
    tiles.append(renderer.region(np.zeros((5, 5), np.uint8), 2 * T, 2 * T, T, rgba))
    mapping = {"layout": "blob47", "tile_size": T, "columns": columns,
               "bits": {"N": N, "NE": NE, "E": E, "SE": SE, "S": S, "SW": SW, "W": W, "NW": NW},
               "tiles": {k: list(v) for k, v in index.items()}, "empty": list(empty)}
    return _sheet(tiles, columns, T), mapping


def wang16(renderer: Renderer, columns: int = 4, rgba: bool = False):
    """Return (sheet RGBA array, mapping). mapping['tiles'][str(corners)] = [col, row]."""
    T = renderer.s.tile
    h = T // 2
    tiles, index = [], {}
    for m in range(16):
        g = np.zeros((4, 4), np.uint8)
        g[1, 1], g[1, 2], g[2, 1], g[2, 2] = m & 1, (m >> 1) & 1, (m >> 2) & 1, (m >> 3) & 1
        index[str(m)] = divmod(m, columns)[::-1]
        tiles.append(renderer.region(g, T + h, T + h, T, rgba))
    mapping = {"layout": "wang16", "tile_size": T, "columns": columns,
               "bits": {"top_left": 1, "top_right": 2, "bottom_left": 4, "bottom_right": 8},
               "offset": "each tile sits on a grid vertex: shifted half a tile from the cells",
               "tiles": {k: list(v) for k, v in index.items()}}
    return _sheet(tiles, columns, T), mapping


def assemble_blob(sheet: np.ndarray, mapping: dict, grid: np.ndarray) -> np.ndarray:
    """Build a map image from blob47 tiles (one tile per cell)."""
    T = mapping["tile_size"]
    rows, cols = grid.shape
    out = np.zeros((rows * T, cols * T, sheet.shape[2]), np.uint8)
    for r in range(rows):
        for c in range(cols):
            if grid[r, c]:
                tc, tr = mapping["tiles"][str(neighbour_mask(grid, r, c))]
            else:
                tc, tr = mapping["empty"]
            out[r * T:(r + 1) * T, c * T:(c + 1) * T] = sheet[tr * T:(tr + 1) * T, tc * T:(tc + 1) * T]
    return out


def assemble_wang(sheet: np.ndarray, mapping: dict, grid: np.ndarray) -> np.ndarray:
    """Build a map image from wang16 tiles: one tile per interior vertex of the cell grid."""
    T = mapping["tile_size"]
    rows, cols = grid.shape
    out = np.zeros(((rows - 1) * T, (cols - 1) * T, sheet.shape[2]), np.uint8)
    for r in range(rows - 1):
        for c in range(cols - 1):
            m = grid[r, c] | grid[r, c + 1] << 1 | grid[r + 1, c] << 2 | grid[r + 1, c + 1] << 3
            tc, tr = mapping["tiles"][str(int(m))]
            out[r * T:(r + 1) * T, c * T:(c + 1) * T] = sheet[tr * T:(tr + 1) * T, tc * T:(tc + 1) * T]
    return out


def random_map(rows: int, cols: int, seed: int = 0, fill: float = 0.5, steps: int = 4) -> np.ndarray:
    """Cave-like blobs from a few steps of cellular automaton, for previews and tests."""
    rng = np.random.default_rng(seed)
    g = (rng.random((rows, cols)) < fill).astype(np.uint8)
    for _ in range(steps):
        p = np.pad(g, 1)
        n = sum(p[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
                for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc)
        g = ((n >= 5) | (g & (n >= 4))).astype(np.uint8)
    return g
