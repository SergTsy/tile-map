"""Pixel-exact shadows for 3/4 plateau maps.

Light comes from the top left. For each surface level s, everything standing higher than s
(plateau tops and cliffs of higher levels, as actually drawn, with their rounded corners and
leafy rims) is taken as a silhouette, moved down and to the right, softened, and laid only on
the pixels where level s is the visible surface. The shadow picture of the whole map is then cut
into tiles; identical tiles are stored once. Because every tile is a piece of one continuous
picture, shadows have no breaks at tile borders, and they never fall on cliff faces or on a
higher level.

Each map gets its own shadow tiles, appended to the tileset after the fixed tiles.
"""

import numpy as np

from .tiles34 import SHADOW_FIRST


def layer_rgba(atlas: np.ndarray, ids: np.ndarray, T: int, columns: int = 8) -> np.ndarray:
    rows, cols = ids.shape
    out = np.zeros((rows * T, cols * T, 4), np.uint8)
    for y, x in zip(*np.nonzero(ids >= 0)):
        r, c = divmod(int(ids[y, x]), columns)
        out[y * T:(y + 1) * T, x * T:(x + 1) * T] = atlas[r * T:(r + 1) * T, c * T:(c + 1) * T]
    return out


def _box(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    if r <= 0:
        return a
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return (hi - lo) / (2 * r + 1)


def soften(a: np.ndarray, r: int) -> np.ndarray:
    """About a Gaussian blur: three box blurs in each direction."""
    for _ in range(3):
        a = _box(_box(a, r, 0), r, 1)
    return a


def shadow_maps(atlas, layers, T, levels, columns=8, strength=0.4, offset=(0.2, 0.14), blur=0.07):
    """Return {level s: alpha image (float 0..1)} of the shadow on level s's visible surface."""
    imgs = {name: layer_rgba(atlas, ids, T, columns)[..., 3] / 255.0 for name, ids in layers}
    shape = next(iter(imgs.values())).shape
    # visible surface level per pixel, and pixels that are cliff faces
    surface = np.zeros(shape, np.int32)
    cliff_face = np.zeros(shape, bool)
    height = np.zeros(shape, np.int32)   # how tall the thing drawn at each pixel stands
    for k in range(1, levels + 1):
        cl = imgs.get(f"cliffs_{k}", np.zeros(shape)) > 0.5
        top = imgs.get(f"top_{k}", np.zeros(shape)) > 0.5
        cliff_face = (cliff_face & ~top) | cl
        surface = np.where(top, k, np.where(cl, k - 1, surface))
        height = np.where(cl | top, k, height)
    dy, dx = int(round(offset[0] * T)), int(round(offset[1] * T))
    out = {}
    for s in range(0, levels):
        occ = (height > s).astype(float)
        shifted = np.zeros_like(occ)
        shifted[dy:, dx:] = occ[:shape[0] - dy, :shape[1] - dx]
        # the shadow starts at the foot of the silhouette: join it to the original outline
        cast = np.maximum(shifted, 0)
        for t in np.linspace(0, 1, 6)[1:-1]:
            sy, sx = int(round(dy * t)), int(round(dx * t))
            step = np.zeros_like(occ)
            step[sy:, sx:] = occ[:shape[0] - sy, :shape[1] - sx]
            cast = np.maximum(cast, step)
        a = soften(cast, max(1, int(round(blur * T)))) * strength
        on = (surface == s) & ~cliff_face & (height <= s)
        out[s] = np.where(on, a, 0.0)
    return out


def add_shadows(atlas, layers, T, levels, columns=8, color=(20, 30, 25), **kw):
    """Cut shadow maps into tiles. Returns (new atlas, new layers, shadow alpha by level)."""
    maps = shadow_maps(atlas, layers, T, levels, columns, **kw)
    tiles, index = [], {}
    shadow_layers = {}
    rows, cols = layers[0][1].shape
    for s, a in maps.items():
        q = (np.round(a * 255 / 4) * 4).clip(0, 255).astype(np.uint8)  # quantise: fewer unique tiles
        ids = np.full((rows, cols), -1, np.int32)
        for y in range(rows):
            for x in range(cols):
                tile = q[y * T:(y + 1) * T, x * T:(x + 1) * T]
                if tile.max() < 4:
                    continue
                key = tile.tobytes()
                if key not in index:
                    index[key] = len(tiles)
                    tiles.append(tile)
                ids[y, x] = SHADOW_FIRST + index[key]
        shadow_layers[s] = ids
    # grow the atlas for the new tiles
    total = SHADOW_FIRST + len(tiles)
    n_rows = -(-total // columns)
    new = np.zeros((n_rows * T, columns * T, 4), np.uint8)
    new[:atlas.shape[0], :atlas.shape[1]] = atlas[:min(atlas.shape[0], new.shape[0])]
    for j, a in enumerate(tiles):
        r, c = divmod(SHADOW_FIRST + j, columns)
        new[r * T:(r + 1) * T, c * T:(c + 1) * T, :3] = color
        new[r * T:(r + 1) * T, c * T:(c + 1) * T, 3] = a
    # shadows go after each level's decoration
    out = []
    for name, ids in layers:
        out.append((name, ids))
        lvl = None
        if name == "decor_0" or (name == "ground" and not any(n == "decor_0" for n, _ in layers)):
            lvl = 0
        elif name.startswith("decor_"):
            lvl = int(name.split("_")[1])
        if lvl is not None and lvl in shadow_layers:
            out.append((f"shadows_{lvl}", shadow_layers[lvl]))
    return new, out, maps
