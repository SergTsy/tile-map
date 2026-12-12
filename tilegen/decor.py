"""Shadow and decoration layers for 3/4 plateau maps.

Shadows: light comes from the top left, so a plateau or cliff darkens the lower surface just
below it and just to its right. Four semi-transparent tiles cover every case: shade from the
top edge, from the left edge, from both, and from the top-left corner only.

Decoration: 8 sprites, 4 small walk-over details (grass, clover, flowers, pebbles) and 4
obstacles (bushes, rocks). They are drawn procedurally, or cut from a sprite sheet made by an
image model (4 columns x 2 rows on a flat background, which is keyed out). Placement keeps the
map fully walkable: an obstacle only goes where all 8 neighbours are open ground of the same
level and no other obstacle is next to it, so no path can be cut. Stairs, their landings and
plateau borders stay clear.
"""

import numpy as np
from PIL import Image

SHADOW_KINDS = ["top", "left", "both", "corner"]
DECOR_NAMES = ["grass", "clover", "flowers", "pebbles", "bush", "flower_bush", "boulder", "rocks"]
DECOR_BLOCKING = [False, False, False, False, True, True, True, True]


# ------------------------------------------------------------------ shadows


def shadow_tiles(T: int, strength: float = 0.38, length: float = 0.42) -> list:
    y = (np.arange(T)[:, None] + 0.5) / T
    x = (np.arange(T)[None, :] + 0.5) / T

    def fall(d):
        k = np.clip(1 - d / length, 0, 1)
        return k * k

    top = fall(y) * np.ones_like(x)
    left = fall(x) * np.ones_like(y)
    corner = fall(np.sqrt(x * x + y * y))
    out = []
    for a in (top, left, np.maximum(top, left), corner):
        rgba = np.zeros((T, T, 4), np.uint8)
        rgba[..., :3] = (20, 30, 25)
        rgba[..., 3] = np.clip(a * strength * 255, 0, 255).astype(np.uint8)
        out.append(rgba)
    return out


def shadow_grid(p) -> np.ndarray:
    """Shadow kind index per cell (-1 = none), for open surface cells."""
    H, cl = p.height, p.cliff
    occ = np.where(cl > 0, cl, H)  # a cliff cell stands as tall as the plateau above it
    rows, cols = H.shape
    out = np.full((rows, cols), -1, np.int32)
    for y in range(rows):
        for x in range(cols):
            if cl[y, x] != 0:
                continue
            s = H[y, x]
            top = y > 0 and occ[y - 1, x] > s
            left = x > 0 and occ[y, x - 1] > s
            corner = y > 0 and x > 0 and occ[y - 1, x - 1] > s
            if top and left:
                out[y, x] = 2
            elif top:
                out[y, x] = 0
            elif left:
                out[y, x] = 1
            elif corner:
                out[y, x] = 3
    return out


# ------------------------------------------------------------------ decoration art


def _disc(T, cx, cy, r):
    y, x = np.mgrid[0:T, 0:T] + 0.5
    return ((x - cx) ** 2 + (y - cy) ** 2) <= r * r


def procedural_decor(T: int, leaf=(63, 174, 42), rock=(217, 154, 69), seed: int = 1) -> list:
    """Simple drawn sprites in the style's colours, used when no sprite sheet is given."""
    rng = np.random.default_rng(seed)
    leaf, rock = np.array(leaf, float), np.array(rock, float)
    out = []

    def sprite():
        return np.zeros((T, T, 3)), np.zeros((T, T), bool)

    def blob(img, a, color, cx, cy, r, outline=True):
        d = _disc(T, cx, cy, r)
        if outline:
            ring = _disc(T, cx, cy, r + 1.5) & ~a
            img[ring] = color * 0.45
            a |= ring
        img[d] = color
        hl = _disc(T, cx - r * 0.3, cy - r * 0.35, r * 0.45) & d
        img[hl] = np.minimum(color * 1.25, 255)
        a |= d

    def shadow(img, a, cx, cy, rx, ry):
        y, x = np.mgrid[0:T, 0:T] + 0.5
        e = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1
        img[e & ~a] = (25, 40, 25)
        return e & ~a

    for name in DECOR_NAMES:
        img, a = sprite()
        c = T / 2
        if name == "grass":
            for i in range(5):
                x0 = c + (i - 2) * T * 0.06
                for t in np.linspace(0, 1, 12):
                    xx, yy = x0 + (i - 2) * t * T * 0.04, c + T * 0.12 - t * T * 0.25
                    blob(img, a, leaf * (0.9 + 0.1 * t), xx, yy, T * 0.025, outline=False)
        elif name == "clover":
            for ang in (0, 2.1, 4.2):
                blob(img, a, leaf * 1.05, c + np.cos(ang) * T * 0.07, c + np.sin(ang) * T * 0.07, T * 0.07)
        elif name == "flowers":
            for _ in range(5):
                fx, fy = c + rng.uniform(-0.2, 0.2) * T, c + rng.uniform(-0.15, 0.15) * T
                col = np.array((250, 250, 235)) if rng.random() < 0.5 else np.array((250, 215, 70))
                blob(img, a, col, fx, fy, T * 0.035)
        elif name == "pebbles":
            for _ in range(3):
                blob(img, a, rock * rng.uniform(0.85, 1.05), c + rng.uniform(-0.15, 0.15) * T,
                     c + rng.uniform(-0.08, 0.12) * T, T * rng.uniform(0.04, 0.06))
        elif name in ("bush", "flower_bush"):
            sh = shadow(img, a, c + T * 0.06, c + T * 0.2, T * 0.3, T * 0.12)
            for dx, dy, r in ((-0.12, 0.02, 0.17), (0.12, 0.02, 0.17), (0, -0.1, 0.2), (0, 0.06, 0.18)):
                blob(img, a, leaf * 0.85, c + dx * T, c + dy * T, r * T)
            if name == "flower_bush":
                for _ in range(6):
                    blob(img, a, np.array((250, 120, 150)), c + rng.uniform(-0.2, 0.2) * T,
                         c + rng.uniform(-0.2, 0.1) * T, T * 0.03, outline=False)
            a |= sh
        else:  # boulder, rocks
            sh = shadow(img, a, c + T * 0.06, c + T * 0.2, T * 0.3, T * 0.11)
            parts = [(0, 0, 0.24)] if name == "boulder" else [(-0.13, 0.06, 0.13), (0.12, 0.08, 0.12), (0, -0.07, 0.14)]
            for dx, dy, r in parts:
                blob(img, a, rock * 0.95, c + dx * T, c + dy * T, r * T)
            a |= sh
        alpha = np.where(a, 255, 0)
        if name in ("bush", "flower_bush", "boulder", "rocks"):
            alpha = np.where(np.all(img == (25, 40, 25), axis=2) & a, 90, alpha)
        out.append(np.dstack([np.clip(img, 0, 255), alpha]).astype(np.uint8))
    return out


def decor_from_sheet(sheet: np.ndarray, T: int, columns: int = 4, rows: int = 2, fill: float = 0.9) -> list:
    """Cut a sprite sheet (columns x rows, flat background) into T x T sprites.

    The background colour is read from the corners and keyed out, and its tint is removed from
    soft edges. All sprites share one scale (the largest object fills `fill` of a tile), so
    small details stay small next to bushes and rocks. Objects sit a little below the centre."""
    img = sheet[..., :3].astype(float)
    Hs, Ws = img.shape[:2]
    corners = np.concatenate([img[:6, :6].reshape(-1, 3), img[:6, -6:].reshape(-1, 3),
                              img[-6:, :6].reshape(-1, 3), img[-6:, -6:].reshape(-1, 3)])
    bg = np.median(corners, axis=0)
    ch, cw = Hs // rows, Ws // columns
    objs = []
    for r in range(rows):
        for c in range(columns):
            cell = img[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
            d = np.sqrt(((cell - bg) ** 2).sum(axis=2))
            a = np.clip((d - 60) / 80, 0, 1)
            safe = np.maximum(a, 1e-3)[..., None]
            rgb = np.clip((cell - bg * (1 - a[..., None])) / safe, 0, 255)  # remove background tint
            ys, xs = np.nonzero(a > 0.5)
            if len(ys) == 0:
                objs.append(None)
                continue
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            objs.append(np.dstack([rgb[y0:y1, x0:x1], a[y0:y1, x0:x1] * 255]))
    biggest = max(max(o.shape[:2]) for o in objs if o is not None)
    scale = fill * T / biggest
    out = []
    for o in objs:
        if o is None:
            out.append(np.zeros((T, T, 4), np.uint8))
            continue
        h = max(1, int(round(o.shape[0] * scale)))
        w = max(1, int(round(o.shape[1] * scale)))
        pil = Image.fromarray(np.clip(o, 0, 255).astype(np.uint8), "RGBA").resize((w, h), Image.LANCZOS)
        tile = Image.new("RGBA", (T, T), (0, 0, 0, 0))
        tile.alpha_composite(pil, ((T - w) // 2, min(T - h, (T - h) // 2 + T // 12)))
        out.append(np.asarray(tile))
    return out


# ------------------------------------------------------------------ placement


def place_decor(p, rng: np.random.Generator, density: float = 0.08, obstacles: float = 0.35) -> np.ndarray:
    """Decoration index per cell (-1 = none). Never cuts a path (see module notes)."""
    H, cl, st = p.height, p.cliff, p.stairs
    rows, cols = H.shape
    c = p.cliff_rows
    open_ = cl == 0
    # plateau border cells stay clear, so decoration never sits on the leafy rim
    border = np.zeros_like(open_)
    for k in range(1, p.levels + 1):
        P = H >= k
        pad = np.pad(P, 1)
        inner = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        border |= P & ~inner & (H == k)
    keep = np.zeros_like(open_)
    for y, x in zip(*np.nonzero(st)):  # stairs, the cell above and the landing below
        for yy in range(y - 1, y + c + 2):
            if 0 <= yy < rows:
                keep[yy, max(0, x - 1):x + 2] = True
    out = np.full((rows, cols), -1, np.int32)
    blocked = np.zeros_like(open_)
    for i in rng.permutation(rows * cols):
        y, x = divmod(int(i), cols)
        if not open_[y, x] or border[y, x] or keep[y, x] or rng.random() > density:
            continue
        if y in (0, rows - 1) or x in (0, cols - 1):
            continue
        n8 = (slice(y - 1, y + 2), slice(x - 1, x + 2))
        if (out[n8] >= 0).sum() > 0:
            continue  # spread out
        obstacle = rng.random() < obstacles
        if obstacle:
            same = (H[n8] == H[y, x]) & open_[n8] & ~st[n8]
            if not same.all() or blocked[n8].any():
                obstacle = False
        idx = int(rng.integers(4, 8)) if obstacle else int(rng.integers(0, 4))
        out[y, x] = idx
        blocked[y, x] = obstacle
    return out
