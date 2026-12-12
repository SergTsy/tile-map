"""Build the 3/4 tileset from a painted "kit": one picture of a sample plateau.

The kit is a 10 x 10 cell plateau that contains every piece the tileset needs: outer corners,
sides, inner corners (two notches), cliff ends and middles, and a stair. Workflow:

  1. python -m tilegen.kit guide --style styles/x.json -o kit_guide.png
     (a guide picture with the layout, drawn by the procedural painter)
  2. an image model repaints the guide in the reference style, keeping the layout
     (Magnific, Firefly, Scenario, ComfyUI ... the prompt is in the skill)
  3. python -m tilegen.tilemap --style ... --kit painted_kit.png
     cuts the painted kit into quarter tiles and assembles all 68 tiles from them.

Each tile is put together from four quarters taken from kit cells whose quarter has the same
shape (same two side neighbours and diagonal), the way RPG Maker autotiles work. The plain
ground around the plateau is keyed out, so plateau tiles are transparent outside their shape.
"""

import argparse

import numpy as np
from PIL import Image

from .layouts import BLOB_MASKS, NEIGHBOURS
from .materials import make_tileable
from .plateau import Plateau, _cliffs
from .tiles34 import BASE_COUNT, END_KINDS, ROW_KINDS

KIT_ROWS = KIT_COLS = 10
KIT_CLIFF_ROWS = 2
KIT_STAIR_COL = 7


def kit_plateau() -> Plateau:
    H = np.zeros((KIT_ROWS, KIT_COLS), np.int32)
    H[1:7, 1:9] = 1
    H[1:3, 4:6] = 0   # north notch: the top inner corners
    H[5:7, 4:6] = 0   # south notch: the bottom inner corners, with a cliff inside
    cliff, crow = _cliffs(H, 1, KIT_CLIFF_ROWS)
    stairs = np.zeros(H.shape, bool)
    stairs[7:9, KIT_STAIR_COL] = True
    return Plateau(H, cliff, crow, stairs, KIT_CLIFF_ROWS, 1)


def kit_guide(painter) -> np.ndarray:
    from .tiles34 import draw_layers, tile_layers
    return draw_layers(painter.atlas(), tile_layers(kit_plateau()), painter.st.tile)


# quarter q: 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right
# bits of the neighbours that shape it: (vertical side, horizontal side, diagonal)
_Q_NEIGH = {0: ((-1, 0), (0, -1), (-1, -1)), 1: ((-1, 0), (0, 1), (-1, 1)),
            2: ((1, 0), (0, -1), (1, -1)), 3: ((1, 0), (0, 1), (1, 1))}


def _qtype(P, r, c, q, raw=False):
    """Shape of a quarter. raw=True keeps the diagonal even where it does not change the shape,
    so a quarter can be taken from a kit cell that sits in the same surroundings."""
    rows, cols = P.shape
    bits = []
    for dr, dc in _Q_NEIGH[q]:
        rr, cc = r + dr, c + dc
        bits.append(bool(0 <= rr < rows and 0 <= cc < cols and P[rr, cc]))
    a, b, d = bits
    return (a, b, d if (a and b) or raw else False)


def _ground_key(img: np.ndarray, ground: np.ndarray, soft: float = 40.0) -> np.ndarray:
    """Alpha 0..1: how far each pixel's colour is from the plain ground colour."""
    d = np.sqrt(((img - ground) ** 2).sum(axis=2))
    return np.clip((d - soft * 0.5) / soft, 0, 1)


def atlas_from_kit(kit_img: np.ndarray, T: int = 64, columns: int = 8) -> np.ndarray:
    """Cut a painted kit (any size, resized to 10x10 tiles) into the 68-tile atlas."""
    size = KIT_COLS * T
    if kit_img.shape[:2] != (size, size):
        kit_img = np.asarray(Image.fromarray(kit_img[..., :3].astype(np.uint8)).resize((size, size), Image.LANCZOS))
    img = kit_img[..., :3].astype(float)
    p = kit_plateau()
    P = p.height >= 1
    h = T // 2

    # plain ground: the top-left cell, made seamless; its colour is keyed out elsewhere
    ground_patch = img[:T, :T]
    ground_col = np.median(ground_patch.reshape(-1, 3), axis=0)
    ground_tile = make_tileable(ground_patch)
    alpha_all = _ground_key(img, ground_col)

    def cell(r, c):
        return img[r * T:(r + 1) * T, c * T:(c + 1) * T], alpha_all[r * T:(r + 1) * T, c * T:(c + 1) * T]

    # pick one kit cell per quarter shape. A straight-edge quarter is the same tile next to an
    # inner corner and on a straight run (blob47 cannot tell them apart), so take it from the
    # kit cell that touches an inner corner (its diagonal is filled): the joint with the corner
    # is then the painting's own, and straight runs are joined by the seam blending below.
    source = {}
    for r in range(KIT_ROWS):
        for c in range(KIT_COLS):
            if not P[r, c]:
                continue
            for q in range(4):
                key = (q, _qtype(P, r, c, q))
                raw = _qtype(P, r, c, q, raw=True)
                if key not in source or (raw[2] and not source[key][1]):
                    source[key] = ((r, c), raw[2])
    source = {k: v[0] for k, v in source.items()}

    def rgba(rgb, a):
        return np.dstack([np.clip(rgb, 0, 255), np.clip(a * 255, 0, 255)]).astype(np.uint8)

    tiles = [rgba(ground_tile, np.ones((T, T)))]
    slices = {0: (slice(0, h), slice(0, h)), 1: (slice(0, h), slice(h, T)),
              2: (slice(h, T), slice(0, h)), 3: (slice(h, T), slice(h, T))}
    quarter_sources = {}  # tile id -> kit cell of each quarter (for verify: real joints)
    for ti, m in enumerate(BLOB_MASKS):
        g = np.zeros((3, 3), bool)
        g[1, 1] = True
        for bit, dr, dc in NEIGHBOURS:
            if m & bit:
                g[1 + dr, 1 + dc] = True
        quarter_sources[1 + ti] = {}
        rgb = np.zeros((T, T, 3))
        a = np.zeros((T, T))
        for q in range(4):
            key = (q, _qtype(g, 1, 1, q))
            if key not in source:
                raise ValueError(f"kit has no quarter of shape {key}")
            pick = source[key]
            quarter_sources[1 + ti][q] = pick
            src, sa = cell(*pick)
            ys, xs = slices[q]
            rgb[ys, xs] = src[ys, xs]
            a[ys, xs] = sa[ys, xs]
        tiles.append(rgba(rgb, a))

    # cliffs: kit rows 7 (top) and 8 (bottom); ends and middle from the left cliff run
    cliff_cells = {"left": 1, "mid": 2, "right": 3}
    rows_at = {"top": 7, "bottom": 8}

    def cliff_piece(row_kind, end):
        if row_kind in rows_at:
            if end == "single":  # left half of a left end + right half of a right end
                l, la = cell(rows_at[row_kind], cliff_cells["left"])
                r_, ra = cell(rows_at[row_kind], cliff_cells["right"])
                return np.concatenate([l[:, :h], r_[:, h:]], 1), np.concatenate([la[:, :h], ra[:, h:]], 1)
            return cell(rows_at[row_kind], cliff_cells[end])
        if row_kind == "mid":  # rock without lip or foot: lower half of the top row, twice
            t, ta = cliff_piece("top", end)
            return np.concatenate([t[h:], t[h:]], 0), np.concatenate([ta[h:], ta[h:]], 0)
        t, ta = cliff_piece("top", end)  # single row: lip half over foot half
        b, ba = cliff_piece("bottom", end)
        return np.concatenate([t[:h], b[h:]], 0), np.concatenate([ta[:h], ba[h:]], 0)

    for rk in ROW_KINDS:
        for ek in END_KINDS:
            tiles.append(rgba(*cliff_piece(rk, ek)))

    def stair_piece(row_kind):
        if row_kind in rows_at:
            return cell(rows_at[row_kind], KIT_STAIR_COL)
        t, ta = cell(7, KIT_STAIR_COL)
        b, ba = cell(8, KIT_STAIR_COL)
        if row_kind == "mid":
            return np.concatenate([t[h:], t[h:]], 0), np.concatenate([ta[h:], ta[h:]], 0)
        return np.concatenate([t[:h], b[h:]], 0), np.concatenate([ta[:h], ba[h:]], 0)

    for rk in ROW_KINDS:
        tiles.append(rgba(*stair_piece(rk)))
    assert len(tiles) == BASE_COUNT
    tiles = _harmonize(tiles, img, alpha_all, P, T)
    tiles = _even_fill(tiles, img, P, T)

    rows = -(-len(tiles) // columns)
    sheet = np.zeros((rows * T, columns * T, 4), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, columns)
        sheet[r * T:(r + 1) * T, c * T:(c + 1) * T] = t
    atlas_from_kit.quarter_sources = quarter_sources
    return sheet


def _even_fill(tiles, img, P, T):
    """Give every plateau top the same flat grass.

    An image model paints the inside of the plateau unevenly (lighter in one place, darker in
    another), and tiles built from quarters of different kit cells would show that as patches.
    The flat inside, found by colour, is replaced with one seamless patch from the kit's most
    interior cell; the change fades out towards the painted border."""
    rows, cols = P.shape
    best, best_score = None, -1
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            if P[r, c]:
                # distance to the nearest cell outside the plateau
                score = min(abs(r - rr) + abs(c - cc) for rr in range(rows) for cc in range(cols) if not P[rr, cc])
                if score > best_score:
                    best, best_score = (r, c), score
    r, c = best
    patch = img[r * T:(r + 1) * T, c * T:(c + 1) * T]
    fill = make_tileable(patch)
    fill_col = np.median(patch.reshape(-1, 3), axis=0)
    band = max(3, T // 10)
    out = list(tiles)
    for i in range(1, 1 + len(BLOB_MASKS)):
        t = tiles[i].astype(float)
        d = np.sqrt(((t[..., :3] - fill_col) ** 2).sum(axis=2))
        flat = (d < 38) & (t[..., 3] > 250)
        # soften: count flat pixels around each pixel, so edges fade over `band` pixels
        k = np.pad(flat.astype(float), band, mode="edge")
        acc = np.zeros_like(flat, dtype=float)
        for dy in range(-band, band + 1, max(1, band // 3)):
            for dx in range(-band, band + 1, max(1, band // 3)):
                acc += k[band + dy:band + dy + T, band + dx:band + dx + T]
        n = len(range(-band, band + 1, max(1, band // 3))) ** 2
        wgt = np.clip((acc / n - 0.5) * 2, 0, 1) * flat
        t[..., :3] = t[..., :3] * (1 - wgt[..., None]) + fill * wgt[..., None]
        out[i] = np.clip(t, 0, 255).astype(np.uint8)
    return out


def _harmonize(tiles, img, alpha, P, T, w=None):
    """Make tile borders agree. Each border half that meets another tile is blended, over a
    few pixels, into the kit's own pixels at a real seam between two cells with the same
    neighbourhood. Both tiles on either side of a seam get the same kit pixels at the border,
    so they meet exactly, while their insides keep the painted detail."""
    w = w or max(4, T // 6)
    h = T // 2
    ramp = np.linspace(1, 0, w, endpoint=False)  # 1 at the border, fading inwards
    kit = np.dstack([img, alpha * 255])

    def kit_hseam(r, c):  # pixels around the vertical line between cells (r,c) and (r,c+1)
        x = (c + 1) * T
        return kit[r * T:(r + 1) * T, x - w:x + w]

    def kit_vseam(r, c):  # around the horizontal line between (r,c) and (r+1,c)
        y = (r + 1) * T
        return kit[y - w:y + w, c * T:(c + 1) * T]

    # seams inside the plateau top, by the neighbours that shape the border there
    hseams, vseams = {}, {}
    for r in range(1, KIT_ROWS - 1):
        for c in range(1, KIT_COLS - 1):
            if P[r, c] and P[r, c + 1]:
                hseams.setdefault(("top", bool(P[r - 1, c]), bool(P[r - 1, c + 1])), (r, c))
                hseams.setdefault(("bot", bool(P[r + 1, c]), bool(P[r + 1, c + 1])), (r, c))
            if P[r, c] and P[r + 1, c]:
                vseams.setdefault(("left", bool(P[r, c - 1]), bool(P[r + 1, c - 1])), (r, c))
                vseams.setdefault(("right", bool(P[r, c + 1]), bool(P[r + 1, c + 1])), (r, c))

    out = [t.astype(float) for t in tiles]

    def blend(t, region, src, weights):
        t[region] = t[region] * (1 - weights) + src * weights

    def right_border(t, rows, strip):  # strip: kit pixels left of the seam, (rows, w)
        blend(t, (rows, slice(T - w, T)), strip, ramp[::-1][None, :, None])

    def left_border(t, rows, strip):
        blend(t, (rows, slice(0, w)), strip, ramp[None, :, None])

    def bottom_border(t, cols, strip):
        blend(t, (slice(T - w, T), cols), strip, ramp[::-1][:, None, None])

    def top_border(t, cols, strip):
        blend(t, (slice(0, w), cols), strip, ramp[:, None, None])

    halves = {"top": slice(0, h), "bot": slice(h, T), "left": slice(0, h), "right": slice(h, T)}
    for i, m in enumerate(BLOB_MASKS):
        t = out[1 + i]
        g = np.zeros((3, 3), bool)
        g[1, 1] = True
        for bit, dr, dc in NEIGHBOURS:
            if m & bit:
                g[1 + dr, 1 + dc] = True
        if g[1, 2]:  # right neighbour: seam between us (left) and it
            for half, ky in (("top", (g[0, 1], g[0, 2])), ("bot", (g[2, 1], g[2, 2]))):
                key = (half, bool(ky[0]), bool(ky[1]))
                if key in hseams:
                    s_ = kit_hseam(*hseams[key])
                    right_border(t, halves[half], s_[halves[half], :w])
        if g[1, 0]:  # left neighbour: we are the right cell of the seam
            for half, ky in (("top", (g[0, 0], g[0, 1])), ("bot", (g[2, 0], g[2, 1]))):
                key = (half, bool(ky[0]), bool(ky[1]))
                if key in hseams:
                    s_ = kit_hseam(*hseams[key])
                    left_border(t, halves[half], s_[halves[half], w:])
        if g[2, 1]:  # neighbour below
            for half, kx in (("left", (g[1, 0], g[2, 0])), ("right", (g[1, 2], g[2, 2]))):
                key = (half, bool(kx[0]), bool(kx[1]))
                if key in vseams:
                    s_ = kit_vseam(*vseams[key])
                    bottom_border(t, halves[half], s_[:w, halves[half]])
        if g[0, 1]:  # neighbour above
            for half, kx in (("left", (g[0, 0], g[1, 0])), ("right", (g[0, 2], g[1, 2]))):
                key = (half, bool(kx[0]), bool(kx[1]))
                if key in vseams:
                    s_ = kit_vseam(*vseams[key])
                    top_border(t, halves[half], s_[w:, halves[half]])
        if not g[2, 1]:  # open south side: meets the top row of a cliff
            lcol = 1 if not g[1, 0] else 2
            rcol = 3 if not g[1, 2] else 2
            bottom_border(t, halves["left"], kit_vseam(6, lcol)[:w, halves["left"]])
            bottom_border(t, halves["right"], kit_vseam(6, rcol)[:w, halves["right"]])

    # cliffs and stairs: side seams like the middle of the left cliff run, top seam under a lip,
    # and the seam between the cliff's top and bottom rows
    ends_col = {"left": 1, "mid": 2, "right": 3}
    for ri, rk in enumerate(ROW_KINDS):
        kit_row = 8 if rk == "bottom" else 7
        for ei, ek in enumerate(END_KINDS + ["stair"]):
            idx = (len(BLOB_MASKS) + 1 + ri * 4 + ei) if ek != "stair" else (len(BLOB_MASKS) + 17 + ri)
            t = out[idx]
            seam = kit_hseam(kit_row, 2)
            if rk == "single":  # top half from the top row, bottom half from the bottom row
                seam = np.concatenate([kit_hseam(7, 2)[:h], kit_hseam(8, 2)[h:]], 0)
            if ek in ("left", "mid", "stair"):
                right_border(t, slice(0, T), seam[:, :w])
            if ek in ("right", "mid", "stair"):
                left_border(t, slice(0, T), seam[:, w:])
            if rk in ("top", "single"):  # under the lip of the plateau above
                lc = ends_col["left"] if ek in ("left", "single") else 2
                rc = ends_col["right"] if ek in ("right", "single") else 2
                top_border(t, halves["left"], kit_vseam(6, lc)[w:, halves["left"]])
                top_border(t, halves["right"], kit_vseam(6, rc)[w:, halves["right"]])
            if rk in ("top", "mid"):  # meets a lower cliff row
                c = ends_col.get(ek, 2) if ek != "single" else None
                if c is not None:
                    bottom_border(t, slice(0, T), kit_vseam(7, c)[:w])
            if rk in ("bottom", "mid"):
                c = ends_col.get(ek, 2) if ek != "single" else None
                if c is not None:
                    top_border(t, slice(0, T), kit_vseam(7, c)[w:])
        # (stairs keep their own steps; only their sides were blended above)
    return [np.clip(t, 0, 255).astype(np.uint8) for t in out]


def main(argv=None):
    from .tiles34 import Painter34, load_style
    ap = argparse.ArgumentParser(prog="tilegen.kit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("guide", help="draw the kit layout to give an image model")
    g.add_argument("--style", required=True)
    g.add_argument("-o", "--out", default="kit_guide.png")
    a = ap.parse_args(argv)
    st, _ = load_style(a.style)
    Image.fromarray(kit_guide(Painter34(st))).save(a.out)
    print(f"saved {a.out} ({KIT_COLS}x{KIT_ROWS} cells of {st.tile}px)")


if __name__ == "__main__":
    main()
