"""3/4 top-down maps: plateaus of several heights with cliffs and stairs.

The map is a square grid. Each cell has a height level H (0 = ground). In 3/4 view the south
(lower) edge of every plateau shows a cliff face `cliff_rows` cells tall, standing on the level
below; the other edges show only the plateau's border. Stairs replace one column of a cliff.

Guarantees, enforced here and checked by tests:
  * every cliff has full height and stands on the level just below it;
  * no cliff stands right beside the top of its own level (south edges have no steps);
  * no plateau is thinner than 2 cells or smaller than `min_area`;
  * the map border is ground;
  * every walkable cell can reach every other walkable cell (moving between levels only by
    stairs), so no area is cut off;
  * the same seed and settings give the same map.
"""

from dataclasses import dataclass

import numpy as np

from .mapgen import clean_levels, fbm, label


@dataclass
class Plateau:
    height: np.ndarray      # level of the surface in each cell
    cliff: np.ndarray       # level of the cliff occupying the cell, 0 = no cliff
    cliff_row: np.ndarray   # row of the cell inside its cliff, 0 = top row
    stairs: np.ndarray      # bool: the cliff cell is a stair
    cliff_rows: int
    levels: int

    @property
    def walkable(self) -> np.ndarray:
        return (self.cliff == 0) | self.stairs

    def to_json(self) -> dict:
        return {"rows": int(self.height.shape[0]), "cols": int(self.height.shape[1]),
                "levels": self.levels, "cliff_rows": self.cliff_rows,
                "height": self.height.tolist(), "cliff": self.cliff.tolist(),
                "stairs": self.stairs.astype(int).tolist(),
                "walkable": self.walkable.astype(int).tolist()}


# ------------------------------------------------------------------ shape rules


def _open2(p: np.ndarray) -> np.ndarray:
    """Keep only cells that belong to at least one full 2x2 block (no 1-cell-thin parts)."""
    full = p[:-1, :-1] & p[1:, :-1] & p[:-1, 1:] & p[1:, 1:]
    out = np.zeros_like(p)
    out[:-1, :-1] |= full
    out[1:, :-1] |= full
    out[:-1, 1:] |= full
    out[1:, 1:] |= full
    return out & p


def _enforce(H: np.ndarray, levels: int, c: int, min_area: int) -> np.ndarray:
    """Apply the shape rules until nothing changes."""
    rows, cols = H.shape
    for _ in range(50):
        before = H.copy()
        for k in range(1, levels + 1):
            P = H >= k
            P[[0, -1], :] = False
            P[:, [0, -1]] = False
            P = _open2(P)
            # a gap under a plateau shorter than its cliff cannot hold the cliff: fill it
            for x in range(cols):
                col = P[:, x]
                y = 0
                while y < rows:
                    if col[y] and y + 1 < rows and not col[y + 1]:
                        g = y + 1
                        while g < rows and not col[g]:
                            g += 1
                        if g < rows and g - (y + 1) <= c:
                            col[y + 1:g] = True
                        y = g
                    else:
                        y += 1
            # a cliff must not stand right beside the top of its own level (a step in the south
            # edge): there is no tile for that joint. Extend the plateau down to straighten it.
            south = P & ~np.vstack([P[1:], np.zeros((1, cols), bool)])
            for y, x in zip(*np.nonzero(south)):
                for i in range(1, c + 1):
                    yy = y + i
                    if yy < rows and ((x > 0 and P[yy, x - 1]) or (x < cols - 1 and P[yy, x + 1])):
                        P[y + 1:yy + 1, x] = True
                        break
            # every south edge needs c cells of the level below, plus a foot cell, under it
            lower = H >= (k - 1)
            south = P & ~np.vstack([P[1:], np.zeros((1, cols), bool)])
            for y, x in zip(*np.nonzero(south)):
                foot = y + c + 1
                if foot >= rows - 0 or not lower[y + 1:foot + 1, x].all():
                    P[y, x] = False
            H = np.where(P, np.maximum(H, k), np.minimum(H, k - 1))
        H = clean_levels(H, min_area)
        if np.array_equal(H, before):
            return H
    return H


def _cliffs(H: np.ndarray, levels: int, c: int):
    rows, cols = H.shape
    cliff = np.zeros_like(H)
    crow = np.zeros_like(H)
    for k in range(1, levels + 1):
        P = H >= k
        south = P & ~np.vstack([P[1:], np.zeros((1, cols), bool)])
        for y, x in zip(*np.nonzero(south)):
            for i in range(c):
                cliff[y + 1 + i, x] = k
                crow[y + 1 + i, x] = i
    return cliff, crow


# ------------------------------------------------------------------ walking and stairs


def walk_components(H: np.ndarray, cliff: np.ndarray):
    """Regions of walkable cells at the same height (side steps only)."""
    comp = np.zeros(H.shape, np.int32)
    n = 0
    for level in np.unique(H):
        lab, sizes = label((H == level) & (cliff == 0))
        mask = lab > 0
        comp[mask] = lab[mask] + n
        n += len(sizes) - 1
    return comp, n


def _stair_candidates(H, cliff, c, k):
    rows, cols = H.shape
    out = []
    P = H >= k
    for y in range(rows - c - 1):
        for x in range(1, cols - 1):
            if not (P[y, x] and not P[y + 1, x]):
                continue
            if H[y, x] != k or cliff[y, x] != 0:
                continue
            foot = y + c + 1
            if cliff[foot, x] != 0 or H[foot, x] != k - 1:
                continue
            # prefer the middle of a cliff; ends are allowed so narrow plateaus still get stairs
            middle = all(cliff[y + 1 + i, x - 1] == k and cliff[y + 1 + i, x + 1] == k for i in range(c))
            out.append((0 if middle else 1, y, x))
    return out


def _place_stairs(H, cliff, c, levels, rng, extra):
    comp, n = walk_components(H, cliff)
    parent = list(range(n + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    stairs = np.zeros(H.shape, bool)
    cands = []
    for k in range(1, levels + 1):
        cands += _stair_candidates(H, cliff, c, k)
    order = list(rng.permutation(len(cands))) if cands else []
    order.sort(key=lambda i: cands[i][0])  # middles first, random within each group
    for i in order:
        _, y, x = cands[i]
        if stairs[y + 1, x - 1] or stairs[y + 1, x + 1]:
            continue  # keep stairs apart
        a, b = find(comp[y, x]), find(comp[y + c + 1, x])
        if a != b or rng.random() < extra:
            stairs[y + 1:y + 1 + c, x] = True
            parent[a] = b
    return stairs, comp, find


def is_walk_connected(p: Plateau) -> bool:
    """Every walkable cell reaches every other one (stairs are the only way between levels)."""
    H, cliff, st, c = p.height, p.cliff, p.stairs, p.cliff_rows
    rows, cols = H.shape
    walk = (cliff == 0)
    start = tuple(np.argwhere(walk)[0])
    seen = np.zeros(H.shape, bool)
    seen[start] = True
    stack = [start]
    while stack:
        y, x = stack.pop()
        nbrs = []
        if st[y, x]:
            nbrs += [(y - 1, x), (y + 1, x)]  # along the stair only
        else:
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < rows and 0 <= xx < cols:
                    if walk[yy, xx] and H[yy, xx] == H[y, x]:
                        nbrs.append((yy, xx))
                    elif st[yy, xx] and dx == 0:
                        nbrs.append((yy, xx))  # step onto a stair from above or below
        for yy, xx in nbrs:
            if 0 <= yy < rows and 0 <= xx < cols and not seen[yy, xx] and (walk[yy, xx] or st[yy, xx]):
                seen[yy, xx] = True
                stack.append((yy, xx))
    return bool(seen[walk | st].all())


# ------------------------------------------------------------------ generator


def generate(rows: int = 24, cols: int = 36, seed: int = 1, levels: int = 2, cliff_rows: int = 1,
             scale: float = 10, thresholds=None, min_area: int = 8, extra_stairs: float = 0.1,
             falloff: float = 0.8) -> Plateau:
    """Build a map. If a seed's noise yields no plateau at some level, the next variants of the
    same seed are tried (still deterministic), so every level appears on the map."""
    last = None
    for attempt in range(12):
        try:
            p = _generate(rows, cols, seed * 1000 + attempt if attempt else seed, levels, cliff_rows,
                          scale, thresholds, min_area, extra_stairs, falloff)
        except RuntimeError as err:
            last = err
            continue
        if all(((p.height >= k).sum() >= min_area) for k in range(1, levels + 1)):
            return p
        last = p
    if isinstance(last, Plateau):
        return last
    raise RuntimeError("could not build a connected map with these settings; try another seed")


def _generate(rows, cols, seed, levels, cliff_rows, scale, thresholds, min_area, extra_stairs,
              falloff) -> Plateau:
    rng = np.random.default_rng(seed)
    h = fbm(rows, cols, seed, scale)
    if falloff > 0:
        y = np.linspace(-1, 1, rows)[:, None]
        x = np.linspace(-1, 1, cols)[None, :]
        d = np.clip(np.maximum(np.abs(x), np.abs(y)), 0, 1)
        h = h * (1 - falloff * d ** 3)
    if thresholds is None:
        thresholds = list(np.linspace(0.45, 0.68, levels))
    H = np.zeros((rows, cols), np.int32)
    for t in sorted(thresholds)[:levels]:
        H += h >= t

    for _ in range(40):
        H = _enforce(H, levels, cliff_rows, min_area)
        cliff, crow = _cliffs(H, levels, cliff_rows)
        stairs, comp, find = _place_stairs(H, cliff, cliff_rows, levels, rng, extra_stairs)
        p = Plateau(H, cliff, crow, stairs, cliff_rows, levels)
        if is_walk_connected(p):
            return p
        # cut-off regions: lower cut-off plateaus, raise cut-off ground, then try again
        roots = {}
        for cid in np.unique(comp[comp > 0]):
            roots.setdefault(find(int(cid)), []).append(int(cid))
        sizes = {r: sum(int((comp == i).sum()) for i in ids) for r, ids in roots.items()}
        main = max(sizes, key=sizes.get)
        for r, ids in roots.items():
            if r == main:
                continue
            for i in ids:
                cells = comp == i
                lvl = int(H[cells][0])
                H[cells] = lvl - 1 if lvl > 0 else 1
    raise RuntimeError("could not build a connected map with these settings; try another seed")
