"""Map generation: decides which terrain goes in each cell, with guarantees checked in code.

The result is a grid of integer levels (0 = bottom terrain, 1, 2, ...). Level k is drawn wherever
level >= k, so the layers nest: grass always sits on sand, sand on water. Every generator takes a
seed: the same seed and settings always give the same map.

Run from the command line:  python -m tilegen.mapgen --mode island --preset island --seed 7
"""

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

# ---------------------------------------------------------------- noise


def value_noise(rows: int, cols: int, rng: np.random.Generator, scale: float) -> np.ndarray:
    """Smooth value noise in [0, 1]; `scale` is the feature size in cells."""
    gr = int(np.ceil(rows / scale)) + 2
    gc = int(np.ceil(cols / scale)) + 2
    lattice = rng.random((gr, gc))
    y = np.arange(rows) / scale
    x = np.arange(cols) / scale
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    ty, tx = y - y0, x - x0
    ty, tx = ty * ty * (3 - 2 * ty), tx * tx * (3 - 2 * tx)
    a = lattice[np.ix_(y0, x0)]
    b = lattice[np.ix_(y0, x0 + 1)]
    c = lattice[np.ix_(y0 + 1, x0)]
    d = lattice[np.ix_(y0 + 1, x0 + 1)]
    ty, tx = ty[:, None], tx[None, :]
    return (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty


def fbm(rows: int, cols: int, seed: int, scale: float = 16, octaves: int = 4,
        persistence: float = 0.5) -> np.ndarray:
    """Fractal noise (several octaves), normalised to [0, 1]."""
    rng = np.random.default_rng(seed)
    total = np.zeros((rows, cols))
    amp, norm = 1.0, 0.0
    for _ in range(octaves):
        total += amp * value_noise(rows, cols, rng, max(scale, 1.0))
        norm += amp
        amp *= persistence
        scale /= 2
    total /= norm
    lo, hi = total.min(), total.max()
    return (total - lo) / (hi - lo) if hi > lo else total * 0


# ---------------------------------------------------------------- regions


def label(mask: np.ndarray, diagonal: bool = False):
    """Connected regions of a boolean mask. Returns (labels, sizes); label 0 means outside."""
    rows, cols = mask.shape
    labels = np.zeros((rows, cols), np.int32)
    steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if diagonal:
        steps += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    sizes = [0]
    for r0, c0 in zip(*np.nonzero(mask)):
        if labels[r0, c0]:
            continue
        n = len(sizes)
        labels[r0, c0] = n
        queue = deque([(r0, c0)])
        count = 0
        while queue:
            r, c = queue.popleft()
            count += 1
            for dr, dc in steps:
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols and mask[rr, cc] and not labels[rr, cc]:
                    labels[rr, cc] = n
                    queue.append((rr, cc))
        sizes.append(count)
    return labels, sizes


def is_connected(mask: np.ndarray) -> bool:
    """True when all True cells form one region (side steps only, as a walking player moves)."""
    _, sizes = label(mask)
    return len(sizes) <= 2


def clean_levels(levels: np.ndarray, min_area: int) -> np.ndarray:
    """Remove islands and fill lakes smaller than min_area cells, for every level.

    Keeps the layers nested: removed cells drop one level, filled cells rise to the level
    around them."""
    levels = levels.copy()
    top = int(levels.max())
    for k in range(1, top + 1):
        mask = levels >= k
        lab, sizes = label(mask)
        for i, size in enumerate(sizes[1:], 1):
            if size < min_area:
                levels[lab == i] = k - 1
        mask = levels >= k
        lab, sizes = label(~mask)
        for i, size in enumerate(sizes[1:], 1):
            region = lab == i
            touches_edge = region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any()
            if size < min_area and not touches_edge:
                levels[region] = k
    return levels


# ---------------------------------------------------------------- generators


def island(rows: int, cols: int, seed: int, thresholds=(0.42, 0.5, 0.62, 0.78),
           scale: float = 16, falloff: float = 1.0, min_area: int = 4) -> np.ndarray:
    """Islands from noise: low noise is water, higher noise is each next level.

    `thresholds` are the noise values where levels 1, 2, ... start. `falloff` pushes the map
    edges down to water (0 turns it off). The border row and column are always level 0."""
    h = fbm(rows, cols, seed, scale)
    if falloff > 0:
        y = np.linspace(-1, 1, rows)[:, None]
        x = np.linspace(-1, 1, cols)[None, :]
        d = np.clip(np.maximum(np.abs(x), np.abs(y)) ** 2 * 0.6 + (x * x + y * y) * 0.4, 0, 1)
        h = h * (1 - falloff * d ** 1.5)
    levels = np.zeros((rows, cols), np.int32)
    for t in sorted(thresholds):
        levels += h >= t
    levels[[0, -1], :] = 0
    levels[:, [0, -1]] = 0
    return clean_levels(levels, min_area)


def caves(rows: int, cols: int, seed: int, fill: float = 0.47, steps: int = 5,
          min_area: int = 12, corridor: int = 1) -> np.ndarray:
    """Caves from a cellular automaton. Returns 1 for floor and 0 for rock.

    Guarantees: the border is rock, there are no floor pockets smaller than min_area, and all
    floor is one connected region (separate caves are joined by carved corridors)."""
    rng = np.random.default_rng(seed)
    wall = rng.random((rows, cols)) < fill
    for _ in range(steps):
        p = np.pad(wall, 1, constant_values=True)  # outside the map counts as rock
        n = sum(p[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols].astype(int)
                for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc)
        wall = (n >= 5) | (wall & (n >= 4))  # the classic 4-5 rule
    wall[[0, -1], :] = True
    wall[:, [0, -1]] = True
    floor = ~wall

    lab, sizes = label(floor)
    for i, size in enumerate(sizes[1:], 1):
        if size < min_area:
            floor[lab == i] = False

    floor = _connect(floor, rng, corridor)
    if not floor.any():  # degenerate settings: carve one room so the map is never empty
        floor[rows // 3: 2 * rows // 3, cols // 3: 2 * cols // 3] = True
    return floor.astype(np.int32)


def _connect(floor: np.ndarray, rng: np.random.Generator, width: int) -> np.ndarray:
    """Join every floor region to the rest with L-shaped corridors, closest regions first."""
    floor = floor.copy()
    rows, cols = floor.shape
    while True:
        lab, sizes = label(floor)
        if len(sizes) <= 2:
            return floor
        main = int(np.argmax(sizes[1:])) + 1
        main_cells = np.argwhere(lab == main)
        best = None
        for i in range(1, len(sizes)):
            if i == main:
                continue
            cells = np.argwhere(lab == i)
            sample = cells[rng.choice(len(cells), min(len(cells), 40), replace=False)]
            d = np.abs(sample[:, None, :] - main_cells[None, :, :]).sum(axis=2)
            j, k = np.unravel_index(np.argmin(d), d.shape)
            if best is None or d[j, k] < best[0]:
                best = (d[j, k], sample[j], main_cells[k])
        _, a, b = best
        (r0, c0), (r1, c1) = a, b
        if rng.random() < 0.5:
            path = [(r0, c) for c in _span(c0, c1)] + [(r, c1) for r in _span(r0, r1)]
        else:
            path = [(r, c0) for r in _span(r0, r1)] + [(r1, c) for c in _span(c0, c1)]
        for r, c in path:
            floor[max(1, r - width + 1):min(rows - 1, r + width), max(1, c - width + 1):min(cols - 1, c + width)] = True


def _span(a: int, b: int):
    step = 1 if b >= a else -1
    return range(a, b + step, step)


# ---------------------------------------------------------------- drawing


def render_levels(levels: np.ndarray, renderers: list) -> np.ndarray:
    """Draw a level grid: the background of renderers[0], then each level as a layer on top.

    renderers[k-1] draws level k."""
    from .render import composite

    rows, cols = levels.shape
    img = renderers[0].background(rows, cols)
    for k, r in enumerate(renderers, 1):
        img = composite(img, r.render_map(levels >= k, rgba=True))
    return img


def renderers_from_preset(preset: dict, tile: int | None = None, seed: int | None = None) -> list:
    """Build one Renderer per layer from a preset with a "layers" list."""
    from dataclasses import fields

    from .cli import hex_color
    from .render import Renderer, Style

    allowed = {f.name for f in fields(Style)}
    base = {k: v for k, v in preset.items() if k in allowed}
    out = []
    for i, layer in enumerate(preset["layers"]):
        data = {**base, **{k: v for k, v in layer.items() if k in allowed}}
        if tile:
            data["tile"] = tile
        if seed is not None:
            data["seed"] = seed + i
        for key in ("terrain", "background", "outline"):
            if isinstance(data.get(key), str):
                data[key] = hex_color(data[key])
        out.append(Renderer(Style(**data)))
    return out


# ---------------------------------------------------------------- command line


def main(argv=None):
    from .cli import PRESETS
    from .layouts import blob47

    p = argparse.ArgumentParser(prog="tilegen.mapgen", description="Generate a tile map and draw it.")
    p.add_argument("--mode", choices=["island", "caves"], default="island")
    p.add_argument("--preset", help="layered preset (island, caves) or a path to .json; default matches the mode")
    p.add_argument("--rows", type=int, default=40)
    p.add_argument("--cols", type=int, default=64)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--tile", type=int, help="override the preset tile size")
    p.add_argument("--scale", type=float, default=16, help="island: feature size in cells")
    p.add_argument("--thresholds", type=float, nargs="+", help="island: noise level where each layer starts")
    p.add_argument("--fill", type=float, default=0.47, help="caves: share of rock at the start")
    p.add_argument("--min-area", dest="min_area", type=int, help="smallest island, lake or cave kept")
    p.add_argument("--tilesets", action="store_true", help="also save a transparent blob47 sheet per layer")
    p.add_argument("-o", "--out", default="out")
    args = p.parse_args(argv)

    name = args.preset or args.mode
    path = Path(name) if name.endswith(".json") else PRESETS / f"{name}.json"
    preset = json.loads(path.read_text(encoding="utf-8"))
    if "layers" not in preset:
        raise SystemExit(f"preset '{name}' has no 'layers' list; use a layered preset such as island or caves")
    renderers = renderers_from_preset(preset, args.tile, None)

    if args.mode == "island":
        n = len(renderers)
        thresholds = args.thresholds or preset.get("thresholds") or list(np.linspace(0.42, 0.8, n))
        thresholds = thresholds[:n]
        levels = island(args.rows, args.cols, args.seed, thresholds, args.scale,
                        min_area=args.min_area if args.min_area is not None else 4)
    else:
        levels = caves(args.rows, args.cols, args.seed, args.fill,
                       min_area=args.min_area if args.min_area is not None else 12)
        renderers = renderers[:1]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(name).stem}_{args.mode}_seed{args.seed}"
    Image.fromarray(render_levels(levels, renderers)).save(out / f"{stem}.png")
    (out / f"{stem}.json").write_text(json.dumps({
        "mode": args.mode, "seed": args.seed, "rows": args.rows, "cols": args.cols,
        "levels": levels.tolist()}), encoding="utf-8")
    print(f"saved {out / stem}.png and .json")
    if args.tilesets:
        for k, r in enumerate(renderers, 1):
            sheet, mapping = blob47(r, rgba=True)
            Image.fromarray(sheet).save(out / f"{stem}_layer{k}_blob47.png")
            (out / f"{stem}_layer{k}_blob47.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
        print(f"saved {len(renderers)} layer tilesets")


if __name__ == "__main__":
    main()
