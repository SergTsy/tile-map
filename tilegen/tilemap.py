"""Make a ready 3/4 tile map in the look of a style, for Tiled and from there any engine.

    python -m tilegen.tilemap --style styles/highland.json --seed 3 -o out/highland

Writes into the output folder:
  tileset.png, tileset.tsx   the tiles (with terrain set and walkable flags for Tiled)
  map.tmx                    the map, layers: ground, cliffs_1, top_1, cliffs_2, top_2, ...
  map.json                   heights, cliffs, stairs and walkable cells, for game code
  preview.png                the map drawn from the tiles
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import plateau as pl
from .materials import make_tileable  # noqa: F401  (re-exported for scripts)
from .tiled import tmx, tsx
from .tiles34 import Painter34, draw_layers, load_style, tile_layers

COLUMNS = 8


def build(style_path, out, seed=None, rows=None, cols=None, levels=None, cliff_rows=None, kit=None):
    st, data = load_style(style_path)
    m = dict(data.get("map", {}))
    for key, val in (("rows", rows), ("cols", cols), ("levels", levels), ("cliff_rows", cliff_rows)):
        if val is not None:
            m[key] = val
    seed = seed if seed is not None else data.get("seed", 1)
    p = pl.generate(seed=seed, **{k: v for k, v in m.items() if k in
                                  ("rows", "cols", "levels", "cliff_rows", "scale", "thresholds",
                                   "min_area", "extra_stairs", "falloff")})
    kit = kit or data.get("kit")
    if kit:  # tiles cut from a painted kit (see tilegen/kit.py)
        from .kit import atlas_from_kit
        kit_path = Path(kit)
        if not kit_path.is_absolute() and not kit_path.exists():
            kit_path = Path(style_path).parent / kit_path
        atlas = atlas_from_kit(np.asarray(Image.open(kit_path).convert("RGB")), st.tile, COLUMNS)
    else:
        atlas = Painter34(st).atlas(COLUMNS)
    layers = tile_layers(p)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(atlas).save(out / "tileset.png")
    name = data.get("name", Path(style_path).stem)
    (out / "tileset.tsx").write_text(tsx(name, "tileset.png", (atlas.shape[1], atlas.shape[0]),
                                         st.tile, COLUMNS), encoding="utf-8")
    (out / "map.tmx").write_text(tmx(layers, st.tile, "tileset.tsx",
                                     {"style": name, "seed": seed, "cliff_rows": p.cliff_rows}),
                                 encoding="utf-8")
    (out / "map.json").write_text(json.dumps({"style": name, "seed": seed, **p.to_json()}), encoding="utf-8")
    Image.fromarray(draw_layers(atlas, layers, st.tile, COLUMNS)).save(out / "preview.png")
    return p, atlas, layers


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tilegen.tilemap", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style", required=True, help="style.json (see styles/)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--rows", type=int)
    ap.add_argument("--cols", type=int)
    ap.add_argument("--levels", type=int, help="number of plateau heights above the ground")
    ap.add_argument("--cliff-rows", dest="cliff_rows", type=int, help="cliff height in cells per level")
    ap.add_argument("--kit", help="painted kit picture to cut the tiles from (see tilegen/kit.py)")
    ap.add_argument("--materials-only", action="store_true",
                    help="only write materials.png (each material repeated 3x3) to check seams and picks")
    ap.add_argument("-o", "--out", default="out/map")
    a = ap.parse_args(argv)
    if a.materials_only:
        st, _ = load_style(a.style)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        names = list(st.textures)
        sheet = np.concatenate([np.tile(st.textures[n], (3, 3, 1)) for n in names], axis=1)
        Image.fromarray(np.clip(sheet, 0, 255).astype(np.uint8)).save(Path(a.out) / "materials.png")
        print(f"saved {Path(a.out) / 'materials.png'}: " + ", ".join(names) + " (left to right)")
        return
    p, _, _ = build(a.style, a.out, a.seed, a.rows, a.cols, a.levels, a.cliff_rows, a.kit)
    print(f"saved to {a.out}: {p.height.shape[1]}x{p.height.shape[0]} cells, "
          f"{int(p.stairs.sum())} stair cells, walkable area connected: {pl.is_walk_connected(p)}")


if __name__ == "__main__":
    main()
