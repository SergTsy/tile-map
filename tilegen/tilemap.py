"""Make a ready 3/4 tile map in the look of a style, for Tiled and from there any engine.

    python -m tilegen.tilemap --style styles/highland.json --seed 3 -o out/highland

Writes into the output folder:
  tileset.png, tileset.tsx   the tiles (with terrain set and walkable flags for Tiled)
  map.tmx                    the map, layers: ground, decor_0, shadows_0, cliffs_1, top_1,
                             decor_1, shadows_1, cliffs_2, ...
  map.json                   heights, cliffs, stairs and walkable cells, for game code
  preview.png                the map drawn from the tiles
  verify.json, verify.png    automatic checks: shadows, seams, walkability, tile ids
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import plateau as pl
from .materials import make_tileable  # noqa: F401  (re-exported for scripts)
from .tiled import tmx, tsx
from .tiles34 import TILE_COUNT, Painter34, draw_layers, full_atlas, load_style, tile_layers

COLUMNS = 8


def build(style_path, out, seed=None, rows=None, cols=None, levels=None, cliff_rows=None, kit=None,
          decor_sheet=None, decor_density=None):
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
        quarter_sources = atlas_from_kit.quarter_sources
    else:
        atlas = Painter34(st).atlas(COLUMNS)
        quarter_sources = None

    from .decor import DECOR_BLOCKING, decor_from_sheet, place_decor, procedural_decor
    decor_sheet = decor_sheet or data.get("decor")
    if decor_sheet:  # sprites cut from a sheet made by an image model
        dpath = Path(decor_sheet)
        if not dpath.is_absolute() and not dpath.exists():
            dpath = Path(style_path).parent / dpath
        sprites = decor_from_sheet(np.asarray(Image.open(dpath).convert("RGB")), st.tile)
    else:
        tex = st.textures
        sprites = procedural_decor(st.tile, tuple(np.median(tex["top_edge"].reshape(-1, 3), 0)),
                                   tuple(np.median(tex["cliff"].reshape(-1, 3), 0)), seed)
    atlas = full_atlas(atlas, st.tile, sprites, COLUMNS)
    density = decor_density if decor_density is not None else m.get("decor_density", 0.08)
    decor = place_decor(p, np.random.default_rng(seed + 7), density)
    blocking = np.isin(decor, [i for i, b in enumerate(DECOR_BLOCKING) if b])
    layers = tile_layers(p, decor)
    from .shadows import add_shadows
    atlas, layers, shadow_alpha = add_shadows(atlas, layers, st.tile, p.levels, COLUMNS)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(atlas).save(out / "tileset.png")
    name = data.get("name", Path(style_path).stem)
    n_tiles = max(int(ids.max()) for _, ids in layers) + 1
    n_tiles = max(n_tiles, TILE_COUNT)
    (out / "tileset.tsx").write_text(tsx(name, "tileset.png", (atlas.shape[1], atlas.shape[0]),
                                         st.tile, COLUMNS, tilecount=n_tiles), encoding="utf-8")
    (out / "map.tmx").write_text(tmx(layers, st.tile, "tileset.tsx",
                                     {"style": name, "seed": seed, "cliff_rows": p.cliff_rows}),
                                 encoding="utf-8")
    info = p.to_json()
    info["decor"] = decor.tolist()
    info["walkable"] = (p.walkable & ~blocking).astype(int).tolist()
    (out / "map.json").write_text(json.dumps({"style": name, "seed": seed, **info}), encoding="utf-8")
    preview = draw_layers(atlas, layers, st.tile, COLUMNS)
    Image.fromarray(preview).save(out / "preview.png")
    from .verify import verify
    build.report = verify(out, p, atlas, layers, st.tile, preview, shadow_alpha, blocking, COLUMNS,
                          quarter_sources)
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
    ap.add_argument("--decor", help="decoration sprite sheet, 4 columns x 2 rows on a flat background")
    ap.add_argument("--decor-density", dest="decor_density", type=float, help="share of open cells decorated (0..1)")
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
    p, _, _ = build(a.style, a.out, a.seed, a.rows, a.cols, a.levels, a.cliff_rows, a.kit,
                    a.decor, a.decor_density)
    from .verify import summary
    print(f"saved to {a.out}: {p.height.shape[1]}x{p.height.shape[0]} cells, {int(p.stairs.sum())} stair cells")
    print("checks: " + summary(build.report) + "  (verify.json, verify.png)")


if __name__ == "__main__":
    main()
