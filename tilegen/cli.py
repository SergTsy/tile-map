"""Command line: python -m tilegen --preset grass --layout blob47 --tile 32 -o out/"""

import argparse
import json
from dataclasses import fields
from pathlib import Path

from PIL import Image

from . import layouts
from .render import Renderer, Style

PRESETS = Path(__file__).resolve().parent.parent / "presets"


def hex_color(text: str) -> tuple:
    text = text.lstrip("#")
    if len(text) != 6:
        raise argparse.ArgumentTypeError("colour must look like #5aa846")
    return tuple(int(text[i:i + 2], 16) for i in (0, 2, 4))


def load_preset(name: str) -> dict:
    path = Path(name) if name.endswith(".json") else PRESETS / f"{name}.json"
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in PRESETS.glob("*.json")))
        raise SystemExit(f"preset '{name}' not found. Available: {available}")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("terrain", "background", "outline"):
        if isinstance(data.get(key), str):
            data[key] = hex_color(data[key])
    return data


def build_style(args) -> Style:
    data = load_preset(args.preset) if args.preset else {}
    names = {f.name for f in fields(Style)}
    data = {k: v for k, v in data.items() if k in names}
    for key in names:
        value = getattr(args, key, None)
        if value is not None:
            data[key] = value
    return Style(**data)


def main(argv=None):
    p = argparse.ArgumentParser(prog="tilegen", description="Generate seamless tileset PNGs.")
    p.add_argument("--preset", default="grass", help="preset name from presets/ or a path to .json")
    p.add_argument("--layout", choices=["blob47", "wang16", "both"], default="both")
    p.add_argument("--tile", type=int, help="tile size in pixels (even), e.g. 16, 32, 48")
    p.add_argument("--seed", type=int)
    p.add_argument("--terrain", type=hex_color, help="terrain colour, e.g. #5aa846")
    p.add_argument("--background", type=hex_color, help="background colour")
    p.add_argument("--outline", type=hex_color, help="outline colour")
    p.add_argument("--margin", type=float)
    p.add_argument("--corner-radius", dest="corner_radius", type=float)
    p.add_argument("--wobble", type=float)
    p.add_argument("--texture", type=float)
    p.add_argument("--shadow", type=int)
    p.add_argument("--scale", type=int, default=1, help="also save an enlarged copy (nearest neighbour)")
    p.add_argument("--preview", action="store_true", help="also save a random map built from the tiles")
    p.add_argument("-o", "--out", default="out", help="output folder")
    args = p.parse_args(argv)

    style = build_style(args)
    renderer = Renderer(style)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(args.preset).stem if args.preset else "custom"

    chosen = ["blob47", "wang16"] if args.layout == "both" else [args.layout]
    for layout in chosen:
        sheet, mapping = getattr(layouts, layout)(renderer)
        stem = f"{name}_{layout}_{style.tile}px"
        save(sheet, out / f"{stem}.png", args.scale)
        (out / f"{stem}.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
        print(f"saved {out / stem}.png and .json")
        if args.preview:
            grid = layouts.random_map(16, 24, seed=style.seed)
            assemble = layouts.assemble_blob if layout == "blob47" else layouts.assemble_wang
            save(assemble(sheet, mapping, grid), out / f"{stem}_preview.png", args.scale)


def save(arr, path: Path, scale: int):
    img = Image.fromarray(arr)
    img.save(path)
    if scale > 1:
        img.resize((img.width * scale, img.height * scale), Image.NEAREST).save(
            path.with_name(path.stem + f"_x{scale}.png"))


if __name__ == "__main__":
    main()
