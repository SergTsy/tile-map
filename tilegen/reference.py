"""Help pick material rectangles: draw a labelled pixel grid over a reference image.

    python -m tilegen.reference ref.png --step 16 --zoom 2 -o ref_grid.png
    python -m tilegen.reference ref.png --crop 64 64 512 448 -o ref_grid.png

Grid lines every `step` pixels (bold every 4th), labelled with original-image coordinates, so
rects for style.json can be read straight off the picture.
"""

import argparse

from PIL import Image, ImageDraw


def grid_image(path, step=16, zoom=2, crop=None):
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 0, 255, 255))  # magenta shows transparency
    bg.alpha_composite(im)
    x0, y0 = 0, 0
    if crop:
        x0, y0, x1, y1 = crop
        bg = bg.crop((x0, y0, x1, y1))
    bg = bg.resize((bg.width * zoom, bg.height * zoom), Image.NEAREST)
    pad = 40
    out = Image.new("RGB", (bg.width + pad, bg.height + pad), "white")
    out.paste(bg.convert("RGB"), (pad, pad))
    d = ImageDraw.Draw(out)
    first_x = (-x0) % step
    for i, x in enumerate(range(first_x, bg.width // zoom + 1, step)):
        X = pad + x * zoom
        bold = (x + x0) % (step * 4) == 0
        d.line([(X, pad), (X, out.height)], fill=(0, 0, 0) if bold else (120, 120, 120))
        if bold:
            d.text((X + 2, 4), str(x + x0), fill=(0, 0, 0))
    first_y = (-y0) % step
    for y in range(first_y, bg.height // zoom + 1, step):
        Y = pad + y * zoom
        bold = (y + y0) % (step * 4) == 0
        d.line([(pad, Y), (out.width, Y)], fill=(0, 0, 0) if bold else (120, 120, 120))
        if bold:
            d.text((2, Y + 2), str(y + y0), fill=(0, 0, 0))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tilegen.reference", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--step", type=int, default=16)
    ap.add_argument("--zoom", type=int, default=2)
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("-o", "--out", default="ref_grid.png")
    a = ap.parse_args(argv)
    grid_image(a.image, a.step, a.zoom, a.crop).save(a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
