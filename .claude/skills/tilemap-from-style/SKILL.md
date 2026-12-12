---
name: tilemap-from-style
description: Generate a ready 3/4 top-down tile map (plateaus, cliffs, stairs) in the look of a reference image, exported to Tiled (.tmx/.tsx) for any engine. Use when the user gives a style or reference picture and wants tiles, a tileset or a generated level in that style, or asks to make, change or regenerate such a map.
---

# Tile map from a style

This repository's `tilegen` package does the work; you pick the materials and check the result.
AI art decides how things look, code decides how they join: tiles are painted from small seamless
materials by masks on a square grid, so seams are guaranteed by construction (and by tests).

Answer the user in their language. Run commands from the repository root.

## 1. Get the reference

- Ask for the reference image if there is none, and the tile size of the game (default 64 px).
- Confirm the user may use the art (their own, licensed, or free to use). Do not commit someone
  else's art or maps made from it to a public repository; keep them in `out/` (git-ignored).
- Put the image next to the style file, e.g. `styles/<name>/reference.png`.

## 2. Pick materials

Draw a labelled grid over the reference and look at it:

```
python -m tilegen.reference styles/<name>/reference.png --step 16 --zoom 2 -o out/ref_grid.png
```

Read `out/ref_grid.png` with the Read tool and choose one rectangle `[x, y, w, h]` (original image
pixels) for each material. Each should hold only that material, no outlines, no background:

| material   | what to take                                             | tips                                   |
|------------|----------------------------------------------------------|----------------------------------------|
| `top_fill` | flat inside of the plateau top                           | about one tile (64x64)                 |
| `top_edge` | the decorative border band (leaves, grass, stones)       | small square + `"repeat": 2` keeps scale |
| `cliff`    | the cliff face (rock, earth)                             | about one tile, avoid props            |
| `stairs`   | exactly two steps of the stairs, full stair width        | set `"stair_risers": false` in `shape` |
| `ground`   | the lowest level; often missing from a reference         | use `{"color": "#..", "noise": 0.06}`  |

Write `styles/<name>/style.json` (copy `styles/highland-procedural.json` for the full set of keys):

```json
{
  "name": "<name>", "tile": 64, "seed": 3, "reference": "reference.png",
  "materials": {
    "top_fill": {"rect": [200, 100, 64, 64]},
    "top_edge": {"rect": [160, 194, 32, 32], "repeat": 2},
    "cliff":    {"rect": [120, 250, 64, 64]},
    "stairs":   {"rect": [236, 256, 104, 70]},
    "ground":   {"color": "#57b23a", "noise": 0.06}
  },
  "colors": {"outline": "#22661a", "cliff_outline": "#7a4a1a"},
  "shape": {"scallop": 0.06, "scallop_count": 4, "edge_width": 0.3, "stair_risers": false},
  "map": {"rows": 20, "cols": 30, "levels": 2, "cliff_rows": 2}
}
```

Check the picks, each material repeated 3x3:

```
python -m tilegen.tilemap --style styles/<name>/style.json --materials-only -o out/<name>
```

Read `out/<name>/materials.png` (order: top_fill, top_edge, cliff, stairs, ground). Move a rect if
it caught an outline, background or a prop; a visible grid pattern means the patch is too varied
or too small.

## 3. Best look: a painted kit (image model)

Tiles assembled from small materials look flat. For the real look, have an image model repaint
a whole sample plateau (the "kit") and cut the tiles from it:

```
python -m tilegen.kit guide --style styles/<name>/style.json -o out/<name>/kit_guide.png
```

Give the model the guide plus the reference and ask for a repaint that keeps the layout. With
the Magnific connector, `images_generate` (mode auto, aspect 1:1, two image references: guide
first, reference second, count 2) worked well; `images_restyle` changed the shapes and did not.
Prompt that worked:

> Repaint the first image in the exact art style of the second image (<describe it in a few
> words>). Keep the layout pixel-exact: same canvas, same 10x10 grid of 64px cells, every plateau
> edge, cliff, notch and the stair in exactly the same place and size. Top-down 3/4 view. Flat
> even ground around the plateau, no new objects, no text.

Read every result and pick the one whose plateau edges sit on the 64 px grid (outer box from 64
to 576 px on a 640 px canvas) with plain, even ground. Save it and generate:

```
python -m tilegen.tilemap --style styles/<name>/style.json --kit out/<name>/kit.png --seed 7 -o out/<name>
```

The tool resizes the kit to 640 px, keys out the ground colour (taken from the top-left cell),
builds every tile from quarters of kit cells with the same neighbourhood, and blends each tile
border into the kit's own pixels at a real seam, so neighbours meet. If the upload of local
files to the image service is blocked, the guide can be published from a public repository and
imported by URL, and the user can upload the reference themselves (Magnific: the upload widget).

### Decoration sprites

Bushes, rocks and flowers come from a sprite sheet: 4 columns x 2 rows on flat magenta. Top row:
walk-over details (grass tuft, clover, flowers, pebbles); bottom row: obstacles (bush, flowering
bush, boulder, rock cluster), in this order. Prompt that worked (reference image attached,
aspect 2:1, count 2):

> Game decoration sprite sheet in the exact art style of the reference image (<style words>,
> top-down 3/4 view). A grid of 4 columns and 2 rows of equal square cells, one object centered
> in each cell, small margin around each object, on a flat solid pure magenta background
> (#FF00FF), no shadows on the background, no grid lines, no text. Top row (small, walk-over
> details): a tuft of grass, a clover patch, small white and yellow flowers, a few pebbles.
> Bottom row (larger obstacles): a round leafy bush, a bush with small flowers, a sandy boulder
> like the cliff rocks, a cluster of three rocks.

Use it with `--decor sheet.png` (and `--decor-density 0.1`). Without a sheet, simple drawn
sprites in the style's colours are used. Obstacles are placed only where they cannot cut a path.

## 3b. Fill gaps in the materials with an image model (optional)

When the reference lacks a material (often ground, water, or a second terrain) or a patch cannot
be cut cleanly, generate one with whatever image tool this session has (for example an Adobe
Firefly, Magnific or other image connector) or ask the user to make it:

> Seamless tileable texture, top-down view, <material, e.g. "short meadow grass">, matching the
> attached reference in palette, lighting and painting style, no objects, no borders, even
> lighting, square.

Attach a crop of the reference as the style image. Save the result into the style folder and use
`{"image": "ground.png"}` (add `"repeat": 2` if its details look too large). The tool makes it
seamless; check again with `--materials-only`.

## 4. Generate the map

```
python -m tilegen.tilemap --style styles/<name>/style.json --seed 7 -o out/<name>
```

Options: `--rows`, `--cols`, `--levels` (plateau heights above ground), `--cliff-rows` (cliff
height in cells per level), `--seed`. The command prints whether every walkable cell is
reachable (it always should be).

## 4b. Check every result before handing it over (required)

Each build prints a `checks:` line and writes `verify.json` and `verify.png`:

- `shadows`: the shadow tiles rebuild the computed shadow picture exactly, none lies on a cliff face;
- `seams`: colour jumps across tile borders that stand out from the inside of the tiles, drawn as
  red lines on `verify.png` (joints the kit itself painted that way are skipped);
- `walkable`: every walkable cell is reachable, counting bushes and rocks;
- `tiles`: every tile id exists.

Then look yourself; the numbers do not replace your eyes:

1. Read `verify.png` (shadows tinted blue, seams in red) and `preview.png`.
2. Zoom into anything flagged and into a few unflagged places: an inner corner, a cliff end, a
   stair, the shadow beside a plateau and under a cliff. Crop with Python, e.g.
   `Image.open("out/<name>/preview.png").crop((x0, y0, x1, y1)).resize(...)`, and Read the crop.
3. Shadows must start at the foot of the plateau or cliff, follow its outline, fade smoothly, and
   never darken a cliff face or the higher level. Seams must not show as straight cuts.
4. Fix and generate again if anything is off; tell the user what you checked and anything left.

Tune `shape` (`edge_width`, `scallop`, `corner_radius`, `lip_shadow`, `foot`, `stair_width`) and
`colors` as needed. Run `python -m pytest -q` after code changes.

## 5. Hand over

In `out/<name>/`:

- `tileset.png` + `tileset.tsx`: 76 fixed tiles (ground, 47 plateau tops, 16 cliffs, 4 stairs,
  8 decorations) plus this map's own shadow tiles, with a "plateau top" terrain set, so plateaus
  can be painted by hand in Tiled, and `walkable` and `kind` properties on every tile;
- `map.tmx`: layers `ground`, `decor_0`, `shadows_0`, then per level `cliffs_k`, `top_k`,
  `decor_k`, `shadows_k` (draw in this order);
- `verify.json`, `verify.png`: the checks;
- `map.json`: heights, cliffs, stairs and walkable cells for game code;
- `preview.png`.

Tell the user how to get it into their engine: open `map.tmx` in Tiled, or import it directly:
Godot 4 with the YATI or Tiled Importer plugin, Unity with SuperTiled2Unity, Defold, GameMaker,
Phaser and others read Tiled maps. Mention limits honestly: the look comes from a few materials,
so hand-painted details of the reference (unique props, big rocks) are not reproduced; add them
as a separate decoration layer.

## Map rules (for questions)

Square grid, one tile per cell; cell `[row][col]` covers pixels `col*T..(col+1)*T`. The south edge
of each plateau shows a cliff `cliff_rows` cells tall standing on the level below; other edges
show only the border. Guaranteed and tested: cliffs have full height and support, no plateau
thinner than 2 cells or smaller than `min_area`, border is ground, all walkable cells connected
(levels change only by stairs), same seed gives the same map, plateau tiles join pixel-exactly,
no cliff stands beside the top of its own level (south edges are straight, no steps).

Shadows are computed in pixels from the drawn silhouettes of everything higher (light from the
top left), laid only on the lower visible surface, then cut into tiles and de-duplicated, so
they are continuous across tiles. If the plateau shape is edited by hand in Tiled, the shadow
layers no longer match: regenerate them by running the tool again.
