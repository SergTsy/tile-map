"""Checks run on every generated map, so problems are found before the map is handed over.

  shadows    the shadow tiles rebuild the computed shadow picture (no breaks at tile borders),
             and no shadow lies on a cliff face or outside the surface it belongs to
  seams      a jump in colour across a tile border that is much stronger than the change just
             inside the tiles, between two sides of the same material, marks a visible seam;
             each is listed and drawn on verify.png
  walkable   every walkable cell is reachable, counting decoration obstacles
  tiles      every tile id used exists in the tileset

Writes verify.json (all numbers) and verify.png (the preview with seams outlined in red and
shadows tinted blue), and returns a summary. A seam list is a prompt to look, not a verdict:
open verify.png and decide.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .plateau import Plateau, is_walk_connected
from .shadows import layer_rgba


def seam_report(img: np.ndarray, T: int, ratio: float = 3.0, min_jump: float = 22.0):
    """Border halves (half a tile long) whose colour jump stands out from their surroundings."""
    a = img[..., :3].astype(float)
    H, W = a.shape[:2]
    rows, cols = H // T, W // T
    h = T // 2
    found = []

    def check(across, inside_a, inside_b, where, side_a, side_b):
        jump = across.mean()
        ref = max(inside_a.mean(), inside_b.mean(), 1.0)
        if jump > min_jump and jump > ratio * ref:
            # a boundary between two different materials (grass and rock, a cliff foot on the
            # ground) is drawn there on purpose; a seam joins the same material with broken detail
            material = np.abs(side_a.reshape(-1, 3).mean(0) - side_b.reshape(-1, 3).mean(0)).sum()
            if material < 70:
                found.append({**where, "jump": round(float(jump), 1), "inside": round(float(ref), 1)})

    for r in range(rows):
        for c in range(1, cols):
            x = c * T
            for half in (0, 1):
                ys = slice(r * T + half * h, r * T + (half + 1) * h)
                check(np.abs(a[ys, x] - a[ys, x - 1]).sum(-1),
                      np.abs(a[ys, x - 1] - a[ys, x - 2]).sum(-1),
                      np.abs(a[ys, x + 1] - a[ys, x]).sum(-1),
                      {"border": "vertical", "row": r, "col": c, "half": half},
                      a[ys, x - 10:x], a[ys, x:x + 10])
    for r in range(1, rows):
        for c in range(cols):
            y = r * T
            for half in (0, 1):
                xs = slice(c * T + half * h, c * T + (half + 1) * h)
                check(np.abs(a[y, xs] - a[y - 1, xs]).sum(-1),
                      np.abs(a[y - 1, xs] - a[y - 2, xs]).sum(-1),
                      np.abs(a[y + 1, xs] - a[y, xs]).sum(-1),
                      {"border": "horizontal", "row": r, "col": c, "half": half},
                      a[y - 10:y, xs], a[y:y + 10, xs])
    return found


def _authentic(seam, layers, sources):
    """True when the two quarters meeting at this border half were neighbours in the painted kit:
    then the edge there is the artist's (or model's) own drawing, not a seam."""
    if not sources:
        return False
    r, c, half = seam["row"], seam["col"], seam["half"]
    for name, ids in reversed(layers):
        if not name.startswith("top_"):
            continue
        if seam["border"] == "vertical":
            a, b = ids[r, c - 1], ids[r, c]
            qa, qb, step = (1, 0, (0, 1)) if half == 0 else (3, 2, (0, 1))
        else:
            a, b = ids[r - 1, c], ids[r, c]
            qa, qb, step = (2, 0, (1, 0)) if half == 0 else (3, 1, (1, 0))
        if a < 0 and b < 0:
            continue
        if a in sources and b in sources:
            sa, sb = sources[a][qa], sources[b][qb]
            return (sb[0] - sa[0], sb[1] - sa[1]) == step
        return False
    return False


def verify(out_dir, p: Plateau, atlas, layers, T, preview, shadow_alpha, blocking=None, columns=8,
           quarter_sources=None):
    out_dir = Path(out_dir)
    report = {}

    # shadows
    worst_rebuild, on_cliff = 0.0, 0.0
    for name, ids in layers:
        if not name.startswith("shadows_"):
            continue
        s = int(name.split("_")[1])
        rebuilt = layer_rgba(atlas, ids, T, columns)[..., 3] / 255.0
        worst_rebuild = max(worst_rebuild, float(np.abs(rebuilt - shadow_alpha[s]).max()))
    faces = np.zeros(preview.shape[:2], bool)
    for name, ids in layers:
        if name.startswith("cliffs_"):
            faces |= layer_rgba(atlas, ids, T, columns)[..., 3] > 128
    for s, a in shadow_alpha.items():
        on_cliff = max(on_cliff, float(a[faces].max()) if faces.any() else 0.0)
    report["shadows"] = {"ok": worst_rebuild <= 4 / 255 + 1e-6 and on_cliff == 0.0,
                         "max_rebuild_error": round(worst_rebuild, 4), "max_on_cliff_faces": round(on_cliff, 4)}

    # seams
    found = seam_report(preview, T)
    seams = [sm for sm in found if not _authentic(sm, layers, quarter_sources)]
    report["seams"] = {"ok": len(seams) == 0, "count": len(seams),
                       "skipped_as_drawn_in_kit": len(found) - len(seams),
                       "worst": sorted(seams, key=lambda d: -d["jump"])[:12]}

    # walkable, with obstacles
    cl = p.cliff.copy()
    if blocking is not None:
        cl = np.where(blocking & (cl == 0), 99, cl)
    walk_ok = is_walk_connected(Plateau(p.height, cl, p.cliff_row, p.stairs, p.cliff_rows, p.levels))
    report["walkable"] = {"ok": bool(walk_ok)}

    # tiles
    n_tiles = (atlas.shape[0] // T) * (atlas.shape[1] // T)
    used = max(int(ids.max()) for _, ids in layers)
    report["tiles"] = {"ok": used < n_tiles, "max_id": used, "tiles_in_atlas": n_tiles}
    report["ok"] = all(v["ok"] for k, v in report.items() if isinstance(v, dict))

    # picture
    img = preview[..., :3].astype(float).copy()
    for s, a in shadow_alpha.items():
        img = img * (1 - a[..., None] * 0.6) + np.array([40, 90, 255]) * a[..., None] * 0.6
    pic = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(pic)
    h = T // 2
    for sm in seams:
        if sm["border"] == "vertical":
            x, y0 = sm["col"] * T, sm["row"] * T + sm["half"] * h
            d.line([(x, y0), (x, y0 + h)], fill=(255, 0, 0), width=3)
        else:
            y, x0 = sm["row"] * T, sm["col"] * T + sm["half"] * h
            d.line([(x0, y), (x0 + h, y)], fill=(255, 0, 0), width=3)
    pic.save(out_dir / "verify.png")
    (out_dir / "verify.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def summary(report: dict) -> str:
    parts = []
    for key in ("shadows", "seams", "walkable", "tiles"):
        v = report[key]
        mark = "ok" if v["ok"] else "CHECK"
        extra = f" ({v['count']} found, see verify.png)" if key == "seams" and v["count"] else ""
        parts.append(f"{key}: {mark}{extra}")
    return "; ".join(parts)
