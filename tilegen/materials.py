"""Materials: small seamless textures that tiles are painted with.

A material comes from one of three sources, set in style.json:
  {"rect": [x, y, w, h]}            a patch cut from the style's reference image
  {"image": "path.png"}             a whole image, e.g. made by an image model
  {"color": "#5ca846", "noise": 0.1} a procedural fallback
Add "repeat": n to a rect or image to keep its scale: the patch is shrunk to 1/n of a tile,
made seamless, and repeated n x n times (use it for small details such as leaves).
Every source is turned into a texture of one tile period that wraps around, so tiles painted
with it join without seams wherever they are placed.
"""

from pathlib import Path

import numpy as np
from PIL import Image

from .noise import fractal_noise


def hex_rgb(text: str) -> np.ndarray:
    text = text.lstrip("#")
    return np.array([int(text[i:i + 2], 16) for i in (0, 2, 4)], float)


def make_tileable(img: np.ndarray, axes=(0, 1)) -> np.ndarray:
    """Make an RGB(A) array wrap around on the given axes.

    One axis at a time, the image is blended with a copy shifted by half its size. The weight
    is 1 in the middle and 0 at the edges, where the shifted copy (whose edges came from the
    middle) takes over, so opposite borders continue into each other. Doing the axes one after
    the other keeps the shifted copy's own seam hidden under full weight."""
    out = img.astype(float)
    for axis in axes:
        n = out.shape[axis]
        wgt = np.sin(np.pi * np.arange(n) / max(n - 1, 1)) ** 0.7
        shape = [1] * out.ndim
        shape[axis] = n
        wgt = wgt.reshape(shape)
        out = out * wgt + np.roll(out, n // 2, axis=axis) * (1 - wgt)
    return out


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    mode = "RGBA" if img.shape[2] == 4 else "RGB"
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode)
    return np.asarray(pil.resize((w, h), Image.LANCZOS)).astype(float)


def load_reference(path) -> np.ndarray:
    """Reference image as RGBA floats."""
    return np.asarray(Image.open(path).convert("RGBA")).astype(float)


def material(spec: dict, size: tuple, reference: np.ndarray | None, seed: int,
             base: Path = Path("."), axes=(0, 1)) -> np.ndarray:
    """Build an RGB float texture of `size` (w, h) that wraps on `axes`."""
    w, h = size
    n = int(spec.get("repeat", 1))
    if n > 1 and ("rect" in spec or "image" in spec):
        one = material({k: v for k, v in spec.items() if k != "repeat"}, (w // n, h // n),
                       reference, seed, base, axes)
        reps = (n if 0 in axes else 1, n if 1 in axes else 1)
        tiled = np.tile(one, (reps[0], reps[1], 1))
        return _resize(tiled, w, h) if tiled.shape[:2] != (h, w) else tiled
    if "rect" in spec:
        if reference is None:
            raise ValueError("a 'rect' material needs 'reference' in style.json")
        x, y, rw, rh = spec["rect"]
        patch = reference[y:y + rh, x:x + rw, :3]
        if patch.size == 0:
            raise ValueError(f"rect {spec['rect']} is outside the reference image")
        return make_tileable(_resize(patch, w, h), axes)
    if "image" in spec:
        path = Path(spec["image"])
        if not path.is_absolute():
            path = base / path
        img = np.asarray(Image.open(path).convert("RGB")).astype(float)
        return make_tileable(_resize(img, w, h), axes)
    color = hex_rgb(spec.get("color", "#808080"))
    amount = spec.get("noise", 0.08)
    rng = np.random.default_rng(seed)
    n = np.ones((h, w))
    if amount:
        side = max(w, h)
        noise = fractal_noise(side, rng, base_cells=spec.get("grain", 8))[:h, :w]
        n = 1 + (noise - 0.5) * 2 * amount
    tex = color[None, None, :] * n[..., None]
    return np.clip(tex, 0, 255)


def sample_color(spec: dict, reference: np.ndarray | None, fallback: str) -> np.ndarray:
    """A single colour: given as hex, or the median of a reference rect."""
    if isinstance(spec, str):
        return hex_rgb(spec)
    if isinstance(spec, dict) and "rect" in spec and reference is not None:
        x, y, rw, rh = spec["rect"]
        return np.median(reference[y:y + rh, x:x + rw, :3].reshape(-1, 3), axis=0)
    return hex_rgb(fallback)
