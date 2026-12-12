"""Tileable (periodic) value noise, so textures repeat seamlessly from tile to tile."""

import numpy as np


def periodic_noise(size: int, cells: int, rng: np.random.Generator) -> np.ndarray:
    """Return a size x size array in [0, 1] that wraps around on both axes.

    `cells` is the number of random lattice points per side: more cells, finer grain.
    """
    cells = max(1, cells)
    lattice = rng.random((cells, cells))
    coords = np.arange(size) * cells / size
    i0 = np.floor(coords).astype(int)
    t = coords - i0
    t = t * t * (3 - 2 * t)  # smoothstep
    i1 = (i0 + 1) % cells
    i0 = i0 % cells

    a = lattice[np.ix_(i0, i0)]
    b = lattice[np.ix_(i0, i1)]
    c = lattice[np.ix_(i1, i0)]
    d = lattice[np.ix_(i1, i1)]
    ty = t[:, None]
    tx = t[None, :]
    top = a * (1 - tx) + b * tx
    bottom = c * (1 - tx) + d * tx
    return top * (1 - ty) + bottom * ty


def fractal_noise(size: int, rng: np.random.Generator, base_cells: int = 2, octaves: int = 3) -> np.ndarray:
    """Several octaves of periodic noise, normalised to [0, 1]."""
    total = np.zeros((size, size))
    weight = 1.0
    norm = 0.0
    cells = base_cells
    for _ in range(octaves):
        total += weight * periodic_noise(size, min(cells, size), rng)
        norm += weight
        weight *= 0.5
        cells *= 2
    total /= norm
    lo, hi = total.min(), total.max()
    return (total - lo) / (hi - lo) if hi > lo else total * 0
