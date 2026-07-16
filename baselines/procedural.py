from __future__ import annotations

import random

import numpy as np


def random_fragment_baseline(size: int = 32, blocks: int = 180, seed: int = 0) -> np.ndarray:
    rng = random.Random(seed)
    grid = np.zeros((size, size, size), dtype=bool)
    for _ in range(int(blocks)):
        x = rng.randrange(size)
        y = rng.randrange(max(1, size // 2))
        z = rng.randrange(size)
        grid[x, y, z] = True
    return grid


def hollow_box_baseline(size: int = 32, margin: int = 8, height: int = 12, missing_roof: bool = True) -> np.ndarray:
    grid = np.zeros((size, size, size), dtype=bool)
    x0, x1 = margin, size - margin - 1
    z0, z1 = margin, size - margin - 1
    y0, y1 = 0, min(size - 1, height)
    grid[x0 : x1 + 1, y0, z0 : z1 + 1] = True
    if not missing_roof:
        grid[x0 : x1 + 1, y1, z0 : z1 + 1] = True
    grid[x0, y0 : y1 + 1, z0 : z1 + 1] = True
    grid[x1, y0 : y1 + 1, z0 : z1 + 1] = True
    grid[x0 : x1 + 1, y0 : y1 + 1, z0] = True
    grid[x0 : x1 + 1, y0 : y1 + 1, z1] = True
    grid[(x0 + x1) // 2, 1:3, z0] = False
    return grid
