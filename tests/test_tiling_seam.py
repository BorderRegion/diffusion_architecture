from __future__ import annotations

import numpy as np

from pipeline.tiling import generate_tiled, iter_tiles
from structure.metrics.seam import compute_seam_continuity
from structure.score import score_structure


def make_multitile_house(size: int = 32) -> np.ndarray:
    grid = np.zeros((size, size, size), dtype=bool)
    x0, x1 = 5, 26
    z0, z1 = 5, 26
    y0, y1 = 0, 13
    grid[x0 : x1 + 1, y0, z0 : z1 + 1] = True
    grid[x0 : x1 + 1, y1, z0 : z1 + 1] = True
    grid[x0, y0 : y1 + 1, z0 : z1 + 1] = True
    grid[x1, y0 : y1 + 1, z0 : z1 + 1] = True
    grid[x0 : x1 + 1, y0 : y1 + 1, z0] = True
    grid[x0 : x1 + 1, y0 : y1 + 1, z1] = True
    grid[(x0 + x1) // 2, 1:3, z0] = False
    return grid


def test_tiled_generation_preserves_cross_seam_structure() -> None:
    target = make_multitile_house()
    tiles = iter_tiles(target.shape, tile_size=20, overlap=8)
    result = generate_tiled(target, tile_size=20, overlap=8, merge="or")
    seam = compute_seam_continuity(result.mask, tile_size=20, overlap=8, epsilon=0.05)

    assert len(tiles) > 1
    assert np.array_equal(result.mask, target)
    assert seam.passes
    assert seam.seam_wall_continuity >= seam.internal_wall_continuity - 0.05
    assert seam.seam_roof_continuity >= seam.internal_roof_continuity - 0.05
    assert score_structure(result.mask).metrics["component_count"] == 1.0


def test_seam_metric_detects_inserted_gap() -> None:
    broken = make_multitile_house()
    broken[12:14, :, 5:27] = False
    broken[5:27, :, 12:14] = False
    seam = compute_seam_continuity(broken, tile_size=20, overlap=8, epsilon=0.05)

    assert not seam.passes
    assert seam.seam_wall_continuity < seam.internal_wall_continuity
    assert seam.seam_roof_continuity < seam.internal_roof_continuity
