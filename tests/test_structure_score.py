from __future__ import annotations

import numpy as np

from structure.metrics.basic import compute_structure_metrics
from structure.score import score_structure


def make_house(size: int = 12) -> np.ndarray:
    grid = np.zeros((size, size, size), dtype=bool)
    x0, x1 = 3, 8
    z0, z1 = 3, 8
    y0, y1 = 0, 5
    grid[x0 : x1 + 1, y0, z0 : z1 + 1] = True
    grid[x0 : x1 + 1, y1, z0 : z1 + 1] = True
    grid[x0, y0 : y1 + 1, z0 : z1 + 1] = True
    grid[x1, y0 : y1 + 1, z0 : z1 + 1] = True
    grid[x0 : x1 + 1, y0 : y1 + 1, z0] = True
    grid[x0 : x1 + 1, y0 : y1 + 1, z1] = True
    # Door opening.
    grid[(x0 + x1) // 2, 1:3, z0] = False
    return grid


def test_complete_house_scores_above_broken_house() -> None:
    good = make_house()
    broken = good.copy()
    broken[:, 5, :] = False
    broken[3, :, 3:6] = False
    broken[10, 8, 10] = True
    good_score = score_structure(good)
    broken_score = score_structure(broken)
    assert good_score.score > 0.80
    assert broken_score.score < good_score.score
    assert broken_score.metrics["roof_coverage"] < good_score.metrics["roof_coverage"]
    assert broken_score.metrics["largest_component_ratio"] < good_score.metrics["largest_component_ratio"]


def test_structure_metrics_are_deterministic() -> None:
    house = make_house()
    first = compute_structure_metrics(house)
    second = compute_structure_metrics(house.copy())
    assert first == second
    assert score_structure(house).score == score_structure(house.copy()).score


def test_floating_fragment_penalized() -> None:
    grid = make_house()
    grid[1, 9, 1] = True
    metrics = compute_structure_metrics(grid)
    assert metrics["floating_component_count"] == 1.0
    assert metrics["isolated_blocks"] == 1.0
    assert metrics["largest_component_ratio"] < 1.0
