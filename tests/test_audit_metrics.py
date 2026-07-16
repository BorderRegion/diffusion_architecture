from __future__ import annotations

import numpy as np

from cli.audit import (
    classify_sample,
    compute_patch_metrics,
    connected_component_metrics,
    footprint_and_roof_metrics,
    occupancy_from_coords,
    quantiles,
    stable_stats_hash,
    support_metrics,
)


def test_connected_component_metrics_counts_lcc_and_isolated_blocks() -> None:
    coords = np.asarray(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [7, 7, 7],
        ],
        dtype=np.int32,
    )
    metrics = connected_component_metrics(coords, 8)
    assert metrics["component_count"] == 2
    assert metrics["largest_component"] == 3
    assert metrics["largest_component_ratio"] == 0.75
    assert metrics["isolated_blocks"] == 1


def test_support_metrics_detects_unsupported_non_ground_blocks() -> None:
    coords = np.asarray([[0, 0, 0], [0, 1, 0], [3, 2, 3]], dtype=np.int32)
    grid = occupancy_from_coords(coords, 8)
    metrics = support_metrics(grid, coords)
    assert metrics["ground_touch_ratio"] == 1 / 3
    assert metrics["floating_non_ground_blocks"] == 1
    assert metrics["unsupported_block_ratio"] == 0.5


def test_roof_proxy_tracks_top_band_columns() -> None:
    coords = np.asarray(
        [
            [0, 0, 0],
            [0, 1, 0],
            [1, 0, 0],
            [1, 1, 0],
            [2, 0, 0],
        ],
        dtype=np.int32,
    )
    grid = occupancy_from_coords(coords, 8)
    metrics = footprint_and_roof_metrics(grid, coords, 8)
    assert metrics["footprint_area"] == 3
    assert metrics["height"] == 2
    assert metrics["roof_coverage_proxy"] == 2 / 3


def test_compute_patch_metrics_and_classification_are_deterministic() -> None:
    coords = np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [7, 7, 7]], dtype=np.int32)
    blocks = np.asarray([1, 1, 2, 3], dtype=np.int32)
    row = {"patch_id": "fixture", "material_ratios_v2": {"terrain": 0.2, "vegetation": 0.0}}
    first = compute_patch_metrics(coords, blocks, 8, row)
    second = compute_patch_metrics(coords, blocks, 8, row)
    assert first == second
    status, reasons = classify_sample(first)
    assert status == "abnormal"
    assert "fragmented" in reasons
    assert "isolated_blocks" in reasons
    assert "terrain_heavy" in reasons


def test_quantiles_and_stable_hash_are_reproducible() -> None:
    assert quantiles([3.0, 1.0, 2.0])["p50"] == 2.0
    stats = {
        "dataset": "fixture",
        "patch_size": 8,
        "sample_count": 1,
        "seed": 123,
        "global_manifest_stats": {"rows": 1},
        "sample_stats": {"air_ratio": {"p50": 0.5}},
        "abnormal_count": 0,
        "normal_count": 1,
        "sample_metrics": [{"patch_id": "a"}],
    }
    assert stable_stats_hash(stats) == stable_stats_hash(dict(reversed(list(stats.items()))))
