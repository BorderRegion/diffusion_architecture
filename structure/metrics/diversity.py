from __future__ import annotations

import numpy as np

from structure.metrics.fidelity import voxel_iou


def pairwise_voxel_distances(masks: list[np.ndarray]) -> list[float]:
    distances: list[float] = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            distances.append(float(1.0 - voxel_iou(masks[i], masks[j])))
    return distances


def diversity_metrics(masks: list[np.ndarray]) -> dict[str, float]:
    if len(masks) < 2:
        return {"pairwise_distance_mean": 0.0, "pairwise_distance_std": 0.0, "pairs": 0.0}
    distances = np.asarray(pairwise_voxel_distances(masks), dtype=np.float64)
    return {
        "pairwise_distance_mean": float(distances.mean()),
        "pairwise_distance_std": float(distances.std()),
        "pairs": float(distances.size),
    }


def nearest_neighbor_distances(candidates: list[np.ndarray], references: list[np.ndarray]) -> list[float]:
    out: list[float] = []
    for candidate in candidates:
        if not references:
            out.append(1.0)
            continue
        best_iou = max(voxel_iou(candidate, reference) for reference in references)
        out.append(float(1.0 - best_iou))
    return out


def originality_metrics(candidates: list[np.ndarray], references: list[np.ndarray]) -> dict[str, float]:
    distances = np.asarray(nearest_neighbor_distances(candidates, references), dtype=np.float64)
    if distances.size == 0:
        return {"nearest_neighbor_distance_mean": 0.0, "nearest_neighbor_distance_min": 0.0}
    return {
        "nearest_neighbor_distance_mean": float(distances.mean()),
        "nearest_neighbor_distance_min": float(distances.min()),
    }
