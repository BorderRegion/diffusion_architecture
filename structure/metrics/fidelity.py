from __future__ import annotations

import numpy as np


def as_bool(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 3:
        raise ValueError(f"expected 3D mask, got shape={arr.shape}")
    return arr.astype(bool, copy=False)


def voxel_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = as_bool(mask_a)
    b = as_bool(mask_b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} != {b.shape}")
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(a & b) / union)


def footprint_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = as_bool(mask_a).any(axis=1)
    b = as_bool(mask_b).any(axis=1)
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 1.0
    return float(np.count_nonzero(a & b) / union)


def occupancy_ratio_match(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = as_bool(mask_a)
    b = as_bool(mask_b)
    total = max(1, int(np.prod(a.shape)))
    ra = float(a.sum() / total)
    rb = float(b.sum() / total)
    denom = max(ra, rb, 1.0 / total)
    return float(max(0.0, 1.0 - abs(ra - rb) / denom))


def height_match(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    def top(mask: np.ndarray) -> int:
        coords = np.argwhere(as_bool(mask))
        return int(coords[:, 1].max()) if len(coords) else 0

    a_top = top(mask_a)
    b_top = top(mask_b)
    denom = max(a_top, b_top, 1)
    return float(max(0.0, 1.0 - abs(a_top - b_top) / denom))


def fidelity_metrics(mask_a: np.ndarray, mask_b: np.ndarray) -> dict[str, float]:
    return {
        "voxel_iou": voxel_iou(mask_a, mask_b),
        "footprint_iou": footprint_iou(mask_a, mask_b),
        "occupancy_ratio_match": occupancy_ratio_match(mask_a, mask_b),
        "height_match": height_match(mask_a, mask_b),
    }


def fidelity_score(metrics: dict[str, float]) -> float:
    return float(
        0.45 * metrics.get("voxel_iou", 0.0)
        + 0.25 * metrics.get("footprint_iou", 0.0)
        + 0.15 * metrics.get("occupancy_ratio_match", 0.0)
        + 0.15 * metrics.get("height_match", 0.0)
    )
