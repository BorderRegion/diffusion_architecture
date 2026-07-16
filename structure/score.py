from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from structure.metrics import compute_structure_metrics


DEFAULT_WEIGHTS = {
    "largest_component_ratio": 0.18,
    "ground_connection_rate": 0.12,
    "isolated_blocks_score": 0.10,
    "unsupported_score": 0.12,
    "floor_continuity": 0.12,
    "wall_continuity": 0.12,
    "roof_coverage": 0.12,
    "enclosed_space_ratio": 0.06,
    "fragment_score": 0.06,
}


@dataclass(frozen=True)
class StructureScore:
    score: float
    metrics: dict[str, float]
    components: dict[str, float]
    weights: dict[str, float]


def clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def normalized_weights(weights: dict[str, float]) -> dict[str, float]:
    total = float(sum(max(0.0, float(value)) for value in weights.values()))
    if total <= 0:
        raise ValueError("score weights must sum to a positive value")
    return {key: float(max(0.0, value) / total) for key, value in weights.items()}


def score_from_metrics(metrics: dict[str, float], weights: dict[str, float] | None = None) -> StructureScore:
    weights = normalized_weights(weights or DEFAULT_WEIGHTS)
    isolated = float(metrics.get("isolated_blocks", 0.0))
    components = {
        "largest_component_ratio": clamp01(metrics.get("largest_component_ratio", 0.0)),
        "ground_connection_rate": clamp01(metrics.get("ground_connection_rate", 0.0)),
        "isolated_blocks_score": clamp01(1.0 - isolated / 8.0),
        "unsupported_score": clamp01(1.0 - metrics.get("unsupported_block_ratio", 1.0)),
        "floor_continuity": clamp01(metrics.get("floor_continuity", 0.0)),
        "wall_continuity": clamp01(metrics.get("wall_continuity", 0.0)),
        "roof_coverage": clamp01(metrics.get("roof_coverage", 0.0)),
        "enclosed_space_ratio": clamp01(metrics.get("enclosed_space_ratio", 0.0)),
        "fragment_score": clamp01(1.0 - metrics.get("abnormal_fragment_ratio", 1.0)),
    }
    score = sum(weights[key] * components.get(key, 0.0) for key in weights)
    return StructureScore(score=float(score), metrics=dict(metrics), components=components, weights=weights)


def score_structure(mask: np.ndarray, weights: dict[str, float] | None = None) -> StructureScore:
    return score_from_metrics(compute_structure_metrics(mask), weights)


def jsonable_score(score: StructureScore) -> dict[str, Any]:
    return {
        "score": score.score,
        "metrics": score.metrics,
        "components": score.components,
        "weights": score.weights,
    }
