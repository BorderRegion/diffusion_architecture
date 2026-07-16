from __future__ import annotations

import numpy as np

from models.planner.rule_planner import SEMANTIC_AIR, SEMANTIC_OPENING


def refine_semantic_plan(plan: np.ndarray, scale: int = 2) -> np.ndarray:
    plan = np.asarray(plan, dtype=np.int16)
    if plan.ndim != 3:
        raise ValueError(f"expected 3D plan, got {plan.shape}")
    dense = np.repeat(np.repeat(np.repeat(plan, scale, axis=0), scale, axis=1), scale, axis=2)
    occ = (dense != SEMANTIC_AIR) & (dense != SEMANTIC_OPENING)
    return occ.astype(bool, copy=False)
