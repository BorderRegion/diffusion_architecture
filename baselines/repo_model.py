from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np


DEFAULT_REPO_POOL_ROOT = (
    Path("remote_artifacts")
    / "v100"
    / "structure_continuous_multiseed_mixed_selected_20260529"
)


@dataclass(frozen=True)
class RepoPoolPaths:
    small: Path
    large: Path


def default_repo_pool_paths(root: str | Path = DEFAULT_REPO_POOL_ROOT) -> RepoPoolPaths:
    root = Path(root)
    return RepoPoolPaths(
        small=root / "2_5_multiseed_fast" / "selected" / "samples.npz",
        large=root / "5_10_multiseed_fast" / "selected" / "samples.npz",
    )


def load_dense_pool(path: str | Path) -> np.ndarray:
    path = Path(path)
    arrays = np.load(path, allow_pickle=False)
    try:
        if "dense" not in arrays.files:
            raise ValueError(f"{path} does not contain dense")
        dense = arrays["dense"]
    finally:
        arrays.close()
    if dense.ndim != 4:
        raise ValueError(f"expected dense pool shape (N,X,Y,Z), got {dense.shape}")
    return dense != 0


def choose_repo_pool_mask(paths: RepoPoolPaths, seed: int, size: str = "small") -> np.ndarray:
    path = paths.large if str(size).lower() in {"large", "big", "5_10", "5-10"} else paths.small
    dense = load_dense_pool(path)
    if int(dense.shape[0]) <= 0:
        raise ValueError(f"repo pool is empty: {path}")
    rng = random.Random(int(seed))
    return dense[rng.randrange(int(dense.shape[0]))].astype(bool, copy=False)
