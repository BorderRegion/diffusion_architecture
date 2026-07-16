from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


DEFAULT_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "remote_artifacts"
    / "v100"
    / "structure_continuous_candidate_pools_20260529"
)


def load_parts(source_dir: Path, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    layouts = []
    histograms = []
    for name in names:
        path = source_dir / name / "candidates" / "samples.npz"
        arrays = np.load(path)
        layouts.append(arrays["layout"].astype(np.int16, copy=False))
        histograms.append(arrays["template_token_bitcount_histograms"].astype(np.float32, copy=False))
    return np.concatenate(layouts, axis=0), np.concatenate(histograms, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export LitAI layout templates for CPU PyTorch generation.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=Path("litai_service/model/templates.npz"))
    args = parser.parse_args()

    small_layouts, small_histograms = load_parts(
        args.source_dir,
        ["2_5_random", "2_5_ranked", "2_5_random_s2", "2_5_ranked_s2"],
    )
    large_layouts, large_histograms = load_parts(
        args.source_dir,
        ["5_10_random", "5_10_ranked", "5_10_random_s2", "5_10_ranked_s2"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        small_layouts=small_layouts,
        small_bitcount_histograms=small_histograms,
        large_layouts=large_layouts,
        large_bitcount_histograms=large_histograms,
    )
    print(args.output)
    print("small", small_layouts.shape, small_histograms.shape)
    print("large", large_layouts.shape, large_histograms.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
