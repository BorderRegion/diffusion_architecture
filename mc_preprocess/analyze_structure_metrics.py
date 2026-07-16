from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .structure_metrics import average_numeric, component_metrics, structure_metrics
from .train_factorized_occupancy import factor_key, read_jsonl, unpack_bool_grid


def load_generated_samples(path: Path) -> np.ndarray:
    arrays = np.load(path, allow_pickle=False)
    try:
        if "dense" not in arrays.files:
            raise ValueError(f"{path} does not contain a dense array")
        dense = arrays["dense"]
    finally:
        arrays.close()
    if dense.ndim != 4:
        raise ValueError(f"expected dense samples with shape (N,D,H,W), got {dense.shape}")
    return dense != 0


def iter_real_samples(factorized_dir: Path, split: str, limit: int, factor: int) -> list[np.ndarray]:
    summary = json.loads((factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    patch_size = int(summary["patch_size"])
    grid_size = patch_size // int(factor)
    samples: list[np.ndarray] = []
    for shard in read_jsonl(factorized_dir / "shard_manifest.jsonl"):
        if str(shard.get("split")) != split:
            continue
        arrays = np.load(factorized_dir / str(shard["shard"]), allow_pickle=False)
        try:
            for local_idx in range(int(shard["patches"])):
                if limit and len(samples) >= int(limit):
                    return samples
                key = factor_key(int(factor), local_idx)
                samples.append(unpack_bool_grid(arrays[key], (grid_size, grid_size, grid_size)).astype(bool, copy=False))
        finally:
            arrays.close()
    return samples


def summarize_masks(masks: list[np.ndarray], names: list[str] | None = None) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for idx, mask in enumerate(masks):
        row = {
            "sample_index": idx,
            **component_metrics(mask),
            **structure_metrics(mask),
        }
        if names:
            row["name"] = names[idx]
        rows.append(row)
    return {
        "count": len(rows),
        "average": average_numeric(rows),
        "samples": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute structural solidness/detail metrics for real or generated occupancy samples.")
    sub = parser.add_subparsers(dest="mode", required=True)

    gen = sub.add_parser("generated", help="Analyze a generated samples.npz file.")
    gen.add_argument("samples_npz", type=Path)
    gen.add_argument("--output", type=Path, required=True)

    real = sub.add_parser("real", help="Analyze real factorized dataset samples.")
    real.add_argument("factorized_dir", type=Path)
    real.add_argument("--output", type=Path, required=True)
    real.add_argument("--split", choices=("train", "val", "test"), default="val")
    real.add_argument("--limit", type=int, default=0)
    real.add_argument("--factor", type=int, default=1)

    args = parser.parse_args(argv)
    if args.mode == "generated":
        masks = [row for row in load_generated_samples(args.samples_npz)]
        report = summarize_masks(masks)
        report["source"] = str(args.samples_npz)
        report["mode"] = "generated"
    elif args.mode == "real":
        masks = iter_real_samples(args.factorized_dir, args.split, args.limit, args.factor)
        report = summarize_masks(masks)
        report["source"] = str(args.factorized_dir)
        report["mode"] = "real"
        report["split"] = args.split
        report["factor"] = int(args.factor)
    else:
        raise ValueError(f"unsupported mode: {args.mode!r}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "count": report["count"], "average": report["average"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
