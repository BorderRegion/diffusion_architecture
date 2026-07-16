from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


FILL_BUCKET_ORDER = ["lt_0.5pct", "0.5_2pct", "2_5pct", "5_10pct", "10_20pct", "20_50pct", "ge_50pct"]


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def unpack_bool_grid(bits: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    size = int(np.prod(shape))
    flat = np.unpackbits(bits.astype(np.uint8, copy=False), bitorder="little")[:size]
    return flat.astype(bool, copy=False).reshape(shape)


def factor_key(factor: int, idx: int) -> str:
    return f"occupancy_f{factor}_bits_{idx}" if int(factor) > 1 else f"occupancy_bits_{idx}"


def fill_bucket(ratio: float) -> str:
    ratio = float(ratio)
    if ratio < 0.005:
        return "lt_0.5pct"
    if ratio < 0.02:
        return "0.5_2pct"
    if ratio < 0.05:
        return "2_5pct"
    if ratio < 0.10:
        return "5_10pct"
    if ratio < 0.20:
        return "10_20pct"
    if ratio < 0.50:
        return "20_50pct"
    return "ge_50pct"


def normalize_crop_kind(value: str) -> str:
    text = str(value or "other")
    for base in ("whole_padded", "bbox_center", "sampled_1", "sampled_2", "sampled_3"):
        if text == base or text.startswith(f"{base}_"):
            return base
    return text


def source_shape(row: dict[str, Any]) -> tuple[int, int, int] | None:
    shape = row.get("source_shape")
    if isinstance(shape, list) and len(shape) >= 3:
        return int(shape[0]), int(shape[1]), int(shape[2])
    return None


def footprint_bucket(row: dict[str, Any]) -> str:
    shape = source_shape(row)
    if shape is None:
        return "unknown"
    span = max(shape[0], shape[2])
    if span <= 16:
        return "tiny"
    if span <= 32:
        return "small"
    if span <= 64:
        return "medium"
    return "large"


def height_bucket(row: dict[str, Any]) -> str:
    shape = source_shape(row)
    if shape is None:
        return "unknown"
    height = shape[1]
    if height <= 8:
        return "low"
    if height <= 20:
        return "mid"
    if height <= 48:
        return "tall"
    return "tower"


def grid_to_block_tokens(grid: np.ndarray, block: int) -> np.ndarray:
    block = int(block)
    if block < 1:
        raise ValueError("token block must be >= 1")
    size = int(grid.shape[0])
    if size % block != 0:
        raise ValueError(f"grid size {size} is not divisible by token block {block}")
    macro = size // block
    bits = grid.astype(np.uint64, copy=False).reshape(macro, block, macro, block, macro, block)
    tokens = np.zeros((macro, macro, macro), dtype=np.int64)
    bit_index = 0
    for lx in range(block):
        for ly in range(block):
            for lz in range(block):
                tokens |= bits[:, lx, :, ly, :, lz].astype(np.int64, copy=False) << bit_index
                bit_index += 1
    return tokens.reshape(-1)


def locate_rows(factorized_dir: Path, rows: list[dict[str, Any]]) -> dict[str, tuple[str, int]]:
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        by_split.setdefault(str(row.get("split")), []).append(row)
    locations: dict[str, tuple[str, int]] = {}
    for shard in read_jsonl(factorized_dir / "shard_manifest.jsonl"):
        split = str(shard["split"])
        subset = by_split[split][int(shard["start"]) : int(shard["end"])]
        for local_idx, row in enumerate(subset):
            locations[str(row["patch_id"])] = (str(shard["shard"]), local_idx)
    return locations


def condition_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        fill_bucket(float(row.get("fill_ratio", 0.0))),
        normalize_crop_kind(str(row.get("crop_kind") or "other")),
        footprint_bucket(row),
        height_bucket(row),
    )


def quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p00": float(np.quantile(arr, 0.0, method="nearest")),
        "p50": float(np.quantile(arr, 0.5, method="nearest")),
        "p90": float(np.quantile(arr, 0.9, method="nearest")),
        "p99": float(np.quantile(arr, 0.99, method="nearest")),
        "p100": float(np.quantile(arr, 1.0, method="nearest")),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize condition buckets and token occupancy ratios for factorized datasets.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--factor", type=int, default=2)
    parser.add_argument("--token-block", type=int, default=2)
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--estimate-limit-per-condition", type=int, default=64)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args(argv)

    factorized_dir = args.factorized_dir
    summary = json.loads((factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    patch_size = int(summary["patch_size"])
    grid_size = patch_size // int(args.factor)
    rows = [row for row in read_jsonl(factorized_dir / "patch_manifest.jsonl") if str(row.get("split")) == args.split]
    locations = locate_rows(factorized_dir, list(read_jsonl(factorized_dir / "patch_manifest.jsonl")))

    raw_crop = Counter(str(row.get("crop_kind") or "other") for row in rows)
    normalized_crop = Counter(normalize_crop_kind(str(row.get("crop_kind") or "other")) for row in rows)
    condition_counts = Counter(condition_key(row) for row in rows)
    by_condition_rows: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_condition_rows[condition_key(row)].append(row)

    condition_stats = []
    cache: dict[str, Any] = {}
    try:
        for key, count in condition_counts.most_common(int(args.top)):
            ratios: list[float] = []
            fill_ratios: list[float] = []
            for row in by_condition_rows[key][: max(0, int(args.estimate_limit_per_condition))]:
                loc = locations.get(str(row["patch_id"]))
                if loc is None:
                    continue
                shard_rel, local_idx = loc
                arrays = cache.get(shard_rel)
                if arrays is None:
                    arrays = np.load(factorized_dir / shard_rel, allow_pickle=False)
                    cache[shard_rel] = arrays
                occ = unpack_bool_grid(arrays[factor_key(args.factor, local_idx)], (grid_size, grid_size, grid_size))
                tokens = grid_to_block_tokens(occ, int(args.token_block))
                ratios.append(float(np.count_nonzero(tokens) / max(1, tokens.size)))
                fill_ratios.append(float(row.get("fill_ratio", 0.0)))
            condition_stats.append(
                {
                    "condition": {
                        "fill": key[0],
                        "crop": key[1],
                        "footprint": key[2],
                        "height": key[3],
                    },
                    "count": int(count),
                    "estimated_samples": len(ratios),
                    "token_nonzero_ratio_mean": float(sum(ratios) / len(ratios)) if ratios else 0.0,
                    "token_nonzero_ratio_quantiles": quantiles(ratios),
                    "fill_ratio_quantiles": quantiles(fill_ratios),
                }
            )
    finally:
        for arrays in cache.values():
            close = getattr(arrays, "close", None)
            if close is not None:
                close()

    report = {
        "factorized_dir": str(factorized_dir),
        "split": args.split,
        "patch_size": patch_size,
        "factor": int(args.factor),
        "grid_size": grid_size,
        "token_block": int(args.token_block),
        "rows": len(rows),
        "raw_crop_top": raw_crop.most_common(30),
        "normalized_crop": dict(normalized_crop),
        "top_conditions": condition_stats,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
