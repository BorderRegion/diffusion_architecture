from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .sample_factorized_pipeline import connected_component_metrics
from .train_factorized_occupancy import factor_key, read_jsonl, unpack_bool_grid


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def max_pool_downsample(mask: np.ndarray, factor: int) -> np.ndarray:
    size = int(mask.shape[0])
    factor = int(factor)
    if size % factor != 0:
        raise ValueError(f"size={size} is not divisible by factor={factor}")
    out_size = size // factor
    return mask.reshape(out_size, factor, out_size, factor, out_size, factor).any(axis=(1, 3, 5))


def quantiles(values: list[float], points: tuple[float, ...] = (0.0, 0.5, 0.9, 0.99, 1.0)) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {f"p{int(point * 100):02d}": float(np.quantile(arr, point, method="nearest")) for point in points}


def audit_split(args: argparse.Namespace, split: str) -> dict[str, Any]:
    factorized_dir = args.factorized_dir
    summary = json.loads((factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    patch_size = int(summary["patch_size"])
    factors = [int(v) for v in summary.get("downsample_factors", []) if int(v) in set(args.factors)]
    patch_rows = [row for row in read_jsonl(factorized_dir / "patch_manifest.jsonl") if row.get("split") == split]
    shard_rows = [row for row in read_jsonl(factorized_dir / "shard_manifest.jsonl") if row.get("split") == split]
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    fill_values: list[float] = []
    f4_fill_values: list[float] = []
    largest_ratios: list[float] = []
    checked = 0

    for shard_row in shard_rows:
        if args.limit and checked >= args.limit:
            break
        rel = str(shard_row["shard"])
        start = int(shard_row.get("start", 0))
        end = int(shard_row.get("end", 0))
        expected_rows = patch_rows[start:end]
        if len(expected_rows) != int(shard_row["patches"]):
            errors.append(f"{rel}: manifest slice length {len(expected_rows)} != shard patches {shard_row['patches']}")
        arrays = np.load(factorized_dir / rel, allow_pickle=False)
        try:
            patch_ids = [str(x) for x in arrays["patch_ids"].tolist()] if "patch_ids" in arrays.files else []
            for local_idx in range(int(shard_row["patches"])):
                if args.limit and checked >= args.limit:
                    break
                prefix = f"{rel}:{local_idx}"
                row = expected_rows[local_idx] if local_idx < len(expected_rows) else {}
                if patch_ids and row and patch_ids[local_idx] != str(row.get("patch_id")):
                    errors.append(f"{prefix}: patch_id mismatch shard={patch_ids[local_idx]} manifest={row.get('patch_id')}")
                occ = unpack_bool_grid(arrays[factor_key(1, local_idx)], (patch_size, patch_size, patch_size)).astype(bool, copy=False)
                non_air = int(occ.sum())
                if row and non_air != int(row.get("non_air", -1)):
                    errors.append(f"{prefix}: f1 non_air mismatch bits={non_air} manifest={row.get('non_air')}")
                factor_counts: dict[str, int] = {}
                for factor in factors:
                    key = factor_key(factor, local_idx)
                    coarse_size = patch_size // factor
                    stored = unpack_bool_grid(arrays[key], (coarse_size, coarse_size, coarse_size)).astype(bool, copy=False)
                    recomputed = max_pool_downsample(occ, factor)
                    if not np.array_equal(stored, recomputed):
                        diff = int(np.logical_xor(stored, recomputed).sum())
                        errors.append(f"{prefix}: f{factor} downsample mismatch diff_voxels={diff}")
                    count = int(stored.sum())
                    factor_counts[f"non_air_f{factor}"] = count
                    if row and count != int(row.get(f"non_air_f{factor}", -1)):
                        errors.append(f"{prefix}: f{factor} count mismatch bits={count} manifest={row.get(f'non_air_f{factor}')}")
                fill = non_air / float(patch_size**3)
                f4_fill = factor_counts.get("non_air_f4", 0) / float((patch_size // 4) ** 3) if "non_air_f4" in factor_counts else 0.0
                metrics = connected_component_metrics(occ)
                rows.append(
                    {
                        "split": split,
                        "shard": rel,
                        "local_index": local_idx,
                        "patch_id": row.get("patch_id"),
                        "crop_kind": row.get("crop_kind"),
                        "labels": row.get("labels"),
                        "source_shape": row.get("source_shape"),
                        "non_air": non_air,
                        "fill_ratio": fill,
                        "f4_fill_ratio": f4_fill,
                        **factor_counts,
                        **metrics,
                    }
                )
                fill_values.append(fill)
                f4_fill_values.append(f4_fill)
                largest_ratios.append(float(metrics["largest_component_ratio"]))
                checked += 1
        finally:
            arrays.close()

    return {
        "split": split,
        "checked": checked,
        "error_count": len(errors),
        "errors": errors[:200],
        "fill_quantiles": quantiles(fill_values),
        "f4_fill_quantiles": quantiles(f4_fill_values),
        "largest_component_ratio_quantiles": quantiles(largest_ratios),
        "examples": rows[: int(args.examples)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit factorized occupancy shard/manifest/downsample alignment.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--factors", type=int, nargs="*", default=[2, 4, 8])
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--examples", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    reports = [audit_split(args, split.strip()) for split in args.splits.split(",") if split.strip()]
    report = {
        "factorized_dir": str(args.factorized_dir),
        "limit_per_all_splits": int(args.limit),
        "factors": [int(v) for v in args.factors],
        "splits": reports,
        "status": "passed" if all(int(row["error_count"]) == 0 for row in reports) else "failed",
        "total_errors": int(sum(int(row["error_count"]) for row in reports)),
    }
    out_path = args.output or (args.factorized_dir / "reports" / "alignment_audit.json")
    write_json(out_path, report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
