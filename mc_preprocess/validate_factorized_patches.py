from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def unpack_bool_grid(bits: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    size = int(np.prod(shape))
    flat = np.unpackbits(bits.astype(np.uint8, copy=False), bitorder="little")[:size]
    return flat.astype(bool, copy=False).reshape(shape)


def validate_shard_task(task: dict[str, Any]) -> dict[str, Any]:
    factorized_dir = Path(task["factorized_dir"])
    shard_row = task["shard_row"]
    rows = task["rows"]
    patch_size = int(task["patch_size"])
    material_vocab_actual = int(task["material_vocab_actual"])
    factors = [int(v) for v in task["downsample_factors"]]
    error_limit = int(task["error_limit"])
    errors: list[str] = []
    rel = shard_row["shard"]

    try:
        arrays = np.load(factorized_dir / rel, allow_pickle=False)
    except Exception as exc:
        return {"shard": rel, "patches": 0, "errors": [f"load failed: {type(exc).__name__}: {exc}"]}

    patch_ids = [str(x) for x in arrays["patch_ids"].tolist()] if "patch_ids" in arrays.files else []
    if len(patch_ids) != int(shard_row["patches"]):
        errors.append(f"patch_ids length mismatch {len(patch_ids)} vs {shard_row['patches']}")
    if len(rows) != int(shard_row["patches"]):
        errors.append(f"manifest slice length mismatch {len(rows)} vs {shard_row['patches']}")

    non_air_values: list[int] = []
    surface_values: list[int] = []
    material_unique_values: list[int] = []
    downsample_values: dict[int, list[int]] = {factor: [] for factor in factors}

    for idx, row in enumerate(rows):
        if len(errors) >= error_limit:
            break
        prefix = f"{rel}:{idx}"
        expected_patch_id = str(row.get("patch_id"))
        if idx < len(patch_ids) and patch_ids[idx] != expected_patch_id:
            errors.append(f"{prefix}: patch id mismatch {patch_ids[idx]} vs {expected_patch_id}")
        coords_key = f"coords_{idx}"
        material_key = f"material_ids_{idx}"
        occ_key = f"occupancy_bits_{idx}"
        surf_key = f"surface_bits_{idx}"
        for key in (coords_key, material_key, occ_key, surf_key):
            if key not in arrays.files:
                errors.append(f"{prefix}: missing {key}")
                continue
        if len(errors) >= error_limit:
            break
        coords = arrays[coords_key].astype(np.int64, copy=False)
        materials = arrays[material_key].astype(np.int64, copy=False)
        if coords.ndim != 2 or coords.shape[1] != 3:
            errors.append(f"{prefix}: coords shape invalid {coords.shape}")
            continue
        if len(coords) != len(materials):
            errors.append(f"{prefix}: coords/material length mismatch {len(coords)} vs {len(materials)}")
            continue
        if len(coords) != int(row.get("non_air", -1)):
            errors.append(f"{prefix}: non_air mismatch row={row.get('non_air')} coords={len(coords)}")
        if len(coords) and ((coords < 0).any() or (coords >= patch_size).any()):
            errors.append(f"{prefix}: coords out of bounds")
        if len(materials) and (materials.min(initial=0) < 0 or materials.max(initial=0) >= material_vocab_actual):
            errors.append(f"{prefix}: material ids out of bounds")

        occ = unpack_bool_grid(arrays[occ_key], (patch_size, patch_size, patch_size))
        surf = unpack_bool_grid(arrays[surf_key], (patch_size, patch_size, patch_size))
        if int(occ.sum()) != len(coords):
            errors.append(f"{prefix}: occupancy count mismatch {int(occ.sum())} vs {len(coords)}")
        if len(coords) and not occ[coords[:, 0], coords[:, 1], coords[:, 2]].all():
            errors.append(f"{prefix}: occupancy bits missing occupied coords")
        surface_count = int(surf.sum())
        if surface_count != int(row.get("surface_non_air", -1)):
            errors.append(f"{prefix}: surface count mismatch row={row.get('surface_non_air')} bits={surface_count}")
        if (surf & ~occ).any():
            errors.append(f"{prefix}: surface has voxels outside occupancy")
        non_air_values.append(len(coords))
        surface_values.append(surface_count)
        material_unique_values.append(int(len(np.unique(materials))) if len(materials) else 0)

        for factor in factors:
            key = f"occupancy_f{factor}_bits_{idx}"
            if key not in arrays.files:
                errors.append(f"{prefix}: missing {key}")
                continue
            coarse_size = patch_size // factor
            coarse = unpack_bool_grid(arrays[key], (coarse_size, coarse_size, coarse_size))
            count = int(coarse.sum())
            downsample_values[factor].append(count)
            if count != int(row.get(f"non_air_f{factor}", -1)):
                errors.append(f"{prefix}: f{factor} count mismatch row={row.get(f'non_air_f{factor}')} bits={count}")
    return {
        "shard": rel,
        "patches": int(shard_row["patches"]),
        "non_air": non_air_values,
        "surface_non_air": surface_values,
        "material_unique": material_unique_values,
        "downsample": downsample_values,
        "errors": errors[:error_limit],
    }


def quantiles(values: list[int], points: tuple[float, ...] = (0.0, 0.5, 0.9, 0.99, 1.0)) -> dict[str, int]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.int64)
    return {f"p{int(point * 100):02d}": int(np.quantile(arr, point, method="nearest")) for point in points}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate factorized occupancy/surface/material patch shards.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--error-limit-per-shard", type=int, default=25)
    args = parser.parse_args(argv)

    summary = json.loads((args.factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    patch_size = int(summary["patch_size"])
    material_vocab_actual = int(summary["material_vocab_actual"])
    factors = [int(v) for v in summary.get("downsample_factors", [])]
    patch_rows = list(read_jsonl(args.factorized_dir / "patch_manifest.jsonl"))
    shard_rows = list(read_jsonl(args.factorized_dir / "shard_manifest.jsonl"))
    rows_by_split = {"train": [], "val": [], "test": []}
    for row in patch_rows:
        rows_by_split[str(row["split"])].append(row)
    tasks = []
    for shard_row in shard_rows:
        split = str(shard_row["split"])
        rows = rows_by_split[split][int(shard_row["start"]) : int(shard_row["end"])]
        tasks.append(
            {
                "factorized_dir": str(args.factorized_dir),
                "shard_row": shard_row,
                "rows": rows,
                "patch_size": patch_size,
                "material_vocab_actual": material_vocab_actual,
                "downsample_factors": factors,
                "error_limit": int(args.error_limit_per_shard),
            }
        )

    workers = max(1, int(args.workers))
    if workers <= 1:
        results = [validate_shard_task(task) for task in tasks]
    else:
        with mp.Pool(processes=workers) as pool:
            results = list(pool.imap_unordered(validate_shard_task, tasks, chunksize=1))

    errors: list[str] = []
    non_air: list[int] = []
    surface: list[int] = []
    material_unique: list[int] = []
    downsample_values: dict[int, list[int]] = {factor: [] for factor in factors}
    split_counts = Counter()
    for result, shard_row in zip(sorted(results, key=lambda r: r["shard"]), sorted(shard_rows, key=lambda r: r["shard"])):
        split_counts[str(shard_row.get("split"))] += int(result["patches"])
        errors.extend(f"{result['shard']}: {err}" for err in result["errors"])
        non_air.extend(result["non_air"])
        surface.extend(result["surface_non_air"])
        material_unique.extend(result["material_unique"])
        for factor in factors:
            downsample_values[factor].extend(result["downsample"][factor])
    report = {
        "factorized_dir": str(args.factorized_dir),
        "status": "passed" if not errors else "failed",
        "error_count": len(errors),
        "errors": errors[:200],
        "patches": len(patch_rows),
        "shards": len(shard_rows),
        "splits": {split: int(split_counts[split]) for split in ("train", "val", "test")},
        "patch_size": patch_size,
        "material_vocab_actual": material_vocab_actual,
        "downsample_factors": factors,
        "non_air_quantiles": quantiles(non_air),
        "surface_non_air_quantiles": quantiles(surface),
        "material_unique_quantiles": quantiles(material_unique),
        "downsample_non_air_quantiles": {f"f{factor}": quantiles(values) for factor, values in downsample_values.items()},
        "workers": workers,
    }
    write_json(args.factorized_dir / "reports" / "validation.json", report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
