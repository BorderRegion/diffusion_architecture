from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def quantiles(values: list[int], points: tuple[float, ...] = (0.0, 0.5, 0.9, 0.99, 1.0)) -> Dict[str, int]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.int64)
    result: Dict[str, int] = {}
    for point in points:
        key = f"p{int(point * 100):02d}"
        result[key] = int(np.quantile(arr, point, method="nearest"))
    return result


def bounded_error(errors: list[str], message: str, limit: int) -> None:
    if len(errors) < limit:
        errors.append(message)


def validate_shard_task(task: Dict[str, Any]) -> Dict[str, Any]:
    base = Path(task["base"])
    shard_row = task["shard_row"]
    patch_size = int(task["patch_size"])
    palette_size = int(task["palette_size"])
    expected_patch_ids = task["expected_patch_ids"]
    expected_non_air = task["expected_non_air"]
    duplicate_coord_check = bool(task["duplicate_coord_check"])
    error_limit = int(task["error_limit"])
    rel = shard_row["shard"]
    errors: list[str] = []
    path = base / rel
    non_air_values: list[int] = []
    coord_rows_total = 0
    patch_count = 0

    try:
        arrays = np.load(path, allow_pickle=False)
    except Exception as exc:
        return {
            "shard": rel,
            "split": shard_row.get("split"),
            "patches": 0,
            "coord_rows": 0,
            "non_air_values": [],
            "errors": [f"load failed: {type(exc).__name__}: {exc}"],
        }

    if "patch_ids" not in arrays.files:
        bounded_error(errors, "missing patch_ids array", error_limit)
        patch_ids: list[str] = []
    else:
        patch_ids = [str(x) for x in arrays["patch_ids"].tolist()]
    if "non_air" not in arrays.files:
        bounded_error(errors, "missing non_air array", error_limit)
        non_air = np.asarray([], dtype=np.int64)
    else:
        non_air = arrays["non_air"].astype(np.int64, copy=False)

    patch_count = len(patch_ids)
    expected_count = int(shard_row["patches"])
    if patch_count != expected_count:
        bounded_error(errors, f"patch count mismatch shard_manifest={expected_count} npz={patch_count}", error_limit)
    if len(non_air) != patch_count:
        bounded_error(errors, f"non_air length mismatch non_air={len(non_air)} patch_ids={patch_count}", error_limit)
    if expected_patch_ids and patch_ids != expected_patch_ids:
        bounded_error(errors, "patch_ids differ from split-local patch_manifest order", error_limit)
    if expected_non_air and len(expected_non_air) == len(non_air):
        mismatch = np.flatnonzero(non_air != np.asarray(expected_non_air, dtype=np.int64))
        if len(mismatch):
            bounded_error(errors, f"non_air differs from patch_manifest at local index {int(mismatch[0])}", error_limit)

    for idx, patch_id in enumerate(patch_ids):
        if len(errors) >= error_limit:
            break
        coords_key = f"coords_{idx}"
        block_ids_key = f"block_ids_{idx}"
        if coords_key not in arrays.files:
            bounded_error(errors, f"{patch_id}: missing {coords_key}", error_limit)
            continue
        if block_ids_key not in arrays.files:
            bounded_error(errors, f"{patch_id}: missing {block_ids_key}", error_limit)
            continue
        coords = arrays[coords_key]
        block_ids = arrays[block_ids_key]
        expected_len = int(non_air[idx]) if idx < len(non_air) else len(coords)
        if coords.ndim != 2 or coords.shape[1] != 3:
            bounded_error(errors, f"{patch_id}: coords shape invalid {coords.shape}", error_limit)
            continue
        if block_ids.ndim != 1:
            bounded_error(errors, f"{patch_id}: block_ids shape invalid {block_ids.shape}", error_limit)
            continue
        if len(coords) != len(block_ids):
            bounded_error(errors, f"{patch_id}: coords/block_ids length mismatch {len(coords)} vs {len(block_ids)}", error_limit)
        if len(coords) != expected_len:
            bounded_error(errors, f"{patch_id}: non_air mismatch header={expected_len} coords={len(coords)}", error_limit)
        if len(coords):
            if (coords < 0).any() or (coords >= patch_size).any():
                bounded_error(errors, f"{patch_id}: coords out of [0,{patch_size}) bounds", error_limit)
            if (block_ids < 0).any() or (block_ids >= palette_size).any():
                bounded_error(errors, f"{patch_id}: block_ids out of palette bounds size={palette_size}", error_limit)
            if duplicate_coord_check:
                flat = (
                    coords[:, 0].astype(np.int64) * patch_size * patch_size
                    + coords[:, 1].astype(np.int64) * patch_size
                    + coords[:, 2].astype(np.int64)
                )
                if len(np.unique(flat)) != len(flat):
                    bounded_error(errors, f"{patch_id}: duplicate voxel coordinates", error_limit)
        non_air_values.append(int(len(coords)))
        coord_rows_total += int(len(coords))

    return {
        "shard": rel,
        "split": shard_row.get("split"),
        "patches": patch_count,
        "coord_rows": coord_rows_total,
        "non_air_values": non_air_values,
        "errors": errors,
    }


def validate_manifest_rows(rows: list[Dict[str, Any]], patch_size: int) -> tuple[Dict[str, Any], list[str]]:
    errors: list[str] = []
    split_counts = Counter()
    crop_counts = Counter()
    label_counts = Counter()
    source_ids = set()
    source_splits: dict[str, set[str]] = defaultdict(set)
    split_key_splits: dict[str, set[str]] = defaultdict(set)
    patch_ids = Counter()
    block_hashes = Counter()
    occupancy_hashes = Counter()
    non_air_values: list[int] = []

    for idx, row in enumerate(rows):
        prefix = row.get("patch_id", f"row_{idx}")
        split = row.get("split")
        if split not in {"train", "val", "test"}:
            errors.append(f"{prefix}: invalid split {split!r}")
            split = "invalid"
        split_counts[split] += 1
        patch_ids[row.get("patch_id")] += 1
        block_hashes[row.get("block_hash")] += 1
        occupancy_hashes[row.get("occupancy_hash")] += 1
        crop_counts[row.get("crop_kind", "unknown")] += 1
        label_counts.update(row.get("labels", []))
        source_id = str(row.get("sample_id", ""))
        source_ids.add(source_id)
        source_splits[source_id].add(split)
        split_key_splits[str(row.get("split_key", ""))].add(split)
        non_air = int(row.get("non_air", -1))
        non_air_values.append(non_air)
        if int(row.get("patch_size", -1)) != patch_size:
            errors.append(f"{prefix}: patch_size mismatch {row.get('patch_size')} vs {patch_size}")
        if non_air < 0:
            errors.append(f"{prefix}: negative/missing non_air")
        expected_fill = non_air / float(patch_size**3)
        if abs(float(row.get("fill_ratio", -1.0)) - expected_fill) > 1e-9:
            errors.append(f"{prefix}: fill_ratio mismatch")
        origin = row.get("origin")
        if not isinstance(origin, list) or len(origin) != 3:
            errors.append(f"{prefix}: invalid origin {origin!r}")
        elif any(int(x) < 0 for x in origin):
            errors.append(f"{prefix}: negative origin {origin!r}")

    leaky_sources = [key for key, splits in source_splits.items() if len(splits) > 1]
    leaky_split_keys = [key for key, splits in split_key_splits.items() if len(splits) > 1]
    duplicate_patch_ids = sum(1 for count in patch_ids.values() if count > 1)
    duplicate_block_hashes = sum(1 for count in block_hashes.values() if count > 1)
    duplicate_occupancy_hashes = sum(1 for count in occupancy_hashes.values() if count > 1)

    stats = {
        "patches": len(rows),
        "source_count": len(source_ids),
        "splits": dict(split_counts),
        "crop_kinds": dict(crop_counts.most_common()),
        "labels": dict(label_counts.most_common()),
        "non_air_quantiles": quantiles(non_air_values),
        "duplicate_patch_ids": duplicate_patch_ids,
        "duplicate_block_hashes": duplicate_block_hashes,
        "duplicate_occupancy_hashes": duplicate_occupancy_hashes,
        "leaky_source_count": len(leaky_sources),
        "leaky_split_key_count": len(leaky_split_keys),
        "leaky_sources_sample": leaky_sources[:20],
        "leaky_split_keys_sample": leaky_split_keys[:20],
    }
    return stats, errors


def nonzero_counts(mapping: Dict[str, Any]) -> dict[str, int]:
    return {str(key): int(value) for key, value in mapping.items() if int(value) != 0}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate fixed-size Minecraft patch export shards.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--skip-duplicate-coord-check", action="store_true")
    parser.add_argument("--error-limit-per-shard", type=int, default=25)
    parser.add_argument("--manifest-sample", type=int, default=200)
    args = parser.parse_args(argv)

    export_dir = args.export_dir
    summary = json.loads((export_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    palette_payload = json.loads((export_dir / "global_palette.json").read_text(encoding="utf-8"))
    palette = palette_payload["palette"]
    patch_rows = list(read_jsonl(export_dir / "patch_manifest.jsonl"))
    shard_rows = list(read_jsonl(export_dir / "shard_manifest.jsonl"))
    patch_size = int(summary["patch_size"])
    palette_size = len(palette)

    errors: list[str] = []
    if int(palette_payload.get("size", -1)) != palette_size:
        errors.append("global_palette size field does not match palette length")
    indices = sorted(int(v) for v in palette.values())
    if indices != list(range(palette_size)):
        errors.append("global_palette indices are not contiguous from zero")
    if palette.get("minecraft:air") != 0:
        errors.append("global_palette does not map minecraft:air to 0")

    manifest_stats, manifest_errors = validate_manifest_rows(patch_rows, patch_size)
    errors.extend(manifest_errors[:200])
    if len(manifest_errors) > 200:
        errors.append(f"manifest error list truncated: {len(manifest_errors)} total")

    if len(patch_rows) != int(summary["patches"]):
        errors.append(f"patch_manifest row count mismatch summary={summary['patches']} rows={len(patch_rows)}")
    if len(shard_rows) != int(summary["shards"]):
        errors.append(f"shard_manifest row count mismatch summary={summary['shards']} rows={len(shard_rows)}")
    if nonzero_counts(manifest_stats["splits"]) != nonzero_counts(summary["splits"]):
        errors.append(f"split counts mismatch summary={summary['splits']} manifest={manifest_stats['splits']}")
    if int(summary["patches_before_dedupe"]) != int(summary["patches"]) + int(summary["duplicate_patches"]):
        errors.append("patches_before_dedupe != patches + duplicate_patches")

    expected_by_split: dict[str, list[Dict[str, Any]]] = defaultdict(list)
    for row in patch_rows:
        expected_by_split[row["split"]].append(row)

    tasks = []
    shard_patch_total = 0
    for shard_row in shard_rows:
        split = shard_row["split"]
        start = int(shard_row["start"])
        end = int(shard_row["end"])
        expected = expected_by_split[split][start:end]
        if len(expected) != int(shard_row["patches"]):
            errors.append(f"{shard_row['shard']}: split-local start/end does not match manifest rows")
        shard_patch_total += int(shard_row["patches"])
        tasks.append(
            {
                "base": str(export_dir),
                "shard_row": shard_row,
                "patch_size": patch_size,
                "palette_size": palette_size,
                "expected_patch_ids": [row["patch_id"] for row in expected],
                "expected_non_air": [int(row["non_air"]) for row in expected],
                "duplicate_coord_check": not args.skip_duplicate_coord_check,
                "error_limit": args.error_limit_per_shard,
            }
        )
    if shard_patch_total != int(summary["patches"]):
        errors.append(f"shard patch total mismatch summary={summary['patches']} shard_manifest={shard_patch_total}")

    workers = max(1, int(args.workers))
    if workers == 1:
        shard_results = [validate_shard_task(task) for task in tasks]
    else:
        with mp.Pool(processes=workers) as pool:
            shard_results = list(pool.imap_unordered(validate_shard_task, tasks, chunksize=1))

    shard_errors = []
    shard_split_counts = Counter()
    shard_non_air_values: list[int] = []
    coord_rows_total = 0
    for result in shard_results:
        shard_split_counts[result.get("split")] += int(result.get("patches", 0))
        coord_rows_total += int(result.get("coord_rows", 0))
        shard_non_air_values.extend(int(v) for v in result.get("non_air_values", []))
        for error in result.get("errors", []):
            shard_errors.append(f"{result.get('shard')}: {error}")

    errors.extend(shard_errors[:300])
    if len(shard_errors) > 300:
        errors.append(f"shard error list truncated: {len(shard_errors)} total")
    if nonzero_counts(shard_split_counts) != nonzero_counts(summary["splits"]):
        errors.append(f"shard split counts mismatch summary={summary['splits']} shards={dict(shard_split_counts)}")
    if len(shard_non_air_values) != int(summary["patches"]):
        errors.append(f"validated patch count mismatch summary={summary['patches']} shards={len(shard_non_air_values)}")

    result = {
        "export_dir": str(export_dir),
        "status": "passed" if not errors else "failed",
        "workers": workers,
        "summary_patch_size": patch_size,
        "summary_patches": int(summary["patches"]),
        "summary_shards": int(summary["shards"]),
        "palette_size": palette_size,
        "manifest": manifest_stats,
        "shards": {
            "patches": int(sum(shard_split_counts.values())),
            "splits": dict(shard_split_counts),
            "coord_rows_total": int(coord_rows_total),
            "non_air_quantiles": quantiles(shard_non_air_values),
            "shard_errors": len(shard_errors),
        },
        "error_count": len(errors),
        "errors": errors,
    }
    write_json(export_dir / "reports" / "export_validation.json", result)
    sample_path = export_dir / "reports" / "manifest_sample.jsonl"
    with open(sample_path, "w", encoding="utf-8") as fh:
        for row in patch_rows[: max(0, args.manifest_sample)]:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
