from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np

from .quality import bbox_dims, block_category_ratios, block_entropy, block_hash, max_component_ratio, occupancy_hash
from .schematic import is_air_state, parse_schematic_payload, sparse_non_air
from .tfexample import parse_example_bytes
from .tfrecord import iter_tfrecord


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def close(a: float | None, b: float | None, eps: float = 1e-6) -> bool:
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= eps


def validate_npz_row(output_dir: Path, row: Dict[str, Any], connectivity_limit: int) -> list[str]:
    errors: list[str] = []
    sample_path = row.get("sample_path")
    if not sample_path:
        return ["missing sample_path"]
    path = output_dir / sample_path
    if not path.exists():
        return [f"missing sample file: {sample_path}"]
    try:
        arrays = np.load(path, allow_pickle=False)
        shape = arrays["shape"].astype(np.int64)
        coords = arrays["coords"].astype(np.int64)
        block_ids = arrays["block_ids"].astype(np.int64)
        palette = [str(x) for x in arrays["palette"].tolist()]
    except Exception as exc:
        return [f"npz load failed: {type(exc).__name__}: {exc}"]

    if shape.shape != (3,):
        errors.append(f"shape array has wrong shape: {shape.shape}")
        return errors
    if coords.ndim != 2 or coords.shape[1] != 3:
        errors.append(f"coords has wrong shape: {coords.shape}")
    if block_ids.ndim != 1:
        errors.append(f"block_ids has wrong shape: {block_ids.shape}")
    if len(coords) != len(block_ids):
        errors.append(f"coords/block_ids length mismatch: {len(coords)} vs {len(block_ids)}")
    if row.get("shape") and list(map(int, row["shape"])) != shape.astype(int).tolist():
        errors.append(f"shape mismatch manifest={row.get('shape')} npz={shape.tolist()}")
    if row.get("non_air") != len(coords):
        errors.append(f"non_air mismatch manifest={row.get('non_air')} npz={len(coords)}")
    if row.get("palette_size") is not None and int(row["palette_size"]) != len(palette):
        errors.append(f"palette_size mismatch manifest={row.get('palette_size')} npz={len(palette)}")

    if len(coords):
        if (coords < 0).any():
            errors.append("coords contain negative values")
        if (coords[:, 0] >= shape[0]).any() or (coords[:, 1] >= shape[1]).any() or (coords[:, 2] >= shape[2]).any():
            errors.append("coords out of shape bounds")
    if len(block_ids):
        if (block_ids < 0).any() or (block_ids >= len(palette)).any():
            errors.append("block_ids out of palette bounds")
        air_refs = [idx for idx in set(block_ids.tolist()) if 0 <= idx < len(palette) and is_air_state(palette[idx])]
        if air_refs:
            errors.append(f"sparse sample contains air palette ids: {air_refs[:10]}")

    volume = int(shape[0] * shape[1] * shape[2])
    expected_air = 1.0 - (len(coords) / float(volume)) if volume else 1.0
    if row.get("air_ratio") is not None and not close(row["air_ratio"], expected_air):
        errors.append(f"air_ratio mismatch manifest={row.get('air_ratio')} recomputed={expected_air}")
    if len(coords):
        expected_bbox = list(bbox_dims(coords.astype(np.int32)))
        if row.get("bbox_shape") is not None and list(map(int, row["bbox_shape"])) != expected_bbox:
            errors.append(f"bbox_shape mismatch manifest={row.get('bbox_shape')} recomputed={expected_bbox}")
        bbox_volume = int(expected_bbox[0] * expected_bbox[1] * expected_bbox[2])
        expected_fill = len(coords) / float(max(1, bbox_volume))
        if row.get("bbox_fill_ratio") is not None and not close(row["bbox_fill_ratio"], expected_fill):
            errors.append(f"bbox_fill_ratio mismatch manifest={row.get('bbox_fill_ratio')} recomputed={expected_fill}")

    expected_entropy = block_entropy(block_ids.astype(np.int32))
    if row.get("block_entropy") is not None and not close(row["block_entropy"], expected_entropy):
        errors.append(f"block_entropy mismatch manifest={row.get('block_entropy')} recomputed={expected_entropy}")
    expected_occ = occupancy_hash(coords.astype(np.int32), shape.astype(np.int32))
    if row.get("occupancy_hash") != expected_occ:
        errors.append("occupancy_hash mismatch")
    expected_block = block_hash(coords.astype(np.int32), block_ids.astype(np.int32), shape.astype(np.int32), palette)
    if row.get("block_hash") != expected_block:
        errors.append("block_hash mismatch")

    if row.get("block_category_ratios") is not None:
        ratios = block_category_ratios(palette, block_ids.astype(np.int32))
        for key, value in row["block_category_ratios"].items():
            if not close(value, ratios.get(key)):
                errors.append(f"block_category_ratios[{key}] mismatch manifest={value} recomputed={ratios.get(key)}")

    manifest_component = row.get("max_component_ratio")
    if manifest_component is not None and len(coords) <= connectivity_limit:
        component = max_component_ratio(coords.astype(np.int32), shape.astype(np.int32), connectivity_limit)
        if not close(manifest_component, component):
            errors.append(f"max_component_ratio mismatch manifest={manifest_component} recomputed={component}")

    return errors


def reparse_samples(
    output_dir: Path,
    rows: list[Dict[str, Any]],
    raw_schematics_dir: Path,
    count: int,
    seed: int,
) -> tuple[int, list[str]]:
    if count <= 0 or not raw_schematics_dir:
        return 0, []
    rng = random.Random(seed)
    chosen = rows[:]
    rng.shuffle(chosen)
    chosen = chosen[: min(count, len(chosen))]
    targets: dict[str, dict[int, Dict[str, Any]]] = defaultdict(dict)
    for row in chosen:
        targets[row["source_shard"]][int(row["record_index"])] = row

    errors: list[str] = []
    checked = 0
    for shard, index_to_row in targets.items():
        shard_path = raw_schematics_dir / shard
        if not shard_path.exists():
            errors.append(f"missing raw shard: {shard}")
            continue
        remaining = set(index_to_row)
        for idx, payload in iter_tfrecord(shard_path):
            if idx not in remaining:
                continue
            row = index_to_row[idx]
            try:
                features = parse_example_bytes(payload)
                schematic_data = features["schematicData"][0]
                parsed = parse_schematic_payload(schematic_data, max_volume=int(row.get("volume", 0)) + 1)
                coords, block_ids = sparse_non_air(parsed)
                shape = [parsed.width, parsed.height, parsed.length]
                if shape != row.get("shape"):
                    errors.append(f"{row['sample_id']}: reparse shape mismatch {shape} vs {row.get('shape')}")
                if len(coords) != int(row.get("non_air", -1)):
                    errors.append(f"{row['sample_id']}: reparse non_air mismatch {len(coords)} vs {row.get('non_air')}")
                occ = occupancy_hash(coords, shape)
                if occ != row.get("occupancy_hash"):
                    errors.append(f"{row['sample_id']}: reparse occupancy_hash mismatch")
                bh = block_hash(coords, block_ids, shape, parsed.palette)
                if bh != row.get("block_hash"):
                    errors.append(f"{row['sample_id']}: reparse block_hash mismatch")
            except Exception as exc:
                errors.append(f"{row.get('sample_id')}: reparse failed {type(exc).__name__}: {exc}")
            checked += 1
            remaining.remove(idx)
            if not remaining:
                break
        for idx in remaining:
            errors.append(f"{index_to_row[idx].get('sample_id')}: raw record not found in {shard} index {idx}")
    return checked, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate canonical Minecraft preprocessing outputs.")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--raw-schematics-dir", type=Path)
    parser.add_argument("--reparse-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--connectivity-non-air-limit", type=int, default=200_000)
    args = parser.parse_args(argv)

    rows = list(read_jsonl(args.output_dir / "manifest.jsonl"))
    rejected = list(read_jsonl(args.output_dir / "rejected.jsonl"))
    counters = Counter()
    label_counts = Counter()
    format_counts = Counter()
    duplicate_occupancy = Counter()
    duplicate_blocks = Counter()
    errors: list[dict[str, Any]] = []

    for row in rows:
        counters["accepted"] += 1
        label_counts.update(row.get("labels", []))
        format_counts[row.get("source_format", "unknown")] += 1
        duplicate_occupancy[row.get("occupancy_hash")] += 1
        duplicate_blocks[row.get("block_hash")] += 1
        row_errors = validate_npz_row(args.output_dir, row, args.connectivity_non_air_limit)
        if row_errors:
            errors.append({"sample_id": row.get("sample_id"), "errors": row_errors, "url": row.get("url")})

    reject_reasons = Counter(row.get("reject_reason", "unknown") for row in rejected)
    checked, reparse_errors = reparse_samples(
        args.output_dir,
        rows,
        args.raw_schematics_dir,
        args.reparse_count,
        args.seed,
    )

    duplicate_occupancy_count = sum(1 for _, count in duplicate_occupancy.items() if count > 1)
    duplicate_block_count = sum(1 for _, count in duplicate_blocks.items() if count > 1)
    result = {
        "output_dir": str(args.output_dir),
        "accepted": len(rows),
        "rejected": len(rejected),
        "labels": dict(label_counts.most_common()),
        "source_formats": dict(format_counts.most_common()),
        "reject_reasons": dict(reject_reasons.most_common()),
        "npz_rows_checked": len(rows),
        "npz_error_count": len(errors),
        "npz_errors": errors[:50],
        "reparse_checked": checked,
        "reparse_error_count": len(reparse_errors),
        "reparse_errors": reparse_errors[:50],
        "duplicate_occupancy_hashes": duplicate_occupancy_count,
        "duplicate_block_hashes": duplicate_block_count,
        "status": "pass" if not errors and not reparse_errors else "fail",
    }
    reports = args.output_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
