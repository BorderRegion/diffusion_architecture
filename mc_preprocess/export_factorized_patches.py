from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .structure_metrics import component_metrics, structure_metrics


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def dump_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def quantiles(values: list[int], points: tuple[float, ...] = (0.0, 0.5, 0.9, 0.99, 1.0)) -> dict[str, int]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.int64)
    return {f"p{int(point * 100):02d}": int(np.quantile(arr, point, method="nearest")) for point in points}


def parse_factors(spec: str, patch_size: int) -> list[int]:
    factors: list[int] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        factor = int(item)
        if factor <= 1:
            raise ValueError(f"downsample factor must be >1: {factor}")
        if patch_size % factor != 0:
            raise ValueError(f"patch_size={patch_size} is not divisible by downsample factor {factor}")
        if factor not in factors:
            factors.append(factor)
    return factors


def parse_csv_set(spec: str) -> set[str]:
    return {item.strip() for item in spec.split(",") if item.strip()}


def patch_row_accepts_filter(
    row: dict[str, Any],
    crop_kinds: set[str] | None = None,
    include_labels: set[str] | None = None,
    exclude_labels: set[str] | None = None,
    min_fill: float = 0.0,
    max_fill: float = 1.0,
    max_source_dim: int = 0,
    min_source_y: int = 0,
    min_horizontal_dim: int = 0,
) -> bool:
    if crop_kinds and str(row.get("crop_kind") or "") not in crop_kinds:
        return False
    labels = {str(label) for label in (row.get("labels") or [])}
    if include_labels and not include_labels.issubset(labels):
        return False
    if exclude_labels and labels.intersection(exclude_labels):
        return False
    fill = float(row.get("fill_ratio") or 0.0)
    if fill < float(min_fill) or fill > float(max_fill):
        return False
    source_shape = row.get("source_shape") or []
    if source_shape and len(source_shape) >= 3:
        sx, sy, sz = [int(x) for x in source_shape[:3]]
        if max_source_dim > 0 and max(sx, sy, sz) > int(max_source_dim):
            return False
        if min_source_y > 0 and sy < int(min_source_y):
            return False
        if min_horizontal_dim > 0 and max(sx, sz) < int(min_horizontal_dim):
            return False
    return True


def load_material_mapping(export_dir: Path, vocab_dir: Path, material_vocab_size: int) -> tuple[np.ndarray, dict[str, Any]]:
    mapping_path = vocab_dir / f"block_id_to_vocab_{material_vocab_size}.npy"
    report_path = vocab_dir / f"vocab_{material_vocab_size}.json"
    if not mapping_path.exists() or not report_path.exists():
        raise FileNotFoundError(
            f"missing material vocab files under {vocab_dir}; expected {mapping_path.name} and {report_path.name}"
        )
    mapping = np.load(mapping_path, allow_pickle=False).astype(np.int32, copy=False)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    palette_size = int(json.loads((export_dir / "global_palette.json").read_text(encoding="utf-8"))["size"])
    if len(mapping) != palette_size:
        raise ValueError(f"material mapping length {len(mapping)} != global palette size {palette_size}")
    actual_vocab_size = int(report["actual_vocab_size"])
    if int(mapping.max(initial=0)) >= actual_vocab_size:
        raise ValueError("material mapping contains ids outside material vocab")
    return mapping, report


def pack_bool_grid(grid: np.ndarray) -> np.ndarray:
    return np.packbits(grid.reshape(-1).astype(np.uint8, copy=False), bitorder="little")


def dense_occupancy(coords: np.ndarray, patch_size: int) -> np.ndarray:
    occ = np.zeros((patch_size, patch_size, patch_size), dtype=bool)
    if len(coords):
        occ[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    return occ


def surface_mask(occ: np.ndarray) -> np.ndarray:
    if not occ.any():
        return occ.copy()
    interior = occ.copy()
    for axis in range(3):
        before = np.zeros_like(occ)
        after = np.zeros_like(occ)
        before_slice_dst = [slice(None)] * 3
        before_slice_src = [slice(None)] * 3
        before_slice_dst[axis] = slice(1, None)
        before_slice_src[axis] = slice(None, -1)
        before[tuple(before_slice_dst)] = occ[tuple(before_slice_src)]
        after_slice_dst = [slice(None)] * 3
        after_slice_src = [slice(None)] * 3
        after_slice_dst[axis] = slice(None, -1)
        after_slice_src[axis] = slice(1, None)
        after[tuple(after_slice_dst)] = occ[tuple(after_slice_src)]
        interior &= before & after
    return occ & ~interior


def downsample_any(occ: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return occ
    size = occ.shape[0]
    out_size = size // factor
    reshaped = occ.reshape(out_size, factor, out_size, factor, out_size, factor)
    return reshaped.any(axis=(1, 3, 5))


def process_shard_task(task: dict[str, Any]) -> dict[str, Any]:
    export_dir = Path(task["export_dir"])
    output_dir = Path(task["output_dir"])
    shard_row = task["shard_row"]
    rows = task["rows"]
    source_indices = [int(v) for v in task["source_indices"]]
    patch_size = int(task["patch_size"])
    factors = [int(v) for v in task["downsample_factors"]]
    material_mapping = np.load(task["material_mapping_path"], allow_pickle=False).astype(np.int32, copy=False)
    material_vocab_size = int(task["material_vocab_size_actual"])

    rel = shard_row["shard"]
    arrays = np.load(export_dir / rel, allow_pickle=False)
    out_payload: dict[str, Any] = {}
    source_patch_ids = [str(x) for x in arrays["patch_ids"].tolist()]
    if len(source_indices) != len(rows):
        raise ValueError(f"{rel}: source index count {len(source_indices)} != manifest rows {len(rows)}")
    for source_idx in source_indices:
        if source_idx < 0 or source_idx >= len(source_patch_ids):
            raise ValueError(f"{rel}: source index {source_idx} outside shard patch count {len(source_patch_ids)}")
    out_payload["patch_ids"] = np.asarray([source_patch_ids[idx] for idx in source_indices], dtype=str)
    source_non_air = arrays["non_air"].astype(np.int32, copy=False)
    out_payload["non_air"] = source_non_air[source_indices]

    manifest_rows: list[dict[str, Any]] = []
    non_air_values: list[int] = []
    surface_values: list[int] = []
    material_unique_values: list[int] = []
    downsample_values: dict[int, list[int]] = {factor: [] for factor in factors}
    material_counts = np.zeros(material_vocab_size, dtype=np.int64)

    for out_idx, (source_idx, row) in enumerate(zip(source_indices, rows)):
        coords = arrays[f"coords_{source_idx}"].astype(np.int16, copy=False)
        block_ids = arrays[f"block_ids_{source_idx}"].astype(np.int64, copy=False)
        material_ids = material_mapping[block_ids].astype(np.int16, copy=False)
        if int(material_ids.max(initial=0)) >= material_vocab_size:
            raise ValueError(f"{rel}:{source_idx}: material id outside vocab")
        occ = dense_occupancy(coords.astype(np.int64, copy=False), patch_size)
        surf = surface_mask(occ)

        out_payload[f"coords_{out_idx}"] = coords
        out_payload[f"material_ids_{out_idx}"] = material_ids
        out_payload[f"occupancy_bits_{out_idx}"] = pack_bool_grid(occ)
        out_payload[f"surface_bits_{out_idx}"] = pack_bool_grid(surf)

        non_air = int(len(coords))
        surface_count = int(surf.sum())
        unique_count = int(len(np.unique(material_ids))) if len(material_ids) else 0
        if len(material_ids):
            material_counts += np.bincount(material_ids.astype(np.int64, copy=False), minlength=material_vocab_size)

        downsample_counts: dict[str, int] = {}
        for factor in factors:
            coarse = downsample_any(occ, factor)
            key = f"occupancy_f{factor}_bits_{out_idx}"
            out_payload[key] = pack_bool_grid(coarse)
            coarse_count = int(coarse.sum())
            downsample_counts[f"non_air_f{factor}"] = coarse_count
            downsample_values[factor].append(coarse_count)

        manifest_row = dict(row)
        manifest_row["factorized_shard"] = rel
        manifest_row["factorized_local_index"] = out_idx
        manifest_row["source_shard_local_index"] = source_idx
        manifest_row["surface_non_air"] = surface_count
        manifest_row["surface_ratio_of_non_air"] = surface_count / float(max(1, non_air))
        manifest_row["material_unique"] = unique_count
        manifest_row.update(component_metrics(occ))
        manifest_row.update(structure_metrics(occ))
        manifest_row.update(downsample_counts)
        manifest_rows.append(manifest_row)

        non_air_values.append(non_air)
        surface_values.append(surface_count)
        material_unique_values.append(unique_count)

    out_path = output_dir / rel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out_payload)
    return {
        "split": shard_row.get("split"),
        "shard": rel,
        "patches": len(rows),
        "manifest_rows": manifest_rows,
        "stats": {
            "non_air": non_air_values,
            "surface_non_air": surface_values,
            "material_unique": material_unique_values,
            "downsample": downsample_values,
        },
        "material_counts": material_counts,
    }


def group_manifest_by_split(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = {"train": [], "val": [], "test": []}
    for row in rows:
        split = str(row.get("split"))
        if split not in grouped:
            raise ValueError(f"unexpected split in patch manifest: {split!r}")
        grouped[split].append(row)
    return grouped


def text_blob(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("title", "subtitle", "description", "url", "source_dataset"):
        value = row.get(key)
        if isinstance(value, str):
            parts.append(value)
    tags = row.get("tags")
    if isinstance(tags, list):
        parts.extend(str(item) for item in tags)
    elif isinstance(tags, str):
        parts.append(tags)
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export factorized occupancy/surface/material shards from patch exports.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--vocab-dir", type=Path, help="Defaults to EXPORT_DIR/train_vocab.")
    parser.add_argument("--material-vocab-size", type=int, default=512)
    parser.add_argument("--downsample-factors", default="2,4")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--crop-kinds", default="")
    parser.add_argument("--include-labels", default="")
    parser.add_argument("--exclude-labels", default="")
    parser.add_argument("--min-fill", type=float, default=0.0)
    parser.add_argument("--max-fill", type=float, default=1.0)
    parser.add_argument("--max-source-dim", type=int, default=0)
    parser.add_argument("--min-source-y", type=int, default=0)
    parser.add_argument("--min-horizontal-dim", type=int, default=0)
    parser.add_argument("--exclude-text-regex", action="append", default=[])
    args = parser.parse_args(argv)

    export_dir = args.export_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    source_summary = json.loads((export_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    patch_size = int(source_summary["patch_size"])
    factors = parse_factors(args.downsample_factors, patch_size)
    vocab_dir = args.vocab_dir or (export_dir / "train_vocab")
    material_mapping, material_report = load_material_mapping(export_dir, vocab_dir, int(args.material_vocab_size))
    actual_material_vocab_size = int(material_report["actual_vocab_size"])
    mapping_path = output_dir / f"block_id_to_material_vocab_{args.material_vocab_size}.npy"
    np.save(mapping_path, material_mapping)
    write_json(output_dir / f"material_vocab_{args.material_vocab_size}.json", material_report)

    crop_kind_set = parse_csv_set(args.crop_kinds)
    include_label_set = parse_csv_set(args.include_labels)
    exclude_label_set = parse_csv_set(args.exclude_labels)
    exclude_text_patterns = [re.compile(value, re.I) for value in args.exclude_text_regex]
    reject_counts: Counter[str] = Counter()
    patch_rows = list(read_jsonl(export_dir / "patch_manifest.jsonl"))
    rows_by_split = group_manifest_by_split(patch_rows)
    shard_rows = list(read_jsonl(export_dir / "shard_manifest.jsonl"))
    tasks: list[dict[str, Any]] = []
    for shard_row in shard_rows:
        split = str(shard_row["split"])
        source_start = int(shard_row["start"])
        source_end = int(shard_row["end"])
        rows = []
        source_indices = []
        for source_global_idx, row in enumerate(rows_by_split[split][source_start:source_end], start=source_start):
            if exclude_text_patterns and any(pattern.search(text_blob(row)) for pattern in exclude_text_patterns):
                reject_counts["exclude_text"] += 1
                continue
            if not patch_row_accepts_filter(
                row,
                crop_kinds=crop_kind_set,
                include_labels=include_label_set,
                exclude_labels=exclude_label_set,
                min_fill=args.min_fill,
                max_fill=args.max_fill,
                max_source_dim=args.max_source_dim,
                min_source_y=args.min_source_y,
                min_horizontal_dim=args.min_horizontal_dim,
            ):
                reject_counts["filter"] += 1
                continue
            rows.append(row)
            source_indices.append(source_global_idx - source_start)
        if not rows:
            continue
        tasks.append(
            {
                "export_dir": str(export_dir),
                "output_dir": str(output_dir),
                "shard_row": shard_row,
                "rows": rows,
                "source_indices": source_indices,
                "patch_size": patch_size,
                "downsample_factors": factors,
                "material_mapping_path": str(mapping_path),
                "material_vocab_size_actual": actual_material_vocab_size,
            }
        )

    worker_count = max(1, int(args.workers))
    if worker_count <= 1:
        results = [process_shard_task(task) for task in tasks]
    else:
        with mp.Pool(processes=worker_count) as pool:
            results = list(pool.imap_unordered(process_shard_task, tasks, chunksize=1))

    results.sort(key=lambda r: (str(r["split"]), str(r["shard"])))
    shard_manifest = []
    split_offsets: Counter[str] = Counter()
    for result in results:
        split = str(result["split"])
        start = int(split_offsets[split])
        end = start + int(result["patches"])
        split_offsets[split] = end
        shard_manifest.append(
            {
                "split": split,
                "shard": result["shard"],
                "patches": result["patches"],
                "start": start,
                "end": end,
            }
        )
    dump_jsonl(output_dir / "shard_manifest.jsonl", shard_manifest)

    manifest_rows = []
    non_air_values: list[int] = []
    surface_values: list[int] = []
    material_unique_values: list[int] = []
    downsample_values: dict[int, list[int]] = {factor: [] for factor in factors}
    material_counts = np.zeros(actual_material_vocab_size, dtype=np.int64)
    split_counts: Counter[str] = Counter()
    for result in results:
        manifest_rows.extend(result["manifest_rows"])
        split_counts[str(result["split"])] += int(result["patches"])
        stats = result["stats"]
        non_air_values.extend(stats["non_air"])
        surface_values.extend(stats["surface_non_air"])
        material_unique_values.extend(stats["material_unique"])
        for factor in factors:
            downsample_values[factor].extend(stats["downsample"][factor])
        material_counts += result["material_counts"]

    dump_jsonl(output_dir / "patch_manifest.jsonl", manifest_rows)
    np.save(output_dir / "material_vocab_counts.npy", material_counts)
    top_material = [
        {"material_id": int(idx), "count": int(count)}
        for idx, count in sorted(enumerate(material_counts.tolist()), key=lambda item: item[1], reverse=True)[:100]
        if count > 0
    ]
    summary = {
        "source_export_dir": str(export_dir),
        "patch_size": patch_size,
        "patches": len(manifest_rows),
        "splits": {split: int(split_counts[split]) for split in ("train", "val", "test")},
        "shards": len(shard_manifest),
        "workers": worker_count,
        "filter_args": {
            "crop_kinds": args.crop_kinds,
            "exclude_labels": args.exclude_labels,
            "include_labels": args.include_labels,
            "max_fill": float(args.max_fill),
            "max_source_dim": int(args.max_source_dim),
            "min_fill": float(args.min_fill),
            "min_horizontal_dim": int(args.min_horizontal_dim),
            "min_source_y": int(args.min_source_y),
            "exclude_text_regex": list(args.exclude_text_regex),
        },
        "input_patches": len(patch_rows),
        "filter_rejects": dict(reject_counts),
        "material_vocab_requested": int(args.material_vocab_size),
        "material_vocab_actual": actual_material_vocab_size,
        "downsample_factors": factors,
        "format": {
            "coords_i": "int16 occupied coordinates [N,3]",
            "material_ids_i": "int16 material vocab ids aligned to coords_i",
            "occupancy_bits_i": "np.packbits little-endian dense occupancy",
            "surface_bits_i": "np.packbits little-endian occupied surface mask",
            "occupancy_fK_bits_i": "np.packbits little-endian max-pooled occupancy at patch_size/K",
        },
        "non_air_quantiles": quantiles(non_air_values),
        "surface_non_air_quantiles": quantiles(surface_values),
        "material_unique_quantiles": quantiles(material_unique_values),
        "downsample_non_air_quantiles": {f"f{factor}": quantiles(values) for factor, values in downsample_values.items()},
        "top_material_ids": top_material,
    }
    write_json(reports_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
