from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .export_patches import StreamingShardWriter, dump_jsonl, patch_hash, patch_occupancy_hash, read_jsonl


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def quantiles(values: list[int], points: tuple[float, ...] = (0.0, 0.1, 0.5, 0.9, 0.99, 1.0)) -> dict[str, int]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.int64)
    return {f"p{int(point * 100):02d}": int(np.quantile(arr, point, method="nearest")) for point in points}


def rows_by_split(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        split = str(row.get("split"))
        if split not in grouped:
            raise ValueError(f"unexpected split in patch_manifest: {split!r}")
        grouped[split].append(row)
    return grouped


def text_blob(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("title", "subtitle", "description", "url", "source_url", "source_page", "source_member"):
        value = row.get(key)
        if isinstance(value, str):
            parts.append(value)
    tags = row.get("tags")
    if isinstance(tags, list):
        parts.extend(str(item) for item in tags)
    elif isinstance(tags, str):
        parts.append(tags)
    return "\n".join(parts)


def pair_projection_ratio(coords: np.ndarray, axes: tuple[int, int], dims: np.ndarray) -> float:
    area = int(dims[axes[0]]) * int(dims[axes[1]])
    if area <= 0 or len(coords) == 0:
        return 0.0
    projected = np.unique(coords[:, axes], axis=0)
    return float(len(projected) / area)


def slice_stats(coords: np.ndarray, axis: int, dim: int, mass_fraction: float) -> dict[str, Any]:
    if len(coords) == 0 or dim <= 0:
        return {
            "occupied_slices": 0,
            "effective_slices": 0,
            "max_slice_ratio": 0.0,
        }
    _, counts = np.unique(coords[:, axis], return_counts=True)
    sorted_counts = np.sort(counts)[::-1]
    target = float(len(coords)) * float(mass_fraction)
    cumulative = 0
    effective = 0
    for count in sorted_counts.tolist():
        cumulative += int(count)
        effective += 1
        if cumulative >= target:
            break
    return {
        "occupied_slices": int(len(counts)),
        "effective_slices": int(effective),
        "max_slice_ratio": float(int(sorted_counts[0]) / len(coords)),
    }


def patch_geometry(coords: np.ndarray, patch_size: int) -> dict[str, Any]:
    if len(coords) == 0:
        return {
            "mins": [0, 0, 0],
            "maxs": [-1, -1, -1],
            "dims": [0, 0, 0],
            "bbox_volume": 0,
            "bbox_fill_ratio": 0.0,
            "horizontal_min_dim": 0,
            "horizontal_max_dim": 0,
            "height": 0,
            "min_dim": 0,
            "max_dim": 0,
            "max_axis_slice_ratio": 0.0,
            "projection_fill_xy": 0.0,
            "projection_fill_xz": 0.0,
            "projection_fill_yz": 0.0,
        }
    coords32 = coords.astype(np.int32, copy=False)
    mins = coords32.min(axis=0)
    maxs = coords32.max(axis=0)
    dims = (maxs - mins + 1).astype(np.int32)
    bbox_volume = int(dims[0]) * int(dims[1]) * int(dims[2])
    axis_slice_ratios: list[float] = []
    slice_payload: dict[str, Any] = {}
    for axis in range(3):
        _, counts = np.unique(coords32[:, axis], return_counts=True)
        axis_slice_ratios.append(float(int(counts.max()) / len(coords32)))
        name = ("x", "y", "z")[axis]
        slice_payload[name] = slice_stats(coords32, axis, int(dims[axis]), 0.90)
    return {
        "mins": [int(v) for v in mins.tolist()],
        "maxs": [int(v) for v in maxs.tolist()],
        "dims": [int(v) for v in dims.tolist()],
        "bbox_volume": int(bbox_volume),
        "bbox_fill_ratio": float(len(coords32) / bbox_volume) if bbox_volume else 0.0,
        "horizontal_min_dim": int(min(dims[0], dims[2])),
        "horizontal_max_dim": int(max(dims[0], dims[2])),
        "height": int(dims[1]),
        "min_dim": int(dims.min()),
        "max_dim": int(dims.max()),
        "max_axis_slice_ratio": float(max(axis_slice_ratios)),
        "projection_fill_xy": pair_projection_ratio(coords32, (0, 1), dims),
        "projection_fill_xz": pair_projection_ratio(coords32, (0, 2), dims),
        "projection_fill_yz": pair_projection_ratio(coords32, (1, 2), dims),
        "slice_stats_90": slice_payload,
        "patch_size": int(patch_size),
    }


def reject_reasons(geom: dict[str, Any], non_air: int, args: argparse.Namespace) -> list[str]:
    dims = [int(v) for v in geom["dims"]]
    reasons: list[str] = []
    if non_air < int(args.min_patch_non_air):
        reasons.append("patch_too_sparse")
    if int(geom["min_dim"]) < int(args.min_bbox_min_dim) and int(geom["max_dim"]) >= int(args.min_long_dim_for_thin):
        reasons.append("thin_bbox_axis")
    if int(geom["horizontal_min_dim"]) < int(args.min_horizontal_min_dim) and int(geom["horizontal_max_dim"]) >= int(
        args.min_long_dim_for_thin
    ):
        reasons.append("thin_horizontal_footprint")
    if int(geom["height"]) < int(args.min_height) and int(geom["horizontal_max_dim"]) >= int(args.min_long_dim_for_thin):
        reasons.append("flat_vertical_extent")
    if float(geom["max_axis_slice_ratio"]) > float(args.max_axis_slice_ratio):
        reasons.append("dominant_axis_slice")

    plane_checks = (
        (dims[0], float(geom["projection_fill_yz"]), "projected_yz_plane"),
        (dims[1], float(geom["projection_fill_xz"]), "projected_xz_plane"),
        (dims[2], float(geom["projection_fill_xy"]), "projected_xy_plane"),
    )
    for thickness, projection_fill, reason in plane_checks:
        if thickness <= int(args.max_plane_thickness) and projection_fill >= float(args.min_plane_projection_fill):
            reasons.append(reason)

    effective_checks = (
        (
            int(geom["slice_stats_90"]["x"]["effective_slices"]),
            float(geom["projection_fill_yz"]),
            min(dims[1], dims[2]),
            "effective_yz_facade",
        ),
        (
            int(geom["slice_stats_90"]["y"]["effective_slices"]),
            float(geom["projection_fill_xz"]),
            min(dims[0], dims[2]),
            "effective_xz_slab",
        ),
        (
            int(geom["slice_stats_90"]["z"]["effective_slices"]),
            float(geom["projection_fill_xy"]),
            min(dims[0], dims[1]),
            "effective_xy_facade",
        ),
    )
    for effective_slices, projection_fill, plane_min_dim, reason in effective_checks:
        if (
            effective_slices <= int(args.max_effective_plane_thickness)
            and plane_min_dim >= int(args.min_effective_plane_dim)
            and projection_fill >= float(args.min_effective_plane_projection_fill)
        ):
            reasons.append(reason)
    return reasons


def selected_by_metadata(row: dict[str, Any], args: argparse.Namespace, rejects: Counter[str]) -> bool:
    labels = {str(label) for label in row.get("labels", [])}
    include_labels = {str(value) for value in args.include_label}
    exclude_labels = {str(value) for value in args.exclude_label}
    if include_labels and not (labels & include_labels):
        rejects["include_label"] += 1
        return False
    if exclude_labels and labels & exclude_labels:
        rejects["exclude_label"] += 1
        return False
    if args.exclude_text_regex:
        blob = text_blob(row)
        if any(pattern.search(blob) for pattern in args.exclude_text_regex):
            rejects["exclude_text_regex"] += 1
            return False
    return True


def copy_optional_metadata(input_dir: Path, output_dir: Path) -> None:
    for name in ("train_vocab",):
        src = input_dir / name
        dst = output_dir / name
        if src.exists() and not dst.exists():
            shutil.copytree(src, dst)


def parse_patterns(values: Iterable[str]) -> list[re.Pattern[str]]:
    return [re.compile(value, re.I) for value in values]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Filter Minecraft patch exports using patch-level 3D geometry checks.")
    parser.add_argument("input_export_dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--min-patch-non-air", type=int, default=768)
    parser.add_argument("--min-bbox-min-dim", type=int, default=4)
    parser.add_argument("--min-horizontal-min-dim", type=int, default=6)
    parser.add_argument("--min-height", type=int, default=5)
    parser.add_argument("--min-long-dim-for-thin", type=int, default=18)
    parser.add_argument("--max-axis-slice-ratio", type=float, default=0.42)
    parser.add_argument("--max-plane-thickness", type=int, default=3)
    parser.add_argument("--min-plane-projection-fill", type=float, default=0.55)
    parser.add_argument("--max-effective-plane-thickness", type=int, default=6)
    parser.add_argument("--min-effective-plane-dim", type=int, default=18)
    parser.add_argument("--min-effective-plane-projection-fill", type=float, default=0.35)
    parser.add_argument("--include-label", action="append", default=[])
    parser.add_argument("--exclude-label", action="append", default=[])
    parser.add_argument("--exclude-text-regex", action="append", default=[])
    parser.add_argument("--dedupe", choices=["none", "occupancy", "block"], default="block")
    parser.add_argument("--shard-size", type=int, default=1024)
    parser.add_argument("--copy-train-vocab", action="store_true")
    args = parser.parse_args(argv)
    args.exclude_text_regex = parse_patterns(args.exclude_text_regex)

    input_dir = args.input_export_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows = list(read_jsonl(input_dir / "patch_manifest.jsonl"))
    if not rows:
        raise ValueError(f"no patch rows in {input_dir / 'patch_manifest.jsonl'}")
    patch_size = int(rows[0].get("patch_size", 64))
    shard_rows = list(read_jsonl(input_dir / "shard_manifest.jsonl"))
    split_rows = rows_by_split(rows)

    shutil.copy2(input_dir / "global_palette.json", output_dir / "global_palette.json")
    if args.copy_train_vocab:
        copy_optional_metadata(input_dir, output_dir)

    writer = StreamingShardWriter(output_dir, int(args.shard_size))
    seen_hashes: set[str] = set()
    metadata_rejects: Counter[str] = Counter()
    geometry_rejects: Counter[str] = Counter()
    counters: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    non_air_values: list[int] = []
    min_dim_values: list[int] = []
    horizontal_min_values: list[int] = []
    height_values: list[int] = []
    patch_manifest_path = output_dir / "patch_manifest.jsonl"
    if patch_manifest_path.exists():
        patch_manifest_path.unlink()

    with open(patch_manifest_path, "w", encoding="utf-8") as manifest_fh:
        for shard_row in shard_rows:
            split = str(shard_row["split"])
            start = int(shard_row["start"])
            end = int(shard_row["end"])
            manifest_slice = split_rows[split][start:end]
            arrays = np.load(input_dir / str(shard_row["shard"]), allow_pickle=False)
            patch_ids = [str(value) for value in arrays["patch_ids"].tolist()]
            if len(manifest_slice) != len(patch_ids):
                raise ValueError(f"{shard_row['shard']}: manifest slice and shard patch count differ")
            for idx, row in enumerate(manifest_slice):
                if str(row["patch_id"]) != patch_ids[idx]:
                    raise ValueError(f"{shard_row['shard']}:{idx}: patch id mismatch")
                counters["input_patches_seen"] += 1
                if not selected_by_metadata(row, args, metadata_rejects):
                    continue
                coords = arrays[f"coords_{idx}"].astype(np.int16, copy=False)
                block_ids = arrays[f"block_ids_{idx}"].astype(np.int32, copy=False)
                non_air = int(len(coords))
                geom = patch_geometry(coords, patch_size)
                reasons = reject_reasons(geom, non_air, args)
                if reasons:
                    geometry_rejects.update(reasons)
                    counters["geometry_rejected"] += 1
                    continue
                counters["patches_before_dedupe"] += 1
                block = patch_hash(coords, block_ids, block_ids, patch_size)
                occupancy = patch_occupancy_hash(coords, patch_size)
                dedupe_key = block if args.dedupe == "block" else occupancy
                if args.dedupe != "none" and dedupe_key in seen_hashes:
                    counters["duplicate_skipped"] += 1
                    continue
                if args.dedupe != "none":
                    seen_hashes.add(dedupe_key)
                out_row = dict(row)
                out_row["non_air"] = non_air
                out_row["fill_ratio"] = non_air / float(patch_size**3)
                out_row["block_hash"] = block
                out_row["occupancy_hash"] = occupancy
                out_row["geometry_filter_v1"] = {
                    "decision": "accept",
                    "reject_reasons": [],
                    "metrics": geom,
                }
                manifest_fh.write(json.dumps(out_row, ensure_ascii=False, sort_keys=True) + "\n")
                writer.add(out_row, {"coords": coords, "block_ids": block_ids})
                counters["accepted"] += 1
                split_counts[str(out_row["split"])] += 1
                non_air_values.append(non_air)
                min_dim_values.append(int(geom["min_dim"]))
                horizontal_min_values.append(int(geom["horizontal_min_dim"]))
                height_values.append(int(geom["height"]))

    writer.close()
    dump_jsonl(output_dir / "shard_manifest.jsonl", writer.shard_manifest)
    summary = {
        "source_export_dir": str(input_dir),
        "patch_size": patch_size,
        "input_patches": len(rows),
        "patches": int(counters["accepted"]),
        "patches_before_dedupe": int(counters["patches_before_dedupe"]),
        "splits": {split: int(count) for split, count in split_counts.items()},
        "metadata_rejects": dict(metadata_rejects.most_common()),
        "geometry_rejects": dict(geometry_rejects.most_common()),
        "duplicate_patches": int(counters["duplicate_skipped"]),
        "shards": len(writer.shard_manifest),
        "non_air_quantiles": quantiles(non_air_values),
        "min_dim_quantiles": quantiles(min_dim_values),
        "horizontal_min_dim_quantiles": quantiles(horizontal_min_values),
        "height_quantiles": quantiles(height_values),
        "counters": dict(counters),
        "config": {
            "min_patch_non_air": int(args.min_patch_non_air),
            "min_bbox_min_dim": int(args.min_bbox_min_dim),
            "min_horizontal_min_dim": int(args.min_horizontal_min_dim),
            "min_height": int(args.min_height),
            "min_long_dim_for_thin": int(args.min_long_dim_for_thin),
            "max_axis_slice_ratio": float(args.max_axis_slice_ratio),
            "max_plane_thickness": int(args.max_plane_thickness),
            "min_plane_projection_fill": float(args.min_plane_projection_fill),
            "max_effective_plane_thickness": int(args.max_effective_plane_thickness),
            "min_effective_plane_dim": int(args.min_effective_plane_dim),
            "min_effective_plane_projection_fill": float(args.min_effective_plane_projection_fill),
            "include_label": list(args.include_label),
            "exclude_label": list(args.exclude_label),
            "exclude_text_regex": [pattern.pattern for pattern in args.exclude_text_regex],
            "dedupe": str(args.dedupe),
            "shard_size": int(args.shard_size),
        },
    }
    write_json(reports_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
