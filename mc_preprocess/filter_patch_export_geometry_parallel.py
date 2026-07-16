from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .export_patches import StreamingShardWriter, dump_jsonl, patch_hash, patch_occupancy_hash, read_jsonl
from .filter_patch_export_geometry import (
    copy_optional_metadata,
    patch_geometry,
    quantiles,
    reject_reasons,
    rows_by_split,
    selected_by_metadata,
    write_json,
)


def json_dumps(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def build_filter_namespace(args_dict: dict[str, Any]) -> SimpleNamespace:
    payload = dict(args_dict)
    payload["exclude_text_regex"] = [re.compile(value, re.I) for value in payload.get("exclude_text_regex", [])]
    return SimpleNamespace(**payload)


def process_shard_task(task: dict[str, Any]) -> dict[str, Any]:
    input_dir = Path(task["input_dir"])
    shard_row = task["shard_row"]
    manifest_slice = task["manifest_slice"]
    patch_size = int(task["patch_size"])
    args = build_filter_namespace(task["args"])

    metadata_rejects: Counter[str] = Counter()
    geometry_rejects: Counter[str] = Counter()
    counters: Counter[str] = Counter()
    candidates: list[dict[str, Any]] = []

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
        candidates.append({"idx": idx, "row": out_row, "block_hash": block, "occupancy_hash": occupancy})

    return {
        "task_index": int(task["task_index"]),
        "shard_row": shard_row,
        "candidates": candidates,
        "metadata_rejects": dict(metadata_rejects),
        "geometry_rejects": dict(geometry_rejects),
        "counters": dict(counters),
    }


def counter_add_dict(counter: Counter[str], values: dict[str, Any]) -> None:
    for key, value in values.items():
        counter[str(key)] += int(value)


def load_input_rows(input_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    rows = list(read_jsonl(input_dir / "patch_manifest.jsonl"))
    if not rows:
        raise ValueError(f"no patch rows in {input_dir / 'patch_manifest.jsonl'}")
    shard_rows = list(read_jsonl(input_dir / "shard_manifest.jsonl"))
    split_rows = rows_by_split(rows)
    return rows, shard_rows, split_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Shard-parallel version of filter_patch_export_geometry for large patch exports."
    )
    parser.add_argument("input_export_dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--overwrite", action="store_true")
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

    input_dir = args.input_export_dir
    output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"{output_dir} exists and is not empty; pass --overwrite to replace it")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows, shard_rows, split_rows = load_input_rows(input_dir)
    patch_size = int(rows[0].get("patch_size", 64))
    shutil.copy2(input_dir / "global_palette.json", output_dir / "global_palette.json")
    if args.copy_train_vocab:
        copy_optional_metadata(input_dir, output_dir)

    filter_args = {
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
        "exclude_text_regex": list(args.exclude_text_regex),
        "dedupe": str(args.dedupe),
        "shard_size": int(args.shard_size),
    }
    tasks: list[dict[str, Any]] = []
    for task_index, shard_row in enumerate(shard_rows):
        split = str(shard_row["split"])
        start = int(shard_row["start"])
        end = int(shard_row["end"])
        tasks.append(
            {
                "task_index": task_index,
                "input_dir": str(input_dir),
                "shard_row": shard_row,
                "manifest_slice": split_rows[split][start:end],
                "patch_size": patch_size,
                "args": filter_args,
            }
        )

    results: dict[int, dict[str, Any]] = {}
    with mp.Pool(processes=max(1, int(args.workers))) as pool:
        for completed, result in enumerate(pool.imap_unordered(process_shard_task, tasks), start=1):
            results[int(result["task_index"])] = result
            if completed % 10 == 0 or completed == len(tasks):
                print(f"filtered_shards={completed}/{len(tasks)}", flush=True)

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

    with open(patch_manifest_path, "w", encoding="utf-8") as manifest_fh:
        for task_index, task in enumerate(tasks):
            result = results[task_index]
            counter_add_dict(metadata_rejects, result["metadata_rejects"])
            counter_add_dict(geometry_rejects, result["geometry_rejects"])
            counter_add_dict(counters, result["counters"])
            shard_row = task["shard_row"]
            arrays = np.load(input_dir / str(shard_row["shard"]), allow_pickle=False)
            for candidate in result["candidates"]:
                out_row = candidate["row"]
                dedupe_key = out_row["block_hash"] if args.dedupe == "block" else out_row["occupancy_hash"]
                if args.dedupe != "none" and dedupe_key in seen_hashes:
                    counters["duplicate_skipped"] += 1
                    continue
                if args.dedupe != "none":
                    seen_hashes.add(dedupe_key)

                idx = int(candidate["idx"])
                coords = arrays[f"coords_{idx}"].astype(np.int16, copy=False)
                block_ids = arrays[f"block_ids_{idx}"].astype(np.int32, copy=False)
                manifest_fh.write(json_dumps(out_row) + "\n")
                writer.add(out_row, {"coords": coords, "block_ids": block_ids})
                counters["accepted"] += 1
                split_counts[str(out_row["split"])] += 1
                geom = out_row["geometry_filter_v1"]["metrics"]
                non_air_values.append(int(out_row["non_air"]))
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
        "workers": int(args.workers),
        "config": filter_args | {"workers": int(args.workers), "parallel": True},
    }
    write_json(reports_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
