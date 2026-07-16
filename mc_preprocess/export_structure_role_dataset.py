from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .annotate_structure_roles import ROLE_ID, ROLE_NAMES, annotate_dense_batch
from .structure_metrics import average_numeric


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def load_manifest_by_index(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[int, dict[str, Any]] = {}
    for fallback_idx, row in enumerate(read_jsonl(path)):
        out[int(row.get("sample_index", fallback_idx))] = dict(row)
    return out


def resolve_shard_count(row: dict[str, Any]) -> int:
    return int(row.get("count", row.get("patches", row.get("samples", 0))))


def process_shard(task: dict[str, Any]) -> dict[str, Any]:
    source_dir = Path(task["source_dir"])
    shard_row = dict(task["shard_row"])
    shard_rel = str(shard_row["shard"])
    start_index = int(shard_row.get("start_index", task["fallback_start_index"]))
    roof_depth = int(task["roof_depth"])
    base_depth = int(task["base_depth"])
    support_min_height = int(task["support_min_height"])

    arrays = np.load(source_dir / shard_rel, allow_pickle=False)
    try:
        dense = arrays["dense"].astype(np.int16, copy=True)
    finally:
        arrays.close()
    if dense.ndim != 4:
        raise ValueError(f"{shard_rel}: expected dense shard shape (N,D,H,W), got {dense.shape}")
    roles, rows = annotate_dense_batch(
        dense,
        roof_depth=roof_depth,
        base_depth=base_depth,
        support_min_height=support_min_height,
    )
    for local_idx, row in enumerate(rows):
        global_idx = int(start_index + local_idx)
        row["sample_index"] = float(global_idx)
        row["local_index"] = float(local_idx)
        row["source_shard"] = shard_rel
    return {
        "task_index": int(task["task_index"]),
        "source_shard": shard_rel,
        "roles": roles,
        "metrics": rows,
        "split": str(shard_row.get("split", "all")),
        "start_index": start_index,
        "count": int(dense.shape[0]),
    }


def style_from_meta(row: dict[str, Any]) -> str:
    return str(row.get("style") or row.get("structure_role") or "unknown")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a sharded architectural role/scaffold dataset from sharded dense voxel samples.")
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, min(os.cpu_count() or 2, 16)))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-shards", type=int, default=0)
    parser.add_argument("--roof-depth", type=int, default=2)
    parser.add_argument("--base-depth", type=int, default=2)
    parser.add_argument("--support-min-height", type=int, default=6)
    args = parser.parse_args(argv)

    source_dir = args.source_dir
    output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"{output_dir} exists and is not empty; pass --overwrite")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    role_shard_dir = output_dir / "role_shards"
    role_shard_dir.mkdir(parents=True, exist_ok=True)

    summary_path = source_dir / "summary.json"
    source_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    shard_rows = list(read_jsonl(source_dir / "shard_manifest.jsonl"))
    if int(args.limit_shards) > 0:
        shard_rows = shard_rows[: int(args.limit_shards)]
    sample_meta = load_manifest_by_index(source_dir / "sample_manifest.jsonl")
    metric_meta = load_manifest_by_index(source_dir / "metrics_manifest.jsonl")

    tasks: list[dict[str, Any]] = []
    running_index = 0
    for idx, shard_row in enumerate(shard_rows):
        count = resolve_shard_count(shard_row)
        start_index = int(shard_row.get("start_index", running_index))
        tasks.append(
            {
                "task_index": idx,
                "source_dir": str(source_dir),
                "shard_row": shard_row,
                "fallback_start_index": start_index,
                "roof_depth": int(args.roof_depth),
                "base_depth": int(args.base_depth),
                "support_min_height": int(args.support_min_height),
            }
        )
        running_index = max(running_index, start_index + count)

    workers = max(1, int(args.workers))
    results: dict[int, dict[str, Any]] = {}
    if workers == 1:
        for result in map(process_shard, tasks):
            results[int(result["task_index"])] = result
    else:
        with mp.Pool(processes=workers) as pool:
            for completed, result in enumerate(pool.imap_unordered(process_shard, tasks), start=1):
                results[int(result["task_index"])] = result
                if completed % 10 == 0 or completed == len(tasks):
                    print(f"role_shards={completed}/{len(tasks)}", flush=True)

    out_shards: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    role_metric_rows: list[dict[str, Any]] = []
    style_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()

    for task_idx in range(len(tasks)):
        result = results[task_idx]
        split = str(result["split"])
        out_rel = f"role_shards/roles_{task_idx:06d}.npz"
        np.savez_compressed(output_dir / out_rel, roles=result["roles"])
        start_index = int(result["start_index"])
        count = int(result["count"])
        out_shards.append(
            {
                "shard": out_rel,
                "source_shard": str(result["source_shard"]),
                "split": split,
                "start_index": start_index,
                "count": count,
                "shape": list(result["roles"].shape),
            }
        )
        for local_idx, row in enumerate(result["metrics"]):
            global_idx = int(start_index + local_idx)
            meta = dict(metric_meta.get(global_idx, {}))
            meta.update(sample_meta.get(global_idx, {}))
            style = style_from_meta(meta)
            sample_row = {
                "sample_index": global_idx,
                "local_index": local_idx,
                "split": split,
                "style": style,
                "source_shard": str(result["source_shard"]),
                "role_shard": out_rel,
            }
            for key in (
                "patch_id",
                "sample_id",
                "fill_ratio",
                "structure_role",
                "roof_type",
                "footprint_type",
                "has_porch",
                "has_balcony",
                "has_dormer",
                "has_chimney",
                "has_attached_tower",
                "has_bridge_arch",
                "has_floating_island",
                "has_tree_support",
                "tower_count",
                "bridge_span",
            ):
                if key in meta:
                    sample_row[key] = meta[key]
            metric_row = dict(row)
            metric_row.update({"sample_index": global_idx, "local_index": local_idx, "split": split, "style": style, "role_shard": out_rel})
            sample_rows.append(sample_row)
            role_metric_rows.append(metric_row)
            style_counts[style] += 1
            split_counts[split] += 1

    write_jsonl(output_dir / "shard_manifest.jsonl", out_shards)
    write_jsonl(output_dir / "sample_manifest.jsonl", sample_rows)
    write_jsonl(output_dir / "role_metrics_manifest.jsonl", role_metric_rows)
    (output_dir / "role_names.json").write_text(json.dumps(ROLE_NAMES, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "source_dir": str(source_dir),
        "source_summary": str(summary_path) if summary_path.exists() else None,
        "source_count": int(source_summary.get("count", len(sample_rows))) if isinstance(source_summary, dict) else len(sample_rows),
        "count": len(sample_rows),
        "shards": len(out_shards),
        "workers": workers,
        "role_names": ROLE_NAMES,
        "role_ids": ROLE_ID,
        "roof_depth": int(args.roof_depth),
        "base_depth": int(args.base_depth),
        "support_min_height": int(args.support_min_height),
        "split_counts": dict(split_counts),
        "style_counts": dict(style_counts),
        "average": average_numeric(role_metric_rows),
        "samples": role_metric_rows[: min(512, len(role_metric_rows))],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "count": len(sample_rows), "shards": len(out_shards), "average": summary["average"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
