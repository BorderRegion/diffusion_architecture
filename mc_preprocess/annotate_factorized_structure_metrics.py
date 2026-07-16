from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .structure_metrics import average_numeric, component_metrics, structure_metrics


STRUCTURE_METRIC_KEYS = (
    "component_count",
    "largest_component",
    "largest_component_ratio",
    "occupied_voxels",
    "surface_voxels",
    "surface_ratio",
    "interior_voxels",
    "interior_ratio",
    "height_envelope_volume",
    "height_envelope_fill_ratio",
    "height_envelope_void_ratio",
    "height_envelope_void_component_count",
    "height_envelope_largest_void_ratio",
    "bbox_volume",
    "bbox_fill_ratio",
    "bbox_extent_x",
    "bbox_extent_y",
    "bbox_extent_z",
)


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


def unpack_bool_grid(bits: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    size = int(np.prod(shape))
    flat = np.unpackbits(bits.astype(np.uint8, copy=False), bitorder="little")[:size]
    return flat.astype(bool, copy=False).reshape(shape)


def split_rows_by_manifest(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        out.setdefault(str(row.get("split")), []).append(row)
    return out


def compute_metrics_for_occupancy(occ: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    out.update(component_metrics(occ))
    out.update(structure_metrics(occ))
    return {key: float(out[key]) for key in STRUCTURE_METRIC_KEYS if key in out}


def process_shard_task(task: dict[str, Any]) -> dict[str, Any]:
    factorized_dir = Path(task["factorized_dir"])
    shard_row = task["shard_row"]
    rows = task["rows"]
    patch_size = int(task["patch_size"])
    rel = str(shard_row["shard"])
    metrics_by_patch_id: dict[str, dict[str, float]] = {}
    errors: list[str] = []
    try:
        arrays = np.load(factorized_dir / rel, allow_pickle=False)
    except Exception as exc:
        return {"shard": rel, "patches": 0, "metrics": metrics_by_patch_id, "errors": [f"load failed: {type(exc).__name__}: {exc}"]}

    try:
        for idx, row in enumerate(rows):
            key = f"occupancy_bits_{idx}"
            patch_id = str(row.get("patch_id"))
            if key not in arrays.files:
                errors.append(f"{rel}:{idx}: missing {key}")
                continue
            try:
                occ = unpack_bool_grid(arrays[key], (patch_size, patch_size, patch_size))
                metrics_by_patch_id[patch_id] = compute_metrics_for_occupancy(occ)
            except Exception as exc:
                errors.append(f"{rel}:{idx}: metric failed for {patch_id}: {type(exc).__name__}: {exc}")
    finally:
        close = getattr(arrays, "close", None)
        if close is not None:
            close()
    return {"shard": rel, "patches": len(rows), "metrics": metrics_by_patch_id, "errors": errors}


def backup_file(path: Path, suffix: str) -> Path:
    backup = path.with_name(f"{path.name}.{suffix}.bak")
    shutil.copy2(path, backup)
    return backup


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Annotate a factorized patch manifest with structure quality metrics.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-manifest", type=Path)
    parser.add_argument("--in-place", action="store_true")
    parser.add_argument("--force", action="store_true", help="Overwrite existing metric fields.")
    parser.add_argument("--backup", action="store_true", help="Back up patch_manifest.jsonl and summary.json before in-place writes.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args(argv)

    factorized_dir = args.factorized_dir
    manifest_path = factorized_dir / "patch_manifest.jsonl"
    shard_manifest_path = factorized_dir / "shard_manifest.jsonl"
    summary_path = factorized_dir / "reports" / "summary.json"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    if not shard_manifest_path.exists():
        raise FileNotFoundError(shard_manifest_path)
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    if not args.in_place and args.output_manifest is None:
        raise ValueError("pass --in-place or --output-manifest")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    patch_size = int(summary["patch_size"])
    patch_rows = list(read_jsonl(manifest_path))
    rows_by_split = split_rows_by_manifest(patch_rows)
    shard_rows = list(read_jsonl(shard_manifest_path))
    tasks: list[dict[str, Any]] = []
    for shard_row in shard_rows:
        split = str(shard_row["split"])
        start = int(shard_row["start"])
        end = int(shard_row["end"])
        rows = rows_by_split[split][start:end]
        tasks.append({"factorized_dir": str(factorized_dir), "shard_row": shard_row, "rows": rows, "patch_size": patch_size})

    start_time = time.perf_counter()
    workers = max(1, int(args.workers))
    if workers <= 1:
        results = [process_shard_task(task) for task in tasks]
    else:
        with mp.Pool(processes=workers) as pool:
            results = list(pool.imap_unordered(process_shard_task, tasks, chunksize=1))

    errors: list[str] = []
    metrics_by_patch_id: dict[str, dict[str, float]] = {}
    shard_counts: Counter[str] = Counter()
    for result in results:
        shard_counts[str(result["shard"])] = int(result["patches"])
        errors.extend(str(item) for item in result.get("errors", []))
        metrics_by_patch_id.update(result.get("metrics", {}))
    if errors:
        raise RuntimeError("structure metric annotation failed:\n" + "\n".join(errors[:50]))

    annotated_rows: list[dict[str, Any]] = []
    missing = 0
    changed = 0
    for row in patch_rows:
        out = dict(row)
        patch_id = str(row.get("patch_id"))
        metrics = metrics_by_patch_id.get(patch_id)
        if metrics is None:
            missing += 1
            annotated_rows.append(out)
            continue
        for key, value in metrics.items():
            if args.force or key not in out:
                if out.get(key) != value:
                    changed += 1
                out[key] = value
        annotated_rows.append(out)

    if missing:
        raise RuntimeError(f"missing computed metrics for {missing} manifest rows")

    output_manifest = manifest_path if args.in_place else args.output_manifest
    assert output_manifest is not None
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    backup_suffix = time.strftime("%Y%m%d_%H%M%S")
    backups: dict[str, str] = {}
    if args.in_place and args.backup:
        backups["patch_manifest"] = str(backup_file(manifest_path, backup_suffix))
        backups["summary"] = str(backup_file(summary_path, backup_suffix))
    tmp_path = output_manifest.with_name(f"{output_manifest.name}.tmp")
    dump_jsonl(tmp_path, annotated_rows)
    tmp_path.replace(output_manifest)

    metric_rows = [{key: row[key] for key in STRUCTURE_METRIC_KEYS if key in row} for row in annotated_rows]
    report = {
        "annotated": True,
        "patches": len(annotated_rows),
        "changed_fields": int(changed),
        "metric_keys": list(STRUCTURE_METRIC_KEYS),
        "workers": workers,
        "elapsed_sec": float(time.perf_counter() - start_time),
        "shards": dict(shard_counts),
        "backups": backups,
        "averages": average_numeric(metric_rows),
    }
    if args.in_place:
        summary["structure_metrics_annotation"] = report
        write_json(summary_path, summary)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
