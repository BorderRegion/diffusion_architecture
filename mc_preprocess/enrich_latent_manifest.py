from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterable


METRIC_KEYS = [
    "component_count",
    "largest_component_ratio",
    "bbox_fill_ratio",
    "bbox_extent_x",
    "bbox_extent_y",
    "bbox_extent_z",
    "bbox_volume",
    "height_envelope_void_ratio",
    "surface_ratio",
    "interior_ratio",
    "accidental_hole_score",
    "facade_hole_ratio",
    "facade_window_like_hole_ratio",
    "roof_hole_ratio",
    "footprint_area",
    "footprint_bbox_area",
    "footprint_rectangularity",
    "silhouette_complexity",
    "height_cv",
    "height_entropy",
    "height_raggedness",
    "overhang_area_ratio",
    "tower_score",
    "non_box_score",
    "creative_structure_score",
    "local_surface_gap_score",
    "local_surface_gap_ratio",
    "local_surface_gap_voxels",
    "local_surface_gap_components",
    "material_unique",
]

SEMANTIC_KEYS = [
    "structure_role",
    "roof_type",
    "footprint_type",
    "bridge_span",
    "has_porch",
    "has_balcony",
    "has_dormer",
    "has_chimney",
    "has_battlement",
    "has_bridge_arch",
    "has_floating_island",
    "has_tree_support",
    "has_external_stairs",
    "has_attached_tower",
    "has_gate",
    "has_chapel",
    "has_chain",
    "room_count",
    "wing_count",
    "tower_count",
    "dormer_count",
]


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def load_metrics(path: Path) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for fallback_idx, row in enumerate(read_jsonl(path)):
        sample_id = int(row.get("sample_index", fallback_idx))
        rows[sample_id] = dict(row)
    return rows


def symlink_or_copy(src: Path, dst: Path) -> str:
    if dst.exists() or dst.is_symlink():
        return "exists"
    try:
        rel = os.path.relpath(src, dst.parent)
        os.symlink(rel, dst, target_is_directory=src.is_dir())
        return "symlink"
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
            return "copytree"
        shutil.copy2(src, dst)
        return "copy"


def copy_dir(src: Path, dst: Path) -> str:
    if dst.exists() or dst.is_symlink():
        return "exists"
    shutil.copytree(src, dst)
    return "copytree"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enrich a latent_manifest.jsonl with procedural structure metrics.")
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument("--metrics-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--copy-shards", action="store_true", help="Copy shard files instead of symlinking the shards directory.")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_by_sample = load_metrics(args.metrics_manifest)
    matched = 0
    missing = 0

    def enriched_rows() -> Iterable[dict[str, Any]]:
        nonlocal matched, missing
        for row in read_jsonl(args.latent_dir / "latent_manifest.jsonl"):
            out = dict(row)
            sample_id = out.get("sample_id")
            metric_row = metrics_by_sample.get(int(sample_id)) if sample_id is not None else None
            if metric_row is None:
                missing += 1
            else:
                matched += 1
                for key in METRIC_KEYS:
                    if key in metric_row:
                        out[key] = metric_row[key]
                for key in SEMANTIC_KEYS:
                    if key in metric_row:
                        out[key] = metric_row[key]
                if "style" in metric_row:
                    out["style"] = metric_row["style"]
            yield out

    total = write_jsonl(args.output_dir / "latent_manifest.jsonl", enriched_rows())
    shutil.copy2(args.latent_dir / "summary.json", args.output_dir / "summary.json")
    shutil.copy2(args.latent_dir / "shard_manifest.jsonl", args.output_dir / "shard_manifest.jsonl")
    if args.copy_shards:
        shard_mode = copy_dir(args.latent_dir / "shards", args.output_dir / "shards")
    else:
        shard_mode = symlink_or_copy(args.latent_dir / "shards", args.output_dir / "shards")

    report = {
        "source_latent_dir": str(args.latent_dir),
        "metrics_manifest": str(args.metrics_manifest),
        "output_dir": str(args.output_dir),
        "metric_keys": METRIC_KEYS,
        "semantic_keys": SEMANTIC_KEYS,
        "total": int(total),
        "matched": int(matched),
        "missing": int(missing),
        "shard_mode": shard_mode,
    }
    (args.output_dir / "enrich_manifest_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
