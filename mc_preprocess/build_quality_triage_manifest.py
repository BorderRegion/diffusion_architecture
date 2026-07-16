from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def export_name(export_dir: Path) -> str:
    return export_dir.name


def load_preview_index(export_dir: Path) -> dict[str, dict[str, Any]]:
    index_path = export_dir / "previews" / "index.json"
    if not index_path.exists():
        return {}
    rows = json.loads(index_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        patch_id = str(row.get("patch_id", ""))
        if not patch_id:
            continue
        image = row.get("image")
        image_path = str(export_dir / "previews" / str(image)) if image else None
        out[patch_id] = {
            "preview_image": image_path,
            "preview_index_row": row,
        }
    return out


def compact_geometry(row: dict[str, Any]) -> dict[str, Any]:
    geom = row.get("geometry_filter_v1")
    if isinstance(geom, dict):
        metrics = geom.get("metrics")
        if isinstance(metrics, dict):
            keys = (
                "dims",
                "bbox_fill_ratio",
                "horizontal_min_dim",
                "height",
                "max_axis_slice_ratio",
                "projection_fill_xy",
                "projection_fill_xz",
                "projection_fill_yz",
                "slice_stats_90",
            )
            return {key: metrics[key] for key in keys if key in metrics}
    metrics = row.get("geometry_v2")
    if isinstance(metrics, dict):
        keys = (
            "bbox_dims",
            "bbox_fill_ratio",
            "max_axis_slice_ratio",
            "horizontal_min_dim",
            "height",
            "largest_component_ratio",
        )
        return {key: metrics[key] for key in keys if key in metrics}
    return {}


def triage_row(export_dir: Path, row: dict[str, Any], preview: dict[str, Any] | None) -> dict[str, Any]:
    patch_id = str(row.get("patch_id", ""))
    labels = row.get("labels") if isinstance(row.get("labels"), list) else []
    return {
        "triage_id": f"{export_name(export_dir)}::{patch_id}",
        "decision": None,
        "reject_reasons": [],
        "notes": "",
        "export": export_name(export_dir),
        "export_dir": str(export_dir),
        "patch_id": patch_id,
        "sample_id": row.get("sample_id"),
        "split": row.get("split"),
        "crop_kind": row.get("crop_kind"),
        "patch_size": row.get("patch_size"),
        "non_air": row.get("non_air"),
        "fill_ratio": row.get("fill_ratio"),
        "labels": labels,
        "title": row.get("title"),
        "url": row.get("url") or row.get("source_url") or row.get("source_page"),
        "source_dataset": row.get("source_dataset"),
        "source_format": row.get("source_format"),
        "source_member": row.get("source_member"),
        "body_score": row.get("body_score"),
        "body_tier": row.get("body_tier"),
        "body_decision": row.get("body_decision"),
        "body_warnings": row.get("body_warnings"),
        "block_hash": row.get("block_hash"),
        "occupancy_hash": row.get("occupancy_hash"),
        "geometry": compact_geometry(row),
        "preview_image": preview.get("preview_image") if preview else None,
    }


def choose_rows(
    rows: list[dict[str, Any]],
    preview_by_patch: dict[str, dict[str, Any]],
    max_rows: int,
    seed: int,
    preview_only: bool,
) -> list[dict[str, Any]]:
    candidates = [row for row in rows if not preview_only or str(row.get("patch_id", "")) in preview_by_patch]
    if max_rows <= 0 or len(candidates) <= max_rows:
        return candidates
    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(row: dict[str, Any]) -> None:
        patch_id = str(row.get("patch_id", ""))
        if patch_id and patch_id not in seen and len(chosen) < max_rows:
            chosen.append(row)
            seen.add(patch_id)

    for row in sorted(candidates, key=lambda item: int(item.get("non_air", 0)))[: max(1, max_rows // 8)]:
        add(row)
    for row in sorted(candidates, key=lambda item: int(item.get("non_air", 0)), reverse=True)[: max(1, max_rows // 8)]:
        add(row)
    label_counts = Counter(label for row in candidates for label in row.get("labels", []))
    for label, _ in label_counts.most_common(12):
        pool = [row for row in candidates if label in row.get("labels", []) and str(row.get("patch_id", "")) not in seen]
        if pool:
            add(rng.choice(pool))
    rest = [row for row in candidates if str(row.get("patch_id", "")) not in seen]
    rng.shuffle(rest)
    for row in rest:
        add(row)
        if len(chosen) >= max_rows:
            break
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a human/vision-model quality triage manifest for patch exports.")
    parser.add_argument("--export-dir", action="append", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--max-per-export", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20260529)
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args(argv)

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    total = 0
    with open(args.output_jsonl, "w", encoding="utf-8") as fh:
        for export_dir in args.export_dir:
            rows = list(read_jsonl(export_dir / "patch_manifest.jsonl"))
            preview_by_patch = load_preview_index(export_dir)
            chosen = choose_rows(rows, preview_by_patch, int(args.max_per_export), int(args.seed), bool(args.preview_only))
            label_counts = Counter(label for row in rows for label in row.get("labels", []))
            with_preview = sum(1 for row in chosen if str(row.get("patch_id", "")) in preview_by_patch)
            summary_rows.append(
                {
                    "export": export_name(export_dir),
                    "export_dir": str(export_dir),
                    "input_patches": len(rows),
                    "selected_for_triage": len(chosen),
                    "selected_with_preview": with_preview,
                    "preview_index_entries": len(preview_by_patch),
                    "labels": dict(label_counts.most_common(20)),
                    "validation_status": read_json(export_dir / "reports" / "export_validation.json").get("status"),
                }
            )
            for row in chosen:
                patch_id = str(row.get("patch_id", ""))
                payload = triage_row(export_dir, row, preview_by_patch.get(patch_id))
                fh.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
                total += 1

    summary = {
        "output_jsonl": str(args.output_jsonl),
        "exports": summary_rows,
        "total_triage_rows": total,
        "config": {
            "max_per_export": int(args.max_per_export),
            "preview_only": bool(args.preview_only),
            "seed": int(args.seed),
        },
    }
    write_json(args.summary_json or args.output_jsonl.with_suffix(".summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
