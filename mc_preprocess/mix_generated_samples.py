from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .evaluate_structure_quality import extra_structure_quality_metrics
from .repair_generated_structures import load_colors, make_contact_sheet, render_sample_light
from .structure_metrics import average_numeric, component_metrics, postprocess_occupancy_mask, structure_metrics


def parse_inputs(values: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"--input must be label=path, got {value!r}")
        label, path = value.split("=", 1)
        label = label.strip()
        if not label:
            raise ValueError(f"empty label in --input {value!r}")
        out.append((label, Path(path.strip())))
    return out


def parse_counts(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--count must be label=n, got {value!r}")
        label, count = value.split("=", 1)
        counts[label.strip()] = int(count)
    return counts


def load_dense(path: Path) -> np.ndarray:
    arrays = np.load(path, allow_pickle=False)
    try:
        if "dense" not in arrays.files:
            raise ValueError(f"{path} does not contain dense samples")
        dense = arrays["dense"].astype(np.int16, copy=True)
    finally:
        arrays.close()
    if dense.ndim != 4:
        raise ValueError(f"expected dense samples with shape (N,D,H,W), got {dense.shape}")
    return dense


def summarize_variant(name: str, dense_rows: list[np.ndarray]) -> dict[str, Any]:
    rows = []
    for idx, dense in enumerate(dense_rows):
        mask = dense != 0
        rows.append(
            {
                "sample_index": idx,
                "material_unique": int(len(np.unique(dense[mask]))) if bool(mask.any()) else 0,
                **component_metrics(mask),
                **structure_metrics(mask),
                **extra_structure_quality_metrics(mask),
            }
        )
    return {"variant": name, "count": len(rows), "average": average_numeric(rows), "samples": rows}


def postprocess_dense(
    dense: np.ndarray,
    keep_components_count: int,
    min_component_voxels: int,
    min_component_ratio: float,
    fill_voids_voxels: int,
    close_iters: int,
) -> np.ndarray:
    mask = dense != 0
    processed = postprocess_occupancy_mask(
        mask,
        keep_components_count=keep_components_count,
        min_component_voxels=min_component_voxels,
        min_component_ratio=min_component_ratio,
        fill_voids_voxels=fill_voids_voxels,
        close_iters=close_iters,
    )
    if np.array_equal(processed, mask):
        return dense
    fill_value = int(np.bincount(dense[mask].astype(np.int64)).argmax()) if bool(mask.any()) else 1
    out = np.zeros_like(dense)
    out[processed] = fill_value
    kept = processed & mask
    out[kept] = dense[kept]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mix generated dense sample NPZ files into one evaluated sample set.")
    parser.add_argument("--input", action="append", default=[], help="Input as label=/path/to/samples.npz; may be repeated.")
    parser.add_argument("--count", action="append", default=[], help="Optional per-label count as label=n; may be repeated.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", default="mixed")
    parser.add_argument("--factorized-dir", type=Path, help="Optional factorized dataset dir for material-vocab rendering.")
    parser.add_argument("--post-keep-components", type=int, default=0, help="Keep at most this many largest occupancy components; 0 disables.")
    parser.add_argument("--post-min-component-voxels", type=int, default=0, help="Drop components smaller than this many voxels after mixing.")
    parser.add_argument("--post-min-component-ratio", type=float, default=0.0, help="Drop components below this occupancy fraction after mixing.")
    parser.add_argument("--post-fill-voids", type=int, default=0, help="Fill enclosed height-envelope void components up to this size.")
    parser.add_argument("--post-close-iters", type=int, default=0, help="Apply conservative axis closing iterations inside the height envelope.")
    parser.add_argument("--preview-count", type=int, default=16)
    parser.add_argument("--panel", type=int, default=220)
    parser.add_argument("--thumb-width", type=int, default=360)
    parser.add_argument("--max-points", type=int, default=120_000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    inputs = parse_inputs(args.input)
    if not inputs:
        raise ValueError("at least one --input is required")
    counts = parse_counts(args.count)
    dense_parts = []
    manifest = []
    for label, path in inputs:
        dense = load_dense(path)
        count = counts.get(label, len(dense))
        if count <= 0:
            continue
        if count > len(dense):
            repeats = int(np.ceil(count / max(1, len(dense))))
            dense = np.concatenate([dense] * repeats, axis=0)
        selected = dense[:count]
        dense_parts.append(selected)
        manifest.append({"label": label, "path": str(path), "available": int(len(dense)), "selected": int(len(selected))})
    if not dense_parts:
        raise ValueError("no samples selected")
    mixed = np.concatenate(dense_parts, axis=0)
    if (
        int(args.post_keep_components) > 0
        or int(args.post_min_component_voxels) > 0
        or float(args.post_min_component_ratio) > 0.0
        or int(args.post_fill_voids) > 0
        or int(args.post_close_iters) > 0
    ):
        mixed = np.stack(
            [
                postprocess_dense(
                    row,
                    int(args.post_keep_components),
                    int(args.post_min_component_voxels),
                    float(args.post_min_component_ratio),
                    int(args.post_fill_voids),
                    int(args.post_close_iters),
                )
                for row in mixed
            ],
            axis=0,
        )
    dense_rows = [row for row in mixed]
    report = summarize_variant(args.variant, dense_rows)

    out_dir = args.output_dir / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "samples.npz", dense=mixed)
    max_id = int(mixed.max()) if mixed.size else 0
    colors_table, vocab_entries = load_colors(args.factorized_dir, max_id)
    image_paths = []
    for idx, dense in enumerate(dense_rows[: int(args.preview_count)]):
        out_path = out_dir / f"sample_{idx:03d}.png"
        render_sample_light(dense, colors_table, report["samples"][idx], out_path, args.panel, args.max_points, args.seed + idx)
        image_paths.append(out_path)
    make_contact_sheet(image_paths, out_dir / "contact_sheet.png", thumb_width=args.thumb_width)

    postprocess = {
        "keep_components": int(args.post_keep_components),
        "min_component_voxels": int(args.post_min_component_voxels),
        "min_component_ratio": float(args.post_min_component_ratio),
        "fill_voids": int(args.post_fill_voids),
        "close_iters": int(args.post_close_iters),
    }
    payload = {"variant": args.variant, "mix_manifest": manifest, "postprocess": postprocess, "vocab_entries": vocab_entries, **report}
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_row = {"variant": args.variant, **report["average"]}
    (args.output_dir / "summary_all.json").write_text(json.dumps([summary_row], ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "mix_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "manifest": manifest, "summary": summary_row}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
