from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .annotate_structure_roles import annotate_roles, role_metrics
from .evaluate_structure_quality import sample_quality_metrics
from .preview_recon import make_contact_sheet
from .render_presentation_gallery import load_color_table
from .render_presentation_gallery import render_sample as render_presentation_sample
from .repair_generated_structures import parse_variant, repair_dense
from .structure_metrics import average_numeric


def load_dense(path: Path) -> np.ndarray:
    arrays = np.load(path, allow_pickle=False)
    try:
        if "dense" not in arrays.files:
            raise ValueError(f"{path} does not contain dense samples")
        dense = arrays["dense"].astype(np.int16, copy=True)
    finally:
        arrays.close()
    if dense.ndim != 4:
        raise ValueError(f"expected dense shape (N,D,H,W), got {dense.shape}")
    return dense


def metric(row: dict[str, Any], name: str, default: float = 0.0) -> float:
    value = row.get(name, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def is_safe(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        metric(row, "largest_component_ratio") >= float(args.min_lcr)
        and metric(row, "fill_ratio") >= float(args.min_fill)
        and metric(row, "fill_ratio") <= float(args.max_fill)
        and metric(row, "accidental_hole_score") <= float(args.hard_max_accidental)
        and metric(row, "facade_hole_ratio") <= float(args.hard_max_facade)
        and metric(row, "local_surface_gap_score") <= float(args.hard_max_local_gap)
        and metric(row, "broken_surface_score") <= float(args.hard_max_broken)
    )


def analyze(sample: np.ndarray, idx: int) -> dict[str, Any]:
    struct = sample_quality_metrics(sample, idx)
    roles = annotate_roles(sample)
    return {**struct, **role_metrics(roles, sample, idx)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Repair only samples that fail hard safety gates.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", default="targeted_projection,close_iters=0,fill_voids=0,max_facade_area=64,max_roof_area=64,preserve_window_min_area=999,preserve_window_max_area=999,fill_local_gaps=32")
    parser.add_argument("--factorized-dir", type=Path)
    parser.add_argument("--material-vocab", type=Path)
    parser.add_argument("--render-count", type=int, default=16)
    parser.add_argument("--panel", type=int, default=720)
    parser.add_argument("--thumb-width", type=int, default=1120)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--min-lcr", type=float, default=0.995)
    parser.add_argument("--min-fill", type=float, default=0.022)
    parser.add_argument("--max-fill", type=float, default=0.055)
    parser.add_argument("--hard-max-accidental", type=float, default=0.001)
    parser.add_argument("--hard-max-facade", type=float, default=0.001)
    parser.add_argument("--hard-max-local-gap", type=float, default=0.010)
    parser.add_argument("--hard-max-broken", type=float, default=0.010)
    args = parser.parse_args(argv)

    dense = load_dense(args.samples_npz)
    variant = parse_variant(args.variant)
    out_dense = dense.copy()
    rows: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    repaired_indices: list[int] = []
    failed_after_repair: list[int] = []

    for idx, sample in enumerate(dense):
        before = analyze(sample, idx)
        if is_safe(before, args):
            row = dict(before)
            row["repair_action"] = "kept_original"
            rows.append(row)
            decisions.append({"sample_index": idx, "action": "kept_original", "before": before})
            continue
        repaired = repair_dense(sample, variant)
        after = analyze(repaired, idx)
        if is_safe(after, args):
            out_dense[idx] = repaired
            row = dict(after)
            row["repair_action"] = "repaired"
            rows.append(row)
            repaired_indices.append(idx)
            decisions.append({"sample_index": idx, "action": "repaired", "before": before, "after": after})
        else:
            row = dict(before)
            row["repair_action"] = "kept_unsafe_original"
            rows.append(row)
            failed_after_repair.append(idx)
            decisions.append({"sample_index": idx, "action": "kept_unsafe_original", "before": before, "after": after})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "samples.npz", dense=out_dense)
    roles = np.stack([annotate_roles(sample) for sample in out_dense], axis=0).astype(np.uint8, copy=False)
    np.savez_compressed(args.output_dir / "roles.npz", roles=roles)
    report = {
        "count": int(out_dense.shape[0]),
        "source_samples_npz": str(args.samples_npz),
        "variant": variant,
        "repaired_indices": repaired_indices,
        "failed_after_repair": failed_after_repair,
        "average": average_numeric(rows),
        "samples": rows,
        "decisions": decisions,
        "selection_args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    color_table, _color_info = load_color_table(
        None,
        args.factorized_dir,
        args.material_vocab,
        512,
        out_dense,
        "auto",
        "presentation",
    )
    image_paths: list[Path] = []
    for idx, sample in enumerate(out_dense[: int(args.render_count)]):
        path = args.output_dir / f"sample_{idx:03d}.png"
        render_presentation_sample(
            sample,
            rows[idx],
            color_table,
            path,
            int(args.panel),
            "hybrid",
            "solid",
            int(args.seed) + idx,
            220_000,
            "full",
        )
        image_paths.append(path)
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png", thumb_width=int(args.thumb_width))
    print(json.dumps({"output_dir": str(args.output_dir), "repaired_indices": repaired_indices, "failed_after_repair": failed_after_repair, "average": report["average"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
