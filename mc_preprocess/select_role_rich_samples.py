from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .annotate_structure_roles import annotate_roles, role_metrics
from .evaluate_structure_quality import sample_quality_metrics
from .preview_recon import make_contact_sheet
from .render_presentation_gallery import render_sample as render_presentation_sample
from .render_presentation_gallery import load_color_table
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


def role_rich_score(row: dict[str, Any]) -> float:
    lcr = float(row.get("largest_component_ratio", 0.0))
    accidental = float(row.get("accidental_hole_score", 0.0))
    facade = float(row.get("facade_hole_ratio", 0.0))
    local_gap = float(row.get("local_surface_gap_score", 0.0))
    broken = float(row.get("broken_surface_score", 0.0))
    fill = float(row.get("fill_ratio", 0.0))
    non_box = float(row.get("non_box_score", 0.0))
    creative = float(row.get("creative_structure_score", 0.0))
    role_entropy = float(row.get("occupied_role_entropy", 0.0))
    arch = float(row.get("architectural_role_ratio", 0.0))
    wall = float(row.get("occupied_role_wall_ratio", 0.0))
    roof = float(row.get("occupied_role_roof_ratio", 0.0)) + float(row.get("occupied_role_roof_edge_ratio", 0.0))
    overhang = float(row.get("occupied_role_overhang_ratio", 0.0))
    support = float(row.get("occupied_role_support_ratio", 0.0))
    trim = float(row.get("occupied_role_trim_surface_ratio", 0.0))
    balance = float(row.get("wall_roof_balance", 0.0))
    opening = float(row.get("role_opening_air_voxels", 0.0))
    damage = float(row.get("role_damage_gap_air_voxels", 0.0))
    wall_target = 1.0 - min(1.0, abs(wall - 0.26) / 0.26)
    roof_target = 1.0 - min(1.0, abs(roof - 0.20) / 0.20)
    fill_penalty = 2.0 * max(0.0, fill - 0.052) + 1.4 * max(0.0, 0.022 - fill)
    return float(
        1.5 * lcr
        + 2.4 * non_box
        + 1.7 * creative
        + 1.4 * min(2.8, role_entropy)
        + 4.5 * min(0.30, arch)
        + 1.2 * wall_target
        + 1.0 * roof_target
        + 1.0 * balance
        + 0.7 * min(0.20, overhang)
        + 0.5 * min(0.06, support)
        + 0.5 * min(0.05, trim)
        + 0.002 * min(160.0, opening)
        - 8.0 * accidental
        - 6.0 * facade
        - 4.0 * local_gap
        - 4.0 * broken
        - 0.015 * damage
        - fill_penalty
    )


def passes(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        float(row.get("fill_ratio", 0.0)) >= float(args.min_fill)
        and float(row.get("fill_ratio", 0.0)) <= float(args.max_fill)
        and float(row.get("largest_component_ratio", 0.0)) >= float(args.min_lcr)
        and float(row.get("accidental_hole_score", 9.0)) <= float(args.max_accidental_hole)
        and float(row.get("facade_hole_ratio", 9.0)) <= float(args.max_facade_hole)
        and float(row.get("local_surface_gap_score", 9.0)) <= float(args.max_local_gap)
        and float(row.get("broken_surface_score", 9.0)) <= float(args.max_broken_surface)
    )


def analyze_samples(dense: np.ndarray) -> tuple[list[dict[str, Any]], np.ndarray]:
    roles = []
    rows = []
    for idx, sample in enumerate(dense):
        struct = sample_quality_metrics(sample, idx)
        role = annotate_roles(sample)
        merged = {**struct, **role_metrics(role, sample, idx)}
        merged["role_rich_score"] = role_rich_score(merged)
        rows.append(merged)
        roles.append(role)
    return rows, np.stack(roles, axis=0).astype(np.uint8, copy=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select generated samples using structure metrics plus architectural role/scaffold richness.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--min-fill", type=float, default=0.022)
    parser.add_argument("--max-fill", type=float, default=0.055)
    parser.add_argument("--min-lcr", type=float, default=0.995)
    parser.add_argument("--max-accidental-hole", type=float, default=0.012)
    parser.add_argument("--max-facade-hole", type=float, default=0.010)
    parser.add_argument("--max-local-gap", type=float, default=0.010)
    parser.add_argument("--max-broken-surface", type=float, default=0.010)
    parser.add_argument("--material-vocab", type=Path)
    parser.add_argument("--count-render", type=int, default=16)
    parser.add_argument("--panel", type=int, default=780)
    parser.add_argument("--thumb-width", type=int, default=1180)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    dense = load_dense(args.samples_npz)
    rows, roles = analyze_samples(dense)
    candidates = [(idx, row) for idx, row in enumerate(rows) if passes(row, args)]
    candidates.sort(key=lambda item: float(item[1].get("role_rich_score", -1e9)), reverse=True)
    selected = candidates[: min(int(args.count), len(candidates))]
    if not selected:
        raise ValueError("no samples passed filters")

    selected_indices = [idx for idx, _row in selected]
    selected_dense = dense[selected_indices]
    selected_roles = roles[selected_indices]
    selected_rows = []
    for out_idx, (src_idx, row) in enumerate(selected):
        out = dict(row)
        out["sample_index"] = out_idx
        out["source_index"] = int(src_idx)
        selected_rows.append(out)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "samples.npz", dense=selected_dense)
    np.savez_compressed(args.output_dir / "roles.npz", roles=selected_roles)
    report = {
        "source_samples_npz": str(args.samples_npz),
        "selected_indices": selected_indices,
        "candidate_count": len(candidates),
        "count": len(selected_rows),
        "average": average_numeric(selected_rows),
        "samples": selected_rows,
        "all_average": average_numeric(rows),
        "selection": {
            "score": "role_rich_score",
            "min_fill": float(args.min_fill),
            "max_fill": float(args.max_fill),
            "min_lcr": float(args.min_lcr),
            "max_accidental_hole": float(args.max_accidental_hole),
            "max_facade_hole": float(args.max_facade_hole),
            "max_local_gap": float(args.max_local_gap),
            "max_broken_surface": float(args.max_broken_surface),
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    color_table, color_info = load_color_table(
        None,
        None,
        args.material_vocab,
        512,
        selected_dense,
        "0",
        "presentation",
    )
    _ = color_info
    image_paths: list[Path] = []
    for idx, sample in enumerate(selected_dense[: int(args.count_render)]):
        path = args.output_dir / f"selected_{idx:03d}.png"
        render_presentation_sample(
            sample,
            selected_rows[idx],
            color_table,
            path,
            int(args.panel),
            "material",
            "solid",
            int(args.seed) + idx,
            220_000,
            "full",
        )
        image_paths.append(path)
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png", thumb_width=int(args.thumb_width))
    print(json.dumps({"output_dir": str(args.output_dir), "count": len(selected_rows), "average": report["average"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
