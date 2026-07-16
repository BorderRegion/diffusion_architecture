from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .annotate_structure_roles import annotate_roles, role_metrics
from .evaluate_structure_quality import sample_quality_metrics
from .preview_recon import make_contact_sheet
from .render_presentation_gallery import load_color_table
from .render_presentation_gallery import render_sample as render_presentation_sample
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


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def parse_source(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise ValueError(f"--source must be label=path, got {text!r}")
    label, raw_path = text.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"empty source label in {text!r}")
    path = Path(raw_path.strip())
    return label, path


def resolve_source_path(path: Path) -> tuple[Path, Path | None]:
    if path.name == "samples.npz":
        return path, path.parent / "summary.json"
    if path.name == "summary.json":
        return path.parent / "samples.npz", path
    return path / "samples.npz", path / "summary.json"


def metric(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def clamp(value: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, value)))


def novelty_key(row: dict[str, Any], bins: int) -> tuple[int, ...]:
    bins = max(1, int(bins))

    def bucket(value: float, lo: float, hi: float) -> int:
        if hi <= lo:
            return 0
        t = clamp((value - lo) / (hi - lo), 0.0, 0.999999)
        return int(math.floor(t * bins))

    return (
        bucket(metric(row, "footprint_rectangularity"), 0.35, 0.95),
        bucket(metric(row, "height_cv"), 0.05, 0.55),
        bucket(metric(row, "silhouette_complexity"), 0.9, 1.8),
        bucket(metric(row, "tower_score"), 0.0, 0.8),
        bucket(metric(row, "overhang_area_ratio"), 0.0, 0.16),
    )


def score_row(row: dict[str, Any], args: argparse.Namespace) -> float:
    accidental = metric(row, "accidental_hole_score")
    facade = metric(row, "facade_hole_ratio")
    local_gap = metric(row, "local_surface_gap_score")
    broken = metric(row, "broken_surface_score")
    component_count = metric(row, "component_count", 1.0)
    fill = metric(row, "fill_ratio")
    lcr = metric(row, "largest_component_ratio")
    rectangularity = metric(row, "footprint_rectangularity", 1.0)
    silhouette = metric(row, "silhouette_complexity", 1.0)
    height_cv = metric(row, "height_cv")
    height_entropy = metric(row, "height_entropy")
    asymmetry = metric(row, "asymmetry_score")
    overhang = metric(row, "overhang_area_ratio")
    tower = metric(row, "tower_score")
    non_box = metric(row, "non_box_score")
    creative = metric(row, "creative_structure_score")
    arch = metric(row, "architectural_role_ratio")
    role_entropy = metric(row, "occupied_role_entropy")
    roof = metric(row, "occupied_role_roof_ratio")
    roof_edge = metric(row, "occupied_role_roof_edge_ratio")
    support = metric(row, "occupied_role_support_ratio")
    trim = metric(row, "occupied_role_trim_surface_ratio")
    opening = metric(row, "occupied_role_opening_air_ratio")
    damage_air = metric(row, "occupied_role_damage_gap_air_ratio")
    non_rect = 1.0 - rectangularity

    complexity = (
        float(args.non_box_weight) * non_box
        + float(args.creative_weight) * creative
        + float(args.non_rect_weight) * clamp(non_rect, 0.0, 0.8)
        + float(args.silhouette_weight) * clamp(silhouette - 1.0, 0.0, 0.8)
        + float(args.height_cv_weight) * clamp(height_cv, 0.0, 0.55)
        + float(args.height_entropy_weight) * clamp(height_entropy, 0.0, 1.2)
        + float(args.asymmetry_weight) * clamp(asymmetry, 0.0, 0.8)
        + float(args.overhang_weight) * clamp(overhang, 0.0, 0.20)
        + float(args.tower_weight) * clamp(tower, 0.0, 0.8)
        + float(args.arch_weight) * clamp(arch, 0.0, 0.35)
        + float(args.role_entropy_weight) * clamp(role_entropy, 0.0, 2.8)
        + float(args.roof_weight) * clamp(roof, 0.0, 0.35)
        + float(args.roof_edge_weight) * clamp(roof_edge, 0.0, 0.08)
        + float(args.support_weight) * clamp(support, 0.0, 0.05)
        + float(args.trim_weight) * clamp(trim, 0.0, 0.06)
    )
    damage = (
        float(args.accidental_weight) * accidental
        + float(args.facade_weight) * facade
        + float(args.local_gap_weight) * local_gap
        + float(args.broken_weight) * broken
        + float(args.damage_air_weight) * damage_air
    )
    shape_penalty = (
        float(args.lcr_weight) * max(0.0, float(args.min_lcr) - lcr)
        + float(args.component_weight) * max(0.0, component_count - 1.0)
        + float(args.fill_weight) * (max(0.0, fill - float(args.max_fill)) + max(0.0, float(args.min_fill) - fill))
        + float(args.opening_weight) * max(0.0, opening - float(args.max_opening_air_ratio))
    )
    return float(complexity - damage - shape_penalty)


def safe_row(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        metric(row, "largest_component_ratio") >= float(args.min_lcr)
        and metric(row, "fill_ratio") >= float(args.min_fill)
        and metric(row, "fill_ratio") <= float(args.max_fill)
        and metric(row, "accidental_hole_score") <= float(args.max_accidental_hole)
        and metric(row, "facade_hole_ratio") <= float(args.max_facade_hole)
        and metric(row, "local_surface_gap_score") <= float(args.max_local_gap)
        and metric(row, "broken_surface_score") <= float(args.max_broken_surface)
        and metric(row, "component_count", 1.0) <= float(args.max_components)
    )


def analyze_sources(sources: list[tuple[str, Path]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    source_reports: list[dict[str, Any]] = []
    global_index = 0
    for label, raw_path in sources:
        samples_path, summary_path = resolve_source_path(raw_path)
        if not samples_path.exists():
            raise FileNotFoundError(samples_path)
        dense = load_dense(samples_path)
        summary = load_json(summary_path) if summary_path and summary_path.exists() else {}
        rows: list[dict[str, Any]] = []
        safe_count = 0
        for idx, sample in enumerate(dense):
            quality = sample_quality_metrics(sample, idx)
            role = annotate_roles(sample)
            source_group, _, source_variant = label.partition("/")
            row = {
                **quality,
                **role_metrics(role, sample, idx),
                "global_candidate_index": global_index,
                "source_label": label,
                "source_group": source_group,
                "source_variant": source_variant or label,
                "source_index": idx,
                "source_samples_npz": str(samples_path),
                "source_summary": str(summary_path) if summary_path else None,
            }
            row["creative_global_score"] = score_row(row, args)
            row["safe_for_creative_selection"] = safe_row(row, args)
            row["novelty_key"] = list(novelty_key(row, int(args.novelty_bins)))
            row["_dense"] = sample
            if bool(row["safe_for_creative_selection"]):
                safe_count += 1
            rows.append(row)
            candidates.append(row)
            global_index += 1
        source_reports.append(
            {
                "label": label,
                "samples_npz": str(samples_path),
                "summary": str(summary_path) if summary_path else None,
                "count": int(dense.shape[0]),
                "safe_count": int(safe_count),
                "average": average_numeric([{k: v for k, v in row.items() if k != "_dense"} for row in rows]),
                "source_average": summary.get("average") or summary.get("averages") if isinstance(summary, dict) else None,
            }
        )
    return candidates, {"sources": source_reports, "candidate_count": len(candidates)}


def choose_global(candidates: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    usable = [row for row in candidates if bool(row["safe_for_creative_selection"])]
    if len(usable) < int(args.count) and not bool(args.allow_unsafe_fallback):
        raise ValueError(f"only {len(usable)} safe candidates for requested count={args.count}")
    if len(usable) < int(args.count):
        usable = list(candidates)
    usable.sort(key=lambda row: float(row["creative_global_score"]), reverse=True)

    per_source: dict[str, int] = {}
    per_novelty: dict[tuple[int, ...], int] = {}
    per_group_index: dict[tuple[str, int], int] = {}
    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()

    def can_take(row: dict[str, Any], strict: bool) -> bool:
        if int(row["global_candidate_index"]) in selected_ids:
            return False
        if not strict:
            return True
        label = str(row["source_label"])
        group_index = (str(row.get("source_group") or label), int(row.get("source_index", -1)))
        key = tuple(int(v) for v in row.get("novelty_key", []))
        return (
            per_source.get(label, 0) < int(args.max_per_source)
            and per_group_index.get(group_index, 0) < int(args.max_per_group_index)
            and per_novelty.get(key, 0) < int(args.max_per_novelty_bin)
        )

    for strict in (True, False):
        for row in usable:
            if len(selected) >= int(args.count):
                break
            if not can_take(row, strict):
                continue
            selected.append(row)
            selected_ids.add(int(row["global_candidate_index"]))
            label = str(row["source_label"])
            group_index = (str(row.get("source_group") or label), int(row.get("source_index", -1)))
            key = tuple(int(v) for v in row.get("novelty_key", []))
            per_source[label] = per_source.get(label, 0) + 1
            per_group_index[group_index] = per_group_index.get(group_index, 0) + 1
            per_novelty[key] = per_novelty.get(key, 0) + 1
        if len(selected) >= int(args.count):
            break
    return selected


def strip_private(row: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in row.items():
        if key.startswith("_"):
            continue
        if isinstance(value, np.generic):
            out[key] = value.item()
        elif isinstance(value, np.ndarray):
            out[key] = value.tolist()
        else:
            out[key] = value
    return out


def render_selected(
    dense: np.ndarray,
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    colors, color_info = load_color_table(
        args.export_dir,
        args.factorized_dir,
        args.material_vocab,
        int(args.vocab_size),
        dense,
        str(args.material_id_offset),
        str(args.palette_style),
    )
    image_paths: list[Path] = []
    for idx in range(min(int(args.render_count), int(dense.shape[0]))):
        row = dict(rows[idx])
        path = output_dir / f"creative_global_sample_{idx:03d}.png"
        render_presentation_sample(
            dense[idx],
            row,
            colors,
            path,
            int(args.panel),
            str(args.color_mode),
            str(args.iso_mode),
            int(args.seed) + idx,
            int(args.max_points),
            str(args.diagnostics),
        )
        image_paths.append(path)
    make_contact_sheet(image_paths, output_dir / "contact_sheet.png", thumb_width=int(args.thumb_width))
    (output_dir / "render_summary.json").write_text(
        json.dumps(
            {
                "render_count": min(int(args.render_count), int(dense.shape[0])),
                "color_mode": str(args.color_mode),
                "iso_mode": str(args.iso_mode),
                "diagnostics": str(args.diagnostics),
                "color_info": color_info,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Globally select complex but clean generated structures from multiple candidate sets.")
    parser.add_argument("--source", action="append", default=[], help="Candidate source as label=/path/to/dir-or-samples.npz; may be repeated.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--max-per-source", type=int, default=12)
    parser.add_argument("--max-per-group-index", type=int, default=1)
    parser.add_argument("--novelty-bins", type=int, default=4)
    parser.add_argument("--max-per-novelty-bin", type=int, default=4)
    parser.add_argument("--allow-unsafe-fallback", action="store_true")
    parser.add_argument("--min-lcr", type=float, default=0.995)
    parser.add_argument("--min-fill", type=float, default=0.020)
    parser.add_argument("--max-fill", type=float, default=0.060)
    parser.add_argument("--max-accidental-hole", type=float, default=0.004)
    parser.add_argument("--max-facade-hole", type=float, default=0.004)
    parser.add_argument("--max-local-gap", type=float, default=0.004)
    parser.add_argument("--max-broken-surface", type=float, default=0.004)
    parser.add_argument("--max-components", type=float, default=1.0)
    parser.add_argument("--max-opening-air-ratio", type=float, default=0.020)
    parser.add_argument("--non-box-weight", type=float, default=4.8)
    parser.add_argument("--creative-weight", type=float, default=3.2)
    parser.add_argument("--non-rect-weight", type=float, default=0.9)
    parser.add_argument("--silhouette-weight", type=float, default=0.9)
    parser.add_argument("--height-cv-weight", type=float, default=1.2)
    parser.add_argument("--height-entropy-weight", type=float, default=0.5)
    parser.add_argument("--asymmetry-weight", type=float, default=0.7)
    parser.add_argument("--overhang-weight", type=float, default=2.0)
    parser.add_argument("--tower-weight", type=float, default=0.8)
    parser.add_argument("--arch-weight", type=float, default=1.5)
    parser.add_argument("--role-entropy-weight", type=float, default=0.35)
    parser.add_argument("--roof-weight", type=float, default=0.4)
    parser.add_argument("--roof-edge-weight", type=float, default=2.4)
    parser.add_argument("--support-weight", type=float, default=1.4)
    parser.add_argument("--trim-weight", type=float, default=1.0)
    parser.add_argument("--accidental-weight", type=float, default=120.0)
    parser.add_argument("--facade-weight", type=float, default=110.0)
    parser.add_argument("--local-gap-weight", type=float, default=90.0)
    parser.add_argument("--broken-weight", type=float, default=85.0)
    parser.add_argument("--damage-air-weight", type=float, default=60.0)
    parser.add_argument("--lcr-weight", type=float, default=60.0)
    parser.add_argument("--component-weight", type=float, default=1.5)
    parser.add_argument("--fill-weight", type=float, default=20.0)
    parser.add_argument("--opening-weight", type=float, default=20.0)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--factorized-dir", type=Path)
    parser.add_argument("--material-vocab", type=Path)
    parser.add_argument("--material-id-offset", choices=["auto", "0", "1"], default="auto")
    parser.add_argument("--palette-style", choices=["vocab", "presentation"], default="presentation")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--render-count", type=int, default=16)
    parser.add_argument("--panel", type=int, default=720)
    parser.add_argument("--thumb-width", type=int, default=1120)
    parser.add_argument("--color-mode", choices=["height", "material", "hybrid"], default="hybrid")
    parser.add_argument("--iso-mode", choices=["solid", "points"], default="solid")
    parser.add_argument("--diagnostics", choices=["full", "rich", "basic"], default="full")
    parser.add_argument("--max-points", type=int, default=220_000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    if not args.source:
        raise ValueError("provide at least one --source label=path")
    sources = [parse_source(text) for text in args.source]
    candidates, source_report = analyze_sources(sources, args)
    selected = choose_global(candidates, args)
    selected_rows = [strip_private(row) for row in selected]
    selected_dense = np.stack([row["_dense"] for row in selected], axis=0).astype(np.int16, copy=False)
    for idx, row in enumerate(selected_rows):
        row["sample_index"] = idx
        row["selected_rank"] = idx

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "samples.npz", dense=selected_dense)
    report = {
        "count": int(selected_dense.shape[0]),
        "average": average_numeric(selected_rows),
        "selected_counts": {
            label: sum(1 for row in selected_rows if str(row.get("source_label")) == label)
            for label, _path in sources
        },
        "sources": source_report["sources"],
        "candidate_count": int(source_report["candidate_count"]),
        "safe_candidate_count": int(sum(1 for row in candidates if bool(row["safe_for_creative_selection"]))),
        "samples": selected_rows,
        "selection_args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if int(args.render_count) > 0:
        render_selected(selected_dense, selected_rows, args, args.output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "count": int(selected_dense.shape[0]),
                "candidate_count": int(source_report["candidate_count"]),
                "safe_candidate_count": int(report["safe_candidate_count"]),
                "selected_counts": report["selected_counts"],
                "average": report["average"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
