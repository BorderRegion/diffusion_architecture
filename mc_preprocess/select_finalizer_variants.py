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


def load_summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def parse_candidate(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise ValueError(f"candidate must be name=dir, got {text!r}")
    name, path = text.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"candidate name is empty: {text!r}")
    return name, Path(path.strip())


def clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def metric(row: dict[str, Any], name: str, default: float = 0.0) -> float:
    value = row.get(name, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def candidate_score(row: dict[str, Any], args: argparse.Namespace) -> float:
    accidental = metric(row, "accidental_hole_score")
    facade = metric(row, "facade_hole_ratio")
    local_gap = metric(row, "local_surface_gap_score")
    broken = metric(row, "broken_surface_score")
    lcr = metric(row, "largest_component_ratio")
    non_box = metric(row, "non_box_score")
    creative = metric(row, "creative_structure_score")
    arch = metric(row, "architectural_role_ratio")
    role_entropy = metric(row, "occupied_role_entropy")
    overhang = metric(row, "occupied_role_overhang_ratio")
    roof_edge = metric(row, "occupied_role_roof_edge_ratio")
    trim = metric(row, "occupied_role_trim_surface_ratio")
    height_entropy = metric(row, "height_entropy")
    silhouette = metric(row, "silhouette_complexity")
    tower = metric(row, "tower_score")
    fill = metric(row, "fill_ratio")

    hole_cost = (
        float(args.accidental_weight) * accidental
        + float(args.facade_weight) * facade
        + float(args.local_gap_weight) * local_gap
        + float(args.broken_weight) * broken
    )
    complexity = (
        float(args.non_box_weight) * non_box
        + float(args.creative_weight) * creative
        + float(args.arch_weight) * min(0.30, arch)
        + float(args.role_entropy_weight) * min(2.8, role_entropy)
        + float(args.overhang_weight) * min(0.20, overhang)
        + float(args.roof_edge_weight) * min(0.08, roof_edge)
        + float(args.trim_weight) * min(0.06, trim)
        + float(args.height_entropy_weight) * min(1.4, height_entropy)
        + float(args.silhouette_weight) * min(1.5, silhouette)
        + float(args.tower_weight) * min(0.8, tower)
    )
    fill_penalty = float(args.fill_weight) * (max(0.0, fill - float(args.max_fill)) + max(0.0, float(args.min_fill) - fill))
    lcr_penalty = float(args.lcr_weight) * max(0.0, float(args.min_lcr) - lcr)
    return float(complexity - hole_cost - fill_penalty - lcr_penalty)


def safe_candidate(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        metric(row, "largest_component_ratio") >= float(args.min_lcr)
        and metric(row, "fill_ratio") >= float(args.min_fill)
        and metric(row, "fill_ratio") <= float(args.max_fill)
        and metric(row, "accidental_hole_score") <= float(args.hard_max_accidental)
        and metric(row, "facade_hole_ratio") <= float(args.hard_max_facade)
        and metric(row, "local_surface_gap_score") <= float(args.hard_max_local_gap)
        and metric(row, "broken_surface_score") <= float(args.hard_max_broken)
    )


def analyze_candidate(name: str, directory: Path) -> dict[str, Any]:
    samples_npz = directory / "samples.npz"
    dense = load_dense(samples_npz)
    summary = load_summary(directory / "summary.json")
    rows: list[dict[str, Any]] = []
    roles: list[np.ndarray] = []
    for idx, sample in enumerate(dense):
        struct = sample_quality_metrics(sample, idx)
        role = annotate_roles(sample)
        merged = {**struct, **role_metrics(role, sample, idx)}
        merged["candidate"] = name
        merged["candidate_index"] = idx
        rows.append(merged)
        roles.append(role)
    return {
        "name": name,
        "directory": str(directory),
        "samples_npz": str(samples_npz),
        "summary": str(directory / "summary.json"),
        "source_average": summary.get("average") if isinstance(summary, dict) else None,
        "dense": dense,
        "roles": np.stack(roles, axis=0).astype(np.uint8, copy=False),
        "rows": rows,
        "average": average_numeric(rows),
    }


def choose_rows(candidates: list[dict[str, Any]], args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    counts = {int(candidate["dense"].shape[0]) for candidate in candidates}
    if len(counts) != 1:
        raise ValueError(f"candidate sample counts differ: {sorted(counts)}")
    count = counts.pop()
    selected_dense = []
    selected_roles = []
    selected_rows: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    fallback_count = 0
    for idx in range(count):
        scored = []
        for candidate in candidates:
            row = dict(candidate["rows"][idx])
            score = candidate_score(row, args)
            row["selector_score"] = score
            row["selector_safe"] = safe_candidate(row, args)
            scored.append((score, row, candidate))
        safe_scored = [item for item in scored if bool(item[1]["selector_safe"])]
        pool = safe_scored if safe_scored else scored
        if not safe_scored:
            fallback_count += 1
        pool.sort(key=lambda item: item[0], reverse=True)
        score, row, candidate = pool[0]
        out_row = dict(row)
        out_row["sample_index"] = idx
        out_row["source_index"] = idx
        out_row["selected_candidate"] = str(candidate["name"])
        selected_dense.append(candidate["dense"][idx])
        selected_roles.append(candidate["roles"][idx])
        selected_rows.append(out_row)
        decisions.append(
            {
                "sample_index": idx,
                "selected_candidate": str(candidate["name"]),
                "selected_score": float(score),
                "used_unsafe_fallback": not bool(safe_scored),
                "candidates": [
                    {
                        "candidate": str(item[2]["name"]),
                        "score": float(item[0]),
                        "safe": bool(item[1]["selector_safe"]),
                        "accidental_hole_score": metric(item[1], "accidental_hole_score"),
                        "facade_hole_ratio": metric(item[1], "facade_hole_ratio"),
                        "local_surface_gap_score": metric(item[1], "local_surface_gap_score"),
                        "broken_surface_score": metric(item[1], "broken_surface_score"),
                        "non_box_score": metric(item[1], "non_box_score"),
                        "creative_structure_score": metric(item[1], "creative_structure_score"),
                    }
                    for item in sorted(scored, key=lambda value: value[0], reverse=True)
                ],
            }
        )
    _ = fallback_count
    return (
        np.stack(selected_dense, axis=0).astype(np.int16, copy=False),
        np.stack(selected_roles, axis=0).astype(np.uint8, copy=False),
        selected_rows,
        decisions,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Choose the best finalizer variant per generated sample using hole and complexity metrics.")
    parser.add_argument("--candidate", action="append", default=[], help="Candidate as name=/path/to/dir containing samples.npz and summary.json.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--material-vocab", type=Path)
    parser.add_argument("--factorized-dir", type=Path)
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
    parser.add_argument("--accidental-weight", type=float, default=130.0)
    parser.add_argument("--facade-weight", type=float, default=120.0)
    parser.add_argument("--local-gap-weight", type=float, default=80.0)
    parser.add_argument("--broken-weight", type=float, default=80.0)
    parser.add_argument("--non-box-weight", type=float, default=3.2)
    parser.add_argument("--creative-weight", type=float, default=2.2)
    parser.add_argument("--arch-weight", type=float, default=1.2)
    parser.add_argument("--role-entropy-weight", type=float, default=0.30)
    parser.add_argument("--overhang-weight", type=float, default=0.8)
    parser.add_argument("--roof-edge-weight", type=float, default=0.8)
    parser.add_argument("--trim-weight", type=float, default=0.5)
    parser.add_argument("--height-entropy-weight", type=float, default=0.25)
    parser.add_argument("--silhouette-weight", type=float, default=0.20)
    parser.add_argument("--tower-weight", type=float, default=0.20)
    parser.add_argument("--fill-weight", type=float, default=20.0)
    parser.add_argument("--lcr-weight", type=float, default=50.0)
    args = parser.parse_args(argv)

    if not args.candidate:
        raise ValueError("provide at least one --candidate name=dir")
    candidate_specs = [parse_candidate(text) for text in args.candidate]
    candidates = [analyze_candidate(name, directory) for name, directory in candidate_specs]
    selected_dense, selected_roles, selected_rows, decisions = choose_rows(candidates, args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "samples.npz", dense=selected_dense)
    np.savez_compressed(args.output_dir / "roles.npz", roles=selected_roles)

    selected_counts: dict[str, int] = {}
    for row in selected_rows:
        name = str(row["selected_candidate"])
        selected_counts[name] = selected_counts.get(name, 0) + 1
    report = {
        "count": int(selected_dense.shape[0]),
        "candidates": [
            {
                "name": str(candidate["name"]),
                "directory": str(candidate["directory"]),
                "average": candidate["average"],
                "source_average": candidate["source_average"],
            }
            for candidate in candidates
        ],
        "selected_counts": selected_counts,
        "average": average_numeric(selected_rows),
        "samples": selected_rows,
        "decisions": decisions,
        "selection_args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    color_table, _color_info = load_color_table(
        None,
        args.factorized_dir,
        args.material_vocab,
        512,
        selected_dense,
        "auto",
        "presentation",
    )
    image_paths: list[Path] = []
    for idx, sample in enumerate(selected_dense[: int(args.render_count)]):
        path = args.output_dir / f"selected_{idx:03d}.png"
        render_presentation_sample(
            sample,
            selected_rows[idx],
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
    print(json.dumps({"output_dir": str(args.output_dir), "count": int(selected_dense.shape[0]), "selected_counts": selected_counts, "average": report["average"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
