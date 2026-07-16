from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from .select_creative_global_samples import (
    analyze_sources,
    average_numeric,
    choose_global,
    parse_source,
    strip_private,
)


def parse_float_list(text: str) -> list[float]:
    return [float(item.strip()) for item in str(text).split(",") if item.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(item.strip()) for item in str(text).split(",") if item.strip()]


def compact_average(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    avg = average_numeric(rows)
    keys = [
        "fill_ratio",
        "largest_component_ratio",
        "component_count",
        "accidental_hole_score",
        "facade_hole_ratio",
        "broken_surface_score",
        "non_box_score",
        "creative_structure_score",
        "tower_score",
        "architectural_role_ratio",
        "occupied_role_entropy",
    ]
    return {key: avg.get(key) for key in keys}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sweep global creative selector weights over fixed candidate sources.")
    parser.add_argument("--source", action="append", default=[], help="Candidate source as label=/path/to/dir-or-samples.npz; may be repeated.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--max-per-source", type=int, default=6)
    parser.add_argument("--max-per-group-index", type=int, default=1)
    parser.add_argument("--novelty-bins", type=int, default=5)
    parser.add_argument("--max-per-novelty-bin", type=int, default=8)
    parser.add_argument("--allow-unsafe-fallback", action="store_true")
    parser.add_argument("--min-lcr", type=float, default=0.9)
    parser.add_argument("--min-fill", type=float, default=0.012)
    parser.add_argument("--max-fill", type=float, default=0.36)
    parser.add_argument("--max-accidental-hole", type=float, default=0.006)
    parser.add_argument("--max-facade-hole", type=float, default=0.008)
    parser.add_argument("--max-local-gap", type=float, default=0.08)
    parser.add_argument("--max-broken-surface", type=float, default=0.08)
    parser.add_argument("--max-components-list", default="10,8,6,5,4.5")
    parser.add_argument("--component-weight-list", default="0.08,0.25,0.5,0.9,1.4,2.0")
    parser.add_argument("--lcr-weight-list", default="60,90,120")
    parser.add_argument("--non-box-weight-list", default="5.5")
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
    parser.add_argument("--fill-weight", type=float, default=20.0)
    parser.add_argument("--opening-weight", type=float, default=20.0)
    parser.add_argument("--max-opening-air-ratio", type=float, default=0.020)
    parser.add_argument("--seed", type=int, default=14001)
    args = parser.parse_args(argv)

    if not args.source:
        raise ValueError("provide at least one --source label=path")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sources = [parse_source(text) for text in args.source]
    base_args = copy.deepcopy(args)
    base_args.max_components = max(parse_float_list(args.max_components_list))
    base_args.component_weight = min(parse_float_list(args.component_weight_list))
    base_args.lcr_weight = min(parse_float_list(args.lcr_weight_list))
    base_args.non_box_weight = parse_float_list(args.non_box_weight_list)[0]
    candidates, source_report = analyze_sources(sources, base_args)

    results: list[dict[str, Any]] = []
    for max_components in parse_float_list(args.max_components_list):
        for component_weight in parse_float_list(args.component_weight_list):
            for lcr_weight in parse_float_list(args.lcr_weight_list):
                for non_box_weight in parse_float_list(args.non_box_weight_list):
                    run_args = copy.deepcopy(base_args)
                    run_args.max_components = float(max_components)
                    run_args.component_weight = float(component_weight)
                    run_args.lcr_weight = float(lcr_weight)
                    run_args.non_box_weight = float(non_box_weight)
                    for row in candidates:
                        row["creative_global_score"] = __import__(
                            "mc_preprocess.select_creative_global_samples",
                            fromlist=["score_row"],
                        ).score_row(row, run_args)
                        row["safe_for_creative_selection"] = __import__(
                            "mc_preprocess.select_creative_global_samples",
                            fromlist=["safe_row"],
                        ).safe_row(row, run_args)
                    selected = choose_global(candidates, run_args)
                    rows = [strip_private(row) for row in selected]
                    avg = compact_average(rows)
                    result = {
                        "max_components": float(max_components),
                        "component_weight": float(component_weight),
                        "lcr_weight": float(lcr_weight),
                        "non_box_weight": float(non_box_weight),
                        "count": len(rows),
                        "safe_candidate_count": int(sum(1 for row in candidates if bool(row["safe_for_creative_selection"]))),
                        "average": avg,
                        "selected_counts": {
                            label: sum(1 for row in rows if str(row.get("source_label")) == label)
                            for label, _path in sources
                        },
                    }
                    comp = float(avg.get("component_count") or 0.0)
                    non_box = float(avg.get("non_box_score") or 0.0)
                    lcr = float(avg.get("largest_component_ratio") or 0.0)
                    result["score"] = float(non_box - 0.03 * max(0.0, comp - 4.0) + 0.2 * max(0.0, lcr - 0.97))
                    results.append(result)

    results.sort(key=lambda item: float(item["score"]), reverse=True)
    report = {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "candidate_count": int(source_report["candidate_count"]),
        "sources": source_report["sources"],
        "results": results,
    }
    (args.output_dir / "selector_sweep_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for row in results[:20]:
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
