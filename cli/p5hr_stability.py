from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.generate_pipeline import generate_rule_mask
from structure.metrics import compute_structure_metrics
from structure.score import jsonable_score, score_structure


def has_foundation(mask: np.ndarray, min_cells: int = 16) -> bool:
    arr = np.asarray(mask, dtype=bool)
    return bool(int(arr[:, 0, :].sum()) >= int(min_cells))


def threshold_pass(metrics: dict[str, float], mask: np.ndarray, args: argparse.Namespace) -> tuple[bool, dict[str, bool]]:
    checks = {
        "foundation": has_foundation(mask, min_cells=int(args.min_foundation_cells)),
        "ground_connection_rate": float(metrics.get("ground_connection_rate", 0.0)) >= float(args.min_ground_connection),
        "wall_continuity": float(metrics.get("wall_continuity", 0.0)) >= float(args.min_wall_continuity),
        "floor_continuity": float(metrics.get("floor_continuity", 0.0)) >= float(args.min_floor_continuity),
        "roof_coverage": float(metrics.get("roof_coverage", 0.0)) >= float(args.min_roof_coverage),
        "floating_component_count": float(metrics.get("floating_component_count", 999.0)) <= float(args.max_floating_components),
        "isolated_blocks": float(metrics.get("isolated_blocks", 999.0)) <= float(args.max_isolated_blocks),
    }
    return bool(all(checks.values())), checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run P5-HR full structural-threshold stability statistics.")
    parser.add_argument("--out", type=Path, default=Path("reports/p5hr_stability.json"))
    parser.add_argument("--seed", type=int, default=20260620)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--pass-ratio", type=float, default=0.80)
    parser.add_argument("--method", choices=("rule",), default="rule")
    parser.add_argument("--planner-size", type=int, default=16)
    parser.add_argument("--refiner-scale", type=int, default=2)
    parser.add_argument("--min-foundation-cells", type=int, default=16)
    parser.add_argument("--min-ground-connection", type=float, default=0.95)
    parser.add_argument("--min-wall-continuity", type=float, default=0.75)
    parser.add_argument("--min-floor-continuity", type=float, default=0.75)
    parser.add_argument("--min-roof-coverage", type=float, default=0.65)
    parser.add_argument("--max-floating-components", type=float, default=0.0)
    parser.add_argument("--max-isolated-blocks", type=float, default=0.0)
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    for idx in range(int(args.seeds)):
        seed = int(args.seed) + idx
        if args.method == "rule":
            mask = generate_rule_mask(
                seed=seed,
                planner_size=int(args.planner_size),
                planner_margin=None,
                floors=None,
                floor_height=None,
                refiner_scale=int(args.refiner_scale),
            )
        metrics = compute_structure_metrics(mask)
        ok, checks = threshold_pass(metrics, mask, args)
        rows.append(
            {
                "seed": seed,
                "pass": ok,
                "checks": checks,
                "score": jsonable_score(score_structure(mask)),
            }
        )
    passed = sum(1 for row in rows if row["pass"])
    ratio = float(passed / max(1, len(rows)))
    payload = {
        "method": args.method,
        "seed": int(args.seed),
        "count": len(rows),
        "passed": int(passed),
        "pass_ratio": ratio,
        "required_pass_ratio": float(args.pass_ratio),
        "gate4_prime_pass": bool(ratio >= float(args.pass_ratio)),
        "thresholds": {
            "min_foundation_cells": int(args.min_foundation_cells),
            "min_ground_connection": float(args.min_ground_connection),
            "min_wall_continuity": float(args.min_wall_continuity),
            "min_floor_continuity": float(args.min_floor_continuity),
            "min_roof_coverage": float(args.min_roof_coverage),
            "max_floating_components": float(args.max_floating_components),
            "max_isolated_blocks": float(args.max_isolated_blocks),
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gate4_prime_pass": payload["gate4_prime_pass"], "pass_ratio": ratio}, sort_keys=True))
    return 0 if payload["gate4_prime_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
