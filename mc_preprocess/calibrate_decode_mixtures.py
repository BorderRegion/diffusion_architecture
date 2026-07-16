from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any

from .calibrate_decode_variants import (
    DEFAULT_WEIGHTS,
    check_constraints,
    compact_row,
    load_summary_rows,
    metric_scale,
    parse_candidate_specs,
    parse_constraints,
    parse_target_specs,
    parse_weights,
)


def candidate_key(row: dict[str, Any]) -> str:
    return f"{row.get('route')}::{row.get('variant')}"


def numeric_metrics(row: dict[str, Any], keys: set[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in keys:
        value = row.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            out[key] = float(value)
    return out


def blend_rows(rows: list[dict[str, Any]], weights: list[float], metric_keys: set[str]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "route": "+".join(str(row.get("route")) for row in rows),
        "variant": "+".join(str(row.get("variant")) for row in rows),
        "components": [
            {
                "route": row.get("route"),
                "variant": row.get("variant"),
                "source": row.get("source"),
                "weight": float(weight),
            }
            for row, weight in zip(rows, weights)
        ],
    }
    for key in metric_keys:
        total = 0.0
        seen = False
        for row, weight in zip(rows, weights):
            value = row.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                total += float(weight) * float(value)
                seen = True
        if seen:
            out[key] = total
    return out


def score_row(row: dict[str, Any], target: dict[str, float], weights: dict[str, float]) -> tuple[float, dict[str, Any]]:
    total = 0.0
    parts: dict[str, Any] = {}
    for metric, weight in weights.items():
        if metric not in target or metric not in row:
            continue
        actual = float(row[metric])
        desired = float(target[metric])
        scale = metric_scale(metric, desired)
        normalized_error = abs(actual - desired) / scale
        weighted = float(weight) * normalized_error
        total += weighted
        parts[metric] = {
            "actual": actual,
            "target": desired,
            "error": actual - desired,
            "abs_error": abs(actual - desired),
            "normalized_error": normalized_error,
            "weighted_error": weighted,
        }
    return total, parts


def weight_grid(parts: int, step: float) -> list[list[float]]:
    if parts < 2:
        return [[1.0]]
    units = int(round(1.0 / float(step)))
    if units <= 0:
        raise ValueError("--mixture-step must be positive")
    out: list[list[float]] = []

    def rec(prefix: list[int], remaining: int, slots: int) -> None:
        if slots == 1:
            out.append([*(v / units for v in prefix), remaining / units])
            return
        for value in range(remaining + 1):
            rec([*prefix, value], remaining - value, slots - 1)

    rec([], units, parts)
    return [weights for weights in out if all(weight > 0.0 for weight in weights)]


def calibrate_mixtures(
    condition: str,
    target: dict[str, float],
    candidate_specs: list[tuple[str, Path]],
    weights: dict[str, float],
    constraints: dict[str, tuple[float | None, float | None]],
    mixture_size: int,
    mixture_step: float,
    top_k: int,
    keep_singletons: bool,
) -> dict[str, Any]:
    metric_keys = set(weights) | set(target) | set(constraints) | set(DEFAULT_WEIGHTS)
    candidates: list[dict[str, Any]] = []
    for route, path in candidate_specs:
        if not path.exists():
            raise FileNotFoundError(path)
        for row in load_summary_rows(path, route):
            if numeric_metrics(row, metric_keys):
                candidates.append(row)
    if not candidates:
        raise ValueError("no candidate rows loaded")

    scored: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    combos = list(combinations(candidates, int(mixture_size)))
    grids = weight_grid(int(mixture_size), float(mixture_step))
    if keep_singletons:
        for row in candidates:
            combos.append((row,))
    for combo in combos:
        combo_rows = list(combo)
        combo_grids = [[1.0]] if len(combo_rows) == 1 else grids
        for combo_weights in combo_grids:
            if len(combo_rows) != len(combo_weights):
                continue
            row = blend_rows(combo_rows, combo_weights, metric_keys)
            score, parts = score_row(row, target, weights)
            if not math.isfinite(score):
                continue
            item = {
                "score": score,
                "route": row.get("route"),
                "variant": row.get("variant"),
                "components": row.get("components", []),
                "metrics": compact_row(row, sorted(metric_keys)),
                "score_parts": parts,
            }
            ok, failures = check_constraints(row, constraints)
            if ok:
                scored.append(item)
            else:
                rejected.append({**item, "constraint_failures": failures})
    scored.sort(key=lambda item: float(item["score"]))
    rejected.sort(key=lambda item: float(item["score"]))
    if not scored:
        raise ValueError("no mixtures satisfied constraints")
    return {
        "condition": condition,
        "target": target,
        "weights": weights,
        "constraints": {key: {"min": lo, "max": hi} for key, (lo, hi) in constraints.items()},
        "mixture_size": int(mixture_size),
        "mixture_step": float(mixture_step),
        "best": scored[0],
        "top": scored[: max(1, int(top_k))],
        "best_rejected": rejected[: max(1, int(top_k))],
        "candidate_count": len(candidates),
        "mixture_count": len(scored),
        "rejected_count": len(rejected),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Choose weighted mixtures of decode variants from structure summaries.")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--target", action="append", default=[], help="Target metric as key=value; may be repeated.")
    parser.add_argument("--candidate", action="append", default=[], help="Candidate summary as route=path; may be repeated.")
    parser.add_argument("--weights", default="", help="Optional metric weights as key=value,key=value.")
    parser.add_argument("--constraint", action="append", default=[], help="Hard constraint as metric=min:max, metric=>=x, or metric=<=x.")
    parser.add_argument("--mixture-size", type=int, default=2)
    parser.add_argument("--mixture-step", type=float, default=0.05)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--keep-singletons", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    target = parse_target_specs(args.target)
    if not target:
        raise ValueError("at least one --target key=value is required")
    candidate_specs = parse_candidate_specs(args.candidate)
    if not candidate_specs:
        raise ValueError("at least one --candidate route=path is required")
    if int(args.mixture_size) < 2:
        raise ValueError("--mixture-size must be >= 2")
    report = calibrate_mixtures(
        args.condition,
        target,
        candidate_specs,
        parse_weights(args.weights),
        parse_constraints(args.constraint),
        args.mixture_size,
        args.mixture_step,
        args.top_k,
        args.keep_singletons,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "condition": args.condition,
                "best": {
                    "score": report["best"]["score"],
                    "route": report["best"]["route"],
                    "variant": report["best"]["variant"],
                    "components": report["best"].get("components", []),
                },
                "candidate_count": report["candidate_count"],
                "mixture_count": report["mixture_count"],
                "rejected_count": report["rejected_count"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
