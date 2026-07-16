from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_WEIGHTS: dict[str, float] = {
    "fill_ratio": 4.0,
    "surface_ratio": 2.0,
    "interior_ratio": 1.5,
    "bbox_fill_ratio": 1.0,
    "height_envelope_void_ratio": 0.75,
    "component_count": 0.4,
    "largest_component_ratio": 0.75,
}


def parse_weights(text: str) -> dict[str, float]:
    if not text.strip():
        return dict(DEFAULT_WEIGHTS)
    weights = dict(DEFAULT_WEIGHTS)
    for item in text.split(","):
        if not item.strip():
            continue
        key, value = item.split("=", 1)
        weights[key.strip()] = float(value)
    return weights


def parse_constraints(values: list[str]) -> dict[str, tuple[float | None, float | None]]:
    constraints: dict[str, tuple[float | None, float | None]] = {}
    for item in values:
        if not item.strip():
            continue
        key, value = item.split("=", 1)
        key = key.strip()
        text = value.strip()
        if ":" in text:
            lo_text, hi_text = text.split(":", 1)
            lo = float(lo_text) if lo_text.strip() else None
            hi = float(hi_text) if hi_text.strip() else None
        elif text.startswith(">="):
            lo = float(text[2:])
            hi = None
        elif text.startswith("<="):
            lo = None
            hi = float(text[2:])
        else:
            raise ValueError(f"constraint must be min:max, >=x, or <=x, got {item!r}")
        constraints[key] = (lo, hi)
    return constraints


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def row_average(row: dict[str, Any]) -> dict[str, Any]:
    if "average" in row and isinstance(row["average"], dict):
        out = dict(row["average"])
        if "variant" not in out and row.get("variant") is not None:
            out["variant"] = row["variant"]
        return out
    return row


def load_summary_rows(path: Path, route: str) -> list[dict[str, Any]]:
    data = load_json(path)
    if isinstance(data, list):
        rows = [row_average(row) for row in data]
    elif isinstance(data, dict):
        if isinstance(data.get("variants"), list):
            rows = [row_average(row) for row in data["variants"]]
        elif isinstance(data.get("average"), dict):
            rows = [row_average(data)]
        else:
            rows = [row_average(data)]
    else:
        raise ValueError(f"unsupported summary JSON in {path}")
    out = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        item = dict(row)
        item["route"] = route
        item["source"] = str(path)
        if "variant" not in item:
            item["variant"] = route
        out.append(item)
    return out


def parse_candidate_specs(specs: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"candidate must be route=path, got {spec!r}")
        route, path = spec.split("=", 1)
        route = route.strip()
        if not route:
            raise ValueError(f"empty route in candidate {spec!r}")
        out.append((route, Path(path.strip())))
    return out


def metric_scale(metric: str, target_value: float) -> float:
    if metric == "component_count":
        return max(1.0, abs(float(target_value)))
    return max(0.02, abs(float(target_value)))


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


def compact_row(row: dict[str, Any], metrics: list[str]) -> dict[str, Any]:
    out = {
        "route": row.get("route"),
        "variant": row.get("variant"),
        "source": row.get("source"),
    }
    for metric in metrics:
        if metric in row and isinstance(row[metric], (int, float)):
            out[metric] = float(row[metric])
    return out


def check_constraints(row: dict[str, Any], constraints: dict[str, tuple[float | None, float | None]]) -> tuple[bool, dict[str, Any]]:
    failures: dict[str, Any] = {}
    for metric, (lo, hi) in constraints.items():
        if metric not in row:
            failures[metric] = {"reason": "missing", "min": lo, "max": hi}
            continue
        value = float(row[metric])
        if lo is not None and value < float(lo):
            failures[metric] = {"actual": value, "min": float(lo), "max": hi}
        elif hi is not None and value > float(hi):
            failures[metric] = {"actual": value, "min": lo, "max": float(hi)}
    return not failures, failures


def parse_target_specs(values: list[str]) -> dict[str, float]:
    target: dict[str, float] = {}
    for item in values:
        if not item.strip():
            continue
        key, value = item.split("=", 1)
        target[key.strip()] = float(value)
    return target


def calibrate(
    condition: str,
    target: dict[str, float],
    candidate_specs: list[tuple[str, Path]],
    weights: dict[str, float],
    constraints: dict[str, tuple[float | None, float | None]],
    top_k: int,
) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for route, path in candidate_specs:
        if not path.exists():
            raise FileNotFoundError(path)
        candidates.extend(load_summary_rows(path, route))
    scored = []
    rejected = []
    for row in candidates:
        score, parts = score_row(row, target, weights)
        if not math.isfinite(score):
            continue
        item = {
            "score": score,
            "route": row.get("route"),
            "variant": row.get("variant"),
            "source": row.get("source"),
            "metrics": compact_row(row, sorted(set(weights) | set(constraints))),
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
        raise ValueError("no candidates satisfied constraints")
    return {
        "condition": condition,
        "target": target,
        "weights": weights,
        "constraints": {
            key: {"min": lo, "max": hi}
            for key, (lo, hi) in constraints.items()
        },
        "best": scored[0],
        "top": scored[: max(1, int(top_k))],
        "best_rejected": rejected[: max(1, int(top_k))],
        "candidate_count": len(scored),
        "rejected_count": len(rejected),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Choose condition-adaptive decode variants from structure metric summaries.")
    parser.add_argument("--condition", required=True)
    parser.add_argument("--target", action="append", default=[], help="Target metric as key=value; may be repeated.")
    parser.add_argument("--candidate", action="append", default=[], help="Candidate summary as route=path; may be repeated.")
    parser.add_argument("--weights", default="", help="Optional metric weights as key=value,key=value.")
    parser.add_argument("--constraint", action="append", default=[], help="Hard constraint as metric=min:max, metric=>=x, or metric=<=x.")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    target = parse_target_specs(args.target)
    if not target:
        raise ValueError("at least one --target key=value is required")
    candidate_specs = parse_candidate_specs(args.candidate)
    if not candidate_specs:
        raise ValueError("at least one --candidate route=path is required")
    weights = parse_weights(args.weights)
    constraints = parse_constraints(args.constraint)
    report = calibrate(args.condition, target, candidate_specs, weights, constraints, args.top_k)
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
                },
                "candidate_count": report["candidate_count"],
                "rejected_count": report["rejected_count"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
