from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from baselines.procedural import hollow_box_baseline
from baselines.repo_model import choose_repo_pool_mask, default_repo_pool_paths
from models.planner.rule_planner import PlannerConfig, plan_box_building
from models.refiner.rule_refiner import refine_semantic_plan
from structure.score import jsonable_score, score_structure


def load_manifest_masks(manifest_path: Path, split: str = "test", limit: int = 0) -> list[tuple[str, np.ndarray]]:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    rows = [row for row in manifest["samples"] if row["metadata"]["split"] == split]
    if limit:
        rows = rows[: int(limit)]
    out: list[tuple[str, np.ndarray]] = []
    for row in rows:
        arrays = np.load(base / row["blocks"]["path"], allow_pickle=False)
        try:
            coords = arrays["coords"].astype(np.int32)
            patch_size = int(arrays["patch_size"][0])
        finally:
            arrays.close()
        grid = np.zeros((patch_size, patch_size, patch_size), dtype=bool)
        if len(coords):
            grid[coords[:, 0], coords[:, 1], coords[:, 2]] = True
        out.append((str(row["sample_id"]), grid))
    return out


def generate_ours(seed: int) -> np.ndarray:
    margin = 3 + (int(seed) % 3)
    floors = 1 + ((int(seed) // 3) % 3)
    floor_height = 3 + ((int(seed) // 11) % 3)
    plan = plan_box_building(PlannerConfig(size=16, margin=margin, floors=floors, floor_height=floor_height))
    return refine_semantic_plan(plan, scale=2)


def summarize_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(row["score"]["score"]) for row in rows]
    if not scores:
        return {"count": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": len(scores),
        "mean": float(statistics.fmean(scores)),
        "std": float(statistics.pstdev(scores)) if len(scores) > 1 else 0.0,
        "min": float(min(scores)),
        "max": float(max(scores)),
    }


def score_named_masks(items: list[tuple[str, np.ndarray]]) -> list[dict[str, Any]]:
    return [{"name": name, "shape": [int(v) for v in mask.shape], "score": jsonable_score(score_structure(mask))} for name, mask in items]


def write_markdown_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P5-H Baseline Comparison",
        "",
        f"- Manifest: `{payload['manifest']}`",
        f"- Count: `{payload['count']}`",
        f"- Delta threshold: `{payload['gate5']['delta']:.6f}`",
        f"- Gate 5: `{'PASS' if payload['gate5']['pass'] else 'FAIL'}`",
        "",
        "| Variant | Count | Mean S | Std | Min | Max |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, stats in payload["summary"].items():
        lines.append(
            f"| {name} | {stats['count']} | {stats['mean']:.6f} | {stats['std']:.6f} | {stats['min']:.6f} | {stats['max']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Gate 5",
            "",
            f"- ours_mean: `{payload['gate5']['ours_mean']:.6f}`",
            f"- best_baseline_mean: `{payload['gate5']['best_baseline_mean']:.6f}`",
            f"- lead: `{payload['gate5']['lead']:.6f}`",
            f"- required lead: `>{payload['gate5']['delta']:.6f}`",
            "",
            "## Repo Baseline Status",
            "",
        ]
    )
    for key, value in payload["repo_status"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate P5-H ours/procedural/repo baselines with P4 structural score.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/p5h_eval"))
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument("--repo-pool-root", type=Path, default=Path("remote_artifacts/v100/structure_continuous_multiseed_mixed_selected_20260529"))
    args = parser.parse_args(argv)

    seeds = [int(args.seed) + idx for idx in range(int(args.count))]
    target_rows = score_named_masks(load_manifest_masks(args.manifest, "test", int(args.count)))
    ours_rows = score_named_masks([(f"seed_{seed}", generate_ours(seed)) for seed in seeds])
    proc_complete_rows = score_named_masks(
        [(f"seed_{seed}", hollow_box_baseline(size=32, margin=8, height=16, missing_roof=False)) for seed in seeds]
    )
    proc_missing_roof_rows = score_named_masks(
        [(f"seed_{seed}", hollow_box_baseline(size=32, margin=8, height=16, missing_roof=True)) for seed in seeds]
    )

    repo_status: dict[str, str] = {}
    repo_rows: list[dict[str, Any]] = []
    repo_paths = default_repo_pool_paths(args.repo_pool_root)
    try:
        repo_items = []
        for idx, seed in enumerate(seeds):
            size = "large" if idx % 2 else "small"
            repo_items.append((f"{size}_{seed}", choose_repo_pool_mask(repo_paths, seed, size=size)))
        repo_rows = score_named_masks(repo_items)
        repo_status["repo_pool"] = f"loaded `{repo_paths.small}` and `{repo_paths.large}`"
    except Exception as exc:
        repo_status["repo_pool"] = f"unavailable: {type(exc).__name__}: {exc}"
    repo_status["repo_torch"] = "not run in T4 comparison; historical generated pool used as repo baseline to avoid CPU-heavy service inference"

    variants = {
        "target_test": target_rows,
        "ours_rule_planner_refiner": ours_rows,
        "proc_complete_box": proc_complete_rows,
        "proc_missing_roof_box": proc_missing_roof_rows,
    }
    if repo_rows:
        variants["repo_history_pool"] = repo_rows
    summary = {name: summarize_scores(rows) for name, rows in variants.items()}
    test_std = float(summary["target_test"]["std"])
    baseline_names = ["proc_complete_box", "proc_missing_roof_box"]
    if "repo_history_pool" in summary:
        baseline_names.append("repo_history_pool")
    best_baseline = max(float(summary[name]["mean"]) for name in baseline_names)
    ours_mean = float(summary["ours_rule_planner_refiner"]["mean"])
    delta = max(0.05, test_std)
    lead = float(ours_mean - best_baseline)
    payload = {
        "manifest": str(args.manifest),
        "count": int(args.count),
        "seed": int(args.seed),
        "summary": summary,
        "samples": variants,
        "repo_status": repo_status,
        "gate5": {
            "pass": bool(lead > delta),
            "ours_mean": ours_mean,
            "best_baseline_mean": best_baseline,
            "lead": lead,
            "delta": float(delta),
            "target_test_std": test_std,
            "baseline_names": baseline_names,
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "metrics_baseline_comparison.json"
    md_path = Path("reports/p5h_baseline_comparison.md")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown_report(md_path, payload)
    print(json.dumps({"gate5_pass": payload["gate5"]["pass"], "lead": lead, "delta": delta, "out": str(json_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
