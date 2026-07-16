from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from baselines.procedural import hollow_box_baseline
from cli.p5h_eval_baselines import generate_ours
from structure.metrics.diversity import diversity_metrics, originality_metrics
from structure.metrics.fidelity import fidelity_metrics, fidelity_score
from structure.score import jsonable_score, score_structure


def load_manifest_masks(manifest_path: Path, split: str, limit: int = 0) -> list[tuple[str, np.ndarray]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    base = Path(manifest_path).parent
    rows = [row for row in manifest["samples"] if row["metadata"]["split"] == split]
    if limit:
        rows = rows[: int(limit)]
    out = []
    for row in rows:
        arrays = np.load(base / row["blocks"]["path"], allow_pickle=False)
        try:
            coords = arrays["coords"].astype(np.int32)
            patch_size = int(arrays["patch_size"][0])
        finally:
            arrays.close()
        mask = np.zeros((patch_size, patch_size, patch_size), dtype=bool)
        if len(coords):
            mask[coords[:, 0], coords[:, 1], coords[:, 2]] = True
        out.append((str(row["sample_id"]), mask))
    return out


def load_generated_masks(report_path: Path, limit: int = 0) -> list[tuple[str, np.ndarray]]:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    rows = report.get("rows", [])
    if limit:
        rows = rows[: int(limit)]
    out: list[tuple[str, np.ndarray]] = []
    for row in rows:
        arrays = np.load(row["path"], allow_pickle=False)
        try:
            mask = arrays["mask"].astype(bool)
        finally:
            arrays.close()
        out.append((str(row.get("sample_id", f"generated_{len(out)}")), mask))
    return out


def resize_by_crop_or_pad(mask: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool)
    out = np.zeros(shape, dtype=bool)
    src = tuple(slice(0, min(arr.shape[idx], shape[idx])) for idx in range(3))
    dst = tuple(slice(0, min(arr.shape[idx], shape[idx])) for idx in range(3))
    out[dst] = arr[src]
    return out


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def evaluate_variant(name: str, generated: list[tuple[str, np.ndarray]], targets: list[tuple[str, np.ndarray]], train_refs: list[np.ndarray]) -> dict[str, Any]:
    rows = []
    fidelity_scores = []
    structure_scores = []
    for idx, (sample_id, mask) in enumerate(generated):
        target_id, target = targets[idx % len(targets)]
        candidate = resize_by_crop_or_pad(mask, target.shape)
        f_metrics = fidelity_metrics(candidate, target)
        f_score = fidelity_score(f_metrics)
        s_score = score_structure(candidate)
        rows.append(
            {
                "sample_id": sample_id,
                "target_id": target_id,
                "fidelity": f_metrics,
                "fidelity_score": f_score,
                "structure": jsonable_score(s_score),
            }
        )
        fidelity_scores.append(float(f_score))
        structure_scores.append(float(s_score.score))
    candidate_masks = [resize_by_crop_or_pad(mask, targets[idx % len(targets)][1].shape) for idx, (_name, mask) in enumerate(generated)]
    return {
        "name": name,
        "summary": {
            "fidelity_score": summarize(fidelity_scores),
            "structure_score": summarize(structure_scores),
            "diversity": diversity_metrics(candidate_masks),
            "originality": originality_metrics(candidate_masks, train_refs),
        },
        "rows": rows,
    }


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P5-HR Multidimensional Evaluation",
        "",
        f"- Manifest: `{payload['manifest']}`",
        f"- Count: `{payload['count']}`",
        f"- Gate 5 prime: `{'PASS' if payload['gate5_prime']['pass'] else 'FAIL'}`",
        "",
        "| Variant | Structure Mean | Fidelity Mean | Diversity Mean | NN Distance Min |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in payload["variants"].items():
        summary = result["summary"]
        lines.append(
            f"| {name} | {summary['structure_score']['mean']:.6f} | {summary['fidelity_score']['mean']:.6f} | "
            f"{summary['diversity']['pairwise_distance_mean']:.6f} | {summary['originality']['nearest_neighbor_distance_min']:.6f} |"
        )
    lines.extend(["", "## Gate 5 Prime", ""])
    for key, value in payload["gate5_prime"].items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate P5-HR multidimensional G5' metrics.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("reports/p5hr_multidim_eval.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p5hr_multidim_eval.md"))
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260620)
    parser.add_argument("--epsilon-structure", type=float, default=0.05)
    parser.add_argument("--min-diversity", type=float, default=0.02)
    parser.add_argument("--min-nn-distance", type=float, default=0.01)
    parser.add_argument("--min-fidelity-lead", type=float, default=0.01)
    parser.add_argument("--learning-model-evidence", type=Path)
    parser.add_argument("--learning-generated-report", type=Path)
    args = parser.parse_args(argv)

    targets = load_manifest_masks(args.manifest, "test", int(args.count))
    train_refs = [mask for _name, mask in load_manifest_masks(args.manifest, "train", int(args.count))]
    if not targets:
        raise ValueError("manifest must contain test samples")
    seeds = [int(args.seed) + idx for idx in range(int(args.count))]
    generated_ours = [(f"ours_seed_{seed}", generate_ours(seed)) for seed in seeds]
    generated_learning = (
        load_generated_masks(args.learning_generated_report, int(args.count))
        if args.learning_generated_report is not None and args.learning_generated_report.exists()
        else []
    )
    generated_proc = [(f"proc_box_{seed}", hollow_box_baseline(size=64, margin=16, height=24, missing_roof=False)) for seed in seeds]

    variants = {
        "ours_rule_reference": evaluate_variant("ours_rule_reference", generated_ours, targets, train_refs),
        "proc_complete_box": evaluate_variant("proc_complete_box", generated_proc, targets, train_refs),
    }
    if generated_learning:
        variants["ours_learning"] = evaluate_variant("ours_learning", generated_learning, targets, train_refs)
    target_scores = [float(score_structure(mask).score) for _name, mask in targets]
    target_mean = float(statistics.fmean(target_scores)) if target_scores else 0.0
    ours_name = "ours_learning" if "ours_learning" in variants else "ours_rule_reference"
    ours = variants[ours_name]["summary"]
    proc = variants["proc_complete_box"]["summary"]
    learning_model = bool(args.learning_model_evidence and args.learning_model_evidence.exists() and ours_name == "ours_learning")
    structure_ok = bool(ours["structure_score"]["mean"] >= target_mean - float(args.epsilon_structure))
    fidelity_lead = float(ours["fidelity_score"]["mean"] - proc["fidelity_score"]["mean"])
    fidelity_ok = bool(fidelity_lead >= float(args.min_fidelity_lead))
    diversity_ok = bool(ours["diversity"]["pairwise_distance_mean"] >= float(args.min_diversity))
    originality_ok = bool(ours["originality"]["nearest_neighbor_distance_min"] >= float(args.min_nn_distance))
    gate5 = {
        "pass": bool(learning_model and structure_ok and fidelity_ok and diversity_ok and originality_ok),
        "ours_variant": ours_name,
        "learning_model": learning_model,
        "learning_model_evidence": None if args.learning_model_evidence is None else str(args.learning_model_evidence),
        "learning_generated_report": None if args.learning_generated_report is None else str(args.learning_generated_report),
        "target_structure_mean": target_mean,
        "structure_ok": structure_ok,
        "fidelity_lead": fidelity_lead,
        "fidelity_ok": fidelity_ok,
        "diversity_ok": diversity_ok,
        "originality_ok": originality_ok,
        "preference_required": "recorded separately by cli.p5hr_pref_eval",
    }
    payload = {
        "manifest": str(args.manifest),
        "count": int(args.count),
        "seed": int(args.seed),
        "variants": variants,
        "gate5_prime": gate5,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.out_md, payload)
    print(json.dumps({"gate5_prime_pass": gate5["pass"], "fidelity_lead": fidelity_lead}, sort_keys=True))
    return 0 if gate5["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
