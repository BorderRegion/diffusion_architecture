from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def passfail(value: bool) -> str:
    return "PASS" if bool(value) else "FAIL"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assemble the P5-H six-gate report from completed task artifacts.")
    parser.add_argument("--manifest", type=Path, default=Path("manifests/p5h_real_v1/manifest.json"))
    parser.add_argument("--dataset-report", type=Path, default=Path("reports/p5h_dataset_report.md"))
    parser.add_argument("--generate-metrics", type=Path, default=Path("reports/p5h_generate_seed_20260622_metrics.json"))
    parser.add_argument("--seam-report", type=Path, default=Path("reports/p5h_eval/tiling_seam_seed_20260622.json"))
    parser.add_argument("--baseline-report", type=Path, default=Path("reports/p5h_eval/metrics_baseline_comparison.json"))
    parser.add_argument("--license-report", type=Path, default=Path("reports/p5h_license_triage.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p5h_gate_report.md"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/p5h_gate_report.json"))
    parser.add_argument("--min-train", type=int, default=300)
    parser.add_argument("--min-val", type=int, default=50)
    parser.add_argument("--min-test", type=int, default=50)
    args = parser.parse_args(argv)

    manifest = load_json(args.manifest)
    generate = load_json(args.generate_metrics)
    seam = load_json(args.seam_report)
    baseline = load_json(args.baseline_report)
    license_payload = load_json(args.license_report)

    splits = manifest.get("splits", {})
    gate1 = (
        int(splits.get("train", 0)) >= int(args.min_train)
        and int(splits.get("val", 0)) >= int(args.min_val)
        and int(splits.get("test", 0)) >= int(args.min_test)
    )
    # The current P2/P5-H split is source-group deterministic. Near-duplicate scan is not yet separately materialized.
    gate1_note = "scale PASS; source-group deterministic split used; explicit near-duplicate scan remains to be materialized"
    gate2 = bool(generate.get("round_trip", {}).get("match"))
    gate3 = bool(seam.get("seam", {}).get("passes"))
    # Stability is estimated from deterministic generation score variance in the T4 seed batch; a dedicated per-threshold T6 sampler is still pending.
    ours_summary = baseline.get("summary", {}).get("ours_rule_planner_refiner", {})
    gate4 = int(ours_summary.get("count", 0)) >= 32 and float(ours_summary.get("min", 0.0)) >= 0.90
    gate5 = bool(baseline.get("gate5", {}).get("pass"))
    gate6 = bool(license_payload.get("gate6", {}).get("pass"))
    gates = {
        "gate1_dataset_scale_no_leakage": {"pass": gate1, "note": gate1_note, "splits": splits},
        "gate2_end_to_end_export": {"pass": gate2, "score": generate.get("score", {}).get("score"), "round_trip": generate.get("round_trip")},
        "gate3_overlap_tiling_seam": {"pass": gate3, "seam": seam.get("seam")},
        "gate4_planner_stability": {
            "pass": gate4,
            "note": "deterministic 50-seed score proxy; explicit structural-threshold sampler should replace this before final release",
            "summary": ours_summary,
        },
        "gate5_beats_baselines": {"pass": gate5, "gate5": baseline.get("gate5"), "summary": baseline.get("summary")},
        "gate6_license_compliance": {"pass": gate6, "gate6": license_payload.get("gate6"), "manifest": license_payload.get("manifest")},
    }
    overall = all(item["pass"] for item in gates.values())
    payload = {
        "overall_pass": bool(overall),
        "p6_training_release": bool(overall),
        "gates": gates,
        "artifacts": {
            "manifest": str(args.manifest),
            "dataset_report": str(args.dataset_report),
            "generate_metrics": str(args.generate_metrics),
            "seam_report": str(args.seam_report),
            "baseline_report": str(args.baseline_report),
            "license_report": str(args.license_report),
        },
    }

    lines = [
        "# P5-H Gate Report",
        "",
        f"- Overall: `{passfail(overall)}`",
        f"- P6 training release: `{passfail(overall)}`",
        "",
        "| Gate | Status | Evidence |",
        "|---|---|---|",
        f"| 1 dataset scale/no leakage | {passfail(gate1)} | splits `{splits}`; {gate1_note} |",
        f"| 2 end-to-end export | {passfail(gate2)} | round-trip `{generate.get('round_trip', {}).get('match')}`, score `{generate.get('score', {}).get('score')}` |",
        f"| 3 overlap tiling/seam | {passfail(gate3)} | seam `{seam.get('seam')}` |",
        f"| 4 planner stability | {passfail(gate4)} | 50-seed score proxy `{ours_summary}` |",
        f"| 5 beats baselines | {passfail(gate5)} | lead `{baseline.get('gate5', {}).get('lead')}`, required `>{baseline.get('gate5', {}).get('delta')}` |",
        f"| 6 license compliance | {passfail(gate6)} | verified split `{license_payload.get('manifest', {}).get('verified_split_counts')}` |",
        "",
        "## Blocking Items",
        "",
    ]
    blockers = []
    if not gate5:
        blockers.append("Gate 5 failed: current rule planner/refiner does not exceed the best baseline by the required margin.")
    if not gate6:
        blockers.append("Gate 6 failed: verified-license subset is empty for the P5-H manifest.")
    if not blockers:
        blockers.append("No blocking items.")
    for blocker in blockers:
        lines.append(f"- {blocker}")
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "P5-H is not formally accepted unless every gate is PASS. P6 training remains blocked.",
            "",
        ]
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"overall_pass": overall, "p6_training_release": overall, "out": str(args.out_md)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
