from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def maybe_read_json(path: Path) -> dict[str, Any] | None:
    return read_json(path) if Path(path).exists() else None


def status(value: bool) -> str:
    return "PASS" if value else "FAIL"


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    gates = payload["gates"]
    lines = [
        "# P5-HR Gate Report",
        "",
        f"- Overall: `{status(payload['overall_pass'])}`",
        f"- P6 training release: `{status(payload['p6_training_release'])}`",
        "",
        "| Gate | Status | Evidence |",
        "|---|---|---|",
    ]
    for gate_id, gate in gates.items():
        lines.append(f"| {gate_id} | {status(gate['pass'])} | {gate['evidence']} |")
    lines.extend(["", "## Blocking Items", ""])
    blockers = [gate for gate in gates.values() if not gate["pass"]]
    if blockers:
        for gate in blockers:
            lines.append(f"- {gate['name']}: {gate['blocker']}")
    else:
        lines.append("- None.")
    lines.extend(["", "## Decision", ""])
    lines.append(payload["decision"])
    lines.extend(["", "## Artifacts", ""])
    for key, value in payload["artifacts"].items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate P5-HR remediation evidence into a gate report.")
    parser.add_argument("--p5h-gate", type=Path, default=Path("reports/p5h_gate_report.json"))
    parser.add_argument("--dataset", type=Path, default=Path("reports/p5hr_dataset_report.json"))
    parser.add_argument("--dedup", type=Path, default=Path("reports/p5hr_dedup_scan.json"))
    parser.add_argument("--stability", type=Path, default=Path("reports/p5hr_stability.json"))
    parser.add_argument("--multidim", type=Path, default=Path("reports/p5hr_multidim_eval.json"))
    parser.add_argument("--learning-generate", type=Path, default=Path("reports/p5hr_learning_generator_plot_report.json"))
    parser.add_argument("--learning", type=Path, default=Path("reports/p5hr_learning_model_evidence.json"))
    parser.add_argument("--pref", type=Path, default=Path("reports/p5hr_pref_eval.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p5hr_gate_report.md"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/p5hr_gate_report.json"))
    args = parser.parse_args(argv)

    p5h = read_json(args.p5h_gate)
    dataset = read_json(args.dataset)
    dedup = read_json(args.dedup)
    stability = read_json(args.stability)
    multidim = read_json(args.multidim)
    learning_generate = maybe_read_json(args.learning_generate)
    learning = read_json(args.learning)
    pref = maybe_read_json(args.pref)

    old_gates = p5h.get("gates", {})
    gate2 = old_gates.get("gate2_end_to_end_export", {})
    gate3 = old_gates.get("gate3_overlap_tiling_seam", {})
    gate5_prime = multidim["gate5_prime"]
    preference_present = pref is not None
    preference_pass = bool(pref.get("pass")) if pref else False
    g5_auto_pass = bool(gate5_prime.get("pass"))
    gates = {
        "G1 dataset scale/no leakage": {
            "name": "G1 dataset scale/no leakage",
            "pass": bool(dataset.get("gate6_pass") and dedup.get("pass")),
            "evidence": f"verified splits {dataset.get('splits')}; exact dup {len(dedup.get('exact_matches', []))}; near dup {len(dedup.get('near_matches', []))}",
            "blocker": "verified dataset scale or materialized dedup scan failed",
        },
        "G2 end-to-end export": {
            "name": "G2 end-to-end export",
            "pass": bool(gate2.get("pass")),
            "evidence": f"carried from P5-H: round-trip {gate2.get('round_trip', {}).get('match')}, score {gate2.get('score')}",
            "blocker": "P5-H end-to-end export/round-trip no longer passes",
        },
        "G3 overlap tiling/seam": {
            "name": "G3 overlap tiling/seam",
            "pass": bool(gate3.get("pass")),
            "evidence": f"carried from P5-H seam {gate3.get('seam')}",
            "blocker": "overlap tiling seam continuity failed",
        },
        "G4' stability thresholds": {
            "name": "G4' stability thresholds",
            "pass": bool(stability.get("gate4_prime_pass")),
            "evidence": f"pass ratio {stability.get('pass_ratio')} over {stability.get('count')} seeds",
            "blocker": "full structural-threshold stability ratio below requirement",
        },
        "G5' automatic multidimensional baseline": {
            "name": "G5' automatic multidimensional baseline",
            "pass": g5_auto_pass,
            "evidence": (
                f"learning smoke planner/refiner {learning.get('planner_passed_smoke')}/{learning.get('refiner_passed_smoke')}; "
                f"ours variant {gate5_prime.get('ours_variant')}; multidim pass {gate5_prime.get('pass')}; "
                f"fidelity lead {gate5_prime.get('fidelity_lead')}; generated report {args.learning_generate}"
            ),
            "blocker": (
                "learning end-to-end candidate has not passed the automatic G5' structure/fidelity/diversity/originality checks"
            ),
        },
        "G5' paired preference": {
            "name": "G5' paired preference",
            "pass": preference_pass,
            "evidence": f"preference recorded {preference_present}; pass {preference_pass}",
            "blocker": "paired human preference votes are missing or below threshold",
        },
        "G6 verified license": {
            "name": "G6 verified license",
            "pass": bool(dataset.get("gate6_pass")),
            "evidence": f"verified license split counts {dataset.get('license_split_counts')}",
            "blocker": "verified-only train/val/test scale below requirement",
        },
    }
    overall = all(bool(gate["pass"]) for gate in gates.values())
    payload = {
        "overall_pass": bool(overall),
        "p6_training_release": bool(overall),
        "gates": gates,
        "artifacts": {
            "p5h_gate": str(args.p5h_gate),
            "verified_dataset": str(args.dataset),
            "dedup_scan": str(args.dedup),
            "stability": str(args.stability),
            "multidim_eval": str(args.multidim),
            "learning_generate": str(args.learning_generate) if learning_generate else "missing",
            "learning_evidence": str(args.learning),
            "preference": str(args.pref) if preference_present else "missing",
        },
        "decision": (
            "P5-HR is not formally accepted until every gate is PASS. "
            "The automatic G5' multidimensional checks now have a learning end-to-end generator path, but paired preference evidence is still required. "
            "P6 training remains blocked; only deterministic P6 pre-research may continue."
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(json.dumps({"overall_pass": overall, "p6_training_release": overall}, sort_keys=True))
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
