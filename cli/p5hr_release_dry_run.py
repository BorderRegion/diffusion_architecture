from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from cli.p5hr_finalize_multi_preference import main as finalize_multi_main
from cli.p6_release_guard import main as release_guard_main


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def preferred_for(row: dict[str, str], ours_method: str, mode: str) -> str:
    a_is_ours = row.get("a_method") == ours_method
    if mode == "pass":
        return "A" if a_is_ours else "B"
    if mode == "fail":
        return "B" if a_is_ours else "A"
    raise ValueError(f"unknown mode: {mode}")


def write_synthetic_votes(key: Path, votes_dir: Path, ours_method: str, mode: str, rater: str) -> Path:
    rows = read_csv(key)
    votes_dir.mkdir(parents=True, exist_ok=True)
    out = votes_dir / f"votes_{rater}.csv"
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["pair_id", "preferred", "rater", "notes"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "pair_id": row["pair_id"],
                    "preferred": preferred_for(row, ours_method, mode),
                    "rater": rater,
                    "notes": f"synthetic_{mode}_dry_run",
                }
            )
    return out


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P5-HR Release Dry Run",
        "",
        f"- Mode: `{payload['mode']}`",
        f"- Expected release: `{'YES' if payload['expected_release'] else 'NO'}`",
        f"- Gate pass: `{'YES' if payload['gate_pass'] else 'NO'}`",
        f"- Release guard allowed: `{'YES' if payload['release_allowed'] else 'NO'}`",
        f"- Matches expectation: `{'YES' if payload['matches_expectation'] else 'NO'}`",
        "",
        "## Preference",
        "",
        f"- Preference rate: `{payload['preference'].get('preference_rate')}`",
        f"- Pair-majority preference rate: `{payload['preference'].get('pair_preference_rate')}`",
        f"- Non-tie votes: `{payload['preference'].get('non_tie_votes')}`",
        f"- Pair decided count: `{payload['preference'].get('pair_decided_count')}`",
        "",
        "## Artifacts",
        "",
    ]
    for key, value in payload["artifacts"].items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_one_mode(args: argparse.Namespace, mode: str) -> dict[str, Any]:
    mode_dir = args.out_dir / mode
    votes_dir = mode_dir / "reviewer_votes"
    key = args.key
    vote_file = write_synthetic_votes(key, votes_dir, args.ours_method, mode, f"dry_run_{mode}")
    aggregate = mode_dir / "votes_aggregate.csv"
    collection = mode_dir / "vote_collection.json"
    pref = mode_dir / "p5hr_pref_eval.json"
    gate_json = mode_dir / "p5hr_gate_report.json"
    gate_md = mode_dir / "p5hr_gate_report.md"
    guard_json = mode_dir / "p6_release_guard.json"
    guard_md = mode_dir / "p6_release_guard.md"
    finalize_code = finalize_multi_main(
        [
            "--key",
            str(key),
            "--votes-dir",
            str(votes_dir),
            "--aggregate-out",
            str(aggregate),
            "--collection-out",
            str(collection),
            "--pref-out",
            str(pref),
            "--threshold",
            str(args.threshold),
            "--min-raters",
            "1",
            "--gate-md",
            str(gate_md),
            "--gate-json",
            str(gate_json),
        ]
    )
    guard_code = release_guard_main(["--gate", str(gate_json), "--out-json", str(guard_json), "--out-md", str(guard_md)])
    pref_payload = json.loads(pref.read_text(encoding="utf-8"))
    gate_payload = json.loads(gate_json.read_text(encoding="utf-8"))
    guard_payload = json.loads(guard_json.read_text(encoding="utf-8"))
    expected_release = mode == "pass"
    release_allowed = bool(guard_payload.get("release_allowed"))
    payload = {
        "mode": mode,
        "expected_release": expected_release,
        "finalize_code": int(finalize_code),
        "guard_code": int(guard_code),
        "gate_pass": bool(gate_payload.get("overall_pass")),
        "release_allowed": release_allowed,
        "matches_expectation": release_allowed == expected_release,
        "preference": pref_payload,
        "artifacts": {
            "synthetic_votes": str(vote_file),
            "aggregate": str(aggregate),
            "collection": str(collection),
            "preference": str(pref),
            "gate_json": str(gate_json),
            "gate_md": str(gate_md),
            "release_guard_json": str(guard_json),
            "release_guard_md": str(guard_md),
        },
    }
    (mode_dir / "dry_run.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(mode_dir / "dry_run.md", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run isolated synthetic P5-HR preference release dry-runs without touching formal gates.")
    parser.add_argument("--key", type=Path, default=Path("reports/p5hr_blind_pref/blind_key.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/p5hr_release_dry_run"))
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--ours-method", default="ours_learning")
    parser.add_argument("--mode", choices=["pass", "fail", "both"], default="both")
    args = parser.parse_args(argv)

    modes = ["pass", "fail"] if args.mode == "both" else [args.mode]
    results = [run_one_mode(args, mode) for mode in modes]
    summary = {
        "pass": all(result["matches_expectation"] for result in results),
        "results": [
            {
                "mode": result["mode"],
                "expected_release": result["expected_release"],
                "release_allowed": result["release_allowed"],
                "matches_expectation": result["matches_expectation"],
            }
            for result in results
        ],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
