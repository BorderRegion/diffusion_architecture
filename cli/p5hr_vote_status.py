from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from cli.p5hr_collect_blind_votes import collect_votes


def status_label(payload: dict[str, Any]) -> str:
    if payload.get("valid"):
        return "READY_TO_FINALIZE"
    if int(payload.get("valid_rater_count", 0)) == 0:
        return "WAITING_FOR_REVIEWERS"
    return "NEEDS_CLEANUP"


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P5-HR Blind Preference Vote Status",
        "",
        f"- Status: `{payload['status']}`",
        f"- Vote files: `{len(payload['vote_files'])}`",
        f"- Valid raters: `{payload['valid_rater_count']}` / required `{payload['min_raters']}`",
        f"- Pair coverage: `{payload['covered_pairs']}` / `{payload['key_pairs']}`",
        f"- Usable votes: `{payload['usable_votes']}`",
        f"- Collection valid: `{'YES' if payload['valid'] else 'NO'}`",
        "",
        "## Per Rater",
        "",
    ]
    per_rater = payload.get("per_rater", {})
    if per_rater:
        lines.extend(["| Rater | Usable | Missing | Invalid |", "|---|---:|---:|---:|"])
        for rater, stats in sorted(per_rater.items()):
            lines.append(
                f"| {rater} | {stats.get('usable_votes', 0)} | {stats.get('missing_votes', 0)} | {stats.get('invalid_votes', 0)} |"
            )
    else:
        lines.append("- No reviewer vote files with usable votes found.")
    lines.extend(["", "## Missing Pair Sample", ""])
    missing = payload.get("missing_pair_sample", [])
    if missing:
        lines.extend(f"- `{pair_id}`" for pair_id in missing)
    else:
        lines.append("- None.")
    lines.extend(["", "## Blockers", ""])
    blockers = []
    if not payload.get("meets_min_raters"):
        blockers.append("Minimum rater count not met.")
    if payload.get("require_complete") and not payload.get("complete"):
        blockers.append("Not all blind preference pairs have usable votes.")
    if payload.get("file_error_count"):
        blockers.append("One or more vote files are malformed.")
    if payload.get("invalid_vote_count"):
        blockers.append("One or more vote rows are invalid.")
    if payload.get("duplicate_vote_count"):
        blockers.append("Duplicate reviewer/pair votes were found.")
    if blockers:
        lines.extend(f"- {item}" for item in blockers)
    else:
        lines.append("- None.")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report P5-HR blind preference vote collection status without updating gates.")
    parser.add_argument("--key", type=Path, default=Path("reports/p5hr_blind_pref/blind_key.csv"))
    parser.add_argument("--votes-dir", type=Path, default=Path("reports/p5hr_blind_pref/reviewer_votes"))
    parser.add_argument("--pattern", default="*.csv")
    parser.add_argument("--min-raters", type=int, default=1)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--out-json", type=Path, default=Path("reports/p5hr_blind_pref/vote_status.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p5hr_blind_pref/vote_status.md"))
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="p5hr_vote_status_") as tmp:
        tmp_path = Path(tmp)
        payload = collect_votes(
            key_path=args.key,
            votes_dir=args.votes_dir,
            pattern=args.pattern,
            aggregate_out=tmp_path / "aggregate.csv",
            summary_out=tmp_path / "summary.json",
            min_raters=args.min_raters,
            require_complete=not args.allow_partial,
        )
    payload["status"] = status_label(payload)
    payload["finalization_command"] = (
        "PYTHONPATH=. python3 -m cli.p5hr_finalize_multi_preference "
        "--key reports/p5hr_blind_pref/blind_key.csv "
        "--votes-dir reports/p5hr_blind_pref/reviewer_votes "
        "--aggregate-out reports/p5hr_blind_pref/votes_aggregate.csv "
        "--collection-out reports/p5hr_blind_pref/vote_collection.json "
        "--pref-out reports/p5hr_pref_eval.json "
        "--threshold 0.60 "
        f"--min-raters {int(args.min_raters)} "
        "--gate-md reports/p5hr_gate_report.md "
        "--gate-json reports/p5hr_gate_report.json"
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "valid": payload["valid"],
                "valid_rater_count": payload["valid_rater_count"],
                "covered_pairs": payload["covered_pairs"],
                "key_pairs": payload["key_pairs"],
            },
            sort_keys=True,
        )
    )
    return 0 if payload["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
