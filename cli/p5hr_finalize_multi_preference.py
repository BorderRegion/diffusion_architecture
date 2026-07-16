from __future__ import annotations

import argparse
import json
from pathlib import Path

from cli.p5hr_collect_blind_votes import collect_votes
from cli.p5hr_gate_report import main as gate_report_main
from cli.p5hr_summarize_blind_pref import main as summarize_blind_main


def force_preference_fail(pref_out: Path, collection: dict[str, object]) -> None:
    payload = json.loads(pref_out.read_text(encoding="utf-8")) if pref_out.exists() else {}
    payload["pass"] = False
    payload["collection_valid"] = False
    payload["collection_blockers"] = {
        "structurally_valid": collection.get("structurally_valid"),
        "meets_min_raters": collection.get("meets_min_raters"),
        "complete": collection.get("complete"),
        "require_complete": collection.get("require_complete"),
        "invalid_vote_count": collection.get("invalid_vote_count"),
        "duplicate_vote_count": collection.get("duplicate_vote_count"),
        "file_error_count": collection.get("file_error_count"),
    }
    pref_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect multiple blind preference CSVs, summarize votes, and re-run P5-HR gates.")
    parser.add_argument("--key", type=Path, default=Path("reports/p5hr_blind_pref/blind_key.csv"))
    parser.add_argument("--votes-dir", type=Path, default=Path("reports/p5hr_blind_pref/reviewer_votes"))
    parser.add_argument("--pattern", default="*.csv")
    parser.add_argument("--aggregate-out", type=Path, default=Path("reports/p5hr_blind_pref/votes_aggregate.csv"))
    parser.add_argument("--collection-out", type=Path, default=Path("reports/p5hr_blind_pref/vote_collection.json"))
    parser.add_argument("--pref-out", type=Path, default=Path("reports/p5hr_pref_eval.json"))
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--min-raters", type=int, default=1)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--gate-md", type=Path, default=Path("reports/p5hr_gate_report.md"))
    parser.add_argument("--gate-json", type=Path, default=Path("reports/p5hr_gate_report.json"))
    args = parser.parse_args(argv)

    collection = collect_votes(
        key_path=args.key,
        votes_dir=args.votes_dir,
        pattern=args.pattern,
        aggregate_out=args.aggregate_out,
        summary_out=args.collection_out,
        min_raters=args.min_raters,
        require_complete=not args.allow_partial,
    )
    summarize_code = summarize_blind_main(
        [
            "--key",
            str(args.key),
            "--votes",
            str(args.aggregate_out),
            "--out",
            str(args.pref_out),
            "--threshold",
            str(args.threshold),
        ]
    )
    collection_valid = bool(collection.get("valid"))
    if not collection_valid:
        force_preference_fail(args.pref_out, collection)
    gate_code = gate_report_main(
        [
            "--multidim",
            "reports/p5hr_multidim_eval_learning_plot.json",
            "--learning-generate",
            "reports/p5hr_learning_generator_plot_report.json",
            "--pref",
            str(args.pref_out),
            "--out-md",
            str(args.gate_md),
            "--out-json",
            str(args.gate_json),
        ]
    )
    pref = json.loads(args.pref_out.read_text(encoding="utf-8"))
    payload = {
        "collection_valid": collection_valid,
        "preference_pass": pref.get("pass"),
        "preference_rate": pref.get("preference_rate"),
        "pair_preference_rate": pref.get("pair_preference_rate"),
        "non_tie_votes": pref.get("non_tie_votes"),
        "pair_decided_count": pref.get("pair_decided_count"),
        "gate_pass": gate_code == 0,
    }
    print(json.dumps(payload, sort_keys=True))
    return 0 if collection_valid and summarize_code == 0 and gate_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
