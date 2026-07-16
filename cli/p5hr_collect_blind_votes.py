from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


VALID_PREFERENCES = {"a", "b", "tie"}


@dataclass(frozen=True)
class VoteRow:
    pair_id: str
    preferred: str
    rater: str
    notes: str
    source_file: str


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), [dict(row) for row in reader]


def write_csv(path: Path, rows: Iterable[VoteRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["pair_id", "preferred", "rater", "notes", "source_file"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "pair_id": row.pair_id,
                    "preferred": row.preferred,
                    "rater": row.rater,
                    "notes": row.notes,
                    "source_file": row.source_file,
                }
            )


def discover_vote_files(votes_dir: Path, pattern: str, excluded: set[Path]) -> list[Path]:
    if not votes_dir.exists():
        return []
    files = []
    for path in sorted(votes_dir.glob(pattern)):
        resolved = path.resolve()
        if not path.is_file() or resolved in excluded:
            continue
        if path.name in {"blind_key.csv", "summary.csv"}:
            continue
        files.append(path)
    return files


def collect_votes(
    *,
    key_path: Path,
    votes_dir: Path,
    pattern: str,
    aggregate_out: Path,
    summary_out: Path,
    min_raters: int = 1,
    require_complete: bool = False,
) -> dict[str, object]:
    _, key_rows = read_csv(key_path)
    pair_ids = {row.get("pair_id", "") for row in key_rows if row.get("pair_id")}
    excluded = {key_path.resolve(), aggregate_out.resolve(), summary_out.resolve()}
    vote_files = discover_vote_files(votes_dir, pattern, excluded)

    collected: list[VoteRow] = []
    missing_votes: list[dict[str, str]] = []
    invalid_votes: list[dict[str, str]] = []
    duplicate_votes: list[dict[str, str]] = []
    file_errors: list[dict[str, str]] = []
    seen_by_rater: set[tuple[str, str]] = set()
    per_rater: dict[str, dict[str, int]] = {}
    input_rows = 0

    for path in vote_files:
        fieldnames, rows = read_csv(path)
        required = {"pair_id", "preferred"}
        missing_columns = sorted(required - set(fieldnames))
        if missing_columns:
            file_errors.append({"file": str(path), "error": f"missing columns: {missing_columns}"})
            continue
        fallback_rater = path.stem
        for index, row in enumerate(rows, start=2):
            input_rows += 1
            pair_id = row.get("pair_id", "").strip()
            preferred = row.get("preferred", "").strip().lower()
            rater = row.get("rater", "").strip() or fallback_rater
            notes = row.get("notes", "")
            per_rater.setdefault(rater, {"usable_votes": 0, "missing_votes": 0, "invalid_votes": 0})
            if not preferred:
                missing_votes.append({"file": str(path), "line": str(index), "pair_id": pair_id, "rater": rater})
                per_rater[rater]["missing_votes"] += 1
                continue
            if pair_id not in pair_ids:
                invalid_votes.append(
                    {
                        "file": str(path),
                        "line": str(index),
                        "pair_id": pair_id,
                        "rater": rater,
                        "error": "unknown pair_id",
                    }
                )
                per_rater[rater]["invalid_votes"] += 1
                continue
            if preferred not in VALID_PREFERENCES:
                invalid_votes.append(
                    {
                        "file": str(path),
                        "line": str(index),
                        "pair_id": pair_id,
                        "rater": rater,
                        "preferred": preferred,
                        "error": "preferred must be A, B, or tie",
                    }
                )
                per_rater[rater]["invalid_votes"] += 1
                continue
            key = (rater, pair_id)
            if key in seen_by_rater:
                duplicate_votes.append({"file": str(path), "line": str(index), "pair_id": pair_id, "rater": rater})
                per_rater[rater]["invalid_votes"] += 1
                continue
            seen_by_rater.add(key)
            per_rater[rater]["usable_votes"] += 1
            collected.append(
                VoteRow(
                    pair_id=pair_id,
                    preferred=preferred,
                    rater=rater,
                    notes=notes,
                    source_file=str(path),
                )
            )

    write_csv(aggregate_out, collected)
    covered_pairs = {row.pair_id for row in collected}
    valid_raters = {rater for rater, stats in per_rater.items() if stats["usable_votes"] > 0}
    complete = len(covered_pairs) == len(pair_ids)
    meets_min_raters = len(valid_raters) >= int(min_raters)
    structurally_valid = not file_errors and not invalid_votes and not duplicate_votes
    valid = structurally_valid and meets_min_raters and (complete or not require_complete)
    payload: dict[str, object] = {
        "valid": bool(valid),
        "structurally_valid": bool(structurally_valid),
        "key_pairs": len(pair_ids),
        "covered_pairs": len(covered_pairs),
        "complete": bool(complete),
        "require_complete": bool(require_complete),
        "min_raters": int(min_raters),
        "valid_rater_count": len(valid_raters),
        "meets_min_raters": bool(meets_min_raters),
        "vote_files": [str(path) for path in vote_files],
        "input_rows": input_rows,
        "usable_votes": len(collected),
        "missing_vote_count": len(missing_votes),
        "invalid_vote_count": len(invalid_votes),
        "duplicate_vote_count": len(duplicate_votes),
        "file_error_count": len(file_errors),
        "missing_pair_count": len(pair_ids - covered_pairs),
        "missing_pair_sample": sorted(pair_ids - covered_pairs)[:20],
        "per_rater": per_rater,
        "aggregate_out": str(aggregate_out),
        "file_errors": file_errors[:50],
        "invalid_votes": invalid_votes[:50],
        "duplicate_votes": duplicate_votes[:50],
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect and validate multiple P5-HR blind preference vote CSVs.")
    parser.add_argument("--key", type=Path, default=Path("reports/p5hr_blind_pref/blind_key.csv"))
    parser.add_argument("--votes-dir", type=Path, default=Path("reports/p5hr_blind_pref/reviewer_votes"))
    parser.add_argument("--pattern", default="*.csv")
    parser.add_argument("--aggregate-out", type=Path, default=Path("reports/p5hr_blind_pref/votes_aggregate.csv"))
    parser.add_argument("--summary-out", type=Path, default=Path("reports/p5hr_blind_pref/vote_collection.json"))
    parser.add_argument("--min-raters", type=int, default=1)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)

    payload = collect_votes(
        key_path=args.key,
        votes_dir=args.votes_dir,
        pattern=args.pattern,
        aggregate_out=args.aggregate_out,
        summary_out=args.summary_out,
        min_raters=args.min_raters,
        require_complete=args.require_complete,
    )
    print(
        json.dumps(
            {
                "valid": payload["valid"],
                "usable_votes": payload["usable_votes"],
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
