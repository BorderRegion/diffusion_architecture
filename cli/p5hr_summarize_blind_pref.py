from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def summarize_pair_majority(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    grouped: dict[str, list[bool]] = {}
    tie_pairs: set[str] = set()
    for row in rows:
        pair_id = str(row["pair_id"])
        ours_preferred = row["ours_preferred"]
        if ours_preferred is None:
            tie_pairs.add(pair_id)
            continue
        grouped.setdefault(pair_id, []).append(bool(ours_preferred))

    decided = []
    tied = []
    for pair_id, votes in sorted(grouped.items()):
        wins = sum(1 for vote in votes if vote)
        losses = len(votes) - wins
        if wins == losses:
            tied.append({"pair_id": pair_id, "ours_wins": wins, "baseline_wins": losses})
            continue
        decided.append(
            {
                "pair_id": pair_id,
                "ours_wins": wins,
                "baseline_wins": losses,
                "ours_preferred": wins > losses,
            }
        )
    for pair_id in sorted(tie_pairs - set(grouped)):
        tied.append({"pair_id": pair_id, "ours_wins": 0, "baseline_wins": 0})

    pair_wins = sum(1 for row in decided if row["ours_preferred"])
    pair_rate = float(pair_wins / max(1, len(decided)))
    return {
        "pair_decided_count": len(decided),
        "pair_tie_count": len(tied),
        "pair_ours_wins": int(pair_wins),
        "pair_preference_rate": pair_rate,
        "pair_majority_pass": bool(pair_rate >= float(threshold) and len(decided) > 0),
        "pair_rows": decided,
        "pair_ties": tied,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize randomized blind P5-HR preference votes.")
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--votes", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/p5hr_blind_pref_result.json"))
    parser.add_argument("--ours-method", default="ours_learning")
    parser.add_argument("--baseline-method", default="proc_complete_box")
    parser.add_argument("--threshold", type=float, default=0.60)
    args = parser.parse_args(argv)

    key = {row["pair_id"]: row for row in read_csv(args.key)}
    votes = read_csv(args.votes)
    usable = []
    for row in votes:
        pair_id = row.get("pair_id", "")
        preferred = row.get("preferred", "").strip().lower()
        if pair_id not in key or preferred not in {"a", "b", "tie"}:
            continue
        item = key[pair_id]
        if preferred == "tie":
            ours_preferred = None
        else:
            method = item[f"{preferred}_method"]
            ours_preferred = method == args.ours_method
        usable.append({"pair_id": pair_id, "preferred": preferred, "ours_preferred": ours_preferred})
    non_tie = [row for row in usable if row["ours_preferred"] is not None]
    wins = sum(1 for row in non_tie if row["ours_preferred"])
    rate = float(wins / max(1, len(non_tie)))
    pair_summary = summarize_pair_majority(usable, float(args.threshold))
    vote_pass = bool(rate >= float(args.threshold) and len(non_tie) > 0)
    payload = {
        "votes": len(votes),
        "usable_votes": len(usable),
        "non_tie_votes": len(non_tie),
        "ours_wins": int(wins),
        "preference_rate": rate,
        "threshold": float(args.threshold),
        "vote_preference_pass": vote_pass,
        "pass": bool(vote_pass and pair_summary["pair_majority_pass"]),
        "ours_method": args.ours_method,
        "baseline_method": args.baseline_method,
        "rows": usable,
        **pair_summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "pass": payload["pass"],
                "preference_rate": rate,
                "pair_preference_rate": payload["pair_preference_rate"],
                "non_tie_votes": len(non_tie),
                "pair_decided_count": payload["pair_decided_count"],
            },
            sort_keys=True,
        )
    )
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
