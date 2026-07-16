from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_votes(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def write_template(path: Path, pairs: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["pair_id", "left_id", "right_id", "left_method", "right_method", "preferred", "rater", "notes"],
        )
        writer.writeheader()
        for idx in range(int(pairs)):
            writer.writerow(
                {
                    "pair_id": f"pair_{idx:03d}",
                    "left_id": "",
                    "right_id": "",
                    "left_method": "",
                    "right_method": "",
                    "preferred": "",
                    "rater": "",
                    "notes": "",
                }
            )


def summarize(votes: list[dict[str, str]], ours_method: str, baseline_method: str) -> dict[str, object]:
    usable = []
    for row in votes:
        pref = str(row.get("preferred", "")).strip()
        if pref not in {"left", "right", "tie", "ours", "baseline"}:
            continue
        left = str(row.get("left_method", "")).strip()
        right = str(row.get("right_method", "")).strip()
        if pref == "ours":
            ours = True
        elif pref == "baseline":
            ours = False
        elif pref == "tie":
            ours = None
        elif pref == "left":
            ours = left == ours_method and right == baseline_method
        else:
            ours = right == ours_method and left == baseline_method
        usable.append({"pair_id": row.get("pair_id"), "ours_preferred": ours})
    non_tie = [row for row in usable if row["ours_preferred"] is not None]
    ours_wins = sum(1 for row in non_tie if row["ours_preferred"])
    preference_rate = float(ours_wins / max(1, len(non_tie)))
    return {
        "votes": len(votes),
        "usable_votes": len(usable),
        "non_tie_votes": len(non_tie),
        "ours_wins": int(ours_wins),
        "preference_rate": preference_rate,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create or summarize P5-HR paired human preference records.")
    parser.add_argument("--template", type=Path, help="Write an empty blind-pair CSV template.")
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--votes", type=Path, help="Summarize a filled preference CSV.")
    parser.add_argument("--out", type=Path, default=Path("reports/p5hr_pref_eval.json"))
    parser.add_argument("--ours-method", default="ours_learning")
    parser.add_argument("--baseline-method", default="proc_complete_box")
    parser.add_argument("--threshold", type=float, default=0.60)
    args = parser.parse_args(argv)

    if args.template:
        write_template(args.template, int(args.pairs))
    if not args.votes:
        print(json.dumps({"template": None if args.template is None else str(args.template)}, sort_keys=True))
        return 0
    summary = summarize(read_votes(args.votes), args.ours_method, args.baseline_method)
    payload = {
        **summary,
        "ours_method": args.ours_method,
        "baseline_method": args.baseline_method,
        "threshold": float(args.threshold),
        "pass": bool(float(summary["preference_rate"]) >= float(args.threshold)),
        "votes_path": str(args.votes),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"pass": payload["pass"], "preference_rate": payload["preference_rate"]}, sort_keys=True))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
