from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a compact index for P6 trajectory reports.")
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("manifests/p6_trajectories/index.json"))
    parser.add_argument("--max-actions", type=int, default=5000)
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for report_path in args.reports:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        summaries[str(report_path)] = {
            "processed": report.get("processed"),
            "replay_exact": report.get("replay_exact"),
            "action_count": report.get("action_count"),
            "action_type_counts": report.get("action_type_counts"),
        }
        for row in report.get("rows", []):
            action_count = int(row["action_count"])
            rows.append(
                {
                    "sample_id": row["sample_id"],
                    "action_path": row["action_path"],
                    "shape": row.get("shape"),
                    "action_count": action_count,
                    "split_source_report": str(report_path),
                    "usable_for_smoke": bool(row.get("replay_exact") and action_count <= int(args.max_actions)),
                }
            )
    payload = {
        "schema_version": "litai.p6_trajectory_index.v1",
        "max_actions": int(args.max_actions),
        "count": len(rows),
        "usable_for_smoke": sum(1 for row in rows if row["usable_for_smoke"]),
        "summaries": summaries,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "count": payload["count"], "usable_for_smoke": payload["usable_for_smoke"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
