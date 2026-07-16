from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from actions.compress import merge_column_runs
from actions.executor import replay_actions, state_hash
from actions.schema import Action
from cli.p6_build_trajectories import write_actions


def load_actions(path: Path) -> list[Action]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [Action.from_json(item) for item in payload["actions"]]


def summarize(values: list[int]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0, "p50": 0.0, "p95": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
    }


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P6 Compressed Trajectory Report",
        "",
        f"- Source index: `{payload['source_index']}`",
        f"- Samples: `{payload['processed']}`",
        f"- Replay exact: `{'PASS' if payload['replay_exact'] else 'FAIL'}`",
        f"- Mean length before/after: `{payload['before_length']['mean']:.2f}` / `{payload['after_length']['mean']:.2f}`",
        f"- Mean compression ratio: `{payload['compression_ratio_mean']:.4f}`",
        "",
        "## Action Types After Compression",
        "",
    ]
    for key, value in payload["action_type_counts"].items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compress P6 action trajectories with conservative macro merges.")
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/p6_trajectories_compressed"))
    parser.add_argument("--out-index", type=Path, default=Path("manifests/p6_trajectories/p5hr_verified_v1_compressed_index.json"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/p6_compressed_trajectory_report.json"))
    parser.add_argument("--report-md", type=Path, default=Path("reports/p6_compressed_trajectory_report.md"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    index = json.loads(args.index.read_text(encoding="utf-8"))
    rows = [row for row in index["rows"] if row.get("usable_for_smoke")]
    if int(args.limit) > 0:
        rows = rows[: int(args.limit)]
    out_rows: list[dict[str, Any]] = []
    before_lengths: list[int] = []
    after_lengths: list[int] = []
    type_counts: Counter[str] = Counter()
    all_exact = True
    for row in rows:
        actions = load_actions(Path(row["action_path"]))
        compressed = merge_column_runs(actions)
        shape = tuple(int(v) for v in row["shape"])
        before_state = replay_actions(shape, actions)
        after_state = replay_actions(shape, compressed)
        exact = bool(np.array_equal(before_state, after_state))
        all_exact = all_exact and exact
        before_lengths.append(len(actions))
        after_lengths.append(len(compressed))
        type_counts.update(action.type.value for action in compressed)
        action_path = args.out_dir / str(row["sample_id"])[:2] / str(row["sample_id"]) / "actions.json"
        write_actions(action_path, compressed)
        out_rows.append(
            {
                "sample_id": row["sample_id"],
                "action_path": str(action_path),
                "shape": list(shape),
                "action_count": len(compressed),
                "source_action_count": len(actions),
                "replay_exact": exact,
                "target_hash": state_hash(before_state),
                "replay_hash": state_hash(after_state),
                "usable_for_smoke": bool(exact),
            }
        )
    ratios = [after / before for before, after in zip(before_lengths, after_lengths) if before]
    compressed_index = {
        "schema_version": "litai.p6_trajectory_index.v1",
        "source_index": str(args.index),
        "count": len(out_rows),
        "usable_for_smoke": sum(1 for row in out_rows if row["usable_for_smoke"]),
        "rows": out_rows,
    }
    args.out_index.parent.mkdir(parents=True, exist_ok=True)
    args.out_index.write_text(json.dumps(compressed_index, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    payload = {
        "source_index": str(args.index),
        "out_index": str(args.out_index),
        "processed": len(out_rows),
        "replay_exact": bool(all_exact),
        "before_length": summarize(before_lengths),
        "after_length": summarize(after_lengths),
        "compression_ratio_mean": float(sum(ratios) / len(ratios)) if ratios else 0.0,
        "action_type_counts": dict(sorted(type_counts.items())),
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.report_md, payload)
    print(json.dumps({"processed": len(out_rows), "replay_exact": all_exact, "compression_ratio_mean": payload["compression_ratio_mean"]}, sort_keys=True))
    return 0 if all_exact and out_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
