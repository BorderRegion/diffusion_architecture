from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from actions.executor import replay_actions, state_hash
from actions.schema import Action
from actions.trajectory_builder import build_macro_trajectory


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_blocks(base: Path, sample: dict[str, Any]) -> np.ndarray:
    arrays = np.load(base / sample["blocks"]["path"], allow_pickle=False)
    try:
        coords = arrays["coords"].astype(np.int32)
        block_ids = arrays["block_ids"].astype(np.int16)
        patch_size = int(arrays["patch_size"][0])
    finally:
        arrays.close()
    grid = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
    if len(coords):
        grid[coords[:, 0], coords[:, 1], coords[:, 2]] = block_ids
    return grid


def write_actions(path: Path, actions: list[Action]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "litai.actions.v1",
        "actions": [action.to_json() for action in actions],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def summarize_counts(rows: list[dict[str, Any]]) -> dict[str, float]:
    values = [int(row["action_count"]) for row in rows]
    if not values:
        return {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": len(values),
        "mean": float(sum(values) / len(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P6 Trajectory Build Report",
        "",
        f"- Manifest: `{payload['manifest']}`",
        f"- Samples processed: `{payload['processed']}`",
        f"- Replay exact: `{'PASS' if payload['replay_exact'] else 'FAIL'}`",
        f"- Action count mean: `{payload['action_count']['mean']:.2f}`",
        f"- Action count min/max: `{payload['action_count']['min']}` / `{payload['action_count']['max']}`",
        "",
        "## Action Type Counts",
        "",
    ]
    for key, value in payload["action_type_counts"].items():
        lines.append(f"- {key}: `{value}`")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build deterministic P6 pseudo trajectories for manifest samples.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/p6_trajectories"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/p6_trajectory_report.json"))
    parser.add_argument("--report-md", type=Path, default=Path("reports/p6_trajectory_report.md"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    base = args.manifest.parent
    rows = [sample for sample in manifest["samples"] if str(sample["metadata"]["split"]) == str(args.split)]
    if int(args.limit) > 0:
        rows = rows[: int(args.limit)]
    out_rows: list[dict[str, Any]] = []
    type_counts: Counter[str] = Counter()
    all_exact = True
    for sample in rows:
        grid = load_blocks(base, sample)
        actions = build_macro_trajectory(grid)
        replayed = replay_actions(grid.shape, actions)
        exact = bool(np.array_equal(replayed, grid))
        all_exact = all_exact and exact
        action_path = args.out_dir / str(sample["sample_id"])[:2] / str(sample["sample_id"]) / "actions.json"
        write_actions(action_path, actions)
        type_counts.update(action.type.value for action in actions)
        out_rows.append(
            {
                "sample_id": str(sample["sample_id"]),
                "action_path": str(action_path),
                "shape": [int(v) for v in grid.shape],
                "action_count": len(actions),
                "replay_exact": exact,
                "target_hash": state_hash(grid),
                "replay_hash": state_hash(replayed),
            }
        )
    payload = {
        "manifest": str(args.manifest),
        "split": str(args.split),
        "limit": int(args.limit),
        "processed": len(out_rows),
        "replay_exact": bool(all_exact),
        "action_count": summarize_counts(out_rows),
        "action_type_counts": dict(sorted(type_counts.items())),
        "rows": out_rows,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.report_md, payload)
    print(json.dumps({"processed": len(out_rows), "replay_exact": all_exact, "action_count": payload["action_count"]}, sort_keys=True))
    return 0 if all_exact and out_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
