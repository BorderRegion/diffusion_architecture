from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from actions.executor import ActionExecutor, replay_actions, state_hash
from actions.trajectory_builder import build_macro_trajectory
from tests.test_structure_score import make_house


def write_md(path: Path, payload: dict) -> None:
    lines = [
        "# P6 Deterministic Prestudy Report",
        "",
        f"- Replay exact: `{'PASS' if payload['replay_exact'] else 'FAIL'}`",
        f"- Undo returns to empty: `{'PASS' if payload['undo_empty'] else 'FAIL'}`",
        f"- State hash deterministic: `{'PASS' if payload['hash_deterministic'] else 'FAIL'}`",
        f"- Action count: `{payload['action_count']}`",
        f"- Final hash: `{payload['final_hash']}`",
        "",
        "## Action Types",
        "",
    ]
    for key, value in payload["action_type_counts"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "This is P6 deterministic pre-research only: schema, executor, undo/replay/hash, and pseudo trajectory builder. No P6 model training was started.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write P6 deterministic pre-research evidence report.")
    parser.add_argument("--out-json", type=Path, default=Path("reports/p6_prestudy_report.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p6_prestudy_report.md"))
    args = parser.parse_args(argv)

    target = make_house(size=12).astype("int16")
    actions = build_macro_trajectory(target)
    replayed = replay_actions(target.shape, actions)
    executor = ActionExecutor(target.shape)
    final = executor.replay(actions)
    final_hash = executor.hash()
    deterministic_hash = state_hash(replayed)
    while executor.history:
        executor.undo()
    replay_exact = bool(((replayed > 0) == (target > 0)).all())
    payload = {
        "replay_exact": replay_exact,
        "undo_empty": bool((executor.state == 0).all()),
        "hash_deterministic": bool(final_hash == deterministic_hash == state_hash(final)),
        "final_hash": final_hash,
        "action_count": len(actions),
        "action_type_counts": dict(Counter(action.type.value for action in actions)),
        "training_started": False,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_md(args.out_md, payload)
    print(json.dumps({"pass": payload["replay_exact"] and payload["undo_empty"] and payload["hash_deterministic"], "action_count": len(actions)}, sort_keys=True))
    return 0 if payload["replay_exact"] and payload["undo_empty"] and payload["hash_deterministic"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
