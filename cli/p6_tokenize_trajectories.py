from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from actions.schema import Action
from actions.tokenizer import ACTION_TYPE_IDS, ORIENTATION_IDS, TokenizedAction, decode_actions, encode_actions


def load_actions(path: Path) -> list[Action]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Action.from_json(item) for item in payload["actions"]]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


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
        "# P6 Tokenized Trajectory Report",
        "",
        f"- Index: `{payload['index']}`",
        f"- Trajectories: `{payload['trajectories']}`",
        f"- Token rows: `{payload['token_rows']}`",
        f"- Decode exact: `{'PASS' if payload['decode_exact'] else 'FAIL'}`",
        f"- Length mean/p95: `{payload['length']['mean']:.2f}` / `{payload['length']['p95']:.2f}`",
        "",
        "## Action Types",
        "",
    ]
    for key, value in payload["action_type_counts"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Vocab", ""])
    lines.append(f"- action_type_ids: `{payload['vocab']['action_type_ids']}`")
    lines.append(f"- orientation_ids: `{payload['vocab']['orientation_ids']}`")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tokenize P6 action trajectories into JSONL training records.")
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, default=Path("manifests/p6_trajectories/tokens.jsonl"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/p6_tokenized_trajectory_report.json"))
    parser.add_argument("--report-md", type=Path, default=Path("reports/p6_tokenized_trajectory_report.md"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    index = json.loads(args.index.read_text(encoding="utf-8"))
    rows = [row for row in index["rows"] if row.get("usable_for_smoke")]
    if int(args.limit) > 0:
        rows = rows[: int(args.limit)]
    token_rows: list[dict[str, Any]] = []
    lengths: list[int] = []
    action_counts: Counter[str] = Counter()
    material_counts: Counter[int] = Counter()
    decode_exact = True
    for row in rows:
        actions = load_actions(Path(row["action_path"]))
        tokens = encode_actions(actions)
        decoded = decode_actions(tokens)
        decode_exact = decode_exact and [action.to_json() for action in decoded] == [action.to_json() for action in actions]
        lengths.append(len(tokens))
        action_counts.update(action.type.value for action in actions)
        material_counts.update(int(action.material) for action in actions)
        token_rows.append(
            {
                "sample_id": row["sample_id"],
                "source_action_path": row["action_path"],
                "shape": row.get("shape"),
                "length": len(tokens),
                "tokens": [token.to_json() for token in tokens],
            }
        )
    write_jsonl(args.out_jsonl, token_rows)
    payload = {
        "index": str(args.index),
        "out_jsonl": str(args.out_jsonl),
        "trajectories": len(rows),
        "token_rows": len(token_rows),
        "decode_exact": bool(decode_exact),
        "length": summarize(lengths),
        "action_type_counts": dict(sorted(action_counts.items())),
        "material_counts": {str(k): int(v) for k, v in sorted(material_counts.items())},
        "vocab": {
            "action_type_ids": ACTION_TYPE_IDS,
            "orientation_ids": ORIENTATION_IDS,
        },
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.report_md, payload)
    print(json.dumps({"decode_exact": decode_exact, "trajectories": len(rows), "out_jsonl": str(args.out_jsonl)}, sort_keys=True))
    return 0 if decode_exact and token_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
