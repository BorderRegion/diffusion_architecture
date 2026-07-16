from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from actions.executor import replay_actions, state_hash
from actions.schema import Action
from actions.tokenizer import TokenizedAction, decode_actions


def load_source_actions(path: Path) -> list[Action]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [Action.from_json(item) for item in payload["actions"]]


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P6 Token Dataset Validation",
        "",
        f"- Token JSONL: `{payload['token_jsonl']}`",
        f"- Rows checked: `{payload['rows_checked']}`",
        f"- Decode replay exact: `{'PASS' if payload['pass'] else 'FAIL'}`",
        f"- Failures: `{len(payload['failures'])}`",
        "",
    ]
    if payload["failures"]:
        lines.append("## Failures")
        lines.append("")
        for failure in payload["failures"][:20]:
            lines.append(f"- {failure}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate P6 token JSONL can decode and replay exactly.")
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("reports/p6_token_dataset_validation.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p6_token_dataset_validation.md"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    failures: list[dict[str, Any]] = []
    checked = 0
    for row in iter_jsonl(args.tokens):
        if int(args.limit) > 0 and checked >= int(args.limit):
            break
        tokens = [TokenizedAction.from_json(item) for item in row["tokens"]]
        decoded = decode_actions(tokens)
        shape = tuple(int(v) for v in row["shape"])
        decoded_state = replay_actions(shape, decoded)
        source_actions = load_source_actions(Path(row["source_action_path"]))
        source_state = replay_actions(shape, source_actions)
        exact = bool(np.array_equal(decoded_state, source_state))
        checked += 1
        if not exact:
            failures.append(
                {
                    "sample_id": row.get("sample_id"),
                    "decoded_hash": state_hash(decoded_state),
                    "source_hash": state_hash(source_state),
                    "length": row.get("length"),
                }
            )
            if len(failures) >= 20:
                break
    payload = {
        "token_jsonl": str(args.tokens),
        "rows_checked": checked,
        "pass": bool(checked > 0 and not failures),
        "failures": failures,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.out_md, payload)
    print(json.dumps({"pass": payload["pass"], "rows_checked": checked, "failures": len(failures)}, sort_keys=True))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
