from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P6 Action Transformer Launcher",
        "",
        f"- Launch allowed: `{'YES' if payload['launch_allowed'] else 'NO'}`",
        f"- Training started: `{'YES' if payload['training_started'] else 'NO'}`",
        f"- Reason: `{payload['reason']}`",
        "",
        "## Blocking Items",
        "",
    ]
    if payload["blocking_items"]:
        lines.extend(f"- {item}" for item in payload["blocking_items"])
    else:
        lines.append("- None.")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Guarded P6 action-transformer launcher. Does not train unless release is acknowledged.")
    parser.add_argument("--tokens", type=Path, default=Path("manifests/p6_trajectories/p5hr_verified_v1_compressed_tokens.jsonl"))
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--preflight", type=Path, default=Path("reports/p6_train_preflight.json"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/p6_train_action_transformer_blocked.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p6_train_action_transformer_blocked.md"))
    parser.add_argument("--acknowledge-release", action="store_true")
    args = parser.parse_args(argv)

    preflight = read_json(args.preflight)
    preflight_ready = bool(preflight.get("ready_to_launch"))
    blocking_items = list(preflight.get("blocking_items", []))
    config_matches = (
        str(args.tokens) == str(preflight.get("tokens"))
        and int(args.max_length) == int(preflight.get("max_length", -1))
        and int(args.batch_size) == int(preflight.get("batch_size", -1))
    )
    if not config_matches:
        blocking_items.append("launcher args do not match preflight tokens/max_length/batch_size")
    launch_allowed = bool(preflight_ready and config_matches and args.acknowledge_release)
    if not preflight_ready:
        reason = "preflight_not_ready"
    elif not config_matches:
        reason = "preflight_argument_mismatch"
    elif not args.acknowledge_release:
        reason = "release_not_acknowledged"
        blocking_items.append("pass --acknowledge-release after P5-HR release is formally approved")
    else:
        reason = "training_implementation_not_yet_enabled"
        blocking_items.append("actual action-transformer training implementation is intentionally not started by this guard")
        launch_allowed = False
    payload = {
        "launch_allowed": launch_allowed,
        "training_started": False,
        "reason": reason,
        "tokens": str(args.tokens),
        "max_length": int(args.max_length),
        "batch_size": int(args.batch_size),
        "preflight": str(args.preflight),
        "preflight_ready": preflight_ready,
        "acknowledge_release": bool(args.acknowledge_release),
        "blocking_items": blocking_items,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(json.dumps({"launch_allowed": launch_allowed, "training_started": False, "reason": reason}, sort_keys=True))
    return 0 if launch_allowed else 1


if __name__ == "__main__":
    raise SystemExit(main())
