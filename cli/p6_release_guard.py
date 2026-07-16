from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_gate(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def blocking_items(gate: dict[str, Any]) -> list[str]:
    items = []
    for name, payload in gate.get("gates", {}).items():
        if not payload.get("pass"):
            blocker = payload.get("blocker") or "gate failed"
            items.append(f"{name}: {blocker}")
    return items


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P6 Release Guard",
        "",
        f"- P5-HR overall: `{'PASS' if payload['overall_pass'] else 'FAIL'}`",
        f"- P6 training release: `{'PASS' if payload['p6_training_release'] else 'FAIL'}`",
        f"- Release allowed: `{'YES' if payload['release_allowed'] else 'NO'}`",
        "",
        "## Blocking Items",
        "",
    ]
    blockers = payload["blocking_items"]
    if blockers:
        lines.extend(f"- {item}" for item in blockers)
    else:
        lines.append("- None.")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Guard P6 training behind the formal P5-HR gate report.")
    parser.add_argument("--gate", type=Path, default=Path("reports/p5hr_gate_report.json"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/p6_release_guard.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p6_release_guard.md"))
    args = parser.parse_args(argv)

    gate = load_gate(args.gate)
    overall_pass = bool(gate.get("overall_pass"))
    p6_training_release = bool(gate.get("p6_training_release"))
    release_allowed = overall_pass and p6_training_release
    payload: dict[str, Any] = {
        "gate_report": str(args.gate),
        "overall_pass": overall_pass,
        "p6_training_release": p6_training_release,
        "release_allowed": release_allowed,
        "blocking_items": blocking_items(gate),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(json.dumps({"release_allowed": release_allowed, "blocking_items": payload["blocking_items"]}, sort_keys=True))
    return 0 if release_allowed else 1


if __name__ == "__main__":
    raise SystemExit(main())
