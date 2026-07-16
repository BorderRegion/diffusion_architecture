from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def check_tokens(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    if path.stat().st_size <= 0:
        return False, "empty"
    return True, f"exists size={path.stat().st_size}"


def check_length_coverage(length_report: Path, max_length: int) -> tuple[bool, str]:
    payload = read_json(length_report)
    coverage = payload.get("coverage", {}).get(str(max_length), {})
    if not coverage:
        return False, f"missing coverage for max_length={max_length}"
    truncated = int(coverage.get("truncated", -1))
    ratio = float(coverage.get("covered_ratio", 0.0))
    return truncated == 0, f"covered_ratio={ratio:.4f}, truncated={truncated}"


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P6 Training Preflight",
        "",
        f"- Ready to launch training: `{'YES' if payload['ready_to_launch'] else 'NO'}`",
        f"- Dry run only: `{'YES' if payload['dry_run_only'] else 'NO'}`",
        f"- Future train command: `{payload['future_train_command']}`",
        "",
        "## Checks",
        "",
        "| Check | Status | Evidence |",
        "|---|---|---|",
    ]
    for check in payload["checks"]:
        lines.append(f"| {check['name']} | {'PASS' if check['pass'] else 'FAIL'} | {check['evidence']} |")
    lines.extend(["", "## Blocking Items", ""])
    if payload["blocking_items"]:
        lines.extend(f"- {item}" for item in payload["blocking_items"])
    else:
        lines.append("- None.")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight P6 action-transformer training without launching training.")
    parser.add_argument("--readiness", type=Path, default=Path("reports/p6_readiness_report.json"))
    parser.add_argument("--tokens", type=Path, default=Path("manifests/p6_trajectories/p5hr_verified_v1_compressed_tokens.jsonl"))
    parser.add_argument("--length-report", type=Path, default=Path("reports/p6_token_length_report.json"))
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out-json", type=Path, default=Path("reports/p6_train_preflight.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p6_train_preflight.md"))
    args = parser.parse_args(argv)

    readiness = read_json(args.readiness)
    checks: list[dict[str, Any]] = []
    checks.append(
        {
            "name": "readiness_ready_for_training",
            "pass": bool(readiness.get("ready_for_training")),
            "evidence": (
                f"ready_for_training={readiness.get('ready_for_training')}; "
                f"release_allowed={readiness.get('release_allowed')}; "
                f"deterministic_data_ready={readiness.get('deterministic_data_ready')}"
            ),
        }
    )
    ok, evidence = check_tokens(args.tokens)
    checks.append({"name": "token_dataset_exists", "pass": ok, "evidence": evidence})
    ok, evidence = check_length_coverage(args.length_report, args.max_length)
    checks.append({"name": "max_length_full_coverage", "pass": ok, "evidence": evidence})
    checks.append(
        {
            "name": "batch_size_positive",
            "pass": int(args.batch_size) > 0,
            "evidence": f"batch_size={args.batch_size}",
        }
    )
    ready = all(bool(check["pass"]) for check in checks)
    future_command = (
        "PYTHONPATH=. python3 -m cli.p6_train_action_transformer "
        f"--tokens {args.tokens} --max-length {args.max_length} --batch-size {args.batch_size}"
    )
    blockers = [f"{check['name']}: {check['evidence']}" for check in checks if not check["pass"]]
    payload = {
        "ready_to_launch": bool(ready),
        "dry_run_only": True,
        "tokens": str(args.tokens),
        "max_length": int(args.max_length),
        "batch_size": int(args.batch_size),
        "future_train_command": future_command,
        "checks": checks,
        "blocking_items": blockers,
        "readiness_blocking_items": readiness.get("blocking_items", []),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(json.dumps({"ready_to_launch": ready, "blocking_items": blockers}, sort_keys=True))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
