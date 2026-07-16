from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

from cli import (
    p5hr_coordinator_handoff,
    p5hr_vote_status,
    p6_artifact_manifest,
    p6_readiness_report,
    p6_release_guard,
    p6_train_action_transformer,
    p6_train_preflight,
    p6_validate_train_config,
    status_snapshot,
)


StepMain = Callable[[list], int]


def run_step(name: str, fn: StepMain, args: list[str], allow_blocked: bool = True) -> dict[str, object]:
    try:
        code = int(fn(args))
        ok = code == 0 or allow_blocked
        return {"name": name, "code": code, "ok": ok, "error": None}
    except Exception as exc:  # pragma: no cover - defensive reporting path
        return {"name": name, "code": 99, "ok": False, "error": repr(exc)}


def write_markdown(path: Path, payload: dict[str, object]) -> None:
    lines = [
        "# Status Refresh",
        "",
        f"- Refresh completed: `{'YES' if payload['refresh_completed'] else 'NO'}`",
        f"- Overall status: `{payload['overall_status']}`",
        "",
        "| Step | Exit Code | OK | Error |",
        "|---|---:|---|---|",
    ]
    for step in payload["steps"]:
        lines.append(f"| {step['name']} | {step['code']} | {'YES' if step['ok'] else 'NO'} | {step['error'] or ''} |")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh all non-training P5-HR/P6 status reports.")
    parser.add_argument("--out-json", type=Path, default=Path("reports/status_refresh.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/status_refresh.md"))
    args = parser.parse_args(argv)

    steps = [
        run_step(
            "p5hr_vote_status",
            p5hr_vote_status.main,
            [
                "--key",
                "reports/p5hr_blind_pref/blind_key.csv",
                "--votes-dir",
                "reports/p5hr_blind_pref/reviewer_votes",
                "--min-raters",
                "1",
                "--out-json",
                "reports/p5hr_blind_pref/vote_status.json",
                "--out-md",
                "reports/p5hr_blind_pref/vote_status.md",
            ],
        ),
        run_step("p5hr_coordinator_handoff", p5hr_coordinator_handoff.main, []),
        run_step("p6_release_guard", p6_release_guard.main, []),
        run_step("p6_readiness_report", p6_readiness_report.main, []),
        run_step("p6_train_preflight", p6_train_preflight.main, []),
        run_step("p6_validate_train_config", p6_validate_train_config.main, []),
        run_step("p6_train_action_transformer_guard", p6_train_action_transformer.main, []),
        run_step("p6_artifact_manifest", p6_artifact_manifest.main, []),
        run_step("status_snapshot", status_snapshot.main, []),
    ]
    snapshot = json.loads(Path("reports/status_snapshot.json").read_text(encoding="utf-8")) if Path("reports/status_snapshot.json").exists() else {}
    refresh_completed = all(bool(step["ok"]) for step in steps)
    payload = {
        "refresh_completed": refresh_completed,
        "overall_status": snapshot.get("overall_status", "UNKNOWN"),
        "steps": steps,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(json.dumps({"refresh_completed": refresh_completed, "overall_status": payload["overall_status"]}, sort_keys=True))
    return 0 if refresh_completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
