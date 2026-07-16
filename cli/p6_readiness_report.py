from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def exists_and_pass(path: Path, key: str = "pass") -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    payload = read_json(path)
    return bool(payload.get(key)), f"{key}={payload.get(key)}"


def check_token_length(path: Path, max_length: int) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    payload = read_json(path)
    coverage = payload.get("coverage", {}).get(str(max_length), {})
    covered_ratio = float(coverage.get("covered_ratio", 0.0))
    truncated = int(coverage.get("truncated", -1))
    return truncated == 0, f"max_length={max_length}, covered_ratio={covered_ratio:.4f}, truncated={truncated}"


def check_replay(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    payload = read_json(path)
    rows = payload.get("rows", [])
    if not rows:
        return False, "no replay rows"
    token_exact = all(bool(row.get("token_source_exact")) for row in rows)
    schematic_roundtrip = all(bool(row.get("schematic_roundtrip_match")) for row in rows)
    scores = [float(row.get("score", {}).get("score", 0.0)) for row in rows]
    mean_score = sum(scores) / max(1, len(scores))
    return token_exact and schematic_roundtrip, (
        f"rows={len(rows)}, token_exact={token_exact}, "
        f"schematic_roundtrip={schematic_roundtrip}, mean_score={mean_score:.6f}"
    )


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P6 Readiness Report",
        "",
        f"- Overall ready for P6 training: `{'YES' if payload['ready_for_training'] else 'NO'}`",
        f"- Release guard: `{'PASS' if payload['release_allowed'] else 'FAIL'}`",
        f"- Deterministic data path: `{'PASS' if payload['deterministic_data_ready'] else 'FAIL'}`",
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
    parser = argparse.ArgumentParser(description="Summarize whether P6 training is ready to start.")
    parser.add_argument("--release-guard", type=Path, default=Path("reports/p6_release_guard.json"))
    parser.add_argument("--deterministic-smoke", type=Path, default=Path("reports/p6_deterministic_smoke_report.json"))
    parser.add_argument("--token-validation", type=Path, default=Path("reports/p6_token_dataset_validation_compressed.json"))
    parser.add_argument("--dataset-smoke", type=Path, default=Path("reports/p6_token_dataset_smoke.json"))
    parser.add_argument("--length-report", type=Path, default=Path("reports/p6_token_length_report.json"))
    parser.add_argument("--token-replay", type=Path, default=Path("reports/p6_token_replay_report.json"))
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--out-json", type=Path, default=Path("reports/p6_readiness_report.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p6_readiness_report.md"))
    args = parser.parse_args(argv)

    checks: list[dict[str, Any]] = []
    release = read_json(args.release_guard) if args.release_guard.exists() else {}
    release_allowed = bool(release.get("release_allowed"))
    checks.append(
        {
            "name": "p5hr_release_guard",
            "pass": release_allowed,
            "evidence": f"release_allowed={release.get('release_allowed')}; blockers={release.get('blocking_items', [])}",
        }
    )
    for name, path in [
        ("deterministic_smoke", args.deterministic_smoke),
        ("token_validation", args.token_validation),
        ("dataset_smoke", args.dataset_smoke),
    ]:
        ok, evidence = exists_and_pass(path)
        checks.append({"name": name, "pass": ok, "evidence": evidence})
    ok, evidence = check_token_length(args.length_report, args.max_length)
    checks.append({"name": "token_length_coverage", "pass": ok, "evidence": evidence})
    ok, evidence = check_replay(args.token_replay)
    checks.append({"name": "token_replay_export", "pass": ok, "evidence": evidence})

    deterministic_data_ready = all(check["pass"] for check in checks if check["name"] != "p5hr_release_guard")
    ready_for_training = bool(release_allowed and deterministic_data_ready)
    blocking_items = []
    if not release_allowed:
        blocking_items.extend(release.get("blocking_items") or ["P5-HR release guard failed"])
    for check in checks:
        if check["name"] != "p5hr_release_guard" and not check["pass"]:
            blocking_items.append(f"{check['name']}: {check['evidence']}")
    payload = {
        "ready_for_training": ready_for_training,
        "release_allowed": release_allowed,
        "deterministic_data_ready": deterministic_data_ready,
        "max_length": int(args.max_length),
        "checks": checks,
        "blocking_items": blocking_items,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(json.dumps({"ready_for_training": ready_for_training, "blocking_items": blocking_items}, sort_keys=True))
    return 0 if ready_for_training else 1


if __name__ == "__main__":
    raise SystemExit(main())
