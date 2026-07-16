from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_scalar(value: str) -> Any:
    value = value.strip()
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def read_simple_yaml(path: Path) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, sep, value = line.strip().partition(":")
        if not sep:
            raise ValueError(f"invalid line: {raw}")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value.strip() == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = parse_scalar(value)
    return root


def get_nested(payload: dict[str, Any], dotted: str) -> Any:
    current: Any = payload
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def check_required(config: dict[str, Any], keys: list[str]) -> list[dict[str, Any]]:
    checks = []
    for key in keys:
        value = get_nested(config, key)
        checks.append({"name": f"required:{key}", "pass": value is not None, "evidence": str(value)})
    return checks


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P6 Train Config Validation",
        "",
        f"- Config valid for launch: `{'YES' if payload['valid_for_launch'] else 'NO'}`",
        f"- Config file: `{payload['config']}`",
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
    parser = argparse.ArgumentParser(description="Validate P6 action-transformer train config against current readiness reports.")
    parser.add_argument("--config", type=Path, default=Path("configs/example_p6_action_transformer_smoke.yaml"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/p6_train_config_validation.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p6_train_config_validation.md"))
    args = parser.parse_args(argv)

    config = read_simple_yaml(args.config)
    checks = check_required(
        config,
        [
            "seed",
            "data.tokens",
            "data.max_length",
            "data.batch_size",
            "model.type",
            "train.max_steps",
            "guards.readiness",
            "guards.release_guard",
            "guards.length_report",
        ],
    )
    tokens = Path(str(get_nested(config, "data.tokens") or ""))
    checks.append({"name": "tokens_exist", "pass": tokens.exists() and tokens.stat().st_size > 0, "evidence": str(tokens)})
    max_length = int(get_nested(config, "data.max_length") or 0)
    batch_size = int(get_nested(config, "data.batch_size") or 0)
    checks.append({"name": "max_length_positive", "pass": max_length > 0, "evidence": str(max_length)})
    checks.append({"name": "batch_size_positive", "pass": batch_size > 0, "evidence": str(batch_size)})

    readiness_path = Path(str(get_nested(config, "guards.readiness") or ""))
    release_path = Path(str(get_nested(config, "guards.release_guard") or ""))
    length_path = Path(str(get_nested(config, "guards.length_report") or ""))
    readiness = read_json(readiness_path)
    release = read_json(release_path)
    length = read_json(length_path)
    checks.append({"name": "readiness_ready_for_training", "pass": bool(readiness.get("ready_for_training")), "evidence": str(readiness.get("ready_for_training"))})
    checks.append({"name": "release_guard_allowed", "pass": bool(release.get("release_allowed")), "evidence": str(release.get("release_allowed"))})
    coverage = length.get("coverage", {}).get(str(max_length), {})
    checks.append(
        {
            "name": "length_coverage",
            "pass": int(coverage.get("truncated", -1)) == 0,
            "evidence": f"max_length={max_length}, coverage={coverage}",
        }
    )
    valid = all(bool(check["pass"]) for check in checks)
    payload = {
        "config": str(args.config),
        "valid_for_launch": bool(valid),
        "config_payload": config,
        "checks": checks,
        "blocking_items": [f"{check['name']}: {check['evidence']}" for check in checks if not check["pass"]],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(json.dumps({"valid_for_launch": valid, "blocking_items": payload["blocking_items"]}, sort_keys=True))
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
