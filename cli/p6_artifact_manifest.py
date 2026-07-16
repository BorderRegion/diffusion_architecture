from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_ARTIFACTS = [
    "manifests/p6_trajectories/p5hr_verified_v1_compressed_tokens.jsonl",
    "manifests/p6_trajectories/p5hr_verified_v1_compressed_index.json",
    "reports/p6_token_dataset_validation_compressed.json",
    "reports/p6_token_length_report.json",
    "reports/p6_token_replay_report.json",
    "reports/p6_deterministic_smoke_report.json",
    "configs/example_p6_action_transformer_smoke.yaml",
    "reports/p6_train_config_validation.json",
    "reports/p6_train_preflight.json",
    "reports/status_snapshot.json",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() and path.suffix == ".json" else {}


def inspect_artifact(path: Path) -> dict[str, Any]:
    exists = path.exists()
    payload = read_json(path)
    item = {
        "path": str(path),
        "exists": exists,
        "size_bytes": path.stat().st_size if exists else None,
        "sha256": sha256_file(path) if exists else None,
    }
    if payload:
        item["summary"] = {
            key: payload.get(key)
            for key in [
                "pass",
                "rows_checked",
                "count",
                "ready_to_launch",
                "valid_for_launch",
                "overall_status",
                "ready_for_training",
                "deterministic_data_ready",
                "max_length",
            ]
            if key in payload
        }
    return item


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P6 Artifact Manifest",
        "",
        f"- Pass: `{'YES' if payload['pass'] else 'NO'}`",
        f"- Artifact count: `{payload['artifact_count']}`",
        f"- Missing count: `{payload['missing_count']}`",
        "",
        "| Exists | Size | SHA256 | Path |",
        "|---|---:|---|---|",
    ]
    for item in payload["artifacts"]:
        lines.append(
            f"| {'YES' if item['exists'] else 'NO'} | {item['size_bytes']} | `{item['sha256']}` | `{item['path']}` |"
        )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write SHA256 manifest for P6 deterministic training artifacts.")
    parser.add_argument("--artifact", action="append", type=Path)
    parser.add_argument("--out-json", type=Path, default=Path("reports/p6_artifact_manifest.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p6_artifact_manifest.md"))
    args = parser.parse_args(argv)

    paths = args.artifact or [Path(item) for item in DEFAULT_ARTIFACTS]
    artifacts = [inspect_artifact(path) for path in paths]
    missing = [item for item in artifacts if not item["exists"]]
    payload = {
        "pass": not missing,
        "artifact_count": len(artifacts),
        "missing_count": len(missing),
        "artifacts": artifacts,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(json.dumps({"pass": payload["pass"], "artifact_count": len(artifacts), "missing_count": len(missing)}, sort_keys=True))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
