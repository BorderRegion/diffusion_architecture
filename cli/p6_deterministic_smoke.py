from __future__ import annotations

import argparse
import json
from pathlib import Path

from cli.p6_build_trajectories import main as build_main
from cli.p6_compress_trajectories import main as compress_main
from cli.p6_replay_tokens import main as replay_main
from cli.p6_token_dataset_smoke import main as dataset_smoke_main
from cli.p6_token_length_report import main as length_main
from cli.p6_tokenize_trajectories import main as tokenize_main
from cli.p6_validate_token_dataset import main as validate_tokens_main
from cli.p6_validate_trajectories import main as validate_trajectories_main


def run_step(name: str, fn, argv: list[str]) -> dict[str, object]:
    code = fn(argv)
    return {"name": name, "code": int(code), "pass": code == 0}


def write_report(path: Path, payload: dict) -> None:
    lines = [
        "# P6 Deterministic Smoke",
        "",
        f"- Overall: `{'PASS' if payload['pass'] else 'FAIL'}`",
        f"- Manifest: `{payload['manifest']}`",
        f"- Work dir: `{payload['work_dir']}`",
        "",
        "| Step | Status |",
        "|---|---|",
    ]
    for step in payload["steps"]:
        lines.append(f"| {step['name']} | {'PASS' if step['pass'] else 'FAIL'} |")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the P6 deterministic non-training smoke pipeline.")
    parser.add_argument("--manifest", type=Path, default=Path("manifests/p5hr_verified_v1/manifest.json"))
    parser.add_argument("--work-dir", type=Path, default=Path("reports/p6_deterministic_smoke"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--report-json", type=Path, default=Path("reports/p6_deterministic_smoke_report.json"))
    parser.add_argument("--report-md", type=Path, default=Path("reports/p6_deterministic_smoke_report.md"))
    args = parser.parse_args(argv)

    work = args.work_dir
    raw_report = work / "raw_report.json"
    raw_md = work / "raw_report.md"
    raw_dir = work / "raw_actions"
    raw_index = work / "raw_index.json"
    compressed_dir = work / "compressed_actions"
    compressed_index = work / "compressed_index.json"
    compressed_report = work / "compressed_report.json"
    compressed_md = work / "compressed_report.md"
    tokens = work / "tokens.jsonl"
    token_report = work / "token_report.json"
    token_md = work / "token_report.md"
    token_validation = work / "token_validation.json"
    token_validation_md = work / "token_validation.md"
    trajectory_validation = work / "trajectory_validation.json"
    trajectory_validation_md = work / "trajectory_validation.md"
    dataset_smoke = work / "dataset_smoke.json"
    length_json = work / "length_report.json"
    length_md = work / "length_report.md"
    replay_dir = work / "replay"
    replay_json = work / "replay_report.json"
    replay_md = work / "replay_report.md"

    steps = [
        run_step(
            "build_trajectories",
            build_main,
            [
                "--manifest",
                str(args.manifest),
                "--out-dir",
                str(raw_dir),
                "--report-json",
                str(raw_report),
                "--report-md",
                str(raw_md),
                "--split",
                str(args.split),
                "--limit",
                str(args.limit),
            ],
        ),
    ]
    raw_payload = json.loads(raw_report.read_text(encoding="utf-8"))
    raw_index.write_text(
        json.dumps(
            {
                "schema_version": "litai.p6_trajectory_index.v1",
                "count": raw_payload["processed"],
                "usable_for_smoke": raw_payload["processed"],
                "rows": [
                    {
                        "sample_id": row["sample_id"],
                        "action_path": row["action_path"],
                        "shape": row["shape"],
                        "action_count": row["action_count"],
                        "usable_for_smoke": row["replay_exact"],
                    }
                    for row in raw_payload["rows"]
                ],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    steps.extend(
        [
            run_step(
                "compress",
                compress_main,
                [
                    "--index",
                    str(raw_index),
                    "--out-dir",
                    str(compressed_dir),
                    "--out-index",
                    str(compressed_index),
                    "--report-json",
                    str(compressed_report),
                    "--report-md",
                    str(compressed_md),
                ],
            ),
            run_step(
                "tokenize",
                tokenize_main,
                [
                    "--index",
                    str(compressed_index),
                    "--out-jsonl",
                    str(tokens),
                    "--report-json",
                    str(token_report),
                    "--report-md",
                    str(token_md),
                ],
            ),
            run_step(
                "validate_tokens",
                validate_tokens_main,
                ["--tokens", str(tokens), "--out-json", str(token_validation), "--out-md", str(token_validation_md)],
            ),
            run_step(
                "validate_intermediate",
                validate_trajectories_main,
                [
                    "--trajectory-report",
                    str(compressed_index),
                    "--out-json",
                    str(trajectory_validation),
                    "--out-md",
                    str(trajectory_validation_md),
                    "--sample-limit",
                    str(args.limit),
                    "--step-stride",
                    "32",
                ],
            ),
            run_step(
                "dataset_batch",
                dataset_smoke_main,
                [
                    "--tokens",
                    str(tokens),
                    "--out",
                    str(dataset_smoke),
                    "--limit",
                    str(args.limit),
                    "--batch-size",
                    str(args.batch_size),
                    "--max-length",
                    str(args.max_length),
                ],
            ),
            run_step(
                "length_report",
                length_main,
                ["--tokens", str(tokens), "--out-json", str(length_json), "--out-md", str(length_md)],
            ),
            run_step(
                "replay_export",
                replay_main,
                [
                    "--tokens",
                    str(tokens),
                    "--out-dir",
                    str(replay_dir),
                    "--report-json",
                    str(replay_json),
                    "--report-md",
                    str(replay_md),
                    "--limit",
                    str(min(int(args.limit), 4)),
                ],
            ),
        ]
    )
    payload = {
        "pass": all(step["pass"] for step in steps),
        "manifest": str(args.manifest),
        "work_dir": str(work),
        "split": str(args.split),
        "limit": int(args.limit),
        "steps": steps,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.report_md, payload)
    print(json.dumps({"pass": payload["pass"], "steps": steps}, sort_keys=True))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
