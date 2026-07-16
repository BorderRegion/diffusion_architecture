from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def compact(payload: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    return {key: payload.get(key) for key in keys}


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Litai Status Snapshot",
        "",
        f"- Overall status: `{payload['overall_status']}`",
        f"- P5-HR accepted: `{'YES' if payload['p5hr']['accepted'] else 'NO'}`",
        f"- P6 deterministic data ready: `{'YES' if payload['p6']['deterministic_data_ready'] else 'NO'}`",
        (
            "- P6 artifact manifest pass: "
            f"`{'YES' if payload['p6']['artifacts'].get('pass') else 'NO'}` "
            f"({payload['p6']['artifacts'].get('missing_count')} missing / "
            f"{payload['p6']['artifacts'].get('artifact_count')} total)"
        ),
        f"- P6 training released: `{'YES' if payload['p6']['training_released'] else 'NO'}`",
        f"- P6 launcher training started: `{'YES' if payload['p6']['training_started'] else 'NO'}`",
        "",
        "## Blocking Summary",
        "",
    ]
    if payload["blocking_summary"]:
        lines.extend(f"- {item}" for item in payload["blocking_summary"])
    else:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Vote Status",
            "",
            f"- Status: `{payload['votes']['status']}`",
            f"- Covered pairs: `{payload['votes']['covered_pairs']}` / `{payload['votes']['key_pairs']}`",
            f"- Preference rate: `{payload['votes']['preference_rate']}`",
            f"- Pair-majority rate: `{payload['votes']['pair_preference_rate']}`",
            "",
            "## Next Commands",
            "",
            "Process returned votes and refresh status:",
            "",
            "```bash",
            payload["next_commands"]["process_returned_votes"],
            "```",
            "",
            "Import returned reviewer packet:",
            "",
            "```bash",
            payload["next_commands"]["import_votes"],
            "```",
            "",
            "Finalize votes:",
            "",
            "```bash",
            payload["next_commands"]["finalize_votes"],
            "```",
            "",
            "Refresh release checks:",
            "",
            "```bash",
            payload["next_commands"]["refresh_release_checks"],
            "```",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a compact P5-HR/P6 continuation status snapshot.")
    parser.add_argument("--out-json", type=Path, default=Path("reports/status_snapshot.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/status_snapshot.md"))
    args = parser.parse_args(argv)

    gate = read_json(Path("reports/p5hr_gate_report.json"))
    pref = read_json(Path("reports/p5hr_pref_eval.json"))
    vote_status = read_json(Path("reports/p5hr_blind_pref/vote_status.json"))
    handoff = read_json(Path("reports/p5hr_coordinator_handoff.json"))
    release = read_json(Path("reports/p6_release_guard.json"))
    readiness = read_json(Path("reports/p6_readiness_report.json"))
    preflight = read_json(Path("reports/p6_train_preflight.json"))
    config = read_json(Path("reports/p6_train_config_validation.json"))
    launcher = read_json(Path("reports/p6_train_action_transformer_blocked.json"))
    artifacts = read_json(Path("reports/p6_artifact_manifest.json"))

    p5hr_accepted = bool(gate.get("overall_pass"))
    p6_released = bool(gate.get("p6_training_release") and release.get("release_allowed"))
    deterministic_ready = bool(readiness.get("deterministic_data_ready"))
    training_started = bool(launcher.get("training_started"))
    blocking = []
    if not p5hr_accepted:
        blocking.append("P5-HR gate is not accepted.")
    if vote_status.get("status") != "READY_TO_FINALIZE":
        blocking.append(
            f"Vote collection is {vote_status.get('status')}; covered {vote_status.get('covered_pairs')}/{vote_status.get('key_pairs')} pairs."
        )
    blocking.extend(release.get("blocking_items", []))
    if not bool(preflight.get("ready_to_launch")):
        blocking.extend(preflight.get("blocking_items", []))
    if artifacts and not bool(artifacts.get("pass")):
        blocking.append(f"P6 artifact manifest has {artifacts.get('missing_count')} missing artifacts.")

    payload = {
        "overall_status": "READY_FOR_P6_TRAINING" if p6_released and bool(preflight.get("ready_to_launch")) else "BLOCKED_WAITING_FOR_PREFERENCE",
        "p5hr": {
            "accepted": p5hr_accepted,
            "gate": compact(gate, ["overall_pass", "p6_training_release"]),
            "handoff": compact(handoff, ["status", "ready_to_finalize", "ready_to_release_p6"]),
        },
        "votes": {
            "status": vote_status.get("status"),
            "covered_pairs": vote_status.get("covered_pairs"),
            "key_pairs": vote_status.get("key_pairs"),
            "preference_rate": pref.get("preference_rate"),
            "pair_preference_rate": pref.get("pair_preference_rate"),
            "pair_majority_pass": pref.get("pair_majority_pass"),
            "pass": pref.get("pass"),
        },
        "p6": {
            "deterministic_data_ready": deterministic_ready,
            "training_released": p6_released,
            "readiness": compact(readiness, ["ready_for_training", "release_allowed", "deterministic_data_ready"]),
            "preflight": compact(preflight, ["ready_to_launch", "dry_run_only"]),
            "config": compact(config, ["valid_for_launch"]),
            "launcher": compact(launcher, ["launch_allowed", "training_started", "reason"]),
            "artifacts": compact(artifacts, ["pass", "artifact_count", "missing_count"]),
            "training_started": training_started,
        },
        "blocking_summary": sorted(set(blocking)),
        "next_commands": {
            "process_returned_votes": (
                "PYTHONPATH=. python3 -m cli.process_returned_votes "
                "<returned_votes_or_packet.zip> --refresh"
            ),
            "import_votes": (
                "PYTHONPATH=. python3 -m cli.p5hr_import_reviewer_votes "
                "<returned_votes_or_packet.zip> --out-dir reports/p5hr_blind_pref/reviewer_votes "
                "--summary-out reports/p5hr_blind_pref/import_summary.json"
            ),
            "finalize_votes": (
                "PYTHONPATH=. python3 -m cli.p5hr_finalize_multi_preference "
                "--key reports/p5hr_blind_pref/blind_key.csv "
                "--votes-dir reports/p5hr_blind_pref/reviewer_votes "
                "--aggregate-out reports/p5hr_blind_pref/votes_aggregate.csv "
                "--collection-out reports/p5hr_blind_pref/vote_collection.json "
                "--pref-out reports/p5hr_pref_eval.json "
                "--threshold 0.60 --min-raters 1 "
                "--gate-md reports/p5hr_gate_report.md --gate-json reports/p5hr_gate_report.json"
            ),
            "refresh_release_checks": (
                "PYTHONPATH=. python3 -m cli.p6_release_guard && "
                "PYTHONPATH=. python3 -m cli.p6_readiness_report && "
                "PYTHONPATH=. python3 -m cli.p6_train_preflight && "
                "PYTHONPATH=. python3 -m cli.p6_artifact_manifest && "
                "PYTHONPATH=. python3 -m cli.status_snapshot"
            ),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(json.dumps({"overall_status": payload["overall_status"], "blocking_summary": payload["blocking_summary"]}, sort_keys=True))
    return 0 if payload["overall_status"] == "READY_FOR_P6_TRAINING" else 1


if __name__ == "__main__":
    raise SystemExit(main())
