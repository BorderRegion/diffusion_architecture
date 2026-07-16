from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def as_bool(value: Any) -> bool:
    return bool(value) if value is not None else False


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    bundle = read_json(args.bundle_summary)
    packets = read_json(args.packet_summary)
    vote_status = read_json(args.vote_status)
    pref = read_json(args.pref_eval)
    gate = read_json(args.gate_report)
    packet_rows = packets.get("packets", [])
    missing_pairs = int(vote_status.get("key_pairs", 0)) - int(vote_status.get("covered_pairs", 0))
    finalization_command = vote_status.get("finalization_command") or (
        "PYTHONPATH=. python3 -m cli.p5hr_finalize_multi_preference "
        "--key reports/p5hr_blind_pref/blind_key.csv "
        "--votes-dir reports/p5hr_blind_pref/reviewer_votes "
        "--aggregate-out reports/p5hr_blind_pref/votes_aggregate.csv "
        "--collection-out reports/p5hr_blind_pref/vote_collection.json "
        "--pref-out reports/p5hr_pref_eval.json "
        "--threshold 0.60 "
        "--min-raters 1 "
        "--gate-md reports/p5hr_gate_report.md "
        "--gate-json reports/p5hr_gate_report.json"
    )
    payload = {
        "status": vote_status.get("status", "UNKNOWN"),
        "reviewer_zip": bundle.get("reviewer_zip"),
        "coordinator_zip": bundle.get("coordinator_zip"),
        "packet_count": int(packets.get("packet_count", 0)),
        "packets": packet_rows,
        "vote_status_path": str(args.vote_status),
        "vote_status": {
            "covered_pairs": int(vote_status.get("covered_pairs", 0)),
            "key_pairs": int(vote_status.get("key_pairs", 0)),
            "missing_pairs": max(0, missing_pairs),
            "valid_rater_count": int(vote_status.get("valid_rater_count", 0)),
            "usable_votes": int(vote_status.get("usable_votes", 0)),
            "valid": as_bool(vote_status.get("valid")),
        },
        "preference": {
            "threshold": float(pref.get("threshold", 0.60)),
            "pass": as_bool(pref.get("pass")),
            "preference_rate": float(pref.get("preference_rate", 0.0)),
            "pair_preference_rate": pref.get("pair_preference_rate"),
        },
        "gate": {
            "overall_pass": as_bool(gate.get("overall_pass")),
            "p6_training_release": as_bool(gate.get("p6_training_release")),
        },
        "commands": {
            "import_votes": (
                "PYTHONPATH=. python3 -m cli.p5hr_import_reviewer_votes "
                "<returned_votes_or_packet.zip> "
                "--out-dir reports/p5hr_blind_pref/reviewer_votes "
                "--summary-out reports/p5hr_blind_pref/import_summary.json"
            ),
            "vote_status": (
                "PYTHONPATH=. python3 -m cli.p5hr_vote_status "
                "--key reports/p5hr_blind_pref/blind_key.csv "
                "--votes-dir reports/p5hr_blind_pref/reviewer_votes "
                "--min-raters 1 "
                "--out-json reports/p5hr_blind_pref/vote_status.json "
                "--out-md reports/p5hr_blind_pref/vote_status.md"
            ),
            "finalize": finalization_command,
            "release_guard": (
                "PYTHONPATH=. python3 -m cli.p6_release_guard "
                "--gate reports/p5hr_gate_report.json "
                "--out-json reports/p6_release_guard.json "
                "--out-md reports/p6_release_guard.md"
            ),
        },
    }
    payload["ready_to_finalize"] = payload["vote_status"]["valid"]
    payload["ready_to_release_p6"] = payload["gate"]["overall_pass"] and payload["gate"]["p6_training_release"]
    return payload


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    vote = payload["vote_status"]
    pref = payload["preference"]
    gate = payload["gate"]
    lines = [
        "# P5-HR Coordinator Handoff",
        "",
        f"- Vote status: `{payload['status']}`",
        f"- Ready to finalize votes: `{'YES' if payload['ready_to_finalize'] else 'NO'}`",
        f"- P5-HR gate overall: `{'PASS' if gate['overall_pass'] else 'FAIL'}`",
        f"- P6 training release: `{'PASS' if gate['p6_training_release'] else 'FAIL'}`",
        "",
        "## Distribution",
        "",
        f"- General reviewer zip: `{payload.get('reviewer_zip')}`",
        f"- Coordinator zip: `{payload.get('coordinator_zip')}`",
        f"- Per-reviewer packet count: `{payload['packet_count']}`",
    ]
    if payload["packets"]:
        lines.extend(["", "| Reviewer | Zip | Pairs |", "|---|---|---:|"])
        for packet in payload["packets"]:
            lines.append(f"| {packet.get('reviewer')} | `{packet.get('zip')}` | {packet.get('pairs')} |")
    lines.extend(
        [
            "",
            "## Vote Coverage",
            "",
            f"- Covered pairs: `{vote['covered_pairs']}` / `{vote['key_pairs']}`",
            f"- Missing pairs: `{vote['missing_pairs']}`",
            f"- Valid raters: `{vote['valid_rater_count']}`",
            f"- Usable votes: `{vote['usable_votes']}`",
            f"- Preference threshold: `{pref['threshold']}`",
            f"- Last vote-level preference rate: `{pref['preference_rate']}`",
            f"- Last pair-majority preference rate: `{pref['pair_preference_rate']}`",
            "",
            "## Commands",
            "",
            "Import returned reviewer files:",
            "",
            "```bash",
            payload["commands"]["import_votes"],
            "```",
            "",
            "Check vote status:",
            "",
            "```bash",
            payload["commands"]["vote_status"],
            "```",
            "",
            "Finalize returned votes and regenerate gates:",
            "",
            "```bash",
            payload["commands"]["finalize"],
            "```",
            "",
            "Check P6 release guard after finalization:",
            "",
            "```bash",
            payload["commands"]["release_guard"],
            "```",
            "",
            "## Current Decision",
            "",
            "P6 training remains blocked until the P5-HR gate passes and the release guard returns exit code 0.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a coordinator handoff report for P5-HR blind preference collection.")
    parser.add_argument("--bundle-summary", type=Path, default=Path("reports/p5hr_blind_pref_bundle/bundle_summary.json"))
    parser.add_argument("--packet-summary", type=Path, default=Path("reports/p5hr_blind_pref_reviewer_packets_sample/packet_summary.json"))
    parser.add_argument("--vote-status", type=Path, default=Path("reports/p5hr_blind_pref/vote_status.json"))
    parser.add_argument("--pref-eval", type=Path, default=Path("reports/p5hr_pref_eval.json"))
    parser.add_argument("--gate-report", type=Path, default=Path("reports/p5hr_gate_report.json"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/p5hr_coordinator_handoff.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p5hr_coordinator_handoff.md"))
    args = parser.parse_args(argv)

    payload = build_payload(args)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "ready_to_finalize": payload["ready_to_finalize"],
                "ready_to_release_p6": payload["ready_to_release_p6"],
                "missing_pairs": payload["vote_status"]["missing_pairs"],
            },
            sort_keys=True,
        )
    )
    return 0 if payload["ready_to_release_p6"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
