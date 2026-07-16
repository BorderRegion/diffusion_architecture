from __future__ import annotations

import argparse
import json
from pathlib import Path

from cli import p5hr_finalize_multi_preference, p5hr_import_reviewer_votes, refresh_status


def run_step(name: str, fn, args: list[str], allow_blocked: bool = False) -> dict[str, object]:
    try:
        code = int(fn(args))
        ok = code == 0 or allow_blocked
        return {"name": name, "code": code, "ok": ok, "error": None}
    except Exception as exc:
        return {"name": name, "code": 99, "ok": False, "error": repr(exc)}


def write_markdown(path: Path, payload: dict[str, object]) -> None:
    lines = [
        "# Process Returned Votes",
        "",
        f"- Pipeline completed: `{'YES' if payload['pipeline_completed'] else 'NO'}`",
        f"- Gate pass: `{'YES' if payload['gate_pass'] else 'NO'}`",
        f"- Refresh run: `{'YES' if payload['refresh_run'] else 'NO'}`",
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
    parser = argparse.ArgumentParser(description="Strictly import returned votes, finalize preference, and optionally refresh status.")
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--key", type=Path, default=Path("reports/p5hr_blind_pref/blind_key.csv"))
    parser.add_argument("--votes-dir", type=Path, default=Path("reports/p5hr_blind_pref/reviewer_votes"))
    parser.add_argument("--work-dir", type=Path, default=Path("reports/p5hr_blind_pref/import_work"))
    parser.add_argument("--import-summary", type=Path, default=Path("reports/p5hr_blind_pref/import_summary.json"))
    parser.add_argument("--aggregate-out", type=Path, default=Path("reports/p5hr_blind_pref/votes_aggregate.csv"))
    parser.add_argument("--collection-out", type=Path, default=Path("reports/p5hr_blind_pref/vote_collection.json"))
    parser.add_argument("--pref-out", type=Path, default=Path("reports/p5hr_pref_eval.json"))
    parser.add_argument("--gate-md", type=Path, default=Path("reports/p5hr_gate_report.md"))
    parser.add_argument("--gate-json", type=Path, default=Path("reports/p5hr_gate_report.json"))
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--min-raters", type=int, default=1)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--refresh-json", type=Path, default=Path("reports/status_refresh.json"))
    parser.add_argument("--refresh-md", type=Path, default=Path("reports/status_refresh.md"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/process_returned_votes.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/process_returned_votes.md"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    import_args = [str(path) for path in args.inputs] + [
        "--key",
        str(args.key),
        "--out-dir",
        str(args.votes_dir),
        "--work-dir",
        str(args.work_dir),
        "--summary-out",
        str(args.import_summary),
    ]
    if args.overwrite:
        import_args.append("--overwrite")
    steps = [run_step("import_votes", p5hr_import_reviewer_votes.main, import_args)]
    if steps[-1]["ok"]:
        steps.append(
            run_step(
                "finalize_preference",
                p5hr_finalize_multi_preference.main,
                [
                    "--key",
                    str(args.key),
                    "--votes-dir",
                    str(args.votes_dir),
                    "--aggregate-out",
                    str(args.aggregate_out),
                    "--collection-out",
                    str(args.collection_out),
                    "--pref-out",
                    str(args.pref_out),
                    "--threshold",
                    str(args.threshold),
                    "--min-raters",
                    str(args.min_raters),
                    "--gate-md",
                    str(args.gate_md),
                    "--gate-json",
                    str(args.gate_json),
                ],
                allow_blocked=True,
            )
        )
    if args.refresh and all(bool(step["ok"]) for step in steps):
        steps.append(
            run_step(
                "refresh_status",
                refresh_status.main,
                ["--out-json", str(args.refresh_json), "--out-md", str(args.refresh_md)],
                allow_blocked=True,
            )
        )
    pref = json.loads(args.pref_out.read_text(encoding="utf-8")) if args.pref_out.exists() else {}
    gate = json.loads(args.gate_json.read_text(encoding="utf-8")) if args.gate_json.exists() else {}
    payload = {
        "pipeline_completed": all(bool(step["ok"]) for step in steps),
        "gate_pass": bool(gate.get("overall_pass")),
        "preference_pass": bool(pref.get("pass")),
        "preference_rate": pref.get("preference_rate"),
        "pair_preference_rate": pref.get("pair_preference_rate"),
        "refresh_run": bool(args.refresh),
        "steps": steps,
        "artifacts": {
            "import_summary": str(args.import_summary),
            "collection": str(args.collection_out),
            "preference": str(args.pref_out),
            "gate_json": str(args.gate_json),
            "gate_md": str(args.gate_md),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(args.out_md, payload)
    print(json.dumps({"pipeline_completed": payload["pipeline_completed"], "gate_pass": payload["gate_pass"]}, sort_keys=True))
    return 0 if payload["pipeline_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
