from __future__ import annotations

import argparse
import json
from pathlib import Path

from cli.p5hr_gate_report import main as gate_report_main
from cli.p5hr_summarize_blind_pref import main as summarize_blind_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize blind preference votes and re-run P5-HR gate report.")
    parser.add_argument("--key", type=Path, default=Path("reports/p5hr_blind_pref/blind_key.csv"))
    parser.add_argument("--votes", type=Path, default=Path("reports/p5hr_blind_pref/votes_template.csv"))
    parser.add_argument("--pref-out", type=Path, default=Path("reports/p5hr_pref_eval.json"))
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--gate-md", type=Path, default=Path("reports/p5hr_gate_report.md"))
    parser.add_argument("--gate-json", type=Path, default=Path("reports/p5hr_gate_report.json"))
    args = parser.parse_args(argv)

    summarize_code = summarize_blind_main(
        [
            "--key",
            str(args.key),
            "--votes",
            str(args.votes),
            "--out",
            str(args.pref_out),
            "--threshold",
            str(args.threshold),
        ]
    )
    gate_code = gate_report_main(
        [
            "--multidim",
            "reports/p5hr_multidim_eval_learning_plot.json",
            "--learning-generate",
            "reports/p5hr_learning_generator_plot_report.json",
            "--pref",
            str(args.pref_out),
            "--out-md",
            str(args.gate_md),
            "--out-json",
            str(args.gate_json),
        ]
    )
    pref = json.loads(args.pref_out.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "preference_pass": pref.get("pass"),
                "preference_rate": pref.get("preference_rate"),
                "pair_preference_rate": pref.get("pair_preference_rate"),
                "non_tie_votes": pref.get("non_tie_votes"),
                "pair_decided_count": pref.get("pair_decided_count"),
                "gate_pass": gate_code == 0,
            },
            sort_keys=True,
        )
    )
    return 0 if summarize_code == 0 and gate_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
