from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from actions.dataset import load_token_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report P6 token sequence length coverage for max_length choices.")
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("reports/p6_token_length_report.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p6_token_length_report.md"))
    parser.add_argument("--max-lengths", nargs="+", type=int, default=[1024, 2048, 3072, 4096, 5000])
    args = parser.parse_args(argv)
    rows = load_token_jsonl(args.tokens)
    lengths = np.asarray([len(row.tokens) for row in rows], dtype=np.int32)
    coverage = {}
    for max_len in args.max_lengths:
        coverage[str(max_len)] = {
            "covered": int((lengths <= int(max_len)).sum()),
            "total": int(lengths.size),
            "covered_ratio": float((lengths <= int(max_len)).mean()) if lengths.size else 0.0,
            "truncated": int((lengths > int(max_len)).sum()),
        }
    payload = {
        "tokens": str(args.tokens),
        "count": int(lengths.size),
        "length": {
            "min": int(lengths.min()) if lengths.size else 0,
            "max": int(lengths.max()) if lengths.size else 0,
            "mean": float(lengths.mean()) if lengths.size else 0.0,
            "p50": float(np.percentile(lengths, 50)) if lengths.size else 0.0,
            "p95": float(np.percentile(lengths, 95)) if lengths.size else 0.0,
        },
        "coverage": coverage,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# P6 Token Length Report",
        "",
        f"- Tokens: `{payload['tokens']}`",
        f"- Count: `{payload['count']}`",
        f"- Mean/p95/max: `{payload['length']['mean']:.2f}` / `{payload['length']['p95']:.2f}` / `{payload['length']['max']}`",
        "",
        "| max_length | covered | truncated | covered_ratio |",
        "|---:|---:|---:|---:|",
    ]
    for max_len, row in coverage.items():
        lines.append(f"| {max_len} | {row['covered']} | {row['truncated']} | {row['covered_ratio']:.4f} |")
    lines.append("")
    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"count": payload["count"], "p95": payload["length"]["p95"], "max": payload["length"]["max"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
