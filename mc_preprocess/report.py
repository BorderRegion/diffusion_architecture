from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def bucket(value: int, edges: list[int]) -> str:
    for edge in edges:
        if value <= edge:
            return f"<= {edge}"
    return f"> {edges[-1]}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize a preprocessed Minecraft dataset directory.")
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args(argv)

    manifest = args.output_dir / "manifest.jsonl"
    rejected = args.output_dir / "rejected.jsonl"

    labels = Counter()
    formats = Counter()
    flags = Counter()
    reject_reasons = Counter()
    error_types = Counter()
    shape_buckets = Counter()
    non_air_buckets = Counter()
    category_sums = Counter()
    n_category = 0
    accepted = 0

    for row in read_jsonl(manifest):
        accepted += 1
        labels.update(row.get("labels", []))
        formats[row.get("source_format", "unknown")] += 1
        flags.update(row.get("quality_flags", []))
        shape = row.get("shape") or [0, 0, 0]
        shape_buckets[bucket(max(shape), [16, 32, 64, 128, 256, 512])] += 1
        non_air_buckets[bucket(int(row.get("non_air", 0)), [128, 512, 2048, 8192, 32768, 131072, 524288])] += 1
        ratios = row.get("block_category_ratios")
        if isinstance(ratios, dict):
            n_category += 1
            for key, value in ratios.items():
                category_sums[key] += float(value)

    rejected_count = 0
    reject_examples = {}
    for row in read_jsonl(rejected):
        rejected_count += 1
        reason = row.get("reject_reason", "unknown")
        reject_reasons[reason] += 1
        if row.get("error_type"):
            error_types[(row.get("error_type"), str(row.get("error", ""))[:80])] += 1
        reject_examples.setdefault(reason, row)

    avg_categories = {
        key: value / n_category for key, value in category_sums.items()
    } if n_category else {}
    summary = {
        "accepted": accepted,
        "rejected": rejected_count,
        "accept_rate": accepted / max(1, accepted + rejected_count),
        "labels": dict(labels.most_common()),
        "source_formats": dict(formats.most_common()),
        "quality_flags": dict(flags.most_common()),
        "shape_max_dim_buckets": dict(shape_buckets),
        "non_air_buckets": dict(non_air_buckets),
        "avg_block_category_ratios": avg_categories,
        "reject_reasons": dict(reject_reasons.most_common()),
        "parse_error_types": [
            {"count": count, "error_type": key[0], "error": key[1]}
            for key, count in error_types.most_common()
        ],
        "reject_examples": {
            key: {
                "title": value.get("title"),
                "url": value.get("url"),
                "shape": value.get("shape"),
                "error": value.get("error"),
            }
            for key, value in reject_examples.items()
        },
    }
    reports = args.output_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    path = reports / "readable_summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
