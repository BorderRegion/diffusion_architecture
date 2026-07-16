from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        if path.is_dir():
            candidates = sorted(path.glob("*/summary_all.json"))
            candidates.extend(sorted(path.glob("summary_all.json")))
            candidates.extend(sorted(path.glob("summary_all_runs.json")))
        else:
            candidates = [path]
        for candidate in candidates:
            if not candidate.exists():
                continue
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                continue
            for row in data:
                if not isinstance(row, dict):
                    continue
                item = dict(row)
                item.setdefault("source", str(candidate))
                item.setdefault("run", candidate.parent.name)
                rows.append(item)
    return rows


def compact(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "run",
        "variant",
        "score",
        "objective_score",
        "sample_penalty",
        "fill_ratio",
        "surface_ratio",
        "interior_ratio",
        "bbox_fill_ratio",
        "height_envelope_void_ratio",
        "component_count",
        "largest_component_ratio",
        "constraints_ok",
        "source",
    ]
    return {key: row[key] for key in keys if key in row}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare generated policy summary rows.")
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--score-ceiling", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    rows = load_rows(args.paths)
    if args.score_ceiling is not None:
        rows = [row for row in rows if float(row.get("score", 1e9)) <= float(args.score_ceiling)]
    rows.sort(key=lambda row: (float(row.get("score", 1e9)), float(row.get("sample_penalty", 1e9))))
    payload = [compact(row) for row in rows[: max(1, int(args.top_k))]]
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
