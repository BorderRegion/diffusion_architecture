from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from baselines.procedural import hollow_box_baseline
from pipeline.generate_pipeline import write_generation_views
from pipeline.schematic_export import write_sponge_schematic


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export procedural baseline views for P5-HR preference pairs.")
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/p5hr_proc_pref_views"))
    parser.add_argument("--updated-pairs", type=Path, default=Path("reports/p5hr_pref_pairs_with_views.csv"))
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--margin", type=int, default=16)
    parser.add_argument("--height", type=int, default=24)
    args = parser.parse_args(argv)

    with args.pairs.open("r", encoding="utf-8", newline="") as fh:
        rows = [dict(row) for row in csv.DictReader(fh)]
        fieldnames = list(rows[0].keys()) if rows else []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for idx, row in enumerate(rows):
        mask = hollow_box_baseline(size=int(args.size), margin=int(args.margin), height=int(args.height), missing_roof=False)
        sample_dir = args.out_dir / f"{idx:04d}_{row['right_id']}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        views = write_generation_views(mask, sample_dir / "views")
        write_sponge_schematic(mask, sample_dir / "building.schem")
        row["right_views"] = json.dumps(views, sort_keys=True)
    args.updated_pairs.parent.mkdir(parents=True, exist_ok=True)
    with args.updated_pairs.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"out": str(args.updated_pairs), "pairs": len(rows), "baseline_dir": str(args.out_dir)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
