from __future__ import annotations

import argparse
import csv
import html
import json
import random
from pathlib import Path
from typing import Any


def parse_views(raw: str) -> dict[str, str]:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return {str(k): str(v) for k, v in payload.items()}


def rel(path: str, base: Path) -> str:
    try:
        return Path(path).relative_to(base).as_posix()
    except ValueError:
        return path


def write_html(path: Path, rows: list[dict[str, Any]], base: Path) -> None:
    css = """
body{font-family:Arial,sans-serif;margin:24px;background:#f7f7f7;color:#111}
.pair{background:#fff;border:1px solid #ddd;margin:0 0 24px;padding:16px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.side{border:1px solid #ddd;padding:12px}
.views{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
img{width:100%;image-rendering:pixelated;border:1px solid #eee;background:#fafafa}
.label{font-weight:bold;margin-bottom:8px}
.vote{font-size:14px;margin-top:10px;color:#333}
"""
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>P5-HR Blind Preference Review</title>",
        f"<style>{css}</style></head><body>",
        "<h1>P5-HR Blind Preference Review</h1>",
        "<p>For each pair, choose A, B, or tie in the provided votes CSV. Methods are intentionally hidden here.</p>",
    ]
    for row in rows:
        parts.append(f"<section class='pair'><h2>{html.escape(row['pair_id'])}</h2><div class='grid'>")
        for side in ("a", "b"):
            views = row[f"{side}_views"]
            parts.append(f"<div class='side'><div class='label'>{side.upper()}</div><div class='views'>")
            for name in ("top", "front", "side", "section"):
                src = html.escape(rel(views.get(name, ""), base))
                parts.append(f"<div><div>{name}</div><img src='{src}' alt='{side} {name}'></div>")
            parts.append("</div></div>")
        parts.append(
            "<div class='vote'>Record preferred as A, B, or tie in the CSV. Judge structure completeness, walls/roof continuity, fragments, and plausibility.</div>"
        )
        parts.append("</section>")
    parts.append("</body></html>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a randomized blind preference package for P5-HR.")
    parser.add_argument("--pairs", type=Path, default=Path("reports/p5hr_pref_pairs_with_views.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/p5hr_blind_pref"))
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260620)
    args = parser.parse_args(argv)

    rng = random.Random(int(args.seed))
    with args.pairs.open("r", encoding="utf-8", newline="") as fh:
        source_rows = [dict(row) for row in csv.DictReader(fh)]
    source_rows = source_rows[: int(args.count)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    blind_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, str]] = []
    vote_rows: list[dict[str, str]] = []
    for idx, row in enumerate(source_rows):
        ours = {
            "method": row["left_method"],
            "id": row["left_id"],
            "views": parse_views(row["left_views"]),
        }
        baseline = {
            "method": row["right_method"],
            "id": row["right_id"],
            "views": parse_views(row["right_views"]),
        }
        a_item, b_item = (ours, baseline) if rng.random() < 0.5 else (baseline, ours)
        pair_id = f"blind_{idx:03d}"
        blind_rows.append({"pair_id": pair_id, "a_views": a_item["views"], "b_views": b_item["views"]})
        key_rows.append(
            {
                "pair_id": pair_id,
                "a_method": a_item["method"],
                "a_id": a_item["id"],
                "b_method": b_item["method"],
                "b_id": b_item["id"],
            }
        )
        vote_rows.append({"pair_id": pair_id, "preferred": "", "rater": "", "notes": ""})

    with (args.out_dir / "blind_key.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["pair_id", "a_method", "a_id", "b_method", "b_id"])
        writer.writeheader()
        writer.writerows(key_rows)
    with (args.out_dir / "votes_template.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["pair_id", "preferred", "rater", "notes"])
        writer.writeheader()
        writer.writerows(vote_rows)
    write_html(args.out_dir / "review.html", blind_rows, base=args.out_dir.parent.parent)
    summary = {
        "pairs": len(blind_rows),
        "review_html": str(args.out_dir / "review.html"),
        "votes_template": str(args.out_dir / "votes_template.csv"),
        "blind_key": str(args.out_dir / "blind_key.csv"),
        "seed": int(args.seed),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
