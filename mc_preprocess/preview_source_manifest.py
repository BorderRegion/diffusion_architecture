from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable

from PIL import Image, ImageDraw

from .preview import render_sample


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def make_contact_sheet(image_paths: list[Path], out_path: Path, thumb_width: int = 320) -> None:
    if not image_paths:
        return
    thumbs = []
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        ratio = thumb_width / img.width
        thumbs.append(img.resize((thumb_width, int(img.height * ratio))))
    cols = 3
    rows = math.ceil(len(thumbs) / cols)
    cell_h = max(img.height for img in thumbs)
    sheet = Image.new("RGB", (thumb_width * cols, cell_h * rows), (230, 230, 228))
    for idx, img in enumerate(thumbs):
        x = (idx % cols) * thumb_width
        y = (idx // cols) * cell_h
        sheet.paste(img, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def choose_rows(rows: list[Dict[str, Any]], count: int, seed: int, decision: str) -> list[Dict[str, Any]]:
    rng = random.Random(seed)
    if decision:
        rows = [row for row in rows if str(row.get("body_decision")) == decision]
    if not rows:
        return []
    chosen: list[Dict[str, Any]] = []
    seen = set()

    def add(row: Dict[str, Any]) -> None:
        sample_id = str(row.get("sample_id"))
        if sample_id not in seen and len(chosen) < count:
            chosen.append(row)
            seen.add(sample_id)

    by_tier: dict[str, list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_tier[str(row.get("body_tier", "unknown"))].append(row)
    for tier in ("strict", "mid", "loose", "crop", "reject"):
        candidates = by_tier.get(tier) or []
        if candidates:
            candidates = sorted(candidates, key=lambda row: float(row.get("body_score", 0.0)), reverse=True)
            add(candidates[0])
            add(candidates[len(candidates) // 2])

    sorted_by_score = sorted(rows, key=lambda row: float(row.get("body_score", 0.0)))
    for row in sorted_by_score[:3] + sorted_by_score[-6:]:
        add(row)

    rest = [row for row in rows if str(row.get("sample_id")) not in seen]
    rng.shuffle(rest)
    for row in rest:
        add(row)
        if len(chosen) >= count:
            break
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render previews from an audited source manifest.")
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--preview-dir", required=True, type=Path)
    parser.add_argument("--decision", default="", help="Optional body_decision to preview, e.g. whole_clean.")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--panel", type=int, default=320)
    parser.add_argument("--max-points", type=int, default=180_000)
    args = parser.parse_args(argv)

    rows = list(read_jsonl(args.source_manifest))
    chosen = choose_rows(rows, args.count, args.seed, args.decision)
    args.preview_dir.mkdir(parents=True, exist_ok=True)
    image_paths = []
    index = []
    for idx, row in enumerate(chosen, 1):
        path = args.preview_dir / f"{idx:02d}_{row['sample_id']}.png"
        render_sample(args.dataset_dir, row, path, args.panel, args.max_points, args.seed + idx)
        image_paths.append(path)
        index.append(
            {
                "image": path.name,
                "sample_id": row.get("sample_id"),
                "title": row.get("title"),
                "url": row.get("url"),
                "shape": row.get("shape"),
                "non_air": row.get("non_air"),
                "labels": row.get("labels"),
                "body_decision": row.get("body_decision"),
                "body_tier": row.get("body_tier"),
                "body_score": row.get("body_score"),
                "body_reject_reasons": row.get("body_reject_reasons"),
                "body_warnings": row.get("body_warnings"),
                "text_flags": row.get("text_flags"),
                "geometry_v2": row.get("geometry_v2"),
                "material_ratios_v2": row.get("material_ratios_v2"),
            }
        )

    make_contact_sheet(image_paths, args.preview_dir / "contact_sheet.png")
    (args.preview_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    title = f"decision={args.decision or 'all'} images={len(image_paths)}"
    marker = Image.new("RGB", (480, 38), (238, 238, 236))
    draw = ImageDraw.Draw(marker)
    draw.text((8, 10), title, fill=(35, 35, 35))
    marker.save(args.preview_dir / "label.png")
    print(json.dumps({"preview_dir": str(args.preview_dir), "images": len(image_paths)}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
