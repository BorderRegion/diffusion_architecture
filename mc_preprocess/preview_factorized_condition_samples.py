from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw

from .preview import draw_iso, draw_projection
from .preview_patches import make_contact_sheet
from .train_factorized_token_transformer_prior import (
    fill_bucket,
    footprint_bucket,
    height_bucket,
    normalize_crop_kind,
)


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def material_colors(vocab_size: int) -> np.ndarray:
    colors = np.zeros((int(vocab_size), 3), dtype=np.uint8)
    colors[0] = (255, 255, 255)
    for idx in range(1, int(vocab_size)):
        value = (idx * 1103515245 + 12345) & 0xFFFFFFFF
        colors[idx] = (
            48 + ((value >> 0) & 0x7F),
            48 + ((value >> 8) & 0x7F),
            48 + ((value >> 16) & 0x7F),
        )
    return colors


def locate_rows(factorized_dir: Path, rows: list[dict[str, Any]]) -> dict[str, tuple[str, int]]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[str(row.get("split"))].append(row)
    locations: dict[str, tuple[str, int]] = {}
    for shard in read_jsonl(factorized_dir / "shard_manifest.jsonl"):
        split = str(shard["split"])
        subset = by_split[split][int(shard["start"]) : int(shard["end"])]
        for local_idx, row in enumerate(subset):
            locations[str(row["patch_id"])] = (str(shard["shard"]), local_idx)
    return locations


def row_matches(
    row: dict[str, Any],
    split: str,
    fill: str,
    crop: str,
    footprint: str,
    height: str,
) -> bool:
    return (
        str(row.get("split")) == split
        and fill_bucket(float(row.get("fill_ratio", 0.0))) == fill
        and normalize_crop_kind(str(row.get("crop_kind") or "other")) == normalize_crop_kind(crop)
        and footprint_bucket(row) == footprint
        and height_bucket(row) == height
    )


def render_row(
    factorized_dir: Path,
    row: dict[str, Any],
    shard_rel: str,
    local_idx: int,
    colors_table: np.ndarray,
    out_path: Path,
    panel: int,
    max_points: int,
    seed: int,
) -> None:
    arrays = np.load(factorized_dir / shard_rel, allow_pickle=False)
    try:
        coords = arrays[f"coords_{local_idx}"].astype(np.int32, copy=False)
        material_ids = arrays[f"material_ids_{local_idx}"].astype(np.int64, copy=False)
        colors = colors_table[np.clip(material_ids, 0, len(colors_table) - 1)]
    finally:
        arrays.close()

    iso = draw_iso(coords, colors, (panel, panel), max_points=max_points, seed=seed)
    top = draw_projection(coords, colors, (0, 2), (panel, panel), invert_y=False)
    front = draw_projection(coords, colors, (0, 1), (panel, panel), invert_y=True)
    side = draw_projection(coords, colors, (2, 1), (panel, panel), invert_y=True)

    title_h = 42
    sheet = Image.new("RGB", (panel * 2, panel * 2 + title_h), (238, 238, 236))
    sheet.paste(iso, (0, title_h))
    sheet.paste(top, (panel, title_h))
    sheet.paste(front, (0, panel + title_h))
    sheet.paste(side, (panel, panel + title_h))
    title = (
        f"{row.get('patch_id')} | fill={float(row.get('fill_ratio', 0.0)):.3f} | "
        f"{normalize_crop_kind(str(row.get('crop_kind') or 'other'))} | "
        f"{footprint_bucket(row)}/{height_bucket(row)} | {row.get('title') or ''}"
    )
    ImageDraw.Draw(sheet).text((8, 8), title[:160], fill=(35, 35, 35))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render real factorized samples matching one condition bucket.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--fill-bucket", required=True)
    parser.add_argument("--crop-kind", default="whole_padded")
    parser.add_argument("--footprint-bucket", required=True)
    parser.add_argument("--height-bucket", required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--panel", type=int, default=190)
    parser.add_argument("--thumb-width", type=int, default=300)
    parser.add_argument("--max-points", type=int, default=100_000)
    args = parser.parse_args(argv)

    summary = json.loads((args.factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    vocab_size = int(summary.get("material_vocab_actual", 512))
    rows = list(read_jsonl(args.factorized_dir / "patch_manifest.jsonl"))
    locations = locate_rows(args.factorized_dir, rows)
    matches = [
        row
        for row in rows
        if row_matches(row, args.split, args.fill_bucket, args.crop_kind, args.footprint_bucket, args.height_bucket)
    ]
    if not matches:
        raise ValueError("no matching rows for requested condition")
    rng = random.Random(args.seed)
    chosen = list(matches)
    rng.shuffle(chosen)
    chosen = chosen[: max(1, int(args.count))]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    colors = material_colors(vocab_size)
    image_paths: list[Path] = []
    index: list[dict[str, Any]] = []
    for idx, row in enumerate(chosen):
        shard_rel, local_idx = locations[str(row["patch_id"])]
        out_path = args.output_dir / f"real_{idx:03d}.png"
        render_row(args.factorized_dir, row, shard_rel, local_idx, colors, out_path, args.panel, args.max_points, args.seed + idx)
        image_paths.append(out_path)
        index.append(
            {
                "image": out_path.name,
                "patch_id": row.get("patch_id"),
                "title": row.get("title"),
                "split": row.get("split"),
                "crop_kind": row.get("crop_kind"),
                "fill_ratio": row.get("fill_ratio"),
                "non_air": row.get("non_air"),
                "source_shape": row.get("source_shape"),
                "footprint_bucket": footprint_bucket(row),
                "height_bucket": height_bucket(row),
                "shard": shard_rel,
                "local_index": local_idx,
            }
        )
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png", thumb_width=args.thumb_width)
    report = {
        "factorized_dir": str(args.factorized_dir),
        "condition": {
            "split": args.split,
            "fill_bucket": args.fill_bucket,
            "crop_kind": args.crop_kind,
            "footprint_bucket": args.footprint_bucket,
            "height_bucket": args.height_bucket,
        },
        "matching_rows": len(matches),
        "count": len(index),
        "samples": index,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "matching_rows": len(matches), "count": len(index)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
