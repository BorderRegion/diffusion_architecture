from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
from PIL import Image, ImageDraw

from .preview import color_for_state, draw_iso, draw_projection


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


def load_palette(export_dir: Path) -> list[str]:
    payload = json.loads((export_dir / "global_palette.json").read_text(encoding="utf-8"))
    mapping = payload["palette"]
    inverse = [None] * len(mapping)
    for state, idx in mapping.items():
        inverse[int(idx)] = state
    return [state if state is not None else "minecraft:air" for state in inverse]


def locate_rows(export_dir: Path, patch_rows: list[Dict[str, Any]]) -> dict[str, tuple[str, int]]:
    by_split: dict[str, list[Dict[str, Any]]] = defaultdict(list)
    for row in patch_rows:
        by_split[row["split"]].append(row)
    locations: dict[str, tuple[str, int]] = {}
    for shard in read_jsonl(export_dir / "shard_manifest.jsonl"):
        split = shard["split"]
        rows = by_split[split][int(shard["start"]) : int(shard["end"])]
        for local_idx, row in enumerate(rows):
            locations[row["patch_id"]] = (shard["shard"], local_idx)
    return locations


def choose_patch_rows(rows: list[Dict[str, Any]], count: int, seed: int) -> list[Dict[str, Any]]:
    rng = random.Random(seed)
    chosen: list[Dict[str, Any]] = []
    seen = set()

    def add(row: Dict[str, Any]) -> None:
        patch_id = row["patch_id"]
        if patch_id not in seen and len(chosen) < count:
            chosen.append(row)
            seen.add(patch_id)

    for crop_kind in ["whole_padded", "bbox_center", "sampled_1", "sampled_2", "sampled_3"]:
        candidates = [row for row in rows if row.get("crop_kind") == crop_kind]
        if candidates:
            add(rng.choice(candidates))

    sorted_by_fill = sorted(rows, key=lambda r: int(r.get("non_air", 0)))
    for row in sorted_by_fill[:4] + sorted_by_fill[-4:]:
        add(row)

    for label in ["building", "natural", "redstone", "sculpture", "tree_or_vegetation"]:
        candidates = [row for row in rows if label in row.get("labels", [])]
        if candidates:
            add(rng.choice(candidates))

    rest = [row for row in rows if row["patch_id"] not in seen]
    rng.shuffle(rest)
    for row in rest:
        add(row)
    return chosen


def render_patch(
    export_dir: Path,
    row: Dict[str, Any],
    shard_path: str,
    local_idx: int,
    palette: list[str],
    out_path: Path,
    panel: int,
    max_points: int,
    seed: int,
) -> None:
    arrays = np.load(export_dir / shard_path, allow_pickle=False)
    coords = arrays[f"coords_{local_idx}"].astype(np.int32)
    block_ids = arrays[f"block_ids_{local_idx}"].astype(np.int32)
    colors = np.asarray([color_for_state(palette[int(i)]) for i in block_ids], dtype=np.uint8)

    iso = draw_iso(coords, colors, (panel, panel), max_points=max_points, seed=seed)
    top = draw_projection(coords, colors, (0, 2), (panel, panel), invert_y=False)
    front = draw_projection(coords, colors, (0, 1), (panel, panel), invert_y=True)
    side = draw_projection(coords, colors, (2, 1), (panel, panel), invert_y=True)

    title_h = 36
    sheet = Image.new("RGB", (panel * 2, panel * 2 + title_h), (238, 238, 236))
    sheet.paste(iso, (0, title_h))
    sheet.paste(top, (panel, title_h))
    sheet.paste(front, (0, panel + title_h))
    sheet.paste(side, (panel, panel + title_h))
    title = (
        f"{row.get('patch_id')} | {row.get('crop_kind')} | split={row.get('split')} | "
        f"non_air={row.get('non_air')} | {row.get('title') or ''}"
    )
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 7), title[:155], fill=(35, 35, 35))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render preview images for exported Minecraft patch shards.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--panel", type=int, default=280)
    parser.add_argument("--max-points", type=int, default=180_000)
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args(argv)

    rows = list(read_jsonl(args.export_dir / "patch_manifest.jsonl"))
    chosen = choose_patch_rows(rows, args.count, args.seed)
    locations = locate_rows(args.export_dir, rows)
    palette = load_palette(args.export_dir)
    preview_dir = args.preview_dir or (args.export_dir / "previews")
    preview_dir.mkdir(parents=True, exist_ok=True)
    image_paths = []
    index = []
    for i, row in enumerate(chosen, 1):
        shard_path, local_idx = locations[row["patch_id"]]
        path = preview_dir / f"{i:02d}_{row['patch_id']}.png"
        render_patch(args.export_dir, row, shard_path, local_idx, palette, path, args.panel, args.max_points, args.seed + i)
        image_paths.append(path)
        index.append(
            {
                "image": path.name,
                "patch_id": row.get("patch_id"),
                "sample_id": row.get("sample_id"),
                "title": row.get("title"),
                "url": row.get("url"),
                "split": row.get("split"),
                "crop_kind": row.get("crop_kind"),
                "origin": row.get("origin"),
                "patch_size": row.get("patch_size"),
                "non_air": row.get("non_air"),
                "fill_ratio": row.get("fill_ratio"),
                "labels": row.get("labels"),
                "shard": shard_path,
                "local_index": local_idx,
            }
        )
    make_contact_sheet(image_paths, preview_dir / "contact_sheet.png")
    (preview_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"preview_dir": str(preview_dir), "images": len(image_paths)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
