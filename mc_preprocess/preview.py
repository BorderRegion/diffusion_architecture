from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .quality import state_is_liquid, state_name_contains_any


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def color_for_state(state: str) -> tuple[int, int, int]:
    lower = state.lower()
    if state_is_liquid(state):
        return (55, 125, 210)
    if state_name_contains_any(state, ("leaves", "vine", "moss")):
        return (64, 145, 73)
    if "log" in lower or "wood" in lower or "planks" in lower:
        return (156, 109, 63)
    if "grass" in lower:
        return (85, 160, 70)
    if "dirt" in lower or "podzol" in lower:
        return (118, 82, 50)
    if "sand" in lower:
        return (210, 190, 115)
    if "glass" in lower or "ice" in lower:
        return (135, 200, 220)
    if "redstone" in lower or "command_block" in lower or "piston" in lower or "observer" in lower:
        return (190, 55, 55)
    if "wool" in lower or "concrete" in lower or "terracotta" in lower:
        return hashed_color(lower, saturation=0.55, value=0.82)
    if "stone" in lower or "cobble" in lower or "andesite" in lower or "diorite" in lower or "granite" in lower:
        return (135, 135, 135)
    if "brick" in lower:
        return (145, 92, 76)
    if "air" in lower:
        return (255, 255, 255)
    return hashed_color(lower, saturation=0.35, value=0.75)


def hashed_color(text: str, saturation: float, value: float) -> tuple[int, int, int]:
    import colorsys

    h = (hash(text) & 0xFFFF) / 65535.0
    r, g, b = colorsys.hsv_to_rgb(h, saturation, value)
    return int(r * 255), int(g * 255), int(b * 255)


def load_sample(output_dir: Path, row: Dict[str, Any]):
    arrays = np.load(output_dir / row["sample_path"], allow_pickle=False)
    shape = arrays["shape"].astype(np.int32)
    coords = arrays["coords"].astype(np.int32)
    block_ids = arrays["block_ids"].astype(np.int32)
    palette = [str(x) for x in arrays["palette"].tolist()]
    colors = np.asarray([color_for_state(palette[int(i)]) for i in block_ids], dtype=np.uint8)
    return shape, coords, block_ids, palette, colors


def scale_points(points: np.ndarray, width: int, height: int, pad: int = 12) -> tuple[np.ndarray, float]:
    if len(points) == 0:
        return points.astype(np.int32), 1.0
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    span = np.maximum(maxs - mins, 1)
    scale = min((width - pad * 2) / span[0], (height - pad * 2) / span[1])
    scaled = (points - mins) * scale + pad
    return scaled.astype(np.int32), scale


def draw_projection(
    coords: np.ndarray,
    colors: np.ndarray,
    axes: tuple[int, int],
    size: tuple[int, int],
    invert_y: bool = False,
) -> Image.Image:
    width, height = size
    img = Image.new("RGB", size, (248, 248, 246))
    if len(coords) == 0:
        return img
    pts = coords[:, axes].astype(np.float32)
    if invert_y:
        pts[:, 1] = -pts[:, 1]
    scaled, scale = scale_points(pts, width, height)
    draw = ImageDraw.Draw(img)
    radius = max(1, min(4, int(scale * 0.45)))
    order = np.arange(len(scaled))
    if len(order) > 250_000:
        order = order[:: max(1, len(order) // 250_000)]
    for idx in order:
        x, y = scaled[idx]
        color = tuple(int(c) for c in colors[idx])
        draw.rectangle((x, y, x + radius, y + radius), fill=color)
    return img


def draw_iso(coords: np.ndarray, colors: np.ndarray, size: tuple[int, int], max_points: int, seed: int) -> Image.Image:
    width, height = size
    img = Image.new("RGB", size, (248, 248, 246))
    if len(coords) == 0:
        return img
    if len(coords) > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(coords), max_points, replace=False)
        coords = coords[idx]
        colors = colors[idx]
    x = coords[:, 0].astype(np.float32)
    y = coords[:, 1].astype(np.float32)
    z = coords[:, 2].astype(np.float32)
    iso = np.stack([x - z, (x + z) * 0.55 - y * 1.15], axis=1)
    scaled, scale = scale_points(iso, width, height, pad=18)
    order = np.lexsort((coords[:, 1], coords[:, 2] + coords[:, 0]))
    draw = ImageDraw.Draw(img)
    radius = max(1, min(4, int(scale * 0.35)))
    for idx in order:
        px, py = scaled[idx]
        color = tuple(int(c) for c in colors[idx])
        draw.rectangle((px, py, px + radius, py + radius), fill=color)
    return img


def add_title(img: Image.Image, title: str) -> Image.Image:
    out = Image.new("RGB", (img.width, img.height + 28), (238, 238, 236))
    out.paste(img, (0, 28))
    draw = ImageDraw.Draw(out)
    text = title[:90]
    draw.text((8, 7), text, fill=(35, 35, 35))
    return out


def render_sample(output_dir: Path, row: Dict[str, Any], out_path: Path, panel: int, max_points: int, seed: int) -> None:
    shape, coords, block_ids, palette, colors = load_sample(output_dir, row)
    iso = draw_iso(coords, colors, (panel, panel), max_points=max_points, seed=seed)
    top = draw_projection(coords, colors, (0, 2), (panel, panel), invert_y=False)
    front = draw_projection(coords, colors, (0, 1), (panel, panel), invert_y=True)
    side = draw_projection(coords, colors, (2, 1), (panel, panel), invert_y=True)

    sheet = Image.new("RGB", (panel * 2, panel * 2 + 28), (238, 238, 236))
    sheet.paste(iso, (0, 28))
    sheet.paste(top, (panel, 28))
    sheet.paste(front, (0, panel + 28))
    sheet.paste(side, (panel, panel + 28))
    title = f"{row.get('sample_id')} | {row.get('title') or ''} | {row.get('shape')} | {row.get('labels')}"
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 7), title[:140], fill=(35, 35, 35))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def choose_rows(rows: list[Dict[str, Any]], count: int, seed: int) -> list[Dict[str, Any]]:
    rng = random.Random(seed)
    chosen: list[Dict[str, Any]] = []
    seen = set()
    for label in ["building", "natural", "redstone", "sculpture", "pixel_art", "tree_or_vegetation", "unknown"]:
        candidates = [row for row in rows if label in row.get("labels", [])]
        if candidates:
            row = rng.choice(candidates)
            if row["sample_id"] not in seen:
                chosen.append(row)
                seen.add(row["sample_id"])
    sorted_by_size = sorted(rows, key=lambda r: int(r.get("non_air", 0)))
    for row in (sorted_by_size[:3] + sorted_by_size[-3:]):
        if row["sample_id"] not in seen:
            chosen.append(row)
            seen.add(row["sample_id"])
    rest = [row for row in rows if row["sample_id"] not in seen]
    rng.shuffle(rest)
    for row in rest:
        if len(chosen) >= count:
            break
        chosen.append(row)
        seen.add(row["sample_id"])
    return chosen[:count]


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render preview images for canonical Minecraft samples.")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--panel", type=int, default=360)
    parser.add_argument("--max-points", type=int, default=180_000)
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args(argv)

    rows = list(read_jsonl(args.output_dir / "manifest.jsonl"))
    chosen = choose_rows(rows, args.count, args.seed)
    preview_dir = args.preview_dir or (args.output_dir / "previews")
    preview_dir.mkdir(parents=True, exist_ok=True)
    image_paths = []
    index = []
    for i, row in enumerate(chosen, 1):
        path = preview_dir / f"{i:02d}_{row['sample_id']}.png"
        render_sample(args.output_dir, row, path, args.panel, args.max_points, args.seed + i)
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
                "source_format": row.get("source_format"),
            }
        )
    make_contact_sheet(image_paths, preview_dir / "contact_sheet.png")
    (preview_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"preview_dir": str(preview_dir), "images": len(image_paths)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
