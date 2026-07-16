from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .preview import color_for_state
from .preview_recon import load_vocab_entries, make_contact_sheet, render_views, voxel_colors


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def is_terrain_or_nature(state: str) -> bool:
    lower = state.lower()
    block_name = lower.split("[", 1)[0]
    if "air" in lower:
        return False
    exact_markers = (
        "minecraft:grass_block",
        "minecraft:dirt",
        "minecraft:coarse_dirt",
        "minecraft:rooted_dirt",
        "minecraft:podzol",
        "minecraft:mycelium",
        "minecraft:sand",
        "minecraft:red_sand",
        "minecraft:gravel",
        "minecraft:clay",
        "minecraft:mud",
        "minecraft:water",
        "minecraft:lava",
        "minecraft:snow",
        "minecraft:ice",
        "minecraft:packed_ice",
        "minecraft:blue_ice",
        "minecraft:short_grass",
        "minecraft:tall_grass",
        "minecraft:fern",
        "minecraft:large_fern",
        "minecraft:seagrass",
        "minecraft:kelp",
        "minecraft:bamboo",
        "minecraft:cactus",
        "minecraft:sugar_cane",
    )
    if block_name in exact_markers:
        return True
    broad_markers = (
        "leaves",
        "sapling",
        "flower",
        "mushroom",
        "vine",
        "roots",
        "moss",
        "azalea",
    )
    return any(marker in lower for marker in broad_markers)


def largest_component(mask: np.ndarray) -> np.ndarray:
    if not bool(mask.any()):
        return mask
    visited = np.zeros(mask.shape, dtype=bool)
    best: list[tuple[int, int, int]] = []
    starts = np.argwhere(mask)
    for start in starts:
        sx, sy, sz = (int(start[0]), int(start[1]), int(start[2]))
        if visited[sx, sy, sz]:
            continue
        cells: list[tuple[int, int, int]] = []
        queue: deque[tuple[int, int, int]] = deque([(sx, sy, sz)])
        visited[sx, sy, sz] = True
        while queue:
            x, y, z = queue.popleft()
            cells.append((x, y, z))
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nx, ny, nz = x + dx, y + dy, z + dz
                if (
                    0 <= nx < mask.shape[0]
                    and 0 <= ny < mask.shape[1]
                    and 0 <= nz < mask.shape[2]
                    and mask[nx, ny, nz]
                    and not visited[nx, ny, nz]
                ):
                    visited[nx, ny, nz] = True
                    queue.append((nx, ny, nz))
        if len(cells) > len(best):
            best = cells
    out = np.zeros(mask.shape, dtype=bool)
    if best:
        coords = np.asarray(best, dtype=np.int16)
        out[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    return out


def render_masked(
    dense: np.ndarray,
    mask: np.ndarray,
    vocab_colors: np.ndarray,
    panel: int,
    max_points: int,
    seed: int,
) -> Image.Image:
    masked = np.where(mask, dense, 0)
    coords, colors = voxel_colors(masked, vocab_colors)
    return render_views(coords, colors, panel, max_points, seed)


def add_label(img: Image.Image, label: str) -> Image.Image:
    title_h = 24
    out = Image.new("RGB", (img.width, img.height + title_h), (238, 238, 236))
    out.paste(img, (0, title_h))
    draw = ImageDraw.Draw(out)
    draw.text((8, 6), label[:90], fill=(35, 35, 35))
    return out


def render_sample(
    dense: np.ndarray,
    terrain_ids: np.ndarray,
    vocab_colors: np.ndarray,
    row: dict[str, Any],
    out_path: Path,
    panel: int,
    max_points: int,
    seed: int,
) -> None:
    all_mask = dense != 0
    terrain_mask = np.isin(dense, terrain_ids)
    no_terrain_mask = np.logical_and(all_mask, np.logical_not(terrain_mask))
    main_body_mask = largest_component(no_terrain_mask)

    views = [
        add_label(render_masked(dense, all_mask, vocab_colors, panel, max_points, seed), "all blocks"),
        add_label(render_masked(dense, no_terrain_mask, vocab_colors, panel, max_points, seed + 1000), "terrain hidden"),
        add_label(render_masked(dense, main_body_mask, vocab_colors, panel, max_points, seed + 2000), "largest structure body"),
    ]
    gutter = 8
    title_h = 44
    width = sum(img.width for img in views) + gutter * (len(views) - 1)
    height = title_h + max(img.height for img in views)
    sheet = Image.new("RGB", (width, height), (238, 238, 236))
    draw = ImageDraw.Draw(sheet)
    title = (
        f"{row.get('condition') or 'unknown'} | sample={row.get('sample_index', '')} | "
        f"q={float(row.get('quality_score', 0.0)):.3f} | fill={float(row.get('fill_ratio', 0.0)):.3f} | "
        f"span={int(float(row.get('span_x', 0)))}x{int(float(row.get('span_y', 0)))}x{int(float(row.get('span_z', 0)))}"
    )
    draw.text((8, 8), title[:180], fill=(32, 32, 32))
    x = 0
    for img in views:
        sheet.paste(img, (x, title_h))
        x += img.width + gutter
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render generated Minecraft samples with terrain-hidden body views.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("samples_dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--panel", type=int, default=190)
    parser.add_argument("--max-points", type=int, default=120_000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    vocab_entries = load_vocab_entries(args.export_dir, args.vocab_size)
    vocab_colors = np.asarray(
        [color_for_state(str(row.get("representative_state") or row.get("token") or "minecraft:air")) for row in vocab_entries],
        dtype=np.uint8,
    )
    terrain_ids = np.asarray(
        [
            idx
            for idx, row in enumerate(vocab_entries)
            if is_terrain_or_nature(str(row.get("representative_state") or row.get("token") or ""))
        ],
        dtype=np.int16,
    )

    arrays = np.load(args.samples_dir / "samples.npz", allow_pickle=False)
    try:
        dense_samples = arrays["dense"]
    finally:
        arrays.close()
    summary = load_json(args.samples_dir / "summary.json")
    rows = list(summary.get("samples", []))
    output_dir = args.output_dir or (args.samples_dir / "body_views")
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths: list[Path] = []
    index: list[dict[str, Any]] = []
    count = min(args.count, int(dense_samples.shape[0]), len(rows))
    for idx in range(count):
        row = rows[idx]
        out_path = output_dir / f"sample_{idx:03d}_body_views.png"
        render_sample(dense_samples[idx], terrain_ids, vocab_colors, row, out_path, args.panel, args.max_points, args.seed + idx)
        image_paths.append(out_path)
        index.append({"image": out_path.name, **row})
    make_contact_sheet(image_paths, output_dir / "contact_sheet.png", thumb_width=640)
    report = {
        "samples_dir": str(args.samples_dir),
        "output_dir": str(output_dir),
        "count": count,
        "terrain_vocab_ids": terrain_ids.astype(int).tolist(),
        "samples": index,
    }
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "count": count, "terrain_vocab_ids": len(terrain_ids)}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
