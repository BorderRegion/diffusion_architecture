from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .preview_recon import make_contact_sheet
from .structure_metrics import component_metrics, structure_metrics


def load_summary_rows(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("samples", [])
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def surface_mask(occ: np.ndarray) -> np.ndarray:
    if not bool(occ.any()):
        return occ.copy()
    interior = occ.copy()
    for axis in range(3):
        before = np.zeros_like(occ, dtype=bool)
        after = np.zeros_like(occ, dtype=bool)
        dst = [slice(None)] * 3
        src = [slice(None)] * 3
        dst[axis] = slice(1, None)
        src[axis] = slice(None, -1)
        before[tuple(dst)] = occ[tuple(src)]
        dst = [slice(None)] * 3
        src = [slice(None)] * 3
        dst[axis] = slice(None, -1)
        src[axis] = slice(1, None)
        after[tuple(dst)] = occ[tuple(src)]
        interior &= before & after
    return occ & ~interior


def lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a[None, :] * (1.0 - t[:, None]) + b[None, :] * t[:, None]


def base_height_colors(coords: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    if len(coords) == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    y = coords[:, 1].astype(np.float32)
    t = y / max(1.0, float(shape[1] - 1))
    low = np.asarray([51, 118, 177], dtype=np.float32)
    mid = np.asarray([76, 162, 105], dtype=np.float32)
    high = np.asarray([232, 176, 73], dtype=np.float32)
    out = np.empty((len(coords), 3), dtype=np.float32)
    lower = t <= 0.55
    if bool(lower.any()):
        out[lower] = lerp(low, mid, np.clip(t[lower] / 0.55, 0.0, 1.0))
    if bool((~lower).any()):
        out[~lower] = lerp(mid, high, np.clip((t[~lower] - 0.55) / 0.45, 0.0, 1.0))
    return out.astype(np.float32)


def shaded_colors(occ: np.ndarray, coords: np.ndarray) -> np.ndarray:
    colors = base_height_colors(coords, tuple(int(v) for v in occ.shape))
    if len(coords) == 0:
        return colors.astype(np.uint8)

    directions = np.asarray(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    normal = np.zeros((len(coords), 3), dtype=np.float32)
    exposed = np.zeros((len(coords),), dtype=np.float32)
    sx, sy, sz = occ.shape
    for idx, (x, y, z) in enumerate(coords):
        for dx, dy, dz in directions.astype(np.int32):
            nx, ny, nz = int(x) + int(dx), int(y) + int(dy), int(z) + int(dz)
            if nx < 0 or ny < 0 or nz < 0 or nx >= sx or ny >= sy or nz >= sz or not bool(occ[nx, ny, nz]):
                normal[idx] += np.asarray([dx, dy, dz], dtype=np.float32)
                exposed[idx] += 1.0

    norm = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, np.maximum(norm, 1e-6))
    light = np.asarray([-0.45, 0.85, -0.35], dtype=np.float32)
    light /= np.linalg.norm(light)
    lambert = np.maximum(0.0, normal @ light)
    shade = 0.58 + 0.36 * lambert + 0.06 * np.clip(exposed / 6.0, 0.0, 1.0)
    colors = np.clip(colors * shade[:, None], 0, 255)
    return colors.astype(np.uint8)


def scale_points(points: np.ndarray, size: tuple[int, int], pad: int) -> tuple[np.ndarray, float]:
    width, height = size
    if len(points) == 0:
        return np.zeros((0, 2), dtype=np.int32), 1.0
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    span = np.maximum(maxs - mins + 1.0, 1.0)
    scale = min((width - pad * 2) / span[0], (height - pad * 2) / span[1])
    scaled = (points - mins) * scale + pad
    return scaled.astype(np.int32), float(scale)


def draw_iso(occ: np.ndarray, coords: np.ndarray, colors: np.ndarray, panel: int, seed: int, max_points: int) -> Image.Image:
    img = Image.new("RGB", (panel, panel), (246, 246, 243))
    if len(coords) == 0:
        return img
    if max_points > 0 and len(coords) > max_points:
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(coords), int(max_points), replace=False)
        coords = coords[keep]
        colors = colors[keep]
    x = coords[:, 0].astype(np.float32)
    y = coords[:, 1].astype(np.float32)
    z = coords[:, 2].astype(np.float32)
    iso = np.stack([x - z, (x + z) * 0.54 - y * 1.08], axis=1)
    scaled, scale = scale_points(iso, (panel, panel), pad=max(28, panel // 22))
    order = np.lexsort((coords[:, 1], coords[:, 0] + coords[:, 2]))
    radius = max(2, min(8, int(scale * 0.42)))
    draw = ImageDraw.Draw(img)
    for idx in order:
        px, py = scaled[idx]
        border = (
            max(0, int(colors[idx, 0]) - 42),
            max(0, int(colors[idx, 1]) - 42),
            max(0, int(colors[idx, 2]) - 42),
        )
        draw.rectangle((px - radius - 1, py - radius - 1, px + radius + 1, py + radius + 1), fill=border)
        draw.rectangle((px - radius, py - radius, px + radius, py + radius), fill=tuple(int(c) for c in colors[idx]))
    draw.text((10, 8), "iso surface", fill=(42, 42, 42))
    return img


def visible_projection(
    coords: np.ndarray,
    colors: np.ndarray,
    plane_axes: tuple[int, int],
    depth_axis: int,
    high_depth: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if len(coords) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    best: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
    for coord, color in zip(coords, colors):
        key = (int(coord[plane_axes[0]]), int(coord[plane_axes[1]]))
        depth = int(coord[depth_axis])
        old = best.get(key)
        if old is None or (depth > old[0] if high_depth else depth < old[0]):
            best[key] = (depth, color)
    points = np.asarray(list(best.keys()), dtype=np.float32)
    out_colors = np.asarray([value[1] for value in best.values()], dtype=np.uint8)
    return points, out_colors


def draw_projection(
    coords: np.ndarray,
    colors: np.ndarray,
    panel: int,
    title: str,
    plane_axes: tuple[int, int],
    depth_axis: int,
    invert_y: bool,
    high_depth: bool = True,
) -> Image.Image:
    img = Image.new("RGB", (panel, panel), (248, 248, 246))
    points, point_colors = visible_projection(coords, colors, plane_axes, depth_axis, high_depth)
    if len(points):
        if invert_y:
            points[:, 1] = -points[:, 1]
        scaled, scale = scale_points(points, (panel, panel), pad=max(24, panel // 24))
        radius = max(2, min(10, int(scale * 0.48)))
        draw = ImageDraw.Draw(img)
        order = np.lexsort((points[:, 1], points[:, 0]))
        for idx in order:
            px, py = scaled[idx]
            draw.rectangle((px - radius, py - radius, px + radius, py + radius), fill=tuple(int(c) for c in point_colors[idx]))
    draw = ImageDraw.Draw(img)
    draw.text((10, 8), title, fill=(42, 42, 42))
    return img


def metrics_for_sample(mask: np.ndarray, idx: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if idx < len(rows):
        return rows[idx]
    return {"sample_index": idx, **component_metrics(mask), **structure_metrics(mask)}


def render_one(
    dense: np.ndarray,
    row: dict[str, Any],
    out_path: Path,
    panel: int,
    seed: int,
    max_points: int,
) -> None:
    occ = dense != 0
    surf = surface_mask(occ)
    surf_coords = np.argwhere(surf).astype(np.int32, copy=False)
    all_coords = np.argwhere(occ).astype(np.int32, copy=False)
    surf_colors = shaded_colors(occ, surf_coords)
    all_colors = shaded_colors(occ, all_coords)

    iso = draw_iso(occ, surf_coords, surf_colors, panel, seed, max_points)
    top = draw_projection(all_coords, all_colors, panel, "top height map", (0, 2), 1, invert_y=False, high_depth=True)
    front = draw_projection(all_coords, all_colors, panel, "front", (0, 1), 2, invert_y=True, high_depth=True)
    side = draw_projection(all_coords, all_colors, panel, "side", (2, 1), 0, invert_y=True, high_depth=True)

    title_h = 54
    sheet = Image.new("RGB", (panel * 2, panel * 2 + title_h), (236, 236, 233))
    draw = ImageDraw.Draw(sheet)
    title = (
        f"sample={int(row.get('sample_index', 0))} | fill={float(row.get('fill_ratio', 0.0)):.4f} | "
        f"surface={float(row.get('surface_ratio', 0.0)):.3f} | hvoid={float(row.get('height_envelope_void_ratio', 0.0)):.3f} | "
        f"bbox={float(row.get('bbox_fill_ratio', 0.0)):.3f} | comps={float(row.get('component_count', 0.0)):.1f} | "
        f"largest={float(row.get('largest_component_ratio', 0.0)):.4f}"
    )
    draw.text((12, 10), title[:190], fill=(28, 28, 28))
    draw.text((12, 31), "diagnostic colors: blue=low, green=middle, gold=high, shaded by exposed surface", fill=(70, 70, 70))
    sheet.paste(iso, (0, title_h))
    sheet.paste(top, (panel, title_h))
    sheet.paste(front, (0, title_h + panel))
    sheet.paste(side, (panel, title_h + panel))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def load_dense(path: Path) -> np.ndarray:
    arrays = np.load(path, allow_pickle=False)
    try:
        if "dense" not in arrays.files:
            raise ValueError(f"{path} does not contain a dense array")
        dense = arrays["dense"].astype(np.int16, copy=True)
    finally:
        arrays.close()
    if dense.ndim != 4:
        raise ValueError(f"expected dense shape (N,D,H,W), got {dense.shape}")
    return dense


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render clear diagnostic color galleries for binary/generated voxel structures.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--panel", type=int, default=620)
    parser.add_argument("--thumb-width", type=int, default=640)
    parser.add_argument("--max-points", type=int, default=180_000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    dense = load_dense(args.samples_npz)
    rows = load_summary_rows(args.summary)
    count = min(int(args.count), int(dense.shape[0]))
    image_paths = []
    for idx in range(count):
        mask = dense[idx] != 0
        row = metrics_for_sample(mask, idx, rows)
        row = {"sample_index": idx, **row}
        out_path = args.output_dir / f"color_sample_{idx:03d}.png"
        render_one(dense[idx], row, out_path, int(args.panel), int(args.seed) + idx, int(args.max_points))
        image_paths.append(out_path)
    make_contact_sheet(image_paths, args.output_dir / "color_contact_sheet.png", thumb_width=int(args.thumb_width))
    report = {
        "samples_npz": str(args.samples_npz),
        "summary": str(args.summary) if args.summary else None,
        "count": count,
        "panel": int(args.panel),
        "thumb_width": int(args.thumb_width),
        "images": [str(path) for path in image_paths],
        "contact_sheet": str(args.output_dir / "color_contact_sheet.png"),
    }
    (args.output_dir / "color_render_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
