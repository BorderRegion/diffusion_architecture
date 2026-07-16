from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .evaluate_structure_quality import fill_holes_2d, neighbor_count_6
from .preview import color_for_state
from .preview_recon import load_vocab_entries, make_contact_sheet
from .repair_generated_structures import fallback_material_colors


def load_dense(path: Path) -> np.ndarray:
    arrays = np.load(path, allow_pickle=False)
    try:
        if "dense" not in arrays.files:
            raise ValueError(f"{path} does not contain dense samples")
        dense = arrays["dense"].astype(np.int16, copy=True)
    finally:
        arrays.close()
    if dense.ndim != 4:
        raise ValueError(f"expected dense shape (N,D,H,W), got {dense.shape}")
    return dense


def load_summary_rows(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("samples", []) if isinstance(data, dict) else []
    return [dict(row) for row in rows if isinstance(row, dict)]


def presentation_color_for_state(state: str) -> tuple[int, int, int]:
    lower = state.lower()
    if "air" in lower:
        return (255, 255, 255)
    if "glass" in lower or "ice" in lower:
        return (82, 190, 225)
    if "door" in lower or "trapdoor" in lower:
        return (92, 55, 30)
    if "fence" in lower:
        return (96, 62, 35)
    if "stairs" in lower or "slab" in lower:
        if "stone" in lower or "brick" in lower or "cobble" in lower:
            return (122, 124, 124)
        return (150, 88, 38)
    if "log" in lower or "wood" in lower:
        return (116, 74, 42)
    if "planks" in lower:
        return (166, 104, 49)
    if "brick" in lower:
        return (166, 84, 64)
    if "stone" in lower or "cobble" in lower or "andesite" in lower or "diorite" in lower or "granite" in lower:
        return (142, 144, 144)
    if "leaves" in lower or "vine" in lower or "moss" in lower:
        return (70, 142, 78)
    if "grass" in lower:
        return (92, 158, 72)
    if "water" in lower:
        return (66, 128, 210)
    return color_for_state(state)


def load_material_vocab_entries(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = [dict(row) for row in data.get("entries", []) if isinstance(row, dict)]
    return sorted(entries, key=lambda row: int(row.get("vocab_id", 0)))


def color_table_from_material_entries(
    entries: list[dict[str, Any]],
    max_id: int,
    id_offset: int,
    palette_style: str,
) -> np.ndarray:
    highest_vocab_id = max((int(row.get("vocab_id", 0)) for row in entries), default=0)
    size = max(int(max_id) + 1, highest_vocab_id + int(id_offset) + 1, 2)
    colors = fallback_material_colors(size)
    if int(id_offset) == 1:
        colors[0] = (255, 255, 255)
    color_fn = presentation_color_for_state if palette_style == "presentation" else color_for_state
    for row in entries:
        dense_id = int(row.get("vocab_id", 0)) + int(id_offset)
        if 0 <= dense_id < len(colors):
            state = str(row.get("representative_state") or row.get("token") or "minecraft:air")
            colors[dense_id] = color_fn(state)
    return colors


def resolve_material_vocab_path(
    export_dir: Path | None,
    factorized_dir: Path | None,
    material_vocab: Path | None,
    vocab_size: int,
) -> tuple[Path | None, str]:
    if material_vocab is not None:
        return material_vocab, "material_vocab"
    if factorized_dir is not None:
        return factorized_dir / "material_vocab_512.json", "factorized_dir"
    if export_dir is not None:
        candidate = export_dir / f"material_vocab_{vocab_size}.json"
        if candidate.exists():
            return candidate, "export_dir_material_vocab"
    return None, "train_vocab_or_fallback"


def resolve_material_id_offset(source: str, value: str) -> int:
    if value != "auto":
        return int(value)
    if source == "factorized_dir":
        return 1
    return 0


def load_color_table(
    export_dir: Path | None,
    factorized_dir: Path | None,
    material_vocab: Path | None,
    vocab_size: int,
    dense: np.ndarray,
    material_id_offset: str,
    palette_style: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    max_id = int(dense.max(initial=0))
    material_path, source = resolve_material_vocab_path(export_dir, factorized_dir, material_vocab, vocab_size)
    if material_path is not None and material_path.exists():
        try:
            id_offset = resolve_material_id_offset(source, material_id_offset)
            entries = load_material_vocab_entries(material_path)
            return color_table_from_material_entries(entries, max_id, id_offset, palette_style), {
                "color_source": source,
                "material_vocab": str(material_path),
                "material_id_offset": id_offset,
                "material_entries": len(entries),
                "palette_style": str(palette_style),
            }
        except Exception:
            pass
    if export_dir is not None:
        try:
            entries = load_vocab_entries(export_dir, vocab_size)
            color_fn = presentation_color_for_state if palette_style == "presentation" else color_for_state
            colors = np.asarray(
                [color_fn(str(row.get("representative_state") or row.get("token") or "minecraft:air")) for row in entries],
                dtype=np.uint8,
            )
            if len(colors) > max_id:
                return colors, {
                    "color_source": "export_dir_train_vocab",
                    "export_dir": str(export_dir),
                    "material_vocab": None,
                    "material_id_offset": 0,
                    "material_entries": len(entries),
                    "palette_style": str(palette_style),
                }
        except Exception:
            pass
    return fallback_material_colors(max(max_id + 1, int(vocab_size))), {
        "color_source": "fallback",
        "export_dir": str(export_dir) if export_dir else None,
        "factorized_dir": str(factorized_dir) if factorized_dir else None,
        "material_vocab": str(material_vocab) if material_vocab else None,
        "material_id_offset": None,
        "material_entries": 0,
        "palette_style": str(palette_style),
    }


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


def height_palette(coords: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    if len(coords) == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    y = coords[:, 1].astype(np.float32)
    t = y / max(1.0, float(shape[1] - 1))
    low = np.asarray([45, 112, 179], dtype=np.float32)
    mid = np.asarray([79, 151, 92], dtype=np.float32)
    high = np.asarray([226, 173, 70], dtype=np.float32)
    out = np.empty((len(coords), 3), dtype=np.float32)
    lower = t <= 0.56
    out[lower] = low[None, :] * (1.0 - (t[lower] / 0.56)[:, None]) + mid[None, :] * (t[lower] / 0.56)[:, None]
    u = np.clip((t[~lower] - 0.56) / 0.44, 0.0, 1.0)
    out[~lower] = mid[None, :] * (1.0 - u[:, None]) + high[None, :] * u[:, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def heat_palette(values: np.ndarray, max_value: float) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float32)
    if vals.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    t = np.clip(vals / max(1.0, float(max_value)), 0.0, 1.0)
    low = np.asarray([248, 248, 245], dtype=np.float32)
    mid = np.asarray([238, 174, 72], dtype=np.float32)
    high = np.asarray([214, 55, 55], dtype=np.float32)
    out = np.empty((vals.size, 3), dtype=np.float32)
    lower = t <= 0.55
    u0 = np.clip(t[lower] / 0.55, 0.0, 1.0)
    out[lower] = low[None, :] * (1.0 - u0[:, None]) + mid[None, :] * u0[:, None]
    u1 = np.clip((t[~lower] - 0.55) / 0.45, 0.0, 1.0)
    out[~lower] = mid[None, :] * (1.0 - u1[:, None]) + high[None, :] * u1[:, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def colors_for_coords(dense: np.ndarray, coords: np.ndarray, color_table: np.ndarray, color_mode: str) -> np.ndarray:
    if len(coords) == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    ids = dense[coords[:, 0], coords[:, 1], coords[:, 2]].astype(np.int64, copy=False)
    ids = np.clip(ids, 0, len(color_table) - 1)
    material = color_table[ids].astype(np.float32)
    height = height_palette(coords, tuple(int(v) for v in dense.shape)).astype(np.float32)
    if color_mode == "material":
        base = material
    elif color_mode == "hybrid":
        base = material * 0.55 + height * 0.45
    else:
        base = height
    return np.clip(base, 0, 255).astype(np.uint8)


def shaded_surface_colors(occ: np.ndarray, coords: np.ndarray, colors: np.ndarray) -> np.ndarray:
    if len(coords) == 0:
        return colors
    directions = np.asarray(
        [
            [-1, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
        ],
        dtype=np.int16,
    )
    normal = np.zeros((len(coords), 3), dtype=np.float32)
    exposed = np.zeros((len(coords),), dtype=np.float32)
    sx, sy, sz = occ.shape
    for idx, (x, y, z) in enumerate(coords):
        for dx, dy, dz in directions:
            nx, ny, nz = int(x) + int(dx), int(y) + int(dy), int(z) + int(dz)
            if nx < 0 or ny < 0 or nz < 0 or nx >= sx or ny >= sy or nz >= sz or not bool(occ[nx, ny, nz]):
                normal[idx] += np.asarray([dx, dy, dz], dtype=np.float32)
                exposed[idx] += 1.0
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    light = np.asarray([-0.55, 0.90, -0.35], dtype=np.float32)
    light /= np.linalg.norm(light)
    lambert = np.maximum(0.0, normal @ light)
    shade = 0.62 + 0.32 * lambert + 0.06 * np.clip(exposed / 6.0, 0.0, 1.0)
    return np.clip(colors.astype(np.float32) * shade[:, None], 0, 255).astype(np.uint8)


def scale_points(points: np.ndarray, width: int, height: int, pad: int) -> tuple[np.ndarray, float]:
    if len(points) == 0:
        return np.zeros((0, 2), dtype=np.int32), 1.0
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    span = np.maximum(maxs - mins + 1.0, 1.0)
    scale = min((width - pad * 2) / span[0], (height - pad * 2) / span[1])
    scaled = (points - mins) * scale + pad
    return scaled.astype(np.int32), float(scale)


def draw_iso_panel(occ: np.ndarray, coords: np.ndarray, colors: np.ndarray, size: tuple[int, int], seed: int, max_points: int) -> Image.Image:
    width, height = size
    img = Image.new("RGB", size, (246, 246, 242))
    draw = ImageDraw.Draw(img)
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
    iso = np.stack([x - z, (x + z) * 0.52 - y * 1.05], axis=1)
    scaled, scale = scale_points(iso, width, height, pad=max(24, min(width, height) // 22))
    radius = max(2, min(9, int(scale * 0.48)))
    order = np.lexsort((coords[:, 1], coords[:, 0] + coords[:, 2]))
    for idx in order:
        px, py = int(scaled[idx, 0]), int(scaled[idx, 1])
        fill = tuple(int(c) for c in colors[idx])
        outline = tuple(max(0, int(c) - 55) for c in colors[idx])
        diamond = [(px, py - radius), (px + radius, py), (px, py + radius), (px - radius, py)]
        draw.polygon(diamond, fill=outline)
        inner = max(1, radius - 1)
        diamond_inner = [(px, py - inner), (px + inner, py), (px, py + inner), (px - inner, py)]
        draw.polygon(diamond_inner, fill=fill)
    draw.text((12, 10), "isometric surface", fill=(45, 45, 45))
    return img


def iso_project(points: np.ndarray) -> np.ndarray:
    x = points[:, 0].astype(np.float32)
    y = points[:, 1].astype(np.float32)
    z = points[:, 2].astype(np.float32)
    return np.stack([x - z, (x + z) * 0.52 - y * 1.05], axis=1)


def shade_color(color: np.ndarray, factor: float) -> tuple[int, int, int]:
    rgb = np.clip(color.astype(np.float32) * float(factor), 0, 255).astype(np.uint8)
    return tuple(int(v) for v in rgb)


def exposed(occ: np.ndarray, x: int, y: int, z: int, dx: int, dy: int, dz: int) -> bool:
    nx, ny, nz = x + dx, y + dy, z + dz
    sx, sy, sz = occ.shape
    return nx < 0 or ny < 0 or nz < 0 or nx >= sx or ny >= sy or nz >= sz or not bool(occ[nx, ny, nz])


def draw_solid_iso_panel(occ: np.ndarray, coords: np.ndarray, colors: np.ndarray, size: tuple[int, int]) -> Image.Image:
    width, height = size
    img = Image.new("RGB", size, (246, 246, 242))
    draw = ImageDraw.Draw(img)
    if len(coords) == 0:
        return img

    face_defs = [
        ("x", (1, 0, 0), np.asarray([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]], dtype=np.float32), 0.78),
        ("z", (0, 0, 1), np.asarray([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float32), 0.88),
        ("top", (0, 1, 0), np.asarray([[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=np.float32), 1.08),
    ]
    faces: list[tuple[float, str, np.ndarray, np.ndarray, float]] = []
    for coord, color in zip(coords, colors):
        x, y, z = (int(coord[0]), int(coord[1]), int(coord[2]))
        base = np.asarray([x, y, z], dtype=np.float32)
        for name, normal, corners, shade in face_defs:
            if exposed(occ, x, y, z, int(normal[0]), int(normal[1]), int(normal[2])):
                polygon3 = corners + base[None, :]
                depth = float(x + z + y * 0.08)
                faces.append((depth, name, polygon3, color, shade))
    if not faces:
        return draw_iso_panel(occ, coords, colors, size, seed=0, max_points=0)

    all_points = np.concatenate([face[2] for face in faces], axis=0)
    projected = iso_project(all_points)
    pad = max(26, min(width, height) // 20)
    scaled_all, scale = scale_points(projected, width, height, pad=pad)
    cursor = 0
    scaled_faces: list[tuple[float, str, np.ndarray, np.ndarray, float]] = []
    for depth, name, polygon3, color, shade in faces:
        pts = scaled_all[cursor : cursor + 4]
        cursor += 4
        scaled_faces.append((depth, name, pts, color, shade))

    name_order = {"x": 0, "z": 1, "top": 2}
    scaled_faces.sort(key=lambda item: (item[0], name_order.get(item[1], 0)))
    outline_alpha = 0.55 if scale >= 7.5 else 0.35
    for _depth, name, pts, color, shade in scaled_faces:
        fill = shade_color(color, shade)
        outline = tuple(max(0, int(v * outline_alpha)) for v in fill)
        xy = [(int(px), int(py)) for px, py in pts]
        draw.polygon(xy, fill=fill)
        if scale >= 4.0:
            draw.line([*xy, xy[0]], fill=outline, width=1)
    draw.text((12, 10), "isometric solid faces", fill=(45, 45, 45))
    return img


def visible_projection(
    coords: np.ndarray,
    colors: np.ndarray,
    plane_axes: tuple[int, int],
    depth_axis: int,
    high_depth: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if len(coords) == 0:
        return np.zeros((0, 2), dtype=np.int16), np.zeros((0, 3), dtype=np.uint8)
    best: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
    for coord, color in zip(coords, colors):
        key = (int(coord[plane_axes[0]]), int(coord[plane_axes[1]]))
        depth = int(coord[depth_axis])
        old = best.get(key)
        if old is None or (depth > old[0] if high_depth else depth < old[0]):
            best[key] = (depth, color)
    points = np.asarray(list(best.keys()), dtype=np.int16)
    out_colors = np.asarray([value[1] for value in best.values()], dtype=np.uint8)
    return points, out_colors


def draw_projection_panel(
    coords: np.ndarray,
    colors: np.ndarray,
    size: tuple[int, int],
    title: str,
    plane_axes: tuple[int, int],
    depth_axis: int,
    invert_y: bool,
    high_depth: bool = True,
) -> Image.Image:
    width, height = size
    img = Image.new("RGB", size, (248, 248, 245))
    draw = ImageDraw.Draw(img)
    points, point_colors = visible_projection(coords, colors, plane_axes, depth_axis, high_depth)
    if len(points):
        pts = points.astype(np.float32)
        if invert_y:
            pts[:, 1] = -pts[:, 1]
        pad = max(20, min(width, height) // 18)
        scaled, scale = scale_points(pts, width, height, pad=pad)
        cell = max(2, min(18, int(math.ceil(scale))))
        order = np.lexsort((pts[:, 1], pts[:, 0]))
        for idx in order:
            px, py = int(scaled[idx, 0]), int(scaled[idx, 1])
            fill = tuple(int(c) for c in point_colors[idx])
            draw.rectangle((px, py, px + cell, py + cell), fill=fill)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(210, 210, 206))
    draw.text((10, 8), title, fill=(45, 45, 45))
    return img


def height_bounds(occ: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    footprint = occ.any(axis=1)
    min_y = np.full((occ.shape[0], occ.shape[2]), -1, dtype=np.int16)
    max_y = np.full((occ.shape[0], occ.shape[2]), -1, dtype=np.int16)
    if not bool(footprint.any()):
        return min_y, max_y
    first = occ.argmax(axis=1)
    last = occ.shape[1] - 1 - occ[:, ::-1, :].argmax(axis=1)
    min_y[footprint] = first[footprint].astype(np.int16, copy=False)
    max_y[footprint] = last[footprint].astype(np.int16, copy=False)
    return min_y, max_y


def draw_grid_panel(
    points: np.ndarray,
    colors: np.ndarray,
    size: tuple[int, int],
    title: str,
    invert_y: bool = False,
    background: tuple[int, int, int] = (248, 248, 245),
) -> Image.Image:
    width, height = size
    img = Image.new("RGB", size, background)
    draw = ImageDraw.Draw(img)
    if len(points):
        pts = points.astype(np.float32, copy=True)
        if invert_y:
            pts[:, 1] = -pts[:, 1]
        pad = max(18, min(width, height) // 18)
        scaled, scale = scale_points(pts, width, height, pad=pad)
        cell = max(2, min(20, int(math.ceil(scale))))
        order = np.lexsort((pts[:, 1], pts[:, 0]))
        for idx in order:
            px, py = int(scaled[idx, 0]), int(scaled[idx, 1])
            fill = tuple(int(c) for c in colors[idx])
            draw.rectangle((px, py, px + cell, py + cell), fill=fill)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(210, 210, 206))
    draw.text((10, 8), title, fill=(45, 45, 45))
    return img


def draw_height_panel(occ: np.ndarray, size: tuple[int, int]) -> Image.Image:
    min_y, max_y = height_bounds(occ)
    footprint = max_y >= 0
    points = np.argwhere(footprint).astype(np.int16, copy=False)
    if len(points) == 0:
        return draw_grid_panel(points, np.zeros((0, 3), dtype=np.uint8), size, "height map")
    heights = (max_y[footprint] - min_y[footprint] + 1).astype(np.float32, copy=False)
    coords = np.zeros((len(points), 3), dtype=np.int16)
    coords[:, 1] = np.clip(max_y[footprint], 0, occ.shape[1] - 1)
    colors = height_palette(coords, tuple(int(v) for v in occ.shape))
    panel = draw_grid_panel(points[:, [0, 1]], colors, size, "height map / taller = warmer")
    draw = ImageDraw.Draw(panel)
    draw.text((10, 28), f"height range {int(heights.min())}-{int(heights.max())}", fill=(70, 70, 70))
    return panel


def draw_surface_gap_panel(occ: np.ndarray, size: tuple[int, int]) -> Image.Image:
    min_y, max_y = height_bounds(occ)
    footprint = max_y >= 0
    gap_counts = np.zeros_like(max_y, dtype=np.int16)
    if bool(footprint.any()):
        y = np.arange(occ.shape[1], dtype=np.int16)[None, :, None]
        envelope = footprint[:, None, :] & (y >= min_y[:, None, :]) & (y <= max_y[:, None, :])
        candidate = envelope & ~occ & (neighbor_count_6(occ) >= 4)
        gap_counts = candidate.sum(axis=1).astype(np.int16, copy=False)
    points = np.argwhere(footprint).astype(np.int16, copy=False)
    if len(points) == 0:
        return draw_grid_panel(points, np.zeros((0, 3), dtype=np.uint8), size, "surface gap heat")
    values = gap_counts[footprint].astype(np.float32, copy=False)
    colors = heat_palette(values, max(1.0, float(values.max(initial=0))))
    no_gap = values <= 0
    if bool(no_gap.any()):
        colors[no_gap] = np.asarray([226, 232, 226], dtype=np.uint8)
    panel = draw_grid_panel(points[:, [0, 1]], colors, size, "surface gap heat / red = local dents")
    draw = ImageDraw.Draw(panel)
    gap_cols = int((values > 0).sum())
    total = int(len(values))
    draw.text((10, 28), f"gap columns {gap_cols}/{total}", fill=(70, 70, 70))
    return panel


def draw_projection_hole_panel(occ: np.ndarray, size: tuple[int, int]) -> Image.Image:
    front = occ.any(axis=2)
    side = occ.any(axis=0).T
    roof = occ.any(axis=1)
    panels = [("front", front), ("side", side), ("roof", roof)]
    scores: list[tuple[str, int, np.ndarray]] = []
    for label, mask in panels:
        holes = fill_holes_2d(mask)
        scores.append((label, int(holes.sum()), holes))
    label, hole_count, holes = max(scores, key=lambda item: item[1])
    selected_mask = next(mask for name, mask in panels if name == label)
    points: list[tuple[int, int]] = []
    colors: list[tuple[int, int, int]] = []
    base = dict.fromkeys(map(tuple, np.argwhere(selected_mask)), (176, 188, 178))
    for point, color in base.items():
        points.append((int(point[0]), int(point[1])))
        colors.append(color)
    for x, y in np.argwhere(holes):
        points.append((int(x), int(y)))
        colors.append((218, 62, 58))
    pts = np.asarray(points, dtype=np.int16) if points else np.zeros((0, 2), dtype=np.int16)
    cols = np.asarray(colors, dtype=np.uint8) if colors else np.zeros((0, 3), dtype=np.uint8)
    panel = draw_grid_panel(pts, cols, size, f"{label} holes / red = enclosed air", invert_y=(label != "roof"))
    draw = ImageDraw.Draw(panel)
    draw.text((10, 28), f"hole cells {hole_count}", fill=(70, 70, 70))
    return panel


def metric_text(row: dict[str, Any]) -> str:
    parts = [
        f"sample={int(float(row.get('sample_index', 0)))}",
        f"fill={float(row.get('fill_ratio', 0.0)):.3f}",
        f"lcr={float(row.get('largest_component_ratio', 0.0)):.4f}",
        f"holes={float(row.get('accidental_hole_score', 0.0)):.4f}",
        f"gap={float(row.get('local_surface_gap_score', 0.0)):.4f}",
        f"nonbox={float(row.get('non_box_score', 0.0)):.3f}",
    ]
    style = row.get("style_condition") or row.get("style") or row.get("condition_values", {}).get("style") if isinstance(row.get("condition_values"), dict) else None
    if style:
        parts.insert(1, f"style={style}")
    return " | ".join(parts)


def render_sample(
    dense: np.ndarray,
    row: dict[str, Any],
    color_table: np.ndarray,
    out_path: Path,
    panel: int,
    color_mode: str,
    iso_mode: str,
    seed: int,
    max_points: int,
    diagnostics: str,
) -> None:
    occ = dense != 0
    surf = surface_mask(occ)
    surf_coords = np.argwhere(surf).astype(np.int16, copy=False)
    all_coords = np.argwhere(occ).astype(np.int16, copy=False)
    surf_colors = colors_for_coords(dense, surf_coords, color_table, color_mode)
    surf_colors = shaded_surface_colors(occ, surf_coords, surf_colors)
    all_colors = colors_for_coords(dense, all_coords, color_table, color_mode)

    iso_w = int(panel * 1.34)
    iso_h = panel
    full = diagnostics == "full"
    rich = diagnostics in {"rich", "full"}
    if full:
        side_w = max(740, int(panel * 1.18))
        side_h = max(150, int((panel - 20) / 3))
    else:
        side_w = max(520 if rich else 260, int(panel * (0.96 if rich else 0.72)))
        side_h = max(180 if rich else 190, int((panel - (10 if rich else 14)) / (2 if rich else 3)))
    title_h = 58
    gutter = 14
    width = iso_w + side_w + gutter
    height = title_h + panel
    sheet = Image.new("RGB", (width, height), (235, 235, 231))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 9), metric_text(row)[:180], fill=(28, 28, 28))
    draw.text((12, 32), f"color={color_mode}; iso={iso_mode}; red panels expose holes/gaps", fill=(78, 78, 76))
    if iso_mode == "points":
        iso = draw_iso_panel(occ, surf_coords, surf_colors, (iso_w, iso_h), seed, max_points)
    else:
        iso = draw_solid_iso_panel(occ, surf_coords, surf_colors, (iso_w, iso_h))
    sheet.paste(iso, (0, title_h))
    x = iso_w + gutter
    if full:
        sub_w = int((side_w - 10) / 2)
        sub_h = side_h
        panels = [
            draw_projection_panel(all_coords, all_colors, (sub_w, sub_h), "top / footprint", (0, 2), 1, False, True),
            draw_height_panel(occ, (sub_w, sub_h)),
            draw_projection_panel(all_coords, all_colors, (sub_w, sub_h), "front silhouette", (0, 1), 2, True, True),
            draw_projection_panel(all_coords, all_colors, (sub_w, sub_h), "side silhouette", (2, 1), 0, True, True),
            draw_surface_gap_panel(occ, (sub_w, sub_h)),
            draw_projection_hole_panel(occ, (sub_w, sub_h)),
        ]
        for pidx, panel_img in enumerate(panels):
            px = x + (pidx % 2) * (sub_w + 10)
            py = title_h + (pidx // 2) * (sub_h + 10)
            sheet.paste(panel_img, (px, py))
    elif rich:
        sub_w = int((side_w - 8) / 2)
        sub_h = side_h
        top = draw_projection_panel(all_coords, all_colors, (sub_w, sub_h), "top / footprint", (0, 2), 1, False, True)
        height_map = draw_height_panel(occ, (sub_w, sub_h))
        front = draw_projection_panel(all_coords, all_colors, (sub_w, sub_h), "front silhouette", (0, 1), 2, True, True)
        gap_heat = draw_surface_gap_panel(occ, (sub_w, sub_h))
        sheet.paste(top, (x, title_h))
        sheet.paste(height_map, (x + sub_w + 8, title_h))
        sheet.paste(front, (x, title_h + sub_h + 10))
        sheet.paste(gap_heat, (x + sub_w + 8, title_h + sub_h + 10))
    else:
        top = draw_projection_panel(all_coords, all_colors, (side_w, side_h), "top / footprint", (0, 2), 1, False, True)
        front = draw_projection_panel(all_coords, all_colors, (side_w, side_h), "front silhouette", (0, 1), 2, True, True)
        side = draw_projection_panel(all_coords, all_colors, (side_w, side_h), "side silhouette", (2, 1), 0, True, True)
        sheet.paste(top, (x, title_h))
        sheet.paste(front, (x, title_h + side_h + 7))
        sheet.paste(side, (x, title_h + (side_h + 7) * 2))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render clearer presentation galleries for generated voxel buildings.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--factorized-dir", type=Path)
    parser.add_argument("--material-vocab", type=Path)
    parser.add_argument("--material-id-offset", choices=["auto", "0", "1"], default="auto")
    parser.add_argument("--palette-style", choices=["vocab", "presentation"], default="presentation")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--panel", type=int, default=680)
    parser.add_argument("--thumb-width", type=int, default=980)
    parser.add_argument("--color-mode", choices=["height", "material", "hybrid"], default="hybrid")
    parser.add_argument("--iso-mode", choices=["solid", "points"], default="solid")
    parser.add_argument("--diagnostics", choices=["full", "rich", "basic"], default="full")
    parser.add_argument("--max-points", type=int, default=220_000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    dense = load_dense(args.samples_npz)
    rows = load_summary_rows(args.summary)
    colors, color_info = load_color_table(
        args.export_dir,
        args.factorized_dir,
        args.material_vocab,
        args.vocab_size,
        dense,
        str(args.material_id_offset),
        str(args.palette_style),
    )
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths: list[Path] = []
    count = min(int(args.count), int(dense.shape[0]))
    for idx in range(count):
        row = dict(rows[idx]) if idx < len(rows) else {}
        row["sample_index"] = idx
        path = output_dir / f"presentation_sample_{idx:03d}.png"
        render_sample(
            dense[idx],
            row,
            colors,
            path,
            int(args.panel),
            str(args.color_mode),
            str(args.iso_mode),
            int(args.seed) + idx,
            int(args.max_points),
            str(args.diagnostics),
        )
        image_paths.append(path)
    make_contact_sheet(image_paths, output_dir / "presentation_contact_sheet.png", thumb_width=int(args.thumb_width))
    report = {
        "samples_npz": str(args.samples_npz),
        "summary": str(args.summary) if args.summary else None,
        "output_dir": str(output_dir),
        "count": count,
        "panel": int(args.panel),
        "color_mode": str(args.color_mode),
        "color_info": color_info,
        "iso_mode": str(args.iso_mode),
        "diagnostics": str(args.diagnostics),
        "contact_sheet": "presentation_contact_sheet.png",
    }
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "count": count, "contact_sheet": "presentation_contact_sheet.png"}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
