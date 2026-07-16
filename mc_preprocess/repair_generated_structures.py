from __future__ import annotations

import argparse
import json
import math
from collections import Counter, deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .evaluate_structure_quality import evaluate_set, extra_structure_quality_metrics, neighbor_count_6
from .structure_metrics import average_numeric, component_metrics, connected_components, height_envelope, postprocess_occupancy_mask, structure_metrics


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


def load_summary(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def mode_material(dense: np.ndarray, mask: np.ndarray) -> int:
    values = dense[mask]
    values = values[values > 0]
    if values.size == 0:
        return 1
    return int(Counter(int(v) for v in values.tolist()).most_common(1)[0][0])


def fill_new_voxels_with_neighbors(dense: np.ndarray, original: np.ndarray, repaired_mask: np.ndarray) -> np.ndarray:
    original_mask = original != 0
    out = np.zeros_like(original)
    kept = repaired_mask & original_mask
    out[kept] = original[kept]
    new_mask = repaired_mask & ~original_mask
    if not bool(new_mask.any()):
        return out
    default = mode_material(original, original_mask)
    coords = np.argwhere(new_mask)
    sx, sy, sz = original.shape
    for x, y, z in coords:
        values = []
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            nx, ny, nz = int(x) + dx, int(y) + dy, int(z) + dz
            if 0 <= nx < sx and 0 <= ny < sy and 0 <= nz < sz and original[nx, ny, nz] > 0:
                values.append(int(original[nx, ny, nz]))
        out[x, y, z] = Counter(values).most_common(1)[0][0] if values else default
    return out


def fill_holes_2d(mask: np.ndarray) -> np.ndarray:
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or not bool(binary.any()):
        return np.zeros_like(binary, dtype=bool)
    empty = ~binary
    external = np.zeros_like(binary, dtype=bool)
    queue: deque[tuple[int, int]] = deque()
    h, w = binary.shape
    for x in range(h):
        for y in (0, w - 1):
            if empty[x, y] and not external[x, y]:
                external[x, y] = True
                queue.append((x, y))
    for y in range(w):
        for x in (0, h - 1):
            if empty[x, y] and not external[x, y]:
                external[x, y] = True
                queue.append((x, y))
    while queue:
        x, y = queue.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < h and 0 <= ny < w and empty[nx, ny] and not external[nx, ny]:
                external[nx, ny] = True
                queue.append((nx, ny))
    return empty & ~external


def components_2d(mask: np.ndarray) -> list[np.ndarray]:
    binary = np.asarray(mask, dtype=bool)
    visited = np.zeros_like(binary, dtype=bool)
    comps: list[np.ndarray] = []
    for sx, sy in np.argwhere(binary):
        x, y = int(sx), int(sy)
        if visited[x, y]:
            continue
        coords: list[tuple[int, int]] = []
        queue: deque[tuple[int, int]] = deque([(x, y)])
        visited[x, y] = True
        while queue:
            cx, cy = queue.popleft()
            coords.append((cx, cy))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < binary.shape[0] and 0 <= ny < binary.shape[1] and binary[nx, ny] and not visited[nx, ny]:
                    visited[nx, ny] = True
                    queue.append((nx, ny))
        comps.append(np.asarray(coords, dtype=np.int16))
    return comps


def selected_holes(mask: np.ndarray, max_area: int, preserve_window_min_area: int, preserve_window_max_area: int) -> np.ndarray:
    holes = fill_holes_2d(mask)
    out = np.zeros_like(holes, dtype=bool)
    for comp in components_2d(holes):
        area = int(comp.shape[0])
        if area > int(max_area):
            continue
        lo = comp.min(axis=0)
        hi = comp.max(axis=0) + 1
        extent = np.maximum(hi - lo, 1)
        aspect = float(max(extent) / max(1, min(extent)))
        rectangularity = float(area / max(1, int(extent[0] * extent[1])))
        window_like = (
            int(preserve_window_min_area) <= area <= int(preserve_window_max_area)
            and aspect <= 4.0
            and rectangularity >= 0.45
        )
        if window_like:
            continue
        out[comp[:, 0], comp[:, 1]] = True
    return out


def repair_projection_holes(
    occ: np.ndarray,
    max_facade_area: int,
    max_roof_area: int,
    preserve_window_min_area: int,
    preserve_window_max_area: int,
) -> np.ndarray:
    out = np.asarray(occ, dtype=bool).copy()
    if not bool(out.any()):
        return out

    def neighbor_span_xy(x: int, y: int, axis: int) -> tuple[int, int] | None:
        spans: list[tuple[int, int]] = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nx = int(x) + dx
            ny = int(y) + dy
            if axis == 2:
                if not (0 <= nx < out.shape[0] and 0 <= ny < out.shape[1]):
                    continue
                hits = np.flatnonzero(out[nx, ny, :])
            elif axis == 0:
                if not (0 <= nx < out.shape[2] and 0 <= ny < out.shape[1]):
                    continue
                hits = np.flatnonzero(out[:, ny, nx])
            else:
                if not (0 <= nx < out.shape[0] and 0 <= ny < out.shape[2]):
                    continue
                hits = np.flatnonzero(out[nx, :, ny])
            if hits.size:
                spans.append((int(hits.min()), int(hits.max())))
        if not spans:
            return None
        starts = np.asarray([span[0] for span in spans], dtype=np.float32)
        ends = np.asarray([span[1] for span in spans], dtype=np.float32)
        lo = int(round(float(np.median(starts))))
        hi = int(round(float(np.median(ends))))
        if hi < lo:
            hi = lo
        return lo, hi

    # Fill holes in X/Y facade projection by bridging or inferring along Z.
    xy = out.any(axis=2)
    xy_fill = selected_holes(xy, max_facade_area, preserve_window_min_area, preserve_window_max_area)
    for x, y in np.argwhere(xy_fill):
        line = out[int(x), int(y), :]
        hits = np.flatnonzero(line)
        if hits.size:
            out[int(x), int(y), int(hits.min()) : int(hits.max()) + 1] = True
        else:
            span = neighbor_span_xy(int(x), int(y), axis=2)
            if span is not None:
                out[int(x), int(y), span[0] : span[1] + 1] = True

    # Fill holes in Z/Y facade projection by bridging or inferring along X.
    zy = out.any(axis=0).T
    zy_fill = selected_holes(zy, max_facade_area, preserve_window_min_area, preserve_window_max_area)
    for z, y in np.argwhere(zy_fill):
        line = out[:, int(y), int(z)]
        hits = np.flatnonzero(line)
        if hits.size:
            out[int(hits.min()) : int(hits.max()) + 1, int(y), int(z)] = True
        else:
            span = neighbor_span_xy(int(z), int(y), axis=0)
            if span is not None:
                out[span[0] : span[1] + 1, int(y), int(z)] = True

    # Fill small holes in footprint/roof projection by bridging or inferring vertically.
    xz = out.any(axis=1)
    roof_fill = selected_holes(xz, max_roof_area, preserve_window_min_area=10**9, preserve_window_max_area=10**9)
    for x, z in np.argwhere(roof_fill):
        line = out[int(x), :, int(z)]
        hits = np.flatnonzero(line)
        if hits.size:
            out[int(x), int(hits.min()) : int(hits.max()) + 1, int(z)] = True
        else:
            span = neighbor_span_xy(int(x), int(z), axis=1)
            if span is not None:
                out[int(x), span[0] : span[1] + 1, int(z)] = True
    return out


def fill_local_surface_gaps(occ: np.ndarray, max_area: int) -> np.ndarray:
    out = np.asarray(occ, dtype=bool).copy()
    if int(max_area) <= 0 or not bool(out.any()):
        return out
    envelope = height_envelope(out)
    candidate = envelope & ~out & (neighbor_count_6(out) >= 4)
    for comp in connected_components(candidate):
        area = int(comp.shape[0])
        if area <= 0 or area > int(max_area):
            continue
        out[comp[:, 0], comp[:, 1], comp[:, 2]] = True
    return out


def parse_variant(text: str) -> dict[str, Any]:
    parts = [item.strip() for item in text.split(",") if item.strip()]
    if not parts:
        raise ValueError("empty variant")
    out: dict[str, Any] = {"name": parts[0]}
    for part in parts[1:]:
        if "=" not in part:
            raise ValueError(f"variant option must be key=value, got {part!r}")
        key, value = part.split("=", 1)
        key = key.strip().replace("-", "_")
        value = value.strip()
        if key in {
            "keep_components",
            "min_component_voxels",
            "fill_voids",
            "close_iters",
            "max_facade_area",
            "max_roof_area",
            "preserve_window_min_area",
            "preserve_window_max_area",
            "fill_local_gaps",
        }:
            out[key] = int(value)
        elif key in {"min_component_ratio"}:
            out[key] = float(value)
        else:
            raise ValueError(f"unknown variant option: {key}")
    return out


def repair_dense(dense: np.ndarray, variant: dict[str, Any]) -> np.ndarray:
    original = np.asarray(dense, dtype=np.int16)
    occ = original != 0
    repaired = postprocess_occupancy_mask(
        occ,
        keep_components_count=int(variant.get("keep_components", 1)),
        min_component_voxels=int(variant.get("min_component_voxels", 64)),
        min_component_ratio=float(variant.get("min_component_ratio", 0.0)),
        fill_voids_voxels=int(variant.get("fill_voids", 32)),
        close_iters=int(variant.get("close_iters", 0)),
    )
    repaired = repair_projection_holes(
        repaired,
        max_facade_area=int(variant.get("max_facade_area", 16)),
        max_roof_area=int(variant.get("max_roof_area", 24)),
        preserve_window_min_area=int(variant.get("preserve_window_min_area", 8)),
        preserve_window_max_area=int(variant.get("preserve_window_max_area", 96)),
    )
    repaired = fill_local_surface_gaps(repaired, int(variant.get("fill_local_gaps", 0)))
    return fill_new_voxels_with_neighbors(original, original, repaired)


def summarize(name: str, dense_rows: np.ndarray) -> dict[str, Any]:
    rows = []
    for idx, dense in enumerate(dense_rows):
        mask = dense != 0
        rows.append(
            {
                "sample_index": idx,
                "material_unique": int(len(np.unique(dense[mask]))) if bool(mask.any()) else 0,
                **component_metrics(mask),
                **structure_metrics(mask),
                **extra_structure_quality_metrics(mask),
            }
        )
    return {"variant": name, "count": int(len(rows)), "samples": rows, "average": average_numeric(rows)}


def color_for_state(state: str) -> tuple[int, int, int]:
    lower = state.lower()
    if "water" in lower or "lava" in lower:
        return (55, 125, 210)
    if "leaves" in lower or "vine" in lower or "moss" in lower:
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
    if "stone" in lower or "cobble" in lower or "andesite" in lower or "diorite" in lower or "granite" in lower:
        return (135, 135, 135)
    if "brick" in lower:
        return (145, 92, 76)
    if "air" in lower:
        return (255, 255, 255)
    return fallback_color_for_text(lower)


def fallback_color_for_text(text: str) -> tuple[int, int, int]:
    value = abs(hash(text))
    return (
        72 + value % 136,
        72 + (value // 17) % 136,
        72 + (value // 289) % 136,
    )


def vocab_colors_from_factorized_light(factorized_dir: Path) -> tuple[np.ndarray, list[dict[str, Any]]]:
    report = json.loads((factorized_dir / "material_vocab_512.json").read_text(encoding="utf-8"))
    entries = sorted(report["entries"], key=lambda row: int(row["vocab_id"]))
    colors = [(255, 255, 255)]
    for row in entries:
        state = str(row.get("representative_state") or row.get("token") or "minecraft:air")
        colors.append(color_for_state(state))
    return np.asarray(colors, dtype=np.uint8), entries


def fallback_material_colors(max_id: int) -> np.ndarray:
    size = max(2, int(max_id) + 1)
    colors = np.zeros((size, 3), dtype=np.uint8)
    colors[0] = (255, 255, 255)
    colors[1] = (94, 92, 87)
    palette = np.asarray(
        [
            (116, 83, 52),
            (154, 126, 88),
            (132, 142, 98),
            (94, 126, 151),
            (126, 96, 143),
            (168, 154, 118),
            (104, 137, 116),
            (151, 103, 83),
            (95, 104, 121),
            (172, 142, 74),
        ],
        dtype=np.uint8,
    )
    for idx in range(2, size):
        base = palette[(idx - 2) % len(palette)].astype(np.int16)
        jitter = np.asarray(((idx * 37) % 29 - 14, (idx * 53) % 31 - 15, (idx * 71) % 27 - 13), dtype=np.int16)
        colors[idx] = np.clip(base + jitter, 32, 224).astype(np.uint8)
    return colors


def load_colors(factorized_dir: Path | None, max_id: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if factorized_dir is None:
        return fallback_material_colors(max_id), []
    return vocab_colors_from_factorized_light(factorized_dir)


def scale_points(points: np.ndarray, size: tuple[int, int], pad: int = 12) -> tuple[np.ndarray, float]:
    if len(points) == 0:
        return points.astype(np.int32), 1.0
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    span = np.maximum(maxs - mins, 1)
    scale = min((size[0] - pad * 2) / span[0], (size[1] - pad * 2) / span[1])
    return ((points - mins) * scale + pad).astype(np.int32), float(scale)


def render_projection(coords: np.ndarray, colors: np.ndarray, axes: tuple[int, int], panel: int, invert_y: bool) -> Image.Image:
    img = Image.new("RGB", (panel, panel), (248, 248, 246))
    if len(coords) == 0:
        return img
    points = coords[:, axes].astype(np.float32)
    if invert_y:
        points[:, 1] = -points[:, 1]
    scaled, scale = scale_points(points, (panel, panel), pad=max(12, panel // 28))
    radius = max(1, min(4, int(scale * 0.45)))
    draw = ImageDraw.Draw(img)
    order = np.arange(len(scaled))
    if len(order) > 250_000:
        order = order[:: max(1, len(order) // 250_000)]
    for idx in order:
        x, y = scaled[idx]
        draw.rectangle((x, y, x + radius, y + radius), fill=tuple(int(c) for c in colors[idx]))
    return img


def render_iso(coords: np.ndarray, colors: np.ndarray, panel: int, max_points: int, seed: int) -> Image.Image:
    img = Image.new("RGB", (panel, panel), (248, 248, 246))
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
    iso = np.stack([x - z, (x + z) * 0.55 - y * 1.15], axis=1)
    scaled, scale = scale_points(iso, (panel, panel), pad=max(18, panel // 20))
    radius = max(1, min(4, int(scale * 0.35)))
    order = np.lexsort((coords[:, 1], coords[:, 2] + coords[:, 0]))
    draw = ImageDraw.Draw(img)
    for idx in order:
        px, py = scaled[idx]
        draw.rectangle((px, py, px + radius, py + radius), fill=tuple(int(c) for c in colors[idx]))
    return img


def enhance_preview_colors(coords: np.ndarray, colors: np.ndarray, dense_shape: tuple[int, ...]) -> np.ndarray:
    if len(coords) == 0:
        return colors.astype(np.uint8, copy=False)
    rgb = colors.astype(np.float32, copy=True)
    y = coords[:, 1].astype(np.float32)
    height_t = y / max(1.0, float(dense_shape[1] - 1))
    depth = coords[:, 0].astype(np.float32) + coords[:, 2].astype(np.float32)
    span = max(1.0, float(depth.max() - depth.min()))
    shade = 0.68 + 0.22 * ((depth - depth.min()) / span) + 0.10 * height_t
    rgb *= shade[:, None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def render_sample_light(
    dense: np.ndarray,
    colors_table: np.ndarray,
    row: dict[str, Any],
    out_path: Path,
    panel: int,
    max_points: int,
    seed: int,
) -> None:
    coords = np.argwhere(dense != 0).astype(np.int32, copy=False)
    if len(coords):
        ids = dense[coords[:, 0], coords[:, 1], coords[:, 2]].astype(np.int64, copy=False)
        ids = np.clip(ids, 0, len(colors_table) - 1)
        colors = enhance_preview_colors(coords, colors_table[ids], dense.shape)
    else:
        colors = np.zeros((0, 3), dtype=np.uint8)
    iso = render_iso(coords, colors, panel, max_points, seed)
    top = render_projection(coords, colors, (0, 2), panel, invert_y=False)
    front = render_projection(coords, colors, (0, 1), panel, invert_y=True)
    side = render_projection(coords, colors, (2, 1), panel, invert_y=True)
    title_h = 34
    sheet = Image.new("RGB", (panel * 2, panel * 2 + title_h), (238, 238, 236))
    sheet.paste(iso, (0, title_h))
    sheet.paste(top, (panel, title_h))
    sheet.paste(front, (0, panel + title_h))
    sheet.paste(side, (panel, panel + title_h))
    draw = ImageDraw.Draw(sheet)
    title = (
        f"sample={int(row.get('sample_index', 0))} | fill={float(row.get('fill_ratio', 0.0)):.3f} | "
        f"largest={float(row.get('largest_component_ratio', 0.0)):.2f} | comps={float(row.get('component_count', 0.0)):.0f}"
    )
    draw.text((8, 8), title[:120], fill=(35, 35, 35))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def make_contact_sheet(image_paths: list[Path], out_path: Path, thumb_width: int = 420) -> None:
    if not image_paths:
        return
    thumbs = []
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        ratio = thumb_width / max(1, img.width)
        thumbs.append(img.resize((thumb_width, int(img.height * ratio))))
    cols = 2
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
    parser = argparse.ArgumentParser(description="Apply material-preserving structure repair variants to generated samples.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--factorized-dir", type=Path)
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        help="Variant as name,key=value... Supported keys: max_facade_area,max_roof_area,preserve_window_min_area,preserve_window_max_area,keep_components,min_component_voxels,fill_voids,close_iters.",
    )
    parser.add_argument("--preview-count", type=int, default=8)
    parser.add_argument("--panel", type=int, default=220)
    parser.add_argument("--thumb-width", type=int, default=380)
    parser.add_argument("--max-points", type=int, default=140_000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    variants = [parse_variant(value) for value in args.variant]
    if not variants:
        variants = [
            parse_variant("repair_light,close_iters=1,fill_voids=64,max_facade_area=24,max_roof_area=32,preserve_window_min_area=10"),
            parse_variant("repair_medium,close_iters=1,fill_voids=96,max_facade_area=48,max_roof_area=64,preserve_window_min_area=24"),
            parse_variant("repair_strong,close_iters=2,fill_voids=128,max_facade_area=96,max_roof_area=128,preserve_window_min_area=999"),
        ]

    dense = load_dense(args.samples_npz)
    source_summary = load_summary(args.summary)
    colors_table, vocab_entries = load_colors(args.factorized_dir, int(dense.max(initial=0)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for variant in variants:
        name = str(variant["name"])
        out_dir = args.output_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)
        repaired = np.stack([repair_dense(row, variant) for row in dense], axis=0).astype(np.int16, copy=False)
        np.savez_compressed(out_dir / "samples.npz", dense=repaired)
        report = summarize(name, repaired)
        payload = {
            "source_samples_npz": str(args.samples_npz),
            "source_summary": str(args.summary) if args.summary else None,
            "source_average": source_summary.get("average") if isinstance(source_summary, dict) else None,
            "repair_variant": variant,
            "vocab_entries": vocab_entries,
            **report,
        }
        (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        image_paths = []
        for idx, row in enumerate(repaired[: int(args.preview_count)]):
            out_path = out_dir / f"sample_{idx:03d}.png"
            render_sample_light(row, colors_table, report["samples"][idx], out_path, int(args.panel), int(args.max_points), int(args.seed) + idx)
            image_paths.append(out_path)
        make_contact_sheet(image_paths, out_dir / "contact_sheet.png", thumb_width=int(args.thumb_width))
        quality_dir = out_dir / "structure_quality"
        evaluate_set(name, out_dir / "samples.npz", out_dir / "summary.json", quality_dir, int(args.preview_count), 460, int(args.seed) + 10_000)
        summaries.append({"variant": name, **report["average"], "quality_dir": str(quality_dir / name)})
    (args.output_dir / "summary_all.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "variants": summaries}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
