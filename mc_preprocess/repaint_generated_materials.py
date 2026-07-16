from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .evaluate_structure_quality import evaluate_set, extra_structure_quality_metrics
from .repair_generated_structures import color_for_state, load_colors, load_dense, load_summary, make_contact_sheet, render_sample_light
from .structure_metrics import average_numeric, component_metrics, structure_metrics


def load_vocab_entries(factorized_dir: Path | None, summary: dict[str, Any]) -> list[dict[str, Any]]:
    if factorized_dir is not None:
        path = factorized_dir / "material_vocab_512.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return sorted(data.get("entries", []), key=lambda row: int(row.get("vocab_id", 0)))
    entries = summary.get("vocab_entries") if isinstance(summary, dict) else None
    if isinstance(entries, list) and entries:
        return sorted([dict(row) for row in entries if isinstance(row, dict)], key=lambda row: int(row.get("vocab_id", 0)))
    return []


def colors_from_entries(entries: list[dict[str, Any]], max_id: int) -> np.ndarray:
    if not entries:
        colors, _ = load_colors(None, max_id)
        return colors
    size = max(max_id + 1, max((int(row.get("vocab_id", 0)) + 1 for row in entries), default=0) + 1, 2)
    colors = np.zeros((size, 3), dtype=np.uint8)
    colors[0] = (255, 255, 255)
    for row in entries:
        dense_id = int(row.get("vocab_id", 0)) + 1
        if 0 <= dense_id < size:
            state = str(row.get("representative_state") or row.get("token") or "minecraft:air")
            colors[dense_id] = color_for_state(state)
    if colors[1].sum() == 0:
        colors[1] = (94, 92, 87)
    return colors


def find_material(entries: list[dict[str, Any]], terms: tuple[str, ...], fallback: int) -> int:
    scored: list[tuple[int, int]] = []
    for row in entries:
        text = f"{row.get('representative_state') or ''} {row.get('token') or ''}".lower()
        for rank, term in enumerate(terms):
            if term in text:
                scored.append((rank, int(row.get("vocab_id", 0)) + 1))
                break
    if not scored:
        return int(fallback)
    scored.sort(key=lambda item: item[0])
    return int(scored[0][1])


def palette_for_variant(entries: list[dict[str, Any]], variant: str) -> dict[str, int]:
    stone = find_material(entries, ("minecraft:stonebrick", "stone_brick", "stonebrick"), 4)
    cobble = find_material(entries, ("minecraft:cobblestone", "cobblestone"), 5)
    planks = find_material(entries, ("spruce_planks", "planks[variant=spruce]", "minecraft:planks", "oak_planks", "planks"), 3)
    log = find_material(entries, ("minecraft:log", "minecraft:log2", "_log"), planks)
    glass = find_material(entries, ("minecraft:glass_pane", "stained_glass_pane", "minecraft:glass", "stained_glass"), 9)
    quartz = find_material(entries, ("minecraft:quartz_block", "quartz_block"), 6)
    brick = find_material(entries, ("minecraft:brick_block", "brick_block"), stone)
    dark_roof = find_material(entries, ("dark_oak_stairs", "spruce_stairs", "nether_brick", "stone_slab"), planks)
    gray = find_material(entries, ("gray_concrete", "concrete[legacy_data=7]", "stone_slab", "double_stone_slab"), cobble)

    if variant == "wood_lodge":
        return {"wall": planks, "roof": dark_roof, "base": cobble, "trim": log, "window": glass, "accent": stone}
    if variant == "quartz_modern":
        return {"wall": quartz, "roof": gray, "base": stone, "trim": glass, "window": glass, "accent": brick}
    if variant == "brick_keep":
        return {"wall": brick, "roof": dark_roof, "base": cobble, "trim": stone, "window": glass, "accent": planks}
    return {"wall": stone, "roof": dark_roof, "base": cobble, "trim": planks, "window": glass, "accent": quartz}


def height_map(occ: np.ndarray) -> np.ndarray:
    footprint = occ.any(axis=1)
    if not bool(footprint.any()):
        return np.zeros((occ.shape[0], occ.shape[2]), dtype=np.int16)
    reversed_has = occ[:, ::-1, :].argmax(axis=1)
    max_y = occ.shape[1] - 1 - reversed_has
    return np.where(footprint, max_y, -1).astype(np.int16, copy=False)


def surface_mask(occ: np.ndarray) -> np.ndarray:
    if not bool(occ.any()):
        return np.zeros_like(occ, dtype=bool)
    interior = occ.copy()
    for axis in range(3):
        before = np.zeros_like(occ)
        after = np.zeros_like(occ)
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


def perimeter_2d(mask: np.ndarray) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    if not bool(out.any()):
        return out
    interior = out.copy()
    for axis in range(2):
        before = np.zeros_like(out)
        after = np.zeros_like(out)
        dst = [slice(None)] * 2
        src = [slice(None)] * 2
        dst[axis] = slice(1, None)
        src[axis] = slice(None, -1)
        before[tuple(dst)] = out[tuple(src)]
        dst = [slice(None)] * 2
        src = [slice(None)] * 2
        dst[axis] = slice(None, -1)
        src[axis] = slice(1, None)
        after[tuple(dst)] = out[tuple(src)]
        interior &= before & after
    return out & ~interior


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


def window_like_holes(mask: np.ndarray, max_area: int) -> np.ndarray:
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
        if area <= 3 or (aspect <= 6.0 and rectangularity >= 0.30):
            out[comp[:, 0], comp[:, 1]] = True
    return out


def add_window_glass(out: np.ndarray, occ: np.ndarray, glass_id: int, max_area: int) -> None:
    xy_fill = window_like_holes(occ.any(axis=2), max_area)
    for x, y in np.argwhere(xy_fill):
        z_hits: list[int] = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = int(x) + dx, int(y) + dy
            if 0 <= nx < occ.shape[0] and 0 <= ny < occ.shape[1]:
                hits = np.flatnonzero(occ[nx, ny, :])
                if hits.size:
                    z_hits.extend([int(hits.min()), int(hits.max())])
        if z_hits:
            out[int(x), int(y), min(z_hits)] = glass_id
            out[int(x), int(y), max(z_hits)] = glass_id

    zy_fill = window_like_holes(occ.any(axis=0).T, max_area)
    for z, y in np.argwhere(zy_fill):
        x_hits: list[int] = []
        for dz, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nz, ny = int(z) + dz, int(y) + dy
            if 0 <= nz < occ.shape[2] and 0 <= ny < occ.shape[1]:
                hits = np.flatnonzero(occ[:, ny, nz])
                if hits.size:
                    x_hits.extend([int(hits.min()), int(hits.max())])
        if x_hits:
            out[min(x_hits), int(y), int(z)] = glass_id
            out[max(x_hits), int(y), int(z)] = glass_id


def repaint_one(
    dense: np.ndarray,
    palette: dict[str, int],
    roof_depth: int,
    base_height: int,
    add_windows: bool,
    window_max_area: int,
) -> np.ndarray:
    occ = dense != 0
    out = np.zeros_like(dense, dtype=np.int16)
    if not bool(occ.any()):
        return out

    out[occ] = int(palette["wall"])
    surf = surface_mask(occ)
    hm = height_map(occ)
    y_axis = np.arange(occ.shape[1], dtype=np.int16)[None, :, None]
    roof_threshold = np.maximum(hm - max(0, int(roof_depth)) + 1, 0)
    roof_mask = occ & (hm[:, None, :] >= 0) & (y_axis >= roof_threshold[:, None, :])
    coords = np.argwhere(occ)
    min_y = int(coords[:, 1].min())
    base_mask = occ & (y_axis <= min_y + max(0, int(base_height)))

    footprint = occ.any(axis=1)
    perim = perimeter_2d(footprint)
    perim_mask = occ & perim[:, None, :]
    trim_mask = surf & perim_mask
    vertical_accent = trim_mask & ((np.indices(occ.shape)[0] + np.indices(occ.shape)[2]) % 7 == 0)

    out[base_mask] = int(palette["base"])
    out[roof_mask] = int(palette["roof"])
    out[trim_mask] = int(palette["trim"])
    out[vertical_accent] = int(palette["accent"])
    if add_windows:
        add_window_glass(out, out != 0, int(palette["window"]), int(window_max_area))
    return out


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


def parse_variants(values: list[str]) -> list[str]:
    variants = values or ["stone_keep", "wood_lodge", "quartz_modern"]
    allowed = {"stone_keep", "wood_lodge", "quartz_modern", "brick_keep"}
    out = []
    for value in variants:
        if value not in allowed:
            raise ValueError(f"unknown variant {value!r}; expected one of {sorted(allowed)}")
        out.append(value)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Repaint generated occupancy with a readable Minecraft-style material palette.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--factorized-dir", type=Path)
    parser.add_argument("--variant", action="append", default=[])
    parser.add_argument("--roof-depth", type=int, default=2)
    parser.add_argument("--base-height", type=int, default=1)
    parser.add_argument("--no-window-glass", action="store_true")
    parser.add_argument("--window-max-area", type=int, default=96)
    parser.add_argument("--preview-count", type=int, default=8)
    parser.add_argument("--panel", type=int, default=260)
    parser.add_argument("--thumb-width", type=int, default=460)
    parser.add_argument("--max-points", type=int, default=140_000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    dense = load_dense(args.samples_npz)
    source_summary = load_summary(args.summary)
    entries = load_vocab_entries(args.factorized_dir, source_summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for variant in parse_variants(args.variant):
        palette = palette_for_variant(entries, variant)
        repainted = np.stack(
            [
                repaint_one(
                    row,
                    palette,
                    int(args.roof_depth),
                    int(args.base_height),
                    not bool(args.no_window_glass),
                    int(args.window_max_area),
                )
                for row in dense
            ],
            axis=0,
        ).astype(np.int16, copy=False)
        out_dir = args.output_dir / variant
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / "samples.npz", dense=repainted)
        report = summarize(variant, repainted)
        payload = {
            "source_samples_npz": str(args.samples_npz),
            "source_summary": str(args.summary) if args.summary else None,
            "source_average": source_summary.get("average") if isinstance(source_summary, dict) else None,
            "repaint_palette": palette,
            "roof_depth": int(args.roof_depth),
            "base_height": int(args.base_height),
            "window_glass": not bool(args.no_window_glass),
            "window_max_area": int(args.window_max_area),
            "vocab_entries": entries,
            **report,
        }
        (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        colors = colors_from_entries(entries, int(repainted.max()) if repainted.size else 0)
        image_paths = []
        for idx, row in enumerate(repainted[: int(args.preview_count)]):
            out_path = out_dir / f"sample_{idx:03d}.png"
            render_sample_light(row, colors, report["samples"][idx], out_path, int(args.panel), int(args.max_points), int(args.seed) + idx)
            image_paths.append(out_path)
        make_contact_sheet(image_paths, out_dir / "contact_sheet.png", thumb_width=int(args.thumb_width))
        quality_dir = out_dir / "structure_quality"
        evaluate_set(variant, out_dir / "samples.npz", out_dir / "summary.json", quality_dir, int(args.preview_count), 460, int(args.seed) + 10_000)
        all_rows.append({"variant": variant, **report["average"], "quality_dir": str(quality_dir / variant), "palette": palette})
    (args.output_dir / "summary_all.json").write_text(json.dumps(all_rows, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "variants": all_rows}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
