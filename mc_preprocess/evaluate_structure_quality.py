from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .render_structure_color_gallery import render_one
from .structure_metrics import average_numeric, component_metrics, connected_components, height_envelope, surface_mask, structure_metrics


def make_contact_sheet(image_paths: list[Path], out_path: Path, thumb_width: int = 520) -> None:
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


def load_dense(path: Path) -> np.ndarray:
    arrays = np.load(path, allow_pickle=False)
    try:
        if "dense" not in arrays.files:
            raise ValueError(f"{path} does not contain dense samples")
        dense = arrays["dense"].astype(np.int16, copy=True)
    finally:
        arrays.close()
    if dense.ndim != 4:
        raise ValueError(f"expected dense samples shaped (N,D,H,W), got {dense.shape}")
    return dense


def load_summary_rows(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("samples", []) if isinstance(data, dict) else []
    return [dict(row) for row in rows if isinstance(row, dict)]


def resolve_sample_set(value: str) -> tuple[str, Path, Path | None]:
    if "=" not in value:
        raise ValueError(f"--set must be label=path, got {value!r}")
    label, text = value.split("=", 1)
    label = label.strip()
    path = Path(text.strip())
    if not label:
        raise ValueError(f"empty label in --set {value!r}")
    if path.is_dir():
        samples = path / "samples.npz"
        summary = path / "summary.json"
    elif path.name == "samples.npz":
        samples = path
        summary = path.parent / "summary.json"
    elif path.name == "summary.json":
        samples = path.parent / "samples.npz"
        summary = path
    else:
        raise ValueError(f"--set path must be a sample dir, samples.npz, or summary.json: {path}")
    if not samples.exists():
        raise FileNotFoundError(samples)
    return label, samples, summary if summary.exists() else None


def fill_holes_2d(mask: np.ndarray) -> np.ndarray:
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or not bool(binary.any()):
        return np.zeros_like(binary, dtype=bool)
    empty = ~binary
    external = np.zeros_like(binary, dtype=bool)
    h, w = binary.shape
    queue: deque[tuple[int, int]] = deque()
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


def perimeter_2d(mask: np.ndarray) -> int:
    binary = np.asarray(mask, dtype=bool)
    if not bool(binary.any()):
        return 0
    perim = 0
    for axis in range(2):
        before = np.zeros_like(binary, dtype=bool)
        after = np.zeros_like(binary, dtype=bool)
        dst = [slice(None)] * 2
        src = [slice(None)] * 2
        dst[axis] = slice(1, None)
        src[axis] = slice(None, -1)
        before[tuple(dst)] = binary[tuple(src)]
        dst = [slice(None)] * 2
        src = [slice(None)] * 2
        dst[axis] = slice(None, -1)
        src[axis] = slice(1, None)
        after[tuple(dst)] = binary[tuple(src)]
        perim += int((binary & ~before).sum())
        perim += int((binary & ~after).sum())
    return int(perim)


def dilate_2d(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(iterations))):
        expanded = out.copy()
        expanded[1:, :] |= out[:-1, :]
        expanded[:-1, :] |= out[1:, :]
        expanded[:, 1:] |= out[:, :-1]
        expanded[:, :-1] |= out[:, 1:]
        out = expanded
    return out


def crop_to_bbox(mask: np.ndarray) -> np.ndarray:
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return np.zeros((0, 0), dtype=bool)
    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1
    return np.asarray(mask[lo[0] : hi[0], lo[1] : hi[1]], dtype=bool)


def height_map(occ: np.ndarray) -> np.ndarray:
    footprint = occ.any(axis=1)
    if not bool(footprint.any()):
        return np.zeros((occ.shape[0], occ.shape[2]), dtype=np.int16)
    reversed_has = occ[:, ::-1, :].argmax(axis=1)
    max_y = occ.shape[1] - 1 - reversed_has
    return np.where(footprint, max_y + 1, 0).astype(np.int16, copy=False)


def hole_stats_2d(mask: np.ndarray, prefix: str) -> dict[str, float]:
    binary = np.asarray(mask, dtype=bool)
    holes = fill_holes_2d(binary)
    filled_area = int((binary | holes).sum())
    comps = components_2d(holes)
    tiny_count = 0
    tiny_area = 0
    window_like_count = 0
    window_like_area = 0
    large_count = 0
    large_area = 0
    for comp in comps:
        area = int(comp.shape[0])
        lo = comp.min(axis=0)
        hi = comp.max(axis=0) + 1
        extent = np.maximum(hi - lo, 1)
        aspect = float(max(extent) / max(1, min(extent)))
        rectangularity = float(area / max(1, int(extent[0] * extent[1])))
        if area <= 3:
            tiny_count += 1
            tiny_area += area
        elif area <= 96 and aspect <= 6.0 and rectangularity >= 0.35:
            window_like_count += 1
            window_like_area += area
        else:
            large_count += 1
            large_area += area
    hole_area = int(holes.sum())
    return {
        f"{prefix}_hole_area": float(hole_area),
        f"{prefix}_hole_ratio": float(hole_area / max(1, filled_area)),
        f"{prefix}_hole_components": float(len(comps)),
        f"{prefix}_tiny_hole_area": float(tiny_area),
        f"{prefix}_tiny_hole_count": float(tiny_count),
        f"{prefix}_tiny_hole_ratio": float(tiny_area / max(1, filled_area)),
        f"{prefix}_window_like_hole_area": float(window_like_area),
        f"{prefix}_window_like_hole_count": float(window_like_count),
        f"{prefix}_window_like_hole_ratio": float(window_like_area / max(1, filled_area)),
        f"{prefix}_large_hole_area": float(large_area),
        f"{prefix}_large_hole_count": float(large_count),
        f"{prefix}_large_hole_ratio": float(large_area / max(1, filled_area)),
    }


def projection_hole_metrics(occ: np.ndarray) -> dict[str, float]:
    xy = occ.any(axis=2)
    zy = occ.any(axis=0).T
    xz = occ.any(axis=1)
    xy_stats = hole_stats_2d(xy, "facade_x")
    zy_stats = hole_stats_2d(zy, "facade_z")
    roof_stats = hole_stats_2d(xz, "roof")
    facade_hole_ratio = 0.5 * (xy_stats["facade_x_hole_ratio"] + zy_stats["facade_z_hole_ratio"])
    facade_tiny_ratio = 0.5 * (xy_stats["facade_x_tiny_hole_ratio"] + zy_stats["facade_z_tiny_hole_ratio"])
    facade_window_ratio = 0.5 * (xy_stats["facade_x_window_like_hole_ratio"] + zy_stats["facade_z_window_like_hole_ratio"])
    facade_large_ratio = 0.5 * (xy_stats["facade_x_large_hole_ratio"] + zy_stats["facade_z_large_hole_ratio"])
    roof_hole_ratio = roof_stats["roof_hole_ratio"]
    accidental = float(min(1.0, 0.55 * facade_hole_ratio + 0.25 * roof_hole_ratio + 6.0 * facade_tiny_ratio))
    out: dict[str, float] = {
        **xy_stats,
        **zy_stats,
        **roof_stats,
        "facade_hole_ratio": float(facade_hole_ratio),
        "facade_tiny_hole_ratio": float(facade_tiny_ratio),
        "facade_window_like_hole_ratio": float(facade_window_ratio),
        "facade_large_hole_ratio": float(facade_large_ratio),
        "facade_continuity_score": float(max(0.0, 1.0 - facade_hole_ratio)),
        "roof_hole_ratio": float(roof_hole_ratio),
        "roof_continuity_score": float(max(0.0, 1.0 - roof_hole_ratio)),
        "accidental_hole_score": accidental,
    }
    return out


def neighbor_count_6(mask: np.ndarray) -> np.ndarray:
    occ = np.asarray(mask, dtype=bool)
    count = np.zeros(occ.shape, dtype=np.uint8)
    count[1:, :, :] += occ[:-1, :, :]
    count[:-1, :, :] += occ[1:, :, :]
    count[:, 1:, :] += occ[:, :-1, :]
    count[:, :-1, :] += occ[:, 1:, :]
    count[:, :, 1:] += occ[:, :, :-1]
    count[:, :, :-1] += occ[:, :, 1:]
    return count


def local_surface_gap_metrics(occ: np.ndarray) -> dict[str, float]:
    mask = np.asarray(occ, dtype=bool)
    if not bool(mask.any()):
        return {
            "local_surface_gap_voxels": 0.0,
            "local_surface_gap_components": 0.0,
            "local_surface_gap_ratio": 0.0,
            "local_surface_gap_score": 0.0,
            "local_surface_gap_window_like_voxels": 0.0,
            "local_surface_gap_tiny_voxels": 0.0,
        }
    envelope = height_envelope(mask)
    # Exterior air normally has few occupied neighbours. Small broken dents in a
    # wall/roof tend to be air cells inside the height envelope with strong local
    # support, even when 2D projection-hole metrics miss them.
    candidate = envelope & ~mask & (neighbor_count_6(mask) >= 4)
    surface_voxels = int(surface_mask(mask).sum())
    gap_voxels = 0
    gap_components = 0
    tiny_voxels = 0
    window_like_voxels = 0
    for comp in connected_components(candidate):
        area = int(comp.shape[0])
        lo = comp.min(axis=0)
        hi = comp.max(axis=0) + 1
        extent = np.maximum(hi - lo, 1)
        sorted_extent = np.sort(extent)
        slab_area = int(max(1, sorted_extent[1] * sorted_extent[2]))
        rectangularity = float(area / max(1, slab_area))
        aspect = float(sorted_extent[2] / max(1, sorted_extent[1]))
        planar = bool(sorted_extent[0] <= 2)
        window_like = bool(6 <= area <= 96 and planar and aspect <= 6.0 and rectangularity >= 0.35)
        if window_like:
            window_like_voxels += area
            continue
        if area <= 4:
            tiny_voxels += area
        if area <= 32:
            gap_voxels += area
            gap_components += 1
    ratio = float(gap_voxels / max(1, surface_voxels))
    return {
        "local_surface_gap_voxels": float(gap_voxels),
        "local_surface_gap_components": float(gap_components),
        "local_surface_gap_ratio": ratio,
        "local_surface_gap_score": float(min(1.0, ratio * 20.0)),
        "local_surface_gap_window_like_voxels": float(window_like_voxels),
        "local_surface_gap_tiny_voxels": float(tiny_voxels),
    }


def footprint_metrics(occ: np.ndarray) -> dict[str, float]:
    footprint = occ.any(axis=1)
    area = int(footprint.sum())
    if area <= 0:
        return {
            "footprint_area": 0.0,
            "footprint_rectangularity": 0.0,
            "silhouette_perimeter": 0.0,
            "silhouette_complexity": 0.0,
            "asymmetry_score": 0.0,
        }
    coords = np.argwhere(footprint)
    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1
    bbox_area = int(np.prod(hi - lo))
    perim = perimeter_2d(footprint)
    crop = crop_to_bbox(footprint)
    flip_x_union = np.logical_or(crop, crop[::-1, :])
    flip_z_union = np.logical_or(crop, crop[:, ::-1])
    asym_x = float(np.logical_xor(crop, crop[::-1, :]).sum() / max(1, flip_x_union.sum()))
    asym_z = float(np.logical_xor(crop, crop[:, ::-1]).sum() / max(1, flip_z_union.sum()))
    return {
        "footprint_area": float(area),
        "footprint_bbox_area": float(bbox_area),
        "footprint_rectangularity": float(area / max(1, bbox_area)),
        "silhouette_perimeter": float(perim),
        "silhouette_complexity": float(perim / max(1.0, 4.0 * math.sqrt(float(area)))),
        "asymmetry_score": float(0.5 * (asym_x + asym_z)),
    }


def height_complexity_metrics(occ: np.ndarray) -> dict[str, float]:
    hm = height_map(occ)
    vals = hm[hm > 0].astype(np.float32)
    if vals.size == 0:
        return {
            "height_mean": 0.0,
            "height_std": 0.0,
            "height_cv": 0.0,
            "height_levels": 0.0,
            "height_entropy": 0.0,
            "height_raggedness": 0.0,
            "tower_peak_area_ratio": 0.0,
            "tower_peak_component_count": 0.0,
            "tower_score": 0.0,
        }
    mean = float(vals.mean())
    std = float(vals.std())
    unique, counts = np.unique(vals.astype(np.int16), return_counts=True)
    probs = counts.astype(np.float64) / max(1, int(counts.sum()))
    entropy = float(-(probs * np.log2(np.maximum(probs, 1e-12))).sum() / max(1.0, math.log2(max(2, len(unique)))))
    max_h = float(vals.max())
    dx = np.abs(np.diff(hm.astype(np.float32), axis=0))
    dz = np.abs(np.diff(hm.astype(np.float32), axis=1))
    edge_mask_x = np.logical_or(hm[:-1, :] > 0, hm[1:, :] > 0)
    edge_mask_z = np.logical_or(hm[:, :-1] > 0, hm[:, 1:] > 0)
    diffs = np.concatenate([dx[edge_mask_x], dz[edge_mask_z]]) if bool(edge_mask_x.any() or edge_mask_z.any()) else np.zeros((0,), dtype=np.float32)
    raggedness = float(diffs.mean() / max(1.0, max_h)) if diffs.size else 0.0
    peak_threshold = max(float(np.quantile(vals, 0.85)), mean + std)
    peaks = hm.astype(np.float32) >= peak_threshold
    peak_comps = components_2d(peaks)
    peak_area_ratio = float(peaks.sum() / max(1, vals.size))
    tower_score = 0.0
    if peak_area_ratio > 0.0:
        height_gain = max(0.0, (max_h / max(1.0, mean)) - 1.0)
        compact_peak = 1.0 - min(1.0, abs(peak_area_ratio - 0.12) / 0.18)
        tower_score = float(max(0.0, min(1.0, 0.55 * height_gain + 0.45 * compact_peak)))
    return {
        "height_mean": mean,
        "height_std": std,
        "height_cv": float(std / max(1.0, mean)),
        "height_levels": float(len(unique)),
        "height_entropy": entropy,
        "height_raggedness": raggedness,
        "tower_peak_area_ratio": peak_area_ratio,
        "tower_peak_component_count": float(len(peak_comps)),
        "tower_score": tower_score,
    }


def overhang_metrics(occ: np.ndarray) -> dict[str, float]:
    hm = height_map(occ)
    vals = hm[hm > 0]
    if vals.size == 0:
        return {"overhang_area_ratio": 0.0, "upper_footprint_area": 0.0, "base_footprint_area": 0.0}
    max_h = int(vals.max())
    base_limit = max(1, int(math.ceil(max_h * 0.35)))
    upper_start = max(1, int(math.floor(max_h * 0.55)))
    base = occ[:, :base_limit, :].any(axis=1)
    upper = occ[:, upper_start:, :].any(axis=1)
    support = dilate_2d(base, iterations=1)
    overhang = upper & ~support
    return {
        "overhang_area_ratio": float(overhang.sum() / max(1, int(upper.sum()))),
        "upper_footprint_area": float(upper.sum()),
        "base_footprint_area": float(base.sum()),
    }


def sample_quality_metrics(dense: np.ndarray, idx: int, source_row: dict[str, Any] | None = None) -> dict[str, Any]:
    occ = dense != 0
    row: dict[str, Any] = {"sample_index": idx}
    if source_row:
        for key in ("source_candidate_index", "candidate_index"):
            if key in source_row:
                row[key] = source_row[key]
    row.update(component_metrics(occ))
    row.update(structure_metrics(occ))
    row.update(projection_hole_metrics(occ))
    row.update(local_surface_gap_metrics(occ))
    row.update(footprint_metrics(occ))
    row.update(height_complexity_metrics(occ))
    row.update(overhang_metrics(occ))
    damage_score = max(float(row["accidental_hole_score"]), float(row["local_surface_gap_score"]))
    row["broken_surface_score"] = float(row["surface_ratio"] * damage_score)
    non_rect = 1.0 - float(row["footprint_rectangularity"])
    silhouette = min(1.0, max(0.0, (float(row["silhouette_complexity"]) - 1.0) / 1.25))
    height_var = min(1.0, float(row["height_cv"]) / 0.55)
    asym = min(1.0, float(row["asymmetry_score"]))
    overhang = min(1.0, float(row["overhang_area_ratio"]) * 2.0)
    tower = min(1.0, float(row["tower_score"]))
    row["non_box_score"] = float(0.20 * non_rect + 0.22 * silhouette + 0.22 * height_var + 0.16 * asym + 0.10 * overhang + 0.10 * tower)
    row["creative_structure_score"] = float(max(0.0, row["non_box_score"] * (1.0 - 0.5 * damage_score)))
    if bool((dense != 0).any()):
        row["material_unique"] = int(len(np.unique(dense[dense != 0])))
    else:
        row["material_unique"] = 0
    return row


def extra_structure_quality_metrics(dense: np.ndarray) -> dict[str, float]:
    row = sample_quality_metrics(dense, 0)
    return {
        key: value
        for key, value in row.items()
        if key
        not in {
            "sample_index",
            "component_count",
            "largest_component",
            "largest_component_ratio",
            "material_unique",
        }
        and isinstance(value, (int, float))
    }


def batch_diversity(rows: list[dict[str, Any]], dense: np.ndarray) -> dict[str, float]:
    if len(rows) < 2:
        return {"footprint_iou_diversity": 0.0, "height_l1_diversity": 0.0}
    footprints = [(sample != 0).any(axis=1) for sample in dense]
    heights = [height_map(sample != 0).astype(np.float32) for sample in dense]
    fp_scores = []
    h_scores = []
    for i in range(len(footprints)):
        for j in range(i + 1, len(footprints)):
            inter = np.logical_and(footprints[i], footprints[j]).sum()
            union = np.logical_or(footprints[i], footprints[j]).sum()
            fp_scores.append(1.0 - float(inter / max(1, union)))
            h_scores.append(float(np.abs(heights[i] - heights[j]).mean() / max(1.0, float(max(heights[i].max(), heights[j].max())))))
    return {
        "footprint_iou_diversity": float(sum(fp_scores) / max(1, len(fp_scores))),
        "height_l1_diversity": float(sum(h_scores) / max(1, len(h_scores))),
    }


def evaluate_set(label: str, samples_path: Path, summary_path: Path | None, output_dir: Path, render_count: int, panel: int, seed: int) -> dict[str, Any]:
    dense = load_dense(samples_path)
    summary_rows = load_summary_rows(summary_path)
    rows = [
        sample_quality_metrics(dense[idx], idx, summary_rows[idx] if idx < len(summary_rows) else None)
        for idx in range(int(dense.shape[0]))
    ]
    average = average_numeric(rows)
    diversity = batch_diversity(rows, dense)
    average.update(diversity)
    out_dir = output_dir / label
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "label": label,
        "samples_path": str(samples_path),
        "summary_path": str(summary_path) if summary_path else None,
        "count": int(dense.shape[0]),
        "average": average,
        "samples": rows,
    }
    (out_dir / "structure_quality.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if int(render_count) > 0:
        image_paths = []
        for idx in range(min(int(render_count), int(dense.shape[0]))):
            path = out_dir / "diagnostic_gallery" / f"quality_sample_{idx:03d}.png"
            render_one(dense[idx], rows[idx], path, int(panel), int(seed) + idx, 220_000)
            image_paths.append(path)
        make_contact_sheet(image_paths, out_dir / "diagnostic_gallery" / "quality_contact_sheet.png", thumb_width=760)
    return payload


def format_float(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return ""


def write_markdown_report(results: list[dict[str, Any]], out_path: Path) -> None:
    keys = [
        "component_count",
        "largest_component_ratio",
        "accidental_hole_score",
        "facade_hole_ratio",
        "roof_hole_ratio",
        "local_surface_gap_score",
        "local_surface_gap_ratio",
        "facade_continuity_score",
        "roof_continuity_score",
        "broken_surface_score",
        "footprint_rectangularity",
        "silhouette_complexity",
        "height_cv",
        "height_entropy",
        "height_raggedness",
        "asymmetry_score",
        "overhang_area_ratio",
        "tower_score",
        "non_box_score",
        "creative_structure_score",
        "footprint_iou_diversity",
        "height_l1_diversity",
    ]
    lines = [
        "# Structure Quality Evaluation",
        "",
        "Lower is better for accidental_hole_score, facade_hole_ratio, roof_hole_ratio, local_surface_gap_score, broken_surface_score, footprint_rectangularity, and height_raggedness when they indicate damage or boxiness. Higher is better for continuity, non_box_score, creative_structure_score, and diversity.",
        "",
        "| set | " + " | ".join(keys) + " |",
        "| --- | " + " | ".join(["---:"] * len(keys)) + " |",
    ]
    for result in results:
        avg = result["average"]
        lines.append("| " + str(result["label"]) + " | " + " | ".join(format_float(avg.get(key), 4) for key in keys) + " |")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- `accidental_hole_score` is an approximate damage metric using 2D facade/roof hole statistics; it does not perfectly distinguish deliberate windows from broken holes.")
    lines.append("- `local_surface_gap_score` catches small 3D air gaps with strong occupied-neighbour support, excluding larger window-like planar openings.")
    lines.append("- `non_box_score` combines non-rectangular footprint, silhouette complexity, height variation, asymmetry, overhang, and tower-like peaks.")
    lines.append("- `creative_structure_score` discounts `non_box_score` when accidental holes are high, so broken complexity is not rewarded as much.")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate generated structures for holes, continuity, and non-box creative shape metrics.")
    parser.add_argument("--set", action="append", default=[], help="Sample set as label=/path/to/selected_dir or samples.npz; repeatable.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--render-count", type=int, default=0)
    parser.add_argument("--panel", type=int, default=520)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    if not args.set:
        raise ValueError("at least one --set is required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for value in args.set:
        label, samples_path, summary_path = resolve_sample_set(value)
        results.append(evaluate_set(label, samples_path, summary_path, args.output_dir, int(args.render_count), int(args.panel), int(args.seed)))
    comparison = {
        "sets": [
            {
                "label": result["label"],
                "samples_path": result["samples_path"],
                "count": result["count"],
                "average": result["average"],
            }
            for result in results
        ]
    }
    (args.output_dir / "structure_quality_comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_markdown_report(results, args.output_dir / "STRUCTURE_QUALITY_REPORT.md")
    print(json.dumps({"output_dir": str(args.output_dir), "sets": [result["label"] for result in results]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
