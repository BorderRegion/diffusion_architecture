from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw


DEFAULT_THRESHOLDS = {
    "min_non_air": 256,
    "min_lcc_ratio": 0.98,
    "max_isolated_blocks": 0,
    "max_unsupported_ratio": 0.35,
    "max_terrain_ratio": 0.18,
    "max_vegetation_ratio": 0.08,
    "min_roof_coverage": 0.10,
    "min_height": 5,
}


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def quantiles(
    values: list[float],
    points: tuple[float, ...] = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0),
) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {f"p{int(point * 100):02d}": float(np.quantile(arr, point, method="nearest")) for point in points}


def int_quantiles(
    values: list[int],
    points: tuple[float, ...] = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0),
) -> dict[str, int]:
    return {key: int(round(value)) for key, value in quantiles([float(v) for v in values], points).items()}


def occupancy_from_coords(coords: np.ndarray, patch_size: int) -> np.ndarray:
    grid = np.zeros((patch_size, patch_size, patch_size), dtype=bool)
    if len(coords):
        grid[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    return grid


def flat_index(coords: np.ndarray, size: int) -> np.ndarray:
    return coords[:, 0].astype(np.int64) * size * size + coords[:, 1].astype(np.int64) * size + coords[:, 2].astype(np.int64)


def connected_component_metrics(coords: np.ndarray, size: int) -> dict[str, Any]:
    if len(coords) == 0:
        return {
            "component_count": 0,
            "largest_component": 0,
            "largest_component_ratio": 0.0,
            "isolated_blocks": 0,
            "small_component_blocks": 0,
            "component_sizes_top10": [],
        }
    occ = set(int(v) for v in flat_index(coords, size).tolist())
    visited: set[int] = set()
    component_sizes: list[int] = []
    x_stride = size * size
    y_stride = size
    for start in list(occ):
        if start in visited:
            continue
        queue = deque([start])
        visited.add(start)
        comp_size = 0
        while queue:
            cur = queue.popleft()
            comp_size += 1
            x = cur // x_stride
            rem = cur - x * x_stride
            y = rem // y_stride
            z = rem - y * y_stride
            candidates: list[int] = []
            if x + 1 < size:
                candidates.append(cur + x_stride)
            if x > 0:
                candidates.append(cur - x_stride)
            if y + 1 < size:
                candidates.append(cur + y_stride)
            if y > 0:
                candidates.append(cur - y_stride)
            if z + 1 < size:
                candidates.append(cur + 1)
            if z > 0:
                candidates.append(cur - 1)
            for nxt in candidates:
                if nxt in occ and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        component_sizes.append(comp_size)
    largest = max(component_sizes)
    small_threshold = max(8, int(len(coords) * 0.005))
    return {
        "component_count": len(component_sizes),
        "largest_component": int(largest),
        "largest_component_ratio": float(largest / len(coords)),
        "isolated_blocks": int(sum(1 for value in component_sizes if value == 1)),
        "small_component_blocks": int(sum(value for value in component_sizes if value < small_threshold)),
        "component_sizes_top10": sorted((int(value) for value in component_sizes), reverse=True)[:10],
    }


def support_metrics(grid: np.ndarray, coords: np.ndarray) -> dict[str, Any]:
    if len(coords) == 0:
        return {"ground_touch_ratio": 0.0, "unsupported_block_ratio": 0.0, "floating_non_ground_blocks": 0}
    y = coords[:, 1]
    ground_touch = int(np.count_nonzero(y == 0))
    above = coords[y > 0]
    unsupported = 0
    if len(above):
        below = grid[above[:, 0], above[:, 1] - 1, above[:, 2]]
        unsupported = int(np.count_nonzero(~below))
    return {
        "ground_touch_ratio": float(ground_touch / len(coords)),
        "unsupported_block_ratio": float(unsupported / max(1, len(above))),
        "floating_non_ground_blocks": int(unsupported),
    }


def footprint_and_roof_metrics(grid: np.ndarray, coords: np.ndarray, size: int) -> dict[str, Any]:
    if len(coords) == 0:
        return {"footprint_area": 0, "roof_coverage_proxy": 0.0, "height": 0, "max_y": 0}
    footprint = np.zeros((size, size), dtype=bool)
    footprint[coords[:, 0], coords[:, 2]] = True
    top_y = np.full((size, size), -1, dtype=np.int16)
    for x, y, z in coords:
        if y > top_y[x, z]:
            top_y[x, z] = y
    occupied_columns = top_y >= 0
    max_y = int(coords[:, 1].max())
    roof_band = max(1, min(4, math.ceil((max_y + 1) * 0.15)))
    roof_like = occupied_columns & (top_y >= max_y - roof_band + 1)
    return {
        "footprint_area": int(footprint.sum()),
        "roof_coverage_proxy": float(roof_like.sum() / max(1, footprint.sum())),
        "height": int(max_y - int(coords[:, 1].min()) + 1),
        "max_y": max_y,
    }


def compute_patch_metrics(
    coords: np.ndarray,
    block_ids: np.ndarray,
    patch_size: int,
    row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = row or {}
    coords = coords.astype(np.int32, copy=False)
    block_ids = block_ids.astype(np.int32, copy=False)
    if len(coords) != len(block_ids):
        raise ValueError("coords and block_ids length mismatch")
    non_air = int(len(coords))
    bbox_dims = [0, 0, 0]
    bbox_min = [0, 0, 0]
    bbox_max = [0, 0, 0]
    if non_air:
        lo = coords.min(axis=0)
        hi = coords.max(axis=0)
        bbox_min = [int(v) for v in lo.tolist()]
        bbox_max = [int(v) for v in hi.tolist()]
        bbox_dims = [int(v) for v in (hi - lo + 1).tolist()]
    grid = occupancy_from_coords(coords, patch_size)
    ratios = row.get("material_ratios_v2") or {}
    metrics = {
        "patch_id": row.get("patch_id"),
        "split": row.get("split"),
        "sample_id": row.get("sample_id"),
        "title": row.get("title"),
        "source_export_name": row.get("source_export_name"),
        "source_format": row.get("source_format"),
        "source_dataset": row.get("source_dataset"),
        "license": row.get("license", "missing"),
        "license_group": row.get("license_group", row.get("license", "missing")),
        "non_air": non_air,
        "air_ratio": float(1.0 - non_air / float(patch_size**3)),
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "bbox_dims": bbox_dims,
        "terrain_ratio": float(ratios.get("terrain", 0.0)),
        "vegetation_ratio": float(ratios.get("vegetation", 0.0)),
        "structural_ratio": float(ratios.get("structural", 0.0)),
    }
    metrics.update(connected_component_metrics(coords, patch_size))
    metrics.update(support_metrics(grid, coords))
    metrics.update(footprint_and_roof_metrics(grid, coords, patch_size))
    return metrics


def classify_sample(metrics: dict[str, Any], thresholds: dict[str, float] | None = None) -> tuple[str, list[str]]:
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    reasons: list[str] = []
    if metrics["non_air"] < int(thresholds["min_non_air"]):
        reasons.append("too_sparse")
    if metrics["largest_component_ratio"] < float(thresholds["min_lcc_ratio"]):
        reasons.append("fragmented")
    if metrics["isolated_blocks"] > int(thresholds["max_isolated_blocks"]):
        reasons.append("isolated_blocks")
    if metrics["unsupported_block_ratio"] > float(thresholds["max_unsupported_ratio"]):
        reasons.append("high_unsupported")
    if metrics["terrain_ratio"] > float(thresholds["max_terrain_ratio"]):
        reasons.append("terrain_heavy")
    if metrics["vegetation_ratio"] > float(thresholds["max_vegetation_ratio"]):
        reasons.append("vegetation_heavy")
    if metrics["roof_coverage_proxy"] < float(thresholds["min_roof_coverage"]):
        reasons.append("weak_roof_proxy")
    if metrics["bbox_dims"][1] < int(thresholds["min_height"]):
        reasons.append("very_low_height")
    return ("abnormal" if reasons else "normal"), reasons


def load_palette_preview(export_dir: Path, limit: int = 50) -> list[str]:
    path = export_dir / "global_palette.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("palette"), dict):
        return [state for state, _idx in sorted(payload["palette"].items(), key=lambda item: int(item[1]))[:limit]]
    if isinstance(payload, dict):
        return [str(key) for key in list(payload)[:limit]]
    if isinstance(payload, list):
        return [str(item) for item in payload[:limit]]
    return []


def load_patch(export_dir: Path, row: dict[str, Any], shard_cache: dict[str, np.lib.npyio.NpzFile], patch_size: int):
    shard_rel = str(row["shard"])
    local_idx = int(row["local_idx"])
    if shard_rel not in shard_cache:
        shard_cache[shard_rel] = np.load(export_dir / shard_rel, allow_pickle=False)
    arrays = shard_cache[shard_rel]
    coords = arrays[f"coords_{local_idx}"].astype(np.int16, copy=False)
    block_ids = arrays[f"block_ids_{local_idx}"].astype(np.int32, copy=False)
    if len(coords) != len(block_ids):
        raise ValueError(f"{row.get('patch_id')}: coords/block_ids length mismatch")
    return coords, block_ids


def sample_manifest_rows(export_dir: Path, sample_count: int, seed: int) -> list[dict[str, Any]]:
    shard_rows = list(read_jsonl(export_dir / "shard_manifest.jsonl"))
    manifest_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(read_jsonl(export_dir / "patch_manifest.jsonl")):
        item = dict(row)
        item["_global_index"] = idx
        manifest_by_split[str(item.get("split", "unknown"))].append(item)
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    quotas = {"train": max(0, sample_count - 20), "val": 10, "test": 10}
    if sample_count < 30:
        quotas = {"train": sample_count, "val": 0, "test": 0}
    for split in ("train", "val", "test"):
        rows = manifest_by_split.get(split, [])
        quota = min(len(rows), quotas.get(split, 0))
        if quota:
            selected.extend(rng.sample(rows, quota))
    if len(selected) < sample_count:
        all_rows = [row for rows in manifest_by_split.values() for row in rows]
        while len(selected) < sample_count and all_rows:
            selected.append(rng.choice(all_rows))
    selected.sort(key=lambda item: int(item["_global_index"]))

    split_offsets: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for shard in shard_rows:
        split_offsets[str(shard["split"])].append((int(shard["start"]), int(shard["end"]), str(shard["shard"])))

    split_positions: dict[str, dict[int, int]] = {}
    for split, rows in manifest_by_split.items():
        split_positions[split] = {int(row["_global_index"]): pos for pos, row in enumerate(rows)}

    for row in selected:
        split = str(row.get("split"))
        split_idx = split_positions[split][int(row["_global_index"])]
        for start, end, shard_rel in split_offsets[split]:
            if start <= split_idx < end:
                row["shard"] = shard_rel
                row["local_idx"] = split_idx - start
                break
        else:
            raise RuntimeError(f"could not map row to shard: split={split} split_idx={split_idx}")
    return selected


def build_global_manifest_stats(export_dir: Path, patch_size: int) -> dict[str, Any]:
    splits = Counter()
    source_formats = Counter()
    source_exports = Counter()
    crop_kinds = Counter()
    labels = Counter()
    license_groups = Counter()
    text_flags = Counter()
    non_air_values: list[int] = []
    air_values: list[float] = []
    heights: list[int] = []
    hmins: list[int] = []
    terrain_ratios: list[float] = []
    vegetation_ratios: list[float] = []
    source_splits: dict[str, set[str]] = defaultdict(set)
    split_key_splits: dict[str, set[str]] = defaultdict(set)
    occupancy_hash_splits: dict[str, set[str]] = defaultdict(set)
    block_hash_splits: dict[str, set[str]] = defaultdict(set)
    rows = 0
    for row in read_jsonl(export_dir / "patch_manifest.jsonl"):
        rows += 1
        split = str(row.get("split", "unknown"))
        splits[split] += 1
        source_formats[str(row.get("source_format", "unknown"))] += 1
        source_exports[str(row.get("source_export_name", "unknown"))] += 1
        crop_kinds[str(row.get("crop_kind", "unknown"))] += 1
        labels.update(str(item) for item in row.get("labels", []))
        license_groups[str(row.get("license_group", row.get("license", "missing")))] += 1
        text_flags.update(str(item) for item in row.get("text_flags", []))
        non_air = int(row.get("non_air", 0))
        non_air_values.append(non_air)
        air_values.append(1.0 - non_air / float(patch_size**3))
        geom = row.get("geometry_v2") or row.get("geometry_filter_v1", {}).get("metrics", {})
        if geom:
            heights.append(int(geom.get("height", 0)))
            hmins.append(int(geom.get("horizontal_min", geom.get("horizontal_min_dim", 0))))
        ratios = row.get("material_ratios_v2") or {}
        terrain_ratios.append(float(ratios.get("terrain", 0.0)))
        vegetation_ratios.append(float(ratios.get("vegetation", 0.0)))
        source_splits[str(row.get("sample_id", ""))].add(split)
        split_key_splits[str(row.get("split_key", ""))].add(split)
        occupancy_hash_splits[str(row.get("occupancy_hash", ""))].add(split)
        block_hash_splits[str(row.get("block_hash", ""))].add(split)
    leaks = {
        "sample_id_cross_split": [key for key, value in source_splits.items() if len(value) > 1],
        "split_key_cross_split": [key for key, value in split_key_splits.items() if len(value) > 1],
        "occupancy_hash_cross_split": [key for key, value in occupancy_hash_splits.items() if len(value) > 1],
        "block_hash_cross_split": [key for key, value in block_hash_splits.items() if len(value) > 1],
    }
    return {
        "rows": rows,
        "splits": dict(splits),
        "source_formats": dict(source_formats.most_common()),
        "source_exports": dict(source_exports.most_common()),
        "crop_kinds": dict(crop_kinds.most_common()),
        "labels": dict(labels.most_common()),
        "license_groups": dict(license_groups.most_common()),
        "text_flags": dict(text_flags.most_common()),
        "non_air_quantiles": int_quantiles(non_air_values),
        "air_ratio_quantiles": quantiles(air_values),
        "height_quantiles": int_quantiles(heights),
        "horizontal_min_dim_quantiles": int_quantiles(hmins),
        "terrain_ratio_quantiles": quantiles(terrain_ratios),
        "vegetation_ratio_quantiles": quantiles(vegetation_ratios),
        "leak_counts": {key: len(value) for key, value in leaks.items()},
        "leak_samples": {key: value[:50] for key, value in leaks.items()},
    }


def projection_image(grid2d: np.ndarray, scale: int) -> Image.Image:
    arr = np.where(grid2d, 25, 242).astype(np.uint8)
    img = Image.fromarray(arr, mode="L").resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.Resampling.NEAREST)
    return img.convert("RGB")


def make_visualization(path: Path, grid: np.ndarray, row: dict[str, Any], metrics: dict[str, Any], status: str, scale: int) -> None:
    size = grid.shape[0]
    top = grid.any(axis=1).T[::-1, :]
    front = grid.any(axis=2).T[::-1, :]
    side = grid.any(axis=0).T[::-1, :]
    x_slice = grid[size // 2, :, :].T[::-1, :]
    z_slice = grid[:, :, size // 2].T[::-1, :]
    panels = [
        ("top", projection_image(top, scale)),
        ("front", projection_image(front, scale)),
        ("side", projection_image(side, scale)),
        ("x_slice", projection_image(x_slice, scale)),
        ("z_slice", projection_image(z_slice, scale)),
    ]
    label_h = 28
    panel_w, panel_h = panels[0][1].size
    meta_h = 88
    canvas = Image.new("RGB", (panel_w * len(panels), panel_h + label_h + meta_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for idx, (name, img) in enumerate(panels):
        x0 = idx * panel_w
        canvas.paste(img, (x0, label_h))
        draw.text((x0 + 6, 6), name, fill=(0, 0, 0))
    summary = (
        f"{status} patch={row.get('patch_id')} split={row.get('split')} "
        f"source={row.get('source_export_name') or row.get('source_format')} title={str(row.get('title', ''))[:60]}\n"
        f"air={metrics['air_ratio']:.4f} non_air={metrics['non_air']} dims={metrics['bbox_dims']} "
        f"lcc={metrics['largest_component_ratio']:.3f} components={metrics['component_count']} "
        f"unsupported={metrics['unsupported_block_ratio']:.3f} roof_proxy={metrics['roof_coverage_proxy']:.3f} "
        f"terrain={metrics.get('terrain_ratio', 0.0):.3f} vegetation={metrics.get('vegetation_ratio', 0.0):.3f}"
    )
    draw.text((8, panel_h + label_h + 8), summary, fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def stable_stats_hash(stats: dict[str, Any]) -> str:
    payload = {
        "dataset": stats.get("dataset"),
        "patch_size": stats.get("patch_size"),
        "sample_count": stats.get("sample_count"),
        "seed": stats.get("seed"),
        "global_manifest_stats": stats.get("global_manifest_stats"),
        "sample_stats": stats.get("sample_stats"),
        "abnormal_count": stats.get("abnormal_count"),
        "normal_count": stats.get("normal_count"),
        "sample_ids": [row.get("patch_id") for row in stats.get("sample_metrics", [])],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def audit_export(
    export_dir: Path,
    out_dir: Path,
    sample_count: int,
    seed: int,
    thresholds: dict[str, float] | None = None,
    render_visualizations: bool = True,
    image_scale: int = 4,
) -> dict[str, Any]:
    export_dir = Path(export_dir)
    out_dir = Path(out_dir)
    summary = json.loads((export_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    patch_size = int(summary["patch_size"])
    rows = sample_manifest_rows(export_dir, int(sample_count), int(seed))
    shard_cache: dict[str, np.lib.npyio.NpzFile] = {}
    block_counter: Counter[int] = Counter()
    sample_metrics: list[dict[str, Any]] = []
    normal: list[dict[str, Any]] = []
    abnormal: list[dict[str, Any]] = []
    viz_dir = out_dir / "visualizations"
    try:
        for seq, row in enumerate(rows):
            coords, block_ids = load_patch(export_dir, row, shard_cache, patch_size)
            metrics = compute_patch_metrics(coords, block_ids, patch_size, row)
            metrics["seq"] = seq
            status, reasons = classify_sample(metrics, thresholds)
            metrics["status"] = status
            metrics["abnormal_reasons"] = reasons
            sample_metrics.append(metrics)
            if status == "abnormal":
                abnormal.append(metrics)
            else:
                normal.append(metrics)
            block_counter.update(int(value) for value in block_ids.tolist())
            if render_visualizations:
                grid = occupancy_from_coords(coords.astype(np.int32, copy=False), patch_size)
                subdir = "abnormal" if status == "abnormal" else "normal"
                path = viz_dir / subdir / f"{seq:03d}_{status}_{row.get('patch_id')}.png"
                make_visualization(path, grid, row, metrics, status, image_scale)
    finally:
        for arrays in shard_cache.values():
            arrays.close()

    stats = {
        "dataset": str(export_dir),
        "patch_size": patch_size,
        "sample_count": len(sample_metrics),
        "seed": int(seed),
        "thresholds": {**DEFAULT_THRESHOLDS, **(thresholds or {})},
        "summary": summary,
        "global_manifest_stats": build_global_manifest_stats(export_dir, patch_size),
        "sample_stats": {
            "air_ratio": quantiles([item["air_ratio"] for item in sample_metrics]),
            "non_air": int_quantiles([item["non_air"] for item in sample_metrics]),
            "largest_component_ratio": quantiles([item["largest_component_ratio"] for item in sample_metrics]),
            "component_count": int_quantiles([item["component_count"] for item in sample_metrics]),
            "isolated_blocks": int_quantiles([item["isolated_blocks"] for item in sample_metrics]),
            "unsupported_block_ratio": quantiles([item["unsupported_block_ratio"] for item in sample_metrics]),
            "roof_coverage_proxy": quantiles([item["roof_coverage_proxy"] for item in sample_metrics]),
            "terrain_ratio": quantiles([item["terrain_ratio"] for item in sample_metrics]),
            "vegetation_ratio": quantiles([item["vegetation_ratio"] for item in sample_metrics]),
        },
        "sample_metrics": sample_metrics,
        "normal_samples": normal,
        "abnormal_samples": abnormal,
        "abnormal_count": len(abnormal),
        "normal_count": len(normal),
        "block_id_frequency_sample": dict(block_counter.most_common(200)),
        "palette_preview": load_palette_preview(export_dir),
    }
    stats["stable_hash"] = stable_stats_hash(stats)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "stats.json", stats)
    with (out_dir / "sample_metrics.jsonl").open("w", encoding="utf-8") as fh:
        for item in sample_metrics:
            fh.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
    return stats


def parse_threshold_overrides(values: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"threshold override must be key=value, got {value!r}")
        key, raw = value.split("=", 1)
        key = key.strip()
        if key not in DEFAULT_THRESHOLDS:
            raise ValueError(f"unknown threshold {key!r}; valid: {', '.join(sorted(DEFAULT_THRESHOLDS))}")
        out[key] = float(raw)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Minecraft patch exports for structure and data-quality risks.")
    parser.add_argument("--dataset", required=True, type=Path, help="Patch export directory containing patch_manifest/shards.")
    parser.add_argument("--out", default=Path("reports/audit"), type=Path, help="Output directory.")
    parser.add_argument("--samples", default=100, type=int, help="Number of manifest rows to sample.")
    parser.add_argument("--seed", default=20260620, type=int, help="Deterministic sampling seed.")
    parser.add_argument("--threshold", action="append", default=[], help="Override a threshold as key=value.")
    parser.add_argument("--no-images", action="store_true", help="Skip PNG visualization output.")
    parser.add_argument("--image-scale", default=4, type=int, help="Pixel scale for occupancy projections.")
    args = parser.parse_args(argv)
    thresholds = parse_threshold_overrides(args.threshold)
    stats = audit_export(
        export_dir=args.dataset,
        out_dir=args.out,
        sample_count=args.samples,
        seed=args.seed,
        thresholds=thresholds,
        render_visualizations=not args.no_images,
        image_scale=args.image_scale,
    )
    print(json.dumps({
        "dataset": stats["dataset"],
        "sample_count": stats["sample_count"],
        "normal": stats["normal_count"],
        "abnormal": stats["abnormal_count"],
        "stable_hash": stats["stable_hash"],
        "out": str(args.out),
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
