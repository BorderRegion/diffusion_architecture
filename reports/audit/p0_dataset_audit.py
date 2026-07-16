from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def quantiles(values: list[float], points: tuple[float, ...] = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    out: dict[str, float] = {}
    for point in points:
        out[f"p{int(point * 100):02d}"] = float(np.quantile(arr, point, method="nearest"))
    return out


def int_quantiles(values: list[int], points: tuple[float, ...] = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)) -> dict[str, int]:
    return {key: int(round(value)) for key, value in quantiles([float(v) for v in values], points).items()}


def load_patch(base: Path, row: dict[str, Any], shard_cache: dict[str, np.lib.npyio.NpzFile], patch_size: int):
    shard_rel = str(row["shard"])
    local_idx = int(row["local_idx"])
    if shard_rel not in shard_cache:
        shard_cache[shard_rel] = np.load(base / shard_rel, allow_pickle=False)
    arrays = shard_cache[shard_rel]
    coords = arrays[f"coords_{local_idx}"].astype(np.int16, copy=False)
    block_ids = arrays[f"block_ids_{local_idx}"].astype(np.int32, copy=False)
    if len(coords) != len(block_ids):
        raise ValueError(f"{row.get('patch_id')}: coords/block_ids length mismatch")
    grid = np.zeros((patch_size, patch_size, patch_size), dtype=bool)
    if len(coords):
        grid[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    return coords, block_ids, grid


def flat_index(coords: np.ndarray, size: int) -> np.ndarray:
    return coords[:, 0].astype(np.int64) * size * size + coords[:, 1].astype(np.int64) * size + coords[:, 2].astype(np.int64)


def connected_components(coords: np.ndarray, size: int) -> dict[str, Any]:
    if len(coords) == 0:
        return {"component_count": 0, "largest_component": 0, "largest_component_ratio": 0.0, "isolated_blocks": 0}
    occ = set(int(v) for v in flat_index(coords, size).tolist())
    visited: set[int] = set()
    component_sizes: list[int] = []
    isolated = 0
    yz = size
    x_stride = size * size
    offsets = (x_stride, -x_stride, yz, -yz, 1, -1)
    for start in list(occ):
        if start in visited:
            continue
        q = deque([start])
        visited.add(start)
        comp_size = 0
        while q:
            cur = q.popleft()
            comp_size += 1
            x = cur // x_stride
            rem = cur - x * x_stride
            y = rem // yz
            z = rem - y * yz
            candidates = []
            if x + 1 < size:
                candidates.append(cur + x_stride)
            if x > 0:
                candidates.append(cur - x_stride)
            if y + 1 < size:
                candidates.append(cur + yz)
            if y > 0:
                candidates.append(cur - yz)
            if z + 1 < size:
                candidates.append(cur + 1)
            if z > 0:
                candidates.append(cur - 1)
            for nxt in candidates:
                if nxt in occ and nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        if comp_size == 1:
            isolated += 1
        component_sizes.append(comp_size)
    largest = max(component_sizes)
    return {
        "component_count": len(component_sizes),
        "largest_component": int(largest),
        "largest_component_ratio": float(largest / len(coords)),
        "isolated_blocks": int(isolated),
        "small_component_blocks": int(sum(v for v in component_sizes if v < max(8, len(coords) * 0.005))),
        "component_sizes_top10": sorted((int(v) for v in component_sizes), reverse=True)[:10],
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


def footprint_and_roof(grid: np.ndarray, coords: np.ndarray, size: int) -> dict[str, Any]:
    if len(coords) == 0:
        return {"footprint_area": 0, "roof_coverage_proxy": 0.0, "height": 0}
    xz = coords[:, [0, 2]]
    footprint = np.zeros((size, size), dtype=bool)
    footprint[xz[:, 0], xz[:, 1]] = True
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


def projection_image(grid2d: np.ndarray, scale: int = 4) -> Image.Image:
    arr = np.where(grid2d, 25, 242).astype(np.uint8)
    img = Image.fromarray(arr, mode="L").resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.Resampling.NEAREST)
    return img.convert("RGB")


def slice_image(grid2d: np.ndarray, scale: int = 4) -> Image.Image:
    arr = np.where(grid2d, 55, 245).astype(np.uint8)
    img = Image.fromarray(arr, mode="L").resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.Resampling.NEAREST)
    return img.convert("RGB")


def make_visualization(path: Path, grid: np.ndarray, row: dict[str, Any], metrics: dict[str, Any], status: str) -> None:
    size = grid.shape[0]
    top = grid.any(axis=1).T[::-1, :]
    front = grid.any(axis=2).T[::-1, :]
    side = grid.any(axis=0).T[::-1, :]
    mid_x = size // 2
    mid_z = size // 2
    x_slice = grid[mid_x, :, :].T[::-1, :]
    z_slice = grid[:, :, mid_z].T[::-1, :]
    panels = [
        ("top", projection_image(top)),
        ("front", projection_image(front)),
        ("side", projection_image(side)),
        ("x_slice", slice_image(x_slice)),
        ("z_slice", slice_image(z_slice)),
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
        f"air={metrics['air_ratio']:.4f} non_air={metrics['non_air']} "
        f"dims={metrics['bbox_dims']} lcc={metrics['largest_component_ratio']:.3f} "
        f"components={metrics['component_count']} unsupported={metrics['unsupported_block_ratio']:.3f} "
        f"roof_proxy={metrics['roof_coverage_proxy']:.3f} terrain={metrics.get('terrain_ratio', 0.0):.3f} "
        f"vegetation={metrics.get('vegetation_ratio', 0.0):.3f}"
    )
    draw.text((8, panel_h + label_h + 8), summary, fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def classify_sample(metrics: dict[str, Any]) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if metrics["non_air"] < 256:
        reasons.append("too_sparse")
    if metrics["largest_component_ratio"] < 0.98:
        reasons.append("fragmented")
    if metrics["isolated_blocks"] > 0:
        reasons.append("isolated_blocks")
    if metrics["unsupported_block_ratio"] > 0.35:
        reasons.append("high_unsupported")
    if metrics["terrain_ratio"] > 0.18:
        reasons.append("terrain_heavy")
    if metrics["vegetation_ratio"] > 0.08:
        reasons.append("vegetation_heavy")
    if metrics["roof_coverage_proxy"] < 0.10:
        reasons.append("weak_roof_proxy")
    if metrics["bbox_dims"][1] <= 4:
        reasons.append("very_low_height")
    return ("abnormal" if reasons else "normal"), reasons


def sample_manifest_rows(base: Path, sample_count: int, seed: int) -> list[dict[str, Any]]:
    shard_rows = list(read_jsonl(base / "shard_manifest.jsonl"))
    manifest_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(read_jsonl(base / "patch_manifest.jsonl")):
        row = dict(row)
        row["_global_index"] = idx
        manifest_by_split[str(row.get("split", "unknown"))].append(row)
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    target_splits = ["train", "val", "test"]
    quotas = {"train": max(0, sample_count - 20), "val": 10, "test": 10}
    if sample_count < 30:
        quotas = {"train": sample_count, "val": 0, "test": 0}
    for split in target_splits:
        rows = manifest_by_split.get(split, [])
        quota = min(len(rows), quotas.get(split, 0))
        if quota:
            selected.extend(rng.sample(rows, quota))
    while len(selected) < sample_count:
        all_rows = [row for rows in manifest_by_split.values() for row in rows]
        selected.append(rng.choice(all_rows))
    selected.sort(key=lambda r: int(r["_global_index"]))

    split_offsets: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for shard in shard_rows:
        split_offsets[str(shard["split"])].append((int(shard["start"]), int(shard["end"]), str(shard["shard"])))
    for row in selected:
        idx = int(row["_global_index"])
        split = str(row.get("split"))
        split_idx = sum(1 for r in manifest_by_split[split] if int(r["_global_index"]) < idx)
        found = False
        for start, end, shard_rel in split_offsets[split]:
            if start <= split_idx < end:
                row["shard"] = shard_rel
                row["local_idx"] = split_idx - start
                found = True
                break
        if not found:
            raise RuntimeError(f"could not map manifest row to shard: split={split} idx={idx}")
    return selected


def build_global_manifest_stats(base: Path, patch_size: int) -> dict[str, Any]:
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
    for row in read_jsonl(base / "patch_manifest.jsonl"):
        rows += 1
        split = str(row.get("split", "unknown"))
        splits[split] += 1
        source_formats[str(row.get("source_format", "unknown"))] += 1
        source_exports[str(row.get("source_export_name", "unknown"))] += 1
        crop_kinds[str(row.get("crop_kind", "unknown"))] += 1
        labels.update(str(x) for x in row.get("labels", []))
        license_groups[str(row.get("license_group", row.get("license", "missing")))] += 1
        text_flags.update(str(x) for x in row.get("text_flags", []))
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
        source_id = str(row.get("sample_id", ""))
        source_splits[source_id].add(split)
        split_key_splits[str(row.get("split_key", ""))].add(split)
        occupancy_hash_splits[str(row.get("occupancy_hash", ""))].add(split)
        block_hash_splits[str(row.get("block_hash", ""))].add(split)
    leaks = {
        "sample_id_cross_split": [key for key, value in source_splits.items() if len(value) > 1][:50],
        "split_key_cross_split": [key for key, value in split_key_splits.items() if len(value) > 1][:50],
        "occupancy_hash_cross_split": [key for key, value in occupancy_hash_splits.items() if len(value) > 1][:50],
        "block_hash_cross_split": [key for key, value in block_hash_splits.items() if len(value) > 1][:50],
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
        "leak_samples": leaks,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", default="reports/audit")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260620)
    args = parser.parse_args()

    base = Path(args.dataset)
    out = Path(args.out)
    viz_dir = out / "visualizations"
    normal_dir = viz_dir / "normal"
    abnormal_dir = viz_dir / "abnormal"
    out.mkdir(parents=True, exist_ok=True)
    normal_dir.mkdir(parents=True, exist_ok=True)
    abnormal_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((base / "reports" / "summary.json").read_text(encoding="utf-8"))
    patch_size = int(summary["patch_size"])
    palette = json.loads((base / "global_palette.json").read_text(encoding="utf-8"))
    if isinstance(palette, dict):
        palette_items = palette.get("palette") or palette.get("blocks") or palette
    else:
        palette_items = palette

    rows = sample_manifest_rows(base, args.samples, args.seed)
    shard_cache: dict[str, np.lib.npyio.NpzFile] = {}
    block_counter: Counter[int] = Counter()
    sample_metrics: list[dict[str, Any]] = []
    abnormal: list[dict[str, Any]] = []
    normal: list[dict[str, Any]] = []
    for seq, row in enumerate(rows):
        coords, block_ids, grid = load_patch(base, row, shard_cache, patch_size)
        non_air = int(len(coords))
        bbox_dims = [0, 0, 0]
        mins = [0, 0, 0]
        maxs = [0, 0, 0]
        if non_air:
            mins_np = coords.min(axis=0)
            maxs_np = coords.max(axis=0)
            mins = [int(v) for v in mins_np.tolist()]
            maxs = [int(v) for v in maxs_np.tolist()]
            bbox_dims = [int(v) for v in (maxs_np - mins_np + 1).tolist()]
        conn = connected_components(coords.astype(np.int32, copy=False), patch_size)
        support = support_metrics(grid, coords.astype(np.int32, copy=False))
        roof = footprint_and_roof(grid, coords.astype(np.int32, copy=False), patch_size)
        ratios = row.get("material_ratios_v2") or {}
        block_counter.update(int(v) for v in block_ids.tolist())
        metrics = {
            "seq": seq,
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
            "bbox_min": mins,
            "bbox_max": maxs,
            "bbox_dims": bbox_dims,
            "terrain_ratio": float(ratios.get("terrain", 0.0)),
            "vegetation_ratio": float(ratios.get("vegetation", 0.0)),
            "structural_ratio": float(ratios.get("structural", 0.0)),
            **conn,
            **support,
            **roof,
        }
        status, reasons = classify_sample(metrics)
        metrics["status"] = status
        metrics["abnormal_reasons"] = reasons
        sample_metrics.append(metrics)
        if status == "abnormal":
            abnormal.append(metrics)
        else:
            normal.append(metrics)
        viz_path = (abnormal_dir if status == "abnormal" else normal_dir) / f"{seq:03d}_{status}_{row.get('patch_id')}.png"
        make_visualization(viz_path, grid, row, metrics, status)

    for arrays in shard_cache.values():
        arrays.close()

    global_stats = build_global_manifest_stats(base, patch_size)
    stats = {
        "dataset": str(base),
        "patch_size": patch_size,
        "sample_count": len(sample_metrics),
        "seed": args.seed,
        "summary": summary,
        "global_manifest_stats": global_stats,
        "sample_stats": {
            "air_ratio": quantiles([m["air_ratio"] for m in sample_metrics]),
            "non_air": int_quantiles([m["non_air"] for m in sample_metrics]),
            "largest_component_ratio": quantiles([m["largest_component_ratio"] for m in sample_metrics]),
            "component_count": int_quantiles([m["component_count"] for m in sample_metrics]),
            "isolated_blocks": int_quantiles([m["isolated_blocks"] for m in sample_metrics]),
            "unsupported_block_ratio": quantiles([m["unsupported_block_ratio"] for m in sample_metrics]),
            "roof_coverage_proxy": quantiles([m["roof_coverage_proxy"] for m in sample_metrics]),
            "terrain_ratio": quantiles([m["terrain_ratio"] for m in sample_metrics]),
            "vegetation_ratio": quantiles([m["vegetation_ratio"] for m in sample_metrics]),
        },
        "sample_metrics": sample_metrics,
        "normal_samples": normal,
        "abnormal_samples": abnormal,
        "abnormal_count": len(abnormal),
        "normal_count": len(normal),
        "block_id_frequency_sample": dict(block_counter.most_common(200)),
        "palette_preview": palette_items[:50] if isinstance(palette_items, list) else list(palette_items)[:50],
    }
    write_json(out / "stats.json", stats)
    with open(out / "sample_metrics.jsonl", "w", encoding="utf-8") as fh:
        for row in sample_metrics:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({
        "dataset": str(base),
        "sample_count": len(sample_metrics),
        "normal": len(normal),
        "abnormal": len(abnormal),
        "out": str(out),
        "air_ratio_sample_p50": stats["sample_stats"]["air_ratio"].get("p50"),
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
