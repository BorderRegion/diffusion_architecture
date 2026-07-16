from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from hashlib import sha1
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from .quality import bbox_dims, block_category_ratios, block_entropy, block_hash, max_component_ratio, occupancy_hash


PALETTE = ["minecraft:air", "mesh:building_shell"]


def json_dumps(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def stable_id(*parts: str) -> str:
    h = sha1()
    for part in parts:
        h.update(str(part).encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()[:24]


def iter_cityjson_payloads(path: Path) -> Iterator[dict[str, Any]]:
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.suffix.lower() in {".json", ".cityjson", ".jsonl", ".cityjsonl", ".seq"}:
                yield from iter_cityjson_payloads(child)
        return

    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".cityjsonl", ".seq"}:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return

    with open(path, "r", encoding="utf-8") as fh:
        yield json.load(fh)


def collection_features(payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
    if payload.get("type") == "FeatureCollection" and isinstance(payload.get("features"), list):
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
        for feature in payload["features"]:
            if isinstance(feature, dict):
                out = dict(feature)
                out.setdefault("_collection_metadata", metadata)
                yield out
        return
    yield payload


def transformed_vertices(payload: dict[str, Any]) -> np.ndarray:
    vertices = np.asarray(payload.get("vertices") or [], dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError("missing CityJSON vertices")

    transform = payload.get("transform")
    if not isinstance(transform, dict):
        transform = payload.get("_collection_metadata", {}).get("transform")
    if isinstance(transform, dict):
        scale = np.asarray(transform.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
        translate = np.asarray(transform.get("translate", [0.0, 0.0, 0.0]), dtype=np.float64)
        if scale.shape == (3,) and translate.shape == (3,):
            vertices = vertices * scale + translate
    if not np.isfinite(vertices).all():
        raise ValueError("non-finite vertices")
    return vertices


def flatten_indices(value: Any) -> Iterator[int]:
    if isinstance(value, int):
        yield int(value)
    elif isinstance(value, list):
        for item in value:
            yield from flatten_indices(item)


def polygons_from_boundaries(boundaries: Any) -> Iterator[list[int]]:
    if isinstance(boundaries, list):
        flat = list(flatten_indices(boundaries))
        if len(flat) >= 3:
            if all(isinstance(item, int) for item in boundaries):
                yield [int(item) for item in boundaries]
            else:
                for item in boundaries:
                    yield from polygons_from_boundaries(item)


def object_geometries(payload: dict[str, Any], lod_preference: Sequence[str]) -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    objects = payload.get("CityObjects") or {}
    if not isinstance(objects, dict):
        return
    for object_id, obj in objects.items():
        if not isinstance(obj, dict) or obj.get("type") not in {"Building", "BuildingPart"}:
            continue
        geometries = [g for g in obj.get("geometry", []) if isinstance(g, dict) and g.get("boundaries") is not None]
        if not geometries:
            continue
        by_lod = {str(g.get("lod", "")): g for g in geometries}
        selected = None
        for lod in lod_preference:
            if lod in by_lod:
                selected = by_lod[lod]
                break
        if selected is None:
            selected = geometries[-1]
        yield str(object_id), obj, selected


def unique_sorted_coords(coords: np.ndarray, patch_size: int) -> np.ndarray:
    if coords.size == 0:
        return np.zeros((0, 3), dtype=np.int32)
    coords = np.asarray(coords, dtype=np.int32).reshape(-1, 3)
    mask = (
        (coords[:, 0] >= 0)
        & (coords[:, 0] < patch_size)
        & (coords[:, 1] >= 0)
        & (coords[:, 1] < patch_size)
        & (coords[:, 2] >= 0)
        & (coords[:, 2] < patch_size)
    )
    coords = coords[mask]
    if len(coords) == 0:
        return np.zeros((0, 3), dtype=np.int32)
    coords = np.unique(coords, axis=0)
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))
    return coords[order].astype(np.int32, copy=False)


def normalize_points(points: np.ndarray, patch_size: int, margin: float) -> tuple[np.ndarray, list[float]]:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    extents = maxs - mins
    max_extent = float(extents.max())
    if max_extent <= 0.0:
        raise ValueError("degenerate bounds")
    usable = max(1.0, float(patch_size - 1) - 2.0 * float(margin))
    scale = usable / max_extent
    center = (mins + maxs) * 0.5
    target_center = np.full(3, (float(patch_size) - 1.0) * 0.5, dtype=np.float64)
    normalized = (points - center) * scale + target_center
    return normalized, [float(v) for v in extents.tolist()]


def sample_polygon(points: np.ndarray, spacing: float) -> np.ndarray:
    if len(points) < 3:
        return points
    out = [points]
    for idx in range(len(points)):
        a = points[idx]
        b = points[(idx + 1) % len(points)]
        dist = float(np.linalg.norm(b - a))
        steps = max(1, int(math.ceil(dist / max(0.25, spacing))))
        if steps > 1:
            t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)[:, None]
            out.append(a[None, :] * (1.0 - t) + b[None, :] * t)
    centroid = points.mean(axis=0)
    for idx in range(1, len(points) - 1):
        tri = np.asarray([points[0], points[idx], points[idx + 1]], dtype=np.float64)
        area = float(np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])) * 0.5)
        samples = max(0, int(area / max(0.5, spacing * spacing)))
        if samples:
            side = max(2, int(math.sqrt(samples)))
            bary: list[np.ndarray] = []
            for i in range(side + 1):
                for j in range(side + 1 - i):
                    u = i / float(side)
                    v = j / float(side)
                    w = 1.0 - u - v
                    bary.append(tri[0] * w + tri[1] * u + tri[2] * v)
            out.append(np.asarray(bary, dtype=np.float64))
        out.append(np.asarray([centroid], dtype=np.float64))
    return np.concatenate(out, axis=0)


def voxelize_geometry(
    vertices: np.ndarray,
    geometry: dict[str, Any],
    patch_size: int,
    margin: float,
    sample_spacing: float,
    thickness: int,
) -> tuple[np.ndarray, list[float], int]:
    polygons: list[np.ndarray] = []
    for poly_indices in polygons_from_boundaries(geometry.get("boundaries")):
        if len(poly_indices) < 3:
            continue
        idx = np.asarray(poly_indices, dtype=np.int64)
        if (idx < 0).any() or (idx >= len(vertices)).any():
            continue
        poly = vertices[idx]
        if len(np.unique(poly, axis=0)) >= 3:
            polygons.append(poly)
    if not polygons:
        raise ValueError("no polygons")

    all_points = np.concatenate(polygons, axis=0)
    source_mins = all_points.min(axis=0)
    source_maxs = all_points.max(axis=0)
    extents = [float(v) for v in (source_maxs - source_mins).tolist()]
    normalized_points: list[np.ndarray] = []
    for poly in polygons:
        norm, _ = normalize_points_with_bounds(poly, source_mins, source_maxs, patch_size, margin)
        normalized_points.append(sample_polygon(norm, sample_spacing))
    sampled = np.concatenate(normalized_points, axis=0)
    sampled = sampled[:, [0, 2, 1]]
    coords = unique_sorted_coords(np.rint(sampled).astype(np.int32), patch_size)
    if thickness > 0 and len(coords):
        coords = dilate(coords, patch_size, thickness)
    return coords, extents, len(polygons)


def normalize_points_with_bounds(
    points: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
    patch_size: int,
    margin: float,
) -> tuple[np.ndarray, list[float]]:
    extents = maxs - mins
    max_extent = float(extents.max())
    if max_extent <= 0.0:
        raise ValueError("degenerate bounds")
    usable = max(1.0, float(patch_size - 1) - 2.0 * float(margin))
    scale = usable / max_extent
    center = (mins + maxs) * 0.5
    target_center = np.full(3, (float(patch_size) - 1.0) * 0.5, dtype=np.float64)
    normalized = (points - center) * scale + target_center
    return normalized, [float(v) for v in extents.tolist()]


def dilate(coords: np.ndarray, patch_size: int, thickness: int) -> np.ndarray:
    radius = max(0, int(thickness))
    if radius <= 0 or len(coords) == 0:
        return coords
    offsets: list[tuple[int, int, int]] = []
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                if abs(dx) + abs(dy) + abs(dz) <= radius:
                    offsets.append((dx, dy, dz))
    expanded = [coords + np.asarray(offset, dtype=np.int32) for offset in offsets]
    return unique_sorted_coords(np.concatenate(expanded, axis=0), patch_size)


def save_sample(output_dir: Path, sid: str, shape: list[int], coords: np.ndarray, compress: bool) -> str:
    subdir = output_dir / "samples" / sid[:2]
    subdir.mkdir(parents=True, exist_ok=True)
    rel_path = Path("samples") / sid[:2] / f"{sid}.npz"
    arrays = {
        "shape": np.asarray(shape, dtype=np.int32),
        "coords": coords.astype(np.int32, copy=False),
        "block_ids": np.ones(len(coords), dtype=np.int32),
        "palette": np.asarray(PALETTE, dtype=str),
    }
    if compress:
        np.savez_compressed(output_dir / rel_path, **arrays)
    else:
        np.savez(output_dir / rel_path, **arrays)
    return rel_path.as_posix()


def metrics(coords: np.ndarray, shape: list[int], original_extents: list[float], polygon_count: int, connectivity_limit: int) -> dict[str, Any]:
    non_air = int(len(coords))
    volume = int(math.prod(shape))
    block_ids = np.ones(non_air, dtype=np.int32)
    row: dict[str, Any] = {
        "shape": shape,
        "volume": volume,
        "non_air": non_air,
        "air_ratio": 1.0 - (non_air / float(volume)) if volume else 1.0,
        "palette_size": len(PALETTE),
        "used_palette_size": 1 if non_air else 0,
        "block_entropy": block_entropy(block_ids),
        "block_category_ratios": block_category_ratios(PALETTE, block_ids),
        "occupancy_hash": occupancy_hash(coords, shape),
        "block_hash": block_hash(coords, block_ids, shape, PALETTE),
        "original_extents": original_extents,
        "cityjson_polygon_count": int(polygon_count),
    }
    flags: list[str] = []
    if non_air:
        bbox = bbox_dims(coords)
        bbox_volume = int(bbox[0] * bbox[1] * bbox[2])
        bbox_fill = non_air / float(max(1, bbox_volume))
        component = max_component_ratio(coords, shape, connectivity_limit)
        row.update(
            {
                "bbox_shape": list(bbox),
                "bbox_volume": bbox_volume,
                "bbox_fill_ratio": bbox_fill,
                "max_component_ratio": component,
            }
        )
        if min(bbox) <= 2 and max(bbox) >= 16:
            flags.append("flat")
        if bbox_fill < 0.005:
            flags.append("very_low_bbox_fill")
        if bbox_fill > 0.80:
            flags.append("very_high_bbox_fill")
        if component is not None and component < 0.25:
            flags.append("fragmented")
    else:
        flags.append("empty")
    row["quality_flags"] = sorted(set(flags))
    row["quality_score"] = max(0, 100 - 20 * len(set(flags)))
    return row


def accept(coords: np.ndarray, args: argparse.Namespace) -> tuple[bool, str]:
    non_air = int(len(coords))
    if non_air < args.min_voxels:
        return False, "too_few_voxels"
    if non_air > args.max_voxels:
        return False, "too_many_voxels"
    bbox = bbox_dims(coords)
    if min(bbox) < args.min_bbox_dim:
        return False, "bbox_too_thin"
    if max(bbox) < args.min_max_bbox_dim:
        return False, "bbox_too_small"
    bbox_fill = non_air / float(max(1, int(bbox[0] * bbox[1] * bbox[2])))
    if bbox_fill < args.min_bbox_fill:
        return False, "bbox_too_sparse"
    if bbox_fill > args.max_bbox_fill:
        return False, "bbox_too_dense"
    extents = getattr(args, "_current_extents", None)
    if extents:
        horizontal = sorted([float(extents[0]), float(extents[1])])
        height = float(extents[2])
        if horizontal[0] < args.min_real_footprint_m or horizontal[1] < args.min_real_footprint_m:
            return False, "real_footprint_too_small"
        if height < args.min_real_height_m:
            return False, "real_height_too_low"
        if height > args.max_real_height_m:
            return False, "real_height_too_high"
    return True, ""


def base_row(
    sid: str,
    payload: dict[str, Any],
    object_id: str,
    obj: dict[str, Any],
    geometry: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    attrs = obj.get("attributes") if isinstance(obj.get("attributes"), dict) else {}
    title = attrs.get("identificatie") or object_id
    row: dict[str, Any] = {
        "sample_id": sid,
        "source_type": "cityjson_voxelized",
        "source_dataset": args.source_name,
        "source_format": "cityjson",
        "title": title,
        "uid": object_id,
        "cityjson_feature_id": payload.get("id"),
        "cityjson_object_id": object_id,
        "cityjson_lod": str(geometry.get("lod", "")),
        "source_license": args.source_license,
        "license": args.source_license,
        "source_url": args.source_url,
        "url": args.source_url,
        "voxelization_mode": "cityjson_surface",
        "voxelization_resolution": args.patch_size,
        "voxelization_thickness": args.thickness,
        "voxelization_axis_order": "city_x,city_z,city_y",
        "labels": ["building", "cityjson_voxelized", "occupancy_only"],
    }
    for key in (
        "b3_dak_type",
        "b3_kwaliteitsindicator",
        "b3_val3dity_lod12",
        "b3_val3dity_lod13",
        "b3_val3dity_lod22",
        "b3_volume_lod12",
        "b3_volume_lod13",
        "b3_volume_lod22",
        "oorspronkelijkbouwjaar",
        "status",
    ):
        if key in attrs:
            row[key] = attrs[key]
    return row


def process_feature(payload: dict[str, Any], args: argparse.Namespace, output_dir: Path) -> Iterator[tuple[str, dict[str, Any], Counter[str]]]:
    vertices = transformed_vertices(payload)
    lod_preference = [item.strip() for item in args.lod_preference.split(",") if item.strip()]
    for object_id, obj, geometry in object_geometries(payload, lod_preference):
        sid = stable_id(args.source_name, payload.get("id", ""), object_id, str(geometry.get("lod", "")))
        row = base_row(sid, payload, object_id, obj, geometry, args)
        try:
            coords, extents, polygon_count = voxelize_geometry(
                vertices,
                geometry,
                args.patch_size,
                args.margin,
                args.sample_spacing,
                args.thickness,
            )
            args._current_extents = extents
            row.update(metrics(coords, [args.patch_size, args.patch_size, args.patch_size], extents, polygon_count, args.connectivity_non_air_limit))
            accepted, reason = accept(coords, args)
            if not accepted:
                yield "rejected", {**row, "status": "rejected", "reject_reason": reason}, Counter()
                continue
            sample_path = save_sample(output_dir, sid, row["shape"], coords, compress=not args.no_compress)
            yield "accepted", {**row, "status": "accepted", "sample_path": sample_path}, Counter({"mesh:building_shell": int(len(coords))})
        except Exception as exc:
            yield (
                "rejected",
                {
                    **row,
                    "status": "rejected",
                    "reject_reason": "cityjson_voxelize_error",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                },
                Counter(),
            )


def write_reports(
    output_dir: Path,
    counters: Counter[str],
    reject_counts: Counter[str],
    lod_counts: Counter[str],
    top_blocks: Counter[str],
    args: argparse.Namespace,
) -> None:
    reports = output_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": args.source_name,
        "source_type": "cityjson_voxelized",
        "counts": dict(counters),
        "reject_reasons": dict(reject_counts),
        "lods": dict(lod_counts),
        "top_blocks": dict(top_blocks),
        "config": {
            "patch_size": args.patch_size,
            "lod_preference": args.lod_preference,
            "sample_spacing": args.sample_spacing,
            "thickness": args.thickness,
            "min_voxels": args.min_voxels,
            "max_voxels": args.max_voxels,
            "min_bbox_dim": args.min_bbox_dim,
            "min_max_bbox_dim": args.min_max_bbox_dim,
            "min_bbox_fill": args.min_bbox_fill,
            "max_bbox_fill": args.max_bbox_fill,
            "min_real_footprint_m": args.min_real_footprint_m,
            "min_real_height_m": args.min_real_height_m,
            "max_real_height_m": args.max_real_height_m,
        },
    }
    (reports / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import CityJSON buildings as 64^3 occupancy-only canonical samples.")
    parser.add_argument("--input", required=True, type=Path, help="CityJSON/JSONL file or directory.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-name", default="cityjson_buildings")
    parser.add_argument("--source-url", default="")
    parser.add_argument("--source-license", default="")
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--lod-preference", default="2.2,1.3,1.2,1")
    parser.add_argument("--sample-spacing", type=float, default=0.75)
    parser.add_argument("--thickness", type=int, default=1)
    parser.add_argument("--margin", type=float, default=2.0)
    parser.add_argument("--limit-features", type=int, default=0)
    parser.add_argument("--target-accepted", type=int, default=0)
    parser.add_argument("--min-voxels", type=int, default=512)
    parser.add_argument("--max-voxels", type=int, default=180_000)
    parser.add_argument("--min-bbox-dim", type=int, default=5)
    parser.add_argument("--min-max-bbox-dim", type=int, default=12)
    parser.add_argument("--min-bbox-fill", type=float, default=0.004)
    parser.add_argument("--max-bbox-fill", type=float, default=0.82)
    parser.add_argument("--min-real-footprint-m", type=float, default=3.5)
    parser.add_argument("--min-real-height-m", type=float, default=2.5)
    parser.add_argument("--max-real-height-m", type=float, default=400.0)
    parser.add_argument("--connectivity-non-air-limit", type=int, default=220_000)
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    counters: Counter[str] = Counter()
    reject_counts: Counter[str] = Counter()
    lod_counts: Counter[str] = Counter()
    top_blocks: Counter[str] = Counter()

    with open(args.output_dir / "manifest.jsonl", "w", encoding="utf-8") as manifest, open(
        args.output_dir / "rejected.jsonl", "w", encoding="utf-8"
    ) as rejected:
        for payload in iter_cityjson_payloads(args.input):
            for feature in collection_features(payload):
                if args.limit_features and counters["features"] >= args.limit_features:
                    break
                counters["features"] += 1
                for status, row, block_counter in process_feature(feature, args, args.output_dir):
                    counters["objects"] += 1
                    counters[status] += 1
                    if status == "accepted":
                        manifest.write(json_dumps(row) + "\n")
                        lod_counts[str(row.get("cityjson_lod", ""))] += 1
                        top_blocks.update(block_counter)
                    else:
                        rejected.write(json_dumps(row) + "\n")
                        reject_counts[str(row.get("reject_reason", "unknown"))] += 1
                    if args.progress_every and counters["objects"] % args.progress_every == 0:
                        print(json_dumps({"objects": counters["objects"], "accepted": counters["accepted"], "rejected": counters["rejected"]}), flush=True)
                    if args.target_accepted and counters["accepted"] >= args.target_accepted:
                        break
                if args.target_accepted and counters["accepted"] >= args.target_accepted:
                    break
            if (args.limit_features and counters["features"] >= args.limit_features) or (
                args.target_accepted and counters["accepted"] >= args.target_accepted
            ):
                break

    write_reports(args.output_dir, counters, reject_counts, lod_counts, top_blocks, args)
    print(json_dumps({"output_dir": str(args.output_dir), "counts": dict(counters)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
