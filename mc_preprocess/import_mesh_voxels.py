from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from .quality import bbox_dims, block_category_ratios, block_entropy, block_hash, max_component_ratio, occupancy_hash


SUPPORTED_SUFFIXES = {".obj", ".ply", ".stl", ".glb", ".gltf", ".dae", ".off"}
PALETTE = ["minecraft:air", "mesh:occupied"]
BUILDING_WORDS = (
    "apartment",
    "architecture",
    "abbey",
    "arch",
    "barn",
    "base",
    "building",
    "castle",
    "cathedral",
    "church",
    "cottage",
    "factory",
    "fort",
    "fortress",
    "garage",
    "hall",
    "home",
    "house",
    "hut",
    "lighthouse",
    "loft",
    "mansion",
    "monastery",
    "monument",
    "mosque",
    "museum",
    "palace",
    "pavilion",
    "ruin",
    "ruins",
    "skyscraper",
    "station",
    "temple",
    "tower",
    "villa",
    "warehouse",
)


@dataclass
class MeshVoxelSample:
    source_path: Path
    source_format: str
    shape: list[int]
    coords: np.ndarray
    block_ids: np.ndarray
    palette: list[str]
    mesh_vertices: int
    mesh_faces: int
    original_extents: list[float]


def json_dumps(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def stable_id(*parts: str) -> str:
    h = sha1()
    for part in parts:
        h.update(str(part).encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()[:24]


def read_jsonl(path: Path | None) -> Iterable[dict[str, Any]]:
    if not path or not path.exists():
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def metadata_keys(row: dict[str, Any]) -> Iterator[str]:
    for key in (
        "local_path",
        "path",
        "file_path",
        "file_name",
        "name",
        "uid",
        "object_id",
        "archive_name",
        "download_name",
    ):
        value = row.get(key)
        if not value:
            continue
        text = str(value)
        yield text
        yield Path(text).name
        yield Path(text).stem


def load_metadata(path: Path | None) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows = list(read_jsonl(path))
    by_key: dict[str, dict[str, Any]] = {}
    for row in rows:
        for key in metadata_keys(row):
            by_key.setdefault(key, row)
    return rows, by_key


def metadata_for_path(path: Path, by_key: dict[str, dict[str, Any]]) -> dict[str, Any]:
    keys = [str(path), path.as_posix(), path.name, path.stem]
    try:
        keys.append(str(path.resolve()))
    except OSError:
        pass
    for key in keys:
        row = by_key.get(key)
        if row is not None:
            return row
    return {}


def candidate_paths(input_dir: Path, metadata_rows: Sequence[dict[str, Any]], suffixes: set[str]) -> Iterator[Path]:
    seen: set[Path] = set()
    for row in metadata_rows:
        local_path = row.get("local_path") or row.get("path") or row.get("file_path")
        if not local_path:
            continue
        path = Path(str(local_path)).expanduser()
        if path.suffix.lower() not in suffixes or not path.exists() or not path.is_file():
            continue
        try:
            key = path.resolve()
        except OSError:
            key = path
        if key in seen:
            continue
        seen.add(key)
        yield path

    if not input_dir.exists():
        return
    for path in sorted(input_dir.rglob("*")):
        if path.suffix.lower() not in suffixes or not path.is_file():
            continue
        try:
            key = path.resolve()
        except OSError:
            key = path
        if key in seen:
            continue
        seen.add(key)
        yield path


def text_fields(metadata: dict[str, Any], path: Path) -> str:
    parts: list[str] = [path.stem]
    for key in ("name", "title", "description", "category", "uid", "object_id"):
        value = metadata.get(key)
        if isinstance(value, str):
            parts.append(value)
    tags = metadata.get("tags")
    if isinstance(tags, list):
        for item in tags:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                parts.append(item["name"])
            elif isinstance(item, str):
                parts.append(item)
    elif isinstance(tags, str):
        parts.append(tags)
    return "\n".join(parts).lower()


def infer_mesh_labels(metadata: dict[str, Any], path: Path, force_building_label: bool) -> list[str]:
    labels = {"mesh_voxelized", "occupancy_only"}
    text = text_fields(metadata, path)
    if force_building_label or any(word in text for word in BUILDING_WORDS):
        labels.add("building")
    else:
        labels.add("unknown")
    return sorted(labels)


def as_float_list(values: np.ndarray) -> list[float]:
    return [float(x) for x in values.astype(np.float64).tolist()]


def load_mesh(path: Path):
    try:
        import trimesh
    except ImportError as exc:
        raise RuntimeError("trimesh is required: pip install trimesh") from exc

    loaded = trimesh.load(path, force="mesh", process=False)
    if hasattr(loaded, "vertices") and len(getattr(loaded, "vertices", [])):
        return loaded
    if hasattr(loaded, "dump"):
        dumped = loaded.dump(concatenate=True)
        if hasattr(dumped, "vertices") and len(getattr(dumped, "vertices", [])):
            return dumped
    if hasattr(loaded, "geometry") and loaded.geometry:
        meshes = [geom for geom in loaded.geometry.values() if hasattr(geom, "vertices") and len(geom.vertices)]
        if meshes:
            return trimesh.util.concatenate(meshes)
    raise ValueError("no mesh geometry found")


def normalized_mesh(mesh: Any, patch_size: int, margin: float) -> tuple[Any, list[float]]:
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3:
        raise ValueError("invalid vertices")
    if not np.isfinite(vertices).all():
        raise ValueError("non-finite vertices")
    mins = vertices.min(axis=0)
    maxs = vertices.max(axis=0)
    extents = maxs - mins
    max_extent = float(extents.max())
    if max_extent <= 0.0:
        raise ValueError("degenerate bounds")
    usable = max(1.0, float(patch_size - 1) - 2.0 * margin)
    scale = usable / max_extent
    center = (mins + maxs) * 0.5
    target_center = np.full(3, (float(patch_size) - 1.0) * 0.5, dtype=np.float64)

    out = mesh.copy()
    out.vertices = (vertices - center) * scale + target_center
    return out, as_float_list(extents)


def unique_sorted_coords(coords: np.ndarray, patch_size: int) -> np.ndarray:
    if coords.size == 0:
        return coords.reshape(0, 3).astype(np.int32)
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
        return coords.reshape(0, 3).astype(np.int32)
    coords = np.unique(coords, axis=0)
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))
    return coords[order].astype(np.int32, copy=False)


def points_to_coords(points: np.ndarray, patch_size: int) -> np.ndarray:
    coords = np.rint(points).astype(np.int32)
    return unique_sorted_coords(coords, patch_size)


def mesh_surface_points(mesh: Any, samples: int, seed: int) -> np.ndarray:
    pieces: list[np.ndarray] = []
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if len(vertices):
        pieces.append(vertices)
    faces = np.asarray(getattr(mesh, "faces", []))
    if faces.ndim == 2 and faces.shape[1] == 3 and len(faces):
        try:
            import trimesh

            state = np.random.get_state()
            np.random.seed(seed % (2**32 - 1))
            try:
                sampled, _ = trimesh.sample.sample_surface(mesh, int(samples))
            finally:
                np.random.set_state(state)
            if len(sampled):
                pieces.append(np.asarray(sampled, dtype=np.float64))
        except Exception:
            pass
        try:
            valid_faces = faces[(faces >= 0).all(axis=1) & (faces < len(vertices)).all(axis=1)]
            if len(valid_faces):
                pieces.append(vertices[valid_faces].mean(axis=1))
        except Exception:
            pass
    if not pieces:
        raise ValueError("no sampleable mesh points")
    return np.concatenate(pieces, axis=0)


def dilate_or_fill(mask: np.ndarray, mode: str, thickness: int) -> np.ndarray:
    try:
        from scipy import ndimage
    except ImportError:
        return mask

    out = mask
    if thickness > 0:
        struct = ndimage.generate_binary_structure(3, 1)
        out = ndimage.binary_dilation(out, structure=struct, iterations=int(thickness))
    if mode == "solid":
        out = ndimage.binary_fill_holes(out)
    return np.asarray(out, dtype=bool)


def voxelize_mesh(mesh: Any, path: Path, args: argparse.Namespace) -> MeshVoxelSample:
    norm, original_extents = normalized_mesh(mesh, args.patch_size, args.margin)
    points = mesh_surface_points(norm, args.surface_samples, args.seed)
    coords = points_to_coords(points, args.patch_size)
    if args.mode in {"shell", "solid"} or args.thickness > 0:
        mask = np.zeros((args.patch_size, args.patch_size, args.patch_size), dtype=bool)
        if len(coords):
            mask[coords[:, 0], coords[:, 1], coords[:, 2]] = True
        mask = dilate_or_fill(mask, args.mode, max(args.thickness, 1 if args.mode == "shell" else 0))
        coords = unique_sorted_coords(np.argwhere(mask), args.patch_size)
    block_ids = np.ones(len(coords), dtype=np.int32)
    faces = np.asarray(getattr(mesh, "faces", []))
    return MeshVoxelSample(
        source_path=path,
        source_format=path.suffix.lower().lstrip(".") or "mesh",
        shape=[args.patch_size, args.patch_size, args.patch_size],
        coords=coords,
        block_ids=block_ids,
        palette=PALETTE[:],
        mesh_vertices=int(len(getattr(mesh, "vertices", []))),
        mesh_faces=int(len(faces)) if faces.ndim >= 1 else 0,
        original_extents=original_extents,
    )


def save_sample(output_dir: Path, sid: str, sample: MeshVoxelSample, compress: bool) -> str:
    subdir = output_dir / "samples" / sid[:2]
    subdir.mkdir(parents=True, exist_ok=True)
    rel_path = Path("samples") / sid[:2] / f"{sid}.npz"
    arrays = {
        "shape": np.asarray(sample.shape, dtype=np.int32),
        "coords": sample.coords.astype(np.int32, copy=False),
        "block_ids": sample.block_ids.astype(np.int32, copy=False),
        "palette": np.asarray(sample.palette, dtype=str),
    }
    if compress:
        np.savez_compressed(output_dir / rel_path, **arrays)
    else:
        np.savez(output_dir / rel_path, **arrays)
    return rel_path.as_posix()


def mesh_metrics(sample: MeshVoxelSample, connectivity_limit: int) -> dict[str, Any]:
    shape = [int(v) for v in sample.shape]
    volume = int(math.prod(shape))
    non_air = int(len(sample.coords))
    metrics: dict[str, Any] = {
        "shape": shape,
        "volume": volume,
        "non_air": non_air,
        "air_ratio": 1.0 - (non_air / float(volume)) if volume else 1.0,
        "palette_size": len(sample.palette),
        "used_palette_size": int(len(set(sample.block_ids.tolist()))) if non_air else 0,
        "block_entropy": block_entropy(sample.block_ids),
        "block_category_ratios": block_category_ratios(sample.palette, sample.block_ids),
        "occupancy_hash": occupancy_hash(sample.coords, shape),
        "block_hash": block_hash(sample.coords, sample.block_ids, shape, sample.palette),
        "mesh_vertices": sample.mesh_vertices,
        "mesh_faces": sample.mesh_faces,
        "original_extents": sample.original_extents,
    }
    flags: list[str] = []
    if non_air:
        bbox = bbox_dims(sample.coords)
        bbox_volume = int(bbox[0] * bbox[1] * bbox[2])
        bbox_fill = non_air / float(max(1, bbox_volume))
        component = max_component_ratio(sample.coords, shape, connectivity_limit)
        metrics.update(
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
    metrics["quality_flags"] = sorted(set(flags))
    metrics["quality_score"] = max(0, 100 - 20 * len(set(flags)))
    return metrics


def accept_sample(sample: MeshVoxelSample, args: argparse.Namespace) -> tuple[bool, str]:
    non_air = int(len(sample.coords))
    if non_air < args.min_voxels:
        return False, "too_few_voxels"
    if non_air > args.max_voxels:
        return False, "too_many_voxels"
    bbox = bbox_dims(sample.coords)
    if min(bbox) < args.min_bbox_dim:
        return False, "bbox_too_thin"
    if max(bbox) < args.min_max_bbox_dim:
        return False, "bbox_too_small"
    bbox_fill = non_air / float(max(1, int(bbox[0] * bbox[1] * bbox[2])))
    if bbox_fill < args.min_bbox_fill:
        return False, "bbox_too_sparse"
    if bbox_fill > args.max_bbox_fill:
        return False, "bbox_too_dense"
    return True, ""


def base_manifest_row(
    sid: str,
    path: Path,
    metadata: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    title = metadata.get("name") or metadata.get("title") or path.stem
    url = metadata.get("viewerUrl") or metadata.get("viewer_url") or metadata.get("url") or metadata.get("uri")
    row: dict[str, Any] = {
        "sample_id": sid,
        "source_type": "mesh_voxelized",
        "source_dataset": args.source_name,
        "source_path": str(path),
        "source_file": path.name,
        "source_format": path.suffix.lower().lstrip(".") or "mesh",
        "title": title,
        "description": metadata.get("description"),
        "tags": metadata.get("tags"),
        "license": metadata.get("license"),
        "source_license": metadata.get("license"),
        "url": url,
        "uid": metadata.get("uid") or metadata.get("object_id"),
        "voxelization_mode": args.mode,
        "voxelization_resolution": args.patch_size,
        "voxelization_surface_samples": args.surface_samples,
        "voxelization_thickness": args.thickness,
    }
    for key in ("uri", "viewerUrl", "embedUrl", "likeCount", "viewCount", "faceCount", "vertexCount", "isDownloadable"):
        if key in metadata:
            row[key] = metadata.get(key)
    return row


def process_path(
    path: Path,
    metadata: dict[str, Any],
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[str, dict[str, Any], Counter[str]]:
    sid = stable_id(args.source_name, str(path), str(metadata.get("uid") or ""), str(path.stat().st_size if path.exists() else ""))
    row = base_manifest_row(sid, path, metadata, args)
    try:
        mesh = load_mesh(path)
        sample = voxelize_mesh(mesh, path, args)
        accepted, reason = accept_sample(sample, args)
        metrics = mesh_metrics(sample, args.connectivity_non_air_limit)
        labels = infer_mesh_labels(metadata, path, args.force_building_label)
        if not accepted:
            return "rejected", {**row, **metrics, "status": "rejected", "reject_reason": reason, "labels": labels}, Counter()
        sample_path = save_sample(output_dir, sid, sample, compress=not args.no_compress)
        block_counts = Counter({"mesh:occupied": int(len(sample.coords))})
        return "accepted", {**row, **metrics, "status": "accepted", "labels": labels, "sample_path": sample_path}, block_counts
    except Exception as exc:
        return (
            "rejected",
            {
                **row,
                "status": "rejected",
                "reject_reason": "mesh_load_or_voxelize_error",
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            },
            Counter(),
        )


def write_reports(
    output_dir: Path,
    counters: Counter[str],
    label_counts: Counter[str],
    format_counts: Counter[str],
    reject_counts: Counter[str],
    top_blocks: Counter[str],
    args: argparse.Namespace,
) -> None:
    reports = output_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": args.source_name,
        "source_type": "mesh_voxelized",
        "counts": dict(counters),
        "labels": dict(label_counts),
        "source_formats": dict(format_counts),
        "reject_reasons": dict(reject_counts),
        "config": {
            "patch_size": args.patch_size,
            "mode": args.mode,
            "surface_samples": args.surface_samples,
            "thickness": args.thickness,
            "min_voxels": args.min_voxels,
            "max_voxels": args.max_voxels,
            "min_bbox_dim": args.min_bbox_dim,
            "min_max_bbox_dim": args.min_max_bbox_dim,
            "min_bbox_fill": args.min_bbox_fill,
            "max_bbox_fill": args.max_bbox_fill,
        },
    }
    (reports / "summary.json").write_text(json_dumps(summary) + "\n", encoding="utf-8")
    top = [{"block": key, "count": value} for key, value in top_blocks.most_common(250)]
    (reports / "top_blocks.json").write_text(json_dumps({"top_blocks": top}) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Voxelize generic 3D mesh files into canonical Minecraft-like sparse samples.")
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--metadata-jsonl", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--mode", choices=["surface", "shell", "solid"], default="shell")
    parser.add_argument("--surface-samples", type=int, default=160_000)
    parser.add_argument("--thickness", type=int, default=1)
    parser.add_argument("--margin", type=float, default=2.0)
    parser.add_argument("--suffix", action="append", default=[], help="Mesh suffix to include. May be repeated.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--target-accepted", type=int, default=0)
    parser.add_argument("--min-voxels", type=int, default=512)
    parser.add_argument("--max-voxels", type=int, default=180_000)
    parser.add_argument("--min-bbox-dim", type=int, default=5)
    parser.add_argument("--min-max-bbox-dim", type=int, default=12)
    parser.add_argument("--min-bbox-fill", type=float, default=0.004)
    parser.add_argument("--max-bbox-fill", type=float, default=0.82)
    parser.add_argument("--connectivity-non-air-limit", type=int, default=220_000)
    parser.add_argument("--force-building-label", action="store_true")
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    suffixes = {s.lower() if s.startswith(".") else f".{s.lower()}" for s in args.suffix} or SUPPORTED_SUFFIXES
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_rows, metadata_by_key = load_metadata(args.metadata_jsonl)

    counters: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    format_counts: Counter[str] = Counter()
    reject_counts: Counter[str] = Counter()
    top_blocks: Counter[str] = Counter()

    with open(args.output_dir / "manifest.jsonl", "w", encoding="utf-8") as manifest, open(
        args.output_dir / "rejected.jsonl", "w", encoding="utf-8"
    ) as rejected:
        for path in candidate_paths(args.input_dir.expanduser(), metadata_rows, suffixes):
            if args.limit and counters["processed"] >= args.limit:
                break
            metadata = metadata_for_path(path, metadata_by_key)
            status, row, block_counter = process_path(path, metadata, args, args.output_dir)
            counters["processed"] += 1
            counters[status] += 1
            if status == "accepted":
                manifest.write(json_dumps(row) + "\n")
                for label in row.get("labels", []):
                    label_counts[label] += 1
                format_counts[row.get("source_format", "unknown")] += 1
                top_blocks.update(block_counter)
            else:
                rejected.write(json_dumps(row) + "\n")
                reject_counts[row.get("reject_reason", "unknown")] += 1
            if args.progress_every and counters["processed"] % args.progress_every == 0:
                print(json_dumps({"processed": counters["processed"], "accepted": counters["accepted"], "rejected": counters["rejected"]}), flush=True)
            if args.target_accepted and counters["accepted"] >= args.target_accepted:
                break

    write_reports(args.output_dir, counters, label_counts, format_counts, reject_counts, top_blocks, args)
    print(json_dumps({"output_dir": str(args.output_dir), "counts": dict(counters)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
