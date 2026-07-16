from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import tempfile
from collections import Counter, defaultdict
from hashlib import sha1
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def dump_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def stable_int(*parts: str) -> int:
    h = sha1()
    for part in parts:
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\0")
    return int.from_bytes(h.digest()[:8], "big")


def split_for_hash(block_hash: str, train: float, val: float) -> str:
    frac = stable_int(block_hash) / float(2**64 - 1)
    if frac < train:
        return "train"
    if frac < train + val:
        return "val"
    return "test"


def label_filter(row: Dict[str, Any], include_labels: set[str], exclude_labels: set[str]) -> bool:
    labels = set(row.get("labels", []))
    if include_labels and not (labels & include_labels):
        return False
    if exclude_labels and (labels & exclude_labels):
        return False
    return True


def row_list_filter(row: Dict[str, Any], key: str, allowed: set[str]) -> bool:
    if not allowed:
        return True
    value = row.get(key)
    if isinstance(value, list):
        values = {str(item) for item in value}
    elif value is None:
        values = set()
    else:
        values = {str(value)}
    return bool(values & allowed)


def load_sample(dataset_dir: Path, sample_path: str):
    arrays = np.load(dataset_dir / sample_path, allow_pickle=False)
    shape = arrays["shape"].astype(np.int32)
    coords = arrays["coords"].astype(np.int32)
    block_ids = arrays["block_ids"].astype(np.int32)
    palette = [str(x) for x in arrays["palette"].tolist()]
    return shape, coords, block_ids, palette


def bbox(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return coords.min(axis=0), coords.max(axis=0)


def center_crop_origin(mins: np.ndarray, maxs: np.ndarray, patch_size: int, shape: np.ndarray) -> np.ndarray:
    center = (mins + maxs) // 2
    origin = center - patch_size // 2
    max_origin = np.maximum(shape - patch_size, 0)
    return np.minimum(np.maximum(origin, 0), max_origin).astype(np.int32)


def clamp_origin(origin: np.ndarray, patch_size: int, shape: np.ndarray) -> np.ndarray:
    max_origin = np.maximum(shape - patch_size, 0)
    return np.minimum(np.maximum(origin, 0), max_origin).astype(np.int32)


def crop_patch(
    coords: np.ndarray,
    block_ids: np.ndarray,
    origin: np.ndarray,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    upper = origin + patch_size
    mask = (
        (coords[:, 0] >= origin[0])
        & (coords[:, 0] < upper[0])
        & (coords[:, 1] >= origin[1])
        & (coords[:, 1] < upper[1])
        & (coords[:, 2] >= origin[2])
        & (coords[:, 2] < upper[2])
    )
    local = coords[mask] - origin
    return local.astype(np.int16), block_ids[mask].astype(np.int32)


def axis_origin_candidates(min_v: int, max_v: int, patch_size: int, shape_v: int) -> list[int]:
    dim = max_v - min_v + 1
    if dim <= patch_size:
        raw = [((min_v + max_v) // 2) - patch_size // 2]
    else:
        raw = [min_v, ((min_v + max_v + 1) - patch_size) // 2, max_v - patch_size + 1]
    max_origin = max(int(shape_v) - patch_size, 0)
    out: list[int] = []
    for value in raw:
        clamped = min(max(int(value), 0), max_origin)
        if clamped not in out:
            out.append(clamped)
    return out


def max_axis_slice_ratio(local_coords: np.ndarray) -> float:
    if len(local_coords) == 0:
        return 0.0
    ratios = []
    for axis in range(3):
        _, counts = np.unique(local_coords[:, axis], return_counts=True)
        ratios.append(int(counts.max()) / float(len(local_coords)))
    return float(max(ratios))


def local_crop_score(local_coords: np.ndarray) -> float:
    if len(local_coords) == 0:
        return -1.0
    mins = local_coords.min(axis=0)
    maxs = local_coords.max(axis=0)
    dims = (maxs - mins + 1).astype(np.int32)
    horizontal_min = int(min(dims[0], dims[2]))
    horizontal_max = int(max(dims[0], dims[2]))
    height = int(dims[1])
    score = float(len(local_coords)) + horizontal_min * 80.0 + height * 25.0
    score -= max_axis_slice_ratio(local_coords) * float(len(local_coords)) * 0.35
    if horizontal_min <= 3 and horizontal_max >= 20:
        score -= 20000.0
    if int(mins[1]) <= 2:
        score += 2000.0
    return score


def sample_body_grid_patch_origins(
    shape: np.ndarray,
    coords: np.ndarray,
    patch_size: int,
    patches_per_large: int,
    min_fill: float,
) -> list[tuple[str, np.ndarray]]:
    mins, maxs = bbox(coords)
    bbox_dims = maxs - mins + 1
    center = center_crop_origin(mins, maxs, patch_size, shape)
    y_raw: list[int]
    if int(bbox_dims[1]) <= patch_size:
        y_raw = [int(mins[1]), int(center[1])]
    else:
        y_raw = [int(mins[1]), int(center[1]), int(maxs[1] - patch_size + 1)]
    y_positions = []
    for y in y_raw:
        clamped = int(clamp_origin(np.asarray([0, y, 0], dtype=np.int32), patch_size, shape)[1])
        if clamped not in y_positions:
            y_positions.append(clamped)

    x_positions = axis_origin_candidates(int(mins[0]), int(maxs[0]), patch_size, int(shape[0]))
    z_positions = axis_origin_candidates(int(mins[2]), int(maxs[2]), patch_size, int(shape[2]))
    candidates: list[tuple[str, np.ndarray]] = []

    priority = [
        ("body_center_floor", np.asarray([center[0], y_positions[0], center[2]], dtype=np.int32)),
        ("body_center", center),
    ]
    for name, origin in priority:
        candidates.append((name, clamp_origin(origin, patch_size, shape)))

    for y in y_positions:
        for x in x_positions:
            for z in z_positions:
                origin = clamp_origin(np.asarray([x, y, z], dtype=np.int32), patch_size, shape)
                candidates.append(("body_grid", origin))

    seen: set[tuple[int, int, int]] = set()
    scored: list[tuple[float, str, np.ndarray]] = []
    min_non_air = max(1, int(patch_size**3 * min_fill))
    for name, origin in candidates:
        key = tuple(int(v) for v in origin.tolist())
        if key in seen:
            continue
        seen.add(key)
        local, _ = crop_patch(coords, np.zeros(len(coords), dtype=np.int32), origin, patch_size)
        if len(local) < min_non_air:
            continue
        scored.append((local_crop_score(local.astype(np.int32, copy=False)), name, origin))

    scored.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[str, np.ndarray]] = []
    for idx, (_, name, origin) in enumerate(scored[: max(1, patches_per_large)]):
        suffix = "" if idx == 0 and name.startswith("body_center") else f"_{idx}"
        selected.append((f"{name}{suffix}", origin))
    if not selected:
        selected.append(("bbox_center", center))
    return selected


def sample_patch_origins(
    row: Dict[str, Any],
    shape: np.ndarray,
    coords: np.ndarray,
    patch_size: int,
    patches_per_large: int,
    min_fill: float,
    seed: int,
    large_crop_strategy: str,
) -> list[tuple[str, np.ndarray]]:
    if len(coords) == 0:
        return []
    mins, maxs = bbox(coords)
    bbox_dims = maxs - mins + 1
    rng = random.Random(stable_int(str(seed), row["sample_id"]))
    origins: list[tuple[str, np.ndarray]] = []
    if np.all(bbox_dims <= patch_size) and np.all(shape <= patch_size):
        origins.append(("whole_padded", np.zeros(3, dtype=np.int32)))
        return origins
    if np.all(bbox_dims <= patch_size):
        origins.append(("bbox_center", center_crop_origin(mins, maxs, patch_size, shape)))
        return origins

    if large_crop_strategy == "body_grid":
        return sample_body_grid_patch_origins(shape, coords, patch_size, patches_per_large, min_fill)

    origins.append(("bbox_center", center_crop_origin(mins, maxs, patch_size, shape)))
    max_origin = np.maximum(shape - patch_size, 0).astype(np.int32)
    non_air_target = max(1, int(patch_size**3 * min_fill))
    attempts = max(24, patches_per_large * 18)
    seen = {tuple(origins[0][1].tolist())}
    accepted = 1
    if len(coords) == 0:
        return origins
    for attempt in range(attempts):
        if accepted >= patches_per_large:
            break
        anchor = coords[rng.randrange(len(coords))]
        jitter = np.asarray(
            [
                rng.randint(-patch_size // 2, patch_size // 2),
                rng.randint(-patch_size // 2, patch_size // 2),
                rng.randint(-patch_size // 2, patch_size // 2),
            ],
            dtype=np.int32,
        )
        origin = anchor + jitter - patch_size // 2
        origin = np.minimum(np.maximum(origin, 0), max_origin).astype(np.int32)
        key = tuple(origin.tolist())
        if key in seen:
            continue
        local, _ = crop_patch(coords, np.zeros(len(coords), dtype=np.int32), origin, patch_size)
        if len(local) < non_air_target:
            continue
        seen.add(key)
        origins.append((f"sampled_{accepted}", origin))
        accepted += 1
    return origins


def patch_hash(local_coords: np.ndarray, local_block_ids: np.ndarray, global_ids: np.ndarray, patch_size: int) -> str:
    order = np.lexsort((local_coords[:, 2], local_coords[:, 1], local_coords[:, 0]))
    h = sha1()
    h.update(np.asarray([patch_size, patch_size, patch_size], dtype=np.int16).tobytes())
    h.update(local_coords[order].astype(np.int16).tobytes())
    h.update(global_ids[order].astype(np.int32).tobytes())
    return h.hexdigest()


def patch_occupancy_hash(local_coords: np.ndarray, patch_size: int) -> str:
    order = np.lexsort((local_coords[:, 2], local_coords[:, 1], local_coords[:, 0]))
    h = sha1()
    h.update(np.asarray([patch_size, patch_size, patch_size], dtype=np.int16).tobytes())
    h.update(local_coords[order].astype(np.int16).tobytes())
    return h.hexdigest()


def worker_init(dataset_dir: str, global_palette: dict[str, int], args_dict: dict[str, Any]) -> None:
    global DATASET_DIR, GLOBAL_PALETTE, WORKER_ARGS
    DATASET_DIR = Path(dataset_dir)
    GLOBAL_PALETTE = global_palette
    WORKER_ARGS = args_dict


def process_row(row: Dict[str, Any]) -> tuple[list[Dict[str, Any]], list[dict[str, np.ndarray]], Counter[str]]:
    patch_size = int(WORKER_ARGS["patch_size"])
    min_patch_non_air = int(WORKER_ARGS["min_patch_non_air"])
    max_patch_non_air = int(WORKER_ARGS["max_patch_non_air"])
    patches_per_large = int(WORKER_ARGS["patches_per_large"])
    min_fill = float(WORKER_ARGS["min_fill"])
    seed = int(WORKER_ARGS["seed"])
    large_crop_strategy = str(WORKER_ARGS["large_crop_strategy"])
    shape, coords, block_ids, palette = load_sample(DATASET_DIR, row["sample_path"])
    local_to_global = np.asarray([GLOBAL_PALETTE[p] for p in palette], dtype=np.int32)
    origins = sample_patch_origins(row, shape, coords, patch_size, patches_per_large, min_fill, seed, large_crop_strategy)
    manifest_rows: list[Dict[str, Any]] = []
    arrays: list[dict[str, np.ndarray]] = []
    reject_counts: Counter[str] = Counter()
    for crop_kind, origin in origins:
        local_coords, local_block_ids = crop_patch(coords, block_ids, origin, patch_size)
        non_air = int(len(local_coords))
        if non_air < min_patch_non_air:
            reject_counts["patch_too_sparse"] += 1
            continue
        if non_air > max_patch_non_air:
            reject_counts["patch_too_dense"] += 1
            continue
        global_ids = local_to_global[local_block_ids]
        ph = patch_hash(local_coords, local_block_ids, global_ids, patch_size)
        oh = patch_occupancy_hash(local_coords, patch_size)
        patch_id = sha1(f"{row['sample_id']}:{crop_kind}:{origin.tolist()}:{ph}".encode("utf-8")).hexdigest()[:24]
        manifest_rows.append(
            {
                "patch_id": patch_id,
                "sample_id": row["sample_id"],
                "source_sample_path": row["sample_path"],
                "source_shape": row["shape"],
                "source_non_air": row["non_air"],
                "origin": origin.astype(int).tolist(),
                "patch_size": patch_size,
                "non_air": non_air,
                "fill_ratio": non_air / float(patch_size**3),
                "labels": row.get("labels", []),
                "source_format": row.get("source_format"),
                "title": row.get("title"),
                "url": row.get("url"),
                "block_hash": ph,
                "occupancy_hash": oh,
                "crop_kind": crop_kind,
                "split_key": row.get("block_hash", ph),
            }
        )
        for key in (
            "source_dataset",
            "source_type",
            "source_path",
            "source_file",
            "source_archive",
            "source_member",
            "source_page",
            "source_url",
            "source_license",
            "license",
            "license_group",
            "project_slug",
            "project_id",
            "version_id",
            "version_number",
            "original_filename",
            "original_suffix",
            "download_size",
            "uid",
            "voxelization_mode",
            "voxelization_resolution",
            "voxelization_surface_samples",
            "voxelization_thickness",
            "voxelization_axis_order",
            "body_score",
            "body_decision",
            "body_tier",
            "body_reject_reasons",
            "body_warnings",
            "text_flags",
            "material_ratios_v2",
            "geometry_v2",
        ):
            if key in row:
                manifest_rows[-1][key] = row[key]
        arrays.append(
            {
                "patch_id": np.asarray(patch_id),
                "coords": local_coords.astype(np.int16, copy=False),
                "block_ids": global_ids.astype(np.int32, copy=False),
            }
        )
    return manifest_rows, arrays, reject_counts


def build_global_palette(rows: list[Dict[str, Any]], dataset_dir: Path, max_samples: int = 0) -> dict[str, int]:
    counter: Counter[str] = Counter()
    chosen = rows if not max_samples else rows[:max_samples]
    for idx, row in enumerate(chosen, 1):
        arrays = np.load(dataset_dir / row["sample_path"], allow_pickle=False)
        palette = [str(x) for x in arrays["palette"].tolist()]
        block_ids = arrays["block_ids"].astype(np.int32)
        for state in palette:
            counter.setdefault(state, 0)
        ids, counts = np.unique(block_ids, return_counts=True)
        for block_id, count in zip(ids.tolist(), counts.tolist()):
            if 0 <= block_id < len(palette):
                counter[palette[block_id]] += int(count)
    states = ["minecraft:air"]
    for state, _ in counter.most_common():
        if state != "minecraft:air":
            states.append(state)
    return {state: idx for idx, state in enumerate(states)}


def write_shard(path: Path, rows: list[Dict[str, Any]], arrays: list[dict[str, np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    patch_ids = []
    non_air = []
    for i, (row, arr) in enumerate(zip(rows, arrays)):
        patch_ids.append(row["patch_id"])
        non_air.append(row["non_air"])
        payload[f"coords_{i}"] = arr["coords"]
        payload[f"block_ids_{i}"] = arr["block_ids"]
    payload["patch_ids"] = np.asarray(patch_ids, dtype=str)
    payload["non_air"] = np.asarray(non_air, dtype=np.int32)
    np.savez_compressed(path, **payload)


def write_split_shards(
    output_dir: Path,
    split: str,
    rows: list[Dict[str, Any]],
    arrays: list[dict[str, np.ndarray]],
    shard_size: int,
) -> list[dict[str, Any]]:
    shard_rows = []
    split_dir = output_dir / "shards" / split
    for shard_index, start in enumerate(range(0, len(rows), shard_size)):
        end = min(start + shard_size, len(rows))
        shard_name = f"{split}_{shard_index:05d}.npz"
        write_shard(split_dir / shard_name, rows[start:end], arrays[start:end])
        shard_rows.append(
            {
                "split": split,
                "shard": f"shards/{split}/{shard_name}",
                "patches": end - start,
                "start": start,
                "end": end,
            }
        )
    return shard_rows


class StreamingShardWriter:
    def __init__(self, output_dir: Path, shard_size: int):
        self.output_dir = output_dir
        self.shard_size = shard_size
        self.rows: dict[str, list[Dict[str, Any]]] = defaultdict(list)
        self.arrays: dict[str, list[dict[str, np.ndarray]]] = defaultdict(list)
        self.indices: Counter[str] = Counter()
        self.counts: Counter[str] = Counter()
        self.shard_manifest: list[dict[str, Any]] = []

    def add(self, row: Dict[str, Any], arr: dict[str, np.ndarray]) -> None:
        split = row["split"]
        self.rows[split].append(row)
        self.arrays[split].append(arr)
        if len(self.rows[split]) >= self.shard_size:
            self.flush(split)

    def flush(self, split: str) -> None:
        rows = self.rows[split]
        arrays = self.arrays[split]
        if not rows:
            return
        shard_index = self.indices[split]
        shard_name = f"{split}_{shard_index:05d}.npz"
        rel = f"shards/{split}/{shard_name}"
        start = self.counts[split]
        end = start + len(rows)
        write_shard(self.output_dir / rel, rows, arrays)
        self.shard_manifest.append(
            {
                "split": split,
                "shard": rel,
                "patches": len(rows),
                "start": start,
                "end": end,
            }
        )
        self.indices[split] += 1
        self.counts[split] = end
        self.rows[split] = []
        self.arrays[split] = []

    def close(self) -> None:
        for split in ("train", "val", "test"):
            self.flush(split)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export fixed-size Minecraft voxel patch shards from canonical samples.")
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        help="Optional manifest JSONL to export from. Defaults to DATASET_DIR/manifest.jsonl.",
    )
    parser.add_argument("--patch-size", type=int, required=True)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--include-label", action="append", default=[])
    parser.add_argument("--exclude-label", action="append", default=[])
    parser.add_argument("--include-body-decision", action="append", default=[])
    parser.add_argument("--include-body-tier", action="append", default=[])
    parser.add_argument("--min-body-score", type=float, default=0.0)
    parser.add_argument("--max-body-score", type=float, default=100.0)
    parser.add_argument("--min-source-non-air", type=int, default=64)
    parser.add_argument("--max-source-max-dim", type=int, default=512)
    parser.add_argument("--exclude-flat-art", action="store_true")
    parser.add_argument("--dedupe", choices=["none", "occupancy", "block"], default="block")
    parser.add_argument("--patches-per-large", type=int, default=4)
    parser.add_argument("--large-crop-strategy", choices=["legacy", "body_grid"], default="legacy")
    parser.add_argument("--min-fill", type=float, default=0.002)
    parser.add_argument("--min-patch-non-air", type=int, default=64)
    parser.add_argument("--max-patch-non-air", type=int, default=2_000_000)
    parser.add_argument("--shard-size", type=int, default=1024)
    parser.add_argument("--train-ratio", type=float, default=0.90)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--palette-max-samples", type=int, default=0)
    args = parser.parse_args(argv)

    include_labels = set(args.include_label)
    exclude_labels = set(args.exclude_label)
    include_body_decisions = set(args.include_body_decision)
    include_body_tiers = set(args.include_body_tier)
    if args.exclude_flat_art:
        exclude_labels.update({"flat_art_or_map", "pixel_art"})

    source_manifest = args.source_manifest or (args.dataset_dir / "manifest.jsonl")
    rows = list(read_jsonl(source_manifest))
    random.Random(args.seed).shuffle(rows)
    selected = []
    source_rejects = Counter()
    seen_source = set()
    for row in rows:
        if args.limit and len(selected) >= args.limit:
            break
        if int(row.get("non_air", 0)) < args.min_source_non_air:
            source_rejects["source_too_sparse"] += 1
            continue
        if max(row.get("shape", [0])) > args.max_source_max_dim:
            source_rejects["source_max_dim_exceeded"] += 1
            continue
        if not label_filter(row, include_labels, exclude_labels):
            source_rejects["label_filter"] += 1
            continue
        if not row_list_filter(row, "body_decision", include_body_decisions):
            source_rejects["body_decision_filter"] += 1
            continue
        if not row_list_filter(row, "body_tier", include_body_tiers):
            source_rejects["body_tier_filter"] += 1
            continue
        body_score = float(row.get("body_score", 0.0))
        if body_score < float(args.min_body_score) or body_score > float(args.max_body_score):
            source_rejects["body_score_filter"] += 1
            continue
        dedupe_key = row.get("block_hash") if args.dedupe == "block" else row.get("occupancy_hash")
        if args.dedupe != "none" and dedupe_key in seen_source:
            source_rejects["source_duplicate"] += 1
            continue
        if args.dedupe != "none":
            seen_source.add(dedupe_key)
        selected.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = args.output_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    global_palette = build_global_palette(selected, args.dataset_dir, max_samples=args.palette_max_samples)
    (args.output_dir / "global_palette.json").write_text(
        json.dumps({"palette": global_palette, "size": len(global_palette)}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    args_dict = vars(args).copy()
    worker_count = max(1, int(args.workers))
    patch_rejects: Counter[str] = Counter()
    patches_before_dedupe = 0
    duplicate_patches = 0
    seen_patches = set()
    writer = StreamingShardWriter(args.output_dir, args.shard_size)
    patch_manifest_path = args.output_dir / "patch_manifest.jsonl"

    def accept_result(rows_out: list[Dict[str, Any]], arrays_out: list[dict[str, np.ndarray]]) -> None:
        nonlocal patches_before_dedupe, duplicate_patches
        with open(patch_manifest_path, "a", encoding="utf-8") as manifest_fh:
            for row, arr in zip(rows_out, arrays_out):
                patches_before_dedupe += 1
                key = row["block_hash"] if args.dedupe == "block" else row["occupancy_hash"]
                if args.dedupe != "none" and key in seen_patches:
                    duplicate_patches += 1
                    continue
                if args.dedupe != "none":
                    seen_patches.add(key)
                split = split_for_hash(str(row["split_key"]), args.train_ratio, args.val_ratio)
                row["split"] = split
                manifest_fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                writer.add(row, arr)

    if patch_manifest_path.exists():
        patch_manifest_path.unlink()
    if worker_count == 1:
        worker_init(str(args.dataset_dir), global_palette, args_dict)
        iterator = map(process_row, selected)
        for idx, (rows_out, arrays_out, rejects) in enumerate(iterator, 1):
            patch_rejects.update(rejects)
            accept_result(rows_out, arrays_out)
            if idx % 1000 == 0:
                print(f"sources={idx} patches={sum(writer.counts.values()) + sum(len(v) for v in writer.rows.values())}", flush=True)
    else:
        with mp.Pool(
            processes=worker_count,
            initializer=worker_init,
            initargs=(str(args.dataset_dir), global_palette, args_dict),
        ) as pool:
            for idx, (rows_out, arrays_out, rejects) in enumerate(pool.imap_unordered(process_row, selected, chunksize=16), 1):
                patch_rejects.update(rejects)
                accept_result(rows_out, arrays_out)
                if idx % 1000 == 0:
                    print(f"sources={idx} patches={sum(writer.counts.values()) + sum(len(v) for v in writer.rows.values())}", flush=True)

    writer.close()
    dump_jsonl(args.output_dir / "shard_manifest.jsonl", writer.shard_manifest)
    split_counts = {split: int(writer.counts[split]) for split in ("train", "val", "test")}
    final_patch_count = sum(split_counts.values())
    summary = {
        "patch_size": args.patch_size,
        "workers": worker_count,
        "source_total": len(rows),
        "source_manifest": str(source_manifest),
        "source_selected": len(selected),
        "source_rejects": dict(source_rejects),
        "patches_before_dedupe": patches_before_dedupe,
        "patches": final_patch_count,
        "patch_rejects": dict(patch_rejects),
        "duplicate_patches": duplicate_patches,
        "global_palette_size": len(global_palette),
        "splits": split_counts,
        "shards": len(writer.shard_manifest),
        "config": {
            "include_label": sorted(include_labels),
            "exclude_label": sorted(exclude_labels),
            "include_body_decision": sorted(include_body_decisions),
            "include_body_tier": sorted(include_body_tiers),
            "min_body_score": args.min_body_score,
            "max_body_score": args.max_body_score,
            "min_source_non_air": args.min_source_non_air,
            "max_source_max_dim": args.max_source_max_dim,
            "patches_per_large": args.patches_per_large,
            "large_crop_strategy": args.large_crop_strategy,
            "min_fill": args.min_fill,
            "min_patch_non_air": args.min_patch_non_air,
            "max_patch_non_air": args.max_patch_non_air,
            "dedupe": args.dedupe,
        },
    }
    (reports / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
