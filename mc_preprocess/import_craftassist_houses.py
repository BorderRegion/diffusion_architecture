from __future__ import annotations

import argparse
import io
import json
import math
import pickle
import tarfile
from collections import Counter
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from .quality import block_entropy, block_hash, bbox_dims, max_component_ratio, occupancy_hash
from .schematic import LEGACY_ID_TO_NAME


CRAFTASSIST_URL = "https://craftassist.s3-us-west-2.amazonaws.com/pubr/house_data.tar.gz"
AIR_STATES = {"minecraft:air", "legacy:0", "legacy:0:0"}


@dataclass
class SparseHouse:
    source_member: str
    source_index: int
    shape: list[int]
    coords: np.ndarray
    block_ids: np.ndarray
    palette: list[str]
    title: str = ""


def json_dumps(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def stable_id(*parts: str) -> str:
    h = sha1()
    for part in parts:
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()[:24]


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def legacy_state(block_id: int, data: int | None = None) -> str:
    base = LEGACY_ID_TO_NAME.get(int(block_id), f"legacy:{int(block_id)}")
    if data is None or int(data) == 0:
        return base
    return f"{base}[legacy_data={int(data)}]"


def canonicalize_palette(states: Sequence[str]) -> tuple[list[str], dict[str, int]]:
    palette: list[str] = []
    index: dict[str, int] = {}
    for state in states:
        if state in index:
            continue
        index[state] = len(palette)
        palette.append(state)
    return palette, index


def convert_raw_coords(raw_coords: np.ndarray, axis_order: str, shape: Sequence[int]) -> tuple[np.ndarray, list[int]]:
    raw_coords = raw_coords.astype(np.int32, copy=False)
    if raw_coords.size == 0:
        return raw_coords.reshape(0, 3), [int(shape[0]), int(shape[1]), int(shape[2])]

    if axis_order == "auto":
        mins = raw_coords.min(axis=0)
        maxs = raw_coords.max(axis=0)
        dims = (maxs - mins + 1).astype(np.int32)
        vertical = int(np.argmin(dims))
        horizontal = [axis for axis in range(3) if axis != vertical]
        order = [horizontal[0], vertical, horizontal[1]]
    else:
        axis_lookup = {"x": 0, "y": 1, "z": 2}
        order = [axis_lookup[ch] for ch in axis_order]

    coords = np.stack([raw_coords[:, order[0]], raw_coords[:, order[1]], raw_coords[:, order[2]]], axis=1)
    out_shape = [int(shape[order[0]]), int(shape[order[1]]), int(shape[order[2]])]
    return coords.astype(np.int32, copy=False), out_shape


def dense_to_house(array: np.ndarray, source_member: str, source_index: int, axis_order: str) -> SparseHouse | None:
    arr = np.asarray(array)
    if arr.ndim == 4 and arr.shape[-1] > 4 and arr.dtype.kind in {"b", "i", "u", "f"}:
        arr = np.argmax(arr, axis=-1).astype(np.int32)

    if arr.ndim == 4 and arr.shape[-1] >= 2:
        block_raw = arr[..., 0]
        data_raw = arr[..., 1]
        mask = block_raw != 0
        raw_coords = np.argwhere(mask)
        if len(raw_coords) == 0:
            return None
        block_values = block_raw[mask].astype(np.int32, copy=False)
        data_values = data_raw[mask].astype(np.int32, copy=False)
        states = [legacy_state(int(b), int(d)) for b, d in zip(block_values.tolist(), data_values.tolist())]
        palette, index = canonicalize_palette(states)
        block_ids = np.asarray([index[state] for state in states], dtype=np.int32)
        coords, shape = convert_raw_coords(raw_coords, axis_order, arr.shape[:3])
        return SparseHouse(source_member, source_index, shape, coords, block_ids, palette)

    if arr.ndim == 3 and arr.dtype.kind in {"b", "i", "u", "f"}:
        values = arr.astype(np.int64, copy=False)
        mask = values != 0
        raw_coords = np.argwhere(mask)
        if len(raw_coords) == 0:
            return None
        raw_values = values[mask].astype(np.int64, copy=False)
        states = [legacy_state(int(value)) for value in raw_values.tolist()]
        palette, index = canonicalize_palette(states)
        block_ids = np.asarray([index[state] for state in states], dtype=np.int32)
        coords, shape = convert_raw_coords(raw_coords, axis_order, arr.shape)
        return SparseHouse(source_member, source_index, shape, coords, block_ids, palette)

    return None


def parse_coord_key(key: Any) -> tuple[int, int, int] | None:
    if isinstance(key, str):
        cleaned = key.replace("(", "").replace(")", "").replace("[", "").replace("]", "")
        parts = [part.strip() for part in cleaned.replace(",", " ").split()]
        if len(parts) >= 3 and all(part.lstrip("-").isdigit() for part in parts[:3]):
            return int(parts[0]), int(parts[1]), int(parts[2])
        return None
    if isinstance(key, (tuple, list, np.ndarray)) and len(key) >= 3:
        try:
            return int(key[0]), int(key[1]), int(key[2])
        except Exception:
            return None
    return None


def state_from_value(value: Any) -> str:
    if isinstance(value, str):
        return value if value.startswith("minecraft:") else f"minecraft:{value}"
    if isinstance(value, dict):
        if isinstance(value.get("Name"), str):
            return str(value["Name"])
        if isinstance(value.get("name"), str):
            return str(value["name"])
        block = value.get("id", value.get("block_id", value.get("block")))
        data = value.get("data", value.get("meta", value.get("metadata")))
        if block is not None:
            return legacy_state(int(block), None if data is None else int(data))
    if isinstance(value, (tuple, list, np.ndarray)):
        if len(value) >= 2 and all(isinstance(value[i], (int, np.integer)) for i in (0, 1)):
            return legacy_state(int(value[0]), int(value[1]))
        if len(value) >= 1 and isinstance(value[0], (int, np.integer)):
            return legacy_state(int(value[0]))
        if len(value) >= 1 and isinstance(value[0], str):
            return str(value[0])
    if isinstance(value, (int, np.integer)):
        return legacy_state(int(value))
    return f"craftassist:unknown:{type(value).__name__}"


def coord_dict_to_house(mapping: dict[Any, Any], source_member: str, source_index: int, axis_order: str) -> SparseHouse | None:
    raw_coords: list[tuple[int, int, int]] = []
    states: list[str] = []
    for key, value in mapping.items():
        coord = parse_coord_key(key)
        if coord is None:
            continue
        state = state_from_value(value)
        if state in AIR_STATES or state.endswith(":air"):
            continue
        raw_coords.append(coord)
        states.append(state)
    if not raw_coords:
        return None
    raw = np.asarray(raw_coords, dtype=np.int32)
    mins = raw.min(axis=0)
    shifted = raw - mins
    raw_shape = (shifted.max(axis=0) + 1).astype(np.int32).tolist()
    coords, shape = convert_raw_coords(shifted, axis_order, raw_shape)
    palette, index = canonicalize_palette(states)
    block_ids = np.asarray([index[state] for state in states], dtype=np.int32)
    return SparseHouse(source_member, source_index, shape, coords, block_ids, palette)


def canonical_from_dict(obj: dict[str, Any], source_member: str, source_index: int, axis_order: str) -> SparseHouse | None:
    if {"coords", "block_ids", "palette", "shape"} <= set(obj):
        coords = np.asarray(obj["coords"], dtype=np.int32)
        block_ids = np.asarray(obj["block_ids"], dtype=np.int32)
        palette = [str(x) for x in obj["palette"]]
        shape = [int(x) for x in obj["shape"]]
        return SparseHouse(source_member, source_index, shape, coords, block_ids, palette, str(obj.get("title") or ""))

    for key in ("schematic", "blocks", "voxels", "house", "data"):
        if key not in obj:
            continue
        value = obj[key]
        if isinstance(value, dict):
            house = coord_dict_to_house(value, source_member, source_index, axis_order)
        else:
            house = dense_to_house(np.asarray(value), source_member, source_index, axis_order)
        if house is not None:
            title = obj.get("title") or obj.get("name") or obj.get("id")
            if title is not None:
                house.title = str(title)
            return house

    if obj and all(parse_coord_key(key) is not None for key in list(obj.keys())[: min(20, len(obj))]):
        return coord_dict_to_house(obj, source_member, source_index, axis_order)
    return None


def iter_houses_from_object(obj: Any, source_member: str, axis_order: str) -> Iterator[SparseHouse]:
    if isinstance(obj, np.ndarray) and obj.dtype == object:
        obj = obj.tolist()

    if isinstance(obj, dict):
        direct = canonical_from_dict(obj, source_member, 0, axis_order)
        if direct is not None:
            yield direct
            return
        for idx, value in enumerate(obj.values()):
            if isinstance(value, dict):
                house = canonical_from_dict(value, source_member, idx, axis_order)
            else:
                house = dense_to_house(np.asarray(value), source_member, idx, axis_order)
            if house is not None:
                yield house
        return

    if isinstance(obj, (list, tuple)):
        for idx, value in enumerate(obj):
            if isinstance(value, dict):
                house = canonical_from_dict(value, source_member, idx, axis_order)
            else:
                house = dense_to_house(np.asarray(value), source_member, idx, axis_order)
            if house is not None:
                yield house
        return

    if isinstance(obj, np.ndarray):
        house = dense_to_house(obj, source_member, 0, axis_order)
        if house is not None:
            yield house


def iter_archive_houses(archive: Path, axis_order: str) -> Iterator[SparseHouse]:
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = member.name
            lower = name.lower()
            if not lower.endswith((".npy", ".npz", ".pkl", ".pickle", ".json")):
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            raw = fh.read()
            try:
                if lower.endswith(".npz"):
                    with np.load(io.BytesIO(raw), allow_pickle=True) as data:
                        if {"coords", "block_ids", "palette", "shape"} <= set(data.files):
                            obj: Any = {key: data[key] for key in data.files}
                            yield from iter_houses_from_object(obj, name, axis_order)
                        else:
                            for key in data.files:
                                yield from iter_houses_from_object(data[key], f"{name}:{key}", axis_order)
                elif lower.endswith(".npy"):
                    yield from iter_houses_from_object(np.load(io.BytesIO(raw), allow_pickle=True), name, axis_order)
                elif lower.endswith((".pkl", ".pickle")):
                    yield from iter_houses_from_object(pickle.loads(raw), name, axis_order)
                elif lower.endswith(".json"):
                    yield from iter_houses_from_object(json.loads(raw.decode("utf-8")), name, axis_order)
            except Exception:
                continue


def save_sample(output_dir: Path, sid: str, house: SparseHouse, compress: bool) -> str:
    subdir = output_dir / "samples" / sid[:2]
    subdir.mkdir(parents=True, exist_ok=True)
    rel_path = Path("samples") / sid[:2] / f"{sid}.npz"
    path = output_dir / rel_path
    arrays = {
        "shape": np.asarray(house.shape, dtype=np.int32),
        "coords": house.coords.astype(np.int32, copy=False),
        "block_ids": house.block_ids.astype(np.int32, copy=False),
        "palette": np.asarray(house.palette, dtype=str),
    }
    if compress:
        np.savez_compressed(path, **arrays)
    else:
        np.savez(path, **arrays)
    return rel_path.as_posix()


def material_ratios(palette: Sequence[str], block_ids: np.ndarray) -> dict[str, float]:
    groups = {
        "building": ("stairs", "slab", "door", "trapdoor", "glass", "pane", "fence", "wall", "brick", "planks"),
        "natural": ("grass", "dirt", "podzol", "water", "leaves", "log", "vine", "moss", "sand"),
        "redstone": ("redstone", "command_block", "piston", "observer", "repeater", "comparator"),
        "vegetation": ("leaves", "vine", "moss", "flower", "sapling", "grass"),
    }
    totals = {key: 0 for key in groups}
    if len(block_ids) == 0:
        return {key: 0.0 for key in groups}
    ids, counts = np.unique(block_ids, return_counts=True)
    for idx, count in zip(ids.tolist(), counts.tolist()):
        if idx < 0 or idx >= len(palette):
            continue
        state = palette[idx].lower()
        for key, words in groups.items():
            if any(word in state for word in words):
                totals[key] += int(count)
    denom = float(len(block_ids))
    return {key: value / denom for key, value in totals.items()}


def metrics_for_house(house: SparseHouse, connectivity_limit: int) -> dict[str, Any]:
    shape = [int(v) for v in house.shape]
    volume = int(math.prod(shape))
    non_air = int(len(house.coords))
    metrics: dict[str, Any] = {
        "shape": shape,
        "volume": volume,
        "non_air": non_air,
        "air_ratio": 1.0 - (non_air / float(volume)) if volume else 1.0,
        "palette_size": len(house.palette),
        "used_palette_size": int(len(set(house.block_ids.tolist()))) if non_air else 0,
        "block_entropy": block_entropy(house.block_ids),
        "block_category_ratios": material_ratios(house.palette, house.block_ids),
        "occupancy_hash": occupancy_hash(house.coords, shape),
        "block_hash": block_hash(house.coords, house.block_ids, shape, house.palette),
    }
    flags: list[str] = []
    score = 100
    if non_air:
        bbox = bbox_dims(house.coords)
        bbox_volume = int(bbox[0] * bbox[1] * bbox[2])
        bbox_fill = non_air / float(max(1, bbox_volume))
        component = max_component_ratio(house.coords, shape, connectivity_limit)
        metrics.update(
            {
                "bbox_shape": list(bbox),
                "bbox_volume": bbox_volume,
                "bbox_fill_ratio": bbox_fill,
                "max_component_ratio": component,
            }
        )
        if bbox_fill < 0.01:
            flags.append("very_low_bbox_fill")
            score -= 10
        if component is not None and component < 0.35:
            flags.append("fragmented")
            score -= 20
        if min(bbox) <= 2 and max(bbox) >= 16:
            flags.append("flat")
    else:
        flags.append("empty")
        score = 0
    metrics["quality_flags"] = sorted(set(flags))
    metrics["quality_score"] = max(0, score)
    return metrics


def should_accept(house: SparseHouse, args: argparse.Namespace) -> tuple[bool, str]:
    if len(house.coords) < args.min_non_air:
        return False, "too_few_non_air_blocks"
    if len(house.coords) > args.max_non_air:
        return False, "max_non_air_exceeded"
    if math.prod([int(v) for v in house.shape]) > args.max_volume:
        return False, "max_volume_exceeded"
    if len(house.shape) != 3 or min(int(v) for v in house.shape) <= 0:
        return False, "invalid_shape"
    if len(house.coords) != len(house.block_ids):
        return False, "coords_block_mismatch"
    return True, ""


def write_reports(output_dir: Path, counters: Counter[str], reject_counts: Counter[str]) -> None:
    reports = output_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": "craftassist_houses",
        "source_url": CRAFTASSIST_URL,
        "counts": dict(counters),
        "reject_reasons": dict(reject_counts),
    }
    (reports / "summary.json").write_text(json_dumps(summary) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import CraftAssist house_data.tar.gz into canonical sample npz files.")
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--axis-order", default="xyz", choices=["auto", "xyz", "xzy", "yxz", "yzx", "zxy", "zyx"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--min-non-air", type=int, default=40)
    parser.add_argument("--max-non-air", type=int, default=1_000_000)
    parser.add_argument("--max-volume", type=int, default=8_000_000)
    parser.add_argument("--connectivity-non-air-limit", type=int, default=200_000)
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--progress-every", type=int, default=250)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.jsonl"
    rejected_path = args.output_dir / "rejected.jsonl"
    counters: Counter[str] = Counter()
    reject_counts: Counter[str] = Counter()

    with open(manifest_path, "w", encoding="utf-8") as manifest, open(rejected_path, "w", encoding="utf-8") as rejected:
        for house in iter_archive_houses(args.archive, args.axis_order):
            counters["processed"] += 1
            ok, reason = should_accept(house, args)
            sid = stable_id("craftassist", house.source_member, str(house.source_index), str(house.coords.shape), str(house.shape))
            base = {
                "sample_id": sid,
                "source_dataset": "craftassist_houses",
                "source_format": "craftassist_house",
                "source_url": CRAFTASSIST_URL,
                "source_member": house.source_member,
                "source_index": house.source_index,
                "title": house.title or f"CraftAssist house {house.source_index}",
                "subtitle": "CraftAssist House Dataset",
                "tags": ["House", "Building", "CraftAssist"],
                "url": CRAFTASSIST_URL,
            }
            if not ok:
                counters["rejected"] += 1
                reject_counts[reason] += 1
                rejected.write(json_dumps({**base, "status": "rejected", "reject_reason": reason}) + "\n")
                continue
            metrics = metrics_for_house(house, args.connectivity_non_air_limit)
            sample_path = save_sample(args.output_dir, sid, house, compress=not args.no_compress)
            row = {
                **base,
                **metrics,
                "status": "accepted",
                "labels": ["building"],
                "sample_path": sample_path,
            }
            counters["accepted"] += 1
            manifest.write(json_dumps(row) + "\n")
            if counters["processed"] % args.progress_every == 0:
                write_reports(args.output_dir, counters, reject_counts)
                print(json_dumps({"processed": counters["processed"], "accepted": counters["accepted"]}), flush=True)
            if args.limit and counters["processed"] >= args.limit:
                break

    write_reports(args.output_dir, counters, reject_counts)
    print(json_dumps({"output_dir": str(args.output_dir), "counts": dict(counters)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
