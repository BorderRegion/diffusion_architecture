from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .export_patches import StreamingShardWriter, dump_jsonl, patch_hash, patch_occupancy_hash, read_jsonl


HORIZONTAL_DIRECTIONS = {"north", "east", "south", "west"}
LEFT_RIGHT_PROPS = {"hinge"}


@dataclass(frozen=True)
class HorizontalTransform:
    name: str
    matrix: tuple[tuple[int, int], tuple[int, int]]
    offset_x_factor: int
    offset_z_factor: int

    @property
    def determinant(self) -> int:
        (a, b), (c, d) = self.matrix
        return a * d - b * c


TRANSFORMS: dict[str, HorizontalTransform] = {
    "identity": HorizontalTransform("identity", ((1, 0), (0, 1)), 0, 0),
    "rot90": HorizontalTransform("rot90", ((0, -1), (1, 0)), 1, 0),
    "rot180": HorizontalTransform("rot180", ((-1, 0), (0, -1)), 1, 1),
    "rot270": HorizontalTransform("rot270", ((0, 1), (-1, 0)), 0, 1),
    "mirror_x": HorizontalTransform("mirror_x", ((-1, 0), (0, 1)), 1, 0),
    "mirror_z": HorizontalTransform("mirror_z", ((1, 0), (0, -1)), 0, 1),
    "transpose": HorizontalTransform("transpose", ((0, 1), (1, 0)), 0, 0),
    "anti_transpose": HorizontalTransform("anti_transpose", ((0, -1), (-1, 0)), 1, 1),
}
DEFAULT_TRANSFORMS = tuple(TRANSFORMS)


def json_dumps(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def quantiles(values: list[int], points: tuple[float, ...] = (0.0, 0.5, 0.9, 0.99, 1.0)) -> dict[str, int]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.int64)
    return {f"p{int(point * 100):02d}": int(np.quantile(arr, point, method="nearest")) for point in points}


def load_palette(export_dir: Path) -> tuple[dict[str, int], list[str]]:
    payload = json.loads((export_dir / "global_palette.json").read_text(encoding="utf-8"))
    mapping = {str(key): int(value) for key, value in payload["palette"].items()}
    inverse: list[str | None] = [None] * len(mapping)
    for state, idx in mapping.items():
        if idx < 0 or idx >= len(inverse):
            raise ValueError(f"palette id out of range for {state}: {idx}")
        inverse[idx] = state
    if any(state is None for state in inverse):
        raise ValueError("input palette ids are not contiguous")
    return mapping, [str(state) for state in inverse]


def parse_transform_names(values: list[str]) -> list[str]:
    if not values:
        return list(DEFAULT_TRANSFORMS)
    names: list[str] = []
    for value in values:
        for raw in value.split(","):
            name = raw.strip()
            if not name:
                continue
            if name not in TRANSFORMS:
                raise ValueError(f"unknown transform {name!r}; valid: {', '.join(TRANSFORMS)}")
            if name not in names:
                names.append(name)
    if "identity" not in names:
        names.insert(0, "identity")
    return names


def transform_coords(coords: np.ndarray, patch_size: int, transform: HorizontalTransform) -> np.ndarray:
    if transform.name == "identity":
        return coords.astype(np.int16, copy=True)
    coords64 = coords.astype(np.int64, copy=False)
    x = coords64[:, 0]
    y = coords64[:, 1]
    z = coords64[:, 2]
    (a, b), (c, d) = transform.matrix
    offset_x = transform.offset_x_factor * (patch_size - 1)
    offset_z = transform.offset_z_factor * (patch_size - 1)
    out = np.empty_like(coords64)
    out[:, 0] = a * x + b * z + offset_x
    out[:, 1] = y
    out[:, 2] = c * x + d * z + offset_z
    return out.astype(np.int16)


def transform_direction(direction: str, transform: HorizontalTransform) -> str:
    vectors = {
        "north": (0, -1),
        "east": (1, 0),
        "south": (0, 1),
        "west": (-1, 0),
    }
    inverse = {value: key for key, value in vectors.items()}
    dx, dz = vectors[direction]
    (a, b), (c, d) = transform.matrix
    return inverse[(a * dx + b * dz, c * dx + d * dz)]


def transform_axis(axis: str, transform: HorizontalTransform) -> str:
    if axis == "y":
        return axis
    dx, dz = (1, 0) if axis == "x" else (0, 1)
    (a, b), (c, d) = transform.matrix
    out_x = a * dx + b * dz
    out_z = c * dx + d * dz
    return "x" if out_x else "z"


def transform_rotation(value: str, transform: HorizontalTransform) -> str:
    try:
        rotation = int(value)
    except ValueError:
        return value
    if rotation < 0 or rotation > 15:
        return value
    angle = math.pi / 2.0 + rotation * (2.0 * math.pi / 16.0)
    dx = math.cos(angle)
    dz = math.sin(angle)
    (a, b), (c, d) = transform.matrix
    out_x = a * dx + b * dz
    out_z = c * dx + d * dz
    out_angle = math.atan2(out_z, out_x)
    new_rotation = round(((out_angle - math.pi / 2.0) % (2.0 * math.pi)) / (2.0 * math.pi / 16.0)) % 16
    return str(new_rotation)


def swap_left_right(value: str) -> str:
    marker = "\0LEFT\0"
    return value.replace("left", marker).replace("right", "left").replace(marker, "right")


def parse_block_state(state: str) -> tuple[str, dict[str, str] | None]:
    if "[" not in state or not state.endswith("]"):
        return state, None
    name, raw_props = state.split("[", 1)
    raw_props = raw_props[:-1]
    props: dict[str, str] = {}
    for item in raw_props.split(","):
        if not item:
            continue
        if "=" not in item:
            return state, None
        key, value = item.split("=", 1)
        props[key] = value
    return name, props


def format_block_state(name: str, props: dict[str, str] | None) -> str:
    if not props:
        return name
    joined = ",".join(f"{key}={props[key]}" for key in sorted(props))
    return f"{name}[{joined}]"


def transform_state(state: str, transform: HorizontalTransform) -> str:
    if transform.name == "identity":
        return state
    name, props = parse_block_state(state)
    if props is None:
        return state

    out: dict[str, str] = {}
    for key, value in props.items():
        new_key = transform_direction(key, transform) if key in HORIZONTAL_DIRECTIONS else key
        new_value = value
        if key in {"facing", "horizontal_facing"} and value in HORIZONTAL_DIRECTIONS:
            new_value = transform_direction(value, transform)
        elif key == "axis" and value in {"x", "y", "z"}:
            new_value = transform_axis(value, transform)
        elif key == "rotation":
            new_value = transform_rotation(value, transform)
        elif key in LEFT_RIGHT_PROPS and value in {"left", "right"} and transform.determinant < 0:
            new_value = "right" if value == "left" else "left"
        elif key == "shape" and transform.determinant < 0 and ("left" in value or "right" in value):
            new_value = swap_left_right(value)
        out[new_key] = new_value
    return format_block_state(name, out)


def transformed_block_ids(
    block_ids: np.ndarray,
    transform: HorizontalTransform,
    input_palette: list[str],
    output_palette: dict[str, int],
    state_cache: dict[tuple[int, str], int],
) -> np.ndarray:
    if transform.name == "identity":
        return block_ids.astype(np.int32, copy=True)
    out = np.empty_like(block_ids, dtype=np.int32)
    unique_ids = np.unique(block_ids)
    for raw_id in unique_ids.tolist():
        key = (int(raw_id), transform.name)
        mapped_id = state_cache.get(key)
        if mapped_id is None:
            state = input_palette[int(raw_id)]
            new_state = transform_state(state, transform)
            mapped_id = output_palette.get(new_state)
            if mapped_id is None:
                mapped_id = len(output_palette)
                output_palette[new_state] = mapped_id
            state_cache[key] = mapped_id
        out[block_ids == int(raw_id)] = mapped_id
    return out


def patch_sort_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (str(row.get("sample_id", "")), str(row.get("patch_id", "")), str(row.get("crop_kind", "")))


def source_rows_by_split(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        split = str(row.get("split"))
        if split not in grouped:
            raise ValueError(f"unexpected split in patch manifest: {split!r}")
        grouped[split].append(row)
    return grouped


def text_blob(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("title", "subtitle", "description", "source_dataset", "source_format", "url", "source_page"):
        value = row.get(key)
        if isinstance(value, str):
            parts.append(value)
    tags = row.get("tags")
    if isinstance(tags, list):
        parts.extend(str(item) for item in tags)
    elif isinstance(tags, str):
        parts.append(tags)
    return "\n".join(parts)


def filter_patch_rows(
    rows: list[dict[str, Any]],
    include_labels: set[str],
    exclude_labels: set[str],
    exclude_text_patterns: list[re.Pattern[str]],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    selected: list[dict[str, Any]] = []
    rejects: Counter[str] = Counter()
    for row in rows:
        labels = {str(label) for label in row.get("labels", [])}
        if include_labels and not (labels & include_labels):
            rejects["include_label"] += 1
            continue
        if exclude_labels and (labels & exclude_labels):
            rejects["exclude_label"] += 1
            continue
        text = text_blob(row)
        if any(pattern.search(text) for pattern in exclude_text_patterns):
            rejects["exclude_text"] += 1
            continue
        selected.append(row)
    return selected, rejects


def transformed_row(
    row: dict[str, Any],
    coords: np.ndarray,
    block_ids: np.ndarray,
    transform_name: str,
    patch_size: int,
) -> dict[str, Any]:
    block = patch_hash(coords, block_ids, block_ids, patch_size)
    occupancy = patch_occupancy_hash(coords, patch_size)
    if transform_name == "identity":
        patch_id = str(row["patch_id"])
    else:
        patch_id = sha1(f"{row['patch_id']}:{transform_name}:{block}".encode("utf-8")).hexdigest()[:24]
    out = dict(row)
    out["patch_id"] = patch_id
    out["block_hash"] = block
    out["occupancy_hash"] = occupancy
    out["non_air"] = int(len(coords))
    out["fill_ratio"] = int(len(coords)) / float(patch_size**3)
    out["augmentation"] = transform_name != "identity"
    out["augmentation_transform"] = transform_name
    out["augmentation_source_patch_id"] = row["patch_id"]
    if transform_name != "identity":
        out["crop_kind"] = f"{row.get('crop_kind', 'patch')}_{transform_name}"
    return out


def copy_optional_metadata(input_dir: Path, output_dir: Path) -> None:
    for name in ("train_vocab",):
        src = input_dir / name
        dst = output_dir / name
        if src.exists() and not dst.exists():
            shutil.copytree(src, dst)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a geometry-augmented Minecraft patch export.")
    parser.add_argument("input_export_dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--target-patches", type=int, default=10_000)
    parser.add_argument("--augment-split", action="append", default=["train"])
    parser.add_argument("--transform", action="append", default=[])
    parser.add_argument("--include-label", action="append", default=[])
    parser.add_argument("--exclude-label", action="append", default=[])
    parser.add_argument("--exclude-text-regex", action="append", default=[])
    parser.add_argument("--dedupe", choices=["none", "occupancy", "block"], default="block")
    parser.add_argument("--shard-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--copy-train-vocab", action="store_true")
    args = parser.parse_args(argv)

    input_dir = args.input_export_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    input_summary = json.loads((input_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    patch_size = int(input_summary["patch_size"])
    input_palette_map, input_palette = load_palette(input_dir)
    output_palette = dict(input_palette_map)
    state_cache: dict[tuple[int, str], int] = {}

    all_patch_rows = list(read_jsonl(input_dir / "patch_manifest.jsonl"))
    include_labels = {str(value) for value in args.include_label}
    exclude_labels = {str(value) for value in args.exclude_label}
    exclude_text_patterns = [re.compile(value, re.I) for value in args.exclude_text_regex]
    patch_rows, source_rejects = filter_patch_rows(all_patch_rows, include_labels, exclude_labels, exclude_text_patterns)
    selected_patch_ids = {str(row["patch_id"]) for row in patch_rows}
    shard_rows = list(read_jsonl(input_dir / "shard_manifest.jsonl"))
    rows_by_split = source_rows_by_split(all_patch_rows)
    transforms = parse_transform_names(args.transform)
    augment_splits = set(args.augment_split)

    writer = StreamingShardWriter(output_dir, int(args.shard_size))
    seen_hashes: set[str] = set()
    counters: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    transform_counts: Counter[str] = Counter()
    non_air_values: list[int] = []
    patch_manifest_path = output_dir / "patch_manifest.jsonl"
    if patch_manifest_path.exists():
        patch_manifest_path.unlink()

    candidates: list[tuple[tuple[int, str, str], dict[str, Any], np.ndarray, np.ndarray, str]] = []
    rng = np.random.default_rng(int(args.seed))

    for shard_row in shard_rows:
        split = str(shard_row["split"])
        start = int(shard_row["start"])
        end = int(shard_row["end"])
        rows = rows_by_split[split][start:end]
        arrays = np.load(input_dir / str(shard_row["shard"]), allow_pickle=False)
        patch_ids = [str(x) for x in arrays["patch_ids"].tolist()]
        if len(rows) != len(patch_ids):
            raise ValueError(f"{shard_row['shard']}: manifest slice and shard patch count differ")
        for idx, row in enumerate(rows):
            if str(row["patch_id"]) != patch_ids[idx]:
                raise ValueError(f"{shard_row['shard']}:{idx}: patch id mismatch")
            if str(row["patch_id"]) not in selected_patch_ids:
                continue
            coords = arrays[f"coords_{idx}"].astype(np.int16, copy=False)
            block_ids = arrays[f"block_ids_{idx}"].astype(np.int32, copy=False)
            enabled = transforms if split in augment_splits else ["identity"]
            for transform_index, transform_name in enumerate(enabled):
                priority = 0 if transform_name == "identity" else 1
                jitter = int(rng.integers(0, 2**31 - 1))
                candidates.append(((priority, transform_name, f"{jitter:010d}:{patch_sort_key(row)}"), row, coords, block_ids, transform_name))

    candidates.sort(key=lambda item: item[0])
    target = int(args.target_patches) if int(args.target_patches) > 0 else len(candidates)
    patches_before_dedupe = 0
    with open(patch_manifest_path, "w", encoding="utf-8") as manifest_fh:
        for _, row, coords, block_ids, transform_name in candidates:
            if sum(writer.counts.values()) + sum(len(values) for values in writer.rows.values()) >= target:
                counters["target_reached"] += 1
                break
            transform = TRANSFORMS[transform_name]
            out_coords = transform_coords(coords, patch_size, transform)
            out_block_ids = transformed_block_ids(block_ids, transform, input_palette, output_palette, state_cache)
            out_row = transformed_row(row, out_coords, out_block_ids, transform_name, patch_size)
            patches_before_dedupe += 1
            dedupe_key = out_row["block_hash"] if args.dedupe == "block" else out_row["occupancy_hash"]
            if args.dedupe != "none" and dedupe_key in seen_hashes:
                counters["duplicate_skipped"] += 1
                continue
            if args.dedupe != "none":
                seen_hashes.add(dedupe_key)
            manifest_fh.write(json_dumps(out_row) + "\n")
            writer.add(out_row, {"coords": out_coords, "block_ids": out_block_ids})
            counters["accepted"] += 1
            split_counts[str(out_row["split"])] += 1
            transform_counts[transform_name] += 1
            non_air_values.append(int(out_row["non_air"]))

    writer.close()
    dump_jsonl(output_dir / "shard_manifest.jsonl", writer.shard_manifest)
    write_json(output_dir / "global_palette.json", {"palette": output_palette, "size": len(output_palette)})

    if args.copy_train_vocab:
        copy_optional_metadata(input_dir, output_dir)

    final_patch_count = sum(split_counts.values())
    summary = {
        "source_export_dir": str(input_dir),
        "patch_size": patch_size,
        "target_patches": int(args.target_patches),
        "patches": int(final_patch_count),
        "patches_before_dedupe": int(patches_before_dedupe),
        "duplicate_patches": int(counters["duplicate_skipped"]),
        "input_patches": len(all_patch_rows),
        "selected_input_patches": len(patch_rows),
        "input_splits": dict(Counter(str(row.get("split")) for row in all_patch_rows)),
        "selected_input_splits": dict(Counter(str(row.get("split")) for row in patch_rows)),
        "source_rejects": dict(source_rejects),
        "splits": {split: int(count) for split, count in split_counts.items()},
        "transforms": dict(transform_counts.most_common()),
        "augment_split": sorted(augment_splits),
        "dedupe": args.dedupe,
        "global_palette_size": len(output_palette),
        "input_global_palette_size": len(input_palette),
        "new_palette_states": len(output_palette) - len(input_palette),
        "shards": len(writer.shard_manifest),
        "non_air_quantiles": quantiles(non_air_values),
        "counters": dict(counters),
        "config": {
            "target_patches": int(args.target_patches),
            "transform": transforms,
            "augment_split": sorted(augment_splits),
            "include_label": sorted(include_labels),
            "exclude_label": sorted(exclude_labels),
            "exclude_text_regex": list(args.exclude_text_regex),
            "dedupe": args.dedupe,
            "shard_size": int(args.shard_size),
            "seed": int(args.seed),
        },
    }
    write_json(reports_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
