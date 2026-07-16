from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from hashlib import sha1
from pathlib import Path
from typing import Any

import numpy as np

from .export_patches import StreamingShardWriter, dump_jsonl, patch_hash, patch_occupancy_hash, read_jsonl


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


def rows_by_split(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        split = str(row.get("split"))
        if split not in grouped:
            raise ValueError(f"unexpected split in patch manifest: {split!r}")
        grouped[split].append(row)
    return grouped


def text_blob(row: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("title", "subtitle", "description", "source_dataset", "source_format", "url", "source_page", "source_url"):
        value = row.get(key)
        if isinstance(value, str):
            parts.append(value)
    tags = row.get("tags")
    if isinstance(tags, list):
        parts.extend(str(item) for item in tags)
    elif isinstance(tags, str):
        parts.append(tags)
    return "\n".join(parts)


def selected(row: dict[str, Any], include_labels: set[str], exclude_labels: set[str], exclude_text: list[re.Pattern[str]]) -> bool:
    labels = {str(item) for item in row.get("labels", [])}
    if include_labels and not (labels & include_labels):
        return False
    if exclude_labels and labels & exclude_labels:
        return False
    if exclude_text and any(pattern.search(text_blob(row)) for pattern in exclude_text):
        return False
    return True


def parse_shift(value: str) -> tuple[int, int, int]:
    raw = [item.strip() for item in value.replace(":", ",").split(",") if item.strip()]
    if len(raw) == 2:
        dx, dz = (int(raw[0]), int(raw[1]))
        return dx, 0, dz
    if len(raw) == 3:
        return int(raw[0]), int(raw[1]), int(raw[2])
    raise ValueError(f"shift must be dx,dz or dx,dy,dz, got {value!r}")


def parse_shifts(values: list[str]) -> list[tuple[int, int, int]]:
    if not values:
        values = ["0,0", "4,0", "-4,0", "0,4", "0,-4", "4,4", "-4,-4", "8,0", "-8,0", "0,8", "0,-8"]
    shifts: list[tuple[int, int, int]] = []
    for value in values:
        for raw in value.split(";"):
            raw = raw.strip()
            if not raw:
                continue
            shift = parse_shift(raw)
            if shift not in shifts:
                shifts.append(shift)
    if (0, 0, 0) not in shifts:
        shifts.insert(0, (0, 0, 0))
    return shifts


def shifted_coords(coords: np.ndarray, shift: tuple[int, int, int], patch_size: int) -> np.ndarray | None:
    delta = np.asarray(shift, dtype=np.int16)
    out = coords.astype(np.int16, copy=False) + delta
    if len(out) and ((out < 0).any() or (out >= patch_size).any()):
        return None
    return out.astype(np.int16, copy=False)


def shifted_row(row: dict[str, Any], coords: np.ndarray, block_ids: np.ndarray, shift: tuple[int, int, int], patch_size: int) -> dict[str, Any]:
    block = patch_hash(coords, block_ids, block_ids, patch_size)
    occupancy = patch_occupancy_hash(coords, patch_size)
    suffix = "identity" if shift == (0, 0, 0) else f"shift_x{shift[0]}_y{shift[1]}_z{shift[2]}"
    patch_id = str(row["patch_id"]) if shift == (0, 0, 0) else sha1(
        f"{row['patch_id']}:{suffix}:{block}".encode("utf-8")
    ).hexdigest()[:24]
    origin = [int(value) for value in row.get("origin", [0, 0, 0])]
    if len(origin) != 3:
        origin = [0, 0, 0]
    out = dict(row)
    out["patch_id"] = patch_id
    # This is an in-patch translation augmentation, not a new crop from the
    # source volume, so the source crop origin remains the original one.
    out["origin"] = origin
    out["block_hash"] = block
    out["occupancy_hash"] = occupancy
    out["non_air"] = int(len(coords))
    out["fill_ratio"] = int(len(coords)) / float(patch_size**3)
    out["augmentation"] = shift != (0, 0, 0)
    out["augmentation_transform"] = suffix
    out["augmentation_shift"] = [int(shift[0]), int(shift[1]), int(shift[2])]
    out["augmentation_source_patch_id"] = row["patch_id"]
    out["augmentation_policy"] = "horizontal_translation_v1"
    if shift != (0, 0, 0):
        out["crop_kind"] = f"{row.get('crop_kind', 'patch')}_{suffix}"
    return out


def copy_optional_metadata(input_dir: Path, output_dir: Path) -> None:
    for name in ("train_vocab",):
        src = input_dir / name
        dst = output_dir / name
        if src.exists() and not dst.exists():
            shutil.copytree(src, dst)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create train-only translation augmentations for patch exports.")
    parser.add_argument("input_export_dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--target-patches", type=int, default=30_000)
    parser.add_argument("--augment-split", action="append", default=["train"])
    parser.add_argument("--shift", action="append", default=[])
    parser.add_argument("--include-label", action="append", default=[])
    parser.add_argument("--exclude-label", action="append", default=[])
    parser.add_argument("--exclude-text-regex", action="append", default=[])
    parser.add_argument("--dedupe", choices=["none", "occupancy", "block"], default="occupancy")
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
    shutil.copy2(input_dir / "global_palette.json", output_dir / "global_palette.json")
    if args.copy_train_vocab:
        copy_optional_metadata(input_dir, output_dir)

    all_rows = list(read_jsonl(input_dir / "patch_manifest.jsonl"))
    include_labels = {str(value) for value in args.include_label}
    exclude_labels = {str(value) for value in args.exclude_label}
    exclude_text = [re.compile(value, re.I) for value in args.exclude_text_regex]
    selected_rows = [row for row in all_rows if selected(row, include_labels, exclude_labels, exclude_text)]
    selected_patch_ids = {str(row["patch_id"]) for row in selected_rows}
    shard_rows = list(read_jsonl(input_dir / "shard_manifest.jsonl"))
    split_rows = rows_by_split(all_rows)
    shifts = parse_shifts(args.shift)
    augment_splits = set(args.augment_split)

    rng = np.random.default_rng(int(args.seed))
    candidates: list[tuple[tuple[int, str, str], dict[str, Any], np.ndarray, np.ndarray, tuple[int, int, int]]] = []
    skip_counts: Counter[str] = Counter()
    for shard_row in shard_rows:
        split = str(shard_row["split"])
        rows = split_rows[split][int(shard_row["start"]) : int(shard_row["end"])]
        arrays = np.load(input_dir / str(shard_row["shard"]), allow_pickle=False)
        patch_ids = [str(value) for value in arrays["patch_ids"].tolist()]
        if len(rows) != len(patch_ids):
            raise ValueError(f"{shard_row['shard']}: manifest slice and shard patch count differ")
        for idx, row in enumerate(rows):
            if str(row["patch_id"]) != patch_ids[idx]:
                raise ValueError(f"{shard_row['shard']}:{idx}: patch id mismatch")
            if str(row["patch_id"]) not in selected_patch_ids:
                skip_counts["source_filter"] += 1
                continue
            coords = arrays[f"coords_{idx}"].astype(np.int16, copy=False)
            block_ids = arrays[f"block_ids_{idx}"].astype(np.int32, copy=False)
            enabled = shifts if split in augment_splits else [(0, 0, 0)]
            for shift in enabled:
                shifted = shifted_coords(coords, shift, patch_size)
                if shifted is None:
                    skip_counts["shift_out_of_bounds"] += 1
                    continue
                priority = 0 if shift == (0, 0, 0) else 1
                jitter = int(rng.integers(0, 2**31 - 1))
                sort_key = f"{jitter:010d}:{row.get('sample_id', '')}:{row.get('patch_id', '')}"
                candidates.append(((priority, repr(shift), sort_key), row, shifted, block_ids, shift))

    candidates.sort(key=lambda item: item[0])
    target = int(args.target_patches) if int(args.target_patches) > 0 else len(candidates)
    writer = StreamingShardWriter(output_dir, int(args.shard_size))
    seen_hashes: set[str] = set()
    counters: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    transform_counts: Counter[str] = Counter()
    non_air_values: list[int] = []
    patch_manifest_path = output_dir / "patch_manifest.jsonl"
    if patch_manifest_path.exists():
        patch_manifest_path.unlink()

    patches_before_dedupe = 0
    with open(patch_manifest_path, "w", encoding="utf-8") as manifest_fh:
        for _, row, coords, block_ids, shift in candidates:
            if sum(writer.counts.values()) + sum(len(values) for values in writer.rows.values()) >= target:
                counters["target_reached"] += 1
                break
            out_row = shifted_row(row, coords, block_ids, shift, patch_size)
            patches_before_dedupe += 1
            dedupe_key = out_row["block_hash"] if args.dedupe == "block" else out_row["occupancy_hash"]
            if args.dedupe != "none" and dedupe_key in seen_hashes:
                counters["duplicate_skipped"] += 1
                continue
            if args.dedupe != "none":
                seen_hashes.add(dedupe_key)
            manifest_fh.write(json_dumps(out_row) + "\n")
            writer.add(out_row, {"coords": coords, "block_ids": block_ids})
            counters["accepted"] += 1
            split_counts[str(out_row["split"])] += 1
            transform_counts[str(out_row["augmentation_transform"])] += 1
            non_air_values.append(int(out_row["non_air"]))

    writer.close()
    dump_jsonl(output_dir / "shard_manifest.jsonl", writer.shard_manifest)
    summary = {
        "source_export_dir": str(input_dir),
        "patch_size": patch_size,
        "target_patches": int(args.target_patches),
        "patches": int(sum(split_counts.values())),
        "patches_before_dedupe": int(patches_before_dedupe),
        "duplicate_patches": int(counters["duplicate_skipped"]),
        "input_patches": len(all_rows),
        "selected_input_patches": len(selected_rows),
        "input_splits": dict(Counter(str(row.get("split")) for row in all_rows)),
        "selected_input_splits": dict(Counter(str(row.get("split")) for row in selected_rows)),
        "splits": {split: int(count) for split, count in split_counts.items()},
        "transforms": dict(transform_counts.most_common()),
        "augment_split": sorted(augment_splits),
        "dedupe": str(args.dedupe),
        "shards": len(writer.shard_manifest),
        "non_air_quantiles": quantiles(non_air_values),
        "counters": dict(counters),
        "skip_counts": dict(skip_counts),
        "config": {
            "target_patches": int(args.target_patches),
            "shift": [list(shift) for shift in shifts],
            "augment_split": sorted(augment_splits),
            "include_label": sorted(include_labels),
            "exclude_label": sorted(exclude_labels),
            "exclude_text_regex": list(args.exclude_text_regex),
            "dedupe": str(args.dedupe),
            "shard_size": int(args.shard_size),
            "seed": int(args.seed),
        },
    }
    write_json(reports_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
