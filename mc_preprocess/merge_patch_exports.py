from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from hashlib import sha1
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .export_patches import StreamingShardWriter, dump_jsonl, patch_hash, patch_occupancy_hash, read_jsonl, split_for_hash


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def quantiles(values: list[int], points: tuple[float, ...] = (0.0, 0.1, 0.5, 0.9, 0.99, 1.0)) -> dict[str, int]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.int64)
    return {f"p{int(point * 100):02d}": int(np.quantile(arr, point, method="nearest")) for point in points}


def json_dumps(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def parse_input(value: str) -> tuple[str, Path]:
    if "=" in value:
        name, raw = value.split("=", 1)
        return name.strip(), Path(raw)
    path = Path(value)
    return path.name, path


def load_palette(export_dir: Path) -> tuple[dict[str, int], list[str]]:
    payload = json.loads((export_dir / "global_palette.json").read_text(encoding="utf-8"))
    mapping = {str(key): int(value) for key, value in payload["palette"].items()}
    inverse: list[str | None] = [None] * len(mapping)
    for state, idx in mapping.items():
        if idx < 0 or idx >= len(inverse):
            raise ValueError(f"{export_dir}: palette id out of range for {state}: {idx}")
        inverse[idx] = state
    if any(item is None for item in inverse):
        raise ValueError(f"{export_dir}: palette ids are not contiguous")
    return mapping, [str(item) for item in inverse]


def build_output_palette(inputs: list[tuple[str, Path]]) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    states = ["minecraft:air"]
    seen = {"minecraft:air"}
    inverse_by_input: dict[str, list[str]] = {}
    for name, path in inputs:
        _, inverse = load_palette(path)
        inverse_by_input[name] = inverse
        for state in inverse:
            if state not in seen:
                seen.add(state)
                states.append(state)
    output_palette = {state: idx for idx, state in enumerate(states)}
    remaps: dict[str, np.ndarray] = {}
    for name, inverse in inverse_by_input.items():
        remaps[name] = np.asarray([output_palette[state] for state in inverse], dtype=np.int32)
    return output_palette, remaps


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
    for key in ("title", "subtitle", "description", "source_dataset", "source_format", "url", "source_url", "source_page"):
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


def source_split_key(row: dict[str, Any]) -> str:
    for key in ("split_key", "sample_id", "source_sample_path", "source_path", "url", "title", "patch_id"):
        value = row.get(key)
        if value:
            return f"{key}:{value}"
    return f"patch:{row.get('patch_id', '')}"


def make_patch_id(export_name: str, old_patch_id: str, block: str) -> str:
    return sha1(f"{export_name}:{old_patch_id}:{block}".encode("utf-8")).hexdigest()[:24]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge validated patch exports with palette remapping and global dedupe.")
    parser.add_argument("--input", action="append", required=True, help="Patch export dir, or name=/path/to/export.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--include-label", action="append", default=[])
    parser.add_argument("--exclude-label", action="append", default=[])
    parser.add_argument("--exclude-text-regex", action="append", default=[])
    parser.add_argument("--dedupe", choices=["none", "occupancy", "block"], default="block")
    parser.add_argument("--resplit", action="store_true", help="Assign split from source key instead of preserving input split.")
    parser.add_argument("--train-ratio", type=float, default=0.90)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--limit-per-input", type=int, default=0)
    parser.add_argument("--shard-size", type=int, default=1024)
    args = parser.parse_args(argv)

    inputs = [(name, path.resolve()) for name, path in (parse_input(value) for value in args.input)]
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    output_palette, remaps = build_output_palette(inputs)
    write_json(output_dir / "global_palette.json", {"palette": output_palette, "size": len(output_palette)})

    include_labels = {str(value) for value in args.include_label}
    exclude_labels = {str(value) for value in args.exclude_label}
    exclude_text = [re.compile(value, re.I) for value in args.exclude_text_regex]
    writer = StreamingShardWriter(output_dir, int(args.shard_size))
    patch_manifest_path = output_dir / "patch_manifest.jsonl"
    if patch_manifest_path.exists():
        patch_manifest_path.unlink()

    seen_hashes: set[str] = set()
    counters: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    input_counts: dict[str, Counter[str]] = {}
    non_air_values: list[int] = []
    patch_size: int | None = None

    with open(patch_manifest_path, "w", encoding="utf-8") as manifest_fh:
        for name, export_dir in inputs:
            input_counter: Counter[str] = Counter()
            input_counts[name] = input_counter
            rows = list(read_jsonl(export_dir / "patch_manifest.jsonl"))
            split_rows = rows_by_split(rows)
            shard_rows = list(read_jsonl(export_dir / "shard_manifest.jsonl"))
            remap = remaps[name]
            processed = 0
            for shard_row in shard_rows:
                split = str(shard_row["split"])
                manifest_slice = split_rows[split][int(shard_row["start"]) : int(shard_row["end"])]
                arrays = np.load(export_dir / str(shard_row["shard"]), allow_pickle=False)
                patch_ids = [str(value) for value in arrays["patch_ids"].tolist()]
                if len(manifest_slice) != len(patch_ids):
                    raise ValueError(f"{export_dir}/{shard_row['shard']}: manifest slice and shard patch count differ")
                for idx, row in enumerate(manifest_slice):
                    if args.limit_per_input and processed >= int(args.limit_per_input):
                        break
                    processed += 1
                    counters["input_patches_seen"] += 1
                    input_counter["input_patches_seen"] += 1
                    if str(row["patch_id"]) != patch_ids[idx]:
                        raise ValueError(f"{export_dir}/{shard_row['shard']}:{idx}: patch id mismatch")
                    if not selected(row, include_labels, exclude_labels, exclude_text):
                        counters["filtered_out"] += 1
                        input_counter["filtered_out"] += 1
                        continue
                    coords = arrays[f"coords_{idx}"].astype(np.int16, copy=False)
                    old_block_ids = arrays[f"block_ids_{idx}"].astype(np.int32, copy=False)
                    block_ids = remap[old_block_ids].astype(np.int32, copy=False)
                    current_patch_size = int(row.get("patch_size", 64))
                    if patch_size is None:
                        patch_size = current_patch_size
                    elif patch_size != current_patch_size:
                        raise ValueError(f"patch size mismatch: {patch_size} vs {current_patch_size}")
                    block = patch_hash(coords, block_ids, block_ids, current_patch_size)
                    occupancy = patch_occupancy_hash(coords, current_patch_size)
                    counters["patches_before_dedupe"] += 1
                    input_counter["patches_before_dedupe"] += 1
                    dedupe_key = block if args.dedupe == "block" else occupancy
                    if args.dedupe != "none" and dedupe_key in seen_hashes:
                        counters["duplicate_skipped"] += 1
                        input_counter["duplicate_skipped"] += 1
                        continue
                    if args.dedupe != "none":
                        seen_hashes.add(dedupe_key)
                    out_row = dict(row)
                    out_row["patch_id"] = make_patch_id(name, str(row["patch_id"]), block)
                    out_row["original_patch_id"] = row["patch_id"]
                    out_row["source_export_name"] = name
                    out_row["source_export_dir"] = str(export_dir)
                    out_row["block_hash"] = block
                    out_row["occupancy_hash"] = occupancy
                    out_row["non_air"] = int(len(coords))
                    out_row["fill_ratio"] = int(len(coords)) / float(current_patch_size**3)
                    out_row["split_key"] = source_split_key(row)
                    if args.resplit:
                        out_row["split"] = split_for_hash(str(out_row["split_key"]), float(args.train_ratio), float(args.val_ratio))
                    manifest_fh.write(json_dumps(out_row) + "\n")
                    writer.add(out_row, {"coords": coords, "block_ids": block_ids})
                    counters["accepted"] += 1
                    input_counter["accepted"] += 1
                    split_counts[str(out_row["split"])] += 1
                    label_counts.update(str(item) for item in out_row.get("labels", []))
                    non_air_values.append(int(out_row["non_air"]))
                if args.limit_per_input and processed >= int(args.limit_per_input):
                    break

    writer.close()
    dump_jsonl(output_dir / "shard_manifest.jsonl", writer.shard_manifest)
    summary = {
        "patch_size": int(patch_size or 64),
        "patches": int(counters["accepted"]),
        "patches_before_dedupe": int(counters["patches_before_dedupe"]),
        "duplicate_patches": int(counters["duplicate_skipped"]),
        "input_patches_seen": int(counters["input_patches_seen"]),
        "filtered_out": int(counters["filtered_out"]),
        "dedupe": str(args.dedupe),
        "resplit": bool(args.resplit),
        "splits": dict(split_counts.most_common()),
        "labels": dict(label_counts.most_common()),
        "inputs": {key: dict(value) for key, value in input_counts.items()},
        "global_palette_size": len(output_palette),
        "shards": len(writer.shard_manifest),
        "non_air_quantiles": quantiles(non_air_values),
        "config": {
            "include_label": sorted(include_labels),
            "exclude_label": sorted(exclude_labels),
            "exclude_text_regex": [pattern.pattern for pattern in exclude_text],
            "train_ratio": float(args.train_ratio),
            "val_ratio": float(args.val_ratio),
            "limit_per_input": int(args.limit_per_input),
            "shard_size": int(args.shard_size),
        },
    }
    write_json(reports_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
