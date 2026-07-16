from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from hashlib import sha1
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .export_patches import StreamingShardWriter, dump_jsonl, patch_hash, patch_occupancy_hash, read_jsonl


VariantFn = Callable[[np.ndarray, np.ndarray, int, int, int], tuple[np.ndarray, np.ndarray, list[str]] | None]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def quantiles(values: list[int], points: tuple[float, ...] = (0.0, 0.1, 0.5, 0.9, 0.99, 1.0)) -> dict[str, int]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.int64)
    return {f"p{int(point * 100):02d}": int(np.quantile(arr, point, method="nearest")) for point in points}


def stable_int(*parts: str) -> int:
    h = sha1()
    for part in parts:
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\0")
    return int.from_bytes(h.digest()[:8], "big")


def split_for_hash(key: str, train: float, val: float) -> str:
    frac = stable_int(key) / float(2**64 - 1)
    if frac < train:
        return "train"
    if frac < train + val:
        return "val"
    return "test"


def rows_by_split(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        split = str(row.get("split"))
        if split not in grouped:
            raise ValueError(f"unexpected split in patch manifest: {split!r}")
        grouped[split].append(row)
    return grouped


def parse_palette(path: Path) -> tuple[dict[str, int], list[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mapping = {str(key): int(value) for key, value in payload["palette"].items()}
    inverse: list[str | None] = [None] * len(mapping)
    for state, idx in mapping.items():
        if idx < 0 or idx >= len(inverse):
            raise ValueError(f"palette id out of range for {state}: {idx}")
        inverse[idx] = state
    if any(item is None for item in inverse):
        raise ValueError("palette ids are not contiguous")
    return mapping, [str(item) for item in inverse]


def shell_block_id(palette: list[str]) -> int:
    for preferred in ("mesh:building_shell", "mesh:occupied"):
        if preferred in palette:
            return palette.index(preferred)
    for idx, state in enumerate(palette):
        if state != "minecraft:air":
            return idx
    return 1 if len(palette) > 1 else 0


def unique_sorted(coords: np.ndarray, block_ids: np.ndarray, patch_size: int) -> tuple[np.ndarray, np.ndarray]:
    if len(coords) == 0:
        return np.zeros((0, 3), dtype=np.int16), np.zeros((0,), dtype=np.int32)
    coords64 = coords.astype(np.int64, copy=False).reshape(-1, 3)
    block_ids32 = block_ids.astype(np.int32, copy=False).reshape(-1)
    mask = (
        (coords64[:, 0] >= 0)
        & (coords64[:, 0] < patch_size)
        & (coords64[:, 1] >= 0)
        & (coords64[:, 1] < patch_size)
        & (coords64[:, 2] >= 0)
        & (coords64[:, 2] < patch_size)
    )
    coords64 = coords64[mask]
    block_ids32 = block_ids32[mask]
    if len(coords64) == 0:
        return np.zeros((0, 3), dtype=np.int16), np.zeros((0,), dtype=np.int32)
    linear = coords64[:, 0] * patch_size * patch_size + coords64[:, 1] * patch_size + coords64[:, 2]
    order = np.argsort(linear, kind="mergesort")
    linear = linear[order]
    coords64 = coords64[order]
    block_ids32 = block_ids32[order]
    keep = np.ones(len(linear), dtype=bool)
    keep[1:] = linear[1:] != linear[:-1]
    return coords64[keep].astype(np.int16, copy=False), block_ids32[keep].astype(np.int32, copy=False)


def shifted(coords: np.ndarray, dy: int, patch_size: int) -> np.ndarray | None:
    if len(coords) == 0:
        return None
    coords32 = coords.astype(np.int32, copy=False)
    if int(coords32[:, 1].max()) + dy >= patch_size:
        return None
    out = coords32.copy()
    out[:, 1] += int(dy)
    return out.astype(np.int16, copy=False)


def bbox(coords: np.ndarray) -> tuple[int, int, int, int, int, int]:
    mins = coords.min(axis=0).astype(int)
    maxs = coords.max(axis=0).astype(int)
    return int(mins[0]), int(mins[1]), int(mins[2]), int(maxs[0]), int(maxs[1]), int(maxs[2])


def support_points(x0: int, z0: int, x1: int, z1: int) -> list[tuple[int, int]]:
    xm = (x0 + x1) // 2
    zm = (z0 + z1) // 2
    raw = [(x0, z0), (x0, z1), (x1, z0), (x1, z1), (xm, z0), (xm, z1), (x0, zm), (x1, zm)]
    out: list[tuple[int, int]] = []
    for item in raw:
        if item not in out:
            out.append(item)
    return out


def combine_with_extra(
    coords: np.ndarray,
    block_ids: np.ndarray,
    extra: list[tuple[int, int, int]],
    shell_id: int,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not extra:
        return unique_sorted(coords, block_ids, patch_size)
    extra_coords = np.asarray(extra, dtype=np.int16).reshape(-1, 3)
    extra_ids = np.full(len(extra_coords), int(shell_id), dtype=np.int32)
    return unique_sorted(np.concatenate([coords, extra_coords], axis=0), np.concatenate([block_ids, extra_ids], axis=0), patch_size)


def variant_float_y8(coords: np.ndarray, block_ids: np.ndarray, patch_size: int, shell_id: int, seed: int):
    out = shifted(coords, 8, patch_size)
    if out is None:
        return None
    out_coords, out_ids = unique_sorted(out, block_ids, patch_size)
    return out_coords, out_ids, ["floating_structure_augmented"]


def variant_elevated_stilts_8(coords: np.ndarray, block_ids: np.ndarray, patch_size: int, shell_id: int, seed: int):
    out = shifted(coords, 8, patch_size)
    if out is None:
        return None
    x0, y0, z0, x1, _, z1 = bbox(out)
    if y0 < 4:
        return None
    extra = [(x, y, z) for x, z in support_points(x0, z0, x1, z1) for y in range(0, y0)]
    out_coords, out_ids = combine_with_extra(out, block_ids, extra, shell_id, patch_size)
    return out_coords, out_ids, ["elevated_structure_augmented", "support_augmented"]


def variant_raised_platform_6(coords: np.ndarray, block_ids: np.ndarray, patch_size: int, shell_id: int, seed: int):
    out = shifted(coords, 6, patch_size)
    if out is None:
        return None
    x0, y0, z0, x1, _, z1 = bbox(out)
    base_y = y0 - 1
    if base_y < 0:
        return None
    extra: list[tuple[int, int, int]] = []
    for x in range(x0, x1 + 1):
        for z in range(z0, z1 + 1):
            if x in {x0, x1} or z in {z0, z1} or ((x + z) % 3 == 0):
                extra.append((x, base_y, z))
    out_coords, out_ids = combine_with_extra(out, block_ids, extra, shell_id, patch_size)
    return out_coords, out_ids, ["raised_platform_augmented"]


def variant_floating_island_10(coords: np.ndarray, block_ids: np.ndarray, patch_size: int, shell_id: int, seed: int):
    out = shifted(coords, 10, patch_size)
    if out is None:
        return None
    x0, y0, z0, x1, _, z1 = bbox(out)
    base_y = y0 - 1
    if base_y < 5:
        return None
    extra: list[tuple[int, int, int]] = []
    for level in range(0, 6):
        y = base_y - level
        margin = level * 2
        xa = x0 + margin
        xb = x1 - margin
        za = z0 + margin
        zb = z1 - margin
        if xa > xb or za > zb or y < 0:
            continue
        for x in range(xa, xb + 1):
            for z in range(za, zb + 1):
                if level == 0 or ((x + z + level + seed) % 2 == 0):
                    extra.append((x, y, z))
    out_coords, out_ids = combine_with_extra(out, block_ids, extra, shell_id, patch_size)
    return out_coords, out_ids, ["floating_structure_augmented", "floating_island_augmented"]


def variant_central_trunk_10(coords: np.ndarray, block_ids: np.ndarray, patch_size: int, shell_id: int, seed: int):
    out = shifted(coords, 10, patch_size)
    if out is None:
        return None
    x0, y0, z0, x1, _, z1 = bbox(out)
    if y0 < 6:
        return None
    cx = (x0 + x1) // 2
    cz = (z0 + z1) // 2
    extra: list[tuple[int, int, int]] = []
    for y in range(0, y0):
        extra.extend([(cx, y, cz), (cx + 1, y, cz), (cx, y, cz + 1), (cx + 1, y, cz + 1)])
    branch_y = max(0, y0 - 3)
    for x in range(max(0, cx - 5), min(patch_size - 1, cx + 6) + 1):
        extra.append((x, branch_y, cz))
    for z in range(max(0, cz - 5), min(patch_size - 1, cz + 6) + 1):
        extra.append((cx, branch_y, z))
    out_coords, out_ids = combine_with_extra(out, block_ids, extra, shell_id, patch_size)
    return out_coords, out_ids, ["elevated_structure_augmented", "treehouse_like_augmented"]


VARIANTS: dict[str, VariantFn] = {
    "float_y8": variant_float_y8,
    "elevated_stilts_8": variant_elevated_stilts_8,
    "raised_platform_6": variant_raised_platform_6,
    "floating_island_10": variant_floating_island_10,
    "central_trunk_10": variant_central_trunk_10,
}


def transformed_row(
    row: dict[str, Any],
    coords: np.ndarray,
    block_ids: np.ndarray,
    variant: str,
    variant_labels: list[str],
    patch_size: int,
    source_name: str,
) -> dict[str, Any]:
    block = patch_hash(coords, block_ids, block_ids, patch_size)
    occupancy = patch_occupancy_hash(coords, patch_size)
    patch_id = sha1(f"{row['patch_id']}:{variant}:{occupancy}:{block}".encode("utf-8")).hexdigest()[:24]
    labels = set(str(item) for item in row.get("labels", []))
    labels.update({"structure_augmented", "synthetic_geometry", "occupancy_only"})
    labels.update(variant_labels)
    out = dict(row)
    out["patch_id"] = patch_id
    out["block_hash"] = block
    out["occupancy_hash"] = occupancy
    out["non_air"] = int(len(coords))
    out["fill_ratio"] = int(len(coords)) / float(patch_size**3)
    out["labels"] = sorted(labels)
    out["source_type_original"] = row.get("source_type")
    out["source_dataset_original"] = row.get("source_dataset")
    out["source_type"] = "structure_augmented"
    out["source_dataset"] = source_name
    out["augmentation"] = True
    out["augmentation_transform"] = variant
    out["augmentation_source_patch_id"] = row["patch_id"]
    out["augmentation_source_occupancy_hash"] = row.get("occupancy_hash")
    out["augmentation_policy"] = "structure_variants_v1"
    out["crop_kind"] = f"{row.get('crop_kind', 'patch')}_{variant}"
    out["split_key"] = row.get("split_key") or row.get("occupancy_hash") or row["patch_id"]
    return out


def selected_by_label(row: dict[str, Any], include_labels: set[str], exclude_labels: set[str]) -> bool:
    labels = {str(label) for label in row.get("labels", [])}
    if include_labels and not (labels & include_labels):
        return False
    if exclude_labels and labels & exclude_labels:
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create Minecraft-like structural variants from a validated patch export.")
    parser.add_argument("input_export_dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-name", default="structure_augmented_v1")
    parser.add_argument("--target-patches", type=int, default=20_000)
    parser.add_argument("--variant", action="append", default=[])
    parser.add_argument("--include-label", action="append", default=[])
    parser.add_argument("--exclude-label", action="append", default=[])
    parser.add_argument("--dedupe", choices=["none", "occupancy", "block"], default="occupancy")
    parser.add_argument("--shard-size", type=int, default=1024)
    parser.add_argument("--train-ratio", type=float, default=0.90)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260530)
    args = parser.parse_args(argv)

    input_dir = args.input_export_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    variants = []
    raw_variants = args.variant or ["float_y8,elevated_stilts_8,raised_platform_6,floating_island_10,central_trunk_10"]
    for raw in raw_variants:
        for name in raw.split(","):
            name = name.strip()
            if not name:
                continue
            if name not in VARIANTS:
                raise ValueError(f"unknown variant {name!r}; valid: {', '.join(sorted(VARIANTS))}")
            if name not in variants:
                variants.append(name)

    _, palette = parse_palette(input_dir / "global_palette.json")
    shell_id = shell_block_id(palette)
    shutil.copy2(input_dir / "global_palette.json", output_dir / "global_palette.json")

    rows = list(read_jsonl(input_dir / "patch_manifest.jsonl"))
    split_rows = rows_by_split(rows)
    shard_rows = list(read_jsonl(input_dir / "shard_manifest.jsonl"))
    rng = random.Random(int(args.seed))
    shard_order = list(range(len(shard_rows)))
    rng.shuffle(shard_order)
    include_labels = {str(value) for value in args.include_label}
    exclude_labels = {str(value) for value in args.exclude_label}

    writer = StreamingShardWriter(output_dir, int(args.shard_size))
    seen_hashes: set[str] = set()
    counters: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    variant_counts: Counter[str] = Counter()
    non_air_values: list[int] = []
    source_rejects: Counter[str] = Counter()
    variant_rejects: Counter[str] = Counter()
    patches_before_dedupe = 0
    patch_manifest_path = output_dir / "patch_manifest.jsonl"
    if patch_manifest_path.exists():
        patch_manifest_path.unlink()

    with open(patch_manifest_path, "w", encoding="utf-8") as manifest_fh:
        for shard_index in shard_order:
            if int(args.target_patches) > 0 and counters["accepted"] >= int(args.target_patches):
                break
            shard_row = shard_rows[shard_index]
            split = str(shard_row["split"])
            manifest_slice = split_rows[split][int(shard_row["start"]) : int(shard_row["end"])]
            arrays = np.load(input_dir / str(shard_row["shard"]), allow_pickle=False)
            patch_ids = [str(value) for value in arrays["patch_ids"].tolist()]
            if len(manifest_slice) != len(patch_ids):
                raise ValueError(f"{shard_row['shard']}: manifest slice and shard patch count differ")
            row_indices = list(range(len(manifest_slice)))
            rng.shuffle(row_indices)
            for idx in row_indices:
                if int(args.target_patches) > 0 and counters["accepted"] >= int(args.target_patches):
                    break
                row = manifest_slice[idx]
                if str(row["patch_id"]) != patch_ids[idx]:
                    raise ValueError(f"{shard_row['shard']}:{idx}: patch id mismatch")
                counters["input_patches_seen"] += 1
                if not selected_by_label(row, include_labels, exclude_labels):
                    source_rejects["label_filter"] += 1
                    continue
                coords = arrays[f"coords_{idx}"].astype(np.int16, copy=False)
                block_ids = arrays[f"block_ids_{idx}"].astype(np.int32, copy=False)
                variant_order = list(variants)
                rng.shuffle(variant_order)
                for variant in variant_order:
                    if int(args.target_patches) > 0 and counters["accepted"] >= int(args.target_patches):
                        break
                    result = VARIANTS[variant](coords, block_ids, 64, shell_id, int(args.seed) + idx)
                    counters["variants_attempted"] += 1
                    if result is None:
                        variant_rejects[f"{variant}:not_applicable"] += 1
                        continue
                    out_coords, out_ids, variant_labels = result
                    if len(out_coords) == 0:
                        variant_rejects[f"{variant}:empty"] += 1
                        continue
                    out_row = transformed_row(row, out_coords, out_ids, variant, variant_labels, 64, str(args.source_name))
                    patches_before_dedupe += 1
                    dedupe_key = out_row["block_hash"] if args.dedupe == "block" else out_row["occupancy_hash"]
                    if args.dedupe != "none" and dedupe_key in seen_hashes:
                        counters["duplicate_skipped"] += 1
                        continue
                    if args.dedupe != "none":
                        seen_hashes.add(dedupe_key)
                    source_split_key = str(row.get("split_key") or row.get("occupancy_hash") or row["patch_id"])
                    out_row["split"] = split_for_hash(source_split_key, float(args.train_ratio), float(args.val_ratio))
                    manifest_fh.write(json.dumps(out_row, ensure_ascii=False, sort_keys=True) + "\n")
                    writer.add(out_row, {"coords": out_coords, "block_ids": out_ids})
                    counters["accepted"] += 1
                    split_counts[str(out_row["split"])] += 1
                    variant_counts[variant] += 1
                    non_air_values.append(int(out_row["non_air"]))

    writer.close()
    dump_jsonl(output_dir / "shard_manifest.jsonl", writer.shard_manifest)
    summary = {
        "source_export_dir": str(input_dir),
        "source_name": str(args.source_name),
        "patch_size": 64,
        "input_patches": len(rows),
        "target_patches": int(args.target_patches),
        "patches": int(counters["accepted"]),
        "patches_before_dedupe": int(patches_before_dedupe),
        "splits": dict(split_counts.most_common()),
        "variants": dict(variant_counts.most_common()),
        "source_rejects": dict(source_rejects.most_common()),
        "variant_rejects": dict(variant_rejects.most_common()),
        "duplicate_patches": int(counters["duplicate_skipped"]),
        "dedupe": str(args.dedupe),
        "shards": len(writer.shard_manifest),
        "non_air_quantiles": quantiles(non_air_values),
        "counters": dict(counters),
        "config": {
            "variant": variants,
            "include_label": sorted(include_labels),
            "exclude_label": sorted(exclude_labels),
            "seed": int(args.seed),
            "shard_size": int(args.shard_size),
            "train_ratio": float(args.train_ratio),
            "val_ratio": float(args.val_ratio),
        },
    }
    write_json(reports_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
