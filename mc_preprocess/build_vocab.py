from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np

from .quality import state_is_liquid, state_name_contains_any


CATEGORY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("__tail_stairs", ("stairs",)),
    ("__tail_slabs", ("slab",)),
    ("__tail_doors_trapdoors", ("door", "trapdoor")),
    ("__tail_fence_wall_gate", ("fence", "wall", "gate")),
    ("__tail_glass", ("glass", "pane", "ice")),
    ("__tail_lighting", ("torch", "lantern", "glowstone", "sea_lantern", "shroomlight", "redstone_lamp")),
    ("__tail_wood", ("planks", "log", "wood", "stem", "hyphae", "bamboo")),
    ("__tail_stone", ("stone", "cobblestone", "deepslate", "andesite", "diorite", "granite", "basalt", "blackstone", "tuff", "calcite")),
    ("__tail_brick_block", ("brick", "tile", "purpur", "prismarine")),
    ("__tail_colored_block", ("wool", "concrete", "terracotta", "carpet")),
    ("__tail_earth", ("dirt", "grass_block", "podzol", "mycelium", "mud", "clay", "gravel")),
    ("__tail_sand", ("sand", "sandstone")),
    ("__tail_water_lava", ("water", "lava", "kelp", "seagrass")),
    ("__tail_vegetation", ("leaves", "vine", "moss", "grass", "fern", "sapling", "flower", "mushroom", "azalea")),
    ("__tail_metal", ("iron", "gold", "copper", "chain", "anvil", "cauldron")),
    ("__tail_utility", ("chest", "barrel", "furnace", "crafting_table", "ladder", "sign", "bed", "rail", "button", "lever", "pressure_plate")),
    ("__tail_redstone", ("redstone", "command_block", "piston", "observer", "repeater", "comparator", "hopper", "dropper", "dispenser")),
)
CATEGORY_OTHER = "__tail_other"


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def category_for_state(state: str) -> str:
    if state_is_liquid(state):
        return "__tail_water_lava"
    for token, words in CATEGORY_RULES:
        if token == "__tail_water_lava":
            words = tuple(word for word in words if word not in {"water", "lava"})
        if state_name_contains_any(state, words):
            return token
    return CATEGORY_OTHER


def load_palette(export_dir: Path) -> list[str]:
    payload = json.loads((export_dir / "global_palette.json").read_text(encoding="utf-8"))
    mapping = payload["palette"]
    inverse = [None] * len(mapping)
    for state, idx in mapping.items():
        inverse[int(idx)] = state
    return [state if state is not None else "minecraft:air" for state in inverse]


def count_shard_task(task: Dict[str, Any]) -> tuple[np.ndarray, int, int]:
    export_dir = Path(task["export_dir"])
    shard = task["shard"]
    palette_size = int(task["palette_size"])
    arrays = np.load(export_dir / shard, allow_pickle=False)
    counts = np.zeros(palette_size, dtype=np.int64)
    patch_count = len(arrays["patch_ids"])
    non_air_total = 0
    for idx in range(patch_count):
        block_ids = arrays[f"block_ids_{idx}"].astype(np.int64, copy=False)
        non_air_total += int(len(block_ids))
        if len(block_ids):
            counts += np.bincount(block_ids, minlength=palette_size)
    return counts, patch_count, non_air_total


def count_split(export_dir: Path, split: str, workers: int, palette_size: int) -> tuple[np.ndarray, int, int, int]:
    shards = [row for row in read_jsonl(export_dir / "shard_manifest.jsonl") if row.get("split") == split]
    tasks = [{"export_dir": str(export_dir), "shard": row["shard"], "palette_size": palette_size} for row in shards]
    counts = np.zeros(palette_size, dtype=np.int64)
    patch_total = 0
    non_air_total = 0
    if workers <= 1:
        iterator = map(count_shard_task, tasks)
    else:
        pool = mp.Pool(processes=workers)
        iterator = pool.imap_unordered(count_shard_task, tasks, chunksize=1)
    try:
        for shard_counts, shard_patches, shard_non_air in iterator:
            counts += shard_counts
            patch_total += int(shard_patches)
            non_air_total += int(shard_non_air)
    finally:
        if workers > 1:
            pool.close()
            pool.join()
    return counts, patch_total, non_air_total, len(shards)


def build_vocab(
    export_dir: Path,
    output_dir: Path,
    palette: list[str],
    counts: np.ndarray,
    patch_count: int,
    non_air_total: int,
    patch_size: int,
    max_vocab: int,
) -> Dict[str, Any]:
    category_tokens = [token for token, _ in CATEGORY_RULES] + [CATEGORY_OTHER]
    if max_vocab < 1 + len(category_tokens):
        raise ValueError(f"max_vocab={max_vocab} is too small; needs at least {1 + len(category_tokens)}")

    air_count = int(patch_count * (patch_size**3) - non_air_total)
    non_air_ids = [idx for idx in range(len(palette)) if idx != 0 and int(counts[idx]) > 0]
    non_air_ids.sort(key=lambda idx: int(counts[idx]), reverse=True)
    exact_slots = max_vocab - 1 - len(category_tokens)
    exact_ids = set(non_air_ids[:exact_slots])

    tokens = ["minecraft:air"]
    token_types = ["air"]
    token_counts = [air_count]
    representative = ["minecraft:air"]
    for idx in non_air_ids:
        if idx in exact_ids:
            tokens.append(palette[idx])
            token_types.append("exact")
            token_counts.append(int(counts[idx]))
            representative.append(palette[idx])
    category_vocab_ids: dict[str, int] = {}
    for token in category_tokens:
        category_vocab_ids[token] = len(tokens)
        tokens.append(token)
        token_types.append("category")
        token_counts.append(0)
        representative.append("minecraft:air")

    block_id_to_vocab = np.zeros(len(palette), dtype=np.int32)
    exact_non_air = 0
    category_counts = Counter()
    category_representatives: dict[str, tuple[int, str]] = {}
    token_index = {token: idx for idx, token in enumerate(tokens)}
    for block_id, state in enumerate(palette):
        if block_id == 0:
            block_id_to_vocab[block_id] = 0
            continue
        count = int(counts[block_id])
        if block_id in exact_ids:
            vid = token_index[state]
            block_id_to_vocab[block_id] = vid
            exact_non_air += count
            continue
        category = category_for_state(state)
        vid = category_vocab_ids[category]
        block_id_to_vocab[block_id] = vid
        category_counts[category] += count
        current = category_representatives.get(category)
        if current is None or count > current[0]:
            category_representatives[category] = (count, state)

    for token, count in category_counts.items():
        vid = category_vocab_ids[token]
        token_counts[vid] = int(count)
        representative[vid] = category_representatives.get(token, (0, "minecraft:air"))[1]

    entries = [
        {
            "vocab_id": idx,
            "token": token,
            "type": token_types[idx],
            "count": int(token_counts[idx]),
            "representative_state": representative[idx],
        }
        for idx, token in enumerate(tokens)
    ]
    top_states = [
        {"block_id": int(idx), "state": palette[idx], "count": int(counts[idx]), "category": category_for_state(palette[idx])}
        for idx in non_air_ids[:100]
    ]
    tail_examples_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx in non_air_ids:
        if idx in exact_ids:
            continue
        category = category_for_state(palette[idx])
        if len(tail_examples_by_category[category]) < 12:
            tail_examples_by_category[category].append({"state": palette[idx], "count": int(counts[idx])})

    mapping_name = f"block_id_to_vocab_{max_vocab}.npy"
    np.save(output_dir / mapping_name, block_id_to_vocab)
    total_dense = int(patch_count * (patch_size**3))
    exact_dense = air_count + exact_non_air
    category_non_air = int(non_air_total - exact_non_air)
    report = {
        "source_export_dir": str(export_dir),
        "split_counted": "train",
        "patch_size": patch_size,
        "max_vocab": max_vocab,
        "actual_vocab_size": len(tokens),
        "global_palette_size": len(palette),
        "block_id_to_vocab": mapping_name,
        "patch_count": int(patch_count),
        "dense_voxels": total_dense,
        "air_count": air_count,
        "non_air_count": int(non_air_total),
        "non_air_states_seen": len(non_air_ids),
        "exact_non_air_states": len(exact_ids),
        "category_tokens": category_tokens,
        "coverage": {
            "exact_non_air_count": int(exact_non_air),
            "category_non_air_count": category_non_air,
            "exact_non_air_coverage": exact_non_air / float(max(1, non_air_total)),
            "exact_dense_coverage_including_air": exact_dense / float(max(1, total_dense)),
        },
        "category_counts": dict(category_counts.most_common()),
        "entries": entries,
        "top_states": top_states,
        "tail_examples_by_category": dict(tail_examples_by_category),
    }
    (output_dir / f"vocab_{max_vocab}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build compact training vocabularies for Minecraft patch exports.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-vocab", type=int, action="append")
    parser.add_argument("--split", default="train")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args(argv)

    export_dir = args.export_dir
    output_dir = args.output_dir or (export_dir / "train_vocab")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((export_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    patch_size = int(summary["patch_size"])
    palette = load_palette(export_dir)
    counts, patch_count, non_air_total, shard_count = count_split(export_dir, args.split, max(1, int(args.workers)), len(palette))
    np.save(output_dir / f"global_block_counts_{args.split}.npy", counts)
    count_report = {
        "source_export_dir": str(export_dir),
        "split_counted": args.split,
        "workers": max(1, int(args.workers)),
        "patch_size": patch_size,
        "shards": shard_count,
        "patch_count": int(patch_count),
        "non_air_count": int(non_air_total),
        "global_palette_size": len(palette),
    }
    (output_dir / "counts_summary.json").write_text(json.dumps(count_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    max_vocabs = args.max_vocab or [512, 1024]
    max_vocabs = sorted(set(int(value) for value in max_vocabs))
    reports = []
    for max_vocab in max_vocabs:
        reports.append(build_vocab(export_dir, output_dir, palette, counts, patch_count, non_air_total, patch_size, int(max_vocab)))
    summary_out = {
        "counts": count_report,
        "vocabs": [
            {
                "max_vocab": report["max_vocab"],
                "actual_vocab_size": report["actual_vocab_size"],
                "exact_non_air_coverage": report["coverage"]["exact_non_air_coverage"],
                "exact_dense_coverage_including_air": report["coverage"]["exact_dense_coverage_including_air"],
                "exact_non_air_states": report["exact_non_air_states"],
                "non_air_states_seen": report["non_air_states_seen"],
            }
            for report in reports
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary_out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary_out, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
