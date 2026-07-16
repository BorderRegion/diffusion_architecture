from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def dense_from_sparse(coords: np.ndarray, block_ids: np.ndarray, block_to_vocab: np.ndarray, patch_size: int) -> np.ndarray:
    dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
    if len(coords):
        vocab_ids = block_to_vocab[block_ids.astype(np.int64, copy=False)]
        dense[coords[:, 0], coords[:, 1], coords[:, 2]] = vocab_ids.astype(np.int16, copy=False)
    return dense


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a lightweight numpy sanity check for Minecraft patch training input.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--split", default="train")
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    export_dir = args.export_dir
    summary = json.loads((export_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    patch_size = int(summary["patch_size"])
    vocab_dir = export_dir / "train_vocab"
    block_to_vocab = np.load(vocab_dir / f"block_id_to_vocab_{args.vocab_size}.npy", allow_pickle=False)
    vocab_report = json.loads((vocab_dir / f"vocab_{args.vocab_size}.json").read_text(encoding="utf-8"))
    actual_vocab_size = int(vocab_report["actual_vocab_size"])
    if int(block_to_vocab.max()) >= actual_vocab_size:
        raise ValueError("block_id_to_vocab contains ids outside vocab range")

    shards = [row for row in read_jsonl(export_dir / "shard_manifest.jsonl") if row.get("split") == args.split]
    rng = random.Random(args.seed)
    rng.shuffle(shards)
    target_patches = int(args.batches) * int(args.batch_size)
    dense_batches = []
    patch_seen = 0
    non_air_seen = 0
    shard_seen = 0
    vocab_counts = Counter()
    start = time.perf_counter()

    for shard in shards:
        arrays = np.load(export_dir / shard["shard"], allow_pickle=False)
        shard_seen += 1
        indices = list(range(len(arrays["patch_ids"])))
        rng.shuffle(indices)
        for idx in indices:
            coords = arrays[f"coords_{idx}"].astype(np.int64, copy=False)
            block_ids = arrays[f"block_ids_{idx}"].astype(np.int64, copy=False)
            dense = dense_from_sparse(coords, block_ids, block_to_vocab, patch_size)
            if dense.shape != (patch_size, patch_size, patch_size):
                raise ValueError(f"dense shape mismatch: {dense.shape}")
            if int(dense.min()) < 0 or int(dense.max()) >= actual_vocab_size:
                raise ValueError("dense tensor contains vocab id out of range")
            dense_batches.append(dense)
            patch_seen += 1
            non_air_seen += int(len(coords))
            if len(coords):
                ids, counts = np.unique(dense[coords[:, 0], coords[:, 1], coords[:, 2]], return_counts=True)
                for vid, count in zip(ids.tolist(), counts.tolist()):
                    vocab_counts[int(vid)] += int(count)
            if len(dense_batches) == args.batch_size:
                batch = np.stack(dense_batches, axis=0)
                if batch.shape != (args.batch_size, patch_size, patch_size, patch_size):
                    raise ValueError(f"batch shape mismatch: {batch.shape}")
                dense_batches = []
            if patch_seen >= target_patches:
                break
        if patch_seen >= target_patches:
            break

    elapsed = time.perf_counter() - start
    dense_voxels = patch_seen * (patch_size**3)
    result = {
        "export_dir": str(export_dir),
        "split": args.split,
        "patch_size": patch_size,
        "vocab_size_requested": args.vocab_size,
        "vocab_size_actual": actual_vocab_size,
        "batch_size": args.batch_size,
        "batches_requested": args.batches,
        "patches_checked": patch_seen,
        "shards_touched": shard_seen,
        "non_air_checked": non_air_seen,
        "dense_voxels_materialized": dense_voxels,
        "elapsed_seconds": elapsed,
        "patches_per_second": patch_seen / elapsed if elapsed > 0 else 0.0,
        "dense_voxels_per_second": dense_voxels / elapsed if elapsed > 0 else 0.0,
        "top_vocab_ids": [{"vocab_id": vid, "count": count} for vid, count in vocab_counts.most_common(20)],
        "status": "passed",
    }
    output = args.output or (export_dir / "reports" / f"dataloader_sanity_vocab{args.vocab_size}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
