from __future__ import annotations

import json
import random
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


FILL_BUCKET_ORDER = ["lt_0.5pct", "0.5_2pct", "2_5pct", "5_10pct", "10_20pct", "20_50pct", "ge_50pct"]


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def fill_bucket(ratio: float) -> str:
    if ratio < 0.005:
        return "lt_0.5pct"
    if ratio < 0.02:
        return "0.5_2pct"
    if ratio < 0.05:
        return "2_5pct"
    if ratio < 0.10:
        return "5_10pct"
    if ratio < 0.20:
        return "10_20pct"
    if ratio < 0.50:
        return "20_50pct"
    return "ge_50pct"


def stable_split_keep(global_index: int, split: str) -> bool:
    # SplitMix-style hashing avoids aliasing with procedural style schedules such as index % 6.
    value = (int(global_index) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
    value = value ^ (value >> 31)
    slot = int(value % 20)
    if split == "train":
        return slot < 18
    if split == "val":
        return slot == 18
    if split == "test":
        return slot == 19
    if split == "all":
        return True
    raise ValueError(f"unsupported dense split={split!r}; expected train/val/test/all")


def row_source_shape(row: dict[str, Any], patch_size: int) -> list[int]:
    existing = row.get("source_shape")
    if isinstance(existing, list) and len(existing) >= 3:
        return [int(existing[0]), int(existing[1]), int(existing[2])]
    keys = ("bbox_extent_x", "bbox_extent_y", "bbox_extent_z")
    if all(key in row for key in keys):
        return [max(1, int(round(float(row[key])))) for key in keys]
    return [int(patch_size), int(patch_size), int(patch_size)]


def load_manifest_by_index(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[int, dict[str, Any]] = {}
    for fallback_idx, row in enumerate(read_jsonl(path)):
        idx = int(row.get("sample_index", fallback_idx))
        rows[idx] = dict(row)
    return rows


def build_dense_sample_index(samples_dir: Path, split: str) -> tuple[list[tuple[str, int, int]], list[dict[str, Any]], dict[str, int]]:
    samples_dir = Path(samples_dir)
    summary_path = samples_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    patch_size = int(summary.get("patch_size", 64))
    manifest_path = samples_dir / "shard_manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    sample_meta = load_manifest_by_index(samples_dir / "sample_manifest.jsonl")
    metric_meta = load_manifest_by_index(samples_dir / "metrics_manifest.jsonl")
    samples: list[tuple[str, int, int]] = []
    rows: list[dict[str, Any]] = []
    fill_counts = {bucket: 0 for bucket in FILL_BUCKET_ORDER}
    running_index = 0
    for shard_row in read_jsonl(manifest_path):
        shard = str(shard_row["shard"])
        count = int(shard_row.get("count", shard_row.get("patches", 0)))
        start_index = int(shard_row.get("start_index", running_index))
        for local_idx in range(count):
            global_idx = int(start_index + local_idx)
            if stable_split_keep(global_idx, split):
                meta = dict(metric_meta.get(global_idx, {}))
                meta.update(sample_meta.get(global_idx, {}))
                style = str(meta.get("style") or "unknown")
                fill_ratio = float(meta.get("fill_ratio", 0.0))
                row = {
                    **meta,
                    "patch_id": str(meta.get("patch_id") or f"procedural_{global_idx:08d}"),
                    "sample_id": meta.get("sample_id", global_idx),
                    "sample_index": global_idx,
                    "split": split,
                    "crop_kind": str(meta.get("crop_kind") or "whole_padded"),
                    "fill_ratio": fill_ratio,
                    "non_air": float(meta.get("non_air", meta.get("occupied_voxels", 0.0))),
                    "labels": sorted(set(["procedural", style] + [str(item) for item in meta.get("labels", [])])),
                    "source_shape": row_source_shape(meta, patch_size),
                    "style": style,
                }
                samples.append((shard, local_idx, global_idx))
                rows.append(row)
                fill_counts[fill_bucket(fill_ratio)] += 1
            running_index = max(running_index, global_idx + 1)
    return samples, rows, fill_counts


class DenseShardCache:
    def __init__(self, capacity: int):
        self.capacity = max(0, int(capacity))
        self.cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()

    def get(self, path: Path) -> dict[str, np.ndarray]:
        if self.capacity <= 0:
            return self.load(path)
        if path in self.cache:
            value = self.cache.pop(path)
            self.cache[path] = value
            return value
        value = self.load(path)
        self.cache[path] = value
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return value

    @staticmethod
    def load(path: Path) -> dict[str, np.ndarray]:
        arrays = np.load(path, allow_pickle=False)
        try:
            return {"dense": arrays["dense"].copy()}
        finally:
            arrays.close()


_WORKER_CACHE: DenseShardCache | None = None


class ShardedDenseVoxelDataset(Dataset):
    def __init__(
        self,
        samples_dir: Path,
        split: str,
        vocab_size: int,
        cache_shards: int = 1,
        limit: int = 0,
        seed: int = 1234,
        shuffle_indices: bool = False,
        styles: str = "",
    ):
        self.samples_dir = Path(samples_dir)
        self.split = str(split)
        self.vocab_size = int(vocab_size)
        self.cache_shards = int(cache_shards)
        self.summary = json.loads((self.samples_dir / "summary.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.summary.get("patch_size", 64))
        samples, rows, fill_counts = build_dense_sample_index(self.samples_dir, self.split)
        style_filter = {item.strip() for item in str(styles).split(",") if item.strip()}
        if style_filter:
            pairs = [(sample, row) for sample, row in zip(samples, rows) if str(row.get("style") or "unknown") in style_filter]
            samples = [sample for sample, _ in pairs]
            rows = [row for _, row in pairs]
            fill_counts = {bucket: 0 for bucket in FILL_BUCKET_ORDER}
            for row in rows:
                fill_counts[fill_bucket(float(row.get("fill_ratio", 0.0)))] += 1
        self.base_size = len(samples)
        if shuffle_indices:
            pairs = list(zip(samples, rows))
            random.Random(seed).shuffle(pairs)
            samples = [sample for sample, _ in pairs]
            rows = [row for _, row in pairs]
        if int(limit) > 0:
            samples = samples[: int(limit)]
            rows = rows[: int(limit)]
        if not samples:
            raise ValueError(f"no dense samples found in {samples_dir} for split={split!r}")
        self.samples = samples
        self.manifest_rows = rows
        self.fill_bucket_counts = fill_counts

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> torch.Tensor:
        global _WORKER_CACHE
        if _WORKER_CACHE is None or _WORKER_CACHE.capacity != self.cache_shards:
            _WORKER_CACHE = DenseShardCache(self.cache_shards)
        shard_rel, local_idx, _global_idx = self.samples[int(index)]
        arrays = _WORKER_CACHE.get(self.samples_dir / shard_rel)
        dense = arrays["dense"]
        if dense.ndim != 4:
            raise ValueError(f"expected dense shard shape (N,D,H,W), got {dense.shape}")
        row = np.asarray(dense[int(local_idx)], dtype=np.int64)
        if tuple(row.shape) != (self.patch_size, self.patch_size, self.patch_size):
            raise ValueError(f"dense sample shape {row.shape} does not match patch_size={self.patch_size}")
        max_id = int(row.max()) if row.size else 0
        min_id = int(row.min()) if row.size else 0
        if min_id < 0 or max_id >= self.vocab_size:
            raise ValueError(f"dense token range [{min_id}, {max_id}] is outside vocab_size={self.vocab_size}")
        return torch.from_numpy(row)
