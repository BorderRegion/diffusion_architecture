from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def unpack_bool_grid(bits: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    size = int(np.prod(shape))
    flat = np.unpackbits(bits.astype(np.uint8, copy=False), bitorder="little")[:size]
    return flat.astype(bool, copy=False).reshape(shape)


def occupancy_key(idx: int) -> str:
    return f"occupancy_bits_{idx}"


def jsonable_args(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            out[key] = str(value)
        else:
            out[key] = value
    return out


class NpzShardCache:
    def __init__(self, capacity: int):
        self.capacity = max(0, int(capacity))
        self.cache: OrderedDict[Path, Any] = OrderedDict()

    def get(self, path: Path):
        if self.capacity <= 0:
            return np.load(path, allow_pickle=False)
        if path in self.cache:
            value = self.cache.pop(path)
            self.cache[path] = value
            return value
        value = np.load(path, allow_pickle=False)
        self.cache[path] = value
        while len(self.cache) > self.capacity:
            _, old = self.cache.popitem(last=False)
            close = getattr(old, "close", None)
            if close is not None:
                close()
        return value


_WORKER_CACHE: NpzShardCache | None = None


def surface_mask(occ: np.ndarray) -> np.ndarray:
    mask = np.asarray(occ, dtype=bool)
    if not bool(mask.any()):
        return np.zeros_like(mask, dtype=bool)
    interior = mask.copy()
    for axis in range(3):
        before = np.zeros_like(mask)
        after = np.zeros_like(mask)
        dst = [slice(None)] * 3
        src = [slice(None)] * 3
        dst[axis] = slice(1, None)
        src[axis] = slice(None, -1)
        before[tuple(dst)] = mask[tuple(src)]
        dst = [slice(None)] * 3
        src = [slice(None)] * 3
        dst[axis] = slice(None, -1)
        src[axis] = slice(1, None)
        after[tuple(dst)] = mask[tuple(src)]
        interior &= before & after
    return mask & ~interior


def height_envelope(occ: np.ndarray) -> np.ndarray:
    mask = np.asarray(occ, dtype=bool)
    if not bool(mask.any()):
        return np.zeros_like(mask, dtype=bool)
    footprint = mask.any(axis=1)
    reversed_has = mask[:, ::-1, :].argmax(axis=1)
    max_y = mask.shape[1] - 1 - reversed_has
    height = np.where(footprint, max_y + 1, 0).astype(np.int32, copy=False)
    y = np.arange(mask.shape[1], dtype=np.int32)[None, :, None]
    return footprint[:, None, :] & (y < height[:, None, :])


def close_axis_once(occ: np.ndarray, envelope: np.ndarray, axis: int) -> np.ndarray:
    before = np.zeros_like(occ)
    after = np.zeros_like(occ)
    dst = [slice(None)] * 3
    src = [slice(None)] * 3
    dst[axis] = slice(1, None)
    src[axis] = slice(None, -1)
    before[tuple(dst)] = occ[tuple(src)]
    dst = [slice(None)] * 3
    src = [slice(None)] * 3
    dst[axis] = slice(None, -1)
    src[axis] = slice(1, None)
    after[tuple(dst)] = occ[tuple(src)]
    return occ | (before & after & envelope)


def close_hint_mask(occ: np.ndarray, iterations: int = 1) -> np.ndarray:
    base = np.asarray(occ, dtype=bool)
    out = base.copy()
    for _ in range(max(0, int(iterations))):
        env = height_envelope(out)
        for axis in range(3):
            out = close_axis_once(out, env, axis)
    return out & ~base


def make_coord_channels(size: int) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, int(size), dtype=np.float32)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([x, y, z], axis=0)


def build_repair_features(occ: np.ndarray, coord_channels: bool = True, close_iters: int = 1) -> np.ndarray:
    damaged = np.asarray(occ, dtype=bool)
    env = height_envelope(damaged)
    surf = surface_mask(damaged)
    hint = close_hint_mask(damaged, int(close_iters))
    channels = [
        damaged[None, ...].astype(np.float32, copy=False),
        surf[None, ...].astype(np.float32, copy=False),
        env[None, ...].astype(np.float32, copy=False),
        hint[None, ...].astype(np.float32, copy=False),
    ]
    if coord_channels:
        channels.append(make_coord_channels(damaged.shape[0]))
    return np.concatenate(channels, axis=0).astype(np.float32, copy=False)


def random_box(rng: np.random.Generator, center: np.ndarray, shape: tuple[int, int, int], min_size: int, max_size: int) -> tuple[slice, slice, slice]:
    ext = rng.integers(int(min_size), int(max_size) + 1, size=3)
    lo = np.maximum(center.astype(np.int32) - ext // 2, 0)
    hi = np.minimum(lo + ext, np.asarray(shape, dtype=np.int32))
    lo = np.maximum(hi - ext, 0)
    return tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))  # type: ignore[return-value]


def corrupt_occupancy(
    target: np.ndarray,
    seed: int,
    max_surface_holes: int = 10,
    max_noise_boxes: int = 4,
    max_slits: int = 5,
    min_hole_size: int = 1,
    max_hole_size: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    occ = np.asarray(target, dtype=bool)
    damaged = occ.copy()
    coords = np.argwhere(occ)
    if len(coords) == 0:
        return damaged, np.zeros_like(damaged, dtype=bool)
    surf_coords = np.argwhere(surface_mask(occ))
    if len(surf_coords) == 0:
        surf_coords = coords

    for _ in range(int(rng.integers(max(1, int(max_surface_holes) // 3), max(2, int(max_surface_holes)) + 1))):
        center = surf_coords[int(rng.integers(0, len(surf_coords)))]
        box = random_box(rng, center, damaged.shape, int(min_hole_size), int(rng.integers(max(2, int(min_hole_size) + 1), max(3, int(max_hole_size)) + 1)))
        damaged[box] = False

    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1
    for _ in range(int(rng.integers(0, max(1, int(max_slits)) + 1))):
        axis = int(rng.integers(0, 2))
        if axis == 0:
            x = int(rng.choice([lo[0], max(lo[0], hi[0] - 1)]))
            y0 = int(rng.integers(lo[1], max(lo[1] + 1, hi[1])))
            y1 = min(int(hi[1]), y0 + int(rng.integers(5, 20)))
            z0 = int(rng.integers(lo[2], max(lo[2] + 1, hi[2])))
            z1 = min(int(hi[2]), z0 + int(rng.integers(1, 6)))
            damaged[max(0, x - 1) : min(damaged.shape[0], x + 2), y0:y1, z0:z1] = False
        else:
            z = int(rng.choice([lo[2], max(lo[2], hi[2] - 1)]))
            y0 = int(rng.integers(lo[1], max(lo[1] + 1, hi[1])))
            y1 = min(int(hi[1]), y0 + int(rng.integers(5, 20)))
            x0 = int(rng.integers(lo[0], max(lo[0] + 1, hi[0])))
            x1 = min(int(hi[0]), x0 + int(rng.integers(1, 6)))
            damaged[x0:x1, y0:y1, max(0, z - 1) : min(damaged.shape[2], z + 2)] = False

    for _ in range(int(rng.integers(0, max(1, int(max_noise_boxes)) + 1))):
        center = surf_coords[int(rng.integers(0, len(surf_coords)))].astype(np.int32)
        center += rng.integers(-3, 4, size=3)
        center = np.clip(center, 0, np.asarray(damaged.shape) - 1)
        box = random_box(rng, center, damaged.shape, 1, int(rng.integers(2, 5)))
        damaged[box] = True

    changed = np.logical_xor(damaged, occ)
    return damaged, changed


class FactorizedRepairDataset(Dataset):
    def __init__(
        self,
        factorized_dir: Path,
        split: str,
        limit: int = 0,
        seed: int = 1234,
        cache_shards: int = 2,
        shuffle_indices: bool = False,
        coord_channels: bool = True,
        close_iters: int = 1,
        max_surface_holes: int = 10,
        max_noise_boxes: int = 4,
        max_slits: int = 5,
        min_hole_size: int = 1,
        max_hole_size: int = 6,
    ):
        self.factorized_dir = Path(factorized_dir)
        self.split = str(split)
        self.seed = int(seed)
        self.cache_shards = int(cache_shards)
        self.coord_channels = bool(coord_channels)
        self.close_iters = int(close_iters)
        self.max_surface_holes = int(max_surface_holes)
        self.max_noise_boxes = int(max_noise_boxes)
        self.max_slits = int(max_slits)
        self.min_hole_size = int(min_hole_size)
        self.max_hole_size = int(max_hole_size)
        self.summary = json.loads((self.factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.summary["patch_size"])
        shard_rows = [row for row in read_jsonl(self.factorized_dir / "shard_manifest.jsonl") if row.get("split") == split]
        samples: list[tuple[str, int]] = []
        for row in shard_rows:
            for idx in range(int(row["patches"])):
                samples.append((str(row["shard"]), idx))
        if shuffle_indices:
            random.Random(seed).shuffle(samples)
        if int(limit) > 0:
            samples = samples[: int(limit)]
        if not samples:
            raise ValueError(f"no samples for split={split!r}")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def input_channels(self) -> int:
        return 4 + (3 if self.coord_channels else 0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        global _WORKER_CACHE
        if _WORKER_CACHE is None or _WORKER_CACHE.capacity != self.cache_shards:
            _WORKER_CACHE = NpzShardCache(self.cache_shards)
        shard_rel, local_idx = self.samples[int(index)]
        arrays = _WORKER_CACHE.get(self.factorized_dir / shard_rel)
        target = unpack_bool_grid(arrays[occupancy_key(local_idx)], (self.patch_size, self.patch_size, self.patch_size))
        damaged, changed = corrupt_occupancy(
            target,
            self.seed * 1_000_003 + int(index),
            max_surface_holes=self.max_surface_holes,
            max_noise_boxes=self.max_noise_boxes,
            max_slits=self.max_slits,
            min_hole_size=self.min_hole_size,
            max_hole_size=self.max_hole_size,
        )
        missing = target & ~damaged
        extra = damaged & ~target
        features = build_repair_features(damaged, self.coord_channels, self.close_iters)
        return {
            "input": torch.from_numpy(features),
            "target": torch.from_numpy(target[None, ...].astype(np.float32, copy=False)),
            "damaged": torch.from_numpy(damaged[None, ...].astype(np.float32, copy=False)),
            "changed": torch.from_numpy(changed[None, ...].astype(np.float32, copy=False)),
            "missing": torch.from_numpy(missing[None, ...].astype(np.float32, copy=False)),
            "extra": torch.from_numpy(extra[None, ...].astype(np.float32, copy=False)),
        }


class DenseNpzRepairDataset(Dataset):
    def __init__(
        self,
        samples_npz: Path,
        limit: int = 0,
        seed: int = 1234,
        coord_channels: bool = True,
        close_iters: int = 1,
        max_surface_holes: int = 10,
        max_noise_boxes: int = 4,
        max_slits: int = 5,
        min_hole_size: int = 1,
        max_hole_size: int = 6,
    ):
        arrays = np.load(samples_npz, allow_pickle=False)
        try:
            dense = arrays["dense"].astype(bool, copy=True)
        finally:
            arrays.close()
        if dense.ndim != 4:
            raise ValueError(f"expected dense samples with shape (N,D,H,W), got {dense.shape}")
        indices = list(range(len(dense)))
        random.Random(seed).shuffle(indices)
        if int(limit) > 0:
            indices = indices[: int(limit)]
        self.dense = dense
        self.indices = indices
        self.seed = int(seed)
        self.coord_channels = bool(coord_channels)
        self.close_iters = int(close_iters)
        self.patch_size = int(dense.shape[1])
        self.max_surface_holes = int(max_surface_holes)
        self.max_noise_boxes = int(max_noise_boxes)
        self.max_slits = int(max_slits)
        self.min_hole_size = int(min_hole_size)
        self.max_hole_size = int(max_hole_size)

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def input_channels(self) -> int:
        return 4 + (3 if self.coord_channels else 0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        idx = self.indices[int(index)]
        target = self.dense[idx]
        damaged, changed = corrupt_occupancy(
            target,
            self.seed * 1_000_003 + int(index),
            max_surface_holes=self.max_surface_holes,
            max_noise_boxes=self.max_noise_boxes,
            max_slits=self.max_slits,
            min_hole_size=self.min_hole_size,
            max_hole_size=self.max_hole_size,
        )
        missing = target & ~damaged
        extra = damaged & ~target
        features = build_repair_features(damaged, self.coord_channels, self.close_iters)
        return {
            "input": torch.from_numpy(features),
            "target": torch.from_numpy(target[None, ...].astype(np.float32, copy=False)),
            "damaged": torch.from_numpy(damaged[None, ...].astype(np.float32, copy=False)),
            "changed": torch.from_numpy(changed[None, ...].astype(np.float32, copy=False)),
            "missing": torch.from_numpy(missing[None, ...].astype(np.float32, copy=False)),
            "extra": torch.from_numpy(extra[None, ...].astype(np.float32, copy=False)),
        }


class ShardedDenseRepairDataset(Dataset):
    def __init__(
        self,
        samples_dir: Path,
        split: str,
        limit: int = 0,
        seed: int = 1234,
        cache_shards: int = 2,
        shuffle_indices: bool = False,
        coord_channels: bool = True,
        close_iters: int = 1,
        max_surface_holes: int = 10,
        max_noise_boxes: int = 4,
        max_slits: int = 5,
        min_hole_size: int = 1,
        max_hole_size: int = 6,
    ):
        self.samples_dir = Path(samples_dir)
        self.split = str(split)
        self.seed = int(seed)
        self.cache_shards = int(cache_shards)
        self.coord_channels = bool(coord_channels)
        self.close_iters = int(close_iters)
        self.max_surface_holes = int(max_surface_holes)
        self.max_noise_boxes = int(max_noise_boxes)
        self.max_slits = int(max_slits)
        self.min_hole_size = int(min_hole_size)
        self.max_hole_size = int(max_hole_size)
        summary_path = self.samples_dir / "summary.json"
        self.summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        self.patch_size = int(self.summary.get("patch_size", 64))
        manifest_path = self.samples_dir / "shard_manifest.jsonl"
        if not manifest_path.exists():
            raise FileNotFoundError(manifest_path)
        samples: list[tuple[str, int, int]] = []
        global_idx = 0
        for row in read_jsonl(manifest_path):
            shard = str(row["shard"])
            count = int(row.get("count", row.get("patches", 0)))
            for idx in range(count):
                split_slot = global_idx % 20
                if split == "train":
                    keep = split_slot < 18
                elif split == "val":
                    keep = split_slot == 18
                elif split == "test":
                    keep = split_slot == 19
                elif split == "all":
                    keep = True
                else:
                    raise ValueError(f"unsupported sharded dense split={split!r}; expected train/val/test/all")
                if keep:
                    samples.append((shard, idx, global_idx))
                global_idx += 1
        if shuffle_indices:
            random.Random(seed).shuffle(samples)
        if int(limit) > 0:
            samples = samples[: int(limit)]
        if not samples:
            raise ValueError(f"no sharded dense samples found in {samples_dir}")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def input_channels(self) -> int:
        return 4 + (3 if self.coord_channels else 0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        global _WORKER_CACHE
        if _WORKER_CACHE is None or _WORKER_CACHE.capacity != self.cache_shards:
            _WORKER_CACHE = NpzShardCache(self.cache_shards)
        shard_rel, local_idx, global_idx = self.samples[int(index)]
        arrays = _WORKER_CACHE.get(self.samples_dir / shard_rel)
        dense = arrays["dense"]
        if dense.ndim != 4:
            raise ValueError(f"expected sharded dense shape (N,D,H,W), got {dense.shape}")
        target = np.asarray(dense[int(local_idx)] != 0, dtype=bool)
        damaged, changed = corrupt_occupancy(
            target,
            self.seed * 1_000_003 + int(global_idx),
            max_surface_holes=self.max_surface_holes,
            max_noise_boxes=self.max_noise_boxes,
            max_slits=self.max_slits,
            min_hole_size=self.min_hole_size,
            max_hole_size=self.max_hole_size,
        )
        missing = target & ~damaged
        extra = damaged & ~target
        features = build_repair_features(damaged, self.coord_channels, self.close_iters)
        return {
            "input": torch.from_numpy(features),
            "target": torch.from_numpy(target[None, ...].astype(np.float32, copy=False)),
            "damaged": torch.from_numpy(damaged[None, ...].astype(np.float32, copy=False)),
            "changed": torch.from_numpy(changed[None, ...].astype(np.float32, copy=False)),
            "missing": torch.from_numpy(missing[None, ...].astype(np.float32, copy=False)),
            "extra": torch.from_numpy(extra[None, ...].astype(np.float32, copy=False)),
        }


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = min(8, out_channels)
        while groups > 1 and out_channels % groups:
            groups -= 1
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StructureRepairUNet(nn.Module):
    def __init__(self, in_channels: int, base_channels: int = 24):
        super().__init__()
        c = int(base_channels)
        self.in_channels = int(in_channels)
        self.base_channels = c
        self.enc1 = ConvBlock(self.in_channels, c)
        self.down1 = nn.Conv3d(c, c * 2, 4, stride=2, padding=1)
        self.enc2 = ConvBlock(c * 2, c * 2)
        self.down2 = nn.Conv3d(c * 2, c * 4, 4, stride=2, padding=1)
        self.enc3 = ConvBlock(c * 4, c * 4)
        self.down3 = nn.Conv3d(c * 4, c * 6, 4, stride=2, padding=1)
        self.mid = ConvBlock(c * 6, c * 6)
        self.up3 = nn.ConvTranspose3d(c * 6, c * 4, 4, stride=2, padding=1)
        self.dec3 = ConvBlock(c * 8, c * 4)
        self.up2 = nn.ConvTranspose3d(c * 4, c * 2, 4, stride=2, padding=1)
        self.dec2 = ConvBlock(c * 4, c * 2)
        self.up1 = nn.ConvTranspose3d(c * 2, c, 4, stride=2, padding=1)
        self.dec1 = ConvBlock(c * 2, c)
        self.head = nn.Conv3d(c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        mid = self.mid(self.down3(e3))
        d3 = self.dec3(torch.cat([self.up3(mid), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def make_loader(dataset: Dataset, batch_size: int, workers: int, seed: int, shuffle: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    kwargs: dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": int(workers),
        "pin_memory": torch.cuda.is_available(),
        "drop_last": bool(shuffle),
        "generator": generator,
    }
    if int(workers) > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = logits.sigmoid()
    dims = tuple(range(1, prob.dim()))
    inter = (prob * target).sum(dim=dims)
    denom = prob.sum(dim=dims) + target.sum(dim=dims)
    return 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()


def repair_loss(logits: torch.Tensor, target: torch.Tensor, changed: torch.Tensor, pos_weight: float, dice_weight: float, changed_weight: float) -> torch.Tensor:
    pos = torch.tensor(float(pos_weight), dtype=logits.dtype, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos, reduction="none")
    weights = 1.0 + changed.to(dtype=logits.dtype) * float(changed_weight)
    loss = (bce * weights).mean()
    if float(dice_weight) > 0:
        loss = loss + float(dice_weight) * dice_loss(logits, target)
    return loss


def repair_loss_v2(
    logits: torch.Tensor,
    target: torch.Tensor,
    changed: torch.Tensor,
    missing: torch.Tensor,
    extra: torch.Tensor,
    pos_weight: float,
    dice_weight: float,
    changed_weight: float,
    missing_weight: float,
    extra_weight: float,
) -> torch.Tensor:
    pos = torch.tensor(float(pos_weight), dtype=logits.dtype, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos, reduction="none")
    weights = 1.0
    weights = weights + changed.to(dtype=logits.dtype) * float(changed_weight)
    weights = weights + missing.to(dtype=logits.dtype) * float(missing_weight)
    weights = weights + extra.to(dtype=logits.dtype) * float(extra_weight)
    loss = (bce * weights).mean()
    if float(dice_weight) > 0:
        loss = loss + float(dice_weight) * dice_loss(logits, target)
    return loss


@torch.no_grad()
def repair_metrics(logits: torch.Tensor, target: torch.Tensor, damaged: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    pred = logits.sigmoid().ge(float(threshold))
    truth = target.ge(0.5)
    inp = damaged.ge(0.5)
    inter = (pred & truth).sum().float()
    union = (pred | truth).sum().float().clamp_min(1.0)
    inp_inter = (inp & truth).sum().float()
    inp_union = (inp | truth).sum().float().clamp_min(1.0)
    missing = truth & ~inp
    extra = inp & ~truth
    filled = pred & missing
    removed = (~pred) & extra
    return {
        "iou": float((inter / union).detach().cpu().item()),
        "input_iou": float((inp_inter / inp_union).detach().cpu().item()),
        "repair_gain": float(((inter / union) - (inp_inter / inp_union)).detach().cpu().item()),
        "pred_fill": float(pred.float().mean().detach().cpu().item()),
        "target_fill": float(target.mean().detach().cpu().item()),
        "missing_recall": float((filled.sum().float() / missing.sum().float().clamp_min(1.0)).detach().cpu().item()),
        "extra_removal": float((removed.sum().float() / extra.sum().float().clamp_min(1.0)).detach().cpu().item()),
    }


def average_dict(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key in row})
    out = {}
    for key in keys:
        vals = [float(row[key]) for row in rows if key in row and math.isfinite(float(row[key]))]
        if vals:
            out[key] = float(sum(vals) / len(vals))
    return out


def make_dataset(args: argparse.Namespace, split: str, limit: int, shuffle: bool) -> Dataset:
    if args.samples_npz:
        return DenseNpzRepairDataset(
            args.samples_npz,
            limit=int(limit),
            seed=int(args.seed) + (0 if split == "train" else 999),
            coord_channels=bool(args.coord_channels),
            close_iters=int(args.close_hint_iters),
            max_surface_holes=int(args.max_surface_holes),
            max_noise_boxes=int(args.max_noise_boxes),
            max_slits=int(args.max_slits),
            min_hole_size=int(args.min_hole_size),
            max_hole_size=int(args.max_hole_size),
        )
    if args.samples_dir:
        return ShardedDenseRepairDataset(
            args.samples_dir,
            split=split,
            limit=int(limit),
            seed=int(args.seed) + (0 if split == "train" else 999),
            cache_shards=int(args.cache_shards),
            shuffle_indices=bool(shuffle),
            coord_channels=bool(args.coord_channels),
            close_iters=int(args.close_hint_iters),
            max_surface_holes=int(args.max_surface_holes),
            max_noise_boxes=int(args.max_noise_boxes),
            max_slits=int(args.max_slits),
            min_hole_size=int(args.min_hole_size),
            max_hole_size=int(args.max_hole_size),
        )
    return FactorizedRepairDataset(
        args.factorized_dir,
        split=split,
        limit=int(limit),
        seed=int(args.seed) + (0 if split == "train" else 999),
        cache_shards=int(args.cache_shards),
        shuffle_indices=bool(shuffle),
        coord_channels=bool(args.coord_channels),
        close_iters=int(args.close_hint_iters),
        max_surface_holes=int(args.max_surface_holes),
        max_noise_boxes=int(args.max_noise_boxes),
        max_slits=int(args.max_slits),
        min_hole_size=int(args.min_hole_size),
        max_hole_size=int(args.max_hole_size),
    )


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float, max_batches: int) -> dict[str, float]:
    model.eval()
    rows = []
    for batch_idx, batch in enumerate(loader):
        if int(max_batches) > 0 and batch_idx >= int(max_batches):
            break
        x = batch["input"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        damaged = batch["damaged"].to(device, non_blocking=True)
        logits = model(x)
        rows.append(repair_metrics(logits, target, damaged, threshold))
    return average_dict(rows)


def save_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer, scaler: torch.cuda.amp.GradScaler, step: int, args: argparse.Namespace, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": int(step),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "args": jsonable_args(args),
            "metrics": metrics,
        },
        path,
    )


def train(args: argparse.Namespace) -> int:
    if args.factorized_dir is None and args.samples_npz is None and args.samples_dir is None:
        raise ValueError("provide --factorized-dir, --samples-npz, or --samples-dir")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    random.seed(int(args.seed))

    train_ds = make_dataset(args, args.train_split, int(args.train_limit), True)
    val_ds = make_dataset(args, args.val_split, int(args.val_limit), False)
    input_channels = int(getattr(train_ds, "input_channels"))
    model = StructureRepairUNet(input_channels, int(args.base_channels)).to(device)
    train_loader = make_loader(train_ds, int(args.batch_size), int(args.workers), int(args.seed), True)
    val_loader = make_loader(val_ds, int(args.val_batch_size or args.batch_size), int(args.workers), int(args.seed) + 1, False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and not bool(args.no_amp)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(json.dumps(jsonable_args(args), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    best_score = -1.0
    log_path = args.output_dir / "train_log.jsonl"
    step = 0
    epoch = 0
    start = time.time()
    while step < int(args.max_steps):
        epoch += 1
        model.train()
        for batch in train_loader:
            step += 1
            x = batch["input"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            changed = batch["changed"].to(device, non_blocking=True)
            missing = batch["missing"].to(device, non_blocking=True)
            extra = batch["extra"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda" and not bool(args.no_amp))):
                logits = model(x)
                loss = repair_loss_v2(
                    logits,
                    target,
                    changed,
                    missing,
                    extra,
                    float(args.pos_weight),
                    float(args.dice_weight),
                    float(args.changed_weight),
                    float(args.missing_weight),
                    float(args.extra_weight),
                )
            scaler.scale(loss).backward()
            if float(args.grad_clip) > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            scaler.step(optimizer)
            scaler.update()

            if step % int(args.log_interval) == 0:
                row = {"step": step, "epoch": epoch, "loss": float(loss.detach().cpu().item()), "seconds": float(time.time() - start)}
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)

            if step % int(args.val_interval) == 0 or step >= int(args.max_steps):
                metrics = validate(model, val_loader, device, float(args.threshold), int(args.val_batches))
                metrics_row = {"step": step, "epoch": epoch, **metrics, "seconds": float(time.time() - start)}
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(metrics_row, ensure_ascii=False, sort_keys=True) + "\n")
                print(json.dumps(metrics_row, ensure_ascii=False, sort_keys=True), flush=True)
                save_checkpoint(args.output_dir / "checkpoint_last.pt", model, optimizer, scaler, step, args, metrics)
                score = float(metrics.get(args.best_metric, 0.0))
                if score > best_score:
                    best_score = score
                    save_checkpoint(args.output_dir / "checkpoint_best_repair.pt", model, optimizer, scaler, step, args, metrics)
                    save_checkpoint(args.output_dir / "checkpoint_best_iou.pt", model, optimizer, scaler, step, args, metrics)
            if step >= int(args.max_steps):
                break
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a learned structure repair model on synthetic building damage.")
    parser.add_argument("--factorized-dir", type=Path)
    parser.add_argument("--samples-npz", type=Path)
    parser.add_argument("--samples-dir", type=Path, help="Directory containing sharded dense samples with shard_manifest.jsonl.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=512)
    parser.add_argument("--cache-shards", type=int, default=2)
    coord_group = parser.add_mutually_exclusive_group()
    coord_group.add_argument("--coord-channels", dest="coord_channels", action="store_true", default=True)
    coord_group.add_argument("--no-coord-channels", dest="coord_channels", action="store_false")
    parser.add_argument("--close-hint-iters", type=int, default=1)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--val-batch-size", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pos-weight", type=float, default=3.0)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--changed-weight", type=float, default=4.0)
    parser.add_argument("--missing-weight", type=float, default=12.0)
    parser.add_argument("--extra-weight", type=float, default=6.0)
    parser.add_argument("--max-surface-holes", type=int, default=18)
    parser.add_argument("--max-noise-boxes", type=int, default=5)
    parser.add_argument("--max-slits", type=int, default=8)
    parser.add_argument("--min-hole-size", type=int, default=2)
    parser.add_argument("--max-hole-size", type=int, default=9)
    parser.add_argument("--best-metric", default="repair_gain")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--val-interval", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args(argv)
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
