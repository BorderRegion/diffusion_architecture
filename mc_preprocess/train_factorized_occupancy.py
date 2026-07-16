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

from .train_autoencoder import average_dict, jsonable_args


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def unpack_bool_grid(bits: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    size = int(np.prod(shape))
    flat = np.unpackbits(bits.astype(np.uint8, copy=False), bitorder="little")[:size]
    return flat.astype(np.float32, copy=False).reshape(shape)


def factor_key(factor: int, idx: int) -> str:
    return f"occupancy_f{factor}_bits_{idx}" if factor > 1 else f"occupancy_bits_{idx}"


def target_key(kind: str, factor: int, idx: int) -> str:
    if kind == "occupancy":
        return factor_key(factor, idx)
    if kind == "surface":
        if factor != 1:
            raise ValueError("surface targets are only exported at full resolution")
        return f"surface_bits_{idx}"
    raise ValueError(f"unsupported target kind: {kind!r}")


def make_coord_channels(size: int) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([x, y, z], axis=0)


class NpzShardCache:
    def __init__(self, capacity: int):
        self.capacity = max(0, int(capacity))
        self.cache: OrderedDict[Path, Any] = OrderedDict()

    def get(self, path: Path):
        if self.capacity <= 0:
            return self.load(path)
        if path in self.cache:
            value = self.cache.pop(path)
            self.cache[path] = value
            return value
        value = self.load(path)
        self.cache[path] = value
        while len(self.cache) > self.capacity:
            _, old = self.cache.popitem(last=False)
            close = getattr(old, "close", None)
            if close is not None:
                close()
        return value

    @staticmethod
    def load(path: Path):
        return np.load(path, allow_pickle=False)


_WORKER_CACHE: NpzShardCache | None = None


class FactorizedOccupancyPairDataset(Dataset):
    def __init__(
        self,
        factorized_dir: Path,
        split: str,
        input_factor: int,
        target_factor: int,
        target_kind: str = "occupancy",
        cache_shards: int = 2,
        limit: int = 0,
        seed: int = 1234,
        shuffle_indices: bool = False,
        coord_channels: bool = False,
    ):
        self.factorized_dir = factorized_dir
        self.split = split
        self.input_factor = int(input_factor)
        self.target_factor = int(target_factor)
        self.target_kind = str(target_kind)
        self.cache_shards = int(cache_shards)
        self.coord_channels_enabled = bool(coord_channels)
        self.summary = json.loads((factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.summary["patch_size"])
        self.downsample_factors = [int(v) for v in self.summary.get("downsample_factors", [])]
        for factor in (self.input_factor, self.target_factor):
            if factor < 1:
                raise ValueError(f"factor must be >=1, got {factor}")
            if self.patch_size % factor != 0:
                raise ValueError(f"patch_size={self.patch_size} is not divisible by factor {factor}")
            if factor > 1 and factor not in self.downsample_factors:
                raise ValueError(f"factor f{factor} is not present in factorized export")
        self.input_size = self.patch_size // self.input_factor
        self.target_size = self.patch_size // self.target_factor
        if self.target_size < self.input_size:
            raise ValueError("target grid must be same size or finer than input grid")
        if self.target_kind == "surface" and self.target_factor != 1:
            raise ValueError("surface target kind requires --target-factor 1")
        if self.target_kind not in ("occupancy", "surface"):
            raise ValueError(f"unsupported target kind: {self.target_kind!r}")
        self.coord_channels = make_coord_channels(self.input_size) if self.coord_channels_enabled else None

        shard_rows = [row for row in read_jsonl(factorized_dir / "shard_manifest.jsonl") if row.get("split") == split]
        samples: list[tuple[str, int]] = []
        for row in shard_rows:
            for idx in range(int(row["patches"])):
                samples.append((str(row["shard"]), idx))
        if shuffle_indices:
            random.Random(seed).shuffle(samples)
        if limit and limit > 0:
            samples = samples[: int(limit)]
        if not samples:
            raise ValueError(f"no factorized samples found for split={split!r}")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def input_channels(self) -> int:
        return 1 + (3 if self.coord_channels_enabled else 0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        global _WORKER_CACHE
        if _WORKER_CACHE is None or _WORKER_CACHE.capacity != self.cache_shards:
            _WORKER_CACHE = NpzShardCache(self.cache_shards)
        shard_rel, local_idx = self.samples[index]
        arrays = _WORKER_CACHE.get(self.factorized_dir / shard_rel)
        input_occ = unpack_bool_grid(
            arrays[factor_key(self.input_factor, local_idx)],
            (self.input_size, self.input_size, self.input_size),
        )
        features: list[np.ndarray] = [input_occ[None, ...]]
        if self.coord_channels is not None:
            features.append(self.coord_channels)
        target_occ = unpack_bool_grid(
            arrays[target_key(self.target_kind, self.target_factor, local_idx)],
            (self.target_size, self.target_size, self.target_size),
        )
        return {
            "input": torch.from_numpy(np.concatenate(features, axis=0).astype(np.float32, copy=False)),
            "target": torch.from_numpy(target_occ).unsqueeze(0),
        }


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int = 8):
        super().__init__()
        groups = min(groups, out_channels)
        while groups > 1 and out_channels % groups != 0:
            groups -= 1
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OccupancyRefiner(nn.Module):
    def __init__(self, scale: int, base_channels: int = 32, blocks_per_scale: int = 1, in_channels: int = 1):
        super().__init__()
        if scale < 1 or scale & (scale - 1) != 0:
            raise ValueError(f"scale must be a power of two >=1, got {scale}")
        self.scale = int(scale)
        layers: list[nn.Module] = [nn.Conv3d(int(in_channels), base_channels, kernel_size=3, padding=1), nn.SiLU(inplace=True)]
        channels = base_channels
        current_scale = 1
        while current_scale < scale:
            layers.append(nn.ConvTranspose3d(channels, channels, kernel_size=4, stride=2, padding=1))
            layers.append(nn.SiLU(inplace=True))
            for _ in range(max(1, int(blocks_per_scale))):
                layers.append(ConvBlock(channels, channels))
            current_scale *= 2
        layers.append(ConvBlock(channels, channels))
        layers.append(nn.Conv3d(channels, 1, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_loader(dataset: Dataset, batch_size: int, workers: int, seed: int, shuffle: bool, drop_last: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": drop_last,
        "generator": generator,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def dice_loss_from_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = logits.sigmoid()
    dims = tuple(range(1, pred.dim()))
    inter = (pred * target).sum(dim=dims)
    denom = pred.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def occupancy_loss(logits: torch.Tensor, target: torch.Tensor, pos_weight: float, dice_weight: float) -> torch.Tensor:
    pos_weight_tensor = torch.tensor(float(pos_weight), device=logits.device, dtype=logits.dtype)
    loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight_tensor)
    if dice_weight > 0:
        loss = loss + float(dice_weight) * dice_loss_from_logits(logits, target)
    return loss


@torch.no_grad()
def occupancy_metrics(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    prob = logits.sigmoid()
    pred = prob.ge(float(threshold))
    truth = target.ge(0.5)
    inter = (pred & truth).sum().float()
    union = (pred | truth).sum().float().clamp_min(1.0)
    tp = inter
    fp = (pred & ~truth).sum().float()
    fn = (~pred & truth).sum().float()
    precision = tp / (tp + fp).clamp_min(1.0)
    recall = tp / (tp + fn).clamp_min(1.0)
    return {
        "iou": float((inter / union).detach().cpu().item()),
        "precision": float(precision.detach().cpu().item()),
        "recall": float(recall.detach().cpu().item()),
        "target_fill": float(target.mean().detach().cpu().item()),
        "pred_fill": float(pred.float().mean().detach().cpu().item()),
        "prob_mean": float(prob.mean().detach().cpu().item()),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    step: int,
    args: argparse.Namespace,
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "args": jsonable_args(args),
            "metrics": metrics,
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a factorized coarse-to-fine occupancy refiner.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-factor", type=int, default=8)
    parser.add_argument("--target-factor", type=int, default=4)
    parser.add_argument("--target-kind", choices=("occupancy", "surface"), default="occupancy")
    parser.add_argument("--coord-channels", action="store_true")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-shards", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--blocks-per-scale", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pos-weight", type=float, default=4.0)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-model-only", action="store_true")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = FactorizedOccupancyPairDataset(
        args.factorized_dir,
        "train",
        args.input_factor,
        args.target_factor,
        target_kind=args.target_kind,
        cache_shards=args.cache_shards,
        limit=args.train_limit,
        seed=args.seed,
        shuffle_indices=True,
        coord_channels=args.coord_channels,
    )
    val_set = FactorizedOccupancyPairDataset(
        args.factorized_dir,
        "val",
        args.input_factor,
        args.target_factor,
        target_kind=args.target_kind,
        cache_shards=args.cache_shards,
        limit=args.val_limit,
        seed=args.seed,
        shuffle_indices=False,
        coord_channels=args.coord_channels,
    )
    scale = train_set.target_size // train_set.input_size
    model = OccupancyRefiner(scale, args.base_channels, args.blocks_per_scale, train_set.input_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    step = 0
    resume_info: dict[str, Any] | None = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        checkpoint_step = int(checkpoint.get("step", 0))
        step = 0 if args.resume_model_only else checkpoint_step
        if not args.resume_model_only:
            if "optimizer" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if "scaler" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler"])
        resume_info = {
            "path": str(args.resume),
            "checkpoint_step": checkpoint_step,
            "start_step": step,
            "model_only": bool(args.resume_model_only),
        }

    train_loader = make_loader(train_set, args.batch_size, args.workers, args.seed, shuffle=True, drop_last=True)
    val_loader = make_loader(val_set, args.batch_size, max(0, min(args.workers, 4)), args.seed + 1, shuffle=False, drop_last=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"
    config = {
        "args": jsonable_args(args),
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "train_size": len(train_set),
        "val_size": len(val_set),
        "patch_size": train_set.patch_size,
        "input_size": train_set.input_size,
        "input_channels": train_set.input_channels,
        "target_size": train_set.target_size,
        "target_kind": train_set.target_kind,
        "scale": scale,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "resume": resume_info,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "config", **config}, ensure_ascii=False, sort_keys=True), flush=True)

    start = time.perf_counter()
    train_iter = iter(train_loader)
    best_val_iou = float("-inf")
    while step < args.steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        step += 1
        x = batch["input"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(x)
            loss = occupancy_loss(logits, target, args.pos_weight, args.dice_weight)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0 or step == 1:
            elapsed = time.perf_counter() - start
            row = {
                "event": "train",
                "step": step,
                "loss": float(loss.detach().cpu().item()),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": elapsed,
                "steps_per_second": step / max(elapsed, 1e-9),
                "max_cuda_mem_gb": torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0,
                **occupancy_metrics(logits.detach(), target),
            }
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)

        if args.val_every and step % args.val_every == 0:
            model.eval()
            val_rows = []
            val_iter = iter(val_loader)
            with torch.no_grad():
                for _ in range(args.val_batches):
                    try:
                        val_batch = next(val_iter)
                    except StopIteration:
                        break
                    val_x = val_batch["input"].to(device, non_blocking=True)
                    val_target = val_batch["target"].to(device, non_blocking=True)
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_x)
                        val_loss = occupancy_loss(val_logits, val_target, args.pos_weight, args.dice_weight)
                    val_rows.append({"loss": float(val_loss.detach().cpu().item()), **occupancy_metrics(val_logits, val_target)})
            model.train()
            avg = average_dict(val_rows)
            row = {"event": "val", "step": step, **{f"val_{key}": value for key, value in avg.items()}}
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
            val_iou = row.get("val_iou")
            if val_iou is not None and math.isfinite(float(val_iou)) and float(val_iou) > best_val_iou:
                best_val_iou = float(val_iou)
                save_checkpoint(
                    args.output_dir / "checkpoint_best_iou.pt",
                    model,
                    optimizer,
                    scaler,
                    step,
                    args,
                    {"step": step, "best_val_iou": best_val_iou, "val": row},
                )
                best_row = {"event": "best", "step": step, "best_val_iou": best_val_iou}
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(best_row, ensure_ascii=False, sort_keys=True) + "\n")
                print(json.dumps(best_row, ensure_ascii=False, sort_keys=True), flush=True)

        if args.save_every and step % args.save_every == 0:
            save_checkpoint(args.output_dir / f"checkpoint_step_{step:07d}.pt", model, optimizer, scaler, step, args, {"step": step})

    save_checkpoint(args.output_dir / "checkpoint_last.pt", model, optimizer, scaler, step, args, {"step": step})
    print(json.dumps({"event": "done", "step": step, "output_dir": str(args.output_dir)}, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
