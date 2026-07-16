from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .train_autoencoder import average_dict, jsonable_args
from .train_factorized_occupancy import NpzShardCache, factor_key, make_coord_channels, read_jsonl, target_key, unpack_bool_grid


_WORKER_CACHE: NpzShardCache | None = None


def cell_target_from_dense(target: np.ndarray, input_size: int, scale: int) -> np.ndarray:
    cells = target.reshape(input_size, scale, input_size, scale, input_size, scale)
    cells = cells.transpose(1, 3, 5, 0, 2, 4)
    return cells.reshape(scale**3, input_size, input_size, input_size).astype(np.float32, copy=False)


def cell_logits_to_dense(logits: torch.Tensor, scale: int) -> torch.Tensor:
    batch, channels, input_size, _, _ = logits.shape
    if channels != scale**3:
        raise ValueError(f"expected {scale**3} channels for scale={scale}, got {channels}")
    dense = logits.reshape(batch, scale, scale, scale, input_size, input_size, input_size)
    dense = dense.permute(0, 4, 1, 5, 2, 6, 3).reshape(batch, 1, input_size * scale, input_size * scale, input_size * scale)
    return dense


class FactorizedCellDataset(Dataset):
    def __init__(
        self,
        factorized_dir: Path,
        split: str,
        input_factor: int,
        target_factor: int,
        cache_shards: int = 2,
        limit: int = 0,
        seed: int = 1234,
        shuffle_indices: bool = False,
        coord_channels: bool = False,
        target_kind: str = "occupancy",
    ):
        self.factorized_dir = factorized_dir
        self.split = split
        self.input_factor = int(input_factor)
        self.target_factor = int(target_factor)
        self.target_kind = str(target_kind)
        self.cache_shards = int(cache_shards)
        self.summary = json.loads((factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.summary["patch_size"])
        self.downsample_factors = [int(v) for v in self.summary.get("downsample_factors", [])]
        if self.input_factor <= self.target_factor:
            raise ValueError("input_factor must be coarser than target_factor")
        if self.input_factor % self.target_factor != 0:
            raise ValueError("input_factor must be divisible by target_factor")
        if self.input_factor not in self.downsample_factors:
            raise ValueError(f"factor f{self.input_factor} is not present in factorized export")
        if self.target_kind == "surface" and self.target_factor != 1:
            raise ValueError("surface target kind requires --target-factor 1")
        if self.target_kind not in ("occupancy", "surface"):
            raise ValueError(f"unsupported target kind: {self.target_kind!r}")
        self.input_size = self.patch_size // self.input_factor
        self.target_size = self.patch_size // self.target_factor
        self.scale = self.target_size // self.input_size
        self.coord_channels_enabled = bool(coord_channels)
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
        coarse = unpack_bool_grid(
            arrays[factor_key(self.input_factor, local_idx)],
            (self.input_size, self.input_size, self.input_size),
        )
        target = unpack_bool_grid(
            arrays[target_key(self.target_kind, self.target_factor, local_idx)],
            (self.target_size, self.target_size, self.target_size),
        )
        features: list[np.ndarray] = [coarse[None, ...]]
        if self.coord_channels is not None:
            features.append(self.coord_channels)
        return {
            "input": torch.from_numpy(np.concatenate(features, axis=0).astype(np.float32, copy=False)),
            "target_cells": torch.from_numpy(cell_target_from_dense(target, self.input_size, self.scale)),
            "target_dense": torch.from_numpy(target).unsqueeze(0),
        }


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        groups = min(groups, channels)
        while groups > 1 and channels % groups != 0:
            groups -= 1
        self.net = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class CellPatternRefiner(nn.Module):
    def __init__(self, scale: int, base_channels: int = 96, blocks: int = 6, in_channels: int = 1):
        super().__init__()
        self.scale = int(scale)
        self.cell_scale = int(scale)
        self.in_channels = int(in_channels)
        channels = int(base_channels)
        self.stem = nn.Sequential(
            nn.Conv3d(self.in_channels, channels, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(max(1, int(blocks)))])
        self.head = nn.Conv3d(channels, self.scale**3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.stem(x)))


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


def dice_loss_from_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    pred = logits.sigmoid()
    if mask is not None:
        mask_float = mask.to(dtype=pred.dtype)
        pred = pred * mask_float
        target = target * mask_float
    dims = tuple(range(1, pred.dim()))
    inter = (pred * target).sum(dim=dims)
    denom = pred.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def expand_budget_mask(budget_source: torch.Tensor, target_shape: torch.Size | tuple[int, ...]) -> torch.Tensor:
    mask = budget_source.gt(0.5)
    if mask.dim() >= 5 and int(mask.shape[1]) != 1:
        mask = mask[:, :1]
    target_d, target_h, target_w = (int(target_shape[-3]), int(target_shape[-2]), int(target_shape[-1]))
    if tuple(mask.shape[-3:]) == (target_d, target_h, target_w):
        return mask
    scale_d = target_d // int(mask.shape[-3])
    scale_h = target_h // int(mask.shape[-2])
    scale_w = target_w // int(mask.shape[-1])
    if (
        scale_d < 1
        or scale_h < 1
        or scale_w < 1
        or int(mask.shape[-3]) * scale_d != target_d
        or int(mask.shape[-2]) * scale_h != target_h
        or int(mask.shape[-1]) * scale_w != target_w
    ):
        raise ValueError(f"cannot expand budget mask from {tuple(mask.shape[-3:])} to {(target_d, target_h, target_w)}")
    return mask.repeat_interleave(scale_d, dim=-3).repeat_interleave(scale_h, dim=-2).repeat_interleave(scale_w, dim=-1)


def cell_loss(
    logits: torch.Tensor,
    target_cells: torch.Tensor,
    input_occ: torch.Tensor,
    pos_weight: float,
    dice_weight: float,
    inactive_weight: float,
    dice_restrict_to_budget: bool = False,
) -> torch.Tensor:
    pos_weight_tensor = torch.tensor(float(pos_weight), device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target_cells, pos_weight=pos_weight_tensor, reduction="none")
    input_mask = input_occ[:, :1]
    cell_weight = torch.where(input_mask.gt(0.5), torch.ones_like(input_mask), torch.full_like(input_mask, float(inactive_weight)))
    loss = (bce * cell_weight).mean()
    if dice_weight > 0:
        dense_logits = cell_logits_to_dense(logits, int(round(logits.shape[1] ** (1.0 / 3.0))))
        target_dense = cell_logits_to_dense(target_cells, int(round(logits.shape[1] ** (1.0 / 3.0))))
        dice_mask = expand_budget_mask(input_mask, dense_logits.shape) if dice_restrict_to_budget else None
        loss = loss + float(dice_weight) * dice_loss_from_logits(dense_logits, target_dense, mask=dice_mask)
    return loss


@torch.no_grad()
def dense_metrics(
    logits: torch.Tensor,
    target_dense: torch.Tensor,
    scale: int,
    threshold: float = 0.5,
    budget_source: torch.Tensor | None = None,
    restrict_to_budget: bool = False,
) -> dict[str, float]:
    dense_logits = cell_logits_to_dense(logits, scale)
    prob = dense_logits.sigmoid()
    pred = prob.ge(float(threshold))
    if restrict_to_budget:
        if budget_source is None:
            raise ValueError("budget restriction requires budget_source")
        pred &= expand_budget_mask(budget_source, pred.shape)
    truth = target_dense.ge(0.5)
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
        "target_fill": float(target_dense.mean().detach().cpu().item()),
        "pred_fill": float(pred.float().mean().detach().cpu().item()),
        "prob_mean": float(prob.mean().detach().cpu().item()),
    }


def parse_thresholds(value: str) -> list[float]:
    thresholds = [float(item.strip()) for item in str(value).split(",") if item.strip()]
    if not thresholds:
        raise ValueError("--val-thresholds must contain at least one threshold")
    return thresholds


def threshold_tag(value: float) -> str:
    return f"t{int(round(float(value) * 100)):03d}"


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


def load_matching_backbone(model: nn.Module, checkpoint_state: dict[str, torch.Tensor]) -> dict[str, Any]:
    model_state = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for key, value in checkpoint_state.items():
        if key.startswith("head."):
            skipped.append(key)
            continue
        if key not in model_state or tuple(model_state[key].shape) != tuple(value.shape):
            skipped.append(key)
            continue
        compatible[key] = value
    incompatible = model.load_state_dict(compatible, strict=False)
    return {
        "loaded_keys": len(compatible),
        "skipped_keys": skipped[:50],
        "skipped_key_count": len(skipped),
        "missing_keys": list(incompatible.missing_keys)[:50],
        "missing_key_count": len(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train an fK cell-pattern occupancy refiner.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-factor", type=int, default=4)
    parser.add_argument("--target-factor", type=int, default=1)
    parser.add_argument("--target-kind", choices=("occupancy", "surface"), default="occupancy")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-shards", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=96)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--coord-channels", action="store_true")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pos-weight", type=float, default=2.0)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--inactive-weight", type=float, default=0.25)
    parser.add_argument("--dice-restrict-to-budget", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--val-thresholds", default="0.5")
    parser.add_argument("--val-restrict-to-budget", action="store_true")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-model-only", action="store_true")
    parser.add_argument("--resume-backbone-only", action="store_true")
    args = parser.parse_args(argv)
    args.model_type = "cell_pattern"
    val_thresholds = parse_thresholds(args.val_thresholds)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = FactorizedCellDataset(
        args.factorized_dir,
        "train",
        args.input_factor,
        args.target_factor,
        cache_shards=args.cache_shards,
        limit=args.train_limit,
        seed=args.seed,
        shuffle_indices=True,
        coord_channels=args.coord_channels,
        target_kind=args.target_kind,
    )
    val_set = FactorizedCellDataset(
        args.factorized_dir,
        "val",
        args.input_factor,
        args.target_factor,
        cache_shards=args.cache_shards,
        limit=args.val_limit,
        seed=args.seed,
        shuffle_indices=False,
        coord_channels=args.coord_channels,
        target_kind=args.target_kind,
    )
    model = CellPatternRefiner(train_set.scale, args.base_channels, args.blocks, train_set.input_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    step = 0
    resume_info = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        backbone_info = None
        if args.resume_backbone_only:
            backbone_info = load_matching_backbone(model, checkpoint["model"])
        else:
            model.load_state_dict(checkpoint["model"])
        checkpoint_step = int(checkpoint.get("step", 0))
        if not (args.resume_model_only or args.resume_backbone_only):
            step = checkpoint_step
            if "optimizer" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if "scaler" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler"])
        resume_info = {
            "path": str(args.resume),
            "checkpoint_step": checkpoint_step,
            "start_step": step,
            "model_only": bool(args.resume_model_only),
            "backbone_only": bool(args.resume_backbone_only),
            "backbone_info": backbone_info,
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
        "target_size": train_set.target_size,
        "target_kind": train_set.target_kind,
        "scale": train_set.scale,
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
        target_cells = batch["target_cells"].to(device, non_blocking=True)
        target_dense = batch["target_dense"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(x)
            loss = cell_loss(
                logits,
                target_cells,
                x,
                args.pos_weight,
                args.dice_weight,
                args.inactive_weight,
                args.dice_restrict_to_budget,
            )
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
                **dense_metrics(logits.detach(), target_dense, train_set.scale),
            }
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)

        if args.val_every and step % args.val_every == 0:
            model.eval()
            val_rows_by_threshold: dict[float, list[dict[str, float]]] = {threshold: [] for threshold in val_thresholds}
            val_iter = iter(val_loader)
            with torch.no_grad():
                for _ in range(args.val_batches):
                    try:
                        val_batch = next(val_iter)
                    except StopIteration:
                        break
                    val_x = val_batch["input"].to(device, non_blocking=True)
                    val_target_cells = val_batch["target_cells"].to(device, non_blocking=True)
                    val_target_dense = val_batch["target_dense"].to(device, non_blocking=True)
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_x)
                        val_loss = cell_loss(
                            val_logits,
                            val_target_cells,
                            val_x,
                            args.pos_weight,
                            args.dice_weight,
                            args.inactive_weight,
                            args.dice_restrict_to_budget,
                        )
                    val_loss_value = float(val_loss.detach().cpu().item())
                    for threshold in val_thresholds:
                        val_rows_by_threshold[threshold].append(
                            {
                                "loss": val_loss_value,
                                **dense_metrics(
                                    val_logits,
                                    val_target_dense,
                                    train_set.scale,
                                    threshold=threshold,
                                    budget_source=val_x,
                                    restrict_to_budget=args.val_restrict_to_budget,
                                ),
                            }
                        )
            model.train()
            threshold_avgs = {threshold: average_dict(rows) for threshold, rows in val_rows_by_threshold.items()}
            best_threshold, avg = max(threshold_avgs.items(), key=lambda item: float(item[1].get("iou", float("-inf"))))
            row = {
                "event": "val",
                "step": step,
                "val_threshold": float(best_threshold),
                "val_restrict_to_budget": bool(args.val_restrict_to_budget),
                **{f"val_{key}": value for key, value in avg.items()},
            }
            for threshold, threshold_avg in threshold_avgs.items():
                tag = threshold_tag(threshold)
                for key, value in threshold_avg.items():
                    row[f"val_{tag}_{key}"] = value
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
