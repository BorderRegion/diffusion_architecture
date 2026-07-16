from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from .train_autoencoder import average_dict, jsonable_args
from .train_factorized_cell_refiner import (
    ResidualBlock,
    cell_loss,
    cell_logits_to_dense,
    cell_target_from_dense,
    dense_metrics,
    make_loader,
    parse_thresholds,
    threshold_tag,
)
from .train_factorized_occupancy import NpzShardCache, factor_key, make_coord_channels, read_jsonl, target_key, unpack_bool_grid
from .summarize_factorized_token_conditions import (
    fill_bucket as manifest_fill_bucket,
    footprint_bucket as manifest_footprint_bucket,
    height_bucket as manifest_height_bucket,
    normalize_crop_kind,
)


_WORKER_CACHE: NpzShardCache | None = None


def _filter_values(value: str | None) -> set[str]:
    if value is None:
        return set()
    values = {item.strip() for item in str(value).split(",") if item.strip()}
    if not values or values & {"*", "any", "all", "none"}:
        return set()
    return values


def _matches_manifest_filters(
    row: dict[str, Any],
    fill_buckets: set[str],
    crop_kinds: set[str],
    footprint_buckets: set[str],
    height_buckets: set[str],
) -> bool:
    if fill_buckets and manifest_fill_bucket(float(row.get("fill_ratio", 0.0))) not in fill_buckets:
        return False
    if crop_kinds and normalize_crop_kind(str(row.get("crop_kind") or "other")) not in crop_kinds:
        return False
    if footprint_buckets and manifest_footprint_bucket(row) not in footprint_buckets:
        return False
    if height_buckets and manifest_height_bucket(row) not in height_buckets:
        return False
    return True


class JointFactorizedCellDataset(Dataset):
    def __init__(
        self,
        factorized_dir: Path,
        split: str,
        input_factor: int,
        target_factor: int = 1,
        cache_shards: int = 2,
        limit: int = 0,
        seed: int = 1234,
        shuffle_indices: bool = False,
        coord_channels: bool = False,
        fill_bucket_filter: str = "",
        crop_kind_filter: str = "",
        footprint_bucket_filter: str = "",
        height_bucket_filter: str = "",
    ):
        self.factorized_dir = factorized_dir
        self.split = split
        self.input_factor = int(input_factor)
        self.target_factor = int(target_factor)
        self.cache_shards = int(cache_shards)
        self.summary = json.loads((factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.summary["patch_size"])
        self.downsample_factors = [int(v) for v in self.summary.get("downsample_factors", [])]
        if self.target_factor != 1:
            raise ValueError("joint occupancy/surface refiner currently requires --target-factor 1")
        if self.input_factor <= self.target_factor:
            raise ValueError("input_factor must be coarser than target_factor")
        if self.input_factor % self.target_factor != 0:
            raise ValueError("input_factor must be divisible by target_factor")
        if self.input_factor not in self.downsample_factors:
            raise ValueError(f"factor f{self.input_factor} is not present in factorized export")
        self.input_size = self.patch_size // self.input_factor
        self.target_size = self.patch_size // self.target_factor
        self.scale = self.target_size // self.input_size
        self.coord_channels_enabled = bool(coord_channels)
        self.coord_channels = make_coord_channels(self.input_size) if self.coord_channels_enabled else None
        fill_buckets = _filter_values(fill_bucket_filter)
        crop_kinds = _filter_values(crop_kind_filter)
        footprint_buckets = _filter_values(footprint_bucket_filter)
        height_buckets = _filter_values(height_bucket_filter)
        self.filter_summary: dict[str, Any] = {
            "fill_bucket": sorted(fill_buckets),
            "crop_kind": sorted(crop_kinds),
            "footprint_bucket": sorted(footprint_buckets),
            "height_bucket": sorted(height_buckets),
        }
        allowed_samples: set[tuple[str, int]] | None = None
        if fill_buckets or crop_kinds or footprint_buckets or height_buckets:
            patch_manifest_path = factorized_dir / "patch_manifest.jsonl"
            if not patch_manifest_path.exists():
                raise ValueError(f"{patch_manifest_path} is required for filtered cell-refiner datasets")
            allowed_samples = set()
            condition_counts: Counter[tuple[str, str, str, str]] = Counter()
            split_rows = 0
            matched_rows = 0
            for row in read_jsonl(patch_manifest_path):
                if str(row.get("split")) != str(split):
                    continue
                split_rows += 1
                condition = (
                    manifest_fill_bucket(float(row.get("fill_ratio", 0.0))),
                    normalize_crop_kind(str(row.get("crop_kind") or "other")),
                    manifest_footprint_bucket(row),
                    manifest_height_bucket(row),
                )
                condition_counts[condition] += 1
                if not _matches_manifest_filters(row, fill_buckets, crop_kinds, footprint_buckets, height_buckets):
                    continue
                shard = row.get("factorized_shard")
                local_idx = row.get("factorized_local_index")
                if shard is None or local_idx is None:
                    raise ValueError("filtered manifest rows must contain factorized_shard and factorized_local_index")
                allowed_samples.add((str(shard), int(local_idx)))
                matched_rows += 1
            self.filter_summary.update(
                {
                    "split_rows": split_rows,
                    "matched_rows": matched_rows,
                    "top_conditions": [
                        {
                            "fill": key[0],
                            "crop": key[1],
                            "footprint": key[2],
                            "height": key[3],
                            "count": int(count),
                        }
                        for key, count in condition_counts.most_common(20)
                    ],
                }
            )

        shard_rows = [row for row in read_jsonl(factorized_dir / "shard_manifest.jsonl") if row.get("split") == split]
        samples: list[tuple[str, int]] = []
        for row in shard_rows:
            for idx in range(int(row["patches"])):
                if allowed_samples is not None and (str(row["shard"]), idx) not in allowed_samples:
                    continue
                samples.append((str(row["shard"]), idx))
        if shuffle_indices:
            random.Random(seed).shuffle(samples)
        if limit and limit > 0:
            samples = samples[: int(limit)]
        if not samples:
            raise ValueError(f"no factorized samples found for split={split!r} with filters={self.filter_summary}")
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
        occ = unpack_bool_grid(
            arrays[target_key("occupancy", self.target_factor, local_idx)],
            (self.target_size, self.target_size, self.target_size),
        )
        surface = unpack_bool_grid(
            arrays[target_key("surface", self.target_factor, local_idx)],
            (self.target_size, self.target_size, self.target_size),
        )
        features: list[np.ndarray] = [coarse[None, ...]]
        if self.coord_channels is not None:
            features.append(self.coord_channels)
        return {
            "input": torch.from_numpy(np.concatenate(features, axis=0).astype(np.float32, copy=False)),
            "target_occ_cells": torch.from_numpy(cell_target_from_dense(occ, self.input_size, self.scale)),
            "target_surface_cells": torch.from_numpy(cell_target_from_dense(surface, self.input_size, self.scale)),
            "target_occ_dense": torch.from_numpy(occ).unsqueeze(0),
            "target_surface_dense": torch.from_numpy(surface).unsqueeze(0),
        }


class JointCellPatternRefiner(nn.Module):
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
        self.occ_head = nn.Conv3d(channels, self.scale**3, kernel_size=1)
        self.surface_head = nn.Conv3d(channels, self.scale**3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.blocks(self.stem(x))
        return self.occ_head(features), self.surface_head(features)


def init_from_single_checkpoint(
    model: JointCellPatternRefiner,
    path: Path,
    head_name: str,
    load_backbone: bool,
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint["model"]
    target_state = model.state_dict()
    loaded: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for key, value in state.items():
        mapped_key = key
        if key.startswith("head."):
            mapped_key = f"{head_name}.{key[len('head.'):]}"
        elif not load_backbone:
            skipped.append(key)
            continue
        if mapped_key in target_state and tuple(target_state[mapped_key].shape) == tuple(value.shape):
            loaded[mapped_key] = value
        else:
            skipped.append(key)
    incompatible = model.load_state_dict(loaded, strict=False)
    return {
        "path": str(path),
        "head_name": head_name,
        "load_backbone": bool(load_backbone),
        "checkpoint_step": int(checkpoint.get("step", 0)),
        "loaded_keys": len(loaded),
        "skipped_keys": skipped[:80],
        "skipped_key_count": len(skipped),
        "missing_keys": list(incompatible.missing_keys)[:80],
        "missing_key_count": len(incompatible.missing_keys),
    }


def consistency_loss(occ_logits: torch.Tensor, surface_logits: torch.Tensor) -> torch.Tensor:
    occ_prob = occ_logits.sigmoid()
    surface_prob = surface_logits.sigmoid()
    return F.relu(surface_prob - occ_prob).mean()


def softgate_logits_to_dense(
    occ_logits: torch.Tensor,
    surface_logits: torch.Tensor,
    scale: int,
    gate_floor: float,
) -> torch.Tensor:
    occ_prob = cell_logits_to_dense(occ_logits, scale).sigmoid()
    surface_prob = cell_logits_to_dense(surface_logits, scale).sigmoid()
    return occ_prob * (float(gate_floor) + (1.0 - float(gate_floor)) * surface_prob)


@torch.no_grad()
def dense_score_metrics(
    score: torch.Tensor,
    target_dense: torch.Tensor,
    threshold: float,
) -> dict[str, float]:
    pred = score.ge(float(threshold))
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
        "prob_mean": float(score.mean().detach().cpu().item()),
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
            "model_type": "joint_cell_pattern",
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a joint occupancy+surface fK cell-pattern refiner.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-factor", type=int, default=2)
    parser.add_argument("--target-factor", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-shards", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=96)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--coord-channels", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--occ-pos-weight", type=float, default=2.0)
    parser.add_argument("--surface-pos-weight", type=float, default=2.0)
    parser.add_argument("--occ-dice-weight", type=float, default=0.5)
    parser.add_argument("--surface-dice-weight", type=float, default=0.5)
    parser.add_argument("--surface-loss-weight", type=float, default=0.75)
    parser.add_argument("--consistency-weight", type=float, default=0.25)
    parser.add_argument("--inactive-weight", type=float, default=0.25)
    parser.add_argument("--dice-restrict-to-budget", action="store_true")
    parser.add_argument("--softgate-floor", type=float, default=0.6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--val-batches", type=int, default=12)
    parser.add_argument("--val-thresholds", default="0.45,0.5,0.55")
    parser.add_argument("--save-every", type=int, default=800)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--init-occupancy", type=Path)
    parser.add_argument("--init-surface", type=Path)
    args = parser.parse_args(argv)
    args.model_type = "joint_cell_pattern"
    val_thresholds = parse_thresholds(args.val_thresholds)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = JointFactorizedCellDataset(
        args.factorized_dir,
        "train",
        args.input_factor,
        args.target_factor,
        cache_shards=args.cache_shards,
        limit=args.train_limit,
        seed=args.seed,
        shuffle_indices=True,
        coord_channels=args.coord_channels,
    )
    val_set = JointFactorizedCellDataset(
        args.factorized_dir,
        "val",
        args.input_factor,
        args.target_factor,
        cache_shards=args.cache_shards,
        limit=args.val_limit,
        seed=args.seed,
        shuffle_indices=False,
        coord_channels=args.coord_channels,
    )
    model = JointCellPatternRefiner(train_set.scale, args.base_channels, args.blocks, train_set.input_channels).to(device)
    init_info: dict[str, Any] = {}
    if args.init_occupancy:
        init_info["occupancy"] = init_from_single_checkpoint(model, args.init_occupancy, "occ_head", load_backbone=True)
    if args.init_surface:
        init_info["surface"] = init_from_single_checkpoint(model, args.init_surface, "surface_head", load_backbone=not bool(args.init_occupancy))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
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
        "scale": train_set.scale,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "init": init_info,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "config", **config}, ensure_ascii=False, sort_keys=True), flush=True)

    step = 0
    best_val_softgate_iou = float("-inf")
    start = time.perf_counter()
    train_iter = iter(train_loader)
    while step < int(args.steps):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        step += 1
        x = batch["input"].to(device, non_blocking=True)
        target_occ_cells = batch["target_occ_cells"].to(device, non_blocking=True)
        target_surface_cells = batch["target_surface_cells"].to(device, non_blocking=True)
        target_occ_dense = batch["target_occ_dense"].to(device, non_blocking=True)
        target_surface_dense = batch["target_surface_dense"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            occ_logits, surface_logits = model(x)
            occ_loss = cell_loss(
                occ_logits,
                target_occ_cells,
                x,
                args.occ_pos_weight,
                args.occ_dice_weight,
                args.inactive_weight,
                args.dice_restrict_to_budget,
            )
            surface_loss = cell_loss(
                surface_logits,
                target_surface_cells,
                x,
                args.surface_pos_weight,
                args.surface_dice_weight,
                args.inactive_weight,
                args.dice_restrict_to_budget,
            )
            consistency = consistency_loss(occ_logits, surface_logits)
            loss = occ_loss + float(args.surface_loss_weight) * surface_loss + float(args.consistency_weight) * consistency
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
                "occ_loss": float(occ_loss.detach().cpu().item()),
                "surface_loss": float(surface_loss.detach().cpu().item()),
                "consistency_loss": float(consistency.detach().cpu().item()),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": elapsed,
                "steps_per_second": step / max(elapsed, 1e-9),
                "max_cuda_mem_gb": torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0,
                **{f"occ_{key}": value for key, value in dense_metrics(occ_logits.detach(), target_occ_dense, train_set.scale).items()},
                **{f"surface_{key}": value for key, value in dense_metrics(surface_logits.detach(), target_surface_dense, train_set.scale).items()},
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
                    val_occ_cells = val_batch["target_occ_cells"].to(device, non_blocking=True)
                    val_surface_cells = val_batch["target_surface_cells"].to(device, non_blocking=True)
                    val_occ_dense = val_batch["target_occ_dense"].to(device, non_blocking=True)
                    val_surface_dense = val_batch["target_surface_dense"].to(device, non_blocking=True)
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_occ_logits, val_surface_logits = model(val_x)
                        val_occ_loss = cell_loss(
                            val_occ_logits,
                            val_occ_cells,
                            val_x,
                            args.occ_pos_weight,
                            args.occ_dice_weight,
                            args.inactive_weight,
                            args.dice_restrict_to_budget,
                        )
                        val_surface_loss = cell_loss(
                            val_surface_logits,
                            val_surface_cells,
                            val_x,
                            args.surface_pos_weight,
                            args.surface_dice_weight,
                            args.inactive_weight,
                            args.dice_restrict_to_budget,
                        )
                        val_consistency = consistency_loss(val_occ_logits, val_surface_logits)
                        val_loss = val_occ_loss + float(args.surface_loss_weight) * val_surface_loss + float(args.consistency_weight) * val_consistency
                    for threshold in val_thresholds:
                        soft_score = softgate_logits_to_dense(val_occ_logits, val_surface_logits, val_set.scale, args.softgate_floor)
                        val_rows_by_threshold[threshold].append(
                            {
                                "loss": float(val_loss.detach().cpu().item()),
                                "occ_loss": float(val_occ_loss.detach().cpu().item()),
                                "surface_loss": float(val_surface_loss.detach().cpu().item()),
                                "consistency_loss": float(val_consistency.detach().cpu().item()),
                                **{f"occ_{key}": value for key, value in dense_metrics(val_occ_logits, val_occ_dense, val_set.scale, threshold=threshold).items()},
                                **{
                                    f"surface_{key}": value
                                    for key, value in dense_metrics(val_surface_logits, val_surface_dense, val_set.scale, threshold=threshold).items()
                                },
                                **{f"softgate_{key}": value for key, value in dense_score_metrics(soft_score, val_occ_dense, threshold=threshold).items()},
                            }
                        )
            model.train()
            threshold_avgs = {threshold: average_dict(rows) for threshold, rows in val_rows_by_threshold.items()}
            best_threshold, avg = max(threshold_avgs.items(), key=lambda item: float(item[1].get("softgate_iou", float("-inf"))))
            row = {
                "event": "val",
                "step": step,
                "val_threshold": float(best_threshold),
                "val_softgate_floor": float(args.softgate_floor),
                **{f"val_{key}": value for key, value in avg.items()},
            }
            for threshold, threshold_avg in threshold_avgs.items():
                tag = threshold_tag(threshold)
                for key, value in threshold_avg.items():
                    row[f"val_{tag}_{key}"] = value
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
            val_softgate_iou = row.get("val_softgate_iou")
            if val_softgate_iou is not None and math.isfinite(float(val_softgate_iou)) and float(val_softgate_iou) > best_val_softgate_iou:
                best_val_softgate_iou = float(val_softgate_iou)
                save_checkpoint(
                    args.output_dir / "checkpoint_best_softgate_iou.pt",
                    model,
                    optimizer,
                    scaler,
                    step,
                    args,
                    {"step": step, "best_val_softgate_iou": best_val_softgate_iou, "val": row},
                )
                best_row = {"event": "best", "step": step, "best_val_softgate_iou": best_val_softgate_iou}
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
