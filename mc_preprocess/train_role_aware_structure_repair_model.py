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
from torch.utils.data import Dataset

from .annotate_structure_roles import ROLE_ID, ROLE_NAMES, annotate_roles
from .train_structure_repair_model import (
    ConvBlock,
    NpzShardCache,
    average_dict,
    build_repair_features,
    corrupt_occupancy,
    jsonable_args,
    make_loader,
    read_jsonl,
    repair_loss_v2,
    repair_metrics,
)


_DENSE_CACHE: NpzShardCache | None = None
_ROLE_CACHE: NpzShardCache | None = None


def resolve_count(row: dict[str, Any]) -> int:
    return int(row.get("count", row.get("patches", row.get("samples", 0))))


def keep_split(global_idx: int, split: str) -> bool:
    slot = int(global_idx) % 20
    if split == "train":
        return slot < 18
    if split == "val":
        return slot == 18
    if split == "test":
        return slot == 19
    if split == "all":
        return True
    raise ValueError(f"unsupported split={split!r}; expected train/val/test/all")


class RoleShardedRepairDataset(Dataset):
    def __init__(
        self,
        samples_dir: Path,
        role_dir: Path,
        split: str,
        limit: int = 0,
        seed: int = 1234,
        cache_shards: int = 4,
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
        self.role_dir = Path(role_dir)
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

        dense_rows = list(read_jsonl(self.samples_dir / "shard_manifest.jsonl"))
        role_rows = list(read_jsonl(self.role_dir / "shard_manifest.jsonl"))
        role_by_source = {str(row.get("source_shard")): row for row in role_rows}
        if not role_by_source:
            raise ValueError(f"no role shard rows found in {self.role_dir}")

        samples: list[tuple[str, str, int, int]] = []
        running_index = 0
        for row_idx, dense_row in enumerate(dense_rows):
            dense_shard = str(dense_row["shard"])
            count = resolve_count(dense_row)
            start_index = int(dense_row.get("start_index", running_index))
            role_row = role_by_source.get(dense_shard)
            if role_row is None and row_idx < len(role_rows):
                role_row = role_rows[row_idx]
            if role_row is None:
                raise KeyError(f"no role shard found for dense shard {dense_shard}")
            role_shard = str(role_row["shard"])
            role_count = resolve_count(role_row)
            if role_count and role_count != count:
                raise ValueError(f"count mismatch for {dense_shard}: dense={count}, roles={role_count}")
            for local_idx in range(count):
                global_idx = int(start_index + local_idx)
                if keep_split(global_idx, split):
                    samples.append((dense_shard, role_shard, local_idx, global_idx))
            running_index = max(running_index, start_index + count)

        if shuffle_indices:
            random.Random(seed).shuffle(samples)
        if int(limit) > 0:
            samples = samples[: int(limit)]
        if not samples:
            raise ValueError(f"no role-aware samples for split={split!r}")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def input_channels(self) -> int:
        return 4 + (3 if self.coord_channels else 0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        global _DENSE_CACHE, _ROLE_CACHE
        if _DENSE_CACHE is None or _DENSE_CACHE.capacity != self.cache_shards:
            _DENSE_CACHE = NpzShardCache(self.cache_shards)
        if _ROLE_CACHE is None or _ROLE_CACHE.capacity != self.cache_shards:
            _ROLE_CACHE = NpzShardCache(self.cache_shards)

        dense_shard, role_shard, local_idx, global_idx = self.samples[int(index)]
        dense_arrays = _DENSE_CACHE.get(self.samples_dir / dense_shard)
        role_arrays = _ROLE_CACHE.get(self.role_dir / role_shard)
        dense = dense_arrays["dense"]
        roles = role_arrays["roles"]
        target = np.asarray(dense[int(local_idx)] != 0, dtype=bool)
        role_target = np.asarray(roles[int(local_idx)], dtype=np.int64)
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
            "roles": torch.from_numpy(role_target.astype(np.int64, copy=False)),
        }


class PairedGeneratedRepairDataset(Dataset):
    def __init__(
        self,
        input_npz: Path,
        target_npz: Path,
        role_npz: Path | None,
        split: str,
        repeat: int = 1,
        seed: int = 1234,
        paired_split_period: int = 5,
        limit: int = 0,
        coord_channels: bool = True,
        close_iters: int = 1,
    ):
        self.input_npz = Path(input_npz)
        self.target_npz = Path(target_npz)
        self.role_npz = Path(role_npz) if role_npz is not None else None
        self.split = str(split)
        self.repeat = max(1, int(repeat))
        self.seed = int(seed)
        self.coord_channels = bool(coord_channels)
        self.close_iters = int(close_iters)

        raw_arrays = np.load(self.input_npz, allow_pickle=False)
        target_arrays = np.load(self.target_npz, allow_pickle=False)
        try:
            self.raw = raw_arrays["dense"].astype(bool, copy=True)
            self.target = target_arrays["dense"].astype(bool, copy=True)
        finally:
            raw_arrays.close()
            target_arrays.close()
        if self.raw.shape != self.target.shape or self.raw.ndim != 4:
            raise ValueError(f"paired input/target shape mismatch: raw={self.raw.shape}, target={self.target.shape}")
        if self.role_npz is not None:
            role_arrays = np.load(self.role_npz, allow_pickle=False)
            try:
                self.roles = role_arrays["roles"].astype(np.uint8, copy=True)
            finally:
                role_arrays.close()
            if self.roles.shape != self.target.shape:
                raise ValueError(f"paired role shape mismatch: roles={self.roles.shape}, target={self.target.shape}")
        else:
            self.roles = np.stack([annotate_roles(row.astype(np.int16, copy=False)) for row in self.target], axis=0).astype(np.uint8, copy=False)

        period = max(3, int(paired_split_period))
        indices: list[int] = []
        for idx in range(int(self.raw.shape[0])):
            slot = idx % period
            if split == "train":
                keep = slot not in {0, 1}
            elif split == "val":
                keep = slot == 0
            elif split == "test":
                keep = slot == 1
            elif split == "all":
                keep = True
            else:
                raise ValueError(f"unsupported paired split={split!r}")
            if keep:
                indices.append(idx)
        random.Random(seed).shuffle(indices)
        if int(limit) > 0:
            indices = indices[: int(limit)]
        if not indices:
            raise ValueError(f"no paired generated samples for split={split!r}")
        self.indices = indices
        self.patch_size = int(self.raw.shape[1])

    def __len__(self) -> int:
        return len(self.indices) * self.repeat

    @property
    def input_channels(self) -> int:
        return 4 + (3 if self.coord_channels else 0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        idx = self.indices[int(index) % len(self.indices)]
        damaged = self.raw[idx]
        target = self.target[idx]
        changed = np.logical_xor(damaged, target)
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
            "roles": torch.from_numpy(self.roles[idx].astype(np.int64, copy=False)),
        }


class CombinedRepairDataset(Dataset):
    def __init__(self, datasets: list[Dataset]):
        self.datasets = [ds for ds in datasets if ds is not None]
        if not self.datasets:
            raise ValueError("CombinedRepairDataset needs at least one dataset")
        self.offsets: list[int] = []
        total = 0
        for ds in self.datasets:
            self.offsets.append(total)
            total += len(ds)
        self.total = total
        self.input_channels = int(getattr(self.datasets[0], "input_channels"))

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        idx = int(index)
        for ds_idx in range(len(self.datasets) - 1, -1, -1):
            offset = self.offsets[ds_idx]
            if idx >= offset:
                return self.datasets[ds_idx][idx - offset]
        return self.datasets[0][idx]


class RoleAwareStructureRepairUNet(nn.Module):
    def __init__(self, in_channels: int, base_channels: int = 24, role_classes: int = len(ROLE_NAMES)):
        super().__init__()
        c = int(base_channels)
        self.in_channels = int(in_channels)
        self.base_channels = c
        self.role_classes = int(role_classes)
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
        self.occ_head = nn.Conv3d(c, 1, 1)
        self.role_head = nn.Conv3d(c, self.role_classes, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        mid = self.mid(self.down3(e3))
        d3 = self.dec3(torch.cat([self.up3(mid), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.occ_head(d1), self.role_head(d1)


def role_ce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    exterior_weight: float,
    nonexterior_weight: float,
    architectural_weight: float,
    opening_damage_weight: float,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, target.long(), reduction="none")
    weights = torch.full_like(ce, float(exterior_weight))
    nonexterior = target.ne(int(ROLE_ID["exterior_air"]))
    weights = torch.where(nonexterior, torch.full_like(weights, float(nonexterior_weight)), weights)
    arch = (
        target.eq(int(ROLE_ID["roof_edge"]))
        | target.eq(int(ROLE_ID["overhang"]))
        | target.eq(int(ROLE_ID["support"]))
        | target.eq(int(ROLE_ID["trim_surface"]))
    )
    opening_damage = target.eq(int(ROLE_ID["opening_air"])) | target.eq(int(ROLE_ID["damage_gap_air"]))
    weights = weights + arch.to(weights.dtype) * float(architectural_weight)
    weights = weights + opening_damage.to(weights.dtype) * float(opening_damage_weight)
    return (ce * weights).sum() / weights.sum().clamp_min(1.0)


@torch.no_grad()
def role_metrics(logits: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred = logits.argmax(dim=1)
    out: dict[str, float] = {
        "role_acc": float((pred == target).float().mean().detach().cpu().item()),
    }
    masks = {
        "role_nonexterior_acc": target.ne(int(ROLE_ID["exterior_air"])),
        "role_occupied_acc": target.ge(int(ROLE_ID["body_core"])),
        "role_arch_acc": (
            target.eq(int(ROLE_ID["roof_edge"]))
            | target.eq(int(ROLE_ID["overhang"]))
            | target.eq(int(ROLE_ID["support"]))
            | target.eq(int(ROLE_ID["trim_surface"]))
        ),
        "role_opening_damage_acc": target.eq(int(ROLE_ID["opening_air"])) | target.eq(int(ROLE_ID["damage_gap_air"])),
    }
    for key, mask in masks.items():
        if bool(mask.any()):
            out[key] = float((pred[mask] == target[mask]).float().mean().detach().cpu().item())
        else:
            out[key] = 0.0
    out["pred_arch_ratio"] = float(
        (
            pred.eq(int(ROLE_ID["roof_edge"]))
            | pred.eq(int(ROLE_ID["overhang"]))
            | pred.eq(int(ROLE_ID["support"]))
            | pred.eq(int(ROLE_ID["trim_surface"]))
        )
        .float()
        .mean()
        .detach()
        .cpu()
        .item()
    )
    out["target_arch_ratio"] = float(masks["role_arch_acc"].float().mean().detach().cpu().item())
    return out


def make_dataset(args: argparse.Namespace, split: str, limit: int, shuffle: bool) -> Dataset:
    datasets: list[Dataset] = []
    if not bool(args.skip_base_dataset):
        if args.samples_dir is None or args.role_dir is None:
            raise ValueError("--samples-dir and --role-dir are required unless --skip-base-dataset is set")
        base_ds = RoleShardedRepairDataset(
            args.samples_dir,
            args.role_dir,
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
        datasets.append(base_ds)
    if args.paired_input_npz is not None and args.paired_target_npz is not None:
        paired_repeat = int(args.paired_repeat if split == args.train_split else args.paired_val_repeat)
        paired_limit = int(args.paired_train_limit if split == args.train_split else args.paired_val_limit)
        datasets.append(
            PairedGeneratedRepairDataset(
                args.paired_input_npz,
                args.paired_target_npz,
                args.paired_role_npz,
                split=split,
                repeat=paired_repeat,
                seed=int(args.seed) + (17 if split == args.train_split else 1017),
                paired_split_period=int(args.paired_split_period),
                limit=paired_limit,
                coord_channels=bool(args.coord_channels),
                close_iters=int(args.close_hint_iters),
            )
        )
    if not datasets:
        raise ValueError("no datasets configured; provide base --samples-dir/--role-dir or paired input/target npz")
    if len(datasets) == 1:
        return datasets[0]
    return CombinedRepairDataset(datasets)


@torch.no_grad()
def validate(model: nn.Module, loader: Any, device: torch.device, threshold: float, max_batches: int) -> dict[str, float]:
    model.eval()
    rows = []
    for batch_idx, batch in enumerate(loader):
        if int(max_batches) > 0 and batch_idx >= int(max_batches):
            break
        x = batch["input"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        damaged = batch["damaged"].to(device, non_blocking=True)
        roles = batch["roles"].to(device, non_blocking=True)
        occ_logits, role_logits = model(x)
        row = repair_metrics(occ_logits, target, damaged, threshold)
        row.update(role_metrics(role_logits, roles))
        rows.append(row)
    return average_dict(rows)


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
            "step": int(step),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "args": jsonable_args(args),
            "metrics": metrics,
            "role_names": ROLE_NAMES,
            "model_kind": "role_aware_structure_repair_unet",
        },
        path,
    )


def train(args: argparse.Namespace) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    random.seed(int(args.seed))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_ds = make_dataset(args, args.train_split, int(args.train_limit), True)
    val_ds = make_dataset(args, args.val_split, int(args.val_limit), False)
    input_channels = int(getattr(train_ds, "input_channels"))
    model = RoleAwareStructureRepairUNet(input_channels, int(args.base_channels), len(ROLE_NAMES)).to(device)
    train_loader = make_loader(train_ds, int(args.batch_size), int(args.workers), int(args.seed), True)
    val_loader = make_loader(val_ds, int(args.val_batch_size or args.batch_size), int(args.workers), int(args.seed) + 1, False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and not bool(args.no_amp)))

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        if not bool(args.resume_model_only):
            optimizer.load_state_dict(checkpoint["optimizer"])
            scaler.load_state_dict(checkpoint["scaler"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(json.dumps(jsonable_args(args), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "role_names.json").write_text(json.dumps(ROLE_NAMES, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    best_score = -math.inf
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
            roles = batch["roles"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda" and not bool(args.no_amp))):
                occ_logits, role_logits = model(x)
                occ_loss = repair_loss_v2(
                    occ_logits,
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
                role_loss = role_ce_loss(
                    role_logits,
                    roles,
                    float(args.role_exterior_weight),
                    float(args.role_nonexterior_weight),
                    float(args.role_architectural_weight),
                    float(args.role_opening_damage_weight),
                )
                loss = occ_loss + float(args.role_loss_weight) * role_loss
            scaler.scale(loss).backward()
            if float(args.grad_clip) > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            scaler.step(optimizer)
            scaler.update()

            if step % int(args.log_interval) == 0:
                row = {
                    "step": step,
                    "epoch": epoch,
                    "loss": float(loss.detach().cpu().item()),
                    "occ_loss": float(occ_loss.detach().cpu().item()),
                    "role_loss": float(role_loss.detach().cpu().item()),
                    "seconds": float(time.time() - start),
                }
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
                    save_checkpoint(args.output_dir / "checkpoint_best_role_repair.pt", model, optimizer, scaler, step, args, metrics)
            if step >= int(args.max_steps):
                break
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a role-aware 3D UNet repair model on dense voxel buildings plus role labels.")
    parser.add_argument("--samples-dir", type=Path)
    parser.add_argument("--role-dir", type=Path)
    parser.add_argument("--skip-base-dataset", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paired-input-npz", type=Path)
    parser.add_argument("--paired-target-npz", type=Path)
    parser.add_argument("--paired-role-npz", type=Path)
    parser.add_argument("--paired-repeat", type=int, default=1)
    parser.add_argument("--paired-val-repeat", type=int, default=1)
    parser.add_argument("--paired-train-limit", type=int, default=0)
    parser.add_argument("--paired-val-limit", type=int, default=0)
    parser.add_argument("--paired-split-period", type=int, default=5)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=2000)
    parser.add_argument("--cache-shards", type=int, default=4)
    coord_group = parser.add_mutually_exclusive_group()
    coord_group.add_argument("--coord-channels", dest="coord_channels", action="store_true", default=True)
    coord_group.add_argument("--no-coord-channels", dest="coord_channels", action="store_false")
    parser.add_argument("--close-hint-iters", type=int, default=1)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--val-batch-size", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pos-weight", type=float, default=3.0)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--changed-weight", type=float, default=4.0)
    parser.add_argument("--missing-weight", type=float, default=12.0)
    parser.add_argument("--extra-weight", type=float, default=6.0)
    parser.add_argument("--role-loss-weight", type=float, default=0.35)
    parser.add_argument("--role-exterior-weight", type=float, default=0.05)
    parser.add_argument("--role-nonexterior-weight", type=float, default=6.0)
    parser.add_argument("--role-architectural-weight", type=float, default=8.0)
    parser.add_argument("--role-opening-damage-weight", type=float, default=8.0)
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
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-model-only", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args(argv)
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
