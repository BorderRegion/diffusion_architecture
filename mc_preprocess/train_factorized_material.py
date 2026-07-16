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
from .train_factorized_cell_refiner import CellPatternRefiner, cell_logits_to_dense, expand_budget_mask
from .train_factorized_occupancy import NpzShardCache, OccupancyRefiner, factor_key, read_jsonl, unpack_bool_grid


IGNORE_INDEX = -100
_WORKER_CACHE: NpzShardCache | None = None


def make_coord_channels(size: int) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([x, y, z], axis=0)


def make_coord_channels_torch(size: int, device: torch.device) -> torch.Tensor:
    axis = torch.linspace(-1.0, 1.0, size, device=device)
    x, y, z = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.stack([x, y, z], dim=0)


def load_model_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("checkpoint args must be a dict")
    return args


def load_occupancy_refiner(path: Path, input_factor: int, target_factor: int, patch_size: int, device: torch.device) -> nn.Module:
    checkpoint = torch.load(path, map_location="cpu")
    args = load_model_args(checkpoint)
    scale = (patch_size // int(target_factor)) // (patch_size // int(input_factor))
    if args.get("model_type") == "cell_pattern":
        in_channels = 1 + (3 if bool(args.get("coord_channels", False)) else 0)
        model = CellPatternRefiner(scale, int(args.get("base_channels", 96)), int(args.get("blocks", 6)), in_channels).to(device)
    else:
        in_channels = 1 + (3 if bool(args.get("coord_channels", False)) else 0)
        model = OccupancyRefiner(scale, int(args.get("base_channels", 48)), int(args.get("blocks_per_scale", 2)), in_channels).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def refiner_input(x: torch.Tensor, model: nn.Module, coord_cache: dict[int, torch.Tensor], device: torch.device) -> torch.Tensor:
    if isinstance(model, CellPatternRefiner):
        expected_channels = int(model.in_channels)
    else:
        expected_channels = int(model.net[0].in_channels)
    if expected_channels == x.shape[1]:
        return x
    if expected_channels != x.shape[1] + 3:
        raise ValueError(f"refiner expects {expected_channels} input channels, got {x.shape[1]}")
    size = int(x.shape[-1])
    coords = coord_cache.get(size)
    if coords is None:
        coords = make_coord_channels_torch(size, device)
        coord_cache[size] = coords
    return torch.cat([x, coords.unsqueeze(0).expand(x.shape[0], -1, -1, -1, -1)], dim=1)


@torch.no_grad()
def refine_occupancy(
    model: nn.Module,
    coarse: torch.Tensor,
    coord_cache: dict[int, torch.Tensor],
    device: torch.device,
    threshold: float,
    restrict_to_budget: bool,
) -> torch.Tensor:
    logits = model(refiner_input(coarse, model, coord_cache, device))
    if isinstance(model, CellPatternRefiner):
        logits = cell_logits_to_dense(logits, model.cell_scale)
    pred = logits.sigmoid().ge(float(threshold))
    if restrict_to_budget:
        pred &= expand_budget_mask(coarse, pred.shape)
    return pred.float()


class FactorizedMaterialDataset(Dataset):
    def __init__(
        self,
        factorized_dir: Path,
        split: str,
        cache_shards: int = 2,
        limit: int = 0,
        seed: int = 1234,
        shuffle_indices: bool = False,
        coord_channels: bool = True,
        surface_channel: bool = False,
        input_factor: int = 4,
    ):
        self.factorized_dir = factorized_dir
        self.split = split
        self.cache_shards = int(cache_shards)
        self.coord_channels_enabled = bool(coord_channels)
        self.surface_channel = bool(surface_channel)
        self.input_factor = int(input_factor)
        self.summary = json.loads((factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.summary["patch_size"])
        self.material_vocab_size = int(self.summary["material_vocab_actual"])
        if self.input_factor < 1 or self.patch_size % self.input_factor != 0:
            raise ValueError(f"invalid input_factor={self.input_factor} for patch_size={self.patch_size}")
        self.coarse_size = self.patch_size // self.input_factor
        self.coord_channels = make_coord_channels(self.patch_size) if self.coord_channels_enabled else None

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

    @property
    def input_channels(self) -> int:
        return 1 + int(self.surface_channel) + (3 if self.coord_channels_enabled else 0)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        global _WORKER_CACHE
        if _WORKER_CACHE is None or _WORKER_CACHE.capacity != self.cache_shards:
            _WORKER_CACHE = NpzShardCache(self.cache_shards)
        shard_rel, local_idx = self.samples[index]
        arrays = _WORKER_CACHE.get(self.factorized_dir / shard_rel)
        size = self.patch_size
        occ = unpack_bool_grid(arrays[f"occupancy_bits_{local_idx}"], (size, size, size))
        coarse = unpack_bool_grid(
            arrays[factor_key(self.input_factor, local_idx)],
            (self.coarse_size, self.coarse_size, self.coarse_size),
        )
        features: list[np.ndarray] = [occ[None, ...]]
        if self.surface_channel:
            surface = unpack_bool_grid(arrays[f"surface_bits_{local_idx}"], (size, size, size))
            features.append(surface[None, ...])
        if self.coord_channels is not None:
            features.append(self.coord_channels)

        target = np.full((size, size, size), IGNORE_INDEX, dtype=np.int64)
        coords = arrays[f"coords_{local_idx}"].astype(np.int64, copy=False)
        material_ids = arrays[f"material_ids_{local_idx}"].astype(np.int64, copy=False)
        if len(coords):
            target[coords[:, 0], coords[:, 1], coords[:, 2]] = material_ids
        return {
            "coarse": torch.from_numpy(coarse).unsqueeze(0),
            "input": torch.from_numpy(np.concatenate(features, axis=0).astype(np.float32, copy=False)),
            "occupancy": torch.from_numpy(occ).unsqueeze(0),
            "target": torch.from_numpy(target),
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
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class MaterialUNet(nn.Module):
    def __init__(self, in_channels: int, vocab_size: int, base_channels: int = 32, blocks: int = 1):
        super().__init__()
        blocks = max(1, int(blocks))
        c1 = int(base_channels)
        c2 = c1 * 2
        c3 = c1 * 4
        self.stem = nn.Sequential(nn.Conv3d(in_channels, c1, kernel_size=3, padding=1), nn.SiLU(inplace=True))
        self.enc1 = nn.Sequential(*[ConvBlock(c1, c1) for _ in range(blocks)])
        self.down1 = nn.Sequential(nn.Conv3d(c1, c2, kernel_size=4, stride=2, padding=1), nn.SiLU(inplace=True))
        self.enc2 = nn.Sequential(*[ConvBlock(c2, c2) for _ in range(blocks)])
        self.down2 = nn.Sequential(nn.Conv3d(c2, c3, kernel_size=4, stride=2, padding=1), nn.SiLU(inplace=True))
        self.mid = nn.Sequential(*[ConvBlock(c3, c3) for _ in range(blocks + 1)])
        self.up2 = nn.Sequential(nn.ConvTranspose3d(c3, c2, kernel_size=4, stride=2, padding=1), nn.SiLU(inplace=True))
        self.dec2 = nn.Sequential(ConvBlock(c2 + c2, c2), *[ConvBlock(c2, c2) for _ in range(blocks - 1)])
        self.up1 = nn.Sequential(nn.ConvTranspose3d(c2, c1, kernel_size=4, stride=2, padding=1), nn.SiLU(inplace=True))
        self.dec1 = nn.Sequential(ConvBlock(c1 + c1, c1), *[ConvBlock(c1, c1) for _ in range(blocks - 1)])
        self.head = nn.Conv3d(c1, vocab_size, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.enc1(self.stem(x))
        x2 = self.enc2(self.down1(x1))
        x3 = self.mid(self.down2(x2))
        y2 = self.up2(x3)
        y2 = self.dec2(torch.cat([y2, x2], dim=1))
        y1 = self.up1(y2)
        y1 = self.dec1(torch.cat([y1, x1], dim=1))
        return self.head(y1)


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


@torch.no_grad()
def material_metrics(logits: torch.Tensor, target: torch.Tensor, topk: int = 5) -> dict[str, float]:
    mask = target.ne(IGNORE_INDEX)
    total = int(mask.sum().detach().cpu().item())
    if total <= 0:
        return {"accuracy": float("nan"), "top5_accuracy": float("nan"), "occupied_voxels": 0.0}
    pred = logits.argmax(dim=1)
    truth = target[mask]
    accuracy = pred[mask].eq(truth).float().mean()
    result = {
        "accuracy": float(accuracy.detach().cpu().item()),
        "occupied_voxels": float(total),
    }
    if topk and topk > 1:
        k = min(int(topk), int(logits.shape[1]))
        occupied_logits = logits.permute(0, 2, 3, 4, 1)[mask]
        top = occupied_logits.topk(k, dim=1).indices
        top_acc = top.eq(truth.unsqueeze(1)).any(dim=1).float().mean()
        result[f"top{k}_accuracy"] = float(top_acc.detach().cpu().item())
    return result


def surface_mask_tensor(occ: torch.Tensor) -> torch.Tensor:
    occ_bool = occ.gt(0.5)
    interior = occ_bool.clone()
    for dim in (-3, -2, -1):
        before = torch.zeros_like(occ_bool)
        after = torch.zeros_like(occ_bool)
        before.narrow(dim, 1, occ_bool.shape[dim] - 1).copy_(occ_bool.narrow(dim, 0, occ_bool.shape[dim] - 1))
        after.narrow(dim, 0, occ_bool.shape[dim] - 1).copy_(occ_bool.narrow(dim, 1, occ_bool.shape[dim] - 1))
        interior &= before & after
    return (occ_bool & ~interior).to(dtype=occ.dtype)


def material_input_from_occ(
    occ: torch.Tensor,
    surface_channel: bool,
    coord_channels: torch.Tensor | None,
) -> torch.Tensor:
    features = [occ]
    if surface_channel:
        features.append(surface_mask_tensor(occ))
    if coord_channels is not None:
        features.append(coord_channels.unsqueeze(0).expand(occ.shape[0], -1, -1, -1, -1))
    return torch.cat(features, dim=1)


def restrict_target_to_occ(target: torch.Tensor, occ: torch.Tensor) -> torch.Tensor:
    mask = occ[:, 0].gt(0.5)
    return target.masked_fill(~mask, IGNORE_INDEX)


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
    parser = argparse.ArgumentParser(description="Train occupancy-conditioned material prediction on factorized patches.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-shards", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--surface-channel", action="store_true")
    parser.add_argument("--no-coord-channels", action="store_true")
    parser.add_argument("--occupancy-source", choices=("gt", "refiner"), default="gt")
    parser.add_argument("--occupancy-refiner", type=Path)
    parser.add_argument("--input-factor", type=int, default=4)
    parser.add_argument("--occupancy-threshold", type=float, default=0.5)
    parser.add_argument("--restrict-to-budget", action="store_true")
    parser.add_argument("--supervise-intersection-only", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-model-only", action="store_true")
    parser.add_argument("--resume-backbone-only", action="store_true")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_coords = not bool(args.no_coord_channels)

    train_set = FactorizedMaterialDataset(
        args.factorized_dir,
        "train",
        cache_shards=args.cache_shards,
        limit=args.train_limit,
        seed=args.seed,
        shuffle_indices=True,
        coord_channels=use_coords,
        surface_channel=args.surface_channel,
        input_factor=args.input_factor,
    )
    val_set = FactorizedMaterialDataset(
        args.factorized_dir,
        "val",
        cache_shards=args.cache_shards,
        limit=args.val_limit,
        seed=args.seed,
        shuffle_indices=False,
        coord_channels=use_coords,
        surface_channel=args.surface_channel,
        input_factor=args.input_factor,
    )
    if train_set.material_vocab_size != val_set.material_vocab_size:
        raise ValueError("train/val material vocab size mismatch")

    model = MaterialUNet(train_set.input_channels, train_set.material_vocab_size, args.base_channels, args.blocks).to(device)
    occupancy_refiner = None
    refiner_coord_cache: dict[int, torch.Tensor] = {}
    if args.occupancy_source == "refiner":
        if not args.occupancy_refiner:
            raise ValueError("--occupancy-refiner is required when --occupancy-source refiner")
        occupancy_refiner = load_occupancy_refiner(args.occupancy_refiner, args.input_factor, 1, train_set.patch_size, device)
    material_coord_channels = None if not use_coords else make_coord_channels_torch(train_set.patch_size, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    step = 0
    resume_info: dict[str, Any] | None = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        if args.resume_backbone_only:
            state = {key: value for key, value in checkpoint["model"].items() if not key.startswith("head.")}
            incompatible = model.load_state_dict(state, strict=False)
            if incompatible.unexpected_keys:
                raise ValueError(f"unexpected checkpoint keys while loading backbone: {incompatible.unexpected_keys}")
        else:
            model.load_state_dict(checkpoint["model"])
        checkpoint_step = int(checkpoint.get("step", 0))
        step = 0 if (args.resume_model_only or args.resume_backbone_only) else checkpoint_step
        if not (args.resume_model_only or args.resume_backbone_only):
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
        "input_channels": train_set.input_channels,
        "input_factor": train_set.input_factor,
        "material_vocab_size": train_set.material_vocab_size,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "occupancy_refiner_parameters": sum(p.numel() for p in occupancy_refiner.parameters()) if occupancy_refiner is not None else 0,
        "resume": resume_info,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "config", **config}, ensure_ascii=False, sort_keys=True), flush=True)

    start = time.perf_counter()
    train_iter = iter(train_loader)
    best_val_accuracy = float("-inf")
    while step < args.steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        step += 1
        x = batch["input"].to(device, non_blocking=True)
        coarse = batch["coarse"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        if occupancy_refiner is not None:
            with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                pred_occ = refine_occupancy(
                    occupancy_refiner,
                    coarse,
                    refiner_coord_cache,
                    device,
                    args.occupancy_threshold,
                    args.restrict_to_budget,
                )
            x = material_input_from_occ(
                pred_occ,
                args.surface_channel,
                material_coord_channels,
            )
            if args.supervise_intersection_only:
                target = restrict_target_to_occ(target, pred_occ)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(x)
            loss = F.cross_entropy(
                logits,
                target,
                ignore_index=IGNORE_INDEX,
                label_smoothing=float(args.label_smoothing),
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
                **material_metrics(logits.detach(), target),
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
                    val_coarse = val_batch["coarse"].to(device, non_blocking=True)
                    val_target = val_batch["target"].to(device, non_blocking=True)
                    if occupancy_refiner is not None:
                        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                            val_pred_occ = refine_occupancy(
                                occupancy_refiner,
                                val_coarse,
                                refiner_coord_cache,
                                device,
                                args.occupancy_threshold,
                                args.restrict_to_budget,
                            )
                        val_x = material_input_from_occ(
                            val_pred_occ,
                            args.surface_channel,
                            material_coord_channels,
                        )
                        if args.supervise_intersection_only:
                            val_target = restrict_target_to_occ(val_target, val_pred_occ)
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_x)
                        val_loss = F.cross_entropy(
                            val_logits,
                            val_target,
                            ignore_index=IGNORE_INDEX,
                            label_smoothing=float(args.label_smoothing),
                        )
                    val_rows.append({"loss": float(val_loss.detach().cpu().item()), **material_metrics(val_logits, val_target)})
            model.train()
            avg = average_dict(val_rows)
            row = {"event": "val", "step": step, **{f"val_{key}": value for key, value in avg.items()}}
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
            val_accuracy = row.get("val_accuracy")
            if val_accuracy is not None and math.isfinite(float(val_accuracy)) and float(val_accuracy) > best_val_accuracy:
                best_val_accuracy = float(val_accuracy)
                save_checkpoint(
                    args.output_dir / "checkpoint_best_accuracy.pt",
                    model,
                    optimizer,
                    scaler,
                    step,
                    args,
                    {"step": step, "best_val_accuracy": best_val_accuracy, "val": row},
                )
                best_row = {"event": "best", "step": step, "best_val_accuracy": best_val_accuracy}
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
