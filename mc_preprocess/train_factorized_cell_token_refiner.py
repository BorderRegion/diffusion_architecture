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
from .train_factorized_occupancy import NpzShardCache, factor_key, make_coord_channels, read_jsonl, unpack_bool_grid


_WORKER_CACHE: NpzShardCache | None = None


def cell_tokens_from_dense(target: np.ndarray, input_size: int, cell_size: int = 4, token_block: int = 2) -> np.ndarray:
    if cell_size % token_block != 0:
        raise ValueError(f"cell_size={cell_size} is not divisible by token_block={token_block}")
    if target.shape != (input_size * cell_size, input_size * cell_size, input_size * cell_size):
        raise ValueError(f"target shape {target.shape} does not match input_size={input_size}, cell_size={cell_size}")
    token_axis = cell_size // token_block
    cells = target.astype(bool, copy=False).reshape(input_size, cell_size, input_size, cell_size, input_size, cell_size)
    cells = cells.transpose(0, 2, 4, 1, 3, 5)
    sub = cells.reshape(
        input_size,
        input_size,
        input_size,
        token_axis,
        token_block,
        token_axis,
        token_block,
        token_axis,
        token_block,
    )
    tokens = np.zeros((input_size, input_size, input_size, token_axis, token_axis, token_axis), dtype=np.int64)
    bit_index = 0
    for lx in range(token_block):
        for ly in range(token_block):
            for lz in range(token_block):
                tokens |= sub[:, :, :, :, lx, :, ly, :, lz].astype(np.int64, copy=False) << bit_index
                bit_index += 1
    return tokens.transpose(3, 4, 5, 0, 1, 2).reshape(token_axis**3, input_size, input_size, input_size)


def cell_tokens_to_dense(tokens: torch.Tensor, token_block: int = 2, cell_size: int = 4) -> torch.Tensor:
    if tokens.dim() != 5:
        raise ValueError(f"expected tokens with shape [B,T,D,H,W], got {tuple(tokens.shape)}")
    batch, token_count, input_size, _, _ = tokens.shape
    token_axis = cell_size // token_block
    if token_count != token_axis**3:
        raise ValueError(f"expected {token_axis**3} token channels, got {token_count}")
    token_grid = tokens.long().view(batch, token_axis, token_axis, token_axis, input_size, input_size, input_size)
    token_grid = token_grid.permute(0, 4, 5, 6, 1, 2, 3)
    local = torch.zeros(
        (batch, input_size, input_size, input_size, cell_size, cell_size, cell_size),
        dtype=torch.bool,
        device=tokens.device,
    )
    bit_index = 0
    for lx in range(token_block):
        for ly in range(token_block):
            for lz in range(token_block):
                bits = ((token_grid >> bit_index) & 1).bool()
                for bx in range(token_axis):
                    for by in range(token_axis):
                        for bz in range(token_axis):
                            local[:, :, :, :, bx * token_block + lx, by * token_block + ly, bz * token_block + lz] = bits[
                                :, :, :, :, bx, by, bz
                            ]
                bit_index += 1
    dense = local.permute(0, 1, 4, 2, 5, 3, 6).reshape(batch, 1, input_size * cell_size, input_size * cell_size, input_size * cell_size)
    return dense.float()


def cell_token_logits_to_tokens(
    logits: torch.Tensor,
    token_block: int = 2,
    cell_size: int = 4,
    sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 0,
) -> torch.Tensor:
    batch, channels, input_size, _, _ = logits.shape
    token_axis = int(cell_size) // int(token_block)
    token_count = token_axis**3
    vocab_size = 1 << (int(token_block) ** 3)
    if channels != token_count * vocab_size:
        raise ValueError(f"expected {token_count * vocab_size} channels, got {channels}")
    view = logits.view(batch, token_count, vocab_size, input_size, input_size, input_size)
    if not sample:
        return view.argmax(dim=2)
    flat = view.permute(0, 1, 3, 4, 5, 2).reshape(-1, vocab_size)
    flat = flat / max(float(temperature), 1e-6)
    if top_k and top_k > 0:
        k = min(int(top_k), vocab_size)
        values = torch.topk(flat, k, dim=-1).values[:, -1, None]
        flat = flat.masked_fill(flat < values, float("-inf"))
    probs = torch.softmax(flat, dim=-1)
    sampled = torch.multinomial(probs, num_samples=1).squeeze(1)
    return sampled.view(batch, token_count, input_size, input_size, input_size)


def cell_token_logits_to_dense(
    logits: torch.Tensor,
    input_occ: torch.Tensor | None = None,
    token_block: int = 2,
    cell_size: int = 4,
    sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 0,
    as_logits: bool = False,
) -> torch.Tensor:
    tokens = cell_token_logits_to_tokens(logits, token_block, cell_size, sample, temperature, top_k)
    if input_occ is not None:
        mask = input_occ[:, :1].gt(0.5).expand(-1, tokens.shape[1], -1, -1, -1)
        tokens = tokens.masked_fill(~mask, 0)
    dense = cell_tokens_to_dense(tokens, token_block=token_block, cell_size=cell_size)
    return dense * 40.0 - 20.0 if as_logits else dense


class FactorizedCellTokenDataset(Dataset):
    def __init__(
        self,
        factorized_dir: Path,
        split: str,
        input_factor: int = 4,
        target_factor: int = 1,
        token_block: int = 2,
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
        self.token_block = int(token_block)
        self.cache_shards = int(cache_shards)
        self.coord_channels_enabled = bool(coord_channels)
        self.summary = json.loads((factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.summary["patch_size"])
        self.downsample_factors = [int(v) for v in self.summary.get("downsample_factors", [])]
        if self.input_factor <= self.target_factor:
            raise ValueError("input_factor must be coarser than target_factor")
        if self.input_factor % self.target_factor != 0:
            raise ValueError("input_factor must be divisible by target_factor")
        if self.input_factor not in self.downsample_factors:
            raise ValueError(f"factor f{self.input_factor} is not present in factorized export")
        self.input_size = self.patch_size // self.input_factor
        self.target_size = self.patch_size // self.target_factor
        self.cell_size = self.target_size // self.input_size
        if self.cell_size not in (2, 4):
            raise ValueError(f"expected cell_size 2 or 4, got {self.cell_size}")
        if self.token_block != 2:
            raise ValueError("token_block is currently fixed at 2")
        self.token_axis = self.cell_size // self.token_block
        self.token_count = self.token_axis**3
        self.vocab_size = 1 << (self.token_block**3)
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
            arrays[factor_key(self.target_factor, local_idx)],
            (self.target_size, self.target_size, self.target_size),
        )
        features: list[np.ndarray] = [coarse[None, ...]]
        if self.coord_channels is not None:
            features.append(self.coord_channels)
        tokens = cell_tokens_from_dense(target.astype(bool, copy=False), self.input_size, self.cell_size, self.token_block)
        return {
            "input": torch.from_numpy(np.concatenate(features, axis=0).astype(np.float32, copy=False)),
            "input_occ": torch.from_numpy(coarse.astype(np.float32, copy=False)).unsqueeze(0),
            "target_tokens": torch.from_numpy(tokens.astype(np.int64, copy=False)),
            "target_dense": torch.from_numpy(target.astype(np.float32, copy=False)).unsqueeze(0),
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


class CellTokenRefiner(nn.Module):
    def __init__(
        self,
        token_block: int = 2,
        cell_size: int = 4,
        base_channels: int = 128,
        blocks: int = 8,
        in_channels: int = 1,
    ):
        super().__init__()
        self.token_block = int(token_block)
        self.cell_size = int(cell_size)
        if self.cell_size % self.token_block != 0:
            raise ValueError(f"cell_size={self.cell_size} is not divisible by token_block={self.token_block}")
        self.token_axis = self.cell_size // self.token_block
        self.token_count = self.token_axis**3
        self.vocab_size = 1 << (self.token_block**3)
        self.in_channels = int(in_channels)
        channels = int(base_channels)
        self.stem = nn.Sequential(nn.Conv3d(self.in_channels, channels, kernel_size=3, padding=1), nn.SiLU(inplace=True))
        self.blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(max(1, int(blocks)))])
        self.head = nn.Conv3d(channels, self.token_count * self.vocab_size, kernel_size=1)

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


def cell_token_loss(
    logits: torch.Tensor,
    target_tokens: torch.Tensor,
    input_occ: torch.Tensor,
    empty_weight: float = 0.02,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    batch, channels, input_size, _, _ = logits.shape
    token_count = target_tokens.shape[1]
    vocab_size = channels // token_count
    view = logits.view(batch, token_count, vocab_size, input_size, input_size, input_size)
    ce = F.cross_entropy(
        view.permute(0, 1, 3, 4, 5, 2).reshape(-1, vocab_size),
        target_tokens.reshape(-1),
        reduction="none",
        label_smoothing=float(label_smoothing),
    ).view(batch, token_count, input_size, input_size, input_size)
    active = input_occ[:, :1].gt(0.5).expand_as(target_tokens)
    weights = torch.where(active, torch.ones_like(ce), torch.full_like(ce, float(empty_weight)))
    return (ce * weights).sum() / weights.sum().clamp_min(1.0)


@torch.no_grad()
def token_metrics(
    logits: torch.Tensor,
    target_tokens: torch.Tensor,
    input_occ: torch.Tensor,
    token_block: int,
    cell_size: int,
) -> dict[str, float]:
    pred = cell_token_logits_to_tokens(logits, token_block=token_block, cell_size=cell_size)
    active = input_occ[:, :1].gt(0.5).expand_as(target_tokens)
    out = {
        "token_acc_all": float((pred == target_tokens).float().mean().detach().cpu().item()),
        "active_cell_ratio": float(input_occ[:, :1].gt(0.5).float().mean().detach().cpu().item()),
    }
    if bool(active.any()):
        out["token_acc_active"] = float((pred[active] == target_tokens[active]).float().mean().detach().cpu().item())
        out["target_nonzero_token_ratio_active"] = float(target_tokens[active].ne(0).float().mean().detach().cpu().item())
        out["pred_nonzero_token_ratio_active"] = float(pred[active].ne(0).float().mean().detach().cpu().item())
    return out


@torch.no_grad()
def occupancy_metrics_from_pred(pred_dense: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred = pred_dense.ge(0.5)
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
            "args": jsonable_args(args) | {"model_type": "cell_token"},
            "metrics": metrics,
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a categorical 2x2x2-token factorized cell decoder.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-factor", type=int, default=4)
    parser.add_argument("--target-factor", type=int, default=1)
    parser.add_argument("--token-block", type=int, default=2)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-shards", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=128)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--coord-channels", action="store_true")
    parser.add_argument("--empty-weight", type=float, default=0.02)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=25)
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

    train_set = FactorizedCellTokenDataset(
        args.factorized_dir,
        "train",
        args.input_factor,
        args.target_factor,
        args.token_block,
        args.cache_shards,
        args.train_limit,
        args.seed,
        True,
        args.coord_channels,
    )
    val_set = FactorizedCellTokenDataset(
        args.factorized_dir,
        "val",
        args.input_factor,
        args.target_factor,
        args.token_block,
        args.cache_shards,
        args.val_limit,
        args.seed,
        False,
        args.coord_channels,
    )
    train_loader = make_loader(train_set, args.batch_size, args.workers, args.seed, shuffle=True, drop_last=True)
    val_loader = make_loader(val_set, args.batch_size, max(0, min(args.workers, 4)), args.seed + 1, shuffle=False, drop_last=False)
    model = CellTokenRefiner(args.token_block, train_set.cell_size, args.base_channels, args.blocks, train_set.input_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    step = 0
    resume_info: dict[str, Any] | None = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        if not args.resume_model_only and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if not args.resume_model_only and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        checkpoint_step = int(checkpoint.get("step", 0))
        if not args.resume_model_only:
            step = checkpoint_step
        resume_info = {"path": str(args.resume), "checkpoint_step": checkpoint_step, "model_only": bool(args.resume_model_only)}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"
    config = {
        "args": jsonable_args(args),
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "model_type": "cell_token",
        "train_size": len(train_set),
        "val_size": len(val_set),
        "patch_size": train_set.patch_size,
        "input_factor": train_set.input_factor,
        "target_factor": train_set.target_factor,
        "input_size": train_set.input_size,
        "target_size": train_set.target_size,
        "cell_size": train_set.cell_size,
        "token_block": train_set.token_block,
        "token_count": train_set.token_count,
        "vocab_size": train_set.vocab_size,
        "input_channels": train_set.input_channels,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "resume": resume_info,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "config", **config}, ensure_ascii=False, sort_keys=True), flush=True)

    best_val_iou = float("-inf")
    start = time.perf_counter()
    train_iter = iter(train_loader)
    while step < args.steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        step += 1
        x = batch["input"].to(device, non_blocking=True)
        input_occ = batch["input_occ"].to(device, non_blocking=True)
        target_tokens = batch["target_tokens"].to(device, non_blocking=True).long()
        target_dense = batch["target_dense"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(x)
            loss = cell_token_loss(logits, target_tokens, input_occ, args.empty_weight, args.label_smoothing)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0 or step == 1:
            pred_dense = cell_token_logits_to_dense(
                logits.detach(),
                input_occ.detach(),
                token_block=args.token_block,
                cell_size=train_set.cell_size,
            )
            elapsed = time.perf_counter() - start
            row = {
                "event": "train",
                "step": step,
                "loss": float(loss.detach().cpu().item()),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": elapsed,
                "steps_per_second": step / max(elapsed, 1e-9),
                "max_cuda_mem_gb": torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0,
                **token_metrics(logits.detach(), target_tokens, input_occ, args.token_block, train_set.cell_size),
                **occupancy_metrics_from_pred(pred_dense, target_dense),
            }
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)

        if args.val_every and step % args.val_every == 0:
            model.eval()
            val_rows = []
            with torch.no_grad():
                for batch_idx, val_batch in enumerate(val_loader):
                    if args.val_batches and batch_idx >= args.val_batches:
                        break
                    val_x = val_batch["input"].to(device, non_blocking=True)
                    val_input_occ = val_batch["input_occ"].to(device, non_blocking=True)
                    val_target_tokens = val_batch["target_tokens"].to(device, non_blocking=True).long()
                    val_target_dense = val_batch["target_dense"].to(device, non_blocking=True)
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_x)
                        val_loss = cell_token_loss(val_logits, val_target_tokens, val_input_occ, args.empty_weight, args.label_smoothing)
                    val_pred_dense = cell_token_logits_to_dense(
                        val_logits,
                        val_input_occ,
                        token_block=args.token_block,
                        cell_size=val_set.cell_size,
                    )
                    val_rows.append(
                        {
                            "loss": float(val_loss.detach().cpu().item()),
                            **token_metrics(val_logits, val_target_tokens, val_input_occ, args.token_block, val_set.cell_size),
                            **occupancy_metrics_from_pred(val_pred_dense, val_target_dense),
                        }
                    )
            model.train()
            avg = average_dict(val_rows)
            row = {"event": "val", "step": step, **{f"val_{key}": value for key, value in avg.items()}}
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
            val_iou = row.get("val_iou")
            if val_iou is not None and math.isfinite(float(val_iou)) and float(val_iou) > best_val_iou:
                best_val_iou = float(val_iou)
                save_checkpoint(args.output_dir / "checkpoint_best_iou.pt", model, optimizer, scaler, step, args, {"step": step, "best_val_iou": best_val_iou, "val": row})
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
