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
from torch.utils.data import DataLoader, Dataset

from .train_autoencoder import average_dict, jsonable_args
from .train_role_token_masked_transformer import (
    ROLE_NAMES,
    STYLE_ORDER,
    AxialTransformerBlock,
    ResidualBlock3d,
    apply_style_dropout,
    class_weight_tensor,
    corrupt_tokens,
    masked_ce_loss,
    stable_split_keep,
    style_id,
    token_metrics,
)


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_manifest_by_index(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[int, dict[str, Any]] = {}
    for fallback_idx, row in enumerate(read_jsonl(path)):
        out[int(row.get("sample_index", fallback_idx))] = dict(row)
    return out


def resolve_count(row: dict[str, Any]) -> int:
    return int(row.get("count", row.get("patches", row.get("samples", 0))))


class TokenShardCache:
    def __init__(self, root: Path, capacity: int):
        self.root = Path(root)
        self.capacity = max(0, int(capacity))
        self.cache: OrderedDict[Path, np.ndarray] = OrderedDict()

    def get(self, rel_path: str) -> np.ndarray:
        path = self.root / rel_path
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
    def load(path: Path) -> np.ndarray:
        arrays = np.load(path, allow_pickle=False)
        try:
            out = arrays["tokens"].astype(np.int16, copy=True)
        finally:
            arrays.close()
        if out.ndim != 4:
            raise ValueError(f"{path}: expected tokens shape (N,D,H,W), got {out.shape}")
        return out


_COARSE_CACHE: TokenShardCache | None = None
_FINE_CACHE: TokenShardCache | None = None


class PairedRoleTokenDataset(Dataset):
    def __init__(
        self,
        coarse_dir: Path,
        fine_dir: Path,
        split: str,
        cache_shards: int,
        limit: int = 0,
        seed: int = 1234,
        shuffle_indices: bool = False,
        styles: str = "",
    ):
        self.coarse_dir = Path(coarse_dir)
        self.fine_dir = Path(fine_dir)
        self.split = str(split)
        self.cache_shards = int(cache_shards)
        self.coarse_summary = json.loads((self.coarse_dir / "summary.json").read_text(encoding="utf-8"))
        self.fine_summary = json.loads((self.fine_dir / "summary.json").read_text(encoding="utf-8"))
        self.coarse_size = int(self.coarse_summary.get("token_size", 8))
        self.fine_size = int(self.fine_summary.get("token_size", 16))
        self.role_names = list(self.fine_summary.get("role_names") or ROLE_NAMES)
        self.vocab_size = len(self.role_names)
        if int(self.coarse_size) * 2 != int(self.fine_size):
            raise ValueError(f"expected fine token size to be 2x coarse size, got {self.coarse_size}->{self.fine_size}")
        coarse_shards = list(read_jsonl(self.coarse_dir / "shard_manifest.jsonl"))
        fine_shards = list(read_jsonl(self.fine_dir / "shard_manifest.jsonl"))
        if len(coarse_shards) != len(fine_shards):
            raise ValueError(f"coarse/fine shard count mismatch: {len(coarse_shards)} vs {len(fine_shards)}")
        sample_meta = load_manifest_by_index(self.fine_dir / "sample_manifest.jsonl")
        style_filter = {item.strip() for item in str(styles).split(",") if item.strip()}
        samples: list[tuple[str, str, int, int]] = []
        rows: list[dict[str, Any]] = []
        running_index = 0
        style_counts = {style: 0 for style in STYLE_ORDER}
        for coarse_row, fine_row in zip(coarse_shards, fine_shards):
            count = resolve_count(fine_row)
            if resolve_count(coarse_row) != count:
                raise ValueError(f"coarse/fine shard count mismatch at {fine_row}")
            start_index = int(fine_row.get("start_index", running_index))
            coarse_rel = str(coarse_row["shard"])
            fine_rel = str(fine_row["shard"])
            for local_idx in range(count):
                global_idx = int(start_index + local_idx)
                if not stable_split_keep(global_idx, self.split):
                    continue
                meta = dict(sample_meta.get(global_idx, {}))
                style = str(meta.get("style") or "unknown")
                if style_filter and style not in style_filter:
                    continue
                sid = style_id(style)
                samples.append((coarse_rel, fine_rel, local_idx, global_idx))
                rows.append({**meta, "sample_index": global_idx, "local_index": local_idx, "style": style, "style_id": sid})
                style_counts[STYLE_ORDER[sid]] += 1
            running_index = max(running_index, start_index + count)
        if shuffle_indices:
            paired = list(zip(samples, rows))
            random.Random(seed).shuffle(paired)
            samples = [sample for sample, _ in paired]
            rows = [row for _, row in paired]
        if int(limit) > 0:
            samples = samples[: int(limit)]
            rows = rows[: int(limit)]
        if not samples:
            raise ValueError(f"no paired role-token samples for split={split!r}, styles={styles!r}")
        self.samples = samples
        self.rows = rows
        self.style_counts = style_counts

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        global _COARSE_CACHE, _FINE_CACHE
        if _COARSE_CACHE is None or _COARSE_CACHE.root != self.coarse_dir or _COARSE_CACHE.capacity != self.cache_shards:
            _COARSE_CACHE = TokenShardCache(self.coarse_dir, self.cache_shards)
        if _FINE_CACHE is None or _FINE_CACHE.root != self.fine_dir or _FINE_CACHE.capacity != self.cache_shards:
            _FINE_CACHE = TokenShardCache(self.fine_dir, self.cache_shards)
        coarse_rel, fine_rel, local_idx, _global_idx = self.samples[int(index)]
        coarse = _COARSE_CACHE.get(coarse_rel)[int(local_idx)].astype(np.int64, copy=False)
        fine = _FINE_CACHE.get(fine_rel)[int(local_idx)].astype(np.int64, copy=False)
        return (
            torch.from_numpy(coarse),
            torch.from_numpy(fine),
            torch.tensor(int(self.rows[int(index)]["style_id"]), dtype=torch.long),
        )


def make_loader(dataset: Dataset, batch_size: int, workers: int, seed: int, shuffle: bool, drop_last: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    kwargs: dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": int(workers),
        "pin_memory": True,
        "drop_last": bool(drop_last),
        "generator": generator,
    }
    if int(workers) > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def dilate_mask_3d(mask: torch.Tensor, iterations: int) -> torch.Tensor:
    out = mask.bool()
    for _ in range(max(0, int(iterations))):
        expanded = out.clone()
        expanded[:, 1:, :, :] |= out[:, :-1, :, :]
        expanded[:, :-1, :, :] |= out[:, 1:, :, :]
        expanded[:, :, 1:, :] |= out[:, :, :-1, :]
        expanded[:, :, :-1, :] |= out[:, :, 1:, :]
        expanded[:, :, :, 1:] |= out[:, :, :, :-1]
        expanded[:, :, :, :-1] |= out[:, :, :, 1:]
        out = expanded
    return out


def coarse_support_to_fine(coarse_tokens: torch.Tensor, fine_size: int, dilate: int) -> torch.Tensor:
    coarse = coarse_tokens.long().ge(4)
    factor = int(fine_size) // int(coarse.shape[-1])
    if factor <= 0 or int(fine_size) % int(coarse.shape[-1]) != 0:
        raise ValueError(f"cannot expand coarse size {coarse.shape[-1]} to fine size {fine_size}")
    support = coarse.repeat_interleave(factor, dim=1).repeat_interleave(factor, dim=2).repeat_interleave(factor, dim=3)
    return dilate_mask_3d(support, int(dilate))


def anchor_weighted_masked_ce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    class_weights: torch.Tensor | None,
    label_smoothing: float,
    support: torch.Tensor,
    outside_occupied_weight: float,
    inside_occupied_weight: float,
) -> torch.Tensor:
    import torch.nn.functional as F

    ce = F.cross_entropy(
        logits,
        target.long(),
        reduction="none",
        weight=class_weights,
        label_smoothing=float(label_smoothing),
    )
    weights = torch.ones_like(ce)
    occupied = target.long().ge(4)
    weights = torch.where(occupied & support.bool(), weights * float(inside_occupied_weight), weights)
    weights = torch.where(occupied & ~support.bool(), weights * float(outside_occupied_weight), weights)
    masked = mask.float()
    return (ce * weights * masked).sum() / (weights * masked).sum().clamp_min(1.0)


def anchor_metrics(target: torch.Tensor, mask: torch.Tensor, support: torch.Tensor) -> dict[str, float]:
    occupied_masked = target.long().ge(4) & mask.bool()
    if not bool(occupied_masked.any()):
        return {"target_outside_anchor_occ_ratio": 0.0, "target_inside_anchor_occ_ratio": 0.0}
    outside = occupied_masked & ~support.bool()
    inside = occupied_masked & support.bool()
    denom = occupied_masked.float().sum().clamp_min(1.0)
    return {
        "target_outside_anchor_occ_ratio": float((outside.float().sum() / denom).detach().cpu().item()),
        "target_inside_anchor_occ_ratio": float((inside.float().sum() / denom).detach().cpu().item()),
    }


class RoleTokenHierRefiner(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        coarse_size: int,
        fine_size: int,
        style_count: int,
        channels: int = 160,
        residual_blocks: int = 2,
        axial_blocks: int = 3,
        heads: int = 5,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.mask_token = self.vocab_size
        self.coarse_size = int(coarse_size)
        self.fine_size = int(fine_size)
        self.style_count = int(style_count)
        self.null_style_id = self.style_count
        self.channels = int(channels)
        self.coarse_embed = nn.Embedding(self.vocab_size, self.channels)
        self.fine_embed = nn.Embedding(self.vocab_size + 1, self.channels)
        self.style_embed = nn.Embedding(self.style_count + 1, self.channels)
        self.coarse_stem = nn.Sequential(
            nn.Conv3d(self.channels, self.channels, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, self.channels), self.channels),
            nn.SiLU(inplace=True),
        )
        self.coarse_up = nn.ConvTranspose3d(self.channels, self.channels, kernel_size=4, stride=2, padding=1)
        self.mix = nn.Sequential(
            nn.Conv3d(self.channels * 2, self.channels, kernel_size=1),
            nn.GroupNorm(min(8, self.channels), self.channels),
            nn.SiLU(inplace=True),
        )
        self.x_pos = nn.Parameter(torch.zeros(self.fine_size, self.channels))
        self.y_pos = nn.Parameter(torch.zeros(self.fine_size, self.channels))
        self.z_pos = nn.Parameter(torch.zeros(self.fine_size, self.channels))
        blocks: list[nn.Module] = []
        for _ in range(max(0, int(residual_blocks))):
            blocks.append(ResidualBlock3d(self.channels, dropout=float(dropout)))
        for _ in range(max(0, int(axial_blocks))):
            blocks.append(AxialTransformerBlock(self.channels, heads=int(heads), dropout=float(dropout)))
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.GroupNorm(min(8, self.channels), self.channels)
        self.head = nn.Conv3d(self.channels, self.vocab_size, kernel_size=1)
        nn.init.normal_(self.x_pos, std=0.02)
        nn.init.normal_(self.y_pos, std=0.02)
        nn.init.normal_(self.z_pos, std=0.02)

    def forward(self, coarse_tokens: torch.Tensor, fine_input: torch.Tensor, style: torch.Tensor | None = None) -> torch.Tensor:
        coarse = self.coarse_embed(coarse_tokens.long()).permute(0, 4, 1, 2, 3).contiguous()
        coarse = self.coarse_stem(coarse)
        coarse = self.coarse_up(coarse)
        fine = self.fine_embed(fine_input.long()).permute(0, 4, 1, 2, 3).contiguous()
        x = self.mix(torch.cat([coarse, fine], dim=1))
        pos = (
            self.x_pos[:, None, None, :]
            + self.y_pos[None, :, None, :]
            + self.z_pos[None, None, :, :]
        ).permute(3, 0, 1, 2)
        x = x + pos.unsqueeze(0)
        if style is not None:
            x = x + self.style_embed(style.long())[:, :, None, None, None]
        x = self.blocks(x)
        return self.head(torch.nn.functional.silu(self.norm(x)))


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
            "model_kind": "role_token_hier_refiner",
            "style_order": STYLE_ORDER,
            "role_names": ROLE_NAMES,
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a coarse-conditioned 8^3->16^3 masked role-token refiner.")
    parser.add_argument("--coarse-token-dir", type=Path, required=True)
    parser.add_argument("--fine-token-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-shards", type=int, default=8)
    parser.add_argument("--channels", type=int, default=160)
    parser.add_argument("--residual-blocks", type=int, default=2)
    parser.add_argument("--axial-blocks", type=int, default=3)
    parser.add_argument("--heads", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--mask-min", type=float, default=0.20)
    parser.add_argument("--mask-max", type=float, default=1.0)
    parser.add_argument("--fixed-mask-ratio", type=float, default=0.0)
    parser.add_argument("--full-mask-prob", type=float, default=0.35)
    parser.add_argument("--random-replace-prob", type=float, default=0.03)
    parser.add_argument("--style-dropout", type=float, default=0.10)
    parser.add_argument("--air-loss-weight", type=float, default=0.18)
    parser.add_argument("--occupied-loss-weight", type=float, default=5.0)
    parser.add_argument("--architectural-loss-weight", type=float, default=8.0)
    parser.add_argument("--anchor-dilate", type=int, default=1)
    parser.add_argument("--outside-anchor-occupied-weight", type=float, default=1.0)
    parser.add_argument("--inside-anchor-occupied-weight", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=3000)
    parser.add_argument("--styles", default="")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-model-only", action="store_true")
    args = parser.parse_args(argv)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    random.seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = PairedRoleTokenDataset(
        args.coarse_token_dir,
        args.fine_token_dir,
        "train",
        int(args.cache_shards),
        int(args.train_limit),
        int(args.seed),
        True,
        str(args.styles),
    )
    val_set = PairedRoleTokenDataset(
        args.coarse_token_dir,
        args.fine_token_dir,
        "val",
        int(args.cache_shards),
        int(args.val_limit),
        int(args.seed) + 1,
        False,
        str(args.styles),
    )
    train_loader = make_loader(train_set, int(args.batch_size), int(args.workers), int(args.seed), True, True)
    val_loader = make_loader(val_set, int(args.batch_size), int(args.workers), int(args.seed) + 1, False, False)
    model = RoleTokenHierRefiner(
        vocab_size=train_set.vocab_size,
        coarse_size=train_set.coarse_size,
        fine_size=train_set.fine_size,
        style_count=len(STYLE_ORDER),
        channels=int(args.channels),
        residual_blocks=int(args.residual_blocks),
        axial_blocks=int(args.axial_blocks),
        heads=int(args.heads),
        dropout=float(args.dropout),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        start_step = int(checkpoint.get("step", 0))
        if not bool(args.resume_model_only):
            if "optimizer" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if "scaler" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps(
            {
                "args": jsonable_args(args),
                "device": str(device),
                "train_size": len(train_set),
                "val_size": len(val_set),
                "role_names": train_set.role_names,
                "style_order": STYLE_ORDER,
                "train_style_counts": train_set.style_counts,
                "val_style_counts": val_set.style_counts,
                "parameters": int(sum(param.numel() for param in model.parameters())),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    log_path = args.output_dir / "train_log.jsonl"
    class_weights = class_weight_tensor(
        train_set.vocab_size,
        device,
        float(args.air_loss_weight),
        float(args.occupied_loss_weight),
        float(args.architectural_loss_weight),
    )
    train_iter = iter(train_loader)
    recent: list[dict[str, float]] = []
    best_val = float("inf")
    step = int(start_step)
    while step < int(args.steps):
        step += 1
        try:
            coarse, target, styles = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            coarse, target, styles = next(train_iter)
        coarse = coarse.to(device, non_blocking=True).long()
        target = target.to(device, non_blocking=True).long()
        styles = styles.to(device, non_blocking=True).long()
        corrupted, mask, ratios = corrupt_tokens(
            target,
            int(model.mask_token),
            float(args.mask_min),
            float(args.mask_max),
            float(args.fixed_mask_ratio),
            float(args.full_mask_prob),
            float(args.random_replace_prob),
        )
        cond_styles, dropped = apply_style_dropout(styles, int(model.null_style_id), float(args.style_dropout))
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(coarse, corrupted, cond_styles)
            support = coarse_support_to_fine(coarse, int(model.fine_size), int(args.anchor_dilate))
            if float(args.outside_anchor_occupied_weight) != 1.0 or float(args.inside_anchor_occupied_weight) != 1.0:
                loss = anchor_weighted_masked_ce_loss(
                    logits,
                    target,
                    mask,
                    class_weights,
                    float(args.label_smoothing),
                    support,
                    float(args.outside_anchor_occupied_weight),
                    float(args.inside_anchor_occupied_weight),
                )
            else:
                loss = masked_ce_loss(logits, target, mask, class_weights, float(args.label_smoothing))
        scaler.scale(loss).backward()
        if float(args.grad_clip) > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
        scaler.step(optimizer)
        scaler.update()
        metrics = token_metrics(logits.detach(), target, mask, loss.detach(), ratios)
        metrics.update(anchor_metrics(target, mask, support))
        metrics["style_dropout"] = float(dropped)
        recent.append(metrics)
        if len(recent) > int(args.log_every):
            recent.pop(0)
        if step % int(args.log_every) == 0:
            row = {"event": "train", "step": step, "time": time.time(), **average_dict(recent)}
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
        if step % int(args.val_every) == 0 or step == int(args.steps):
            model.eval()
            val_rows: list[dict[str, float]] = []
            with torch.no_grad():
                for batch_idx, (coarse_v, target_v, styles_v) in enumerate(val_loader):
                    if batch_idx >= int(args.val_batches):
                        break
                    coarse_v = coarse_v.to(device, non_blocking=True).long()
                    target_v = target_v.to(device, non_blocking=True).long()
                    styles_v = styles_v.to(device, non_blocking=True).long()
                    corrupted_v, mask_v, ratios_v = corrupt_tokens(
                        target_v,
                        int(model.mask_token),
                        float(args.mask_min),
                        float(args.mask_max),
                        0.0,
                        float(args.full_mask_prob),
                        0.0,
                    )
                    logits_v = model(coarse_v, corrupted_v, styles_v)
                    support_v = coarse_support_to_fine(coarse_v, int(model.fine_size), int(args.anchor_dilate))
                    if float(args.outside_anchor_occupied_weight) != 1.0 or float(args.inside_anchor_occupied_weight) != 1.0:
                        val_loss = anchor_weighted_masked_ce_loss(
                            logits_v,
                            target_v,
                            mask_v,
                            class_weights,
                            float(args.label_smoothing),
                            support_v,
                            float(args.outside_anchor_occupied_weight),
                            float(args.inside_anchor_occupied_weight),
                        )
                    else:
                        val_loss = masked_ce_loss(logits_v, target_v, mask_v, class_weights, float(args.label_smoothing))
                    val_row = token_metrics(logits_v, target_v, mask_v, val_loss, ratios_v)
                    val_row.update(anchor_metrics(target_v, mask_v, support_v))
                    val_rows.append(val_row)
            val_avg = average_dict(val_rows)
            row = {"event": "val", "step": step, "time": time.time(), **{f"val_{k}": value for k, value in val_avg.items()}}
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
            val_nll = float(val_avg.get("token_nll", float("inf")))
            if math.isfinite(val_nll) and val_nll < best_val:
                best_val = val_nll
                save_checkpoint(args.output_dir / "checkpoint_best_nll.pt", model, optimizer, scaler, step, args, {"step": step, "best_val_nll": best_val, "val": val_avg})
                best_row = {"event": "best", "step": step, "best_val_nll": best_val}
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(best_row, ensure_ascii=False, sort_keys=True) + "\n")
                print(json.dumps(best_row, ensure_ascii=False, sort_keys=True), flush=True)
            model.train()
        if step % int(args.save_every) == 0:
            save_checkpoint(args.output_dir / f"checkpoint_step_{step:07d}.pt", model, optimizer, scaler, step, args, {"step": step})

    save_checkpoint(args.output_dir / "checkpoint_last.pt", model, optimizer, scaler, step, args, {"step": step})
    print(json.dumps({"event": "done", "step": step, "output_dir": str(args.output_dir)}, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
