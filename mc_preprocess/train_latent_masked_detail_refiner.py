from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .train_autoencoder import average_dict, jsonable_args
from .train_latent_detail_refiner import ConvBlock, PairedLatentDataset, make_loader
from .train_latent_transformer import CONDITION_MODE_CHOICES


def apply_condition_dropout(
    condition: torch.Tensor | None,
    condition_sizes: list[int],
    dropout_prob: float,
) -> tuple[torch.Tensor | None, float]:
    if condition is None or not condition_sizes:
        return condition, 0.0
    prob = max(0.0, min(1.0, float(dropout_prob)))
    if prob <= 0.0:
        return condition, 0.0
    dropped = torch.rand((condition.shape[0],), device=condition.device).lt(prob)
    if not bool(dropped.any()):
        return condition, 0.0
    out = condition.clone()
    null_ids = torch.tensor(condition_sizes, dtype=out.dtype, device=out.device)
    out[dropped] = null_ids.unsqueeze(0)
    return out, float(dropped.float().mean().detach().cpu().item())


def corrupt_fine_tokens(
    tokens: torch.Tensor,
    mask_token: int,
    min_ratio: float,
    max_ratio: float,
    fixed_ratio: float = 0.0,
    full_mask_prob: float = 0.0,
    nonzero_mask_multiplier: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target = tokens.long()
    batch = target.shape[0]
    flat = target.view(batch, -1)
    if fixed_ratio and fixed_ratio > 0:
        ratios = torch.full((batch,), float(fixed_ratio), device=target.device)
    else:
        lo = max(0.0, min(1.0, float(min_ratio)))
        hi = max(lo, min(1.0, float(max_ratio)))
        ratios = torch.empty((batch,), device=target.device).uniform_(lo, hi)
        full_prob = max(0.0, min(1.0, float(full_mask_prob)))
        if full_prob > 0:
            full_rows = torch.rand((batch,), device=target.device).lt(full_prob)
            ratios = torch.where(full_rows, torch.ones_like(ratios), ratios)
    mask_prob = ratios[:, None].expand_as(flat)
    multiplier = max(0.0, float(nonzero_mask_multiplier))
    if multiplier and multiplier != 1.0:
        mask_prob = torch.where(flat.ne(0), (mask_prob * multiplier).clamp(max=1.0), mask_prob)
    flat_mask = torch.rand(flat.shape, device=target.device).lt(mask_prob)
    empty_rows = ~flat_mask.any(dim=1)
    if bool(empty_rows.any()):
        row_ids = torch.nonzero(empty_rows, as_tuple=False).flatten()
        col_ids = torch.randint(0, flat.shape[1], (int(row_ids.numel()),), device=target.device)
        flat_mask[row_ids, col_ids] = True
    corrupted = flat.clone()
    corrupted[flat_mask] = int(mask_token)
    return corrupted.view_as(target), flat_mask.view_as(target), ratios


class MaskedLatentDetailDenoiser(nn.Module):
    def __init__(
        self,
        coarse_codebook_size: int,
        fine_codebook_size: int,
        condition_sizes: list[int],
        channels: int = 192,
        blocks: int = 6,
        dropout: float = 0.05,
        coord_channels: bool = True,
        null_condition: bool = False,
    ):
        super().__init__()
        self.coarse_codebook_size = int(coarse_codebook_size)
        self.fine_codebook_size = int(fine_codebook_size)
        self.mask_token = self.fine_codebook_size
        self.channels = int(channels)
        self.coord_channels = bool(coord_channels)
        self.null_condition = bool(null_condition)
        self.condition_sizes = [int(size) for size in condition_sizes]

        self.coarse_embed = nn.Embedding(self.coarse_codebook_size, self.channels)
        self.fine_embed = nn.Embedding(self.fine_codebook_size + 1, self.channels)
        self.condition_embeds = nn.ModuleList(
            [nn.Embedding(size + (1 if self.null_condition else 0), self.channels) for size in self.condition_sizes]
        )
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
        self.coord_proj = nn.Conv3d(3, self.channels, kernel_size=1) if self.coord_channels else None
        self.blocks = nn.Sequential(*[ConvBlock(self.channels) for _ in range(int(blocks))])
        self.dropout = nn.Dropout3d(float(dropout)) if float(dropout) > 0 else nn.Identity()
        self.head = nn.Conv3d(self.channels, self.fine_codebook_size, kernel_size=1)

    def condition_vector(self, condition: torch.Tensor | None) -> torch.Tensor | None:
        if not self.condition_embeds:
            return None
        if condition is None:
            raise ValueError("condition ids are required")
        if condition.dim() == 1:
            condition = condition.unsqueeze(1)
        if condition.shape[1] != len(self.condition_embeds):
            raise ValueError(f"expected {len(self.condition_embeds)} condition ids, got {condition.shape[1]}")
        vectors = [embed(condition[:, idx].long()) for idx, embed in enumerate(self.condition_embeds)]
        out = vectors[0]
        for vector in vectors[1:]:
            out = out + vector
        return out

    def coord_features(self, x: torch.Tensor) -> torch.Tensor:
        assert self.coord_proj is not None
        b, _c, sx, sy, sz = x.shape
        coords = torch.meshgrid(
            torch.linspace(-1.0, 1.0, sx, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, sy, device=x.device, dtype=x.dtype),
            torch.linspace(-1.0, 1.0, sz, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        grid = torch.stack(coords, dim=0).unsqueeze(0).expand(b, -1, -1, -1, -1)
        return self.coord_proj(grid)

    def forward(
        self,
        coarse_codes: torch.Tensor,
        fine_input_tokens: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        coarse = self.coarse_embed(coarse_codes.long()).permute(0, 4, 1, 2, 3).contiguous()
        coarse = self.coarse_stem(coarse)
        cond = self.condition_vector(condition)
        if cond is not None:
            coarse = coarse + cond[:, :, None, None, None]
        coarse = self.coarse_up(coarse)

        fine = self.fine_embed(fine_input_tokens.long()).permute(0, 4, 1, 2, 3).contiguous()
        x = self.mix(torch.cat([coarse, fine], dim=1))
        if self.coord_proj is not None:
            x = x + self.coord_features(x)
        if cond is not None:
            x = x + cond[:, :, None, None, None]
        x = self.blocks(x)
        x = self.dropout(x)
        return self.head(x)


def masked_ce_loss_3d(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    nonzero_loss_weight: float = 1.0,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    ce = F.cross_entropy(
        logits,
        target.long(),
        reduction="none",
        label_smoothing=float(label_smoothing),
    )
    weights = torch.ones_like(ce)
    if nonzero_loss_weight and float(nonzero_loss_weight) != 1.0:
        weights = weights + target.ne(0).float() * (float(nonzero_loss_weight) - 1.0)
    masked_weight = weights * mask.float()
    return (ce * masked_weight).sum() / masked_weight.sum().clamp_min(1.0)


def masked_token_metrics_3d(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    loss: torch.Tensor | None = None,
    mask_ratios: torch.Tensor | None = None,
) -> Dict[str, float]:
    pred = logits.argmax(dim=1)
    masked_target = target[mask]
    masked_pred = pred[mask]
    if masked_target.numel() == 0:
        return {
            "token_nll": float(loss.detach().cpu().item()) if loss is not None else 0.0,
            "token_ppl": 1.0,
            "token_acc": 0.0,
            "target_nonzero_token_ratio": 0.0,
            "pred_nonzero_token_ratio": 0.0,
            "mask_ratio": 0.0,
        }
    if loss is None:
        nll = F.cross_entropy(logits.permute(0, 2, 3, 4, 1)[mask], masked_target)
    else:
        nll = loss.detach()
    nonzero = masked_target.ne(0)
    zero = masked_target.eq(0)
    out: Dict[str, float] = {
        "token_nll": float(nll.detach().cpu().item()),
        "token_ppl": float(math.exp(min(20.0, nll.detach().cpu().item()))),
        "token_acc": float((masked_pred == masked_target).float().mean().detach().cpu().item()),
        "target_nonzero_token_ratio": float(nonzero.float().mean().detach().cpu().item()),
        "pred_nonzero_token_ratio": float(masked_pred.ne(0).float().mean().detach().cpu().item()),
        "mask_ratio": float(mask.float().mean().detach().cpu().item()),
    }
    if mask_ratios is not None:
        out["sampled_mask_ratio"] = float(mask_ratios.float().mean().detach().cpu().item())
    if bool(nonzero.any()):
        out["nonzero_token_acc"] = float((masked_pred[nonzero] == masked_target[nonzero]).float().mean().detach().cpu().item())
    if bool(zero.any()):
        out["zero_token_acc"] = float((masked_pred[zero] == masked_target[zero]).float().mean().detach().cpu().item())
    return out


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    step: int,
    args: argparse.Namespace,
    metrics: Dict[str, Any],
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
            "model_kind": "masked_latent_detail_denoiser",
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a masked 8^3-conditioned denoiser for 16^3 latent detail tokens.")
    parser.add_argument("--coarse-latent-dir", type=Path, required=True)
    parser.add_argument("--fine-latent-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition-mode", choices=CONDITION_MODE_CHOICES, default="style")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-shards", type=int, default=8)
    parser.add_argument("--channels", type=int, default=192)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--no-coord-channels", action="store_true")
    parser.add_argument("--mask-min-ratio", type=float, default=0.25)
    parser.add_argument("--mask-max-ratio", type=float, default=1.0)
    parser.add_argument("--val-mask-ratio", type=float, default=1.0)
    parser.add_argument("--full-mask-prob", type=float, default=0.35)
    parser.add_argument("--nonzero-mask-multiplier", type=float, default=1.0)
    parser.add_argument("--nonzero-loss-weight", type=float, default=1.0)
    parser.add_argument("--condition-dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--val-batches", type=int, default=32)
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

    train_set = PairedLatentDataset(
        args.coarse_latent_dir,
        args.fine_latent_dir,
        "train",
        args.cache_shards,
        args.condition_mode,
        args.train_limit,
    )
    val_set = PairedLatentDataset(
        args.coarse_latent_dir,
        args.fine_latent_dir,
        "val",
        args.cache_shards,
        args.condition_mode,
        args.val_limit,
    )
    train_loader = make_loader(train_set, args.batch_size, args.workers, args.seed, shuffle=True, drop_last=True)
    val_loader = make_loader(val_set, args.batch_size, max(0, min(args.workers, 4)), args.seed + 1, shuffle=False, drop_last=False)

    null_condition = bool(args.condition_dropout > 0)
    model = MaskedLatentDetailDenoiser(
        coarse_codebook_size=train_set.coarse_codebook_size,
        fine_codebook_size=train_set.fine_codebook_size,
        condition_sizes=train_set.condition_sizes,
        channels=args.channels,
        blocks=args.blocks,
        dropout=args.dropout,
        coord_channels=not args.no_coord_channels,
        null_condition=null_condition,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    step = 0
    resume_info: Dict[str, Any] | None = None
    best_val_nll = float("inf")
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
        checkpoint_metrics = checkpoint.get("metrics", {})
        if isinstance(checkpoint_metrics, dict) and math.isfinite(float(checkpoint_metrics.get("best_val_nll", float("inf")))):
            best_val_nll = float(checkpoint_metrics["best_val_nll"])
        resume_info = {"path": str(args.resume), "checkpoint_step": checkpoint_step, "model_only": bool(args.resume_model_only)}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"
    config = {
        "args": jsonable_args(args),
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "train_size": len(train_set),
        "val_size": len(val_set),
        "coarse_latent_shape": list(train_set.coarse_shape),
        "fine_latent_shape": list(train_set.fine_shape),
        "coarse_codebook_size": train_set.coarse_codebook_size,
        "fine_codebook_size": train_set.fine_codebook_size,
        "mask_token": train_set.fine_codebook_size,
        "condition_mode": args.condition_mode,
        "condition_names": train_set.condition_names,
        "condition_specs": train_set.condition_specs,
        "condition_sizes": train_set.condition_sizes,
        "null_condition": null_condition,
        "condition_dropout": float(args.condition_dropout),
        "train_condition_counts": train_set.condition_counts,
        "val_condition_counts": val_set.condition_counts,
        "model_kind": "masked_latent_detail_denoiser",
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "resume": resume_info,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "config", **config}, ensure_ascii=False, sort_keys=True), flush=True)

    start_time = time.perf_counter()
    train_iter = iter(train_loader)
    while step < args.steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        step += 1
        coarse, fine, condition = batch
        coarse = coarse.to(device, non_blocking=True).long()
        target = fine.to(device, non_blocking=True).long()
        condition = condition.to(device, non_blocking=True).long()
        model_condition, condition_dropout_actual = apply_condition_dropout(
            condition,
            train_set.condition_sizes,
            args.condition_dropout,
        )
        corrupted, mask, mask_ratios = corrupt_fine_tokens(
            target,
            model.mask_token,
            args.mask_min_ratio,
            args.mask_max_ratio,
            full_mask_prob=args.full_mask_prob,
            nonzero_mask_multiplier=args.nonzero_mask_multiplier,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(coarse, corrupted, model_condition)
            loss = masked_ce_loss_3d(
                logits,
                target,
                mask,
                nonzero_loss_weight=args.nonzero_loss_weight,
                label_smoothing=args.label_smoothing,
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0 or step == 1:
            elapsed = time.perf_counter() - start_time
            row = {
                "event": "train",
                "step": step,
                "loss": float(loss.detach().cpu().item()),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": elapsed,
                "steps_per_second": step / max(elapsed, 1e-9),
                "max_cuda_mem_gb": torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0,
                "condition_dropout_actual": condition_dropout_actual,
                **masked_token_metrics_3d(logits.detach(), target, mask, loss.detach(), mask_ratios),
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
                    val_coarse, val_fine, val_condition = val_batch
                    val_coarse = val_coarse.to(device, non_blocking=True).long()
                    val_target = val_fine.to(device, non_blocking=True).long()
                    val_condition = val_condition.to(device, non_blocking=True).long()
                    val_corrupted, val_mask, val_mask_ratios = corrupt_fine_tokens(
                        val_target,
                        model.mask_token,
                        args.mask_min_ratio,
                        args.mask_max_ratio,
                        fixed_ratio=args.val_mask_ratio,
                    )
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_coarse, val_corrupted, val_condition)
                        val_loss = masked_ce_loss_3d(
                            val_logits,
                            val_target,
                            val_mask,
                            nonzero_loss_weight=args.nonzero_loss_weight,
                            label_smoothing=args.label_smoothing,
                        )
                    val_rows.append(masked_token_metrics_3d(val_logits, val_target, val_mask, val_loss, val_mask_ratios))
            model.train()
            avg = average_dict(val_rows)
            row = {"event": "val", "step": step, **{f"val_{key}": value for key, value in avg.items()}}
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
            val_nll = row.get("val_token_nll")
            if val_nll is not None and math.isfinite(float(val_nll)) and float(val_nll) < best_val_nll:
                best_val_nll = float(val_nll)
                save_checkpoint(
                    args.output_dir / "checkpoint_best_nll.pt",
                    model,
                    optimizer,
                    scaler,
                    step,
                    args,
                    {"step": step, "best_val_nll": best_val_nll, "val": row},
                )
                best_row = {"event": "best", "step": step, "best_val_nll": best_val_nll}
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(best_row, ensure_ascii=False, sort_keys=True) + "\n")
                print(json.dumps(best_row, ensure_ascii=False, sort_keys=True), flush=True)

        if args.save_every and step % args.save_every == 0:
            save_checkpoint(args.output_dir / f"checkpoint_step_{step:07d}.pt", model, optimizer, scaler, step, args, {"step": step, "best_val_nll": best_val_nll})

    save_checkpoint(args.output_dir / "checkpoint_last.pt", model, optimizer, scaler, step, args, {"step": step, "best_val_nll": best_val_nll})
    print(json.dumps({"event": "done", "step": step, "output_dir": str(args.output_dir)}, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
