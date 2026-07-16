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

from .train_autoencoder import average_dict, jsonable_args
from .train_factorized_token_transformer_prior import CONDITION_MODE_CHOICES, FactorizedTokenDataset, make_loader


class FactorizedMaskedTokenTransformerPrior(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 192,
        layers: int = 4,
        heads: int = 6,
        dropout: float = 0.1,
        ff_mult: int = 4,
        condition_sizes: list[int] | None = None,
        null_condition: bool = False,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.mask_token = self.vocab_size
        self.condition_sizes = [int(size) for size in condition_sizes] if condition_sizes is not None else []
        self.null_condition = bool(null_condition)
        self.token_embed = nn.Embedding(self.vocab_size + 1, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, d_model))
        self.condition_embeds = nn.ModuleList(
            [nn.Embedding(size + (1 if self.null_condition else 0), d_model) for size in self.condition_sizes]
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_model * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.vocab_size)

    def condition_vector(self, condition: torch.Tensor | None) -> torch.Tensor | None:
        if not self.condition_embeds:
            return None
        if condition is None:
            raise ValueError("condition ids are required for this checkpoint")
        if condition.dim() == 1:
            condition = condition.unsqueeze(1)
        if condition.shape[1] != len(self.condition_embeds):
            raise ValueError(f"expected {len(self.condition_embeds)} condition ids, got {condition.shape[1]}")
        out = self.condition_embeds[0](condition[:, 0].long())
        for idx, embed in enumerate(self.condition_embeds[1:], start=1):
            out = out + embed(condition[:, idx].long())
        return out

    def forward(self, input_tokens: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        flat = input_tokens.view(input_tokens.shape[0], -1).long()
        if flat.shape[1] != self.seq_len:
            raise ValueError(f"expected seq_len={self.seq_len}, got {flat.shape[1]}")
        x = self.token_embed(flat) + self.pos_embed
        cond = self.condition_vector(condition)
        if cond is not None:
            x = x + cond.unsqueeze(1)
        x = self.blocks(x)
        return self.head(self.norm(x))


def corrupt_tokens(
    tokens: torch.Tensor,
    mask_token: int,
    min_ratio: float,
    max_ratio: float,
    fixed_ratio: float = 0.0,
    full_mask_prob: float = 0.0,
    nonzero_mask_multiplier: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target = tokens.view(tokens.shape[0], -1).long()
    batch, seq_len = target.shape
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
    mask_prob = ratios[:, None].expand(batch, seq_len)
    multiplier = max(0.0, float(nonzero_mask_multiplier))
    if multiplier and multiplier != 1.0:
        mask_prob = torch.where(target.ne(0), (mask_prob * multiplier).clamp(max=1.0), mask_prob)
    mask = torch.rand((batch, seq_len), device=target.device).lt(mask_prob)
    empty_rows = ~mask.any(dim=1)
    if bool(empty_rows.any()):
        row_ids = torch.nonzero(empty_rows, as_tuple=False).flatten()
        col_ids = torch.randint(0, seq_len, (int(row_ids.numel()),), device=target.device)
        mask[row_ids, col_ids] = True
    corrupted = target.clone()
    corrupted[mask] = int(mask_token)
    return corrupted, mask, ratios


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


def masked_ce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    nonzero_loss_weight: float = 1.0,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    flat_target = target.view(target.shape[0], -1).long()
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        flat_target.reshape(-1),
        reduction="none",
        label_smoothing=float(label_smoothing),
    ).view_as(flat_target)
    weights = torch.ones_like(ce)
    if nonzero_loss_weight and float(nonzero_loss_weight) != 1.0:
        weights = weights + flat_target.ne(0).float() * (float(nonzero_loss_weight) - 1.0)
    masked_weight = weights * mask.float()
    return (ce * masked_weight).sum() / masked_weight.sum().clamp_min(1.0)


def masked_token_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    loss: torch.Tensor | None = None,
    mask_ratios: torch.Tensor | None = None,
) -> dict[str, float]:
    flat_target = target.view(target.shape[0], -1).long()
    masked_logits = logits[mask]
    masked_target = flat_target[mask]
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
        nll = F.cross_entropy(masked_logits, masked_target)
    else:
        nll = loss.detach()
    pred = masked_logits.argmax(dim=-1)
    nonzero = masked_target.ne(0)
    zero = masked_target.eq(0)
    out = {
        "token_nll": float(nll.detach().cpu().item()),
        "token_ppl": float(math.exp(min(20.0, nll.detach().cpu().item()))),
        "token_acc": float((pred == masked_target).float().mean().detach().cpu().item()),
        "target_nonzero_token_ratio": float(nonzero.float().mean().detach().cpu().item()),
        "pred_nonzero_token_ratio": float(pred.ne(0).float().mean().detach().cpu().item()),
        "mask_ratio": float(mask.float().mean().detach().cpu().item()),
    }
    if mask_ratios is not None:
        out["sampled_mask_ratio"] = float(mask_ratios.float().mean().detach().cpu().item())
    if bool(nonzero.any()):
        out["nonzero_token_acc"] = float((pred[nonzero] == masked_target[nonzero]).float().mean().detach().cpu().item())
    if bool(zero.any()):
        out["zero_token_acc"] = float((pred[zero] == masked_target[zero]).float().mean().detach().cpu().item())
    return out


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
            "model_kind": "masked_token_transformer_prior",
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a masked-token Transformer prior over factorized occupancy tokens.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=2)
    parser.add_argument("--token-block", type=int, default=2)
    parser.add_argument("--condition-mode", choices=CONDITION_MODE_CHOICES, default="structure")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-shards", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ff-mult", type=int, default=4)
    parser.add_argument("--mask-min-ratio", type=float, default=0.1)
    parser.add_argument("--mask-max-ratio", type=float, default=1.0)
    parser.add_argument("--val-mask-ratio", type=float, default=1.0)
    parser.add_argument("--full-mask-prob", type=float, default=0.0)
    parser.add_argument("--nonzero-mask-multiplier", type=float, default=1.0)
    parser.add_argument("--nonzero-loss-weight", type=float, default=2.5)
    parser.add_argument("--condition-dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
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

    train_set = FactorizedTokenDataset(
        args.factorized_dir,
        "train",
        args.factor,
        args.token_block,
        args.condition_mode,
        args.cache_shards,
        args.train_limit,
        args.seed,
        True,
    )
    val_set = FactorizedTokenDataset(
        args.factorized_dir,
        "val",
        args.factor,
        args.token_block,
        args.condition_mode,
        args.cache_shards,
        args.val_limit,
        args.seed,
        False,
    )
    train_loader = make_loader(train_set, args.batch_size, args.workers, args.seed, shuffle=True, drop_last=True)
    val_loader = make_loader(val_set, args.batch_size, max(0, min(args.workers, 4)), args.seed + 1, shuffle=False, drop_last=False)
    model = FactorizedMaskedTokenTransformerPrior(
        vocab_size=train_set.vocab_size,
        seq_len=train_set.seq_len,
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
        ff_mult=args.ff_mult,
        condition_sizes=train_set.condition_sizes,
        null_condition=bool(args.condition_dropout > 0),
    ).to(device)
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
        "train_size": len(train_set),
        "val_size": len(val_set),
        "patch_size": train_set.patch_size,
        "factor": train_set.factor,
        "grid_size": train_set.grid_size,
        "token_block": train_set.token_block,
        "macro_size": train_set.macro_size,
        "seq_len": train_set.seq_len,
        "vocab_size": train_set.vocab_size,
        "mask_token": train_set.vocab_size,
        "condition_mode": args.condition_mode,
        "condition_names": train_set.condition_names,
        "condition_specs": train_set.condition_specs,
        "condition_sizes": train_set.condition_sizes,
        "null_condition": bool(args.condition_dropout > 0),
        "condition_dropout": float(args.condition_dropout),
        "train_condition_counts": train_set.condition_counts,
        "val_condition_counts": val_set.condition_counts,
        "model_kind": "masked_token_transformer_prior",
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "resume": resume_info,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "config", **config}, ensure_ascii=False, sort_keys=True), flush=True)

    best_val_nll = float("inf")
    start_time = time.perf_counter()
    train_iter = iter(train_loader)
    while step < args.steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        step += 1
        target = batch["tokens"].to(device, non_blocking=True).long()
        condition = batch["condition"].to(device, non_blocking=True).long() if train_set.condition_sizes else None
        model_condition, condition_dropout_actual = apply_condition_dropout(
            condition,
            train_set.condition_sizes,
            args.condition_dropout,
        )
        optimizer.zero_grad(set_to_none=True)
        corrupted, mask, mask_ratios = corrupt_tokens(
            target,
            model.mask_token,
            args.mask_min_ratio,
            args.mask_max_ratio,
            full_mask_prob=args.full_mask_prob,
            nonzero_mask_multiplier=args.nonzero_mask_multiplier,
        )
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(corrupted, model_condition)
            loss = masked_ce_loss(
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
                **masked_token_metrics(logits.detach(), target, mask, loss, mask_ratios),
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
                    val_target = val_batch["tokens"].to(device, non_blocking=True).long()
                    val_condition = val_batch["condition"].to(device, non_blocking=True).long() if val_set.condition_sizes else None
                    val_corrupted, val_mask, val_mask_ratios = corrupt_tokens(
                        val_target,
                        model.mask_token,
                        args.mask_min_ratio,
                        args.mask_max_ratio,
                        fixed_ratio=args.val_mask_ratio,
                    )
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_corrupted, val_condition)
                        val_loss = masked_ce_loss(
                            val_logits,
                            val_target,
                            val_mask,
                            nonzero_loss_weight=args.nonzero_loss_weight,
                            label_smoothing=args.label_smoothing,
                        )
                    val_rows.append(masked_token_metrics(val_logits, val_target, val_mask, val_loss, val_mask_ratios))
            model.train()
            avg = average_dict(val_rows)
            row = {"event": "val", "step": step, **{f"val_{key}": value for key, value in avg.items()}}
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
            val_nll = row.get("val_token_nll")
            if val_nll is not None and math.isfinite(float(val_nll)) and float(val_nll) < best_val_nll:
                best_val_nll = float(val_nll)
                save_checkpoint(args.output_dir / "checkpoint_best_nll.pt", model, optimizer, scaler, step, args, {"step": step, "best_val_nll": best_val_nll, "val": row})
                best_row = {"event": "best", "step": step, "best_val_nll": best_val_nll}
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
