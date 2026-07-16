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

from .train_autoencoder import average_dict, jsonable_args
from .train_factorized_masked_token_prior import apply_condition_dropout, corrupt_tokens
from .train_factorized_occupancy import NpzShardCache, factor_key, read_jsonl, unpack_bool_grid
from .train_factorized_token_transformer_prior import CONDITION_MODE_CHOICES, condition_specs, make_loader, row_condition_ids
from .train_factorized_layout_map_prior import height_map_from_grid


_WORKER_CACHE: NpzShardCache | None = None


def load_shape_clusters(path: Path | None) -> tuple[dict[str, int], int]:
    if path is None:
        return {}, 0
    data = json.loads(path.read_text(encoding="utf-8"))
    assignments = data.get("assignments")
    if not isinstance(assignments, dict):
        raise ValueError(f"{path} must contain an assignments object")
    clusters = int(data.get("clusters") or 0)
    if clusters <= 0:
        cluster_ids = [int(v) for v in assignments.values()]
        clusters = max(cluster_ids) + 1 if cluster_ids else 0
    if clusters <= 0:
        raise ValueError(f"{path} has no valid clusters")
    return {str(k): int(v) for k, v in assignments.items()}, clusters


class FactorizedFootprintDataset(Dataset):
    def __init__(
        self,
        factorized_dir: Path,
        split: str,
        factor: int = 2,
        token_block: int = 2,
        condition_mode: str = "structure",
        cache_shards: int = 2,
        limit: int = 0,
        seed: int = 1234,
        shuffle_indices: bool = False,
        shape_cluster_json: Path | None = None,
    ):
        self.factorized_dir = factorized_dir
        self.split = split
        self.factor = int(factor)
        self.token_block = int(token_block)
        self.condition_mode = condition_mode
        self.cache_shards = int(cache_shards)
        self.summary = json.loads((factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.summary["patch_size"])
        self.downsample_factors = [int(v) for v in self.summary.get("downsample_factors", [])]
        if self.factor < 1 or self.patch_size % self.factor != 0:
            raise ValueError(f"invalid factor f{self.factor} for patch_size={self.patch_size}")
        if self.factor > 1 and self.factor not in self.downsample_factors:
            raise ValueError(f"factor f{self.factor} is not present in factorized export")
        self.grid_size = self.patch_size // self.factor
        if self.grid_size % self.token_block != 0:
            raise ValueError(f"grid_size={self.grid_size} is not divisible by token_block={self.token_block}")
        self.map_size = self.grid_size // self.token_block
        self.seq_len = self.map_size**2
        self.vocab_size = 2
        self.shape_cluster_assignments, self.shape_cluster_count = load_shape_clusters(shape_cluster_json)
        self.condition_specs = condition_specs(condition_mode)
        if self.shape_cluster_count > 0:
            self.condition_specs = [
                *self.condition_specs,
                {"name": "shape_cluster", "values": [str(idx) for idx in range(self.shape_cluster_count)]},
            ]
        self.condition_sizes = [len(spec["values"]) for spec in self.condition_specs]
        self.condition_names = [str(spec["name"]) for spec in self.condition_specs]
        self.condition_counts = {
            str(spec["name"]): {str(value): 0 for value in spec["values"]} for spec in self.condition_specs
        }

        patch_rows = list(read_jsonl(factorized_dir / "patch_manifest.jsonl"))
        rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        for row in patch_rows:
            rows_by_split.setdefault(str(row.get("split")), []).append(row)

        samples: list[tuple[str, int, list[int]]] = []
        for shard_row in [row for row in read_jsonl(factorized_dir / "shard_manifest.jsonl") if row.get("split") == split]:
            patches = int(shard_row["patches"])
            rel = str(shard_row["shard"])
            split_rows = rows_by_split.get(split, [])
            row_slice = split_rows[int(shard_row.get("start", 0)) : int(shard_row.get("end", 0))] if split_rows else []
            if split_rows and len(row_slice) != patches:
                raise ValueError(f"manifest slice mismatch for {rel}: {len(row_slice)} rows vs {patches} patches")
            for idx in range(patches):
                row = row_slice[idx] if row_slice else {}
                cond = row_condition_ids(row, condition_mode) if self.condition_specs else []
                if self.shape_cluster_count > 0:
                    patch_id = str(row.get("patch_id"))
                    if patch_id not in self.shape_cluster_assignments:
                        raise ValueError(f"missing shape cluster assignment for patch_id={patch_id!r}")
                    cond = [*cond, int(self.shape_cluster_assignments[patch_id])]
                samples.append((rel, idx, cond))
                for dim, cond_id in enumerate(cond):
                    spec = self.condition_specs[dim]
                    self.condition_counts[str(spec["name"])][str(spec["values"][int(cond_id)])] += 1
        if shuffle_indices:
            random.Random(seed).shuffle(samples)
        if limit and limit > 0:
            samples = samples[: int(limit)]
        if not samples:
            raise ValueError(f"no factorized samples found for split={split!r}")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        global _WORKER_CACHE
        if _WORKER_CACHE is None or _WORKER_CACHE.capacity != self.cache_shards:
            _WORKER_CACHE = NpzShardCache(self.cache_shards)
        shard_rel, local_idx, condition = self.samples[index]
        arrays = _WORKER_CACHE.get(self.factorized_dir / shard_rel)
        occ = unpack_bool_grid(
            arrays[factor_key(self.factor, local_idx)],
            (self.grid_size, self.grid_size, self.grid_size),
        ).astype(bool, copy=False)
        footprint = (height_map_from_grid(occ, self.token_block) > 0).astype(np.int64, copy=False)
        return {
            "tokens": torch.from_numpy(footprint.reshape(-1)),
            "condition": torch.tensor(condition, dtype=torch.long),
        }


class FootprintMaskedTransformerPrior(nn.Module):
    def __init__(
        self,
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
        self.vocab_size = 2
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


def footprint_metrics(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, loss: torch.Tensor | None = None) -> dict[str, float]:
    flat_target = target.view(target.shape[0], -1).long()
    masked_logits = logits[mask]
    masked_target = flat_target[mask]
    if masked_target.numel() == 0:
        return {"token_nll": float(loss.detach().cpu().item()) if loss is not None else 0.0}
    nll = loss.detach() if loss is not None else F.cross_entropy(masked_logits, masked_target)
    pred = masked_logits.argmax(dim=-1)
    pos = masked_target.eq(1)
    neg = masked_target.eq(0)
    out = {
        "token_nll": float(nll.detach().cpu().item()),
        "token_ppl": float(math.exp(min(20.0, nll.detach().cpu().item()))),
        "token_acc": float((pred == masked_target).float().mean().detach().cpu().item()),
        "target_footprint_ratio": float(pos.float().mean().detach().cpu().item()),
        "pred_footprint_ratio": float(pred.eq(1).float().mean().detach().cpu().item()),
        "mask_ratio": float(mask.float().mean().detach().cpu().item()),
    }
    if bool(pos.any()):
        out["positive_acc"] = float((pred[pos] == 1).float().mean().detach().cpu().item())
    if bool(neg.any()):
        out["negative_acc"] = float((pred[neg] == 0).float().mean().detach().cpu().item())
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
            "model_kind": "footprint_masked_transformer_prior",
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a masked-token prior over binary 2D footprint maps.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=2)
    parser.add_argument("--token-block", type=int, default=2)
    parser.add_argument("--condition-mode", choices=CONDITION_MODE_CHOICES, default="structure")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-shards", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ff-mult", type=int, default=4)
    parser.add_argument("--mask-min-ratio", type=float, default=0.1)
    parser.add_argument("--mask-max-ratio", type=float, default=1.0)
    parser.add_argument("--val-mask-ratio", type=float, default=1.0)
    parser.add_argument("--full-mask-prob", type=float, default=0.35)
    parser.add_argument("--positive-mask-multiplier", type=float, default=2.0)
    parser.add_argument("--positive-loss-weight", type=float, default=3.0)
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
    parser.add_argument("--shape-cluster-json", type=Path)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = FactorizedFootprintDataset(
        args.factorized_dir,
        "train",
        args.factor,
        args.token_block,
        args.condition_mode,
        args.cache_shards,
        args.train_limit,
        args.seed,
        True,
        args.shape_cluster_json,
    )
    val_set = FactorizedFootprintDataset(
        args.factorized_dir,
        "val",
        args.factor,
        args.token_block,
        args.condition_mode,
        args.cache_shards,
        args.val_limit,
        args.seed,
        False,
        args.shape_cluster_json,
    )
    train_loader = make_loader(train_set, args.batch_size, args.workers, args.seed, shuffle=True, drop_last=True)
    val_loader = make_loader(val_set, args.batch_size, max(0, min(args.workers, 4)), args.seed + 1, shuffle=False, drop_last=False)

    model = FootprintMaskedTransformerPrior(
        train_set.seq_len,
        args.d_model,
        args.layers,
        args.heads,
        args.dropout,
        args.ff_mult,
        train_set.condition_sizes,
        null_condition=bool(args.condition_dropout > 0),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))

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
        "map_size": train_set.map_size,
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
        "model_kind": "footprint_masked_transformer_prior",
        "model_parameters": sum(p.numel() for p in model.parameters()),
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "config", **config}, ensure_ascii=False, sort_keys=True), flush=True)

    best_val_nll = float("inf")
    start_time = time.perf_counter()
    step = 0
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
        model_condition, condition_dropout_actual = apply_condition_dropout(condition, train_set.condition_sizes, args.condition_dropout)
        corrupted, mask, mask_ratios = corrupt_tokens(
            target,
            model.mask_token,
            args.mask_min_ratio,
            args.mask_max_ratio,
            full_mask_prob=args.full_mask_prob,
            nonzero_mask_multiplier=args.positive_mask_multiplier,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(corrupted, model_condition)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target.reshape(-1),
                reduction="none",
                label_smoothing=float(args.label_smoothing),
            ).view_as(target)
            weights = torch.ones_like(loss) + target.eq(1).float() * (float(args.positive_loss_weight) - 1.0)
            masked_weight = weights * mask.float()
            loss = (loss * masked_weight).sum() / masked_weight.sum().clamp_min(1.0)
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
                "sampled_mask_ratio": float(mask_ratios.float().mean().detach().cpu().item()),
                **footprint_metrics(logits.detach(), target, mask, loss),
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
                    val_corrupted, val_mask, _ = corrupt_tokens(
                        val_target,
                        model.mask_token,
                        args.mask_min_ratio,
                        args.mask_max_ratio,
                        fixed_ratio=args.val_mask_ratio,
                    )
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_corrupted, val_condition)
                        val_loss = F.cross_entropy(
                            val_logits.reshape(-1, val_logits.shape[-1]),
                            val_target.reshape(-1),
                            reduction="none",
                            label_smoothing=float(args.label_smoothing),
                        ).view_as(val_target)
                        weights = torch.ones_like(val_loss) + val_target.eq(1).float() * (float(args.positive_loss_weight) - 1.0)
                        masked_weight = weights * val_mask.float()
                        val_loss = (val_loss * masked_weight).sum() / masked_weight.sum().clamp_min(1.0)
                    val_rows.append(footprint_metrics(val_logits, val_target, val_mask, val_loss))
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
