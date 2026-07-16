from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .train_autoencoder import average_dict, jsonable_args
from .train_latent_masked_detail_refiner import apply_condition_dropout
from .train_latent_transformer import CONDITION_MODE_CHOICES, condition_specs, row_condition_ids


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


class NpzShardCache:
    def __init__(self, capacity: int):
        self.capacity = max(0, int(capacity))
        self.cache: OrderedDict[Path, Dict[str, np.ndarray]] = OrderedDict()

    def get(self, path: Path) -> Dict[str, np.ndarray]:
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
    def load(path: Path) -> Dict[str, np.ndarray]:
        arrays = np.load(path, allow_pickle=False)
        try:
            return {"codes": arrays["codes"].copy()}
        finally:
            arrays.close()


_WORKER_CACHE: NpzShardCache | None = None


class MaskedLatentShardDataset(Dataset):
    def __init__(
        self,
        latent_dir: Path,
        split: str,
        cache_shards: int,
        limit: int = 0,
        condition_mode: str = "style_semantic",
        style_filter: str = "",
    ):
        self.latent_dir = latent_dir
        self.split = split
        self.cache_shards = int(cache_shards)
        self.condition_mode = condition_mode
        self.style_filter = style_filter
        self.summary = json.loads((latent_dir / "summary.json").read_text(encoding="utf-8"))
        manifest_rows = list(read_jsonl(latent_dir / "latent_manifest.jsonl"))
        shard_rows = [row for row in read_jsonl(latent_dir / "shard_manifest.jsonl") if row.get("split") == split]
        samples: list[tuple[str, int]] = []
        for row in shard_rows:
            for idx in range(int(row["patches"])):
                samples.append((str(row["shard"]), idx))
        split_manifest = [row for row in manifest_rows if row.get("split") == split]
        if len(split_manifest) != len(samples):
            raise ValueError(f"latent manifest/shard count mismatch for split={split}: {len(split_manifest)} vs {len(samples)}")
        if style_filter:
            filtered_samples: list[tuple[str, int]] = []
            filtered_rows: list[Dict[str, Any]] = []
            allowed = {item.strip() for item in style_filter.split(",") if item.strip()}
            for sample, row in zip(samples, split_manifest):
                if str(row.get("style") or "") in allowed:
                    filtered_samples.append(sample)
                    filtered_rows.append(row)
            samples = filtered_samples
            split_manifest = filtered_rows
        condition_ids = [row_condition_ids(row, condition_mode) for row in split_manifest]
        if limit and limit > 0:
            samples = samples[:limit]
            split_manifest = split_manifest[:limit]
            condition_ids = condition_ids[:limit]
        if not samples:
            raise ValueError(f"no latent samples found for split={split!r}, style_filter={style_filter!r}")
        self.samples = samples
        self.condition_ids = condition_ids
        self.rows = split_manifest
        self.latent_shape = tuple(int(x) for x in self.summary["latent_shape"])
        self.seq_len = int(math.prod(self.latent_shape))
        self.codebook_size = int(self.summary["codebook_size"])
        self.condition_specs = condition_specs(condition_mode)
        self.condition_sizes = [len(spec["values"]) for spec in self.condition_specs]
        self.condition_names = [str(spec["name"]) for spec in self.condition_specs]
        self.condition_counts = {
            str(spec["name"]): {str(value): 0 for value in spec["values"]} for spec in self.condition_specs
        }
        for ids in condition_ids:
            for dim, cond_id in enumerate(ids):
                spec = self.condition_specs[dim]
                self.condition_counts[str(spec["name"])][str(spec["values"][int(cond_id)])] += 1

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        global _WORKER_CACHE
        if _WORKER_CACHE is None or _WORKER_CACHE.capacity != self.cache_shards:
            _WORKER_CACHE = NpzShardCache(self.cache_shards)
        shard_rel, local_idx = self.samples[index]
        arrays = _WORKER_CACHE.get(self.latent_dir / shard_rel)
        codes = arrays["codes"][local_idx].astype(np.int64, copy=False)
        return torch.from_numpy(codes), torch.tensor(self.condition_ids[index], dtype=torch.long)


def make_loader(dataset: Dataset, batch_size: int, workers: int, seed: int, shuffle: bool, drop_last: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs: Dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": True,
        "drop_last": drop_last,
        "generator": generator,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


class MaskedLatentTokenTransformer(nn.Module):
    def __init__(
        self,
        codebook_size: int,
        seq_len: int,
        condition_sizes: list[int],
        d_model: int = 256,
        layers: int = 6,
        heads: int = 8,
        dropout: float = 0.1,
        ff_mult: int = 4,
        null_condition: bool = False,
    ):
        super().__init__()
        self.codebook_size = int(codebook_size)
        self.seq_len = int(seq_len)
        self.mask_token = self.codebook_size
        self.condition_sizes = [int(size) for size in condition_sizes]
        self.null_condition = bool(null_condition)
        self.token_embed = nn.Embedding(self.codebook_size + 1, int(d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, int(d_model)))
        self.condition_embeds = nn.ModuleList(
            [nn.Embedding(size + (1 if self.null_condition else 0), int(d_model)) for size in self.condition_sizes]
        )
        layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=int(heads),
            dim_feedforward=int(d_model) * int(ff_mult),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=int(layers), enable_nested_tensor=False)
        self.norm = nn.LayerNorm(int(d_model))
        self.head = nn.Linear(int(d_model), self.codebook_size)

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
    random_replace_prob: float = 0.0,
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
    mask = torch.rand(flat.shape, device=target.device).lt(ratios[:, None])
    empty_rows = ~mask.any(dim=1)
    if bool(empty_rows.any()):
        row_ids = torch.nonzero(empty_rows, as_tuple=False).flatten()
        col_ids = torch.randint(0, flat.shape[1], (int(row_ids.numel()),), device=target.device)
        mask[row_ids, col_ids] = True
    corrupted = flat.clone()
    random_replace = 0.0 < float(random_replace_prob) <= 1.0
    if random_replace:
        random_mask = mask & torch.rand(flat.shape, device=target.device).lt(float(random_replace_prob))
        random_values = torch.randint(0, int(mask_token), flat.shape, dtype=flat.dtype, device=target.device)
        corrupted[random_mask] = random_values[random_mask]
        corrupted[mask & ~random_mask] = int(mask_token)
    else:
        corrupted[mask] = int(mask_token)
    return corrupted.view_as(target), mask.view_as(target), ratios


def masked_ce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    flat_target = target.view(target.shape[0], -1).long()
    flat_mask = mask.view(mask.shape[0], -1)
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), flat_target.reshape(-1), reduction="none", label_smoothing=label_smoothing)
    ce = ce.view_as(flat_target)
    return (ce * flat_mask.float()).sum() / flat_mask.float().sum().clamp_min(1.0)


def masked_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    loss: torch.Tensor | None = None,
    ratios: torch.Tensor | None = None,
) -> Dict[str, float]:
    flat_target = target.view(target.shape[0], -1).long()
    flat_mask = mask.view(mask.shape[0], -1)
    pred = logits.argmax(dim=-1)
    selected_target = flat_target[flat_mask]
    selected_pred = pred[flat_mask]
    if selected_target.numel() == 0:
        return {
            "token_nll": float(loss.detach().cpu().item()) if loss is not None else 0.0,
            "token_ppl": 1.0,
            "token_acc": 0.0,
            "mask_ratio": 0.0,
        }
    if loss is None:
        nll = F.cross_entropy(logits[flat_mask], selected_target)
    else:
        nll = loss.detach()
    out = {
        "token_nll": float(nll.detach().cpu().item()),
        "token_ppl": float(math.exp(min(20.0, nll.detach().cpu().item()))),
        "token_acc": float((selected_pred == selected_target).float().mean().detach().cpu().item()),
        "mask_ratio": float(flat_mask.float().mean().detach().cpu().item()),
    }
    if ratios is not None:
        out["sampled_mask_ratio"] = float(ratios.float().mean().detach().cpu().item())
    return out


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    step: int,
    args: argparse.Namespace,
    config: Dict[str, Any],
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
            "config": config,
            "condition_specs": config.get("condition_specs"),
            "condition_sizes": config.get("condition_sizes"),
            "metrics": metrics,
            "model_kind": "masked_latent_coarse_prior",
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a bidirectional masked token prior over VQ latent grids.")
    parser.add_argument("latent_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition-mode", choices=CONDITION_MODE_CHOICES, default="style_semantic")
    parser.add_argument("--style-filter", default="", help="Optional comma-separated style filter, e.g. house or house,tower.")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-shards", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ff-mult", type=int, default=4)
    parser.add_argument("--mask-min-ratio", type=float, default=0.30)
    parser.add_argument("--mask-max-ratio", type=float, default=1.0)
    parser.add_argument("--val-mask-ratio", type=float, default=1.0)
    parser.add_argument("--full-mask-prob", type=float, default=0.35)
    parser.add_argument("--random-replace-prob", type=float, default=0.0)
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

    train_set = MaskedLatentShardDataset(
        args.latent_dir,
        "train",
        args.cache_shards,
        args.train_limit,
        args.condition_mode,
        args.style_filter,
    )
    val_set = MaskedLatentShardDataset(
        args.latent_dir,
        "val",
        args.cache_shards,
        args.val_limit,
        args.condition_mode,
        args.style_filter,
    )
    train_loader = make_loader(train_set, args.batch_size, args.workers, args.seed, shuffle=True, drop_last=True)
    val_loader = make_loader(val_set, args.batch_size, max(0, min(args.workers, 4)), args.seed + 1, shuffle=False, drop_last=False)

    null_condition = bool(args.condition_dropout > 0)
    model = MaskedLatentTokenTransformer(
        codebook_size=train_set.codebook_size,
        seq_len=train_set.seq_len,
        condition_sizes=train_set.condition_sizes,
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
        ff_mult=args.ff_mult,
        null_condition=null_condition,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    step = 0
    resume_info: Dict[str, Any] | None = None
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
        "codebook_size": train_set.codebook_size,
        "latent_shape": list(train_set.latent_shape),
        "seq_len": train_set.seq_len,
        "condition_mode": args.condition_mode,
        "condition_names": train_set.condition_names,
        "condition_specs": train_set.condition_specs,
        "condition_sizes": train_set.condition_sizes,
        "null_condition": null_condition,
        "condition_dropout": float(args.condition_dropout),
        "train_condition_counts": train_set.condition_counts,
        "val_condition_counts": val_set.condition_counts,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "model_kind": "masked_latent_coarse_prior",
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
        codes, condition = batch
        target = codes.to(device, non_blocking=True).long()
        condition = condition.to(device, non_blocking=True).long()
        model_condition, condition_dropout_actual = apply_condition_dropout(condition, train_set.condition_sizes, args.condition_dropout)
        corrupted, mask, ratios = corrupt_tokens(
            target,
            model.mask_token,
            args.mask_min_ratio,
            args.mask_max_ratio,
            full_mask_prob=args.full_mask_prob,
            random_replace_prob=args.random_replace_prob,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(corrupted, model_condition)
            loss = masked_ce_loss(logits, target, mask, args.label_smoothing)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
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
                **masked_metrics(logits.detach(), target, mask, loss.detach(), ratios),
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
                    val_codes, val_condition = val_batch
                    val_target = val_codes.to(device, non_blocking=True).long()
                    val_condition = val_condition.to(device, non_blocking=True).long()
                    val_corrupted, val_mask, val_ratios = corrupt_tokens(
                        val_target,
                        model.mask_token,
                        args.mask_min_ratio,
                        args.mask_max_ratio,
                        fixed_ratio=args.val_mask_ratio,
                    )
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_corrupted, val_condition)
                        val_loss = masked_ce_loss(val_logits, val_target, val_mask, args.label_smoothing)
                    val_rows.append(masked_metrics(val_logits, val_target, val_mask, val_loss, val_ratios))
            model.train()
            avg = average_dict(val_rows)
            row = {"event": "val", "step": step, **{f"val_{k}": v for k, v in avg.items()}}
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)

        if args.save_every and step % args.save_every == 0:
            save_checkpoint(args.output_dir / f"checkpoint_step_{step:07d}.pt", model, optimizer, scaler, step, args, config, {"step": step})

    save_checkpoint(args.output_dir / "checkpoint_last.pt", model, optimizer, scaler, step, args, config, {"step": step})
    print(json.dumps({"event": "done", "step": step, "output_dir": str(args.output_dir)}, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
