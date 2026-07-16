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
from .train_factorized_occupancy import NpzShardCache, factor_key, read_jsonl, unpack_bool_grid


_WORKER_CACHE: NpzShardCache | None = None


class CoarseOccupancyDataset(Dataset):
    def __init__(
        self,
        factorized_dir: Path,
        split: str,
        factor: int = 8,
        cache_shards: int = 2,
        limit: int = 0,
        seed: int = 1234,
        shuffle_indices: bool = False,
    ):
        self.factorized_dir = factorized_dir
        self.split = split
        self.factor = int(factor)
        self.cache_shards = int(cache_shards)
        self.summary = json.loads((factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.summary["patch_size"])
        if self.factor < 1 or self.patch_size % self.factor != 0:
            raise ValueError(f"invalid factor f{self.factor} for patch_size={self.patch_size}")
        if self.factor > 1 and self.factor not in [int(v) for v in self.summary.get("downsample_factors", [])]:
            raise ValueError(f"factor f{self.factor} is not present in factorized export")
        self.grid_size = self.patch_size // self.factor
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

    def __getitem__(self, index: int) -> torch.Tensor:
        global _WORKER_CACHE
        if _WORKER_CACHE is None or _WORKER_CACHE.capacity != self.cache_shards:
            _WORKER_CACHE = NpzShardCache(self.cache_shards)
        shard_rel, local_idx = self.samples[index]
        arrays = _WORKER_CACHE.get(self.factorized_dir / shard_rel)
        occ = unpack_bool_grid(
            arrays[factor_key(self.factor, local_idx)],
            (self.grid_size, self.grid_size, self.grid_size),
        )
        return torch.from_numpy(occ.reshape(-1).astype(np.float32, copy=False))


class CoarseOccupancyVAE(nn.Module):
    def __init__(self, dim: int, latent_dim: int = 32, hidden_dim: int = 256):
        super().__init__()
        self.dim = int(dim)
        self.latent_dim = int(latent_dim)
        self.encoder = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, dim),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.mu(h), self.logvar(h).clamp(-12.0, 8.0)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        return self.decode(z), mu, logvar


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


def vae_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    pos_weight: float,
    kl_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pos_weight_tensor = torch.tensor(float(pos_weight), device=logits.device, dtype=logits.dtype)
    recon = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight_tensor)
    kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    return recon + float(kl_weight) * kl, recon, kl


@torch.no_grad()
def occupancy_metrics(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    prob = logits.sigmoid()
    pred = prob.ge(float(threshold))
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
        "prob_mean": float(prob.mean().detach().cpu().item()),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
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
            "args": jsonable_args(args),
            "metrics": metrics,
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a tiny VAE prior for coarse factorized occupancy grids.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=8)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-shards", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pos-weight", type=float, default=2.0)
    parser.add_argument("--kl-weight", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-model-only", action="store_true")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = CoarseOccupancyDataset(args.factorized_dir, "train", args.factor, args.cache_shards, args.train_limit, args.seed, True)
    val_set = CoarseOccupancyDataset(args.factorized_dir, "val", args.factor, args.cache_shards, args.val_limit, args.seed, False)
    dim = train_set.grid_size**3
    model = CoarseOccupancyVAE(dim, args.latent_dim, args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    step = 0
    resume_info = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        checkpoint_step = int(checkpoint.get("step", 0))
        if not args.resume_model_only:
            step = checkpoint_step
        if not args.resume_model_only and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        resume_info = {
            "path": str(args.resume),
            "checkpoint_step": checkpoint_step,
            "model_only": bool(args.resume_model_only),
        }

    train_loader = make_loader(train_set, args.batch_size, args.workers, args.seed, True, True)
    val_loader = make_loader(val_set, args.batch_size, max(0, min(args.workers, 4)), args.seed + 1, False, False)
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
        "dim": dim,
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
        target = batch.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits, mu, logvar = model(target)
        loss, recon, kl = vae_loss(logits, target, mu, logvar, args.pos_weight, args.kl_weight)
        loss.backward()
        optimizer.step()

        if step % args.log_every == 0 or step == 1:
            elapsed = time.perf_counter() - start
            row = {
                "event": "train",
                "step": step,
                "loss": float(loss.detach().cpu().item()),
                "recon_loss": float(recon.detach().cpu().item()),
                "kl_loss": float(kl.detach().cpu().item()),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": elapsed,
                "steps_per_second": step / max(elapsed, 1e-9),
                **occupancy_metrics(logits.detach(), target),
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
                    val_target = val_batch.to(device, non_blocking=True)
                    val_logits, val_mu, val_logvar = model(val_target)
                    val_loss, val_recon, val_kl = vae_loss(val_logits, val_target, val_mu, val_logvar, args.pos_weight, args.kl_weight)
                    val_rows.append(
                        {
                            "loss": float(val_loss.detach().cpu().item()),
                            "recon_loss": float(val_recon.detach().cpu().item()),
                            "kl_loss": float(val_kl.detach().cpu().item()),
                            **occupancy_metrics(val_logits, val_target),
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
                save_checkpoint(args.output_dir / "checkpoint_best_iou.pt", model, optimizer, step, args, {"step": step, "best_val_iou": best_val_iou, "val": row})
                best_row = {"event": "best", "step": step, "best_val_iou": best_val_iou}
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(best_row, ensure_ascii=False, sort_keys=True) + "\n")
                print(json.dumps(best_row, ensure_ascii=False, sort_keys=True), flush=True)

        if args.save_every and step % args.save_every == 0:
            save_checkpoint(args.output_dir / f"checkpoint_step_{step:07d}.pt", model, optimizer, step, args, {"step": step})

    save_checkpoint(args.output_dir / "checkpoint_last.pt", model, optimizer, step, args, {"step": step})
    print(json.dumps({"event": "done", "step": step, "output_dir": str(args.output_dir)}, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
