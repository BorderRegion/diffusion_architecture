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
            return {"codes": arrays["codes"].copy(), "patch_ids": arrays["patch_ids"].copy()}
        finally:
            arrays.close()


_WORKER_CACHE: NpzShardCache | None = None


def latent_index(latent_dir: Path, split: str) -> tuple[dict[str, tuple[str, int]], dict[str, Dict[str, Any]], list[str]]:
    rows_by_id = {str(row["patch_id"]): dict(row) for row in read_jsonl(latent_dir / "latent_manifest.jsonl") if row.get("split") == split}
    locations: dict[str, tuple[str, int]] = {}
    ordered_ids: list[str] = []
    for shard in read_jsonl(latent_dir / "shard_manifest.jsonl"):
        if shard.get("split") != split:
            continue
        shard_rel = str(shard["shard"])
        arrays = np.load(latent_dir / shard_rel, allow_pickle=False)
        try:
            patch_ids = [str(item) for item in arrays["patch_ids"].tolist()]
        finally:
            arrays.close()
        for local_idx, patch_id in enumerate(patch_ids):
            locations[patch_id] = (shard_rel, local_idx)
            ordered_ids.append(patch_id)
    return locations, rows_by_id, ordered_ids


class PairedLatentDataset(Dataset):
    def __init__(
        self,
        coarse_latent_dir: Path,
        fine_latent_dir: Path,
        split: str,
        cache_shards: int,
        condition_mode: str,
        limit: int = 0,
    ):
        self.coarse_latent_dir = Path(coarse_latent_dir)
        self.fine_latent_dir = Path(fine_latent_dir)
        self.split = str(split)
        self.cache_shards = int(cache_shards)
        self.condition_mode = str(condition_mode)
        self.coarse_summary = json.loads((self.coarse_latent_dir / "summary.json").read_text(encoding="utf-8"))
        self.fine_summary = json.loads((self.fine_latent_dir / "summary.json").read_text(encoding="utf-8"))
        self.coarse_shape = tuple(int(x) for x in self.coarse_summary["latent_shape"])
        self.fine_shape = tuple(int(x) for x in self.fine_summary["latent_shape"])
        if len(self.coarse_shape) != 3 or len(self.fine_shape) != 3:
            raise ValueError(f"expected 3D latent shapes, got coarse={self.coarse_shape}, fine={self.fine_shape}")
        if any(f != c * 2 for c, f in zip(self.coarse_shape, self.fine_shape)):
            raise ValueError(f"fine latent shape must be 2x coarse shape, got coarse={self.coarse_shape}, fine={self.fine_shape}")
        self.coarse_codebook_size = int(self.coarse_summary["codebook_size"])
        self.fine_codebook_size = int(self.fine_summary["codebook_size"])

        coarse_locations, _coarse_rows, coarse_order = latent_index(self.coarse_latent_dir, self.split)
        fine_locations, fine_rows, _fine_order = latent_index(self.fine_latent_dir, self.split)
        samples: list[tuple[str, str, int, str, int]] = []
        rows: list[Dict[str, Any]] = []
        condition_ids: list[list[int]] = []
        for patch_id in coarse_order:
            if patch_id not in coarse_locations or patch_id not in fine_locations or patch_id not in fine_rows:
                continue
            coarse_shard, coarse_idx = coarse_locations[patch_id]
            fine_shard, fine_idx = fine_locations[patch_id]
            row = fine_rows[patch_id]
            samples.append((patch_id, coarse_shard, coarse_idx, fine_shard, fine_idx))
            rows.append(row)
            condition_ids.append(row_condition_ids(row, self.condition_mode))
        if int(limit) > 0:
            samples = samples[: int(limit)]
            rows = rows[: int(limit)]
            condition_ids = condition_ids[: int(limit)]
        if not samples:
            raise ValueError(f"no paired latent samples for split={split!r}")
        self.samples = samples
        self.rows = rows
        self.condition_ids = condition_ids
        self.condition_specs = condition_specs(self.condition_mode)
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

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        global _WORKER_CACHE
        if _WORKER_CACHE is None or _WORKER_CACHE.capacity != self.cache_shards:
            _WORKER_CACHE = NpzShardCache(self.cache_shards)
        _patch_id, coarse_shard, coarse_idx, fine_shard, fine_idx = self.samples[int(index)]
        coarse_arrays = _WORKER_CACHE.get(self.coarse_latent_dir / coarse_shard)
        fine_arrays = _WORKER_CACHE.get(self.fine_latent_dir / fine_shard)
        coarse = coarse_arrays["codes"][int(coarse_idx)].astype(np.int64, copy=False)
        fine = fine_arrays["codes"][int(fine_idx)].astype(np.int64, copy=False)
        return torch.from_numpy(coarse), torch.from_numpy(fine), torch.tensor(self.condition_ids[int(index)], dtype=torch.long)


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


class ConvBlock(nn.Module):
    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        groups = min(groups, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        self.net = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class LatentDetailRefiner(nn.Module):
    def __init__(
        self,
        coarse_codebook_size: int,
        fine_codebook_size: int,
        condition_sizes: list[int],
        channels: int = 192,
        blocks: int = 4,
        dropout: float = 0.0,
        coord_channels: bool = True,
    ):
        super().__init__()
        self.coarse_codebook_size = int(coarse_codebook_size)
        self.fine_codebook_size = int(fine_codebook_size)
        self.channels = int(channels)
        self.coord_channels = bool(coord_channels)
        self.coarse_embed = nn.Embedding(self.coarse_codebook_size, self.channels)
        self.condition_embeds = nn.ModuleList([nn.Embedding(int(size), self.channels) for size in condition_sizes])
        self.stem = nn.Sequential(nn.Conv3d(self.channels, self.channels, kernel_size=3, padding=1), nn.SiLU(inplace=True))
        self.up = nn.ConvTranspose3d(self.channels, self.channels, kernel_size=4, stride=2, padding=1)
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

    def forward(self, coarse_codes: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        x = self.coarse_embed(coarse_codes.long()).permute(0, 4, 1, 2, 3).contiguous()
        x = self.stem(x)
        cond = self.condition_vector(condition)
        if cond is not None:
            x = x + cond[:, :, None, None, None]
        x = self.up(x)
        if self.coord_proj is not None:
            x = x + self.coord_features(x)
        if cond is not None:
            x = x + cond[:, :, None, None, None]
        x = self.blocks(x)
        x = self.dropout(x)
        return self.head(x)


def token_metrics(logits: torch.Tensor, target: torch.Tensor, loss: torch.Tensor | None = None) -> Dict[str, float]:
    pred = logits.argmax(dim=1)
    acc = pred.eq(target).float().mean()
    out = {"token_acc": float(acc.detach().cpu().item())}
    if loss is not None:
        out["token_nll"] = float(loss.detach().cpu().item())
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
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a coarse 8^3 latent to fine 16^3 latent detail refiner.")
    parser.add_argument("--coarse-latent-dir", type=Path, required=True)
    parser.add_argument("--fine-latent-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition-mode", choices=CONDITION_MODE_CHOICES, default="style")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-shards", type=int, default=8)
    parser.add_argument("--channels", type=int, default=192)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--no-coord-channels", action="store_true")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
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

    model = LatentDetailRefiner(
        coarse_codebook_size=train_set.coarse_codebook_size,
        fine_codebook_size=train_set.fine_codebook_size,
        condition_sizes=train_set.condition_sizes,
        channels=args.channels,
        blocks=args.blocks,
        dropout=args.dropout,
        coord_channels=not args.no_coord_channels,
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
        "coarse_latent_shape": list(train_set.coarse_shape),
        "fine_latent_shape": list(train_set.fine_shape),
        "coarse_codebook_size": train_set.coarse_codebook_size,
        "fine_codebook_size": train_set.fine_codebook_size,
        "condition_names": train_set.condition_names,
        "condition_specs": train_set.condition_specs,
        "condition_sizes": train_set.condition_sizes,
        "train_condition_counts": train_set.condition_counts,
        "val_condition_counts": val_set.condition_counts,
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
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(coarse, condition)
            loss = F.cross_entropy(logits, target)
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
                **token_metrics(logits.detach(), target, loss.detach()),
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
                    val_coarse, val_fine, val_condition = val_batch
                    val_coarse = val_coarse.to(device, non_blocking=True).long()
                    val_target = val_fine.to(device, non_blocking=True).long()
                    val_condition = val_condition.to(device, non_blocking=True).long()
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_coarse, val_condition)
                        val_loss = F.cross_entropy(val_logits, val_target)
                    val_rows.append(token_metrics(val_logits, val_target, val_loss))
            model.train()
            avg = average_dict(val_rows)
            row = {"event": "val", "step": step, **{f"val_{key}": value for key, value in avg.items()}}
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)

        if args.save_every and step % args.save_every == 0:
            save_checkpoint(args.output_dir / f"checkpoint_step_{step:07d}.pt", model, optimizer, scaler, step, args, {"step": step})

    save_checkpoint(args.output_dir / "checkpoint_last.pt", model, optimizer, scaler, step, args, {"step": step})
    print(json.dumps({"event": "done", "step": step, "output_dir": str(args.output_dir)}, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
