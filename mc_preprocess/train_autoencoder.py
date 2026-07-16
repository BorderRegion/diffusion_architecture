from __future__ import annotations

import argparse
import json
import math
import os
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


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonable_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_jsonable_value(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable_value(item) for key, item in value.items()}
    return value


def jsonable_args(args: argparse.Namespace) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in vars(args).items():
        out[key] = _jsonable_value(value)
    return out


class ShardCache:
    def __init__(self, capacity: int = 2):
        self.capacity = max(1, int(capacity))
        self.cache: OrderedDict[str, Any] = OrderedDict()

    def get(self, path: Path):
        key = str(path)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        arrays = np.load(path, allow_pickle=False)
        self.cache[key] = arrays
        self.cache.move_to_end(key)
        while len(self.cache) > self.capacity:
            _, old = self.cache.popitem(last=False)
            old.close()
        return arrays


_WORKER_CACHE: ShardCache | None = None


FILL_BUCKET_ORDER = ["lt_0.5pct", "0.5_2pct", "2_5pct", "5_10pct", "10_20pct", "20_50pct", "ge_50pct"]


def fill_bucket(ratio: float) -> str:
    if ratio < 0.005:
        return "lt_0.5pct"
    if ratio < 0.02:
        return "0.5_2pct"
    if ratio < 0.05:
        return "2_5pct"
    if ratio < 0.10:
        return "5_10pct"
    if ratio < 0.20:
        return "10_20pct"
    if ratio < 0.50:
        return "20_50pct"
    return "ge_50pct"


def parse_bucket_weights(spec: str) -> Dict[str, float]:
    weights: Dict[str, float] = {}
    if not spec:
        return weights
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"invalid bucket weight item: {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if key not in FILL_BUCKET_ORDER:
            raise ValueError(f"unknown fill bucket {key!r}; expected one of {FILL_BUCKET_ORDER}")
        weights[key] = float(value)
    return weights


def parse_csv_set(spec: str) -> set[str]:
    return {item.strip() for item in spec.split(",") if item.strip()}


def patch_row_accepts_filter(
    row: Dict[str, Any],
    crop_kinds: set[str] | None = None,
    include_labels: set[str] | None = None,
    exclude_labels: set[str] | None = None,
    min_fill: float = 0.0,
    max_fill: float = 1.0,
    max_source_dim: int = 0,
    min_source_y: int = 0,
    min_horizontal_dim: int = 0,
) -> bool:
    if crop_kinds and str(row.get("crop_kind") or "") not in crop_kinds:
        return False
    labels = {str(label) for label in (row.get("labels") or [])}
    if include_labels and not include_labels.issubset(labels):
        return False
    if exclude_labels and labels.intersection(exclude_labels):
        return False
    fill = float(row.get("fill_ratio") or 0.0)
    if fill < float(min_fill) or fill > float(max_fill):
        return False
    source_shape = row.get("source_shape") or []
    if source_shape and len(source_shape) >= 3:
        sx, sy, sz = [int(x) for x in source_shape[:3]]
        if max_source_dim > 0 and max(sx, sy, sz) > int(max_source_dim):
            return False
        if min_source_y > 0 and sy < int(min_source_y):
            return False
        if min_horizontal_dim > 0 and max(sx, sz) < int(min_horizontal_dim):
            return False
    return True


class PatchShardDataset(Dataset):
    def __init__(
        self,
        export_dir: Path,
        split: str,
        vocab_size: int,
        shuffle_indices: bool,
        seed: int,
        cache_shards: int,
        limit: int = 0,
        fill_balance: bool = False,
        fill_bucket_weights: str = "",
        fill_balance_size: int = 0,
        crop_kinds: str = "",
        include_labels: str = "",
        exclude_labels: str = "",
        min_fill: float = 0.0,
        max_fill: float = 1.0,
        max_source_dim: int = 0,
        min_source_y: int = 0,
        min_horizontal_dim: int = 0,
    ):
        self.export_dir = export_dir
        self.split = split
        self.summary = load_json(export_dir / "reports" / "summary.json")
        self.patch_size = int(self.summary["patch_size"])
        self.vocab_report = load_json(export_dir / "train_vocab" / f"vocab_{vocab_size}.json")
        self.vocab_size = int(self.vocab_report["actual_vocab_size"])
        self.block_to_vocab = np.load(export_dir / "train_vocab" / f"block_id_to_vocab_{vocab_size}.npy", allow_pickle=False)
        self.cache_shards = int(cache_shards)

        shard_rows = [row for row in read_jsonl(export_dir / "shard_manifest.jsonl") if row.get("split") == split]
        manifest_rows = [row for row in read_jsonl(export_dir / "patch_manifest.jsonl") if row.get("split") == split]
        samples: list[tuple[str, int]] = []
        for row in shard_rows:
            for local_idx in range(int(row["patches"])):
                samples.append((row["shard"], local_idx))
        if len(manifest_rows) != len(samples):
            raise ValueError(f"manifest/shard count mismatch for split={split}: {len(manifest_rows)} vs {len(samples)}")
        crop_kind_set = parse_csv_set(crop_kinds)
        include_label_set = parse_csv_set(include_labels)
        exclude_label_set = parse_csv_set(exclude_labels)
        if (
            crop_kind_set
            or include_label_set
            or exclude_label_set
            or min_fill > 0
            or max_fill < 1.0
            or max_source_dim > 0
            or min_source_y > 0
            or min_horizontal_dim > 0
        ):
            pairs = [
                (sample, row)
                for sample, row in zip(samples, manifest_rows)
                if patch_row_accepts_filter(
                    row,
                    crop_kinds=crop_kind_set,
                    include_labels=include_label_set,
                    exclude_labels=exclude_label_set,
                    min_fill=min_fill,
                    max_fill=max_fill,
                    max_source_dim=max_source_dim,
                    min_source_y=min_source_y,
                    min_horizontal_dim=min_horizontal_dim,
                )
            ]
            samples = [sample for sample, _ in pairs]
            manifest_rows = [row for _, row in pairs]
        self.base_size = len(samples)
        self.fill_bucket_counts = {bucket: 0 for bucket in FILL_BUCKET_ORDER}
        for row in manifest_rows:
            ratio = float(row.get("fill_ratio", 0.0))
            self.fill_bucket_counts[fill_bucket(ratio)] += 1
        self.fill_balance = bool(fill_balance)
        self.fill_bucket_weights = parse_bucket_weights(fill_bucket_weights)
        self.fill_balance_size = int(fill_balance_size)

        if fill_balance:
            samples = self._resample_by_fill_bucket(samples, manifest_rows, seed)
        if shuffle_indices:
            rng = random.Random(seed)
            rng.shuffle(samples)
        if limit:
            samples = samples[: int(limit)]
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def _resample_by_fill_bucket(
        self,
        samples: list[tuple[str, int]],
        manifest_rows: list[Dict[str, Any]],
        seed: int,
    ) -> list[tuple[str, int]]:
        groups: dict[str, list[tuple[str, int]]] = {bucket: [] for bucket in FILL_BUCKET_ORDER}
        for sample, row in zip(samples, manifest_rows):
            groups[fill_bucket(float(row.get("fill_ratio", 0.0)))].append(sample)
        non_empty = [bucket for bucket in FILL_BUCKET_ORDER if groups[bucket]]
        if not non_empty:
            return samples
        target_size = self.fill_balance_size if self.fill_balance_size > 0 else len(samples)
        raw_weights = {bucket: self.fill_bucket_weights.get(bucket, 1.0) for bucket in non_empty}
        weight_sum = sum(max(0.0, value) for value in raw_weights.values())
        if weight_sum <= 0:
            raise ValueError("fill bucket weights must include at least one positive weight")
        rng = random.Random(seed)
        balanced: list[tuple[str, int]] = []
        for bucket in non_empty:
            portion = max(0.0, raw_weights[bucket]) / weight_sum
            take = int(round(target_size * portion))
            if take <= 0:
                continue
            group = groups[bucket]
            balanced.extend(group[rng.randrange(len(group))] for _ in range(take))
        while len(balanced) < target_size:
            bucket = rng.choices(non_empty, weights=[max(0.0, raw_weights[bucket]) for bucket in non_empty], k=1)[0]
            group = groups[bucket]
            balanced.append(group[rng.randrange(len(group))])
        if len(balanced) > target_size:
            rng.shuffle(balanced)
            balanced = balanced[:target_size]
        return balanced

    def __getitem__(self, index: int) -> torch.Tensor:
        global _WORKER_CACHE
        if _WORKER_CACHE is None or _WORKER_CACHE.capacity != self.cache_shards:
            _WORKER_CACHE = ShardCache(self.cache_shards)
        shard_rel, local_idx = self.samples[index]
        arrays = _WORKER_CACHE.get(self.export_dir / shard_rel)
        coords = arrays[f"coords_{local_idx}"].astype(np.int64, copy=False)
        block_ids = arrays[f"block_ids_{local_idx}"].astype(np.int64, copy=False)
        dense = np.zeros((self.patch_size, self.patch_size, self.patch_size), dtype=np.int64)
        if len(coords):
            vocab_ids = self.block_to_vocab[block_ids]
            dense[coords[:, 0], coords[:, 1], coords[:, 2]] = vocab_ids
        return torch.from_numpy(dense)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int = 8):
        super().__init__()
        groups = min(groups, out_channels)
        while out_channels % groups != 0 and groups > 1:
            groups -= 1
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VoxelAutoencoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 16, base_channels: int = 24, latent_channels: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        c = base_channels
        self.enc0 = ConvBlock(embed_dim, c)
        self.down1 = nn.Conv3d(c, c * 2, kernel_size=4, stride=2, padding=1)
        self.enc1 = ConvBlock(c * 2, c * 2)
        self.down2 = nn.Conv3d(c * 2, c * 4, kernel_size=4, stride=2, padding=1)
        self.enc2 = ConvBlock(c * 4, c * 4)
        self.down3 = nn.Conv3d(c * 4, latent_channels, kernel_size=4, stride=2, padding=1)
        self.mid = ConvBlock(latent_channels, latent_channels)
        self.up2 = nn.ConvTranspose3d(latent_channels, c * 4, kernel_size=4, stride=2, padding=1)
        self.dec2 = ConvBlock(c * 4, c * 4)
        self.up1 = nn.ConvTranspose3d(c * 4, c * 2, kernel_size=4, stride=2, padding=1)
        self.dec1 = ConvBlock(c * 2, c * 2)
        self.up0 = nn.ConvTranspose3d(c * 2, c, kernel_size=4, stride=2, padding=1)
        self.dec0 = ConvBlock(c, c)
        self.head = nn.Conv3d(c, vocab_size, kernel_size=1)

    def forward(self, target_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(target_ids).permute(0, 4, 1, 2, 3).contiguous()
        x = self.enc0(x)
        x = self.enc1(self.down1(x))
        x = self.enc2(self.down2(x))
        x = self.mid(self.down3(x))
        x = self.dec2(self.up2(x))
        x = self.dec1(self.up1(x))
        x = self.dec0(self.up0(x))
        return self.head(x)


def balanced_ce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    air_weight: float,
    balanced: bool,
    sample_balanced: bool = False,
    occupancy_loss_weight: float = 0.0,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, target, reduction="none")
    loss: torch.Tensor
    if sample_balanced:
        flat_ce = ce.view(ce.shape[0], -1)
        flat_target = target.view(target.shape[0], -1)
        non_air = flat_target.ne(0)
        air = ~non_air
        sample_losses = []
        for sample_idx in range(flat_ce.shape[0]):
            terms = []
            if bool(non_air[sample_idx].any()):
                terms.append(flat_ce[sample_idx][non_air[sample_idx]].mean())
            if bool(air[sample_idx].any()) and air_weight > 0:
                terms.append(float(air_weight) * flat_ce[sample_idx][air[sample_idx]].mean())
            if terms:
                sample_losses.append(torch.stack(terms).sum())
            else:
                sample_losses.append(flat_ce[sample_idx].mean())
        loss = torch.stack(sample_losses).mean()
    elif balanced:
        non_air = target.ne(0)
        air = ~non_air
        terms = []
        if bool(non_air.any()):
            terms.append(ce[non_air].mean())
        if bool(air.any()) and air_weight > 0:
            terms.append(float(air_weight) * ce[air].mean())
        if not terms:
            loss = ce.mean()
        else:
            loss = torch.stack(terms).sum()
    elif air_weight >= 0.999:
        loss = ce.mean()
    else:
        weights = torch.ones_like(ce)
        weights = torch.where(target == 0, weights * float(air_weight), weights)
        loss = (ce * weights).sum() / weights.sum().clamp_min(1.0)

    if occupancy_loss_weight > 0:
        air_logit = logits[:, 0]
        non_air_logit = torch.logsumexp(logits[:, 1:], dim=1)
        occupancy_logits = non_air_logit - air_logit
        occupancy_target = target.ne(0).float()
        occupancy_loss = F.binary_cross_entropy_with_logits(occupancy_logits, occupancy_target)
        loss = loss + float(occupancy_loss_weight) * occupancy_loss
    return loss


@torch.no_grad()
def batch_metrics(logits: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    pred = logits.argmax(dim=1)
    correct = pred.eq(target)
    non_air = target.ne(0)
    air = ~non_air
    result = {
        "acc": float(correct.float().mean().item()),
        "non_air_ratio": float(non_air.float().mean().item()),
        "pred_non_air_ratio": float(pred.ne(0).float().mean().item()),
    }
    if bool(non_air.any()):
        result["non_air_acc"] = float(correct[non_air].float().mean().item())
    else:
        result["non_air_acc"] = math.nan
    if bool(air.any()):
        result["air_acc"] = float(correct[air].float().mean().item())
    else:
        result["air_acc"] = math.nan
    return result


def average_dict(rows: list[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    out = {}
    for key in keys:
        vals = [row[key] for row in rows if not math.isnan(float(row[key]))]
        out[key] = float(sum(vals) / max(1, len(vals)))
    return out


def make_loader(dataset: PatchShardDataset, batch_size: int, workers: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=workers > 0,
        prefetch_factor=2 if workers > 0 else None,
        generator=generator,
    )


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
    parser = argparse.ArgumentParser(description="Train a compact 3D voxel autoencoder on Minecraft patch shards.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-shards", type=int, default=2)
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--latent-channels", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--air-weight", type=float, default=0.02)
    parser.add_argument("--balanced-loss", action="store_true")
    parser.add_argument("--sample-balanced-loss", action="store_true")
    parser.add_argument("--occupancy-loss-weight", type=float, default=0.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--fill-balance", action="store_true", help="Resample train patches to balance fill-ratio buckets.")
    parser.add_argument(
        "--fill-bucket-weights",
        default="",
        help="Comma-separated bucket weights, e.g. lt_0.5pct=3,0.5_2pct=3,2_5pct=2.",
    )
    parser.add_argument("--fill-balance-size", type=int, default=0, help="Virtual train set size after fill balancing.")
    parser.add_argument("--resume", type=Path, help="Resume training from a checkpoint.")
    parser.add_argument("--resume-model-only", action="store_true", help="Load only model weights from --resume.")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = PatchShardDataset(
        args.export_dir,
        split="train",
        vocab_size=args.vocab_size,
        shuffle_indices=True,
        seed=args.seed,
        cache_shards=args.cache_shards,
        limit=args.train_limit,
        fill_balance=args.fill_balance,
        fill_bucket_weights=args.fill_bucket_weights,
        fill_balance_size=args.fill_balance_size,
    )
    val_set = PatchShardDataset(
        args.export_dir,
        split="val",
        vocab_size=args.vocab_size,
        shuffle_indices=False,
        seed=args.seed,
        cache_shards=args.cache_shards,
        limit=args.val_limit,
    )
    train_loader = make_loader(train_set, args.batch_size, args.workers, args.seed)
    val_loader = make_loader(val_set, args.batch_size, max(0, min(args.workers, 4)), args.seed + 1)

    model = VoxelAutoencoder(
        vocab_size=train_set.vocab_size,
        embed_dim=args.embed_dim,
        base_channels=args.base_channels,
        latent_channels=args.latent_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    step = 0
    resume_info: Dict[str, Any] | None = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        step = int(checkpoint.get("step", 0))
        if not args.resume_model_only:
            if "optimizer" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if "scaler" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler"])
        resume_info = {
            "path": str(args.resume),
            "step": step,
            "model_only": bool(args.resume_model_only),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"
    config = {
        "args": jsonable_args(args),
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "train_size": len(train_set),
        "train_base_size": getattr(train_set, "base_size", len(train_set)),
        "train_fill_bucket_counts": train_set.fill_bucket_counts,
        "val_size": len(val_set),
        "actual_vocab_size": train_set.vocab_size,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "resume": resume_info,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "config", **config}, ensure_ascii=False, sort_keys=True), flush=True)
    if resume_info:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": "resume", **resume_info}, ensure_ascii=False, sort_keys=True) + "\n")
        print(json.dumps({"event": "resume", **resume_info}, ensure_ascii=False, sort_keys=True), flush=True)

    start = time.perf_counter()
    train_iter = iter(train_loader)
    while step < args.steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        step += 1
        target = batch.to(device, non_blocking=True).long()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(target)
            loss = balanced_ce_loss(
                logits,
                target,
                args.air_weight,
                args.balanced_loss,
                sample_balanced=args.sample_balanced_loss,
                occupancy_loss_weight=args.occupancy_loss_weight,
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0 or step == 1:
            elapsed = time.perf_counter() - start
            metrics = batch_metrics(logits.detach(), target)
            row = {
                "event": "train",
                "step": step,
                "loss": float(loss.detach().cpu().item()),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": elapsed,
                "steps_per_second": step / max(elapsed, 1e-9),
                "max_cuda_mem_gb": torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0,
                **metrics,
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
                    val_target = val_batch.to(device, non_blocking=True).long()
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_target)
                        val_loss = balanced_ce_loss(
                            val_logits,
                            val_target,
                            args.air_weight,
                            args.balanced_loss,
                            sample_balanced=args.sample_balanced_loss,
                            occupancy_loss_weight=args.occupancy_loss_weight,
                        )
                    val_metrics = batch_metrics(val_logits, val_target)
                    val_rows.append({"loss": float(val_loss.detach().cpu().item()), **val_metrics})
            model.train()
            avg = average_dict(val_rows)
            row = {"event": "val", "step": step, **{f"val_{k}": v for k, v in avg.items()}}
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
