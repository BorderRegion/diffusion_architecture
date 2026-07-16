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

from .train_autoencoder import (
    ConvBlock,
    PatchShardDataset,
    average_dict,
    balanced_ce_loss,
    batch_metrics,
    jsonable_args,
    make_loader,
)
from .dense_samples import ShardedDenseVoxelDataset


class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size: int, code_dim: int, commitment_weight: float = 0.25):
        super().__init__()
        self.codebook_size = int(codebook_size)
        self.code_dim = int(code_dim)
        self.commitment_weight = float(commitment_weight)
        self.embedding = nn.Embedding(self.codebook_size, self.code_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.codebook_size, 1.0 / self.codebook_size)

    def forward(self, z_e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        # z_e: [B, C, X, Y, Z]
        z_perm = z_e.permute(0, 2, 3, 4, 1).contiguous()
        flat = z_perm.view(-1, self.code_dim)
        codebook = self.embedding.weight
        distances = (
            flat.pow(2).sum(dim=1, keepdim=True)
            - 2 * flat @ codebook.t()
            + codebook.pow(2).sum(dim=1).unsqueeze(0)
        )
        code_ids = distances.argmin(dim=1)
        z_q = self.embedding(code_ids).view_as(z_perm).permute(0, 4, 1, 2, 3).contiguous()
        codebook_loss = F.mse_loss(z_q, z_e.detach())
        commitment_loss = F.mse_loss(z_e, z_q.detach())
        vq_loss = codebook_loss + self.commitment_weight * commitment_loss
        z_q_st = z_e + (z_q - z_e).detach()

        with torch.no_grad():
            counts = torch.bincount(code_ids, minlength=self.codebook_size).float()
            probs = counts / counts.sum().clamp_min(1.0)
            perplexity = torch.exp(-(probs * (probs + 1e-10).log()).sum())
            stats = {
                "vq_codebook_loss": float(codebook_loss.detach().cpu().item()),
                "vq_commitment_loss": float(commitment_loss.detach().cpu().item()),
                "vq_perplexity": float(perplexity.detach().cpu().item()),
                "vq_used_codes": float((counts > 0).sum().detach().cpu().item()),
            }
        code_ids = code_ids.view(z_perm.shape[0], z_perm.shape[1], z_perm.shape[2], z_perm.shape[3])
        return z_q_st, code_ids, vq_loss, stats


class EMAVectorQuantizer(nn.Module):
    def __init__(
        self,
        codebook_size: int,
        code_dim: int,
        commitment_weight: float = 0.25,
        decay: float = 0.99,
        epsilon: float = 1e-5,
    ):
        super().__init__()
        self.codebook_size = int(codebook_size)
        self.code_dim = int(code_dim)
        self.commitment_weight = float(commitment_weight)
        self.decay = float(decay)
        self.epsilon = float(epsilon)
        embedding = torch.empty(self.codebook_size, self.code_dim)
        embedding.uniform_(-1.0 / self.codebook_size, 1.0 / self.codebook_size)
        self.register_buffer("embedding", embedding)
        self.register_buffer("ema_cluster_size", torch.zeros(self.codebook_size))
        self.register_buffer("ema_weight", embedding.clone())

    def forward(self, z_e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        z_perm = z_e.permute(0, 2, 3, 4, 1).contiguous()
        flat = z_perm.view(-1, self.code_dim)
        distances = (
            flat.pow(2).sum(dim=1, keepdim=True)
            - 2 * flat @ self.embedding.t()
            + self.embedding.pow(2).sum(dim=1).unsqueeze(0)
        )
        code_ids = distances.argmin(dim=1)
        if self.training:
            with torch.no_grad():
                encodings = F.one_hot(code_ids, self.codebook_size).type(flat.dtype)
                cluster_size = encodings.sum(dim=0)
                embed_sum = encodings.t() @ flat
                self.ema_cluster_size.mul_(self.decay).add_(cluster_size.float(), alpha=1.0 - self.decay)
                self.ema_weight.mul_(self.decay).add_(embed_sum.float(), alpha=1.0 - self.decay)
                n = self.ema_cluster_size.sum()
                cluster_size = ((self.ema_cluster_size + self.epsilon) / (n + self.codebook_size * self.epsilon)) * n
                self.embedding.copy_(self.ema_weight / cluster_size.unsqueeze(1).clamp_min(self.epsilon))

        z_q = self.embedding[code_ids].view_as(z_perm).permute(0, 4, 1, 2, 3).contiguous()
        commitment_loss = F.mse_loss(z_e, z_q.detach())
        vq_loss = self.commitment_weight * commitment_loss
        z_q_st = z_e + (z_q - z_e).detach()

        with torch.no_grad():
            counts = torch.bincount(code_ids, minlength=self.codebook_size).float()
            probs = counts / counts.sum().clamp_min(1.0)
            perplexity = torch.exp(-(probs * (probs + 1e-10).log()).sum())
            stats = {
                "vq_codebook_loss": 0.0,
                "vq_commitment_loss": float(commitment_loss.detach().cpu().item()),
                "vq_perplexity": float(perplexity.detach().cpu().item()),
                "vq_used_codes": float((counts > 0).sum().detach().cpu().item()),
            }
        code_ids = code_ids.view(z_perm.shape[0], z_perm.shape[1], z_perm.shape[2], z_perm.shape[3])
        return z_q_st, code_ids, vq_loss, stats


def vq_logits_to_ids(logits: torch.Tensor, air_logit_bias: float = 0.0) -> torch.Tensor:
    if abs(float(air_logit_bias)) <= 1e-12:
        return logits.argmax(dim=1)
    air_score = logits[:, 0] + float(air_logit_bias)
    non_air_score, non_air_id = logits[:, 1:].max(dim=1)
    return torch.where(non_air_score > air_score, non_air_id + 1, torch.zeros_like(non_air_id))


class VQVoxelAutoencoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 20,
        base_channels: int = 32,
        latent_channels: int = 192,
        codebook_size: int = 512,
        code_dim: int = 192,
        commitment_weight: float = 0.25,
        quantizer: str = "standard",
        ema_decay: float = 0.99,
        latent_downsample: int = 8,
    ):
        super().__init__()
        if int(latent_downsample) not in {4, 8}:
            raise ValueError(f"latent_downsample must be 4 or 8, got {latent_downsample}")
        self.latent_downsample = int(latent_downsample)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        c = base_channels
        self.enc0 = ConvBlock(embed_dim, c)
        self.down1 = nn.Conv3d(c, c * 2, kernel_size=4, stride=2, padding=1)
        self.enc1 = ConvBlock(c * 2, c * 2)
        self.down2 = nn.Conv3d(c * 2, c * 4, kernel_size=4, stride=2, padding=1)
        self.enc2 = ConvBlock(c * 4, c * 4)
        if self.latent_downsample == 8:
            self.down3 = nn.Conv3d(c * 4, latent_channels, kernel_size=4, stride=2, padding=1)
        else:
            self.to_latent = nn.Conv3d(c * 4, latent_channels, kernel_size=3, padding=1)
        self.mid = ConvBlock(latent_channels, latent_channels)
        self.pre_quant = nn.Conv3d(latent_channels, code_dim, kernel_size=1)
        if quantizer == "ema":
            self.quantizer = EMAVectorQuantizer(codebook_size, code_dim, commitment_weight, decay=ema_decay)
        elif quantizer == "standard":
            self.quantizer = VectorQuantizer(codebook_size, code_dim, commitment_weight)
        else:
            raise ValueError(f"unknown quantizer: {quantizer}")
        self.post_quant = nn.Conv3d(code_dim, latent_channels, kernel_size=1)
        if self.latent_downsample == 8:
            self.up2 = nn.ConvTranspose3d(latent_channels, c * 4, kernel_size=4, stride=2, padding=1)
            self.dec2 = ConvBlock(c * 4, c * 4)
            self.up1 = nn.ConvTranspose3d(c * 4, c * 2, kernel_size=4, stride=2, padding=1)
        else:
            self.up1 = nn.ConvTranspose3d(latent_channels, c * 2, kernel_size=4, stride=2, padding=1)
        self.dec1 = ConvBlock(c * 2, c * 2)
        self.up0 = nn.ConvTranspose3d(c * 2, c, kernel_size=4, stride=2, padding=1)
        self.dec0 = ConvBlock(c, c)
        self.head = nn.Conv3d(c, vocab_size, kernel_size=1)

    def encode_continuous(self, target_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(target_ids).permute(0, 4, 1, 2, 3).contiguous()
        x = self.enc0(x)
        x = self.enc1(self.down1(x))
        x = self.enc2(self.down2(x))
        if self.latent_downsample == 8:
            x = self.down3(x)
        else:
            x = self.to_latent(x)
        x = self.mid(x)
        return self.pre_quant(x)

    def decode_quantized(self, z_q: torch.Tensor) -> torch.Tensor:
        x = self.post_quant(z_q)
        if self.latent_downsample == 8:
            x = self.dec2(self.up2(x))
        x = self.dec1(self.up1(x))
        x = self.dec0(self.up0(x))
        return self.head(x)

    def forward(self, target_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        z_e = self.encode_continuous(target_ids)
        z_q, code_ids, vq_loss, stats = self.quantizer(z_e)
        logits = self.decode_quantized(z_q)
        return logits, code_ids, vq_loss, stats

    @torch.no_grad()
    def encode_codes(self, target_ids: torch.Tensor) -> torch.Tensor:
        z_e = self.encode_continuous(target_ids)
        _, code_ids, _, _ = self.quantizer(z_e)
        return code_ids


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


def load_autoencoder_init(model: VQVoxelAutoencoder, checkpoint_path: Path) -> Dict[str, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    source = checkpoint["model"]
    target = model.state_dict()
    copied = {}
    for key, value in source.items():
        if key in target and target[key].shape == value.shape:
            target[key] = value
            copied[key] = 1
    model.load_state_dict(target)
    return {"source_keys": len(source), "copied_keys": len(copied)}


@torch.no_grad()
def initialize_codebook_from_encoder(
    model: VQVoxelAutoencoder,
    loader,
    device: torch.device,
    batches: int,
    seed: int,
) -> Dict[str, Any]:
    if batches <= 0:
        return {"enabled": False}
    model.eval()
    vectors = []
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= batches:
            break
        target = batch.to(device, non_blocking=True).long()
        z_e = model.encode_continuous(target).detach().cpu()
        flat = z_e.permute(0, 2, 3, 4, 1).contiguous().view(-1, model.quantizer.code_dim)
        vectors.append(flat)
    if not vectors:
        return {"enabled": True, "vectors": 0, "initialized": False}
    all_vectors = torch.cat(vectors, dim=0)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    codebook_size = model.quantizer.codebook_size
    if all_vectors.shape[0] >= codebook_size:
        idx = torch.randperm(all_vectors.shape[0], generator=generator)[:codebook_size]
        init = all_vectors[idx]
    else:
        idx = torch.randint(0, all_vectors.shape[0], (codebook_size,), generator=generator)
        init = all_vectors[idx]
    if isinstance(model.quantizer.embedding, nn.Embedding):
        model.quantizer.embedding.weight.copy_(init.to(model.quantizer.embedding.weight.device))
    else:
        init = init.to(model.quantizer.embedding.device)
        model.quantizer.embedding.copy_(init)
        if hasattr(model.quantizer, "ema_weight"):
            model.quantizer.ema_weight.copy_(init)
        if hasattr(model.quantizer, "ema_cluster_size"):
            model.quantizer.ema_cluster_size.fill_(1.0)
    model.train()
    return {"enabled": True, "vectors": int(all_vectors.shape[0]), "initialized": True}


def make_voxel_dataset(
    export_dir: Path,
    samples_dir: Path | None,
    split: str,
    args: argparse.Namespace,
    shuffle_indices: bool,
    limit: int,
):
    if samples_dir is not None:
        return ShardedDenseVoxelDataset(
            samples_dir,
            split=split,
            vocab_size=int(args.vocab_size),
            shuffle_indices=shuffle_indices,
            seed=int(args.seed),
            cache_shards=int(args.cache_shards),
            limit=int(limit),
            styles=str(args.styles),
        )
    return PatchShardDataset(
        export_dir,
        split=split,
        vocab_size=args.vocab_size,
        shuffle_indices=shuffle_indices,
        seed=args.seed,
        cache_shards=args.cache_shards,
        limit=limit,
        fill_balance=args.fill_balance,
        fill_bucket_weights=args.fill_bucket_weights,
        fill_balance_size=args.fill_balance_size,
        crop_kinds=args.crop_kinds,
        include_labels=args.include_labels,
        exclude_labels=args.exclude_labels,
        min_fill=args.min_fill,
        max_fill=args.max_fill,
        max_source_dim=args.max_source_dim,
        min_source_y=args.min_source_y,
        min_horizontal_dim=args.min_horizontal_dim,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a VQ-VAE for 64^3 Minecraft voxel patches.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--samples-dir", type=Path, help="Optional dense sharded samples directory, e.g. procedural Minecraft data.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-shards", type=int, default=1)
    parser.add_argument("--embed-dim", type=int, default=20)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--latent-channels", type=int, default=192)
    parser.add_argument("--code-dim", type=int, default=192)
    parser.add_argument("--codebook-size", type=int, default=512)
    parser.add_argument("--commitment-weight", type=float, default=0.25)
    parser.add_argument("--quantizer", choices=["standard", "ema"], default="standard")
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument(
        "--latent-downsample",
        type=int,
        choices=[4, 8],
        default=8,
        help="Voxel downsampling factor for VQ tokens. 8 keeps the legacy 8^3 grid; 4 uses a 16^3 grid for 64^3 inputs.",
    )
    parser.add_argument("--vq-loss-weight", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--air-weight", type=float, default=0.2)
    parser.add_argument("--balanced-loss", action="store_true")
    parser.add_argument("--sample-balanced-loss", action="store_true")
    parser.add_argument("--occupancy-loss-weight", type=float, default=0.1)
    parser.add_argument("--fill-balance", action="store_true")
    parser.add_argument("--fill-bucket-weights", default="")
    parser.add_argument("--fill-balance-size", type=int, default=0)
    parser.add_argument("--crop-kinds", default="")
    parser.add_argument("--include-labels", default="")
    parser.add_argument("--exclude-labels", default="")
    parser.add_argument("--min-fill", type=float, default=0.0)
    parser.add_argument("--max-fill", type=float, default=1.0)
    parser.add_argument("--max-source-dim", type=int, default=0)
    parser.add_argument("--min-source-y", type=int, default=0)
    parser.add_argument("--min-horizontal-dim", type=int, default=0)
    parser.add_argument("--styles", default="", help="Comma-separated dense sample styles to keep when --samples-dir is used.")
    parser.add_argument("--init-autoencoder", type=Path)
    parser.add_argument("--init-codebook-batches", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-model-only", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = make_voxel_dataset(
        args.export_dir,
        args.samples_dir,
        split="train",
        shuffle_indices=True,
        limit=args.train_limit,
        args=args,
    )
    val_set = make_voxel_dataset(
        args.export_dir,
        args.samples_dir,
        split="val",
        shuffle_indices=False,
        limit=args.val_limit,
        args=args,
    )
    train_loader = make_loader(train_set, args.batch_size, args.workers, args.seed)
    val_loader = make_loader(val_set, args.batch_size, max(0, min(args.workers, 4)), args.seed + 1)

    model = VQVoxelAutoencoder(
        vocab_size=train_set.vocab_size,
        embed_dim=args.embed_dim,
        base_channels=args.base_channels,
        latent_channels=args.latent_channels,
        codebook_size=args.codebook_size,
        code_dim=args.code_dim,
        commitment_weight=args.commitment_weight,
        quantizer=args.quantizer,
        ema_decay=args.ema_decay,
        latent_downsample=args.latent_downsample,
    ).to(device)

    init_info: Dict[str, Any] | None = None
    if args.init_autoencoder:
        init_info = {"autoencoder": str(args.init_autoencoder), **load_autoencoder_init(model, args.init_autoencoder)}

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    step = 0
    resume_info: Dict[str, Any] | None = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        checkpoint_step = int(checkpoint.get("step", 0))
        if not args.resume_model_only:
            step = checkpoint_step
        if not args.resume_model_only:
            if "optimizer" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if "scaler" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler"])
        resume_info = {"path": str(args.resume), "checkpoint_step": checkpoint_step, "model_only": bool(args.resume_model_only)}

    codebook_init_info = None
    if not args.resume and args.init_codebook_batches > 0:
        codebook_init_info = initialize_codebook_from_encoder(model, train_loader, device, args.init_codebook_batches, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"
    latent_grid_size = int(train_set.patch_size) // int(args.latent_downsample)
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
        "latent_downsample": int(args.latent_downsample),
        "latent_grid": [latent_grid_size, latent_grid_size, latent_grid_size],
        "init": init_info,
        "codebook_init": codebook_init_info,
        "resume": resume_info,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "config", **config}, ensure_ascii=False, sort_keys=True), flush=True)
    if resume_info:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": "resume", **resume_info}, ensure_ascii=False, sort_keys=True) + "\n")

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
            logits, _, vq_loss, vq_stats = model(target)
            recon_loss = balanced_ce_loss(
                logits,
                target,
                args.air_weight,
                args.balanced_loss,
                sample_balanced=args.sample_balanced_loss,
                occupancy_loss_weight=args.occupancy_loss_weight,
            )
            loss = recon_loss + float(args.vq_loss_weight) * vq_loss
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
                "recon_loss": float(recon_loss.detach().cpu().item()),
                "vq_loss": float(vq_loss.detach().cpu().item()),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": elapsed,
                "steps_per_second": step / max(elapsed, 1e-9),
                "max_cuda_mem_gb": torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0,
                **metrics,
                **vq_stats,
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
                        val_logits, _, val_vq_loss, val_vq_stats = model(val_target)
                        val_recon_loss = balanced_ce_loss(
                            val_logits,
                            val_target,
                            args.air_weight,
                            args.balanced_loss,
                            sample_balanced=args.sample_balanced_loss,
                            occupancy_loss_weight=args.occupancy_loss_weight,
                        )
                        val_loss = val_recon_loss + float(args.vq_loss_weight) * val_vq_loss
                    val_metrics = batch_metrics(val_logits, val_target)
                    val_rows.append(
                        {
                            "loss": float(val_loss.detach().cpu().item()),
                            "recon_loss": float(val_recon_loss.detach().cpu().item()),
                            "vq_loss": float(val_vq_loss.detach().cpu().item()),
                            **val_metrics,
                            **val_vq_stats,
                        }
                    )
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
