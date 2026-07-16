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
from torch.utils.data import ConcatDataset, Dataset

from .train_autoencoder import average_dict, jsonable_args
from .train_factorized_cell_refiner import (
    ResidualBlock,
    cell_loss,
    cell_logits_to_dense,
    cell_target_from_dense,
    dense_metrics,
    make_loader,
    parse_thresholds,
    threshold_tag,
)
from .train_factorized_joint_cell_refiner import JointCellPatternRefiner, JointFactorizedCellDataset
from .train_factorized_occupancy import make_coord_channels
from .structure_metrics import surface_mask


class AxialTransformerBlock(nn.Module):
    def __init__(self, channels: int, heads: int = 4, dropout: float = 0.0, mlp_ratio: float = 2.0):
        super().__init__()
        self.channels = int(channels)
        self.axes = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm": nn.LayerNorm(self.channels),
                        "attn": nn.MultiheadAttention(
                            self.channels,
                            int(heads),
                            dropout=float(dropout),
                            batch_first=True,
                        ),
                    }
                )
                for _ in range(3)
            ]
        )
        hidden = max(self.channels, int(round(self.channels * float(mlp_ratio))))
        self.ff_norm = nn.LayerNorm(self.channels)
        self.ff = nn.Sequential(
            nn.Linear(self.channels, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, self.channels),
            nn.Dropout(float(dropout)),
        )

    def _axis_attention(self, x: torch.Tensor, axis: int, layer: nn.ModuleDict) -> torch.Tensor:
        batch, channels, depth, height, width = x.shape
        if axis == 0:
            seq = x.permute(0, 3, 4, 2, 1).contiguous().reshape(batch * height * width, depth, channels)
            out, _ = layer["attn"](layer["norm"](seq), layer["norm"](seq), layer["norm"](seq), need_weights=False)
            seq = seq + out
            return seq.reshape(batch, height, width, depth, channels).permute(0, 4, 3, 1, 2).contiguous()
        if axis == 1:
            seq = x.permute(0, 2, 4, 3, 1).contiguous().reshape(batch * depth * width, height, channels)
            out, _ = layer["attn"](layer["norm"](seq), layer["norm"](seq), layer["norm"](seq), need_weights=False)
            seq = seq + out
            return seq.reshape(batch, depth, width, height, channels).permute(0, 4, 1, 3, 2).contiguous()
        seq = x.permute(0, 2, 3, 4, 1).contiguous().reshape(batch * depth * height, width, channels)
        out, _ = layer["attn"](layer["norm"](seq), layer["norm"](seq), layer["norm"](seq), need_weights=False)
        seq = seq + out
        return seq.reshape(batch, depth, height, width, channels).permute(0, 4, 1, 2, 3).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for axis, layer in enumerate(self.axes):
            x = self._axis_attention(x, axis, layer)
        batch, channels, depth, height, width = x.shape
        seq = x.permute(0, 2, 3, 4, 1).contiguous().reshape(batch * depth * height * width, channels)
        seq = seq + self.ff(self.ff_norm(seq))
        return seq.reshape(batch, depth, height, width, channels).permute(0, 4, 1, 2, 3).contiguous()


class DenoiseCellTransformerRefiner(nn.Module):
    def __init__(
        self,
        scale: int,
        in_channels: int,
        base_channels: int = 96,
        conv_blocks: int = 2,
        axial_blocks: int = 2,
        heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.scale = int(scale)
        self.cell_scale = int(scale)
        self.in_channels = int(in_channels)
        channels = int(base_channels)
        self.stem = nn.Sequential(
            nn.Conv3d(self.in_channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(inplace=True),
        )
        self.conv_blocks = nn.Sequential(*[ResidualBlock(channels) for _ in range(max(0, int(conv_blocks)))])
        self.axial_blocks = nn.Sequential(
            *[AxialTransformerBlock(channels, heads=int(heads), dropout=float(dropout)) for _ in range(max(0, int(axial_blocks)))]
        )
        self.head = nn.Conv3d(channels, self.scale**3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_blocks(self.stem(x))
        x = self.axial_blocks(x)
        return self.head(x)


def max_pool_downsample_bool(dense: np.ndarray, factor: int) -> np.ndarray:
    arr = np.asarray(dense, dtype=bool)
    if arr.ndim != 4:
        raise ValueError(f"expected dense batch shape (N,D,H,W), got {arr.shape}")
    factor = int(factor)
    if factor <= 1:
        return arr.copy()
    n, depth, height, width = arr.shape
    if depth % factor or height % factor or width % factor:
        raise ValueError(f"dense shape {arr.shape} is not divisible by factor={factor}")
    out_shape = (n, depth // factor, factor, height // factor, factor, width // factor, factor)
    return arr.reshape(out_shape).any(axis=(2, 4, 6))


class GeneratedPseudoDenoiseDataset(Dataset):
    def __init__(
        self,
        samples_npz: Path,
        input_factor: int,
        target_factor: int,
        patch_size: int,
        limit: int = 0,
        seed: int = 1234,
        shuffle_indices: bool = True,
    ):
        self.samples_npz = Path(samples_npz)
        self.input_factor = int(input_factor)
        self.target_factor = int(target_factor)
        self.patch_size = int(patch_size)
        if self.target_factor != 1:
            raise ValueError("generated pseudo denoise dataset currently requires target_factor=1")
        if self.input_factor <= self.target_factor:
            raise ValueError("input_factor must be coarser than target_factor")
        self.input_size = self.patch_size // self.input_factor
        self.target_size = self.patch_size // self.target_factor
        self.scale = self.target_size // self.input_size
        arrays = np.load(self.samples_npz, allow_pickle=False)
        try:
            if "dense" not in arrays.files:
                raise ValueError(f"{self.samples_npz} does not contain dense pseudo targets")
            dense = arrays["dense"].astype(bool, copy=True)
            if dense.ndim != 4:
                raise ValueError(f"expected dense pseudo targets with shape (N,D,H,W), got {dense.shape}")
            if tuple(dense.shape[1:]) != (self.patch_size, self.patch_size, self.patch_size):
                raise ValueError(f"dense pseudo target shape {dense.shape[1:]} does not match patch_size={self.patch_size}")
            coarse_key = f"coarse_f{self.input_factor}"
            if coarse_key in arrays.files:
                coarse = arrays[coarse_key].astype(bool, copy=True)
            else:
                coarse = max_pool_downsample_bool(dense, self.input_factor)
        finally:
            arrays.close()
        if coarse.ndim != 4:
            raise ValueError(f"expected coarse pseudo inputs with shape (N,D,H,W), got {coarse.shape}")
        if len(coarse) != len(dense):
            raise ValueError(f"coarse/dense pseudo count mismatch: {len(coarse)} vs {len(dense)}")
        if tuple(coarse.shape[1:]) != (self.input_size, self.input_size, self.input_size):
            raise ValueError(f"coarse pseudo shape {coarse.shape[1:]} does not match input_size={self.input_size}")
        indices = list(range(len(dense)))
        if shuffle_indices:
            random.Random(seed).shuffle(indices)
        if int(limit) > 0:
            indices = indices[: int(limit)]
        if not indices:
            raise ValueError(f"{self.samples_npz} contains no pseudo samples after limit={limit}")
        self.coarse = coarse
        self.dense = dense
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        idx = int(self.indices[index])
        coarse = self.coarse[idx]
        occ = self.dense[idx]
        surface = surface_mask(occ)
        return {
            "input": torch.from_numpy(coarse[None, ...].astype(np.float32, copy=False)),
            "target_occ_cells": torch.from_numpy(cell_target_from_dense(occ.astype(np.float32, copy=False), self.input_size, self.scale)),
            "target_surface_cells": torch.from_numpy(cell_target_from_dense(surface.astype(np.float32, copy=False), self.input_size, self.scale)),
            "target_occ_dense": torch.from_numpy(occ[None, ...].astype(np.float32, copy=False)),
            "target_surface_dense": torch.from_numpy(surface[None, ...].astype(np.float32, copy=False)),
        }


class RepeatDataset(Dataset):
    def __init__(self, dataset: Dataset, repeat: int):
        self.dataset = dataset
        self.repeat = max(1, int(repeat))

    def __len__(self) -> int:
        return len(self.dataset) * self.repeat

    def __getitem__(self, index: int) -> Any:
        return self.dataset[int(index) % len(self.dataset)]


def checkpoint_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("checkpoint args must be a dict")
    return args


def load_joint_refiner(path: Path, input_factor: int, target_factor: int, patch_size: int, device: torch.device) -> JointCellPatternRefiner:
    checkpoint = torch.load(path, map_location="cpu")
    args = checkpoint_args(checkpoint)
    ckpt_input_factor = int(args.get("input_factor", input_factor))
    ckpt_target_factor = int(args.get("target_factor", target_factor))
    if ckpt_input_factor != int(input_factor) or ckpt_target_factor != int(target_factor):
        raise ValueError(
            f"joint checkpoint f{ckpt_input_factor}->f{ckpt_target_factor} does not match "
            f"requested f{input_factor}->f{target_factor}"
        )
    scale = (int(patch_size) // int(target_factor)) // (int(patch_size) // int(input_factor))
    in_channels = 1 + (3 if bool(args.get("coord_channels", False)) else 0)
    model = JointCellPatternRefiner(
        scale=scale,
        base_channels=int(args.get("base_channels", 96)),
        blocks=int(args.get("blocks", 6)),
        in_channels=in_channels,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def joint_input(x: torch.Tensor, model: JointCellPatternRefiner, coord_cache: dict[int, torch.Tensor], device: torch.device) -> torch.Tensor:
    if int(model.in_channels) == int(x.shape[1]):
        return x
    if int(model.in_channels) != int(x.shape[1]) + 3:
        raise ValueError(f"joint refiner expects {model.in_channels} input channels, got {x.shape[1]}")
    size = int(x.shape[-1])
    coords = coord_cache.get(size)
    if coords is None:
        coords = torch.from_numpy(make_coord_channels(size)).to(device)
        coord_cache[size] = coords
    return torch.cat([x, coords.unsqueeze(0).expand(x.shape[0], -1, -1, -1, -1)], dim=1)


def denoise_features(
    coarse: torch.Tensor,
    joint_model: JointCellPatternRefiner,
    joint_coord_cache: dict[int, torch.Tensor],
    denoise_coord_cache: dict[int, torch.Tensor],
    use_coord_channels: bool,
    input_noise_std: float | torch.Tensor,
    input_dropout_prob: float,
    training: bool,
    device: torch.device,
    noise_level: float | torch.Tensor | None = None,
    noise_level_channel: bool = False,
) -> torch.Tensor:
    with torch.no_grad():
        occ_logits, surface_logits = joint_model(joint_input(coarse, joint_model, joint_coord_cache, device))
        occ_prob = occ_logits.sigmoid()
        surface_prob = surface_logits.sigmoid()
    probs = torch.cat([occ_prob, surface_prob], dim=1)
    if training:
        noise_std = batch_scalar_like(input_noise_std, probs)
        if bool(noise_std.gt(0).any().detach().cpu().item()):
            probs = (probs + torch.randn_like(probs) * noise_std).clamp_(0.0, 1.0)
    if training and float(input_dropout_prob) > 0:
        keep = torch.rand_like(probs).ge(float(input_dropout_prob)).to(dtype=probs.dtype)
        probs = probs * keep
    features = [coarse, probs]
    if noise_level_channel:
        if noise_level is None:
            noise_level = input_noise_std
        level = batch_scalar_like(noise_level, probs).clamp_(0.0, 1.0)
        features.append(level.expand(-1, 1, coarse.shape[-3], coarse.shape[-2], coarse.shape[-1]))
    if use_coord_channels:
        size = int(coarse.shape[-1])
        coords = denoise_coord_cache.get(size)
        if coords is None:
            coords = torch.from_numpy(make_coord_channels(size)).to(device)
            denoise_coord_cache[size] = coords
        features.append(coords.unsqueeze(0).expand(coarse.shape[0], -1, -1, -1, -1))
    return torch.cat(features, dim=1)


def batch_scalar_like(value: float | torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    batch = int(reference.shape[0])
    if isinstance(value, torch.Tensor):
        tensor = value.to(device=reference.device, dtype=reference.dtype)
        if tensor.dim() == 0:
            tensor = tensor.expand(batch)
        elif int(tensor.shape[0]) != batch:
            raise ValueError(f"batch scalar has leading size {int(tensor.shape[0])}, expected {batch}")
    else:
        tensor = torch.full((batch,), float(value), device=reference.device, dtype=reference.dtype)
    return tensor.reshape(batch, 1, 1, 1, 1)


def differentiable_surface_probability(prob: torch.Tensor) -> torch.Tensor:
    neighbors = []
    for axis in range(2, 5):
        before = torch.zeros_like(prob)
        after = torch.zeros_like(prob)
        dst = [slice(None)] * prob.dim()
        src = [slice(None)] * prob.dim()
        dst[axis] = slice(1, None)
        src[axis] = slice(None, -1)
        before[tuple(dst)] = prob[tuple(src)]
        dst = [slice(None)] * prob.dim()
        src = [slice(None)] * prob.dim()
        dst[axis] = slice(None, -1)
        src[axis] = slice(1, None)
        after[tuple(dst)] = prob[tuple(src)]
        neighbors.extend([before, after])
    neighbor_product = torch.ones_like(prob)
    for neighbor in neighbors:
        neighbor_product = neighbor_product * neighbor
    return prob * (1.0 - neighbor_product)


def surface_ratio_from_surface(surface: torch.Tensor, occupancy: torch.Tensor) -> torch.Tensor:
    surface_count = surface.float().sum(dim=(1, 2, 3, 4))
    occ_count = occupancy.float().sum(dim=(1, 2, 3, 4)).clamp_min(1e-6)
    return surface_count / occ_count


def auxiliary_losses(
    logits: torch.Tensor,
    target_dense: torch.Tensor,
    target_surface_dense: torch.Tensor,
    fill_loss_weight: float,
    surface_loss_weight: float,
    surface_ratio_loss_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    dense_prob = cell_logits_to_dense(logits, int(round(logits.shape[1] ** (1.0 / 3.0)))).sigmoid()
    loss = dense_prob.new_tensor(0.0)
    metrics: dict[str, float] = {}
    if float(fill_loss_weight) > 0:
        pred_fill = dense_prob.mean(dim=(1, 2, 3, 4))
        target_fill = target_dense.float().mean(dim=(1, 2, 3, 4))
        fill_loss = (pred_fill - target_fill).abs().mean()
        loss = loss + float(fill_loss_weight) * fill_loss
        metrics["fill_loss"] = float(fill_loss.detach().cpu().item())
    if float(surface_loss_weight) > 0:
        surface_prob = differentiable_surface_probability(dense_prob.float()).clamp(1e-4, 1.0 - 1e-4)
        target_surface = target_surface_dense.float()
        if surface_prob.is_cuda:
            with torch.cuda.amp.autocast(enabled=False):
                surface_loss = F.binary_cross_entropy(surface_prob, target_surface)
        else:
            surface_loss = F.binary_cross_entropy(surface_prob, target_surface)
        loss = loss + float(surface_loss_weight) * surface_loss
        metrics["surface_proxy_loss"] = float(surface_loss.detach().cpu().item())
    if float(surface_ratio_loss_weight) > 0:
        surface_prob = differentiable_surface_probability(dense_prob.float())
        pred_ratio = surface_ratio_from_surface(surface_prob, dense_prob.float())
        target_ratio = surface_ratio_from_surface(target_surface_dense.float(), target_dense.float())
        surface_ratio_loss = (pred_ratio - target_ratio).abs().mean()
        loss = loss + float(surface_ratio_loss_weight) * surface_ratio_loss
        metrics["surface_ratio_loss"] = float(surface_ratio_loss.detach().cpu().item())
        metrics["pred_surface_ratio"] = float(pred_ratio.detach().mean().cpu().item())
        metrics["target_surface_ratio"] = float(target_ratio.detach().mean().cpu().item())
    return loss, metrics


def load_resume_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    path: Path,
    resume_model_only: bool,
    allow_input_channel_growth: bool = False,
) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu")
    state = dict(checkpoint["model"])
    info: dict[str, Any] = {
        "path": str(path),
        "checkpoint_step": int(checkpoint.get("step", 0)),
        "model_only": bool(resume_model_only),
    }
    if allow_input_channel_growth:
        if not resume_model_only:
            raise ValueError("--resume-allow-input-channel-growth requires --resume-model-only")
        target_state = model.state_dict()
        adapted: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        for key, value in list(state.items()):
            target = target_state.get(key)
            if target is None or tuple(target.shape) == tuple(value.shape):
                continue
            if (
                value.dim() == 5
                and target.dim() == 5
                and int(target.shape[0]) == int(value.shape[0])
                and int(target.shape[1]) >= int(value.shape[1])
                and tuple(target.shape[2:]) == tuple(value.shape[2:])
            ):
                replacement = target.clone()
                replacement.zero_()
                replacement[:, : int(value.shape[1]), ...] = value
                state[key] = replacement
                adapted.append({"key": key, "from": list(value.shape), "to": list(target.shape)})
            else:
                del state[key]
                skipped.append({"key": key, "from": list(value.shape), "to": list(target.shape)})
        incompatible = model.load_state_dict(state, strict=False)
        info["adapted"] = adapted
        info["skipped"] = skipped
        info["missing_keys"] = list(incompatible.missing_keys)
        info["unexpected_keys"] = list(incompatible.unexpected_keys)
    else:
        model.load_state_dict(state)
    if not resume_model_only:
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            info["optimizer"] = True
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
            info["scaler"] = True
    return info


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
            "model_type": "denoise_cell_transformer",
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a denoising axial-transformer fK cell refiner on top of a frozen joint refiner.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--joint-refiner", type=Path, required=True)
    parser.add_argument("--input-factor", type=int, default=2)
    parser.add_argument("--target-factor", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-shards", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=96)
    parser.add_argument("--conv-blocks", type=int, default=2)
    parser.add_argument("--axial-blocks", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--coord-channels", action="store_true")
    parser.add_argument("--input-noise-std", type=float, default=0.03)
    parser.add_argument("--input-noise-std-min", type=float, default=None)
    parser.add_argument("--input-noise-std-max", type=float, default=None)
    parser.add_argument("--noise-level-channel", action="store_true")
    parser.add_argument("--input-dropout-prob", type=float, default=0.02)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pos-weight", type=float, default=1.4)
    parser.add_argument("--dice-weight", type=float, default=0.45)
    parser.add_argument("--inactive-weight", type=float, default=0.35)
    parser.add_argument("--dice-restrict-to-budget", action="store_true")
    parser.add_argument("--fill-loss-weight", type=float, default=0.3)
    parser.add_argument("--surface-loss-weight", type=float, default=0.05)
    parser.add_argument("--surface-ratio-loss-weight", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--val-batches", type=int, default=10)
    parser.add_argument("--val-thresholds", default="0.45,0.5,0.55")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--fill-bucket", default="")
    parser.add_argument("--crop-kind", default="")
    parser.add_argument("--footprint-bucket", default="")
    parser.add_argument("--height-bucket", default="")
    parser.add_argument("--val-fill-bucket", default=None)
    parser.add_argument("--val-crop-kind", default=None)
    parser.add_argument("--val-footprint-bucket", default=None)
    parser.add_argument("--val-height-bucket", default=None)
    parser.add_argument("--pseudo-samples", action="append", default=[], type=Path, help="Generated samples.npz files to mix as pseudo-target denoise training data.")
    parser.add_argument("--pseudo-limit", type=int, default=0, help="Optional per-file limit for generated pseudo samples.")
    parser.add_argument("--pseudo-repeat", type=int, default=1, help="Repeat pseudo dataset entries to increase their training weight.")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-model-only", action="store_true")
    parser.add_argument("--resume-allow-input-channel-growth", action="store_true")
    args = parser.parse_args(argv)
    args.model_type = "denoise_cell_transformer"
    val_thresholds = parse_thresholds(args.val_thresholds)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = JointFactorizedCellDataset(
        args.factorized_dir,
        "train",
        args.input_factor,
        args.target_factor,
        cache_shards=args.cache_shards,
        limit=args.train_limit,
        seed=args.seed,
        shuffle_indices=True,
        coord_channels=False,
        fill_bucket_filter=args.fill_bucket,
        crop_kind_filter=args.crop_kind,
        footprint_bucket_filter=args.footprint_bucket,
        height_bucket_filter=args.height_bucket,
    )
    pseudo_sets: list[GeneratedPseudoDenoiseDataset] = []
    for pseudo_idx, pseudo_path in enumerate(args.pseudo_samples):
        pseudo_sets.append(
            GeneratedPseudoDenoiseDataset(
                pseudo_path,
                args.input_factor,
                args.target_factor,
                train_set.patch_size,
                limit=args.pseudo_limit,
                seed=args.seed + 10_000 + pseudo_idx,
                shuffle_indices=True,
            )
        )
    if pseudo_sets:
        pseudo_dataset: Dataset = ConcatDataset(pseudo_sets) if len(pseudo_sets) > 1 else pseudo_sets[0]
        if int(args.pseudo_repeat) > 1:
            pseudo_dataset = RepeatDataset(pseudo_dataset, int(args.pseudo_repeat))
        train_dataset: Dataset = ConcatDataset([train_set, pseudo_dataset])
    else:
        train_dataset = train_set
    val_set = JointFactorizedCellDataset(
        args.factorized_dir,
        "val",
        args.input_factor,
        args.target_factor,
        cache_shards=args.cache_shards,
        limit=args.val_limit,
        seed=args.seed,
        shuffle_indices=False,
        coord_channels=False,
        fill_bucket_filter=args.fill_bucket if args.val_fill_bucket is None else args.val_fill_bucket,
        crop_kind_filter=args.crop_kind if args.val_crop_kind is None else args.val_crop_kind,
        footprint_bucket_filter=args.footprint_bucket if args.val_footprint_bucket is None else args.val_footprint_bucket,
        height_bucket_filter=args.height_bucket if args.val_height_bucket is None else args.val_height_bucket,
    )
    joint_model = load_joint_refiner(args.joint_refiner, args.input_factor, args.target_factor, train_set.patch_size, device)
    random_noise_range = args.input_noise_std_min is not None or args.input_noise_std_max is not None
    noise_std_min = float(args.input_noise_std if args.input_noise_std_min is None else args.input_noise_std_min)
    noise_std_max = float(args.input_noise_std if args.input_noise_std_max is None else args.input_noise_std_max)
    if noise_std_min < 0 or noise_std_max < 0:
        raise ValueError("noise std values must be non-negative")
    if noise_std_min > noise_std_max:
        raise ValueError("--input-noise-std-min must be <= --input-noise-std-max")
    feature_channels = 1 + 2 * (train_set.scale**3) + (1 if bool(args.noise_level_channel) else 0) + (3 if bool(args.coord_channels) else 0)
    args.feature_channels = feature_channels
    model = DenoiseCellTransformerRefiner(
        scale=train_set.scale,
        in_channels=feature_channels,
        base_channels=args.base_channels,
        conv_blocks=args.conv_blocks,
        axial_blocks=args.axial_blocks,
        heads=args.heads,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    resume_info: dict[str, Any] = {}
    if args.resume:
        resume_info = load_resume_checkpoint(
            model,
            optimizer,
            scaler,
            args.resume,
            args.resume_model_only,
            args.resume_allow_input_channel_growth,
        )
        model.to(device)
    train_loader = make_loader(train_dataset, args.batch_size, args.workers, args.seed, shuffle=True, drop_last=True)
    val_loader = make_loader(val_set, args.batch_size, max(0, min(args.workers, 4)), args.seed + 1, shuffle=False, drop_last=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"
    config = {
        "args": jsonable_args(args),
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "train_size": len(train_set),
        "train_dataset_size": len(train_dataset),
        "pseudo_size": int(sum(len(dataset) for dataset in pseudo_sets)),
        "pseudo_weighted_size": int(max(1, int(args.pseudo_repeat)) * sum(len(dataset) for dataset in pseudo_sets)),
        "pseudo_samples": [str(path) for path in args.pseudo_samples],
        "val_size": len(val_set),
        "patch_size": train_set.patch_size,
        "input_size": train_set.input_size,
        "target_size": train_set.target_size,
        "scale": train_set.scale,
        "feature_channels": feature_channels,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "train_filter": train_set.filter_summary,
        "val_filter": val_set.filter_summary,
        "noise_std_min": noise_std_min,
        "noise_std_max": noise_std_max,
        "resume": resume_info,
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "config", **config}, ensure_ascii=False, sort_keys=True), flush=True)

    step = 0
    best_val_iou = float("-inf")
    start_time = time.perf_counter()
    train_iter = iter(train_loader)
    joint_coord_cache: dict[int, torch.Tensor] = {}
    denoise_coord_cache: dict[int, torch.Tensor] = {}
    while step < int(args.steps):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        step += 1
        coarse = batch["input"].to(device, non_blocking=True)
        target_cells = batch["target_occ_cells"].to(device, non_blocking=True)
        target_dense = batch["target_occ_dense"].to(device, non_blocking=True)
        target_surface_dense = batch["target_surface_dense"].to(device, non_blocking=True)
        if random_noise_range:
            noise_std = torch.empty((int(coarse.shape[0]),), device=device, dtype=coarse.dtype).uniform_(noise_std_min, noise_std_max)
        else:
            noise_std = float(args.input_noise_std)
        features = denoise_features(
            coarse,
            joint_model,
            joint_coord_cache,
            denoise_coord_cache,
            bool(args.coord_channels),
            noise_std,
            args.input_dropout_prob,
            True,
            device,
            noise_std,
            bool(args.noise_level_channel),
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(features)
            main_loss = cell_loss(
                logits,
                target_cells,
                coarse,
                args.pos_weight,
                args.dice_weight,
                args.inactive_weight,
                args.dice_restrict_to_budget,
            )
            aux_loss, aux_metrics = auxiliary_losses(
                logits,
                target_dense,
                target_surface_dense,
                args.fill_loss_weight,
                args.surface_loss_weight,
                args.surface_ratio_loss_weight,
            )
            loss = main_loss + aux_loss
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
                "main_loss": float(main_loss.detach().cpu().item()),
                "aux_loss": float(aux_loss.detach().cpu().item()),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": elapsed,
                "steps_per_second": step / max(elapsed, 1e-9),
                "max_cuda_mem_gb": torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0,
                **aux_metrics,
                **dense_metrics(logits.detach(), target_dense, train_set.scale),
            }
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)

        if args.val_every and step % args.val_every == 0:
            model.eval()
            val_rows_by_threshold: dict[float, list[dict[str, float]]] = {threshold: [] for threshold in val_thresholds}
            val_iter = iter(val_loader)
            with torch.no_grad():
                for _ in range(args.val_batches):
                    try:
                        val_batch = next(val_iter)
                    except StopIteration:
                        break
                    val_coarse = val_batch["input"].to(device, non_blocking=True)
                    val_target_cells = val_batch["target_occ_cells"].to(device, non_blocking=True)
                    val_target_dense = val_batch["target_occ_dense"].to(device, non_blocking=True)
                    val_target_surface_dense = val_batch["target_surface_dense"].to(device, non_blocking=True)
                    val_features = denoise_features(
                        val_coarse,
                        joint_model,
                        joint_coord_cache,
                        denoise_coord_cache,
                        bool(args.coord_channels),
                        0.0,
                        0.0,
                        False,
                        device,
                        0.0,
                        bool(args.noise_level_channel),
                    )
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_features)
                        val_main_loss = cell_loss(
                            val_logits,
                            val_target_cells,
                            val_coarse,
                            args.pos_weight,
                            args.dice_weight,
                            args.inactive_weight,
                            args.dice_restrict_to_budget,
                        )
                        val_aux_loss, val_aux_metrics = auxiliary_losses(
                            val_logits,
                            val_target_dense,
                            val_target_surface_dense,
                            args.fill_loss_weight,
                            args.surface_loss_weight,
                            args.surface_ratio_loss_weight,
                        )
                        val_loss = val_main_loss + val_aux_loss
                    for threshold in val_thresholds:
                        val_rows_by_threshold[threshold].append(
                            {
                                "loss": float(val_loss.detach().cpu().item()),
                                "main_loss": float(val_main_loss.detach().cpu().item()),
                                "aux_loss": float(val_aux_loss.detach().cpu().item()),
                                **val_aux_metrics,
                                **dense_metrics(val_logits, val_target_dense, val_set.scale, threshold=threshold),
                            }
                        )
            model.train()
            threshold_avgs = {threshold: average_dict(rows) for threshold, rows in val_rows_by_threshold.items()}
            best_threshold, avg = max(threshold_avgs.items(), key=lambda item: float(item[1].get("iou", float("-inf"))))
            row = {
                "event": "val",
                "step": step,
                "val_threshold": float(best_threshold),
                **{f"val_{key}": value for key, value in avg.items()},
            }
            for threshold, threshold_avg in threshold_avgs.items():
                tag = threshold_tag(threshold)
                for key, value in threshold_avg.items():
                    row[f"val_{tag}_{key}"] = value
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
            val_iou = row.get("val_iou")
            if val_iou is not None and math.isfinite(float(val_iou)) and float(val_iou) > best_val_iou:
                best_val_iou = float(val_iou)
                save_checkpoint(
                    args.output_dir / "checkpoint_best_iou.pt",
                    model,
                    optimizer,
                    scaler,
                    step,
                    args,
                    {"step": step, "best_val_iou": best_val_iou, "val": row},
                )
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
