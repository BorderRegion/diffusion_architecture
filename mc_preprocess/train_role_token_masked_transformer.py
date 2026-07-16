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

from .annotate_structure_roles import ROLE_NAMES
from .train_autoencoder import average_dict, jsonable_args


STYLE_ORDER = ["house", "tower", "castle", "bridge", "treehouse", "floating", "unknown"]
AIR_ROLE_IDS = {0, 1, 2, 3}
OCCUPIED_ROLE_IDS = {4, 5, 6, 7, 8, 9, 10, 11}
ARCHITECTURAL_ROLE_IDS = {8, 9, 10, 11}


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def stable_split_keep(global_index: int, split: str) -> bool:
    value = (int(global_index) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
    value = value ^ (value >> 31)
    slot = int(value % 20)
    if split == "train":
        return slot < 18
    if split == "val":
        return slot == 18
    if split == "test":
        return slot == 19
    if split == "all":
        return True
    raise ValueError(f"unsupported split={split!r}")


def style_id(value: str) -> int:
    text = str(value or "unknown")
    return STYLE_ORDER.index(text) if text in STYLE_ORDER else STYLE_ORDER.index("unknown")


def resolve_count(row: dict[str, Any]) -> int:
    return int(row.get("count", row.get("patches", row.get("samples", 0))))


def load_manifest_by_index(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[int, dict[str, Any]] = {}
    for fallback_idx, row in enumerate(read_jsonl(path)):
        out[int(row.get("sample_index", fallback_idx))] = dict(row)
    return out


def role_pool_weights(vocab_size: int) -> np.ndarray:
    weights = np.ones((int(vocab_size),), dtype=np.float32)
    for role_id in AIR_ROLE_IDS:
        if role_id < vocab_size:
            weights[role_id] = 1.0
    for role_id in OCCUPIED_ROLE_IDS:
        if role_id < vocab_size:
            weights[role_id] = 5.0
    for role_id in ARCHITECTURAL_ROLE_IDS:
        if role_id < vocab_size:
            weights[role_id] = 8.0
    return weights


def downsample_roles_weighted(roles: np.ndarray, token_size: int, vocab_size: int) -> np.ndarray:
    arr = np.asarray(roles, dtype=np.int16)
    if arr.ndim != 3:
        raise ValueError(f"expected role grid shape (D,H,W), got {arr.shape}")
    if arr.shape[0] != arr.shape[1] or arr.shape[0] != arr.shape[2]:
        raise ValueError(f"expected cubic role grid, got {arr.shape}")
    if arr.shape[0] % int(token_size) != 0:
        raise ValueError(f"role grid size {arr.shape[0]} is not divisible by token_size={token_size}")
    factor = arr.shape[0] // int(token_size)
    cells = (
        arr.reshape(token_size, factor, token_size, factor, token_size, factor)
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(token_size**3, factor**3)
    )
    counts = np.stack([(cells == role_id).sum(axis=1) for role_id in range(int(vocab_size))], axis=1).astype(np.float32)
    occupied = counts[:, 4:].sum(axis=1) > 0.0
    weighted = counts * role_pool_weights(vocab_size)[None, :]
    if bool(occupied.any()):
        weighted[occupied, :4] = -1.0
    if bool((~occupied).any()):
        weighted[~occupied, 4:] = -1.0
    out = weighted.argmax(axis=1).astype(np.int64, copy=False)
    return out.reshape(token_size, token_size, token_size)


class RoleTokenShardCache:
    def __init__(self, role_dir: Path, token_size: int, vocab_size: int, capacity: int):
        self.role_dir = Path(role_dir)
        self.token_size = int(token_size)
        self.vocab_size = int(vocab_size)
        self.capacity = max(0, int(capacity))
        self.cache: OrderedDict[Path, np.ndarray] = OrderedDict()

    def get(self, rel_path: str) -> np.ndarray:
        path = self.role_dir / rel_path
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

    def load(self, path: Path) -> np.ndarray:
        arrays = np.load(path, allow_pickle=False)
        try:
            roles = arrays["roles"].astype(np.int16, copy=True)
        finally:
            arrays.close()
        if roles.ndim != 4:
            raise ValueError(f"{path}: expected roles shape (N,D,H,W), got {roles.shape}")
        tokens = [
            downsample_roles_weighted(row, self.token_size, self.vocab_size).astype(np.int16, copy=False)
            for row in roles
        ]
        return np.stack(tokens, axis=0).astype(np.int16, copy=False)


class PrecomputedTokenShardCache:
    def __init__(self, token_dir: Path, capacity: int):
        self.token_dir = Path(token_dir)
        self.capacity = max(0, int(capacity))
        self.cache: OrderedDict[Path, np.ndarray] = OrderedDict()

    def get(self, rel_path: str) -> np.ndarray:
        path = self.token_dir / rel_path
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
            tokens = arrays["tokens"].astype(np.int16, copy=True)
        finally:
            arrays.close()
        if tokens.ndim != 4:
            raise ValueError(f"{path}: expected tokens shape (N,D,H,W), got {tokens.shape}")
        return tokens


_WORKER_CACHE: RoleTokenShardCache | None = None
_TOKEN_WORKER_CACHE: PrecomputedTokenShardCache | None = None


class RoleTokenDataset(Dataset):
    def __init__(
        self,
        role_dir: Path,
        split: str,
        token_size: int = 16,
        cache_shards: int = 2,
        limit: int = 0,
        seed: int = 1234,
        shuffle_indices: bool = False,
        styles: str = "",
    ):
        self.role_dir = Path(role_dir)
        self.split = str(split)
        self.token_size = int(token_size)
        self.cache_shards = int(cache_shards)
        self.summary = json.loads((self.role_dir / "summary.json").read_text(encoding="utf-8"))
        self.role_names = list(self.summary.get("role_names") or ROLE_NAMES)
        self.vocab_size = len(self.role_names)
        self.precomputed = (self.role_dir / "token_shards").exists()
        summary_token_size = int(self.summary.get("token_size", self.token_size)) if isinstance(self.summary, dict) else self.token_size
        if self.precomputed and summary_token_size != self.token_size:
            raise ValueError(f"precomputed token_size={summary_token_size} does not match requested token_size={self.token_size}")
        sample_meta = load_manifest_by_index(self.role_dir / "sample_manifest.jsonl")
        shard_rows = list(read_jsonl(self.role_dir / "shard_manifest.jsonl"))
        style_filter = {item.strip() for item in str(styles).split(",") if item.strip()}
        samples: list[tuple[str, int, int]] = []
        rows: list[dict[str, Any]] = []
        style_counts = {style: 0 for style in STYLE_ORDER}
        running_index = 0
        for shard_row in shard_rows:
            shard = str(shard_row["shard"])
            count = resolve_count(shard_row)
            start_index = int(shard_row.get("start_index", running_index))
            for local_idx in range(count):
                global_idx = int(start_index + local_idx)
                if not stable_split_keep(global_idx, self.split):
                    continue
                meta = dict(sample_meta.get(global_idx, {}))
                style = str(meta.get("style") or "unknown")
                if style_filter and style not in style_filter:
                    continue
                row = {
                    **meta,
                    "sample_index": global_idx,
                    "local_index": local_idx,
                    "style": style,
                    "style_id": style_id(style),
                    "role_shard": shard,
                    "split": self.split,
                }
                samples.append((shard, local_idx, global_idx))
                rows.append(row)
                style_counts[STYLE_ORDER[row["style_id"]]] += 1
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
            raise ValueError(f"no role-token samples in {role_dir} split={split!r} styles={styles!r}")
        self.samples = samples
        self.rows = rows
        self.style_counts = style_counts

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        global _WORKER_CACHE, _TOKEN_WORKER_CACHE
        shard_rel, local_idx, _global_idx = self.samples[int(index)]
        if self.precomputed:
            if (
                _TOKEN_WORKER_CACHE is None
                or _TOKEN_WORKER_CACHE.token_dir != self.role_dir
                or _TOKEN_WORKER_CACHE.capacity != self.cache_shards
            ):
                _TOKEN_WORKER_CACHE = PrecomputedTokenShardCache(self.role_dir, self.cache_shards)
            tokens = _TOKEN_WORKER_CACHE.get(shard_rel)[int(local_idx)].astype(np.int64, copy=False)
        else:
            if (
                _WORKER_CACHE is None
                or _WORKER_CACHE.role_dir != self.role_dir
                or _WORKER_CACHE.token_size != self.token_size
                or _WORKER_CACHE.vocab_size != self.vocab_size
                or _WORKER_CACHE.capacity != self.cache_shards
            ):
                _WORKER_CACHE = RoleTokenShardCache(self.role_dir, self.token_size, self.vocab_size, self.cache_shards)
            tokens = _WORKER_CACHE.get(shard_rel)[int(local_idx)].astype(np.int64, copy=False)
        return torch.from_numpy(tokens), torch.tensor(int(self.rows[int(index)]["style_id"]), dtype=torch.long)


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


class ResidualBlock3d(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(min(8, int(channels)), int(channels)),
            nn.SiLU(inplace=True),
            nn.Conv3d(int(channels), int(channels), kernel_size=3, padding=1),
            nn.GroupNorm(min(8, int(channels)), int(channels)),
            nn.SiLU(inplace=True),
            nn.Dropout3d(float(dropout)) if float(dropout) > 0 else nn.Identity(),
            nn.Conv3d(int(channels), int(channels), kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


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
            normed = layer["norm"](seq)
            out, _ = layer["attn"](normed, normed, normed, need_weights=False)
            seq = seq + out
            return seq.reshape(batch, height, width, depth, channels).permute(0, 4, 3, 1, 2).contiguous()
        if axis == 1:
            seq = x.permute(0, 2, 4, 3, 1).contiguous().reshape(batch * depth * width, height, channels)
            normed = layer["norm"](seq)
            out, _ = layer["attn"](normed, normed, normed, need_weights=False)
            seq = seq + out
            return seq.reshape(batch, depth, width, height, channels).permute(0, 4, 1, 3, 2).contiguous()
        seq = x.permute(0, 2, 3, 4, 1).contiguous().reshape(batch * depth * height, width, channels)
        normed = layer["norm"](seq)
        out, _ = layer["attn"](normed, normed, normed, need_weights=False)
        seq = seq + out
        return seq.reshape(batch, depth, height, width, channels).permute(0, 4, 1, 2, 3).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for axis, layer in enumerate(self.axes):
            x = self._axis_attention(x, axis, layer)
        batch, channels, depth, height, width = x.shape
        seq = x.permute(0, 2, 3, 4, 1).contiguous().reshape(batch * depth * height * width, channels)
        seq = seq + self.ff(self.ff_norm(seq))
        return seq.reshape(batch, depth, height, width, channels).permute(0, 4, 1, 2, 3).contiguous()


class RoleMaskedAxialTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        token_size: int,
        style_count: int,
        channels: int = 192,
        residual_blocks: int = 2,
        axial_blocks: int = 4,
        heads: int = 4,
        dropout: float = 0.05,
        style_dropout: bool = True,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.token_size = int(token_size)
        self.mask_token = self.vocab_size
        self.style_count = int(style_count)
        self.channels = int(channels)
        self.style_dropout = bool(style_dropout)
        self.null_style_id = self.style_count
        self.token_embed = nn.Embedding(self.vocab_size + 1, self.channels)
        self.style_embed = nn.Embedding(self.style_count + 1, self.channels)
        self.x_pos = nn.Parameter(torch.zeros(self.token_size, self.channels))
        self.y_pos = nn.Parameter(torch.zeros(self.token_size, self.channels))
        self.z_pos = nn.Parameter(torch.zeros(self.token_size, self.channels))
        self.stem = nn.Sequential(
            nn.Conv3d(self.channels, self.channels, kernel_size=1),
            nn.GroupNorm(min(8, self.channels), self.channels),
            nn.SiLU(inplace=True),
        )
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

    def forward(self, tokens: torch.Tensor, style: torch.Tensor | None = None) -> torch.Tensor:
        flat = tokens.long()
        if tuple(flat.shape[-3:]) != (self.token_size, self.token_size, self.token_size):
            raise ValueError(f"expected tokens shape (*,{self.token_size},{self.token_size},{self.token_size}), got {tuple(flat.shape)}")
        x = self.token_embed(flat).permute(0, 4, 1, 2, 3).contiguous()
        pos = (
            self.x_pos[:, None, None, :]
            + self.y_pos[None, :, None, :]
            + self.z_pos[None, None, :, :]
        ).permute(3, 0, 1, 2)
        x = x + pos.unsqueeze(0)
        if style is not None:
            style_vec = self.style_embed(style.long())
            x = x + style_vec[:, :, None, None, None]
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(F.silu(self.norm(x)))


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
    if fixed_ratio and float(fixed_ratio) > 0:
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
        rows = torch.nonzero(empty_rows, as_tuple=False).flatten()
        cols = torch.randint(0, flat.shape[1], (int(rows.numel()),), device=target.device)
        mask[rows, cols] = True
    corrupted = flat.clone()
    replace_prob = float(random_replace_prob)
    if replace_prob > 0:
        random_mask = mask & torch.rand(flat.shape, device=target.device).lt(replace_prob)
        random_values = torch.randint(0, int(mask_token), flat.shape, dtype=flat.dtype, device=target.device)
        corrupted[random_mask] = random_values[random_mask]
        corrupted[mask & ~random_mask] = int(mask_token)
    else:
        corrupted[mask] = int(mask_token)
    return corrupted.view_as(target), mask.view_as(target), ratios


def class_weight_tensor(
    vocab_size: int,
    device: torch.device,
    air_weight: float,
    occupied_weight: float,
    architectural_weight: float,
) -> torch.Tensor:
    weights = torch.full((int(vocab_size),), float(air_weight), dtype=torch.float32, device=device)
    for role_id in OCCUPIED_ROLE_IDS:
        if role_id < vocab_size:
            weights[role_id] = float(occupied_weight)
    for role_id in ARCHITECTURAL_ROLE_IDS:
        if role_id < vocab_size:
            weights[role_id] = float(architectural_weight)
    return weights


def masked_ce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    ce = F.cross_entropy(
        logits,
        target.long(),
        reduction="none",
        weight=class_weights,
        label_smoothing=float(label_smoothing),
    )
    masked = mask.float()
    return (ce * masked).sum() / masked.sum().clamp_min(1.0)


def token_metrics(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    loss: torch.Tensor,
    ratios: torch.Tensor | None = None,
) -> dict[str, float]:
    pred = logits.argmax(dim=1)
    target_masked = target[mask]
    pred_masked = pred[mask]
    out: dict[str, float] = {
        "token_nll": float(loss.detach().cpu().item()),
        "token_ppl": float(math.exp(min(20.0, loss.detach().cpu().item()))),
        "mask_ratio": float(mask.float().mean().detach().cpu().item()),
    }
    if ratios is not None:
        out["sampled_mask_ratio"] = float(ratios.float().mean().detach().cpu().item())
    if target_masked.numel() == 0:
        out.update({"token_acc": 0.0, "target_occupied_ratio": 0.0, "pred_occupied_ratio": 0.0, "architectural_acc": 0.0})
        return out
    out["token_acc"] = float((pred_masked == target_masked).float().mean().detach().cpu().item())
    target_occ = target_masked.ge(4)
    pred_occ = pred_masked.ge(4)
    out["target_occupied_ratio"] = float(target_occ.float().mean().detach().cpu().item())
    out["pred_occupied_ratio"] = float(pred_occ.float().mean().detach().cpu().item())
    if bool(target_occ.any()):
        out["occupied_token_acc"] = float((pred_masked[target_occ] == target_masked[target_occ]).float().mean().detach().cpu().item())
    arch = torch.zeros_like(target_masked, dtype=torch.bool)
    for role_id in ARCHITECTURAL_ROLE_IDS:
        arch |= target_masked.eq(int(role_id))
    if bool(arch.any()):
        out["architectural_acc"] = float((pred_masked[arch] == target_masked[arch]).float().mean().detach().cpu().item())
        out["target_architectural_ratio"] = float(arch.float().mean().detach().cpu().item())
    else:
        out["architectural_acc"] = 0.0
        out["target_architectural_ratio"] = 0.0
    return out


def apply_style_dropout(styles: torch.Tensor, null_id: int, prob: float) -> tuple[torch.Tensor, float]:
    p = max(0.0, min(1.0, float(prob)))
    if p <= 0.0:
        return styles, 0.0
    dropped = torch.rand((styles.shape[0],), device=styles.device).lt(p)
    if not bool(dropped.any()):
        return styles, 0.0
    out = styles.clone()
    out[dropped] = int(null_id)
    return out, float(dropped.float().mean().detach().cpu().item())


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
            "model_kind": "role_masked_axial_transformer",
            "style_order": STYLE_ORDER,
            "role_names": ROLE_NAMES,
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a MaskGIT-style axial Transformer over 16^3 architectural role tokens.")
    parser.add_argument("role_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--token-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-shards", type=int, default=2)
    parser.add_argument("--channels", type=int, default=192)
    parser.add_argument("--residual-blocks", type=int, default=2)
    parser.add_argument("--axial-blocks", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--mask-min", type=float, default=0.25)
    parser.add_argument("--mask-max", type=float, default=1.0)
    parser.add_argument("--fixed-mask-ratio", type=float, default=0.0)
    parser.add_argument("--full-mask-prob", type=float, default=0.25)
    parser.add_argument("--random-replace-prob", type=float, default=0.05)
    parser.add_argument("--style-dropout", type=float, default=0.15)
    parser.add_argument("--air-loss-weight", type=float, default=0.45)
    parser.add_argument("--occupied-loss-weight", type=float, default=2.0)
    parser.add_argument("--architectural-loss-weight", type=float, default=3.0)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=12)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--styles", default="")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-model-only", action="store_true")
    args = parser.parse_args(argv)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    random.seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = RoleTokenDataset(
        args.role_dir,
        "train",
        token_size=int(args.token_size),
        cache_shards=int(args.cache_shards),
        limit=int(args.train_limit),
        seed=int(args.seed),
        shuffle_indices=True,
        styles=str(args.styles),
    )
    val_set = RoleTokenDataset(
        args.role_dir,
        "val",
        token_size=int(args.token_size),
        cache_shards=int(args.cache_shards),
        limit=int(args.val_limit),
        seed=int(args.seed) + 1,
        shuffle_indices=False,
        styles=str(args.styles),
    )
    train_loader = make_loader(train_set, int(args.batch_size), int(args.workers), int(args.seed), True, True)
    val_loader = make_loader(val_set, int(args.batch_size), int(args.workers), int(args.seed) + 1, False, False)

    model = RoleMaskedAxialTransformer(
        vocab_size=train_set.vocab_size,
        token_size=int(args.token_size),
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
    config = {
        "args": jsonable_args(args),
        "device": str(device),
        "train_size": len(train_set),
        "val_size": len(val_set),
        "role_names": train_set.role_names,
        "style_order": STYLE_ORDER,
        "train_style_counts": train_set.style_counts,
        "val_style_counts": val_set.style_counts,
        "parameters": int(sum(param.numel() for param in model.parameters())),
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log_path = args.output_dir / "train_log.jsonl"
    class_weights = class_weight_tensor(
        train_set.vocab_size,
        device,
        float(args.air_loss_weight),
        float(args.occupied_loss_weight),
        float(args.architectural_loss_weight),
    )

    best_val = float("inf")
    train_iter = iter(train_loader)
    recent: list[dict[str, float]] = []
    step = int(start_step)
    while step < int(args.steps):
        step += 1
        try:
            target, styles = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            target, styles = next(train_iter)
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
            logits = model(corrupted, cond_styles)
            loss = masked_ce_loss(logits, target, mask, class_weights, float(args.label_smoothing))
        scaler.scale(loss).backward()
        if float(args.grad_clip) > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
        scaler.step(optimizer)
        scaler.update()
        metrics = token_metrics(logits.detach(), target, mask, loss.detach(), ratios)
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
                for batch_idx, (target_v, styles_v) in enumerate(val_loader):
                    if batch_idx >= int(args.val_batches):
                        break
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
                    logits_v = model(corrupted_v, styles_v)
                    val_loss = masked_ce_loss(logits_v, target_v, mask_v, class_weights, float(args.label_smoothing))
                    val_rows.append(token_metrics(logits_v, target_v, mask_v, val_loss, ratios_v))
            val_avg = average_dict(val_rows)
            val_row = {"event": "val", "step": step, "time": time.time(), **{f"val_{k}": v for k, v in val_avg.items()}}
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(val_row, ensure_ascii=False, sort_keys=True) + "\n")
            print(json.dumps(val_row, ensure_ascii=False, sort_keys=True), flush=True)
            val_nll = float(val_avg.get("token_nll", float("inf")))
            if math.isfinite(val_nll) and val_nll < best_val:
                best_val = val_nll
                save_checkpoint(
                    args.output_dir / "checkpoint_best_nll.pt",
                    model,
                    optimizer,
                    scaler,
                    step,
                    args,
                    {"step": step, "best_val_nll": best_val, "val": val_avg},
                )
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
