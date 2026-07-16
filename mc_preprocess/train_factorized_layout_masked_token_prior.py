from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from .train_autoencoder import average_dict, jsonable_args
from .train_factorized_masked_token_prior import (
    apply_condition_dropout,
    corrupt_tokens,
    masked_ce_loss,
    masked_token_metrics,
)
from .train_factorized_occupancy import NpzShardCache, factor_key, read_jsonl, unpack_bool_grid
from .train_factorized_token_transformer_prior import (
    CONDITION_MODE_CHOICES,
    condition_specs,
    continuous_condition_names,
    grid_to_block_tokens,
    make_loader,
    row_continuous_condition_values,
    row_condition_ids,
)


_WORKER_CACHE: NpzShardCache | None = None
LAYOUT_MODE_CHOICES = ("basic", "edge", "edge_bitcount")


def macro_occupancy(grid: np.ndarray, token_block: int) -> np.ndarray:
    block = int(token_block)
    if grid.ndim != 3 or len(set(grid.shape)) != 1:
        raise ValueError(f"expected cubic 3D grid, got shape={grid.shape}")
    size = int(grid.shape[0])
    if size % block != 0:
        raise ValueError(f"grid size {size} is not divisible by token block {block}")
    macro = size // block
    return grid.astype(bool, copy=False).reshape(macro, block, macro, block, macro, block).any(axis=(1, 3, 5))


def normalize_layout_mode(layout_mode: str) -> str:
    mode = str(layout_mode or "basic")
    if mode not in LAYOUT_MODE_CHOICES:
        raise ValueError(f"unknown layout_mode={mode!r}; expected one of {LAYOUT_MODE_CHOICES}")
    return mode


def layout_names_for_mode(layout_mode: str) -> list[str]:
    mode = normalize_layout_mode(layout_mode)
    names = ["footprint", "height", "height_relation"]
    if mode in {"edge", "edge_bitcount"}:
        names.extend(["footprint_edge", "distance_to_edge"])
    if mode == "edge_bitcount":
        names.append("token_bitcount")
    return names


def layout_sizes_for_mode(layout_mode: str, macro_size: int, max_token_bits: int = 8) -> list[int]:
    mode = normalize_layout_mode(layout_mode)
    sizes = [2, int(macro_size) + 1, 4]
    if mode in {"edge", "edge_bitcount"}:
        sizes.extend([2, int(macro_size) + 1])
    if mode == "edge_bitcount":
        sizes.append(int(max_token_bits) + 1)
    return sizes


def footprint_edge_distance(footprint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fp = np.asarray(footprint, dtype=bool)
    if fp.ndim != 2 or fp.shape[0] != fp.shape[1]:
        raise ValueError(f"expected square footprint, got shape={fp.shape}")
    size = int(fp.shape[0])
    edge = np.zeros_like(fp, dtype=np.int64)
    distance = np.zeros_like(fp, dtype=np.int64)
    queue: deque[tuple[int, int]] = deque()
    for x, z in np.argwhere(fp):
        x = int(x)
        z = int(z)
        is_edge = False
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, nz = x + dx, z + dz
            if nx < 0 or nz < 0 or nx >= size or nz >= size or not bool(fp[nx, nz]):
                is_edge = True
                break
        if is_edge:
            edge[x, z] = 1
            distance[x, z] = 1
            queue.append((x, z))
    while queue:
        x, z = queue.popleft()
        next_distance = int(distance[x, z]) + 1
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, nz = x + dx, z + dz
            if 0 <= nx < size and 0 <= nz < size and bool(fp[nx, nz]) and int(distance[nx, nz]) == 0:
                distance[nx, nz] = next_distance
                queue.append((nx, nz))
    return edge, np.clip(distance, 0, size).astype(np.int64, copy=False)


def layout_ids_from_height_map(height_map: np.ndarray, layout_mode: str = "basic") -> np.ndarray:
    """Return per-token layout ids from a 2D height map."""
    mode = normalize_layout_mode(layout_mode)
    if mode == "edge_bitcount":
        raise ValueError("layout_mode='edge_bitcount' requires a 3D occupancy grid; a height map is not enough")
    height = np.asarray(height_map, dtype=np.int64)
    if height.ndim != 2 or height.shape[0] != height.shape[1]:
        raise ValueError(f"expected square height map, got shape={height.shape}")
    macro = int(height.shape[0])
    height = np.clip(height, 0, macro)
    footprint = height > 0

    y = np.arange(macro, dtype=np.int64)[None, :, None]
    height_3d = np.broadcast_to(height[:, None, :], (macro, macro, macro))
    footprint_3d = np.broadcast_to(footprint[:, None, :], (macro, macro, macro))
    relation = np.zeros((macro, macro, macro), dtype=np.int64)
    relation[np.logical_and(footprint_3d, y < height_3d - 1)] = 1
    relation[np.logical_and(footprint_3d, y == height_3d - 1)] = 2
    relation[np.logical_and(footprint_3d, y >= height_3d)] = 3

    channels = [
        footprint_3d.astype(np.int64, copy=False),
        height_3d.astype(np.int64, copy=False),
        relation,
    ]
    if mode == "edge":
        edge, distance = footprint_edge_distance(footprint)
        channels.extend(
            [
                np.broadcast_to(edge[:, None, :], (macro, macro, macro)).astype(np.int64, copy=False),
                np.broadcast_to(distance[:, None, :], (macro, macro, macro)).astype(np.int64, copy=False),
            ]
        )
    layout = np.stack(channels, axis=-1)
    return layout.reshape(-1, len(channels))


def layout_ids_from_grid(grid: np.ndarray, token_block: int, layout_mode: str = "basic") -> np.ndarray:
    """Return per-token layout ids from a 3D occupancy grid."""
    mode = normalize_layout_mode(layout_mode)
    macro_occ = macro_occupancy(grid, token_block)
    macro = int(macro_occ.shape[0])
    footprint = macro_occ.any(axis=1)
    reversed_has = macro_occ[:, ::-1, :].argmax(axis=1)
    max_y = macro - 1 - reversed_has
    height = np.where(footprint, max_y + 1, 0).astype(np.int64, copy=False)
    if mode != "edge_bitcount":
        return layout_ids_from_height_map(height, mode)
    layout = layout_ids_from_height_map(height, "edge").reshape(macro, macro, macro, -1)
    block = int(token_block)
    bitcount = grid.astype(bool, copy=False).reshape(macro, block, macro, block, macro, block).sum(axis=(1, 3, 5))
    bitcount = np.clip(bitcount, 0, block**3).astype(np.int64, copy=False)
    return np.concatenate([layout, bitcount[..., None]], axis=-1).reshape(-1, layout.shape[-1] + 1)


def layout_envelope_from_ids(layout: np.ndarray, macro_size: int) -> np.ndarray:
    ids = np.asarray(layout, dtype=np.int64).reshape(int(macro_size), int(macro_size), int(macro_size), -1)
    if ids.shape[-1] < 3:
        raise ValueError(f"layout ids must have at least 3 channels, got {ids.shape[-1]}")
    return np.logical_and(ids[..., 0] > 0, ids[..., 2] != 3)


class FactorizedLayoutTokenDataset(Dataset):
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
        layout_mode: str = "basic",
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
        if self.token_block not in (1, 2):
            raise ValueError("token_block is intentionally limited to 1 or 2 to keep the vocabulary tractable")
        if self.grid_size % self.token_block != 0:
            raise ValueError(f"grid_size={self.grid_size} is not divisible by token_block={self.token_block}")
        self.macro_size = self.grid_size // self.token_block
        self.seq_len = self.macro_size**3
        self.vocab_size = 1 << (self.token_block**3)
        self.layout_mode = normalize_layout_mode(layout_mode)
        self.layout_names = layout_names_for_mode(self.layout_mode)
        self.layout_sizes = layout_sizes_for_mode(self.layout_mode, self.macro_size, self.token_block**3)
        self.condition_specs = condition_specs(condition_mode)
        self.condition_sizes = [len(spec["values"]) for spec in self.condition_specs]
        self.condition_names = [str(spec["name"]) for spec in self.condition_specs]
        self.continuous_condition_names = continuous_condition_names(condition_mode)
        self.continuous_condition_size = len(self.continuous_condition_names)
        self.condition_counts = {
            str(spec["name"]): {str(value): 0 for value in spec["values"]} for spec in self.condition_specs
        }

        patch_rows = list(read_jsonl(factorized_dir / "patch_manifest.jsonl"))
        if self.condition_specs and not patch_rows:
            raise ValueError(f"{factorized_dir / 'patch_manifest.jsonl'} is required for condition_mode={condition_mode!r}")
        rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        for row in patch_rows:
            rows_by_split.setdefault(str(row.get("split")), []).append(row)

        samples: list[tuple[str, int, list[int], list[float]]] = []
        shard_rows = [row for row in read_jsonl(factorized_dir / "shard_manifest.jsonl") if row.get("split") == split]
        for shard_row in shard_rows:
            patches = int(shard_row["patches"])
            rel = str(shard_row["shard"])
            split_rows = rows_by_split.get(split, [])
            row_slice = split_rows[int(shard_row.get("start", 0)) : int(shard_row.get("end", 0))] if split_rows else []
            if split_rows and len(row_slice) != patches:
                raise ValueError(f"manifest slice mismatch for {rel}: {len(row_slice)} rows vs {patches} patches")
            for idx in range(patches):
                row = row_slice[idx] if row_slice else {}
                cond = row_condition_ids(row, condition_mode) if self.condition_specs else []
                cond_values = row_continuous_condition_values(row, condition_mode)
                samples.append((rel, idx, cond, cond_values))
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
        shard_rel, local_idx, condition, condition_values = self.samples[index]
        arrays = _WORKER_CACHE.get(self.factorized_dir / shard_rel)
        occ = unpack_bool_grid(
            arrays[factor_key(self.factor, local_idx)],
            (self.grid_size, self.grid_size, self.grid_size),
        ).astype(bool, copy=False)
        tokens = grid_to_block_tokens(occ, self.token_block)
        layout = layout_ids_from_grid(occ, self.token_block, self.layout_mode)
        return {
            "tokens": torch.from_numpy(tokens.astype(np.int64, copy=False)),
            "condition": torch.tensor(condition, dtype=torch.long),
            "condition_values": torch.tensor(condition_values, dtype=torch.float32),
            "layout": torch.from_numpy(layout.astype(np.int64, copy=False)),
        }


class FactorizedLayoutMaskedTokenTransformerPrior(nn.Module):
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
        layout_sizes: list[int] | None = None,
        continuous_condition_size: int = 0,
        continuous_condition_hidden: int = 0,
        continuous_condition_layers: int = 1,
        continuous_condition_dropout: float = 0.0,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.mask_token = self.vocab_size
        self.condition_sizes = [int(size) for size in condition_sizes] if condition_sizes is not None else []
        self.null_condition = bool(null_condition)
        self.layout_sizes = [int(size) for size in (layout_sizes or [2, 17, 4])]
        self.continuous_condition_size = int(continuous_condition_size)
        self.continuous_condition_hidden = int(continuous_condition_hidden)
        self.continuous_condition_layers = max(1, int(continuous_condition_layers))
        self.continuous_condition_dropout = max(0.0, float(continuous_condition_dropout))
        self.token_embed = nn.Embedding(self.vocab_size + 1, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, d_model))
        self.condition_embeds = nn.ModuleList(
            [nn.Embedding(size + (1 if self.null_condition else 0), d_model) for size in self.condition_sizes]
        )
        self.condition_value_proj = self._make_condition_value_projection(d_model)
        self.layout_embeds = nn.ModuleList([nn.Embedding(size, d_model) for size in self.layout_sizes])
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

    def _make_condition_value_projection(self, d_model: int) -> nn.Module | None:
        if self.continuous_condition_size <= 0:
            return None
        if self.continuous_condition_hidden <= 0 or self.continuous_condition_layers <= 1:
            return nn.Sequential(nn.LayerNorm(self.continuous_condition_size), nn.Linear(self.continuous_condition_size, d_model))
        hidden = int(self.continuous_condition_hidden)
        modules: list[nn.Module] = [nn.LayerNorm(self.continuous_condition_size)]
        in_dim = self.continuous_condition_size
        for _ in range(self.continuous_condition_layers - 1):
            modules.append(nn.Linear(in_dim, hidden))
            modules.append(nn.GELU())
            if self.continuous_condition_dropout > 0:
                modules.append(nn.Dropout(self.continuous_condition_dropout))
            in_dim = hidden
        modules.append(nn.Linear(in_dim, d_model))
        return nn.Sequential(*modules)

    def condition_vector(
        self,
        condition: torch.Tensor | None,
        condition_values: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        out: torch.Tensor | None = None
        if condition is None:
            if self.condition_embeds:
                raise ValueError("condition ids are required for this checkpoint")
        else:
            if condition.dim() == 1:
                condition = condition.unsqueeze(1)
            if condition.shape[1] != len(self.condition_embeds):
                raise ValueError(f"expected {len(self.condition_embeds)} condition ids, got {condition.shape[1]}")
            out = self.condition_embeds[0](condition[:, 0].long()) if self.condition_embeds else None
            for idx, embed in enumerate(self.condition_embeds[1:], start=1):
                out = out + embed(condition[:, idx].long()) if out is not None else embed(condition[:, idx].long())
        if self.condition_value_proj is not None:
            if condition_values is None:
                raise ValueError("continuous condition values are required for this checkpoint")
            values = condition_values.float()
            if values.dim() == 1:
                values = values.unsqueeze(0)
            if values.shape[1] != self.continuous_condition_size:
                raise ValueError(f"expected {self.continuous_condition_size} continuous condition values, got {values.shape[1]}")
            value_vec = self.condition_value_proj(values)
            out = value_vec if out is None else out + value_vec
        return out

    def layout_vector(self, layout: torch.Tensor | None) -> torch.Tensor:
        if layout is None:
            raise ValueError("layout ids are required for this checkpoint")
        if layout.dim() != 3 or layout.shape[1] != self.seq_len or layout.shape[2] != len(self.layout_embeds):
            raise ValueError(f"expected layout shape (batch,{self.seq_len},{len(self.layout_embeds)}), got {tuple(layout.shape)}")
        out = self.layout_embeds[0](layout[:, :, 0].long())
        for idx, embed in enumerate(self.layout_embeds[1:], start=1):
            out = out + embed(layout[:, :, idx].long())
        return out

    def forward(
        self,
        input_tokens: torch.Tensor,
        condition: torch.Tensor | None = None,
        layout: torch.Tensor | None = None,
        condition_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        flat = input_tokens.view(input_tokens.shape[0], -1).long()
        if flat.shape[1] != self.seq_len:
            raise ValueError(f"expected seq_len={self.seq_len}, got {flat.shape[1]}")
        x = self.token_embed(flat) + self.pos_embed + self.layout_vector(layout)
        cond = self.condition_vector(condition, condition_values)
        if cond is not None:
            x = x + cond.unsqueeze(1)
        x = self.blocks(x)
        return self.head(self.norm(x))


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
            "model_kind": "layout_masked_token_transformer_prior",
        },
        path,
    )


def load_compatible_model_weights(model: nn.Module, checkpoint_state: dict[str, torch.Tensor]) -> dict[str, Any]:
    model_state = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for key, value in checkpoint_state.items():
        if key in model_state and tuple(model_state[key].shape) == tuple(value.shape):
            compatible[key] = value
        else:
            skipped.append(key)
    incompatible = model.load_state_dict(compatible, strict=False)
    return {
        "loaded_keys": len(compatible),
        "skipped_keys": skipped[:80],
        "skipped_key_count": len(skipped),
        "missing_keys": list(incompatible.missing_keys)[:80],
        "missing_key_count": len(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys)[:80],
        "unexpected_key_count": len(incompatible.unexpected_keys),
    }


def apply_continuous_condition_dropout(
    values: torch.Tensor | None,
    dropout_prob: float,
) -> tuple[torch.Tensor | None, float]:
    if values is None:
        return values, 0.0
    prob = max(0.0, min(1.0, float(dropout_prob)))
    if prob <= 0.0:
        return values, 0.0
    dropped = torch.rand((values.shape[0],), device=values.device).lt(prob)
    if not bool(dropped.any()):
        return values, 0.0
    out = values.clone()
    out[dropped] = 0.0
    return out, float(dropped.float().mean().detach().cpu().item())


def token_bitcount_lookup(vocab_size: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([bin(int(token)).count("1") for token in range(int(vocab_size))], dtype=torch.long, device=device)


def masked_bitcount_ce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    bitcounts: torch.Tensor,
    nonzero_loss_weight: float = 1.0,
) -> torch.Tensor:
    flat_target = target.view(target.shape[0], -1).long()
    target_bits = bitcounts[flat_target]
    log_probs = F.log_softmax(logits, dim=-1)
    max_bits = int(bitcounts.max().item())
    grouped = []
    for bit_count in range(max_bits + 1):
        token_ids = torch.nonzero(bitcounts.eq(bit_count), as_tuple=False).flatten()
        grouped.append(torch.logsumexp(log_probs.index_select(-1, token_ids), dim=-1))
    bit_log_probs = torch.stack(grouped, dim=-1)
    nll = -bit_log_probs.gather(-1, target_bits.unsqueeze(-1)).squeeze(-1)
    weights = torch.ones_like(nll)
    if nonzero_loss_weight and float(nonzero_loss_weight) != 1.0:
        weights = weights + target_bits.ne(0).float() * (float(nonzero_loss_weight) - 1.0)
    masked_weight = weights * mask.float()
    return (nll * masked_weight).sum() / masked_weight.sum().clamp_min(1.0)


def masked_bitcount_metrics(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, bitcounts: torch.Tensor) -> dict[str, float]:
    flat_target = target.view(target.shape[0], -1).long()
    if int(mask.sum().item()) == 0:
        return {
            "bitcount_acc": 0.0,
            "target_avg_bitcount": 0.0,
            "pred_avg_bitcount": 0.0,
            "target_full_token_ratio": 0.0,
            "pred_full_token_ratio": 0.0,
        }
    with torch.no_grad():
        probs = torch.softmax(logits, dim=-1)
        max_bits = int(bitcounts.max().item())
        grouped = []
        for bit_count in range(max_bits + 1):
            token_ids = torch.nonzero(bitcounts.eq(bit_count), as_tuple=False).flatten()
            grouped.append(probs.index_select(-1, token_ids).sum(dim=-1))
        bit_probs = torch.stack(grouped, dim=-1)
        pred_bits = bit_probs.argmax(dim=-1)
        target_bits = bitcounts[flat_target]
        masked_pred = pred_bits[mask]
        masked_target = target_bits[mask]
        full_bits = int(max_bits)
        return {
            "bitcount_acc": float((masked_pred == masked_target).float().mean().detach().cpu().item()),
            "target_avg_bitcount": float(masked_target.float().mean().detach().cpu().item()),
            "pred_avg_bitcount": float(masked_pred.float().mean().detach().cpu().item()),
            "target_full_token_ratio": float(masked_target.eq(full_bits).float().mean().detach().cpu().item()),
            "pred_full_token_ratio": float(masked_pred.eq(full_bits).float().mean().detach().cpu().item()),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a layout-conditioned masked-token Transformer prior.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=2)
    parser.add_argument("--token-block", type=int, default=2)
    parser.add_argument("--condition-mode", choices=CONDITION_MODE_CHOICES, default="structure")
    parser.add_argument("--layout-mode", choices=LAYOUT_MODE_CHOICES, default="basic")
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
    parser.add_argument("--bitcount-loss-weight", type=float, default=0.0)
    parser.add_argument("--bitcount-nonzero-loss-weight", type=float, default=1.0)
    parser.add_argument("--condition-dropout", type=float, default=0.0)
    parser.add_argument("--continuous-condition-hidden", type=int, default=0)
    parser.add_argument("--continuous-condition-layers", type=int, default=1)
    parser.add_argument("--continuous-condition-proj-dropout", type=float, default=0.0)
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
    parser.add_argument("--resume-compatible-model-only", action="store_true")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = FactorizedLayoutTokenDataset(
        args.factorized_dir,
        "train",
        args.factor,
        args.token_block,
        args.condition_mode,
        args.cache_shards,
        args.train_limit,
        args.seed,
        True,
        args.layout_mode,
    )
    val_set = FactorizedLayoutTokenDataset(
        args.factorized_dir,
        "val",
        args.factor,
        args.token_block,
        args.condition_mode,
        args.cache_shards,
        args.val_limit,
        args.seed,
        False,
        args.layout_mode,
    )
    train_loader = make_loader(train_set, args.batch_size, args.workers, args.seed, shuffle=True, drop_last=True)
    val_loader = make_loader(val_set, args.batch_size, max(0, min(args.workers, 4)), args.seed + 1, shuffle=False, drop_last=False)
    model = FactorizedLayoutMaskedTokenTransformerPrior(
        vocab_size=train_set.vocab_size,
        seq_len=train_set.seq_len,
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
        ff_mult=args.ff_mult,
        condition_sizes=train_set.condition_sizes,
        null_condition=bool(args.condition_dropout > 0),
        layout_sizes=train_set.layout_sizes,
        continuous_condition_size=train_set.continuous_condition_size,
        continuous_condition_hidden=args.continuous_condition_hidden,
        continuous_condition_layers=args.continuous_condition_layers,
        continuous_condition_dropout=args.continuous_condition_proj_dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(args.amp and device.type == "cuda"))
    bitcounts = token_bitcount_lookup(train_set.vocab_size, device)
    step = 0
    resume_info: dict[str, Any] | None = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        compatible_info = None
        if args.resume_compatible_model_only:
            compatible_info = load_compatible_model_weights(model, checkpoint["model"])
        else:
            model.load_state_dict(checkpoint["model"])
        if not (args.resume_model_only or args.resume_compatible_model_only) and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if not (args.resume_model_only or args.resume_compatible_model_only) and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        checkpoint_step = int(checkpoint.get("step", 0))
        if not (args.resume_model_only or args.resume_compatible_model_only):
            step = checkpoint_step
        resume_info = {
            "path": str(args.resume),
            "checkpoint_step": checkpoint_step,
            "model_only": bool(args.resume_model_only),
            "compatible_model_only": bool(args.resume_compatible_model_only),
            "compatible_info": compatible_info,
        }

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
        "continuous_condition_names": train_set.continuous_condition_names,
        "continuous_condition_size": train_set.continuous_condition_size,
        "continuous_condition_hidden": int(args.continuous_condition_hidden),
        "continuous_condition_layers": int(args.continuous_condition_layers),
        "continuous_condition_proj_dropout": float(args.continuous_condition_proj_dropout),
        "layout_mode": train_set.layout_mode,
        "layout_names": train_set.layout_names,
        "layout_sizes": train_set.layout_sizes,
        "null_condition": bool(args.condition_dropout > 0),
        "condition_dropout": float(args.condition_dropout),
        "train_condition_counts": train_set.condition_counts,
        "val_condition_counts": val_set.condition_counts,
        "model_kind": "layout_masked_token_transformer_prior",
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
        layout = batch["layout"].to(device, non_blocking=True).long()
        condition = batch["condition"].to(device, non_blocking=True).long() if train_set.condition_sizes else None
        condition_values = (
            batch["condition_values"].to(device, non_blocking=True).float()
            if train_set.continuous_condition_size
            else None
        )
        model_condition, condition_dropout_actual = apply_condition_dropout(
            condition,
            train_set.condition_sizes,
            args.condition_dropout,
        )
        model_condition_values, continuous_condition_dropout_actual = apply_continuous_condition_dropout(
            condition_values,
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
            logits = model(corrupted, model_condition, layout, model_condition_values)
            token_loss = masked_ce_loss(
                logits,
                target,
                mask,
                nonzero_loss_weight=args.nonzero_loss_weight,
                label_smoothing=args.label_smoothing,
            )
            bitcount_loss = torch.zeros((), device=device, dtype=token_loss.dtype)
            if float(args.bitcount_loss_weight) > 0:
                bitcount_loss = masked_bitcount_ce_loss(
                    logits,
                    target,
                    mask,
                    bitcounts,
                    nonzero_loss_weight=args.bitcount_nonzero_loss_weight,
                )
            loss = token_loss + float(args.bitcount_loss_weight) * bitcount_loss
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
                "token_loss": float(token_loss.detach().cpu().item()),
                "bitcount_loss": float(bitcount_loss.detach().cpu().item()),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "elapsed_seconds": elapsed,
                "steps_per_second": step / max(elapsed, 1e-9),
                "max_cuda_mem_gb": torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0,
                "condition_dropout_actual": condition_dropout_actual,
                "continuous_condition_dropout_actual": continuous_condition_dropout_actual,
                **masked_token_metrics(logits.detach(), target, mask, loss, mask_ratios),
                **masked_bitcount_metrics(logits.detach(), target, mask, bitcounts),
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
                    val_layout = val_batch["layout"].to(device, non_blocking=True).long()
                    val_condition = val_batch["condition"].to(device, non_blocking=True).long() if val_set.condition_sizes else None
                    val_condition_values = (
                        val_batch["condition_values"].to(device, non_blocking=True).float()
                        if val_set.continuous_condition_size
                        else None
                    )
                    val_corrupted, val_mask, val_mask_ratios = corrupt_tokens(
                        val_target,
                        model.mask_token,
                        args.mask_min_ratio,
                        args.mask_max_ratio,
                        fixed_ratio=args.val_mask_ratio,
                    )
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_corrupted, val_condition, val_layout, val_condition_values)
                        val_token_loss = masked_ce_loss(
                            val_logits,
                            val_target,
                            val_mask,
                            nonzero_loss_weight=args.nonzero_loss_weight,
                            label_smoothing=args.label_smoothing,
                        )
                        val_bitcount_loss = torch.zeros((), device=device, dtype=val_token_loss.dtype)
                        if float(args.bitcount_loss_weight) > 0:
                            val_bitcount_loss = masked_bitcount_ce_loss(
                                val_logits,
                                val_target,
                                val_mask,
                                bitcounts,
                                nonzero_loss_weight=args.bitcount_nonzero_loss_weight,
                            )
                        val_loss = val_token_loss + float(args.bitcount_loss_weight) * val_bitcount_loss
                    metrics = masked_token_metrics(val_logits, val_target, val_mask, val_loss, val_mask_ratios)
                    metrics["token_loss"] = float(val_token_loss.detach().cpu().item())
                    metrics["bitcount_loss"] = float(val_bitcount_loss.detach().cpu().item())
                    metrics.update(masked_bitcount_metrics(val_logits, val_target, val_mask, bitcounts))
                    val_rows.append(metrics)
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
