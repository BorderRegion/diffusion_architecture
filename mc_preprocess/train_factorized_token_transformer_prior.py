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
from torch.utils.data import DataLoader, Dataset

from .train_autoencoder import average_dict, jsonable_args
from .train_factorized_occupancy import NpzShardCache, factor_key, read_jsonl, unpack_bool_grid


FILL_BUCKET_ORDER = ["lt_0.5pct", "0.5_2pct", "2_5pct", "5_10pct", "10_20pct", "20_50pct", "ge_50pct"]
CROP_KIND_ORDER = ["whole_padded", "bbox_center", "sampled_1", "sampled_2", "sampled_3", "other"]
FOOTPRINT_BUCKET_ORDER = ["tiny", "small", "medium", "large", "unknown"]
HEIGHT_BUCKET_ORDER = ["low", "mid", "tall", "tower", "unknown"]
COMPONENT_BUCKET_ORDER = ["single", "few", "target", "many", "unknown"]
LARGEST_COMPONENT_BUCKET_ORDER = ["fragmented", "target", "dominant", "unknown"]
BBOX_FILL_BUCKET_ORDER = ["loose", "target", "dense", "unknown"]
HVOID_BUCKET_ORDER = ["low", "target", "high", "unknown"]
CONDITION_MODE_CHOICES = ("none", "fill", "structure", "structure_metrics", "structure_continuous")
CONTINUOUS_CONDITION_NAMES = [
    "fill_ratio",
    "component_count",
    "largest_component_ratio",
    "bbox_fill_ratio",
    "height_envelope_void_ratio",
    "surface_ratio",
    "interior_ratio",
]


_WORKER_CACHE: NpzShardCache | None = None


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


def order_index(value: str, order: list[str], fallback: str = "unknown") -> int:
    if value in order:
        return order.index(value)
    if fallback in order:
        return order.index(fallback)
    return len(order) - 1


def normalize_crop_kind(value: str) -> str:
    text = str(value or "other")
    for base in ("whole_padded", "bbox_center", "sampled_1", "sampled_2", "sampled_3"):
        if text == base or text.startswith(f"{base}_"):
            return base
    return text


def source_shape(row: dict[str, Any]) -> tuple[int, int, int] | None:
    shape = row.get("source_shape")
    if isinstance(shape, list) and len(shape) >= 3:
        return int(shape[0]), int(shape[1]), int(shape[2])
    return None


def footprint_bucket(row: dict[str, Any]) -> str:
    shape = source_shape(row)
    if shape is None:
        return "unknown"
    span = max(shape[0], shape[2])
    if span <= 16:
        return "tiny"
    if span <= 32:
        return "small"
    if span <= 64:
        return "medium"
    return "large"


def height_bucket(row: dict[str, Any]) -> str:
    shape = source_shape(row)
    if shape is None:
        return "unknown"
    height = shape[1]
    if height <= 8:
        return "low"
    if height <= 20:
        return "mid"
    if height <= 48:
        return "tall"
    return "tower"


def finite_row_float(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def component_bucket(row: dict[str, Any]) -> str:
    value = finite_row_float(row, "component_count")
    if value is None:
        return "unknown"
    if value <= 1.0:
        return "single"
    if value < 4.0:
        return "few"
    if value <= 14.0:
        return "target"
    return "many"


def largest_component_bucket(row: dict[str, Any]) -> str:
    value = finite_row_float(row, "largest_component_ratio")
    if value is None:
        return "unknown"
    if value < 0.986:
        return "fragmented"
    if value <= 0.996:
        return "target"
    return "dominant"


def bbox_fill_bucket(row: dict[str, Any]) -> str:
    value = finite_row_float(row, "bbox_fill_ratio")
    if value is None:
        return "unknown"
    if value < 0.225:
        return "loose"
    if value <= 0.250:
        return "target"
    return "dense"


def hvoid_bucket(row: dict[str, Any]) -> str:
    value = finite_row_float(row, "height_envelope_void_ratio")
    if value is None:
        return "unknown"
    if value < 0.490:
        return "low"
    if value <= 0.540:
        return "target"
    return "high"


def condition_specs(condition_mode: str) -> list[dict[str, Any]]:
    if condition_mode == "none":
        return []
    if condition_mode == "fill":
        return [{"name": "fill", "values": FILL_BUCKET_ORDER}]
    if condition_mode in ("structure", "structure_metrics", "structure_continuous"):
        specs = [
            {"name": "fill", "values": FILL_BUCKET_ORDER},
            {"name": "crop", "values": CROP_KIND_ORDER},
            {"name": "footprint", "values": FOOTPRINT_BUCKET_ORDER},
            {"name": "height", "values": HEIGHT_BUCKET_ORDER},
        ]
        if condition_mode == "structure_metrics":
            specs.extend(
                [
                    {"name": "component", "values": COMPONENT_BUCKET_ORDER},
                    {"name": "largest_component", "values": LARGEST_COMPONENT_BUCKET_ORDER},
                    {"name": "bbox_fill", "values": BBOX_FILL_BUCKET_ORDER},
                    {"name": "height_envelope_void", "values": HVOID_BUCKET_ORDER},
                ]
            )
        return specs
    raise ValueError(f"unknown condition mode: {condition_mode!r}")


def continuous_condition_names(condition_mode: str) -> list[str]:
    if condition_mode == "structure_continuous":
        return list(CONTINUOUS_CONDITION_NAMES)
    return []


def normalize_continuous_condition_values(values: dict[str, float]) -> list[float]:
    fill = max(0.0, min(0.20, float(values.get("fill_ratio", 0.0)))) / 0.20
    component = max(0.0, min(30.0, float(values.get("component_count", 0.0)))) / 30.0
    largest = max(0.0, min(1.0, float(values.get("largest_component_ratio", 0.0))))
    bbox = max(0.0, min(1.0, float(values.get("bbox_fill_ratio", 0.0))))
    hvoid = max(0.0, min(1.0, float(values.get("height_envelope_void_ratio", 0.0))))
    surface = max(0.0, min(1.0, float(values.get("surface_ratio", 0.0))))
    interior = max(0.0, min(1.0, float(values.get("interior_ratio", 0.0))))
    return [fill, component, largest, bbox, hvoid, surface, interior]


def row_continuous_condition_values(row: dict[str, Any], condition_mode: str) -> list[float]:
    if not continuous_condition_names(condition_mode):
        return []
    return normalize_continuous_condition_values(
        {
            "fill_ratio": finite_row_float(row, "fill_ratio") or 0.0,
            "component_count": finite_row_float(row, "component_count") or 0.0,
            "largest_component_ratio": finite_row_float(row, "largest_component_ratio") or 0.0,
            "bbox_fill_ratio": finite_row_float(row, "bbox_fill_ratio") or 0.0,
            "height_envelope_void_ratio": finite_row_float(row, "height_envelope_void_ratio") or 0.0,
            "surface_ratio": finite_row_float(row, "surface_ratio") or 0.0,
            "interior_ratio": finite_row_float(row, "interior_ratio") or 0.0,
        }
    )


def manual_continuous_condition_values(
    condition_mode: str,
    fill_ratio: float = 0.035,
    component_count: float = 8.0,
    largest_component_ratio: float = 0.99,
    bbox_fill_ratio: float = 0.24,
    hvoid_ratio: float = 0.52,
    surface_ratio: float = 0.85,
    interior_ratio: float = 0.15,
) -> list[float]:
    if not continuous_condition_names(condition_mode):
        return []
    return normalize_continuous_condition_values(
        {
            "fill_ratio": float(fill_ratio),
            "component_count": float(component_count),
            "largest_component_ratio": float(largest_component_ratio),
            "bbox_fill_ratio": float(bbox_fill_ratio),
            "height_envelope_void_ratio": float(hvoid_ratio),
            "surface_ratio": float(surface_ratio),
            "interior_ratio": float(interior_ratio),
        }
    )


def row_condition_ids(row: dict[str, Any], condition_mode: str) -> list[int]:
    if condition_mode == "none":
        return []
    fill_id = FILL_BUCKET_ORDER.index(fill_bucket(float(row.get("fill_ratio", 0.0))))
    if condition_mode == "fill":
        return [fill_id]
    if condition_mode in ("structure", "structure_metrics", "structure_continuous"):
        crop = normalize_crop_kind(str(row.get("crop_kind") or "other"))
        ids = [
            fill_id,
            order_index(crop, CROP_KIND_ORDER, "other"),
            order_index(footprint_bucket(row), FOOTPRINT_BUCKET_ORDER, "unknown"),
            order_index(height_bucket(row), HEIGHT_BUCKET_ORDER, "unknown"),
        ]
        if condition_mode == "structure_metrics":
            ids.extend(
                [
                    order_index(component_bucket(row), COMPONENT_BUCKET_ORDER, "unknown"),
                    order_index(largest_component_bucket(row), LARGEST_COMPONENT_BUCKET_ORDER, "unknown"),
                    order_index(bbox_fill_bucket(row), BBOX_FILL_BUCKET_ORDER, "unknown"),
                    order_index(hvoid_bucket(row), HVOID_BUCKET_ORDER, "unknown"),
                ]
            )
        return ids
    raise ValueError(f"unknown condition mode: {condition_mode!r}")


def manual_condition_ids(
    condition_mode: str,
    fill: str = "5_10pct",
    crop: str = "whole_padded",
    footprint: str = "medium",
    height: str = "mid",
    component: str = "target",
    largest_component: str = "target",
    bbox_fill: str = "target",
    hvoid: str = "target",
) -> list[int]:
    if condition_mode == "none":
        return []
    if condition_mode == "fill":
        return [order_index(fill, FILL_BUCKET_ORDER, "5_10pct")]
    if condition_mode in ("structure", "structure_metrics", "structure_continuous"):
        ids = [
            order_index(fill, FILL_BUCKET_ORDER, "5_10pct"),
            order_index(crop, CROP_KIND_ORDER, "whole_padded"),
            order_index(footprint, FOOTPRINT_BUCKET_ORDER, "medium"),
            order_index(height, HEIGHT_BUCKET_ORDER, "mid"),
        ]
        if condition_mode == "structure_metrics":
            ids.extend(
                [
                    order_index(component, COMPONENT_BUCKET_ORDER, "target"),
                    order_index(largest_component, LARGEST_COMPONENT_BUCKET_ORDER, "target"),
                    order_index(bbox_fill, BBOX_FILL_BUCKET_ORDER, "target"),
                    order_index(hvoid, HVOID_BUCKET_ORDER, "target"),
                ]
            )
        return ids
    raise ValueError(f"unknown condition mode: {condition_mode!r}")


def row_matches_condition_buckets(
    row: dict[str, Any],
    condition_mode: str,
    fill: str = "5_10pct",
    crop: str = "whole_padded",
    footprint: str = "medium",
    height: str = "mid",
    component: str = "target",
    largest_component: str = "target",
    bbox_fill: str = "target",
    hvoid: str = "target",
) -> bool:
    if condition_mode == "none":
        return True
    if fill_bucket(float(row.get("fill_ratio", 0.0))) != fill:
        return False
    if condition_mode == "fill":
        return True
    if condition_mode in ("structure", "structure_metrics", "structure_continuous"):
        base_match = (
            normalize_crop_kind(str(row.get("crop_kind") or "other")) == normalize_crop_kind(crop)
            and footprint_bucket(row) == footprint
            and height_bucket(row) == height
        )
        if not base_match or condition_mode in ("structure", "structure_continuous"):
            return base_match
        return (
            component_bucket(row) == component
            and largest_component_bucket(row) == largest_component
            and bbox_fill_bucket(row) == bbox_fill
            and hvoid_bucket(row) == hvoid
        )
    raise ValueError(f"unknown condition mode: {condition_mode!r}")


def grid_to_block_tokens(grid: np.ndarray, block: int) -> np.ndarray:
    block = int(block)
    if block < 1:
        raise ValueError("token block must be >= 1")
    if grid.ndim != 3 or len(set(grid.shape)) != 1:
        raise ValueError(f"expected cubic 3D grid, got shape={grid.shape}")
    size = int(grid.shape[0])
    if size % block != 0:
        raise ValueError(f"grid size {size} is not divisible by token block {block}")
    macro = size // block
    bits = grid.astype(np.uint64, copy=False).reshape(macro, block, macro, block, macro, block)
    tokens = np.zeros((macro, macro, macro), dtype=np.int64)
    bit_index = 0
    for lx in range(block):
        for ly in range(block):
            for lz in range(block):
                tokens |= bits[:, lx, :, ly, :, lz].astype(np.int64, copy=False) << bit_index
                bit_index += 1
    return tokens.reshape(-1)


def block_tokens_to_grid(tokens: np.ndarray, grid_size: int, block: int) -> np.ndarray:
    block = int(block)
    grid_size = int(grid_size)
    if grid_size % block != 0:
        raise ValueError(f"grid size {grid_size} is not divisible by token block {block}")
    macro = grid_size // block
    flat = np.asarray(tokens, dtype=np.int64).reshape(-1)
    if flat.size != macro**3:
        raise ValueError(f"expected {macro**3} tokens, got {flat.size}")
    token_grid = flat.reshape(macro, macro, macro)
    blocks = np.zeros((macro, block, macro, block, macro, block), dtype=bool)
    bit_index = 0
    for lx in range(block):
        for ly in range(block):
            for lz in range(block):
                blocks[:, lx, :, ly, :, lz] = ((token_grid >> bit_index) & 1).astype(bool, copy=False)
                bit_index += 1
    return blocks.reshape(grid_size, grid_size, grid_size)


class FactorizedTokenDataset(Dataset):
    def __init__(
        self,
        factorized_dir: Path,
        split: str,
        factor: int = 4,
        token_block: int = 2,
        condition_mode: str = "structure",
        cache_shards: int = 2,
        limit: int = 0,
        seed: int = 1234,
        shuffle_indices: bool = False,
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
        self.condition_specs = condition_specs(condition_mode)
        self.condition_sizes = [len(spec["values"]) for spec in self.condition_specs]
        self.condition_names = [str(spec["name"]) for spec in self.condition_specs]
        self.condition_counts = {
            str(spec["name"]): {str(value): 0 for value in spec["values"]} for spec in self.condition_specs
        }

        patch_manifest_path = factorized_dir / "patch_manifest.jsonl"
        patch_rows = list(read_jsonl(patch_manifest_path)) if patch_manifest_path.exists() else []
        if self.condition_specs and not patch_rows:
            raise ValueError(f"{patch_manifest_path} is required for condition_mode={condition_mode!r}")
        rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        for row in patch_rows:
            rows_by_split.setdefault(str(row.get("split")), []).append(row)

        samples: list[tuple[str, int, list[int]]] = []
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
        tokens = grid_to_block_tokens(occ, self.token_block)
        return {
            "tokens": torch.from_numpy(tokens.astype(np.int64, copy=False)),
            "condition": torch.tensor(condition, dtype=torch.long),
        }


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


class FactorizedTokenTransformerPrior(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 256,
        layers: int = 6,
        heads: int = 8,
        dropout: float = 0.1,
        ff_mult: int = 4,
        condition_sizes: list[int] | None = None,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.start_token = self.vocab_size
        self.condition_sizes = [int(size) for size in condition_sizes] if condition_sizes is not None else []
        self.token_embed = nn.Embedding(self.vocab_size + 1, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, d_model))
        self.condition_embeds = nn.ModuleList([nn.Embedding(size, d_model) for size in self.condition_sizes])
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
        mask = torch.triu(torch.ones(self.seq_len, self.seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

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

    def logits_from_inputs(self, input_tokens: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        length = int(input_tokens.shape[1])
        x = self.token_embed(input_tokens.long()) + self.pos_embed[:, :length, :]
        cond = self.condition_vector(condition)
        if cond is not None:
            x = x + cond.unsqueeze(1)
        x = self.blocks(x, mask=self.causal_mask[:length, :length])
        return self.head(self.norm(x))

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        flat = tokens.view(tokens.shape[0], -1).long()
        if flat.shape[1] != self.seq_len:
            raise ValueError(f"expected seq_len={self.seq_len}, got {flat.shape[1]}")
        start = torch.full((flat.shape[0], 1), self.start_token, device=flat.device, dtype=torch.long)
        inputs = torch.cat([start, flat[:, :-1]], dim=1)
        return self.logits_from_inputs(inputs, condition)


def token_metrics(logits: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    flat = target.view(target.shape[0], -1).long()
    pred = logits.argmax(dim=-1)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), flat.reshape(-1))
    nonzero = flat.ne(0)
    zero = flat.eq(0)
    out = {
        "token_nll": float(loss.detach().cpu().item()),
        "token_ppl": float(math.exp(min(20.0, loss.detach().cpu().item()))),
        "token_acc": float((pred == flat).float().mean().detach().cpu().item()),
        "target_nonzero_token_ratio": float(nonzero.float().mean().detach().cpu().item()),
        "pred_nonzero_token_ratio": float(pred.ne(0).float().mean().detach().cpu().item()),
    }
    if bool(nonzero.any()):
        out["nonzero_token_acc"] = float((pred[nonzero] == flat[nonzero]).float().mean().detach().cpu().item())
    if bool(zero.any()):
        out["zero_token_acc"] = float((pred[zero] == flat[zero]).float().mean().detach().cpu().item())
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
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train an autoregressive Transformer prior over factorized occupancy tokens.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=4)
    parser.add_argument("--token-block", type=int, default=2)
    parser.add_argument("--condition-mode", choices=CONDITION_MODE_CHOICES, default="structure")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-shards", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ff-mult", type=int, default=4)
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
    model = FactorizedTokenTransformerPrior(
        vocab_size=train_set.vocab_size,
        seq_len=train_set.seq_len,
        d_model=args.d_model,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
        ff_mult=args.ff_mult,
        condition_sizes=train_set.condition_sizes,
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
        "condition_mode": args.condition_mode,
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
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(target, condition)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                target.view(target.shape[0], -1).reshape(-1),
                label_smoothing=float(args.label_smoothing),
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
                **token_metrics(logits.detach(), target),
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
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_target, val_condition)
                    val_rows.append(token_metrics(val_logits, val_target))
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
