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


FILL_BUCKET_ORDER = ["lt_0.5pct", "0.5_2pct", "2_5pct", "5_10pct", "10_20pct", "20_50pct", "ge_50pct"]
CROP_KIND_ORDER = ["whole_padded", "bbox_center", "sampled_1", "sampled_2", "sampled_3", "other"]
FOOTPRINT_BUCKET_ORDER = ["tiny", "small", "medium", "large", "unknown"]
HEIGHT_BUCKET_ORDER = ["low", "mid", "tall", "tower", "unknown"]
STYLE_ORDER = ["house", "tower", "castle", "bridge", "treehouse", "floating", "unknown"]
COMPONENT_BUCKET_ORDER = ["single", "few", "many", "unknown"]
LARGEST_COMPONENT_BUCKET_ORDER = ["fragmented", "dominant", "unknown"]
BBOX_FILL_BUCKET_ORDER = ["loose", "target", "dense", "unknown"]
HVOID_BUCKET_ORDER = ["low", "target", "high", "unknown"]
NON_BOX_BUCKET_ORDER = ["boxy", "mixed", "complex", "unknown"]
HEIGHT_CV_BUCKET_ORDER = ["flat", "varied", "strong", "unknown"]
OVERHANG_BUCKET_ORDER = ["none", "some", "strong", "unknown"]
FACADE_HOLE_BUCKET_ORDER = ["clean", "windowed", "broken", "unknown"]
ROOF_TYPE_ORDER = ["flat", "gabled", "pyramid", "battlement", "mixed", "none", "unknown"]
FOOTPRINT_TYPE_SEMANTIC_ORDER = ["rect", "l", "t", "cross", "offset", "courtyard", "linear", "island", "tree_platform", "unknown"]
BOOLEAN_BUCKET_ORDER = ["absent", "present", "unknown"]
COUNT_BUCKET_ORDER = ["none", "single", "multi", "unknown"]
BRIDGE_SPAN_ORDER = ["none", "short", "long", "unknown"]
CONDITION_MODE_CHOICES = ["fill", "style", "structure", "style_structure", "style_metrics", "style_semantic"]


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


def source_shape(row: Dict[str, Any]) -> tuple[int, int, int] | None:
    shape = row.get("source_shape")
    if isinstance(shape, list) and len(shape) >= 3:
        return int(shape[0]), int(shape[1]), int(shape[2])
    return None


def footprint_bucket(row: Dict[str, Any]) -> str:
    area = finite_row_float(row, "footprint_area")
    if area is not None:
        if area <= 64:
            return "tiny"
        if area <= 256:
            return "small"
        if area <= 1024:
            return "medium"
        return "large"
    extent_x = finite_row_float(row, "bbox_extent_x")
    extent_z = finite_row_float(row, "bbox_extent_z")
    if extent_x is not None and extent_z is not None:
        span = max(extent_x, extent_z)
        if span <= 16:
            return "tiny"
        if span <= 32:
            return "small"
        if span <= 64:
            return "medium"
        return "large"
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


def height_bucket(row: Dict[str, Any]) -> str:
    height_metric = finite_row_float(row, "bbox_extent_y")
    if height_metric is not None:
        height = height_metric
        if height <= 8:
            return "low"
        if height <= 20:
            return "mid"
        if height <= 48:
            return "tall"
        return "tower"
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


def finite_row_float(row: Dict[str, Any], key: str) -> float | None:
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


def component_bucket(row: Dict[str, Any]) -> str:
    value = finite_row_float(row, "component_count")
    if value is None:
        return "unknown"
    if value <= 1.0:
        return "single"
    if value <= 3.0:
        return "few"
    return "many"


def largest_component_bucket(row: Dict[str, Any]) -> str:
    value = finite_row_float(row, "largest_component_ratio")
    if value is None:
        return "unknown"
    if value < 0.995:
        return "fragmented"
    return "dominant"


def bbox_fill_bucket(row: Dict[str, Any]) -> str:
    value = finite_row_float(row, "bbox_fill_ratio")
    if value is None:
        return "unknown"
    if value < 0.30:
        return "loose"
    if value <= 0.48:
        return "target"
    return "dense"


def hvoid_bucket(row: Dict[str, Any]) -> str:
    value = finite_row_float(row, "height_envelope_void_ratio")
    if value is None:
        return "unknown"
    if value < 0.35:
        return "low"
    if value <= 0.58:
        return "target"
    return "high"


def non_box_bucket(row: Dict[str, Any]) -> str:
    value = finite_row_float(row, "non_box_score")
    if value is None:
        return "unknown"
    if value < 0.22:
        return "boxy"
    if value < 0.38:
        return "mixed"
    return "complex"


def height_cv_bucket(row: Dict[str, Any]) -> str:
    value = finite_row_float(row, "height_cv")
    if value is None:
        return "unknown"
    if value < 0.22:
        return "flat"
    if value < 0.45:
        return "varied"
    return "strong"


def overhang_bucket(row: Dict[str, Any]) -> str:
    value = finite_row_float(row, "overhang_area_ratio")
    if value is None:
        return "unknown"
    if value < 0.03:
        return "none"
    if value < 0.16:
        return "some"
    return "strong"


def facade_hole_bucket(row: Dict[str, Any]) -> str:
    value = finite_row_float(row, "facade_hole_ratio")
    if value is None:
        return "unknown"
    window_value = finite_row_float(row, "facade_window_like_hole_ratio") or 0.0
    if value < 0.002:
        return "clean"
    if value < 0.025 and window_value >= value * 0.45:
        return "windowed"
    return "broken"


def bool_bucket(row: Dict[str, Any], key: str) -> str:
    if key not in row or row.get(key) is None:
        return "unknown"
    value = row.get(key)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("1", "true", "yes", "present"):
            return "present"
        if lowered in ("0", "false", "no", "absent"):
            return "absent"
        return "unknown"
    return "present" if bool(value) else "absent"


def count_bucket(row: Dict[str, Any], key: str) -> str:
    value = row.get(key)
    if value is None:
        return "unknown"
    try:
        count = int(value)
    except (TypeError, ValueError):
        return "unknown"
    if count <= 0:
        return "none"
    if count == 1:
        return "single"
    return "multi"


def semantic_value(row: Dict[str, Any], key: str, order: list[str], fallback: str = "unknown") -> str:
    value = str(row.get(key) or fallback)
    if value in order:
        return value
    return fallback


def condition_specs(condition_mode: str) -> list[Dict[str, Any]]:
    if condition_mode == "fill":
        return [{"name": "fill", "values": FILL_BUCKET_ORDER}]
    if condition_mode == "style":
        return [
            {"name": "fill", "values": FILL_BUCKET_ORDER},
            {"name": "style", "values": STYLE_ORDER},
        ]
    if condition_mode == "structure":
        return [
            {"name": "fill", "values": FILL_BUCKET_ORDER},
            {"name": "crop", "values": CROP_KIND_ORDER},
            {"name": "footprint", "values": FOOTPRINT_BUCKET_ORDER},
            {"name": "height", "values": HEIGHT_BUCKET_ORDER},
        ]
    if condition_mode == "style_structure":
        return [
            {"name": "fill", "values": FILL_BUCKET_ORDER},
            {"name": "style", "values": STYLE_ORDER},
            {"name": "crop", "values": CROP_KIND_ORDER},
            {"name": "footprint", "values": FOOTPRINT_BUCKET_ORDER},
            {"name": "height", "values": HEIGHT_BUCKET_ORDER},
        ]
    if condition_mode in ("style_metrics", "style_semantic"):
        specs = [
            {"name": "fill", "values": FILL_BUCKET_ORDER},
            {"name": "style", "values": STYLE_ORDER},
            {"name": "crop", "values": CROP_KIND_ORDER},
            {"name": "footprint", "values": FOOTPRINT_BUCKET_ORDER},
            {"name": "height", "values": HEIGHT_BUCKET_ORDER},
            {"name": "component", "values": COMPONENT_BUCKET_ORDER},
            {"name": "largest_component", "values": LARGEST_COMPONENT_BUCKET_ORDER},
            {"name": "bbox_fill", "values": BBOX_FILL_BUCKET_ORDER},
            {"name": "height_envelope_void", "values": HVOID_BUCKET_ORDER},
            {"name": "non_box", "values": NON_BOX_BUCKET_ORDER},
            {"name": "height_cv", "values": HEIGHT_CV_BUCKET_ORDER},
            {"name": "overhang", "values": OVERHANG_BUCKET_ORDER},
            {"name": "facade_hole", "values": FACADE_HOLE_BUCKET_ORDER},
        ]
        if condition_mode == "style_semantic":
            specs.extend(
                [
                    {"name": "roof_type", "values": ROOF_TYPE_ORDER},
                    {"name": "footprint_type", "values": FOOTPRINT_TYPE_SEMANTIC_ORDER},
                    {"name": "porch", "values": BOOLEAN_BUCKET_ORDER},
                    {"name": "balcony", "values": BOOLEAN_BUCKET_ORDER},
                    {"name": "dormer", "values": BOOLEAN_BUCKET_ORDER},
                    {"name": "chimney", "values": BOOLEAN_BUCKET_ORDER},
                    {"name": "battlement", "values": BOOLEAN_BUCKET_ORDER},
                    {"name": "attached_tower", "values": BOOLEAN_BUCKET_ORDER},
                    {"name": "bridge_arch", "values": BOOLEAN_BUCKET_ORDER},
                    {"name": "floating_island", "values": BOOLEAN_BUCKET_ORDER},
                    {"name": "tree_support", "values": BOOLEAN_BUCKET_ORDER},
                    {"name": "tower_count", "values": COUNT_BUCKET_ORDER},
                    {"name": "bridge_span", "values": BRIDGE_SPAN_ORDER},
                ]
            )
        return specs
    raise ValueError(f"unknown condition mode: {condition_mode}")


def row_condition_ids(row: Dict[str, Any], condition_mode: str) -> list[int]:
    fill_id = FILL_BUCKET_ORDER.index(fill_bucket(float(row.get("fill_ratio", 0.0))))
    if condition_mode == "fill":
        return [fill_id]
    if condition_mode == "style":
        return [fill_id, order_index(str(row.get("style") or "unknown"), STYLE_ORDER, "unknown")]
    if condition_mode == "structure":
        crop = str(row.get("crop_kind") or "other")
        return [
            fill_id,
            order_index(crop, CROP_KIND_ORDER, "other"),
            order_index(footprint_bucket(row), FOOTPRINT_BUCKET_ORDER, "unknown"),
            order_index(height_bucket(row), HEIGHT_BUCKET_ORDER, "unknown"),
        ]
    if condition_mode in ("style_structure", "style_metrics", "style_semantic"):
        crop = str(row.get("crop_kind") or "other")
        ids = [
            fill_id,
            order_index(str(row.get("style") or "unknown"), STYLE_ORDER, "unknown"),
            order_index(crop, CROP_KIND_ORDER, "other"),
            order_index(footprint_bucket(row), FOOTPRINT_BUCKET_ORDER, "unknown"),
            order_index(height_bucket(row), HEIGHT_BUCKET_ORDER, "unknown"),
        ]
        if condition_mode in ("style_metrics", "style_semantic"):
            ids.extend(
                [
                    order_index(component_bucket(row), COMPONENT_BUCKET_ORDER, "unknown"),
                    order_index(largest_component_bucket(row), LARGEST_COMPONENT_BUCKET_ORDER, "unknown"),
                    order_index(bbox_fill_bucket(row), BBOX_FILL_BUCKET_ORDER, "unknown"),
                    order_index(hvoid_bucket(row), HVOID_BUCKET_ORDER, "unknown"),
                    order_index(non_box_bucket(row), NON_BOX_BUCKET_ORDER, "unknown"),
                    order_index(height_cv_bucket(row), HEIGHT_CV_BUCKET_ORDER, "unknown"),
                    order_index(overhang_bucket(row), OVERHANG_BUCKET_ORDER, "unknown"),
                    order_index(facade_hole_bucket(row), FACADE_HOLE_BUCKET_ORDER, "unknown"),
                ]
            )
        if condition_mode == "style_semantic":
            ids.extend(
                [
                    order_index(semantic_value(row, "roof_type", ROOF_TYPE_ORDER), ROOF_TYPE_ORDER, "unknown"),
                    order_index(
                        semantic_value(row, "footprint_type", FOOTPRINT_TYPE_SEMANTIC_ORDER),
                        FOOTPRINT_TYPE_SEMANTIC_ORDER,
                        "unknown",
                    ),
                    order_index(bool_bucket(row, "has_porch"), BOOLEAN_BUCKET_ORDER, "unknown"),
                    order_index(bool_bucket(row, "has_balcony"), BOOLEAN_BUCKET_ORDER, "unknown"),
                    order_index(bool_bucket(row, "has_dormer"), BOOLEAN_BUCKET_ORDER, "unknown"),
                    order_index(bool_bucket(row, "has_chimney"), BOOLEAN_BUCKET_ORDER, "unknown"),
                    order_index(bool_bucket(row, "has_battlement"), BOOLEAN_BUCKET_ORDER, "unknown"),
                    order_index(bool_bucket(row, "has_attached_tower"), BOOLEAN_BUCKET_ORDER, "unknown"),
                    order_index(bool_bucket(row, "has_bridge_arch"), BOOLEAN_BUCKET_ORDER, "unknown"),
                    order_index(bool_bucket(row, "has_floating_island"), BOOLEAN_BUCKET_ORDER, "unknown"),
                    order_index(bool_bucket(row, "has_tree_support"), BOOLEAN_BUCKET_ORDER, "unknown"),
                    order_index(count_bucket(row, "tower_count"), COUNT_BUCKET_ORDER, "unknown"),
                    order_index(semantic_value(row, "bridge_span", BRIDGE_SPAN_ORDER, "none"), BRIDGE_SPAN_ORDER, "unknown"),
                ]
            )
        return ids
    raise ValueError(f"unknown condition mode: {condition_mode}")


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


class LatentShardDataset(Dataset):
    def __init__(
        self,
        latent_dir: Path,
        split: str,
        cache_shards: int,
        limit: int = 0,
        condition_mode: str = "fill",
    ):
        self.latent_dir = latent_dir
        self.split = split
        self.cache_shards = int(cache_shards)
        self.condition_mode = condition_mode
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
        condition_ids = [row_condition_ids(row, condition_mode) for row in split_manifest]
        if limit and limit > 0:
            samples = samples[:limit]
            condition_ids = condition_ids[:limit]
        if not samples:
            raise ValueError(f"no latent samples found for split={split!r}")
        self.samples = samples
        self.condition_ids = condition_ids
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

    def __getitem__(self, index: int) -> torch.Tensor:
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


class LatentTransformerPrior(nn.Module):
    def __init__(
        self,
        codebook_size: int,
        seq_len: int,
        d_model: int = 256,
        layers: int = 6,
        heads: int = 8,
        dropout: float = 0.1,
        ff_mult: int = 4,
        condition_count: int = 0,
        condition_sizes: list[int] | None = None,
    ):
        super().__init__()
        self.codebook_size = int(codebook_size)
        self.seq_len = int(seq_len)
        self.condition_sizes = [int(size) for size in condition_sizes] if condition_sizes is not None else []
        self.condition_count = int(condition_count)
        self.start_token = self.codebook_size
        self.token_embed = nn.Embedding(self.codebook_size + 1, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, d_model))
        if self.condition_sizes:
            self.condition_embed = None
            self.condition_embeds = nn.ModuleList([nn.Embedding(size, d_model) for size in self.condition_sizes])
        else:
            self.condition_embed = nn.Embedding(self.condition_count, d_model) if self.condition_count > 0 else None
            self.condition_embeds = None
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
        self.head = nn.Linear(d_model, self.codebook_size)
        mask = torch.triu(torch.ones(self.seq_len, self.seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def condition_vector(self, condition: torch.Tensor | None) -> torch.Tensor | None:
        if self.condition_embeds is not None:
            if condition is None:
                raise ValueError("condition ids are required for this checkpoint")
            if condition.dim() == 1:
                condition = condition.unsqueeze(1)
            if condition.shape[1] != len(self.condition_embeds):
                raise ValueError(f"expected {len(self.condition_embeds)} condition ids, got {condition.shape[1]}")
            vectors = [embed(condition[:, idx].long()) for idx, embed in enumerate(self.condition_embeds)]
            out = vectors[0]
            for vector in vectors[1:]:
                out = out + vector
            return out
        if self.condition_embed is not None:
            if condition is None:
                raise ValueError("condition ids are required for this checkpoint")
            if condition.dim() > 1:
                condition = condition[:, 0]
            return self.condition_embed(condition.long())
        return None

    def logits_from_inputs(self, input_tokens: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        length = input_tokens.shape[1]
        x = self.token_embed(input_tokens) + self.pos_embed[:, :length, :]
        cond = self.condition_vector(condition)
        if cond is not None:
            x = x + cond.unsqueeze(1)
        x = self.blocks(x, mask=self.causal_mask[:length, :length])
        return self.head(self.norm(x))

    def forward(self, codes: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        flat = codes.view(codes.shape[0], -1).long()
        start = torch.full((flat.shape[0], 1), self.start_token, device=flat.device, dtype=torch.long)
        inputs = torch.cat([start, flat[:, :-1]], dim=1)
        return self.logits_from_inputs(inputs, condition)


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


def token_metrics(logits: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    flat = target.view(target.shape[0], -1)
    pred = logits.argmax(dim=-1)
    acc = (pred == flat).float().mean()
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), flat.reshape(-1))
    return {"token_acc": float(acc.detach().cpu().item()), "token_nll": float(loss.detach().cpu().item())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train an autoregressive transformer prior over VQ-VAE latent grids.")
    parser.add_argument("latent_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-shards", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ff-mult", type=int, default=4)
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
    parser.add_argument("--condition-mode", choices=CONDITION_MODE_CHOICES, default="fill")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = LatentShardDataset(args.latent_dir, "train", args.cache_shards, args.train_limit, args.condition_mode)
    val_set = LatentShardDataset(args.latent_dir, "val", args.cache_shards, args.val_limit, args.condition_mode)
    train_loader = make_loader(train_set, args.batch_size, args.workers, args.seed, shuffle=True, drop_last=True)
    val_loader = make_loader(val_set, args.batch_size, max(0, min(args.workers, 4)), args.seed + 1, shuffle=False, drop_last=False)

    model = LatentTransformerPrior(
        codebook_size=train_set.codebook_size,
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
        codes, condition = batch
        target = codes.to(device, non_blocking=True).long()
        condition = condition.to(device, non_blocking=True).long()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
            logits = model(target, condition)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.view(target.shape[0], -1).reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if args.grad_clip and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0 or step == 1:
            elapsed = time.perf_counter() - start_time
            metrics = token_metrics(logits.detach(), target)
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
                    val_codes, val_condition = val_batch
                    val_target = val_codes.to(device, non_blocking=True).long()
                    val_condition = val_condition.to(device, non_blocking=True).long()
                    with torch.cuda.amp.autocast(enabled=bool(args.amp and device.type == "cuda")):
                        val_logits = model(val_target, val_condition)
                    val_rows.append(token_metrics(val_logits, val_target))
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
