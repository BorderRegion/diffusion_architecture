from __future__ import annotations

import argparse
import json
import math
import random
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .preview_recon import make_contact_sheet
from .sample_factorized_masked_token_pipeline import (
    estimate_token_nonzero_ratio_from_data,
    filter_coarse_components,
    null_condition_like,
    quality_rank_row,
)
from .sample_factorized_pipeline import (
    connected_component_metrics,
    load_json,
    load_material_model,
    load_refiner,
    make_coord_channels,
    refiner_logits,
    render_sample,
    vocab_colors_from_factorized,
)
from .sample_factorized_token_transformer_pipeline import filter_logits
from .calibrate_decode_variants import parse_constraints, parse_target_specs, parse_weights
from .calibrate_decode_variants import score_row
from .structure_metrics import average_numeric, postprocess_occupancy_mask, structure_metrics, surface_mask
from .train_factorized_layout_masked_token_prior import (
    FactorizedLayoutMaskedTokenTransformerPrior,
    layout_envelope_from_ids,
    layout_ids_from_grid,
)
from .train_factorized_occupancy import factor_key, read_jsonl, unpack_bool_grid
from .train_factorized_token_transformer_prior import (
    BBOX_FILL_BUCKET_ORDER,
    CROP_KIND_ORDER,
    COMPONENT_BUCKET_ORDER,
    FILL_BUCKET_ORDER,
    FOOTPRINT_BUCKET_ORDER,
    HEIGHT_BUCKET_ORDER,
    HVOID_BUCKET_ORDER,
    LARGEST_COMPONENT_BUCKET_ORDER,
    block_tokens_to_grid,
    grid_to_block_tokens,
    manual_continuous_condition_values,
    manual_condition_ids,
    row_matches_condition_buckets,
)


def load_model_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("checkpoint args must be a dict")
    return args


def apply_surface_guidance(occ_pred: np.ndarray, surface_pred: np.ndarray, mode: str) -> np.ndarray:
    occ = np.asarray(occ_pred, dtype=bool)
    surf = np.asarray(surface_pred, dtype=bool)
    if mode == "none":
        return occ
    if mode == "surface-only":
        return occ & surf
    if mode == "geom-or-surface":
        return occ & (surface_mask(occ) | surf)
    if mode == "geom-and-surface":
        return occ & surface_mask(occ) & surf
    raise ValueError(f"unknown surface guidance mode: {mode!r}")


def load_layout_masked_token_prior(
    path: Path,
    device: torch.device,
) -> tuple[FactorizedLayoutMaskedTokenTransformerPrior, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = load_model_args(checkpoint)
    config_path = path.parent / "config.json"
    config = load_json(config_path) if config_path.exists() else {}
    vocab_size = int(config.get("vocab_size") or args.get("vocab_size") or (1 << (int(args.get("token_block", 2)) ** 3)))
    seq_len = int(config.get("seq_len") or args.get("seq_len") or 4096)
    condition_sizes = [int(v) for v in (config.get("condition_sizes") or [])]
    continuous_condition_size = int(config.get("continuous_condition_size") or args.get("continuous_condition_size") or 0)
    continuous_condition_hidden = int(
        config.get("continuous_condition_hidden") or args.get("continuous_condition_hidden") or 0
    )
    continuous_condition_layers = int(
        config.get("continuous_condition_layers") or args.get("continuous_condition_layers") or 1
    )
    continuous_condition_dropout = float(
        config.get("continuous_condition_proj_dropout")
        or args.get("continuous_condition_proj_dropout")
        or args.get("continuous_condition_dropout")
        or 0.0
    )
    layout_sizes = [int(v) for v in (config.get("layout_sizes") or [])]
    null_condition = bool(config.get("null_condition") or args.get("condition_dropout", 0.0))
    model = FactorizedLayoutMaskedTokenTransformerPrior(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=int(args.get("d_model", config.get("d_model", 192))),
        layers=int(args.get("layers", config.get("layers", 4))),
        heads=int(args.get("heads", config.get("heads", 6))),
        dropout=float(args.get("dropout", config.get("dropout", 0.1))),
        ff_mult=int(args.get("ff_mult", config.get("ff_mult", 4))),
        condition_sizes=condition_sizes,
        null_condition=null_condition,
        layout_sizes=layout_sizes,
        continuous_condition_size=continuous_condition_size,
        continuous_condition_hidden=continuous_condition_hidden,
        continuous_condition_layers=continuous_condition_layers,
        continuous_condition_dropout=continuous_condition_dropout,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    merged_args = dict(args)
    for key in (
        "patch_size",
        "factor",
        "grid_size",
        "token_block",
        "macro_size",
        "seq_len",
        "vocab_size",
        "condition_mode",
        "condition_sizes",
        "continuous_condition_names",
        "continuous_condition_size",
        "continuous_condition_hidden",
        "continuous_condition_layers",
        "continuous_condition_proj_dropout",
        "layout_mode",
        "layout_sizes",
        "layout_names",
        "null_condition",
        "model_kind",
    ):
        if key in config:
            merged_args[key] = config[key]
    return model, merged_args


def cosine_keep_schedule(step: int, steps: int) -> float:
    if steps <= 1:
        return 1.0
    progress = float(step + 1) / float(steps)
    return 1.0 - math.cos(progress * math.pi / 2.0)


def guided_model_logits(
    model: FactorizedLayoutMaskedTokenTransformerPrior,
    tokens: torch.Tensor,
    condition: torch.Tensor | None,
    layout: torch.Tensor,
    guidance_scale: float,
    null_condition: torch.Tensor | None,
    condition_values: torch.Tensor | None = None,
    null_condition_values: torch.Tensor | None = None,
) -> torch.Tensor:
    if float(guidance_scale) <= 1.0 or condition is None:
        return model(tokens, condition, layout, condition_values)
    if null_condition is None:
        raise ValueError("null condition tensor is required when guidance_scale > 1")
    if condition_values is not None and null_condition_values is None:
        null_condition_values = torch.zeros_like(condition_values)
    cond_logits = model(tokens, condition, layout, condition_values)
    uncond_logits = model(tokens, null_condition, layout, null_condition_values)
    return uncond_logits + (cond_logits - uncond_logits) * float(guidance_scale)


def enforce_token_occupancy_budget_per_row(
    tokens: torch.Tensor,
    logits: torch.Tensor,
    target_ratios: torch.Tensor,
    allowed_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    seq_len = int(tokens.shape[1])
    probs = torch.softmax(logits, dim=-1)
    nonzero_prob = probs[..., 1:].sum(dim=-1)
    if allowed_mask is not None:
        allowed_mask = allowed_mask.to(device=tokens.device, dtype=torch.bool)
        nonzero_prob = nonzero_prob.masked_fill(~allowed_mask, -1.0)
    adjusted = tokens.clone()
    for idx in range(int(tokens.shape[0])):
        target_nonzero = int(round(seq_len * max(0.0, min(1.0, float(target_ratios[idx].item())))))
        row = adjusted[idx]
        allowed = allowed_mask[idx] if allowed_mask is not None else torch.ones_like(row, dtype=torch.bool)
        target_nonzero = min(target_nonzero, int(allowed.sum().item()))
        row = torch.where(allowed, row, torch.zeros_like(row))
        adjusted[idx] = row
        if target_nonzero <= 0:
            adjusted[idx] = torch.zeros_like(row)
            continue
        if target_nonzero >= seq_len:
            adjusted[idx] = torch.where(row.eq(0), logits[idx, :, 1:].argmax(dim=-1) + 1, row)
            continue
        current = int(row.ne(0).sum().item())
        if current > target_nonzero:
            nz = torch.nonzero(row.ne(0), as_tuple=False).flatten()
            keep = torch.topk(nonzero_prob[idx, nz], k=target_nonzero, dim=0).indices
            keep_pos = nz[keep]
            new_row = torch.zeros_like(row)
            new_row[keep_pos] = row[keep_pos]
            adjusted[idx] = new_row
        elif current < target_nonzero:
            need = target_nonzero - current
            zero = torch.nonzero(row.eq(0) & allowed, as_tuple=False).flatten()
            if int(zero.numel()) > 0 and need > 0:
                add_count = min(need, int(zero.numel()))
                add_pos = zero[torch.topk(nonzero_prob[idx, zero], k=add_count, dim=0).indices]
                adjusted[idx, add_pos] = logits[idx, add_pos, 1:].argmax(dim=-1) + 1
    return adjusted


def token_bitcount_lookup(vocab_size: int) -> np.ndarray:
    return np.asarray([bin(int(token)).count("1") for token in range(int(vocab_size))], dtype=np.int16)


def token_bitcount_histogram(tokens: np.ndarray, vocab_size: int, max_bits: int) -> np.ndarray:
    lookup = token_bitcount_lookup(vocab_size)
    bitcounts = lookup[np.asarray(tokens, dtype=np.int64).reshape(-1)]
    hist = np.bincount(bitcounts, minlength=int(max_bits) + 1).astype(np.float32, copy=False)
    total = float(max(1, bitcounts.size))
    return hist / total


def target_counts_from_histogram(hist: torch.Tensor, total: int) -> torch.Tensor:
    values = hist.to(dtype=torch.float32).clamp_min(0.0)
    denom = values.sum().clamp_min(1e-8)
    raw = values / denom * float(total)
    counts = torch.floor(raw).long()
    diff = int(total) - int(counts.sum().item())
    if diff > 0:
        order = torch.argsort(raw - counts.to(dtype=raw.dtype), descending=True)
        for pos in order[:diff]:
            counts[int(pos.item())] += 1
    elif diff < 0:
        order = torch.argsort(raw - counts.to(dtype=raw.dtype), descending=False)
        remaining = -diff
        for pos in order:
            idx = int(pos.item())
            if counts[idx] <= 0:
                continue
            take = min(int(counts[idx].item()), remaining)
            counts[idx] -= take
            remaining -= take
            if remaining <= 0:
                break
    return counts


def clamp_positive_counts_to_available(counts: torch.Tensor, available: int) -> torch.Tensor:
    total = int(counts.sum().item())
    positive_total = int(counts[1:].sum().item())
    if positive_total <= int(available):
        counts[0] = total - int(counts[1:].sum().item())
        return counts
    if available <= 0:
        counts[1:] = 0
        counts[0] = total
        return counts
    raw = counts[1:].to(dtype=torch.float32) * (float(available) / float(max(1, positive_total)))
    scaled = torch.floor(raw).long()
    diff = int(available) - int(scaled.sum().item())
    if diff > 0:
        order = torch.argsort(raw - scaled.to(dtype=raw.dtype), descending=True)
        for pos in order[:diff]:
            scaled[int(pos.item())] += 1
    counts[1:] = scaled
    counts[0] = total - int(counts[1:].sum().item())
    return counts


def enforce_token_bitcount_distribution_per_row(
    tokens: torch.Tensor,
    logits: torch.Tensor,
    target_histograms: torch.Tensor,
    allowed_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    vocab_size = int(logits.shape[-1])
    seq_len = int(tokens.shape[1])
    bitcounts_np = token_bitcount_lookup(vocab_size)
    max_bits = int(bitcounts_np.max()) if bitcounts_np.size else 0
    bitcounts = torch.from_numpy(bitcounts_np).to(device=logits.device)
    probs = torch.softmax(logits, dim=-1)
    class_prob = torch.zeros((tokens.shape[0], seq_len, max_bits + 1), device=logits.device, dtype=probs.dtype)
    best_token_by_class = torch.zeros((tokens.shape[0], seq_len, max_bits + 1), device=logits.device, dtype=torch.long)
    for bit_count in range(max_bits + 1):
        class_token_ids = torch.nonzero(bitcounts.eq(bit_count), as_tuple=False).flatten()
        if int(class_token_ids.numel()) == 0:
            continue
        class_prob[:, :, bit_count] = probs.index_select(-1, class_token_ids).sum(dim=-1)
        best = logits.index_select(-1, class_token_ids).argmax(dim=-1)
        best_token_by_class[:, :, bit_count] = class_token_ids[best]

    adjusted = torch.zeros_like(tokens)
    class_order = list(range(max_bits, 0, -1))
    for idx in range(int(tokens.shape[0])):
        hist = target_histograms[idx].to(device=logits.device)
        if int(hist.numel()) < max_bits + 1:
            padded = torch.zeros((max_bits + 1,), device=logits.device, dtype=hist.dtype)
            padded[: int(hist.numel())] = hist
            hist = padded
        counts = target_counts_from_histogram(hist[: max_bits + 1], seq_len).to(device=logits.device)
        available = allowed_mask[idx].to(device=logits.device, dtype=torch.bool) if allowed_mask is not None else torch.ones(seq_len, device=logits.device, dtype=torch.bool)
        counts = clamp_positive_counts_to_available(counts, int(available.sum().item()))
        remaining = available.clone()
        for bit_count in class_order:
            k = int(counts[bit_count].item())
            if k <= 0:
                continue
            candidates = torch.nonzero(remaining, as_tuple=False).flatten()
            if int(candidates.numel()) <= 0:
                break
            k = min(k, int(candidates.numel()))
            chosen = candidates[torch.topk(class_prob[idx, candidates, bit_count], k=k, dim=0).indices]
            adjusted[idx, chosen] = best_token_by_class[idx, chosen, bit_count]
            remaining[chosen] = False
    return adjusted


def apply_layout_envelope(tokens: torch.Tensor, layout: torch.Tensor, macro_size: int) -> torch.Tensor:
    mask = layout_envelope_mask(layout, macro_size, tokens.device)
    return torch.where(mask, tokens, torch.zeros_like(tokens))


def layout_envelope_mask(layout: torch.Tensor, macro_size: int, device: torch.device) -> torch.Tensor:
    masks = []
    for row in layout.detach().cpu().numpy():
        masks.append(layout_envelope_from_ids(row, macro_size).reshape(-1))
    return torch.from_numpy(np.stack(masks, axis=0).astype(bool, copy=False)).to(device=device)


@torch.no_grad()
def sample_tokens(
    model: FactorizedLayoutMaskedTokenTransformerPrior,
    count: int,
    condition: torch.Tensor | None,
    layout: torch.Tensor,
    null_condition: torch.Tensor | None = None,
    condition_values: torch.Tensor | None = None,
    null_condition_values: torch.Tensor | None = None,
    steps: int = 24,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
    keep_schedule: str = "cosine",
    seed_fraction: float = 0.0,
    target_token_nonzero_ratios: torch.Tensor | None = None,
    target_token_bitcount_histograms: torch.Tensor | None = None,
    guidance_scale: float = 1.0,
    enforce_layout: bool = False,
    macro_size: int = 16,
) -> torch.Tensor:
    device = next(model.parameters()).device
    count = int(count)
    seq_len = int(model.seq_len)
    steps = max(1, int(steps))
    tokens = torch.full((count, seq_len), model.mask_token, dtype=torch.long, device=device)
    confidence = torch.zeros((count, seq_len), dtype=torch.float32, device=device)
    fixed = torch.zeros((count, seq_len), dtype=torch.bool, device=device)
    temp = max(float(temperature), 1e-6)
    seed_count = int(round(seq_len * max(0.0, min(1.0, float(seed_fraction)))))

    if seed_count > 0:
        logits = guided_model_logits(
            model,
            tokens,
            condition,
            layout,
            guidance_scale,
            null_condition,
            condition_values,
            null_condition_values,
        ) / temp
        logits = filter_logits(logits, top_k=top_k, top_p=top_p)
        probs = torch.softmax(logits, dim=-1)
        sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), num_samples=1).view(count, seq_len)
        sampled_conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        top_conf, top_pos = torch.topk(sampled_conf, k=seed_count, dim=1)
        tokens.scatter_(1, top_pos, sampled.gather(1, top_pos))
        confidence.scatter_(1, top_pos, top_conf)
        fixed.scatter_(1, top_pos, torch.ones_like(top_pos, dtype=torch.bool))
        if enforce_layout:
            tokens = apply_layout_envelope(tokens, layout, macro_size)

    for step in range(steps):
        logits = guided_model_logits(
            model,
            tokens,
            condition,
            layout,
            guidance_scale,
            null_condition,
            condition_values,
            null_condition_values,
        ) / temp
        logits = filter_logits(logits, top_k=top_k, top_p=top_p)
        probs = torch.softmax(logits, dim=-1)
        sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), num_samples=1).view(count, seq_len)
        sampled_conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

        update_mask = ~fixed
        tokens = torch.where(update_mask, sampled, tokens)
        confidence = torch.where(update_mask, sampled_conf, confidence)
        if enforce_layout:
            tokens = apply_layout_envelope(tokens, layout, macro_size)

        if keep_schedule == "linear":
            keep_fraction = float(step + 1) / float(steps)
        elif keep_schedule == "cosine":
            keep_fraction = cosine_keep_schedule(step, steps)
        else:
            raise ValueError(f"unknown keep schedule: {keep_schedule!r}")
        keep_count = min(seq_len, max(seed_count, int(math.ceil(seq_len * keep_fraction))))
        if keep_count >= seq_len:
            fixed.fill_(True)
        else:
            _, top_pos = torch.topk(confidence, k=keep_count, dim=1)
            fixed.zero_()
            fixed.scatter_(1, top_pos, torch.ones_like(top_pos, dtype=torch.bool))
            tokens = torch.where(fixed, tokens, torch.full_like(tokens, model.mask_token))

    logits = guided_model_logits(
        model,
        tokens,
        condition,
        layout,
        guidance_scale,
        null_condition,
        condition_values,
        null_condition_values,
    ) / temp
    filtered_logits = filter_logits(logits, top_k=top_k, top_p=top_p)
    if bool(tokens.eq(model.mask_token).any()):
        probs = torch.softmax(filtered_logits, dim=-1)
        sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), num_samples=1).view(count, seq_len)
        tokens = torch.where(tokens.eq(model.mask_token), sampled, tokens)
    tokens = tokens.clamp_min(0).clamp_max(model.vocab_size - 1)
    if enforce_layout:
        tokens = apply_layout_envelope(tokens, layout, macro_size)
    if target_token_nonzero_ratios is not None:
        allowed_mask = layout_envelope_mask(layout, macro_size, tokens.device) if enforce_layout else None
        tokens = enforce_token_occupancy_budget_per_row(tokens, logits, target_token_nonzero_ratios.to(device), allowed_mask)
        if enforce_layout:
            tokens = apply_layout_envelope(tokens, layout, macro_size)
    if target_token_bitcount_histograms is not None:
        allowed_mask = layout_envelope_mask(layout, macro_size, tokens.device) if enforce_layout else None
        tokens = enforce_token_bitcount_distribution_per_row(tokens, logits, target_token_bitcount_histograms.to(device), allowed_mask)
        if enforce_layout:
            tokens = apply_layout_envelope(tokens, layout, macro_size)
    return tokens


def locate_rows(factorized_dir: Path, rows: list[dict[str, Any]]) -> dict[str, tuple[str, int]]:
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        by_split.setdefault(str(row.get("split")), []).append(row)
    locations: dict[str, tuple[str, int]] = {}
    for shard in read_jsonl(factorized_dir / "shard_manifest.jsonl"):
        split = str(shard["split"])
        subset = by_split[split][int(shard["start"]) : int(shard["end"])]
        for local_idx, row in enumerate(subset):
            locations[str(row["patch_id"])] = (str(shard["shard"]), local_idx)
    return locations


def row_matches(
    row: dict[str, Any],
    split: str,
    fill: str,
    crop: str,
    footprint: str,
    height: str,
    condition_mode: str = "structure",
    component: str = "target",
    largest_component: str = "target",
    bbox_fill: str = "target",
    hvoid: str = "target",
) -> bool:
    return str(row.get("split")) == split and row_matches_condition_buckets(
        row,
        condition_mode,
        fill,
        crop,
        footprint,
        height,
        component,
        largest_component,
        bbox_fill,
        hvoid,
    )


def finite_template_float(row: dict[str, Any], key: str) -> float | None:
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


def template_metric_row(row: dict[str, Any]) -> dict[str, float]:
    keys = (
        "fill_ratio",
        "component_count",
        "largest_component_ratio",
        "bbox_fill_ratio",
        "height_envelope_void_ratio",
        "surface_ratio",
        "interior_ratio",
    )
    out: dict[str, float] = {}
    for key in keys:
        value = finite_template_float(row, key)
        if value is not None:
            out[key] = value
    return out


def rank_template_rows(
    rows: list[dict[str, Any]],
    target: dict[str, float],
    weights: dict[str, float],
) -> list[tuple[float, dict[str, Any]]]:
    if not target:
        return [(0.0, row) for row in rows]
    ranked: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        metric_row = template_metric_row(row)
        score, _parts = score_row(metric_row, target, weights)
        ranked.append((float(score), row))
    ranked.sort(key=lambda item: item[0])
    return ranked


def write_sample_set(
    output_dir: Path,
    dense_samples: list[np.ndarray],
    rows: list[dict[str, Any]],
    colors_table: np.ndarray,
    panel: int,
    max_points: int,
    thumb_width: int,
    seed: int,
    preview_count: int | None = None,
    arrays: dict[str, np.ndarray] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    dense_arr = (
        np.stack(dense_samples, axis=0).astype(np.int16, copy=False)
        if dense_samples
        else np.zeros((0, 0, 0, 0), dtype=np.int16)
    )
    np.savez_compressed(output_dir / "samples.npz", dense=dense_arr, **(arrays or {}))
    image_paths = []
    limit = len(rows) if preview_count is None else min(len(rows), max(0, int(preview_count)))
    for idx in range(limit):
        row = dict(rows[idx])
        dense = dense_samples[idx]
        out_path = output_dir / f"sample_{idx:03d}.png"
        render_sample(dense, colors_table, row, out_path, panel, max_points, seed + idx)
        image_paths.append(out_path)
    make_contact_sheet(image_paths, output_dir / "contact_sheet.png", thumb_width=thumb_width)


@torch.no_grad()
def materialize_occupancy_batch(
    occ_batch: np.ndarray,
    material: torch.nn.Module | None,
    material_args: dict[str, Any],
    patch_size: int,
    device: torch.device,
    material_batch_size: int,
) -> list[np.ndarray]:
    dense_samples: list[np.ndarray] = []
    if material is None:
        for occ_np in occ_batch:
            dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
            dense[np.asarray(occ_np, dtype=bool)] = 1
            dense_samples.append(dense)
        return dense_samples

    use_surface = bool(material_args.get("surface_channel", False))
    use_coords = not bool(material_args.get("no_coord_channels", False))
    coord_channels = make_coord_channels(patch_size, device) if use_coords else None
    batch_size = max(1, int(material_batch_size))
    for start_idx in range(0, int(occ_batch.shape[0]), batch_size):
        chunk_np = np.asarray(occ_batch[start_idx : start_idx + batch_size], dtype=bool)
        occ = torch.from_numpy(chunk_np.astype(np.float32, copy=False)).to(device).unsqueeze(1)
        features = [occ]
        if use_surface:
            surf_np = np.stack([surface_mask(row).astype(np.float32, copy=False) for row in chunk_np], axis=0)
            features.append(torch.from_numpy(surf_np).to(device).unsqueeze(1))
        if coord_channels is not None:
            features.append(coord_channels.unsqueeze(0).expand(occ.shape[0], -1, -1, -1, -1))
        logits = material(torch.cat(features, dim=1))
        mat_pred = logits.argmax(dim=1).detach().cpu().numpy().astype(np.int16, copy=False)
        for local_idx in range(int(chunk_np.shape[0])):
            dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
            occ_np = chunk_np[local_idx]
            dense[occ_np] = mat_pred[local_idx][occ_np] + 1
            dense_samples.append(dense)
    return dense_samples


def load_layout_templates(
    factorized_dir: Path,
    split: str,
    factor: int,
    token_block: int,
    grid_size: int,
    fill: str,
    crop: str,
    footprint: str,
    height: str,
    count: int,
    seed: int,
    layout_mode: str = "basic",
    condition_mode: str = "structure",
    component: str = "target",
    largest_component: str = "target",
    bbox_fill: str = "target",
    hvoid: str = "target",
    target_metrics: dict[str, float] | None = None,
    target_weights: dict[str, float] | None = None,
    ranked_pool: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], int]:
    rows = list(read_jsonl(factorized_dir / "patch_manifest.jsonl"))
    locations = locate_rows(factorized_dir, rows)
    matches = [
        row
        for row in rows
        if row_matches(row, split, fill, crop, footprint, height, condition_mode, component, largest_component, bbox_fill, hvoid)
    ]
    if not matches:
        raise ValueError("no matching rows for requested layout template condition")
    rng = random.Random(seed)
    ranked_scores: dict[str, float] = {}
    if target_metrics:
        ranked = rank_template_rows(matches, target_metrics, target_weights or {})
        pool_size = int(ranked_pool) if int(ranked_pool) > 0 else max(count, min(len(ranked), count * 4))
        pool_size = max(1, min(len(ranked), pool_size))
        pool = [row for score, row in ranked[:pool_size]]
        ranked_scores = {str(row.get("patch_id")): float(score) for score, row in ranked[:pool_size]}
        chosen = list(pool)
        rng.shuffle(chosen)
        while len(chosen) < count:
            extra = list(pool)
            rng.shuffle(extra)
            chosen.extend(extra)
    else:
        chosen = list(matches)
        rng.shuffle(chosen)
        while len(chosen) < count:
            extra = list(matches)
            rng.shuffle(extra)
            chosen.extend(extra)
    chosen = chosen[:count]

    layouts = []
    ratios = []
    bitcount_hists = []
    template_rows = []
    cache: dict[str, Any] = {}
    try:
        for row in chosen:
            shard_rel, local_idx = locations[str(row["patch_id"])]
            arrays = cache.get(shard_rel)
            if arrays is None:
                arrays = np.load(factorized_dir / shard_rel, allow_pickle=False)
                cache[shard_rel] = arrays
            occ = unpack_bool_grid(arrays[factor_key(factor, local_idx)], (grid_size, grid_size, grid_size)).astype(bool, copy=False)
            layout = layout_ids_from_grid(occ, token_block, layout_mode)
            tokens = grid_to_block_tokens(occ, token_block)
            layouts.append(layout)
            ratios.append(float(np.count_nonzero(tokens) / max(1, tokens.size)))
            bitcount_hists.append(token_bitcount_histogram(tokens, 1 << (token_block**3), token_block**3))
            template_rows.append(
                {
                    "patch_id": row.get("patch_id"),
                    "title": row.get("title"),
                    "fill_ratio": row.get("fill_ratio"),
                    "non_air": row.get("non_air"),
                    "source_shape": row.get("source_shape"),
                    "shard": shard_rel,
                    "local_index": local_idx,
                    "template_token_nonzero_ratio": ratios[-1],
                    "template_metric_score": ranked_scores.get(str(row.get("patch_id"))),
                }
            )
    finally:
        for arrays in cache.values():
            close = getattr(arrays, "close", None)
            if close is not None:
                close()
    return (
        np.stack(layouts, axis=0).astype(np.int64, copy=False),
        np.asarray(ratios, dtype=np.float32),
        np.stack(bitcount_hists, axis=0).astype(np.float32, copy=False),
        template_rows,
        len(matches),
    )


def estimate_token_bitcount_histogram_from_data(
    factorized_dir: Path,
    split: str,
    factor: int,
    token_block: int,
    grid_size: int,
    fill: str,
    crop: str,
    footprint: str,
    height: str,
    limit: int,
    condition_mode: str = "structure",
    component: str = "target",
    largest_component: str = "target",
    bbox_fill: str = "target",
    hvoid: str = "target",
) -> tuple[np.ndarray, int]:
    rows = list(read_jsonl(factorized_dir / "patch_manifest.jsonl"))
    matches = [
        row
        for row in rows
        if row_matches(row, split, fill, crop, footprint, height, condition_mode, component, largest_component, bbox_fill, hvoid)
    ]
    if not matches:
        return np.zeros((token_block**3 + 1,), dtype=np.float32), 0
    if limit and int(limit) > 0:
        matches = matches[: int(limit)]
    locations = locate_rows(factorized_dir, rows)
    hists: list[np.ndarray] = []
    cache: dict[str, Any] = {}
    try:
        for row in matches:
            loc = locations.get(str(row.get("patch_id")))
            if loc is None:
                continue
            shard_rel, local_idx = loc
            arrays = cache.get(shard_rel)
            if arrays is None:
                arrays = np.load(factorized_dir / shard_rel, allow_pickle=False)
                cache[shard_rel] = arrays
            occ = unpack_bool_grid(arrays[factor_key(factor, local_idx)], (grid_size, grid_size, grid_size)).astype(bool, copy=False)
            tokens = grid_to_block_tokens(occ, token_block)
            hists.append(token_bitcount_histogram(tokens, 1 << (token_block**3), token_block**3))
    finally:
        for arrays in cache.values():
            close = getattr(arrays, "close", None)
            if close is not None:
                close()
    if not hists:
        return np.zeros((token_block**3 + 1,), dtype=np.float32), 0
    return np.mean(np.stack(hists, axis=0), axis=0).astype(np.float32, copy=False), len(hists)


@torch.no_grad()
def sample_pipeline(args: argparse.Namespace) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    factorized_summary = load_json(args.factorized_dir / "reports" / "summary.json")
    patch_size = int(factorized_summary["patch_size"])
    structure_only = bool(args.structure_only or args.material_checkpoint is None)
    if structure_only:
        colors_table = np.asarray([(255, 255, 255), (94, 92, 87)], dtype=np.uint8)
        vocab_entries: list[dict[str, Any]] = []
    else:
        colors_table, vocab_entries = vocab_colors_from_factorized(args.factorized_dir)

    prior, prior_args = load_layout_masked_token_prior(args.layout_masked_token_prior_checkpoint, device)
    factor = int(prior_args.get("factor", 2))
    token_block = int(prior_args.get("token_block", 2))
    grid_size = int(prior_args.get("grid_size", patch_size // factor))
    macro_size = int(prior_args.get("macro_size", grid_size // token_block))
    if patch_size // factor != grid_size:
        raise ValueError(f"prior grid_size={grid_size} does not match factor f{factor} for patch_size={patch_size}")
    condition_mode = str(prior_args.get("condition_mode", "none"))
    condition_sizes = [int(v) for v in prior_args.get("condition_sizes", [])]
    continuous_condition_size = int(prior_args.get("continuous_condition_size", 0) or 0)
    continuous_condition_names = [str(v) for v in prior_args.get("continuous_condition_names", [])]
    layout_mode = str(prior_args.get("layout_mode", "basic"))
    has_null_condition = bool(prior_args.get("null_condition", False))
    requested_count = int(args.count)
    candidate_count = max(requested_count, int(math.ceil(requested_count * max(1.0, float(args.candidate_multiplier)))))
    if int(args.candidate_count) > 0:
        candidate_count = max(requested_count, int(args.candidate_count))
    quality_target = parse_target_specs(args.quality_target)
    quality_weights = parse_weights(args.quality_weights)
    quality_constraints = parse_constraints(args.quality_constraint)
    quality_enabled = bool(candidate_count > requested_count and (quality_target or quality_constraints))
    template_target_metrics: dict[str, float] = {}
    if bool(args.layout_template_rank_by_target):
        template_target_metrics = dict(quality_target)
        if not template_target_metrics and continuous_condition_size:
            template_target_metrics = {
                "fill_ratio": float(args.continuous_fill_ratio),
                "component_count": float(args.continuous_component_count),
                "largest_component_ratio": float(args.continuous_largest_component_ratio),
                "bbox_fill_ratio": float(args.continuous_bbox_fill_ratio),
                "height_envelope_void_ratio": float(args.continuous_hvoid_ratio),
                "surface_ratio": float(args.continuous_surface_ratio),
                "interior_ratio": float(args.continuous_interior_ratio),
            }
    template_condition_mode = condition_mode if bool(args.layout_template_use_metrics) else "structure"
    estimate_condition_mode = condition_mode if bool(args.target_token_estimate_use_metrics) else "structure"
    layout_np, template_ratios_np, template_bitcount_hists_np, template_rows, condition_match_count = load_layout_templates(
        args.factorized_dir,
        args.layout_template_split,
        factor,
        token_block,
        grid_size,
        args.fill_bucket,
        args.crop_kind,
        args.footprint_bucket,
        args.height_bucket,
        candidate_count,
        args.seed,
        layout_mode,
        condition_mode=template_condition_mode,
        component=args.component_bucket,
        largest_component=args.largest_component_bucket,
        bbox_fill=args.bbox_fill_bucket,
        hvoid=args.hvoid_bucket,
        target_metrics=template_target_metrics,
        target_weights=quality_weights,
        ranked_pool=args.layout_template_ranked_pool,
    )
    layout = torch.from_numpy(layout_np).to(device=device, dtype=torch.long)

    condition = None
    uncond_condition = None
    if condition_sizes:
        ids = manual_condition_ids(
            condition_mode,
            args.fill_bucket,
            args.crop_kind,
            args.footprint_bucket,
            args.height_bucket,
            args.component_bucket,
            args.largest_component_bucket,
            args.bbox_fill_bucket,
            args.hvoid_bucket,
        )
        condition = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0).expand(candidate_count, -1)
        if float(args.guidance_scale) > 1.0:
            uncond_condition = null_condition_like(condition, condition_sizes, has_null_condition)

    condition_values = None
    uncond_condition_values = None
    manual_condition_values: list[float] = []
    if continuous_condition_size:
        manual_condition_values = manual_continuous_condition_values(
            condition_mode,
            fill_ratio=args.continuous_fill_ratio,
            component_count=args.continuous_component_count,
            largest_component_ratio=args.continuous_largest_component_ratio,
            bbox_fill_ratio=args.continuous_bbox_fill_ratio,
            hvoid_ratio=args.continuous_hvoid_ratio,
            surface_ratio=args.continuous_surface_ratio,
            interior_ratio=args.continuous_interior_ratio,
        )
        if len(manual_condition_values) != continuous_condition_size:
            raise ValueError(
                f"checkpoint expects {continuous_condition_size} continuous condition values, "
                f"got {len(manual_condition_values)} for condition_mode={condition_mode!r}"
            )
        condition_values = (
            torch.tensor(manual_condition_values, dtype=torch.float32, device=device)
            .unsqueeze(0)
            .expand(candidate_count, -1)
        )
        if float(args.guidance_scale) > 1.0:
            uncond_condition_values = torch.zeros_like(condition_values)

    refiner = load_refiner(args.refiner_f1, factor, 1, patch_size, device)
    surface_refiner = None
    if args.surface_refiner_f1:
        surface_refiner = load_refiner(args.surface_refiner_f1, factor, 1, patch_size, device)
    material = None
    material_args: dict[str, Any] = {}
    if not structure_only:
        vocab_size = int(factorized_summary["material_vocab_actual"])
        material, material_args = load_material_model(args.material_checkpoint, vocab_size, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sample_batch_size = int(args.sample_batch_size) if int(args.sample_batch_size) > 0 else candidate_count
    target_ratios = None
    target_ratio_source = "none"
    target_ratio_samples = 0
    if bool(args.target_token_nonzero_from_template):
        target_ratios = torch.from_numpy(template_ratios_np)
        target_ratio_source = "template"
        target_ratio_samples = int(len(template_ratios_np))
    elif bool(args.target_token_nonzero_from_data):
        estimated, estimate_count = estimate_token_nonzero_ratio_from_data(
            args.factorized_dir,
            args.target_token_estimate_split,
            factor,
            token_block,
            grid_size,
            args.fill_bucket,
            args.crop_kind,
            args.footprint_bucket,
            args.height_bucket,
            args.target_token_estimate_limit,
            condition_mode=estimate_condition_mode,
            component=args.component_bucket,
            largest_component=args.largest_component_bucket,
            bbox_fill=args.bbox_fill_bucket,
            hvoid=args.hvoid_bucket,
        )
        if estimated <= 0:
            raise ValueError("could not estimate target token nonzero ratio from data")
        target_ratios = torch.full((candidate_count,), float(estimated), dtype=torch.float32)
        target_ratio_source = "data"
        target_ratio_samples = int(estimate_count)
    elif float(args.target_token_nonzero_ratio) > 0:
        target_ratios = torch.full((candidate_count,), float(args.target_token_nonzero_ratio), dtype=torch.float32)
        target_ratio_source = "manual"

    target_bitcount_hists = None
    target_bitcount_source = "none"
    target_bitcount_samples = 0
    if bool(args.target_token_bitcount_from_template):
        target_bitcount_hists = torch.from_numpy(template_bitcount_hists_np)
        target_bitcount_source = "template"
        target_bitcount_samples = int(template_bitcount_hists_np.shape[0])
    elif bool(args.target_token_bitcount_from_data):
        estimated_hist, estimate_count = estimate_token_bitcount_histogram_from_data(
            args.factorized_dir,
            args.target_token_estimate_split,
            factor,
            token_block,
            grid_size,
            args.fill_bucket,
            args.crop_kind,
            args.footprint_bucket,
            args.height_bucket,
            args.target_token_estimate_limit,
            condition_mode=estimate_condition_mode,
            component=args.component_bucket,
            largest_component=args.largest_component_bucket,
            bbox_fill=args.bbox_fill_bucket,
            hvoid=args.hvoid_bucket,
        )
        if estimate_count <= 0:
            raise ValueError("could not estimate token bitcount histogram from data")
        target_bitcount_hists = torch.from_numpy(np.tile(estimated_hist[None, :], (candidate_count, 1)))
        target_bitcount_source = "data"
        target_bitcount_samples = int(estimate_count)
    if target_bitcount_hists is not None:
        target_ratios = None
        if target_ratio_source == "none":
            target_ratio_source = "bitcount"

    token_chunks = []
    for start_idx in range(0, candidate_count, sample_batch_size):
        chunk_count = min(sample_batch_size, candidate_count - start_idx)
        chunk_condition = condition[start_idx : start_idx + chunk_count] if condition is not None else None
        chunk_uncond = uncond_condition[start_idx : start_idx + chunk_count] if uncond_condition is not None else None
        chunk_condition_values = (
            condition_values[start_idx : start_idx + chunk_count] if condition_values is not None else None
        )
        chunk_uncond_values = (
            uncond_condition_values[start_idx : start_idx + chunk_count] if uncond_condition_values is not None else None
        )
        chunk_layout = layout[start_idx : start_idx + chunk_count]
        chunk_ratios = target_ratios[start_idx : start_idx + chunk_count] if target_ratios is not None else None
        chunk_bitcount_hists = (
            target_bitcount_hists[start_idx : start_idx + chunk_count] if target_bitcount_hists is not None else None
        )
        token_chunks.append(
            sample_tokens(
                prior,
                chunk_count,
                chunk_condition,
                chunk_layout,
                null_condition=chunk_uncond,
                condition_values=chunk_condition_values,
                null_condition_values=chunk_uncond_values,
                steps=args.sample_steps,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                keep_schedule=args.keep_schedule,
                seed_fraction=args.seed_fraction,
                target_token_nonzero_ratios=chunk_ratios,
                target_token_bitcount_histograms=chunk_bitcount_hists,
                guidance_scale=args.guidance_scale,
                enforce_layout=args.enforce_layout_envelope,
                macro_size=macro_size,
            ).detach().cpu()
        )
    tokens = torch.cat(token_chunks, dim=0) if token_chunks else torch.zeros((0, prior.seq_len), dtype=torch.long)
    token_np = tokens.detach().cpu().numpy().astype(np.int16, copy=False)
    sample_bitcount_hists_np = np.stack(
        [token_bitcount_histogram(row, prior.vocab_size, token_block**3) for row in token_np],
        axis=0,
    ).astype(np.float32, copy=False)
    coarse_np = np.stack([block_tokens_to_grid(row, grid_size, token_block) for row in token_np], axis=0)
    coarse_np, coarse_filter_rows = filter_coarse_components(
        coarse_np,
        args.coarse_component_filter,
        min_largest_ratio=args.coarse_min_largest_ratio,
    )

    from .sample_factorized_pipeline import decode_occupancy_logits

    occ_chunks = []
    refiner_coord_cache: dict[int, torch.Tensor] = {}
    for start_idx in range(0, candidate_count, sample_batch_size):
        end_idx = min(candidate_count, start_idx + sample_batch_size)
        coarse_occ = torch.from_numpy(coarse_np[start_idx:end_idx].astype(np.float32, copy=False)).to(device).unsqueeze(1)
        logits = refiner_logits(refiner, coarse_occ, refiner_coord_cache, device)
        x = decode_occupancy_logits(
            logits,
            float(args.threshold_f1),
            decode_mode=args.decode_mode_f1,
            budget_source=coarse_occ,
            topk_ratio=float(args.topk_ratio_f1),
            topk_alpha=float(args.topk_alpha),
            topk_beta=float(args.topk_beta),
            topk_count=int(args.topk_count),
            restrict_to_budget=args.restrict_to_budget,
        )
        occ_np = x[:, 0].detach().cpu().numpy().astype(bool)
        if surface_refiner is not None and args.surface_guidance_mode != "none":
            surface_logits = refiner_logits(surface_refiner, coarse_occ, refiner_coord_cache, device)
            surface_np = torch.sigmoid(surface_logits)[:, 0].detach().cpu().numpy() >= float(args.surface_threshold)
            guided = [
                apply_surface_guidance(occ_np[idx], surface_np[idx], args.surface_guidance_mode)
                for idx in range(int(occ_np.shape[0]))
            ]
            occ_np = np.stack(guided, axis=0).astype(bool, copy=False)
        occ_chunks.append(occ_np)

    occ_batch = np.concatenate(occ_chunks, axis=0) if occ_chunks else np.zeros((0, patch_size, patch_size, patch_size), dtype=bool)
    postprocess_enabled = (
        int(args.post_keep_components) > 0
        or int(args.post_min_component_voxels) > 0
        or float(args.post_min_component_ratio) > 0.0
        or int(args.post_fill_voids) > 0
        or int(args.post_close_iters) > 0
    )
    if postprocess_enabled:
        occ_batch = np.stack(
            [
                postprocess_occupancy_mask(
                    row,
                    keep_components_count=int(args.post_keep_components),
                    min_component_voxels=int(args.post_min_component_voxels),
                    min_component_ratio=float(args.post_min_component_ratio),
                    fill_voids_voxels=int(args.post_fill_voids),
                    close_iters=int(args.post_close_iters),
                )
                for row in occ_batch
            ],
            axis=0,
        ).astype(bool, copy=False)
    candidate_rows = []
    candidate_dense_samples = materialize_occupancy_batch(
        occ_batch,
        material,
        material_args,
        patch_size,
        device,
        args.material_batch_size,
    )
    for idx in range(candidate_count):
        occ_np = occ_batch[idx]
        dense = candidate_dense_samples[idx]
        metrics = connected_component_metrics(occ_np)
        struct = structure_metrics(occ_np)
        row = {
            "sample_index": idx,
            "candidate_index": idx,
            "coarse_fill_ratio": float(coarse_np[idx].mean()),
            "fill_ratio": float(occ_np.mean()),
            "non_air": int(occ_np.sum()),
            "material_unique": int(len(np.unique(dense[occ_np]))) if bool(occ_np.any()) else 0,
            "template": template_rows[idx],
            "token_bitcount_histogram": [float(v) for v in sample_bitcount_hists_np[idx].tolist()],
            "template_token_bitcount_histogram": [float(v) for v in template_bitcount_hists_np[idx].tolist()],
            **metrics,
            **struct,
        }
        if coarse_filter_rows:
            row.update(coarse_filter_rows[idx])
        candidate_rows.append(row)

    quality_rerank: dict[str, Any] = {
        "enabled": quality_enabled,
        "requested_count": requested_count,
        "candidate_count": candidate_count,
        "candidate_multiplier": float(args.candidate_multiplier),
        "target": quality_target,
        "weights": quality_weights,
        "constraints": {key: [lo, hi] for key, (lo, hi) in quality_constraints.items()},
        "constraint_weight": float(args.quality_constraint_weight),
    }
    if quality_enabled:
        ranked = []
        for idx, row in enumerate(candidate_rows):
            total, raw_score, penalty, ok, failures, _parts = quality_rank_row(
                row,
                quality_target,
                quality_weights,
                quality_constraints,
                float(args.quality_constraint_weight),
            )
            row["quality_score"] = total
            row["quality_raw_score"] = raw_score
            row["quality_constraint_penalty"] = penalty
            row["quality_constraints_ok"] = bool(ok)
            ranked.append((total, raw_score, penalty, idx, failures))
        ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        selected_indices = [idx for _total, _raw_score, _penalty, idx, _failures in ranked[:requested_count]]
        quality_rerank.update(
            {
                "selected_candidate_indices": selected_indices,
                "top_candidates": [
                    {
                        "candidate_index": int(idx),
                        "quality_score": float(total),
                        "quality_raw_score": float(raw_score),
                        "quality_constraint_penalty": float(penalty),
                        "constraint_failures": failures,
                    }
                    for total, raw_score, penalty, idx, failures in ranked[: min(16, len(ranked))]
                ],
            }
        )
    else:
        selected_indices = list(range(min(requested_count, candidate_count)))
        quality_rerank["selected_candidate_indices"] = selected_indices

    dense_samples = []
    rows = []
    for out_idx, candidate_idx in enumerate(selected_indices):
        dense = candidate_dense_samples[candidate_idx]
        row = dict(candidate_rows[candidate_idx])
        row["sample_index"] = out_idx
        row["source_candidate_index"] = int(candidate_idx)
        dense_samples.append(dense)
        rows.append(row)

    dense_arr = np.stack(dense_samples, axis=0) if dense_samples else np.zeros((0, patch_size, patch_size, patch_size), dtype=np.int16)
    selected_token_np = token_np[selected_indices] if len(selected_indices) else token_np[:0]
    selected_coarse_np = coarse_np[selected_indices] if len(selected_indices) else coarse_np[:0]
    selected_layout_np = layout_np[selected_indices] if len(selected_indices) else layout_np[:0]
    selected_template_ratios_np = template_ratios_np[selected_indices] if len(selected_indices) else template_ratios_np[:0]
    selected_sample_bitcount_hists_np = sample_bitcount_hists_np[selected_indices] if len(selected_indices) else sample_bitcount_hists_np[:0]
    selected_template_bitcount_hists_np = (
        template_bitcount_hists_np[selected_indices] if len(selected_indices) else template_bitcount_hists_np[:0]
    )
    if target_bitcount_hists is not None and len(selected_indices):
        selected_target_bitcount_hists_np = target_bitcount_hists.detach().cpu().numpy()[selected_indices]
    else:
        selected_target_bitcount_hists_np = None
    if target_ratio_source == "template":
        target_token_nonzero_ratio_value = float(np.mean(selected_template_ratios_np)) if len(selected_template_ratios_np) else 0.0
    elif target_ratios is not None:
        target_token_nonzero_ratio_value = float(target_ratios[0].item())
    else:
        target_token_nonzero_ratio_value = 0.0
    selected_arrays = {
        f"coarse_f{factor}": selected_coarse_np.astype(np.uint8),
        "tokens": selected_token_np,
        "layout": selected_layout_np.astype(np.int16, copy=False),
        "template_token_nonzero_ratios": selected_template_ratios_np,
        "token_bitcount_histograms": selected_sample_bitcount_hists_np,
        "template_token_bitcount_histograms": selected_template_bitcount_hists_np.astype(np.float32, copy=False),
    }
    write_sample_set(
        args.output_dir,
        dense_samples,
        rows,
        colors_table,
        args.panel,
        args.max_points,
        args.thumb_width,
        args.seed,
        arrays=selected_arrays,
    )
    if bool(args.save_candidates):
        candidate_arrays = {
            f"coarse_f{factor}": coarse_np.astype(np.uint8),
            "tokens": token_np,
            "layout": layout_np.astype(np.int16, copy=False),
            "template_token_nonzero_ratios": template_ratios_np,
            "token_bitcount_histograms": sample_bitcount_hists_np,
            "template_token_bitcount_histograms": template_bitcount_hists_np.astype(np.float32, copy=False),
        }
        write_sample_set(
            args.output_dir / "candidates",
            candidate_dense_samples,
            candidate_rows,
            colors_table,
            args.panel,
            args.max_points,
            args.thumb_width,
            args.seed,
            preview_count=args.candidate_preview_count,
            arrays=candidate_arrays,
        )
        candidate_summary = {
            "variant": "candidates",
            "count": candidate_count,
            "source_output_dir": str(args.output_dir),
            "samples": candidate_rows,
            "average": average_numeric(candidate_rows),
        }
        (args.output_dir / "candidates" / "summary.json").write_text(
            json.dumps(candidate_summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    report = {
        "count": requested_count,
        "candidate_count": candidate_count,
        "device": str(device),
        "patch_size": patch_size,
        "coarse_factor": factor,
        "grid_size": grid_size,
        "token_block": token_block,
        "macro_size": macro_size,
        "seq_len": prior.seq_len,
        "vocab_size": prior.vocab_size,
        "condition_mode": condition_mode,
        "layout_mode": layout_mode,
        "condition": {
            "fill_bucket": args.fill_bucket,
            "crop_kind": args.crop_kind,
            "footprint_bucket": args.footprint_bucket,
            "height_bucket": args.height_bucket,
            "component_bucket": args.component_bucket,
            "largest_component_bucket": args.largest_component_bucket,
            "bbox_fill_bucket": args.bbox_fill_bucket,
            "hvoid_bucket": args.hvoid_bucket,
            "matching_rows": condition_match_count,
            "matching_split": args.layout_template_split,
            "template_condition_mode": template_condition_mode,
            "layout_template_use_metrics": bool(args.layout_template_use_metrics),
            "target_token_estimate_condition_mode": estimate_condition_mode,
            "target_token_estimate_use_metrics": bool(args.target_token_estimate_use_metrics),
            "layout_template_rank_by_target": bool(args.layout_template_rank_by_target),
            "layout_template_ranked_pool": int(args.layout_template_ranked_pool),
            "layout_template_rank_target": {key: float(value) for key, value in template_target_metrics.items()},
            "continuous_condition_names": continuous_condition_names,
            "continuous_condition_values": [float(v) for v in manual_condition_values],
            "continuous_targets": {
                "fill_ratio": args.continuous_fill_ratio,
                "component_count": args.continuous_component_count,
                "largest_component_ratio": args.continuous_largest_component_ratio,
                "bbox_fill_ratio": args.continuous_bbox_fill_ratio,
                "height_envelope_void_ratio": args.continuous_hvoid_ratio,
                "surface_ratio": args.continuous_surface_ratio,
                "interior_ratio": args.continuous_interior_ratio,
            },
        },
        "sampling": {
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "sample_steps": args.sample_steps,
            "sample_batch_size": sample_batch_size,
            "keep_schedule": args.keep_schedule,
            "seed_fraction": args.seed_fraction,
            "target_token_nonzero_ratio_source": target_ratio_source,
            "target_token_nonzero_ratio_samples": target_ratio_samples,
            "target_token_nonzero_ratio": target_token_nonzero_ratio_value,
            "target_token_bitcount_histogram_source": target_bitcount_source,
            "target_token_bitcount_histogram_samples": target_bitcount_samples,
            "target_token_bitcount_histogram": (
                [float(v) for v in selected_target_bitcount_hists_np.mean(axis=0).tolist()]
                if selected_target_bitcount_hists_np is not None
                else []
            ),
            "enforce_layout_envelope": bool(args.enforce_layout_envelope),
            "coarse_component_filter": args.coarse_component_filter,
            "coarse_min_largest_ratio": args.coarse_min_largest_ratio,
            "guidance_scale": args.guidance_scale,
            "guidance_enabled": bool(float(args.guidance_scale) > 1.0),
            "checkpoint_has_null_condition": has_null_condition,
            "save_candidates": bool(args.save_candidates),
            "candidate_preview_count": int(args.candidate_preview_count),
            "seed": args.seed,
        },
        "decode": {
            "mode_f1": args.decode_mode_f1,
            "threshold_f1": args.threshold_f1,
            "topk_ratio_f1": args.topk_ratio_f1,
            "topk_alpha": args.topk_alpha,
            "topk_beta": args.topk_beta,
            "topk_count": args.topk_count,
            "restrict_to_budget": args.restrict_to_budget,
            "surface_refiner_f1": str(args.surface_refiner_f1) if args.surface_refiner_f1 else None,
            "surface_guidance_mode": args.surface_guidance_mode,
            "surface_threshold": args.surface_threshold,
        },
        "postprocess": {
            "enabled": bool(postprocess_enabled),
            "keep_components": int(args.post_keep_components),
            "min_component_voxels": int(args.post_min_component_voxels),
            "min_component_ratio": float(args.post_min_component_ratio),
            "fill_voids": int(args.post_fill_voids),
            "close_iters": int(args.post_close_iters),
        },
        "quality_rerank": quality_rerank,
        "dense_encoding": "0=air; 1=occupied structure placeholder"
        if structure_only
        else "0=air; positive value = material_vocab_id + 1",
        "checkpoints": {
            "layout_masked_token_prior": str(args.layout_masked_token_prior_checkpoint),
            "refiner_f1": str(args.refiner_f1),
            "surface_refiner_f1": str(args.surface_refiner_f1) if args.surface_refiner_f1 else None,
            "material": str(args.material_checkpoint) if args.material_checkpoint else None,
        },
        "structure_only": structure_only,
        "material": {
            "enabled": not structure_only,
            "batch_size": int(args.material_batch_size),
            "surface_channel": bool(material_args.get("surface_channel", False)) if material_args else False,
            "coord_channels": not bool(material_args.get("no_coord_channels", False)) if material_args else False,
        },
        "vocab_entries": vocab_entries,
        "samples": rows,
        "average": average_numeric(rows),
        "candidate_average": average_numeric(candidate_rows),
        "avg_coarse_fill_ratio": float(np.mean([row["coarse_fill_ratio"] for row in rows])) if rows else 0.0,
        "avg_fill_ratio": float(np.mean([row["fill_ratio"] for row in rows])) if rows else 0.0,
        "avg_largest_component_ratio": float(np.mean([row["largest_component_ratio"] for row in rows])) if rows else 0.0,
        "avg_component_count": float(np.mean([row["component_count"] for row in rows])) if rows else 0.0,
        "avg_surface_ratio": float(np.mean([row["surface_ratio"] for row in rows])) if rows else 0.0,
        "avg_interior_ratio": float(np.mean([row["interior_ratio"] for row in rows])) if rows else 0.0,
        "avg_height_envelope_void_ratio": float(np.mean([row["height_envelope_void_ratio"] for row in rows])) if rows else 0.0,
        "avg_bbox_fill_ratio": float(np.mean([row["bbox_fill_ratio"] for row in rows])) if rows else 0.0,
        "avg_token_bitcount_histogram": [float(v) for v in selected_sample_bitcount_hists_np.mean(axis=0).tolist()] if rows else [],
        "avg_template_token_bitcount_histogram": [float(v) for v in selected_template_bitcount_hists_np.mean(axis=0).tolist()] if rows else [],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "count": requested_count, "candidate_count": candidate_count, "avg_fill_ratio": report["avg_fill_ratio"]}, ensure_ascii=False, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample a layout-conditioned masked-token prior through the f2->f1 decoder.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--layout-masked-token-prior-checkpoint", type=Path, required=True)
    parser.add_argument("--refiner-f1", type=Path, required=True)
    parser.add_argument("--surface-refiner-f1", type=Path)
    parser.add_argument("--material-checkpoint", type=Path)
    parser.add_argument("--structure-only", action="store_true")
    parser.add_argument("--material-batch-size", type=int, default=1)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--candidate-multiplier", type=float, default=1.0)
    parser.add_argument("--candidate-count", type=int, default=0)
    parser.add_argument("--save-candidates", action="store_true")
    parser.add_argument("--candidate-preview-count", type=int, default=16)
    parser.add_argument("--quality-target", action="append", default=[])
    parser.add_argument("--quality-weights", type=str, default="")
    parser.add_argument("--quality-constraint", action="append", default=[])
    parser.add_argument("--quality-constraint-weight", type=float, default=25.0)
    parser.add_argument("--sample-steps", type=int, default=24)
    parser.add_argument("--sample-batch-size", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=80)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--keep-schedule", choices=("cosine", "linear"), default="cosine")
    parser.add_argument("--seed-fraction", type=float, default=0.0)
    parser.add_argument("--target-token-nonzero-ratio", type=float, default=0.0)
    parser.add_argument("--target-token-nonzero-from-data", action="store_true")
    parser.add_argument("--target-token-nonzero-from-template", action="store_true")
    parser.add_argument("--target-token-bitcount-from-data", action="store_true")
    parser.add_argument("--target-token-bitcount-from-template", action="store_true")
    parser.add_argument("--target-token-estimate-split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--target-token-estimate-limit", type=int, default=512)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--enforce-layout-envelope", action="store_true")
    parser.add_argument("--coarse-component-filter", choices=("none", "largest", "largest-if-fragmented"), default="none")
    parser.add_argument("--coarse-min-largest-ratio", type=float, default=0.5)
    parser.add_argument("--layout-template-split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--layout-template-use-metrics", action="store_true")
    parser.add_argument("--layout-template-rank-by-target", action="store_true")
    parser.add_argument("--layout-template-ranked-pool", type=int, default=0)
    parser.add_argument("--fill-bucket", choices=FILL_BUCKET_ORDER, default="5_10pct")
    parser.add_argument("--crop-kind", choices=CROP_KIND_ORDER, default="whole_padded")
    parser.add_argument("--footprint-bucket", choices=FOOTPRINT_BUCKET_ORDER, default="medium")
    parser.add_argument("--height-bucket", choices=HEIGHT_BUCKET_ORDER, default="mid")
    parser.add_argument("--component-bucket", choices=COMPONENT_BUCKET_ORDER, default="target")
    parser.add_argument("--largest-component-bucket", choices=LARGEST_COMPONENT_BUCKET_ORDER, default="target")
    parser.add_argument("--bbox-fill-bucket", choices=BBOX_FILL_BUCKET_ORDER, default="target")
    parser.add_argument("--hvoid-bucket", choices=HVOID_BUCKET_ORDER, default="target")
    parser.add_argument("--continuous-fill-ratio", type=float, default=0.035)
    parser.add_argument("--continuous-component-count", type=float, default=8.0)
    parser.add_argument("--continuous-largest-component-ratio", type=float, default=0.99)
    parser.add_argument("--continuous-bbox-fill-ratio", type=float, default=0.24)
    parser.add_argument("--continuous-hvoid-ratio", type=float, default=0.52)
    parser.add_argument("--continuous-surface-ratio", type=float, default=0.85)
    parser.add_argument("--continuous-interior-ratio", type=float, default=0.15)
    parser.add_argument("--target-token-estimate-use-metrics", action="store_true")
    parser.add_argument("--threshold-f1", type=float, default=0.5)
    parser.add_argument("--decode-mode-f1", choices=("threshold", "topk-ratio", "topk-linear", "topk-count"), default="threshold")
    parser.add_argument("--topk-ratio-f1", type=float, default=16.64)
    parser.add_argument("--topk-alpha", type=float, default=16.64)
    parser.add_argument("--topk-beta", type=float, default=0.0)
    parser.add_argument("--topk-count", type=int, default=0)
    parser.add_argument("--restrict-to-budget", action="store_true")
    parser.add_argument("--surface-guidance-mode", choices=("none", "surface-only", "geom-or-surface", "geom-and-surface"), default="none")
    parser.add_argument("--surface-threshold", type=float, default=0.65)
    parser.add_argument("--post-keep-components", type=int, default=0, help="Keep at most this many largest final occupancy components; 0 disables.")
    parser.add_argument("--post-min-component-voxels", type=int, default=0, help="Drop final occupancy components smaller than this many voxels.")
    parser.add_argument("--post-min-component-ratio", type=float, default=0.0, help="Drop final occupancy components below this occupancy fraction.")
    parser.add_argument("--post-fill-voids", type=int, default=0, help="Fill enclosed height-envelope void components up to this size.")
    parser.add_argument("--post-close-iters", type=int, default=0, help="Apply conservative axis closing iterations inside the height envelope.")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--panel", type=int, default=220)
    parser.add_argument("--thumb-width", type=int, default=360)
    parser.add_argument("--max-points", type=int, default=120_000)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    return sample_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
