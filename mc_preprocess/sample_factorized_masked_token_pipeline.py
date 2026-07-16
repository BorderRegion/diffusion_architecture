from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .calibrate_decode_variants import (
    check_constraints,
    metric_scale,
    parse_constraints,
    parse_target_specs,
    parse_weights,
    score_row,
)
from .preview_recon import make_contact_sheet
from .sample_factorized_pipeline import (
    connected_component_metrics,
    load_json,
    load_refiner,
    refiner_logits,
    render_sample,
)
from .sample_factorized_token_transformer_pipeline import filter_logits
from .structure_metrics import average_numeric, structure_metrics
from .train_factorized_masked_token_prior import FactorizedMaskedTokenTransformerPrior
from .train_factorized_token_transformer_prior import (
    BBOX_FILL_BUCKET_ORDER,
    COMPONENT_BUCKET_ORDER,
    FILL_BUCKET_ORDER,
    FOOTPRINT_BUCKET_ORDER,
    HEIGHT_BUCKET_ORDER,
    HVOID_BUCKET_ORDER,
    LARGEST_COMPONENT_BUCKET_ORDER,
    CROP_KIND_ORDER,
    grid_to_block_tokens,
    manual_condition_ids,
    row_matches_condition_buckets,
)
from .train_factorized_occupancy import factor_key, read_jsonl, unpack_bool_grid


FILL_BUCKET_RANGES: dict[str, tuple[float, float]] = {
    "lt_0.5pct": (0.0, 0.005),
    "0.5_2pct": (0.005, 0.02),
    "2_5pct": (0.02, 0.05),
    "5_10pct": (0.05, 0.10),
    "10_20pct": (0.10, 0.20),
    "20_50pct": (0.20, 0.50),
    "ge_50pct": (0.50, 0.75),
}


def constraint_penalty(row: dict[str, Any], constraints: dict[str, tuple[float | None, float | None]]) -> float:
    total = 0.0
    for metric, (lo, hi) in constraints.items():
        if metric not in row:
            total += 1.0
            continue
        value = float(row[metric])
        if lo is not None and value < float(lo):
            total += (float(lo) - value) / metric_scale(metric, float(lo))
        if hi is not None and value > float(hi):
            total += (value - float(hi)) / metric_scale(metric, float(hi))
    return float(total)


def quality_rank_row(
    row: dict[str, Any],
    target: dict[str, float],
    weights: dict[str, float],
    constraints: dict[str, tuple[float | None, float | None]],
    constraint_weight: float,
) -> tuple[float, float, float, bool, dict[str, Any], dict[str, Any]]:
    raw_score, parts = score_row(row, target, weights)
    penalty = constraint_penalty(row, constraints)
    ok, failures = check_constraints(row, constraints)
    total = float(raw_score + max(0.0, float(constraint_weight)) * penalty)
    return total, float(raw_score), penalty, ok, failures, parts


def load_model_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("checkpoint args must be a dict")
    return args


def load_masked_token_prior(path: Path, device: torch.device) -> tuple[FactorizedMaskedTokenTransformerPrior, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = load_model_args(checkpoint)
    config_path = path.parent / "config.json"
    config = load_json(config_path) if config_path.exists() else {}
    vocab_size = int(config.get("vocab_size") or args.get("vocab_size") or (1 << (int(args.get("token_block", 2)) ** 3)))
    seq_len = int(config.get("seq_len") or args.get("seq_len") or 4096)
    condition_sizes = [int(v) for v in (config.get("condition_sizes") or [])]
    null_condition = bool(config.get("null_condition") or args.get("condition_dropout", 0.0))
    model = FactorizedMaskedTokenTransformerPrior(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=int(args.get("d_model", config.get("d_model", 192))),
        layers=int(args.get("layers", config.get("layers", 4))),
        heads=int(args.get("heads", config.get("heads", 6))),
        dropout=float(args.get("dropout", config.get("dropout", 0.1))),
        ff_mult=int(args.get("ff_mult", config.get("ff_mult", 4))),
        condition_sizes=condition_sizes,
        null_condition=null_condition,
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


def fill_bucket_midpoint(name: str) -> float:
    lo, hi = FILL_BUCKET_RANGES.get(str(name), (0.02, 0.05))
    return (float(lo) + float(hi)) * 0.5


def estimate_token_nonzero_ratio_from_data(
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
) -> tuple[float, int]:
    rows = [row for row in read_jsonl(factorized_dir / "patch_manifest.jsonl") if str(row.get("split")) == split]
    matched: list[dict[str, Any]] = []
    for row in rows:
        if row_matches_condition_buckets(row, condition_mode, fill, crop, footprint, height, component, largest_component, bbox_fill, hvoid):
            matched.append(row)
    if not matched:
        return 0.0, 0
    if limit and int(limit) > 0:
        matched = matched[: int(limit)]

    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in read_jsonl(factorized_dir / "patch_manifest.jsonl"):
        by_split.setdefault(str(row.get("split")), []).append(row)
    locations: dict[str, tuple[str, int]] = {}
    for shard in read_jsonl(factorized_dir / "shard_manifest.jsonl"):
        shard_split = str(shard["split"])
        subset = by_split[shard_split][int(shard["start"]) : int(shard["end"])]
        for local_idx, row in enumerate(subset):
            locations[str(row["patch_id"])] = (str(shard["shard"]), local_idx)

    ratios: list[float] = []
    cache: dict[str, Any] = {}
    try:
        for row in matched:
            loc = locations.get(str(row["patch_id"]))
            if loc is None:
                continue
            shard_rel, local_idx = loc
            arrays = cache.get(shard_rel)
            if arrays is None:
                arrays = np.load(factorized_dir / shard_rel, allow_pickle=False)
                cache[shard_rel] = arrays
            occ = unpack_bool_grid(arrays[factor_key(factor, local_idx)], (grid_size, grid_size, grid_size)).astype(bool, copy=False)
            tokens = grid_to_block_tokens(occ, token_block)
            ratios.append(float(np.count_nonzero(tokens) / max(1, tokens.size)))
    finally:
        for arrays in cache.values():
            close = getattr(arrays, "close", None)
            if close is not None:
                close()
    if not ratios:
        return 0.0, 0
    return float(np.mean(ratios)), len(ratios)


def condition_matches(
    row: dict[str, Any],
    condition_mode: str,
    fill: str,
    crop: str,
    footprint: str,
    height: str,
    component: str = "target",
    largest_component: str = "target",
    bbox_fill: str = "target",
    hvoid: str = "target",
) -> bool:
    return row_matches_condition_buckets(row, condition_mode, fill, crop, footprint, height, component, largest_component, bbox_fill, hvoid)


def count_matching_condition_rows(
    factorized_dir: Path,
    split: str,
    condition_mode: str,
    fill: str,
    crop: str,
    footprint: str,
    height: str,
    component: str = "target",
    largest_component: str = "target",
    bbox_fill: str = "target",
    hvoid: str = "target",
) -> int:
    rows = read_jsonl(factorized_dir / "patch_manifest.jsonl")
    return sum(
        1
        for row in rows
        if str(row.get("split")) == split
        and condition_matches(row, condition_mode, fill, crop, footprint, height, component, largest_component, bbox_fill, hvoid)
    )


def null_condition_like(condition: torch.Tensor | None, condition_sizes: list[int], enabled: bool) -> torch.Tensor | None:
    if condition is None:
        return None
    if not enabled:
        raise ValueError("classifier-free guidance requires a checkpoint trained with --condition-dropout")
    null_ids = torch.tensor(condition_sizes, dtype=condition.dtype, device=condition.device)
    return null_ids.unsqueeze(0).expand(condition.shape[0], -1)


def guided_model_logits(
    model: FactorizedMaskedTokenTransformerPrior,
    tokens: torch.Tensor,
    condition: torch.Tensor | None,
    guidance_scale: float,
    null_condition: torch.Tensor | None,
) -> torch.Tensor:
    if float(guidance_scale) <= 1.0 or condition is None:
        return model(tokens, condition)
    if null_condition is None:
        raise ValueError("null condition tensor is required when guidance_scale > 1")
    cond_logits = model(tokens, condition)
    uncond_logits = model(tokens, null_condition)
    return uncond_logits + (cond_logits - uncond_logits) * float(guidance_scale)


def enforce_token_occupancy_budget(
    tokens: torch.Tensor,
    logits: torch.Tensor,
    model: FactorizedMaskedTokenTransformerPrior,
    target_ratio: float,
) -> torch.Tensor:
    target_ratio = max(0.0, min(1.0, float(target_ratio)))
    if target_ratio <= 0.0:
        return torch.zeros_like(tokens)
    seq_len = int(tokens.shape[1])
    target_nonzero = int(round(seq_len * target_ratio))
    if target_nonzero <= 0:
        return torch.zeros_like(tokens)
    if target_nonzero >= seq_len:
        return torch.where(tokens.eq(0), logits[..., 1:].argmax(dim=-1) + 1, tokens)

    probs = torch.softmax(logits, dim=-1)
    nonzero_prob = probs[..., 1:].sum(dim=-1)
    adjusted = tokens.clone()
    for idx in range(int(tokens.shape[0])):
        row = adjusted[idx]
        current = int(row.ne(0).sum().item())
        if current > target_nonzero:
            nz = torch.nonzero(row.ne(0), as_tuple=False).flatten()
            if int(nz.numel()) > target_nonzero:
                keep = torch.topk(nonzero_prob[idx, nz], k=target_nonzero, dim=0).indices
                keep_pos = nz[keep]
                new_row = torch.zeros_like(row)
                new_row[keep_pos] = row[keep_pos]
                adjusted[idx] = new_row
        elif current < target_nonzero:
            need = target_nonzero - current
            zero = torch.nonzero(row.eq(0), as_tuple=False).flatten()
            if int(zero.numel()) > 0 and need > 0:
                add_count = min(need, int(zero.numel()))
                add_pos = zero[torch.topk(nonzero_prob[idx, zero], k=add_count, dim=0).indices]
                adjusted[idx, add_pos] = logits[idx, add_pos, 1:].argmax(dim=-1) + 1
    return adjusted


def largest_component_mask(mask: np.ndarray) -> tuple[np.ndarray, int, int]:
    if not bool(mask.any()):
        return np.zeros_like(mask, dtype=bool), 0, 0
    visited = np.zeros(mask.shape, dtype=bool)
    starts = np.argwhere(mask)
    best_coords: list[tuple[int, int, int]] = []
    components = 0
    for start in starts:
        sx, sy, sz = (int(start[0]), int(start[1]), int(start[2]))
        if visited[sx, sy, sz]:
            continue
        components += 1
        coords: list[tuple[int, int, int]] = []
        queue: deque[tuple[int, int, int]] = deque([(sx, sy, sz)])
        visited[sx, sy, sz] = True
        while queue:
            x, y, z = queue.popleft()
            coords.append((x, y, z))
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nx, ny, nz = x + dx, y + dy, z + dz
                if (
                    0 <= nx < mask.shape[0]
                    and 0 <= ny < mask.shape[1]
                    and 0 <= nz < mask.shape[2]
                    and bool(mask[nx, ny, nz])
                    and not visited[nx, ny, nz]
                ):
                    visited[nx, ny, nz] = True
                    queue.append((nx, ny, nz))
        if len(coords) > len(best_coords):
            best_coords = coords
    out = np.zeros_like(mask, dtype=bool)
    for x, y, z in best_coords:
        out[x, y, z] = True
    return out, len(best_coords), components


def filter_coarse_components(
    coarse_np: np.ndarray,
    mode: str,
    min_largest_ratio: float = 0.0,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    if mode == "none":
        return coarse_np, []
    out = coarse_np.astype(bool, copy=True)
    rows: list[dict[str, float]] = []
    for idx in range(int(out.shape[0])):
        original = out[idx]
        original_count = int(original.sum())
        largest, largest_count, components = largest_component_mask(original)
        largest_ratio = largest_count / float(max(1, original_count))
        apply_filter = mode == "largest" or (mode == "largest-if-fragmented" and largest_ratio < float(min_largest_ratio))
        if apply_filter:
            out[idx] = largest
        rows.append(
            {
                "coarse_component_count_before": float(components),
                "coarse_largest_before": float(largest_count),
                "coarse_largest_ratio_before": float(largest_ratio),
                "coarse_nonzero_before": float(original_count),
                "coarse_nonzero_after": float(out[idx].sum()),
                "coarse_component_filter_applied": float(bool(apply_filter)),
            }
        )
    return out, rows


@torch.no_grad()
def sample_tokens(
    model: FactorizedMaskedTokenTransformerPrior,
    count: int,
    condition: torch.Tensor | None,
    null_condition: torch.Tensor | None = None,
    steps: int = 24,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
    keep_schedule: str = "cosine",
    seed_fraction: float = 0.0,
    target_token_nonzero_ratio: float = 0.0,
    guidance_scale: float = 1.0,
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
        logits = guided_model_logits(model, tokens, condition, guidance_scale, null_condition) / temp
        logits = filter_logits(logits, top_k=top_k, top_p=top_p)
        probs = torch.softmax(logits, dim=-1)
        sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), num_samples=1).view(count, seq_len)
        sampled_conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        top_conf, top_pos = torch.topk(sampled_conf, k=seed_count, dim=1)
        tokens.scatter_(1, top_pos, sampled.gather(1, top_pos))
        confidence.scatter_(1, top_pos, top_conf)
        fixed.scatter_(1, top_pos, torch.ones_like(top_pos, dtype=torch.bool))

    for step in range(steps):
        logits = guided_model_logits(model, tokens, condition, guidance_scale, null_condition) / temp
        logits = filter_logits(logits, top_k=top_k, top_p=top_p)
        probs = torch.softmax(logits, dim=-1)
        sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), num_samples=1).view(count, seq_len)
        sampled_conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

        update_mask = ~fixed
        tokens = torch.where(update_mask, sampled, tokens)
        confidence = torch.where(update_mask, sampled_conf, confidence)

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

    logits = guided_model_logits(model, tokens, condition, guidance_scale, null_condition) / temp
    filtered_logits = filter_logits(logits, top_k=top_k, top_p=top_p)
    if bool(tokens.eq(model.mask_token).any()):
        probs = torch.softmax(filtered_logits, dim=-1)
        sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), num_samples=1).view(count, seq_len)
        tokens = torch.where(tokens.eq(model.mask_token), sampled, tokens)
    tokens = tokens.clamp_min(0).clamp_max(model.vocab_size - 1)
    if float(target_token_nonzero_ratio) > 0:
        tokens = enforce_token_occupancy_budget(tokens, logits, model, float(target_token_nonzero_ratio))
    return tokens


@torch.no_grad()
def sample_pipeline(args: argparse.Namespace) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    factorized_summary = load_json(args.factorized_dir / "reports" / "summary.json")
    patch_size = int(factorized_summary["patch_size"])
    colors_table = np.asarray([(255, 255, 255), (94, 92, 87)], dtype=np.uint8)

    prior, prior_args = load_masked_token_prior(args.masked_token_prior_checkpoint, device)
    factor = int(prior_args.get("factor", 2))
    token_block = int(prior_args.get("token_block", 2))
    grid_size = int(prior_args.get("grid_size", patch_size // factor))
    if patch_size // factor != grid_size:
        raise ValueError(f"prior grid_size={grid_size} does not match factor f{factor} for patch_size={patch_size}")
    condition_mode = str(prior_args.get("condition_mode", "none"))
    condition_sizes = [int(v) for v in prior_args.get("condition_sizes", [])]
    has_null_condition = bool(prior_args.get("null_condition", False))
    condition = None
    uncond_condition = None
    condition_match_count = 0
    requested_count = int(args.count)
    candidate_count = max(requested_count, int(math.ceil(requested_count * max(1.0, float(args.candidate_multiplier)))))
    if int(args.candidate_count) > 0:
        candidate_count = max(requested_count, int(args.candidate_count))
    quality_target = parse_target_specs(args.quality_target)
    quality_weights = parse_weights(args.quality_weights)
    quality_constraints = parse_constraints(args.quality_constraint)
    quality_enabled = bool(candidate_count > requested_count and (quality_target or quality_constraints))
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
        condition_match_count = count_matching_condition_rows(
            args.factorized_dir,
            args.target_token_estimate_split,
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
        if condition_match_count <= 0 and not args.allow_unseen_condition:
            raise ValueError(
                "requested sampling condition has no matching rows in "
                f"{args.target_token_estimate_split}: condition_mode={condition_mode!r}, "
                f"fill={args.fill_bucket!r}, crop={args.crop_kind!r}, "
                f"footprint={args.footprint_bucket!r}, height={args.height_bucket!r}, "
                f"component={args.component_bucket!r}, largest_component={args.largest_component_bucket!r}, "
                f"bbox_fill={args.bbox_fill_bucket!r}, hvoid={args.hvoid_bucket!r}. "
                "Choose a condition present in the training summary, or pass --allow-unseen-condition for diagnostics."
            )

    refiner = load_refiner(args.refiner_f1, factor, 1, patch_size, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dense_samples = []
    rows = []
    image_paths = []
    refiner_coord_cache: dict[int, torch.Tensor] = {}

    sample_batch_size = int(args.sample_batch_size) if int(args.sample_batch_size) > 0 else candidate_count
    target_token_ratio = float(args.target_token_nonzero_ratio)
    target_token_ratio_source = "manual" if target_token_ratio > 0 else "none"
    target_token_ratio_samples = 0
    if bool(args.target_token_nonzero_from_data):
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
            condition_mode=condition_mode,
            component=args.component_bucket,
            largest_component=args.largest_component_bucket,
            bbox_fill=args.bbox_fill_bucket,
            hvoid=args.hvoid_bucket,
        )
        if estimated > 0:
            target_token_ratio = estimated
            target_token_ratio_source = "data"
            target_token_ratio_samples = estimate_count
        elif not args.allow_unseen_condition:
            raise ValueError(
                "could not estimate target token nonzero ratio from data for the requested condition; "
                "choose a condition with matching train rows or pass --allow-unseen-condition for diagnostics"
            )
    token_chunks = []
    for start_idx in range(0, candidate_count, sample_batch_size):
        chunk_count = min(sample_batch_size, candidate_count - start_idx)
        chunk_condition = condition[start_idx : start_idx + chunk_count] if condition is not None else None
        chunk_uncond = uncond_condition[start_idx : start_idx + chunk_count] if uncond_condition is not None else None
        token_chunks.append(
            sample_tokens(
                prior,
                chunk_count,
                chunk_condition,
                null_condition=chunk_uncond,
                steps=args.sample_steps,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                keep_schedule=args.keep_schedule,
                seed_fraction=args.seed_fraction,
                target_token_nonzero_ratio=target_token_ratio,
                guidance_scale=args.guidance_scale,
            ).detach().cpu()
        )
    tokens = torch.cat(token_chunks, dim=0) if token_chunks else torch.zeros((0, prior.seq_len), dtype=torch.long)
    token_np = tokens.detach().cpu().numpy().astype(np.int16, copy=False)
    coarse_np = np.stack([block_tokens_to_grid(row, grid_size, token_block) for row in token_np], axis=0)
    coarse_np, coarse_filter_rows = filter_coarse_components(
        coarse_np,
        args.coarse_component_filter,
        min_largest_ratio=args.coarse_min_largest_ratio,
    )
    from .sample_factorized_pipeline import decode_occupancy_logits

    occ_chunks = []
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
        occ_chunks.append(x[:, 0].detach().cpu().numpy().astype(bool))

    occ_batch = np.concatenate(occ_chunks, axis=0) if occ_chunks else np.zeros((0, patch_size, patch_size, patch_size), dtype=bool)
    candidate_dense_samples = []
    candidate_rows = []
    for idx in range(candidate_count):
        occ_np = occ_batch[idx]
        dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
        dense[occ_np] = 1
        metrics = connected_component_metrics(occ_np)
        row = {
            "sample_index": idx,
            "candidate_index": idx,
            "coarse_fill_ratio": float(coarse_np[idx].mean()),
            "fill_ratio": float(occ_np.mean()),
            "non_air": int(occ_np.sum()),
            "material_unique": int(bool(occ_np.any())),
            **metrics,
            **structure_metrics(occ_np),
        }
        if coarse_filter_rows:
            row.update(coarse_filter_rows[idx])
        candidate_dense_samples.append(dense)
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
            total, raw_score, penalty, ok, failures, parts = quality_rank_row(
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
            ranked.append((total, raw_score, penalty, idx, failures, parts))
        ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        selected_indices = [idx for _total, _raw_score, _penalty, idx, _failures, _parts in ranked[:requested_count]]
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
                    for total, raw_score, penalty, idx, failures, _parts in ranked[: min(16, len(ranked))]
                ],
            }
        )
    else:
        selected_indices = list(range(min(requested_count, candidate_count)))
        quality_rerank["selected_candidate_indices"] = selected_indices

    for out_idx, candidate_idx in enumerate(selected_indices):
        dense = candidate_dense_samples[candidate_idx]
        row = dict(candidate_rows[candidate_idx])
        row["sample_index"] = out_idx
        row["source_candidate_index"] = int(candidate_idx)
        dense_samples.append(dense)
        rows.append(row)
        out_path = args.output_dir / f"sample_{out_idx:03d}.png"
        render_sample(dense, colors_table, row, out_path, args.panel, args.max_points, args.seed + int(candidate_idx))
        image_paths.append(out_path)

    dense_arr = np.stack(dense_samples, axis=0) if dense_samples else np.zeros((0, patch_size, patch_size, patch_size), dtype=np.int16)
    selected_token_np = token_np[selected_indices] if len(selected_indices) else token_np[:0]
    selected_coarse_np = coarse_np[selected_indices] if len(selected_indices) else coarse_np[:0]
    np.savez_compressed(
        args.output_dir / "samples.npz",
        dense=dense_arr,
        **{f"coarse_f{factor}": selected_coarse_np.astype(np.uint8)},
        tokens=selected_token_np,
    )
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png", thumb_width=args.thumb_width)
    report = {
        "count": requested_count,
        "candidate_count": candidate_count,
        "device": str(device),
        "patch_size": patch_size,
        "coarse_factor": factor,
        "grid_size": grid_size,
        "token_block": token_block,
        "seq_len": prior.seq_len,
        "vocab_size": prior.vocab_size,
        "condition_mode": condition_mode,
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
            "matching_split": args.target_token_estimate_split,
        },
        "sampling": {
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "sample_steps": args.sample_steps,
            "sample_batch_size": sample_batch_size,
            "keep_schedule": args.keep_schedule,
            "seed_fraction": args.seed_fraction,
            "target_token_nonzero_ratio": target_token_ratio,
            "target_token_nonzero_ratio_source": target_token_ratio_source,
            "target_token_nonzero_ratio_samples": target_token_ratio_samples,
            "coarse_component_filter": args.coarse_component_filter,
            "coarse_min_largest_ratio": args.coarse_min_largest_ratio,
            "guidance_scale": args.guidance_scale,
            "guidance_enabled": bool(float(args.guidance_scale) > 1.0),
            "checkpoint_has_null_condition": has_null_condition,
            "seed": args.seed,
        },
        "quality_rerank": quality_rerank,
        "decode": {
            "mode_f1": args.decode_mode_f1,
            "threshold_f1": args.threshold_f1,
            "topk_ratio_f1": args.topk_ratio_f1,
            "topk_alpha": args.topk_alpha,
            "topk_beta": args.topk_beta,
            "topk_count": args.topk_count,
            "restrict_to_budget": args.restrict_to_budget,
        },
        "dense_encoding": "0=air; 1=occupied structure placeholder",
        "checkpoints": {
            "masked_token_prior": str(args.masked_token_prior_checkpoint),
            "refiner_f1": str(args.refiner_f1),
        },
        "samples": rows,
        "average": average_numeric(rows),
        "candidate_average": average_numeric(candidate_rows),
        "avg_coarse_fill_ratio": float(np.mean([row["coarse_fill_ratio"] for row in rows])) if rows else 0.0,
        "avg_fill_ratio": float(np.mean([row["fill_ratio"] for row in rows])) if rows else 0.0,
        "avg_largest_component_ratio": float(np.mean([row["largest_component_ratio"] for row in rows])) if rows else 0.0,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "count": requested_count, "candidate_count": candidate_count, "avg_fill_ratio": report["avg_fill_ratio"]}, ensure_ascii=False, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample a factorized masked-token Transformer prior through the f2/f4-to-f1 decoder.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--masked-token-prior-checkpoint", type=Path, required=True)
    parser.add_argument("--refiner-f1", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--candidate-multiplier", type=float, default=1.0)
    parser.add_argument("--candidate-count", type=int, default=0)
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
    parser.add_argument("--target-token-nonzero-from-fill", action="store_true")
    parser.add_argument("--target-token-nonzero-from-data", action="store_true")
    parser.add_argument("--target-token-estimate-split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--target-token-estimate-limit", type=int, default=512)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--coarse-component-filter", choices=("none", "largest", "largest-if-fragmented"), default="none")
    parser.add_argument("--coarse-min-largest-ratio", type=float, default=0.5)
    parser.add_argument("--fill-bucket", choices=FILL_BUCKET_ORDER, default="5_10pct")
    parser.add_argument("--crop-kind", choices=CROP_KIND_ORDER, default="whole_padded")
    parser.add_argument("--footprint-bucket", choices=FOOTPRINT_BUCKET_ORDER, default="medium")
    parser.add_argument("--height-bucket", choices=HEIGHT_BUCKET_ORDER, default="mid")
    parser.add_argument("--component-bucket", choices=COMPONENT_BUCKET_ORDER, default="target")
    parser.add_argument("--largest-component-bucket", choices=LARGEST_COMPONENT_BUCKET_ORDER, default="target")
    parser.add_argument("--bbox-fill-bucket", choices=BBOX_FILL_BUCKET_ORDER, default="target")
    parser.add_argument("--hvoid-bucket", choices=HVOID_BUCKET_ORDER, default="target")
    parser.add_argument("--allow-unseen-condition", action="store_true")
    parser.add_argument("--threshold-f1", type=float, default=0.5)
    parser.add_argument("--decode-mode-f1", choices=("threshold", "topk-ratio", "topk-linear", "topk-count"), default="threshold")
    parser.add_argument("--topk-ratio-f1", type=float, default=16.64)
    parser.add_argument("--topk-alpha", type=float, default=16.64)
    parser.add_argument("--topk-beta", type=float, default=0.0)
    parser.add_argument("--topk-count", type=int, default=0)
    parser.add_argument("--restrict-to-budget", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--panel", type=int, default=220)
    parser.add_argument("--thumb-width", type=int, default=360)
    parser.add_argument("--max-points", type=int, default=120_000)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    if args.target_token_nonzero_from_fill and not args.target_token_nonzero_from_data and float(args.target_token_nonzero_ratio) <= 0:
        args.target_token_nonzero_ratio = fill_bucket_midpoint(args.fill_bucket)
    return sample_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
