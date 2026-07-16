from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from .preview_recon import make_contact_sheet
from .sample_factorized_layout_masked_token_pipeline import (
    load_layout_masked_token_prior,
    null_condition_like,
    sample_tokens as sample_3d_tokens,
)
from .sample_factorized_masked_token_pipeline import filter_coarse_components
from .sample_factorized_pipeline import connected_component_metrics, load_json, load_refiner, refiner_logits, render_sample
from .sample_factorized_token_transformer_pipeline import filter_logits
from .train_factorized_layout_map_prior import (
    LayoutMapMaskedTransformerPrior,
    height_map_from_grid,
    layout_ids_from_height_map,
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
    fill_bucket,
    footprint_bucket,
    height_bucket,
    manual_condition_ids,
    normalize_crop_kind,
)


def load_model_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("checkpoint args must be a dict")
    return args


def load_layout_map_prior(path: Path, device: torch.device) -> tuple[LayoutMapMaskedTransformerPrior, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = load_model_args(checkpoint)
    config_path = path.parent / "config.json"
    config = load_json(config_path) if config_path.exists() else {}
    vocab_size = int(config.get("vocab_size") or args.get("vocab_size") or 17)
    seq_len = int(config.get("seq_len") or args.get("seq_len") or 256)
    condition_sizes = [int(v) for v in (config.get("condition_sizes") or [])]
    null_condition = bool(config.get("null_condition") or args.get("condition_dropout", 0.0))
    model = LayoutMapMaskedTransformerPrior(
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
        "map_size",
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


def guided_layout_logits(
    model: LayoutMapMaskedTransformerPrior,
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


def enforce_footprint_budget(tokens: torch.Tensor, logits: torch.Tensor, target_ratio: float) -> torch.Tensor:
    target_ratio = max(0.0, min(1.0, float(target_ratio)))
    if target_ratio <= 0:
        return torch.zeros_like(tokens)
    seq_len = int(tokens.shape[1])
    target_count = int(round(seq_len * target_ratio))
    target_count = max(0, min(seq_len, target_count))
    probs = torch.softmax(logits, dim=-1)
    nonzero_prob = probs[..., 1:].sum(dim=-1)
    adjusted = tokens.clone()
    for idx in range(int(tokens.shape[0])):
        row = adjusted[idx]
        current = int(row.ne(0).sum().item())
        if current > target_count:
            nz = torch.nonzero(row.ne(0), as_tuple=False).flatten()
            keep = nz[torch.topk(nonzero_prob[idx, nz], k=target_count, dim=0).indices] if target_count > 0 else nz[:0]
            new_row = torch.zeros_like(row)
            if int(keep.numel()) > 0:
                new_row[keep] = row[keep]
            adjusted[idx] = new_row
        elif current < target_count:
            zero = torch.nonzero(row.eq(0), as_tuple=False).flatten()
            need = min(target_count - current, int(zero.numel()))
            if need > 0:
                add_pos = zero[torch.topk(nonzero_prob[idx, zero], k=need, dim=0).indices]
                adjusted[idx, add_pos] = logits[idx, add_pos, 1:].argmax(dim=-1) + 1
    return adjusted


@torch.no_grad()
def sample_layout_maps(
    model: LayoutMapMaskedTransformerPrior,
    count: int,
    condition: torch.Tensor | None,
    null_condition: torch.Tensor | None = None,
    steps: int = 16,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
    keep_schedule: str = "cosine",
    target_footprint_ratio: float = 0.0,
    guidance_scale: float = 1.0,
) -> torch.Tensor:
    device = next(model.parameters()).device
    count = int(count)
    seq_len = int(model.seq_len)
    tokens = torch.full((count, seq_len), model.mask_token, dtype=torch.long, device=device)
    confidence = torch.zeros((count, seq_len), dtype=torch.float32, device=device)
    fixed = torch.zeros((count, seq_len), dtype=torch.bool, device=device)
    temp = max(float(temperature), 1e-6)
    for step in range(max(1, int(steps))):
        logits = guided_layout_logits(model, tokens, condition, guidance_scale, null_condition) / temp
        logits = filter_logits(logits, top_k=top_k, top_p=top_p)
        probs = torch.softmax(logits, dim=-1)
        sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), num_samples=1).view(count, seq_len)
        sampled_conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
        update_mask = ~fixed
        tokens = torch.where(update_mask, sampled, tokens)
        confidence = torch.where(update_mask, sampled_conf, confidence)
        if keep_schedule == "linear":
            keep_fraction = float(step + 1) / float(max(1, int(steps)))
        elif keep_schedule == "cosine":
            keep_fraction = cosine_keep_schedule(step, int(steps))
        else:
            raise ValueError(f"unknown keep schedule: {keep_schedule!r}")
        keep_count = min(seq_len, max(1, int(math.ceil(seq_len * keep_fraction))))
        if keep_count >= seq_len:
            fixed.fill_(True)
        else:
            _, top_pos = torch.topk(confidence, k=keep_count, dim=1)
            fixed.zero_()
            fixed.scatter_(1, top_pos, torch.ones_like(top_pos, dtype=torch.bool))
            tokens = torch.where(fixed, tokens, torch.full_like(tokens, model.mask_token))

    logits = guided_layout_logits(model, tokens, condition, guidance_scale, null_condition) / temp
    filtered_logits = filter_logits(logits, top_k=top_k, top_p=top_p)
    if bool(tokens.eq(model.mask_token).any()):
        probs = torch.softmax(filtered_logits, dim=-1)
        sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), num_samples=1).view(count, seq_len)
        tokens = torch.where(tokens.eq(model.mask_token), sampled, tokens)
    tokens = tokens.clamp_min(0).clamp_max(model.vocab_size - 1)
    if float(target_footprint_ratio) > 0:
        tokens = enforce_footprint_budget(tokens, logits, float(target_footprint_ratio))
    return tokens


def row_matches(row: dict[str, Any], split: str, fill: str, crop: str, footprint: str, height: str) -> bool:
    return (
        str(row.get("split")) == split
        and fill_bucket(float(row.get("fill_ratio", 0.0))) == fill
        and normalize_crop_kind(str(row.get("crop_kind") or "other")) == normalize_crop_kind(crop)
        and footprint_bucket(row) == footprint
        and height_bucket(row) == height
    )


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


def estimate_layout_stats_from_data(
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
) -> dict[str, float]:
    rows = list(read_jsonl(factorized_dir / "patch_manifest.jsonl"))
    matches = [row for row in rows if row_matches(row, split, fill, crop, footprint, height)]
    if limit and int(limit) > 0:
        matches = matches[: int(limit)]
    if not matches:
        return {"matching_rows": 0.0, "footprint_ratio": 0.0, "height_mean": 0.0}
    locations = locate_rows(factorized_dir, rows)
    ratios = []
    heights = []
    cache: dict[str, Any] = {}
    try:
        for row in matches:
            shard_rel, local_idx = locations[str(row["patch_id"])]
            arrays = cache.get(shard_rel)
            if arrays is None:
                arrays = np.load(factorized_dir / shard_rel, allow_pickle=False)
                cache[shard_rel] = arrays
            occ = unpack_bool_grid(arrays[factor_key(factor, local_idx)], (grid_size, grid_size, grid_size)).astype(bool, copy=False)
            hm = height_map_from_grid(occ, token_block)
            ratios.append(float(np.count_nonzero(hm) / max(1, hm.size)))
            if np.count_nonzero(hm):
                heights.append(float(hm[hm > 0].mean()))
    finally:
        for arrays in cache.values():
            close = getattr(arrays, "close", None)
            if close is not None:
                close()
    return {
        "matching_rows": float(len(matches)),
        "footprint_ratio": float(np.mean(ratios)) if ratios else 0.0,
        "height_mean": float(np.mean(heights)) if heights else 0.0,
    }


def largest_2d_component(mask: np.ndarray) -> tuple[np.ndarray, int, int]:
    if not bool(mask.any()):
        return np.zeros_like(mask, dtype=bool), 0, 0
    visited = np.zeros(mask.shape, dtype=bool)
    starts = np.argwhere(mask)
    best: list[tuple[int, int]] = []
    components = 0
    for sx, sz in starts:
        sx = int(sx)
        sz = int(sz)
        if visited[sx, sz]:
            continue
        components += 1
        coords: list[tuple[int, int]] = []
        queue: deque[tuple[int, int]] = deque([(sx, sz)])
        visited[sx, sz] = True
        while queue:
            x, z = queue.popleft()
            coords.append((x, z))
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, nz = x + dx, z + dz
                if 0 <= nx < mask.shape[0] and 0 <= nz < mask.shape[1] and bool(mask[nx, nz]) and not visited[nx, nz]:
                    visited[nx, nz] = True
                    queue.append((nx, nz))
        if len(coords) > len(best):
            best = coords
    out = np.zeros_like(mask, dtype=bool)
    for x, z in best:
        out[x, z] = True
    return out, len(best), components


def filter_height_maps(height_maps: np.ndarray, mode: str, min_largest_ratio: float) -> tuple[np.ndarray, list[dict[str, float]]]:
    if mode == "none":
        return height_maps, []
    out = height_maps.copy()
    rows: list[dict[str, float]] = []
    for idx in range(int(out.shape[0])):
        footprint = out[idx] > 0
        total = int(footprint.sum())
        largest, largest_count, components = largest_2d_component(footprint)
        ratio = largest_count / float(max(1, total))
        apply_filter = mode == "largest" or (mode == "largest-if-fragmented" and ratio < float(min_largest_ratio))
        if apply_filter:
            out[idx] = np.where(largest, out[idx], 0)
        rows.append(
            {
                "layout_component_count_before": float(components),
                "layout_largest_ratio_before": float(ratio),
                "layout_filter_applied": float(bool(apply_filter)),
            }
        )
    return out, rows


def rescale_height_maps_to_mean(height_maps: np.ndarray, target_mean: float) -> np.ndarray:
    target = float(target_mean)
    if target <= 0:
        return height_maps
    out = np.asarray(height_maps, dtype=np.int64).copy()
    max_height = int(out.shape[-1])
    for idx in range(int(out.shape[0])):
        hm = out[idx]
        pos = hm > 0
        count = int(pos.sum())
        if count <= 0:
            continue
        current = float(hm[pos].mean())
        if current <= 0:
            hm[pos] = max(1, min(max_height, int(round(target))))
        else:
            hm[pos] = np.clip(np.rint(hm[pos].astype(np.float32) * (target / current)).astype(np.int64), 1, max_height)

        wanted_sum = int(round(target * count))
        wanted_sum = max(count, min(count * max_height, wanted_sum))
        flat_pos = np.flatnonzero(pos.reshape(-1))
        flat = hm.reshape(-1)
        diff = wanted_sum - int(flat[flat_pos].sum())
        guard = 0
        while diff > 0 and guard < max_height * max(1, count):
            changed = False
            order = flat_pos[np.argsort(flat[flat_pos])]
            for p in order:
                if diff <= 0:
                    break
                if int(flat[p]) < max_height:
                    flat[p] += 1
                    diff -= 1
                    changed = True
            if not changed:
                break
            guard += count
        guard = 0
        while diff < 0 and guard < max_height * max(1, count):
            changed = False
            order = flat_pos[np.argsort(-flat[flat_pos])]
            for p in order:
                if diff >= 0:
                    break
                if int(flat[p]) > 1:
                    flat[p] -= 1
                    diff += 1
                    changed = True
            if not changed:
                break
            guard += count
    return out


def render_height_map(height_map: np.ndarray, out_path: Path, scale: int = 18) -> None:
    hm = np.asarray(height_map, dtype=np.int64)
    size = int(hm.shape[0])
    image = Image.new("RGB", (size * scale, size * scale + 24), (238, 238, 236))
    draw = ImageDraw.Draw(image)
    max_h = max(1, int(hm.max()))
    for x in range(size):
        for z in range(size):
            h = int(hm[x, z])
            if h <= 0:
                color = (246, 246, 244)
            else:
                v = int(230 - 150 * h / max_h)
                color = (v, v, max(70, v - 20))
            draw.rectangle((z * scale, 24 + x * scale, (z + 1) * scale - 1, 24 + (x + 1) * scale - 1), fill=color)
    draw.text((4, 4), f"footprint={(hm > 0).mean():.3f} max_h={int(hm.max())}", fill=(30, 30, 30))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)


@torch.no_grad()
def sample_pipeline(args: argparse.Namespace) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    factorized_summary = load_json(args.factorized_dir / "reports" / "summary.json")
    patch_size = int(factorized_summary["patch_size"])
    colors_table = np.asarray([(255, 255, 255), (94, 92, 87)], dtype=np.uint8)

    layout_model, layout_args = load_layout_map_prior(args.layout_map_prior_checkpoint, device)
    factor = int(layout_args.get("factor", 2))
    token_block = int(layout_args.get("token_block", 2))
    grid_size = int(layout_args.get("grid_size", patch_size // factor))
    map_size = int(layout_args.get("map_size", int(math.sqrt(layout_model.seq_len))))
    condition_mode = str(layout_args.get("condition_mode", "none"))
    condition_sizes = [int(v) for v in layout_args.get("condition_sizes", [])]
    has_null_condition = bool(layout_args.get("null_condition", False))

    layout_condition = None
    layout_uncond = None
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
        layout_condition = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0).expand(args.count, -1)
        if float(args.layout_guidance_scale) > 1.0:
            layout_uncond = null_condition_like(layout_condition, condition_sizes, has_null_condition)

    stats = estimate_layout_stats_from_data(
        args.factorized_dir,
        args.target_estimate_split,
        factor,
        token_block,
        grid_size,
        args.fill_bucket,
        args.crop_kind,
        args.footprint_bucket,
        args.height_bucket,
        args.target_estimate_limit,
    )
    target_footprint_ratio = float(args.target_footprint_ratio)
    target_source = "manual" if target_footprint_ratio > 0 else "none"
    if bool(args.target_footprint_from_data):
        target_footprint_ratio = float(stats["footprint_ratio"])
        target_source = "data"
    if target_footprint_ratio <= 0 and not args.allow_unseen_condition:
        raise ValueError("could not determine target footprint ratio for requested condition")

    layout_tokens = sample_layout_maps(
        layout_model,
        args.count,
        layout_condition,
        layout_uncond,
        steps=args.layout_sample_steps,
        temperature=args.layout_temperature,
        top_k=args.layout_top_k,
        top_p=args.layout_top_p,
        keep_schedule=args.layout_keep_schedule,
        target_footprint_ratio=target_footprint_ratio,
        guidance_scale=args.layout_guidance_scale,
    )
    height_maps = layout_tokens.detach().cpu().numpy().astype(np.int64, copy=False).reshape(args.count, map_size, map_size)
    height_maps = np.clip(height_maps, 0, map_size)
    height_maps, layout_filter_rows = filter_height_maps(
        height_maps,
        args.layout_component_filter,
        args.layout_min_largest_ratio,
    )
    target_height_mean = float(args.target_height_mean)
    target_height_source = "manual" if target_height_mean > 0 else "none"
    if bool(args.target_height_mean_from_data):
        target_height_mean = float(stats["height_mean"])
        target_height_source = "data"
    if target_height_mean > 0:
        height_maps = rescale_height_maps_to_mean(height_maps, target_height_mean)
    prior_3d, prior_3d_args = load_layout_masked_token_prior(args.layout_3d_prior_checkpoint, device)
    if int(prior_3d_args.get("factor", factor)) != factor or int(prior_3d_args.get("token_block", token_block)) != token_block:
        raise ValueError("layout map prior and 3D layout prior use incompatible factor/token_block settings")
    condition_3d_sizes = [int(v) for v in prior_3d_args.get("condition_sizes", [])]
    layout_3d_mode = str(prior_3d_args.get("layout_mode", "basic"))
    layout_np = np.stack([layout_ids_from_height_map(hm, layout_3d_mode) for hm in height_maps], axis=0).astype(np.int64, copy=False)
    condition_3d = None
    condition_3d_uncond = None
    if condition_3d_sizes:
        ids = manual_condition_ids(
            str(prior_3d_args.get("condition_mode", "structure")),
            args.fill_bucket,
            args.crop_kind,
            args.footprint_bucket,
            args.height_bucket,
            args.component_bucket,
            args.largest_component_bucket,
            args.bbox_fill_bucket,
            args.hvoid_bucket,
        )
        condition_3d = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0).expand(args.count, -1)
        if float(args.guidance_scale_3d) > 1.0:
            condition_3d_uncond = null_condition_like(condition_3d, condition_3d_sizes, bool(prior_3d_args.get("null_condition", False)))

    layout_3d = torch.from_numpy(layout_np).to(device=device, dtype=torch.long)
    target_token_ratios = None
    if bool(args.target_token_nonzero_from_data):
        target_token_ratios = torch.full((args.count,), float(args.target_token_nonzero_ratio), dtype=torch.float32)
        if float(args.target_token_nonzero_ratio) <= 0:
            # Use the generated envelope as a conservative budget for the 3D token stage.
            target_token_ratios = torch.from_numpy((height_maps.reshape(args.count, -1) > 0).mean(axis=1).astype(np.float32))

    token_chunks = []
    sample_batch_size = int(args.sample_batch_size) if int(args.sample_batch_size) > 0 else int(args.count)
    for start_idx in range(0, int(args.count), sample_batch_size):
        end_idx = min(int(args.count), start_idx + sample_batch_size)
        token_chunks.append(
            sample_3d_tokens(
                prior_3d,
                end_idx - start_idx,
                condition_3d[start_idx:end_idx] if condition_3d is not None else None,
                layout_3d[start_idx:end_idx],
                null_condition=condition_3d_uncond[start_idx:end_idx] if condition_3d_uncond is not None else None,
                steps=args.sample_steps_3d,
                temperature=args.temperature_3d,
                top_k=args.top_k_3d,
                top_p=args.top_p_3d,
                keep_schedule=args.keep_schedule_3d,
                seed_fraction=args.seed_fraction_3d,
                target_token_nonzero_ratios=target_token_ratios[start_idx:end_idx] if target_token_ratios is not None else None,
                guidance_scale=args.guidance_scale_3d,
                enforce_layout=args.enforce_layout_envelope,
                macro_size=map_size,
            ).detach().cpu()
        )
    tokens = torch.cat(token_chunks, dim=0) if token_chunks else torch.zeros((0, prior_3d.seq_len), dtype=torch.long)
    token_np = tokens.detach().cpu().numpy().astype(np.int16, copy=False)
    coarse_np = np.stack([block_tokens_to_grid(row, grid_size, token_block) for row in token_np], axis=0)
    coarse_np, coarse_filter_rows = filter_coarse_components(coarse_np, args.coarse_component_filter, args.coarse_min_largest_ratio)

    from .sample_factorized_pipeline import decode_occupancy_logits

    refiner = load_refiner(args.refiner_f1, factor, 1, patch_size, device)
    refiner_coord_cache: dict[int, torch.Tensor] = {}
    occ_chunks = []
    for start_idx in range(0, int(args.count), sample_batch_size):
        end_idx = min(int(args.count), start_idx + sample_batch_size)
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

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dense_samples = []
    image_paths = []
    layout_image_paths = []
    rows = []
    for idx in range(args.count):
        dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
        dense[occ_batch[idx]] = 1
        dense_samples.append(dense)
        metrics = connected_component_metrics(occ_batch[idx])
        row = {
            "sample_index": idx,
            "coarse_fill_ratio": float(coarse_np[idx].mean()),
            "fill_ratio": float(occ_batch[idx].mean()),
            "non_air": int(occ_batch[idx].sum()),
            "material_unique": int(bool(occ_batch[idx].any())),
            "layout_footprint_ratio": float((height_maps[idx] > 0).mean()),
            "layout_height_mean": float(height_maps[idx][height_maps[idx] > 0].mean()) if bool((height_maps[idx] > 0).any()) else 0.0,
            "layout_max_height": int(height_maps[idx].max()),
            **metrics,
        }
        if layout_filter_rows:
            row.update(layout_filter_rows[idx])
        if coarse_filter_rows:
            row.update(coarse_filter_rows[idx])
        rows.append(row)
        out_path = args.output_dir / f"sample_{idx:03d}.png"
        render_sample(dense, colors_table, row, out_path, args.panel, args.max_points, args.seed + idx)
        image_paths.append(out_path)
        layout_path = args.output_dir / f"layout_{idx:03d}.png"
        render_height_map(height_maps[idx], layout_path, args.layout_scale)
        layout_image_paths.append(layout_path)

    dense_arr = np.stack(dense_samples, axis=0) if dense_samples else np.zeros((0, patch_size, patch_size, patch_size), dtype=np.int16)
    np.savez_compressed(
        args.output_dir / "samples.npz",
        dense=dense_arr,
        **{f"coarse_f{factor}": coarse_np.astype(np.uint8)},
        tokens=token_np,
        height_maps=height_maps.astype(np.int16, copy=False),
        layout=layout_np.astype(np.int16, copy=False),
    )
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png", thumb_width=args.thumb_width)
    make_contact_sheet(layout_image_paths, args.output_dir / "layout_contact_sheet.png", thumb_width=args.layout_thumb_width)
    report = {
        "count": args.count,
        "device": str(device),
        "patch_size": patch_size,
        "factor": factor,
        "grid_size": grid_size,
        "token_block": token_block,
        "map_size": map_size,
        "condition": {
            "fill_bucket": args.fill_bucket,
            "crop_kind": args.crop_kind,
            "footprint_bucket": args.footprint_bucket,
            "height_bucket": args.height_bucket,
            "component_bucket": args.component_bucket,
            "largest_component_bucket": args.largest_component_bucket,
            "bbox_fill_bucket": args.bbox_fill_bucket,
            "hvoid_bucket": args.hvoid_bucket,
            "estimate_split": args.target_estimate_split,
            "estimate_stats": stats,
        },
        "sampling": {
            "layout_temperature": args.layout_temperature,
            "layout_top_k": args.layout_top_k,
            "layout_top_p": args.layout_top_p,
            "layout_sample_steps": args.layout_sample_steps,
            "layout_guidance_scale": args.layout_guidance_scale,
            "target_footprint_ratio": target_footprint_ratio,
            "target_footprint_source": target_source,
            "layout_component_filter": args.layout_component_filter,
            "layout_min_largest_ratio": args.layout_min_largest_ratio,
            "target_height_mean": target_height_mean,
            "target_height_source": target_height_source,
            "layout_3d_mode": layout_3d_mode,
            "temperature_3d": args.temperature_3d,
            "top_k_3d": args.top_k_3d,
            "top_p_3d": args.top_p_3d,
            "sample_steps_3d": args.sample_steps_3d,
            "guidance_scale_3d": args.guidance_scale_3d,
            "enforce_layout_envelope": bool(args.enforce_layout_envelope),
            "seed": args.seed,
        },
        "decode": {
            "mode_f1": args.decode_mode_f1,
            "threshold_f1": args.threshold_f1,
            "restrict_to_budget": args.restrict_to_budget,
        },
        "checkpoints": {
            "layout_map_prior": str(args.layout_map_prior_checkpoint),
            "layout_3d_prior": str(args.layout_3d_prior_checkpoint),
            "refiner_f1": str(args.refiner_f1),
        },
        "samples": rows,
        "avg_coarse_fill_ratio": float(np.mean([row["coarse_fill_ratio"] for row in rows])) if rows else 0.0,
        "avg_fill_ratio": float(np.mean([row["fill_ratio"] for row in rows])) if rows else 0.0,
        "avg_largest_component_ratio": float(np.mean([row["largest_component_ratio"] for row in rows])) if rows else 0.0,
        "avg_component_count": float(np.mean([row["component_count"] for row in rows])) if rows else 0.0,
        "avg_layout_footprint_ratio": float(np.mean([row["layout_footprint_ratio"] for row in rows])) if rows else 0.0,
        "avg_layout_height_mean": float(np.mean([row["layout_height_mean"] for row in rows])) if rows else 0.0,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "count": args.count, "avg_fill_ratio": report["avg_fill_ratio"]}, ensure_ascii=False, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 2D layout maps, then sample the layout-conditioned 3D prior.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--layout-map-prior-checkpoint", type=Path, required=True)
    parser.add_argument("--layout-3d-prior-checkpoint", type=Path, required=True)
    parser.add_argument("--refiner-f1", type=Path, required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--sample-batch-size", type=int, default=2)
    parser.add_argument("--fill-bucket", choices=FILL_BUCKET_ORDER, default="5_10pct")
    parser.add_argument("--crop-kind", choices=CROP_KIND_ORDER, default="whole_padded")
    parser.add_argument("--footprint-bucket", choices=FOOTPRINT_BUCKET_ORDER, default="medium")
    parser.add_argument("--height-bucket", choices=HEIGHT_BUCKET_ORDER, default="tall")
    parser.add_argument("--component-bucket", choices=COMPONENT_BUCKET_ORDER, default="target")
    parser.add_argument("--largest-component-bucket", choices=LARGEST_COMPONENT_BUCKET_ORDER, default="target")
    parser.add_argument("--bbox-fill-bucket", choices=BBOX_FILL_BUCKET_ORDER, default="target")
    parser.add_argument("--hvoid-bucket", choices=HVOID_BUCKET_ORDER, default="target")
    parser.add_argument("--target-estimate-split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--target-estimate-limit", type=int, default=512)
    parser.add_argument("--target-footprint-ratio", type=float, default=0.0)
    parser.add_argument("--target-footprint-from-data", action="store_true")
    parser.add_argument("--target-height-mean", type=float, default=0.0)
    parser.add_argument("--target-height-mean-from-data", action="store_true")
    parser.add_argument("--layout-sample-steps", type=int, default=18)
    parser.add_argument("--layout-temperature", type=float, default=0.9)
    parser.add_argument("--layout-top-k", type=int, default=0)
    parser.add_argument("--layout-top-p", type=float, default=0.95)
    parser.add_argument("--layout-keep-schedule", choices=("cosine", "linear"), default="cosine")
    parser.add_argument("--layout-guidance-scale", type=float, default=1.0)
    parser.add_argument("--layout-component-filter", choices=("none", "largest", "largest-if-fragmented"), default="largest-if-fragmented")
    parser.add_argument("--layout-min-largest-ratio", type=float, default=0.45)
    parser.add_argument("--sample-steps-3d", type=int, default=24)
    parser.add_argument("--temperature-3d", type=float, default=0.9)
    parser.add_argument("--top-k-3d", type=int, default=80)
    parser.add_argument("--top-p-3d", type=float, default=0.95)
    parser.add_argument("--keep-schedule-3d", choices=("cosine", "linear"), default="cosine")
    parser.add_argument("--seed-fraction-3d", type=float, default=0.0)
    parser.add_argument("--target-token-nonzero-ratio", type=float, default=0.0)
    parser.add_argument("--target-token-nonzero-from-data", action="store_true")
    parser.add_argument("--guidance-scale-3d", type=float, default=1.2)
    parser.add_argument("--enforce-layout-envelope", action="store_true")
    parser.add_argument("--coarse-component-filter", choices=("none", "largest", "largest-if-fragmented"), default="none")
    parser.add_argument("--coarse-min-largest-ratio", type=float, default=0.5)
    parser.add_argument("--threshold-f1", type=float, default=0.5)
    parser.add_argument("--decode-mode-f1", choices=("threshold", "topk-ratio", "topk-linear", "topk-count"), default="threshold")
    parser.add_argument("--topk-ratio-f1", type=float, default=16.64)
    parser.add_argument("--topk-alpha", type=float, default=16.64)
    parser.add_argument("--topk-beta", type=float, default=0.0)
    parser.add_argument("--topk-count", type=int, default=0)
    parser.add_argument("--restrict-to-budget", action="store_true")
    parser.add_argument("--allow-unseen-condition", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--panel", type=int, default=190)
    parser.add_argument("--thumb-width", type=int, default=300)
    parser.add_argument("--max-points", type=int, default=80000)
    parser.add_argument("--layout-scale", type=int, default=18)
    parser.add_argument("--layout-thumb-width", type=int, default=220)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    return sample_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
