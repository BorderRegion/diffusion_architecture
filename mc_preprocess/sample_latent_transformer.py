from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image, ImageDraw

from .preview import color_for_state
from .preview_recon import load_vocab_entries as load_recon_vocab_entries, make_contact_sheet, render_views, sample_metrics, voxel_colors
from .repair_generated_structures import fallback_material_colors
from .render_generated_samples import is_terrain_or_nature
from .evaluate_structure_quality import extra_structure_quality_metrics
from .train_latent_transformer import (
    BBOX_FILL_BUCKET_ORDER,
    BOOLEAN_BUCKET_ORDER,
    BRIDGE_SPAN_ORDER,
    COMPONENT_BUCKET_ORDER,
    COUNT_BUCKET_ORDER,
    CROP_KIND_ORDER,
    FACADE_HOLE_BUCKET_ORDER,
    FILL_BUCKET_ORDER,
    FOOTPRINT_BUCKET_ORDER,
    HEIGHT_BUCKET_ORDER,
    HEIGHT_CV_BUCKET_ORDER,
    HVOID_BUCKET_ORDER,
    LARGEST_COMPONENT_BUCKET_ORDER,
    LatentTransformerPrior,
    NON_BOX_BUCKET_ORDER,
    OVERHANG_BUCKET_ORDER,
    FOOTPRINT_TYPE_SEMANTIC_ORDER,
    ROOF_TYPE_ORDER,
    STYLE_ORDER,
)
from .train_vqvae import VQVoxelAutoencoder
from .train_vqvae import vq_logits_to_ids


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_vocab_for_sampling(export_dir: Path, vocab_size: int) -> tuple[list[Dict[str, Any]], np.ndarray, int]:
    try:
        entries = load_recon_vocab_entries(export_dir, vocab_size)
    except FileNotFoundError:
        entries = []
        return entries, fallback_material_colors(vocab_size), int(vocab_size)
    colors = np.asarray(
        [color_for_state(str(row.get("representative_state") or row.get("token") or "minecraft:air")) for row in entries],
        dtype=np.uint8,
    )
    return entries, colors, len(entries)


def codebook_tensor(model: VQVoxelAutoencoder) -> torch.Tensor:
    embedding = model.quantizer.embedding
    if isinstance(embedding, torch.nn.Embedding):
        return embedding.weight
    return embedding


def condition_names_from_checkpoint(prior_ckpt: dict[str, Any], prior_state: dict[str, torch.Tensor], condition_sizes: list[int]) -> list[str]:
    config = prior_ckpt.get("config", {}) if isinstance(prior_ckpt.get("config", {}), dict) else {}
    names = config.get("condition_names")
    if isinstance(names, list) and names:
        return [str(name) for name in names]
    specs = config.get("condition_specs")
    if isinstance(specs, list) and specs and isinstance(specs[0], dict):
        names = [str(row.get("name", "")) for row in specs]
        if all(names):
            return names
    prior_args = prior_ckpt.get("args", {}) if isinstance(prior_ckpt.get("args", {}), dict) else {}
    mode = str(prior_args.get("condition_mode", ""))
    style_metrics_names = [
        "fill",
        "style",
        "crop",
        "footprint",
        "height",
        "component",
        "largest_component",
        "bbox_fill",
        "height_envelope_void",
        "non_box",
        "height_cv",
        "overhang",
        "facade_hole",
    ]
    semantic_names = [
        "roof_type",
        "footprint_type",
        "porch",
        "balcony",
        "dormer",
        "chimney",
        "battlement",
        "attached_tower",
        "bridge_arch",
        "floating_island",
        "tree_support",
        "tower_count",
        "bridge_span",
    ]
    if mode == "style_semantic":
        return [*style_metrics_names, *semantic_names]
    if mode == "style_metrics":
        return style_metrics_names
    if mode == "style_structure":
        return ["fill", "style", "crop", "footprint", "height"]
    if mode == "style":
        return ["fill", "style"]
    if mode == "structure":
        return ["fill", "crop", "footprint", "height"]
    if mode == "fill":
        return ["fill"]
    if len(condition_sizes) == 2 and "condition_embeds.1.weight" in prior_state and int(prior_state["condition_embeds.1.weight"].shape[0]) == len(STYLE_ORDER):
        return ["fill", "style"]
    if len(condition_sizes) == 4:
        return ["fill", "crop", "footprint", "height"]
    if len(condition_sizes) == 5:
        return ["fill", "style", "crop", "footprint", "height"]
    if len(condition_sizes) == 13:
        return style_metrics_names
    if len(condition_sizes) == 26:
        return [*style_metrics_names, *semantic_names]
    if len(condition_sizes) == 1:
        return ["fill"]
    return []


def condition_values_from_args(args: argparse.Namespace, condition_names: list[str]) -> dict[str, str]:
    values = {
        "fill": args.condition,
        "style": args.style,
        "crop": args.crop_kind,
        "footprint": args.footprint,
        "height": args.height,
        "component": args.component,
        "largest_component": args.largest_component,
        "bbox_fill": args.bbox_fill,
        "height_envelope_void": args.height_envelope_void,
        "non_box": args.non_box,
        "height_cv": args.height_cv,
        "overhang": args.overhang,
        "facade_hole": args.facade_hole,
        "roof_type": args.roof_type,
        "footprint_type": args.footprint_type,
        "porch": args.porch,
        "balcony": args.balcony,
        "dormer": args.dormer,
        "chimney": args.chimney,
        "battlement": args.battlement,
        "attached_tower": args.attached_tower,
        "bridge_arch": args.bridge_arch,
        "floating_island": args.floating_island,
        "tree_support": args.tree_support,
        "tower_count": args.tower_count,
        "bridge_span": args.bridge_span,
    }
    return {name: str(values[name]) for name in condition_names if name in values}


def condition_tensor_from_args(args: argparse.Namespace, condition_names: list[str], count: int, device: torch.device) -> torch.Tensor:
    value_orders = {
        "fill": (args.condition, FILL_BUCKET_ORDER),
        "style": (args.style, STYLE_ORDER),
        "crop": (args.crop_kind, CROP_KIND_ORDER),
        "footprint": (args.footprint, FOOTPRINT_BUCKET_ORDER),
        "height": (args.height, HEIGHT_BUCKET_ORDER),
        "component": (args.component, COMPONENT_BUCKET_ORDER),
        "largest_component": (args.largest_component, LARGEST_COMPONENT_BUCKET_ORDER),
        "bbox_fill": (args.bbox_fill, BBOX_FILL_BUCKET_ORDER),
        "height_envelope_void": (args.height_envelope_void, HVOID_BUCKET_ORDER),
        "non_box": (args.non_box, NON_BOX_BUCKET_ORDER),
        "height_cv": (args.height_cv, HEIGHT_CV_BUCKET_ORDER),
        "overhang": (args.overhang, OVERHANG_BUCKET_ORDER),
        "facade_hole": (args.facade_hole, FACADE_HOLE_BUCKET_ORDER),
        "roof_type": (args.roof_type, ROOF_TYPE_ORDER),
        "footprint_type": (args.footprint_type, FOOTPRINT_TYPE_SEMANTIC_ORDER),
        "porch": (args.porch, BOOLEAN_BUCKET_ORDER),
        "balcony": (args.balcony, BOOLEAN_BUCKET_ORDER),
        "dormer": (args.dormer, BOOLEAN_BUCKET_ORDER),
        "chimney": (args.chimney, BOOLEAN_BUCKET_ORDER),
        "battlement": (args.battlement, BOOLEAN_BUCKET_ORDER),
        "attached_tower": (args.attached_tower, BOOLEAN_BUCKET_ORDER),
        "bridge_arch": (args.bridge_arch, BOOLEAN_BUCKET_ORDER),
        "floating_island": (args.floating_island, BOOLEAN_BUCKET_ORDER),
        "tree_support": (args.tree_support, BOOLEAN_BUCKET_ORDER),
        "tower_count": (args.tower_count, COUNT_BUCKET_ORDER),
        "bridge_span": (args.bridge_span, BRIDGE_SPAN_ORDER),
    }
    ids = []
    for name in condition_names:
        if name not in value_orders:
            raise ValueError(f"unsupported condition name in checkpoint: {name!r}")
        value, order = value_orders[name]
        if not value:
            raise ValueError(f"--{name.replace('_', '-')} is required for this checkpoint; choose one of {order}")
        if value not in order:
            raise ValueError(f"condition {name!r} value {value!r} is not in {order}")
        ids.append(order.index(value))
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0).repeat(int(count), 1)


def filter_logits(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    logits = logits / max(float(temperature), 1e-6)
    if top_k and top_k > 0 and top_k < logits.shape[-1]:
        values, _ = torch.topk(logits, top_k, dim=-1)
        cutoff = values[:, -1].unsqueeze(-1)
        logits = logits.masked_fill(logits < cutoff, -float("inf"))
    if top_p and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        filtered = sorted_logits.masked_fill(remove, -float("inf"))
        logits = torch.full_like(logits, -float("inf"))
        logits.scatter_(dim=-1, index=sorted_idx, src=filtered)
    return logits


@torch.no_grad()
def sample_codes(
    prior: LatentTransformerPrior,
    count: int,
    latent_shape: tuple[int, int, int],
    condition: torch.Tensor | None,
    temperature: float,
    top_k: int,
    top_p: float,
    device: torch.device,
) -> torch.Tensor:
    prior.eval()
    seq_len = int(math.prod(latent_shape))
    tokens = torch.full((count, 1), prior.start_token, dtype=torch.long, device=device)
    for _ in range(seq_len):
        logits = prior.logits_from_inputs(tokens[:, -prior.seq_len :], condition)
        next_logits = filter_logits(logits[:, -1, :], temperature, top_k, top_p)
        probs = torch.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        tokens = torch.cat([tokens, next_token], dim=1)
    return tokens[:, 1:].view(count, *latent_shape)


@torch.no_grad()
def decode_codes(vqvae: VQVoxelAutoencoder, codes: torch.Tensor, air_logit_bias: float = 0.0) -> torch.Tensor:
    codebook = codebook_tensor(vqvae)
    z_perm = codebook[codes.long()]
    z_q = z_perm.permute(0, 4, 1, 2, 3).contiguous()
    logits = vqvae.decode_quantized(z_q)
    return vq_logits_to_ids(logits, air_logit_bias)


def render_generated(
    dense: np.ndarray,
    vocab_colors: np.ndarray,
    out_path: Path,
    title: str,
    panel: int,
    max_points: int,
    seed: int,
) -> None:
    coords, colors = voxel_colors(dense, vocab_colors)
    views = render_views(coords, colors, panel, max_points, seed)
    sheet = Image.new("RGB", (views.width, views.height + 30), (238, 238, 236))
    sheet.paste(views, (0, 30))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title[:120], fill=(35, 35, 35))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def connected_component_metrics(mask: np.ndarray) -> Dict[str, float]:
    if not bool(mask.any()):
        return {"component_count": 0.0, "largest_component": 0.0, "largest_component_ratio": 0.0}
    try:
        from scipy import ndimage

        structure = np.zeros((3, 3, 3), dtype=np.int8)
        structure[1, 1, 1] = 1
        structure[0, 1, 1] = structure[2, 1, 1] = 1
        structure[1, 0, 1] = structure[1, 2, 1] = 1
        structure[1, 1, 0] = structure[1, 1, 2] = 1
        labels, component_count = ndimage.label(mask, structure=structure)
        if component_count <= 0:
            return {"component_count": 0.0, "largest_component": 0.0, "largest_component_ratio": 0.0}
        counts = np.bincount(labels.ravel())[1:]
        largest = int(counts.max()) if len(counts) else 0
        total = int(mask.sum())
        return {
            "component_count": float(component_count),
            "largest_component": float(largest),
            "largest_component_ratio": float(largest / max(1, total)),
        }
    except Exception:
        visited = np.zeros(mask.shape, dtype=bool)
        total = int(mask.sum())
        components = 0
        largest = 0
        starts = np.argwhere(mask)
        for start in starts:
            x, y, z = (int(start[0]), int(start[1]), int(start[2]))
            if visited[x, y, z]:
                continue
            components += 1
            size = 0
            queue: deque[tuple[int, int, int]] = deque([(x, y, z)])
            visited[x, y, z] = True
            while queue:
                cx, cy, cz = queue.popleft()
                size += 1
                for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    nx, ny, nz = cx + dx, cy + dy, cz + dz
                    if (
                        0 <= nx < mask.shape[0]
                        and 0 <= ny < mask.shape[1]
                        and 0 <= nz < mask.shape[2]
                        and mask[nx, ny, nz]
                        and not visited[nx, ny, nz]
                    ):
                        visited[nx, ny, nz] = True
                        queue.append((nx, ny, nz))
            largest = max(largest, size)
        return {
            "component_count": float(components),
            "largest_component": float(largest),
            "largest_component_ratio": float(largest / max(1, total)),
        }


def ramp(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def structure_quality(
    dense: np.ndarray,
    terrain_vocab_ids: np.ndarray | None = None,
    quality_mask: str = "all",
) -> Dict[str, float]:
    all_mask = dense != 0
    terrain_mask = np.zeros_like(all_mask, dtype=bool)
    if terrain_vocab_ids is not None and len(terrain_vocab_ids):
        terrain_mask = np.logical_and(all_mask, np.isin(dense, terrain_vocab_ids))
    body_mask = np.logical_and(all_mask, np.logical_not(terrain_mask))
    mask = body_mask if quality_mask == "body" else all_mask
    non_air = int(mask.sum())
    all_non_air = int(all_mask.sum())
    terrain_non_air = int(terrain_mask.sum())
    body_non_air = int(body_mask.sum())
    total = int(mask.size)
    if non_air <= 0:
        return {
            "quality_score": 0.0,
            "non_air": 0.0,
            "all_non_air": float(all_non_air),
            "body_non_air": float(body_non_air),
            "terrain_non_air": float(terrain_non_air),
            "fill_ratio": 0.0,
            "all_fill_ratio": float(all_non_air / max(1, total)),
            "body_fill_ratio": float(body_non_air / max(1, total)),
            "terrain_ratio": float(terrain_non_air / max(1, all_non_air)),
            "bbox_fill": 0.0,
            "bbox_volume": 0.0,
            "span_x": 0.0,
            "span_y": 0.0,
            "span_z": 0.0,
            "footprint": 0.0,
            "footprint_ratio": 0.0,
            "projection_xy_ratio": 0.0,
            "projection_yz_ratio": 0.0,
            "max_projection_ratio": 0.0,
            "horizontal_aspect": 0.0,
            "boundary_touches": 0.0,
            "full_axis_count": 0.0,
            "bottom_support_ratio": 0.0,
            "component_count": 0.0,
            "largest_component": 0.0,
            "largest_component_ratio": 0.0,
        }

    coords = np.argwhere(mask)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    spans = (maxs - mins + 1).astype(np.int64)
    bbox_volume = int(spans[0] * spans[1] * spans[2])
    bbox_fill = float(non_air / max(1, bbox_volume))
    footprint = int(np.unique(coords[:, [0, 2]], axis=0).shape[0])
    projection_xy = int(np.unique(coords[:, [0, 1]], axis=0).shape[0])
    projection_yz = int(np.unique(coords[:, [1, 2]], axis=0).shape[0])
    footprint_ratio = float(footprint / max(1, spans[0] * spans[2]))
    projection_xy_ratio = float(projection_xy / max(1, spans[0] * spans[1]))
    projection_yz_ratio = float(projection_yz / max(1, spans[1] * spans[2]))
    max_projection_ratio = max(footprint_ratio, projection_xy_ratio, projection_yz_ratio)
    horizontal_aspect = float(min(spans[0], spans[2]) / max(1, max(spans[0], spans[2])))
    boundary_touches = int((mins == 0).sum() + (maxs == (np.asarray(mask.shape) - 1)).sum())
    full_axis_count = int((spans >= (np.asarray(mask.shape) - 1)).sum())
    bottom_y = int(mins[1])
    bottom_footprint = int(np.unique(coords[coords[:, 1] == bottom_y][:, [0, 2]], axis=0).shape[0])
    bottom_support_ratio = float(bottom_footprint / max(1, footprint))
    crop = mask[mins[0] : maxs[0] + 1, mins[1] : maxs[1] + 1, mins[2] : maxs[2] + 1]
    comp = connected_component_metrics(crop)

    footprint_score = math.sqrt(ramp(float(spans[0]), 10.0, 34.0) * ramp(float(spans[2]), 10.0, 34.0))
    height_score = ramp(float(spans[1]), 8.0, 30.0)
    if bbox_fill < 0.015:
        density_score = ramp(bbox_fill, 0.005, 0.015) * 0.6
    elif bbox_fill <= 0.45:
        density_score = 1.0
    else:
        density_score = 1.0 - ramp(bbox_fill, 0.45, 0.75)
    support_score = ramp(bottom_support_ratio, 0.015, 0.12)
    compact_components = max(0.0, 1.0 - math.log1p(max(0.0, comp["component_count"] - 1.0)) / math.log(32.0))
    aspect_score = ramp(horizontal_aspect, 0.22, 0.65)
    raw_quality = (
        0.32 * comp["largest_component_ratio"]
        + 0.16 * footprint_score
        + 0.14 * height_score
        + 0.14 * density_score
        + 0.10 * aspect_score
        + 0.08 * support_score
        + 0.06 * compact_components
    )
    projection_penalty = 1.0 - 0.28 * ramp(max_projection_ratio, 0.86, 0.99)
    solid_penalty = 1.0 - 0.30 * ramp(bbox_fill, 0.52, 0.86)
    boundary_penalty = 1.0 - 0.22 * ramp(float(boundary_touches), 2.0, 5.0)
    full_axis_penalty = 1.0 - 0.18 * ramp(float(full_axis_count), 2.0, 3.0)
    aspect_penalty = 0.72 + 0.28 * aspect_score
    quality = raw_quality * projection_penalty * solid_penalty * boundary_penalty * full_axis_penalty * aspect_penalty
    return {
        "quality_score": float(np.clip(quality, 0.0, 1.0)),
        "non_air": float(non_air),
        "all_non_air": float(all_non_air),
        "body_non_air": float(body_non_air),
        "terrain_non_air": float(terrain_non_air),
        "fill_ratio": float(non_air / max(1, total)),
        "all_fill_ratio": float(all_non_air / max(1, total)),
        "body_fill_ratio": float(body_non_air / max(1, total)),
        "terrain_ratio": float(terrain_non_air / max(1, all_non_air)),
        "bbox_fill": bbox_fill,
        "bbox_volume": float(bbox_volume),
        "span_x": float(spans[0]),
        "span_y": float(spans[1]),
        "span_z": float(spans[2]),
        "footprint": float(footprint),
        "footprint_ratio": footprint_ratio,
        "projection_xy_ratio": projection_xy_ratio,
        "projection_yz_ratio": projection_yz_ratio,
        "max_projection_ratio": max_projection_ratio,
        "horizontal_aspect": horizontal_aspect,
        "boundary_touches": float(boundary_touches),
        "full_axis_count": float(full_axis_count),
        "bottom_support_ratio": bottom_support_ratio,
        **comp,
    }


def creative_rank_metrics(dense: np.ndarray, base_metrics: Dict[str, float]) -> Dict[str, float]:
    occ = dense != 0
    if not bool(occ.any()):
        return {
            "creative_rank_score": 0.0,
            "rank_accidental_hole_score": 1.0,
            "rank_local_surface_gap_score": 1.0,
            "rank_broken_surface_score": 1.0,
            "rank_non_box_score": 0.0,
            "rank_overhang_area_ratio": 0.0,
            "rank_silhouette_complexity": 0.0,
            "rank_facade_hole_ratio": 1.0,
            "rank_footprint_rectangularity": 1.0,
            "rank_height_cv": 0.0,
            "rank_asymmetry_score": 0.0,
            "rank_tower_score": 0.0,
        }
    extras = extra_structure_quality_metrics(occ)
    accidental = float(extras.get("accidental_hole_score", 0.0))
    local_gap = float(extras.get("local_surface_gap_score", 0.0))
    broken = float(extras.get("broken_surface_score", 0.0))
    facade_hole = float(extras.get("facade_hole_ratio", 0.0))
    non_box = float(extras.get("non_box_score", 0.0))
    silhouette = float(extras.get("silhouette_complexity", 1.0))
    overhang = float(extras.get("overhang_area_ratio", 0.0))
    rectangularity = float(extras.get("footprint_rectangularity", base_metrics.get("footprint_ratio", 1.0)))
    height_cv = float(extras.get("height_cv", 0.0))
    asymmetry = float(extras.get("asymmetry_score", 0.0))
    tower_score = float(extras.get("tower_score", 0.0))
    lcr = float(base_metrics.get("largest_component_ratio", 0.0))
    component_count = float(base_metrics.get("component_count", 1.0))
    fill = float(base_metrics.get("fill_ratio", 0.0))
    fill_penalty = max(0.0, fill - 0.075) * 4.0
    component_penalty = max(0.0, component_count - 1.0) * 0.08
    score = (
        1.20 * lcr
        + 1.10 * min(0.55, non_box)
        + 0.35 * min(2.0, max(0.0, silhouette - 1.0))
        + 0.65 * min(0.45, overhang)
        - 8.0 * accidental
        - 2.5 * local_gap
        - 4.0 * broken
        - fill_penalty
        - component_penalty
    )
    return {
        "creative_rank_score": float(score),
        "rank_accidental_hole_score": accidental,
        "rank_local_surface_gap_score": local_gap,
        "rank_broken_surface_score": broken,
        "rank_facade_hole_ratio": facade_hole,
        "rank_non_box_score": non_box,
        "rank_silhouette_complexity": silhouette,
        "rank_overhang_area_ratio": overhang,
        "rank_footprint_rectangularity": rectangularity,
        "rank_height_cv": height_cv,
        "rank_asymmetry_score": asymmetry,
        "rank_tower_score": tower_score,
    }


def style_creative_rank_metrics(dense: np.ndarray, base_metrics: Dict[str, float], style: str) -> Dict[str, float]:
    metrics = creative_rank_metrics(dense, base_metrics)
    if not bool((dense != 0).any()):
        metrics["style_creative_rank_score"] = 0.0
        return metrics

    style_key = str(style or "").lower()
    lcr = float(base_metrics.get("largest_component_ratio", 0.0))
    component_count = float(base_metrics.get("component_count", 1.0))
    fill = float(base_metrics.get("fill_ratio", 0.0))
    bbox_fill = float(base_metrics.get("bbox_fill", 0.0))
    span_x = float(base_metrics.get("span_x", 0.0))
    span_y = float(base_metrics.get("span_y", 0.0))
    span_z = float(base_metrics.get("span_z", 0.0))
    horizontal_long = max(span_x, span_z, 1.0)
    horizontal_short = max(1.0, min(span_x if span_x > 0 else 1.0, span_z if span_z > 0 else 1.0))
    vertical_ratio = span_y / horizontal_long
    long_axis_ratio = horizontal_long / horizontal_short

    accidental = float(metrics.get("rank_accidental_hole_score", 0.0))
    local_gap = float(metrics.get("rank_local_surface_gap_score", 0.0))
    broken = float(metrics.get("rank_broken_surface_score", 0.0))
    facade_hole = float(metrics.get("rank_facade_hole_ratio", 0.0))
    non_box = float(metrics.get("rank_non_box_score", 0.0))
    silhouette = float(metrics.get("rank_silhouette_complexity", 1.0))
    silhouette_norm = min(1.0, max(0.0, (silhouette - 1.0) / 1.35))
    overhang = min(1.0, float(metrics.get("rank_overhang_area_ratio", 0.0)) * 2.5)
    rectangularity = float(metrics.get("rank_footprint_rectangularity", 1.0))
    non_rect = min(1.0, max(0.0, (0.96 - rectangularity) / 0.34))
    height_cv = min(1.0, float(metrics.get("rank_height_cv", 0.0)) / 0.55)
    asymmetry = min(1.0, float(metrics.get("rank_asymmetry_score", 0.0)) / 0.45)
    tower = min(1.0, float(metrics.get("rank_tower_score", 0.0)))

    common = (
        1.15 * lcr
        + 0.55 * min(0.65, non_box)
        + 0.25 * silhouette_norm
        - 8.5 * accidental
        - 2.8 * local_gap
        - 4.2 * broken
        - 0.07 * max(0.0, component_count - 1.0)
        - 5.0 * max(0.0, fill - 0.085)
        - 2.2 * max(0.0, 0.006 - fill)
    )

    if style_key == "house":
        towerish_penalty = ramp(vertical_ratio, 0.95, 1.55)
        box_penalty = ramp(rectangularity, 0.84, 0.98) + ramp(bbox_fill, 0.48, 0.72)
        hole_penalty = 1.8 * ramp(accidental, 0.008, 0.035) + 1.2 * ramp(facade_hole, 0.010, 0.040)
        style_bonus = (
            0.95 * non_rect
            + 0.85 * silhouette_norm
            + 0.70 * height_cv
            + 0.65 * asymmetry
            + 0.45 * overhang
            + 0.25 * tower
            - 0.55 * towerish_penalty
            - 0.45 * box_penalty
            - hole_penalty
        )
    elif style_key == "tower":
        tall_bonus = ramp(vertical_ratio, 1.25, 2.10)
        cap_variation = 0.55 * tower + 0.25 * silhouette_norm + 0.20 * height_cv
        squat_penalty = ramp(1.15 - vertical_ratio, 0.0, 0.45)
        box_penalty = 0.45 * ramp(rectangularity, 0.86, 0.98)
        style_bonus = (
            1.15 * tall_bonus
            + 1.00 * cap_variation
            + 0.35 * non_rect
            + 0.25 * overhang
            - 0.70 * squat_penalty
            - box_penalty
        )
    elif style_key == "bridge":
        bridge_long = ramp(long_axis_ratio, 2.0, 3.6)
        low_span_bonus = 1.0 - ramp(vertical_ratio, 0.75, 1.35)
        narrow_penalty = ramp(horizontal_short, 24.0, 38.0)
        style_bonus = (
            1.25 * bridge_long
            + 0.85 * low_span_bonus
            + 0.65 * tower
            + 0.50 * silhouette_norm
            + 0.35 * non_rect
            - 0.45 * narrow_penalty
        )
    elif style_key == "floating":
        style_bonus = 0.80 * non_box + 0.65 * asymmetry + 0.50 * overhang + 0.35 * height_cv
    elif style_key == "treehouse":
        style_bonus = 0.85 * vertical_ratio + 0.65 * overhang + 0.50 * non_rect + 0.35 * silhouette_norm
    elif style_key == "castle":
        style_bonus = 0.70 * tower + 0.60 * non_rect + 0.45 * silhouette_norm + 0.35 * height_cv
    else:
        style_bonus = 0.85 * non_box + 0.45 * silhouette_norm + 0.35 * overhang

    metrics["style_creative_rank_score"] = float(common + style_bonus)
    metrics["rank_vertical_ratio"] = float(vertical_ratio)
    metrics["rank_long_axis_ratio"] = float(long_axis_ratio)
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample Minecraft patch candidates from a latent transformer and VQ-VAE decoder.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument("--prior-checkpoint", type=Path, required=True)
    parser.add_argument("--vqvae-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--condition", choices=FILL_BUCKET_ORDER, default="")
    parser.add_argument("--style", choices=STYLE_ORDER, default="")
    parser.add_argument("--crop-kind", choices=CROP_KIND_ORDER, default="")
    parser.add_argument("--footprint", choices=FOOTPRINT_BUCKET_ORDER, default="")
    parser.add_argument("--height", choices=HEIGHT_BUCKET_ORDER, default="")
    parser.add_argument("--component", choices=COMPONENT_BUCKET_ORDER, default="")
    parser.add_argument("--largest-component", choices=LARGEST_COMPONENT_BUCKET_ORDER, default="")
    parser.add_argument("--bbox-fill", choices=BBOX_FILL_BUCKET_ORDER, default="")
    parser.add_argument("--height-envelope-void", choices=HVOID_BUCKET_ORDER, default="")
    parser.add_argument("--non-box", choices=NON_BOX_BUCKET_ORDER, default="")
    parser.add_argument("--height-cv", choices=HEIGHT_CV_BUCKET_ORDER, default="")
    parser.add_argument("--overhang", choices=OVERHANG_BUCKET_ORDER, default="")
    parser.add_argument("--facade-hole", choices=FACADE_HOLE_BUCKET_ORDER, default="")
    parser.add_argument("--roof-type", choices=ROOF_TYPE_ORDER, default="")
    parser.add_argument("--footprint-type", choices=FOOTPRINT_TYPE_SEMANTIC_ORDER, default="")
    parser.add_argument("--porch", choices=BOOLEAN_BUCKET_ORDER, default="")
    parser.add_argument("--balcony", choices=BOOLEAN_BUCKET_ORDER, default="")
    parser.add_argument("--dormer", choices=BOOLEAN_BUCKET_ORDER, default="")
    parser.add_argument("--chimney", choices=BOOLEAN_BUCKET_ORDER, default="")
    parser.add_argument("--battlement", choices=BOOLEAN_BUCKET_ORDER, default="")
    parser.add_argument("--attached-tower", choices=BOOLEAN_BUCKET_ORDER, default="")
    parser.add_argument("--bridge-arch", choices=BOOLEAN_BUCKET_ORDER, default="")
    parser.add_argument("--floating-island", choices=BOOLEAN_BUCKET_ORDER, default="")
    parser.add_argument("--tree-support", choices=BOOLEAN_BUCKET_ORDER, default="")
    parser.add_argument("--tower-count", choices=COUNT_BUCKET_ORDER, default="")
    parser.add_argument("--bridge-span", choices=BRIDGE_SPAN_ORDER, default="")
    parser.add_argument("--min-fill", type=float, default=0.0)
    parser.add_argument("--max-fill", type=float, default=1.0)
    parser.add_argument("--min-quality", type=float, default=0.0)
    parser.add_argument("--quality-mask", choices=["all", "body"], default="all")
    parser.add_argument("--air-logit-bias", type=float, default=0.0)
    parser.add_argument("--candidate-pool", type=int, default=0)
    parser.add_argument("--sort-by-quality", action="store_true")
    parser.add_argument("--rank-mode", choices=["quality", "creative", "style_creative"], default="quality")
    parser.add_argument("--max-attempts", type=int, default=0)
    parser.add_argument("--panel", type=int, default=260)
    parser.add_argument("--max-points", type=int, default=160_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    vocab_entries, vocab_colors, decoder_vocab_size = load_vocab_for_sampling(args.export_dir, args.vocab_size)
    terrain_vocab_ids = np.asarray(
        [
            idx
            for idx, row in enumerate(vocab_entries)
            if is_terrain_or_nature(str(row.get("representative_state") or row.get("token") or ""))
        ],
        dtype=np.int16,
    )
    latent_summary = load_json(args.latent_dir / "summary.json")
    latent_shape = tuple(int(x) for x in latent_summary["latent_shape"])

    prior_ckpt = torch.load(args.prior_checkpoint, map_location="cpu")
    prior_args = prior_ckpt.get("args", {})
    prior_state = prior_ckpt["model"]
    prior_config = prior_ckpt.get("config", {}) if isinstance(prior_ckpt.get("config", {}), dict) else {}
    config_condition_sizes = (
        prior_config.get("condition_sizes")
        or prior_ckpt.get("condition_sizes")
        or prior_config.get("condition_specs")
        or prior_ckpt.get("condition_specs")
    )
    condition_sizes: list[int] = []
    if isinstance(config_condition_sizes, list) and config_condition_sizes:
        if isinstance(config_condition_sizes[0], dict):
            condition_sizes = [len(row.get("values", [])) for row in config_condition_sizes]
        else:
            condition_sizes = [int(x) for x in config_condition_sizes]
    else:
        idx = 0
        while f"condition_embeds.{idx}.weight" in prior_state:
            condition_sizes.append(int(prior_state[f"condition_embeds.{idx}.weight"].shape[0]))
            idx += 1
    condition_count = int(prior_state["condition_embed.weight"].shape[0]) if "condition_embed.weight" in prior_state else 0
    condition_names = []
    if condition_sizes:
        condition_names = condition_names_from_checkpoint(prior_ckpt, prior_state, condition_sizes)
        if not condition_names:
            raise ValueError(f"could not infer condition names for conditional checkpoint with sizes {condition_sizes}")
        condition_values_from_args(args, condition_names)
    if condition_count > 0 and not args.condition:
        raise ValueError(f"--condition is required for conditional checkpoints; choose one of {FILL_BUCKET_ORDER}")
    prior = LatentTransformerPrior(
        codebook_size=int(latent_summary["codebook_size"]),
        seq_len=int(math.prod(latent_shape)),
        d_model=int(prior_args.get("d_model", 256)),
        layers=int(prior_args.get("layers", 6)),
        heads=int(prior_args.get("heads", 8)),
        dropout=float(prior_args.get("dropout", 0.1)),
        ff_mult=int(prior_args.get("ff_mult", 4)),
        condition_count=condition_count,
        condition_sizes=condition_sizes or None,
    )
    prior.load_state_dict(prior_state)
    prior.to(device)
    prior.eval()

    vq_ckpt = torch.load(args.vqvae_checkpoint, map_location="cpu")
    vq_args = vq_ckpt.get("args", {})
    vqvae = VQVoxelAutoencoder(
        vocab_size=int(vq_args.get("vocab_size", decoder_vocab_size)),
        embed_dim=int(vq_args.get("embed_dim", 20)),
        base_channels=int(vq_args.get("base_channels", 32)),
        latent_channels=int(vq_args.get("latent_channels", 192)),
        codebook_size=int(vq_args.get("codebook_size", latent_summary["codebook_size"])),
        code_dim=int(vq_args.get("code_dim", 192)),
        commitment_weight=float(vq_args.get("commitment_weight", 0.25)),
        quantizer=str(vq_args.get("quantizer", "standard")),
        ema_decay=float(vq_args.get("ema_decay", 0.99)),
        latent_downsample=int(vq_args.get("latent_downsample", 8)),
    )
    vqvae.load_state_dict(vq_ckpt["model"])
    vqvae.to(device)
    vqvae.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidates = []
    attempts = 0
    max_attempts = args.max_attempts if args.max_attempts > 0 else max(args.count * 8, args.count)
    candidate_target = args.candidate_pool if args.candidate_pool > 0 else args.count
    while len(candidates) < candidate_target and attempts < max_attempts:
        current = min(args.batch_size, max_attempts - attempts)
        condition = None
        if condition_sizes:
            condition = condition_tensor_from_args(args, condition_names, current, device)
        elif condition_count > 0:
            condition_id = FILL_BUCKET_ORDER.index(args.condition)
            condition = torch.full((current,), condition_id, dtype=torch.long, device=device)
        codes = sample_codes(prior, current, latent_shape, condition, args.temperature, args.top_k, args.top_p, device)
        pred = decode_codes(vqvae, codes, args.air_logit_bias).detach().cpu().numpy().astype(np.int16, copy=False)
        codes_np = codes.detach().cpu().numpy().astype(np.int16, copy=False)
        for offset in range(current):
            attempts += 1
            dense = pred[offset]
            quality_metrics = structure_quality(dense, terrain_vocab_ids, args.quality_mask)
            fill_ratio = float(quality_metrics["fill_ratio"])
            if fill_ratio < args.min_fill or fill_ratio > args.max_fill:
                continue
            if float(quality_metrics["quality_score"]) < args.min_quality:
                continue
            if args.rank_mode == "creative":
                rank_metrics = creative_rank_metrics(dense, quality_metrics)
            elif args.rank_mode == "style_creative":
                rank_metrics = style_creative_rank_metrics(dense, quality_metrics, args.style)
            else:
                rank_metrics = {}
            candidates.append(
                {
                    "codes": codes_np[offset].copy(),
                    "dense": dense.copy(),
                    "attempt": attempts,
                    **quality_metrics,
                    **rank_metrics,
                }
            )
            if len(candidates) >= candidate_target:
                break

    if args.sort_by_quality:
        sort_key = (
            "style_creative_rank_score"
            if args.rank_mode == "style_creative"
            else "creative_rank_score"
            if args.rank_mode == "creative"
            else "quality_score"
        )
        candidates.sort(key=lambda row: float(row.get(sort_key, row.get("quality_score", 0.0))), reverse=True)
    selected = candidates[: args.count]
    image_paths = []
    rows = []
    code_batches = []
    dense_batches = []
    for idx, item in enumerate(selected):
        dense = item["dense"]
        out_path = args.output_dir / f"sample_{idx:03d}.png"
        title = (
            f"sample={idx} | q={float(item['quality_score']):.3f} | fill={float(item['fill_ratio']):.4f} | "
            f"comp={float(item['largest_component_ratio']):.2f} | span={int(item['span_x'])}x{int(item['span_y'])}x{int(item['span_z'])} | "
            f"condition={args.condition or 'none'}"
        )
        render_generated(dense, vocab_colors, out_path, title, args.panel, args.max_points, args.seed + idx)
        image_paths.append(out_path)
        code_batches.append(item["codes"][None, ...].astype(np.int16, copy=False))
        dense_batches.append(dense[None, ...].astype(np.int16, copy=False))
        row = {
            "image": out_path.name,
            "sample_index": idx,
            "attempt": int(item["attempt"]),
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "condition": args.condition or None,
            "style_condition": args.style or None,
            "crop_kind_condition": args.crop_kind or None,
            "footprint_condition": args.footprint or None,
            "height_condition": args.height or None,
            "component_condition": args.component or None,
            "largest_component_condition": args.largest_component or None,
            "bbox_fill_condition": args.bbox_fill or None,
            "height_envelope_void_condition": args.height_envelope_void or None,
            "non_box_condition": args.non_box or None,
            "height_cv_condition": args.height_cv or None,
            "overhang_condition": args.overhang or None,
            "facade_hole_condition": args.facade_hole or None,
            "roof_type_condition": args.roof_type or None,
            "footprint_type_condition": args.footprint_type or None,
            "porch_condition": args.porch or None,
            "balcony_condition": args.balcony or None,
            "dormer_condition": args.dormer or None,
            "chimney_condition": args.chimney or None,
            "battlement_condition": args.battlement or None,
            "attached_tower_condition": args.attached_tower or None,
            "bridge_arch_condition": args.bridge_arch or None,
            "floating_island_condition": args.floating_island or None,
            "tree_support_condition": args.tree_support or None,
            "tower_count_condition": args.tower_count or None,
            "bridge_span_condition": args.bridge_span or None,
            "condition_values": condition_values_from_args(args, condition_names) if condition_names else {},
        }
        for key, value in item.items():
            if key not in {"codes", "dense"}:
                row[key] = int(value) if key in {"attempt"} else float(value)
        rows.append(row)

    if selected:
        all_codes = np.concatenate(code_batches, axis=0)
        all_dense = np.concatenate(dense_batches, axis=0)
    else:
        all_codes = np.zeros((0, *latent_shape), dtype=np.int16)
        all_dense = np.zeros((0, 64, 64, 64), dtype=np.int16)
    np.savez_compressed(args.output_dir / "samples.npz", codes=all_codes, dense=all_dense)
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png")
    report = {
        "export_dir": str(args.export_dir),
        "latent_dir": str(args.latent_dir),
        "prior_checkpoint": str(args.prior_checkpoint),
        "vqvae_checkpoint": str(args.vqvae_checkpoint),
        "count": args.count,
        "accepted": len(rows),
        "candidate_pool": len(candidates),
        "attempts": attempts,
        "latent_shape": list(latent_shape),
        "decoder_vocab_size": int(vq_args.get("vocab_size", decoder_vocab_size)),
        "vocab_entries_found": int(len(vocab_entries)),
        "sampling": {
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "condition": args.condition or None,
            "style": args.style or None,
            "crop_kind": args.crop_kind or None,
            "footprint": args.footprint or None,
            "height": args.height or None,
            "component": args.component or None,
            "largest_component": args.largest_component or None,
            "bbox_fill": args.bbox_fill or None,
            "height_envelope_void": args.height_envelope_void or None,
            "non_box": args.non_box or None,
            "height_cv": args.height_cv or None,
            "overhang": args.overhang or None,
            "facade_hole": args.facade_hole or None,
            "roof_type": args.roof_type or None,
            "footprint_type": args.footprint_type or None,
            "porch": args.porch or None,
            "balcony": args.balcony or None,
            "dormer": args.dormer or None,
            "chimney": args.chimney or None,
            "battlement": args.battlement or None,
            "attached_tower": args.attached_tower or None,
            "bridge_arch": args.bridge_arch or None,
            "floating_island": args.floating_island or None,
            "tree_support": args.tree_support or None,
            "tower_count": args.tower_count or None,
            "bridge_span": args.bridge_span or None,
            "condition_names": condition_names,
            "condition_values": condition_values_from_args(args, condition_names) if condition_names else {},
            "min_fill": args.min_fill,
            "max_fill": args.max_fill,
            "min_quality": args.min_quality,
            "quality_mask": args.quality_mask,
            "air_logit_bias": args.air_logit_bias,
            "candidate_pool": args.candidate_pool,
            "sort_by_quality": args.sort_by_quality,
            "rank_mode": args.rank_mode,
            "max_attempts": max_attempts,
        },
        "averages": {
            "quality_score": float(np.mean([row["quality_score"] for row in rows])) if rows else 0.0,
            "fill_ratio": float(np.mean([row["fill_ratio"] for row in rows])) if rows else 0.0,
            "non_air": float(np.mean([row["non_air"] for row in rows])) if rows else 0.0,
            "largest_component_ratio": float(np.mean([row["largest_component_ratio"] for row in rows])) if rows else 0.0,
        },
        "samples": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "averages": report["averages"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
