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

from .preview import color_for_state
from .preview_recon import make_contact_sheet, render_views
from .structure_metrics import component_metrics, structure_metrics
from .train_factorized_cell_refiner import CellPatternRefiner, cell_logits_to_dense
from .train_factorized_cell_token_refiner import CellTokenRefiner, cell_token_logits_to_dense
from .train_factorized_coarse_prior import CoarseOccupancyVAE
from .train_factorized_material import MaterialUNet
from .train_factorized_occupancy import OccupancyRefiner


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("checkpoint args must be a dict")
    return args


def load_coarse_model(path: Path, device: torch.device) -> tuple[CoarseOccupancyVAE, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = load_model_args(checkpoint)
    config_dim = int(args.get("grid_size", 0) or 0) ** 3
    if config_dim <= 0:
        factorized_dir = Path(str(args["factorized_dir"]))
        summary = load_json(factorized_dir / "reports" / "summary.json")
        config_dim = (int(summary["patch_size"]) // int(args.get("factor", 8))) ** 3
    model = CoarseOccupancyVAE(config_dim, int(args.get("latent_dim", 32)), int(args.get("hidden_dim", 256))).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, args


def load_refiner(path: Path, input_factor: int, target_factor: int, patch_size: int, device: torch.device) -> OccupancyRefiner:
    checkpoint = torch.load(path, map_location="cpu")
    args = load_model_args(checkpoint)
    if args.get("model_type") == "cell_pattern":
        scale = (patch_size // int(target_factor)) // (patch_size // int(input_factor))
        in_channels = 1 + (3 if bool(args.get("coord_channels", False)) else 0)
        model = CellPatternRefiner(scale, int(args.get("base_channels", 96)), int(args.get("blocks", 6)), in_channels).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        return model
    if args.get("model_type") == "cell_token":
        in_channels = 1 + (3 if bool(args.get("coord_channels", False)) else 0)
        model = CellTokenRefiner(
            int(args.get("token_block", 2)),
            int(args.get("cell_size", 4)),
            int(args.get("base_channels", 128)),
            int(args.get("blocks", 8)),
            in_channels,
        ).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        return model
    scale = (patch_size // int(target_factor)) // (patch_size // int(input_factor))
    in_channels = 1 + (3 if bool(args.get("coord_channels", False)) else 0)
    model = OccupancyRefiner(scale, int(args.get("base_channels", 48)), int(args.get("blocks_per_scale", 2)), in_channels).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def refiner_input(x: torch.Tensor, model: OccupancyRefiner, coord_cache: dict[int, torch.Tensor], device: torch.device) -> torch.Tensor:
    if isinstance(model, CellPatternRefiner):
        expected_channels = int(model.in_channels)
    elif isinstance(model, CellTokenRefiner):
        expected_channels = int(model.in_channels)
    else:
        expected_channels = int(model.net[0].in_channels)
    if expected_channels == x.shape[1]:
        return x
    if expected_channels != x.shape[1] + 3:
        raise ValueError(f"refiner expects {expected_channels} input channels, got {x.shape[1]}")
    size = int(x.shape[-1])
    coords = coord_cache.get(size)
    if coords is None:
        coords = make_coord_channels(size, device)
        coord_cache[size] = coords
    return torch.cat([x, coords.unsqueeze(0).expand(x.shape[0], -1, -1, -1, -1)], dim=1)


def refiner_logits(model: nn.Module, x: torch.Tensor, coord_cache: dict[int, torch.Tensor], device: torch.device) -> torch.Tensor:
    logits = model(refiner_input(x, model, coord_cache, device))
    if isinstance(model, CellPatternRefiner):
        return cell_logits_to_dense(logits, model.cell_scale)
    if isinstance(model, CellTokenRefiner):
        return cell_token_logits_to_dense(logits, x, token_block=model.token_block, cell_size=model.cell_size, as_logits=True)
    return logits


def expand_budget_mask(budget_source: torch.Tensor, target_shape: torch.Size | tuple[int, ...]) -> torch.Tensor:
    mask = budget_source.gt(0.5)
    target_d, target_h, target_w = (int(target_shape[-3]), int(target_shape[-2]), int(target_shape[-1]))
    if tuple(mask.shape[-3:]) == (target_d, target_h, target_w):
        return mask
    scale_d = target_d // int(mask.shape[-3])
    scale_h = target_h // int(mask.shape[-2])
    scale_w = target_w // int(mask.shape[-1])
    if (
        scale_d < 1
        or scale_h < 1
        or scale_w < 1
        or int(mask.shape[-3]) * scale_d != target_d
        or int(mask.shape[-2]) * scale_h != target_h
        or int(mask.shape[-1]) * scale_w != target_w
    ):
        raise ValueError(f"cannot expand budget mask from {tuple(mask.shape[-3:])} to {(target_d, target_h, target_w)}")
    return mask.repeat_interleave(scale_d, dim=-3).repeat_interleave(scale_h, dim=-2).repeat_interleave(scale_w, dim=-1)


def decode_occupancy_logits(
    logits: torch.Tensor,
    threshold: float,
    decode_mode: str = "threshold",
    budget_source: torch.Tensor | None = None,
    topk_ratio: float = 16.64,
    topk_alpha: float = 16.64,
    topk_beta: float = 0.0,
    topk_count: int = 0,
    oracle_counts: torch.Tensor | None = None,
    restrict_to_budget: bool = False,
) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    budget_mask = None
    if restrict_to_budget:
        if budget_source is None:
            raise ValueError("budget restriction requires budget_source")
        budget_mask = expand_budget_mask(budget_source, prob.shape)
    if decode_mode == "threshold":
        pred = prob.ge(float(threshold))
        if budget_mask is not None:
            pred &= budget_mask
        return pred.float()

    batch = int(prob.shape[0])
    if budget_mask is not None:
        prob = prob.masked_fill(~budget_mask, -1.0)
    flat = prob.reshape(batch, -1)
    total = int(flat.shape[1])
    if decode_mode == "topk-ratio":
        if budget_source is None:
            raise ValueError("topk-ratio requires budget_source")
        counts = budget_source.reshape(batch, -1).sum(dim=1).float() * float(topk_ratio)
    elif decode_mode == "topk-linear":
        if budget_source is None:
            raise ValueError("topk-linear requires budget_source")
        counts = budget_source.reshape(batch, -1).sum(dim=1).float() * float(topk_alpha) + float(topk_beta)
    elif decode_mode == "topk-count":
        counts = torch.full((batch,), float(topk_count), device=logits.device)
    elif decode_mode == "topk-oracle":
        if oracle_counts is None:
            raise ValueError("topk-oracle requires oracle_counts")
        counts = oracle_counts.to(device=logits.device, dtype=torch.float32).reshape(batch)
    else:
        raise ValueError(f"unsupported decode mode: {decode_mode!r}")

    counts = counts.round().long().clamp_(0, total)
    if budget_mask is not None:
        available = budget_mask.reshape(batch, -1).sum(dim=1)
        counts = torch.minimum(counts, available)
    out = torch.zeros_like(flat)
    for idx in range(batch):
        k = int(counts[idx].item())
        if k <= 0:
            continue
        top = torch.topk(flat[idx], k, dim=0).indices
        out[idx].scatter_(0, top, 1.0)
    return out.reshape_as(prob)


def stage_decode_options(args: argparse.Namespace, stage: str) -> dict[str, Any]:
    mode = getattr(args, f"decode_mode_{stage}", None)
    if not mode:
        mode = "threshold" if stage in {"f4", "f2"} else args.decode_mode
    ratio = getattr(args, f"topk_ratio_{stage}", None)
    if ratio is None:
        ratio = args.topk_ratio
    return {
        "decode_mode": mode,
        "topk_ratio": float(ratio),
        "topk_alpha": float(args.topk_alpha),
        "topk_beta": float(args.topk_beta),
        "topk_count": int(args.topk_count),
    }


def load_material_model(path: Path, vocab_size: int, device: torch.device) -> tuple[MaterialUNet, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = load_model_args(checkpoint)
    in_channels = 1 + int(bool(args.get("surface_channel", False))) + (0 if bool(args.get("no_coord_channels", False)) else 3)
    model = MaterialUNet(in_channels, vocab_size, int(args.get("base_channels", 32)), int(args.get("blocks", 1))).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, args


def surface_mask(occ: np.ndarray) -> np.ndarray:
    if not occ.any():
        return occ.copy()
    interior = occ.copy()
    for axis in range(3):
        before = np.zeros_like(occ)
        after = np.zeros_like(occ)
        dst = [slice(None)] * 3
        src = [slice(None)] * 3
        dst[axis] = slice(1, None)
        src[axis] = slice(None, -1)
        before[tuple(dst)] = occ[tuple(src)]
        dst = [slice(None)] * 3
        src = [slice(None)] * 3
        dst[axis] = slice(None, -1)
        src[axis] = slice(1, None)
        after[tuple(dst)] = occ[tuple(src)]
        interior &= before & after
    return occ & ~interior


def make_coord_channels(size: int, device: torch.device) -> torch.Tensor:
    axis = torch.linspace(-1.0, 1.0, size, device=device)
    x, y, z = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.stack([x, y, z], dim=0)


def connected_component_metrics(mask: np.ndarray) -> dict[str, float]:
    return component_metrics(mask)


def vocab_colors_from_factorized(factorized_dir: Path) -> tuple[np.ndarray, list[dict[str, Any]]]:
    report = load_json(factorized_dir / "material_vocab_512.json")
    entries = sorted(report["entries"], key=lambda row: int(row["vocab_id"]))
    colors = [(255, 255, 255)]
    for row in entries:
        state = str(row.get("representative_state") or row.get("token") or "minecraft:air")
        colors.append(color_for_state(state))
    return np.asarray(colors, dtype=np.uint8), entries


def enhance_preview_colors(coords: np.ndarray, colors: np.ndarray, dense_shape: tuple[int, ...]) -> np.ndarray:
    if len(coords) == 0:
        return colors.astype(np.uint8, copy=False)
    rgb = colors.astype(np.float32, copy=True)
    default_gray = np.abs(rgb[:, 0] - rgb[:, 1]) <= 5
    default_gray &= np.abs(rgb[:, 1] - rgb[:, 2]) <= 5
    default_gray &= rgb[:, 0] >= 80
    if bool(default_gray.any()):
        y = coords[:, 1].astype(np.float32)
        height = max(1.0, float(dense_shape[1] - 1))
        warm = np.stack(
            [
                92.0 + 80.0 * (y / height),
                122.0 + 64.0 * (y / height),
                150.0 + 28.0 * (1.0 - y / height),
            ],
            axis=1,
        )
        rgb[default_gray] = warm[default_gray]
    depth = coords[:, 0].astype(np.float32) + coords[:, 2].astype(np.float32)
    span = max(1.0, float(depth.max() - depth.min()))
    shade = 0.72 + 0.28 * ((depth - depth.min()) / span)
    rgb *= shade[:, None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def render_sample(
    dense: np.ndarray,
    colors_table: np.ndarray,
    row: dict[str, Any],
    out_path: Path,
    panel: int,
    max_points: int,
    seed: int,
) -> None:
    coords = np.argwhere(dense != 0).astype(np.int32, copy=False)
    if len(coords):
        ids = dense[coords[:, 0], coords[:, 1], coords[:, 2]]
        colors = colors_table[ids].astype(np.uint8, copy=False)
        colors = enhance_preview_colors(coords, colors, dense.shape)
    else:
        colors = np.zeros((0, 3), dtype=np.uint8)
    views = render_views(coords, colors, panel, max_points, seed)
    title_h = 34
    sheet = Image.new("RGB", (views.width, views.height + title_h), (238, 238, 236))
    sheet.paste(views, (0, title_h))
    draw = ImageDraw.Draw(sheet)
    title = (
        f"sample={row['sample_index']} | fill={row['fill_ratio']:.3f} | "
        f"largest={row['largest_component_ratio']:.2f} | comps={row['component_count']:.0f}"
    )
    draw.text((8, 8), title[:120], fill=(35, 35, 35))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


@torch.no_grad()
def sample_pipeline(args: argparse.Namespace) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    factorized_summary = load_json(args.factorized_dir / "reports" / "summary.json")
    patch_size = int(factorized_summary["patch_size"])
    structure_only = bool(args.structure_only or args.material_checkpoint is None)
    if structure_only:
        vocab_size = 0
        colors_table = np.asarray([(255, 255, 255), (94, 92, 87)], dtype=np.uint8)
        vocab_entries: list[dict[str, Any]] = []
    else:
        vocab_size = int(factorized_summary["material_vocab_actual"])
        colors_table, vocab_entries = vocab_colors_from_factorized(args.factorized_dir)

    coarse, coarse_args = load_coarse_model(args.coarse_checkpoint, device)
    grid_size = round(coarse.dim ** (1.0 / 3.0))
    coarse_factor = int(coarse_args.get("factor", 8))
    expected_grid_size = patch_size // coarse_factor
    if grid_size != expected_grid_size:
        raise ValueError(f"coarse checkpoint grid_size={grid_size} does not match factor f{coarse_factor} for patch_size={patch_size}")
    direct_refiner_path = args.direct_refiner or args.direct_refiner_f8_f1
    direct_refiner = load_refiner(direct_refiner_path, coarse_factor, 1, patch_size, device) if direct_refiner_path else None
    ref8_4 = None
    ref4_1 = None
    ref4_2 = None
    ref2_1 = None
    if direct_refiner is None:
        if args.refiner_f4_f1:
            if coarse_factor not in (4, 8):
                raise ValueError("--refiner-f4-f1 requires coarse factor f4 or f8")
            ref4_1 = load_refiner(args.refiner_f4_f1, 4, 1, patch_size, device)
        if coarse_factor == 8:
            if not args.refiner_f8_f4:
                raise ValueError("--refiner-f8-f4 is required for f8 cascade sampling")
            ref8_4 = load_refiner(args.refiner_f8_f4, 8, 4, patch_size, device)
        if ref4_1 is None and coarse_factor in (4, 8):
            if not args.refiner_f4_f2:
                raise ValueError("--refiner-f4-f2 is required for f4/f8 cascade sampling")
            ref4_2 = load_refiner(args.refiner_f4_f2, 4, 2, patch_size, device)
        if ref4_1 is None and coarse_factor in (2, 4, 8):
            if not args.refiner_f2_f1:
                raise ValueError("--refiner-f2-f1 is required for cascade sampling")
            ref2_1 = load_refiner(args.refiner_f2_f1, 2, 1, patch_size, device)
        if coarse_factor not in (2, 4, 8):
            raise ValueError(f"unsupported cascade coarse factor f{coarse_factor}; use --direct-refiner")
    material = None
    material_args: dict[str, Any] = {}
    if not structure_only:
        if args.material_checkpoint is None:
            raise ValueError("--material-checkpoint is required unless --structure-only is set")
        material, material_args = load_material_model(args.material_checkpoint, vocab_size, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dense_samples = []
    rows = []
    image_paths = []
    coord_channels = make_coord_channels(patch_size, device)
    refiner_coord_cache: dict[int, torch.Tensor] = {}
    use_surface = bool(material_args.get("surface_channel", False)) if material is not None else False
    use_coords = not bool(material_args.get("no_coord_channels", False)) if material is not None else False

    z = torch.randn(args.count, coarse.latent_dim, device=device) * float(args.latent_scale)
    coarse_logits = coarse.decode(z)
    coarse_prob = torch.sigmoid(coarse_logits / max(float(args.coarse_temperature), 1e-6))
    coarse_occ = coarse_prob.ge(float(args.coarse_threshold)).float().view(args.count, 1, grid_size, grid_size, grid_size)

    x = coarse_occ
    if direct_refiner is not None:
        logits = refiner_logits(direct_refiner, x, refiner_coord_cache, device)
        decode = stage_decode_options(args, "f1")
        x = decode_occupancy_logits(
            logits,
            float(args.threshold_f1),
            decode["decode_mode"],
            budget_source=coarse_occ,
            topk_ratio=decode["topk_ratio"],
            topk_alpha=decode["topk_alpha"],
            topk_beta=decode["topk_beta"],
            topk_count=decode["topk_count"],
            restrict_to_budget=args.restrict_to_budget,
        )
    else:
        stages = []
        if coarse_factor == 8:
            stages.append(("f4", ref8_4, float(args.threshold_f4)))
        if ref4_1 is not None:
            stages.append(("f1", ref4_1, float(args.threshold_f1)))
        else:
            if coarse_factor in (4, 8):
                stages.append(("f2", ref4_2, float(args.threshold_f2)))
            stages.append(("f1", ref2_1, float(args.threshold_f1)))
        for stage_idx, (stage_name, model, threshold) in enumerate(stages):
            if model is None:
                raise RuntimeError("missing refiner in cascade")
            stage_input = x
            logits = refiner_logits(model, stage_input, refiner_coord_cache, device)
            if stage_idx == len(stages) - 1:
                decode = stage_decode_options(args, stage_name)
                x = decode_occupancy_logits(
                    logits,
                    threshold,
                    decode["decode_mode"],
                    budget_source=stage_input,
                    topk_ratio=decode["topk_ratio"],
                    topk_alpha=decode["topk_alpha"],
                    topk_beta=decode["topk_beta"],
                    topk_count=decode["topk_count"],
                    restrict_to_budget=args.restrict_to_budget,
                )
            else:
                decode = stage_decode_options(args, stage_name)
                x = decode_occupancy_logits(
                    logits,
                    threshold,
                    decode["decode_mode"],
                    budget_source=stage_input,
                    topk_ratio=decode["topk_ratio"],
                    topk_alpha=decode["topk_alpha"],
                    topk_beta=decode["topk_beta"],
                    topk_count=decode["topk_count"],
                    restrict_to_budget=args.restrict_to_budget,
                )

    occ_batch = x[:, 0].detach().cpu().numpy().astype(bool)
    for idx in range(args.count):
        occ_np = occ_batch[idx]
        dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
        if material is None:
            dense[occ_np] = 1
            material_unique = int(bool(occ_np.any()))
        else:
            occ = torch.from_numpy(occ_np.astype(np.float32, copy=False)).to(device).unsqueeze(0).unsqueeze(0)
            features = [occ]
            if use_surface:
                surf_np = surface_mask(occ_np).astype(np.float32, copy=False)
                features.append(torch.from_numpy(surf_np).to(device).unsqueeze(0).unsqueeze(0))
            if use_coords:
                features.append(coord_channels.unsqueeze(0))
            mat_logits = material(torch.cat(features, dim=1))[0]
            mat_pred = mat_logits.argmax(dim=0).detach().cpu().numpy().astype(np.int16, copy=False)
            dense[occ_np] = mat_pred[occ_np] + 1
            material_unique = int(len(np.unique(mat_pred[occ_np]))) if bool(occ_np.any()) else 0
        dense_samples.append(dense)
        fill = float(occ_np.mean())
        metrics = connected_component_metrics(occ_np)
        struct_metrics = structure_metrics(occ_np)
        row = {
            "sample_index": idx,
            "fill_ratio": fill,
            "non_air": int(occ_np.sum()),
            "material_unique": material_unique,
            **metrics,
            **struct_metrics,
        }
        rows.append(row)
        out_path = args.output_dir / f"sample_{idx:03d}.png"
        render_sample(dense, colors_table, row, out_path, args.panel, args.max_points, args.seed + idx)
        image_paths.append(out_path)

    dense_arr = np.stack(dense_samples, axis=0) if dense_samples else np.zeros((0, patch_size, patch_size, patch_size), dtype=np.int16)
    np.savez_compressed(args.output_dir / "samples.npz", dense=dense_arr)
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png", thumb_width=args.thumb_width)
    report = {
        "count": args.count,
        "device": str(device),
        "patch_size": patch_size,
        "coarse_factor": coarse_factor,
        "structure_only": structure_only,
        "dense_encoding": "0=air; 1=occupied structure placeholder"
        if structure_only
        else "0=air; positive value = material_vocab_id + 1",
        "checkpoints": {
            "coarse": str(args.coarse_checkpoint),
            "direct_refiner": str(direct_refiner_path) if direct_refiner_path else None,
            "refiner_f8_f4": str(args.refiner_f8_f4) if args.refiner_f8_f4 else None,
            "refiner_f4_f1": str(args.refiner_f4_f1) if args.refiner_f4_f1 else None,
            "refiner_f4_f2": str(args.refiner_f4_f2) if args.refiner_f4_f2 else None,
            "refiner_f2_f1": str(args.refiner_f2_f1) if args.refiner_f2_f1 else None,
            "material": str(args.material_checkpoint) if args.material_checkpoint else None,
        },
        "thresholds": {
            "coarse": args.coarse_threshold,
            "f4": args.threshold_f4,
            "f2": args.threshold_f2,
            "f1": args.threshold_f1,
        },
        "decode": {
            "mode": args.decode_mode,
            "mode_f4": args.decode_mode_f4,
            "mode_f2": args.decode_mode_f2,
            "mode_f1": args.decode_mode_f1,
            "topk_alpha": args.topk_alpha,
            "topk_beta": args.topk_beta,
            "topk_count": args.topk_count,
            "topk_ratio": args.topk_ratio,
            "topk_ratio_f4": args.topk_ratio_f4,
            "topk_ratio_f2": args.topk_ratio_f2,
            "topk_ratio_f1": args.topk_ratio_f1,
            "restrict_to_budget": args.restrict_to_budget,
        },
        "latent_scale": args.latent_scale,
        "samples": rows,
        "avg_fill_ratio": float(np.mean([row["fill_ratio"] for row in rows])) if rows else 0.0,
        "avg_largest_component_ratio": float(np.mean([row["largest_component_ratio"] for row in rows])) if rows else 0.0,
        "vocab_entries": vocab_entries,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "count": args.count, "avg_fill_ratio": report["avg_fill_ratio"]}, ensure_ascii=False, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample the factorized occupancy/material pipeline.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coarse-checkpoint", type=Path, required=True)
    parser.add_argument("--direct-refiner", type=Path)
    parser.add_argument("--direct-refiner-f8-f1", type=Path)
    parser.add_argument("--refiner-f8-f4", type=Path)
    parser.add_argument("--refiner-f4-f1", type=Path)
    parser.add_argument("--refiner-f4-f2", type=Path)
    parser.add_argument("--refiner-f2-f1", type=Path)
    parser.add_argument("--material-checkpoint", type=Path)
    parser.add_argument("--structure-only", action="store_true")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--latent-scale", type=float, default=1.0)
    parser.add_argument("--coarse-temperature", type=float, default=1.0)
    parser.add_argument("--coarse-threshold", type=float, default=0.5)
    parser.add_argument("--threshold-f4", type=float, default=0.5)
    parser.add_argument("--threshold-f2", type=float, default=0.5)
    parser.add_argument("--threshold-f1", type=float, default=0.5)
    parser.add_argument("--decode-mode", choices=("threshold", "topk-ratio", "topk-linear", "topk-count"), default="threshold")
    parser.add_argument("--decode-mode-f4", choices=("threshold", "topk-ratio", "topk-linear", "topk-count"))
    parser.add_argument("--decode-mode-f2", choices=("threshold", "topk-ratio", "topk-linear", "topk-count"))
    parser.add_argument("--decode-mode-f1", choices=("threshold", "topk-ratio", "topk-linear", "topk-count"))
    parser.add_argument("--topk-ratio", type=float, default=16.64)
    parser.add_argument("--topk-ratio-f4", type=float)
    parser.add_argument("--topk-ratio-f2", type=float)
    parser.add_argument("--topk-ratio-f1", type=float)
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
    return sample_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
