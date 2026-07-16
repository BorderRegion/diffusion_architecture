from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image, ImageDraw

from .preview_recon import make_contact_sheet, render_views
from .sample_factorized_pipeline import (
    decode_occupancy_logits,
    load_material_model,
    load_refiner,
    refiner_logits,
    stage_decode_options,
    surface_mask,
    vocab_colors_from_factorized,
)
from .train_factorized_occupancy import factor_key, read_jsonl, unpack_bool_grid


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def material_features(
    occ_np: np.ndarray,
    surface_channel: bool,
    coord_channels: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    occ = torch.from_numpy(occ_np.astype(np.float32, copy=False)).to(device).unsqueeze(0).unsqueeze(0)
    features = [occ]
    if surface_channel:
        surf = surface_mask(occ_np).astype(np.float32, copy=False)
        features.append(torch.from_numpy(surf).to(device).unsqueeze(0).unsqueeze(0))
    if coord_channels is not None:
        features.append(coord_channels.unsqueeze(0))
    return torch.cat(features, dim=1)


def make_coord_channels(size: int, device: torch.device) -> torch.Tensor:
    axis = torch.linspace(-1.0, 1.0, size, device=device)
    x, y, z = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.stack([x, y, z], dim=0)


def collect_split_samples(factorized_dir: Path, split: str) -> list[tuple[str, int]]:
    samples: list[tuple[str, int]] = []
    for row in read_jsonl(factorized_dir / "shard_manifest.jsonl"):
        if row.get("split") != split:
            continue
        for idx in range(int(row["patches"])):
            samples.append((str(row["shard"]), idx))
    if not samples:
        raise ValueError(f"no samples for split={split!r}")
    return samples


def occupancy_metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    inter = np.logical_and(pred, truth).sum()
    union = np.logical_or(pred, truth).sum()
    tp = inter
    fp = np.logical_and(pred, np.logical_not(truth)).sum()
    fn = np.logical_and(np.logical_not(pred), truth).sum()
    return {
        "occupancy_iou": float(inter / max(1, union)),
        "occupancy_precision": float(tp / max(1, tp + fp)),
        "occupancy_recall": float(tp / max(1, tp + fn)),
        "target_fill": float(truth.mean()),
        "pred_fill": float(pred.mean()),
        "target_non_air": float(truth.sum()),
        "pred_non_air": float(pred.sum()),
    }


def material_metrics(pred_occ: np.ndarray, pred_mat: np.ndarray, target_occ: np.ndarray, target_mat: np.ndarray) -> dict[str, float]:
    target_mask = target_occ
    inter_mask = np.logical_and(pred_occ, target_occ)
    if bool(target_mask.any()):
        target_correct = np.logical_and(inter_mask, pred_mat == target_mat).sum()
        target_acc = float(target_correct / max(1, target_mask.sum()))
    else:
        target_acc = math.nan
    if bool(inter_mask.any()):
        inter_acc = float((pred_mat[inter_mask] == target_mat[inter_mask]).mean())
    else:
        inter_acc = math.nan
    return {
        "material_acc_target_occupied": target_acc,
        "material_acc_intersection": inter_acc,
        "intersection_voxels": float(inter_mask.sum()),
    }


def average_numeric(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key, value in row.items() if isinstance(value, (int, float))})
    out: dict[str, float] = {}
    for key in keys:
        vals = [float(row[key]) for row in rows if key in row and not math.isnan(float(row[key]))]
        if vals:
            out[key] = float(sum(vals) / len(vals))
    return out


def render_comparison(
    target_dense: np.ndarray,
    pred_dense: np.ndarray,
    colors_table: np.ndarray,
    row: dict[str, Any],
    out_path: Path,
    panel: int,
    max_points: int,
    seed: int,
) -> None:
    def view(dense: np.ndarray) -> Image.Image:
        coords = np.argwhere(dense != 0).astype(np.int32, copy=False)
        if len(coords):
            ids = dense[coords[:, 0], coords[:, 1], coords[:, 2]]
            colors = colors_table[ids].astype(np.uint8, copy=False)
        else:
            colors = np.zeros((0, 3), dtype=np.uint8)
        return render_views(coords, colors, panel, max_points, seed)

    left = view(target_dense)
    right = view(pred_dense)
    title_h = 58
    label_h = 22
    gutter = 10
    sheet = Image.new("RGB", (left.width + right.width + gutter, title_h + label_h + max(left.height, right.height)), (238, 238, 236))
    draw = ImageDraw.Draw(sheet)
    if "material_acc_intersection" in row and not math.isnan(float(row["material_acc_intersection"])):
        mat_part = f" | mat@inter={row['material_acc_intersection']:.3f}"
    else:
        mat_part = ""
    title = f"sample={row['sample_index']} | occ_iou={row['occupancy_iou']:.3f}{mat_part} | fill={row['pred_fill']:.3f}/{row['target_fill']:.3f}"
    draw.text((8, 8), title[:170], fill=(35, 35, 35))
    draw.text((8, title_h + 4), "target", fill=(35, 35, 35))
    draw.text((left.width + gutter + 8, title_h + 4), "predicted", fill=(35, 35, 35))
    y = title_h + label_h
    sheet.paste(left, (0, y))
    sheet.paste(right, (left.width + gutter, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


@torch.no_grad()
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate and preview the factorized f8-to-material pipeline on real samples.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-factor", type=int, default=8)
    parser.add_argument("--direct-refiner", type=Path)
    parser.add_argument("--direct-refiner-f8-f1", type=Path)
    parser.add_argument("--refiner-f8-f4", type=Path)
    parser.add_argument("--refiner-f4-f1", type=Path)
    parser.add_argument("--refiner-f4-f2", type=Path)
    parser.add_argument("--refiner-f2-f1", type=Path)
    parser.add_argument("--material-checkpoint", type=Path)
    parser.add_argument("--structure-only", action="store_true")
    parser.add_argument("--split", default="val")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--preview-count", type=int, default=16)
    parser.add_argument("--threshold-f4", type=float, default=0.5)
    parser.add_argument("--threshold-f2", type=float, default=0.5)
    parser.add_argument("--threshold-f1", type=float, default=0.5)
    parser.add_argument(
        "--decode-mode",
        choices=("threshold", "topk-ratio", "topk-linear", "topk-count", "topk-oracle"),
        default="threshold",
    )
    parser.add_argument("--decode-mode-f4", choices=("threshold", "topk-ratio", "topk-linear", "topk-count", "topk-oracle"))
    parser.add_argument("--decode-mode-f2", choices=("threshold", "topk-ratio", "topk-linear", "topk-count", "topk-oracle"))
    parser.add_argument("--decode-mode-f1", choices=("threshold", "topk-ratio", "topk-linear", "topk-count", "topk-oracle"))
    parser.add_argument("--topk-ratio", type=float, default=16.64)
    parser.add_argument("--topk-ratio-f4", type=float)
    parser.add_argument("--topk-ratio-f2", type=float)
    parser.add_argument("--topk-ratio-f1", type=float)
    parser.add_argument("--topk-alpha", type=float, default=16.64)
    parser.add_argument("--topk-beta", type=float, default=0.0)
    parser.add_argument("--topk-count", type=int, default=0)
    parser.add_argument("--restrict-to-budget", action="store_true")
    parser.add_argument("--panel", type=int, default=180)
    parser.add_argument("--max-points", type=int, default=120_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    summary = load_json(args.factorized_dir / "reports" / "summary.json")
    patch_size = int(summary["patch_size"])
    structure_only = bool(args.structure_only or args.material_checkpoint is None)
    if structure_only:
        vocab_size = 0
        colors_table = np.asarray([(255, 255, 255), (94, 92, 87)], dtype=np.uint8)
    else:
        vocab_size = int(summary["material_vocab_actual"])
        colors_table, _ = vocab_colors_from_factorized(args.factorized_dir)

    input_factor = int(args.input_factor)
    if input_factor not in (2, 4, 8):
        raise ValueError("--input-factor must be one of 2, 4, 8")
    direct_refiner_path = args.direct_refiner or args.direct_refiner_f8_f1
    direct_refiner = load_refiner(direct_refiner_path, input_factor, 1, patch_size, device) if direct_refiner_path else None
    ref8_4 = None
    ref4_1 = None
    ref4_2 = None
    ref2_1 = None
    if direct_refiner is None:
        if args.refiner_f4_f1:
            if input_factor not in (4, 8):
                raise ValueError("--refiner-f4-f1 requires --input-factor 4 or 8")
            ref4_1 = load_refiner(args.refiner_f4_f1, 4, 1, patch_size, device)
        if input_factor == 8:
            if not args.refiner_f8_f4:
                raise ValueError("--refiner-f8-f4 is required for f8 cascade evaluation")
            ref8_4 = load_refiner(args.refiner_f8_f4, 8, 4, patch_size, device)
        if ref4_1 is None and input_factor in (4, 8):
            if not args.refiner_f4_f2:
                raise ValueError("--refiner-f4-f2 is required for f4/f8 cascade evaluation")
            ref4_2 = load_refiner(args.refiner_f4_f2, 4, 2, patch_size, device)
        if ref4_1 is None and not args.refiner_f2_f1:
            raise ValueError("--refiner-f2-f1 is required for cascade evaluation")
        if ref4_1 is None:
            ref2_1 = load_refiner(args.refiner_f2_f1, 2, 1, patch_size, device)
    material = None
    material_args: dict[str, Any] = {}
    if not structure_only:
        if args.material_checkpoint is None:
            raise ValueError("--material-checkpoint is required unless --structure-only is set")
        material, material_args = load_material_model(args.material_checkpoint, vocab_size, device)
    surface_channel = bool(material_args.get("surface_channel", False)) if material is not None else False
    coord_channels = None
    if material is not None and not bool(material_args.get("no_coord_channels", False)):
        coord_channels = make_coord_channels(patch_size, device)
    refiner_coord_cache: dict[int, torch.Tensor] = {}

    samples = collect_split_samples(args.factorized_dir, args.split)
    if args.limit and args.limit > 0:
        samples = samples[: int(args.limit)]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    image_paths: list[Path] = []
    cache: dict[str, dict[str, np.ndarray]] = {}
    for sample_index, (shard_rel, local_idx) in enumerate(samples):
        if shard_rel not in cache:
            arrays = np.load(args.factorized_dir / shard_rel, allow_pickle=False)
            try:
                cache[shard_rel] = {key: arrays[key].copy() for key in arrays.files}
            finally:
                arrays.close()
        arrays = cache[shard_rel]
        coarse = unpack_bool_grid(
            arrays[factor_key(input_factor, local_idx)],
            (patch_size // input_factor, patch_size // input_factor, patch_size // input_factor),
        )
        target_occ = unpack_bool_grid(arrays[f"occupancy_bits_{local_idx}"], (patch_size, patch_size, patch_size)).astype(bool)
        coords = arrays[f"coords_{local_idx}"].astype(np.int64, copy=False)
        material_ids = arrays[f"material_ids_{local_idx}"].astype(np.int16, copy=False)
        target_mat = np.full((patch_size, patch_size, patch_size), -1, dtype=np.int16)
        target_dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
        if structure_only:
            target_dense[target_occ] = 1
        elif len(coords):
            target_mat[coords[:, 0], coords[:, 1], coords[:, 2]] = material_ids
            target_dense[coords[:, 0], coords[:, 1], coords[:, 2]] = material_ids + 1

        x = torch.from_numpy(coarse.astype(np.float32, copy=False)).to(device).unsqueeze(0).unsqueeze(0)
        oracle_counts = torch.tensor([int(target_occ.sum())], device=device)
        if direct_refiner is not None:
            logits = refiner_logits(direct_refiner, x, refiner_coord_cache, device)
            pred_occ_np = (
                decode_occupancy_logits(
                    logits,
                    float(args.threshold_f1),
                    args.decode_mode,
                    budget_source=x,
                    topk_ratio=args.topk_ratio,
                    topk_alpha=args.topk_alpha,
                    topk_beta=args.topk_beta,
                    topk_count=args.topk_count,
                    oracle_counts=oracle_counts,
                    restrict_to_budget=args.restrict_to_budget,
                )[0, 0]
                .detach()
                .cpu()
                .numpy()
                .astype(bool)
            )
        else:
            if input_factor == 8:
                if ref8_4 is None:
                    raise RuntimeError("missing f8->f4 refiner")
                stage_input = x
                decode = stage_decode_options(args, "f4")
                x = decode_occupancy_logits(
                    refiner_logits(ref8_4, stage_input, refiner_coord_cache, device),
                    float(args.threshold_f4),
                    decode["decode_mode"],
                    budget_source=stage_input,
                    topk_ratio=decode["topk_ratio"],
                    topk_alpha=decode["topk_alpha"],
                    topk_beta=decode["topk_beta"],
                    topk_count=decode["topk_count"],
                    restrict_to_budget=args.restrict_to_budget,
                )
            if ref4_1 is not None:
                stage_input = x
                logits = refiner_logits(ref4_1, stage_input, refiner_coord_cache, device)
                decode = stage_decode_options(args, "f1")
                pred_occ_np = (
                    decode_occupancy_logits(
                        logits,
                        float(args.threshold_f1),
                        decode["decode_mode"],
                        budget_source=stage_input,
                        topk_ratio=decode["topk_ratio"],
                        topk_alpha=decode["topk_alpha"],
                        topk_beta=decode["topk_beta"],
                        topk_count=decode["topk_count"],
                        oracle_counts=oracle_counts,
                        restrict_to_budget=args.restrict_to_budget,
                    )[0, 0]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(bool)
                )
            else:
                if input_factor in (4, 8):
                    if ref4_2 is None:
                        raise RuntimeError("missing f4->f2 refiner")
                    stage_input = x
                    decode = stage_decode_options(args, "f2")
                    x = decode_occupancy_logits(
                        refiner_logits(ref4_2, stage_input, refiner_coord_cache, device),
                        float(args.threshold_f2),
                        decode["decode_mode"],
                        budget_source=stage_input,
                        topk_ratio=decode["topk_ratio"],
                        topk_alpha=decode["topk_alpha"],
                        topk_beta=decode["topk_beta"],
                        topk_count=decode["topk_count"],
                        restrict_to_budget=args.restrict_to_budget,
                    )
                if ref2_1 is None:
                    raise RuntimeError("missing f2->f1 refiner")
                stage_input = x
                logits = refiner_logits(ref2_1, stage_input, refiner_coord_cache, device)
                decode = stage_decode_options(args, "f1")
                pred_occ_np = (
                    decode_occupancy_logits(
                        logits,
                        float(args.threshold_f1),
                        decode["decode_mode"],
                        budget_source=stage_input,
                        topk_ratio=decode["topk_ratio"],
                        topk_alpha=decode["topk_alpha"],
                        topk_beta=decode["topk_beta"],
                        topk_count=decode["topk_count"],
                        oracle_counts=oracle_counts,
                        restrict_to_budget=args.restrict_to_budget,
                    )[0, 0]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(bool)
                )

        pred_dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
        if material is None:
            pred_mat = np.full((patch_size, patch_size, patch_size), -1, dtype=np.int16)
            pred_dense[pred_occ_np] = 1
        else:
            mat_logits = material(material_features(pred_occ_np, surface_channel, coord_channels, device))[0]
            pred_mat = mat_logits.argmax(dim=0).detach().cpu().numpy().astype(np.int16, copy=False)
            pred_dense[pred_occ_np] = pred_mat[pred_occ_np] + 1

        row = {
            "sample_index": sample_index,
            "shard": shard_rel,
            "local_index": int(local_idx),
            **occupancy_metrics(pred_occ_np, target_occ),
        }
        if material is not None:
            row.update(material_metrics(pred_occ_np, pred_mat, target_occ, target_mat))
        rows.append(row)
        if sample_index < args.preview_count:
            out_path = args.output_dir / f"compare_{sample_index:03d}.png"
            render_comparison(target_dense, pred_dense, colors_table, row, out_path, args.panel, args.max_points, args.seed + sample_index)
            image_paths.append(out_path)

    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png", thumb_width=720)
    report = {
        "factorized_dir": str(args.factorized_dir),
        "output_dir": str(args.output_dir),
        "device": str(device),
        "split": args.split,
        "count": len(rows),
        "input_factor": input_factor,
        "structure_only": structure_only,
        "mode": f"direct_f{input_factor}_f1" if direct_refiner_path else f"cascade_f{input_factor}_to_f1",
        "thresholds": {"f4": args.threshold_f4, "f2": args.threshold_f2, "f1": args.threshold_f1},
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
        "average": average_numeric(rows),
        "samples": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "count": len(rows), "average": report["average"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
