from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .annotate_structure_roles import annotate_roles
from .build_scaffold_refiner_pairs import boxify_sample
from .evaluate_structure_quality import extra_structure_quality_metrics
from .repair_generated_structures import load_colors, load_dense, load_summary, make_contact_sheet, render_sample_light
from .structure_metrics import average_numeric, component_metrics, postprocess_occupancy_mask, structure_metrics
from .train_role_aware_structure_repair_model import RoleAwareStructureRepairUNet
from .train_structure_repair_model import build_repair_features


def checkpoint_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("checkpoint args must be a dict")
    return args


def load_model(path: Path, device: torch.device) -> tuple[RoleAwareStructureRepairUNet, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = checkpoint_args(checkpoint)
    role_names = checkpoint.get("role_names") or []
    input_channels = 4 + (3 if bool(args.get("coord_channels", True)) else 0)
    model = RoleAwareStructureRepairUNet(input_channels, int(args.get("base_channels", 24)), len(role_names) or 12).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, args


def mode_material_value(dense: np.ndarray, mask: np.ndarray) -> int:
    values = dense[mask]
    values = values[values > 0]
    if values.size == 0:
        return 1
    counts = np.bincount(values.astype(np.int64, copy=False))
    return int(counts.argmax())


def materialize_mask(source: np.ndarray, scaffold: np.ndarray, refined: np.ndarray) -> np.ndarray:
    original = np.asarray(source, dtype=np.int16)
    refined_mask = np.asarray(refined, dtype=bool)
    scaffold_mask = np.asarray(scaffold != 0, dtype=bool)
    original_mask = original != 0
    out = np.zeros_like(original)
    keep_original = refined_mask & original_mask
    out[keep_original] = original[keep_original]
    keep_scaffold = refined_mask & ~original_mask & scaffold_mask
    out[keep_scaffold] = scaffold[keep_scaffold]
    fill_value = mode_material_value(original, original_mask)
    out[refined_mask & (out == 0)] = fill_value
    return out.astype(np.int16, copy=False)


def apply_one(
    dense: np.ndarray,
    model: RoleAwareStructureRepairUNet,
    model_args: dict[str, Any],
    device: torch.device,
    *,
    threshold: float,
    min_source_keep_ratio: float,
    max_add_ratio: float,
    post_keep_components: int,
    post_min_component_voxels: int,
    post_fill_voids: int,
    post_close_iters: int,
    roof_flatten_quantile: float,
    footprint_close_iters: int,
    keep_openings: bool,
    keep_overhangs: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    source = np.asarray(dense, dtype=np.int16)
    roles = annotate_roles(source)
    scaffold = boxify_sample(
        source,
        roles,
        roof_flatten_quantile=float(roof_flatten_quantile),
        footprint_close_iters=int(footprint_close_iters),
        strip_overhangs=not bool(keep_overhangs),
        keep_openings=bool(keep_openings),
    )
    scaffold_mask = scaffold != 0
    source_mask = source != 0
    if not bool(scaffold_mask.any()):
        return source.copy(), scaffold.copy(), {"scaffold_fill_ratio": 0.0, "pred_fill_ratio": 0.0}

    features = build_repair_features(
        scaffold_mask,
        coord_channels=bool(model_args.get("coord_channels", True)),
        close_iters=int(model_args.get("close_hint_iters", 1)),
    )
    with torch.no_grad():
        x = torch.from_numpy(features[None, ...]).to(device)
        occ_logits, _role_logits = model(x)
        occ_prob = occ_logits.sigmoid().squeeze(0).squeeze(0).detach().cpu().numpy()
    pred = occ_prob >= float(threshold)

    # Keep enough of the source building so the refiner cannot hollow out a
    # generated sample by over-trusting sparse procedural targets.
    if float(min_source_keep_ratio) > 0 and bool(source_mask.any()):
        missing_source = source_mask & ~pred
        max_remove = int(round((1.0 - float(min_source_keep_ratio)) * int(source_mask.sum())))
        if int(missing_source.sum()) > max_remove:
            remove_scores = 1.0 - occ_prob[missing_source]
            cutoff = np.partition(remove_scores, -max_remove)[-max_remove] if max_remove > 0 else 2.0
            pred[missing_source & ((1.0 - occ_prob) < float(cutoff))] = True

    if float(max_add_ratio) >= 0 and bool(scaffold_mask.any()):
        add_mask = pred & ~scaffold_mask
        max_add = int(round(float(max_add_ratio) * int(scaffold_mask.sum())))
        if int(add_mask.sum()) > max_add:
            add_scores = occ_prob[add_mask]
            cutoff = np.partition(add_scores, -max_add)[-max_add] if max_add > 0 else 2.0
            pred[add_mask & (occ_prob < float(cutoff))] = False

    refined_mask = postprocess_occupancy_mask(
        pred,
        keep_components_count=int(post_keep_components),
        min_component_voxels=int(post_min_component_voxels),
        fill_voids_voxels=int(post_fill_voids),
        close_iters=int(post_close_iters),
    )
    out = materialize_mask(source, scaffold, refined_mask)
    src_count = int(source_mask.sum())
    scaf_count = int(scaffold_mask.sum())
    refined_count = int(refined_mask.sum())
    metrics = {
        "source_fill_ratio": float(source_mask.mean()),
        "scaffold_fill_ratio": float(scaffold_mask.mean()),
        "pred_fill_ratio": float(pred.mean()),
        "source_to_scaffold_add_ratio": float((scaffold_mask & ~source_mask).sum() / max(1, src_count)),
        "source_to_scaffold_remove_ratio": float((source_mask & ~scaffold_mask).sum() / max(1, src_count)),
        "refined_vs_source_add_ratio": float((refined_mask & ~source_mask).sum() / max(1, src_count)),
        "refined_vs_source_remove_ratio": float((source_mask & ~refined_mask).sum() / max(1, src_count)),
        "refined_vs_scaffold_add_ratio": float((refined_mask & ~scaffold_mask).sum() / max(1, scaf_count)),
        "refined_vs_scaffold_remove_ratio": float((scaffold_mask & ~refined_mask).sum() / max(1, scaf_count)),
        "refined_to_scaffold_fill_ratio": float(refined_count / max(1, scaf_count)),
    }
    return out, scaffold, metrics


def summarize(dense_rows: np.ndarray, edit_rows: list[dict[str, float]]) -> dict[str, Any]:
    rows = []
    for idx, dense in enumerate(dense_rows):
        mask = dense != 0
        row = {
            "sample_index": idx,
            "material_unique": int(len(np.unique(dense[mask]))) if bool(mask.any()) else 0,
            **component_metrics(mask),
            **structure_metrics(mask),
            **extra_structure_quality_metrics(mask),
        }
        if idx < len(edit_rows):
            row.update(edit_rows[idx])
        rows.append(row)
    return {"count": int(len(rows)), "samples": rows, "average": average_numeric(rows)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply a scaffold-first role-aware refiner to generated dense samples.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", default="scaffold_refiner")
    parser.add_argument("--factorized-dir", type=Path)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--min-source-keep-ratio", type=float, default=0.92)
    parser.add_argument("--max-add-ratio", type=float, default=0.08)
    parser.add_argument("--post-keep-components", type=int, default=1)
    parser.add_argument("--post-min-component-voxels", type=int, default=64)
    parser.add_argument("--post-fill-voids", type=int, default=48)
    parser.add_argument("--post-close-iters", type=int, default=0)
    parser.add_argument("--roof-flatten-quantile", type=float, default=0.72)
    parser.add_argument("--footprint-close-iters", type=int, default=1)
    parser.add_argument("--keep-openings", action="store_true")
    parser.add_argument("--keep-overhangs", action="store_true")
    parser.add_argument("--preview-count", type=int, default=8)
    parser.add_argument("--panel", type=int, default=320)
    parser.add_argument("--thumb-width", type=int, default=680)
    parser.add_argument("--max-points", type=int, default=180_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, model_args = load_model(args.checkpoint, device)
    dense = load_dense(args.samples_npz)
    source_summary = load_summary(args.summary)

    outputs: list[np.ndarray] = []
    scaffolds: list[np.ndarray] = []
    edit_rows: list[dict[str, float]] = []
    for row in dense:
        out, scaffold, metrics = apply_one(
            row,
            model,
            model_args,
            device,
            threshold=float(args.threshold),
            min_source_keep_ratio=float(args.min_source_keep_ratio),
            max_add_ratio=float(args.max_add_ratio),
            post_keep_components=int(args.post_keep_components),
            post_min_component_voxels=int(args.post_min_component_voxels),
            post_fill_voids=int(args.post_fill_voids),
            post_close_iters=int(args.post_close_iters),
            roof_flatten_quantile=float(args.roof_flatten_quantile),
            footprint_close_iters=int(args.footprint_close_iters),
            keep_openings=bool(args.keep_openings),
            keep_overhangs=bool(args.keep_overhangs),
        )
        outputs.append(out)
        scaffolds.append(scaffold)
        edit_rows.append(metrics)

    out_np = np.stack(outputs, axis=0).astype(np.int16, copy=False)
    scaffold_np = np.stack(scaffolds, axis=0).astype(np.int16, copy=False)
    report = summarize(out_np, edit_rows)
    out_dir = args.output_dir / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "samples.npz", dense=out_np)
    np.savez_compressed(out_dir / "scaffold_samples.npz", dense=scaffold_np)
    payload = {
        "source_samples_npz": str(args.samples_npz),
        "source_summary": str(args.summary) if args.summary else None,
        "source_average": source_summary.get("average") if isinstance(source_summary, dict) else None,
        "checkpoint": str(args.checkpoint),
        "variant": str(args.variant),
        "threshold": float(args.threshold),
        "min_source_keep_ratio": float(args.min_source_keep_ratio),
        "max_add_ratio": float(args.max_add_ratio),
        "postprocess": {
            "post_keep_components": int(args.post_keep_components),
            "post_min_component_voxels": int(args.post_min_component_voxels),
            "post_fill_voids": int(args.post_fill_voids),
            "post_close_iters": int(args.post_close_iters),
        },
        "boxify": {
            "roof_flatten_quantile": float(args.roof_flatten_quantile),
            "footprint_close_iters": int(args.footprint_close_iters),
            "keep_openings": bool(args.keep_openings),
            "keep_overhangs": bool(args.keep_overhangs),
        },
        **report,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    colors_table, _ = load_colors(args.factorized_dir, int(out_np.max()) if out_np.size else 0)
    image_paths: list[Path] = []
    scaffold_paths: list[Path] = []
    for idx, row in enumerate(out_np[: int(args.preview_count)]):
        out_path = out_dir / f"sample_{idx:03d}.png"
        render_sample_light(row, colors_table, report["samples"][idx], out_path, int(args.panel), int(args.max_points), int(args.seed) + idx)
        image_paths.append(out_path)
        scaffold_path = out_dir / f"scaffold_{idx:03d}.png"
        render_sample_light(scaffold_np[idx], colors_table, report["samples"][idx], scaffold_path, int(args.panel), int(args.max_points), int(args.seed) + 1000 + idx)
        scaffold_paths.append(scaffold_path)
    make_contact_sheet(image_paths, out_dir / "contact_sheet.png", thumb_width=int(args.thumb_width))
    make_contact_sheet(scaffold_paths, out_dir / "scaffold_contact_sheet.png", thumb_width=int(args.thumb_width))
    summary_row = {"variant": args.variant, **report["average"], "output_dir": str(out_dir)}
    print(json.dumps({"output_dir": str(out_dir), "summary": summary_row}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
