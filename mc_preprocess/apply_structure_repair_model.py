from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .evaluate_structure_quality import evaluate_set, extra_structure_quality_metrics
from .repair_generated_structures import load_colors, load_dense, load_summary, make_contact_sheet, render_sample_light
from .structure_metrics import average_numeric, component_metrics, postprocess_occupancy_mask, structure_metrics
from .train_structure_repair_model import StructureRepairUNet, build_repair_features


def checkpoint_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("checkpoint args must be a dict")
    return args


def load_model(path: Path, device: torch.device) -> tuple[StructureRepairUNet, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = checkpoint_args(checkpoint)
    input_channels = 4 + (3 if bool(args.get("coord_channels", True)) else 0)
    model = StructureRepairUNet(input_channels, int(args.get("base_channels", 24))).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, args


def apply_one(
    dense: np.ndarray,
    model: StructureRepairUNet,
    model_args: dict[str, Any],
    device: torch.device,
    threshold: float,
    max_add_ratio: float,
    max_remove_ratio: float,
    keep_original_materials: bool,
) -> np.ndarray:
    original = np.asarray(dense, dtype=np.int16)
    occ = original != 0
    if not bool(occ.any()):
        return original.copy()
    features = build_repair_features(
        occ,
        coord_channels=bool(model_args.get("coord_channels", True)),
        close_iters=int(model_args.get("close_hint_iters", 1)),
    )
    x = torch.from_numpy(features[None, ...]).to(device)
    with torch.no_grad():
        prob = model(x).sigmoid().squeeze(0).squeeze(0).detach().cpu().numpy()
    pred = prob >= float(threshold)
    original_count = int(occ.sum())
    add_mask = pred & ~occ
    remove_mask = occ & ~pred
    max_add = int(round(float(max_add_ratio) * max(1, original_count)))
    max_remove = int(round(float(max_remove_ratio) * max(1, original_count)))
    if add_mask.sum() > max_add:
        add_scores = prob[add_mask]
        cutoff = np.partition(add_scores, -max_add)[-max_add] if max_add > 0 else 2.0
        add_mask &= prob >= float(cutoff)
    if remove_mask.sum() > max_remove:
        remove_scores = 1.0 - prob[remove_mask]
        cutoff = np.partition(remove_scores, -max_remove)[-max_remove] if max_remove > 0 else 2.0
        remove_mask &= (1.0 - prob) >= float(cutoff)
    repaired = occ.copy()
    repaired[add_mask] = True
    repaired[remove_mask] = False
    repaired = postprocess_occupancy_mask(repaired, keep_components_count=1, min_component_voxels=64, fill_voids_voxels=32, close_iters=0)

    out = np.zeros_like(original)
    kept = repaired & occ
    out[kept] = original[kept] if keep_original_materials else mode_material_value(original, occ)
    fill_value = mode_material_value(original, occ)
    new_mask = repaired & ~occ
    out[new_mask] = fill_value
    return out


def mode_material_value(dense: np.ndarray, mask: np.ndarray) -> int:
    values = dense[mask]
    values = values[values > 0]
    if values.size == 0:
        return 1
    counts = np.bincount(values.astype(np.int64, copy=False))
    return int(counts.argmax())


def summarize(name: str, dense_rows: np.ndarray) -> dict[str, Any]:
    rows = []
    for idx, dense in enumerate(dense_rows):
        mask = dense != 0
        rows.append(
            {
                "sample_index": idx,
                "material_unique": int(len(np.unique(dense[mask]))) if bool(mask.any()) else 0,
                **component_metrics(mask),
                **structure_metrics(mask),
                **extra_structure_quality_metrics(mask),
            }
        )
    return {"variant": name, "count": int(len(rows)), "samples": rows, "average": average_numeric(rows)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply a learned structure repair model to generated dense samples.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", default="learned_repair")
    parser.add_argument("--factorized-dir", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-add-ratio", type=float, default=0.08)
    parser.add_argument("--max-remove-ratio", type=float, default=0.03)
    parser.add_argument("--replace-materials", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--preview-count", type=int, default=8)
    parser.add_argument("--panel", type=int, default=260)
    parser.add_argument("--thumb-width", type=int, default=460)
    parser.add_argument("--max-points", type=int, default=140_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, model_args = load_model(args.checkpoint, device)
    dense = load_dense(args.samples_npz)
    source_summary = load_summary(args.summary)
    repaired = np.stack(
        [
            apply_one(
                row,
                model,
                model_args,
                device,
                float(args.threshold),
                float(args.max_add_ratio),
                float(args.max_remove_ratio),
                keep_original_materials=not bool(args.replace_materials),
            )
            for row in dense
        ],
        axis=0,
    ).astype(np.int16, copy=False)

    out_dir = args.output_dir / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "samples.npz", dense=repaired)
    report = summarize(args.variant, repaired)
    payload = {
        "source_samples_npz": str(args.samples_npz),
        "source_summary": str(args.summary) if args.summary else None,
        "source_average": source_summary.get("average") if isinstance(source_summary, dict) else None,
        "checkpoint": str(args.checkpoint),
        "threshold": float(args.threshold),
        "max_add_ratio": float(args.max_add_ratio),
        "max_remove_ratio": float(args.max_remove_ratio),
        "model_args": model_args,
        **report,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    colors_table, vocab_entries = load_colors(args.factorized_dir, int(repaired.max()) if repaired.size else 0)
    image_paths = []
    for idx, row in enumerate(repaired[: int(args.preview_count)]):
        out_path = out_dir / f"sample_{idx:03d}.png"
        render_sample_light(row, colors_table, report["samples"][idx], out_path, int(args.panel), int(args.max_points), int(args.seed) + idx)
        image_paths.append(out_path)
    make_contact_sheet(image_paths, out_dir / "contact_sheet.png", thumb_width=int(args.thumb_width))
    quality_dir = out_dir / "structure_quality"
    evaluate_set(args.variant, out_dir / "samples.npz", out_dir / "summary.json", quality_dir, int(args.preview_count), 460, int(args.seed) + 10_000)
    summary_row = {"variant": args.variant, **report["average"], "quality_dir": str(quality_dir / args.variant)}
    (args.output_dir / "summary_all.json").write_text(json.dumps([summary_row], ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "summary": summary_row}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
