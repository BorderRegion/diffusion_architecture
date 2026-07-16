from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .preview_recon import make_contact_sheet
from .sample_factorized_pipeline import load_refiner, refiner_logits, render_sample
from .structure_metrics import average_numeric, component_metrics, structure_metrics


def load_coarse(samples_npz: Path, input_factor: int) -> np.ndarray:
    arrays = np.load(samples_npz, allow_pickle=False)
    try:
        key = f"coarse_f{int(input_factor)}"
        if key not in arrays.files:
            raise ValueError(f"{samples_npz} does not contain {key}")
        coarse = arrays[key].astype(bool, copy=True)
    finally:
        arrays.close()
    if coarse.ndim != 4:
        raise ValueError(f"expected coarse array with shape (N,D,H,W), got {coarse.shape}")
    return coarse


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in str(value).split(",") if item.strip()]


def tag_float(value: float) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def decode_score(score: np.ndarray, threshold: float) -> np.ndarray:
    return np.asarray(score >= float(threshold), dtype=bool)


def make_variants(
    occ_logits: np.ndarray,
    surface_logits: np.ndarray,
    thresholds: list[float],
    blend_alphas: list[float],
    gate_floors: list[float],
) -> dict[str, np.ndarray]:
    variants: dict[str, np.ndarray] = {}
    occ_prob = 1.0 / (1.0 + np.exp(-occ_logits))
    surface_prob = 1.0 / (1.0 + np.exp(-surface_logits))
    for threshold in thresholds:
        variants[f"occ_t{tag_float(threshold)}"] = decode_score(occ_prob, threshold)
        for alpha in blend_alphas:
            blended = 1.0 / (1.0 + np.exp(-(occ_logits + float(alpha) * surface_logits)))
            variants[f"logitblend_a{tag_float(alpha)}_t{tag_float(threshold)}"] = decode_score(blended, threshold)
        for floor in gate_floors:
            gated = occ_prob * (float(floor) + (1.0 - float(floor)) * surface_prob)
            variants[f"softgate_f{tag_float(floor)}_t{tag_float(threshold)}"] = decode_score(gated, threshold)
    return variants


def summarize_variant(name: str, masks: list[np.ndarray]) -> dict[str, Any]:
    rows = []
    for idx, mask in enumerate(masks):
        rows.append({"sample_index": idx, **component_metrics(mask), **structure_metrics(mask)})
    return {"variant": name, "count": len(rows), "average": average_numeric(rows), "samples": rows}


@torch.no_grad()
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate soft occupancy/surface-logit blending on generated coarse samples.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--occupancy-refiner", type=Path, required=True)
    parser.add_argument("--surface-refiner", type=Path, required=True)
    parser.add_argument("--input-factor", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--thresholds", default="0.45,0.5,0.55")
    parser.add_argument("--blend-alphas", default="0.25,0.5,0.75,1.0")
    parser.add_argument("--gate-floors", default="0.4,0.5,0.6,0.7")
    parser.add_argument("--preview-count", type=int, default=16)
    parser.add_argument("--sample-batch-size", type=int, default=4)
    parser.add_argument("--panel", type=int, default=220)
    parser.add_argument("--thumb-width", type=int, default=360)
    parser.add_argument("--max-points", type=int, default=120_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    coarse = load_coarse(args.samples_npz, args.input_factor)
    occ_refiner = load_refiner(args.occupancy_refiner, args.input_factor, 1, args.patch_size, device)
    surface_refiner = load_refiner(args.surface_refiner, args.input_factor, 1, args.patch_size, device)
    thresholds = parse_float_list(args.thresholds)
    blend_alphas = parse_float_list(args.blend_alphas)
    gate_floors = parse_float_list(args.gate_floors)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows_by_variant: dict[str, list[np.ndarray]] = {}
    refiner_coord_cache: dict[int, torch.Tensor] = {}
    batch_size = int(args.sample_batch_size) if int(args.sample_batch_size) > 0 else len(coarse)
    for start in range(0, len(coarse), batch_size):
        chunk = coarse[start : start + batch_size]
        x = torch.from_numpy(chunk.astype(np.float32, copy=False)).to(device).unsqueeze(1)
        occ_logits = refiner_logits(occ_refiner, x, refiner_coord_cache, device)[:, 0].detach().cpu().numpy()
        surface_logits = refiner_logits(surface_refiner, x, refiner_coord_cache, device)[:, 0].detach().cpu().numpy()
        variants = make_variants(occ_logits, surface_logits, thresholds, blend_alphas, gate_floors)
        for name, masks in variants.items():
            rows_by_variant.setdefault(name, [])
            rows_by_variant[name].extend([row.astype(bool, copy=False) for row in masks])

    colors_table = np.asarray([(255, 255, 255), (94, 92, 87)], dtype=np.uint8)
    summary_rows = []
    for name, masks in sorted(rows_by_variant.items()):
        out_dir = args.output_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)
        report = summarize_variant(name, masks)
        dense_arr = np.stack([mask.astype(np.int16, copy=False) for mask in masks], axis=0) if masks else np.zeros((0, args.patch_size, args.patch_size, args.patch_size), dtype=np.int16)
        np.savez_compressed(out_dir / "samples.npz", dense=dense_arr)
        image_paths = []
        for idx, mask in enumerate(masks[: int(args.preview_count)]):
            dense = np.zeros(mask.shape, dtype=np.int16)
            dense[mask] = 1
            out_path = out_dir / f"sample_{idx:03d}.png"
            render_sample(dense, colors_table, report["samples"][idx], out_path, args.panel, args.max_points, args.seed + idx)
            image_paths.append(out_path)
        make_contact_sheet(image_paths, out_dir / "contact_sheet.png", thumb_width=args.thumb_width)
        (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary_rows.append({"variant": name, **report["average"]})
    (args.output_dir / "summary_all.json").write_text(json.dumps(summary_rows, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "variants": summary_rows}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
