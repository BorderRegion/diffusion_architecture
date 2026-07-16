from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .evaluate_factorized_pipeline import occupancy_metrics, render_comparison
from .preview_recon import make_contact_sheet
from .sample_factorized_pipeline import decode_occupancy_logits, load_refiner, refiner_logits
from .structure_metrics import average_numeric, component_metrics, structure_metrics, surface_mask
from .train_factorized_occupancy import factor_key, read_jsonl, unpack_bool_grid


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


def combine_surface_guidance(occ_pred: np.ndarray, surface_pred: np.ndarray, mode: str) -> np.ndarray:
    occ = np.asarray(occ_pred, dtype=bool)
    surf = np.asarray(surface_pred, dtype=bool)
    if mode == "occupancy-only":
        return occ
    if mode == "surface-only":
        return occ & surf
    if mode == "geom-or-surface":
        return occ & (surface_mask(occ) | surf)
    if mode == "geom-and-surface":
        return occ & surface_mask(occ) & surf
    raise ValueError(f"unknown combine mode: {mode!r}")


@torch.no_grad()
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate occupancy f2->f1 decoding with an auxiliary surface refiner.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--occupancy-refiner", type=Path, required=True)
    parser.add_argument("--surface-refiner", type=Path, required=True)
    parser.add_argument("--input-factor", type=int, default=2)
    parser.add_argument("--split", default="val")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--preview-count", type=int, default=24)
    parser.add_argument("--occ-threshold", type=float, default=0.5)
    parser.add_argument("--surface-thresholds", default="0.35,0.45,0.55,0.65")
    parser.add_argument("--combine-modes", default="occupancy-only,surface-only,geom-or-surface")
    parser.add_argument("--panel", type=int, default=180)
    parser.add_argument("--max-points", type=int, default=120_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)

    summary = json.loads((args.factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    patch_size = int(summary["patch_size"])
    input_factor = int(args.input_factor)
    input_size = patch_size // input_factor
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    occ_refiner = load_refiner(args.occupancy_refiner, input_factor, 1, patch_size, device)
    surface_refiner = load_refiner(args.surface_refiner, input_factor, 1, patch_size, device)
    thresholds = [float(item.strip()) for item in str(args.surface_thresholds).split(",") if item.strip()]
    modes = [item.strip() for item in str(args.combine_modes).split(",") if item.strip()]
    samples = collect_split_samples(args.factorized_dir, args.split)
    if args.limit and args.limit > 0:
        samples = samples[: int(args.limit)]
    colors_table = np.asarray([(255, 255, 255), (94, 92, 87)], dtype=np.uint8)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cache: dict[str, dict[str, np.ndarray]] = {}
    rows_by_variant: dict[str, list[dict[str, Any]]] = {f"{mode}_t{int(round(th * 100)):03d}": [] for mode in modes for th in thresholds}
    image_paths_by_variant: dict[str, list[Path]] = {key: [] for key in rows_by_variant}
    refiner_coord_cache: dict[int, torch.Tensor] = {}

    for sample_index, (shard_rel, local_idx) in enumerate(samples):
        if shard_rel not in cache:
            arrays = np.load(args.factorized_dir / shard_rel, allow_pickle=False)
            try:
                cache[shard_rel] = {key: arrays[key].copy() for key in arrays.files}
            finally:
                arrays.close()
        arrays = cache[shard_rel]
        coarse = unpack_bool_grid(arrays[factor_key(input_factor, local_idx)], (input_size, input_size, input_size))
        target_occ = unpack_bool_grid(arrays[f"occupancy_bits_{local_idx}"], (patch_size, patch_size, patch_size)).astype(bool)
        target_dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
        target_dense[target_occ] = 1

        x = torch.from_numpy(coarse.astype(np.float32, copy=False)).to(device).unsqueeze(0).unsqueeze(0)
        occ_logits = refiner_logits(occ_refiner, x, refiner_coord_cache, device)
        surface_logits = refiner_logits(surface_refiner, x, refiner_coord_cache, device)
        occ_pred = (
            decode_occupancy_logits(occ_logits, float(args.occ_threshold), "threshold", budget_source=x, restrict_to_budget=False)[0, 0]
            .detach()
            .cpu()
            .numpy()
            .astype(bool)
        )
        surface_prob = torch.sigmoid(surface_logits)[0, 0].detach().cpu().numpy()

        for mode in modes:
            for threshold in thresholds:
                variant = f"{mode}_t{int(round(threshold * 100)):03d}"
                pred_occ = combine_surface_guidance(occ_pred, surface_prob >= float(threshold), mode)
                row = {
                    "sample_index": sample_index,
                    "shard": shard_rel,
                    "local_index": int(local_idx),
                    "combine_mode": mode,
                    "surface_threshold": float(threshold),
                    **occupancy_metrics(pred_occ, target_occ),
                    **component_metrics(pred_occ),
                    **structure_metrics(pred_occ),
                }
                rows_by_variant[variant].append(row)
                if sample_index < args.preview_count:
                    pred_dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
                    pred_dense[pred_occ] = 1
                    out_path = args.output_dir / variant / f"compare_{sample_index:03d}.png"
                    render_comparison(target_dense, pred_dense, colors_table, row, out_path, args.panel, args.max_points, args.seed + sample_index)
                    image_paths_by_variant[variant].append(out_path)

    summary_rows = []
    for variant, rows in rows_by_variant.items():
        variant_dir = args.output_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        make_contact_sheet(image_paths_by_variant[variant], variant_dir / "contact_sheet.png", thumb_width=720)
        avg = average_numeric(rows)
        report = {
            "variant": variant,
            "count": len(rows),
            "device": str(device),
            "factorized_dir": str(args.factorized_dir),
            "occupancy_refiner": str(args.occupancy_refiner),
            "surface_refiner": str(args.surface_refiner),
            "average": avg,
            "samples": rows,
        }
        (variant_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary_rows.append({"variant": variant, **avg})
    (args.output_dir / "summary_all.json").write_text(json.dumps(summary_rows, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "variants": len(summary_rows), "summary": summary_rows}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
