from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .preview_recon import make_contact_sheet
from .sample_factorized_pipeline import render_sample
from .structure_metrics import average_numeric, component_metrics, structure_metrics
from .train_factorized_cell_refiner import cell_logits_to_dense
from .train_factorized_denoise_transformer_refiner import (
    DenoiseCellTransformerRefiner,
    denoise_features,
    load_joint_refiner,
)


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


def summarize_variant(name: str, masks: list[np.ndarray]) -> dict[str, Any]:
    rows = []
    for idx, mask in enumerate(masks):
        rows.append({"sample_index": idx, **component_metrics(mask), **structure_metrics(mask)})
    return {"variant": name, "count": len(rows), "average": average_numeric(rows), "samples": rows}


def checkpoint_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("checkpoint args must be a dict")
    return args


def load_denoise_refiner(path: Path, input_factor: int, patch_size: int, device: torch.device) -> tuple[DenoiseCellTransformerRefiner, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = checkpoint_args(checkpoint)
    target_factor = int(args.get("target_factor", 1))
    ckpt_input_factor = int(args.get("input_factor", input_factor))
    if ckpt_input_factor != int(input_factor):
        raise ValueError(f"checkpoint input_factor={ckpt_input_factor} does not match requested f{input_factor}")
    if target_factor != 1:
        raise ValueError("generated denoise evaluation expects target_factor=1")
    scale = (int(patch_size) // target_factor) // (int(patch_size) // int(input_factor))
    feature_channels = int(args.get("feature_channels", 0))
    if feature_channels <= 0:
        feature_channels = (
            1
            + 2 * (scale**3)
            + (1 if bool(args.get("noise_level_channel", False)) else 0)
            + (3 if bool(args.get("coord_channels", False)) else 0)
        )
    model = DenoiseCellTransformerRefiner(
        scale=scale,
        in_channels=feature_channels,
        base_channels=int(args.get("base_channels", 96)),
        conv_blocks=int(args.get("conv_blocks", 2)),
        axial_blocks=int(args.get("axial_blocks", 2)),
        heads=int(args.get("heads", 4)),
        dropout=float(args.get("dropout", 0.0)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, args


@torch.no_grad()
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a denoising transformer refiner on generated coarse fK samples.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--joint-refiner", type=Path, required=True)
    parser.add_argument("--denoise-refiner", type=Path, required=True)
    parser.add_argument("--input-factor", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--thresholds", default="0.45,0.5,0.55")
    parser.add_argument("--noise-levels", default=None)
    parser.add_argument("--preview-count", type=int, default=16)
    parser.add_argument("--sample-batch-size", type=int, default=4)
    parser.add_argument("--save-coarse", action="store_true", help="Include the input coarse_fK array in each output samples.npz.")
    parser.add_argument("--panel", type=int, default=220)
    parser.add_argument("--thumb-width", type=int, default=360)
    parser.add_argument("--max-points", type=int, default=120_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    coarse = load_coarse(args.samples_npz, args.input_factor)
    denoise_model, denoise_args = load_denoise_refiner(args.denoise_refiner, args.input_factor, args.patch_size, device)
    joint_model = load_joint_refiner(args.joint_refiner, args.input_factor, 1, args.patch_size, device)
    use_coord_channels = bool(denoise_args.get("coord_channels", False))
    use_noise_level_channel = bool(denoise_args.get("noise_level_channel", False))
    thresholds = parse_float_list(args.thresholds)
    noise_levels = parse_float_list(args.noise_levels) if args.noise_levels is not None else [0.0]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows_by_variant: dict[str, list[np.ndarray]] = {}
    for level in noise_levels:
        for threshold in thresholds:
            prefix = f"nl{tag_float(level)}_" if use_noise_level_channel or args.noise_levels is not None else ""
            rows_by_variant[f"{prefix}denoise_t{tag_float(threshold)}"] = []
    joint_coord_cache: dict[int, torch.Tensor] = {}
    denoise_coord_cache: dict[int, torch.Tensor] = {}
    batch_size = int(args.sample_batch_size) if int(args.sample_batch_size) > 0 else len(coarse)
    for start in range(0, len(coarse), batch_size):
        chunk = coarse[start : start + batch_size]
        x = torch.from_numpy(chunk.astype(np.float32, copy=False)).to(device).unsqueeze(1)
        for level in noise_levels:
            features = denoise_features(
                x,
                joint_model,
                joint_coord_cache,
                denoise_coord_cache,
                use_coord_channels,
                0.0,
                0.0,
                False,
                device,
                float(level),
                use_noise_level_channel,
            )
            dense_prob = cell_logits_to_dense(denoise_model(features), denoise_model.cell_scale).sigmoid()[:, 0].detach().cpu().numpy()
            prefix = f"nl{tag_float(level)}_" if use_noise_level_channel or args.noise_levels is not None else ""
            for threshold in thresholds:
                rows_by_variant[f"{prefix}denoise_t{tag_float(threshold)}"].extend([row >= float(threshold) for row in dense_prob])

    colors_table = np.asarray([(255, 255, 255), (94, 92, 87)], dtype=np.uint8)
    summary_rows = []
    for name, masks in sorted(rows_by_variant.items()):
        out_dir = args.output_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)
        masks = [np.asarray(mask, dtype=bool) for mask in masks]
        report = summarize_variant(name, masks)
        dense_arr = (
            np.stack([mask.astype(np.int16, copy=False) for mask in masks], axis=0)
            if masks
            else np.zeros((0, args.patch_size, args.patch_size, args.patch_size), dtype=np.int16)
        )
        payload: dict[str, np.ndarray] = {"dense": dense_arr}
        if args.save_coarse:
            payload[f"coarse_f{int(args.input_factor)}"] = coarse.astype(np.uint8, copy=False)
        np.savez_compressed(out_dir / "samples.npz", **payload)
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
