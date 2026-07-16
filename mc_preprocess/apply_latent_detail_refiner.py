from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from .preview_recon import make_contact_sheet
from .sample_latent_transformer import (
    decode_codes,
    load_vocab_for_sampling,
    render_generated,
    structure_quality,
)
from .train_latent_detail_refiner import LatentDetailRefiner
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
    FOOTPRINT_TYPE_SEMANTIC_ORDER,
    HEIGHT_BUCKET_ORDER,
    HEIGHT_CV_BUCKET_ORDER,
    HVOID_BUCKET_ORDER,
    LARGEST_COMPONENT_BUCKET_ORDER,
    NON_BOX_BUCKET_ORDER,
    OVERHANG_BUCKET_ORDER,
    ROOF_TYPE_ORDER,
    STYLE_ORDER,
)
from .train_vqvae import VQVoxelAutoencoder


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_npz_codes(path: Path) -> np.ndarray:
    arrays = np.load(path, allow_pickle=False)
    try:
        if "codes" not in arrays.files:
            raise ValueError(f"{path} does not contain a codes array")
        codes = arrays["codes"].astype(np.int64, copy=True)
    finally:
        arrays.close()
    if codes.ndim != 4:
        raise ValueError(f"expected codes shape (N,X,Y,Z), got {codes.shape}")
    return codes


def load_refiner(path: Path, device: torch.device) -> tuple[LatentDetailRefiner, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = checkpoint.get("args", {})
    config_path = path.parent / "config.json"
    config = load_json(config_path) if config_path.exists() else {}
    condition_sizes = config.get("condition_sizes") or [7, 7]
    model = LatentDetailRefiner(
        coarse_codebook_size=int(config.get("coarse_codebook_size", 256)),
        fine_codebook_size=int(config.get("fine_codebook_size", 256)),
        condition_sizes=[int(x) for x in condition_sizes],
        channels=int(args.get("channels", 192)),
        blocks=int(args.get("blocks", 4)),
        dropout=float(args.get("dropout", 0.0)),
        coord_channels=not bool(args.get("no_coord_channels", False)),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, {"checkpoint": str(path), "args": args, "config": config}


def load_vqvae(path: Path, vocab_size: int, device: torch.device) -> tuple[VQVoxelAutoencoder, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = checkpoint.get("args", {})
    model = VQVoxelAutoencoder(
        vocab_size=int(args.get("vocab_size", vocab_size)),
        embed_dim=int(args.get("embed_dim", 20)),
        base_channels=int(args.get("base_channels", 32)),
        latent_channels=int(args.get("latent_channels", 192)),
        codebook_size=int(args.get("codebook_size", 256)),
        code_dim=int(args.get("code_dim", 192)),
        commitment_weight=float(args.get("commitment_weight", 0.25)),
        quantizer=str(args.get("quantizer", "ema")),
        ema_decay=float(args.get("ema_decay", 0.99)),
        latent_downsample=int(args.get("latent_downsample", 4)),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, {"checkpoint": str(path), "args": args}


def condition_tensor_from_names(args: argparse.Namespace, condition_names: list[str], count: int, device: torch.device) -> torch.Tensor:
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
        if value not in order:
            raise ValueError(f"condition {name!r} value {value!r} is not in {order}")
        ids.append(order.index(value))
    tensor = torch.tensor(ids, dtype=torch.long, device=device)
    return tensor.unsqueeze(0).repeat(int(count), 1)


def condition_values_from_names(args: argparse.Namespace, condition_names: list[str]) -> dict[str, str]:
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


def numeric_average(rows: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    if not rows:
        return out
    keys = sorted({key for row in rows for key, value in row.items() if isinstance(value, (int, float))})
    for key in keys:
        vals = [float(row[key]) for row in rows if key in row and np.isfinite(float(row[key]))]
        if vals:
            out[key] = float(np.mean(vals))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply an 8^3->16^3 latent detail refiner and decode with a fine VQ-VAE.")
    parser.add_argument("--coarse-samples", type=Path, required=True, help="samples.npz containing coarse 8^3 codes.")
    parser.add_argument("--coarse-summary", type=Path, help="Optional summary.json from the coarse samples.")
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--refiner-checkpoint", type=Path, required=True)
    parser.add_argument("--vqvae-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--condition", choices=FILL_BUCKET_ORDER, default="2_5pct")
    parser.add_argument("--style", choices=STYLE_ORDER, required=True)
    parser.add_argument("--crop-kind", choices=CROP_KIND_ORDER, default="whole_padded")
    parser.add_argument("--footprint", choices=FOOTPRINT_BUCKET_ORDER, default="medium")
    parser.add_argument("--height", choices=HEIGHT_BUCKET_ORDER, default="tall")
    parser.add_argument("--component", choices=COMPONENT_BUCKET_ORDER, default="single")
    parser.add_argument("--largest-component", choices=LARGEST_COMPONENT_BUCKET_ORDER, default="dominant")
    parser.add_argument("--bbox-fill", choices=BBOX_FILL_BUCKET_ORDER, default="target")
    parser.add_argument("--height-envelope-void", choices=HVOID_BUCKET_ORDER, default="target")
    parser.add_argument("--non-box", choices=NON_BOX_BUCKET_ORDER, default="mixed")
    parser.add_argument("--height-cv", choices=HEIGHT_CV_BUCKET_ORDER, default="varied")
    parser.add_argument("--overhang", choices=OVERHANG_BUCKET_ORDER, default="some")
    parser.add_argument("--facade-hole", choices=FACADE_HOLE_BUCKET_ORDER, default="clean")
    parser.add_argument("--roof-type", choices=ROOF_TYPE_ORDER, default="mixed")
    parser.add_argument("--footprint-type", choices=FOOTPRINT_TYPE_SEMANTIC_ORDER, default="unknown")
    parser.add_argument("--porch", choices=BOOLEAN_BUCKET_ORDER, default="unknown")
    parser.add_argument("--balcony", choices=BOOLEAN_BUCKET_ORDER, default="unknown")
    parser.add_argument("--dormer", choices=BOOLEAN_BUCKET_ORDER, default="unknown")
    parser.add_argument("--chimney", choices=BOOLEAN_BUCKET_ORDER, default="unknown")
    parser.add_argument("--battlement", choices=BOOLEAN_BUCKET_ORDER, default="unknown")
    parser.add_argument("--attached-tower", choices=BOOLEAN_BUCKET_ORDER, default="unknown")
    parser.add_argument("--bridge-arch", choices=BOOLEAN_BUCKET_ORDER, default="unknown")
    parser.add_argument("--floating-island", choices=BOOLEAN_BUCKET_ORDER, default="unknown")
    parser.add_argument("--tree-support", choices=BOOLEAN_BUCKET_ORDER, default="unknown")
    parser.add_argument("--tower-count", choices=COUNT_BUCKET_ORDER, default="unknown")
    parser.add_argument("--bridge-span", choices=BRIDGE_SPAN_ORDER, default="none")
    parser.add_argument("--air-logit-bias", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--panel", type=int, default=260)
    parser.add_argument("--max-points", type=int, default=180_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    coarse_codes = load_npz_codes(args.coarse_samples)
    coarse_summary = load_json(args.coarse_summary) if args.coarse_summary and args.coarse_summary.exists() else {}
    vocab_entries, vocab_colors, decoder_vocab_size = load_vocab_for_sampling(args.export_dir, args.vocab_size)
    refiner, refiner_info = load_refiner(args.refiner_checkpoint, device)
    vqvae, vqvae_info = load_vqvae(args.vqvae_checkpoint, decoder_vocab_size, device)
    condition_names = [str(name) for name in refiner_info.get("config", {}).get("condition_names", ["fill", "style"])]
    condition_values = condition_values_from_names(args, condition_names)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    image_paths: list[Path] = []
    fine_code_batches: list[np.ndarray] = []
    dense_batches: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, coarse_codes.shape[0], int(args.batch_size)):
            coarse_np = coarse_codes[start : start + int(args.batch_size)]
            coarse = torch.from_numpy(coarse_np).to(device=device, dtype=torch.long)
            condition = condition_tensor_from_names(args, condition_names, coarse.shape[0], device)
            logits = refiner(coarse, condition)
            fine_codes = logits.argmax(dim=1)
            dense = decode_codes(vqvae, fine_codes, args.air_logit_bias)
            fine_np = fine_codes.detach().cpu().numpy().astype(np.int16, copy=False)
            dense_np = dense.detach().cpu().numpy().astype(np.int16, copy=False)
            fine_code_batches.append(fine_np)
            dense_batches.append(dense_np)
            for offset in range(dense_np.shape[0]):
                sample_index = start + offset
                metrics = structure_quality(dense_np[offset])
                row = {
                    "sample_index": int(sample_index),
                    "style_condition": args.style,
                    "condition": args.condition,
                    "condition_values": condition_values,
                    "air_logit_bias": float(args.air_logit_bias),
                    **metrics,
                }
                out_path = args.output_dir / f"sample_{sample_index:03d}.png"
                title = (
                    f"sample={sample_index} | q={float(metrics['quality_score']):.3f} | "
                    f"fill={float(metrics['fill_ratio']):.4f} | comp={float(metrics['largest_component_ratio']):.2f}"
                )
                render_generated(dense_np[offset], vocab_colors, out_path, title, int(args.panel), int(args.max_points), int(args.seed) + sample_index)
                image_paths.append(out_path)
                row["image"] = out_path.name
                rows.append(row)

    all_fine = np.concatenate(fine_code_batches, axis=0) if fine_code_batches else np.zeros((0, 16, 16, 16), dtype=np.int16)
    all_dense = np.concatenate(dense_batches, axis=0) if dense_batches else np.zeros((0, 64, 64, 64), dtype=np.int16)
    np.savez_compressed(args.output_dir / "samples.npz", coarse_codes=coarse_codes.astype(np.int16, copy=False), codes=all_fine, dense=all_dense)
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png")
    report = {
        "coarse_samples": str(args.coarse_samples),
        "coarse_summary": str(args.coarse_summary) if args.coarse_summary else None,
        "export_dir": str(args.export_dir),
        "refiner": refiner_info,
        "vqvae": vqvae_info,
        "count": len(rows),
        "coarse_shape": [int(x) for x in coarse_codes.shape[1:]],
        "fine_shape": [int(x) for x in all_fine.shape[1:]],
        "decode": {"air_logit_bias": float(args.air_logit_bias)},
        "condition": {"fill": args.condition, "style": args.style, "condition_names": condition_names, "condition_values": condition_values},
        "coarse_source_averages": coarse_summary.get("averages"),
        "averages": numeric_average(rows),
        "samples": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "averages": report["averages"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
