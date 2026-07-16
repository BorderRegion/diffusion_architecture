from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from .apply_latent_detail_refiner import (
    load_json,
    load_npz_codes,
    load_vqvae,
    numeric_average,
)
from .preview_recon import make_contact_sheet
from .sample_latent_transformer import (
    decode_codes,
    filter_logits,
    load_vocab_for_sampling,
    render_generated,
    structure_quality,
)
from .train_latent_masked_detail_refiner import MaskedLatentDetailDenoiser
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
    NON_BOX_BUCKET_ORDER,
    OVERHANG_BUCKET_ORDER,
    FOOTPRINT_TYPE_SEMANTIC_ORDER,
    ROOF_TYPE_ORDER,
    STYLE_ORDER,
)


def load_masked_refiner(path: Path, device: torch.device) -> tuple[MaskedLatentDetailDenoiser, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = checkpoint.get("args", {})
    config_path = path.parent / "config.json"
    config = load_json(config_path) if config_path.exists() else {}
    condition_sizes = config.get("condition_sizes") or [7, 7]
    model = MaskedLatentDetailDenoiser(
        coarse_codebook_size=int(config.get("coarse_codebook_size", 256)),
        fine_codebook_size=int(config.get("fine_codebook_size", 256)),
        condition_sizes=[int(x) for x in condition_sizes],
        channels=int(args.get("channels", 192)),
        blocks=int(args.get("blocks", 6)),
        dropout=float(args.get("dropout", 0.05)),
        coord_channels=not bool(args.get("no_coord_channels", False)),
        null_condition=bool(config.get("null_condition", False)),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, {"checkpoint": str(path), "args": args, "config": config}


def sample_logits(logits: torch.Tensor, temperature: float, top_k: int, top_p: float, sample: bool) -> torch.Tensor:
    filtered = filter_logits(logits, temperature, top_k, top_p)
    if sample:
        probs = torch.softmax(filtered, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)
    return filtered.argmax(dim=-1)


@torch.no_grad()
def iterative_fill(
    model: MaskedLatentDetailDenoiser,
    coarse: torch.Tensor,
    condition: torch.Tensor,
    steps: int,
    temperature: float,
    top_k: int,
    top_p: float,
    sample: bool,
    fill_fraction: float,
    remask_ratio: float,
    seed_tokens: torch.Tensor | None = None,
    seed_keep_ratio: float = 0.0,
) -> torch.Tensor:
    device = coarse.device
    batch = coarse.shape[0]
    fine_shape = tuple(int(x) for x in (coarse.shape[1] * 2, coarse.shape[2] * 2, coarse.shape[3] * 2))
    tokens = torch.full((batch, *fine_shape), model.mask_token, dtype=torch.long, device=device)
    unresolved = torch.ones_like(tokens, dtype=torch.bool)
    if seed_tokens is not None and seed_keep_ratio > 0:
        seed = seed_tokens.to(device=device, dtype=torch.long)
        keep = torch.rand(seed.shape, device=device).lt(max(0.0, min(1.0, float(seed_keep_ratio))))
        tokens[keep] = seed[keep]
        unresolved[keep] = False

    total_steps = max(1, int(steps))
    fill_fraction = max(0.01, min(1.0, float(fill_fraction)))
    remask_ratio = max(0.0, min(0.95, float(remask_ratio)))
    for step_idx in range(total_steps):
        logits = model(coarse, tokens, condition)
        pred_logits = logits.permute(0, 2, 3, 4, 1).contiguous()
        probs = torch.softmax(pred_logits / max(float(temperature), 1e-6), dim=-1)
        confidence = probs.max(dim=-1).values

        if bool(unresolved.any()):
            candidate_logits = pred_logits[unresolved]
            candidate_tokens = sample_logits(candidate_logits, temperature, top_k, top_p, sample)
            candidate_conf = confidence[unresolved]
            remaining = int(unresolved.sum().detach().cpu().item())
            if step_idx == total_steps - 1:
                take = remaining
            else:
                target_take = max(1, int(round(remaining * fill_fraction)))
                take = min(remaining, target_take)
            selected_flat = torch.zeros((remaining,), dtype=torch.bool, device=device)
            if take >= remaining:
                selected_flat[:] = True
            else:
                _vals, order = torch.topk(candidate_conf, k=take, largest=True, sorted=False)
                selected_flat[order] = True
            unresolved_indices = torch.nonzero(unresolved.view(-1), as_tuple=False).flatten()
            selected_indices = unresolved_indices[selected_flat]
            tokens.view(-1)[selected_indices] = candidate_tokens[selected_flat]
            unresolved.view(-1)[selected_indices] = False

        if remask_ratio > 0 and step_idx < total_steps - 1 and not bool(unresolved.all()):
            resolved = ~unresolved
            resolved_count = int(resolved.sum().detach().cpu().item())
            if resolved_count > 0:
                logits = model(coarse, tokens, condition)
                pred_logits = logits.permute(0, 2, 3, 4, 1).contiguous()
                confidence = torch.softmax(pred_logits / max(float(temperature), 1e-6), dim=-1).max(dim=-1).values
                remask_count = min(resolved_count, int(round(resolved_count * remask_ratio)))
                if remask_count > 0:
                    resolved_conf = confidence[resolved]
                    _vals, order = torch.topk(resolved_conf, k=remask_count, largest=False, sorted=False)
                    resolved_indices = torch.nonzero(resolved.view(-1), as_tuple=False).flatten()
                    remask_indices = resolved_indices[order]
                    tokens.view(-1)[remask_indices] = model.mask_token
                    unresolved.view(-1)[remask_indices] = True
    return tokens


def one_shot_seed(
    model: MaskedLatentDetailDenoiser,
    coarse: torch.Tensor,
    condition: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    sample: bool,
) -> torch.Tensor:
    fine_shape = tuple(int(x) for x in (coarse.shape[1] * 2, coarse.shape[2] * 2, coarse.shape[3] * 2))
    masked = torch.full((coarse.shape[0], *fine_shape), model.mask_token, dtype=torch.long, device=coarse.device)
    logits = model(coarse, masked, condition)
    flat_logits = logits.permute(0, 2, 3, 4, 1).reshape(-1, logits.shape[1])
    flat = sample_logits(flat_logits, temperature, top_k, top_p, sample)
    return flat.view(coarse.shape[0], *fine_shape)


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
    ids: list[int] = []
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample a masked 8^3-conditioned 16^3 latent detail denoiser and decode with a fine VQ-VAE.")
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
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--fill-fraction", type=float, default=0.35)
    parser.add_argument("--remask-ratio", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--seed-with-oneshot", action="store_true")
    parser.add_argument("--seed-keep-ratio", type=float, default=0.0)
    parser.add_argument("--panel", type=int, default=260)
    parser.add_argument("--max-points", type=int, default=180_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    coarse_codes = load_npz_codes(args.coarse_samples)
    coarse_summary = load_json(args.coarse_summary) if args.coarse_summary and args.coarse_summary.exists() else {}
    vocab_entries, vocab_colors, decoder_vocab_size = load_vocab_for_sampling(args.export_dir, args.vocab_size)
    refiner, refiner_info = load_masked_refiner(args.refiner_checkpoint, device)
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
            seed_tokens = None
            if args.seed_with_oneshot:
                seed_tokens = one_shot_seed(
                    refiner,
                    coarse,
                    condition,
                    args.temperature,
                    int(args.top_k),
                    float(args.top_p),
                    bool(args.sample),
                )
            fine_codes = iterative_fill(
                refiner,
                coarse,
                condition,
                int(args.steps),
                float(args.temperature),
                int(args.top_k),
                float(args.top_p),
                bool(args.sample),
                float(args.fill_fraction),
                float(args.remask_ratio),
                seed_tokens=seed_tokens,
                seed_keep_ratio=float(args.seed_keep_ratio),
            )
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
                    "air_logit_bias": float(args.air_logit_bias),
                    "temperature": float(args.temperature),
                    "top_k": int(args.top_k),
                    "top_p": float(args.top_p),
                    "sample": bool(args.sample),
                    "condition_values": condition_values,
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
        "sampling": {
            "steps": int(args.steps),
            "fill_fraction": float(args.fill_fraction),
            "remask_ratio": float(args.remask_ratio),
            "temperature": float(args.temperature),
            "top_k": int(args.top_k),
            "top_p": float(args.top_p),
            "sample": bool(args.sample),
            "seed_with_oneshot": bool(args.seed_with_oneshot),
            "seed_keep_ratio": float(args.seed_keep_ratio),
        },
        "condition": condition_values,
        "condition_names": condition_names,
        "coarse_source_averages": coarse_summary.get("averages"),
        "averages": numeric_average(rows),
        "samples": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "averages": report["averages"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
