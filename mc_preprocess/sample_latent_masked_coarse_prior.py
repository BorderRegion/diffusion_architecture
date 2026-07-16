from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from .sample_latent_transformer import (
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
    condition_names_from_checkpoint,
    condition_values_from_args,
    decode_codes,
    filter_logits,
    load_json,
    load_vocab_for_sampling,
    render_generated,
    structure_quality,
    style_creative_rank_metrics,
)
from .preview_recon import make_contact_sheet
from .render_generated_samples import is_terrain_or_nature
from .train_latent_masked_coarse_prior import MaskedLatentTokenTransformer
from .train_vqvae import VQVoxelAutoencoder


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


def cosine_mask_schedule(step: int, steps: int, min_mask: float) -> float:
    if steps <= 1:
        return float(min_mask)
    progress = min(1.0, max(0.0, float(step + 1) / float(steps)))
    ratio = math.cos(progress * math.pi * 0.5)
    return float(max(min_mask, ratio))


@torch.no_grad()
def sample_masked_codes(
    model: MaskedLatentTokenTransformer,
    count: int,
    latent_shape: tuple[int, int, int],
    condition: torch.Tensor,
    steps: int,
    temperature: float,
    top_k: int,
    top_p: float,
    confidence_temperature: float,
    min_mask_ratio: float,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    seq_len = int(math.prod(latent_shape))
    tokens = torch.full((count, seq_len), model.mask_token, dtype=torch.long, device=device)
    unknown = torch.ones((count, seq_len), dtype=torch.bool, device=device)
    for step in range(int(steps)):
        logits = model(tokens.view(count, *latent_shape), condition)
        flat_logits = logits.view(count, seq_len, model.codebook_size)
        masked_logits = filter_logits(flat_logits[unknown], temperature, top_k, top_p)
        probs = torch.softmax(masked_logits, dim=-1)
        sampled = torch.multinomial(probs, num_samples=1).squeeze(1)
        conf = probs.gather(1, sampled[:, None]).squeeze(1)
        if confidence_temperature and confidence_temperature > 0:
            conf = conf + torch.rand_like(conf) * float(confidence_temperature)
        next_tokens = tokens.clone()
        next_tokens[unknown] = sampled
        next_unknown = torch.zeros_like(unknown)
        if step < int(steps) - 1:
            mask_ratio = cosine_mask_schedule(step, int(steps), float(min_mask_ratio))
            for row in range(count):
                row_unknown = torch.nonzero(unknown[row], as_tuple=False).flatten()
                if row_unknown.numel() == 0:
                    continue
                row_conf = torch.full((seq_len,), float("inf"), dtype=conf.dtype, device=device)
                global_positions = torch.nonzero(unknown, as_tuple=False)
                row_positions = global_positions[:, 0].eq(row)
                row_conf[row_unknown] = conf[row_positions]
                keep_masked = max(1, int(round(seq_len * mask_ratio)))
                keep_masked = min(keep_masked, seq_len)
                _, low_idx = torch.topk(-row_conf, keep_masked)
                next_unknown[row, low_idx] = True
            next_tokens[next_unknown] = model.mask_token
        tokens = next_tokens
        unknown = next_unknown
    return tokens.view(count, *latent_shape)


def load_masked_prior(path: Path, latent_summary: Dict[str, Any], device: torch.device) -> tuple[MaskedLatentTokenTransformer, dict[str, Any], list[str], list[int]]:
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt["model"]
    config = ckpt.get("config", {}) if isinstance(ckpt.get("config", {}), dict) else {}
    args = ckpt.get("args", {}) if isinstance(ckpt.get("args", {}), dict) else {}
    condition_sizes = config.get("condition_sizes") or ckpt.get("condition_sizes") or []
    if isinstance(condition_sizes, list) and condition_sizes and isinstance(condition_sizes[0], dict):
        condition_sizes = [len(row.get("values", [])) for row in condition_sizes]
    condition_sizes = [int(x) for x in condition_sizes]
    if not condition_sizes:
        idx = 0
        while f"condition_embeds.{idx}.weight" in state:
            condition_sizes.append(int(state[f"condition_embeds.{idx}.weight"].shape[0]))
            idx += 1
    condition_names = condition_names_from_checkpoint(ckpt, state, condition_sizes)
    if not condition_names:
        condition_names = [str(row.get("name")) for row in config.get("condition_specs", []) if isinstance(row, dict)]
    if not condition_names:
        raise ValueError(f"could not infer condition names for masked prior {path}")
    model = MaskedLatentTokenTransformer(
        codebook_size=int(latent_summary["codebook_size"]),
        seq_len=int(math.prod(tuple(int(x) for x in latent_summary["latent_shape"]))),
        condition_sizes=condition_sizes,
        d_model=int(args.get("d_model", config.get("d_model", 256))),
        layers=int(args.get("layers", config.get("layers", 6))),
        heads=int(args.get("heads", config.get("heads", 8))),
        dropout=float(args.get("dropout", config.get("dropout", 0.1))),
        ff_mult=int(args.get("ff_mult", config.get("ff_mult", 4))),
        null_condition=bool(config.get("null_condition", False)),
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, ckpt, condition_names, condition_sizes


def load_vqvae(path: Path, latent_summary: Dict[str, Any], decoder_vocab_size: int, device: torch.device) -> VQVoxelAutoencoder:
    ckpt = torch.load(path, map_location="cpu")
    args = ckpt.get("args", {})
    model = VQVoxelAutoencoder(
        vocab_size=int(args.get("vocab_size", decoder_vocab_size)),
        embed_dim=int(args.get("embed_dim", 20)),
        base_channels=int(args.get("base_channels", 32)),
        latent_channels=int(args.get("latent_channels", 192)),
        codebook_size=int(args.get("codebook_size", latent_summary["codebook_size"])),
        code_dim=int(args.get("code_dim", 192)),
        commitment_weight=float(args.get("commitment_weight", 0.25)),
        quantizer=str(args.get("quantizer", "standard")),
        ema_decay=float(args.get("ema_decay", 0.99)),
        latent_downsample=int(args.get("latent_downsample", 8)),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample Minecraft patch candidates from a masked coarse latent prior.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument("--prior-checkpoint", type=Path, required=True)
    parser.add_argument("--vqvae-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sample-steps", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--confidence-temperature", type=float, default=0.0)
    parser.add_argument("--min-mask-ratio", type=float, default=0.0)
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
    parser.add_argument("--air-logit-bias", type=float, default=0.0)
    parser.add_argument("--candidate-pool", type=int, default=0)
    parser.add_argument("--sort-by-quality", action="store_true")
    parser.add_argument("--rank-mode", choices=["quality", "style_creative"], default="quality")
    parser.add_argument("--min-fill", type=float, default=0.0)
    parser.add_argument("--max-fill", type=float, default=1.0)
    parser.add_argument("--min-quality", type=float, default=0.0)
    parser.add_argument("--quality-mask", choices=["all", "body"], default="all")
    parser.add_argument("--max-attempts", type=int, default=0)
    parser.add_argument("--panel", type=int, default=260)
    parser.add_argument("--max-points", type=int, default=160_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    latent_summary = load_json(args.latent_dir / "summary.json")
    latent_shape = tuple(int(x) for x in latent_summary["latent_shape"])
    vocab_entries, vocab_colors, decoder_vocab_size = load_vocab_for_sampling(args.export_dir, args.vocab_size)
    terrain_vocab_ids = np.asarray(
        [
            idx
            for idx, row in enumerate(vocab_entries)
            if is_terrain_or_nature(str(row.get("representative_state") or row.get("token") or ""))
        ],
        dtype=np.int16,
    )
    prior, prior_ckpt, condition_names, condition_sizes = load_masked_prior(args.prior_checkpoint, latent_summary, device)
    condition_values_from_args(args, condition_names)
    vqvae = load_vqvae(args.vqvae_checkpoint, latent_summary, decoder_vocab_size, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidates = []
    attempts = 0
    max_attempts = args.max_attempts if args.max_attempts > 0 else max(args.count * 8, args.count)
    candidate_target = args.candidate_pool if args.candidate_pool > 0 else args.count
    while len(candidates) < candidate_target and attempts < max_attempts:
        current = min(args.batch_size, max_attempts - attempts)
        condition = condition_tensor_from_args(args, condition_names, current, device)
        codes = sample_masked_codes(
            prior,
            current,
            latent_shape,
            condition,
            args.sample_steps,
            args.temperature,
            args.top_k,
            args.top_p,
            args.confidence_temperature,
            args.min_mask_ratio,
            device,
        )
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
            rank_metrics = {}
            if args.rank_mode == "style_creative":
                rank_metrics = style_creative_rank_metrics(dense, quality_metrics, args.style)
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
        sort_key = "style_creative_rank_score" if args.rank_mode == "style_creative" else "quality_score"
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
            f"comp={float(item['largest_component_ratio']):.2f} | condition={args.condition or 'none'}"
        )
        render_generated(dense, vocab_colors, out_path, title, args.panel, args.max_points, args.seed + idx)
        image_paths.append(out_path)
        code_batches.append(item["codes"][None, ...].astype(np.int16, copy=False))
        dense_batches.append(dense[None, ...].astype(np.int16, copy=False))
        row = {
            "image": out_path.name,
            "sample_index": idx,
            "attempt": int(item["attempt"]),
            "condition_values": condition_values_from_args(args, condition_names),
        }
        for key, value in item.items():
            if key not in {"codes", "dense"}:
                row[key] = int(value) if key == "attempt" else float(value)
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
        "latent_dir": str(args.latent_dir),
        "prior_checkpoint": str(args.prior_checkpoint),
        "vqvae_checkpoint": str(args.vqvae_checkpoint),
        "prior_model_kind": prior_ckpt.get("model_kind"),
        "count": args.count,
        "accepted": len(rows),
        "candidate_pool": len(candidates),
        "attempts": attempts,
        "latent_shape": list(latent_shape),
        "condition_names": condition_names,
        "condition_sizes": condition_sizes,
        "sampling": {
            "sample_steps": args.sample_steps,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "confidence_temperature": args.confidence_temperature,
            "min_mask_ratio": args.min_mask_ratio,
            "air_logit_bias": args.air_logit_bias,
            "candidate_pool": args.candidate_pool,
            "sort_by_quality": args.sort_by_quality,
            "rank_mode": args.rank_mode,
            "condition_values": condition_values_from_args(args, condition_names),
        },
        "averages": {
            "quality_score": float(np.mean([row["quality_score"] for row in rows])) if rows else 0.0,
            "fill_ratio": float(np.mean([row["fill_ratio"] for row in rows])) if rows else 0.0,
            "largest_component_ratio": float(np.mean([row["largest_component_ratio"] for row in rows])) if rows else 0.0,
        },
        "samples": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "averages": report["averages"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
