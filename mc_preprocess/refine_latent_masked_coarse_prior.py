from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from .preview_recon import make_contact_sheet
from .render_generated_samples import is_terrain_or_nature
from .sample_latent_masked_coarse_prior import condition_tensor_from_args, load_masked_prior, load_vqvae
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
    condition_values_from_args,
    decode_codes,
    filter_logits,
    load_json,
    load_vocab_for_sampling,
    render_generated,
    structure_quality,
    style_creative_rank_metrics,
)
from .train_latent_masked_coarse_prior import MaskedLatentTokenTransformer


def load_seed_codes(path: Path, latent_shape: tuple[int, int, int], key: str = "") -> np.ndarray:
    arrays = np.load(path, allow_pickle=False)
    try:
        keys = [key] if key else ["coarse_codes", "codes"]
        for candidate_key in keys:
            if candidate_key and candidate_key in arrays.files:
                codes = arrays[candidate_key].astype(np.int64, copy=True)
                if codes.ndim != 4:
                    raise ValueError(f"{path}:{candidate_key} expected shape (N,X,Y,Z), got {codes.shape}")
                if tuple(int(x) for x in codes.shape[1:]) != latent_shape:
                    if key:
                        raise ValueError(f"{path}:{candidate_key} has shape {codes.shape[1:]}, expected {latent_shape}")
                    continue
                return codes
    finally:
        arrays.close()
    raise ValueError(f"{path} does not contain 8^3 coarse codes matching latent_shape={latent_shape}")


def cosine_keep_ratio(step: int, steps: int, min_ratio: float) -> float:
    if steps <= 1:
        return 0.0
    progress = min(1.0, max(0.0, float(step + 1) / float(steps)))
    ratio = math.cos(progress * math.pi * 0.5)
    return float(max(min_ratio, ratio))


@torch.no_grad()
def refine_seed_codes(
    model: MaskedLatentTokenTransformer,
    seed_codes: torch.Tensor,
    condition: torch.Tensor,
    mask_ratio: float,
    steps: int,
    temperature: float,
    top_k: int,
    top_p: float,
    confidence_temperature: float,
    min_remask_ratio: float,
    sample: bool,
) -> torch.Tensor:
    model.eval()
    latent_shape = tuple(int(x) for x in seed_codes.shape[1:])
    batch = int(seed_codes.shape[0])
    seq_len = int(math.prod(latent_shape))
    flat_seed = seed_codes.view(batch, seq_len).long()
    tokens = flat_seed.clone()
    ratio = max(0.0, min(1.0, float(mask_ratio)))
    refinable = torch.rand((batch, seq_len), device=seed_codes.device).lt(ratio)
    empty_rows = ~refinable.any(dim=1)
    if bool(empty_rows.any()) and ratio > 0:
        row_ids = torch.nonzero(empty_rows, as_tuple=False).flatten()
        col_ids = torch.randint(0, seq_len, (int(row_ids.numel()),), device=seed_codes.device)
        refinable[row_ids, col_ids] = True
    unknown = refinable.clone()
    tokens[unknown] = model.mask_token
    initial_counts = refinable.sum(dim=1).clamp_min(1)
    total_steps = max(1, int(steps))

    for step_idx in range(total_steps):
        if not bool(unknown.any()):
            break
        logits = model(tokens.view(batch, *latent_shape), condition).view(batch, seq_len, model.codebook_size)
        masked_logits = filter_logits(logits[unknown], temperature, top_k, top_p)
        if sample:
            probs = torch.softmax(masked_logits, dim=-1)
            sampled = torch.multinomial(probs, num_samples=1).squeeze(1)
            confidence = probs.gather(1, sampled[:, None]).squeeze(1)
        else:
            probs = torch.softmax(masked_logits, dim=-1)
            confidence, sampled = probs.max(dim=-1)
        if confidence_temperature and confidence_temperature > 0:
            confidence = confidence + torch.rand_like(confidence) * float(confidence_temperature)

        next_tokens = tokens.clone()
        next_tokens[unknown] = sampled
        next_unknown = torch.zeros_like(unknown)

        if step_idx < total_steps - 1:
            keep_ratio = cosine_keep_ratio(step_idx, total_steps, float(min_remask_ratio))
            global_positions = torch.nonzero(unknown, as_tuple=False)
            offset = 0
            for row in range(batch):
                row_unknown = torch.nonzero(unknown[row], as_tuple=False).flatten()
                count = int(row_unknown.numel())
                if count <= 0:
                    continue
                row_conf = confidence[offset : offset + count]
                offset += count
                keep_masked = int(round(float(initial_counts[row].item()) * keep_ratio))
                keep_masked = max(0, min(count, keep_masked))
                if keep_masked > 0:
                    _vals, low_order = torch.topk(row_conf, k=keep_masked, largest=False, sorted=False)
                    next_unknown[row, row_unknown[low_order]] = True
            if global_positions.numel() == 0:
                next_unknown.zero_()
            next_tokens[next_unknown] = model.mask_token

        tokens = next_tokens
        unknown = next_unknown
    return tokens.view(batch, *latent_shape)


def numeric_average(rows: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    if not rows:
        return out
    keys = sorted({key for row in rows for key, value in row.items() if isinstance(value, (int, float, np.integer, np.floating))})
    for key in keys:
        values = [float(row[key]) for row in rows if isinstance(row.get(key), (int, float, np.integer, np.floating))]
        if values:
            out[key] = float(np.mean(values))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refine AR-seeded 8^3 latent codes with a masked coarse prior.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--latent-dir", type=Path, required=True)
    parser.add_argument("--seed-samples", type=Path, required=True, help="samples.npz from the AR coarse prior or detail pipeline.")
    parser.add_argument("--seed-summary", type=Path, help="Optional summary.json from the seed samples.")
    parser.add_argument("--seed-code-key", default="", help="Override seed code array key; defaults to coarse_codes then codes.")
    parser.add_argument("--prior-checkpoint", type=Path, required=True)
    parser.add_argument("--vqvae-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--candidate-pool", type=int, default=0)
    parser.add_argument("--variants-per-seed", type=int, default=1)
    parser.add_argument("--seed-limit", type=int, default=0)
    parser.add_argument("--shuffle-seeds", action="store_true")
    parser.add_argument("--mask-ratio", type=float, default=0.15)
    parser.add_argument("--refine-steps", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--confidence-temperature", type=float, default=0.0)
    parser.add_argument("--min-remask-ratio", type=float, default=0.0)
    parser.add_argument("--sample", action="store_true")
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
    parser.add_argument("--sort-by-quality", action="store_true")
    parser.add_argument("--rank-mode", choices=["quality", "style_creative"], default="style_creative")
    parser.add_argument("--min-fill", type=float, default=0.0)
    parser.add_argument("--max-fill", type=float, default=1.0)
    parser.add_argument("--min-quality", type=float, default=0.0)
    parser.add_argument("--quality-mask", choices=["all", "body"], default="all")
    parser.add_argument("--panel", type=int, default=260)
    parser.add_argument("--max-points", type=int, default=160_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))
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
    seed_codes = load_seed_codes(args.seed_samples, latent_shape, args.seed_code_key)
    if args.seed_limit and args.seed_limit > 0:
        seed_codes = seed_codes[: int(args.seed_limit)]
    if seed_codes.shape[0] == 0:
        raise ValueError(f"no seed codes found in {args.seed_samples}")

    target_pool = int(args.candidate_pool) if args.candidate_pool and args.candidate_pool > 0 else int(args.count)
    target_pool = max(target_pool, int(args.count))
    repeated_indices = np.repeat(np.arange(seed_codes.shape[0]), max(1, int(args.variants_per_seed)))
    if args.shuffle_seeds:
        rng.shuffle(repeated_indices)
    if repeated_indices.shape[0] < target_pool:
        repeats = int(math.ceil(target_pool / max(1, repeated_indices.shape[0])))
        repeated_indices = np.tile(repeated_indices, repeats)
    repeated_indices = repeated_indices[:target_pool]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, Any]] = []
    for start in range(0, repeated_indices.shape[0], int(args.batch_size)):
        batch_indices = repeated_indices[start : start + int(args.batch_size)]
        seed_batch_np = seed_codes[batch_indices]
        seed_batch = torch.from_numpy(seed_batch_np).to(device=device, dtype=torch.long)
        condition = condition_tensor_from_args(args, condition_names, seed_batch.shape[0], device)
        refined = refine_seed_codes(
            prior,
            seed_batch,
            condition,
            args.mask_ratio,
            args.refine_steps,
            args.temperature,
            args.top_k,
            args.top_p,
            args.confidence_temperature,
            args.min_remask_ratio,
            bool(args.sample),
        )
        dense = decode_codes(vqvae, refined, args.air_logit_bias).detach().cpu().numpy().astype(np.int16, copy=False)
        refined_np = refined.detach().cpu().numpy().astype(np.int16, copy=False)
        changed = (refined_np != seed_batch_np).reshape(refined_np.shape[0], -1).mean(axis=1)
        for offset in range(refined_np.shape[0]):
            metrics = structure_quality(dense[offset], terrain_vocab_ids, args.quality_mask)
            fill_ratio = float(metrics["fill_ratio"])
            if fill_ratio < args.min_fill or fill_ratio > args.max_fill:
                continue
            if float(metrics["quality_score"]) < args.min_quality:
                continue
            rank_metrics: dict[str, float] = {}
            if args.rank_mode == "style_creative":
                rank_metrics = style_creative_rank_metrics(dense[offset], metrics, args.style)
            candidates.append(
                {
                    "codes": refined_np[offset].copy(),
                    "seed_codes": seed_batch_np[offset].astype(np.int16, copy=True),
                    "dense": dense[offset].copy(),
                    "seed_source_index": int(batch_indices[offset]),
                    "variant_index": int(start + offset),
                    "changed_token_ratio": float(changed[offset]),
                    **metrics,
                    **rank_metrics,
                }
            )

    if args.sort_by_quality:
        sort_key = "style_creative_rank_score" if args.rank_mode == "style_creative" else "quality_score"
        candidates.sort(key=lambda row: float(row.get(sort_key, row.get("quality_score", 0.0))), reverse=True)
    selected = candidates[: int(args.count)]
    image_paths: list[Path] = []
    rows: list[dict[str, Any]] = []
    code_batches: list[np.ndarray] = []
    seed_code_batches: list[np.ndarray] = []
    dense_batches: list[np.ndarray] = []
    condition_values = condition_values_from_args(args, condition_names)
    for idx, item in enumerate(selected):
        dense = item["dense"]
        out_path = args.output_dir / f"sample_{idx:03d}.png"
        title = (
            f"sample={idx} | q={float(item['quality_score']):.3f} | fill={float(item['fill_ratio']):.4f} | "
            f"comp={float(item['largest_component_ratio']):.2f} | changed={float(item['changed_token_ratio']):.2f}"
        )
        render_generated(dense, vocab_colors, out_path, title, args.panel, args.max_points, args.seed + idx)
        image_paths.append(out_path)
        code_batches.append(item["codes"][None, ...].astype(np.int16, copy=False))
        seed_code_batches.append(item["seed_codes"][None, ...].astype(np.int16, copy=False))
        dense_batches.append(dense[None, ...].astype(np.int16, copy=False))
        row = {
            "image": out_path.name,
            "sample_index": int(idx),
            "seed_source_index": int(item["seed_source_index"]),
            "variant_index": int(item["variant_index"]),
            "condition_values": condition_values,
        }
        for key, value in item.items():
            if key not in {"codes", "seed_codes", "dense"}:
                row[key] = int(value) if key in {"seed_source_index", "variant_index"} else float(value)
        rows.append(row)

    if selected:
        all_codes = np.concatenate(code_batches, axis=0)
        all_seed_codes = np.concatenate(seed_code_batches, axis=0)
        all_dense = np.concatenate(dense_batches, axis=0)
    else:
        all_codes = np.zeros((0, *latent_shape), dtype=np.int16)
        all_seed_codes = np.zeros((0, *latent_shape), dtype=np.int16)
        all_dense = np.zeros((0, 64, 64, 64), dtype=np.int16)
    np.savez_compressed(args.output_dir / "samples.npz", codes=all_codes, seed_codes=all_seed_codes, dense=all_dense)
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png")
    seed_summary = load_json(args.seed_summary) if args.seed_summary and args.seed_summary.exists() else {}
    report = {
        "latent_dir": str(args.latent_dir),
        "seed_samples": str(args.seed_samples),
        "seed_summary": str(args.seed_summary) if args.seed_summary else None,
        "seed_count": int(seed_codes.shape[0]),
        "seed_source_averages": seed_summary.get("averages"),
        "prior_checkpoint": str(args.prior_checkpoint),
        "vqvae_checkpoint": str(args.vqvae_checkpoint),
        "prior_model_kind": prior_ckpt.get("model_kind"),
        "count": int(args.count),
        "accepted": len(rows),
        "candidate_pool": len(candidates),
        "generated_variants": int(repeated_indices.shape[0]),
        "latent_shape": list(latent_shape),
        "condition_names": condition_names,
        "condition_sizes": condition_sizes,
        "refinement": {
            "mask_ratio": float(args.mask_ratio),
            "refine_steps": int(args.refine_steps),
            "temperature": float(args.temperature),
            "top_k": int(args.top_k),
            "top_p": float(args.top_p),
            "confidence_temperature": float(args.confidence_temperature),
            "min_remask_ratio": float(args.min_remask_ratio),
            "sample": bool(args.sample),
            "air_logit_bias": float(args.air_logit_bias),
            "candidate_pool": int(args.candidate_pool),
            "variants_per_seed": int(args.variants_per_seed),
            "sort_by_quality": bool(args.sort_by_quality),
            "rank_mode": args.rank_mode,
            "condition_values": condition_values,
        },
        "averages": numeric_average(rows),
        "samples": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "averages": report["averages"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
