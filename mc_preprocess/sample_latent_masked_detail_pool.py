from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .apply_latent_detail_refiner import load_json, load_npz_codes, load_vqvae, numeric_average
from .apply_latent_masked_detail_refiner import (
    condition_tensor_from_names,
    condition_values_from_names,
    iterative_fill,
    load_masked_refiner,
    one_shot_seed,
)
from .annotate_structure_roles import annotate_roles, role_metrics
from .evaluate_structure_quality import sample_quality_metrics
from .preview_recon import make_contact_sheet
from .sample_latent_transformer import decode_codes, load_vocab_for_sampling, render_generated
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


def rank_detail_metrics(
    row: dict[str, Any],
    role_weight: float = 0.0,
    role_entropy_weight: float = 0.0,
    roof_edge_weight: float = 0.0,
    role_overhang_weight: float = 0.0,
    support_weight: float = 0.0,
    trim_weight: float = 0.0,
    wall_roof_balance_weight: float = 0.0,
) -> float:
    fill = float(row.get("fill_ratio", 0.0))
    component_count = float(row.get("component_count", 1.0))
    lcr = float(row.get("largest_component_ratio", 0.0))
    accidental = float(row.get("accidental_hole_score", 0.0))
    facade = float(row.get("facade_hole_ratio", 0.0))
    local_gap = float(row.get("local_surface_gap_score", 0.0))
    broken = float(row.get("broken_surface_score", 0.0))
    non_box = float(row.get("non_box_score", 0.0))
    creative = float(row.get("creative_structure_score", 0.0))
    silhouette = max(0.0, float(row.get("silhouette_complexity", 1.0)) - 1.0)
    height_cv = float(row.get("height_cv", 0.0))
    asymmetry = float(row.get("asymmetry_score", 0.0))
    overhang = float(row.get("overhang_area_ratio", 0.0))
    rectangularity = float(row.get("footprint_rectangularity", 1.0))
    arch = float(row.get("architectural_role_ratio", 0.0))
    role_entropy = float(row.get("occupied_role_entropy", 0.0))
    roof_edge = float(row.get("occupied_role_roof_edge_ratio", 0.0))
    role_overhang = float(row.get("occupied_role_overhang_ratio", 0.0))
    support = float(row.get("occupied_role_support_ratio", 0.0))
    trim = float(row.get("occupied_role_trim_surface_ratio", 0.0))
    wall_roof_balance = float(row.get("wall_roof_balance", 0.0))
    return float(
        1.4 * lcr
        + 3.6 * non_box
        + 2.4 * creative
        + 1.1 * min(0.8, silhouette)
        + 0.7 * height_cv
        + 0.5 * asymmetry
        + 0.4 * min(0.4, overhang)
        + float(role_weight) * min(0.35, arch)
        + float(role_entropy_weight) * min(2.8, role_entropy)
        + float(roof_edge_weight) * min(0.08, roof_edge)
        + float(role_overhang_weight) * min(0.20, role_overhang)
        + float(support_weight) * min(0.05, support)
        + float(trim_weight) * min(0.06, trim)
        + float(wall_roof_balance_weight) * min(1.0, wall_roof_balance)
        - 10.0 * accidental
        - 6.0 * facade
        - 5.0 * local_gap
        - 4.0 * broken
        - 0.06 * max(0.0, component_count - 1.0)
        - 2.0 * max(0.0, fill - 0.05)
        - 1.2 * max(0.0, 0.022 - fill)
        - 0.8 * max(0.0, rectangularity - 0.78)
    )


def passes_filters(
    row: dict[str, Any],
    min_fill: float,
    max_fill: float,
    min_lcr: float,
    max_accidental: float,
    max_facade: float,
    max_local_gap: float,
    max_broken: float,
) -> bool:
    return (
        float(row.get("fill_ratio", 0.0)) >= float(min_fill)
        and float(row.get("fill_ratio", 0.0)) <= float(max_fill)
        and float(row.get("largest_component_ratio", 0.0)) >= float(min_lcr)
        and float(row.get("accidental_hole_score", 9.0)) <= float(max_accidental)
        and float(row.get("facade_hole_ratio", 9.0)) <= float(max_facade)
        and float(row.get("local_surface_gap_score", 9.0)) <= float(max_local_gap)
        and float(row.get("broken_surface_score", 9.0)) <= float(max_broken)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample multiple 16^3 detail variants per 8^3 coarse code and keep the best structure-ranked outputs.")
    parser.add_argument("--coarse-samples", type=Path, required=True)
    parser.add_argument("--coarse-summary", type=Path)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--refiner-checkpoint", type=Path, required=True)
    parser.add_argument("--vqvae-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--variants-per-coarse", type=int, default=4)
    parser.add_argument("--seed-limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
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
    parser.add_argument("--air-logit-bias", type=float, default=2.5)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--fill-fraction", type=float, default=0.35)
    parser.add_argument("--remask-ratio", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.92)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--top-p", type=float, default=0.94)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--seed-with-oneshot", action="store_true")
    parser.add_argument("--seed-keep-ratio", type=float, default=0.0)
    parser.add_argument("--min-fill", type=float, default=0.022)
    parser.add_argument("--max-fill", type=float, default=0.055)
    parser.add_argument("--min-largest-component", type=float, default=0.995)
    parser.add_argument("--max-accidental-hole", type=float, default=0.018)
    parser.add_argument("--max-facade-hole", type=float, default=0.014)
    parser.add_argument("--max-local-gap", type=float, default=0.35)
    parser.add_argument("--max-broken-surface", type=float, default=0.16)
    parser.add_argument("--rank-with-roles", action="store_true", help="Annotate each candidate with structural roles and include role richness in ranking.")
    parser.add_argument("--role-weight", type=float, default=1.6)
    parser.add_argument("--role-entropy-weight", type=float, default=0.20)
    parser.add_argument("--roof-edge-weight", type=float, default=1.4)
    parser.add_argument("--role-overhang-weight", type=float, default=1.2)
    parser.add_argument("--support-weight", type=float, default=1.0)
    parser.add_argument("--trim-weight", type=float, default=0.8)
    parser.add_argument("--wall-roof-balance-weight", type=float, default=0.25)
    parser.add_argument("--panel", type=int, default=260)
    parser.add_argument("--max-points", type=int, default=180_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    coarse_codes = load_npz_codes(args.coarse_samples)
    if args.seed_limit and args.seed_limit > 0:
        coarse_codes = coarse_codes[: int(args.seed_limit)]
    if coarse_codes.shape[0] == 0:
        raise ValueError(f"no coarse codes in {args.coarse_samples}")
    coarse_summary = load_json(args.coarse_summary) if args.coarse_summary and args.coarse_summary.exists() else {}
    vocab_entries, vocab_colors, decoder_vocab_size = load_vocab_for_sampling(args.export_dir, args.vocab_size)
    _ = vocab_entries
    refiner, refiner_info = load_masked_refiner(args.refiner_checkpoint, device)
    vqvae, vqvae_info = load_vqvae(args.vqvae_checkpoint, decoder_vocab_size, device)
    condition_names = [str(name) for name in refiner_info.get("config", {}).get("condition_names", ["fill", "style"])]
    condition_values = condition_values_from_names(args, condition_names)

    candidates: list[dict[str, Any]] = []
    total_variants = max(1, int(args.variants_per_coarse))
    with torch.no_grad():
        for variant_idx in range(total_variants):
            torch.manual_seed(int(args.seed) + variant_idx * 1009)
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
                for offset in range(dense_np.shape[0]):
                    coarse_index = start + offset
                    row = sample_quality_metrics(dense_np[offset], len(candidates))
                    if bool(args.rank_with_roles):
                        role = annotate_roles(dense_np[offset])
                        row.update(role_metrics(role, dense_np[offset], len(candidates)))
                    if not passes_filters(
                        row,
                        args.min_fill,
                        args.max_fill,
                        args.min_largest_component,
                        args.max_accidental_hole,
                        args.max_facade_hole,
                        args.max_local_gap,
                        args.max_broken_surface,
                    ):
                        continue
                    score = rank_detail_metrics(
                        row,
                        role_weight=float(args.role_weight) if bool(args.rank_with_roles) else 0.0,
                        role_entropy_weight=float(args.role_entropy_weight) if bool(args.rank_with_roles) else 0.0,
                        roof_edge_weight=float(args.roof_edge_weight) if bool(args.rank_with_roles) else 0.0,
                        role_overhang_weight=float(args.role_overhang_weight) if bool(args.rank_with_roles) else 0.0,
                        support_weight=float(args.support_weight) if bool(args.rank_with_roles) else 0.0,
                        trim_weight=float(args.trim_weight) if bool(args.rank_with_roles) else 0.0,
                        wall_roof_balance_weight=float(args.wall_roof_balance_weight) if bool(args.rank_with_roles) else 0.0,
                    )
                    candidates.append(
                        {
                            "dense": dense_np[offset].copy(),
                            "codes": fine_np[offset].copy(),
                            "coarse_codes": coarse_np[offset].astype(np.int16, copy=True),
                            "coarse_index": int(coarse_index),
                            "variant_index": int(variant_idx),
                            "detail_rank_score": float(score),
                            **row,
                        }
                    )

    candidates.sort(key=lambda row: float(row["detail_rank_score"]), reverse=True)
    selected = candidates[: int(args.count)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_paths: list[Path] = []
    rows: list[dict[str, Any]] = []
    fine_batches: list[np.ndarray] = []
    coarse_batches: list[np.ndarray] = []
    dense_batches: list[np.ndarray] = []
    for idx, item in enumerate(selected):
        dense = item["dense"]
        out_path = args.output_dir / f"sample_{idx:03d}.png"
        title = (
            f"sample={idx} | score={float(item['detail_rank_score']):.3f} | "
            f"holes={float(item.get('accidental_hole_score', 0.0)):.3f} | nonbox={float(item.get('non_box_score', 0.0)):.3f}"
        )
        render_generated(dense, vocab_colors, out_path, title, int(args.panel), int(args.max_points), int(args.seed) + idx)
        image_paths.append(out_path)
        fine_batches.append(item["codes"][None, ...].astype(np.int16, copy=False))
        coarse_batches.append(item["coarse_codes"][None, ...].astype(np.int16, copy=False))
        dense_batches.append(dense[None, ...].astype(np.int16, copy=False))
        row = {
            "sample_index": int(idx),
            "coarse_index": int(item["coarse_index"]),
            "variant_index": int(item["variant_index"]),
            "condition_values": condition_values,
        }
        for key, value in item.items():
            if key not in {"dense", "codes", "coarse_codes"}:
                row[key] = int(value) if key in {"coarse_index", "variant_index"} else float(value)
        row["image"] = out_path.name
        rows.append(row)

    all_fine = np.concatenate(fine_batches, axis=0) if fine_batches else np.zeros((0, 16, 16, 16), dtype=np.int16)
    all_coarse = np.concatenate(coarse_batches, axis=0) if coarse_batches else np.zeros((0, *coarse_codes.shape[1:]), dtype=np.int16)
    all_dense = np.concatenate(dense_batches, axis=0) if dense_batches else np.zeros((0, 64, 64, 64), dtype=np.int16)
    np.savez_compressed(args.output_dir / "samples.npz", coarse_codes=all_coarse, codes=all_fine, dense=all_dense)
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png")
    report = {
        "coarse_samples": str(args.coarse_samples),
        "coarse_summary": str(args.coarse_summary) if args.coarse_summary else None,
        "coarse_source_averages": coarse_summary.get("averages"),
        "export_dir": str(args.export_dir),
        "refiner": refiner_info,
        "vqvae": vqvae_info,
        "count": len(rows),
        "candidate_count": len(candidates),
        "raw_variant_count": int(coarse_codes.shape[0] * total_variants),
        "condition": condition_values,
        "condition_names": condition_names,
        "sampling": {
            "variants_per_coarse": int(args.variants_per_coarse),
            "steps": int(args.steps),
            "fill_fraction": float(args.fill_fraction),
            "remask_ratio": float(args.remask_ratio),
            "temperature": float(args.temperature),
            "top_k": int(args.top_k),
            "top_p": float(args.top_p),
            "sample": bool(args.sample),
            "seed_with_oneshot": bool(args.seed_with_oneshot),
            "seed_keep_ratio": float(args.seed_keep_ratio),
            "air_logit_bias": float(args.air_logit_bias),
        },
        "filters": {
            "min_fill": float(args.min_fill),
            "max_fill": float(args.max_fill),
            "min_largest_component": float(args.min_largest_component),
            "max_accidental_hole": float(args.max_accidental_hole),
            "max_facade_hole": float(args.max_facade_hole),
            "max_local_gap": float(args.max_local_gap),
            "max_broken_surface": float(args.max_broken_surface),
        },
        "role_ranking": {
            "enabled": bool(args.rank_with_roles),
            "role_weight": float(args.role_weight),
            "role_entropy_weight": float(args.role_entropy_weight),
            "roof_edge_weight": float(args.roof_edge_weight),
            "role_overhang_weight": float(args.role_overhang_weight),
            "support_weight": float(args.support_weight),
            "trim_weight": float(args.trim_weight),
            "wall_roof_balance_weight": float(args.wall_roof_balance_weight),
        },
        "averages": numeric_average(rows),
        "samples": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "candidate_count": len(candidates), "averages": report["averages"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
