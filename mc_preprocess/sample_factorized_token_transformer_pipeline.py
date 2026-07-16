from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .preview_recon import make_contact_sheet
from .sample_factorized_pipeline import (
    connected_component_metrics,
    load_json,
    load_refiner,
    refiner_logits,
    render_sample,
)
from .train_factorized_token_transformer_prior import (
    BBOX_FILL_BUCKET_ORDER,
    FILL_BUCKET_ORDER,
    FOOTPRINT_BUCKET_ORDER,
    HEIGHT_BUCKET_ORDER,
    HVOID_BUCKET_ORDER,
    LARGEST_COMPONENT_BUCKET_ORDER,
    COMPONENT_BUCKET_ORDER,
    CROP_KIND_ORDER,
    FactorizedTokenTransformerPrior,
    block_tokens_to_grid,
    manual_condition_ids,
)


def load_model_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    args = checkpoint.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("checkpoint args must be a dict")
    return args


def load_token_prior(path: Path, device: torch.device) -> tuple[FactorizedTokenTransformerPrior, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    args = load_model_args(checkpoint)
    config_path = path.parent / "config.json"
    config = load_json(config_path) if config_path.exists() else {}
    vocab_size = int(config.get("vocab_size") or args.get("vocab_size") or (1 << (int(args.get("token_block", 2)) ** 3)))
    seq_len = int(config.get("seq_len") or args.get("seq_len") or 512)
    condition_sizes = [int(v) for v in (config.get("condition_sizes") or [])]
    model = FactorizedTokenTransformerPrior(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=int(args.get("d_model", config.get("d_model", 256))),
        layers=int(args.get("layers", config.get("layers", 6))),
        heads=int(args.get("heads", config.get("heads", 8))),
        dropout=float(args.get("dropout", config.get("dropout", 0.1))),
        ff_mult=int(args.get("ff_mult", config.get("ff_mult", 4))),
        condition_sizes=condition_sizes,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    merged_args = dict(args)
    for key in ("patch_size", "factor", "grid_size", "token_block", "macro_size", "seq_len", "vocab_size", "condition_mode", "condition_sizes"):
        if key in config:
            merged_args[key] = config[key]
    return model, merged_args


def filter_logits(logits: torch.Tensor, top_k: int = 0, top_p: float = 0.0) -> torch.Tensor:
    filtered = logits
    if top_k and top_k > 0:
        k = min(int(top_k), int(filtered.shape[-1]))
        values = torch.topk(filtered, k, dim=-1).values[..., -1, None]
        filtered = filtered.masked_fill(filtered < values, float("-inf"))
    if top_p and 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = probs.cumsum(dim=-1)
        remove = cumulative > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        filtered = torch.full_like(filtered, float("-inf"))
        filtered.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
    return filtered


@torch.no_grad()
def sample_tokens(
    model: FactorizedTokenTransformerPrior,
    count: int,
    condition: torch.Tensor | None,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
    greedy: bool = False,
    sample_block_size: int = 1,
) -> torch.Tensor:
    device = next(model.parameters()).device
    tokens = torch.zeros((int(count), model.seq_len), dtype=torch.long, device=device)
    temp = max(float(temperature), 1e-6)
    block_size = max(1, int(sample_block_size))
    for pos in range(0, model.seq_len, block_size):
        end = min(model.seq_len, pos + block_size)
        start = torch.full((int(count), 1), model.start_token, device=device, dtype=torch.long)
        if pos == 0:
            inputs = torch.cat([start, tokens[:, : end - 1]], dim=1) if end > 1 else start
        else:
            inputs = torch.cat([start, tokens[:, : end - 1]], dim=1)
        logits = model.logits_from_inputs(inputs, condition)[:, pos:end, :] / temp
        logits = filter_logits(logits, top_k=top_k, top_p=top_p)
        if greedy:
            next_token = logits.argmax(dim=-1)
        else:
            flat_logits = logits.reshape(-1, logits.shape[-1])
            probs = torch.softmax(flat_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).view(int(count), end - pos)
        tokens[:, pos:end] = next_token
    return tokens


@torch.no_grad()
def sample_pipeline(args: argparse.Namespace) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    factorized_summary = load_json(args.factorized_dir / "reports" / "summary.json")
    patch_size = int(factorized_summary["patch_size"])
    colors_table = np.asarray([(255, 255, 255), (94, 92, 87)], dtype=np.uint8)

    prior, prior_args = load_token_prior(args.token_prior_checkpoint, device)
    factor = int(prior_args.get("factor", 4))
    token_block = int(prior_args.get("token_block", 2))
    grid_size = int(prior_args.get("grid_size", patch_size // factor))
    if patch_size // factor != grid_size:
        raise ValueError(f"prior grid_size={grid_size} does not match factor f{factor} for patch_size={patch_size}")
    condition_mode = str(prior_args.get("condition_mode", "none"))
    condition_sizes = [int(v) for v in prior_args.get("condition_sizes", [])]
    condition = None
    if condition_sizes:
        ids = manual_condition_ids(
            condition_mode,
            args.fill_bucket,
            args.crop_kind,
            args.footprint_bucket,
            args.height_bucket,
            args.component_bucket,
            args.largest_component_bucket,
            args.bbox_fill_bucket,
            args.hvoid_bucket,
        )
        condition = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0).expand(args.count, -1)

    refiner = load_refiner(args.refiner_f1, factor, 1, patch_size, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dense_samples = []
    rows = []
    image_paths = []
    refiner_coord_cache: dict[int, torch.Tensor] = {}

    sample_batch_size = int(args.sample_batch_size) if int(args.sample_batch_size) > 0 else int(args.count)
    token_chunks = []
    for start_idx in range(0, int(args.count), sample_batch_size):
        chunk_count = min(sample_batch_size, int(args.count) - start_idx)
        chunk_condition = condition[start_idx : start_idx + chunk_count] if condition is not None else None
        token_chunks.append(
            sample_tokens(
                prior,
                chunk_count,
                chunk_condition,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                greedy=args.greedy,
                sample_block_size=args.sample_block_size,
            ).detach().cpu()
        )
    tokens = torch.cat(token_chunks, dim=0) if token_chunks else torch.zeros((0, prior.seq_len), dtype=torch.long)
    token_np = tokens.detach().cpu().numpy().astype(np.int16, copy=False)
    coarse_np = np.stack([block_tokens_to_grid(row, grid_size, token_block) for row in token_np], axis=0)
    from .sample_factorized_pipeline import decode_occupancy_logits

    occ_chunks = []
    for start_idx in range(0, int(args.count), sample_batch_size):
        end_idx = min(int(args.count), start_idx + sample_batch_size)
        coarse_occ = torch.from_numpy(coarse_np[start_idx:end_idx].astype(np.float32, copy=False)).to(device).unsqueeze(1)
        logits = refiner_logits(refiner, coarse_occ, refiner_coord_cache, device)
        x = decode_occupancy_logits(
            logits,
            float(args.threshold_f1),
            decode_mode=args.decode_mode_f1,
            budget_source=coarse_occ,
            topk_ratio=float(args.topk_ratio_f1),
            topk_alpha=float(args.topk_alpha),
            topk_beta=float(args.topk_beta),
            topk_count=int(args.topk_count),
            restrict_to_budget=args.restrict_to_budget,
        )
        occ_chunks.append(x[:, 0].detach().cpu().numpy().astype(bool))

    occ_batch = np.concatenate(occ_chunks, axis=0) if occ_chunks else np.zeros((0, patch_size, patch_size, patch_size), dtype=bool)
    for idx in range(args.count):
        occ_np = occ_batch[idx]
        dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
        dense[occ_np] = 1
        dense_samples.append(dense)
        metrics = connected_component_metrics(occ_np)
        row = {
            "sample_index": idx,
            "coarse_fill_ratio": float(coarse_np[idx].mean()),
            "fill_ratio": float(occ_np.mean()),
            "non_air": int(occ_np.sum()),
            "material_unique": int(bool(occ_np.any())),
            **metrics,
        }
        rows.append(row)
        out_path = args.output_dir / f"sample_{idx:03d}.png"
        render_sample(dense, colors_table, row, out_path, args.panel, args.max_points, args.seed + idx)
        image_paths.append(out_path)

    dense_arr = np.stack(dense_samples, axis=0) if dense_samples else np.zeros((0, patch_size, patch_size, patch_size), dtype=np.int16)
    np.savez_compressed(
        args.output_dir / "samples.npz",
        dense=dense_arr,
        **{f"coarse_f{factor}": coarse_np.astype(np.uint8)},
        tokens=token_np,
    )
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png", thumb_width=args.thumb_width)
    report = {
        "count": args.count,
        "device": str(device),
        "patch_size": patch_size,
        "coarse_factor": factor,
        "grid_size": grid_size,
        "token_block": token_block,
        "seq_len": prior.seq_len,
        "vocab_size": prior.vocab_size,
        "condition_mode": condition_mode,
        "condition": {
            "fill_bucket": args.fill_bucket,
            "crop_kind": args.crop_kind,
            "footprint_bucket": args.footprint_bucket,
            "height_bucket": args.height_bucket,
            "component_bucket": args.component_bucket,
            "largest_component_bucket": args.largest_component_bucket,
            "bbox_fill_bucket": args.bbox_fill_bucket,
            "hvoid_bucket": args.hvoid_bucket,
        },
        "sampling": {
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "greedy": args.greedy,
            "sample_block_size": args.sample_block_size,
            "sample_batch_size": sample_batch_size,
            "exact_autoregressive": int(args.sample_block_size) <= 1,
            "seed": args.seed,
        },
        "decode": {
            "mode_f1": args.decode_mode_f1,
            "threshold_f1": args.threshold_f1,
            "topk_ratio_f1": args.topk_ratio_f1,
            "topk_alpha": args.topk_alpha,
            "topk_beta": args.topk_beta,
            "topk_count": args.topk_count,
            "restrict_to_budget": args.restrict_to_budget,
        },
        "dense_encoding": "0=air; 1=occupied structure placeholder",
        "checkpoints": {
            "token_prior": str(args.token_prior_checkpoint),
            "refiner_f1": str(args.refiner_f1),
        },
        "samples": rows,
        "avg_coarse_fill_ratio": float(np.mean([row["coarse_fill_ratio"] for row in rows])) if rows else 0.0,
        "avg_fill_ratio": float(np.mean([row["fill_ratio"] for row in rows])) if rows else 0.0,
        "avg_largest_component_ratio": float(np.mean([row["largest_component_ratio"] for row in rows])) if rows else 0.0,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "count": args.count, "avg_fill_ratio": report["avg_fill_ratio"]}, ensure_ascii=False, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample a factorized f4 token Transformer prior through the f4->f1 decoder.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--token-prior-checkpoint", type=Path, required=True)
    parser.add_argument("--refiner-f1", type=Path)
    parser.add_argument("--refiner-f4-f1", type=Path)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--sample-block-size", type=int, default=1)
    parser.add_argument("--sample-batch-size", type=int, default=0)
    parser.add_argument("--fill-bucket", choices=FILL_BUCKET_ORDER, default="5_10pct")
    parser.add_argument("--crop-kind", choices=CROP_KIND_ORDER, default="whole_padded")
    parser.add_argument("--footprint-bucket", choices=FOOTPRINT_BUCKET_ORDER, default="medium")
    parser.add_argument("--height-bucket", choices=HEIGHT_BUCKET_ORDER, default="mid")
    parser.add_argument("--component-bucket", choices=COMPONENT_BUCKET_ORDER, default="target")
    parser.add_argument("--largest-component-bucket", choices=LARGEST_COMPONENT_BUCKET_ORDER, default="target")
    parser.add_argument("--bbox-fill-bucket", choices=BBOX_FILL_BUCKET_ORDER, default="target")
    parser.add_argument("--hvoid-bucket", choices=HVOID_BUCKET_ORDER, default="target")
    parser.add_argument("--threshold-f1", type=float, default=0.55)
    parser.add_argument("--decode-mode-f1", choices=("threshold", "topk-ratio", "topk-linear", "topk-count"), default="threshold")
    parser.add_argument("--topk-ratio-f1", type=float, default=16.64)
    parser.add_argument("--topk-alpha", type=float, default=16.64)
    parser.add_argument("--topk-beta", type=float, default=0.0)
    parser.add_argument("--topk-count", type=int, default=0)
    parser.add_argument("--restrict-to-budget", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--panel", type=int, default=220)
    parser.add_argument("--thumb-width", type=int, default=360)
    parser.add_argument("--max-points", type=int, default=120_000)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    if args.refiner_f4_f1 is not None and args.refiner_f1 is None:
        args.refiner_f1 = args.refiner_f4_f1
    if args.refiner_f1 is None:
        parser.error("--refiner-f1 is required")
    return sample_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
