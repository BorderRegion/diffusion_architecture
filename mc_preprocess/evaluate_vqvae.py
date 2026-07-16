from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dense_samples import ShardedDenseVoxelDataset
from .evaluate_autoencoder import aggregate, fill_bucket, metric_row
from .train_autoencoder import PatchShardDataset
from .train_vqvae import VQVoxelAutoencoder, vq_logits_to_ids


def make_eval_loader(dataset: PatchShardDataset, batch_size: int, workers: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
        "generator": generator,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Minecraft voxel VQ-VAE.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples-dir", type=Path, help="Optional dense sharded samples directory to evaluate, e.g. procedural Minecraft data.")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--split", default="val")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--air-logit-bias", type=float, default=0.0)
    parser.add_argument("--crop-kinds", default=None)
    parser.add_argument("--include-labels", default=None)
    parser.add_argument("--exclude-labels", default=None)
    parser.add_argument("--min-fill", type=float, default=None)
    parser.add_argument("--max-fill", type=float, default=None)
    parser.add_argument("--max-source-dim", type=int, default=None)
    parser.add_argument("--min-source-y", type=int, default=None)
    parser.add_argument("--min-horizontal-dim", type=int, default=None)
    args = parser.parse_args(argv)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = checkpoint.get("args", {})
    filter_args = {
        "crop_kinds": args.crop_kinds if args.crop_kinds is not None else str(ckpt_args.get("crop_kinds", "")),
        "include_labels": args.include_labels if args.include_labels is not None else str(ckpt_args.get("include_labels", "")),
        "exclude_labels": args.exclude_labels if args.exclude_labels is not None else str(ckpt_args.get("exclude_labels", "")),
        "min_fill": args.min_fill if args.min_fill is not None else float(ckpt_args.get("min_fill", 0.0)),
        "max_fill": args.max_fill if args.max_fill is not None else float(ckpt_args.get("max_fill", 1.0)),
        "max_source_dim": args.max_source_dim if args.max_source_dim is not None else int(ckpt_args.get("max_source_dim", 0)),
        "min_source_y": args.min_source_y if args.min_source_y is not None else int(ckpt_args.get("min_source_y", 0)),
        "min_horizontal_dim": args.min_horizontal_dim
        if args.min_horizontal_dim is not None
        else int(ckpt_args.get("min_horizontal_dim", 0)),
    }
    if args.samples_dir is not None:
        dataset = ShardedDenseVoxelDataset(
            args.samples_dir,
            split=args.split,
            vocab_size=args.vocab_size,
            shuffle_indices=False,
            seed=args.seed,
            cache_shards=args.cache_shards,
            limit=args.limit,
        )
    else:
        dataset = PatchShardDataset(
            args.export_dir,
            split=args.split,
            vocab_size=args.vocab_size,
            shuffle_indices=False,
            seed=args.seed,
            cache_shards=args.cache_shards,
            limit=args.limit,
            **filter_args,
        )
    loader = make_eval_loader(dataset, args.batch_size, args.workers, args.seed)
    model = VQVoxelAutoencoder(
        vocab_size=dataset.vocab_size,
        embed_dim=int(ckpt_args.get("embed_dim", 20)),
        base_channels=int(ckpt_args.get("base_channels", 32)),
        latent_channels=int(ckpt_args.get("latent_channels", 192)),
        codebook_size=int(ckpt_args.get("codebook_size", 512)),
        code_dim=int(ckpt_args.get("code_dim", 192)),
        commitment_weight=float(ckpt_args.get("commitment_weight", 0.25)),
        quantizer=str(ckpt_args.get("quantizer", "standard")),
        ema_decay=float(ckpt_args.get("ema_decay", 0.99)),
        latent_downsample=int(ckpt_args.get("latent_downsample", 8)),
    )
    model.load_state_dict(checkpoint["model"])
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    rows: list[Dict[str, float]] = []
    by_fill: dict[str, list[Dict[str, float]]] = defaultdict(list)
    code_counter: Counter[int] = Counter()
    with torch.no_grad():
        for batch in loader:
            target = batch.to(device, non_blocking=True).long()
            logits, code_ids, _, _ = model(target)
            pred = vq_logits_to_ids(logits, args.air_logit_bias)
            ids, counts = np.unique(code_ids.detach().cpu().numpy(), return_counts=True)
            for code_id, count in zip(ids.tolist(), counts.tolist()):
                code_counter[int(code_id)] += int(count)
            for row in metric_row(pred, target):
                rows.append(row)
                by_fill[fill_bucket(row["target_non_air_ratio"])].append(row)

    total_codes = sum(code_counter.values())
    probs = np.asarray([count / max(1, total_codes) for _, count in code_counter.items()], dtype=np.float64)
    code_perplexity = float(np.exp(-(probs * np.log(probs + 1e-12)).sum())) if len(probs) else 0.0
    fill_order = ["lt_0.5pct", "0.5_2pct", "2_5pct", "5_10pct", "10_20pct", "20_50pct", "ge_50pct"]
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": int(checkpoint.get("step", -1)),
        "export_dir": str(args.export_dir),
        "samples_dir": str(args.samples_dir) if args.samples_dir is not None else None,
        "split": args.split,
        "samples": len(rows),
        "batch_size": args.batch_size,
        "device": str(device),
        "filter_args": filter_args,
        "decode": {"air_logit_bias": float(args.air_logit_bias)},
        "overall": aggregate(rows),
        "by_fill_bucket": {bucket: aggregate(by_fill[bucket]) for bucket in fill_order if by_fill[bucket]},
        "codebook": {
            "total_tokens": int(total_codes),
            "used_codes": len(code_counter),
            "perplexity": code_perplexity,
            "top_codes": [{"code": code, "count": count} for code, count in code_counter.most_common(20)],
        },
    }
    output = args.output or (args.checkpoint.parent / f"eval_vq_{args.split}_step_{report['checkpoint_step']:07d}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "overall": report["overall"], "codebook": report["codebook"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
