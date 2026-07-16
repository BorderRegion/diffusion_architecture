from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import torch

from .train_autoencoder import PatchShardDataset, VoxelAutoencoder, make_loader


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fill_bucket(ratio: float) -> str:
    if ratio < 0.005:
        return "lt_0.5pct"
    if ratio < 0.02:
        return "0.5_2pct"
    if ratio < 0.05:
        return "2_5pct"
    if ratio < 0.10:
        return "5_10pct"
    if ratio < 0.20:
        return "10_20pct"
    if ratio < 0.50:
        return "20_50pct"
    return "ge_50pct"


def metric_row(pred: torch.Tensor, target: torch.Tensor) -> list[Dict[str, float]]:
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    rows = []
    for p, t in zip(pred_np, target_np):
        target_non_air = t != 0
        pred_non_air = p != 0
        correct = p == t
        union = np.logical_or(target_non_air, pred_non_air)
        inter = np.logical_and(target_non_air, pred_non_air)
        exact_inter = np.logical_and(correct, target_non_air)
        row = {
            "acc": float(correct.mean()),
            "target_non_air_ratio": float(target_non_air.mean()),
            "pred_non_air_ratio": float(pred_non_air.mean()),
            "occupancy_iou": float(inter.sum() / max(1, union.sum())),
            "non_air_acc": float(correct[target_non_air].mean()) if bool(target_non_air.any()) else math.nan,
            "non_air_precision": float(exact_inter.sum() / max(1, pred_non_air.sum())) if bool(pred_non_air.any()) else math.nan,
            "target_non_air": int(target_non_air.sum()),
            "pred_non_air": int(pred_non_air.sum()),
        }
        rows.append(row)
    return rows


def aggregate(rows: list[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {"count": 0}
    keys = [key for key in rows[0] if isinstance(rows[0][key], (int, float))]
    out: Dict[str, float] = {"count": len(rows)}
    for key in keys:
        vals = [float(row[key]) for row in rows if not math.isnan(float(row[key]))]
        if vals:
            out[key] = float(sum(vals) / len(vals))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Minecraft voxel autoencoder on patch shards.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--split", default="val")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    dataset = PatchShardDataset(
        args.export_dir,
        split=args.split,
        vocab_size=args.vocab_size,
        shuffle_indices=False,
        seed=args.seed,
        cache_shards=args.cache_shards,
        limit=args.limit,
    )
    loader = make_loader(dataset, args.batch_size, args.workers, args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = checkpoint.get("args", {})
    model = VoxelAutoencoder(
        vocab_size=dataset.vocab_size,
        embed_dim=int(ckpt_args.get("embed_dim", 16)),
        base_channels=int(ckpt_args.get("base_channels", 24)),
        latent_channels=int(ckpt_args.get("latent_channels", 128)),
    )
    model.load_state_dict(checkpoint["model"])
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    rows: list[Dict[str, float]] = []
    by_fill: dict[str, list[Dict[str, float]]] = defaultdict(list)
    with torch.no_grad():
        for batch in loader:
            target = batch.to(device, non_blocking=True).long()
            logits = model(target)
            pred = logits.argmax(dim=1)
            for row in metric_row(pred, target):
                rows.append(row)
                by_fill[fill_bucket(row["target_non_air_ratio"])].append(row)

    fill_order = ["lt_0.5pct", "0.5_2pct", "2_5pct", "5_10pct", "10_20pct", "20_50pct", "ge_50pct"]
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": int(checkpoint.get("step", -1)),
        "export_dir": str(args.export_dir),
        "split": args.split,
        "samples": len(rows),
        "batch_size": args.batch_size,
        "device": str(device),
        "overall": aggregate(rows),
        "by_fill_bucket": {bucket: aggregate(by_fill[bucket]) for bucket in fill_order if by_fill[bucket]},
    }
    output = args.output or (args.checkpoint.parent / f"eval_{args.split}_step_{report['checkpoint_step']:07d}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "overall": report["overall"], "by_fill_bucket": report["by_fill_bucket"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
