from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models.planner.tiny_vae import TinyPlannerVAE
from structure.score import jsonable_score, score_structure


def load_manifest_samples(manifest_path: Path, split: str) -> tuple[Path, list[dict]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    rows = [row for row in manifest["samples"] if row["metadata"]["split"] == split]
    return Path(manifest_path).parent, rows


def load_mask(base: Path, sample: dict) -> np.ndarray:
    arrays = np.load(base / sample["blocks"]["path"], allow_pickle=False)
    coords = arrays["coords"].astype(np.int32)
    patch_size = int(arrays["patch_size"][0])
    grid = np.zeros((patch_size, patch_size, patch_size), dtype=bool)
    if len(coords):
        grid[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    return grid


def downsample_any(mask: np.ndarray, factor: int = 4) -> np.ndarray:
    size = mask.shape[0] // factor
    view = mask.reshape(size, factor, size, factor, size, factor)
    return view.any(axis=(1, 3, 5))


def upsample(mask: np.ndarray, factor: int = 4) -> np.ndarray:
    return np.repeat(np.repeat(np.repeat(mask, factor, axis=0), factor, axis=1), factor, axis=2)


def make_arrays(base: Path, rows: list[dict]) -> tuple[np.ndarray, list[np.ndarray], list[str]]:
    coarse, full, ids = [], [], []
    for row in rows:
        mask = load_mask(base, row)
        coarse.append(downsample_any(mask).astype(np.float32))
        full.append(mask)
        ids.append(str(row["sample_id"]))
    return np.stack(coarse), full, ids


def tensorize(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr[:, None]).to(device=device, dtype=torch.float32)


def vae_loss(logits: torch.Tensor, target: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    recon = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + 0.01 * kl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a tiny real-data low-resolution planner VAE smoke.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", default=Path("reports/p5_real_planner_eval.json"), type=Path)
    parser.add_argument("--steps", default=160, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--seed", default=20260621, type=int)
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % (2**32 - 1))
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base, train_rows = load_manifest_samples(args.manifest, "train")
    _, test_rows = load_manifest_samples(args.manifest, "test")
    if not test_rows:
        _, test_rows = load_manifest_samples(args.manifest, "val")
    train_x, _train_full, _train_ids = make_arrays(base, train_rows)
    test_x, test_full, test_ids = make_arrays(base, test_rows)
    model = TinyPlannerVAE(latent_dim=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    pos = float((train_x < 0.5).sum() / max(1, int((train_x > 0.5).sum())))
    pos_weight = torch.tensor([min(pos, 20.0)], device=device)
    for _step in range(int(args.steps)):
        idx = np.random.choice(len(train_x), size=int(args.batch_size), replace=len(train_x) < int(args.batch_size))
        x = tensorize(train_x[idx], device)
        logits, mu, logvar = model(x)
        loss = vae_loss(logits, x, mu, logvar, pos_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        logits, _mu, _logvar = model(tensorize(test_x, device))
        pred_coarse = torch.sigmoid(logits).cpu().numpy()[:, 0] > 0.5
    rng = np.random.default_rng(args.seed)
    rows = []
    for idx in range(len(test_x)):
        pred_full = upsample(pred_coarse[idx])
        target_full = test_full[idx]
        random_coarse = rng.random(test_x[idx].shape) < float(test_x[idx].mean())
        random_full = upsample(random_coarse)
        pred_score = score_structure(pred_full)
        target_score = score_structure(target_full)
        random_score = score_structure(random_full)
        rows.append(
            {
                "sample_id": test_ids[idx],
                "pred": jsonable_score(pred_score),
                "target": jsonable_score(target_score),
                "random": jsonable_score(random_score),
            }
        )
    mean = {
        "pred": float(np.mean([row["pred"]["score"] for row in rows])),
        "target": float(np.mean([row["target"]["score"] for row in rows])),
        "random": float(np.mean([row["random"]["score"] for row in rows])),
    }
    payload = {
        "device": str(device),
        "steps": int(args.steps),
        "train_samples": len(train_rows),
        "eval_samples": len(test_rows),
        "mean_scores": mean,
        "passed_smoke": bool(mean["pred"] > mean["random"] and mean["pred"] > 0.55),
        "samples": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(mean, ensure_ascii=False, sort_keys=True))
    return 0 if payload["passed_smoke"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
