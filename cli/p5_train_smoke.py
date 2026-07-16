from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models.planner.rule_planner import PlannerConfig, plan_box_building
from models.refiner.rule_refiner import refine_semantic_plan
from models.refiner.tiny_refiner import Tiny3DRefiner
from structure.score import jsonable_score, score_structure


def make_variant(seed: int, size: int = 16) -> np.ndarray:
    rng = random.Random(seed)
    config = PlannerConfig(
        size=size,
        margin=rng.choice([3, 4, 5]),
        floors=rng.choice([1, 2]),
        floor_height=rng.choice([3, 4]),
    )
    return refine_semantic_plan(plan_box_building(config), scale=2)


def damage(mask: np.ndarray, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    out = mask.copy()
    coords = np.argwhere(out)
    if len(coords) == 0:
        return out
    max_y = int(coords[:, 1].max())
    # Remove most of the roof and a wall stripe; leave enough context.
    out[:, max_y, :] = False
    x_values = np.where(out.any(axis=(1, 2)))[0]
    z_values = np.where(out.any(axis=(0, 1)))[0]
    if len(x_values) and len(z_values):
        x0, x1 = int(x_values.min()), int(x_values.max())
        z0 = int(z_values.min())
        gap_x = rng.randint(x0 + 1, max(x0 + 1, x1 - 1))
        out[gap_x : gap_x + 2, 2:8, z0] = False
    # Add a few isolated fragments.
    for _ in range(8):
        out[rng.randrange(out.shape[0]), rng.randrange(out.shape[1]), rng.randrange(out.shape[2])] = True
    return out


def make_batch(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []
    for idx in range(count):
        target = make_variant(seed + idx)
        source = damage(target, seed + 1000 + idx)
        xs.append(source.astype(np.float32))
        ys.append(target.astype(np.float32))
    return np.stack(xs), np.stack(ys)


def tensorize(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr[:, None, :, :, :]).to(device=device, dtype=torch.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a tiny P5 refiner smoke on procedural damaged buildings.")
    parser.add_argument("--out", default=Path("reports/p5_train_smoke.json"), type=Path)
    parser.add_argument("--steps", default=80, type=int)
    parser.add_argument("--seed", default=20260620, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % (2**32 - 1))
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_x, train_y = make_batch(64, args.seed)
    test_x, test_y = make_batch(8, args.seed + 10_000)
    model = Tiny3DRefiner(channels=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    pos = float((train_y < 0.5).sum() / max(1, int((train_y > 0.5).sum())))
    pos_weight = torch.tensor([min(pos, 20.0)], device=device)
    for step in range(int(args.steps)):
        idx = np.random.choice(len(train_x), size=int(args.batch_size), replace=False)
        x = tensorize(train_x[idx], device)
        y = tensorize(train_y[idx], device)
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(tensorize(test_x, device))
        pred = torch.sigmoid(logits).cpu().numpy()[:, 0] > 0.5
    rows = []
    for idx in range(len(test_x)):
        damaged_score = score_structure(test_x[idx] > 0.5)
        pred_score = score_structure(pred[idx])
        target_score = score_structure(test_y[idx] > 0.5)
        rows.append(
            {
                "idx": idx,
                "damaged": jsonable_score(damaged_score),
                "pred": jsonable_score(pred_score),
                "target": jsonable_score(target_score),
                "improvement": float(pred_score.score - damaged_score.score),
            }
        )
    mean_damaged = float(np.mean([row["damaged"]["score"] for row in rows]))
    mean_pred = float(np.mean([row["pred"]["score"] for row in rows]))
    mean_target = float(np.mean([row["target"]["score"] for row in rows]))
    payload = {
        "device": str(device),
        "steps": int(args.steps),
        "mean_scores": {
            "damaged": mean_damaged,
            "pred": mean_pred,
            "target": mean_target,
        },
        "mean_improvement": float(mean_pred - mean_damaged),
        "passed_smoke": bool(mean_pred > mean_damaged and mean_pred > 0.80),
        "samples": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload["mean_scores"], ensure_ascii=False, sort_keys=True))
    return 0 if payload["passed_smoke"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
