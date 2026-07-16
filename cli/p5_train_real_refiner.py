from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models.refiner.tiny_refiner import Tiny3DRefiner
from structure.score import jsonable_score, score_structure


def load_manifest_samples(manifest_path: Path, split: str) -> tuple[Path, list[dict]]:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    rows = [row for row in manifest["samples"] if row["metadata"]["split"] == split]
    return base, rows


def load_mask(base: Path, sample: dict) -> np.ndarray:
    arrays = np.load(base / sample["blocks"]["path"], allow_pickle=False)
    coords = arrays["coords"].astype(np.int32)
    patch_size = int(arrays["patch_size"][0])
    grid = np.zeros((patch_size, patch_size, patch_size), dtype=bool)
    if len(coords):
        grid[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    return grid


def damage_real(mask: np.ndarray, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    out = np.asarray(mask, dtype=bool).copy()
    coords = np.argwhere(out)
    if len(coords) == 0:
        return out
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    # Remove top band to simulate missing roof.
    top_y = int(hi[1])
    out[:, max(0, top_y - 1) : top_y + 1, :] = False
    # Remove a short wall/side stripe inside the bbox.
    axis = rng.choice(["x", "z"])
    if axis == "x":
        x = rng.choice([int(lo[0]), int(hi[0])])
        z0 = int(lo[2])
        z1 = int(hi[2])
        if z1 - z0 >= 3:
            z = rng.randint(z0, z1 - 2)
            out[x, max(1, int(lo[1])) : max(2, min(int(hi[1]), int(lo[1]) + 6)), z : z + 2] = False
    else:
        z = rng.choice([int(lo[2]), int(hi[2])])
        x0 = int(lo[0])
        x1 = int(hi[0])
        if x1 - x0 >= 3:
            x = rng.randint(x0, x1 - 2)
            out[x : x + 2, max(1, int(lo[1])) : max(2, min(int(hi[1]), int(lo[1]) + 6)), z] = False
    # Add isolated noise fragments.
    for _ in range(6):
        out[rng.randrange(out.shape[0]), rng.randrange(out.shape[1]), rng.randrange(out.shape[2])] = True
    return out


def make_arrays(base: Path, rows: list[dict], seed: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    xs, ys, ids = [], [], []
    for idx, row in enumerate(rows):
        target = load_mask(base, row)
        source = damage_real(target, seed + idx)
        xs.append(source.astype(np.float32))
        ys.append(target.astype(np.float32))
        ids.append(str(row["sample_id"]))
    return np.stack(xs), np.stack(ys), ids


def tensorize(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr[:, None]).to(device=device, dtype=torch.float32)


def evaluate(model: Tiny3DRefiner, x: np.ndarray, y: np.ndarray, ids: list[str], device: torch.device) -> dict:
    model.eval()
    with torch.no_grad():
        pred = torch.sigmoid(model(tensorize(x, device))).cpu().numpy()[:, 0] > 0.5
    rows = []
    for idx in range(len(x)):
        damaged_score = score_structure(x[idx] > 0.5)
        pred_score = score_structure(pred[idx])
        target_score = score_structure(y[idx] > 0.5)
        rows.append(
            {
                "sample_id": ids[idx],
                "damaged": jsonable_score(damaged_score),
                "pred": jsonable_score(pred_score),
                "target": jsonable_score(target_score),
                "improvement": float(pred_score.score - damaged_score.score),
            }
        )
    return {
        "rows": rows,
        "mean_scores": {
            "damaged": float(np.mean([row["damaged"]["score"] for row in rows])),
            "pred": float(np.mean([row["pred"]["score"] for row in rows])),
            "target": float(np.mean([row["target"]["score"] for row in rows])),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a tiny P5 refiner on real P2/P3 manifest samples.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", default=Path("reports/p5_real_refiner_eval.json"), type=Path)
    parser.add_argument("--steps", default=120, type=int)
    parser.add_argument("--batch-size", default=4, type=int)
    parser.add_argument("--seed", default=20260621, type=int)
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % (2**32 - 1))
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base, train_rows = load_manifest_samples(args.manifest, "train")
    _, val_rows = load_manifest_samples(args.manifest, "val")
    _, test_rows = load_manifest_samples(args.manifest, "test")
    eval_rows = test_rows if test_rows else val_rows
    if not train_rows or not eval_rows:
        raise ValueError("manifest must contain train and val/test samples")
    train_x, train_y, _train_ids = make_arrays(base, train_rows, args.seed)
    eval_x, eval_y, eval_ids = make_arrays(base, eval_rows, args.seed + 10_000)
    model = Tiny3DRefiner(channels=20).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3)
    pos = float((train_y < 0.5).sum() / max(1, int((train_y > 0.5).sum())))
    pos_weight = torch.tensor([min(pos, 25.0)], device=device)
    for _step in range(int(args.steps)):
        replace = len(train_x) < int(args.batch_size)
        idx = np.random.choice(len(train_x), size=int(args.batch_size), replace=replace)
        x = tensorize(train_x[idx], device)
        y = tensorize(train_y[idx], device)
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    result = evaluate(model, eval_x, eval_y, eval_ids, device)
    mean = result["mean_scores"]
    result.update(
        {
            "device": str(device),
            "steps": int(args.steps),
            "train_samples": len(train_rows),
            "eval_samples": len(eval_rows),
            "mean_improvement": float(mean["pred"] - mean["damaged"]),
            "passed_smoke": bool(mean["pred"] > mean["damaged"] and mean["pred"] > 0.70),
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["mean_scores"], ensure_ascii=False, sort_keys=True))
    return 0 if result["passed_smoke"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
