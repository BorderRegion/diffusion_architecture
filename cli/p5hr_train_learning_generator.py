from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from cli.p5_train_real_planner import downsample_any, upsample
from cli.p5_train_real_refiner import load_mask
from models.planner.conditioned_generator import ConditionedPlannerMLP
from models.refiner.tiny_refiner import Tiny3DRefiner
from pipeline.generate_pipeline import write_generation_views
from pipeline.schematic_export import read_schematic_occupancy, write_sponge_schematic
from structure.metrics.fidelity import fidelity_metrics, fidelity_score
from structure.score import jsonable_score, score_structure


STYLE_NAMES = ("rect", "l_shape", "wing", "unknown")


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows_for_split(manifest: dict[str, Any], split: str) -> list[dict[str, Any]]:
    return [row for row in manifest["samples"] if row["metadata"]["split"] == split]


def downsample_2d_any(mask2d: np.ndarray, size: int = 16) -> np.ndarray:
    arr = np.asarray(mask2d, dtype=bool)
    if arr.shape[0] % int(size) or arr.shape[1] % int(size):
        raise ValueError(f"2D mask shape {arr.shape} must be divisible by size={size}")
    fx, fz = arr.shape[0] // int(size), arr.shape[1] // int(size)
    return arr.reshape(size, fx, size, fz).any(axis=(1, 3)).astype(np.float32)


def condition_from_sample(sample: dict[str, Any], mask: np.ndarray | None = None, noise: np.ndarray | None = None) -> np.ndarray:
    meta = sample["metadata"].get("generation", {})
    style = str(sample["metadata"].get("style") or meta.get("style") or "unknown")
    one_hot = np.zeros((len(STYLE_NAMES),), dtype=np.float32)
    one_hot[STYLE_NAMES.index(style if style in STYLE_NAMES else "unknown")] = 1.0
    size = float(sample["metadata"]["size"][0])
    height = float(meta.get("height", 16.0)) / max(1.0, size)
    floors = float(meta.get("floors", 2.0)) / 8.0
    floor_height = float(meta.get("floor_height", 4.0)) / 8.0
    footprint = float(meta.get("footprint_cells", 400.0)) / max(1.0, size * size)
    air_ratio = float(sample["blocks"].get("air_ratio", 0.98))
    base = np.asarray([height, floors, floor_height, footprint, air_ratio], dtype=np.float32)
    if noise is None:
        noise = np.zeros((8,), dtype=np.float32)
    plot = np.zeros((16, 16), dtype=np.float32)
    if mask is not None:
        plot = downsample_2d_any(np.asarray(mask, dtype=bool).any(axis=1), size=16)
    return np.concatenate([one_hot, base, plot.reshape(-1), noise.astype(np.float32)], axis=0)


def make_arrays(base: Path, rows: list[dict[str, Any]], seed: int, noise_scale: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[str]]:
    rng = np.random.default_rng(int(seed))
    conds, coarse, full, ids = [], [], [], []
    for row in rows:
        noise = rng.normal(0.0, float(noise_scale), size=(8,)).astype(np.float32)
        mask = load_mask(base, row)
        conds.append(condition_from_sample(row, mask=mask, noise=noise))
        coarse.append(downsample_any(mask).astype(np.float32))
        full.append(mask)
        ids.append(str(row["sample_id"]))
    return np.stack(conds), np.stack(coarse), np.stack(full), full, ids


def tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32)


def train_planner(
    model: ConditionedPlannerMLP,
    train_cond: np.ndarray,
    train_coarse: np.ndarray,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> None:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3)
    pos = float((train_coarse < 0.5).sum() / max(1, int((train_coarse > 0.5).sum())))
    pos_weight = torch.tensor([min(pos, 20.0)], device=device)
    for _step in range(int(steps)):
        idx = np.random.choice(len(train_coarse), size=int(batch_size), replace=len(train_coarse) < int(batch_size))
        cond = tensor(train_cond[idx], device)
        y = tensor(train_coarse[idx, None], device)
        logits = model(cond)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def train_refiner(
    model: Tiny3DRefiner,
    train_coarse: np.ndarray,
    train_full: np.ndarray,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> None:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3)
    train_x = np.stack([upsample(item).astype(np.float32) for item in train_coarse])
    train_y = train_full.astype(np.float32)
    pos = float((train_y < 0.5).sum() / max(1, int((train_y > 0.5).sum())))
    pos_weight = torch.tensor([min(pos, 25.0)], device=device)
    for _step in range(int(steps)):
        idx = np.random.choice(len(train_y), size=int(batch_size), replace=len(train_y) < int(batch_size))
        x = tensor(train_x[idx, None], device)
        y = tensor(train_y[idx, None], device)
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def generate_masks(
    planner: ConditionedPlannerMLP,
    refiner: Tiny3DRefiner,
    cond: np.ndarray,
    device: torch.device,
    planner_threshold: float,
    refiner_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    planner.eval()
    refiner.eval()
    with torch.no_grad():
        coarse_prob = torch.sigmoid(planner(tensor(cond, device))).cpu().numpy()[:, 0]
        coarse = coarse_prob >= float(planner_threshold)
        full_input = np.stack([upsample(item).astype(np.float32) for item in coarse])
        refined_prob = torch.sigmoid(refiner(tensor(full_input[:, None], device))).cpu().numpy()[:, 0]
        refined = refined_prob >= float(refiner_threshold)
    return coarse, refined


def postprocess_refined(coarse: np.ndarray, refined: np.ndarray, mode: str) -> np.ndarray:
    coarse_full = np.stack([upsample(item).astype(bool) for item in coarse])
    if mode == "refined":
        return refined
    if mode == "coarse":
        return coarse_full
    if mode == "union":
        return refined | coarse_full
    if mode == "intersection":
        return refined & coarse_full
    raise ValueError(f"unknown postprocess mode: {mode}")


def write_generated_samples(
    out_dir: Path,
    generated: np.ndarray,
    targets: np.ndarray,
    ids: list[str],
    block_state: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, mask in enumerate(generated):
        sample_dir = out_dir / f"{idx:04d}_{ids[idx]}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(sample_dir / "generated_voxels.npz", mask=mask.astype(np.uint8), target=targets[idx].astype(np.uint8))
        schematic = sample_dir / "building.schem"
        write_sponge_schematic(mask, schematic, block_state=block_state)
        roundtrip = read_schematic_occupancy(schematic)
        views = write_generation_views(mask, sample_dir / "views")
        f_metrics = fidelity_metrics(mask, targets[idx])
        score = score_structure(mask)
        rows.append(
            {
                "sample_id": ids[idx],
                "path": str(sample_dir / "generated_voxels.npz"),
                "schematic": str(schematic),
                "views": views,
                "round_trip_match": bool(np.array_equal(mask, roundtrip)),
                "score": jsonable_score(score),
                "fidelity": f_metrics,
                "fidelity_score": fidelity_score(f_metrics),
            }
        )
    return rows


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {"mean": float(arr.mean()), "std": float(arr.std()), "min": float(arr.min()), "max": float(arr.max())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and sample a real learned P5-HR planner->refiner generator.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/p5hr_learning_generate"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/p5hr_learning_generator.pt"))
    parser.add_argument("--report", type=Path, default=Path("reports/p5hr_learning_generator_report.json"))
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260620)
    parser.add_argument("--planner-steps", type=int, default=800)
    parser.add_argument("--refiner-steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--planner-threshold", type=float, default=0.5)
    parser.add_argument("--refiner-threshold", type=float, default=0.5)
    parser.add_argument("--postprocess", choices=("refined", "coarse", "union", "intersection"), default="union")
    parser.add_argument("--noise-scale", type=float, default=0.03)
    parser.add_argument("--block-state", default="minecraft:stone_bricks")
    args = parser.parse_args(argv)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed) % (2**32 - 1))
    random.seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = load_manifest(args.manifest)
    base = args.manifest.parent
    train_rows = rows_for_split(manifest, "train")
    test_rows = rows_for_split(manifest, "test")[: int(args.count)]
    if not train_rows or not test_rows:
        raise ValueError("manifest must contain train and test rows")

    train_cond, train_coarse, train_full, _train_masks, _train_ids = make_arrays(base, train_rows, int(args.seed), noise_scale=0.0)
    test_cond, test_coarse, test_full, _test_masks, test_ids = make_arrays(base, test_rows, int(args.seed) + 10_000, noise_scale=float(args.noise_scale))
    planner = ConditionedPlannerMLP(condition_dim=train_cond.shape[1], hidden_dim=384, size=16).to(device)
    refiner = Tiny3DRefiner(channels=20).to(device)
    train_planner(planner, train_cond, train_coarse, int(args.planner_steps), int(args.batch_size), device)
    train_refiner(refiner, train_coarse, train_full, int(args.refiner_steps), max(1, int(args.batch_size) // 2), device)
    pred_coarse, raw_pred_full = generate_masks(
        planner,
        refiner,
        test_cond,
        device,
        planner_threshold=float(args.planner_threshold),
        refiner_threshold=float(args.refiner_threshold),
    )
    pred_full = postprocess_refined(pred_coarse, raw_pred_full, str(args.postprocess))
    rows = write_generated_samples(args.out_dir, pred_full, test_full, test_ids, block_state=str(args.block_state))
    scores = [float(row["score"]["score"]) for row in rows]
    fidelity_scores = [float(row["fidelity_score"]) for row in rows]
    target_scores = [float(score_structure(mask).score) for mask in test_full]
    roundtrip_pass = all(bool(row["round_trip_match"]) for row in rows)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "planner_state": planner.state_dict(),
            "refiner_state": refiner.state_dict(),
            "condition_dim": int(train_cond.shape[1]),
            "condition_uses_plot": True,
            "style_names": STYLE_NAMES,
            "config": vars(args),
        },
        args.checkpoint,
    )
    payload = {
        "method": "conditioned_learning_planner_refiner",
        "device": str(device),
        "manifest": str(args.manifest),
        "checkpoint": str(args.checkpoint),
        "out_dir": str(args.out_dir),
        "count": len(rows),
        "train_samples": len(train_rows),
        "planner_steps": int(args.planner_steps),
        "refiner_steps": int(args.refiner_steps),
        "postprocess": str(args.postprocess),
        "condition_dim": int(train_cond.shape[1]),
        "condition_uses_plot": True,
        "roundtrip_pass": bool(roundtrip_pass),
        "score": summarize(scores),
        "target_score": summarize(target_scores),
        "fidelity_score": summarize(fidelity_scores),
        "rows": rows,
        "passed_smoke": bool(roundtrip_pass and np.mean(scores) >= np.mean(target_scores) - 0.05),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"passed_smoke": payload["passed_smoke"], "score": payload["score"], "fidelity": payload["fidelity_score"]}, sort_keys=True))
    return 0 if payload["passed_smoke"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
