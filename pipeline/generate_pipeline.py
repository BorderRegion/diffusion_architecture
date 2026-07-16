from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from models.planner.rule_planner import PlannerConfig, plan_box_building
from models.refiner.rule_refiner import refine_semantic_plan
from pipeline.image_io import scale_nearest, write_grayscale_png
from pipeline.schematic_export import read_schematic_occupancy, write_sponge_schematic
from structure.score import jsonable_score, score_structure


def voxel_hash(mask: np.ndarray) -> str:
    mask = np.asarray(mask, dtype=bool)
    h = hashlib.sha256()
    h.update(str(tuple(int(v) for v in mask.shape)).encode("ascii"))
    h.update(np.ascontiguousarray(mask).view(np.uint8).tobytes())
    return h.hexdigest()


def generate_rule_mask(
    seed: int,
    planner_size: int = 16,
    planner_margin: int | None = 4,
    floors: int | None = 2,
    floor_height: int | None = 4,
    refiner_scale: int = 2,
) -> np.ndarray:
    rng = random.Random(int(seed))
    size = int(planner_size)
    margin = int(planner_margin) if planner_margin is not None else rng.choice([3, 4, 5])
    chosen_floors = int(floors) if floors is not None else rng.choice([1, 2, 3])
    chosen_floor_height = int(floor_height) if floor_height is not None else rng.choice([3, 4, 5])
    margin = max(1, min(margin, max(1, size // 3)))
    plan = plan_box_building(
        PlannerConfig(
            size=size,
            margin=margin,
            floors=max(1, chosen_floors),
            floor_height=max(2, chosen_floor_height),
        )
    )
    return refine_semantic_plan(plan, scale=int(refiner_scale))


def projection_views(mask: np.ndarray) -> dict[str, np.ndarray]:
    mask = np.asarray(mask, dtype=bool)
    size_z = mask.shape[2]
    return {
        "top": mask.any(axis=1).T[::-1, :],
        "front": mask.any(axis=2).T[::-1, :],
        "side": mask.any(axis=0).T[::-1, :],
        "section": mask[:, :, size_z // 2].T[::-1, :],
    }


def write_generation_views(mask: np.ndarray, out_dir: str | Path, scale: int = 4) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for name, view in projection_views(mask).items():
        arr = np.where(view, 30, 245).astype(np.uint8)
        path = out_dir / f"{name}.png"
        write_grayscale_png(path, scale_nearest(arr, int(scale)))
        paths[name] = str(path)
    return paths


def run_generate(
    out_dir: str | Path,
    seed: int = 20260622,
    planner_size: int = 16,
    planner_margin: int | None = 4,
    floors: int | None = 2,
    floor_height: int | None = 4,
    refiner_scale: int = 2,
    block_state: str = "minecraft:stone_bricks",
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mask = generate_rule_mask(
        seed=seed,
        planner_size=planner_size,
        planner_margin=planner_margin,
        floors=floors,
        floor_height=floor_height,
        refiner_scale=refiner_scale,
    )

    schematic_path = out_dir / "building.schem"
    write_sponge_schematic(mask, schematic_path, block_state=block_state)
    roundtrip = read_schematic_occupancy(schematic_path)
    match = bool(np.array_equal(mask, roundtrip))
    views = write_generation_views(mask, out_dir / "views")
    np.savez_compressed(out_dir / "generated_voxels.npz", mask=mask.astype(np.uint8))

    score = jsonable_score(score_structure(mask))
    payload: dict[str, Any] = {
        "seed": int(seed),
        "method": "rule_planner_rule_refiner",
        "shape": [int(v) for v in mask.shape],
        "non_air": int(mask.sum()),
        "schematic": str(schematic_path),
        "voxels": str(out_dir / "generated_voxels.npz"),
        "views": views,
        "score": score,
        "round_trip": {
            "match": match,
            "generated_hash": voxel_hash(mask),
            "schematic_hash": voxel_hash(roundtrip),
        },
        "config": {
            "planner_size": int(planner_size),
            "planner_margin": None if planner_margin is None else int(planner_margin),
            "floors": None if floors is None else int(floors),
            "floor_height": None if floor_height is None else int(floor_height),
            "refiner_scale": int(refiner_scale),
            "block_state": block_state,
        },
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
