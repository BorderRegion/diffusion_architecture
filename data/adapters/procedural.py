from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from data.adapters.base import AdapterResult
from data.schema import SCHEMA_VERSION, validate_manifest, validate_sample
from pipeline.generate_pipeline import projection_views
from pipeline.image_io import scale_nearest, write_grayscale_png
from structure.score import jsonable_score, score_structure


MANIFEST_SCHEMA_VERSION = "litai.unified_manifest.v1"

PROCEDURAL_PALETTE = [
    "minecraft:air",
    "minecraft:stone_bricks",
    "minecraft:oak_planks",
    "minecraft:glass",
    "minecraft:spruce_door",
]

PROCEDURAL_SEMANTIC_CLASSES = {
    "air": 0,
    "structure": 1,
    "wood": 2,
    "glass": 3,
    "door_window": 4,
    "stair_slab": 5,
    "roof": 6,
    "terrain": 7,
    "vegetation": 8,
    "liquid": 9,
    "light_detail": 10,
    "redstone": 11,
    "other": 12,
}

PROCEDURAL_BLOCK_TO_SEMANTIC = {
    0: PROCEDURAL_SEMANTIC_CLASSES["air"],
    1: PROCEDURAL_SEMANTIC_CLASSES["structure"],
    2: PROCEDURAL_SEMANTIC_CLASSES["roof"],
    3: PROCEDURAL_SEMANTIC_CLASSES["glass"],
    4: PROCEDURAL_SEMANTIC_CLASSES["door_window"],
}


def stable_json_hash(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def assign_index_split(index: int, total: int, train_ratio: float, val_ratio: float) -> str:
    train_cut = int(round(total * float(train_ratio)))
    val_cut = train_cut + int(round(total * float(val_ratio)))
    if index < train_cut:
        return "train"
    if index < val_cut:
        return "val"
    return "test"


def _rect_footprint(size: int, rng: random.Random) -> tuple[np.ndarray, str]:
    width = rng.randint(18, 34)
    depth = rng.randint(18, 34)
    x0 = rng.randint(8, max(8, size - width - 8))
    z0 = rng.randint(8, max(8, size - depth - 8))
    footprint = np.zeros((size, size), dtype=bool)
    footprint[x0 : x0 + width, z0 : z0 + depth] = True
    return footprint, "rect"


def _l_footprint(size: int, rng: random.Random) -> tuple[np.ndarray, str]:
    footprint, _style = _rect_footprint(size, rng)
    xs, zs = np.where(footprint)
    x_mid = int((xs.min() + xs.max()) // 2)
    z_mid = int((zs.min() + zs.max()) // 2)
    corner = rng.choice(("nw", "ne", "sw", "se"))
    if corner == "nw":
        footprint[xs.min() : x_mid + 1, zs.min() : z_mid + 1] = False
    elif corner == "ne":
        footprint[x_mid : xs.max() + 1, zs.min() : z_mid + 1] = False
    elif corner == "sw":
        footprint[xs.min() : x_mid + 1, z_mid : zs.max() + 1] = False
    else:
        footprint[x_mid : xs.max() + 1, z_mid : zs.max() + 1] = False
    return footprint, "l_shape"


def _wing_footprint(size: int, rng: random.Random) -> tuple[np.ndarray, str]:
    footprint = np.zeros((size, size), dtype=bool)
    cx = rng.randint(24, size - 24)
    cz = rng.randint(24, size - 24)
    width = rng.randint(16, 28)
    depth = rng.randint(16, 28)
    wing = rng.randint(8, 16)
    footprint[cx - width // 2 : cx + width // 2, cz - depth // 2 : cz + depth // 2] = True
    if rng.random() < 0.5:
        footprint[cx - wing // 2 : cx + wing // 2, cz - depth // 2 - wing : cz + depth // 2 + wing] = True
    else:
        footprint[cx - width // 2 - wing : cx + width // 2 + wing, cz - wing // 2 : cz + wing // 2] = True
    return footprint, "wing"


def _boundary(footprint: np.ndarray) -> np.ndarray:
    padded = np.pad(footprint, 1, mode="constant", constant_values=False)
    neighbors = (
        padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return footprint & ~neighbors


def make_owned_procedural_building(seed: int, size: int = 64) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Create a deterministic owned procedural building.

    The generator intentionally produces complete, simple buildings with
    varied footprints. These samples are used for the verified-license formal
    path, not as a target quality ceiling for real Minecraft aesthetics.
    """

    rng = random.Random(int(seed))
    footprint_fn = rng.choice((_rect_footprint, _l_footprint, _wing_footprint))
    footprint, style = footprint_fn(int(size), rng)
    boundary = _boundary(footprint)
    height = rng.randint(10, 24)
    floor_height = rng.choice((4, 5, 6))
    floors = max(1, height // floor_height)

    blocks = np.zeros((size, size, size), dtype=np.uint8)
    semantic = np.zeros((size, size, size), dtype=np.uint8)
    fp_x, fp_z = np.where(footprint)
    bx, bz = np.where(boundary)

    # Foundation and intermediate floors.
    for y in [0] + [min(height - 1, i * floor_height) for i in range(1, floors)]:
        blocks[fp_x, y, fp_z] = 1
        semantic[fp_x, y, fp_z] = PROCEDURAL_SEMANTIC_CLASSES["structure"]

    # Continuous exterior walls.
    for y in range(1, height):
        blocks[bx, y, bz] = 1
        semantic[bx, y, bz] = PROCEDURAL_SEMANTIC_CLASSES["structure"]

    # Flat roof with one block of clipped overhang.
    roof = footprint.copy()
    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        shifted = np.zeros_like(footprint)
        src_x = slice(max(0, -dx), min(size, size - dx))
        src_z = slice(max(0, -dz), min(size, size - dz))
        dst_x = slice(max(0, dx), min(size, size + dx))
        dst_z = slice(max(0, dz), min(size, size + dz))
        shifted[dst_x, dst_z] = footprint[src_x, src_z]
        roof |= shifted
    rx, rz = np.where(roof)
    blocks[rx, height, rz] = 2
    semantic[rx, height, rz] = PROCEDURAL_SEMANTIC_CLASSES["roof"]

    # Door and deterministic window pattern.
    front_z = int(bz.min())
    front_xs = sorted(int(x) for x, z in zip(bx.tolist(), bz.tolist()) if int(z) == front_z)
    if front_xs:
        door_x = front_xs[len(front_xs) // 2]
        blocks[max(0, door_x - 1) : min(size, door_x + 2), 1:4, front_z] = 0
        semantic[max(0, door_x - 1) : min(size, door_x + 2), 1:4, front_z] = 0
        blocks[door_x, 1:3, front_z] = 4
        semantic[door_x, 1:3, front_z] = PROCEDURAL_SEMANTIC_CLASSES["door_window"]
    for y in range(3, max(4, height - 2), floor_height):
        for x, z in zip(bx.tolist()[:: max(3, len(bx) // 28 or 3)], bz.tolist()[:: max(3, len(bz) // 28 or 3)]):
            if z == front_z and front_xs and abs(int(x) - front_xs[len(front_xs) // 2]) < 3:
                continue
            blocks[int(x), y : min(height, y + 2), int(z)] = 3
            semantic[int(x), y : min(height, y + 2), int(z)] = PROCEDURAL_SEMANTIC_CLASSES["glass"]

    # Corner columns keep intermediate states and final structures robust.
    for x, z in ((int(fp_x.min()), int(fp_z.min())), (int(fp_x.min()), int(fp_z.max())), (int(fp_x.max()), int(fp_z.min())), (int(fp_x.max()), int(fp_z.max()))):
        if footprint[x, z]:
            blocks[x, 1:height, z] = 1
            semantic[x, 1:height, z] = PROCEDURAL_SEMANTIC_CLASSES["structure"]

    meta = {
        "style": style,
        "height": int(height),
        "floors": int(floors),
        "floor_height": int(floor_height),
        "footprint_cells": int(footprint.sum()),
    }
    return blocks, semantic, meta


def sparse_from_dense(blocks: np.ndarray, semantic: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = np.argwhere(blocks > 0).astype(np.int16)
    if len(coords) == 0:
        return coords, np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int16)
    block_ids = blocks[coords[:, 0], coords[:, 1], coords[:, 2]].astype(np.int32)
    semantic_ids = semantic[coords[:, 0], coords[:, 1], coords[:, 2]].astype(np.int16)
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))
    return coords[order], block_ids[order], semantic_ids[order]


def write_previews(mask: np.ndarray, out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    previews: dict[str, str] = {}
    for name, view in projection_views(mask).items():
        arr = np.where(view, 30, 245).astype(np.uint8)
        path = out_dir / f"{name}.png"
        write_grayscale_png(path, scale_nearest(arr, 3))
        previews[name] = str(path)
    return previews


@dataclass
class ProceduralAdapter:
    """Deterministic owned procedural source used for verified P5-HR data."""

    out_dir: Path
    version: str
    name: str = "procedural"
    count: int = 500
    seed: int = 20260620
    size: int = 64
    train_ratio: float = 0.75
    val_ratio: float = 0.125

    def prepare(self) -> AdapterResult:
        manifest = prepare_owned_procedural_manifest(
            out_dir=self.out_dir,
            version=self.version,
            count=self.count,
            seed=self.seed,
            size=self.size,
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
        )
        return AdapterResult(
            adapter=self.name,
            manifest_path=Path(self.out_dir) / self.version / "manifest.json",
            samples=len(manifest["samples"]),
            rejected=0,
            content_hash=str(manifest["content_hash"]),
            license_ledger_path=Path("reports/license_ledger.csv"),
        )


def sample_record(
    sample_id: str,
    split: str,
    sample_rel: str,
    palette_rel: str,
    mapping_rel: str,
    previews: dict[str, str],
    score_payload: dict[str, Any],
    semantic_counts: dict[str, int],
    generation_meta: dict[str, Any],
    size: int,
) -> dict[str, Any]:
    non_air = int(score_payload["metrics"]["occupied"])
    total = int(size) ** 3
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample_id,
        "metadata": {
            "source": {
                "dataset": "p5hr_owned_procedural",
                "format": "deterministic_python_generator",
                "url": None,
                "title": sample_id,
                "source_sample_path": None,
            },
            "license": "verified",
            "license_class": "verified",
            "license_evidence": "owned procedural generator; no external assets",
            "size": [int(size), int(size), int(size)],
            "orientation": "canonical",
            "style": str(generation_meta["style"]),
            "use": "building",
            "split": split,
            "labels": ["owned_procedural", str(generation_meta["style"])],
            "source_group": f"owned_procedural:{sample_id}",
            "generation": generation_meta,
        },
        "blocks": {
            "path": sample_rel,
            "format": "sparse_npz",
            "coord_key": "coords",
            "block_id_key": "block_ids",
            "palette_path": palette_rel,
            "preserves_original_block_ids": True,
            "non_air": non_air,
            "air_ratio": float(1.0 - non_air / max(1, total)),
        },
        "semantic": {
            "path": sample_rel,
            "format": "sparse_npz",
            "semantic_id_key": "semantic_ids",
            "mapping_path": mapping_rel,
            "classes": dict(PROCEDURAL_SEMANTIC_CLASSES),
            "counts": semantic_counts,
        },
        "support": {
            "status": "p4_verified",
            "metrics": score_payload["metrics"],
            "score": score_payload["score"],
            "components": score_payload["components"],
        },
        "actions": {
            "status": "reserved_for_p6",
            "path": None,
            "count": 0,
        },
        "previews": previews,
        "quality": {
            "p5hr_verified": True,
            "metrics": score_payload["metrics"],
            "score": score_payload["score"],
        },
    }


def prepare_owned_procedural_manifest(
    out_dir: Path,
    version: str,
    count: int = 500,
    seed: int = 20260620,
    size: int = 64,
    train_ratio: float = 0.75,
    val_ratio: float = 0.125,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    manifest_dir = out_dir / version
    samples_dir = manifest_dir / "samples"
    if manifest_dir.exists():
        for child in sorted(manifest_dir.glob("*")):
            if child.is_dir():
                import shutil

                shutil.rmtree(child)
            else:
                child.unlink()
    samples_dir.mkdir(parents=True, exist_ok=True)
    palette_rel = "palette/global_palette.json"
    mapping_rel = "mapping/block_to_semantic.json"
    (manifest_dir / "palette").mkdir(parents=True, exist_ok=True)
    (manifest_dir / "mapping").mkdir(parents=True, exist_ok=True)
    (manifest_dir / palette_rel).write_text(
        json.dumps({"palette": PROCEDURAL_PALETTE}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (manifest_dir / mapping_rel).write_text(
        json.dumps(
            {
                "classes": PROCEDURAL_SEMANTIC_CLASSES,
                "block_to_semantic": {str(k): int(v) for k, v in PROCEDURAL_BLOCK_TO_SEMANTIC.items()},
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    samples: list[dict[str, Any]] = []
    splits: Counter[str] = Counter()
    scores: list[float] = []
    air_ratios: list[float] = []
    for index in range(int(count)):
        sample_id = f"p5hr_proc_{int(seed)}_{index:05d}"
        split = assign_index_split(index, int(count), train_ratio, val_ratio)
        blocks, semantic, generation_meta = make_owned_procedural_building(seed=int(seed) + index, size=int(size))
        mask = blocks > 0
        coords, block_ids, semantic_ids = sparse_from_dense(blocks, semantic)
        sample_dir = samples_dir / sample_id[:2] / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)
        sample_path = sample_dir / "sample.npz"
        np.savez_compressed(
            sample_path,
            coords=coords,
            block_ids=block_ids,
            semantic_ids=semantic_ids,
            patch_size=np.asarray([int(size)], dtype=np.int16),
        )
        preview_paths = write_previews(mask, sample_dir / "previews")
        rel_previews = {key: Path(path).relative_to(manifest_dir).as_posix() for key, path in preview_paths.items()}
        score_payload = jsonable_score(score_structure(mask))
        semantic_counts = {str(k): int(v) for k, v in Counter(int(v) for v in semantic_ids.tolist()).items()}
        rel_sample = sample_path.relative_to(manifest_dir).as_posix()
        record = sample_record(
            sample_id=sample_id,
            split=split,
            sample_rel=rel_sample,
            palette_rel=palette_rel,
            mapping_rel=mapping_rel,
            previews=rel_previews,
            score_payload=score_payload,
            semantic_counts=semantic_counts,
            generation_meta=generation_meta,
            size=int(size),
        )
        result = validate_sample(record)
        if not result.ok:
            raise ValueError(f"schema validation failed for {sample_id}: {result.errors}")
        samples.append(record)
        splits[split] += 1
        scores.append(float(score_payload["score"]))
        air_ratios.append(float(record["blocks"]["air_ratio"]))

    manifest_core = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "version": version,
        "source_export_dir": "owned_procedural_generator",
        "patch_size": int(size),
        "seed": int(seed),
        "splits": dict(sorted(splits.items())),
        "samples": samples,
        "rejected": [],
        "config": {
            "count": int(count),
            "train_ratio": float(train_ratio),
            "val_ratio": float(val_ratio),
            "license_class": "verified",
            "generator": "data.adapters.procedural.make_owned_procedural_building",
        },
        "summary": {
            "score_mean": float(np.mean(scores)) if scores else 0.0,
            "score_min": float(np.min(scores)) if scores else 0.0,
            "score_max": float(np.max(scores)) if scores else 0.0,
            "air_ratio_mean": float(np.mean(air_ratios)) if air_ratios else 0.0,
        },
    }
    content_hash = stable_json_hash({key: value for key, value in manifest_core.items() if key != "version"})
    manifest = {**manifest_core, "content_hash": content_hash}
    result = validate_manifest(manifest)
    if not result.ok:
        raise ValueError(f"manifest validation failed: {result.errors}")
    (manifest_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest
