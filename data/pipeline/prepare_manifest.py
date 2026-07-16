from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from cli.audit import (
    DEFAULT_THRESHOLDS,
    classify_sample,
    compute_patch_metrics,
    load_patch,
    occupancy_from_coords,
    read_jsonl,
)
from data.schema import SCHEMA_VERSION, validate_manifest, validate_sample


MANIFEST_SCHEMA_VERSION = "litai.unified_manifest.v1"
NON_BUILDING_TEXT = re.compile(
    r"\b(ship|boat|airship|aircraft|airplane|plane|car|truck|tank|train|locomotive|rocket|spaceship|vehicle|"
    r"transport|assault|fighter|helicopter|dragon|statue|sculpture|pixel|map art|farm|tree|terrain|island|cave|mountain|organic)\b",
    re.I,
)

SEMANTIC_CLASSES = {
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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def stable_json_hash(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_palette(export_dir: Path) -> list[str]:
    payload = json.loads((export_dir / "global_palette.json").read_text(encoding="utf-8"))
    mapping = payload.get("palette", payload) if isinstance(payload, dict) else payload
    if isinstance(mapping, dict):
        inverse = [None] * (max(int(v) for v in mapping.values()) + 1 if mapping else 0)
        for state, idx in mapping.items():
            inverse[int(idx)] = str(state)
        return [item if item is not None else "minecraft:air" for item in inverse]
    return [str(item) for item in mapping]


def semantic_for_state(state: str) -> int:
    name = state.lower().split("[", 1)[0].replace("minecraft:", "")
    if name == "air":
        return SEMANTIC_CLASSES["air"]
    if any(word in name for word in ("grass", "dirt", "sand", "gravel", "stone", "ore", "clay", "snow")) and not any(
        word in name for word in ("brick", "stairs", "slab", "wall")
    ):
        return SEMANTIC_CLASSES["terrain"]
    if any(word in name for word in ("leaves", "sapling", "vine", "flower", "mushroom", "bamboo", "cactus")):
        return SEMANTIC_CLASSES["vegetation"]
    if any(word in name for word in ("water", "lava")):
        return SEMANTIC_CLASSES["liquid"]
    if any(word in name for word in ("glass", "pane")):
        return SEMANTIC_CLASSES["glass"]
    if any(word in name for word in ("door", "trapdoor", "fence_gate")):
        return SEMANTIC_CLASSES["door_window"]
    if any(word in name for word in ("stairs", "slab", "step")):
        return SEMANTIC_CLASSES["stair_slab"]
    if any(word in name for word in ("roof", "shingle")):
        return SEMANTIC_CLASSES["roof"]
    if any(word in name for word in ("log", "wood", "planks", "timber")):
        return SEMANTIC_CLASSES["wood"]
    if any(word in name for word in ("torch", "lantern", "lamp", "glowstone", "sea_lantern")):
        return SEMANTIC_CLASSES["light_detail"]
    if any(word in name for word in ("redstone", "command_block", "repeater", "comparator", "piston", "observer")):
        return SEMANTIC_CLASSES["redstone"]
    if any(word in name for word in ("brick", "concrete", "terracotta", "wool", "wall", "fence", "pillar", "quartz", "block")):
        return SEMANTIC_CLASSES["structure"]
    return SEMANTIC_CLASSES["other"]


def build_block_to_semantic(palette: list[str]) -> np.ndarray:
    mapping = np.zeros(len(palette), dtype=np.int16)
    for idx, state in enumerate(palette):
        mapping[idx] = semantic_for_state(state)
    return mapping


def render_binary_projection(grid2d: np.ndarray, scale: int = 3) -> Image.Image:
    arr = np.where(grid2d, 30, 245).astype(np.uint8)
    return Image.fromarray(arr, mode="L").resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.Resampling.NEAREST)


def write_previews(sample_dir: Path, coords: np.ndarray, patch_size: int) -> dict[str, str]:
    grid = occupancy_from_coords(coords.astype(np.int32, copy=False), patch_size)
    views = {
        "top": grid.any(axis=1).T[::-1, :],
        "front": grid.any(axis=2).T[::-1, :],
        "side": grid.any(axis=0).T[::-1, :],
        "section": grid[:, :, patch_size // 2].T[::-1, :],
    }
    preview_dir = sample_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, str] = {}
    for name, view in views.items():
        path = preview_dir / f"{name}.png"
        render_binary_projection(view).save(path)
        out[name] = str(path)
    return out


def row_group_key(row: dict[str, Any]) -> str:
    for key in ("split_key", "sample_id", "augmentation_source_patch_id", "original_patch_id"):
        value = row.get(key)
        if value:
            return f"{key}:{value}"
    return f"patch_id:{row.get('patch_id')}"


def assign_group_split(group_key: str, train: float, val: float) -> str:
    digest = hashlib.sha1(group_key.encode("utf-8", errors="replace")).digest()
    frac = int.from_bytes(digest[:8], "big") / float(2**64 - 1)
    if frac < train:
        return "train"
    if frac < train + val:
        return "val"
    return "test"


def should_filter_row(metrics: dict[str, Any], row: dict[str, Any], thresholds: dict[str, float]) -> list[str]:
    _status, reasons = classify_sample(metrics, thresholds)
    title = str(row.get("title") or "")
    if NON_BUILDING_TEXT.search(title):
        reasons.append("non_building_text")
    if row.get("license_group", row.get("license", "missing")) in {"unknown", "missing"}:
        reasons.append("license_unverified")
    return sorted(set(reasons))


def select_rows(export_dir: Path, limit: int, seed: int) -> list[dict[str, Any]]:
    rows = list(read_jsonl(export_dir / "patch_manifest.jsonl"))
    rng = random.Random(seed)
    if int(limit) <= 0 or int(limit) >= len(rows):
        rows = list(rows)
    else:
        rows = rng.sample(rows, int(limit))
    rows.sort(key=lambda row: str(row.get("patch_id")))
    return [dict(row) for row in rows]


def locate_row(export_dir: Path, selected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(read_jsonl(export_dir / "patch_manifest.jsonl")):
        item = dict(row)
        item["_global_index"] = idx
        by_split[str(item.get("split"))].append(item)
    index: dict[str, tuple[str, int]] = {}
    for shard in read_jsonl(export_dir / "shard_manifest.jsonl"):
        split = str(shard["split"])
        rows = by_split[split][int(shard["start"]) : int(shard["end"])]
        for local_idx, row in enumerate(rows):
            index[str(row["patch_id"])] = (str(shard["shard"]), int(local_idx))
    out = []
    for row in selected:
        shard, local_idx = index[str(row["patch_id"])]
        item = dict(row)
        item["shard"] = shard
        item["local_idx"] = local_idx
        out.append(item)
    return out


def sample_record(
    row: dict[str, Any],
    sample_rel_path: str,
    palette_rel_path: str,
    mapping_rel_path: str,
    previews: dict[str, str],
    metrics: dict[str, Any],
    split: str,
    semantic_counts: dict[str, int],
) -> dict[str, Any]:
    source = {
        "export_name": row.get("source_export_name"),
        "format": row.get("source_format"),
        "dataset": row.get("source_dataset"),
        "url": row.get("url"),
        "title": row.get("title"),
        "source_sample_path": row.get("source_sample_path"),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": str(row.get("patch_id")),
        "metadata": {
            "source": source,
            "license": row.get("license_group", row.get("license", "missing")),
            "size": [int(v) for v in row.get("source_shape", row.get("geometry_v2", {}).get("bbox_shape", [64, 64, 64]))[:3]],
            "orientation": str(row.get("crop_kind", "unknown")),
            "style": str(row.get("source_export_name") or row.get("source_format") or "unknown"),
            "use": "building",
            "split": split,
            "labels": [str(item) for item in row.get("labels", [])],
            "source_group": row_group_key(row),
        },
        "blocks": {
            "path": sample_rel_path,
            "format": "sparse_npz",
            "coord_key": "coords",
            "block_id_key": "block_ids",
            "palette_path": palette_rel_path,
            "preserves_original_block_ids": True,
            "non_air": int(metrics["non_air"]),
            "air_ratio": float(metrics["air_ratio"]),
        },
        "semantic": {
            "path": sample_rel_path,
            "format": "sparse_npz",
            "semantic_id_key": "semantic_ids",
            "mapping_path": mapping_rel_path,
            "classes": dict(SEMANTIC_CLASSES),
            "counts": semantic_counts,
        },
        "support": {
            "status": "metrics_only",
            "metrics": {
                "largest_component_ratio": metrics["largest_component_ratio"],
                "component_count": metrics["component_count"],
                "isolated_blocks": metrics["isolated_blocks"],
                "unsupported_block_ratio": metrics["unsupported_block_ratio"],
                "ground_touch_ratio": metrics["ground_touch_ratio"],
                "roof_coverage_proxy": metrics["roof_coverage_proxy"],
            },
        },
        "actions": {
            "status": "reserved_for_p6",
            "path": None,
            "count": 0,
        },
        "previews": previews,
        "quality": {
            "p2_filter_reasons": [],
            "metrics": metrics,
        },
    }


def prepare_unified_manifest(
    export_dir: Path,
    out_dir: Path,
    version: str,
    limit: int = 200,
    seed: int = 20260620,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    allow_unverified_license: bool = False,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    export_dir = Path(export_dir)
    out_dir = Path(out_dir)
    manifest_dir = out_dir / version
    samples_dir = manifest_dir / "samples"
    if manifest_dir.exists():
        shutil.rmtree(manifest_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    summary = json.loads((export_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    patch_size = int(summary["patch_size"])
    palette = load_palette(export_dir)
    block_to_semantic = build_block_to_semantic(palette)
    palette_rel = "palette/global_palette.json"
    mapping_rel = "mapping/block_to_semantic.json"
    write_json(manifest_dir / palette_rel, {"palette": palette})
    mapping_payload = {
        "classes": SEMANTIC_CLASSES,
        "block_to_semantic": {str(idx): int(value) for idx, value in enumerate(block_to_semantic.tolist())},
    }
    write_json(manifest_dir / mapping_rel, mapping_payload)

    selected = locate_row(export_dir, select_rows(export_dir, limit, seed))
    shard_cache: dict[str, np.lib.npyio.NpzFile] = {}
    samples: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    splits = Counter()
    try:
        for row in selected:
            coords, block_ids = load_patch(export_dir, row, shard_cache, patch_size)
            metrics = compute_patch_metrics(coords, block_ids, patch_size, row)
            reasons = should_filter_row(metrics, row, thresholds)
            if allow_unverified_license:
                reasons = [reason for reason in reasons if reason != "license_unverified"]
            if reasons:
                rejected.append({"patch_id": row.get("patch_id"), "reasons": reasons, "title": row.get("title")})
                continue
            group_key = row_group_key(row)
            split = assign_group_split(group_key, train_ratio, val_ratio)
            sample_id = str(row["patch_id"])
            sample_dir = samples_dir / sample_id[:2] / sample_id
            sample_dir.mkdir(parents=True, exist_ok=True)
            semantic_ids = block_to_semantic[block_ids]
            sample_path = sample_dir / "sample.npz"
            np.savez_compressed(
                sample_path,
                coords=coords.astype(np.int16, copy=False),
                block_ids=block_ids.astype(np.int32, copy=False),
                semantic_ids=semantic_ids.astype(np.int16, copy=False),
                patch_size=np.asarray([patch_size], dtype=np.int16),
            )
            semantic_counts = {str(k): int(v) for k, v in Counter(int(v) for v in semantic_ids.tolist()).items()}
            previews = write_previews(sample_dir, coords, patch_size)
            rel_sample = sample_path.relative_to(manifest_dir).as_posix()
            rel_previews = {key: Path(value).relative_to(manifest_dir).as_posix() for key, value in previews.items()}
            record = sample_record(row, rel_sample, palette_rel, mapping_rel, rel_previews, metrics, split, semantic_counts)
            result = validate_sample(record)
            if not result.ok:
                raise ValueError(f"schema validation failed for {sample_id}: {result.errors}")
            samples.append(record)
            splits[split] += 1
    finally:
        for arrays in shard_cache.values():
            arrays.close()
    samples.sort(key=lambda item: item["sample_id"])
    manifest_core = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "version": version,
        "source_export_dir": str(export_dir),
        "patch_size": patch_size,
        "seed": int(seed),
        "splits": dict(sorted(splits.items())),
        "samples": samples,
        "rejected": rejected,
        "config": {
            "limit": int(limit),
            "train_ratio": float(train_ratio),
            "val_ratio": float(val_ratio),
            "allow_unverified_license": bool(allow_unverified_license),
            "thresholds": thresholds,
        },
    }
    # Hash the data content, not the destination/version label, so reproducibility
    # checks can compare two independent output directories for the same input.
    content_hash = stable_json_hash(
        {key: value for key, value in manifest_core.items() if key not in {"content_hash", "version"}}
    )
    manifest = {**manifest_core, "content_hash": content_hash}
    result = validate_manifest(manifest)
    if not result.ok:
        raise ValueError(f"manifest validation failed: {result.errors}")
    write_json(manifest_dir / "manifest.json", manifest)
    with (manifest_dir / "rejected.jsonl").open("w", encoding="utf-8") as fh:
        for row in rejected:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return manifest
