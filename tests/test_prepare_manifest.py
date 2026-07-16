from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data.pipeline.prepare_manifest import (
    assign_group_split,
    build_block_to_semantic,
    load_palette,
    prepare_unified_manifest,
    row_group_key,
)
from data.schema import validate_manifest


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def make_fixture_export(root: Path) -> Path:
    export = root / "export"
    (export / "reports").mkdir(parents=True)
    (export / "shards" / "train").mkdir(parents=True)
    write_json(export / "reports" / "summary.json", {"patch_size": 8})
    write_json(
        export / "global_palette.json",
        {
            "palette": {
                "minecraft:air": 0,
                "minecraft:stone_bricks": 1,
                "minecraft:oak_planks": 2,
                "minecraft:glass_pane": 3,
                "minecraft:grass_block": 4,
            }
        },
    )
    rows = [
        {
            "patch_id": "good001",
            "sample_id": "source-good",
            "split": "train",
            "split_key": "group-good",
            "source_shape": [4, 4, 4],
            "source_format": "fixture",
            "source_export_name": "fixture",
            "title": "small house",
            "labels": ["building"],
            "license": "MIT",
            "license_group": "MIT",
            "material_ratios_v2": {"terrain": 0.0, "vegetation": 0.0, "structural": 1.0},
        },
        {
            "patch_id": "dirty001",
            "sample_id": "source-dirty",
            "split": "train",
            "split_key": "group-dirty",
            "source_shape": [4, 4, 4],
            "source_format": "fixture",
            "source_export_name": "fixture",
            "title": "transport ship",
            "labels": ["building"],
            "license": "MIT",
            "license_group": "MIT",
            "material_ratios_v2": {"terrain": 0.0, "vegetation": 0.0, "structural": 1.0},
        },
    ]
    with (export / "patch_manifest.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    with (export / "shard_manifest.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"split": "train", "shard": "shards/train/train_00000.npz", "start": 0, "end": 2, "patches": 2}) + "\n")
    good_coords = np.asarray(
        [
            [1, 0, 1],
            [1, 1, 1],
            [1, 2, 1],
            [2, 0, 1],
            [2, 1, 1],
            [2, 2, 1],
            [1, 0, 2],
            [2, 0, 2],
            [1, 2, 2],
            [2, 2, 2],
        ],
        dtype=np.int16,
    )
    dirty_coords = np.asarray([[0, 0, 0], [7, 7, 7]], dtype=np.int16)
    np.savez_compressed(
        export / "shards" / "train" / "train_00000.npz",
        coords_0=good_coords,
        block_ids_0=np.asarray([1, 1, 1, 2, 2, 2, 3, 3, 1, 1], dtype=np.int32),
        coords_1=dirty_coords,
        block_ids_1=np.asarray([1, 4], dtype=np.int32),
    )
    return export


def test_prepare_manifest_filters_dirty_and_is_reproducible(tmp_path: Path) -> None:
    export = make_fixture_export(tmp_path)
    out = tmp_path / "manifests"
    kwargs = {
        "export_dir": export,
        "out_dir": out,
        "version": "fixture_v1",
        "limit": 2,
        "seed": 123,
        "allow_unverified_license": False,
        "thresholds": {
            "min_non_air": 1,
            "min_lcc_ratio": 0.5,
            "max_isolated_blocks": 1,
            "max_unsupported_ratio": 1.0,
            "max_terrain_ratio": 1.0,
            "max_vegetation_ratio": 1.0,
            "min_roof_coverage": 0.0,
            "min_height": 1,
        },
    }
    first = prepare_unified_manifest(**kwargs)
    second = prepare_unified_manifest(**kwargs)
    assert first["content_hash"] == second["content_hash"]
    assert len(first["samples"]) == 1
    assert len(first["rejected"]) == 1
    assert "non_building_text" in first["rejected"][0]["reasons"]
    assert validate_manifest(first).ok
    sample = first["samples"][0]
    assert sample["blocks"]["preserves_original_block_ids"] is True
    assert sample["actions"]["status"] == "reserved_for_p6"
    sample_npz = out / "fixture_v1" / sample["blocks"]["path"]
    arrays = np.load(sample_npz, allow_pickle=False)
    assert set(["coords", "block_ids", "semantic_ids", "patch_size"]).issubset(arrays.files)

    other_version = prepare_unified_manifest(**{**kwargs, "version": "fixture_v2"})
    assert first["content_hash"] == other_version["content_hash"]


def test_group_split_is_deterministic() -> None:
    row = {"split_key": "same-source", "sample_id": "sample"}
    group = row_group_key(row)
    assert group == "split_key:same-source"
    assert assign_group_split(group, 0.8, 0.1) == assign_group_split(group, 0.8, 0.1)


def test_palette_semantic_mapping(tmp_path: Path) -> None:
    export = make_fixture_export(tmp_path)
    palette = load_palette(export)
    mapping = build_block_to_semantic(palette)
    assert len(mapping) == len(palette)
    assert mapping[0] == 0
    assert mapping[3] != 0
