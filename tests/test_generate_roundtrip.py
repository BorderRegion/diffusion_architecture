from __future__ import annotations

from pathlib import Path

import numpy as np

from mc_preprocess.schematic import parse_schematic_payload
from models.planner.rule_planner import PlannerConfig, plan_box_building
from models.refiner.rule_refiner import refine_semantic_plan
from pipeline.generate_pipeline import run_generate
from pipeline.schematic_export import read_schematic_occupancy, write_sponge_schematic


def test_sponge_schematic_round_trip_exact(tmp_path: Path) -> None:
    plan = plan_box_building(PlannerConfig(size=8, margin=2, floors=1, floor_height=3))
    mask = refine_semantic_plan(plan, scale=2)
    path = tmp_path / "house.schem"
    write_sponge_schematic(mask, path)

    parsed = parse_schematic_payload(path.read_bytes())
    roundtrip = read_schematic_occupancy(path)

    assert parsed.source_format == "sponge_schem"
    assert parsed.width == mask.shape[0]
    assert parsed.height == mask.shape[1]
    assert parsed.length == mask.shape[2]
    assert np.array_equal(mask, roundtrip)


def test_generate_pipeline_writes_artifacts(tmp_path: Path) -> None:
    result = run_generate(tmp_path / "generated", seed=77, planner_size=12, planner_margin=3, floors=2, floor_height=3)

    assert result["round_trip"]["match"] is True
    assert result["score"]["score"] > 0.80
    assert Path(result["schematic"]).exists()
    assert Path(result["voxels"]).exists()
    for key in ("top", "front", "side", "section"):
        assert Path(result["views"][key]).exists()
    assert (tmp_path / "generated" / "metrics.json").exists()
