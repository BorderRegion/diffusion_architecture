from __future__ import annotations

from baselines.procedural import hollow_box_baseline, random_fragment_baseline
from models.planner.rule_planner import PlannerConfig, plan_box_building
from models.refiner.rule_refiner import refine_semantic_plan
from structure.score import score_structure


def test_layered_rule_baseline_beats_damaged_baselines() -> None:
    plan = plan_box_building(PlannerConfig(size=16, margin=4, floors=2, floor_height=4))
    layered = refine_semantic_plan(plan, scale=2)
    layered_score = score_structure(layered).score
    random_score = score_structure(random_fragment_baseline(size=32, blocks=int(layered.sum()), seed=7)).score
    missing_roof_score = score_structure(hollow_box_baseline(size=32, margin=8, height=16, missing_roof=True)).score
    assert layered_score > random_score
    assert layered_score > missing_roof_score
    assert score_structure(layered).metrics["roof_coverage"] > 0.9
