from __future__ import annotations

import argparse
import json
from pathlib import Path

from baselines.procedural import hollow_box_baseline, random_fragment_baseline
from models.planner.rule_planner import PlannerConfig, plan_box_building
from models.refiner.rule_refiner import refine_semantic_plan
from structure.score import jsonable_score, score_structure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a tiny P5 layered baseline smoke without training.")
    parser.add_argument("--out", default=Path("reports/p5_smoke.json"), type=Path)
    parser.add_argument("--seed", default=20260620, type=int)
    args = parser.parse_args(argv)
    plan = plan_box_building(PlannerConfig(size=16, margin=4, floors=2, floor_height=4))
    layered = refine_semantic_plan(plan, scale=2)
    baselines = {
        "random_fragment": random_fragment_baseline(size=32, blocks=int(layered.sum()), seed=args.seed),
        "missing_roof_box": hollow_box_baseline(size=32, margin=8, height=16, missing_roof=True),
    }
    rows = {
        "layered_rule": jsonable_score(score_structure(layered)),
        **{name: jsonable_score(score_structure(mask)) for name, mask in baselines.items()},
    }
    payload = {
        "seed": int(args.seed),
        "scores": {name: value["score"] for name, value in rows.items()},
        "details": rows,
        "passed_smoke": rows["layered_rule"]["score"] > max(value["score"] for key, value in rows.items() if key != "layered_rule"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload["scores"], ensure_ascii=False, sort_keys=True))
    if not payload["passed_smoke"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
