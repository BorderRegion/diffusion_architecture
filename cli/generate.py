from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pipeline.generate_pipeline import run_generate


def parse_scalar(value: str) -> Any:
    value = value.strip()
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.lower() in {"null", "none"}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("'\"")


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    try:
        import yaml  # type: ignore

        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        return payload or {}
    except Exception:
        root: dict[str, Any] = {}
        stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            indent = len(line) - len(line.lstrip(" "))
            key, sep, value = line.strip().partition(":")
            if not sep:
                continue
            while stack and indent <= stack[-1][0]:
                stack.pop()
            parent = stack[-1][1]
            if value.strip():
                parent[key] = parse_scalar(value)
            else:
                child: dict[str, Any] = {}
                parent[key] = child
                stack.append((indent, child))
        return root


def nested_get(config: dict[str, Any], path: tuple[str, ...], default: Any) -> Any:
    cur: Any = config
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def choose(cli_value: Any, config: dict[str, Any], path: tuple[str, ...], default: Any) -> Any:
    return cli_value if cli_value is not None else nested_get(config, path, default)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run P5 planner -> refiner -> schematic export generation.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--planner-size", type=int)
    parser.add_argument("--planner-margin", type=int)
    parser.add_argument("--floors", type=int)
    parser.add_argument("--floor-height", type=int)
    parser.add_argument("--refiner-scale", type=int)
    parser.add_argument("--block-state")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    seed = int(choose(args.seed, config, ("seed",), 20260622))
    out_root = Path(choose(args.out, config, ("generation", "out"), "reports/p5h_generate"))
    out_dir = out_root / f"seed_{seed}"
    result = run_generate(
        out_dir=out_dir,
        seed=seed,
        planner_size=int(choose(args.planner_size, config, ("generation", "planner_size"), 16)),
        planner_margin=choose(args.planner_margin, config, ("generation", "planner_margin"), 4),
        floors=choose(args.floors, config, ("generation", "floors"), 2),
        floor_height=choose(args.floor_height, config, ("generation", "floor_height"), 4),
        refiner_scale=int(choose(args.refiner_scale, config, ("generation", "refiner_scale"), 2)),
        block_state=str(choose(args.block_state, config, ("generation", "block_state"), "minecraft:stone_bricks")),
    )
    print(
        json.dumps(
            {
                "out": str(out_dir),
                "score": result["score"]["score"],
                "round_trip_match": result["round_trip"]["match"],
                "schematic": result["schematic"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0 if result["round_trip"]["match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
