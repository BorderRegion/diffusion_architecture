from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from actions.executor import ActionExecutor
from actions.schema import Action
from structure.metrics.basic import compute_structure_metrics


def load_actions(path: Path) -> list[Action]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Action.from_json(item) for item in payload["actions"]]


def crop_occupied(mask: np.ndarray) -> np.ndarray:
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return mask
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    pad_lo = np.maximum(lo - 1, 0)
    pad_hi = np.minimum(hi + 1, np.asarray(mask.shape) - 1)
    return mask[
        pad_lo[0] : pad_hi[0] + 1,
        pad_lo[1] : pad_hi[1] + 1,
        pad_lo[2] : pad_hi[2] + 1,
    ]


def validate_actions(
    shape: tuple[int, int, int],
    actions: list[Action],
    min_lcc: float,
    max_floating: float,
    max_steps: int,
    step_stride: int,
) -> dict[str, Any]:
    executor = ActionExecutor(shape)
    checked = 0
    failures: list[dict[str, Any]] = []
    step_budget = 0
    for idx, action in enumerate(actions):
        executor.apply(action)
        if action.type.value == "STOP":
            continue
        if int(step_stride) > 1 and idx % int(step_stride) != 0:
            continue
        occ = executor.state > 0
        if not bool(occ.any()):
            continue
        metrics = compute_structure_metrics(crop_occupied(occ))
        checked += 1
        step_budget += 1
        ok = (
            float(metrics.get("largest_component_ratio", 0.0)) >= float(min_lcc)
            and float(metrics.get("floating_component_count", 0.0)) <= float(max_floating)
        )
        if not ok:
            failures.append(
                {
                    "step": idx,
                    "action_type": action.type.value,
                    "largest_component_ratio": metrics.get("largest_component_ratio"),
                    "floating_component_count": metrics.get("floating_component_count"),
                    "occupied": metrics.get("occupied"),
                }
            )
            if len(failures) >= 10:
                break
        if max_steps > 0 and step_budget >= int(max_steps):
            break
    return {"checked_steps": checked, "failures": failures, "pass": not failures}


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P6 Trajectory Intermediate-State Validation",
        "",
        f"- Samples: `{payload['samples']}`",
        f"- Checked steps: `{payload['checked_steps']}`",
        f"- Pass: `{'PASS' if payload['pass'] else 'FAIL'}`",
        f"- min_lcc: `{payload['thresholds']['min_lcc']}`",
        f"- max_floating_components: `{payload['thresholds']['max_floating_components']}`",
        "",
    ]
    if payload["failures"]:
        lines.append("## Failures")
        lines.append("")
        for failure in payload["failures"][:20]:
            lines.append(f"- {failure}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate P6 trajectory intermediate-state connectivity.")
    parser.add_argument("--trajectory-report", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("reports/p6_trajectory_validation.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/p6_trajectory_validation.md"))
    parser.add_argument("--min-lcc", type=float, default=0.95)
    parser.add_argument("--max-floating-components", type=float, default=0.0)
    parser.add_argument("--sample-limit", type=int, default=0)
    parser.add_argument("--max-steps-per-sample", type=int, default=0)
    parser.add_argument("--step-stride", type=int, default=16)
    args = parser.parse_args(argv)

    report = json.loads(args.trajectory_report.read_text(encoding="utf-8"))
    failures: list[dict[str, Any]] = []
    checked_steps = 0
    samples = 0
    rows = report["rows"]
    if int(args.sample_limit) > 0:
        rows = rows[: int(args.sample_limit)]
    for row in rows:
        actions = load_actions(Path(row["action_path"]))
        if "shape" in row:
            shape = tuple(int(v) for v in row["shape"])
        else:
            max_x = max((a.bounds.x1 for a in actions if a.bounds is not None), default=0)
            max_y = max((a.bounds.y1 for a in actions if a.bounds is not None), default=0)
            max_z = max((a.bounds.z1 for a in actions if a.bounds is not None), default=0)
            shape = (max_x + 1, max_y + 1, max_z + 1)
        result = validate_actions(
            shape,
            actions,
            min_lcc=float(args.min_lcc),
            max_floating=float(args.max_floating_components),
            max_steps=int(args.max_steps_per_sample),
            step_stride=int(args.step_stride),
        )
        samples += 1
        checked_steps += int(result["checked_steps"])
        for failure in result["failures"]:
            failures.append({"sample_id": row["sample_id"], **failure})
        if len(failures) >= 20:
            break
    payload = {
        "trajectory_report": str(args.trajectory_report),
        "samples": samples,
        "checked_steps": checked_steps,
        "pass": bool(not failures),
        "thresholds": {
            "min_lcc": float(args.min_lcc),
            "max_floating_components": float(args.max_floating_components),
            "sample_limit": int(args.sample_limit),
            "max_steps_per_sample": int(args.max_steps_per_sample),
            "step_stride": int(args.step_stride),
        },
        "failures": failures,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.out_md, payload)
    print(json.dumps({"pass": payload["pass"], "samples": samples, "checked_steps": checked_steps, "failures": len(failures)}, sort_keys=True))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
