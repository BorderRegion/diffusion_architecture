from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from actions.executor import replay_actions, state_hash
from actions.schema import Action
from actions.tokenizer import TokenizedAction, decode_actions
from pipeline.generate_pipeline import write_generation_views
from pipeline.schematic_export import read_schematic_occupancy, write_sponge_schematic
from structure.score import jsonable_score, score_structure


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def load_source_actions(path: Path) -> list[Action]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [Action.from_json(item) for item in payload["actions"]]


def replay_token_row(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, bool]:
    shape = tuple(int(v) for v in row["shape"])
    tokens = [TokenizedAction.from_json(item) for item in row["tokens"]]
    decoded = decode_actions(tokens)
    token_state = replay_actions(shape, decoded)
    source_state = replay_actions(shape, load_source_actions(Path(row["source_action_path"])))
    return token_state, source_state, bool(np.array_equal(token_state, source_state))


def write_sample(out_dir: Path, row: dict[str, Any], state: np.ndarray, source_state: np.ndarray, block_state: str) -> dict[str, Any]:
    sample_id = str(row["sample_id"])
    sample_dir = out_dir / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    mask = state > 0
    schematic = sample_dir / "building.schem"
    write_sponge_schematic(mask, schematic, block_state=block_state)
    roundtrip = read_schematic_occupancy(schematic)
    views = write_generation_views(mask, sample_dir / "views")
    np.savez_compressed(sample_dir / "replay_voxels.npz", blocks=state.astype(np.int16), source=source_state.astype(np.int16))
    payload = {
        "sample_id": sample_id,
        "shape": [int(v) for v in state.shape],
        "source_action_path": row["source_action_path"],
        "schematic": str(schematic),
        "voxels": str(sample_dir / "replay_voxels.npz"),
        "views": views,
        "token_hash": state_hash(state),
        "source_hash": state_hash(source_state),
        "token_source_exact": bool(np.array_equal(state, source_state)),
        "schematic_roundtrip_match": bool(np.array_equal(mask, roundtrip)),
        "score": jsonable_score(score_structure(mask)),
    }
    (sample_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P6 Token Replay Export Report",
        "",
        f"- Tokens: `{payload['tokens']}`",
        f"- Samples: `{payload['samples']}`",
        f"- Token/source exact: `{'PASS' if payload['token_source_exact'] else 'FAIL'}`",
        f"- Schematic round-trip: `{'PASS' if payload['schematic_roundtrip'] else 'FAIL'}`",
        f"- Mean score: `{payload['score_mean']:.6f}`",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay P6 token JSONL rows and export schematic/views/metrics.")
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/p6_token_replay"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/p6_token_replay_report.json"))
    parser.add_argument("--report-md", type=Path, default=Path("reports/p6_token_replay_report.md"))
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--block-state", default="minecraft:stone_bricks")
    args = parser.parse_args(argv)

    rows = []
    for idx, row in enumerate(iter_jsonl(args.tokens)):
        if int(args.limit) > 0 and idx >= int(args.limit):
            break
        token_state, source_state, exact = replay_token_row(row)
        rows.append(write_sample(args.out_dir, row, token_state, source_state, block_state=str(args.block_state)))
    payload = {
        "tokens": str(args.tokens),
        "out_dir": str(args.out_dir),
        "samples": len(rows),
        "token_source_exact": bool(rows and all(row["token_source_exact"] for row in rows)),
        "schematic_roundtrip": bool(rows and all(row["schematic_roundtrip_match"] for row in rows)),
        "score_mean": float(np.mean([row["score"]["score"] for row in rows])) if rows else 0.0,
        "rows": rows,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.report_md, payload)
    print(json.dumps({"samples": len(rows), "token_source_exact": payload["token_source_exact"], "schematic_roundtrip": payload["schematic_roundtrip"]}, sort_keys=True))
    return 0 if payload["token_source_exact"] and payload["schematic_roundtrip"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
