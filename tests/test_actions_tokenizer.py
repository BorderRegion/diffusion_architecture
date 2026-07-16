from __future__ import annotations

import numpy as np

from actions.executor import replay_actions
from actions.schema import Action, ActionType, Bounds, stop_action
from actions.tokenizer import decode_actions, encode_actions
from cli.p6_build_trajectories import write_actions
from cli.p6_validate_token_dataset import main as validate_token_dataset_main


def test_tokenizer_round_trip_actions() -> None:
    actions = [
        Action(ActionType.PLACE_FLOOR, Bounds(1, 4, 0, 0, 1, 4), material=2, orientation="z"),
        Action(ActionType.PLACE_COLUMN, Bounds(1, 1, 1, 5, 1, 1), material=3, orientation="y"),
        Action(ActionType.REMOVE_COMPONENT, Bounds(2, 2, 3, 3, 2, 2), material=0),
        stop_action(),
    ]
    tokens = encode_actions(actions)
    decoded = decode_actions(tokens)
    assert [item.to_json() for item in decoded] == [item.to_json() for item in actions]


def test_tokenizer_replay_exact_after_decode() -> None:
    grid = np.zeros((8, 8, 8), dtype=np.int16)
    grid[1:5, 0, 1:5] = 2
    grid[1, 1:4, 1:5] = 3
    actions = [
        Action(ActionType.PLACE_FLOOR, Bounds(1, 4, 0, 0, 1, 4), material=2, orientation="z"),
        Action(ActionType.PLACE_WALL, Bounds(1, 1, 1, 3, 1, 4), material=3, orientation="y"),
        stop_action(),
    ]
    decoded = decode_actions(encode_actions(actions))
    assert np.array_equal(replay_actions(grid.shape, decoded), grid)


def test_token_dataset_validation_cli(tmp_path) -> None:
    actions = [
        Action(ActionType.PLACE_FLOOR, Bounds(1, 4, 0, 0, 1, 4), material=2, orientation="z"),
        stop_action(),
    ]
    action_path = tmp_path / "actions.json"
    write_actions(action_path, actions)
    tokens = encode_actions(actions)
    token_path = tmp_path / "tokens.jsonl"
    token_path.write_text(
        __import__("json").dumps(
            {
                "sample_id": "sample",
                "source_action_path": str(action_path),
                "shape": [8, 8, 8],
                "length": len(tokens),
                "tokens": [token.to_json() for token in tokens],
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    code = validate_token_dataset_main(
        [
            "--tokens",
            str(token_path),
            "--out-json",
            str(tmp_path / "validation.json"),
            "--out-md",
            str(tmp_path / "validation.md"),
        ]
    )
    assert code == 0
