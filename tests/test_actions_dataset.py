from __future__ import annotations

import json

import numpy as np

from actions.dataset import iter_batches, load_token_jsonl, token_to_vector, vector_to_token
from actions.schema import Action, ActionType, Bounds, stop_action
from actions.tokenizer import encode_action, encode_actions
from cli.p6_replay_tokens import replay_token_row


def test_token_vector_round_trip() -> None:
    token = encode_action(Action(ActionType.PLACE_WALL, Bounds(1, 2, 3, 4, 5, 6), material=7, orientation="x"))
    assert vector_to_token(np.asarray(token_to_vector(token), dtype=np.int32)) == token


def test_load_token_jsonl_and_batch_targets(tmp_path) -> None:
    actions = [
        Action(ActionType.PLACE_FLOOR, Bounds(0, 2, 0, 0, 0, 2), material=1, orientation="z"),
        Action(ActionType.PLACE_WALL, Bounds(0, 0, 1, 3, 0, 2), material=2, orientation="y"),
        stop_action(),
    ]
    tokens = encode_actions(actions)
    path = tmp_path / "tokens.jsonl"
    path.write_text(
        json.dumps(
            {
                "sample_id": "s0",
                "source_action_path": "actions.json",
                "shape": [8, 8, 8],
                "length": len(tokens),
                "tokens": [token.to_json() for token in tokens],
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    rows = load_token_jsonl(path)
    assert len(rows) == 1
    batch = next(iter_batches(rows, batch_size=1))
    assert batch["tokens"].shape == (1, 3, 9)
    assert batch["attention_mask"].tolist() == [[True, True, True]]
    assert np.array_equal(batch["targets"][0, 0], batch["tokens"][0, 1])
    assert np.array_equal(batch["targets"][0, 1], batch["tokens"][0, 2])


def test_replay_token_row_matches_source_actions(tmp_path) -> None:
    actions = [
        Action(ActionType.PLACE_FLOOR, Bounds(0, 2, 0, 0, 0, 2), material=1, orientation="z"),
        stop_action(),
    ]
    action_path = tmp_path / "actions.json"
    from cli.p6_build_trajectories import write_actions

    write_actions(action_path, actions)
    row = {
        "sample_id": "s0",
        "source_action_path": str(action_path),
        "shape": [8, 8, 8],
        "tokens": [token.to_json() for token in encode_actions(actions)],
    }
    token_state, source_state, exact = replay_token_row(row)
    assert exact
    assert np.array_equal(token_state, source_state)
