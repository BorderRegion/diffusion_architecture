from __future__ import annotations

import numpy as np

from actions.compress import merge_column_runs
from actions.executor import replay_actions
from actions.schema import Action, ActionType, Bounds, stop_action


def test_merge_adjacent_columns_replay_exact() -> None:
    actions = [
        Action(ActionType.PLACE_COLUMN, Bounds(1, 1, 0, 5, 2, 2), material=1, orientation="y"),
        Action(ActionType.PLACE_COLUMN, Bounds(2, 2, 0, 5, 2, 2), material=1, orientation="y"),
        Action(ActionType.PLACE_COLUMN, Bounds(3, 3, 0, 5, 2, 2), material=1, orientation="y"),
        Action(ActionType.PLACE_WALL, Bounds(1, 3, 1, 3, 4, 4), material=2, orientation="z"),
        stop_action(),
    ]
    compressed = merge_column_runs(actions)
    assert len(compressed) < len(actions)
    assert np.array_equal(replay_actions((8, 8, 8), actions), replay_actions((8, 8, 8), compressed))


def test_merge_columns_does_not_cross_gaps_or_materials() -> None:
    actions = [
        Action(ActionType.PLACE_COLUMN, Bounds(1, 1, 0, 5, 2, 2), material=1, orientation="y"),
        Action(ActionType.PLACE_COLUMN, Bounds(3, 3, 0, 5, 2, 2), material=1, orientation="y"),
        Action(ActionType.PLACE_COLUMN, Bounds(4, 4, 0, 5, 2, 2), material=2, orientation="y"),
        stop_action(),
    ]
    compressed = merge_column_runs(actions)
    assert len(compressed) == len(actions)
    assert np.array_equal(replay_actions((8, 8, 8), actions), replay_actions((8, 8, 8), compressed))
