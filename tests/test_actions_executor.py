from __future__ import annotations

import numpy as np

from actions.executor import ActionExecutor, replay_actions, state_hash
from actions.schema import Action, ActionType, Bounds, stop_action
from actions.trajectory_builder import build_macro_trajectory
from cli.p6_build_trajectories import write_actions
from tests.test_structure_score import make_house


def test_executor_apply_undo_hash_replay() -> None:
    actions = [
        Action(ActionType.PLACE_FLOOR, Bounds(1, 4, 0, 0, 1, 4), material=2),
        Action(ActionType.PLACE_WALL, Bounds(1, 1, 1, 3, 1, 4), material=3),
        Action(ActionType.CUT_OPENING, Bounds(1, 1, 1, 2, 2, 2), material=0),
        stop_action(),
    ]
    executor = ActionExecutor((8, 8, 8))
    empty_hash = executor.hash()
    for action in actions:
        executor.apply(action)
    final = executor.clone_state()
    final_hash = executor.hash()
    assert final_hash == state_hash(final)
    assert final[1, 0, 1] == 2
    assert final[1, 1, 2] == 0

    executor.undo()
    executor.undo()
    assert executor.state[1, 1, 2] == 3
    executor.undo()
    executor.undo()
    assert executor.hash() == empty_hash

    replayed = replay_actions((8, 8, 8), actions)
    assert np.array_equal(replayed, final)


def test_action_schema_round_trip() -> None:
    action = Action(ActionType.REPLACE_REGION, Bounds(0, 2, 1, 3, 4, 5), material=7, orientation="x", params={"k": "v"})
    assert Action.from_json(action.to_json()) == action


def test_macro_trajectory_replays_exact_house() -> None:
    house = make_house(size=12).astype(np.int16)
    house[:, 5, :] = np.where(house[:, 5, :] > 0, 2, 0)
    actions = build_macro_trajectory(house)
    replayed = replay_actions(house.shape, actions)
    assert np.array_equal(replayed, house)
    assert actions[-1].type == ActionType.STOP
    assert any(action.type == ActionType.PLACE_FLOOR for action in actions)
    assert any(action.type == ActionType.PLACE_WALL for action in actions)
    assert any(action.type == ActionType.PLACE_ROOF for action in actions)
    first_roof = next(idx for idx, action in enumerate(actions) if action.type == ActionType.PLACE_ROOF)
    first_wall = next(idx for idx, action in enumerate(actions) if action.type == ActionType.PLACE_WALL)
    assert first_wall < first_roof


def test_macro_trajectory_replays_exact_non_cuboid_detail() -> None:
    grid = np.zeros((10, 10, 10), dtype=np.int16)
    grid[2:8, 0, 2:8] = 1
    grid[2, 1:5, 2:8] = 1
    grid[7, 1:5, 2:8] = 1
    grid[2:8, 1:5, 2] = 1
    grid[2:8, 1:5, 7] = 1
    grid[2:8, 5, 2:8] = 2
    grid[5, 6, 5] = 3
    grid[6, 6, 5] = 4
    actions = build_macro_trajectory(grid)
    replayed = replay_actions(grid.shape, actions)
    assert np.array_equal(replayed, grid)


def test_write_actions_json_round_trip(tmp_path) -> None:
    grid = np.zeros((8, 8, 8), dtype=np.int16)
    grid[1:6, 0, 1:6] = 1
    grid[1:6, 4, 1:6] = 2
    grid[1, 1:4, 1:6] = 1
    grid[5, 1:4, 1:6] = 1
    grid[1:6, 1:4, 1] = 3
    grid[1:6, 1:4, 5] = 1
    actions = build_macro_trajectory(grid)
    path = tmp_path / "actions.json"
    write_actions(path, actions)
    assert path.exists()
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    loaded = [Action.from_json(item) for item in payload["actions"]]
    assert np.array_equal(replay_actions(grid.shape, loaded), grid)
