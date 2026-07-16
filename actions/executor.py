from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from actions.schema import Action, ActionType, Bounds


@dataclass(frozen=True)
class ExecutionRecord:
    action: Action
    bounds: Bounds | None
    before: np.ndarray
    after: np.ndarray
    stopped: bool


def state_hash(state: np.ndarray) -> str:
    arr = np.asarray(state, dtype=np.int16)
    h = hashlib.sha256()
    h.update(str(tuple(int(v) for v in arr.shape)).encode("ascii"))
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


class ActionExecutor:
    def __init__(self, shape: tuple[int, int, int], dtype: np.dtype | type = np.int16):
        if len(shape) != 3 or any(int(v) <= 0 for v in shape):
            raise ValueError(f"shape must be three positive ints, got {shape}")
        self.state = np.zeros(tuple(int(v) for v in shape), dtype=dtype)
        self.history: list[ExecutionRecord] = []
        self.stopped = False

    def clone_state(self) -> np.ndarray:
        return self.state.copy()

    def hash(self) -> str:
        return state_hash(self.state)

    def validate_bounds(self, bounds: Bounds | None) -> Bounds:
        if bounds is None:
            raise ValueError("action requires bounds")
        sx, sy, sz = self.state.shape
        if not (0 <= bounds.x0 <= bounds.x1 < sx and 0 <= bounds.y0 <= bounds.y1 < sy and 0 <= bounds.z0 <= bounds.z1 < sz):
            raise ValueError(f"bounds {bounds} out of state shape {self.state.shape}")
        return bounds

    def apply(self, action: Action) -> ExecutionRecord:
        if self.stopped and action.type != ActionType.STOP:
            raise ValueError("cannot apply non-STOP action after STOP")
        if action.type == ActionType.STOP:
            record = ExecutionRecord(action=action, bounds=None, before=self.state.copy(), after=self.state.copy(), stopped=self.stopped)
            self.stopped = True
            self.history.append(record)
            return record

        bounds = self.validate_bounds(action.bounds)
        before = self.state[bounds.as_slices()].copy()
        if action.type in {
            ActionType.PLACE_WALL,
            ActionType.PLACE_FLOOR,
            ActionType.PLACE_ROOF,
            ActionType.PLACE_COLUMN,
            ActionType.PLACE_STAIRS,
            ActionType.PLACE_DETAIL,
            ActionType.REPLACE_REGION,
        }:
            self.state[bounds.as_slices()] = int(action.material)
        elif action.type in {ActionType.CUT_OPENING, ActionType.REMOVE_COMPONENT}:
            self.state[bounds.as_slices()] = 0
        else:
            raise ValueError(f"unsupported action type: {action.type}")
        after = self.state[bounds.as_slices()].copy()
        record = ExecutionRecord(action=action, bounds=bounds, before=before, after=after, stopped=self.stopped)
        self.history.append(record)
        return record

    def undo(self) -> ExecutionRecord:
        if not self.history:
            raise ValueError("no action to undo")
        record = self.history.pop()
        if record.action.type == ActionType.STOP:
            self.stopped = record.stopped
            return record
        if record.bounds is None:
            raise ValueError("non-STOP execution record missing bounds")
        self.state[record.bounds.as_slices()] = record.before
        self.stopped = record.stopped
        return record

    def replay(self, actions: list[Action]) -> np.ndarray:
        self.state.fill(0)
        self.history.clear()
        self.stopped = False
        for action in actions:
            self.apply(action)
        return self.clone_state()


def replay_actions(shape: tuple[int, int, int], actions: list[Action]) -> np.ndarray:
    return ActionExecutor(shape).replay(actions)
