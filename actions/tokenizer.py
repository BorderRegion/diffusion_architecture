from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from actions.schema import Action, ActionType, Bounds


ACTION_TYPE_IDS = {action.value: idx for idx, action in enumerate(ActionType)}
ID_TO_ACTION_TYPE = {idx: value for value, idx in ACTION_TYPE_IDS.items()}
ORIENTATION_IDS = {"none": 0, "x": 1, "y": 2, "z": 3}
ID_TO_ORIENTATION = {idx: value for value, idx in ORIENTATION_IDS.items()}


@dataclass(frozen=True)
class TokenizedAction:
    type_id: int
    x0: int
    x1: int
    y0: int
    y1: int
    z0: int
    z1: int
    material: int
    orientation_id: int

    def to_json(self) -> dict[str, int]:
        return {
            "type_id": int(self.type_id),
            "x0": int(self.x0),
            "x1": int(self.x1),
            "y0": int(self.y0),
            "y1": int(self.y1),
            "z0": int(self.z0),
            "z1": int(self.z1),
            "material": int(self.material),
            "orientation_id": int(self.orientation_id),
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "TokenizedAction":
        return cls(
            type_id=int(payload["type_id"]),
            x0=int(payload["x0"]),
            x1=int(payload["x1"]),
            y0=int(payload["y0"]),
            y1=int(payload["y1"]),
            z0=int(payload["z0"]),
            z1=int(payload["z1"]),
            material=int(payload["material"]),
            orientation_id=int(payload["orientation_id"]),
        )


def encode_action(action: Action) -> TokenizedAction:
    bounds = action.bounds or Bounds(0, 0, 0, 0, 0, 0)
    return TokenizedAction(
        type_id=ACTION_TYPE_IDS[action.type.value],
        x0=bounds.x0,
        x1=bounds.x1,
        y0=bounds.y0,
        y1=bounds.y1,
        z0=bounds.z0,
        z1=bounds.z1,
        material=int(action.material),
        orientation_id=ORIENTATION_IDS.get(action.orientation, 0),
    )


def decode_action(token: TokenizedAction) -> Action:
    action_type = ActionType(ID_TO_ACTION_TYPE[int(token.type_id)])
    bounds = None if action_type == ActionType.STOP else Bounds(token.x0, token.x1, token.y0, token.y1, token.z0, token.z1)
    return Action(
        type=action_type,
        bounds=bounds,
        material=int(token.material),
        orientation=ID_TO_ORIENTATION.get(int(token.orientation_id), "none"),
    )


def encode_actions(actions: list[Action]) -> list[TokenizedAction]:
    return [encode_action(action) for action in actions]


def decode_actions(tokens: list[TokenizedAction]) -> list[Action]:
    return [decode_action(token) for token in tokens]
