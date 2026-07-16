from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ActionType(str, Enum):
    PLACE_WALL = "PLACE_WALL"
    PLACE_FLOOR = "PLACE_FLOOR"
    PLACE_ROOF = "PLACE_ROOF"
    PLACE_COLUMN = "PLACE_COLUMN"
    CUT_OPENING = "CUT_OPENING"
    PLACE_STAIRS = "PLACE_STAIRS"
    PLACE_DETAIL = "PLACE_DETAIL"
    REPLACE_REGION = "REPLACE_REGION"
    REMOVE_COMPONENT = "REMOVE_COMPONENT"
    STOP = "STOP"


@dataclass(frozen=True, order=True)
class Bounds:
    x0: int
    x1: int
    y0: int
    y1: int
    z0: int
    z1: int

    def __post_init__(self) -> None:
        if not (self.x0 <= self.x1 and self.y0 <= self.y1 and self.z0 <= self.z1):
            raise ValueError(f"invalid bounds: {self}")

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.x1 - self.x0 + 1, self.y1 - self.y0 + 1, self.z1 - self.z0 + 1)

    def as_slices(self) -> tuple[slice, slice, slice]:
        return (slice(self.x0, self.x1 + 1), slice(self.y0, self.y1 + 1), slice(self.z0, self.z1 + 1))

    def to_json(self) -> dict[str, int]:
        return {
            "x0": int(self.x0),
            "x1": int(self.x1),
            "y0": int(self.y0),
            "y1": int(self.y1),
            "z0": int(self.z0),
            "z1": int(self.z1),
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "Bounds":
        return cls(
            x0=int(payload["x0"]),
            x1=int(payload["x1"]),
            y0=int(payload["y0"]),
            y1=int(payload["y1"]),
            z0=int(payload["z0"]),
            z1=int(payload["z1"]),
        )


@dataclass(frozen=True)
class Action:
    type: ActionType
    bounds: Bounds | None = None
    material: int = 1
    orientation: str = "none"
    params: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "bounds": None if self.bounds is None else self.bounds.to_json(),
            "material": int(self.material),
            "orientation": self.orientation,
            "params": self.params,
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "Action":
        return cls(
            type=ActionType(str(payload["type"])),
            bounds=None if payload.get("bounds") is None else Bounds.from_json(payload["bounds"]),
            material=int(payload.get("material", 1)),
            orientation=str(payload.get("orientation", "none")),
            params=dict(payload.get("params", {})),
        )


def stop_action() -> Action:
    return Action(type=ActionType.STOP, bounds=None, material=0)
