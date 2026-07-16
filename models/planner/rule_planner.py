from __future__ import annotations

from dataclasses import dataclass

import numpy as np


SEMANTIC_AIR = 0
SEMANTIC_FOUNDATION = 1
SEMANTIC_WALL = 2
SEMANTIC_FLOOR = 3
SEMANTIC_ROOF = 4
SEMANTIC_OPENING = 5


@dataclass(frozen=True)
class PlannerConfig:
    size: int = 16
    margin: int = 4
    floors: int = 2
    floor_height: int = 4


def plan_box_building(config: PlannerConfig = PlannerConfig()) -> np.ndarray:
    size = int(config.size)
    plan = np.zeros((size, size, size), dtype=np.int16)
    x0, x1 = int(config.margin), size - int(config.margin) - 1
    z0, z1 = int(config.margin), size - int(config.margin) - 1
    y0 = 0
    top_y = min(size - 1, int(config.floors) * int(config.floor_height))
    plan[x0 : x1 + 1, y0, z0 : z1 + 1] = SEMANTIC_FOUNDATION
    for floor in range(1, int(config.floors)):
        y = min(top_y - 1, floor * int(config.floor_height))
        plan[x0 : x1 + 1, y, z0 : z1 + 1] = SEMANTIC_FLOOR
    plan[x0, y0 : top_y + 1, z0 : z1 + 1] = SEMANTIC_WALL
    plan[x1, y0 : top_y + 1, z0 : z1 + 1] = SEMANTIC_WALL
    plan[x0 : x1 + 1, y0 : top_y + 1, z0] = SEMANTIC_WALL
    plan[x0 : x1 + 1, y0 : top_y + 1, z1] = SEMANTIC_WALL
    plan[x0 : x1 + 1, top_y, z0 : z1 + 1] = SEMANTIC_ROOF
    door_x = (x0 + x1) // 2
    plan[door_x, 1:3, z0] = SEMANTIC_OPENING
    return plan
