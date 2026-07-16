from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .evaluate_structure_quality import evaluate_set, sample_quality_metrics
from .repaint_generated_materials import find_material, load_vocab_entries
from .repair_generated_structures import load_colors, make_contact_sheet, render_sample_light
from .structure_metrics import connected_components


STYLE_NAMES = ("house", "tower", "castle", "bridge", "treehouse", "floating")
SEMANTIC_BOOL_KEYS = (
    "has_porch",
    "has_balcony",
    "has_dormer",
    "has_chimney",
    "has_battlement",
    "has_bridge_arch",
    "has_floating_island",
    "has_tree_support",
    "has_external_stairs",
    "has_attached_tower",
    "has_gate",
    "has_chapel",
    "has_chain",
)
SEMANTIC_COUNT_KEYS = ("room_count", "wing_count", "tower_count", "dormer_count")


def set_semantic_default(tags: dict[str, Any] | None, key: str, value: Any) -> None:
    if tags is None:
        return
    if key not in tags or tags[key] in (None, "", "unknown"):
        tags[key] = value


def set_bool_tag(tags: dict[str, Any] | None, key: str, value: bool = True) -> None:
    if tags is None:
        return
    tags[key] = bool(tags.get(key, False) or value)


def add_count_tag(tags: dict[str, Any] | None, key: str, amount: int = 1) -> None:
    if tags is None:
        return
    tags[key] = int(tags.get(key, 0)) + int(amount)


def merge_roof_tag(tags: dict[str, Any] | None, roof_type: str) -> None:
    if tags is None:
        return
    current = str(tags.get("roof_type") or "unknown")
    roof_type = str(roof_type or "unknown")
    if current in ("", "unknown", "none"):
        tags["roof_type"] = roof_type
    elif roof_type not in ("", "unknown", "none") and current != roof_type:
        tags["roof_type"] = "mixed"


def finalize_semantic_tags(style: str, tags: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "structure_role": str(style),
        "roof_type": str(tags.get("roof_type") or "unknown"),
        "footprint_type": str(tags.get("footprint_type") or "unknown"),
        "bridge_span": str(tags.get("bridge_span") or "none"),
    }
    for key in SEMANTIC_BOOL_KEYS:
        out[key] = bool(tags.get(key, False))
    for key in SEMANTIC_COUNT_KEYS:
        out[key] = int(tags.get(key, 0))
    return out


class NumericAverager:
    def __init__(self) -> None:
        self.sums: dict[str, float] = defaultdict(float)
        self.counts: dict[str, int] = defaultdict(int)

    def add(self, row: dict[str, Any]) -> None:
        for key, value in row.items():
            if isinstance(value, (int, float)) and np.isfinite(float(value)):
                self.sums[key] += float(value)
                self.counts[key] += 1

    def average(self) -> dict[str, float]:
        return {key: float(self.sums[key] / max(1, self.counts[key])) for key in sorted(self.sums)}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def clipped_box(
    dense: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    z0: int,
    z1: int,
    value: int,
) -> None:
    size = dense.shape[0]
    x0 = max(0, min(size, int(x0)))
    x1 = max(0, min(size, int(x1)))
    y0 = max(0, min(size, int(y0)))
    y1 = max(0, min(size, int(y1)))
    z0 = max(0, min(size, int(z0)))
    z1 = max(0, min(size, int(z1)))
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        return
    dense[x0:x1, y0:y1, z0:z1] = int(value)


def add_floor(dense: np.ndarray, x0: int, x1: int, y: int, z0: int, z1: int, value: int) -> None:
    clipped_box(dense, x0, x1, y, y + 1, z0, z1, value)


def add_wall_box(
    dense: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    z0: int,
    z1: int,
    wall: int,
    floor: int,
    trim: int,
    glass: int,
    door_side: str | None,
    rng: random.Random,
) -> None:
    clipped_box(dense, x0, x1, y0, y0 + 1, z0, z1, floor)
    clipped_box(dense, x0, x1, y1 - 1, y1, z0, z1, wall)
    clipped_box(dense, x0, x1, y0, y1, z0, z0 + 1, wall)
    clipped_box(dense, x0, x1, y0, y1, z1 - 1, z1, wall)
    clipped_box(dense, x0, x0 + 1, y0, y1, z0, z1, wall)
    clipped_box(dense, x1 - 1, x1, y0, y1, z0, z1, wall)

    for x in (x0, x1 - 1):
        for z in (z0, z1 - 1):
            clipped_box(dense, x, x + 1, y0, y1, z, z + 1, trim)

    window_y0 = y0 + 3
    window_y1 = min(y1 - 2, window_y0 + 3)
    if window_y1 > window_y0:
        for x in range(x0 + 3, x1 - 3, 5):
            clipped_box(dense, x, min(x + 2, x1 - 1), window_y0, window_y1, z0, z0 + 1, glass)
            clipped_box(dense, x, min(x + 2, x1 - 1), window_y0, window_y1, z1 - 1, z1, glass)
        for z in range(z0 + 3, z1 - 3, 5):
            clipped_box(dense, x0, x0 + 1, window_y0, window_y1, z, min(z + 2, z1 - 1), glass)
            clipped_box(dense, x1 - 1, x1, window_y0, window_y1, z, min(z + 2, z1 - 1), glass)

    if door_side:
        door_w = 2 if rng.random() < 0.65 else 3
        door_h = min(4, max(3, y1 - y0 - 3))
        if door_side == "south":
            cx = (x0 + x1) // 2
            clipped_box(dense, cx - door_w // 2, cx - door_w // 2 + door_w, y0 + 1, y0 + 1 + door_h, z0, z0 + 1, 0)
        elif door_side == "north":
            cx = (x0 + x1) // 2
            clipped_box(dense, cx - door_w // 2, cx - door_w // 2 + door_w, y0 + 1, y0 + 1 + door_h, z1 - 1, z1, 0)
        elif door_side == "west":
            cz = (z0 + z1) // 2
            clipped_box(dense, x0, x0 + 1, y0 + 1, y0 + 1 + door_h, cz - door_w // 2, cz - door_w // 2 + door_w, 0)
        elif door_side == "east":
            cz = (z0 + z1) // 2
            clipped_box(dense, x1 - 1, x1, y0 + 1, y0 + 1 + door_h, cz - door_w // 2, cz - door_w // 2 + door_w, 0)


def add_gabled_roof(
    dense: np.ndarray,
    x0: int,
    x1: int,
    y: int,
    z0: int,
    z1: int,
    roof: int,
    axis: str,
    overhang: int = 1,
) -> None:
    width = (z1 - z0) if axis == "x" else (x1 - x0)
    levels = max(2, int(math.ceil(width / 2)))
    for level in range(levels):
        if axis == "x":
            zz0 = z0 - overhang + level
            zz1 = z1 + overhang - level
            if zz1 <= zz0:
                break
            clipped_box(dense, x0 - overhang, x1 + overhang, y + level, y + level + 1, zz0, zz1, roof)
        else:
            xx0 = x0 - overhang + level
            xx1 = x1 + overhang - level
            if xx1 <= xx0:
                break
            clipped_box(dense, xx0, xx1, y + level, y + level + 1, z0 - overhang, z1 + overhang, roof)


def add_pyramid_roof(dense: np.ndarray, x0: int, x1: int, y: int, z0: int, z1: int, roof: int, overhang: int = 1) -> None:
    levels = max(2, min(x1 - x0, z1 - z0) // 2 + 1)
    for level in range(levels):
        xx0 = x0 - overhang + level
        xx1 = x1 + overhang - level
        zz0 = z0 - overhang + level
        zz1 = z1 + overhang - level
        if xx1 <= xx0 or zz1 <= zz0:
            break
        clipped_box(dense, xx0, xx1, y + level, y + level + 1, zz0, zz1, roof)


def add_battlements(dense: np.ndarray, x0: int, x1: int, y: int, z0: int, z1: int, value: int) -> None:
    for x in range(x0, x1, 2):
        clipped_box(dense, x, min(x + 1, x1), y, y + 2, z0, z0 + 1, value)
        clipped_box(dense, x, min(x + 1, x1), y, y + 2, z1 - 1, z1, value)
    for z in range(z0, z1, 2):
        clipped_box(dense, x0, x0 + 1, y, y + 2, z, min(z + 1, z1), value)
        clipped_box(dense, x1 - 1, x1, y, y + 2, z, min(z + 1, z1), value)


def add_stairs_or_ladder(dense: np.ndarray, x: int, y0: int, y1: int, z: int, value: int) -> None:
    for y in range(y0, y1):
        if y % 2 == 0:
            clipped_box(dense, x, x + 1, y, y + 1, z, z + 1, value)


def fit_span(size: int, start: int, length: int, margin: int = 4) -> tuple[int, int]:
    length = max(1, min(int(length), max(1, int(size) - 2 * int(margin))))
    lo = int(margin)
    hi = max(lo, int(size) - int(margin) - int(length))
    start = max(lo, min(hi, int(start)))
    return start, start + length


def room_axis(x0: int, x1: int, z0: int, z1: int) -> str:
    return "x" if (x1 - x0) >= (z1 - z0) else "z"


def add_gabled_roof_with_trim(
    dense: np.ndarray,
    x0: int,
    x1: int,
    y: int,
    z0: int,
    z1: int,
    roof: int,
    trim: int,
    axis: str,
    overhang: int = 1,
) -> None:
    add_gabled_roof(dense, x0, x1, y, z0, z1, roof, axis, overhang)
    width = (z1 - z0) if axis == "x" else (x1 - x0)
    levels = max(2, int(math.ceil(width / 2)))
    peak_y = y + levels - 1
    if axis == "x":
        cz = (z0 + z1) // 2
        clipped_box(dense, x0 - overhang, x1 + overhang, peak_y, peak_y + 1, cz, cz + 1, trim)
        clipped_box(dense, x0 - overhang, x1 + overhang, y, y + 1, z0 - overhang, z0 - overhang + 1, trim)
        clipped_box(dense, x0 - overhang, x1 + overhang, y, y + 1, z1 + overhang - 1, z1 + overhang, trim)
    else:
        cx = (x0 + x1) // 2
        clipped_box(dense, cx, cx + 1, peak_y, peak_y + 1, z0 - overhang, z1 + overhang, trim)
        clipped_box(dense, x0 - overhang, x0 - overhang + 1, y, y + 1, z0 - overhang, z1 + overhang, trim)
        clipped_box(dense, x1 + overhang - 1, x1 + overhang, y, y + 1, z0 - overhang, z1 + overhang, trim)


def add_buttresses(dense: np.ndarray, x0: int, x1: int, y0: int, y1: int, z0: int, z1: int, value: int) -> None:
    h1 = y0 + max(5, int((y1 - y0) * 0.72))
    for x in range(x0 + 2, x1 - 2, 5):
        clipped_box(dense, x, x + 2, y0, h1, z0 - 1, z0 + 1, value)
        clipped_box(dense, x, x + 2, y0, h1, z1 - 1, z1 + 1, value)
    for z in range(z0 + 2, z1 - 2, 5):
        clipped_box(dense, x0 - 1, x0 + 1, y0, h1, z, z + 2, value)
        clipped_box(dense, x1 - 1, x1 + 1, y0, h1, z, z + 2, value)


def add_chimney(dense: np.ndarray, x0: int, x1: int, y1: int, z0: int, z1: int, value: int, rng: random.Random) -> None:
    if x1 - x0 < 8 or z1 - z0 < 8:
        return
    cx = rng.randint(x0 + 2, x1 - 4)
    cz = rng.randint(z0 + 2, z1 - 4)
    height = rng.randint(4, 8)
    clipped_box(dense, cx, cx + 2, y1, y1 + height, cz, cz + 2, value)
    clipped_box(dense, cx - 1, cx + 3, y1 + height, y1 + height + 1, cz - 1, cz + 3, value)


def add_porch(
    dense: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    z0: int,
    z1: int,
    side: str,
    p: dict[str, int],
    rng: random.Random,
) -> None:
    base, trim, roof = p["base"], p["trim"], p["roof"]
    width = rng.randint(6, min(12, max(6, (x1 - x0) if side in ("south", "north") else (z1 - z0))))
    depth = rng.randint(3, 5)
    post_h = rng.randint(4, 6)
    if side in ("south", "north"):
        cx = (x0 + x1) // 2
        px0 = max(1, cx - width // 2)
        px1 = min(dense.shape[0] - 1, px0 + width)
        if side == "south":
            pz0, pz1 = z0 - depth, z0
        else:
            pz0, pz1 = z1, z1 + depth
        clipped_box(dense, px0, px1, y0, y0 + 1, pz0, pz1, base)
        for px in (px0, px1 - 1):
            clipped_box(dense, px, px + 1, y0 + 1, y0 + post_h, pz0, pz0 + 1, trim)
            clipped_box(dense, px, px + 1, y0 + 1, y0 + post_h, pz1 - 1, pz1, trim)
        clipped_box(dense, px0 - 1, px1 + 1, y0 + post_h, y0 + post_h + 1, pz0 - 1, pz1 + 1, roof)
    else:
        cz = (z0 + z1) // 2
        pz0 = max(1, cz - width // 2)
        pz1 = min(dense.shape[0] - 1, pz0 + width)
        if side == "west":
            px0, px1 = x0 - depth, x0
        else:
            px0, px1 = x1, x1 + depth
        clipped_box(dense, px0, px1, y0, y0 + 1, pz0, pz1, base)
        for pz in (pz0, pz1 - 1):
            clipped_box(dense, px0, px0 + 1, y0 + 1, y0 + post_h, pz, pz + 1, trim)
            clipped_box(dense, px1 - 1, px1, y0 + 1, y0 + post_h, pz, pz + 1, trim)
        clipped_box(dense, px0 - 1, px1 + 1, y0 + post_h, y0 + post_h + 1, pz0 - 1, pz1 + 1, roof)


def add_balcony(
    dense: np.ndarray,
    x0: int,
    x1: int,
    y: int,
    z0: int,
    z1: int,
    side: str,
    p: dict[str, int],
    rng: random.Random,
) -> None:
    base, trim = p["base"], p["trim"]
    width = rng.randint(5, min(11, max(5, (x1 - x0) if side in ("south", "north") else (z1 - z0))))
    depth = rng.randint(2, 4)
    if side in ("south", "north"):
        cx = (x0 + x1) // 2 + rng.randint(-2, 2)
        bx0 = max(1, cx - width // 2)
        bx1 = min(dense.shape[0] - 1, bx0 + width)
        bz0, bz1 = (z0 - depth, z0) if side == "south" else (z1, z1 + depth)
        clipped_box(dense, bx0, bx1, y, y + 1, bz0, bz1, base)
        clipped_box(dense, bx0, bx1, y + 1, y + 2, bz0, bz0 + 1, trim)
        clipped_box(dense, bx0, bx1, y + 1, y + 2, bz1 - 1, bz1, trim)
        clipped_box(dense, bx0, bx0 + 1, y + 1, y + 2, bz0, bz1, trim)
        clipped_box(dense, bx1 - 1, bx1, y + 1, y + 2, bz0, bz1, trim)
    else:
        cz = (z0 + z1) // 2 + rng.randint(-2, 2)
        bz0 = max(1, cz - width // 2)
        bz1 = min(dense.shape[0] - 1, bz0 + width)
        bx0, bx1 = (x0 - depth, x0) if side == "west" else (x1, x1 + depth)
        clipped_box(dense, bx0, bx1, y, y + 1, bz0, bz1, base)
        clipped_box(dense, bx0, bx0 + 1, y + 1, y + 2, bz0, bz1, trim)
        clipped_box(dense, bx1 - 1, bx1, y + 1, y + 2, bz0, bz1, trim)
        clipped_box(dense, bx0, bx1, y + 1, y + 2, bz0, bz0 + 1, trim)
        clipped_box(dense, bx0, bx1, y + 1, y + 2, bz1 - 1, bz1, trim)


def add_dormer(
    dense: np.ndarray,
    room: tuple[int, int, int, int, int, int],
    p: dict[str, int],
    rng: random.Random,
) -> None:
    x0, x1, y0, y1, z0, z1 = room
    if x1 - x0 < 10 or z1 - z0 < 9:
        return
    wall, roof, trim, glass = p["wall"], p["roof"], p["trim"], p["window"]
    axis = room_axis(x0, x1, z0, z1)
    if axis == "x":
        dw = rng.randint(3, 5)
        dx0 = rng.randint(x0 + 2, max(x0 + 2, x1 - dw - 2))
        if rng.random() < 0.5:
            dz0, dz1 = z0 - 1, z0 + 3
            glass_z = dz0
        else:
            dz0, dz1 = z1 - 3, z1 + 1
            glass_z = dz1 - 1
        clipped_box(dense, dx0, dx0 + dw, y1 + 1, y1 + 4, dz0, dz1, wall)
        clipped_box(dense, dx0 + 1, dx0 + dw - 1, y1 + 2, y1 + 4, glass_z, glass_z + 1, glass)
        add_gabled_roof_with_trim(dense, dx0, dx0 + dw, y1 + 4, dz0, dz1, roof, trim, "z", 1)
    else:
        dd = rng.randint(3, 5)
        dz0 = rng.randint(z0 + 2, max(z0 + 2, z1 - dd - 2))
        if rng.random() < 0.5:
            dx0, dx1 = x0 - 1, x0 + 3
            glass_x = dx0
        else:
            dx0, dx1 = x1 - 3, x1 + 1
            glass_x = dx1 - 1
        clipped_box(dense, dx0, dx1, y1 + 1, y1 + 4, dz0, dz0 + dd, wall)
        clipped_box(dense, glass_x, glass_x + 1, y1 + 2, y1 + 4, dz0 + 1, dz0 + dd - 1, glass)
        add_gabled_roof_with_trim(dense, dx0, dx1, y1 + 4, dz0, dz0 + dd, roof, trim, "x", 1)


def add_house_at(
    dense: np.ndarray,
    p: dict[str, int],
    rng: random.Random,
    x0: int,
    z0: int,
    y0: int,
    w: int,
    d: int,
    h: int,
    footprint: str | None = None,
    tower_chance: float = 0.25,
    tags: dict[str, Any] | None = None,
) -> list[tuple[int, int, int, int, int, int]]:
    wall, roof, base, trim, glass = p["wall"], p["roof"], p["base"], p["trim"], p["window"]
    size = int(dense.shape[0])
    x0, x1 = fit_span(size, x0, w, 5)
    z0, z1 = fit_span(size, z0, d, 5)
    y0 = max(1, min(size - 18, int(y0)))
    h = max(6, min(int(h), size - y0 - 10))
    y1 = y0 + h
    door_side = rng.choice(("south", "north", "east", "west"))
    footprint = footprint or rng.choice(("rect", "l", "t", "cross", "offset"))
    set_semantic_default(tags, "footprint_type", footprint)
    merge_roof_tag(tags, "gabled")
    rooms: list[tuple[int, int, int, int, int, int]] = []

    def add_room(rx0: int, rx1: int, rz0: int, rz1: int, rh: int, door: str | None) -> None:
        rx0 = max(3, min(size - 7, int(rx0)))
        rz0 = max(3, min(size - 7, int(rz0)))
        rx1 = max(rx0 + 6, min(size - 3, int(rx1)))
        rz1 = max(rz0 + 6, min(size - 3, int(rz1)))
        ry1 = min(size - 5, y0 + max(6, int(rh)))
        add_wall_box(dense, rx0, rx1, y0, ry1, rz0, rz1, wall, base, trim, glass, door, rng)
        rooms.append((rx0, rx1, y0, ry1, rz0, rz1))
        add_count_tag(tags, "room_count", 1)

    add_room(x0, x1, z0, z1, h, door_side)
    wing_count = 0 if footprint == "rect" else (2 if footprint in ("t", "cross") and rng.random() < 0.65 else 1)
    add_count_tag(tags, "wing_count", wing_count)
    candidate_sides = ["south", "north", "east", "west"]
    rng.shuffle(candidate_sides)
    for side in candidate_sides[:wing_count]:
        wing_h = max(6, h - rng.randint(1, 4))
        if side in ("south", "north"):
            ww = rng.randint(7, min(14, max(7, w - 2)))
            dd = rng.randint(7, 13)
            wx0 = x0 + rng.randint(1, max(1, w - ww - 1))
            if side == "south":
                wz0, wz1 = z0 - dd, z0 + 2
            else:
                wz0, wz1 = z1 - 2, z1 + dd
            add_room(wx0, wx0 + ww, wz0, wz1, wing_h, None)
        else:
            ww = rng.randint(7, 13)
            dd = rng.randint(7, min(14, max(7, d - 2)))
            wz0 = z0 + rng.randint(1, max(1, d - dd - 1))
            if side == "west":
                wx0, wx1 = x0 - ww, x0 + 2
            else:
                wx0, wx1 = x1 - 2, x1 + ww
            add_room(wx0, wx1, wz0, wz0 + dd, wing_h, None)

    for room in rooms:
        rx0, rx1, _ry0, ry1, rz0, rz1 = room
        add_gabled_roof_with_trim(dense, rx0, rx1, ry1, rz0, rz1, roof, trim, room_axis(rx0, rx1, rz0, rz1), rng.randint(1, 2))
        if rng.random() < 0.55:
            add_dormer(dense, room, p, rng)
            set_bool_tag(tags, "has_dormer")
            add_count_tag(tags, "dormer_count", 1)

    main = rooms[0]
    add_porch(dense, main[0], main[1], y0, main[4], main[5], door_side, p, rng)
    set_bool_tag(tags, "has_porch")
    if rng.random() < 0.55:
        add_balcony(dense, main[0], main[1], y0 + max(4, h // 2), main[4], main[5], rng.choice(("south", "north", "east", "west")), p, rng)
        set_bool_tag(tags, "has_balcony")
    if rng.random() < 0.65:
        add_chimney(dense, main[0], main[1], main[3], main[4], main[5], trim, rng)
        set_bool_tag(tags, "has_chimney")
    if rng.random() < float(tower_chance):
        tw = rng.randint(6, 9)
        side = rng.choice(("west", "east"))
        tx = main[0] - tw + 2 if side == "west" else main[1] - 2
        tz = rng.randint(main[4] + 1, max(main[4] + 1, main[5] - tw - 1))
        set_bool_tag(tags, "has_attached_tower")
        add_tower(dense, p, rng, tx, tz, y0, tags=tags)
    return rooms


def add_house(dense: np.ndarray, p: dict[str, int], rng: random.Random, tags: dict[str, Any] | None = None) -> None:
    w = rng.randint(15, 27)
    d = rng.randint(13, 24)
    h = rng.randint(8, 15)
    x0 = rng.randint(7, 57 - w)
    z0 = rng.randint(7, 57 - d)
    y0 = rng.randint(2, 6)
    add_house_at(
        dense,
        p,
        rng,
        x0,
        z0,
        y0,
        w,
        d,
        h,
        footprint=rng.choices(("l", "t", "cross", "offset", "rect"), weights=(0.28, 0.22, 0.18, 0.17, 0.15), k=1)[0],
        tower_chance=0.32,
        tags=tags,
    )


def add_tower(
    dense: np.ndarray,
    p: dict[str, int],
    rng: random.Random,
    x0: int | None = None,
    z0: int | None = None,
    y0: int | None = None,
    tags: dict[str, Any] | None = None,
) -> tuple[int, int, int, int, int, int]:
    wall, roof, base, trim, glass = p["wall"], p["roof"], p["base"], p["trim"], p["window"]
    standalone = x0 is None and z0 is None
    add_count_tag(tags, "tower_count", 1)
    set_semantic_default(tags, "footprint_type", "rect")
    w = rng.randint(8, 13)
    h = rng.randint(18, 32)
    if x0 is None:
        x0 = rng.randint(8, 56 - w)
    else:
        x0, _ = fit_span(dense.shape[0], int(x0), w, 4)
    if z0 is None:
        z0 = rng.randint(8, 56 - w)
    else:
        z0, _ = fit_span(dense.shape[0], int(z0), w, 4)
    y0 = rng.randint(2, 5) if y0 is None else int(y0)
    x1, z1, y1 = x0 + w, z0 + w, y0 + h
    door_side = rng.choice(("south", "north", "east", "west"))
    add_wall_box(dense, x0, x1, y0, y1, z0, z1, wall, base, trim, glass, door_side, rng)
    clipped_box(dense, x0 - 2, x1 + 2, y0, y0 + 2, z0 - 2, z1 + 2, base)
    add_buttresses(dense, x0, x1, y0, min(y1, y0 + 16), z0, z1, trim)
    for yy in range(y0 + 6, y1 - 3, 6):
        add_floor(dense, x0 + 1, x1 - 1, yy, z0 + 1, z1 - 1, base)
    if standalone and rng.random() < 0.86:
        side = rng.choice(("south", "north", "east", "west"))
        hall_h = rng.randint(7, 11)
        if side in ("south", "north"):
            hall_w = rng.randint(8, 14)
            hall_d = rng.randint(8, 13)
            hx0 = x0 + rng.randint(-3, max(-3, w - hall_w + 3))
            hz0 = z0 - hall_d + 2 if side == "south" else z1 - 2
            hx0, hx1 = fit_span(dense.shape[0], hx0, hall_w, 4)
            hz0, hz1 = fit_span(dense.shape[0], hz0, hall_d, 4)
        else:
            hall_w = rng.randint(8, 13)
            hall_d = rng.randint(8, 14)
            hx0 = x0 - hall_w + 2 if side == "west" else x1 - 2
            hz0 = z0 + rng.randint(-3, max(-3, w - hall_d + 3))
            hx0, hx1 = fit_span(dense.shape[0], hx0, hall_w, 4)
            hz0, hz1 = fit_span(dense.shape[0], hz0, hall_d, 4)
        add_wall_box(dense, hx0, hx1, y0, y0 + hall_h, hz0, hz1, wall, base, trim, glass, None, rng)
        add_gabled_roof_with_trim(dense, hx0, hx1, y0 + hall_h, hz0, hz1, roof, trim, room_axis(hx0, hx1, hz0, hz1), 1)
        conn_y = y0 + min(5, hall_h - 1)
        clipped_box(
            dense,
            min(x0 + 1, hx0 + 1),
            max(x1 - 1, hx1 - 1),
            conn_y,
            conn_y + 2,
            min(z0 + 1, hz0 + 1),
            max(z1 - 1, hz1 - 1),
            base,
        )
        if rng.random() < 0.55:
            add_chimney(dense, hx0, hx1, y0 + hall_h, hz0, hz1, trim, rng)
            set_bool_tag(tags, "has_chimney")
        merge_roof_tag(tags, "gabled")
    if standalone and rng.random() < 0.55:
        side = rng.choice(("west", "east"))
        tw = rng.randint(5, 7)
        tx = x0 - tw + 1 if side == "west" else x1 - 1
        tz = z0 + rng.randint(1, max(1, w - tw - 1))
        tx, _ = fit_span(dense.shape[0], tx, tw, 4)
        tz, _ = fit_span(dense.shape[0], tz, tw, 4)
        ty1 = y0 + rng.randint(12, min(22, max(13, h - 2)))
        add_wall_box(dense, tx, tx + tw, y0, ty1, tz, tz + tw, wall, base, trim, glass, None, rng)
        add_pyramid_roof(dense, tx - 1, tx + tw + 1, ty1, tz - 1, tz + tw + 1, roof, 0)
        clipped_box(dense, min(x0, tx), max(x1, tx + tw), y0 + 5, y0 + 7, min(z0 + 2, tz + 2), max(z1 - 2, tz + tw - 2), base)
        set_bool_tag(tags, "has_attached_tower")
        add_count_tag(tags, "tower_count", 1)
        merge_roof_tag(tags, "pyramid")
    if standalone and rng.random() < 0.65:
        stair_side = rng.choice(("south", "north"))
        sx0 = x0 - 2 if rng.random() < 0.5 else x1 + 1
        for step in range(0, min(14, h - 5)):
            sy = y0 + 1 + step
            if stair_side == "south":
                sz = z0 - 3 - step // 3
            else:
                sz = z1 + 2 + step // 3
            clipped_box(dense, sx0, sx0 + 2, sy, sy + 1, sz, sz + 2, base)
            if step % 4 == 0:
                clipped_box(dense, sx0, sx0 + 2, sy + 1, sy + 3, sz, sz + 1, trim)
        set_bool_tag(tags, "has_external_stairs")
    if rng.random() < 0.6:
        by = y1 - rng.randint(6, 10)
        clipped_box(dense, x0 - 2, x1 + 2, by, by + 1, z0 - 2, z1 + 2, base)
        add_battlements(dense, x0 - 2, x1 + 2, by + 1, z0 - 2, z1 + 2, trim)
        set_bool_tag(tags, "has_battlement")
    if rng.random() < 0.5:
        add_battlements(dense, x0 - 1, x1 + 1, y1, z0 - 1, z1 + 1, wall)
        set_bool_tag(tags, "has_battlement")
        merge_roof_tag(tags, "battlement")
    else:
        add_pyramid_roof(dense, x0 - 1, x1 + 1, y1, z0 - 1, z1 + 1, roof, 0)
        merge_roof_tag(tags, "pyramid")
        if rng.random() < 0.45:
            cx = (x0 + x1) // 2
            cz = (z0 + z1) // 2
            clipped_box(dense, cx, cx + 1, y1 + 4, y1 + rng.randint(7, 11), cz, cz + 1, trim)
    return x0, x1, y0, y1, z0, z1


def add_castle(dense: np.ndarray, p: dict[str, int], rng: random.Random, tags: dict[str, Any] | None = None) -> None:
    wall, roof, base, trim, glass = p["wall"], p["roof"], p["base"], p["trim"], p["window"]
    set_semantic_default(tags, "footprint_type", "courtyard")
    set_bool_tag(tags, "has_gate")
    w = rng.randint(22, 34)
    d = rng.randint(22, 34)
    x0 = rng.randint(6, 58 - w)
    z0 = rng.randint(6, 58 - d)
    y0 = rng.randint(2, 5)
    keep_w = rng.randint(12, 18)
    keep_d = rng.randint(12, 18)
    kx0 = x0 + (w - keep_w) // 2 + rng.randint(-2, 2)
    kz0 = z0 + (d - keep_d) // 2 + rng.randint(-2, 2)
    keep_y1 = y0 + rng.randint(13, 22)
    add_wall_box(dense, kx0, kx0 + keep_w, y0, keep_y1, kz0, kz0 + keep_d, wall, base, trim, glass, "south", rng)
    if rng.random() < 0.55:
        add_pyramid_roof(dense, kx0 - 1, kx0 + keep_w + 1, keep_y1, kz0 - 1, kz0 + keep_d + 1, roof, 0)
        merge_roof_tag(tags, "pyramid")
    else:
        add_battlements(dense, kx0, kx0 + keep_w, keep_y1, kz0, kz0 + keep_d, wall)
        set_bool_tag(tags, "has_battlement")
        merge_roof_tag(tags, "battlement")
    add_buttresses(dense, kx0, kx0 + keep_w, y0, keep_y1, kz0, kz0 + keep_d, trim)
    tower_size = rng.randint(8, 11)
    for tx, tz in ((x0, z0), (x0 + w - tower_size, z0), (x0, z0 + d - tower_size), (x0 + w - tower_size, z0 + d - tower_size)):
        add_tower(dense, p, rng, tx, tz, y0, tags=tags)
    wall_h = rng.randint(7, 11)
    clipped_box(dense, x0, x0 + w, y0, y0 + wall_h, z0, z0 + 1, wall)
    clipped_box(dense, x0, x0 + w, y0, y0 + wall_h, z0 + d - 1, z0 + d, wall)
    clipped_box(dense, x0, x0 + 1, y0, y0 + wall_h, z0, z0 + d, wall)
    clipped_box(dense, x0 + w - 1, x0 + w, y0, y0 + wall_h, z0, z0 + d, wall)
    add_battlements(dense, x0, x0 + w, y0 + wall_h, z0, z0 + d, wall)
    gate_w = rng.randint(3, 5)
    gx = x0 + w // 2
    clipped_box(dense, gx - gate_w // 2, gx - gate_w // 2 + gate_w, y0 + 1, y0 + 6, z0, z0 + 1, 0)
    clipped_box(dense, gx - gate_w // 2 - 1, gx + gate_w // 2 + 2, y0 + 6, y0 + 7, z0 - 1, z0 + 2, trim)
    clipped_box(dense, x0 + 2, x0 + w - 2, y0 + wall_h - 1, y0 + wall_h, z0 + 2, z0 + d - 2, base)
    if rng.random() < 0.65:
        bridge_y = y0 + wall_h + 1
        clipped_box(dense, x0 + tower_size - 1, x0 + w - tower_size + 1, bridge_y, bridge_y + 1, z0 + d // 2 - 1, z0 + d // 2 + 2, base)
        clipped_box(dense, x0 + tower_size - 1, x0 + w - tower_size + 1, bridge_y + 1, bridge_y + 2, z0 + d // 2 - 2, z0 + d // 2 - 1, trim)
        clipped_box(dense, x0 + tower_size - 1, x0 + w - tower_size + 1, bridge_y + 1, bridge_y + 2, z0 + d // 2 + 2, z0 + d // 2 + 3, trim)
        set_bool_tag(tags, "has_bridge_arch")
    if rng.random() < 0.45:
        chapel_w = rng.randint(8, 12)
        chapel_d = rng.randint(10, 15)
        cx = x0 + rng.randint(4, max(4, w - chapel_w - 4))
        cz = z0 + rng.randint(4, max(4, d - chapel_d - 4))
        rooms = add_house_at(dense, p, rng, cx, cz, y0, chapel_w, chapel_d, rng.randint(7, 10), "rect", 0.0, tags=tags)
        if rooms:
            rx0, rx1, _ry0, ry1, rz0, rz1 = rooms[0]
            add_gabled_roof_with_trim(dense, rx0, rx1, ry1 + 1, rz0, rz1, roof, trim, room_axis(rx0, rx1, rz0, rz1), 1)
            set_bool_tag(tags, "has_chapel")
            merge_roof_tag(tags, "gabled")


def add_bridge(dense: np.ndarray, p: dict[str, int], rng: random.Random, tags: dict[str, Any] | None = None) -> None:
    wall, base, trim = p["wall"], p["base"], p["trim"]
    set_semantic_default(tags, "footprint_type", "linear")
    set_bool_tag(tags, "has_bridge_arch")
    y0 = rng.randint(7, 14)
    z = rng.randint(22, 34)
    x0 = rng.randint(5, 12)
    x1 = rng.randint(50, 58)
    tower_a = add_tower(dense, p, rng, x0, z - 5, max(2, y0 - 7), tags=tags)
    tower_b = add_tower(dense, p, rng, x1 - 10, z - 5, max(2, y0 - 7), tags=tags)
    ax = tower_a[1] - 1
    bx = tower_b[0] + 1
    clipped_box(dense, ax, bx, y0, y0 + 2, z - 2, z + 3, base)
    clipped_box(dense, ax, bx, y0 + 2, y0 + 3, z - 3, z - 2, wall)
    clipped_box(dense, ax, bx, y0 + 2, y0 + 3, z + 3, z + 4, wall)
    for x in range(ax + 1, bx, 5):
        clipped_box(dense, x, x + 1, y0 - 4, y0 + 3, z - 3, z - 2, trim)
        clipped_box(dense, x, x + 1, y0 - 4, y0 + 3, z + 3, z + 4, trim)
    span = max(8, bx - ax)
    if tags is not None:
        tags["bridge_span"] = "long" if span >= 34 else "short"
    arch_count = 2 if span < 34 else 3
    arch_w = max(8, span // arch_count)
    for arch_idx in range(arch_count):
        sx0 = ax + arch_idx * arch_w
        sx1 = bx if arch_idx == arch_count - 1 else min(bx, sx0 + arch_w + 1)
        mid = (sx0 + sx1) / 2.0
        half = max(3.0, (sx1 - sx0) / 2.0)
        for x in range(sx0, sx1):
            norm = abs((x + 0.5) - mid) / half
            arch_bottom = y0 - 1 - int(5.5 * math.sqrt(max(0.0, 1.0 - norm * norm)))
            clipped_box(dense, x, x + 1, max(1, arch_bottom), y0, z - 2, z + 3, wall)
        clipped_box(dense, sx0, sx0 + 2, y0 - 6, y0 + 2, z - 2, z + 3, trim)
        clipped_box(dense, sx1 - 2, sx1, y0 - 6, y0 + 2, z - 2, z + 3, trim)
    if rng.random() < 0.55:
        clipped_box(dense, ax, bx, y0 + 3, y0 + 4, z - 1, z + 2, p["roof"])
        merge_roof_tag(tags, "flat")


def add_treehouse(dense: np.ndarray, p: dict[str, int], rng: random.Random, tags: dict[str, Any] | None = None) -> None:
    wall, roof, base, trim, glass = p["wall"], p["roof"], p["base"], p["trim"], p["window"]
    log = p["log"]
    leaves = p["leaves"]
    set_semantic_default(tags, "footprint_type", "tree_platform")
    merge_roof_tag(tags, "gabled")
    set_bool_tag(tags, "has_tree_support")
    cx = rng.randint(22, 42)
    cz = rng.randint(22, 42)
    y0 = rng.randint(2, 5)
    trunk_h = rng.randint(14, 24)
    clipped_box(dense, cx - 1, cx + 2, y0, y0 + trunk_h, cz - 1, cz + 2, log)
    for dx, dz in ((4, 0), (-4, 0), (0, 4), (0, -4)):
        clipped_box(dense, cx, cx + dx + (1 if dx >= 0 else -1), y0 + trunk_h - 3, y0 + trunk_h - 2, cz, cz + dz + (1 if dz >= 0 else -1), log)
    rad = rng.randint(7, 11)
    cy = y0 + trunk_h + rng.randint(1, 3)
    for x in range(cx - rad, cx + rad + 1):
        for y in range(cy - rad // 2, cy + rad // 2 + 1):
            for z in range(cz - rad, cz + rad + 1):
                dist = ((x - cx) / rad) ** 2 + ((y - cy) / max(2, rad // 2)) ** 2 + ((z - cz) / rad) ** 2
                core = dist <= 0.55
                if dist <= 1.0 and (core or rng.random() > 0.08):
                    clipped_box(dense, x, x + 1, y, y + 1, z, z + 1, leaves)
    w = rng.randint(9, 14)
    d = rng.randint(8, 13)
    hx0 = cx - w // 2 + rng.randint(-2, 2)
    hz0 = cz - d // 2 + rng.randint(-2, 2)
    hy0 = y0 + trunk_h - rng.randint(2, 5)
    add_wall_box(dense, hx0, hx0 + w, hy0, hy0 + rng.randint(6, 9), hz0, hz0 + d, wall, base, trim, glass, "south", rng)
    add_gabled_roof_with_trim(dense, hx0, hx0 + w, hy0 + 7, hz0, hz0 + d, roof, trim, rng.choice(("x", "z")), 1)
    clipped_box(dense, hx0 - 2, hx0 + w + 2, hy0 - 1, hy0, hz0 - 2, hz0 + d + 2, base)
    add_balcony(dense, hx0, hx0 + w, hy0 + 3, hz0, hz0 + d, rng.choice(("south", "north", "east", "west")), p, rng)
    set_bool_tag(tags, "has_balcony")
    add_stairs_or_ladder(dense, hx0 - 1, y0, hy0 + 1, hz0 + d // 2, log)
    if rng.random() < 0.55:
        clipped_box(dense, hx0 - 5, hx0, hy0, hy0 + 1, hz0 + d // 2 - 1, hz0 + d // 2 + 2, base)
        set_bool_tag(tags, "has_porch")
    if rng.random() < 0.45:
        px = hx0 + w + rng.randint(4, 8)
        pz = hz0 + rng.randint(-3, 3)
        clipped_box(dense, hx0 + w - 1, px + 1, hy0, hy0 + 1, hz0 + d // 2 - 1, hz0 + d // 2 + 2, base)
        clipped_box(dense, px - 2, px + 3, hy0 - 1, hy0, pz - 2, pz + 3, base)
        clipped_box(dense, px - 1, px + 2, y0, hy0, pz - 1, pz + 2, log)
        set_bool_tag(tags, "has_attached_tower")


def add_floating(dense: np.ndarray, p: dict[str, int], rng: random.Random, tags: dict[str, Any] | None = None) -> None:
    stone, dirt = p["stone"], p["dirt"]
    set_semantic_default(tags, "footprint_type", "island")
    set_bool_tag(tags, "has_floating_island")
    cx = rng.randint(22, 42)
    cz = rng.randint(22, 42)
    cy = rng.randint(16, 28)
    rx = rng.randint(10, 17)
    rz = rng.randint(10, 17)
    ry = rng.randint(4, 8)
    for x in range(cx - rx, cx + rx + 1):
        for y in range(cy - ry, cy + ry + 1):
            for z in range(cz - rz, cz + rz + 1):
                dist = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2
                if dist <= 1.0:
                    clipped_box(dense, x, x + 1, y, y + 1, z, z + 1, dirt if y >= cy else stone)
    for _ in range(rng.randint(1, 3)):
        x = cx + rng.randint(-rx // 2, rx // 2)
        z = cz + rng.randint(-rz // 2, rz // 2)
        clipped_box(dense, x, x + 1, max(0, cy - ry - rng.randint(6, 14)), cy - ry + 1, z, z + 1, stone)
    clipped_box(dense, cx - min(8, rx - 2), cx + min(9, rx - 1), cy + ry, cy + ry + 1, cz - min(8, rz - 2), cz + min(9, rz - 1), p["base"])
    if rng.random() < 0.55:
        w = rng.randint(10, min(17, max(10, rx * 2 - 6)))
        d = rng.randint(9, min(15, max(9, rz * 2 - 6)))
        add_house_at(
            dense,
            p,
            rng,
            cx - w // 2 + rng.randint(-2, 2),
            cz - d // 2 + rng.randint(-2, 2),
            cy + ry + 1,
            w,
            d,
            rng.randint(7, 11),
            rng.choice(("l", "offset", "rect")),
            0.18,
            tags=tags,
        )
    else:
        add_tower(dense, p, rng, cx - 5, cz - 5, cy + ry + 1, tags=tags)
    if rng.random() < 0.65:
        chain_x = cx + rng.choice((-rx + 2, rx - 2))
        chain_z = cz + rng.randint(-rz // 2, rz // 2)
        clipped_box(dense, chain_x, chain_x + 1, cy - ry - rng.randint(7, 15), cy + ry + 2, chain_z, chain_z + 1, p["trim"])
        set_bool_tag(tags, "has_chain")


def palette_from_entries(entries: list[dict[str, Any]], variant: str) -> dict[str, int]:
    stone = find_material(entries, ("minecraft:stonebrick", "stone_brick", "stonebrick", "stone"), 4)
    cobble = find_material(entries, ("minecraft:cobblestone", "cobblestone"), 5)
    planks = find_material(entries, ("spruce_planks", "oak_planks", "planks"), 3)
    log = find_material(entries, ("minecraft:log", "_log"), 7)
    glass = find_material(entries, ("glass_pane", "minecraft:glass", "stained_glass"), 9)
    roof = find_material(entries, ("dark_oak_stairs", "spruce_stairs", "nether_brick", "stone_slab"), 6)
    brick = find_material(entries, ("minecraft:brick_block", "brick_block"), 10)
    leaves = find_material(entries, ("leaves", "vine"), 8)
    dirt = find_material(entries, ("minecraft:dirt", "podzol", "grass"), 2)
    if variant == "wood":
        wall = planks
        trim = log
        base = cobble
    elif variant == "brick":
        wall = brick
        trim = stone
        base = cobble
    else:
        wall = stone
        trim = planks
        base = cobble
    return {
        "wall": int(wall),
        "roof": int(roof),
        "base": int(base),
        "trim": int(trim),
        "window": int(glass),
        "log": int(log),
        "leaves": int(leaves),
        "dirt": int(dirt),
        "stone": int(stone),
    }


def cleanup_small_components(dense: np.ndarray, min_component_voxels: int, keep_top_components: int) -> np.ndarray:
    if int(min_component_voxels) <= 0 and int(keep_top_components) <= 0:
        return dense
    occ = dense != 0
    comps = sorted(connected_components(occ), key=lambda item: int(item.shape[0]), reverse=True)
    if not comps:
        return dense
    keep = np.zeros_like(occ, dtype=bool)
    for comp_idx, comp in enumerate(comps):
        size = int(comp.shape[0])
        if int(keep_top_components) > 0 and comp_idx < int(keep_top_components):
            keep[comp[:, 0], comp[:, 1], comp[:, 2]] = True
            continue
        if int(min_component_voxels) > 0 and size >= int(min_component_voxels):
            keep[comp[:, 0], comp[:, 1], comp[:, 2]] = True
    if np.array_equal(keep, occ):
        return dense
    out = np.zeros_like(dense)
    out[keep] = dense[keep]
    return out


def generate_one(task: tuple[int, int, int, list[str], list[dict[str, int]], int, int, int]) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    index, seed, patch_size, styles, palettes, min_component_voxels, keep_top_components, max_attempts = task
    rng = random.Random(int(seed) + int(index) * 7919)
    style = styles[int(index) % len(styles)]
    dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
    palette = dict(rng.choice(palettes))
    row: dict[str, Any] = {}
    semantic_tags: dict[str, Any] = {}
    for attempt in range(max(1, int(max_attempts))):
        style = styles[(int(index) + attempt) % len(styles)]
        palette = dict(rng.choice(palettes))
        dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
        semantic_tags = {}
        if style == "house":
            add_house(dense, palette, rng, tags=semantic_tags)
        elif style == "tower":
            add_tower(dense, palette, rng, tags=semantic_tags)
        elif style == "castle":
            add_castle(dense, palette, rng, tags=semantic_tags)
        elif style == "bridge":
            add_bridge(dense, palette, rng, tags=semantic_tags)
        elif style == "treehouse":
            add_treehouse(dense, palette, rng, tags=semantic_tags)
        elif style == "floating":
            add_floating(dense, palette, rng, tags=semantic_tags)
        else:
            raise ValueError(f"unknown style: {style}")
        if not bool((dense != 0).any()):
            semantic_tags = {}
            add_house(dense, palette, rng, tags=semantic_tags)
        dense = cleanup_small_components(dense, int(min_component_voxels), int(keep_top_components))
        row = sample_quality_metrics(dense, int(index))
        if float(row["largest_component_ratio"]) >= 0.985 and int(row["component_count"]) <= 6:
            break
    semantic_tags = finalize_semantic_tags(style, semantic_tags)
    meta = {
        "sample_index": int(index),
        "seed": int(seed) + int(index) * 7919,
        "style": style,
        "palette": palette,
        "quality_retry_count": int(max(0, attempt)),
        **semantic_tags,
    }
    row.update(semantic_tags)
    return dense, meta, row


def parse_styles(text: str) -> list[str]:
    styles = [item.strip() for item in text.split(",") if item.strip()]
    if not styles:
        return list(STYLE_NAMES)
    bad = [style for style in styles if style not in STYLE_NAMES]
    if bad:
        raise ValueError(f"unknown styles {bad}; expected subset of {STYLE_NAMES}")
    return styles


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate procedural Minecraft-style 64^3 building samples.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--factorized-dir", type=Path)
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--styles", default=",".join(STYLE_NAMES))
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--mp-chunksize", type=int, default=8)
    parser.add_argument("--progress-interval", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=9001)
    parser.add_argument("--min-component-voxels", type=int, default=18)
    parser.add_argument("--keep-top-components", type=int, default=1)
    parser.add_argument("--max-quality-attempts", type=int, default=4)
    parser.add_argument("--shard-size", type=int, default=0)
    parser.add_argument("--write-merged-limit", type=int, default=5000)
    parser.add_argument("--summary-samples-limit", type=int, default=2000)
    parser.add_argument("--preview-count", type=int, default=16)
    parser.add_argument("--panel", type=int, default=240)
    parser.add_argument("--thumb-width", type=int, default=380)
    parser.add_argument("--max-points", type=int, default=140_000)
    args = parser.parse_args(argv)

    styles = parse_styles(args.styles)
    entries = load_vocab_entries(args.factorized_dir, {})
    palettes = [
        palette_from_entries(entries, "stone"),
        palette_from_entries(entries, "wood"),
        palette_from_entries(entries, "brick"),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            idx,
            int(args.seed),
            int(args.patch_size),
            styles,
            palettes,
            int(args.min_component_voxels),
            int(args.keep_top_components),
            int(args.max_quality_attempts),
        )
        for idx in range(int(args.count))
    ]
    workers = int(args.workers) if int(args.workers) > 0 else max(1, min(mp.cpu_count(), 8))

    keep_merged = int(args.count) <= int(args.write_merged_limit)
    effective_shard_size = int(args.shard_size)
    if effective_shard_size <= 0 and not keep_merged:
        effective_shard_size = 512
    preview_keep = min(int(args.count), max(int(args.preview_count), 64))
    merged_rows: list[np.ndarray] = []
    preview_rows: list[np.ndarray] = []
    summary_samples: list[dict[str, Any]] = []
    shard_manifest: list[dict[str, Any]] = []
    shard_buffer: list[np.ndarray] = []
    shard_start = 0
    all_avg = NumericAverager()
    style_avg: dict[str, NumericAverager] = defaultdict(NumericAverager)
    max_material_id = 0
    metrics_path = args.output_dir / "metrics_manifest.jsonl"
    sample_manifest_path = args.output_dir / "sample_manifest.jsonl"

    def flush_shard(force: bool = False) -> None:
        nonlocal shard_start, shard_buffer
        shard_size = int(effective_shard_size)
        if shard_size <= 0 or not shard_buffer:
            return
        if not force and len(shard_buffer) < shard_size:
            return
        shard_id = len(shard_manifest)
        shard_rel = Path("shards") / f"procedural_{shard_id:05d}.npz"
        shard_path = args.output_dir / shard_rel
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.stack(shard_buffer, axis=0).astype(np.int16, copy=False)
        np.savez_compressed(shard_path, dense=arr)
        shard_manifest.append(
            {
                "shard": str(shard_rel).replace("\\", "/"),
                "start_index": int(shard_start),
                "count": int(len(shard_buffer)),
                "shape": list(arr.shape),
            }
        )
        shard_start += len(shard_buffer)
        shard_buffer = []

    iterator: Any
    if workers == 1:
        iterator = map(generate_one, tasks)
    else:
        pool = mp.Pool(processes=workers)
        iterator = pool.imap(generate_one, tasks, chunksize=max(1, int(args.mp_chunksize)))
    try:
        processed = 0
        with metrics_path.open("w", encoding="utf-8") as metric_fh, sample_manifest_path.open("w", encoding="utf-8") as sample_fh:
            for dense, meta, row in iterator:
                processed += 1
                idx = int(meta["sample_index"])
                max_material_id = max(max_material_id, int(dense.max()) if dense.size else 0)
                if keep_merged:
                    merged_rows.append(dense)
                if len(preview_rows) < preview_keep:
                    preview_rows.append(dense)
                shard_buffer.append(dense)
                sample_fh.write(json.dumps(meta, ensure_ascii=False, sort_keys=True) + "\n")
                row = dict(row)
                row.update(
                    {
                        key: value
                        for key, value in meta.items()
                        if key not in ("palette", "seed") and (key == "style" or key == "quality_retry_count" or key.startswith("has_") or key in ("structure_role", "roof_type", "footprint_type", "bridge_span", *SEMANTIC_COUNT_KEYS))
                    }
                )
                all_avg.add(row)
                style_avg[str(meta["style"])].add(row)
                if len(summary_samples) < int(args.summary_samples_limit):
                    summary_samples.append(row)
                metric_fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                flush_shard(False)
                if processed % max(1, int(args.progress_interval)) == 0:
                    metric_fh.flush()
                    sample_fh.flush()
                    print(f"generated {processed}/{int(args.count)} samples", flush=True)
    finally:
        if workers != 1:
            pool.close()
            pool.join()
    flush_shard(True)

    merged_path = None
    merged = None
    if keep_merged:
        merged = np.stack(merged_rows, axis=0).astype(np.int16, copy=False)
        merged_path = args.output_dir / "samples.npz"
        np.savez_compressed(merged_path, dense=merged)
    else:
        merged = np.stack(preview_rows, axis=0).astype(np.int16, copy=False)
        merged_path = args.output_dir / "preview_samples.npz"
        np.savez_compressed(merged_path, dense=merged)

    average = all_avg.average()
    style_averages = {}
    for style, agg in sorted(style_avg.items()):
        style_averages[style] = agg.average()
        style_averages[style]["count"] = float(agg.counts.get("sample_index", 0))

    summary = {
        "variant": "procedural_minecraft_creative_v2",
        "count": int(args.count),
        "patch_size": int(args.patch_size),
        "styles": styles,
        "palettes": palettes,
        "samples_npz": str(merged_path.name) if merged_path else None,
        "sharded": bool(shard_manifest),
        "shard_size": int(effective_shard_size),
        "metrics_manifest": "metrics_manifest.jsonl",
        "sample_manifest": "sample_manifest.jsonl",
        "summary_samples_limit": int(args.summary_samples_limit),
        "average": average,
        "style_averages": style_averages,
        "samples": summary_samples,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if shard_manifest:
        write_jsonl(args.output_dir / "shard_manifest.jsonl", shard_manifest)

    colors_table, _ = load_colors(args.factorized_dir, max_material_id)
    image_paths = []
    for idx, dense in enumerate(preview_rows[: int(args.preview_count)]):
        out_path = args.output_dir / f"sample_{idx:03d}.png"
        render_sample_light(dense, colors_table, summary_samples[idx], out_path, int(args.panel), int(args.max_points), int(args.seed) + idx)
        image_paths.append(out_path)
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png", thumb_width=int(args.thumb_width))
    evaluate_set(
        "procedural_minecraft_creative_v2",
        merged_path,
        args.output_dir / "summary.json",
        args.output_dir / "structure_quality",
        int(args.preview_count),
        460,
        int(args.seed) + 10_000,
    )
    print(json.dumps({"output_dir": str(args.output_dir), "count": int(args.count), "average": average}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
