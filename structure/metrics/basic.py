from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


NEIGHBORS_6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def as_occupancy(value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 3:
        raise ValueError(f"expected 3D occupancy grid, got shape={arr.shape}")
    return arr.astype(bool, copy=False)


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    occ = as_occupancy(mask)
    visited = np.zeros_like(occ, dtype=bool)
    comps: list[np.ndarray] = []
    for sx, sy, sz in np.argwhere(occ):
        x, y, z = int(sx), int(sy), int(sz)
        if visited[x, y, z]:
            continue
        coords: list[tuple[int, int, int]] = []
        queue: deque[tuple[int, int, int]] = deque([(x, y, z)])
        visited[x, y, z] = True
        while queue:
            cx, cy, cz = queue.popleft()
            coords.append((cx, cy, cz))
            for dx, dy, dz in NEIGHBORS_6:
                nx, ny, nz = cx + dx, cy + dy, cz + dz
                if (
                    0 <= nx < occ.shape[0]
                    and 0 <= ny < occ.shape[1]
                    and 0 <= nz < occ.shape[2]
                    and occ[nx, ny, nz]
                    and not visited[nx, ny, nz]
                ):
                    visited[nx, ny, nz] = True
                    queue.append((nx, ny, nz))
        comps.append(np.asarray(coords, dtype=np.int16))
    return comps


def lcc_metrics(mask: np.ndarray) -> dict[str, float]:
    occ = as_occupancy(mask)
    total = int(occ.sum())
    if total == 0:
        return {"occupied": 0.0, "component_count": 0.0, "largest_component_ratio": 0.0, "isolated_blocks": 0.0}
    comps = connected_components(occ)
    sizes = [int(comp.shape[0]) for comp in comps]
    return {
        "occupied": float(total),
        "component_count": float(len(comps)),
        "largest_component_ratio": float(max(sizes) / total),
        "isolated_blocks": float(sum(1 for size in sizes if size == 1)),
        "abnormal_fragment_ratio": float(sum(size for size in sizes if size < max(8, int(total * 0.005))) / total),
    }


def ground_connection_rate(mask: np.ndarray) -> float:
    occ = as_occupancy(mask)
    comps = connected_components(occ)
    if not comps:
        return 0.0
    touched = sum(1 for comp in comps if bool((comp[:, 1] == 0).any()))
    return float(touched / len(comps))


def unsupported_metrics(mask: np.ndarray) -> dict[str, float]:
    occ = as_occupancy(mask)
    coords = np.argwhere(occ)
    if len(coords) == 0:
        return {"unsupported_block_ratio": 0.0, "floating_component_count": 0.0}
    above = coords[coords[:, 1] > 0]
    unsupported = 0
    if len(above):
        below = occ[above[:, 0], above[:, 1] - 1, above[:, 2]]
        unsupported = int(np.count_nonzero(~below))
    comps = connected_components(occ)
    floating = sum(1 for comp in comps if not bool((comp[:, 1] == 0).any()))
    return {
        "unsupported_block_ratio": float(unsupported / max(1, len(above))),
        "floating_component_count": float(floating),
    }


def footprint(mask: np.ndarray) -> np.ndarray:
    return as_occupancy(mask).any(axis=1)


def roof_coverage(mask: np.ndarray, roof_band: int = 2) -> float:
    occ = as_occupancy(mask)
    coords = np.argwhere(occ)
    if len(coords) == 0:
        return 0.0
    fp = footprint(occ)
    top_y = np.full((occ.shape[0], occ.shape[2]), -1, dtype=np.int16)
    for x, y, z in coords:
        if y > top_y[x, z]:
            top_y[x, z] = y
    max_y = int(coords[:, 1].max())
    roof = (top_y >= 0) & (top_y >= max_y - max(0, int(roof_band)) + 1)
    return float(roof.sum() / max(1, int(fp.sum())))


def layer_continuity(mask2d: np.ndarray) -> float:
    binary = np.asarray(mask2d, dtype=bool)
    total = int(binary.sum())
    if total == 0:
        return 0.0
    visited = np.zeros_like(binary, dtype=bool)
    largest = 0
    for sx, sz in np.argwhere(binary):
        x, z = int(sx), int(sz)
        if visited[x, z]:
            continue
        size = 0
        queue: deque[tuple[int, int]] = deque([(x, z)])
        visited[x, z] = True
        while queue:
            cx, cz = queue.popleft()
            size += 1
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, nz = cx + dx, cz + dz
                if 0 <= nx < binary.shape[0] and 0 <= nz < binary.shape[1] and binary[nx, nz] and not visited[nx, nz]:
                    visited[nx, nz] = True
                    queue.append((nx, nz))
        largest = max(largest, size)
    return float(largest / total)


def floor_continuity(mask: np.ndarray) -> float:
    occ = as_occupancy(mask)
    values = [layer_continuity(occ[:, y, :]) for y in range(occ.shape[1]) if int(occ[:, y, :].sum()) >= 4]
    return float(sum(values) / len(values)) if values else 0.0


def wall_continuity(mask: np.ndarray) -> float:
    occ = as_occupancy(mask)
    coords = np.argwhere(occ)
    if len(coords) == 0:
        return 0.0
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    surfaces = [
        occ[lo[0], :, :],
        occ[hi[0], :, :],
        occ[:, :, lo[2]],
        occ[:, :, hi[2]],
    ]
    values = [layer_continuity(surface) for surface in surfaces if int(surface.sum()) >= 4]
    return float(sum(values) / len(values)) if values else 0.0


def enclosed_space_ratio(mask: np.ndarray) -> float:
    occ = as_occupancy(mask)
    empty = ~occ
    if not bool(empty.any()):
        return 0.0
    external = np.zeros_like(empty, dtype=bool)
    queue: deque[tuple[int, int, int]] = deque()
    max_x, max_y, max_z = (dim - 1 for dim in empty.shape)
    for x in range(empty.shape[0]):
        for y in range(empty.shape[1]):
            for z in (0, max_z):
                if empty[x, y, z] and not external[x, y, z]:
                    external[x, y, z] = True
                    queue.append((x, y, z))
    for x in range(empty.shape[0]):
        for z in range(empty.shape[2]):
            for y in (0, max_y):
                if empty[x, y, z] and not external[x, y, z]:
                    external[x, y, z] = True
                    queue.append((x, y, z))
    for y in range(empty.shape[1]):
        for z in range(empty.shape[2]):
            for x in (0, max_x):
                if empty[x, y, z] and not external[x, y, z]:
                    external[x, y, z] = True
                    queue.append((x, y, z))
    while queue:
        cx, cy, cz = queue.popleft()
        for dx, dy, dz in NEIGHBORS_6:
            nx, ny, nz = cx + dx, cy + dy, cz + dz
            if (
                0 <= nx < empty.shape[0]
                and 0 <= ny < empty.shape[1]
                and 0 <= nz < empty.shape[2]
                and empty[nx, ny, nz]
                and not external[nx, ny, nz]
            ):
                external[nx, ny, nz] = True
                queue.append((nx, ny, nz))
    cavities = empty & ~external
    return float(cavities.sum() / max(1, int(empty.sum())))


def compute_structure_metrics(mask: np.ndarray) -> dict[str, float]:
    occ = as_occupancy(mask)
    out: dict[str, float] = {}
    out.update(lcc_metrics(occ))
    out["ground_connection_rate"] = ground_connection_rate(occ)
    out.update(unsupported_metrics(occ))
    out["floor_continuity"] = floor_continuity(occ)
    out["wall_continuity"] = wall_continuity(occ)
    out["roof_coverage"] = roof_coverage(occ)
    out["enclosed_space_ratio"] = enclosed_space_ratio(occ)
    out.setdefault("abnormal_fragment_ratio", 0.0)
    return out
