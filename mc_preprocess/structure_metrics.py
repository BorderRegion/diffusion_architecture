from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


def surface_mask(occ: np.ndarray) -> np.ndarray:
    mask = np.asarray(occ, dtype=bool)
    if not bool(mask.any()):
        return np.zeros_like(mask, dtype=bool)
    interior = mask.copy()
    for axis in range(3):
        before = np.zeros_like(mask)
        after = np.zeros_like(mask)
        dst = [slice(None)] * 3
        src = [slice(None)] * 3
        dst[axis] = slice(1, None)
        src[axis] = slice(None, -1)
        before[tuple(dst)] = mask[tuple(src)]
        dst = [slice(None)] * 3
        src = [slice(None)] * 3
        dst[axis] = slice(None, -1)
        src[axis] = slice(1, None)
        after[tuple(dst)] = mask[tuple(src)]
        interior &= before & after
    return mask & ~interior


def component_metrics(mask: np.ndarray) -> dict[str, float]:
    binary = np.asarray(mask, dtype=bool)
    if not bool(binary.any()):
        return {
            "component_count": 0.0,
            "largest_component": 0.0,
            "largest_component_ratio": 0.0,
        }
    visited = np.zeros(binary.shape, dtype=bool)
    starts = np.argwhere(binary)
    components = 0
    largest = 0
    total = int(binary.sum())
    for start in starts:
        sx, sy, sz = (int(start[0]), int(start[1]), int(start[2]))
        if visited[sx, sy, sz]:
            continue
        components += 1
        size = 0
        queue: deque[tuple[int, int, int]] = deque([(sx, sy, sz)])
        visited[sx, sy, sz] = True
        while queue:
            x, y, z = queue.popleft()
            size += 1
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nx, ny, nz = x + dx, y + dy, z + dz
                if (
                    0 <= nx < binary.shape[0]
                    and 0 <= ny < binary.shape[1]
                    and 0 <= nz < binary.shape[2]
                    and bool(binary[nx, ny, nz])
                    and not visited[nx, ny, nz]
                ):
                    visited[nx, ny, nz] = True
                    queue.append((nx, ny, nz))
        largest = max(largest, size)
    return {
        "component_count": float(components),
        "largest_component": float(largest),
        "largest_component_ratio": float(largest / max(1, total)),
    }


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    binary = np.asarray(mask, dtype=bool)
    visited = np.zeros(binary.shape, dtype=bool)
    components: list[np.ndarray] = []
    for start in np.argwhere(binary):
        sx, sy, sz = (int(start[0]), int(start[1]), int(start[2]))
        if visited[sx, sy, sz]:
            continue
        coords: list[tuple[int, int, int]] = []
        queue: deque[tuple[int, int, int]] = deque([(sx, sy, sz)])
        visited[sx, sy, sz] = True
        while queue:
            x, y, z = queue.popleft()
            coords.append((x, y, z))
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nx, ny, nz = x + dx, y + dy, z + dz
                if (
                    0 <= nx < binary.shape[0]
                    and 0 <= ny < binary.shape[1]
                    and 0 <= nz < binary.shape[2]
                    and bool(binary[nx, ny, nz])
                    and not visited[nx, ny, nz]
                ):
                    visited[nx, ny, nz] = True
                    queue.append((nx, ny, nz))
        components.append(np.asarray(coords, dtype=np.int16))
    return components


def keep_components(
    mask: np.ndarray,
    max_components: int = 0,
    min_voxels: int = 0,
    min_ratio: float = 0.0,
) -> np.ndarray:
    occ = np.asarray(mask, dtype=bool)
    comps = sorted(connected_components(occ), key=lambda item: int(item.shape[0]), reverse=True)
    if not comps:
        return np.zeros_like(occ, dtype=bool)
    total = int(occ.sum())
    out = np.zeros_like(occ, dtype=bool)
    kept = 0
    for comp in comps:
        size = int(comp.shape[0])
        if max_components > 0 and kept >= int(max_components):
            break
        if min_voxels > 0 and size < int(min_voxels):
            continue
        if min_ratio > 0.0 and float(size) / float(max(1, total)) < float(min_ratio):
            continue
        out[comp[:, 0], comp[:, 1], comp[:, 2]] = True
        kept += 1
    return out


def height_envelope(mask: np.ndarray) -> np.ndarray:
    occ = np.asarray(mask, dtype=bool)
    if occ.ndim != 3:
        raise ValueError(f"expected 3D occupancy mask, got shape={occ.shape}")
    footprint = occ.any(axis=1)
    if not bool(footprint.any()):
        return np.zeros_like(occ, dtype=bool)
    reversed_has = occ[:, ::-1, :].argmax(axis=1)
    max_y = occ.shape[1] - 1 - reversed_has
    height = np.where(footprint, max_y + 1, 0).astype(np.int32, copy=False)
    y = np.arange(occ.shape[1], dtype=np.int32)[None, :, None]
    return np.logical_and(footprint[:, None, :], y < height[:, None, :])


def fill_small_envelope_voids(mask: np.ndarray, max_voxels: int) -> np.ndarray:
    occ = np.asarray(mask, dtype=bool)
    if int(max_voxels) <= 0 or not bool(occ.any()):
        return occ.copy()
    envelope = height_envelope(occ)
    void = envelope & ~occ
    out = occ.copy()
    for comp in connected_components(void):
        if int(comp.shape[0]) <= int(max_voxels):
            out[comp[:, 0], comp[:, 1], comp[:, 2]] = True
    return out


def close_axis_once(mask: np.ndarray, axis: int) -> np.ndarray:
    occ = np.asarray(mask, dtype=bool)
    before = np.zeros_like(occ)
    after = np.zeros_like(occ)
    dst = [slice(None)] * 3
    src = [slice(None)] * 3
    dst[axis] = slice(1, None)
    src[axis] = slice(None, -1)
    before[tuple(dst)] = occ[tuple(src)]
    dst = [slice(None)] * 3
    src = [slice(None)] * 3
    dst[axis] = slice(None, -1)
    src[axis] = slice(1, None)
    after[tuple(dst)] = occ[tuple(src)]
    return occ | (before & after & height_envelope(occ))


def close_mask(mask: np.ndarray, iterations: int) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(iterations))):
        for axis in range(3):
            out = close_axis_once(out, axis)
    return out


def postprocess_occupancy_mask(
    mask: np.ndarray,
    keep_components_count: int = 0,
    min_component_voxels: int = 0,
    min_component_ratio: float = 0.0,
    fill_voids_voxels: int = 0,
    close_iters: int = 0,
) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    if keep_components_count > 0 or min_component_voxels > 0 or min_component_ratio > 0.0:
        out = keep_components(
            out,
            max_components=int(keep_components_count),
            min_voxels=int(min_component_voxels),
            min_ratio=float(min_component_ratio),
        )
    if int(close_iters) > 0:
        out = close_mask(out, int(close_iters))
    if int(fill_voids_voxels) > 0:
        out = fill_small_envelope_voids(out, int(fill_voids_voxels))
    return out


def bbox_fill_metrics(mask: np.ndarray) -> dict[str, float]:
    occ = np.asarray(mask, dtype=bool)
    coords = np.argwhere(occ)
    if len(coords) == 0:
        return {
            "bbox_volume": 0.0,
            "bbox_fill_ratio": 0.0,
            "bbox_extent_x": 0.0,
            "bbox_extent_y": 0.0,
            "bbox_extent_z": 0.0,
        }
    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1
    extent = hi - lo
    volume = int(np.prod(extent))
    return {
        "bbox_volume": float(volume),
        "bbox_fill_ratio": float(occ.sum() / max(1, volume)),
        "bbox_extent_x": float(extent[0]),
        "bbox_extent_y": float(extent[1]),
        "bbox_extent_z": float(extent[2]),
    }


def structure_metrics(mask: np.ndarray) -> dict[str, float]:
    occ = np.asarray(mask, dtype=bool)
    occupied = int(occ.sum())
    surf = surface_mask(occ)
    surface_voxels = int(surf.sum())
    envelope = height_envelope(occ)
    envelope_volume = int(envelope.sum())
    envelope_void = envelope & ~occ
    void_components = component_metrics(envelope_void)
    out: dict[str, float] = {
        "occupied_voxels": float(occupied),
        "fill_ratio": float(occ.mean()) if occ.size else 0.0,
        "surface_voxels": float(surface_voxels),
        "surface_ratio": float(surface_voxels / max(1, occupied)),
        "interior_voxels": float(max(0, occupied - surface_voxels)),
        "interior_ratio": float(max(0, occupied - surface_voxels) / max(1, occupied)),
        "height_envelope_volume": float(envelope_volume),
        "height_envelope_fill_ratio": float(occupied / max(1, envelope_volume)),
        "height_envelope_void_ratio": float(envelope_void.sum() / max(1, envelope_volume)),
        "height_envelope_void_component_count": float(void_components["component_count"]),
        "height_envelope_largest_void_ratio": float(void_components["largest_component_ratio"]),
    }
    out.update(bbox_fill_metrics(occ))
    return out


def average_numeric(rows: list[dict[str, Any]]) -> dict[str, float]:
    keys = sorted({key for row in rows for key, value in row.items() if isinstance(value, (int, float))})
    out: dict[str, float] = {}
    for key in keys:
        vals = [float(row[key]) for row in rows if key in row and np.isfinite(float(row[key]))]
        if vals:
            out[key] = float(sum(vals) / len(vals))
    return out
