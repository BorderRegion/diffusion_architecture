from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pipeline.tiling import axis_starts
from structure.metrics.basic import as_occupancy


@dataclass(frozen=True)
class SeamContinuity:
    seam_wall_continuity: float
    internal_wall_continuity: float
    seam_roof_continuity: float
    internal_roof_continuity: float
    wall_delta: float
    roof_delta: float
    passes: bool

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "seam_wall_continuity": self.seam_wall_continuity,
            "internal_wall_continuity": self.internal_wall_continuity,
            "seam_roof_continuity": self.seam_roof_continuity,
            "internal_roof_continuity": self.internal_roof_continuity,
            "wall_delta": self.wall_delta,
            "roof_delta": self.roof_delta,
            "passes": self.passes,
        }


def seam_positions(size: int, tile_size: int, overlap: int) -> list[int]:
    starts = axis_starts(size, tile_size, overlap)
    return [int(start) for start in starts[1:] if 0 < int(start) < int(size)]


def internal_positions(size: int, tile_size: int, overlap: int) -> list[int]:
    starts = axis_starts(size, tile_size, overlap)
    seams = set(seam_positions(size, tile_size, overlap))
    out: list[int] = []
    for start in starts:
        center = int(start) + int(tile_size) // 2
        if 0 < center < int(size) and center not in seams:
            out.append(center)
    return sorted(set(out))


def boundary_bridge_rate(mask: np.ndarray, axis: int, positions: list[int], y_slice: slice | None = None) -> float:
    occ = as_occupancy(mask)
    rates: list[float] = []
    for position in positions:
        pos = int(position)
        if pos <= 0 or pos >= occ.shape[axis]:
            continue
        left = _take_axis(occ, axis, pos - 1)
        right = _take_axis(occ, axis, pos)
        if y_slice is not None:
            left = _slice_y(left, axis, y_slice)
            right = _slice_y(right, axis, y_slice)
        union = left | right
        denom = int(union.sum())
        if denom:
            rates.append(float((left & right).sum() / denom))
    return float(sum(rates) / len(rates)) if rates else 1.0


def compute_seam_continuity(
    mask: np.ndarray,
    tile_size: int,
    overlap: int,
    epsilon: float = 0.05,
    roof_band: int = 2,
) -> SeamContinuity:
    occ = as_occupancy(mask)
    coords = np.argwhere(occ)
    if len(coords) == 0:
        return SeamContinuity(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)
    max_y = int(coords[:, 1].max())
    roof_slice = slice(max(0, max_y - max(1, int(roof_band)) + 1), max_y + 1)

    seam_x = seam_positions(occ.shape[0], tile_size, overlap)
    seam_z = seam_positions(occ.shape[2], tile_size, overlap)
    internal_x = internal_positions(occ.shape[0], tile_size, overlap)
    internal_z = internal_positions(occ.shape[2], tile_size, overlap)

    seam_wall = _mean_nonempty(
        boundary_bridge_rate(occ, 0, seam_x),
        boundary_bridge_rate(occ, 2, seam_z),
    )
    internal_wall = _mean_nonempty(
        boundary_bridge_rate(occ, 0, internal_x),
        boundary_bridge_rate(occ, 2, internal_z),
    )
    seam_roof = _mean_nonempty(
        boundary_bridge_rate(occ, 0, seam_x, y_slice=roof_slice),
        boundary_bridge_rate(occ, 2, seam_z, y_slice=roof_slice),
    )
    internal_roof = _mean_nonempty(
        boundary_bridge_rate(occ, 0, internal_x, y_slice=roof_slice),
        boundary_bridge_rate(occ, 2, internal_z, y_slice=roof_slice),
    )
    wall_delta = float(internal_wall - seam_wall)
    roof_delta = float(internal_roof - seam_roof)
    return SeamContinuity(
        seam_wall_continuity=float(seam_wall),
        internal_wall_continuity=float(internal_wall),
        seam_roof_continuity=float(seam_roof),
        internal_roof_continuity=float(internal_roof),
        wall_delta=wall_delta,
        roof_delta=roof_delta,
        passes=bool(wall_delta <= float(epsilon) and roof_delta <= float(epsilon)),
    )


def _take_axis(mask: np.ndarray, axis: int, index: int) -> np.ndarray:
    if axis == 0:
        return mask[index, :, :]
    if axis == 1:
        return mask[:, index, :]
    if axis == 2:
        return mask[:, :, index]
    raise ValueError(f"unsupported axis: {axis}")


def _slice_y(plane: np.ndarray, axis: int, y_slice: slice) -> np.ndarray:
    if axis == 0:
        return plane[y_slice, :]
    if axis == 2:
        return plane[:, y_slice]
    return plane


def _mean_nonempty(*values: float) -> float:
    vals = [float(value) for value in values if np.isfinite(float(value))]
    return float(sum(vals) / len(vals)) if vals else 1.0
