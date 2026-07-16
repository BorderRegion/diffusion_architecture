from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np


TileBounds = Tuple[slice, slice, slice]
TileGenerator = Callable[[np.ndarray, TileBounds, Optional[np.ndarray]], np.ndarray]


@dataclass(frozen=True)
class Tile:
    index: tuple[int, int, int]
    bounds: tuple[slice, slice, slice]


@dataclass(frozen=True)
class TiledGenerationResult:
    mask: np.ndarray
    votes: np.ndarray
    tiles: tuple[Tile, ...]


def axis_starts(size: int, tile_size: int, overlap: int) -> list[int]:
    size = int(size)
    tile_size = int(tile_size)
    overlap = int(overlap)
    if size <= 0:
        raise ValueError("size must be positive")
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if tile_size < size and overlap >= tile_size:
        raise ValueError("overlap must be smaller than tile_size")
    if tile_size >= size:
        return [0]
    stride = tile_size - max(0, overlap)
    starts = [0]
    while starts[-1] + tile_size < size:
        nxt = min(size - tile_size, starts[-1] + stride)
        if nxt == starts[-1]:
            break
        starts.append(nxt)
    return starts


def iter_tiles(shape: tuple[int, int, int], tile_size: int, overlap: int) -> tuple[Tile, ...]:
    sx = axis_starts(shape[0], tile_size, overlap)
    sy = axis_starts(shape[1], tile_size, overlap)
    sz = axis_starts(shape[2], tile_size, overlap)
    tiles: list[Tile] = []
    for ix, x0 in enumerate(sx):
        for iy, y0 in enumerate(sy):
            for iz, z0 in enumerate(sz):
                bounds = (
                    slice(x0, min(shape[0], x0 + tile_size)),
                    slice(y0, min(shape[1], y0 + tile_size)),
                    slice(z0, min(shape[2], z0 + tile_size)),
                )
                tiles.append(Tile(index=(ix, iy, iz), bounds=bounds))
    return tuple(tiles)


def crop_with_context(mask: np.ndarray, bounds: tuple[slice, slice, slice], context: int) -> tuple[np.ndarray, tuple[slice, slice, slice]]:
    mask = np.asarray(mask, dtype=bool)
    slices = []
    for axis, item in enumerate(bounds):
        start = max(0, int(item.start or 0) - int(context))
        stop = min(mask.shape[axis], int(item.stop or mask.shape[axis]) + int(context))
        slices.append(slice(start, stop))
    context_bounds = tuple(slices)
    return mask[context_bounds].copy(), context_bounds


def identity_tile_generator(global_mask: np.ndarray, bounds: tuple[slice, slice, slice], _neighbor_context: np.ndarray | None = None) -> np.ndarray:
    return np.asarray(global_mask, dtype=bool)[bounds].copy()


def generate_tiled(
    global_latent: np.ndarray,
    tile_size: int,
    overlap: int,
    generator: TileGenerator | None = None,
    merge: str = "or",
) -> TiledGenerationResult:
    source = np.asarray(global_latent, dtype=bool)
    if source.ndim != 3:
        raise ValueError(f"expected 3D global latent, got {source.shape}")
    generator = generator or identity_tile_generator
    tiles = iter_tiles(tuple(int(v) for v in source.shape), int(tile_size), int(overlap))
    votes = np.zeros(source.shape, dtype=np.int16)
    total = np.zeros(source.shape, dtype=np.int16)
    merged = np.zeros(source.shape, dtype=bool)
    for tile in tiles:
        neighbor_context = merged[tile.bounds].copy()
        tile_mask = np.asarray(generator(source, tile.bounds, neighbor_context), dtype=bool)
        expected_shape = merged[tile.bounds].shape
        if tile_mask.shape != expected_shape:
            raise ValueError(f"tile {tile.index} returned {tile_mask.shape}, expected {expected_shape}")
        votes[tile.bounds] += tile_mask.astype(np.int16)
        total[tile.bounds] += 1
        if merge == "or":
            merged[tile.bounds] |= tile_mask
        elif merge == "majority":
            merged[tile.bounds] = votes[tile.bounds] >= np.ceil(total[tile.bounds] / 2.0)
        else:
            raise ValueError(f"unsupported merge mode: {merge}")
    return TiledGenerationResult(mask=merged, votes=votes, tiles=tiles)
