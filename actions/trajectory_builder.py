from __future__ import annotations

from collections import deque

import numpy as np

from actions.schema import Action, ActionType, Bounds, stop_action


def as_blocks(value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 3:
        raise ValueError(f"expected 3D array, got {arr.shape}")
    if arr.dtype == bool:
        return arr.astype(np.int16)
    return arr.astype(np.int16, copy=False)


def horizontal_runs(mask2d: np.ndarray, material2d: np.ndarray, y: int, action_type: ActionType) -> list[Action]:
    binary = np.asarray(mask2d, dtype=bool)
    materials = np.asarray(material2d, dtype=np.int16)
    actions: list[Action] = []
    sx, sz = binary.shape
    for x in range(sx):
        z = 0
        while z < sz:
            if not binary[x, z]:
                z += 1
                continue
            z0 = z
            material = int(materials[x, z])
            while z + 1 < sz and binary[x, z + 1] and int(materials[x, z + 1]) == material:
                z += 1
            actions.append(Action(action_type, Bounds(x, x, int(y), int(y), z0, z), material=material, orientation="z"))
            z += 1
    return actions


def vertical_runs(mask: np.ndarray, material_grid: np.ndarray, action_type: ActionType, default_material: int = 1) -> list[Action]:
    binary = np.asarray(mask, dtype=bool)
    actions: list[Action] = []
    sx, sy, sz = binary.shape
    for x in range(sx):
        for z in range(sz):
            y = 0
            while y < sy:
                if not binary[x, y, z]:
                    y += 1
                    continue
                y0 = y
                material = int(material_grid[x, y0, z])
                if material <= 0:
                    material = int(default_material)
                while y + 1 < sy and binary[x, y + 1, z] and int(material_grid[x, y + 1, z]) == material:
                    y += 1
                actions.append(Action(action_type, Bounds(x, x, y0, y, z, z), material=material, orientation="y"))
                y += 1
    return actions


def boundary_2d(layer: np.ndarray) -> np.ndarray:
    binary = np.asarray(layer, dtype=bool)
    padded = np.pad(binary, 1, constant_values=False)
    interior = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return binary & ~interior


def connected_components(mask: np.ndarray) -> list[np.ndarray]:
    binary = np.asarray(mask, dtype=bool)
    visited = np.zeros_like(binary, dtype=bool)
    comps: list[np.ndarray] = []
    for sx, sy, sz in np.argwhere(binary):
        start = (int(sx), int(sy), int(sz))
        if visited[start]:
            continue
        queue: deque[tuple[int, int, int]] = deque([start])
        visited[start] = True
        coords: list[tuple[int, int, int]] = []
        while queue:
            x, y, z = queue.popleft()
            coords.append((x, y, z))
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nx, ny, nz = x + dx, y + dy, z + dz
                if (
                    0 <= nx < binary.shape[0]
                    and 0 <= ny < binary.shape[1]
                    and 0 <= nz < binary.shape[2]
                    and binary[nx, ny, nz]
                    and not visited[nx, ny, nz]
                ):
                    visited[nx, ny, nz] = True
                    queue.append((nx, ny, nz))
        comps.append(np.asarray(coords, dtype=np.int16))
    return comps


def component_action(component: np.ndarray, material: int, action_type: ActionType) -> Action:
    lo = component.min(axis=0)
    hi = component.max(axis=0)
    return Action(
        action_type,
        Bounds(int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2])),
        material=int(material),
    )


def support_column_mask(occ: np.ndarray, min_y: int, max_y: int, footprint: np.ndarray) -> np.ndarray:
    boundary = boundary_2d(footprint)
    mask = np.zeros_like(occ, dtype=bool)
    for x, z in np.argwhere(boundary):
        x_i, z_i = int(x), int(z)
        mask[x_i, min_y:max_y, z_i] = True
    return mask


def build_macro_trajectory(blocks: np.ndarray, include_stop: bool = True) -> list[Action]:
    grid = as_blocks(blocks)
    occ = grid > 0
    if not bool(occ.any()):
        return [stop_action()] if include_stop else []
    coords = np.argwhere(occ)
    min_y = int(coords[:, 1].min())
    max_y = int(coords[:, 1].max())
    actions: list[Action] = []
    assigned = np.zeros_like(occ, dtype=bool)

    # Foundation -> continuous supports -> floors -> walls/details -> roof.
    # This keeps intermediate states connected while preserving deterministic
    # replay of the final block grid.
    footprint = occ.any(axis=1)
    footprint_cells = max(1, int(footprint.sum()))
    horizontal_ys = [
        int(y)
        for y in range(min_y, max_y + 1)
        if float(occ[:, y, :].sum() / footprint_cells) >= 0.65
    ]
    roof_ys = [max_y] if int(occ[:, max_y, :].sum()) > 0 else []
    foundation_y = min(horizontal_ys) if horizontal_ys else min_y
    floor_ys = [y for y in horizontal_ys if y not in set(roof_ys) and y != foundation_y]

    foundation_layer = occ[:, foundation_y, :]
    for action in horizontal_runs(foundation_layer, grid[:, foundation_y, :], foundation_y, action_type=ActionType.PLACE_FLOOR):
        actions.append(action)
    assigned[:, foundation_y, :] |= foundation_layer

    support_mask = support_column_mask(occ, min_y=foundation_y, max_y=max_y, footprint=footprint)
    support_mask &= ~assigned
    support_mask &= ~occ
    support_mask &= ~np.expand_dims(np.isin(np.arange(occ.shape[1]), roof_ys), (0, 2))
    for action in vertical_runs(support_mask, grid, ActionType.PLACE_COLUMN, default_material=1):
        actions.append(action)
    assigned |= support_mask

    for y in floor_ys:
        layer = occ[:, y, :]
        for action in horizontal_runs(layer, grid[:, y, :], y, action_type=ActionType.PLACE_FLOOR):
            actions.append(action)
        assigned[:, y, :] |= layer

    roof_reserved = np.zeros_like(occ, dtype=bool)
    for y in roof_ys:
        roof_reserved[:, y, :] = occ[:, y, :]

    remaining = occ & ~assigned & ~roof_reserved
    # Boundary vertical runs are walls; non-boundary vertical runs are columns/details.
    for y in range(min_y, max_y + 1):
        layer = remaining[:, y, :]
        b = boundary_2d(occ[:, y, :])
        wall_layer = layer & b
        assigned[:, y, :] |= wall_layer
    wall_mask = remaining & assigned
    for action in vertical_runs(wall_mask, grid, ActionType.PLACE_WALL):
        actions.append(action)

    remaining = occ & ~assigned & ~roof_reserved
    for comp in connected_components(remaining):
        if comp.shape[0] == 0:
            continue
        material = int(grid[tuple(comp[0])])
        lo = comp.min(axis=0)
        hi = comp.max(axis=0)
        action_type = ActionType.PLACE_COLUMN if int(hi[1] - lo[1] + 1) >= 2 else ActionType.PLACE_DETAIL
        actions.append(component_action(comp, material=material, action_type=action_type))

    for y in roof_ys:
        layer = occ[:, y, :]
        for action in horizontal_runs(layer, grid[:, y, :], y, action_type=ActionType.PLACE_ROOF):
            actions.append(action)
        assigned[:, y, :] |= layer

    # The previous macro grouping can overfill bounding boxes for non-cuboid
    # details. Add deterministic remove actions so replay remains exact.
    from actions.executor import replay_actions

    replay = replay_actions(grid.shape, actions)
    extra = (replay > 0) & ~occ
    for comp in connected_components(extra):
        actions.append(component_action(comp, material=0, action_type=ActionType.REMOVE_COMPONENT))
    replay = replay_actions(grid.shape, actions)
    material_mismatch = (grid > 0) & (replay != grid)
    for y in range(grid.shape[1]):
        layer = material_mismatch[:, y, :]
        if bool(layer.any()):
            for action in horizontal_runs(layer, grid[:, y, :], y, action_type=ActionType.REPLACE_REGION):
                actions.append(action)
    if include_stop:
        actions.append(stop_action())
    return actions
