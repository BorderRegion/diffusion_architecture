from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .preview_recon import make_contact_sheet
from .render_presentation_gallery import draw_projection_panel, draw_solid_iso_panel
from .structure_metrics import average_numeric, connected_components, surface_mask


ROLE_NAMES = [
    "exterior_air",
    "interior_void",
    "opening_air",
    "damage_gap_air",
    "body_core",
    "foundation",
    "wall",
    "roof",
    "roof_edge",
    "overhang",
    "support",
    "trim_surface",
]

ROLE_ID = {name: idx for idx, name in enumerate(ROLE_NAMES)}

ROLE_COLORS = np.asarray(
    [
        (255, 255, 255),  # exterior_air, normally hidden
        (182, 188, 194),  # interior_void
        (78, 190, 225),  # opening_air
        (226, 72, 70),  # damage_gap_air
        (118, 118, 112),  # body_core
        (76, 82, 88),  # foundation
        (143, 145, 141),  # wall
        (162, 98, 47),  # roof
        (101, 67, 39),  # roof_edge
        (211, 139, 57),  # overhang
        (80, 112, 76),  # support
        (104, 73, 44),  # trim_surface
    ],
    dtype=np.uint8,
)


def load_dense(path: Path) -> np.ndarray:
    arrays = np.load(path, allow_pickle=False)
    try:
        if "dense" not in arrays.files:
            raise ValueError(f"{path} does not contain dense samples")
        dense = arrays["dense"].astype(np.int16, copy=True)
    finally:
        arrays.close()
    if dense.ndim == 3:
        dense = dense[None, ...]
    if dense.ndim != 4:
        raise ValueError(f"expected dense shape (N,D,H,W) or (D,H,W), got {dense.shape}")
    return dense


def neighbor_count_6(mask: np.ndarray) -> np.ndarray:
    occ = np.asarray(mask, dtype=bool)
    count = np.zeros(occ.shape, dtype=np.uint8)
    count[1:, :, :] += occ[:-1, :, :]
    count[:-1, :, :] += occ[1:, :, :]
    count[:, 1:, :] += occ[:, :-1, :]
    count[:, :-1, :] += occ[:, 1:, :]
    count[:, :, 1:] += occ[:, :, :-1]
    count[:, :, :-1] += occ[:, :, 1:]
    return count


def height_bounds(occ: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    footprint = occ.any(axis=1)
    min_y = np.full((occ.shape[0], occ.shape[2]), -1, dtype=np.int16)
    max_y = np.full((occ.shape[0], occ.shape[2]), -1, dtype=np.int16)
    if not bool(footprint.any()):
        return min_y, max_y
    first = occ.argmax(axis=1)
    last = occ.shape[1] - 1 - occ[:, ::-1, :].argmax(axis=1)
    min_y[footprint] = first[footprint].astype(np.int16, copy=False)
    max_y[footprint] = last[footprint].astype(np.int16, copy=False)
    return min_y, max_y


def column_envelope(occ: np.ndarray) -> np.ndarray:
    min_y, max_y = height_bounds(occ)
    y = np.arange(occ.shape[1], dtype=np.int16)[None, :, None]
    return (min_y[:, None, :] >= 0) & (y >= min_y[:, None, :]) & (y <= max_y[:, None, :])


def perimeter_2d(mask: np.ndarray) -> np.ndarray:
    out = np.asarray(mask, dtype=bool)
    if not bool(out.any()):
        return np.zeros_like(out, dtype=bool)
    interior = out.copy()
    for axis in range(2):
        before = np.zeros_like(out, dtype=bool)
        after = np.zeros_like(out, dtype=bool)
        dst = [slice(None)] * 2
        src = [slice(None)] * 2
        dst[axis] = slice(1, None)
        src[axis] = slice(None, -1)
        before[tuple(dst)] = out[tuple(src)]
        dst = [slice(None)] * 2
        src = [slice(None)] * 2
        dst[axis] = slice(None, -1)
        src[axis] = slice(1, None)
        after[tuple(dst)] = out[tuple(src)]
        interior &= before & after
    return out & ~interior


def dilate_2d(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(iterations))):
        expanded = out.copy()
        expanded[1:, :] |= out[:-1, :]
        expanded[:-1, :] |= out[1:, :]
        expanded[:, 1:] |= out[:, :-1]
        expanded[:, :-1] |= out[:, 1:]
        out = expanded
    return out


def corner_2d(mask: np.ndarray) -> np.ndarray:
    footprint = np.asarray(mask, dtype=bool)
    if not bool(footprint.any()):
        return np.zeros_like(footprint, dtype=bool)
    empty_x = np.zeros_like(footprint, dtype=bool)
    empty_z = np.zeros_like(footprint, dtype=bool)
    empty_x[0, :] |= footprint[0, :]
    empty_x[-1, :] |= footprint[-1, :]
    empty_x[1:, :] |= footprint[1:, :] & ~footprint[:-1, :]
    empty_x[:-1, :] |= footprint[:-1, :] & ~footprint[1:, :]
    empty_z[:, 0] |= footprint[:, 0]
    empty_z[:, -1] |= footprint[:, -1]
    empty_z[:, 1:] |= footprint[:, 1:] & ~footprint[:, :-1]
    empty_z[:, :-1] |= footprint[:, :-1] & ~footprint[:, 1:]
    return footprint & empty_x & empty_z


def side_exposed_mask(occ: np.ndarray) -> np.ndarray:
    side = np.zeros_like(occ, dtype=bool)
    side[0, :, :] |= occ[0, :, :]
    side[-1, :, :] |= occ[-1, :, :]
    side[:, :, 0] |= occ[:, :, 0]
    side[:, :, -1] |= occ[:, :, -1]
    side[1:, :, :] |= occ[1:, :, :] & ~occ[:-1, :, :]
    side[:-1, :, :] |= occ[:-1, :, :] & ~occ[1:, :, :]
    side[:, :, 1:] |= occ[:, :, 1:] & ~occ[:, :, :-1]
    side[:, :, :-1] |= occ[:, :, :-1] & ~occ[:, :, 1:]
    return side & occ


def side_exposed_count(occ: np.ndarray) -> np.ndarray:
    exposed = np.zeros_like(occ, dtype=np.uint8)
    exposed[0, :, :] += occ[0, :, :]
    exposed[-1, :, :] += occ[-1, :, :]
    exposed[:, :, 0] += occ[:, :, 0]
    exposed[:, :, -1] += occ[:, :, -1]
    exposed[1:, :, :] += occ[1:, :, :] & ~occ[:-1, :, :]
    exposed[:-1, :, :] += occ[:-1, :, :] & ~occ[1:, :, :]
    exposed[:, :, 1:] += occ[:, :, 1:] & ~occ[:, :, :-1]
    exposed[:, :, :-1] += occ[:, :, :-1] & ~occ[:, :, 1:]
    return exposed


def no_block_below(occ: np.ndarray) -> np.ndarray:
    below = np.zeros_like(occ, dtype=bool)
    below[:, 1:, :] = occ[:, :-1, :]
    return occ & ~below


def no_block_above(occ: np.ndarray) -> np.ndarray:
    above = np.zeros_like(occ, dtype=bool)
    above[:, :-1, :] = occ[:, 1:, :]
    return occ & ~above


def classify_void_components(roles: np.ndarray, void: np.ndarray, occ: np.ndarray) -> None:
    if not bool(void.any()):
        return
    support_count = neighbor_count_6(occ)
    for comp in connected_components(void):
        area = int(comp.shape[0])
        lo = comp.min(axis=0)
        hi = comp.max(axis=0) + 1
        extent = np.maximum(hi - lo, 1)
        sorted_extent = np.sort(extent)
        slab_area = int(max(1, sorted_extent[1] * sorted_extent[2]))
        rectangularity = float(area / max(1, slab_area))
        aspect = float(sorted_extent[2] / max(1, sorted_extent[1]))
        planar = bool(sorted_extent[0] <= 2)
        supported_ratio = float((support_count[comp[:, 0], comp[:, 1], comp[:, 2]] >= 4).mean())
        role = ROLE_ID["interior_void"]
        if 6 <= area <= 128 and planar and aspect <= 8.0 and rectangularity >= 0.28:
            role = ROLE_ID["opening_air"]
        elif area <= 48 and supported_ratio >= 0.40:
            role = ROLE_ID["damage_gap_air"]
        roles[comp[:, 0], comp[:, 1], comp[:, 2]] = role


def annotate_roles(
    dense: np.ndarray,
    roof_depth: int = 2,
    base_depth: int = 2,
    support_min_height: int = 6,
) -> np.ndarray:
    occ = np.asarray(dense != 0, dtype=bool)
    roles = np.zeros(occ.shape, dtype=np.uint8)
    if not bool(occ.any()):
        return roles

    coords = np.argwhere(occ)
    global_min_y = int(coords[:, 1].min())
    y = np.arange(occ.shape[1], dtype=np.int16)[None, :, None]
    min_y, max_y = height_bounds(occ)
    envelope = column_envelope(occ)
    void = envelope & ~occ
    roles[void] = ROLE_ID["interior_void"]
    classify_void_components(roles, void, occ)

    roles[occ] = ROLE_ID["body_core"]
    surf = surface_mask(occ)
    side = side_exposed_mask(occ)
    footprint = occ.any(axis=1)
    perimeter = perimeter_2d(footprint)
    perimeter_3d = perimeter[:, None, :]

    foundation = occ & (y <= global_min_y + max(0, int(base_depth) - 1))
    roles[foundation] = ROLE_ID["foundation"]

    roof_threshold = np.maximum(max_y - max(0, int(roof_depth)) + 1, 0)
    roof = occ & (max_y[:, None, :] >= 0) & (y >= roof_threshold[:, None, :])
    top = no_block_above(occ)
    roof |= top
    roles[roof] = ROLE_ID["roof"]

    lower_neighbors = np.zeros_like(footprint, dtype=bool)
    lower_neighbors[1:, :] |= (max_y[1:, :] - max_y[:-1, :]) >= 2
    lower_neighbors[:-1, :] |= (max_y[:-1, :] - max_y[1:, :]) >= 2
    lower_neighbors[:, 1:] |= (max_y[:, 1:] - max_y[:, :-1]) >= 2
    lower_neighbors[:, :-1] |= (max_y[:, :-1] - max_y[:, 1:]) >= 2
    roof_edge = roof & (perimeter_3d | lower_neighbors[:, None, :])
    roles[roof_edge] = ROLE_ID["roof_edge"]

    wall = side & ~(foundation | roof | roof_edge)
    roles[wall] = ROLE_ID["wall"]

    base_footprint = occ[:, global_min_y : global_min_y + max(1, int(base_depth)), :].any(axis=1)
    supported_columns = dilate_2d(base_footprint, iterations=1)
    unsupported_column = footprint & ~supported_columns
    unsupported = roof_edge & unsupported_column[:, None, :] & (y > global_min_y + 1)
    unsupported |= no_block_below(occ) & surf & (y > global_min_y + 2) & ~wall
    roles[unsupported] = ROLE_ID["overhang"]

    column_height = np.where(max_y >= 0, max_y - min_y + 1, 0)
    footprint_neighbor_count = np.zeros_like(footprint, dtype=np.uint8)
    footprint_neighbor_count[1:, :] += footprint[:-1, :]
    footprint_neighbor_count[:-1, :] += footprint[1:, :]
    footprint_neighbor_count[:, 1:] += footprint[:, :-1]
    footprint_neighbor_count[:, :-1] += footprint[:, 1:]
    support_column = footprint & perimeter & (column_height >= int(support_min_height)) & (footprint_neighbor_count <= 2)
    support = occ & support_column[:, None, :] & (y <= np.maximum(min_y[:, None, :], 0) + np.maximum(column_height[:, None, :] // 2, 1))
    roles[support] = ROLE_ID["support"]

    footprint_corner = corner_2d(footprint)[:, None, :]
    vertical_corner = wall & footprint_corner
    roof_trim = roof_edge & perimeter_3d
    corner_surface = (vertical_corner | roof_trim) & ~(foundation | support | unsupported)
    roles[corner_surface] = ROLE_ID["trim_surface"]
    return roles


def role_metrics(roles: np.ndarray, dense: np.ndarray, sample_index: int) -> dict[str, float]:
    occ = dense != 0
    total = int(roles.size)
    occ_total = int(occ.sum())
    counts = np.bincount(roles.reshape(-1).astype(np.int64), minlength=len(ROLE_NAMES))
    row: dict[str, float] = {"sample_index": float(sample_index)}
    for idx, name in enumerate(ROLE_NAMES):
        count = int(counts[idx])
        row[f"role_{name}_voxels"] = float(count)
        row[f"role_{name}_ratio"] = float(count / max(1, total))
        if idx >= ROLE_ID["body_core"]:
            row[f"occupied_role_{name}_ratio"] = float(count / max(1, occ_total))
    occupied_roles = roles[occ]
    if occupied_roles.size:
        occupied_counts = np.bincount(occupied_roles.astype(np.int64), minlength=len(ROLE_NAMES))[ROLE_ID["body_core"] :]
        probs = occupied_counts[occupied_counts > 0].astype(np.float64) / max(1, int(occupied_roles.size))
        row["occupied_role_entropy"] = float(-(probs * np.log2(probs)).sum())
        row["occupied_role_unique"] = float((occupied_counts > 0).sum())
    else:
        row["occupied_role_entropy"] = 0.0
        row["occupied_role_unique"] = 0.0
    row["opening_air_to_damage_gap_ratio"] = float(
        counts[ROLE_ID["opening_air"]] / max(1, counts[ROLE_ID["damage_gap_air"]])
    )
    row["architectural_role_ratio"] = float(
        (counts[ROLE_ID["roof_edge"]] + counts[ROLE_ID["overhang"]] + counts[ROLE_ID["support"]] + counts[ROLE_ID["trim_surface"]])
        / max(1, occ_total)
    )
    row["wall_roof_balance"] = float(
        min(counts[ROLE_ID["wall"]], counts[ROLE_ID["roof"]] + counts[ROLE_ID["roof_edge"]])
        / max(1, max(counts[ROLE_ID["wall"]], counts[ROLE_ID["roof"]] + counts[ROLE_ID["roof_edge"]]))
    )
    return row


def render_role_sample(
    dense: np.ndarray,
    roles: np.ndarray,
    row: dict[str, Any],
    out_path: Path,
    panel: int,
) -> None:
    occ = dense != 0
    diagnostic_air = (roles == ROLE_ID["opening_air"]) | (roles == ROLE_ID["damage_gap_air"])
    visible = occ | diagnostic_air
    surf = surface_mask(visible)
    surf_coords = np.argwhere(surf).astype(np.int16, copy=False)
    all_coords = np.argwhere(visible).astype(np.int16, copy=False)
    surf_colors = ROLE_COLORS[roles[surf_coords[:, 0], surf_coords[:, 1], surf_coords[:, 2]]] if len(surf_coords) else np.zeros((0, 3), dtype=np.uint8)
    all_colors = ROLE_COLORS[roles[all_coords[:, 0], all_coords[:, 1], all_coords[:, 2]]] if len(all_coords) else np.zeros((0, 3), dtype=np.uint8)

    iso_w = int(panel * 1.34)
    iso_h = panel
    side_w = max(260, int(panel * 0.72))
    side_h = max(190, int((panel - 14) / 3))
    title_h = 78
    gutter = 14
    sheet = Image.new("RGB", (iso_w + side_w + gutter, title_h + panel), (235, 235, 231))
    draw = ImageDraw.Draw(sheet)
    title = (
        f"sample={int(float(row.get('sample_index', 0)))} | "
        f"wall={float(row.get('occupied_role_wall_ratio', 0.0)):.3f} | "
        f"roof={float(row.get('occupied_role_roof_ratio', 0.0)):.3f} | "
        f"edge/overhang/support/trim={float(row.get('architectural_role_ratio', 0.0)):.3f} | "
        f"damage_gap={int(float(row.get('role_damage_gap_air_voxels', 0.0)))}"
    )
    draw.text((12, 10), title[:190], fill=(28, 28, 28))
    draw.text((12, 32), "roles: cyan=opening, red=damage gap, gray=wall/core, brown=roof/trim, green=support", fill=(70, 70, 70))
    draw.text((12, 54), "visible diagnostic cells = occupied roles plus opening/damage air", fill=(70, 70, 70))

    iso = draw_solid_iso_panel(visible, surf_coords, surf_colors, (iso_w, iso_h))
    top = draw_projection_panel(all_coords, all_colors, (side_w, side_h), "top role map", (0, 2), 1, False, True)
    front = draw_projection_panel(all_coords, all_colors, (side_w, side_h), "front role map", (0, 1), 2, True, True)
    side = draw_projection_panel(all_coords, all_colors, (side_w, side_h), "side role map", (2, 1), 0, True, True)
    sheet.paste(iso, (0, title_h))
    x = iso_w + gutter
    sheet.paste(top, (x, title_h))
    sheet.paste(front, (x, title_h + side_h + 7))
    sheet.paste(side, (x, title_h + (side_h + 7) * 2))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def annotate_dense_batch(
    dense: np.ndarray,
    roof_depth: int,
    base_depth: int,
    support_min_height: int,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    roles = []
    rows = []
    for idx, row in enumerate(dense):
        role = annotate_roles(row, roof_depth=roof_depth, base_depth=base_depth, support_min_height=support_min_height)
        roles.append(role)
        rows.append(role_metrics(role, row, idx))
    return np.stack(roles, axis=0).astype(np.uint8, copy=False), rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Annotate generated voxel samples with coarse architectural role/scaffold labels.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--roof-depth", type=int, default=2)
    parser.add_argument("--base-depth", type=int, default=2)
    parser.add_argument("--support-min-height", type=int, default=6)
    parser.add_argument("--render-count", type=int, default=16)
    parser.add_argument("--panel", type=int, default=720)
    parser.add_argument("--thumb-width", type=int, default=1040)
    args = parser.parse_args(argv)

    dense = load_dense(args.samples_npz)
    roles, rows = annotate_dense_batch(
        dense,
        roof_depth=int(args.roof_depth),
        base_depth=int(args.base_depth),
        support_min_height=int(args.support_min_height),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "roles.npz", roles=roles)
    summary = {
        "source_samples_npz": str(args.samples_npz),
        "count": int(dense.shape[0]),
        "role_names": ROLE_NAMES,
        "role_ids": ROLE_ID,
        "roof_depth": int(args.roof_depth),
        "base_depth": int(args.base_depth),
        "support_min_height": int(args.support_min_height),
        "average": average_numeric(rows),
        "samples": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "role_names.json").write_text(json.dumps(ROLE_NAMES, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    image_paths: list[Path] = []
    for idx in range(min(int(args.render_count), int(dense.shape[0]))):
        path = args.output_dir / f"role_sample_{idx:03d}.png"
        render_role_sample(dense[idx], roles[idx], rows[idx], path, int(args.panel))
        image_paths.append(path)
    make_contact_sheet(image_paths, args.output_dir / "role_contact_sheet.png", thumb_width=int(args.thumb_width))
    print(json.dumps({"output_dir": str(args.output_dir), "count": int(dense.shape[0]), "average": summary["average"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
