from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .annotate_structure_roles import annotate_roles, role_metrics
from .evaluate_structure_quality import sample_quality_metrics
from .structure_metrics import average_numeric


def load_dense(path: Path) -> np.ndarray:
    arrays = np.load(path, allow_pickle=False)
    try:
        if "dense" not in arrays.files:
            raise ValueError(f"{path} does not contain dense samples")
        dense = arrays["dense"].astype(np.int16, copy=True)
    finally:
        arrays.close()
    if dense.ndim != 4:
        raise ValueError(f"expected dense samples with shape (N,D,H,W), got {dense.shape}")
    return dense


def load_summary(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def mode_material(values: np.ndarray, fallback: int = 1) -> int:
    values = values[values > 0]
    if values.size == 0:
        return int(fallback)
    return int(Counter(values.astype(np.int64).tolist()).most_common(1)[0][0])


def height_map(occ: np.ndarray) -> np.ndarray:
    footprint = occ.any(axis=1)
    if not bool(footprint.any()):
        return np.full((occ.shape[0], occ.shape[2]), -1, dtype=np.int16)
    last = occ.shape[1] - 1 - occ[:, ::-1, :].argmax(axis=1)
    return np.where(footprint, last, -1).astype(np.int16, copy=False)


def min_height_map(occ: np.ndarray) -> np.ndarray:
    footprint = occ.any(axis=1)
    if not bool(footprint.any()):
        return np.full((occ.shape[0], occ.shape[2]), -1, dtype=np.int16)
    first = occ.argmax(axis=1)
    return np.where(footprint, first, -1).astype(np.int16, copy=False)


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


def top_surface_values(dense: np.ndarray, occ: np.ndarray) -> np.ndarray:
    hm = height_map(occ)
    coords = np.argwhere(hm >= 0)
    if coords.size == 0:
        return dense[dense > 0]
    return np.asarray([dense[int(x), int(hm[int(x), int(z)]), int(z)] for x, z in coords], dtype=np.int16)


def deterministic_order(coords: list[tuple[int, int, int, int, int]], seed: int) -> list[tuple[int, int, int, int, int]]:
    return sorted(
        coords,
        key=lambda item: (
            ((item[0] * 73856093) ^ (item[2] * 19349663) ^ (item[1] * 83492791) ^ int(seed)) & 0xFFFFFFFF,
            item[0],
            item[1],
            item[2],
        ),
    )


def enhance_one(
    dense: np.ndarray,
    *,
    max_eave_ratio: float,
    max_supports: int,
    support_min_drop: int,
    add_fascia: bool,
    min_roof_y: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, float]]:
    original = np.asarray(dense, dtype=np.int16)
    out = original.copy()
    occ = out != 0
    if not bool(occ.any()):
        return out, {
            "added_voxels": 0.0,
            "added_eave_voxels": 0.0,
            "added_fascia_voxels": 0.0,
            "added_support_voxels": 0.0,
            "changed_occupancy_ratio": 0.0,
        }

    hm = height_map(occ)
    min_hm = min_height_map(occ)
    footprint = occ.any(axis=1)
    perimeter = perimeter_2d(footprint)
    roof_material = mode_material(top_surface_values(out, occ), mode_material(out[out > 0], 1))
    support_material = mode_material(out[out > 0], roof_material)

    coords = np.argwhere(occ)
    base_y = int(coords[:, 1].min())
    budget = max(0, int(round(float(max_eave_ratio) * int(occ.sum()))))
    eave_candidates: list[tuple[int, int, int, int, int]] = []
    for x, z in np.argwhere(perimeter):
        x_i, z_i = int(x), int(z)
        y_i = int(hm[x_i, z_i])
        if y_i < base_y + int(min_roof_y):
            continue
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, nz = x_i + dx, z_i + dz
            if not (0 <= nx < out.shape[0] and 0 <= nz < out.shape[2]):
                continue
            if footprint[nx, nz]:
                continue
            if out[nx, y_i, nz] == 0:
                eave_candidates.append((nx, y_i, nz, dx, dz))

    added_eave: list[tuple[int, int, int, int, int]] = []
    for nx, y_i, nz, dx, dz in deterministic_order(eave_candidates, seed):
        if len(added_eave) >= budget:
            break
        if out[nx, y_i, nz] != 0:
            continue
        out[nx, y_i, nz] = roof_material
        added_eave.append((nx, y_i, nz, dx, dz))

    added_fascia = 0
    if bool(add_fascia):
        for nx, y_i, nz, _dx, _dz in added_eave:
            fy = y_i - 1
            if fy > base_y + 1 and out[nx, fy, nz] == 0:
                out[nx, fy, nz] = roof_material
                added_fascia += 1

    support_candidates = []
    for nx, y_i, nz, dx, dz in added_eave:
        drop = int(y_i - base_y)
        if drop < int(support_min_drop):
            continue
        # Prefer corners and isolated overhang points.
        side_neighbors = 0
        current_occ = out != 0
        for ndx, ndz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            tx, tz = nx + ndx, nz + ndz
            if 0 <= tx < out.shape[0] and 0 <= tz < out.shape[2] and bool(current_occ[tx, y_i, tz]):
                side_neighbors += 1
        outward_score = 2 if side_neighbors <= 2 else 1
        support_candidates.append((outward_score, -drop, nx, y_i, nz))
    support_candidates.sort()
    added_support = 0
    used_columns: set[tuple[int, int]] = set()
    for _score, _drop, nx, y_i, nz in support_candidates:
        if len(used_columns) >= int(max_supports):
            break
        if (nx, nz) in used_columns:
            continue
        used_columns.add((nx, nz))
        for y in range(base_y, max(base_y, y_i)):
            if out[nx, y, nz] == 0:
                out[nx, y, nz] = support_material
                added_support += 1

    changed = (original != 0) != (out != 0)
    return out.astype(np.int16, copy=False), {
        "added_voxels": float(int((out != 0).sum()) - int((original != 0).sum())),
        "added_eave_voxels": float(len(added_eave)),
        "added_fascia_voxels": float(added_fascia),
        "added_support_voxels": float(added_support),
        "changed_occupancy_ratio": float(changed.sum() / max(1, int(original.size))),
    }


def summarize_rows(dense: np.ndarray, enhancement_rows: list[dict[str, float]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, sample in enumerate(dense):
        quality = sample_quality_metrics(sample, idx)
        roles = annotate_roles(sample)
        row = {**quality, **role_metrics(roles, sample, idx), **enhancement_rows[idx]}
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply conservative role-guided structural enhancements such as roof eaves and support posts.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", default="role_guided_eaves")
    parser.add_argument("--max-eave-ratio", type=float, default=0.018)
    parser.add_argument("--max-supports", type=int, default=4)
    parser.add_argument("--support-min-drop", type=int, default=8)
    parser.add_argument("--add-fascia", action="store_true")
    parser.add_argument("--min-roof-y", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    dense = load_dense(args.samples_npz)
    source_summary = load_summary(args.summary)
    enhanced = []
    enhancement_rows = []
    for idx, sample in enumerate(dense):
        row, metrics = enhance_one(
            sample,
            max_eave_ratio=float(args.max_eave_ratio),
            max_supports=int(args.max_supports),
            support_min_drop=int(args.support_min_drop),
            add_fascia=bool(args.add_fascia),
            min_roof_y=int(args.min_roof_y),
            seed=int(args.seed) + idx,
        )
        enhanced.append(row[None, ...])
        enhancement_rows.append(metrics)
    out_dense = np.concatenate(enhanced, axis=0).astype(np.int16, copy=False) if enhanced else np.zeros_like(dense)
    rows = summarize_rows(out_dense, enhancement_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "samples.npz", dense=out_dense)
    report = {
        "variant": str(args.variant),
        "source_samples_npz": str(args.samples_npz),
        "source_summary": str(args.summary) if args.summary else None,
        "source_average": source_summary.get("average") or source_summary.get("averages") if isinstance(source_summary, dict) else None,
        "count": int(out_dense.shape[0]),
        "enhancement": {
            "max_eave_ratio": float(args.max_eave_ratio),
            "max_supports": int(args.max_supports),
            "support_min_drop": int(args.support_min_drop),
            "add_fascia": bool(args.add_fascia),
            "min_roof_y": int(args.min_roof_y),
            "seed": int(args.seed),
        },
        "average": average_numeric(rows),
        "samples": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "count": int(out_dense.shape[0]), "average": report["average"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
