from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from .preview_recon import make_contact_sheet
from .sample_factorized_pipeline import render_sample
from .structure_metrics import average_numeric, component_metrics, height_envelope, structure_metrics


def load_masks(samples_npz: Path) -> list[np.ndarray]:
    arrays = np.load(samples_npz, allow_pickle=False)
    try:
        if "dense" not in arrays.files:
            raise ValueError(f"{samples_npz} does not contain dense samples")
        dense = arrays["dense"]
    finally:
        arrays.close()
    if dense.ndim != 4:
        raise ValueError(f"expected dense samples with shape (N,D,H,W), got {dense.shape}")
    return [row != 0 for row in dense]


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


def keep_large_components(mask: np.ndarray, min_voxels: int = 0, min_ratio: float = 0.0, max_components: int = 0) -> np.ndarray:
    comps = sorted(connected_components(mask), key=lambda item: int(item.shape[0]), reverse=True)
    if not comps:
        return np.zeros_like(mask, dtype=bool)
    total = int(np.asarray(mask, dtype=bool).sum())
    kept: list[np.ndarray] = []
    for idx, comp in enumerate(comps):
        size = int(comp.shape[0])
        if max_components and idx >= int(max_components):
            break
        if min_voxels and size < int(min_voxels):
            continue
        if min_ratio and float(size) / float(max(1, total)) < float(min_ratio):
            continue
        kept.append(comp)
    out = np.zeros_like(mask, dtype=bool)
    for comp in kept:
        out[comp[:, 0], comp[:, 1], comp[:, 2]] = True
    return out


def fill_small_envelope_voids(mask: np.ndarray, max_voxels: int) -> np.ndarray:
    occ = np.asarray(mask, dtype=bool)
    if int(max_voxels) <= 0:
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


def apply_variant(mask: np.ndarray, variant: str) -> np.ndarray:
    if variant == "identity":
        return np.asarray(mask, dtype=bool).copy()
    if variant == "keep_largest":
        return keep_large_components(mask, max_components=1)
    if variant.startswith("keep_min_voxels_"):
        return keep_large_components(mask, min_voxels=int(variant.rsplit("_", 1)[1]))
    if variant.startswith("keep_min_ratio_"):
        ratio_text = variant.rsplit("_", 1)[1]
        return keep_large_components(mask, min_ratio=float(ratio_text) / 1000.0)
    if variant.startswith("fill_voids_"):
        return fill_small_envelope_voids(mask, int(variant.rsplit("_", 1)[1]))
    if variant.startswith("xclose_"):
        out = np.asarray(mask, dtype=bool).copy()
        for _ in range(int(variant.rsplit("_", 1)[1])):
            for axis in range(3):
                out = close_axis_once(out, axis)
        return out
    raise ValueError(f"unknown postprocess variant: {variant!r}")


def summarize_variant(name: str, masks: list[np.ndarray]) -> dict[str, Any]:
    rows = []
    for idx, mask in enumerate(masks):
        rows.append({"sample_index": idx, **component_metrics(mask), **structure_metrics(mask)})
    return {"variant": name, "count": len(rows), "average": average_numeric(rows), "samples": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate simple postprocesses for generated occupancy structure.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--variants",
        default="identity,keep_largest,keep_min_voxels_64,keep_min_voxels_256,keep_min_ratio_5,fill_voids_32,fill_voids_128,xclose_1",
    )
    parser.add_argument("--preview-count", type=int, default=16)
    parser.add_argument("--panel", type=int, default=220)
    parser.add_argument("--thumb-width", type=int, default=360)
    parser.add_argument("--max-points", type=int, default=120_000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    variants = [item.strip() for item in str(args.variants).split(",") if item.strip()]
    masks = load_masks(args.samples_npz)
    colors_table = np.asarray([(255, 255, 255), (94, 92, 87)], dtype=np.uint8)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for variant in variants:
        out_dir = args.output_dir / variant
        out_dir.mkdir(parents=True, exist_ok=True)
        processed = [apply_variant(mask, variant) for mask in masks]
        report = summarize_variant(variant, processed)
        image_paths = []
        for idx, mask in enumerate(processed[: int(args.preview_count)]):
            dense = np.zeros(mask.shape, dtype=np.int16)
            dense[mask] = 1
            row = report["samples"][idx]
            out_path = out_dir / f"sample_{idx:03d}.png"
            render_sample(dense, colors_table, row, out_path, args.panel, args.max_points, args.seed + idx)
            image_paths.append(out_path)
        make_contact_sheet(image_paths, out_dir / "contact_sheet.png", thumb_width=args.thumb_width)
        (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summaries.append({"variant": variant, **report["average"]})
    (args.output_dir / "summary_all.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "variants": summaries}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
