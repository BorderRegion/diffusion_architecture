from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .evaluate_structure_quality import evaluate_set, sample_quality_metrics
from .preview_recon import make_contact_sheet
from .repair_generated_structures import fallback_material_colors, render_sample_light
from .structure_metrics import average_numeric


def load_dense(path: Path) -> np.ndarray:
    arrays = np.load(path, allow_pickle=False)
    try:
        dense = arrays["dense"].astype(np.int16, copy=True)
    finally:
        arrays.close()
    if dense.ndim != 4:
        raise ValueError(f"expected dense samples (N,D,H,W), got {dense.shape}")
    return dense


def load_summary(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_material_entries(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return sorted([dict(row) for row in data.get("entries", [])], key=lambda row: int(row.get("vocab_id", 0)))


def pick_id(entries: list[dict[str, Any]], terms: list[str], fallback: int, reject_terms: list[str] | None = None) -> int:
    scored: list[tuple[int, int]] = []
    reject = [term.lower() for term in (reject_terms or [])]
    for row in entries:
        text = (str(row.get("representative_state") or "") + " " + str(row.get("token") or "")).lower()
        if reject and any(term in text for term in reject):
            continue
        count = int(row.get("count", 0))
        for priority, term in enumerate(terms):
            if term in text:
                scored.append((priority * -10_000_000 + count, int(row.get("vocab_id", fallback))))
                break
    if not scored:
        return int(fallback)
    scored.sort(reverse=True)
    return int(scored[0][1])


def material_ids(entries: list[dict[str, Any]]) -> dict[str, int]:
    trim = pick_id(entries, ["spruce_fence", "oak_fence", "fence", "spruce_wood", "oak_wood", "log"], 2)
    door = pick_id(entries, ["wooden_door", "oak_door", "door"], -1, reject_terms=["upper", "hinge"])
    if door < 0 or door == trim:
        door = pick_id(entries, ["oak_wood_plank", "oak_planks", "planks"], trim, reject_terms=["dark_oak", "spruce"])
    return {
        "wall": pick_id(entries, ["stone_bricks", "stonebrick", "cobblestone", "stone"], 1),
        "roof": pick_id(entries, ["dark_oak_planks", "spruce_planks", "planks", "oak_wood_plank"], 2),
        "trim": trim,
        "glass": pick_id(entries, ["glass_pane", "glass"], 8),
        "door": door,
        "foundation": pick_id(entries, ["cobblestone", "stone_bricks", "stone"], 1),
    }


def mode_material(dense: np.ndarray) -> int:
    values = dense[dense > 0]
    if values.size == 0:
        return 1
    return int(Counter(values.astype(np.int64).tolist()).most_common(1)[0][0])


def height_map(occ: np.ndarray) -> np.ndarray:
    footprint = occ.any(axis=1)
    if not bool(footprint.any()):
        return np.zeros((occ.shape[0], occ.shape[2]), dtype=np.int16)
    reversed_has = occ[:, ::-1, :].argmax(axis=1)
    max_y = occ.shape[1] - 1 - reversed_has
    return np.where(footprint, max_y, -1).astype(np.int16, copy=False)


def surface_columns(occ: np.ndarray) -> np.ndarray:
    hm = height_map(occ)
    return np.argwhere(hm >= 0).astype(np.int16, copy=False)


def repaint_body_and_roof(dense: np.ndarray, ids: dict[str, int]) -> np.ndarray:
    out = dense.copy()
    occ = out != 0
    if not bool(occ.any()):
        return out
    fallback = mode_material(out)
    wall_id = int(ids.get("wall", fallback))
    roof_id = int(ids.get("roof", fallback))
    foundation_id = int(ids.get("foundation", wall_id))
    y_coords = np.argwhere(occ)[:, 1]
    lo_y = int(y_coords.min())
    hm = height_map(occ)
    for x, z in surface_columns(occ):
        top_y = int(hm[int(x), int(z)])
        if top_y >= 0:
            out[int(x), top_y, int(z)] = roof_id
            if top_y - 1 >= 0 and out[int(x), top_y - 1, int(z)] != 0:
                out[int(x), top_y - 1, int(z)] = roof_id
    out[occ & (np.indices(out.shape)[1] <= lo_y + 1)] = foundation_id
    body = out != 0
    top_surface = np.zeros_like(body, dtype=bool)
    for x, z in surface_columns(body):
        top_surface[int(x), int(hm[int(x), int(z)]), int(z)] = True
    out[body & ~top_surface & (np.indices(out.shape)[1] > lo_y + 1)] = wall_id
    return out


def exposed_face(occ: np.ndarray, x: int, y: int, z: int, dx: int, dz: int) -> bool:
    nx, nz = x + dx, z + dz
    return nx < 0 or nz < 0 or nx >= occ.shape[0] or nz >= occ.shape[2] or not bool(occ[nx, y, nz])


def add_facade_features(dense: np.ndarray, ids: dict[str, int], max_windows_per_face: int) -> np.ndarray:
    out = dense.copy()
    occ = out != 0
    if not bool(occ.any()):
        return out
    glass_id = int(ids["glass"])
    door_id = int(ids["door"])
    trim_id = int(ids["trim"])
    coords = np.argwhere(occ)
    min_y, max_y = int(coords[:, 1].min()), int(coords[:, 1].max())
    if max_y - min_y < 6:
        return out
    face_specs = [
        ("west", int(coords[:, 0].min()), -1, 0),
        ("east", int(coords[:, 0].max()), 1, 0),
        ("north", int(coords[:, 2].min()), 0, -1),
        ("south", int(coords[:, 2].max()), 0, 1),
    ]
    for name, plane, dx, dz in face_specs:
        if dx:
            columns = []
            for z in range(out.shape[2]):
                ys = [y for y in range(min_y + 2, max_y - 2) if out[plane, y, z] != 0 and exposed_face(occ, plane, y, z, dx, dz)]
                if len(ys) >= 3:
                    columns.append((z, ys))
            axis_values = [z for z, _ys in columns]
        else:
            columns = []
            for x in range(out.shape[0]):
                ys = [y for y in range(min_y + 2, max_y - 2) if out[x, y, plane] != 0 and exposed_face(occ, x, y, plane, dx, dz)]
                if len(ys) >= 3:
                    columns.append((x, ys))
            axis_values = [x for x, _ys in columns]
        if len(axis_values) < 4:
            continue
        lo, hi = min(axis_values), max(axis_values)
        slots = np.linspace(lo + 2, hi - 2, num=max(1, int(max_windows_per_face)), dtype=np.int16).tolist()
        for slot in slots:
            nearest = min(columns, key=lambda item: abs(int(item[0]) - int(slot)))
            axis, ys = int(nearest[0]), nearest[1]
            mid_y = int(np.median(ys))
            win_ys = [mid_y, min(max_y - 2, mid_y + 1)]
            for wy in win_ys:
                if dx:
                    if out[plane, wy, axis] != 0:
                        out[plane, wy, axis] = glass_id
                        for ty in (wy - 1, wy + 2):
                            if 0 <= ty < out.shape[1] and out[plane, ty, axis] != 0:
                                out[plane, ty, axis] = trim_id
                else:
                    if out[axis, wy, plane] != 0:
                        out[axis, wy, plane] = glass_id
                        for ty in (wy - 1, wy + 2):
                            if 0 <= ty < out.shape[1] and out[axis, ty, plane] != 0:
                                out[axis, ty, plane] = trim_id
        # Put one filled door on the broadest reachable facade. It is material-only, so it does not create a hole.
        if name in {"south", "east"} and columns:
            axis, ys = max(columns, key=lambda item: len(item[1]))
            for dy in range(0, min(4, max_y - min_y)):
                y = min_y + dy + 1
                if dx and out[plane, y, int(axis)] != 0:
                    out[plane, y, int(axis)] = door_id
                if dz and out[int(axis), y, plane] != 0:
                    out[int(axis), y, plane] = door_id
    return out


def add_roof_trim(dense: np.ndarray, ids: dict[str, int]) -> np.ndarray:
    out = dense.copy()
    occ = out != 0
    if not bool(occ.any()):
        return out
    roof_id = int(ids["roof"])
    trim_id = int(ids["trim"])
    hm = height_map(occ)
    for x, z in surface_columns(occ):
        y = int(hm[int(x), int(z)])
        edge = False
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, nz = int(x) + dx, int(z) + dz
            if nx < 0 or nz < 0 or nx >= occ.shape[0] or nz >= occ.shape[2] or hm[nx, nz] < y - 1:
                edge = True
                break
        out[int(x), y, int(z)] = trim_id if edge else roof_id
    return out


def stylize(dense: np.ndarray, ids: dict[str, int], max_windows_per_face: int) -> np.ndarray:
    out = repaint_body_and_roof(dense, ids)
    out = add_facade_features(out, ids, int(max_windows_per_face))
    out = add_roof_trim(out, ids)
    return out.astype(np.int16, copy=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply conservative Minecraft-style material details to generated buildings.")
    parser.add_argument("samples_npz", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--material-vocab", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-windows-per-face", type=int, default=3)
    parser.add_argument("--preview-count", type=int, default=12)
    parser.add_argument("--panel", type=int, default=360)
    parser.add_argument("--thumb-width", type=int, default=560)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    dense = load_dense(args.samples_npz)
    source_summary = load_summary(args.summary)
    entries = load_material_entries(args.material_vocab)
    ids = material_ids(entries)
    styled = np.stack([stylize(row, ids, int(args.max_windows_per_face)) for row in dense], axis=0).astype(np.int16, copy=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "samples.npz", dense=styled)
    rows = [sample_quality_metrics(row, idx) for idx, row in enumerate(styled)]
    report = {
        "source_samples_npz": str(args.samples_npz),
        "source_summary": str(args.summary) if args.summary else None,
        "source_average": source_summary.get("average") or source_summary.get("averages"),
        "material_vocab": str(args.material_vocab) if args.material_vocab else None,
        "material_ids": ids,
        "count": int(len(rows)),
        "average": average_numeric(rows),
        "samples": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    colors = fallback_material_colors(max(int(styled.max(initial=0)) + 1, 512))
    if entries:
        colors = np.zeros((max(512, max(int(row.get("vocab_id", 0)) for row in entries) + 1), 3), dtype=np.uint8)
        from .preview import color_for_state

        for row in entries:
            vid = int(row.get("vocab_id", 0))
            colors[vid] = color_for_state(str(row.get("representative_state") or row.get("token") or "minecraft:air"))
    image_paths: list[Path] = []
    for idx, row in enumerate(styled[: int(args.preview_count)]):
        path = args.output_dir / f"sample_{idx:03d}.png"
        render_sample_light(row, colors, report["samples"][idx], path, int(args.panel), 180_000, int(args.seed) + idx)
        image_paths.append(path)
    make_contact_sheet(image_paths, args.output_dir / "contact_sheet.png", thumb_width=int(args.thumb_width))
    evaluate_set("styled", args.output_dir / "samples.npz", args.output_dir / "summary.json", args.output_dir / "structure_quality", int(args.preview_count), 520, int(args.seed) + 10_000)
    print(json.dumps({"output_dir": str(args.output_dir), "material_ids": ids, "average": report["average"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
