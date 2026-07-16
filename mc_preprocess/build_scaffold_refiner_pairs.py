from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from .annotate_structure_roles import ROLE_ID
from .evaluate_structure_quality import sample_quality_metrics
from .render_presentation_gallery import load_color_table, render_sample as render_presentation_sample
from .structure_metrics import average_numeric


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def resolve_count(row: dict[str, Any]) -> int:
    return int(row.get("count", row.get("patches", row.get("samples", 0))))


def role_metric(row: dict[str, Any], name: str, default: float = 0.0) -> float:
    value = row.get(name, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def load_role_metric_rows(role_dir: Path) -> list[dict[str, Any]]:
    manifest = role_dir / "role_metrics_manifest.jsonl"
    if manifest.exists():
        return [dict(row) for row in read_jsonl(manifest)]
    summary = role_dir / "summary.json"
    if summary.exists():
        data = json.loads(summary.read_text(encoding="utf-8"))
        rows = data.get("samples", []) if isinstance(data, dict) else []
        return [dict(row) for row in rows if isinstance(row, dict)]
    return []


def merge_source_metrics(rows: list[dict[str, Any]], samples_dir: Path) -> list[dict[str, Any]]:
    metrics_path = samples_dir / "metrics_manifest.jsonl"
    if not metrics_path.exists():
        return rows
    metrics_by_idx: dict[int, dict[str, Any]] = {}
    for metric_row in read_jsonl(metrics_path):
        idx = int(metric_row.get("sample_index", -1))
        if idx >= 0:
            metrics_by_idx[idx] = dict(metric_row)
    merged: list[dict[str, Any]] = []
    for row in rows:
        idx = int(row.get("sample_index", row.get("global_index", -1)))
        source = metrics_by_idx.get(idx, {})
        out = dict(source)
        out.update(row)
        for key, value in source.items():
            if key not in out:
                out[key] = value
        merged.append(out)
    return merged


def choose_indices(
    rows: list[dict[str, Any]],
    *,
    count: int,
    seed: int,
    styles: set[str],
    min_arch: float,
    min_nonbox: float,
    min_lcr: float,
    max_damage: float,
    max_fill: float,
    pool_multiplier: int = 4,
    style_balanced: bool = False,
) -> list[int]:
    scored: list[tuple[float, str, int]] = []
    for row in rows:
        style = str(row.get("style", ""))
        if styles and style not in styles:
            continue
        idx = int(row.get("sample_index", row.get("global_index", -1)))
        if idx < 0:
            continue
        if role_metric(row, "largest_component_ratio", 1.0) < float(min_lcr):
            continue
        if role_metric(row, "fill_ratio", 0.03) > float(max_fill):
            continue
        damage = max(
            role_metric(row, "accidental_hole_score"),
            role_metric(row, "facade_hole_ratio"),
            role_metric(row, "local_surface_gap_score"),
            role_metric(row, "broken_surface_score"),
            role_metric(row, "role_damage_gap_air_ratio"),
        )
        if damage > float(max_damage):
            continue
        arch = role_metric(row, "architectural_role_ratio")
        if arch < float(min_arch):
            continue
        has_nonbox = "non_box_score" in row
        nonbox = role_metric(row, "non_box_score")
        if not has_nonbox and float(min_nonbox) > 0.0:
            continue
        if has_nonbox and nonbox < float(min_nonbox):
            continue
        score = (
            3.5 * arch
            + 2.5 * nonbox
            + 1.4 * role_metric(row, "occupied_role_entropy")
            + 2.0 * role_metric(row, "occupied_role_overhang_ratio")
            + 1.5 * role_metric(row, "occupied_role_roof_edge_ratio")
            + 1.0 * role_metric(row, "occupied_role_trim_surface_ratio")
            + 0.7 * role_metric(row, "occupied_role_support_ratio")
            + 0.4 * role_metric(row, "wall_roof_balance")
        )
        scored.append((float(score), style, idx))
    rng = random.Random(int(seed))
    rng.shuffle(scored)
    pool_count = max(int(count), int(count) * max(1, int(pool_multiplier)))
    if not bool(style_balanced):
        scored.sort(key=lambda item: item[0], reverse=True)
        return [idx for _score, _style, idx in scored[:pool_count]]

    groups: dict[str, list[tuple[float, int]]] = {}
    for score, style, idx in scored:
        groups.setdefault(style, []).append((score, idx))
    for group in groups.values():
        group.sort(key=lambda item: item[0], reverse=True)
    style_order = sorted(groups)
    rng.shuffle(style_order)
    selected: list[int] = []
    while len(selected) < int(pool_count) and style_order:
        next_order: list[str] = []
        for style in style_order:
            group = groups.get(style, [])
            if group and len(selected) < int(pool_count):
                _score, idx = group.pop(0)
                selected.append(int(idx))
            if group:
                next_order.append(style)
        style_order = next_order
    return selected


def load_shard_maps(samples_dir: Path, role_dir: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    dense_rows = [dict(row) for row in read_jsonl(samples_dir / "shard_manifest.jsonl")]
    role_rows = [dict(row) for row in read_jsonl(role_dir / "shard_manifest.jsonl")]
    role_by_source = {str(row.get("source_shard")): row for row in role_rows}
    return dense_rows, role_by_source


def locate_index(dense_rows: list[dict[str, Any]], global_index: int) -> tuple[dict[str, Any], int]:
    idx = int(global_index)
    for row in dense_rows:
        start = int(row.get("start_index", 0))
        count = resolve_count(row)
        if start <= idx < start + count:
            return row, idx - start
    raise IndexError(f"global index {global_index} not found in shard manifest")


def mode_material(dense: np.ndarray, mask: np.ndarray) -> int:
    values = dense[mask]
    values = values[values > 0]
    if values.size == 0:
        return 1
    counts = np.bincount(values.astype(np.int64, copy=False))
    return int(counts.argmax())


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


def dilate_2d(mask: np.ndarray, iterations: int) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(iterations))):
        expanded = out.copy()
        expanded[1:, :] |= out[:-1, :]
        expanded[:-1, :] |= out[1:, :]
        expanded[:, 1:] |= out[:, :-1]
        expanded[:, :-1] |= out[:, 1:]
        out = expanded
    return out


def erode_2d(mask: np.ndarray, iterations: int) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(iterations))):
        if not bool(out.any()):
            return out
        eroded = out.copy()
        before = np.zeros_like(out, dtype=bool)
        after = np.zeros_like(out, dtype=bool)
        before[1:, :] = out[:-1, :]
        after[:-1, :] = out[1:, :]
        eroded &= before & after
        before = np.zeros_like(out, dtype=bool)
        after = np.zeros_like(out, dtype=bool)
        before[:, 1:] = out[:, :-1]
        after[:, :-1] = out[:, 1:]
        eroded &= before & after
        out = eroded
    return out


def perimeter_2d(mask: np.ndarray) -> np.ndarray:
    out = np.asarray(mask, dtype=bool)
    return out & ~erode_2d(out, 1)


def boxify_sample(
    dense: np.ndarray,
    roles: np.ndarray,
    *,
    roof_flatten_quantile: float,
    footprint_close_iters: int,
    strip_overhangs: bool,
    keep_openings: bool,
) -> np.ndarray:
    original = np.asarray(dense, dtype=np.int16)
    occ = original != 0
    if not bool(occ.any()):
        return original.copy()
    min_y, max_y = height_bounds(occ)
    if strip_overhangs:
        detail_roles = (
            (roles == int(ROLE_ID["overhang"]))
            | (roles == int(ROLE_ID["support"]))
            | (roles == int(ROLE_ID["trim_surface"]))
        )
        footprint_source = occ & ~detail_roles
        if not bool(footprint_source.any()):
            footprint_source = occ
        _src_min_y, src_max_y = height_bounds(footprint_source)
        footprint = src_max_y >= 0
    else:
        footprint = max_y >= 0
    smooth_fp = dilate_2d(footprint, int(footprint_close_iters))
    smooth_fp = erode_2d(smooth_fp, int(footprint_close_iters))
    if not bool(smooth_fp.any()):
        smooth_fp = footprint

    vals = max_y[footprint].astype(np.float32)
    flat_top = int(np.clip(round(float(np.quantile(vals, float(roof_flatten_quantile)))), 0, original.shape[1] - 1))
    base_y = int(np.min(min_y[footprint]))
    wall_material = mode_material(original, occ & (roles == int(ROLE_ID["wall"])))
    roof_material = mode_material(original, occ & ((roles == int(ROLE_ID["roof"])) | (roles == int(ROLE_ID["roof_edge"]))))
    if roof_material <= 0:
        roof_material = mode_material(original, occ)
    if wall_material <= 0:
        wall_material = mode_material(original, occ)

    y = np.arange(original.shape[1], dtype=np.int16)[None, :, None]
    max_y_smooth = np.full_like(max_y, -1)
    max_y_smooth[smooth_fp] = flat_top
    body = smooth_fp[:, None, :] & (y >= base_y) & (y <= max_y_smooth[:, None, :])
    out = np.zeros_like(original)
    out[body] = wall_material
    roof_layer = body & (y >= max(0, flat_top - 1))
    out[roof_layer] = roof_material

    if keep_openings:
        opening = roles == int(ROLE_ID["opening_air"])
        out[opening] = 0

    # Keep a thin foundation contact ring so the simplified input is connected
    # and not unrealistically floating.
    foundation = smooth_fp[:, None, :] & (y >= base_y) & (y <= min(flat_top, base_y + 1))
    out[foundation] = wall_material
    return out.astype(np.int16, copy=False)


def edit_distance_metrics(input_dense: np.ndarray, target_dense: np.ndarray) -> dict[str, float]:
    inp = input_dense != 0
    tgt = target_dense != 0
    add = tgt & ~inp
    remove = inp & ~tgt
    changed = np.logical_xor(inp, tgt)
    return {
        "pair_input_fill": float(inp.mean()),
        "pair_target_fill": float(tgt.mean()),
        "pair_add_ratio_of_target": float(add.sum() / max(1, int(tgt.sum()))),
        "pair_remove_ratio_of_input": float(remove.sum() / max(1, int(inp.sum()))),
        "pair_changed_ratio": float(changed.sum() / max(1, int(changed.size))),
    }


def source_target_quality(row: dict[str, Any], idx: int) -> dict[str, Any]:
    out: dict[str, Any] = {"sample_index": int(idx)}
    for key, value in row.items():
        if isinstance(value, (int, float)):
            out[key] = value
    return out


def passes_target_quality(target_quality: dict[str, Any], args: argparse.Namespace) -> bool:
    checks = (
        ("accidental_hole_score", float(args.max_target_accidental_hole)),
        ("facade_hole_ratio", float(args.max_target_facade_hole)),
        ("local_surface_gap_score", float(args.max_target_local_gap)),
        ("broken_surface_score", float(args.max_target_broken_surface)),
    )
    for key, threshold in checks:
        if key in target_quality and float(target_quality[key]) > threshold:
            return False
    return True


def load_sample_pair(
    samples_dir: Path,
    role_dir: Path,
    dense_rows: list[dict[str, Any]],
    role_by_source: dict[str, dict[str, Any]],
    global_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    dense_row, local_idx = locate_index(dense_rows, int(global_index))
    dense_shard = str(dense_row["shard"])
    role_row = role_by_source.get(dense_shard)
    if role_row is None:
        raise KeyError(f"missing role shard for {dense_shard}")
    dense_arrays = np.load(samples_dir / dense_shard, allow_pickle=False)
    role_arrays = np.load(role_dir / str(role_row["shard"]), allow_pickle=False)
    try:
        dense = dense_arrays["dense"][int(local_idx)].astype(np.int16, copy=True)
        roles = role_arrays["roles"][int(local_idx)].astype(np.uint8, copy=True)
    finally:
        dense_arrays.close()
        role_arrays.close()
    return dense, roles


def iter_sample_pairs(
    samples_dir: Path,
    role_dir: Path,
    dense_rows: list[dict[str, Any]],
    role_by_source: dict[str, dict[str, Any]],
    global_indices: list[int],
    *,
    group_by_shard: bool,
):
    jobs: list[tuple[int, dict[str, Any], int]] = []
    for global_index in global_indices:
        dense_row, local_idx = locate_index(dense_rows, int(global_index))
        jobs.append((int(global_index), dense_row, int(local_idx)))
    if group_by_shard:
        jobs.sort(key=lambda item: (str(item[1]["shard"]), item[2]))

    current_dense_shard: str | None = None
    current_role_shard: str | None = None
    dense_npz = None
    role_npz = None
    dense_data = None
    role_data = None
    try:
        for global_idx, dense_row, local_idx in jobs:
            dense_shard = str(dense_row["shard"])
            role_row = role_by_source.get(dense_shard)
            if role_row is None:
                raise KeyError(f"missing role shard for {dense_shard}")
            role_shard = str(role_row["shard"])
            if dense_shard != current_dense_shard:
                if dense_npz is not None:
                    dense_npz.close()
                dense_npz = np.load(samples_dir / dense_shard, allow_pickle=False)
                dense_data = dense_npz["dense"]
                current_dense_shard = dense_shard
            if role_shard != current_role_shard:
                if role_npz is not None:
                    role_npz.close()
                role_npz = np.load(role_dir / role_shard, allow_pickle=False)
                role_data = role_npz["roles"]
                current_role_shard = role_shard
            yield (
                int(global_idx),
                np.asarray(dense_data[int(local_idx)], dtype=np.int16).copy(),
                np.asarray(role_data[int(local_idx)], dtype=np.uint8).copy(),
            )
    finally:
        if dense_npz is not None:
            dense_npz.close()
        if role_npz is not None:
            role_npz.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build boxified-input to rich-target pairs for role/scaffold refiner training.")
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--role-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=8192)
    parser.add_argument("--styles", default="house,tower,castle,treehouse,floating,bridge")
    parser.add_argument("--min-arch", type=float, default=0.10)
    parser.add_argument("--min-nonbox", type=float, default=0.18)
    parser.add_argument("--min-lcr", type=float, default=0.995)
    parser.add_argument("--max-damage", type=float, default=0.010)
    parser.add_argument("--max-fill", type=float, default=0.070)
    parser.add_argument("--candidate-pool-multiplier", type=int, default=6)
    parser.add_argument("--style-balanced", action="store_true", help="Select candidate pool by round-robin over styles instead of pure global score.")
    parser.add_argument("--max-target-accidental-hole", type=float, default=0.004)
    parser.add_argument("--max-target-facade-hole", type=float, default=0.004)
    parser.add_argument("--max-target-local-gap", type=float, default=0.010)
    parser.add_argument("--max-target-broken-surface", type=float, default=0.010)
    parser.add_argument(
        "--trust-source-target-quality",
        action="store_true",
        help="Use merged source metrics_manifest/role_metrics values for target quality filtering instead of recomputing every candidate.",
    )
    parser.add_argument("--roof-flatten-quantile", type=float, default=0.72)
    parser.add_argument("--footprint-close-iters", type=int, default=1)
    parser.add_argument("--keep-openings", action="store_true")
    parser.add_argument("--keep-overhangs", action="store_true")
    parser.add_argument(
        "--input-quality-limit",
        type=int,
        default=0,
        help="Only run full quality metrics on the first N boxified inputs; 0 evaluates all selected inputs.",
    )
    parser.add_argument("--material-vocab", type=Path)
    parser.add_argument("--render-count", type=int, default=12)
    parser.add_argument("--panel", type=int, default=620)
    parser.add_argument("--thumb-width", type=int, default=1080)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    rows = load_role_metric_rows(args.role_dir)
    rows = merge_source_metrics(rows, args.samples_dir)
    styles = {item.strip() for item in str(args.styles).split(",") if item.strip()}
    selected_indices = choose_indices(
        rows,
        count=int(args.count),
        seed=int(args.seed),
        styles=styles,
        min_arch=float(args.min_arch),
        min_nonbox=float(args.min_nonbox),
        min_lcr=float(args.min_lcr),
        max_damage=float(args.max_damage),
        max_fill=float(args.max_fill),
        pool_multiplier=int(args.candidate_pool_multiplier),
        style_balanced=bool(args.style_balanced),
    )
    if not selected_indices:
        raise ValueError("no samples matched pair selection filters")
    dense_rows, role_by_source = load_shard_maps(args.samples_dir, args.role_dir)

    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    roles_out: list[np.ndarray] = []
    sample_rows: list[dict[str, Any]] = []
    metric_by_idx = {int(row.get("sample_index", row.get("global_index", -1))): row for row in rows}
    kept_indices: list[int] = []
    source_quality_pass_count = 0
    if bool(args.trust_source_target_quality):
        load_indices: list[int] = []
        for global_idx in selected_indices:
            src_metric = metric_by_idx.get(int(global_idx), {})
            if passes_target_quality(source_target_quality(src_metric, len(load_indices)), args):
                load_indices.append(int(global_idx))
                source_quality_pass_count += 1
            if len(load_indices) >= int(args.count):
                break
        if len(load_indices) < int(args.count):
            raise ValueError(
                f"only {len(load_indices)} source-metric candidates passed target quality filters; requested {int(args.count)}"
            )
    else:
        load_indices = selected_indices

    for global_idx, target, roles in iter_sample_pairs(
        args.samples_dir,
        args.role_dir,
        dense_rows,
        role_by_source,
        load_indices,
        group_by_shard=bool(args.trust_source_target_quality),
    ):
        src_metric = metric_by_idx.get(int(global_idx), {})
        if bool(args.trust_source_target_quality):
            target_quality = source_target_quality(src_metric, len(targets))
        else:
            target_quality = sample_quality_metrics(target, len(targets))
            if not passes_target_quality(target_quality, args):
                continue
        boxified = boxify_sample(
            target,
            roles,
            roof_flatten_quantile=float(args.roof_flatten_quantile),
            footprint_close_iters=int(args.footprint_close_iters),
            strip_overhangs=not bool(args.keep_overhangs),
            keep_openings=bool(args.keep_openings),
        )
        quality_limit = int(args.input_quality_limit)
        if quality_limit <= 0 or len(targets) < quality_limit:
            input_quality = sample_quality_metrics(boxified, len(targets))
        else:
            input_quality = {
                "sample_index": len(targets),
                "fill_ratio": float((boxified != 0).mean()),
            }
        row = {
            "sample_index": len(targets),
            "source_index": int(global_idx),
            **input_quality,
            **{f"target_{k}": v for k, v in target_quality.items() if isinstance(v, (int, float))},
            **edit_distance_metrics(boxified, target),
        }
        for key in (
            "style",
            "architectural_role_ratio",
            "occupied_role_entropy",
            "occupied_role_overhang_ratio",
            "occupied_role_roof_edge_ratio",
            "occupied_role_support_ratio",
            "occupied_role_trim_surface_ratio",
            "wall_roof_balance",
        ):
            if key in src_metric:
                row[f"target_{key}"] = src_metric[key]
        inputs.append(boxified[None, ...])
        targets.append(target[None, ...])
        roles_out.append(roles[None, ...])
        sample_rows.append(row)
        kept_indices.append(int(global_idx))
        if len(targets) >= int(args.count):
            break
    if len(targets) < int(args.count):
        raise ValueError(f"only {len(targets)} samples passed post-load target quality filters; requested {int(args.count)}")

    input_np = np.concatenate(inputs, axis=0).astype(np.int16, copy=False)
    target_np = np.concatenate(targets, axis=0).astype(np.int16, copy=False)
    role_np = np.concatenate(roles_out, axis=0).astype(np.uint8, copy=False)
    input_quality_evaluated_count = int(input_np.shape[0] if int(args.input_quality_limit) <= 0 else min(int(args.input_quality_limit), int(input_np.shape[0])))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "boxified_input.npz", dense=input_np)
    np.savez_compressed(args.output_dir / "target.npz", dense=target_np)
    np.savez_compressed(args.output_dir / "roles.npz", roles=role_np)
    report = {
        "count": int(input_np.shape[0]),
        "samples_dir": str(args.samples_dir),
        "role_dir": str(args.role_dir),
        "selected_indices": kept_indices,
        "candidate_pool_count": len(selected_indices),
        "source_quality_pass_count": int(source_quality_pass_count),
        "input_quality_evaluated_count": input_quality_evaluated_count,
        "selection": {
            "styles": sorted(styles),
            "min_arch": float(args.min_arch),
            "min_nonbox": float(args.min_nonbox),
            "min_lcr": float(args.min_lcr),
            "max_damage": float(args.max_damage),
            "max_fill": float(args.max_fill),
            "style_balanced": bool(args.style_balanced),
            "trust_source_target_quality": bool(args.trust_source_target_quality),
            "target_quality_filters": {
                "max_target_accidental_hole": float(args.max_target_accidental_hole),
                "max_target_facade_hole": float(args.max_target_facade_hole),
                "max_target_local_gap": float(args.max_target_local_gap),
                "max_target_broken_surface": float(args.max_target_broken_surface),
            },
        },
        "boxify": {
            "roof_flatten_quantile": float(args.roof_flatten_quantile),
            "footprint_close_iters": int(args.footprint_close_iters),
            "keep_openings": bool(args.keep_openings),
            "keep_overhangs": bool(args.keep_overhangs),
        },
        "average": average_numeric(sample_rows),
        "samples": sample_rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if int(args.render_count) > 0:
        colors, _info = load_color_table(None, None, args.material_vocab, 512, target_np, "1", "presentation")
        image_paths: list[Path] = []
        for idx in range(min(int(args.render_count), int(input_np.shape[0]))):
            in_path = args.output_dir / f"input_{idx:03d}.png"
            tgt_path = args.output_dir / f"target_{idx:03d}.png"
            render_presentation_sample(input_np[idx], sample_rows[idx], colors, in_path, int(args.panel), "hybrid", "solid", int(args.seed) + idx, 220_000, "full")
            render_presentation_sample(target_np[idx], sample_rows[idx], colors, tgt_path, int(args.panel), "hybrid", "solid", int(args.seed) + idx + 1000, 220_000, "full")
            image_paths.extend([in_path, tgt_path])
        from .preview_recon import make_contact_sheet

        make_contact_sheet(image_paths, args.output_dir / "pair_contact_sheet.png", thumb_width=int(args.thumb_width))
    print(json.dumps({"output_dir": str(args.output_dir), "count": int(input_np.shape[0]), "average": report["average"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
