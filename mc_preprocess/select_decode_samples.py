from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from .calibrate_decode_variants import (
    DEFAULT_WEIGHTS,
    check_constraints,
    metric_scale,
    parse_constraints,
    parse_target_specs,
    parse_weights,
    score_row,
)
from .evaluate_structure_quality import extra_structure_quality_metrics
from .mix_generated_samples import load_dense
from .repair_generated_structures import load_colors, make_contact_sheet, render_sample_light
from .structure_metrics import average_numeric, component_metrics, postprocess_occupancy_mask, structure_metrics


@dataclass(frozen=True)
class CandidateSpec:
    label: str
    group: str
    path: Path


@dataclass
class CandidateData:
    spec: CandidateSpec
    samples_path: Path
    rows: list[dict[str, Any]]
    source_indices: list[int]
    matrix: np.ndarray


def parse_candidate_specs(values: list[str]) -> list[CandidateSpec]:
    out: list[CandidateSpec] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"--candidate must be label=path, got {value!r}")
        label, path_text = value.split("=", 1)
        label = label.strip()
        if not label:
            raise ValueError(f"empty label in --candidate {value!r}")
        group = label.split("/", 1)[0]
        out.append(CandidateSpec(label=label, group=group, path=Path(path_text.strip())))
    return out


def parse_ranges(values: list[str]) -> dict[str, tuple[int, int]]:
    ranges: dict[str, tuple[int, int]] = {}
    for value in values:
        if "=" not in value or ":" not in value:
            raise ValueError(f"--count-range must be label_or_group=min:max, got {value!r}")
        key, text = value.split("=", 1)
        lo_text, hi_text = text.split(":", 1)
        lo = int(lo_text) if lo_text.strip() else 0
        hi = int(hi_text) if hi_text.strip() else 10**9
        if lo < 0 or hi < lo:
            raise ValueError(f"invalid --count-range {value!r}")
        ranges[key.strip()] = (lo, hi)
    return ranges


def count_range_for(candidate: CandidateData, ranges: dict[str, tuple[int, int]], total_count: int) -> tuple[int, int]:
    lo, hi = ranges.get(candidate.spec.label, ranges.get(candidate.spec.group, (1, total_count)))
    hi = min(int(hi), int(total_count), len(candidate.rows))
    lo = min(int(lo), hi)
    return lo, hi


def resolve_variant_paths(path: Path) -> tuple[Path, Path]:
    if path.name == "summary.json":
        return path, path.parent / "samples.npz"
    if path.name == "samples.npz":
        return path.parent / "summary.json", path
    if path.name == "summary_all.json":
        raise ValueError(f"{path} is an aggregate summary; pass a per-variant directory or summary.json")
    return path / "summary.json", path / "samples.npz"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def rows_from_dense(samples_path: Path) -> list[dict[str, Any]]:
    dense = load_dense(samples_path)
    rows = []
    for idx, row in enumerate(dense):
        mask = row != 0
        rows.append({"sample_index": idx, **component_metrics(mask), **structure_metrics(mask), **extra_structure_quality_metrics(row)})
    return rows


def sample_penalty(row: dict[str, Any], constraints: dict[str, tuple[float | None, float | None]]) -> float:
    total = 0.0
    for metric, (lo, hi) in constraints.items():
        if metric not in row:
            total += 1.0
            continue
        value = float(row[metric])
        if lo is not None and value < float(lo):
            total += (float(lo) - value) / metric_scale(metric, float(lo))
        if hi is not None and value > float(hi):
            total += (value - float(hi)) / metric_scale(metric, float(hi))
    return float(total)


def load_candidate(
    spec: CandidateSpec,
    metric_keys: list[str],
    sample_constraints: dict[str, tuple[float | None, float | None]],
    sample_penalty_constraints: dict[str, tuple[float | None, float | None]],
) -> CandidateData:
    summary_path, samples_path = resolve_variant_paths(spec.path)
    if not samples_path.exists():
        raise FileNotFoundError(samples_path)
    rows: list[dict[str, Any]]
    if summary_path.exists():
        data = load_json(summary_path)
        loaded = data.get("samples") if isinstance(data, dict) else None
        if isinstance(loaded, list) and loaded:
            rows = [dict(row) for row in loaded if isinstance(row, dict)]
        else:
            rows = rows_from_dense(samples_path)
    else:
        rows = rows_from_dense(samples_path)
    if not rows:
        raise ValueError(f"{spec.label} has no sample rows")
    dense_len = len(load_dense(samples_path))
    if len(rows) != dense_len:
        raise ValueError(f"{spec.label} summary rows ({len(rows)}) do not match dense samples ({dense_len})")
    missing = sorted({key for key in metric_keys if any(key not in row for row in rows)})
    if missing:
        recomputed = rows_from_dense(samples_path)
        merged_rows = []
        for loaded_row, recomputed_row in zip(rows, recomputed):
            merged = dict(loaded_row)
            for key, value in recomputed_row.items():
                if key not in merged:
                    merged[key] = value
            merged_rows.append(merged)
        rows = merged_rows
    if sample_penalty_constraints:
        for row in rows:
            row["sample_penalty"] = sample_penalty(row, sample_penalty_constraints)
    missing = sorted({key for key in metric_keys if any(key not in row for row in rows)})
    if missing:
        raise ValueError(f"{spec.label} is missing metrics: {missing}")
    source_indices = []
    for idx, row in enumerate(rows):
        source_idx = int(row.get("sample_index", idx))
        if source_idx < 0 or source_idx >= dense_len:
            raise ValueError(f"{spec.label} sample_index {source_idx} is out of bounds for {dense_len} samples")
        source_indices.append(source_idx)
    if sample_constraints:
        filtered_rows = []
        filtered_source_indices = []
        for row, source_idx in zip(rows, source_indices):
            ok, _ = check_constraints(row, sample_constraints)
            if ok:
                filtered_rows.append(row)
                filtered_source_indices.append(source_idx)
        rows = filtered_rows
        source_indices = filtered_source_indices
        if not rows:
            raise ValueError(f"{spec.label} has no rows after --sample-constraint filtering")
    matrix = np.asarray([[float(row[key]) for key in metric_keys] for row in rows], dtype=np.float64)
    return CandidateData(spec=spec, samples_path=samples_path, rows=rows, source_indices=source_indices, matrix=matrix)


def postprocess_dense(
    dense: np.ndarray,
    keep_components_count: int,
    min_component_voxels: int,
    min_component_ratio: float,
    fill_voids_voxels: int,
    close_iters: int,
) -> np.ndarray:
    mask = dense != 0
    processed = postprocess_occupancy_mask(
        mask,
        keep_components_count=keep_components_count,
        min_component_voxels=min_component_voxels,
        min_component_ratio=min_component_ratio,
        fill_voids_voxels=fill_voids_voxels,
        close_iters=close_iters,
    )
    if np.array_equal(processed, mask):
        return dense
    fill_value = int(np.bincount(dense[mask].astype(np.int64)).argmax()) if bool(mask.any()) else 1
    out = np.zeros_like(dense)
    out[processed] = fill_value
    kept = processed & mask
    out[kept] = dense[kept]
    return out


def parse_required_groups(text: str) -> set[str]:
    return {item.strip() for item in text.split(",") if item.strip()}


def valid_combo(combo: tuple[CandidateData, ...], required_groups: set[str]) -> bool:
    if not required_groups:
        return True
    groups = {candidate.spec.group for candidate in combo}
    return groups == required_groups


def allocations_for_combo(
    combo: tuple[CandidateData, ...],
    ranges: dict[str, tuple[int, int]],
    total_count: int,
) -> list[list[int]]:
    bounds = [count_range_for(candidate, ranges, total_count) for candidate in combo]
    out: list[list[int]] = []

    def rec(prefix: list[int], idx: int, remaining: int) -> None:
        if idx == len(bounds) - 1:
            lo, hi = bounds[idx]
            if lo <= remaining <= hi:
                out.append([*prefix, int(remaining)])
            return
        lo, hi = bounds[idx]
        for count in range(lo, hi + 1):
            if count > remaining:
                break
            rec([*prefix, count], idx + 1, remaining - count)

    rec([], 0, int(total_count))
    return out


def average_from_sum(metric_keys: list[str], total_sum: np.ndarray, total_count: int) -> dict[str, float]:
    values = total_sum / float(total_count)
    return {key: float(value) for key, value in zip(metric_keys, values)}


def penalized_score(
    avg: dict[str, float],
    target: dict[str, float],
    weights: dict[str, float],
    constraints: dict[str, tuple[float | None, float | None]],
) -> tuple[float, float, dict[str, Any]]:
    raw_score, _ = score_row(avg, target, weights)
    ok, failures = check_constraints(avg, constraints)
    if ok:
        return raw_score, raw_score, failures
    return 1e9 + raw_score, raw_score, failures


def selection_rank(
    avg: dict[str, float],
    primary_target: dict[str, float],
    primary_weights: dict[str, float],
    search_target: dict[str, float],
    search_weights: dict[str, float],
    constraints: dict[str, tuple[float | None, float | None]],
    primary_score_ceiling: float | None,
) -> dict[str, Any]:
    primary_penalized, primary_score, primary_failures = penalized_score(avg, primary_target, primary_weights, constraints)
    search_penalized, search_score, search_failures = penalized_score(avg, search_target, search_weights, constraints)
    failures = primary_failures or search_failures
    if primary_score_ceiling is None:
        rank = (search_penalized, search_score)
    elif failures:
        rank = (2.0, primary_penalized, search_penalized, primary_score, search_score)
    elif primary_score <= float(primary_score_ceiling):
        rank = (0.0, search_penalized, primary_score, search_score)
    else:
        rank = (1.0, primary_score - float(primary_score_ceiling), primary_score, search_penalized, search_score)
    return {
        "rank": tuple(float(value) for value in rank),
        "primary_penalized_score": float(primary_penalized),
        "primary_score": float(primary_score),
        "search_penalized_score": float(search_penalized),
        "search_score": float(search_score),
        "constraint_failures": failures,
    }


def rank_is_better(new_rank: tuple[float, ...], old_rank: tuple[float, ...], eps: float = 1e-12) -> bool:
    for new_value, old_value in zip(new_rank, old_rank):
        if new_value < old_value - eps:
            return True
        if new_value > old_value + eps:
            return False
    return False


def closest_indices(matrix: np.ndarray, count: int, target_vec: np.ndarray) -> list[int]:
    if count <= 0:
        return []
    order = np.argsort(np.linalg.norm(matrix - target_vec[None, :], axis=1))
    return sorted(int(idx) for idx in order[:count])


def metric_sorted_indices(matrix: np.ndarray, count: int, metric_idx: int, high: bool) -> list[int]:
    if count <= 0:
        return []
    order = np.argsort(matrix[:, metric_idx])
    if high:
        order = order[::-1]
    return sorted(int(idx) for idx in order[:count])


def high_hvoid_low_largest_indices(matrix: np.ndarray, count: int, metric_keys: list[str]) -> list[int]:
    if count <= 0:
        return []
    if "height_envelope_void_ratio" not in metric_keys or "largest_component_ratio" not in metric_keys:
        return []
    hvoid = matrix[:, metric_keys.index("height_envelope_void_ratio")]
    largest = matrix[:, metric_keys.index("largest_component_ratio")]
    hvoid_scale = max(float(np.std(hvoid)), 1e-6)
    largest_scale = max(float(np.std(largest)), 1e-6)
    rank = -(hvoid - float(np.mean(hvoid))) / hvoid_scale + (largest - float(np.mean(largest))) / largest_scale
    order = np.argsort(rank)
    return sorted(int(idx) for idx in order[:count])


def random_indices(rng: random.Random, size: int, count: int) -> list[int]:
    if count <= 0:
        return []
    return sorted(rng.sample(range(size), count))


def candidate_sum(combo: tuple[CandidateData, ...], selected: list[set[int]]) -> np.ndarray:
    total: np.ndarray | None = None
    for candidate, indices in zip(combo, selected):
        part = candidate.matrix[sorted(indices)].sum(axis=0) if indices else np.zeros(candidate.matrix.shape[1], dtype=np.float64)
        total = part if total is None else total + part
    if total is None:
        raise ValueError("empty candidate selection")
    return total


def improve_selection(
    combo: tuple[CandidateData, ...],
    counts: list[int],
    metric_keys: list[str],
    target: dict[str, float],
    weights: dict[str, float],
    primary_target: dict[str, float],
    primary_weights: dict[str, float],
    constraints: dict[str, tuple[float | None, float | None]],
    rng: random.Random,
    random_starts: int,
    max_passes: int,
    primary_score_ceiling: float | None,
) -> dict[str, Any]:
    target_vec = np.asarray([target.get(key, 0.0) for key in metric_keys], dtype=np.float64)
    starts: list[list[set[int]]] = []

    starts.append([set(range(count)) for count in counts])
    starts.append([set(closest_indices(candidate.matrix, count, target_vec)) for candidate, count in zip(combo, counts)])
    composite_start = [
        set(high_hvoid_low_largest_indices(candidate.matrix, count, metric_keys))
        for candidate, count in zip(combo, counts)
    ]
    if all(len(indices) == count for indices, count in zip(composite_start, counts)):
        starts.append(composite_start)
    for metric in target:
        if metric not in metric_keys:
            continue
        idx = metric_keys.index(metric)
        starts.append([set(metric_sorted_indices(candidate.matrix, count, idx, high=True)) for candidate, count in zip(combo, counts)])
        starts.append([set(metric_sorted_indices(candidate.matrix, count, idx, high=False)) for candidate, count in zip(combo, counts)])
    for _ in range(max(0, int(random_starts))):
        starts.append([set(random_indices(rng, len(candidate.rows), count)) for candidate, count in zip(combo, counts)])

    best: dict[str, Any] | None = None
    total_count = int(sum(counts))
    for start in starts:
        if any(len(indices) != count for indices, count in zip(start, counts)):
            continue
        selected = [set(indices) for indices in start]
        total_sum = candidate_sum(combo, selected)
        avg = average_from_sum(metric_keys, total_sum, total_count)
        current = selection_rank(
            avg,
            primary_target,
            primary_weights,
            target,
            weights,
            constraints,
            primary_score_ceiling,
        )

        improved = True
        passes = 0
        while improved and passes < int(max_passes):
            passes += 1
            improved = False
            for candidate_idx, candidate in enumerate(combo):
                chosen = selected[candidate_idx]
                if not chosen or len(chosen) == len(candidate.rows):
                    continue
                chosen_list = list(chosen)
                unchosen_list = [idx for idx in range(len(candidate.rows)) if idx not in chosen]
                rng.shuffle(chosen_list)
                rng.shuffle(unchosen_list)
                for old_idx in chosen_list:
                    for new_idx in unchosen_list:
                        trial_sum = total_sum - candidate.matrix[old_idx] + candidate.matrix[new_idx]
                        trial_avg = average_from_sum(metric_keys, trial_sum, total_count)
                        trial = selection_rank(
                            trial_avg,
                            primary_target,
                            primary_weights,
                            target,
                            weights,
                            constraints,
                            primary_score_ceiling,
                        )
                        if rank_is_better(trial["rank"], current["rank"]):
                            chosen.remove(old_idx)
                            chosen.add(new_idx)
                            total_sum = trial_sum
                            current = trial
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break

        avg = average_from_sum(metric_keys, total_sum, total_count)
        final = selection_rank(
            avg,
            primary_target,
            primary_weights,
            target,
            weights,
            constraints,
            primary_score_ceiling,
        )
        item = {
            "selection_rank": [float(value) for value in final["rank"]],
            "penalized_score": float(final["search_penalized_score"]),
            "score": float(final["search_score"]),
            "primary_penalized_score": float(final["primary_penalized_score"]),
            "primary_score": float(final["primary_score"]),
            "constraint_failures": final["constraint_failures"],
            "average": avg,
            "selection": [
                {
                    "label": candidate.spec.label,
                    "group": candidate.spec.group,
                    "samples_path": str(candidate.samples_path),
                    "available": len(candidate.rows),
                    "selected": len(indices),
                    "indices": sorted(int(candidate.source_indices[idx]) for idx in indices),
                    "selection_positions": sorted(int(idx) for idx in indices),
                }
                for candidate, indices in zip(combo, selected)
            ],
        }
        if best is None or rank_is_better(tuple(item["selection_rank"]), tuple(best["selection_rank"])):
            best = item
    if best is None:
        raise RuntimeError("no valid selection start was generated")
    return best


def select_best(
    candidates: list[CandidateData],
    combo_size: int,
    total_count: int,
    count_ranges: dict[str, tuple[int, int]],
    required_groups: set[str],
    metric_keys: list[str],
    target: dict[str, float],
    weights: dict[str, float],
    primary_target: dict[str, float],
    primary_weights: dict[str, float],
    constraints: dict[str, tuple[float | None, float | None]],
    seed: int,
    random_starts: int,
    max_passes: int,
    top_k: int,
    primary_score_ceiling: float | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rng = random.Random(int(seed))
    scored: list[dict[str, Any]] = []
    for combo in combinations(candidates, int(combo_size)):
        if not valid_combo(combo, required_groups):
            continue
        for counts in allocations_for_combo(combo, count_ranges, int(total_count)):
            item = improve_selection(
                combo,
                counts,
                metric_keys,
                target,
                weights,
                primary_target,
                primary_weights,
                constraints,
                rng,
                random_starts,
                max_passes,
                primary_score_ceiling,
            )
            item["combo"] = [candidate.spec.label for candidate in combo]
            item["counts"] = counts
            scored.append(item)
    if not scored:
        raise ValueError("no candidate combo/count allocation was feasible")
    scored.sort(key=lambda item: tuple(item["selection_rank"]))
    return scored[0], scored[: max(1, int(top_k))]


def materialize_selection(
    best: dict[str, Any],
    variant: str,
    output_dir: Path,
    preview_count: int,
    panel: int,
    thumb_width: int,
    max_points: int,
    seed: int,
    sample_penalty_constraints: dict[str, tuple[float | None, float | None]],
    factorized_dir: Path | None,
    post_keep_components: int,
    post_min_component_voxels: int,
    post_min_component_ratio: float,
    post_fill_voids: int,
    post_close_iters: int,
) -> dict[str, Any]:
    dense_parts = []
    manifest_rows = []
    rows = []
    for item in best["selection"]:
        samples_path = Path(str(item["samples_path"]))
        dense = load_dense(samples_path)
        indices = [int(idx) for idx in item["indices"]]
        dense_parts.append(dense[indices])
        manifest_rows.append(dict(item))
    if not dense_parts:
        raise ValueError("selection is empty")
    mixed = np.concatenate(dense_parts, axis=0)
    if (
        int(post_keep_components) > 0
        or int(post_min_component_voxels) > 0
        or float(post_min_component_ratio) > 0.0
        or int(post_fill_voids) > 0
        or int(post_close_iters) > 0
    ):
        mixed = np.stack(
            [
                postprocess_dense(
                    row,
                    int(post_keep_components),
                    int(post_min_component_voxels),
                    float(post_min_component_ratio),
                    int(post_fill_voids),
                    int(post_close_iters),
                )
                for row in mixed
            ],
            axis=0,
        )
    for idx, row in enumerate(mixed):
        mask = row != 0
        item = {
            "sample_index": idx,
            "material_unique": int(len(np.unique(row[mask]))) if bool(mask.any()) else 0,
            **component_metrics(mask),
            **structure_metrics(mask),
            **extra_structure_quality_metrics(row),
        }
        if sample_penalty_constraints:
            item["sample_penalty"] = sample_penalty(item, sample_penalty_constraints)
        rows.append(item)
    report = {"variant": variant, "count": len(rows), "average": average_numeric(rows), "samples": rows}

    out_dir = output_dir / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "samples.npz", dense=mixed)
    max_id = int(mixed.max()) if mixed.size else 0
    colors_table, vocab_entries = load_colors(factorized_dir, max_id)
    image_paths = []
    for idx, dense in enumerate(mixed[: int(preview_count)]):
        out_path = out_dir / f"sample_{idx:03d}.png"
        render_sample_light(dense, colors_table, report["samples"][idx], out_path, panel, max_points, seed + idx)
        image_paths.append(out_path)
    make_contact_sheet(image_paths, out_dir / "contact_sheet.png", thumb_width=thumb_width)
    postprocess = {
        "keep_components": int(post_keep_components),
        "min_component_voxels": int(post_min_component_voxels),
        "min_component_ratio": float(post_min_component_ratio),
        "fill_voids": int(post_fill_voids),
        "close_iters": int(post_close_iters),
    }
    return {"mix_manifest": manifest_rows, "postprocess": postprocess, "vocab_entries": vocab_entries, **report}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select a no-repeat sample-level mixture of decoded variants.")
    parser.add_argument("--candidate", action="append", default=[], help="Candidate as group/label=/path/to/variant_dir; may be repeated.")
    parser.add_argument("--required-groups", default="", help="Comma-separated candidate groups required in each combo.")
    parser.add_argument("--combo-size", type=int, default=2)
    parser.add_argument("--total-count", type=int, required=True)
    parser.add_argument("--count-range", action="append", default=[], help="Allowed selected count as label_or_group=min:max; may be repeated.")
    parser.add_argument("--target", action="append", default=[], help="Target metric as key=value; may be repeated.")
    parser.add_argument("--weights", default="", help="Optional metric weights as key=value,key=value.")
    parser.add_argument("--constraint", action="append", default=[], help="Hard constraint as metric=min:max, metric=>=x, or metric=<=x.")
    parser.add_argument("--sample-constraint", action="append", default=[], help="Per-sample hard constraint before selection; same syntax as --constraint.")
    parser.add_argument("--sample-penalty-constraint", action="append", default=[], help="Per-sample soft penalty constraint for search; same syntax as --constraint.")
    parser.add_argument("--sample-penalty-weight", type=float, default=0.0, help="Weight for average sample_penalty during search.")
    parser.add_argument(
        "--primary-score-ceiling",
        type=float,
        default=None,
        help="Optional ceiling for the original target/weights score; when set, optimize the search objective only inside this ceiling.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", default="selected")
    parser.add_argument("--factorized-dir", type=Path, help="Optional factorized dataset dir for material-vocab rendering.")
    parser.add_argument("--post-keep-components", type=int, default=0, help="Keep at most this many largest occupancy components in the saved output; 0 disables.")
    parser.add_argument("--post-min-component-voxels", type=int, default=0, help="Drop selected output components smaller than this many voxels.")
    parser.add_argument("--post-min-component-ratio", type=float, default=0.0, help="Drop selected output components below this occupancy fraction.")
    parser.add_argument("--post-fill-voids", type=int, default=0, help="Fill enclosed height-envelope void components up to this size in the saved output.")
    parser.add_argument("--post-close-iters", type=int, default=0, help="Apply conservative axis closing iterations inside the height envelope.")
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--random-starts", type=int, default=32)
    parser.add_argument("--max-passes", type=int, default=128)
    parser.add_argument("--preview-count", type=int, default=16)
    parser.add_argument("--panel", type=int, default=220)
    parser.add_argument("--thumb-width", type=int, default=360)
    parser.add_argument("--max-points", type=int, default=120_000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    target = parse_target_specs(args.target)
    if not target:
        raise ValueError("at least one --target is required")
    weights = parse_weights(args.weights)
    constraints = parse_constraints(args.constraint)
    sample_constraints = parse_constraints(args.sample_constraint)
    sample_penalty_constraints = parse_constraints(args.sample_penalty_constraint)
    search_target = dict(target)
    search_weights = dict(weights)
    if sample_penalty_constraints and float(args.sample_penalty_weight) > 0.0:
        search_target["sample_penalty"] = 0.0
        search_weights["sample_penalty"] = float(args.sample_penalty_weight)
    metric_keys = sorted(set(search_target) | set(search_weights) | set(constraints) | set(sample_constraints) | set(sample_penalty_constraints))
    specs = parse_candidate_specs(args.candidate)
    if len(specs) < int(args.combo_size):
        raise ValueError("--candidate count must be >= --combo-size")
    candidates = [load_candidate(spec, metric_keys, sample_constraints, sample_penalty_constraints) for spec in specs]
    best, top = select_best(
        candidates=candidates,
        combo_size=int(args.combo_size),
        total_count=int(args.total_count),
        count_ranges=parse_ranges(args.count_range),
        required_groups=parse_required_groups(args.required_groups),
        metric_keys=metric_keys,
        target=search_target,
        weights=search_weights,
        primary_target=target,
        primary_weights=weights,
        constraints=constraints,
        seed=int(args.seed),
        random_starts=int(args.random_starts),
        max_passes=int(args.max_passes),
        top_k=int(args.top_k),
        primary_score_ceiling=args.primary_score_ceiling,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    materialized = materialize_selection(
        best,
        args.variant,
        args.output_dir,
        int(args.preview_count),
        int(args.panel),
        int(args.thumb_width),
        int(args.max_points),
        int(args.seed),
        sample_penalty_constraints,
        args.factorized_dir,
        int(args.post_keep_components),
        int(args.post_min_component_voxels),
        float(args.post_min_component_ratio),
        int(args.post_fill_voids),
        int(args.post_close_iters),
    )
    score, score_parts = score_row(materialized["average"], target, weights)
    objective_score, objective_score_parts = score_row(materialized["average"], search_target, search_weights)
    ok, failures = check_constraints(materialized["average"], constraints)
    payload = {
        "variant": args.variant,
        "target": target,
        "weights": weights,
        "search_target": search_target,
        "search_weights": search_weights,
        "constraints": {key: {"min": lo, "max": hi} for key, (lo, hi) in constraints.items()},
        "sample_constraints": {key: {"min": lo, "max": hi} for key, (lo, hi) in sample_constraints.items()},
        "sample_penalty_constraints": {key: {"min": lo, "max": hi} for key, (lo, hi) in sample_penalty_constraints.items()},
        "primary_score_ceiling": args.primary_score_ceiling,
        "score": float(score),
        "score_parts": score_parts,
        "objective_score": float(objective_score),
        "objective_score_parts": objective_score_parts,
        "constraint_failures": failures,
        "selection_search": best,
        **materialized,
    }
    out_dir = args.output_dir / args.variant
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary_row = {
        "variant": args.variant,
        **materialized["average"],
        "score": float(score),
        "objective_score": float(objective_score),
        "constraints_ok": bool(ok),
    }
    (args.output_dir / "summary_all.json").write_text(json.dumps([summary_row], ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / "selection_manifest.json").write_text(json.dumps(materialized["mix_manifest"], ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = {
        "best": best,
        "top": top,
        "target": target,
        "weights": weights,
        "search_target": search_target,
        "search_weights": search_weights,
        "constraints": payload["constraints"],
        "sample_constraints": payload["sample_constraints"],
        "sample_penalty_constraints": payload["sample_penalty_constraints"],
        "summary": summary_row,
        "primary_score_ceiling": args.primary_score_ceiling,
    }
    (args.output_dir / "selection_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "summary": summary_row, "selection": materialized["mix_manifest"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
