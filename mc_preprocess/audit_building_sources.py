from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

import numpy as np

from .quality import state_is_liquid, state_name_contains_any


AUDIT_VERSION = "building_source_audit_v5"


BUILDING_TEXT = re.compile(
    r"\b("
    r"house|home|building|castle|tower|temple|base|spawn|shop|store|mansion|villa|hut|"
    r"cottage|cabin|fort|fortress|palace|church|cathedral|chapel|"
    r"bridge|apartment|skyscraper|hotel|tavern|barn|stable|lodge|hall|library|bank|"
    r"station|depot|warehouse|factory|farmhouse|townhouse|office|restaurant|inn|"
    r"longhouse|townhall|town hall|pagoda|shrine|monastery|keep|watchtower|gatehouse"
    r")\b",
    re.I,
)

NEGATIVE_TEXT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("text_pixel_art", re.compile(r"\b(pixel|map art|mapart|sprite|logo)\b", re.I)),
    ("text_sculpture", re.compile(r"\b(statue|sculpture|dragon|robot|organic|3d art|art map|bust)\b", re.I)),
    (
        "text_vehicle",
        re.compile(
            r"\b(ship|boat|yacht|submarine|uss|battleship|destroyer|airship|train|railroad|railway|"
            r"crossing|aircraft|airplane|plane|car|truck|tank|spaceship|rocket|starfighter|fighter|"
            r"helicopter|copter|harvester|combine|tractor|zeppelin|blimp|maglev|bus|tram|locomotive|"
            r"crane|dockside crane|forklift|bulldozer|excavator|vehicle|airbus|boeing|jet|a320|a321|"
            r"747|737|shuttle|superfortress|air military|bomber|airliner|biplane|seaplane|"
            r"speedboat|sailboat|galleon|corvette|tanker|cruise ship|subway)\b",
            re.I,
        ),
    ),
    (
        "text_nonbuilding_object",
        re.compile(
            r"\b(computer|desktop|monitor|keyboard|toilet|toilets|pillar schematic|lamp|weapon|sword|"
            r"gun|rifle|cannon|launcher|hot head|statue|head map|drill|digger|miner machine|"
            r"obelisk|monument|obelus|fountain|wheel|turbine)\b",
            re.I,
        ),
    ),
    ("text_gameplay_map", re.compile(r"\b(skywars|spleef|parkour|pvp map|pvp arena|battle arena)\b", re.I)),
    ("text_nature", re.compile(r"\b(tree|terrain|island|cave|mountain|landscape|nature|forest|garden|organic)\b", re.I)),
    ("text_water_object", re.compile(r"\b(ocean|underwater|water structure|aquarium|fish|reef)\b", re.I)),
    ("text_redstone_machine", re.compile(r"\b(redstone|command|piston|observer|flying machine|machine|calculator)\b", re.I)),
)

HARD_LABELS = {"pixel_art", "flat_art_or_map"}
SOFT_NEGATIVE_LABELS = {"natural", "tree_or_vegetation", "sculpture"}


CATEGORY_WORDS: dict[str, tuple[str, ...]] = {
    "building_detail": (
        "stairs",
        "slab",
        "door",
        "trapdoor",
        "glass",
        "pane",
        "fence",
        "wall",
        "gate",
        "lantern",
        "torch",
        "ladder",
        "sign",
        "bed",
        "chest",
        "barrel",
        "furnace",
        "carpet",
        "hut",
        "colony",
    ),
    "structural": (
        "planks",
        "brick",
        "stone",
        "cobblestone",
        "deepslate",
        "andesite",
        "diorite",
        "granite",
        "basalt",
        "blackstone",
        "quartz",
        "concrete",
        "terracotta",
        "sandstone",
        "wood",
        "log",
        "stem",
        "hyphae",
        "prismarine",
        "purpur",
        "tile",
        "wool",
        "clay",
        "copper",
        "iron",
    ),
    "terrain": (
        "grass_block",
        "dirt",
        "podzol",
        "mycelium",
        "mud",
        "gravel",
        "sand",
        "snow",
        "ice",
        "netherrack",
        "end_stone",
        "soul_sand",
    ),
    "vegetation": (
        "leaves",
        "vine",
        "moss",
        "grass",
        "fern",
        "sapling",
        "flower",
        "mushroom",
        "azalea",
        "kelp",
        "seagrass",
    ),
    "tree_wood": ("log", "stem", "hyphae"),
    "liquid": ("water", "lava"),
    "redstone": (
        "redstone",
        "command_block",
        "repeater",
        "comparator",
        "piston",
        "observer",
        "hopper",
        "dropper",
        "dispenser",
    ),
    "rail": ("rail", "minecart"),
}


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def json_dumps(row: Dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def text_blob(row: Dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("title", "subtitle", "description", "user"):
        value = row.get(key)
        if isinstance(value, str):
            parts.append(value)
    tags = row.get("tags")
    if isinstance(tags, list):
        parts.extend(str(x) for x in tags)
    elif isinstance(tags, str):
        parts.append(tags)
    return "\n".join(parts)


def text_flags(row: Dict[str, Any]) -> list[str]:
    text = text_blob(row)
    flags = []
    if BUILDING_TEXT.search(text):
        flags.append("text_building")
    for name, pattern in NEGATIVE_TEXT_RULES:
        if pattern.search(text):
            flags.append(name)
    return sorted(set(flags))


def contains_any(state: str, words: Sequence[str]) -> bool:
    return state_name_contains_any(state, words)


def material_ratios(palette: Sequence[str], block_ids: np.ndarray) -> dict[str, float]:
    counts = {key: 0 for key in CATEGORY_WORDS}
    if len(block_ids) == 0:
        return {key: 0.0 for key in CATEGORY_WORDS}
    ids, nums = np.unique(block_ids, return_counts=True)
    for idx, num in zip(ids.tolist(), nums.tolist()):
        if idx < 0 or idx >= len(palette):
            continue
        state = palette[idx]
        for key, words in CATEGORY_WORDS.items():
            if key == "liquid":
                matched = state_is_liquid(state)
            else:
                matched = contains_any(state, words)
            if matched:
                counts[key] += int(num)
    denom = float(len(block_ids))
    return {key: value / denom for key, value in counts.items()}


def axis_slice_ratio(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    unique, counts = np.unique(values, return_counts=True)
    _ = unique
    return float(int(counts.max()) / float(len(values)))


def geometry_metrics(coords: np.ndarray, shape: Sequence[int], patch_size: int) -> dict[str, Any]:
    if len(coords) == 0:
        return {
            "bbox_min": [0, 0, 0],
            "bbox_max": [0, 0, 0],
            "bbox_shape": [0, 0, 0],
            "bbox_volume": 0,
            "bbox_fill_ratio": 0.0,
            "whole_patch_fill_ratio": 0.0,
            "max_axis_slice_ratio": 0.0,
            "max_y_layer_ratio": 0.0,
            "bottom_layer_ratio": 0.0,
            "bottom_3_layer_ratio": 0.0,
            "fits_patch_size": False,
            "horizontal_max": 0,
            "horizontal_min": 0,
            "height": 0,
            "thin_axis_count": 3,
            "aspect_ratio": 0.0,
        }
    mins = coords.min(axis=0).astype(np.int32)
    maxs = coords.max(axis=0).astype(np.int32)
    dims = (maxs - mins + 1).astype(np.int32)
    bbox_volume = int(np.prod(dims.astype(np.int64)))
    bbox_fill = float(len(coords) / float(max(1, bbox_volume)))
    y = coords[:, 1]
    bottom = int(mins[1])
    x_ratio = axis_slice_ratio(coords[:, 0])
    y_ratio = axis_slice_ratio(coords[:, 1])
    z_ratio = axis_slice_ratio(coords[:, 2])
    bottom_layer_ratio = float(np.count_nonzero(y == bottom) / float(len(coords)))
    bottom_3_layer_ratio = float(np.count_nonzero((y >= bottom) & (y <= bottom + 2)) / float(len(coords)))
    sorted_dims = sorted(int(v) for v in dims.tolist())
    return {
        "bbox_min": mins.astype(int).tolist(),
        "bbox_max": maxs.astype(int).tolist(),
        "bbox_shape": dims.astype(int).tolist(),
        "bbox_volume": bbox_volume,
        "bbox_fill_ratio": bbox_fill,
        "whole_patch_fill_ratio": float(len(coords) / float(patch_size**3)),
        "max_axis_slice_ratio": float(max(x_ratio, y_ratio, z_ratio)),
        "max_y_layer_ratio": float(y_ratio),
        "bottom_layer_ratio": bottom_layer_ratio,
        "bottom_3_layer_ratio": bottom_3_layer_ratio,
        "fits_patch_size": bool(np.all(dims <= int(patch_size))),
        "horizontal_max": int(max(dims[0], dims[2])),
        "horizontal_min": int(min(dims[0], dims[2])),
        "height": int(dims[1]),
        "thin_axis_count": int(sum(1 for value in dims.tolist() if int(value) <= 2)),
        "aspect_ratio": float(sorted_dims[-1] / float(max(1, sorted_dims[0]))),
    }


def clamp_score(value: float) -> float:
    return float(max(0.0, min(100.0, value)))


def score_source(
    row: Dict[str, Any],
    ratios: dict[str, float],
    geom: dict[str, Any],
    flags: Sequence[str],
    args: argparse.Namespace,
) -> tuple[float, list[str], list[str]]:
    labels = set(row.get("labels", []))
    flag_set = set(flags)
    reasons: list[str] = []
    warnings: list[str] = []

    non_air = int(row.get("non_air", 0))
    max_component = row.get("max_component_ratio")
    component = float(max_component) if isinstance(max_component, (float, int)) else 1.0
    bbox_shape = [int(v) for v in geom["bbox_shape"]]
    height = int(geom["height"])
    horizontal_max = int(geom["horizontal_max"])
    horizontal_min = int(geom["horizontal_min"])

    score = 35.0
    if "text_building" in flag_set:
        score += 18.0
    elif "building" in labels:
        score += 8.0
    else:
        reasons.append("no_building_text_or_label")
        score -= 12.0

    score += min(14.0, ratios["building_detail"] * 220.0)
    score += min(16.0, ratios["structural"] * 28.0)
    if height >= args.min_height and horizontal_max >= args.min_horizontal_dim and horizontal_min >= args.min_horizontal_thickness:
        score += 10.0
    else:
        reasons.append("weak_3d_building_geometry")
        score -= 12.0
    if component >= args.min_component_ratio:
        score += min(8.0, component * 8.0)
    else:
        reasons.append("fragmented")
        score -= 18.0

    negative_text = [flag for flag in flag_set if flag.startswith("text_") and flag != "text_building"]
    if negative_text:
        warnings.extend(negative_text)
        score -= 16.0 + 4.0 * min(3, len(negative_text))
    if labels & HARD_LABELS:
        warnings.extend(f"label_{label}" for label in sorted(labels & HARD_LABELS))
        score -= 24.0
    if labels & SOFT_NEGATIVE_LABELS:
        warnings.extend(f"label_{label}" for label in sorted(labels & SOFT_NEGATIVE_LABELS))
        score -= 5.0 * len(labels & SOFT_NEGATIVE_LABELS)

    if non_air < args.min_source_non_air:
        reasons.append("too_few_blocks")
        score -= 30.0
    if ratios["vegetation"] > args.max_vegetation_ratio:
        reasons.append("vegetation_ratio_high")
        score -= 30.0
    elif ratios["vegetation"] > args.warn_vegetation_ratio:
        warnings.append("vegetation_ratio_warn")
        score -= 10.0
    if ratios["liquid"] > args.max_liquid_ratio:
        reasons.append("liquid_ratio_high")
        score -= 28.0
    elif ratios["liquid"] > args.warn_liquid_ratio:
        warnings.append("liquid_ratio_warn")
        score -= 8.0
    if ratios["redstone"] > args.max_redstone_ratio:
        reasons.append("redstone_ratio_high")
        score -= 25.0
    if ratios["rail"] > args.max_rail_ratio:
        reasons.append("rail_ratio_high")
        score -= 20.0
    if ratios["terrain"] > args.max_terrain_ratio and ratios["building_detail"] < args.min_detail_for_terrain:
        reasons.append("terrain_without_building_detail")
        score -= 22.0
    elif ratios["terrain"] > args.warn_terrain_ratio:
        warnings.append("terrain_ratio_warn")
        score -= 6.0

    if geom["thin_axis_count"] > 0 and max(bbox_shape) >= args.flat_min_extent:
        reasons.append("flat_or_thin_structure")
        score -= 24.0
    if geom["max_axis_slice_ratio"] > args.max_axis_slice_ratio:
        reasons.append("single_slice_dominant")
        score -= 18.0
    if geom["bottom_3_layer_ratio"] > args.max_bottom_3_layer_ratio and ratios["terrain"] > args.warn_terrain_ratio:
        reasons.append("ground_or_terrain_plane_dominant")
        score -= 18.0
    if float(geom["bbox_fill_ratio"]) < args.min_bbox_fill_ratio:
        reasons.append("bbox_too_sparse")
        score -= 10.0
    if float(geom["bbox_fill_ratio"]) > args.max_bbox_fill_ratio:
        warnings.append("bbox_dense")
        score -= 5.0
    if geom["aspect_ratio"] > args.max_aspect_ratio:
        warnings.append("high_aspect_ratio")
        score -= 8.0

    return clamp_score(score), sorted(set(reasons)), sorted(set(warnings))


def decide_source(
    row: Dict[str, Any],
    score: float,
    reasons: Sequence[str],
    warnings: Sequence[str],
    geom: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[str, str, list[str]]:
    del warnings
    hard_reasons = set(reasons)
    labels = set(row.get("labels", []))
    text = set(text_flags(row))
    strong_text_negative = {
        "text_pixel_art",
        "text_vehicle",
        "text_nonbuilding_object",
        "text_gameplay_map",
        "text_redstone_machine",
    }
    if text & strong_text_negative:
        hard_reasons.add("strong_negative_text")
    if "text_sculpture" in text and "text_building" not in text:
        hard_reasons.add("sculpture_without_building_text")
    if "text_nature" in text and "text_building" not in text:
        hard_reasons.add("nature_without_building_text")
    if "text_building" not in text:
        geom_ok = (
            float(score) >= float(args.min_no_text_whole_score)
            and int(geom["height"]) >= int(args.min_no_text_height)
            and int(geom["horizontal_max"]) >= int(args.min_no_text_horizontal_dim)
        )
        if not geom_ok:
            hard_reasons.add("no_explicit_building_text")
    if labels & HARD_LABELS:
        hard_reasons.add("hard_negative_label")

    whole_fit = bool(geom["fits_patch_size"])
    whole_fill = float(geom["whole_patch_fill_ratio"])
    if whole_fit and (whole_fill < args.min_whole_patch_fill or whole_fill > args.max_whole_patch_fill):
        hard_reasons.add("whole_patch_fill_out_of_range")

    blocking = {
        "too_few_blocks",
        "fragmented",
        "vegetation_ratio_high",
        "liquid_ratio_high",
        "redstone_ratio_high",
        "rail_ratio_high",
        "flat_or_thin_structure",
        "single_slice_dominant",
        "ground_or_terrain_plane_dominant",
        "strong_negative_text",
        "no_explicit_building_text",
        "sculpture_without_building_text",
        "nature_without_building_text",
        "hard_negative_label",
        "whole_patch_fill_out_of_range",
    }
    blocked = bool(hard_reasons & blocking)

    if not blocked and whole_fit and score >= args.min_whole_score:
        if score >= args.strict_score:
            tier = "strict"
        elif score >= args.mid_score:
            tier = "mid"
        else:
            tier = "loose"
        return "whole_clean", tier, sorted(hard_reasons)

    if not blocked and (not whole_fit) and score >= args.min_crop_score:
        if int(geom["height"]) >= args.min_height and int(geom["horizontal_max"]) >= args.patch_size:
            tier = "crop"
            return "large_crop", tier, sorted(hard_reasons)

    return "reject", "reject", sorted(hard_reasons)


DATASET_DIR: Path
WORKER_ARGS: argparse.Namespace


def worker_init(dataset_dir: str, args_dict: dict[str, Any]) -> None:
    global DATASET_DIR, WORKER_ARGS
    DATASET_DIR = Path(dataset_dir)
    WORKER_ARGS = argparse.Namespace(**args_dict)


def audit_row(row: Dict[str, Any]) -> Dict[str, Any]:
    sample_path = row.get("sample_path")
    base = {
        **row,
        "audit_version": AUDIT_VERSION,
    }
    if not sample_path:
        return {
            **base,
            "body_score": 0.0,
            "body_decision": "reject",
            "body_tier": "reject",
            "body_reject_reasons": ["missing_sample_path"],
            "body_warnings": [],
            "text_flags": text_flags(row),
            "material_ratios_v2": {},
            "geometry_v2": {},
        }
    try:
        arrays = np.load(DATASET_DIR / str(sample_path), allow_pickle=False)
        coords = arrays["coords"].astype(np.int32, copy=False)
        block_ids = arrays["block_ids"].astype(np.int32, copy=False)
        palette = [str(x) for x in arrays["palette"].tolist()]
    except Exception as exc:
        return {
            **base,
            "body_score": 0.0,
            "body_decision": "reject",
            "body_tier": "reject",
            "body_reject_reasons": ["sample_load_failed"],
            "body_warnings": [f"{type(exc).__name__}: {str(exc)[:160]}"],
            "text_flags": text_flags(row),
            "material_ratios_v2": {},
            "geometry_v2": {},
        }

    flags = text_flags(row)
    ratios = material_ratios(palette, block_ids)
    shape = arrays["shape"].astype(np.int32).tolist()
    geom = geometry_metrics(coords, shape, int(WORKER_ARGS.patch_size))
    score, reasons, warnings = score_source(row, ratios, geom, flags, WORKER_ARGS)
    decision, tier, decision_reasons = decide_source(row, score, reasons, warnings, geom, WORKER_ARGS)
    return {
        **base,
        "body_score": score,
        "body_decision": decision,
        "body_tier": tier,
        "body_reject_reasons": decision_reasons,
        "body_warnings": warnings,
        "text_flags": flags,
        "material_ratios_v2": ratios,
        "geometry_v2": geom,
        "fits_patch_size": bool(geom["fits_patch_size"]),
    }


def quantiles(values: list[float], points: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {f"p{int(point * 100):02d}": float(np.quantile(arr, point)) for point in points}


def append_sample(samples: dict[str, list[Dict[str, Any]]], key: str, row: Dict[str, Any], limit: int) -> None:
    if len(samples[key]) < limit:
        samples[key].append(row)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit canonical Minecraft samples for clean building-body training data.")
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument("--sample-report-limit", type=int, default=200)
    parser.add_argument("--min-source-non-air", type=int, default=160)
    parser.add_argument("--min-height", type=int, default=6)
    parser.add_argument("--min-horizontal-dim", type=int, default=8)
    parser.add_argument("--min-horizontal-thickness", type=int, default=5)
    parser.add_argument("--min-component-ratio", type=float, default=0.50)
    parser.add_argument("--warn-vegetation-ratio", type=float, default=0.08)
    parser.add_argument("--max-vegetation-ratio", type=float, default=0.22)
    parser.add_argument("--warn-liquid-ratio", type=float, default=0.02)
    parser.add_argument("--max-liquid-ratio", type=float, default=0.08)
    parser.add_argument("--max-redstone-ratio", type=float, default=0.015)
    parser.add_argument("--max-rail-ratio", type=float, default=0.015)
    parser.add_argument("--warn-terrain-ratio", type=float, default=0.25)
    parser.add_argument("--max-terrain-ratio", type=float, default=0.45)
    parser.add_argument("--min-detail-for-terrain", type=float, default=0.08)
    parser.add_argument("--flat-min-extent", type=int, default=18)
    parser.add_argument("--max-axis-slice-ratio", type=float, default=0.45)
    parser.add_argument("--max-bottom-3-layer-ratio", type=float, default=0.42)
    parser.add_argument("--min-bbox-fill-ratio", type=float, default=0.008)
    parser.add_argument("--max-bbox-fill-ratio", type=float, default=0.72)
    parser.add_argument("--max-aspect-ratio", type=float, default=8.0)
    parser.add_argument("--min-whole-patch-fill", type=float, default=0.003)
    parser.add_argument("--max-whole-patch-fill", type=float, default=0.45)
    parser.add_argument("--min-whole-score", type=float, default=58.0)
    parser.add_argument("--min-crop-score", type=float, default=66.0)
    parser.add_argument("--min-no-text-whole-score", type=float, default=88.0)
    parser.add_argument("--min-no-text-height", type=int, default=10)
    parser.add_argument("--min-no-text-horizontal-dim", type=int, default=16)
    parser.add_argument("--strict-score", type=float, default=74.0)
    parser.add_argument("--mid-score", type=float, default=64.0)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = args.output_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    rows = list(read_jsonl(args.dataset_dir / "manifest.jsonl"))
    random.Random(args.seed).shuffle(rows)
    if args.limit:
        rows = rows[: int(args.limit)]

    out_path = args.output_dir / "source_manifest.jsonl"
    if out_path.exists():
        out_path.unlink()

    counters: Counter[str] = Counter()
    tiers: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    text_counter: Counter[str] = Counter()
    reason_counter: Counter[str] = Counter()
    warning_counter: Counter[str] = Counter()
    score_values: list[float] = []
    whole_fill_values: list[float] = []
    bbox_fill_values: list[float] = []
    samples: dict[str, list[Dict[str, Any]]] = defaultdict(list)

    args_dict = vars(args).copy()
    worker_count = max(1, int(args.workers))
    worker_init(str(args.dataset_dir), args_dict)
    if worker_count == 1:
        iterator = map(audit_row, rows)
        pool = None
    else:
        pool = mp.Pool(processes=worker_count, initializer=worker_init, initargs=(str(args.dataset_dir), args_dict))
        iterator = pool.imap_unordered(audit_row, rows, chunksize=24)

    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            for idx, audited in enumerate(iterator, 1):
                fh.write(json_dumps(audited) + "\n")
                decision = str(audited.get("body_decision", "unknown"))
                tier = str(audited.get("body_tier", "unknown"))
                counters[decision] += 1
                tiers[tier] += 1
                labels.update(audited.get("labels", []))
                text_counter.update(audited.get("text_flags", []))
                reason_counter.update(audited.get("body_reject_reasons", []))
                warning_counter.update(audited.get("body_warnings", []))
                score_values.append(float(audited.get("body_score", 0.0)))
                geom = audited.get("geometry_v2") or {}
                if "whole_patch_fill_ratio" in geom:
                    whole_fill_values.append(float(geom["whole_patch_fill_ratio"]))
                if "bbox_fill_ratio" in geom:
                    bbox_fill_values.append(float(geom["bbox_fill_ratio"]))
                append_sample(samples, decision, compact_sample_row(audited), int(args.sample_report_limit))
                if idx % int(args.progress_every) == 0:
                    print(
                        json_dumps(
                            {
                                "processed": idx,
                                "decisions": dict(counters),
                                "score_quantiles": quantiles(score_values, (0.1, 0.5, 0.9)),
                            }
                        ),
                        flush=True,
                    )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    summary = {
        "audit_version": AUDIT_VERSION,
        "dataset_dir": str(args.dataset_dir),
        "source_total": len(rows),
        "workers": worker_count,
        "patch_size": int(args.patch_size),
        "decisions": dict(counters),
        "tiers": dict(tiers),
        "labels": dict(labels.most_common()),
        "text_flags": dict(text_counter.most_common()),
        "reject_reasons": dict(reason_counter.most_common()),
        "warnings": dict(warning_counter.most_common()),
        "score_quantiles": quantiles(score_values),
        "whole_patch_fill_quantiles": quantiles(whole_fill_values),
        "bbox_fill_quantiles": quantiles(bbox_fill_values),
        "config": {
            key: value
            for key, value in vars(args).items()
            if key not in {"dataset_dir", "output_dir"}
        },
    }
    (reports / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for key, rows_out in samples.items():
        with open(reports / f"{key}_sample.jsonl", "w", encoding="utf-8") as fh:
            for row in rows_out:
                fh.write(json_dumps(row) + "\n")
    print(json_dumps(summary), flush=True)
    return 0


def compact_sample_row(row: Dict[str, Any]) -> Dict[str, Any]:
    geom = row.get("geometry_v2") or {}
    ratios = row.get("material_ratios_v2") or {}
    return {
        "sample_id": row.get("sample_id"),
        "title": row.get("title"),
        "url": row.get("url"),
        "labels": row.get("labels"),
        "body_decision": row.get("body_decision"),
        "body_tier": row.get("body_tier"),
        "body_score": row.get("body_score"),
        "body_reject_reasons": row.get("body_reject_reasons"),
        "body_warnings": row.get("body_warnings"),
        "text_flags": row.get("text_flags"),
        "bbox_shape": geom.get("bbox_shape"),
        "bbox_fill_ratio": geom.get("bbox_fill_ratio"),
        "whole_patch_fill_ratio": geom.get("whole_patch_fill_ratio"),
        "height": geom.get("height"),
        "horizontal_max": geom.get("horizontal_max"),
        "vegetation": ratios.get("vegetation"),
        "terrain": ratios.get("terrain"),
        "liquid": ratios.get("liquid"),
        "building_detail": ratios.get("building_detail"),
        "structural": ratios.get("structural"),
    }


if __name__ == "__main__":
    raise SystemExit(main())
