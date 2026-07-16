from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from hashlib import sha1
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from .quality import block_entropy, block_hash, bbox_dims, max_component_ratio, occupancy_hash


SOURCE_URL = "https://huggingface.co/datasets/mattismegevand/minecraft_builds"
SOURCE_PAGE_PREFIX = "https://www.grabcraft.com/minecraft/"
AIR_NAMES = {"air", "minecraft:air", "cave_air", "void_air", "structure_void"}


def json_dumps(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def stable_id(*parts: str) -> str:
    h = sha1()
    for part in parts:
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()[:24]


def slug_text(slug: str) -> str:
    return str(slug).replace("-", " ").replace("_", " ")


def canonical_material(raw: Any) -> str:
    text = str(raw).strip()
    if not text:
        return "grabcraft:unknown"
    text = re.sub(r"\s+", " ", text)
    base = text
    props: list[str] = []
    if "(" in text and text.endswith(")"):
        base, tail = text.rsplit("(", 1)
        base = base.strip()
        tail = tail[:-1].strip()
        if tail:
            props.append("grabcraft_note=" + tail.lower().replace("/", "_or_").replace(" ", "_").replace(",", "_"))
    lowered = base.lower()
    lowered = lowered.replace("&", "and")
    lowered = lowered.replace("'", "")
    lowered = lowered.replace("-", " ")
    lowered = re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")
    if not lowered:
        lowered = "unknown"
    if lowered in AIR_NAMES:
        return "minecraft:air"
    state = f"minecraft:{lowered}"
    if props:
        state += "[" + ",".join(props) + "]"
    return state


def canonicalize_palette(states: Sequence[str]) -> tuple[list[str], dict[str, int]]:
    palette: list[str] = []
    index: dict[str, int] = {}
    for state in states:
        if state in index:
            continue
        index[state] = len(palette)
        palette.append(state)
    return palette, index


def material_ratios(palette: Sequence[str], block_ids: np.ndarray) -> dict[str, float]:
    groups = {
        "building": ("stairs", "slab", "door", "trapdoor", "glass", "pane", "fence", "wall", "brick", "plank"),
        "natural": ("grass", "dirt", "podzol", "water", "leaves", "log", "wood", "vine", "moss", "sand"),
        "redstone": ("redstone", "command_block", "piston", "observer", "repeater", "comparator"),
        "vegetation": ("leaves", "vine", "moss", "flower", "sapling", "grass"),
    }
    totals = {key: 0 for key in groups}
    if len(block_ids) == 0:
        return {key: 0.0 for key in groups}
    ids, counts = np.unique(block_ids, return_counts=True)
    for idx, count in zip(ids.tolist(), counts.tolist()):
        if idx < 0 or idx >= len(palette):
            continue
        state = palette[idx].lower()
        for key, words in groups.items():
            if any(word in state for word in words):
                totals[key] += int(count)
    denom = float(len(block_ids))
    return {key: value / denom for key, value in totals.items()}


def infer_labels(slug: str, palette: Sequence[str], block_ids: np.ndarray) -> list[str]:
    text = slug_text(slug).lower()
    labels: set[str] = set()
    if re.search(r"\b(house|home|building|castle|tower|temple|base|mansion|villa|hut|cottage|medieval|modern|palace|church|shop|bank|store|hall|apartment|hotel|inn|farm|barn|fort|fortress|cathedral|skyscraper|mall|office)\b", text):
        labels.add("building")
    if re.search(
        r"\b(truck|car|ship|boat|plane|aircraft|train|trailer|tank|motorbike|vehicle|rocket|zeppelin|"
        r"bomber|airliner|airbus|boeing|jet|biplane|seaplane|galleon|corvette|tanker|subway)\b",
        text,
    ):
        labels.add("vehicle")
    if re.search(r"\b(statue|pixel|tree|dragon|robot|sculpture|christmas|sprite)\b", text):
        labels.add("sculpture")
    if re.search(r"\b(redstone|machine|piston|command)\b", text):
        labels.add("redstone")
    ratios = material_ratios(palette, block_ids)
    if ratios["vegetation"] >= 0.08 or ratios["natural"] >= 0.55:
        labels.add("natural")
    if ratios["building"] >= 0.05:
        labels.add("building")
    if ratios["redstone"] >= 0.01:
        labels.add("redstone")
    if not labels:
        labels.add("unknown")
    return sorted(labels)


def metrics_for_structure(shape: Sequence[int], coords: np.ndarray, block_ids: np.ndarray, palette: Sequence[str], connectivity_limit: int) -> dict[str, Any]:
    shape_list = [int(v) for v in shape]
    volume = int(math.prod(shape_list))
    non_air = int(len(coords))
    metrics: dict[str, Any] = {
        "shape": shape_list,
        "volume": volume,
        "non_air": non_air,
        "air_ratio": 1.0 - (non_air / float(volume)) if volume else 1.0,
        "palette_size": len(palette),
        "used_palette_size": int(len(set(block_ids.tolist()))) if non_air else 0,
        "block_entropy": block_entropy(block_ids),
        "block_category_ratios": material_ratios(palette, block_ids),
        "occupancy_hash": occupancy_hash(coords, shape_list),
        "block_hash": block_hash(coords, block_ids, shape_list, palette),
    }
    flags: list[str] = []
    score = 100
    if non_air:
        bbox = bbox_dims(coords)
        bbox_volume = int(bbox[0] * bbox[1] * bbox[2])
        bbox_fill = non_air / float(max(1, bbox_volume))
        component = max_component_ratio(coords, shape_list, connectivity_limit)
        metrics.update(
            {
                "bbox_shape": list(bbox),
                "bbox_volume": bbox_volume,
                "bbox_fill_ratio": bbox_fill,
                "max_component_ratio": component,
            }
        )
        if bbox_fill < 0.01:
            flags.append("very_low_bbox_fill")
            score -= 10
        if component is not None and component < 0.35:
            flags.append("fragmented")
            score -= 20
        if min(bbox) <= 2 and max(bbox) >= 16:
            flags.append("flat")
    else:
        flags.append("empty")
        score = 0
    metrics["quality_flags"] = sorted(set(flags))
    metrics["quality_score"] = max(0, score)
    return metrics


def should_accept(shape: Sequence[int], coords: np.ndarray, args: argparse.Namespace) -> tuple[bool, str]:
    if len(coords) < args.min_non_air:
        return False, "too_few_non_air_blocks"
    if len(coords) > args.max_non_air:
        return False, "max_non_air_exceeded"
    if len(shape) != 3 or min(int(v) for v in shape) <= 0:
        return False, "invalid_shape"
    if math.prod([int(v) for v in shape]) > args.max_volume:
        return False, "max_volume_exceeded"
    if max(int(v) for v in shape) > args.max_dim:
        return False, "max_dim_exceeded"
    return True, ""


def save_sample(output_dir: Path, sid: str, shape: Sequence[int], coords: np.ndarray, block_ids: np.ndarray, palette: Sequence[str], compress: bool) -> str:
    subdir = output_dir / "samples" / sid[:2]
    subdir.mkdir(parents=True, exist_ok=True)
    rel_path = Path("samples") / sid[:2] / f"{sid}.npz"
    arrays = {
        "shape": np.asarray(shape, dtype=np.int32),
        "coords": coords.astype(np.int32, copy=False),
        "block_ids": block_ids.astype(np.int32, copy=False),
        "palette": np.asarray(list(palette), dtype=str),
    }
    if compress:
        np.savez_compressed(output_dir / rel_path, **arrays)
    else:
        np.savez(output_dir / rel_path, **arrays)
    return rel_path.as_posix()


def structure_rows(parquet_path: Path, columns: list[str]) -> Iterable[tuple[str, pd.DataFrame]]:
    df = pd.read_parquet(parquet_path, columns=columns)
    df = df.dropna(subset=["x", "y", "z", "mat", "structure"])
    for structure, group in df.groupby("structure", sort=True):
        yield str(structure), group


def write_reports(
    output_dir: Path,
    counters: Counter[str],
    reject_counts: Counter[str],
    label_counts: Counter[str],
    top_blocks: Counter[str],
    source_parquet: Path,
) -> None:
    reports = output_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": "hf_mattismegevand_minecraft_builds",
        "source_url": SOURCE_URL,
        "source_license": "MIT",
        "source_parquet": str(source_parquet),
        "counts": dict(counters),
        "labels": dict(label_counts),
        "reject_reasons": dict(reject_counts),
    }
    (reports / "summary.json").write_text(json_dumps(summary) + "\n", encoding="utf-8")
    top = [{"block": key, "count": value} for key, value in top_blocks.most_common(250)]
    (reports / "top_blocks.json").write_text(json_dumps({"top_blocks": top}) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import Hugging Face/GrabCraft Parquet Minecraft blueprints into canonical sparse npz files.")
    parser.add_argument("--parquet", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--min-non-air", type=int, default=40)
    parser.add_argument("--max-non-air", type=int, default=1_000_000)
    parser.add_argument("--max-volume", type=int, default=25_000_000)
    parser.add_argument("--max-dim", type=int, default=512)
    parser.add_argument("--connectivity-non-air-limit", type=int, default=200_000)
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--progress-every", type=int, default=250)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    counters: Counter[str] = Counter()
    reject_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    top_blocks: Counter[str] = Counter()
    columns = ["x", "y", "z", "mat", "structure"]
    with open(args.output_dir / "manifest.jsonl", "w", encoding="utf-8") as manifest, open(
        args.output_dir / "rejected.jsonl", "w", encoding="utf-8"
    ) as rejected:
        for structure, group in structure_rows(args.parquet, columns):
            counters["processed"] += 1
            raw_coords = group[["x", "y", "z"]].to_numpy(dtype=np.int64, copy=True)
            mins = raw_coords.min(axis=0)
            coords = (raw_coords - mins).astype(np.int32, copy=False)
            shape = (coords.max(axis=0) + 1).astype(np.int32).tolist()
            states = [canonical_material(value) for value in group["mat"].tolist()]
            keep = [idx for idx, state in enumerate(states) if state.split("[", 1)[0] not in AIR_NAMES]
            if len(keep) != len(states):
                coords = coords[np.asarray(keep, dtype=np.int64)]
                states = [states[idx] for idx in keep]
            palette, index = canonicalize_palette(states)
            block_ids = np.asarray([index[state] for state in states], dtype=np.int32)
            ok, reason = should_accept(shape, coords, args)
            sid = stable_id("hf_mattismegevand_minecraft_builds", structure, str(len(group)), str(shape))
            base = {
                "sample_id": sid,
                "source_dataset": "hf_mattismegevand_minecraft_builds",
                "source_format": "grabcraft_parquet",
                "source_url": SOURCE_URL,
                "source_page": SOURCE_PAGE_PREFIX + structure,
                "url": SOURCE_PAGE_PREFIX + structure,
                "source_parquet": str(args.parquet),
                "source_member": structure,
                "title": slug_text(structure),
                "subtitle": "GrabCraft blueprint from mattismegevand/minecraft_builds",
                "tags": ["GrabCraft", "Minecraft", "Blueprint"],
                "license": "MIT",
                "source_min_coord": mins.astype(int).tolist(),
            }
            if not ok:
                counters["rejected"] += 1
                reject_counts[reason] += 1
                rejected.write(json_dumps({**base, "status": "rejected", "reject_reason": reason, "shape": shape, "non_air": int(len(coords))}) + "\n")
            else:
                metrics = metrics_for_structure(shape, coords, block_ids, palette, args.connectivity_non_air_limit)
                labels = infer_labels(structure, palette, block_ids)
                sample_path = save_sample(args.output_dir, sid, shape, coords, block_ids, palette, compress=not args.no_compress)
                row = {
                    **base,
                    **metrics,
                    "status": "accepted",
                    "labels": labels,
                    "sample_path": sample_path,
                }
                counters["accepted"] += 1
                for label in labels:
                    label_counts[label] += 1
                ids, counts = np.unique(block_ids, return_counts=True)
                for idx, count in zip(ids.tolist(), counts.tolist()):
                    if 0 <= idx < len(palette):
                        top_blocks[palette[idx]] += int(count)
                manifest.write(json_dumps(row) + "\n")
            if counters["processed"] % args.progress_every == 0:
                write_reports(args.output_dir, counters, reject_counts, label_counts, top_blocks, args.parquet)
                print(json_dumps({"processed": counters["processed"], "accepted": counters["accepted"]}), flush=True)
            if args.limit and counters["processed"] >= args.limit:
                break
    write_reports(args.output_dir, counters, reject_counts, label_counts, top_blocks, args.parquet)
    print(json_dumps({"output_dir": str(args.output_dir), "counts": dict(counters)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
