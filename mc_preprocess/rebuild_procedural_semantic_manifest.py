from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .generate_procedural_minecraft_buildings import (
    NumericAverager,
    add_bridge,
    add_castle,
    add_floating,
    add_house,
    add_tower,
    add_treehouse,
    cleanup_small_components,
    finalize_semantic_tags,
    generate_one,
    write_jsonl,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def manifest_by_index(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[int, dict[str, Any]] = {}
    for fallback_idx, row in enumerate(read_jsonl(path)):
        out[int(row.get("sample_index", fallback_idx))] = dict(row)
    return out


def generate_semantic_only(
    index: int,
    seed: int,
    patch_size: int,
    styles: list[str],
    palettes: list[dict[str, int]],
    min_component_voxels: int,
    keep_top_components: int,
    target_attempt: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = random.Random(int(seed) + int(index) * 7919)
    style = styles[int(index) % len(styles)]
    palette = dict(rng.choice(palettes))
    semantic_tags: dict[str, Any] = {}
    for attempt in range(max(1, int(target_attempt) + 1)):
        style = styles[(int(index) + attempt) % len(styles)]
        palette = dict(rng.choice(palettes))
        dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int16)
        semantic_tags = {}
        if style == "house":
            add_house(dense, palette, rng, tags=semantic_tags)
        elif style == "tower":
            add_tower(dense, palette, rng, tags=semantic_tags)
        elif style == "castle":
            add_castle(dense, palette, rng, tags=semantic_tags)
        elif style == "bridge":
            add_bridge(dense, palette, rng, tags=semantic_tags)
        elif style == "treehouse":
            add_treehouse(dense, palette, rng, tags=semantic_tags)
        elif style == "floating":
            add_floating(dense, palette, rng, tags=semantic_tags)
        else:
            raise ValueError(f"unknown style: {style}")
        if not bool((dense != 0).any()):
            semantic_tags = {}
            add_house(dense, palette, rng, tags=semantic_tags)
        cleanup_small_components(dense, int(min_component_voxels), int(keep_top_components))
    semantic_tags = finalize_semantic_tags(style, semantic_tags)
    meta = {
        "sample_index": int(index),
        "seed": int(seed) + int(index) * 7919,
        "style": style,
        "palette": palette,
        "quality_retry_count": int(max(0, target_attempt)),
        **semantic_tags,
    }
    return meta, semantic_tags


def rebuild_one(
    task: tuple[int, int, int, list[str], list[dict[str, int]], int, int, int, bool, dict[str, Any] | None]
) -> tuple[dict[str, Any], dict[str, Any]]:
    index, seed, patch_size, styles, palettes, min_component_voxels, keep_top_components, max_attempts, include_metrics, source_meta = task
    if include_metrics:
        _dense, meta, row = generate_one((index, seed, patch_size, styles, palettes, min_component_voxels, keep_top_components, max_attempts))
        metric_row = dict(row)
    else:
        target_attempt = int((source_meta or {}).get("quality_retry_count", 0))
        meta, semantic_tags = generate_semantic_only(
            index,
            seed,
            patch_size,
            styles,
            palettes,
            min_component_voxels,
            keep_top_components,
            target_attempt,
        )
        if source_meta:
            meta["source_style"] = source_meta.get("style")
            meta["source_quality_retry_count"] = source_meta.get("quality_retry_count")
            meta["style_matches_source"] = str(meta.get("style")) == str(source_meta.get("style"))
            metric_style = str(source_meta.get("style") or meta.get("style"))
        else:
            metric_style = str(meta.get("style") or "unknown")
        metric_row = {
            "sample_index": int(index),
            "style": metric_style,
            "quality_retry_count": meta["quality_retry_count"],
        }
    metric_row.update(
        {
            key: value
            for key, value in meta.items()
            if key not in ("palette", "seed") and (key == "style" or key == "quality_retry_count" or key.startswith("has_") or key in ("structure_role", "roof_type", "footprint_type", "bridge_span", "room_count", "wing_count", "tower_count", "dormer_count"))
        }
    )
    return meta, metric_row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rebuild semantic manifests for deterministic procedural Minecraft samples without rewriting dense shards.")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--seed", type=int, default=9301)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--mp-chunksize", type=int, default=16)
    parser.add_argument("--progress-interval", type=int, default=2048)
    parser.add_argument("--min-component-voxels", type=int, default=18)
    parser.add_argument("--keep-top-components", type=int, default=1)
    parser.add_argument("--max-quality-attempts", type=int, default=4)
    parser.add_argument("--include-metrics", action="store_true", help="Recompute full quality metrics instead of only semantic tags.")
    args = parser.parse_args(argv)

    summary = json.loads((args.source_dir / "summary.json").read_text(encoding="utf-8"))
    source_meta = manifest_by_index(args.source_dir / "sample_manifest.jsonl")
    count = int(args.count) if int(args.count) > 0 else int(summary["count"])
    patch_size = int(summary.get("patch_size", 64))
    styles = [str(item) for item in summary["styles"]]
    palettes = [dict(row) for row in summary["palettes"]]
    shard_manifest = read_jsonl(args.source_dir / "shard_manifest.jsonl")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            idx,
            int(args.seed),
            patch_size,
            styles,
            palettes,
            int(args.min_component_voxels),
            int(args.keep_top_components),
            int(args.max_quality_attempts),
            bool(args.include_metrics),
            source_meta.get(idx),
        )
        for idx in range(count)
    ]
    workers = int(args.workers) if int(args.workers) > 0 else max(1, min(mp.cpu_count(), 8))
    iterator: Any
    pool: mp.Pool | None = None
    if workers == 1:
        iterator = map(rebuild_one, tasks)
    else:
        pool = mp.Pool(processes=workers)
        iterator = pool.imap(rebuild_one, tasks, chunksize=max(1, int(args.mp_chunksize)))

    all_avg = NumericAverager()
    style_avg: dict[str, NumericAverager] = defaultdict(NumericAverager)
    summary_samples: list[dict[str, Any]] = []
    try:
        with (args.output_dir / "sample_manifest.jsonl").open("w", encoding="utf-8") as sample_fh, (
            args.output_dir / "metrics_manifest.jsonl"
        ).open("w", encoding="utf-8") as metric_fh:
            for processed, (meta, row) in enumerate(iterator, start=1):
                sample_fh.write(json.dumps(meta, ensure_ascii=False, sort_keys=True) + "\n")
                metric_fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                all_avg.add(row)
                style_avg[str(row.get("style") or "unknown")].add(row)
                if len(summary_samples) < int(summary.get("summary_samples_limit", 4000)):
                    summary_samples.append(row)
                if processed % max(1, int(args.progress_interval)) == 0:
                    sample_fh.flush()
                    metric_fh.flush()
                    print(f"rebuilt {processed}/{count} semantic rows", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    style_averages = {}
    for style, agg in sorted(style_avg.items()):
        style_averages[style] = agg.average()
        style_averages[style]["count"] = float(agg.counts.get("sample_index", 0))
    out_summary = dict(summary)
    out_summary.update(
        {
            "source_dir": str(args.source_dir),
            "semantic_rebuild_seed": int(args.seed),
            "semantic_rebuild_include_metrics": bool(args.include_metrics),
            "count": count,
            "metrics_manifest": "metrics_manifest.jsonl",
            "sample_manifest": "sample_manifest.jsonl",
            "average": all_avg.average(),
            "style_averages": style_averages,
            "samples": summary_samples,
        }
    )
    (args.output_dir / "summary.json").write_text(json.dumps(out_summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_jsonl(args.output_dir / "shard_manifest.jsonl", shard_manifest)
    print(json.dumps({"output_dir": str(args.output_dir), "count": count, "average": all_avg.average()}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
