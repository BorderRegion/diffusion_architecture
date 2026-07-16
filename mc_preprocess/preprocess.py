from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from hashlib import sha1
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np

from .quality import infer_labels, palette_counts, quality_metrics
from .schematic import VolumeLimitExceeded, parse_schematic_payload, sparse_non_air
from .tfexample import parse_example_bytes
from .tfrecord import iter_tfrecord


def load_metadata(path: str | None) -> Dict[str, Dict[str, Any]]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    mapping = {}
    if isinstance(data, list):
        for row in data:
            if isinstance(row, dict) and isinstance(row.get("url"), str):
                mapping[row["url"]] = row
    elif isinstance(data, dict):
        for key, row in data.items():
            if isinstance(row, dict):
                url = row.get("url") if isinstance(row.get("url"), str) else key
                mapping[url] = row
    return mapping


def json_dumps(row: Dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def sample_id(url: str, shard_name: str, record_index: int) -> str:
    h = sha1()
    h.update(url.encode("utf-8", errors="replace"))
    h.update(b"\0")
    h.update(shard_name.encode("utf-8", errors="replace"))
    h.update(b"\0")
    h.update(str(record_index).encode("ascii"))
    return h.hexdigest()[:20]


def iter_shards(input_dir: Path, pattern: str) -> Iterable[Path]:
    return sorted(input_dir.glob(pattern))


def save_sample(
    output_dir: Path,
    sid: str,
    shape: list[int],
    coords: np.ndarray,
    block_ids: np.ndarray,
    palette: list[str],
    compress: bool,
) -> str:
    subdir = output_dir / "samples" / sid[:2]
    subdir.mkdir(parents=True, exist_ok=True)
    rel_path = Path("samples") / sid[:2] / f"{sid}.npz"
    path = output_dir / rel_path
    arrays = {
        "shape": np.asarray(shape, dtype=np.int32),
        "coords": coords.astype(np.int32, copy=False),
        "block_ids": block_ids.astype(np.int32, copy=False),
        "palette": np.asarray(palette, dtype=str),
    }
    if compress:
        np.savez_compressed(path, **arrays)
    else:
        np.savez(path, **arrays)
    return rel_path.as_posix()


def process_record(
    payload: bytes,
    shard_name: str,
    record_index: int,
    metadata_by_url: Dict[str, Dict[str, Any]],
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[str, Dict[str, Any], Counter[str]]:
    features = parse_example_bytes(payload)
    if "url" not in features or "schematicData" not in features:
        row = {
            "status": "rejected",
            "reject_reason": "missing_feature",
            "source_shard": shard_name,
            "record_index": record_index,
            "feature_keys": sorted(features.keys()),
        }
        return "rejected", row, Counter()

    url = features["url"][0].decode("utf-8", errors="replace")
    schematic_data = features["schematicData"][0]
    sid = sample_id(url, shard_name, record_index)
    base_row: Dict[str, Any] = {
        "sample_id": sid,
        "url": url,
        "source_shard": shard_name,
        "record_index": record_index,
        "schematic_payload_bytes": len(schematic_data),
    }
    metadata = metadata_by_url.get(url)
    if metadata:
        base_row["title"] = metadata.get("title")
        base_row["subtitle"] = metadata.get("subtitle")
        base_row["tags"] = metadata.get("tags")
        base_row["downloads"] = metadata.get("downloads")
        base_row["views"] = metadata.get("views")

    try:
        parsed = parse_schematic_payload(schematic_data, max_volume=args.max_volume)
        coords, block_ids = sparse_non_air(parsed)
        if len(coords) > args.max_non_air:
            row = {
                **base_row,
                "status": "rejected",
                "reject_reason": "max_non_air_exceeded",
                "source_format": parsed.source_format,
                "shape": [parsed.width, parsed.height, parsed.length],
                "non_air": int(len(coords)),
            }
            return "rejected", row, Counter()
        metrics = quality_metrics(parsed, coords, block_ids, args.connectivity_non_air_limit)
        if metrics["non_air"] < args.min_non_air:
            row = {
                **base_row,
                **metrics,
                "status": "rejected",
                "reject_reason": "too_few_non_air_blocks",
                "source_format": parsed.source_format,
            }
            return "rejected", row, Counter()
        labels = infer_labels(parsed, coords, block_ids, metadata)
        sample_path = None
        if not args.no_write_samples:
            sample_path = save_sample(
                output_dir,
                sid,
                [parsed.width, parsed.height, parsed.length],
                coords,
                block_ids,
                parsed.palette,
                compress=not args.no_compress,
            )
        row = {
            **base_row,
            **metrics,
            "status": "accepted",
            "source_format": parsed.source_format,
            "labels": labels,
            "sample_path": sample_path,
        }
        return "accepted", row, palette_counts(parsed.palette, block_ids)
    except Exception as exc:
        if isinstance(exc, VolumeLimitExceeded):
            row = {
                **base_row,
                "status": "rejected",
                "reject_reason": "max_volume_exceeded",
                "shape": [exc.width, exc.height, exc.length],
                "volume": exc.volume,
            }
            return "rejected", row, Counter()
        row = {
            **base_row,
            "status": "rejected",
            "reject_reason": "parse_error",
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
        }
        return "rejected", row, Counter()


def write_reports(
    output_dir: Path,
    counters: Counter[str],
    label_counts: Counter[str],
    source_format_counts: Counter[str],
    reject_counts: Counter[str],
    top_blocks: Counter[str],
) -> None:
    reports = output_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    summary = {
        "counts": dict(counters),
        "labels": dict(label_counts),
        "source_formats": dict(source_format_counts),
        "reject_reasons": dict(reject_counts),
    }
    (reports / "summary.json").write_text(json_dumps(summary) + "\n", encoding="utf-8")
    top = [{"block": key, "count": value} for key, value in top_blocks.most_common(250)]
    (reports / "top_blocks.json").write_text(json_dumps({"top_blocks": top}) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preprocess Minecraft schematic TFRecords.")
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--metadata")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pattern", default="*.tfrecords")
    parser.add_argument("--limit", type=int, default=0, help="Maximum records to process; 0 means no limit.")
    parser.add_argument("--per-shard-limit", type=int, default=0, help="Maximum records per shard; 0 means no limit.")
    parser.add_argument("--max-volume", type=int, default=16_777_216)
    parser.add_argument("--max-non-air", type=int, default=4_000_000)
    parser.add_argument("--min-non-air", type=int, default=16)
    parser.add_argument("--connectivity-non-air-limit", type=int, default=200_000)
    parser.add_argument("--no-write-samples", action="store_true")
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.jsonl"
    rejected_path = args.output_dir / "rejected.jsonl"

    metadata_by_url = load_metadata(args.metadata)
    counters: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    source_format_counts: Counter[str] = Counter()
    reject_counts: Counter[str] = Counter()
    top_blocks: Counter[str] = Counter()

    processed = 0
    shards = list(iter_shards(args.input_dir, args.pattern))
    with open(manifest_path, "w", encoding="utf-8") as manifest, open(
        rejected_path, "w", encoding="utf-8"
    ) as rejected:
        for shard in shards:
            shard_processed = 0
            for record_index, payload in iter_tfrecord(shard):
                status, row, block_counter = process_record(
                    payload,
                    shard.name,
                    record_index,
                    metadata_by_url,
                    args,
                    args.output_dir,
                )
                counters["processed"] += 1
                counters[status] += 1
                processed += 1
                if status == "accepted":
                    manifest.write(json_dumps(row) + "\n")
                    source_format_counts[row.get("source_format", "unknown")] += 1
                    for label in row.get("labels", []):
                        label_counts[label] += 1
                    top_blocks.update(block_counter)
                else:
                    rejected.write(json_dumps(row) + "\n")
                    reject_counts[row.get("reject_reason", "unknown")] += 1

                if processed % args.progress_every == 0:
                    write_reports(args.output_dir, counters, label_counts, source_format_counts, reject_counts, top_blocks)
                    print(
                        f"processed={processed} accepted={counters['accepted']} "
                        f"rejected={counters['rejected']}",
                        flush=True,
                    )
                if args.limit and processed >= args.limit:
                    write_reports(args.output_dir, counters, label_counts, source_format_counts, reject_counts, top_blocks)
                    return 0
                shard_processed += 1
                if args.per_shard_limit and shard_processed >= args.per_shard_limit:
                    break

    write_reports(args.output_dir, counters, label_counts, source_format_counts, reject_counts, top_blocks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
