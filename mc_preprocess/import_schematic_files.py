from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from hashlib import sha1
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from .quality import infer_labels, palette_counts, quality_metrics
from .schematic import VolumeLimitExceeded, parse_schematic_payload, sparse_non_air


SUPPORTED_SUFFIXES = {".schem", ".schematic", ".nbt", ".litematic"}


def read_jsonl(path: Path | None) -> Iterable[dict[str, Any]]:
    if not path or not path.exists():
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def json_dumps(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def stable_id(*parts: str) -> str:
    h = sha1()
    for part in parts:
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()[:24]


def metadata_key(path: Path) -> str:
    return path.name


def load_metadata(path: Path | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        for key in (row.get("file_name"), row.get("archive_name"), row.get("download_name"), row.get("slug")):
            if key:
                out[str(key)] = row
        local_path = row.get("local_path")
        if local_path:
            out[Path(str(local_path)).name] = row
    return out


def iter_payloads(path: Path) -> Iterator[tuple[str, bytes]]:
    suffix = path.suffix.lower()
    if suffix in SUPPORTED_SUFFIXES:
        yield path.name, path.read_bytes()
        return
    if suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                member = Path(info.filename)
                if member.suffix.lower() in SUPPORTED_SUFFIXES:
                    yield info.filename, zf.read(info)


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
    arrays = {
        "shape": np.asarray(shape, dtype=np.int32),
        "coords": coords.astype(np.int32, copy=False),
        "block_ids": block_ids.astype(np.int32, copy=False),
        "palette": np.asarray(palette, dtype=str),
    }
    if compress:
        np.savez_compressed(output_dir / rel_path, **arrays)
    else:
        np.savez(output_dir / rel_path, **arrays)
    return rel_path.as_posix()


def process_payload(
    archive_path: Path,
    member_name: str,
    payload: bytes,
    metadata: dict[str, Any],
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[str, dict[str, Any], Counter[str]]:
    sid = stable_id(args.source_name, str(archive_path), member_name, str(len(payload)))
    base_row: dict[str, Any] = {
        "sample_id": sid,
        "source_dataset": args.source_name,
        "source_archive": archive_path.name,
        "source_member": member_name,
        "source_payload_bytes": len(payload),
        "url": metadata.get("url") or metadata.get("download_url"),
        "title": metadata.get("title") or Path(member_name).stem or archive_path.stem,
        "subtitle": metadata.get("subtitle"),
        "description": metadata.get("description"),
        "tags": metadata.get("tags"),
        "license": metadata.get("license"),
        "source_page": metadata.get("source_page"),
    }
    for key in (
        "project_slug",
        "project_id",
        "version_id",
        "version_number",
        "license_group",
        "download_name",
        "archive_name",
    ):
        if key in metadata:
            base_row[key] = metadata.get(key)
    try:
        parsed = parse_schematic_payload(payload, max_volume=args.max_volume)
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


def iter_input_files(input_dir: Path) -> Iterable[Path]:
    suffixes = SUPPORTED_SUFFIXES | {".zip"}
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in suffixes:
            yield path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import local schematic files or zip archives into canonical sample npz files.")
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--metadata-jsonl", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-volume", type=int, default=25_000_000)
    parser.add_argument("--max-non-air", type=int, default=3_000_000)
    parser.add_argument("--min-non-air", type=int, default=16)
    parser.add_argument("--connectivity-non-air-limit", type=int, default=200_000)
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_by_file = load_metadata(args.metadata_jsonl)
    counters: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    source_format_counts: Counter[str] = Counter()
    reject_counts: Counter[str] = Counter()
    top_blocks: Counter[str] = Counter()

    with open(args.output_dir / "manifest.jsonl", "w", encoding="utf-8") as manifest, open(
        args.output_dir / "rejected.jsonl", "w", encoding="utf-8"
    ) as rejected:
        for archive_path in iter_input_files(args.input_dir):
            metadata = metadata_by_file.get(metadata_key(archive_path), {})
            payload_found = False
            for member_name, payload in iter_payloads(archive_path):
                payload_found = True
                status, row, block_counter = process_payload(archive_path, member_name, payload, metadata, args, args.output_dir)
                counters["processed"] += 1
                counters[status] += 1
                if status == "accepted":
                    manifest.write(json_dumps(row) + "\n")
                    source_format_counts[row.get("source_format", "unknown")] += 1
                    for label in row.get("labels", []):
                        label_counts[label] += 1
                    top_blocks.update(block_counter)
                else:
                    rejected.write(json_dumps(row) + "\n")
                    reject_counts[row.get("reject_reason", "unknown")] += 1
                if counters["processed"] % args.progress_every == 0:
                    write_reports(args.output_dir, counters, label_counts, source_format_counts, reject_counts, top_blocks)
                    print(json_dumps({"processed": counters["processed"], "accepted": counters["accepted"]}), flush=True)
                if args.limit and counters["processed"] >= args.limit:
                    write_reports(args.output_dir, counters, label_counts, source_format_counts, reject_counts, top_blocks)
                    return 0
            if not payload_found:
                counters["processed"] += 1
                counters["rejected"] += 1
                reject_counts["no_supported_member"] += 1
                rejected.write(
                    json_dumps(
                        {
                            "status": "rejected",
                            "reject_reason": "no_supported_member",
                            "source_dataset": args.source_name,
                            "source_archive": archive_path.name,
                        }
                    )
                    + "\n"
                )

    write_reports(args.output_dir, counters, label_counts, source_format_counts, reject_counts, top_blocks)
    print(json_dumps({"output_dir": str(args.output_dir), "counts": dict(counters)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
