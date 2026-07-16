from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from hashlib import sha1
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from .quality import infer_labels, palette_counts, quality_metrics
from .schematic import ParsedStructure, is_air_state


H5_SUFFIXES = {".h5", ".hdf5"}
BATCH_INDEX_RE = re.compile(r"batch_\d+_(\d+)$")


def json_dumps(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def stable_id(*parts: str) -> str:
    h = sha1()
    for part in parts:
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()[:24]


def normalize_state(value: Any) -> str:
    state = str(value or "").strip()
    if not state:
        return "minecraft:air"
    if ":" not in state and not state.startswith("legacy:"):
        state = "minecraft:" + state
    return state


def load_tok2block(path: Path) -> dict[int, str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[int, str] = {}
    for key, value in raw.items():
        try:
            token = int(key)
        except (TypeError, ValueError):
            continue
        out[token] = normalize_state(value)
    if not out:
        raise ValueError(f"no token mapping found in {path}")
    return out


def parse_tags(value: Any) -> list[str]:
    if value is None:
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except (SyntaxError, ValueError):
        pass
    return [item.strip() for item in text.split(",") if item.strip()]


def title_from_row(row: dict[str, Any], fallback: str) -> str:
    page_url = str(row.get("PAGE_URL") or row.get("page_url") or "").strip()
    if page_url:
        slug = page_url.rstrip("/").split("/")[-1].replace("-", " ").strip()
        if slug:
            return slug
    filename = str(row.get("FILENAME") or row.get("filename") or "").strip()
    if filename:
        return Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    return fallback


def batch_index_from_stem(stem: str) -> str | None:
    match = BATCH_INDEX_RE.search(stem)
    if not match:
        return None
    return match.group(1)


def load_metadata_csv(path: Path | None) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_stem: dict[str, dict[str, Any]] = {}
    by_index: dict[str, dict[str, Any]] = {}
    if not path or not path.exists():
        return by_stem, by_index
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw_row in reader:
            row = dict(raw_row)
            processed_paths = str(row.get("PROCESSED_PATHS") or row.get("processed_paths") or "")
            for item in re.findall(r"batch_\d+_\d+", processed_paths):
                by_stem.setdefault(item, row)
                idx = batch_index_from_stem(item)
                if idx:
                    by_index.setdefault(idx, row)
            index_value = row.get("") or row.get("Unnamed: 0")
            if index_value is not None and str(index_value).strip():
                by_index.setdefault(str(index_value).strip(), row)
    return by_stem, by_index


def metadata_for_h5(
    stem: str,
    by_stem: dict[str, dict[str, Any]],
    by_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    row = by_stem.get(stem)
    if row is None:
        idx = batch_index_from_stem(stem)
        if idx:
            row = by_index.get(idx)
    if not row:
        return {}
    tags = parse_tags(row.get("TAGS") or row.get("tags"))
    page_url = str(row.get("PAGE_URL") or row.get("page_url") or "").strip() or None
    return {
        "url": page_url,
        "source_page": page_url,
        "title": title_from_row(row, stem),
        "tags": tags,
        "original_filename": row.get("FILENAME") or row.get("filename"),
        "original_suffix": row.get("SUFFIX") or row.get("suffix"),
        "download_size": row.get("DOWNLOAD_SIZE") or row.get("download_size"),
        "processed_paths": row.get("PROCESSED_PATHS") or row.get("processed_paths"),
    }


def iter_input_files(input_dir: Path | None) -> Iterator[Path]:
    if input_dir is None:
        return
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in H5_SUFFIXES:
            yield path


def iter_zip_h5_infos(input_zip: Path | None) -> Iterator[zipfile.ZipInfo]:
    if input_zip is None:
        return
    with zipfile.ZipFile(input_zip) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if Path(info.filename).suffix.lower() not in H5_SUFFIXES:
                continue
            yield info


def collect_datasets(h5_path: Path) -> list[tuple[str, Any]]:
    import h5py

    datasets: list[tuple[str, Any]] = []
    with h5py.File(h5_path, "r") as h5:
        def visit(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                datasets.append((name, obj))

        h5.visititems(visit)
        if not datasets:
            for key, obj in h5.items():
                if isinstance(obj, h5py.Dataset):
                    datasets.append((key, obj))
        out: list[tuple[str, Any]] = []
        for name, dataset in datasets:
            out.append((name, dataset[()]))
    return out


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


def unknown_state(token: int) -> str:
    return f"minecraft:unknown_text2mc_token_{token}"


def array_to_sparse(
    data: np.ndarray,
    tok2block: dict[int, str],
) -> tuple[list[int], list[str], np.ndarray, np.ndarray, int]:
    if data.ndim != 3:
        raise ValueError(f"expected 3D HDF5 dataset, got shape {tuple(data.shape)}")
    tokens_present = [int(x) for x in np.unique(data).tolist()]
    states_by_token = {token: tok2block.get(token, unknown_state(token)) for token in tokens_present}
    air_tokens = {token for token, state in states_by_token.items() if is_air_state(state)}
    if air_tokens:
        non_air_mask = ~np.isin(data, np.asarray(sorted(air_tokens), dtype=data.dtype))
    else:
        non_air_mask = np.ones(data.shape, dtype=bool)
    non_air = int(np.count_nonzero(non_air_mask))
    if non_air == 0:
        return tokens_present, ["minecraft:air"], np.empty((0, 3), dtype=np.int32), np.empty((0,), dtype=np.int32), 0

    x, y, z = np.nonzero(non_air_mask)
    tokens = data[non_air_mask].astype(np.int64, copy=False)
    order = np.argsort(y.astype(np.int64) * int(data.shape[0]) * int(data.shape[2]) + z.astype(np.int64) * int(data.shape[0]) + x)
    x = x[order]
    y = y[order]
    z = z[order]
    tokens = tokens[order]

    unique_tokens, inverse = np.unique(tokens, return_inverse=True)
    palette = ["minecraft:air"] + [states_by_token.get(int(token), unknown_state(int(token))) for token in unique_tokens.tolist()]
    coords = np.stack([x, y, z], axis=1).astype(np.int32)
    block_ids = (inverse.astype(np.int32, copy=False) + 1).astype(np.int32, copy=False)
    unknown_count = sum(1 for token in unique_tokens.tolist() if int(token) not in tok2block)
    return tokens_present, palette, coords, block_ids, unknown_count


def process_array(
    data: np.ndarray,
    logical_name: str,
    dataset_name: str,
    source_archive: str,
    metadata: dict[str, Any],
    tok2block: dict[int, str],
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[str, dict[str, Any], Counter[str]]:
    stem = Path(logical_name).stem
    sid = stable_id(args.source_name, logical_name, dataset_name, str(data.shape), str(data.dtype))
    base_row: dict[str, Any] = {
        "sample_id": sid,
        "source_dataset": args.source_name,
        "source_archive": source_archive,
        "source_member": logical_name,
        "source_h5_dataset": dataset_name,
        "source_format": "text2mc_h5",
        "url": metadata.get("url"),
        "title": metadata.get("title") or stem,
        "tags": metadata.get("tags") or [],
        "license": args.license,
        "source_page": metadata.get("source_page"),
        "original_filename": metadata.get("original_filename"),
        "original_suffix": metadata.get("original_suffix"),
        "download_size": metadata.get("download_size"),
    }
    if data.ndim != 3:
        return "rejected", {**base_row, "status": "rejected", "reject_reason": "not_3d", "shape": list(data.shape)}, Counter()
    width, height, length = [int(v) for v in data.shape]
    volume = int(width * height * length)
    if volume > args.max_volume:
        return (
            "rejected",
            {
                **base_row,
                "status": "rejected",
                "reject_reason": "max_volume_exceeded",
                "shape": [width, height, length],
                "volume": volume,
            },
            Counter(),
        )
    try:
        tokens_present, palette, coords, block_ids, unknown_count = array_to_sparse(data, tok2block)
    except Exception as exc:
        return (
            "rejected",
            {
                **base_row,
                "status": "rejected",
                "reject_reason": "parse_error",
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            },
            Counter(),
        )

    if len(coords) > args.max_non_air:
        return (
            "rejected",
            {
                **base_row,
                "status": "rejected",
                "reject_reason": "max_non_air_exceeded",
                "shape": [width, height, length],
                "volume": volume,
                "non_air": int(len(coords)),
            },
            Counter(),
        )

    parsed = ParsedStructure("text2mc_h5", width, height, length, palette, np.empty((0,), dtype=np.int32))
    metrics = quality_metrics(parsed, coords, block_ids, args.connectivity_non_air_limit)
    metrics["source_token_count"] = int(len(tokens_present))
    metrics["unknown_token_count"] = int(unknown_count)
    if metrics["non_air"] < args.min_non_air:
        return (
            "rejected",
            {
                **base_row,
                **metrics,
                "status": "rejected",
                "reject_reason": "too_few_non_air_blocks",
            },
            Counter(),
        )
    labels = infer_labels(parsed, coords, block_ids, metadata)
    sample_path = save_sample(
        output_dir,
        sid,
        [width, height, length],
        coords,
        block_ids,
        palette,
        compress=not args.no_compress,
    )
    row = {
        **base_row,
        **metrics,
        "status": "accepted",
        "labels": labels,
        "sample_path": sample_path,
    }
    if unknown_count:
        row["quality_flags"] = sorted(set(row.get("quality_flags", []) + ["unknown_tokens"]))
    return "accepted", row, palette_counts(palette, block_ids)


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


def emit_row(
    status: str,
    row: dict[str, Any],
    block_counter: Counter[str],
    manifest: Any,
    rejected: Any,
    counters: Counter[str],
    label_counts: Counter[str],
    source_format_counts: Counter[str],
    reject_counts: Counter[str],
    top_blocks: Counter[str],
) -> None:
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


def process_h5_path(
    h5_path: Path,
    logical_name: str,
    source_archive: str,
    by_stem: dict[str, dict[str, Any]],
    by_index: dict[str, dict[str, Any]],
    tok2block: dict[int, str],
    args: argparse.Namespace,
    output_dir: Path,
) -> Iterator[tuple[str, dict[str, Any], Counter[str]]]:
    metadata = metadata_for_h5(Path(logical_name).stem, by_stem, by_index)
    try:
        datasets = collect_datasets(h5_path)
    except Exception as exc:
        sid = stable_id(args.source_name, logical_name, "open_failed")
        yield (
            "rejected",
            {
                "sample_id": sid,
                "source_dataset": args.source_name,
                "source_archive": source_archive,
                "source_member": logical_name,
                "source_format": "text2mc_h5",
                "title": metadata.get("title") or Path(logical_name).stem,
                "tags": metadata.get("tags") or [],
                "license": args.license,
                "status": "rejected",
                "reject_reason": "h5_open_error",
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            },
            Counter(),
        )
        return
    if not datasets:
        sid = stable_id(args.source_name, logical_name, "no_dataset")
        yield (
            "rejected",
            {
                "sample_id": sid,
                "source_dataset": args.source_name,
                "source_archive": source_archive,
                "source_member": logical_name,
                "source_format": "text2mc_h5",
                "title": metadata.get("title") or Path(logical_name).stem,
                "tags": metadata.get("tags") or [],
                "license": args.license,
                "status": "rejected",
                "reject_reason": "no_h5_dataset",
            },
            Counter(),
        )
        return
    for dataset_name, data in datasets:
        yield process_array(data, logical_name, dataset_name, source_archive, metadata, tok2block, args, output_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import text2mc HDF5 Minecraft builds into canonical sample npz files.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-dir", type=Path)
    source.add_argument("--input-zip", type=Path)
    parser.add_argument("--tok2block", required=True, type=Path)
    parser.add_argument("--metadata-csv", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--license", default="MIT")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-volume", type=int, default=25_000_000)
    parser.add_argument("--max-non-air", type=int, default=3_000_000)
    parser.add_argument("--min-non-air", type=int, default=16)
    parser.add_argument("--connectivity-non-air-limit", type=int, default=200_000)
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tok2block = load_tok2block(args.tok2block)
    by_stem, by_index = load_metadata_csv(args.metadata_csv)

    counters: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    source_format_counts: Counter[str] = Counter()
    reject_counts: Counter[str] = Counter()
    top_blocks: Counter[str] = Counter()

    with open(args.output_dir / "manifest.jsonl", "w", encoding="utf-8") as manifest, open(
        args.output_dir / "rejected.jsonl", "w", encoding="utf-8"
    ) as rejected:
        if args.input_dir:
            for h5_path in iter_input_files(args.input_dir):
                for status, row, block_counter in process_h5_path(
                    h5_path,
                    h5_path.name,
                    h5_path.name,
                    by_stem,
                    by_index,
                    tok2block,
                    args,
                    args.output_dir,
                ):
                    emit_row(
                        status,
                        row,
                        block_counter,
                        manifest,
                        rejected,
                        counters,
                        label_counts,
                        source_format_counts,
                        reject_counts,
                        top_blocks,
                    )
                    if counters["processed"] % args.progress_every == 0:
                        write_reports(args.output_dir, counters, label_counts, source_format_counts, reject_counts, top_blocks)
                        print(json_dumps({"processed": counters["processed"], "accepted": counters["accepted"]}), flush=True)
                    if args.limit and counters["processed"] >= args.limit:
                        write_reports(args.output_dir, counters, label_counts, source_format_counts, reject_counts, top_blocks)
                        return 0
        else:
            assert args.input_zip is not None
            with tempfile.TemporaryDirectory(prefix="text2mc_h5_") as tmp_dir:
                tmp_path = Path(tmp_dir) / "sample.h5"
                with zipfile.ZipFile(args.input_zip) as zf:
                    infos = [
                        info
                        for info in zf.infolist()
                        if not info.is_dir() and Path(info.filename).suffix.lower() in H5_SUFFIXES
                    ]
                    for info in infos:
                        member_name = info.filename
                        with zf.open(info) as src, open(tmp_path, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        try:
                            for status, row, block_counter in process_h5_path(
                                tmp_path,
                                member_name,
                                args.input_zip.name,
                                by_stem,
                                by_index,
                                tok2block,
                                args,
                                args.output_dir,
                            ):
                                emit_row(
                                    status,
                                    row,
                                    block_counter,
                                    manifest,
                                    rejected,
                                    counters,
                                    label_counts,
                                    source_format_counts,
                                    reject_counts,
                                    top_blocks,
                                )
                                if counters["processed"] % args.progress_every == 0:
                                    write_reports(args.output_dir, counters, label_counts, source_format_counts, reject_counts, top_blocks)
                                    print(json_dumps({"processed": counters["processed"], "accepted": counters["accepted"]}), flush=True)
                                if args.limit and counters["processed"] >= args.limit:
                                    write_reports(args.output_dir, counters, label_counts, source_format_counts, reject_counts, top_blocks)
                                    return 0
                        finally:
                            if tmp_path.exists():
                                tmp_path.unlink()

    write_reports(args.output_dir, counters, label_counts, source_format_counts, reject_counts, top_blocks)
    print(json_dumps({"output_dir": str(args.output_dir), "counts": dict(counters)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
