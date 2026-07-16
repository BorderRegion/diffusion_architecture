from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from hashlib import sha1
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def json_dumps(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def stable_id(prefix: str, old_id: str, source_path: str) -> str:
    safe_prefix = "".join(ch if ch.isalnum() else "_" for ch in prefix).strip("_")[:16]
    h = sha1()
    h.update(prefix.encode("utf-8", errors="replace"))
    h.update(b"\0")
    h.update(old_id.encode("utf-8", errors="replace"))
    h.update(b"\0")
    h.update(source_path.encode("utf-8", errors="replace"))
    return f"{safe_prefix}_{h.hexdigest()[:20]}"


def link_or_copy(src: Path, dst: Path, mode: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return "exists"
    if mode in {"hardlink", "auto"}:
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            if mode == "hardlink":
                raise
    shutil.copy2(src, dst)
    return "copy"


def list_intersects(value: Any, allowed: set[str]) -> bool:
    if not allowed:
        return True
    if isinstance(value, list):
        values = {str(item) for item in value}
    elif value is None:
        values = set()
    else:
        values = {str(value)}
    return bool(values & allowed)


def row_matches(row: dict[str, Any], args: argparse.Namespace) -> bool:
    if args.include_body_decision and str(row.get("body_decision")) not in args.include_body_decision:
        return False
    if args.include_body_tier and str(row.get("body_tier")) not in args.include_body_tier:
        return False
    score = float(row.get("body_score", 0.0))
    if score < args.min_body_score or score > args.max_body_score:
        return False
    if args.require_no_body_warnings and row.get("body_warnings"):
        return False
    if not list_intersects(row.get("labels"), args.include_label):
        return False
    if args.exclude_label and list_intersects(row.get("labels"), args.exclude_label):
        return False
    if args.exclude_body_warning and list_intersects(row.get("body_warnings"), args.exclude_body_warning):
        return False
    if args.exclude_text_flag and list_intersects(row.get("text_flags"), args.exclude_text_flag):
        return False
    if args.exclude_body_reject_reason and list_intersects(row.get("body_reject_reasons"), args.exclude_body_reject_reason):
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Filter audited canonical samples into a new canonical dataset.")
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-prefix", default="")
    parser.add_argument("--include-body-decision", action="append", default=[])
    parser.add_argument("--include-body-tier", action="append", default=[])
    parser.add_argument("--min-body-score", type=float, default=0.0)
    parser.add_argument("--max-body-score", type=float, default=100.0)
    parser.add_argument("--include-label", action="append", default=[])
    parser.add_argument("--exclude-label", action="append", default=[])
    parser.add_argument("--exclude-body-warning", action="append", default=[])
    parser.add_argument("--exclude-text-flag", action="append", default=[])
    parser.add_argument("--exclude-body-reject-reason", action="append", default=[])
    parser.add_argument("--require-no-body-warnings", action="store_true")
    parser.add_argument("--dedupe", choices=["block_hash", "occupancy_hash", "none"], default="block_hash")
    parser.add_argument("--link-mode", choices=["auto", "hardlink", "copy"], default="auto")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    args.include_body_decision = set(args.include_body_decision)
    args.include_body_tier = set(args.include_body_tier)
    args.include_label = set(args.include_label)
    args.exclude_label = set(args.exclude_label)
    args.exclude_body_warning = set(args.exclude_body_warning)
    args.exclude_text_flag = set(args.exclude_text_flag)
    args.exclude_body_reject_reason = set(args.exclude_body_reject_reason)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = args.output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.jsonl"
    rejected_path = args.output_dir / "rejected.jsonl"

    counters: Counter[str] = Counter()
    seen: set[str] = set()
    prefix = args.source_prefix or args.dataset_dir.resolve().name

    with open(manifest_path, "w", encoding="utf-8") as manifest, open(rejected_path, "w", encoding="utf-8") as rejected:
        for row in read_jsonl(args.source_manifest):
            counters["processed"] += 1
            if not row_matches(row, args):
                counters["filter_rejected"] += 1
                continue
            dedupe_key = ""
            if args.dedupe != "none":
                value = row.get(args.dedupe)
                if value:
                    dedupe_key = f"{args.dedupe}:{value}"
            if dedupe_key and dedupe_key in seen:
                counters["duplicates_skipped"] += 1
                rejected.write(
                    json_dumps(
                        {
                            "status": "rejected",
                            "reject_reason": "duplicate",
                            args.dedupe: row.get(args.dedupe),
                            "original_sample_id": row.get("sample_id"),
                        }
                    )
                    + "\n"
                )
                continue
            old_sample_path = row.get("sample_path")
            if not old_sample_path:
                counters["missing_sample_path"] += 1
                continue
            src = args.dataset_dir / str(old_sample_path)
            if not src.exists():
                counters["missing_sample_file"] += 1
                rejected.write(
                    json_dumps(
                        {
                            "status": "rejected",
                            "reject_reason": "missing_sample_file",
                            "sample_path": str(old_sample_path),
                            "original_sample_id": row.get("sample_id"),
                        }
                    )
                    + "\n"
                )
                continue
            old_id = str(row.get("sample_id") or src.stem)
            sid = stable_id(prefix, old_id, str(src))
            rel_path = Path("samples") / sid[:2] / f"{sid}.npz"
            link_kind = link_or_copy(src, args.output_dir / rel_path, args.link_mode)
            out_row = dict(row)
            out_row["sample_id"] = sid
            out_row["sample_path"] = rel_path.as_posix()
            out_row["filtered_from_dataset"] = args.dataset_dir.resolve().name
            out_row["filtered_link_kind"] = link_kind
            out_row["original_sample_id"] = old_id
            manifest.write(json_dumps(out_row) + "\n")
            counters["accepted"] += 1
            if dedupe_key:
                seen.add(dedupe_key)
            if args.limit and counters["accepted"] >= args.limit:
                break

    summary = {
        "counts": dict(counters),
        "dataset_dir": str(args.dataset_dir),
        "source_manifest": str(args.source_manifest),
        "dedupe": args.dedupe,
        "filters": {
            "include_body_decision": sorted(args.include_body_decision),
            "include_body_tier": sorted(args.include_body_tier),
            "min_body_score": args.min_body_score,
            "max_body_score": args.max_body_score,
            "include_label": sorted(args.include_label),
            "exclude_label": sorted(args.exclude_label),
            "exclude_body_warning": sorted(args.exclude_body_warning),
            "exclude_text_flag": sorted(args.exclude_text_flag),
            "exclude_body_reject_reason": sorted(args.exclude_body_reject_reason),
            "require_no_body_warnings": bool(args.require_no_body_warnings),
        },
    }
    (reports_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json_dumps({"output_dir": str(args.output_dir), **summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
