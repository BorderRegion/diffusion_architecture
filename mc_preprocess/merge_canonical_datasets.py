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


def dataset_name(path: Path) -> str:
    return path.resolve().name.replace(" ", "_")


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


def parse_input(value: str) -> tuple[str, Path]:
    if "=" in value:
        name, raw = value.split("=", 1)
        return name, Path(raw)
    path = Path(value)
    return dataset_name(path), path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge canonical Minecraft sample datasets by hardlinking/copying samples.")
    parser.add_argument("--input", action="append", required=True, help="Dataset dir, or name=/path/to/dataset.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dedupe", choices=["block_hash", "occupancy_hash", "none"], default="block_hash")
    parser.add_argument("--link-mode", choices=["auto", "hardlink", "copy"], default="auto")
    parser.add_argument("--limit-per-input", type=int, default=0)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.jsonl"
    rejected_path = args.output_dir / "rejected.jsonl"
    reports_dir = args.output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    counters: Counter[str] = Counter()
    by_input: dict[str, Counter[str]] = {}
    seen: set[str] = set()

    with open(manifest_path, "w", encoding="utf-8") as manifest, open(rejected_path, "w", encoding="utf-8") as rejected:
        for raw_input in args.input:
            name, input_dir = parse_input(raw_input)
            input_dir = input_dir.resolve()
            by_input[name] = Counter()
            source_manifest = input_dir / "manifest.jsonl"
            if not source_manifest.exists():
                raise FileNotFoundError(source_manifest)
            processed_for_input = 0
            for row in read_jsonl(source_manifest):
                processed_for_input += 1
                counters["processed"] += 1
                by_input[name]["processed"] += 1
                dedupe_key = ""
                if args.dedupe != "none":
                    value = row.get(args.dedupe)
                    if value:
                        dedupe_key = f"{args.dedupe}:{value}"
                if dedupe_key and dedupe_key in seen:
                    counters["duplicates_skipped"] += 1
                    by_input[name]["duplicates_skipped"] += 1
                    rejected.write(
                        json_dumps(
                            {
                                "status": "rejected",
                                "reject_reason": "duplicate",
                                "source_dataset": name,
                                "original_sample_id": row.get("sample_id"),
                                args.dedupe: row.get(args.dedupe),
                            }
                        )
                        + "\n"
                    )
                    continue
                old_sample_path = row.get("sample_path")
                if not old_sample_path:
                    counters["missing_sample_path"] += 1
                    by_input[name]["missing_sample_path"] += 1
                    continue
                src = input_dir / str(old_sample_path)
                if not src.exists():
                    counters["missing_sample_file"] += 1
                    by_input[name]["missing_sample_file"] += 1
                    rejected.write(
                        json_dumps(
                            {
                                "status": "rejected",
                                "reject_reason": "missing_sample_file",
                                "source_dataset": name,
                                "original_sample_id": row.get("sample_id"),
                                "sample_path": str(old_sample_path),
                            }
                        )
                        + "\n"
                    )
                    continue
                old_id = str(row.get("sample_id") or src.stem)
                sid = stable_id(name, old_id, str(src))
                rel_path = Path("samples") / sid[:2] / f"{sid}.npz"
                link_kind = link_or_copy(src, args.output_dir / rel_path, args.link_mode)
                out_row = dict(row)
                out_row["sample_id"] = sid
                out_row["sample_path"] = rel_path.as_posix()
                out_row["merged_from_dataset"] = name
                out_row["merged_link_kind"] = link_kind
                out_row["original_sample_id"] = old_id
                out_row.setdefault("source_dataset", name)
                manifest.write(json_dumps(out_row) + "\n")
                counters["accepted"] += 1
                by_input[name]["accepted"] += 1
                if dedupe_key:
                    seen.add(dedupe_key)
                if args.limit_per_input and processed_for_input >= args.limit_per_input:
                    break

    summary = {
        "counts": dict(counters),
        "dedupe": args.dedupe,
        "inputs": {key: dict(value) for key, value in by_input.items()},
    }
    (reports_dir / "summary.json").write_text(json_dumps(summary) + "\n", encoding="utf-8")
    print(json_dumps({"output_dir": str(args.output_dir), **summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
