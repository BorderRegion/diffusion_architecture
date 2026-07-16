from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def filter_accept(row: Dict[str, Any], mode: str) -> bool:
    fill = float(row.get("fill_ratio") or 0.0)
    crop_kind = str(row.get("crop_kind") or "")
    labels = {str(label) for label in (row.get("labels") or [])}
    source_shape = row.get("source_shape") or [0, 0, 0]
    sx, sy, sz = [int(x) for x in source_shape]
    if mode == "strict":
        return (
            crop_kind == "whole_padded"
            and 0.012 <= fill <= 0.28
            and sx <= 64
            and sy <= 64
            and sz <= 64
            and sy >= 6
            and max(sx, sz) >= 10
        )
    if mode == "mid":
        return (
            crop_kind in {"whole_padded", "bbox_center"}
            and 0.008 <= fill <= 0.38
            and sx <= 80
            and sy <= 80
            and sz <= 80
            and sy >= 5
            and max(sx, sz) >= 8
        )
    if mode == "broad":
        return crop_kind in {"whole_padded", "bbox_center", "sampled_1"} and 0.006 <= fill <= 0.45 and sy >= 5
    if mode == "arch_wholebbox_nonatural":
        return (
            crop_kind in {"whole_padded", "bbox_center"}
            and "building" in labels
            and "natural" not in labels
            and 0.010 <= fill <= 0.20
            and sy >= 5
            and max(sx, sz) >= 8
        )
    if mode == "arch_whole_nonatural":
        return (
            crop_kind == "whole_padded"
            and "building" in labels
            and "natural" not in labels
            and 0.010 <= fill <= 0.20
            and sy >= 5
            and max(sx, sz) >= 8
        )
    raise ValueError(f"unknown mode: {mode}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a filtered latent token dataset from exported VQ-VAE latents.")
    parser.add_argument("latent_dir", type=Path)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=["strict", "mid", "broad", "arch_wholebbox_nonatural", "arch_whole_nonatural"],
        default="mid",
    )
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--shard-size", type=int, default=2048)
    args = parser.parse_args(argv)

    source_summary = json.loads((args.latent_dir / "summary.json").read_text(encoding="utf-8"))
    patch_rows = {str(row["patch_id"]): row for row in read_jsonl(args.export_dir / "patch_manifest.jsonl")}
    latent_rows = {str(row["patch_id"]): row for row in read_jsonl(args.latent_dir / "latent_manifest.jsonl")}
    selected_ids_by_split: dict[str, set[str]] = {}
    enriched_rows: dict[str, Dict[str, Any]] = {}
    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        selected_ids_by_split[split] = set()

    for patch_id, latent_row in latent_rows.items():
        patch_row = patch_rows.get(patch_id, {})
        merged = {**latent_row, **{key: patch_row.get(key) for key in ["origin", "source_shape", "source_non_air", "source_format", "source_sample_path"]}}
        split = str(merged.get("split") or "")
        if split in selected_ids_by_split and filter_accept(merged, args.mode):
            selected_ids_by_split[split].add(patch_id)
            enriched_rows[patch_id] = merged

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_manifest: list[Dict[str, Any]] = []
    latent_manifest: list[Dict[str, Any]] = []
    split_counts = {split: 0 for split in selected_ids_by_split}

    for split, selected_ids in selected_ids_by_split.items():
        split_dir = args.output_dir / "shards" / split
        split_dir.mkdir(parents=True, exist_ok=True)
        shard_codes: list[np.ndarray] = []
        shard_patch_ids: list[str] = []
        shard_start = 0
        shard_index = 0

        def flush() -> None:
            nonlocal shard_codes, shard_patch_ids, shard_start, shard_index
            if not shard_codes:
                return
            codes = np.stack(shard_codes, axis=0).astype(np.int16, copy=False)
            patch_ids = np.asarray(shard_patch_ids, dtype=str)
            name = f"{split}_{shard_index:05d}.npz"
            np.savez_compressed(split_dir / name, codes=codes, patch_ids=patch_ids)
            shard_manifest.append(
                {
                    "split": split,
                    "shard": f"shards/{split}/{name}",
                    "patches": int(codes.shape[0]),
                    "start": int(shard_start),
                    "end": int(shard_start + codes.shape[0]),
                    "latent_shape": [int(x) for x in codes.shape[1:]],
                }
            )
            shard_start += int(codes.shape[0])
            shard_index += 1
            shard_codes = []
            shard_patch_ids = []

        for shard in read_jsonl(args.latent_dir / "shard_manifest.jsonl"):
            if shard.get("split") != split:
                continue
            arrays = np.load(args.latent_dir / str(shard["shard"]), allow_pickle=False)
            try:
                codes = arrays["codes"]
                patch_ids = [str(x) for x in arrays["patch_ids"].tolist()]
                for local_idx, patch_id in enumerate(patch_ids):
                    if patch_id not in selected_ids:
                        continue
                    shard_codes.append(codes[local_idx])
                    shard_patch_ids.append(patch_id)
                    row = enriched_rows[patch_id]
                    latent_manifest.append(row)
                    split_counts[split] += 1
                    if len(shard_codes) >= args.shard_size:
                        flush()
            finally:
                arrays.close()
        flush()

    def write_jsonl(path: Path, rows: list[Dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    write_jsonl(args.output_dir / "latent_manifest.jsonl", latent_manifest)
    write_jsonl(args.output_dir / "shard_manifest.jsonl", shard_manifest)
    report = {
        **source_summary,
        "source_latent_dir": str(args.latent_dir),
        "source_export_dir": str(args.export_dir),
        "filter_mode": args.mode,
        "splits": split_counts,
        "total": int(sum(split_counts.values())),
        "shards": len(shard_manifest),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), **report}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
