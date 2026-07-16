from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dense_samples import ShardedDenseVoxelDataset
from .train_autoencoder import PatchShardDataset, parse_csv_set, patch_row_accepts_filter
from .train_vqvae import VQVoxelAutoencoder


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


LATENT_MANIFEST_PASSTHROUGH_KEYS = [
    "component_count",
    "largest_component_ratio",
    "bbox_fill_ratio",
    "bbox_extent_x",
    "bbox_extent_y",
    "bbox_extent_z",
    "bbox_volume",
    "height_envelope_void_ratio",
    "surface_ratio",
    "interior_ratio",
    "accidental_hole_score",
    "facade_hole_ratio",
    "facade_window_like_hole_ratio",
    "roof_hole_ratio",
    "footprint_area",
    "footprint_bbox_area",
    "footprint_rectangularity",
    "silhouette_complexity",
    "height_cv",
    "height_entropy",
    "height_raggedness",
    "overhang_area_ratio",
    "tower_score",
    "non_box_score",
    "creative_structure_score",
    "local_surface_gap_score",
    "local_surface_gap_ratio",
    "local_surface_gap_voxels",
    "local_surface_gap_components",
    "material_unique",
    "structure_role",
    "roof_type",
    "footprint_type",
    "bridge_span",
    "has_porch",
    "has_balcony",
    "has_dormer",
    "has_chimney",
    "has_battlement",
    "has_bridge_arch",
    "has_floating_island",
    "has_tree_support",
    "has_external_stairs",
    "has_attached_tower",
    "has_gate",
    "has_chapel",
    "has_chain",
    "room_count",
    "wing_count",
    "tower_count",
    "dormer_count",
]


def make_export_loader(dataset: PatchShardDataset, batch_size: int, workers: int, seed: int) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    kwargs: Dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": workers,
        "pin_memory": True,
        "drop_last": False,
        "generator": generator,
    }
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export VQ-VAE latent token grids for Minecraft patch shards.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-dir", type=Path, help="Optional dense sharded samples directory to encode instead of export_dir shards.")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-shards", type=int, default=1)
    parser.add_argument("--shard-size", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = checkpoint.get("args", {})
    if args.samples_dir is not None:
        summary = json.loads((args.samples_dir / "summary.json").read_text(encoding="utf-8"))
        patch_size = int(summary.get("patch_size", 64))
        vocab_size = int(args.vocab_size)
    else:
        summary = json.loads((args.export_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
        patch_size = int(summary["patch_size"])
        vocab_report = json.loads((args.export_dir / "train_vocab" / f"vocab_{args.vocab_size}.json").read_text(encoding="utf-8"))
        vocab_size = int(vocab_report["actual_vocab_size"])
    model = VQVoxelAutoencoder(
        vocab_size=vocab_size,
        embed_dim=int(ckpt_args.get("embed_dim", 20)),
        base_channels=int(ckpt_args.get("base_channels", 32)),
        latent_channels=int(ckpt_args.get("latent_channels", 192)),
        codebook_size=int(ckpt_args.get("codebook_size", 512)),
        code_dim=int(ckpt_args.get("code_dim", 192)),
        commitment_weight=float(ckpt_args.get("commitment_weight", 0.25)),
        quantizer=str(ckpt_args.get("quantizer", "standard")),
        ema_decay=float(ckpt_args.get("ema_decay", 0.99)),
        latent_downsample=int(ckpt_args.get("latent_downsample", 8)),
    )
    model.load_state_dict(checkpoint["model"])
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    patch_rows_by_split: dict[str, list[Dict[str, Any]]] = {}
    crop_kinds = parse_csv_set(str(ckpt_args.get("crop_kinds", "")))
    include_labels = parse_csv_set(str(ckpt_args.get("include_labels", "")))
    exclude_labels = parse_csv_set(str(ckpt_args.get("exclude_labels", "")))
    splits = [item.strip() for item in args.splits.split(",") if item.strip()]
    if args.samples_dir is None:
        all_patch_rows = list(read_jsonl(args.export_dir / "patch_manifest.jsonl"))
        for split in splits:
            patch_rows_by_split[split] = [
                row
                for row in all_patch_rows
                if row.get("split") == split
                and patch_row_accepts_filter(
                    row,
                    crop_kinds=crop_kinds,
                    include_labels=include_labels,
                    exclude_labels=exclude_labels,
                    min_fill=float(ckpt_args.get("min_fill", 0.0)),
                    max_fill=float(ckpt_args.get("max_fill", 1.0)),
                    max_source_dim=int(ckpt_args.get("max_source_dim", 0)),
                    min_source_y=int(ckpt_args.get("min_source_y", 0)),
                    min_horizontal_dim=int(ckpt_args.get("min_horizontal_dim", 0)),
                )
            ]

    latent_manifest = []
    shard_manifest = []
    total = 0
    latent_shape: list[int] | None = None
    for split in splits:
        if args.samples_dir is not None:
            dataset = ShardedDenseVoxelDataset(
                args.samples_dir,
                split=split,
                vocab_size=args.vocab_size,
                shuffle_indices=False,
                seed=args.seed,
                cache_shards=args.cache_shards,
            )
            split_rows = [dict(row) for row in dataset.manifest_rows]
            patch_rows_by_split[split] = split_rows
        else:
            split_rows = patch_rows_by_split[split]
            dataset = PatchShardDataset(
                args.export_dir,
                split=split,
                vocab_size=args.vocab_size,
                shuffle_indices=False,
                seed=args.seed,
                cache_shards=args.cache_shards,
                crop_kinds=str(ckpt_args.get("crop_kinds", "")),
                include_labels=str(ckpt_args.get("include_labels", "")),
                exclude_labels=str(ckpt_args.get("exclude_labels", "")),
                min_fill=float(ckpt_args.get("min_fill", 0.0)),
                max_fill=float(ckpt_args.get("max_fill", 1.0)),
                max_source_dim=int(ckpt_args.get("max_source_dim", 0)),
                min_source_y=int(ckpt_args.get("min_source_y", 0)),
                min_horizontal_dim=int(ckpt_args.get("min_horizontal_dim", 0)),
            )
        if len(dataset) != len(split_rows):
            raise ValueError(f"manifest/dataset mismatch for split={split}: {len(split_rows)} vs {len(dataset)}")
        loader = make_export_loader(dataset, args.batch_size, args.workers, args.seed)
        split_dir = args.output_dir / "shards" / split
        split_dir.mkdir(parents=True, exist_ok=True)
        shard_codes = []
        shard_patch_ids = []
        shard_start = 0
        shard_index = 0
        row_cursor = 0

        def flush_shard() -> None:
            nonlocal shard_codes, shard_patch_ids, shard_start, shard_index
            if not shard_codes:
                return
            codes = np.stack(shard_codes, axis=0).astype(np.int16, copy=False)
            patch_ids = np.asarray(shard_patch_ids, dtype=str)
            shard_name = f"{split}_{shard_index:05d}.npz"
            np.savez_compressed(split_dir / shard_name, codes=codes, patch_ids=patch_ids)
            shard_manifest.append(
                {
                    "split": split,
                    "shard": f"shards/{split}/{shard_name}",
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

        with torch.no_grad():
            for batch in loader:
                target = batch.to(device, non_blocking=True).long()
                code_ids = model.encode_codes(target).detach().cpu().numpy().astype(np.int16, copy=False)
                batch_latent_shape = [int(x) for x in code_ids.shape[1:]]
                if latent_shape is None:
                    latent_shape = batch_latent_shape
                elif latent_shape != batch_latent_shape:
                    raise RuntimeError(f"inconsistent latent shape: expected {latent_shape}, got {batch_latent_shape}")
                for codes in code_ids:
                    row = split_rows[row_cursor]
                    patch_id = str(row["patch_id"])
                    shard_codes.append(codes)
                    shard_patch_ids.append(patch_id)
                    manifest_row = {
                        "patch_id": patch_id,
                        "sample_id": row.get("sample_id"),
                        "split": split,
                        "title": row.get("title"),
                        "url": row.get("url"),
                        "crop_kind": row.get("crop_kind"),
                        "fill_ratio": row.get("fill_ratio"),
                        "non_air": row.get("non_air"),
                        "labels": row.get("labels"),
                        "source_shape": row.get("source_shape"),
                        "style": row.get("style"),
                    }
                    for key in LATENT_MANIFEST_PASSTHROUGH_KEYS:
                        if key in row:
                            manifest_row[key] = row[key]
                    latent_manifest.append(manifest_row)
                    row_cursor += 1
                    total += 1
                    if len(shard_codes) >= args.shard_size:
                        flush_shard()
        flush_shard()
        if row_cursor != len(split_rows):
            raise RuntimeError(f"exported {row_cursor} rows for split={split}, expected {len(split_rows)}")

    def write_jsonl(path: Path, rows: list[Dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    write_jsonl(args.output_dir / "latent_manifest.jsonl", latent_manifest)
    write_jsonl(args.output_dir / "shard_manifest.jsonl", shard_manifest)
    report = {
        "source_export_dir": str(args.export_dir),
        "source_samples_dir": str(args.samples_dir) if args.samples_dir else None,
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": int(checkpoint.get("step", -1)),
        "patch_size": patch_size,
        "vocab_size": vocab_size,
        "codebook_size": int(ckpt_args.get("codebook_size", 512)),
        "latent_downsample": int(ckpt_args.get("latent_downsample", 8)),
        "latent_shape": latent_shape or [],
        "splits": {split: len(rows) for split, rows in patch_rows_by_split.items()},
        "total": total,
        "shards": len(shard_manifest),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), **report}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
