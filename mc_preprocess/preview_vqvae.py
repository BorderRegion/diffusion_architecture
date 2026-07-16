from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .dense_samples import ShardedDenseVoxelDataset
from .preview_recon import (
    average_metrics,
    choose_rows,
    dense_from_shard,
    load_vocab_entries,
    locate_patch_rows,
    make_contact_sheet,
    read_jsonl,
    render_comparison,
    sample_metrics,
)
from .preview import color_for_state
from .repair_generated_structures import fallback_material_colors
from .train_autoencoder import parse_csv_set, patch_row_accepts_filter
from .train_vqvae import VQVoxelAutoencoder, vq_logits_to_ids


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_vocab_colors(export_dir: Path, vocab_size: int) -> tuple[int, np.ndarray, np.ndarray | None]:
    vocab_path = export_dir / "train_vocab" / f"vocab_{vocab_size}.json"
    mapping_path = export_dir / "train_vocab" / f"block_id_to_vocab_{vocab_size}.npy"
    if not vocab_path.exists() or not mapping_path.exists():
        return int(vocab_size), fallback_material_colors(vocab_size), None
    vocab_entries = load_vocab_entries(export_dir, vocab_size)
    vocab_colors = np.asarray(
        [color_for_state(str(row.get("representative_state") or row.get("token") or "minecraft:air")) for row in vocab_entries],
        dtype=np.uint8,
    )
    return len(vocab_entries), vocab_colors, np.load(mapping_path, allow_pickle=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render target/reconstruction previews for a Minecraft voxel VQ-VAE.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--samples-dir", type=Path, help="Optional dense sharded samples directory to preview, e.g. procedural Minecraft data.")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--split", default="val")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--panel", type=int, default=220)
    parser.add_argument("--max-points", type=int, default=160_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--air-logit-bias", type=float, default=0.0)
    parser.add_argument("--crop-kinds", default=None)
    parser.add_argument("--include-labels", default=None)
    parser.add_argument("--exclude-labels", default=None)
    parser.add_argument("--min-fill", type=float, default=None)
    parser.add_argument("--max-fill", type=float, default=None)
    parser.add_argument("--max-source-dim", type=int, default=None)
    parser.add_argument("--min-source-y", type=int, default=None)
    parser.add_argument("--min-horizontal-dim", type=int, default=None)
    args = parser.parse_args(argv)

    export_dir = args.export_dir
    if args.samples_dir is not None:
        summary = load_json(args.samples_dir / "summary.json")
    else:
        summary = load_json(export_dir / "reports" / "summary.json")
    patch_size = int(summary.get("patch_size", 64))
    actual_vocab_size, vocab_colors, block_to_vocab = load_vocab_colors(export_dir, args.vocab_size)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = checkpoint.get("args", {})
    filter_args = {
        "crop_kinds": args.crop_kinds if args.crop_kinds is not None else str(ckpt_args.get("crop_kinds", "")),
        "include_labels": args.include_labels if args.include_labels is not None else str(ckpt_args.get("include_labels", "")),
        "exclude_labels": args.exclude_labels if args.exclude_labels is not None else str(ckpt_args.get("exclude_labels", "")),
        "min_fill": args.min_fill if args.min_fill is not None else float(ckpt_args.get("min_fill", 0.0)),
        "max_fill": args.max_fill if args.max_fill is not None else float(ckpt_args.get("max_fill", 1.0)),
        "max_source_dim": args.max_source_dim if args.max_source_dim is not None else int(ckpt_args.get("max_source_dim", 0)),
        "min_source_y": args.min_source_y if args.min_source_y is not None else int(ckpt_args.get("min_source_y", 0)),
        "min_horizontal_dim": args.min_horizontal_dim
        if args.min_horizontal_dim is not None
        else int(ckpt_args.get("min_horizontal_dim", 0)),
    }
    if args.samples_dir is not None:
        preview_set = ShardedDenseVoxelDataset(
            args.samples_dir,
            split=args.split,
            vocab_size=args.vocab_size,
            shuffle_indices=False,
            seed=args.seed,
            cache_shards=1,
        )
        patch_rows = list(preview_set.manifest_rows)
        chosen = choose_rows(patch_rows, args.split, args.count, args.seed)
        chosen_ids = {str(chosen_row["patch_id"]) for chosen_row in chosen}
        dense_by_id = {
            str(row["patch_id"]): preview_set[idx].numpy().astype(np.int64, copy=False)
            for idx, row in enumerate(preview_set.manifest_rows)
            if str(row["patch_id"]) in chosen_ids
        }
        locations: dict[str, tuple[str, int]] = {}
    else:
        patch_rows = [
            row
            for row in read_jsonl(export_dir / "patch_manifest.jsonl")
            if patch_row_accepts_filter(
                row,
                crop_kinds=parse_csv_set(str(filter_args["crop_kinds"])),
                include_labels=parse_csv_set(str(filter_args["include_labels"])),
                exclude_labels=parse_csv_set(str(filter_args["exclude_labels"])),
                min_fill=float(filter_args["min_fill"]),
                max_fill=float(filter_args["max_fill"]),
                max_source_dim=int(filter_args["max_source_dim"]),
                min_source_y=int(filter_args["min_source_y"]),
                min_horizontal_dim=int(filter_args["min_horizontal_dim"]),
            )
        ]
        chosen = choose_rows(patch_rows, args.split, args.count, args.seed)
        locations = locate_patch_rows(export_dir)
        dense_by_id = {}
    model = VQVoxelAutoencoder(
        vocab_size=actual_vocab_size,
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

    output_dir = args.output_dir or (args.checkpoint.parent / f"vq_recon_preview_{args.split}")
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = []
    index = []
    code_usage: dict[int, int] = {}
    for start in range(0, len(chosen), args.batch_size):
        batch_rows = chosen[start : start + args.batch_size]
        dense_rows = []
        for row in batch_rows:
            patch_id = str(row["patch_id"])
            if args.samples_dir is not None:
                dense_rows.append(dense_by_id[patch_id])
            else:
                if block_to_vocab is None:
                    raise ValueError("block_to_vocab mapping is required when previewing patch export shards")
                shard_rel, local_idx = locations[patch_id]
                dense_rows.append(dense_from_shard(export_dir, shard_rel, local_idx, block_to_vocab, patch_size))
        target_np = np.stack(dense_rows, axis=0)
        target = torch.from_numpy(target_np).to(device=device, dtype=torch.long)
        with torch.no_grad():
            logits, code_ids, _, _ = model(target)
            pred_np = vq_logits_to_ids(logits, args.air_logit_bias).detach().cpu().numpy().astype(np.int64, copy=False)
            ids, counts = np.unique(code_ids.detach().cpu().numpy(), return_counts=True)
            for code_id, count in zip(ids.tolist(), counts.tolist()):
                code_usage[int(code_id)] = code_usage.get(int(code_id), 0) + int(count)

        for offset, row in enumerate(batch_rows):
            metrics = sample_metrics(target_np[offset], pred_np[offset])
            seq = start + offset + 1
            out_path = output_dir / f"{seq:02d}_{row['patch_id']}.png"
            render_comparison(
                target_np[offset],
                pred_np[offset],
                row,
                metrics,
                vocab_colors,
                out_path,
                args.panel,
                args.max_points,
                args.seed + seq,
            )
            image_paths.append(out_path)
            index.append(
                {
                    "image": out_path.name,
                    "patch_id": row.get("patch_id"),
                    "sample_id": row.get("sample_id"),
                    "title": row.get("title"),
                    "url": row.get("url"),
                    "split": row.get("split"),
                    "crop_kind": row.get("crop_kind"),
                    "origin": row.get("origin"),
                    "patch_size": row.get("patch_size"),
                    "source_non_air": row.get("non_air"),
                    "fill_ratio": row.get("fill_ratio"),
                    "labels": row.get("labels"),
                    **metrics,
                }
            )

    make_contact_sheet(image_paths, output_dir / "contact_sheet.png")
    report = {
        "checkpoint": str(args.checkpoint),
        "export_dir": str(export_dir),
        "samples_dir": str(args.samples_dir) if args.samples_dir is not None else None,
        "split": args.split,
        "count": len(index),
        "patch_size": patch_size,
        "vocab_size": actual_vocab_size,
        "device": str(device),
        "decode": {"air_logit_bias": float(args.air_logit_bias)},
        "filter_args": filter_args,
        "averages": average_metrics(index),
        "code_usage": {
            "used_codes": len(code_usage),
            "top_codes": [{"code": code, "count": count} for code, count in sorted(code_usage.items(), key=lambda kv: kv[1], reverse=True)[:20]],
        },
        "samples": index,
    }
    (output_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "count": len(index), "averages": report["averages"], "code_usage": report["code_usage"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
