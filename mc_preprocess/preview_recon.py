from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import torch
from PIL import Image, ImageDraw

from .preview import color_for_state, draw_iso, draw_projection
from .train_autoencoder import VoxelAutoencoder


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_vocab_entries(export_dir: Path, vocab_size: int) -> list[Dict[str, Any]]:
    report = load_json(export_dir / "train_vocab" / f"vocab_{vocab_size}.json")
    entries = sorted(report["entries"], key=lambda row: int(row["vocab_id"]))
    if [int(row["vocab_id"]) for row in entries] != list(range(len(entries))):
        raise ValueError("vocab entries are not contiguous")
    return entries


def locate_patch_rows(export_dir: Path) -> dict[str, tuple[str, int]]:
    locations: dict[str, tuple[str, int]] = {}
    for shard in read_jsonl(export_dir / "shard_manifest.jsonl"):
        shard_rel = shard["shard"]
        arrays = np.load(export_dir / shard_rel, allow_pickle=False)
        try:
            patch_ids = arrays["patch_ids"].tolist()
        finally:
            arrays.close()
        for local_idx, patch_id in enumerate(patch_ids):
            locations[str(patch_id)] = (shard_rel, local_idx)
    return locations


def choose_rows(rows: list[Dict[str, Any]], split: str, count: int, seed: int) -> list[Dict[str, Any]]:
    candidates = [row for row in rows if row.get("split") == split]
    if not candidates:
        raise ValueError(f"no rows found for split={split!r}")
    rng = random.Random(seed)
    chosen: list[Dict[str, Any]] = []
    seen: set[str] = set()

    def add(row: Dict[str, Any]) -> None:
        patch_id = str(row["patch_id"])
        if patch_id not in seen and len(chosen) < count:
            chosen.append(row)
            seen.add(patch_id)

    for crop_kind in ["whole_padded", "bbox_center", "sampled_1", "sampled_2", "sampled_3"]:
        crop_rows = [row for row in candidates if row.get("crop_kind") == crop_kind]
        if crop_rows:
            add(rng.choice(crop_rows))

    by_fill = sorted(candidates, key=lambda row: int(row.get("non_air", 0)))
    quantile_indices = [0, len(by_fill) // 4, len(by_fill) // 2, (len(by_fill) * 3) // 4, len(by_fill) - 1]
    for idx in quantile_indices:
        add(by_fill[max(0, min(len(by_fill) - 1, idx))])

    rest = [row for row in candidates if str(row["patch_id"]) not in seen]
    rng.shuffle(rest)
    for row in rest:
        add(row)
    return chosen


def dense_from_shard(
    export_dir: Path,
    shard_rel: str,
    local_idx: int,
    block_to_vocab: np.ndarray,
    patch_size: int,
) -> np.ndarray:
    arrays = np.load(export_dir / shard_rel, allow_pickle=False)
    try:
        coords = arrays[f"coords_{local_idx}"].astype(np.int64, copy=False)
        block_ids = arrays[f"block_ids_{local_idx}"].astype(np.int64, copy=False)
        dense = np.zeros((patch_size, patch_size, patch_size), dtype=np.int64)
        if len(coords):
            dense[coords[:, 0], coords[:, 1], coords[:, 2]] = block_to_vocab[block_ids]
        return dense
    finally:
        arrays.close()


def voxel_colors(dense: np.ndarray, vocab_colors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coords = np.argwhere(dense != 0).astype(np.int32, copy=False)
    if len(coords) == 0:
        return coords, np.zeros((0, 3), dtype=np.uint8)
    ids = dense[coords[:, 0], coords[:, 1], coords[:, 2]]
    return coords, vocab_colors[ids].astype(np.uint8, copy=False)


def render_views(coords: np.ndarray, colors: np.ndarray, panel: int, max_points: int, seed: int) -> Image.Image:
    iso = draw_iso(coords, colors, (panel, panel), max_points=max_points, seed=seed)
    top = draw_projection(coords, colors, (0, 2), (panel, panel), invert_y=False)
    front = draw_projection(coords, colors, (0, 1), (panel, panel), invert_y=True)
    side = draw_projection(coords, colors, (2, 1), (panel, panel), invert_y=True)
    sheet = Image.new("RGB", (panel * 2, panel * 2), (238, 238, 236))
    sheet.paste(iso, (0, 0))
    sheet.paste(top, (panel, 0))
    sheet.paste(front, (0, panel))
    sheet.paste(side, (panel, panel))
    return sheet


def sample_metrics(target: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    target_non_air = target != 0
    pred_non_air = pred != 0
    correct = pred == target
    union = np.logical_or(target_non_air, pred_non_air)
    inter = np.logical_and(target_non_air, pred_non_air)
    metrics = {
        "acc": float(correct.mean()),
        "target_non_air_ratio": float(target_non_air.mean()),
        "pred_non_air_ratio": float(pred_non_air.mean()),
        "target_non_air": int(target_non_air.sum()),
        "pred_non_air": int(pred_non_air.sum()),
        "occupancy_iou": float(inter.sum() / max(1, union.sum())),
    }
    if bool(target_non_air.any()):
        metrics["non_air_acc"] = float(correct[target_non_air].mean())
    else:
        metrics["non_air_acc"] = math.nan
    if bool(pred_non_air.any()):
        metrics["non_air_precision"] = float(np.logical_and(correct, pred_non_air).sum() / max(1, pred_non_air.sum()))
    else:
        metrics["non_air_precision"] = math.nan
    return metrics


def render_comparison(
    target: np.ndarray,
    pred: np.ndarray,
    row: Dict[str, Any],
    metrics: Dict[str, float],
    vocab_colors: np.ndarray,
    out_path: Path,
    panel: int,
    max_points: int,
    seed: int,
) -> None:
    target_coords, target_colors = voxel_colors(target, vocab_colors)
    pred_coords, pred_colors = voxel_colors(pred, vocab_colors)
    target_img = render_views(target_coords, target_colors, panel, max_points, seed)
    pred_img = render_views(pred_coords, pred_colors, panel, max_points, seed + 10_000)

    title_h = 58
    label_h = 24
    gutter = 10
    width = target_img.width + pred_img.width + gutter
    height = title_h + label_h + max(target_img.height, pred_img.height)
    sheet = Image.new("RGB", (width, height), (238, 238, 236))
    draw = ImageDraw.Draw(sheet)
    title = (
        f"{row.get('patch_id')} | {row.get('crop_kind')} | non_air={row.get('non_air')} | "
        f"iou={metrics['occupancy_iou']:.3f} | non_air_acc={metrics['non_air_acc']:.3f} | "
        f"pred/target={metrics['pred_non_air_ratio']:.3f}/{metrics['target_non_air_ratio']:.3f}"
    )
    subtitle = f"{row.get('title') or ''}"
    draw.text((8, 7), title[:170], fill=(32, 32, 32))
    draw.text((8, 31), subtitle[:170], fill=(70, 70, 70))
    draw.text((8, title_h + 5), "target", fill=(32, 32, 32))
    draw.text((target_img.width + gutter + 8, title_h + 5), "reconstruction", fill=(32, 32, 32))
    y = title_h + label_h
    sheet.paste(target_img, (0, y))
    sheet.paste(pred_img, (target_img.width + gutter, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def make_contact_sheet(image_paths: list[Path], out_path: Path, thumb_width: int = 520) -> None:
    if not image_paths:
        return
    thumbs = []
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        ratio = thumb_width / img.width
        thumbs.append(img.resize((thumb_width, int(img.height * ratio))))
    cols = 2
    rows = math.ceil(len(thumbs) / cols)
    cell_h = max(img.height for img in thumbs)
    sheet = Image.new("RGB", (thumb_width * cols, cell_h * rows), (230, 230, 228))
    for idx, img in enumerate(thumbs):
        x = (idx % cols) * thumb_width
        y = (idx // cols) * cell_h
        sheet.paste(img, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def average_metrics(rows: list[Dict[str, Any]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = [key for key, value in rows[0].items() if isinstance(value, (int, float))]
    out = {}
    for key in keys:
        vals = [float(row[key]) for row in rows if key in row and not math.isnan(float(row[key]))]
        if vals:
            out[key] = float(sum(vals) / len(vals))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render target/reconstruction previews for a Minecraft voxel autoencoder.")
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--split", default="val")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--panel", type=int, default=220)
    parser.add_argument("--max-points", type=int, default=160_000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    export_dir = args.export_dir
    summary = load_json(export_dir / "reports" / "summary.json")
    patch_size = int(summary["patch_size"])
    vocab_entries = load_vocab_entries(export_dir, args.vocab_size)
    vocab_colors = np.asarray(
        [color_for_state(str(row.get("representative_state") or row.get("token") or "minecraft:air")) for row in vocab_entries],
        dtype=np.uint8,
    )
    block_to_vocab = np.load(export_dir / "train_vocab" / f"block_id_to_vocab_{args.vocab_size}.npy", allow_pickle=False)
    patch_rows = list(read_jsonl(export_dir / "patch_manifest.jsonl"))
    chosen = choose_rows(patch_rows, args.split, args.count, args.seed)
    locations = locate_patch_rows(export_dir)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = checkpoint.get("args", {})
    model = VoxelAutoencoder(
        vocab_size=len(vocab_entries),
        embed_dim=int(ckpt_args.get("embed_dim", 16)),
        base_channels=int(ckpt_args.get("base_channels", 24)),
        latent_channels=int(ckpt_args.get("latent_channels", 128)),
    )
    model.load_state_dict(checkpoint["model"])
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    output_dir = args.output_dir or (args.checkpoint.parent / f"recon_preview_{args.split}")
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths: list[Path] = []
    index: list[Dict[str, Any]] = []

    for start in range(0, len(chosen), args.batch_size):
        batch_rows = chosen[start : start + args.batch_size]
        dense_rows = []
        for row in batch_rows:
            patch_id = str(row["patch_id"])
            if patch_id not in locations:
                raise KeyError(f"patch_id not found in shards: {patch_id}")
            shard_rel, local_idx = locations[patch_id]
            dense_rows.append(dense_from_shard(export_dir, shard_rel, local_idx, block_to_vocab, patch_size))
        target_np = np.stack(dense_rows, axis=0)
        target = torch.from_numpy(target_np).to(device=device, dtype=torch.long)
        with torch.no_grad():
            logits = model(target)
            pred_np = logits.argmax(dim=1).detach().cpu().numpy().astype(np.int64, copy=False)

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
        "split": args.split,
        "count": len(index),
        "patch_size": patch_size,
        "vocab_size": len(vocab_entries),
        "device": str(device),
        "averages": average_metrics(index),
        "samples": index,
    }
    (output_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "count": len(index), "averages": report["averages"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
