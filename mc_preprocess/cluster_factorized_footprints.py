from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .preview_patches import make_contact_sheet
from .train_factorized_layout_map_prior import height_map_from_grid
from .train_factorized_occupancy import factor_key, read_jsonl, unpack_bool_grid
from .train_factorized_token_transformer_prior import fill_bucket, footprint_bucket, height_bucket, normalize_crop_kind


def locate_rows(factorized_dir: Path, rows: list[dict[str, Any]]) -> dict[str, tuple[str, int]]:
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in rows:
        by_split.setdefault(str(row.get("split")), []).append(row)
    locations: dict[str, tuple[str, int]] = {}
    for shard in read_jsonl(factorized_dir / "shard_manifest.jsonl"):
        split = str(shard["split"])
        subset = by_split[split][int(shard["start"]) : int(shard["end"])]
        for local_idx, row in enumerate(subset):
            locations[str(row["patch_id"])] = (str(shard["shard"]), local_idx)
    return locations


def extract_footprints(
    factorized_dir: Path,
    factor: int,
    token_block: int,
    split: str,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    rows = [row for row in read_jsonl(factorized_dir / "patch_manifest.jsonl") if split == "all" or str(row.get("split")) == split]
    locations = locate_rows(factorized_dir, list(read_jsonl(factorized_dir / "patch_manifest.jsonl")))
    summary = json.loads((factorized_dir / "reports" / "summary.json").read_text(encoding="utf-8"))
    patch_size = int(summary["patch_size"])
    grid_size = patch_size // int(factor)
    maps: list[np.ndarray] = []
    cache: dict[str, Any] = {}
    try:
        for row in rows:
            shard_rel, local_idx = locations[str(row["patch_id"])]
            arrays = cache.get(shard_rel)
            if arrays is None:
                arrays = np.load(factorized_dir / shard_rel, allow_pickle=False)
                cache[shard_rel] = arrays
            occ = unpack_bool_grid(arrays[factor_key(factor, local_idx)], (grid_size, grid_size, grid_size)).astype(bool, copy=False)
            maps.append((height_map_from_grid(occ, token_block) > 0).astype(np.float32, copy=False).reshape(-1))
    finally:
        for arrays in cache.values():
            close = getattr(arrays, "close", None)
            if close is not None:
                close()
    return rows, np.stack(maps, axis=0) if maps else np.zeros((0, (grid_size // token_block) ** 2), dtype=np.float32)


def init_centroids_kmeanspp(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = int(x.shape[0])
    centroids = np.empty((int(k), int(x.shape[1])), dtype=np.float32)
    first = int(rng.integers(0, n))
    centroids[0] = x[first]
    closest = np.sum((x - centroids[0]) ** 2, axis=1)
    for idx in range(1, int(k)):
        total = float(closest.sum())
        if total <= 0:
            centroids[idx] = x[int(rng.integers(0, n))]
        else:
            choice = int(rng.choice(n, p=closest / total))
            centroids[idx] = x[choice]
            dist = np.sum((x - centroids[idx]) ** 2, axis=1)
            closest = np.minimum(closest, dist)
    return centroids


def kmeans(x: np.ndarray, k: int, iterations: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = min(int(k), int(x.shape[0]))
    centroids = init_centroids_kmeanspp(x, k, rng)
    labels = np.zeros((int(x.shape[0]),), dtype=np.int64)
    for _ in range(max(1, int(iterations))):
        dist = ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = dist.argmin(axis=1).astype(np.int64, copy=False)
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        for cluster in range(k):
            mask = labels == cluster
            if bool(mask.any()):
                centroids[cluster] = x[mask].mean(axis=0)
            else:
                centroids[cluster] = x[int(rng.integers(0, int(x.shape[0])))]
    return labels, centroids


def assign_nearest(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    dist = ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return dist.argmin(axis=1).astype(np.int64, copy=False)


def render_mask(mask: np.ndarray, out_path: Path, scale: int = 18, title: str = "") -> None:
    arr = np.asarray(mask).reshape(mask.shape[0], mask.shape[1])
    size = int(arr.shape[0])
    image = Image.new("RGB", (size * scale, size * scale + 26), (238, 238, 236))
    draw = ImageDraw.Draw(image)
    for x in range(size):
        for z in range(size):
            value = float(arr[x, z])
            if value <= 0:
                color = (246, 246, 244)
            else:
                shade = int(220 - 150 * min(1.0, value))
                color = (shade, shade, max(70, shade - 20))
            draw.rectangle((z * scale, 26 + x * scale, (z + 1) * scale - 1, 26 + (x + 1) * scale - 1), fill=color)
    draw.text((4, 5), title[:80], fill=(30, 30, 30))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)


def condition_key(row: dict[str, Any]) -> str:
    return "|".join(
        [
            fill_bucket(float(row.get("fill_ratio", 0.0))),
            normalize_crop_kind(str(row.get("crop_kind") or "other")),
            footprint_bucket(row),
            height_bucket(row),
        ]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cluster factorized 16x16 footprint masks into shape ids.")
    parser.add_argument("factorized_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--factor", type=int, default=2)
    parser.add_argument("--token-block", type=int, default=2)
    parser.add_argument("--clusters", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--fit-split", choices=("train", "all"), default="train")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--examples-per-cluster", type=int, default=8)
    parser.add_argument("--scale", type=int, default=18)
    args = parser.parse_args(argv)

    all_rows = list(read_jsonl(args.factorized_dir / "patch_manifest.jsonl"))
    fit_rows, fit_x = extract_footprints(args.factorized_dir, args.factor, args.token_block, args.fit_split)
    if fit_x.size == 0:
        raise ValueError("no footprints extracted")
    labels, centroids = kmeans(fit_x, args.clusters, args.iterations, args.seed)
    map_size = int(round(np.sqrt(fit_x.shape[1])))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    assignments: dict[str, int] = {}
    rows_by_patch = {str(row["patch_id"]): row for row in all_rows}
    for row, label in zip(fit_rows, labels, strict=True):
        assignments[str(row["patch_id"])] = int(label)

    if args.fit_split != "all":
        other_rows = [row for row in all_rows if str(row["patch_id"]) not in assignments]
        if other_rows:
            tmp_dir = args.output_dir / "_tmp_assign"
            # Reuse extraction by split to keep shard access simple.
            for split in ("val", "test"):
                split_rows, split_x = extract_footprints(args.factorized_dir, args.factor, args.token_block, split)
                if split_x.size == 0:
                    continue
                split_labels = assign_nearest(split_x, centroids)
                for row, label in zip(split_rows, split_labels, strict=True):
                    assignments[str(row["patch_id"])] = int(label)

    cluster_counts = {str(idx): 0 for idx in range(int(centroids.shape[0]))}
    split_counts: dict[str, dict[str, int]] = {}
    condition_counts: dict[str, dict[str, int]] = {}
    for patch_id, label in assignments.items():
        row = rows_by_patch.get(patch_id)
        if row is None:
            continue
        key = str(label)
        cluster_counts[key] = cluster_counts.get(key, 0) + 1
        split = str(row.get("split"))
        split_counts.setdefault(split, {str(idx): 0 for idx in range(int(centroids.shape[0]))})[key] += 1
        ckey = condition_key(row)
        condition_counts.setdefault(ckey, {str(idx): 0 for idx in range(int(centroids.shape[0]))})[key] += 1

    centroid_paths: list[Path] = []
    for idx, centroid in enumerate(centroids):
        out_path = args.output_dir / "centroids" / f"cluster_{idx:02d}.png"
        render_mask(centroid.reshape(map_size, map_size), out_path, args.scale, f"cluster={idx} count={cluster_counts.get(str(idx), 0)}")
        centroid_paths.append(out_path)
    make_contact_sheet(centroid_paths, args.output_dir / "centroid_contact_sheet.png", thumb_width=220)

    rng = random.Random(args.seed)
    by_cluster: dict[int, list[str]] = {idx: [] for idx in range(int(centroids.shape[0]))}
    for patch_id, label in assignments.items():
        row = rows_by_patch.get(patch_id)
        if row is not None and str(row.get("split")) == "train":
            by_cluster[int(label)].append(patch_id)
    example_paths: list[Path] = []
    fit_by_patch = {str(row["patch_id"]): fit_x[idx] for idx, row in enumerate(fit_rows)}
    for cluster, patch_ids in by_cluster.items():
        rng.shuffle(patch_ids)
        for example_idx, patch_id in enumerate(patch_ids[: max(0, int(args.examples_per_cluster))]):
            fp = fit_by_patch.get(patch_id)
            if fp is None:
                continue
            row = rows_by_patch[patch_id]
            out_path = args.output_dir / "examples" / f"cluster_{cluster:02d}_{example_idx:02d}.png"
            render_mask(
                fp.reshape(map_size, map_size),
                out_path,
                args.scale,
                f"c={cluster} fill={fill_bucket(float(row.get('fill_ratio', 0.0)))} {footprint_bucket(row)}/{height_bucket(row)}",
            )
            example_paths.append(out_path)
    if example_paths:
        make_contact_sheet(example_paths, args.output_dir / "example_contact_sheet.png", thumb_width=220)

    np.savez_compressed(
        args.output_dir / "footprint_clusters.npz",
        centroids=centroids.astype(np.float32, copy=False),
        fit_labels=labels.astype(np.int16, copy=False),
        map_size=np.asarray(map_size, dtype=np.int64),
    )
    report = {
        "factorized_dir": str(args.factorized_dir),
        "factor": int(args.factor),
        "token_block": int(args.token_block),
        "map_size": map_size,
        "clusters": int(centroids.shape[0]),
        "fit_split": args.fit_split,
        "fit_samples": int(fit_x.shape[0]),
        "assignments": assignments,
        "cluster_counts": cluster_counts,
        "split_counts": split_counts,
        "condition_counts": condition_counts,
    }
    (args.output_dir / "cluster_assignments.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {key: value for key, value in report.items() if key != "assignments"}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "clusters": int(centroids.shape[0]), "fit_samples": int(fit_x.shape[0])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
