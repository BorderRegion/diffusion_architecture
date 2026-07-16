from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_mask(base: Path, sample: dict[str, Any]) -> np.ndarray:
    arrays = np.load(base / sample["blocks"]["path"], allow_pickle=False)
    try:
        coords = arrays["coords"].astype(np.int32)
        patch_size = int(arrays["patch_size"][0])
    finally:
        arrays.close()
    mask = np.zeros((patch_size, patch_size, patch_size), dtype=bool)
    if len(coords):
        mask[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    return mask


def voxel_hash(mask: np.ndarray) -> str:
    arr = np.asarray(mask, dtype=bool)
    h = hashlib.sha256()
    h.update(str(tuple(int(v) for v in arr.shape)).encode("ascii"))
    h.update(np.ascontiguousarray(arr).view(np.uint8).tobytes())
    return h.hexdigest()


def coarse_signature(mask: np.ndarray, bins: int = 8) -> tuple[int, ...]:
    arr = np.asarray(mask, dtype=bool)
    if arr.shape[0] % bins or arr.shape[1] % bins or arr.shape[2] % bins:
        raise ValueError(f"mask shape {arr.shape} must be divisible by bins={bins}")
    fx, fy, fz = arr.shape[0] // bins, arr.shape[1] // bins, arr.shape[2] // bins
    view = arr.reshape(bins, fx, bins, fy, bins, fz)
    counts = view.sum(axis=(1, 3, 5)).astype(np.int32)
    return tuple(int(v) for v in counts.reshape(-1).tolist())


def jaccard(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != b.shape:
        return 0.0
    inter = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return float(inter / union) if union else 1.0


def signature_similarity(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    a = np.asarray(sig_a, dtype=np.float32)
    b = np.asarray(sig_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return 1.0
    return float(np.dot(a, b) / denom)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Materialize P5-HR train-test near-duplicate scan.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/p5hr_dedup_scan.json"))
    parser.add_argument("--coarse-threshold", type=float, default=0.995)
    parser.add_argument("--jaccard-threshold", type=float, default=0.985)
    parser.add_argument("--bins", type=int, default=8)
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    base = args.manifest.parent
    train = [sample for sample in manifest["samples"] if sample["metadata"]["split"] == "train"]
    test = [sample for sample in manifest["samples"] if sample["metadata"]["split"] == "test"]
    train_records = []
    exact_by_hash: dict[str, list[str]] = {}
    for sample in train:
        mask = load_mask(base, sample)
        h = voxel_hash(mask)
        sig = coarse_signature(mask, bins=int(args.bins))
        record = {
            "sample_id": str(sample["sample_id"]),
            "hash": h,
            "signature": sig,
            "mask": mask,
        }
        train_records.append(record)
        exact_by_hash.setdefault(h, []).append(record["sample_id"])

    exact_matches = []
    near_matches = []
    for sample in test:
        mask = load_mask(base, sample)
        h = voxel_hash(mask)
        sample_id = str(sample["sample_id"])
        for train_id in exact_by_hash.get(h, []):
            exact_matches.append({"test": sample_id, "train": train_id, "voxel_hash": h})
        sig = coarse_signature(mask, bins=int(args.bins))
        for train_record in train_records:
            coarse = signature_similarity(sig, train_record["signature"])
            if coarse < float(args.coarse_threshold):
                continue
            jac = jaccard(mask, train_record["mask"])
            if jac >= float(args.jaccard_threshold):
                near_matches.append(
                    {
                        "test": sample_id,
                        "train": train_record["sample_id"],
                        "coarse_similarity": coarse,
                        "jaccard": jac,
                    }
                )

    payload = {
        "manifest": str(args.manifest),
        "train_count": len(train),
        "test_count": len(test),
        "coarse_threshold": float(args.coarse_threshold),
        "jaccard_threshold": float(args.jaccard_threshold),
        "exact_matches": exact_matches,
        "near_matches": near_matches,
        "pass": bool(not exact_matches and not near_matches),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"pass": payload["pass"], "exact": len(exact_matches), "near": len(near_matches)}, sort_keys=True))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
