from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from data.pipeline.prepare_manifest import prepare_unified_manifest
from data.schema import validate_manifest
from structure.score import score_structure


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_mask(base: Path, sample: dict) -> np.ndarray:
    arrays = np.load(base / sample["blocks"]["path"], allow_pickle=False)
    coords = arrays["coords"].astype(np.int32)
    patch_size = int(arrays["patch_size"][0])
    grid = np.zeros((patch_size, patch_size, patch_size), dtype=bool)
    if len(coords):
        grid[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    return grid


def score_filter_manifest(manifest_dir: Path, min_score: float, target: dict[str, int]) -> dict:
    manifest_path = manifest_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base = manifest_path.parent
    kept = []
    score_rows = []
    rejected_score = []
    split_counts = Counter()
    for sample in manifest["samples"]:
        score = score_structure(load_mask(base, sample))
        row = {
            "sample_id": sample["sample_id"],
            "split": sample["metadata"]["split"],
            "score": score.score,
            "metrics": score.metrics,
            "license": sample["metadata"]["license"],
        }
        score_rows.append(row)
        if score.score >= float(min_score):
            split = sample["metadata"]["split"]
            if split_counts[split] < int(target.get(split, 10**9)):
                sample = dict(sample)
                sample["quality"] = dict(sample.get("quality", {}))
                sample["quality"]["p4_score"] = score.score
                sample["quality"]["p4_metrics"] = score.metrics
                kept.append(sample)
                split_counts[split] += 1
            else:
                rejected_score.append({"sample_id": sample["sample_id"], "reason": "target_split_full", "score": score.score, "split": split})
        else:
            rejected_score.append({"sample_id": sample["sample_id"], "reason": "structure_score_below_threshold", "score": score.score})
    manifest["samples_before_score_filter"] = len(manifest["samples"])
    manifest["samples"] = kept
    manifest["splits"] = dict(sorted(split_counts.items()))
    manifest["score_filter"] = {
        "min_structure_score": float(min_score),
        "rejected": rejected_score,
    }
    manifest["content_hash"] = "pending"
    stable = {key: value for key, value in manifest.items() if key != "content_hash"}
    import hashlib

    manifest["content_hash"] = hashlib.sha256(
        json.dumps(stable, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    result = validate_manifest(manifest)
    if not result.ok:
        raise ValueError(f"filtered manifest invalid: {result.errors}")
    write_json(manifest_path, manifest)
    with (manifest_dir / "p4_scores.jsonl").open("w", encoding="utf-8") as fh:
        for row in score_rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return manifest


def make_report(manifest_dir: Path, manifest: dict, target: dict[str, int], min_score: float) -> str:
    scores = [json.loads(line)["score"] for line in (manifest_dir / "p4_scores.jsonl").read_text(encoding="utf-8").splitlines() if line]
    arr = np.asarray(scores, dtype=np.float64) if scores else np.asarray([], dtype=np.float64)
    license_counts = Counter(sample["metadata"]["license"] for sample in manifest["samples"])
    lines = [
        "# P5-H T1 Dataset Report",
        "",
        f"Manifest: `{manifest_dir / 'manifest.json'}`",
        f"Content hash: `{manifest['content_hash']}`",
        "",
        "## Scale Gate",
        "",
        f"Target train/val/test: {target}",
        f"Actual splits: {manifest['splits']}",
        f"Samples before P4 score filter: {manifest.get('samples_before_score_filter')}",
        f"Samples after P4 score filter: {len(manifest['samples'])}",
        f"Min structure score: {min_score}",
        "",
        "## Score Distribution Before Split Cap",
        "",
    ]
    if len(arr):
        for q in [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
            lines.append(f"- p{int(q*100):02d}: {float(np.quantile(arr, q, method='nearest')):.4f}")
    lines.extend(["", "## License Counts In Kept Samples", ""])
    for key, value in sorted(license_counts.items()):
        lines.append(f"- {key}: {value}")
    gates = {
        "train": int(manifest["splits"].get("train", 0)) >= int(target["train"]),
        "val": int(manifest["splits"].get("val", 0)) >= int(target["val"]),
        "test": int(manifest["splits"].get("test", 0)) >= int(target["test"]),
    }
    lines.extend(["", "## Gate Result", ""])
    for key, ok in gates.items():
        lines.append(f"- {key}: {'PASS' if ok else 'FAIL'} ({manifest['splits'].get(key, 0)} / {target[key]})")
    lines.append("")
    lines.append(f"Overall T1 scale gate: {'PASS' if all(gates.values()) else 'FAIL'}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a P5-H score-gated real manifest.")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", default=Path("manifests"), type=Path)
    parser.add_argument("--version", default="p5h_real_v1")
    parser.add_argument("--limit", default=2400, type=int)
    parser.add_argument("--seed", default=20260622, type=int)
    parser.add_argument("--min-score", default=0.70, type=float)
    parser.add_argument("--target-train", default=300, type=int)
    parser.add_argument("--target-val", default=50, type=int)
    parser.add_argument("--target-test", default=50, type=int)
    parser.add_argument("--allow-unverified-license", action="store_true")
    args = parser.parse_args(argv)
    manifest_dir = args.out / args.version
    if manifest_dir.exists():
        shutil.rmtree(manifest_dir)
    manifest = prepare_unified_manifest(
        export_dir=args.dataset,
        out_dir=args.out,
        version=args.version,
        limit=args.limit,
        seed=args.seed,
        train_ratio=0.75,
        val_ratio=0.125,
        allow_unverified_license=args.allow_unverified_license,
    )
    target = {"train": args.target_train, "val": args.target_val, "test": args.target_test}
    manifest = score_filter_manifest(manifest_dir, args.min_score, target)
    report = make_report(manifest_dir, manifest, target, args.min_score)
    report_path = Path("reports/p5h_dataset_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps({
        "manifest": str(manifest_dir / "manifest.json"),
        "samples": len(manifest["samples"]),
        "splits": manifest["splits"],
        "content_hash": manifest["content_hash"],
        "report": str(report_path),
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
