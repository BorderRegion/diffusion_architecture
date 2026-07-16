from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from data.adapters.procedural import prepare_owned_procedural_manifest


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_license_ledger(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_header: list[str] | None = None
    existing_ids: set[str] = set()
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            existing_header = list(reader.fieldnames or [])
            for row in reader:
                sample_id = row.get("sample_id") or row.get("id") or row.get("source_id")
                if sample_id:
                    existing_ids.add(str(sample_id))

    fieldnames = existing_header or [
        "sample_id",
        "source",
        "license",
        "license_url",
        "p5h_license_class",
        "p5h_license_evidence",
    ]
    for field in ("sample_id", "source", "license", "license_url", "p5h_license_class", "p5h_license_evidence"):
        if field not in fieldnames:
            fieldnames.append(field)

    rows = []
    for sample in manifest["samples"]:
        sample_id = str(sample["sample_id"])
        if sample_id in existing_ids:
            continue
        rows.append(
            {
                "sample_id": sample_id,
                "source": "owned_procedural",
                "license": "owned/CC0-compatible",
                "license_url": "",
                "p5h_license_class": "verified",
                "p5h_license_evidence": "owned deterministic procedural generator; no external source asset",
            }
        )
    if not rows:
        return
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def split_license_counts(manifest: dict[str, Any]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for sample in manifest["samples"]:
        split = str(sample["metadata"]["split"])
        klass = str(sample["metadata"].get("license_class") or sample["metadata"].get("license"))
        out.setdefault(split, {})
        out[split][klass] = out[split].get(klass, 0) + 1
    return out


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# P5-HR Verified Dataset Report",
        "",
        f"- Manifest: `{payload['manifest']}`",
        f"- Content hash: `{payload['content_hash']}`",
        f"- Samples: `{payload['samples']}`",
        f"- Splits: `{payload['splits']}`",
        f"- License split counts: `{payload['license_split_counts']}`",
        f"- Gate 6 scale pass: `{'PASS' if payload['gate6_pass'] else 'FAIL'}`",
        "",
        "## Score Distribution",
        "",
        f"- mean: `{payload['score']['mean']:.6f}`",
        f"- std: `{payload['score']['std']:.6f}`",
        f"- min: `{payload['score']['min']:.6f}`",
        f"- max: `{payload['score']['max']:.6f}`",
        "",
        "## Air Ratio",
        "",
        f"- mean: `{payload['air_ratio']['mean']:.6f}`",
        f"- min: `{payload['air_ratio']['min']:.6f}`",
        f"- max: `{payload['air_ratio']['max']:.6f}`",
        "",
        "## Decision",
        "",
        "This dataset is eligible for formal P5-HR verified-only training/evaluation if Gate 6 scale pass is PASS.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the P5-HR owned procedural verified-only manifest.")
    parser.add_argument("--out-dir", type=Path, default=Path("manifests"))
    parser.add_argument("--version", default="p5hr_verified_v1")
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260620)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--train-ratio", type=float, default=0.75)
    parser.add_argument("--val-ratio", type=float, default=0.125)
    parser.add_argument("--ledger", type=Path, default=Path("reports/license_ledger.csv"))
    parser.add_argument("--report", type=Path, default=Path("reports/p5hr_dataset_report.md"))
    parser.add_argument("--report-json", type=Path, default=Path("reports/p5hr_dataset_report.json"))
    parser.add_argument("--target-train", type=int, default=300)
    parser.add_argument("--target-val", type=int, default=50)
    parser.add_argument("--target-test", type=int, default=50)
    args = parser.parse_args(argv)

    manifest = prepare_owned_procedural_manifest(
        out_dir=args.out_dir,
        version=args.version,
        count=args.count,
        seed=args.seed,
        size=args.size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )
    append_license_ledger(args.ledger, manifest)

    scores = [float(sample["quality"]["score"]) for sample in manifest["samples"]]
    air_ratios = [float(sample["blocks"]["air_ratio"]) for sample in manifest["samples"]]
    splits = {str(k): int(v) for k, v in manifest["splits"].items()}
    license_split_counts = split_license_counts(manifest)
    gate6_pass = (
        int(license_split_counts.get("train", {}).get("verified", 0)) >= int(args.target_train)
        and int(license_split_counts.get("val", {}).get("verified", 0)) >= int(args.target_val)
        and int(license_split_counts.get("test", {}).get("verified", 0)) >= int(args.target_test)
    )
    payload = {
        "manifest": str(args.out_dir / args.version / "manifest.json"),
        "content_hash": manifest["content_hash"],
        "samples": len(manifest["samples"]),
        "splits": splits,
        "license_split_counts": license_split_counts,
        "gate6_pass": bool(gate6_pass),
        "score": summarize(scores),
        "air_ratio": summarize(air_ratios),
        "config": {
            "count": int(args.count),
            "seed": int(args.seed),
            "size": int(args.size),
            "train_ratio": float(args.train_ratio),
            "val_ratio": float(args.val_ratio),
        },
    }
    write_json(args.report_json, payload)
    write_report(args.report, payload)
    print(json.dumps({"gate6_pass": bool(gate6_pass), "manifest": payload["manifest"], "splits": splits}, sort_keys=True))
    return 0 if gate6_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
