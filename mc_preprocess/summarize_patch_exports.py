from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    values = sorted(values)
    out = {}
    for name, q in (("p00", 0.0), ("p10", 0.1), ("p25", 0.25), ("p50", 0.5), ("p75", 0.75), ("p90", 0.9), ("p99", 0.99), ("p100", 1.0)):
        idx = min(len(values) - 1, max(0, round(q * (len(values) - 1))))
        out[name] = float(values[idx])
    return out


def load_export(export_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = export_dir / "patch_manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"missing patch manifest: {manifest}")
    rows = list(read_jsonl(manifest))
    validation_path = export_dir / "reports" / "export_validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8")) if validation_path.exists() else {}
    return rows, validation


def source_key(row: dict[str, Any]) -> str:
    for key in ("sample_id", "split_key", "source_sample_path", "url", "title"):
        value = row.get(key)
        if value:
            return f"{key}:{value}"
    return f"patch:{row.get('patch_id', '')}"


def license_value(row: dict[str, Any], export_dir: Path) -> str:
    for key in ("license", "source_license"):
        value = row.get(key)
        if value:
            return str(value)
    name = export_dir.name.lower()
    if "grabcraft" in name or "mattismegevand" in name:
        return "MIT"
    if "imimpossible" in name or "text2mc" in name or "krushnadere" in name:
        return "MIT"
    if "modrinth" in name:
        return "source_manifest_or_project_license"
    return "unknown"


def summarize_exports(export_dirs: list[Path]) -> dict[str, Any]:
    export_summaries = []
    global_block: defaultdict[str, list[str]] = defaultdict(list)
    global_occ: defaultdict[str, list[str]] = defaultdict(list)
    global_source: defaultdict[str, list[str]] = defaultdict(list)
    all_non_air: list[float] = []
    label_counts: Counter[str] = Counter()
    crop_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()

    for export_dir in export_dirs:
        rows, validation = load_export(export_dir)
        name = export_dir.name
        block_hashes: Counter[str] = Counter()
        occ_hashes: Counter[str] = Counter()
        sources: Counter[str] = Counter()
        non_air_values: list[float] = []
        labels: Counter[str] = Counter()
        crops: Counter[str] = Counter()
        splits: Counter[str] = Counter()
        licenses: Counter[str] = Counter()
        for row in rows:
            patch_ref = f"{name}:{row.get('patch_id')}"
            block_hash = str(row.get("block_hash") or "")
            occ_hash = str(row.get("occupancy_hash") or "")
            skey = source_key(row)
            if block_hash:
                block_hashes[block_hash] += 1
                global_block[block_hash].append(patch_ref)
            if occ_hash:
                occ_hashes[occ_hash] += 1
                global_occ[occ_hash].append(patch_ref)
            if skey:
                sources[skey] += 1
                global_source[skey].append(patch_ref)
            non_air = float(row.get("non_air") or 0)
            non_air_values.append(non_air)
            all_non_air.append(non_air)
            labels.update(str(item) for item in row.get("labels") or [])
            crops[str(row.get("crop_kind") or "unknown")] += 1
            splits[str(row.get("split") or "unknown")] += 1
            licenses[license_value(row, export_dir)] += 1

        label_counts.update(labels)
        crop_counts.update(crops)
        split_counts.update(splits)
        license_counts.update(licenses)
        export_summaries.append(
            {
                "export_dir": str(export_dir),
                "patches": len(rows),
                "unique_block_hashes": len(block_hashes),
                "unique_occupancy_hashes": len(occ_hashes),
                "unique_sources": len(sources),
                "duplicate_block_hashes": sum(1 for value in block_hashes.values() if value > 1),
                "duplicate_occupancy_hashes": sum(1 for value in occ_hashes.values() if value > 1),
                "duplicate_sources": sum(1 for value in sources.values() if value > 1),
                "labels": dict(labels.most_common()),
                "crop_kinds": dict(crops.most_common()),
                "splits": dict(splits.most_common()),
                "licenses": dict(licenses.most_common()),
                "non_air_quantiles": quantiles(non_air_values),
                "validation_status": validation.get("status"),
                "validation_error_count": validation.get("error_count"),
            }
        )

    cross_block_dups = {key: refs for key, refs in global_block.items() if len(refs) > 1}
    cross_occ_dups = {key: refs for key, refs in global_occ.items() if len(refs) > 1}
    cross_source_dups = {key: refs for key, refs in global_source.items() if len(refs) > 1}
    return {
        "exports": export_summaries,
        "total_patches": sum(item["patches"] for item in export_summaries),
        "unique_block_hashes": len(global_block),
        "unique_occupancy_hashes": len(global_occ),
        "unique_sources": len(global_source),
        "cross_export_duplicate_block_hashes": len(cross_block_dups),
        "cross_export_duplicate_occupancy_hashes": len(cross_occ_dups),
        "cross_export_duplicate_sources": len(cross_source_dups),
        "cross_export_duplicate_block_examples": list(cross_block_dups.items())[:25],
        "cross_export_duplicate_occupancy_examples": list(cross_occ_dups.items())[:25],
        "labels": dict(label_counts.most_common()),
        "crop_kinds": dict(crop_counts.most_common()),
        "splits": dict(split_counts.most_common()),
        "licenses": dict(license_counts.most_common()),
        "non_air_quantiles": quantiles(all_non_air),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize and cross-dedupe one or more patch export directories.")
    parser.add_argument("export_dir", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    report = summarize_exports([path.resolve() for path in args.export_dir])
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
