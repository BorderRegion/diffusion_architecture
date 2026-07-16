from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from data.adapters.base import AdapterResult
from data.pipeline.prepare_manifest import prepare_unified_manifest, read_jsonl


def license_status(value: str) -> str:
    normalized = (value or "missing").strip().lower()
    if normalized in {"", "missing", "unknown", "none", "null"}:
        return "unverified"
    return "verified"


def build_license_ledger(export_dir: Path, out_path: Path) -> Path:
    export_dir = Path(export_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in read_jsonl(export_dir / "patch_manifest.jsonl"):
        source_name = str(row.get("source_export_name") or row.get("source_dataset") or row.get("source_format") or "unknown")
        source_format = str(row.get("source_format") or "unknown")
        license_value = str(row.get("license_group", row.get("license", "missing")) or "missing")
        url = str(row.get("source_page") or row.get("url") or "")
        key = (source_name, source_format, license_value, url)
        item = grouped.setdefault(
            key,
            {
                "source_name": source_name,
                "source_format": source_format,
                "license": license_value,
                "license_status": license_status(license_value),
                "url": url,
                "sample_count": 0,
                "split_counts": Counter(),
                "notes": "",
            },
        )
        item["sample_count"] += 1
        item["split_counts"][str(row.get("split", "unknown"))] += 1
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        fieldnames = ["source_name", "source_format", "license", "license_status", "url", "sample_count", "split_counts", "notes"]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for item in sorted(grouped.values(), key=lambda row: (row["license_status"], row["source_name"], row["source_format"])):
            row = dict(item)
            row["split_counts"] = json.dumps(dict(sorted(row["split_counts"].items())), sort_keys=True)
            if row["license_status"] != "verified":
                row["notes"] = "not allowed in formal training until license is resolved"
            writer.writerow(row)
    return out_path


class MinecraftPatchExportAdapter:
    name = "minecraft_patch_export"

    def __init__(
        self,
        export_dir: Path,
        out_dir: Path,
        version: str,
        limit: int = 200,
        seed: int = 20260620,
        allow_unverified_license: bool = False,
        license_ledger_path: Path | None = None,
        thresholds: dict[str, float] | None = None,
    ):
        self.export_dir = Path(export_dir)
        self.out_dir = Path(out_dir)
        self.version = str(version)
        self.limit = int(limit)
        self.seed = int(seed)
        self.allow_unverified_license = bool(allow_unverified_license)
        self.license_ledger_path = Path(license_ledger_path) if license_ledger_path else Path("reports/license_ledger.csv")
        self.thresholds = thresholds

    def prepare(self) -> AdapterResult:
        manifest = prepare_unified_manifest(
            export_dir=self.export_dir,
            out_dir=self.out_dir,
            version=self.version,
            limit=self.limit,
            seed=self.seed,
            allow_unverified_license=self.allow_unverified_license,
            thresholds=self.thresholds,
        )
        ledger_path = build_license_ledger(self.export_dir, self.license_ledger_path)
        return AdapterResult(
            adapter=self.name,
            manifest_path=self.out_dir / self.version / "manifest.json",
            samples=len(manifest["samples"]),
            rejected=len(manifest["rejected"]),
            content_hash=str(manifest["content_hash"]),
            license_ledger_path=ledger_path,
        )
