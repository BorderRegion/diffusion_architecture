from __future__ import annotations

import csv
from pathlib import Path

from data.adapters.minecraft import MinecraftPatchExportAdapter, build_license_ledger, license_status
from tests.test_prepare_manifest import make_fixture_export


def test_license_status() -> None:
    assert license_status("MIT") == "verified"
    assert license_status("unknown") == "unverified"
    assert license_status("missing") == "unverified"


def test_minecraft_adapter_prepares_manifest_and_license_ledger(tmp_path: Path) -> None:
    export = make_fixture_export(tmp_path)
    ledger = tmp_path / "license_ledger.csv"
    adapter = MinecraftPatchExportAdapter(
        export_dir=export,
        out_dir=tmp_path / "manifests",
        version="adapter_v1",
        limit=2,
        seed=123,
        license_ledger_path=ledger,
        thresholds={
            "min_non_air": 1,
            "min_lcc_ratio": 0.5,
            "max_isolated_blocks": 1,
            "max_unsupported_ratio": 1.0,
            "max_terrain_ratio": 1.0,
            "max_vegetation_ratio": 1.0,
            "min_roof_coverage": 0.0,
            "min_height": 1,
        },
    )
    result = adapter.prepare()
    assert result.adapter == "minecraft_patch_export"
    assert result.manifest_path.exists()
    assert result.samples == 1
    assert result.rejected == 1
    assert result.license_ledger_path == ledger
    assert ledger.exists()
    rows = list(csv.DictReader(ledger.open("r", encoding="utf-8")))
    assert rows
    assert rows[0]["license_status"] == "verified"


def test_build_license_ledger_marks_unverified(tmp_path: Path) -> None:
    export = make_fixture_export(tmp_path)
    # Replace one manifest license with unknown to verify the ledger policy.
    manifest = export / "patch_manifest.jsonl"
    rows = manifest.read_text(encoding="utf-8").splitlines()
    rows[0] = rows[0].replace('"license_group": "MIT"', '"license_group": "unknown"').replace('"license": "MIT"', '"license": "unknown"')
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    ledger = build_license_ledger(export, tmp_path / "ledger.csv")
    statuses = {row["license_status"] for row in csv.DictReader(ledger.open("r", encoding="utf-8"))}
    assert "unverified" in statuses
