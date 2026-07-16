from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cli.p5hr_dedup_scan import main as dedup_main
from cli.p5hr_prepare_verified import main as prepare_verified_main
from cli.p5hr_stability import main as stability_main
from data.schema import validate_manifest
from structure.metrics.diversity import diversity_metrics, originality_metrics
from structure.metrics.fidelity import fidelity_metrics, fidelity_score


def test_fidelity_and_diversity_metrics() -> None:
    a = np.zeros((8, 8, 8), dtype=bool)
    b = np.zeros_like(a)
    a[1:4, 0:4, 1:4] = True
    b[1:4, 0:4, 1:4] = True
    c = np.zeros_like(a)
    c[4:7, 0:4, 4:7] = True
    metrics = fidelity_metrics(a, b)
    assert metrics["voxel_iou"] == 1.0
    assert fidelity_score(metrics) == 1.0
    div = diversity_metrics([a, b, c])
    assert div["pairs"] == 3.0
    assert div["pairwise_distance_mean"] > 0.0
    orig = originality_metrics([c], [a, b])
    assert orig["nearest_neighbor_distance_min"] > 0.0


def test_prepare_verified_manifest_and_dedup(tmp_path: Path) -> None:
    out_dir = tmp_path / "manifests"
    report = tmp_path / "report.md"
    report_json = tmp_path / "report.json"
    ledger = tmp_path / "ledger.csv"
    code = prepare_verified_main(
        [
            "--out-dir",
            str(out_dir),
            "--version",
            "test_verified",
            "--count",
            "16",
            "--seed",
            "123",
            "--target-train",
            "8",
            "--target-val",
            "2",
            "--target-test",
            "2",
            "--report",
            str(report),
            "--report-json",
            str(report_json),
            "--ledger",
            str(ledger),
        ]
    )
    assert code == 0
    manifest_path = out_dir / "test_verified" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert validate_manifest(manifest).ok
    assert manifest["splits"]["train"] >= 8
    assert ledger.exists()
    dedup_out = tmp_path / "dedup.json"
    dedup_code = dedup_main(["--manifest", str(manifest_path), "--out", str(dedup_out)])
    assert dedup_code == 0
    dedup = json.loads(dedup_out.read_text(encoding="utf-8"))
    assert dedup["pass"] is True


def test_stability_cli(tmp_path: Path) -> None:
    out = tmp_path / "stability.json"
    code = stability_main(
        [
            "--out",
            str(out),
            "--seeds",
            "4",
            "--pass-ratio",
            "0.5",
            "--min-wall-continuity",
            "0.1",
            "--min-floor-continuity",
            "0.1",
            "--min-roof-coverage",
            "0.1",
        ]
    )
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["count"] == 4
    assert "gate4_prime_pass" in payload
