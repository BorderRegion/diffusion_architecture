from __future__ import annotations

import json
from pathlib import Path

from cli.p6_artifact_manifest import main as manifest_main


def test_p6_artifact_manifest_records_hashes(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_text(json.dumps({"pass": True, "count": 3}), encoding="utf-8")
    out = tmp_path / "manifest.json"
    assert (
        manifest_main(
            [
                "--artifact",
                str(artifact),
                "--out-json",
                str(out),
                "--out-md",
                str(tmp_path / "manifest.md"),
            ]
        )
        == 0
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["pass"] is True
    assert payload["artifact_count"] == 1
    assert payload["artifacts"][0]["sha256"]
    assert payload["artifacts"][0]["summary"] == {"count": 3, "pass": True}


def test_p6_artifact_manifest_fails_missing(tmp_path: Path) -> None:
    out = tmp_path / "manifest.json"
    assert (
        manifest_main(
            [
                "--artifact",
                str(tmp_path / "missing.json"),
                "--out-json",
                str(out),
                "--out-md",
                str(tmp_path / "manifest.md"),
            ]
        )
        == 1
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["missing_count"] == 1
