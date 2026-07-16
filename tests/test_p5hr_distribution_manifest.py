from __future__ import annotations

import json
import zipfile
from pathlib import Path

from cli.p5hr_distribution_manifest import main as manifest_main


def make_zip(path: Path, files: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)


def test_distribution_manifest_classifies_reviewer_and_coordinator(tmp_path: Path) -> None:
    reviewer = tmp_path / "reviewer.zip"
    coordinator = tmp_path / "coordinator.zip"
    make_zip(reviewer, {"README_REVIEWER.md": "read", "votes_r1.csv": "pair_id,preferred,rater,notes\n"})
    make_zip(coordinator, {"README_COORDINATOR.md": "coord", "blind_key.csv": "pair_id\n", "summary.json": "{}"})
    out = tmp_path / "manifest.json"
    assert (
        manifest_main(
            [
                "--zip",
                str(reviewer),
                "--zip",
                str(coordinator),
                "--out-json",
                str(out),
                "--out-md",
                str(tmp_path / "manifest.md"),
            ]
        )
        == 0
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["package_count"] == 2
    assert payload["reviewer_safe_count"] == 1
    assert payload["coordinator_count"] == 1
