from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

from cli.p5hr_package_blind_pref import main as package_blind_pref_main


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n")


def test_package_blind_pref_keeps_reviewer_bundle_blind(tmp_path: Path) -> None:
    blind = tmp_path / "blind"
    ours = tmp_path / "ours"
    baseline = tmp_path / "baseline"
    out = tmp_path / "bundle"
    blind.mkdir()
    (blind / "review.html").write_text("<img src='reports/p5hr_learning_generate_plot/a.png'>", encoding="utf-8")
    write_csv(blind / "votes_template.csv", ["pair_id", "preferred", "rater", "notes"], [{"pair_id": "p0", "preferred": "", "rater": "", "notes": ""}])
    write_csv(blind / "blind_key.csv", ["pair_id", "a_method", "a_id", "b_method", "b_id"], [{"pair_id": "p0", "a_method": "ours", "a_id": "o", "b_method": "base", "b_id": "b"}])
    (blind / "summary.json").write_text(json.dumps({"pairs": 1}), encoding="utf-8")
    make_png(ours / "a.png")
    make_png(baseline / "b.png")

    assert (
        package_blind_pref_main(
            [
                "--blind-dir",
                str(blind),
                "--ours-dir",
                str(ours),
                "--baseline-dir",
                str(baseline),
                "--out-dir",
                str(out),
            ]
        )
        == 0
    )
    reviewer_zip = out / "p5hr_blind_pref_reviewer.zip"
    coordinator_zip = out / "p5hr_blind_pref_coordinator.zip"
    with zipfile.ZipFile(reviewer_zip) as zf:
        names = set(zf.namelist())
        reviewer_readme = zf.read("README_REVIEWER.md").decode("utf-8")
    assert "blind_key.csv" not in names
    assert "summary.json" not in names
    assert "README_REVIEWER.md" in names
    assert "README_COORDINATOR.md" not in names
    assert "blind_key" not in reviewer_readme
    assert "coordinator" not in reviewer_readme.lower()
    with zipfile.ZipFile(coordinator_zip) as zf:
        names = set(zf.namelist())
    assert "blind_key.csv" in names
    assert "summary.json" in names
    assert "README_COORDINATOR.md" in names
