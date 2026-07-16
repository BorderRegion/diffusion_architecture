from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import pytest

from cli.p5hr_import_reviewer_votes import main as import_votes_main


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["pair_id", "preferred", "rater", "notes"])
        writer.writeheader()
        writer.writerows(rows)


def write_key(path: Path, pair_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["pair_id", "a_method", "a_id", "b_method", "b_id"])
        writer.writeheader()
        for pair_id in pair_ids:
            writer.writerow({"pair_id": pair_id, "a_method": "ours_learning", "a_id": "o", "b_method": "proc_complete_box", "b_id": "b"})


def test_import_reviewer_zip_extracts_only_vote_csv(tmp_path: Path) -> None:
    source_csv = tmp_path / "votes_reviewer_001.csv"
    write_csv(source_csv, [{"pair_id": "p0", "preferred": "A", "rater": "reviewer_001", "notes": ""}])
    packet = tmp_path / "packet.zip"
    with zipfile.ZipFile(packet, "w") as zf:
        zf.write(source_csv, "votes_reviewer_001.csv")
        zf.writestr("review.html", "<html></html>")
    out_dir = tmp_path / "out"
    summary = tmp_path / "summary.json"
    key = tmp_path / "key.csv"
    write_key(key, ["p0"])
    assert import_votes_main([str(packet), "--out-dir", str(out_dir), "--summary-out", str(summary), "--key", str(key)]) == 0
    assert (out_dir / "votes_reviewer_001.csv").exists()
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["imports"][0]["rows"] == 1
    assert payload["imports"][0]["raters"] == ["reviewer_001"]
    assert payload["imports"][0]["complete"] is True


def test_import_reviewer_zip_rejects_key(tmp_path: Path) -> None:
    source_csv = tmp_path / "votes_reviewer_001.csv"
    write_csv(source_csv, [{"pair_id": "p0", "preferred": "A", "rater": "reviewer_001", "notes": ""}])
    packet = tmp_path / "packet.zip"
    with zipfile.ZipFile(packet, "w") as zf:
        zf.write(source_csv, "votes_reviewer_001.csv")
        zf.writestr("blind_key.csv", "pair_id,a_method\n")
    with pytest.raises(ValueError):
        import_votes_main([str(packet), "--out-dir", str(tmp_path / "out"), "--no-key-check"])


def test_import_rejects_incomplete_votes_by_default(tmp_path: Path) -> None:
    source_csv = tmp_path / "votes_reviewer_001.csv"
    write_csv(
        source_csv,
        [
            {"pair_id": "p0", "preferred": "A", "rater": "reviewer_001", "notes": ""},
            {"pair_id": "p1", "preferred": "", "rater": "reviewer_001", "notes": ""},
        ],
    )
    key = tmp_path / "key.csv"
    write_key(key, ["p0", "p1"])
    with pytest.raises(ValueError):
        import_votes_main([str(source_csv), "--out-dir", str(tmp_path / "out"), "--key", str(key)])
    summary = tmp_path / "summary.json"
    assert (
        import_votes_main(
            [
                str(source_csv),
                "--out-dir",
                str(tmp_path / "out"),
                "--key",
                str(key),
                "--allow-incomplete",
                "--summary-out",
                str(summary),
            ]
        )
        == 0
    )
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["imports"][0]["complete"] is False
    assert payload["imports"][0]["missing_preferred"] == 1


def test_import_rejects_unknown_and_duplicate_pairs(tmp_path: Path) -> None:
    source_csv = tmp_path / "votes_reviewer_001.csv"
    write_csv(
        source_csv,
        [
            {"pair_id": "p0", "preferred": "A", "rater": "reviewer_001", "notes": ""},
            {"pair_id": "p0", "preferred": "B", "rater": "reviewer_001", "notes": ""},
            {"pair_id": "unknown", "preferred": "A", "rater": "reviewer_001", "notes": ""},
        ],
    )
    key = tmp_path / "key.csv"
    write_key(key, ["p0"])
    with pytest.raises(ValueError):
        import_votes_main([str(source_csv), "--out-dir", str(tmp_path / "out"), "--key", str(key), "--allow-incomplete"])
