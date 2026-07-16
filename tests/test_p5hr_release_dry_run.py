from __future__ import annotations

import csv
import json
from pathlib import Path

from cli.p5hr_release_dry_run import preferred_for, write_synthetic_votes


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_preferred_for_selects_ours_or_baseline() -> None:
    a_ours = {"a_method": "ours_learning", "b_method": "proc_complete_box"}
    b_ours = {"a_method": "proc_complete_box", "b_method": "ours_learning"}
    assert preferred_for(a_ours, "ours_learning", "pass") == "A"
    assert preferred_for(b_ours, "ours_learning", "pass") == "B"
    assert preferred_for(a_ours, "ours_learning", "fail") == "B"
    assert preferred_for(b_ours, "ours_learning", "fail") == "A"


def test_write_synthetic_votes(tmp_path: Path) -> None:
    key = tmp_path / "key.csv"
    votes_dir = tmp_path / "votes"
    write_csv(
        key,
        ["pair_id", "a_method", "a_id", "b_method", "b_id"],
        [
            {"pair_id": "p0", "a_method": "ours_learning", "a_id": "o0", "b_method": "proc_complete_box", "b_id": "b0"},
            {"pair_id": "p1", "a_method": "proc_complete_box", "a_id": "b1", "b_method": "ours_learning", "b_id": "o1"},
        ],
    )
    out = write_synthetic_votes(key, votes_dir, "ours_learning", "pass", "dry")
    rows = list(csv.DictReader(out.open("r", encoding="utf-8", newline="")))
    assert [row["preferred"] for row in rows] == ["A", "B"]
    assert {row["rater"] for row in rows} == {"dry"}
