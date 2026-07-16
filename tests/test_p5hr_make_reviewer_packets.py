from __future__ import annotations

import csv
import zipfile
from pathlib import Path

from cli.p5hr_make_reviewer_packets import main as make_packets_main


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_make_reviewer_packet_prefills_rater_and_stays_blind(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "review.html").write_text("<html></html>", encoding="utf-8")
    (bundle / "README_REVIEWER.md").write_text("Fill votes_template.csv", encoding="utf-8")
    write_csv(
        bundle / "votes_template.csv",
        ["pair_id", "preferred", "rater", "notes"],
        [
            {"pair_id": "p0", "preferred": "", "rater": "", "notes": ""},
            {"pair_id": "p1", "preferred": "", "rater": "", "notes": ""},
        ],
    )
    out_dir = tmp_path / "packets"
    assert (
        make_packets_main(
            [
                "--reviewer-bundle-dir",
                str(bundle),
                "--template",
                str(bundle / "votes_template.csv"),
                "--out-dir",
                str(out_dir),
                "--reviewer",
                "reviewer A",
            ]
        )
        == 0
    )
    packet = out_dir / "p5hr_blind_pref_reviewer_reviewer_A.zip"
    with zipfile.ZipFile(packet) as zf:
        names = set(zf.namelist())
        rows = list(csv.DictReader(zf.read("votes_reviewer_A.csv").decode("utf-8").splitlines()))
        readme = zf.read("README_REVIEWER.md").decode("utf-8")
    assert "votes_template.csv" not in names
    assert "votes_reviewer_A.csv" in names
    assert "blind_key.csv" not in names
    assert "summary.json" not in names
    assert {row["rater"] for row in rows} == {"reviewer_A"}
    assert "votes_reviewer_A.csv" in readme
