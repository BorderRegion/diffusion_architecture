from __future__ import annotations

import csv
import json
from pathlib import Path

from cli.p5hr_collect_blind_votes import main as collect_blind_votes_main
from cli.p5hr_summarize_blind_pref import main as summarize_blind_main
from cli.p5hr_vote_status import main as vote_status_main


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_blind_preference_summary_passes_threshold(tmp_path: Path) -> None:
    key = tmp_path / "key.csv"
    votes = tmp_path / "votes.csv"
    out = tmp_path / "out.json"
    write_csv(
        key,
        ["pair_id", "a_method", "a_id", "b_method", "b_id"],
        [
            {"pair_id": "p0", "a_method": "ours_learning", "a_id": "o0", "b_method": "proc_complete_box", "b_id": "b0"},
            {"pair_id": "p1", "a_method": "proc_complete_box", "a_id": "b1", "b_method": "ours_learning", "b_id": "o1"},
            {"pair_id": "p2", "a_method": "ours_learning", "a_id": "o2", "b_method": "proc_complete_box", "b_id": "b2"},
        ],
    )
    write_csv(
        votes,
        ["pair_id", "preferred", "rater", "notes"],
        [
            {"pair_id": "p0", "preferred": "a", "rater": "r", "notes": ""},
            {"pair_id": "p1", "preferred": "b", "rater": "r", "notes": ""},
            {"pair_id": "p2", "preferred": "a", "rater": "r", "notes": ""},
        ],
    )
    assert summarize_blind_main(["--key", str(key), "--votes", str(votes), "--out", str(out), "--threshold", "0.6"]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["pass"] is True
    assert payload["preference_rate"] == 1.0
    assert payload["pair_preference_rate"] == 1.0
    assert payload["pair_majority_pass"] is True


def test_blind_preference_empty_votes_fail(tmp_path: Path) -> None:
    key = tmp_path / "key.csv"
    votes = tmp_path / "votes.csv"
    out = tmp_path / "out.json"
    write_csv(key, ["pair_id", "a_method", "a_id", "b_method", "b_id"], [])
    write_csv(votes, ["pair_id", "preferred", "rater", "notes"], [])
    assert summarize_blind_main(["--key", str(key), "--votes", str(votes), "--out", str(out)]) == 1
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["pass"] is False
    assert payload["pair_majority_pass"] is False


def test_blind_preference_pair_majority_blocks_overweighted_pair(tmp_path: Path) -> None:
    key = tmp_path / "key.csv"
    votes = tmp_path / "votes.csv"
    out = tmp_path / "out.json"
    write_csv(
        key,
        ["pair_id", "a_method", "a_id", "b_method", "b_id"],
        [
            {"pair_id": "p0", "a_method": "ours_learning", "a_id": "o0", "b_method": "proc_complete_box", "b_id": "b0"},
            {"pair_id": "p1", "a_method": "ours_learning", "a_id": "o1", "b_method": "proc_complete_box", "b_id": "b1"},
            {"pair_id": "p2", "a_method": "proc_complete_box", "a_id": "b2", "b_method": "ours_learning", "b_id": "o2"},
        ],
    )
    write_csv(
        votes,
        ["pair_id", "preferred", "rater", "notes"],
        [
            {"pair_id": "p0", "preferred": "A", "rater": "r0", "notes": ""},
            {"pair_id": "p0", "preferred": "A", "rater": "r1", "notes": ""},
            {"pair_id": "p0", "preferred": "A", "rater": "r2", "notes": ""},
            {"pair_id": "p1", "preferred": "B", "rater": "r0", "notes": ""},
            {"pair_id": "p2", "preferred": "A", "rater": "r0", "notes": ""},
        ],
    )
    assert summarize_blind_main(["--key", str(key), "--votes", str(votes), "--out", str(out), "--threshold", "0.6"]) == 1
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["vote_preference_pass"] is True
    assert payload["preference_rate"] == 0.6
    assert payload["pair_preference_rate"] == 1 / 3
    assert payload["pair_majority_pass"] is False
    assert payload["pass"] is False


def test_collect_blind_votes_from_multiple_reviewers(tmp_path: Path) -> None:
    key = tmp_path / "key.csv"
    votes_dir = tmp_path / "votes"
    votes_dir.mkdir()
    aggregate = tmp_path / "aggregate.csv"
    summary = tmp_path / "summary.json"
    write_csv(
        key,
        ["pair_id", "a_method", "a_id", "b_method", "b_id"],
        [
            {"pair_id": "p0", "a_method": "ours_learning", "a_id": "o0", "b_method": "proc_complete_box", "b_id": "b0"},
            {"pair_id": "p1", "a_method": "proc_complete_box", "a_id": "b1", "b_method": "ours_learning", "b_id": "o1"},
        ],
    )
    write_csv(
        votes_dir / "reviewer_alpha.csv",
        ["pair_id", "preferred", "rater", "notes"],
        [
            {"pair_id": "p0", "preferred": "A", "rater": "", "notes": ""},
            {"pair_id": "p1", "preferred": "B", "rater": "", "notes": ""},
        ],
    )
    write_csv(
        votes_dir / "reviewer_beta.csv",
        ["pair_id", "preferred", "rater", "notes"],
        [
            {"pair_id": "p0", "preferred": "tie", "rater": "beta", "notes": ""},
            {"pair_id": "p1", "preferred": "B", "rater": "beta", "notes": ""},
        ],
    )
    assert (
        collect_blind_votes_main(
            [
                "--key",
                str(key),
                "--votes-dir",
                str(votes_dir),
                "--aggregate-out",
                str(aggregate),
                "--summary-out",
                str(summary),
                "--min-raters",
                "2",
                "--require-complete",
            ]
        )
        == 0
    )
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["valid"] is True
    assert payload["usable_votes"] == 4
    assert payload["valid_rater_count"] == 2
    rows = list(csv.DictReader(aggregate.open("r", encoding="utf-8", newline="")))
    assert {row["rater"] for row in rows} == {"reviewer_alpha", "beta"}


def test_collect_blind_votes_rejects_duplicate_rater_pair(tmp_path: Path) -> None:
    key = tmp_path / "key.csv"
    votes_dir = tmp_path / "votes"
    votes_dir.mkdir()
    aggregate = tmp_path / "aggregate.csv"
    summary = tmp_path / "summary.json"
    write_csv(
        key,
        ["pair_id", "a_method", "a_id", "b_method", "b_id"],
        [{"pair_id": "p0", "a_method": "ours_learning", "a_id": "o0", "b_method": "proc_complete_box", "b_id": "b0"}],
    )
    write_csv(
        votes_dir / "reviewer_alpha.csv",
        ["pair_id", "preferred", "rater", "notes"],
        [
            {"pair_id": "p0", "preferred": "A", "rater": "", "notes": ""},
            {"pair_id": "p0", "preferred": "B", "rater": "", "notes": ""},
        ],
    )
    assert (
        collect_blind_votes_main(
            [
                "--key",
                str(key),
                "--votes-dir",
                str(votes_dir),
                "--aggregate-out",
                str(aggregate),
                "--summary-out",
                str(summary),
                "--require-complete",
            ]
        )
        == 1
    )
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["valid"] is False
    assert payload["duplicate_vote_count"] == 1


def test_vote_status_reports_waiting_for_reviewers(tmp_path: Path) -> None:
    key = tmp_path / "key.csv"
    votes_dir = tmp_path / "votes"
    votes_dir.mkdir()
    out_json = tmp_path / "status.json"
    out_md = tmp_path / "status.md"
    write_csv(
        key,
        ["pair_id", "a_method", "a_id", "b_method", "b_id"],
        [{"pair_id": "p0", "a_method": "ours_learning", "a_id": "o0", "b_method": "proc_complete_box", "b_id": "b0"}],
    )
    assert (
        vote_status_main(
            [
                "--key",
                str(key),
                "--votes-dir",
                str(votes_dir),
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
            ]
        )
        == 1
    )
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["status"] == "WAITING_FOR_REVIEWERS"
    assert payload["covered_pairs"] == 0


def test_vote_status_reports_ready_to_finalize(tmp_path: Path) -> None:
    key = tmp_path / "key.csv"
    votes_dir = tmp_path / "votes"
    votes_dir.mkdir()
    out_json = tmp_path / "status.json"
    out_md = tmp_path / "status.md"
    write_csv(
        key,
        ["pair_id", "a_method", "a_id", "b_method", "b_id"],
        [{"pair_id": "p0", "a_method": "ours_learning", "a_id": "o0", "b_method": "proc_complete_box", "b_id": "b0"}],
    )
    write_csv(
        votes_dir / "reviewer_alpha.csv",
        ["pair_id", "preferred", "rater", "notes"],
        [{"pair_id": "p0", "preferred": "A", "rater": "", "notes": ""}],
    )
    assert (
        vote_status_main(
            [
                "--key",
                str(key),
                "--votes-dir",
                str(votes_dir),
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
            ]
        )
        == 0
    )
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["status"] == "READY_TO_FINALIZE"
    assert payload["finalization_command"].startswith("PYTHONPATH=.")
