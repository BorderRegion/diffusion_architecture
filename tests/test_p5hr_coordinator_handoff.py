from __future__ import annotations

import json
from pathlib import Path

from cli.p5hr_coordinator_handoff import main as handoff_main


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_coordinator_handoff_reports_waiting_state(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle.json"
    packets = tmp_path / "packets.json"
    status = tmp_path / "status.json"
    pref = tmp_path / "pref.json"
    gate = tmp_path / "gate.json"
    out_json = tmp_path / "handoff.json"
    out_md = tmp_path / "handoff.md"
    write_json(bundle, {"reviewer_zip": "reviewer.zip", "coordinator_zip": "coord.zip"})
    write_json(packets, {"packet_count": 1, "packets": [{"reviewer": "r1", "zip": "r1.zip", "pairs": 30}]})
    write_json(status, {"status": "WAITING_FOR_REVIEWERS", "covered_pairs": 0, "key_pairs": 30, "valid_rater_count": 0, "usable_votes": 0, "valid": False})
    write_json(pref, {"threshold": 0.6, "pass": False, "preference_rate": 0.0, "pair_preference_rate": 0.0})
    write_json(gate, {"overall_pass": False, "p6_training_release": False})
    assert (
        handoff_main(
            [
                "--bundle-summary",
                str(bundle),
                "--packet-summary",
                str(packets),
                "--vote-status",
                str(status),
                "--pref-eval",
                str(pref),
                "--gate-report",
                str(gate),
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
    assert payload["vote_status"]["missing_pairs"] == 30
    assert payload["ready_to_finalize"] is False
    assert payload["ready_to_release_p6"] is False
    assert "r1.zip" in out_md.read_text(encoding="utf-8")
    assert "p5hr_import_reviewer_votes" in out_md.read_text(encoding="utf-8")


def test_coordinator_handoff_can_report_release_ready(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle.json"
    packets = tmp_path / "packets.json"
    status = tmp_path / "status.json"
    pref = tmp_path / "pref.json"
    gate = tmp_path / "gate.json"
    out_json = tmp_path / "handoff.json"
    out_md = tmp_path / "handoff.md"
    write_json(bundle, {})
    write_json(packets, {})
    write_json(status, {"status": "READY_TO_FINALIZE", "covered_pairs": 30, "key_pairs": 30, "valid_rater_count": 1, "usable_votes": 30, "valid": True})
    write_json(pref, {"threshold": 0.6, "pass": True, "preference_rate": 0.7, "pair_preference_rate": 0.7})
    write_json(gate, {"overall_pass": True, "p6_training_release": True})
    assert (
        handoff_main(
            [
                "--bundle-summary",
                str(bundle),
                "--packet-summary",
                str(packets),
                "--vote-status",
                str(status),
                "--pref-eval",
                str(pref),
                "--gate-report",
                str(gate),
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
            ]
        )
        == 0
    )
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["ready_to_finalize"] is True
    assert payload["ready_to_release_p6"] is True
