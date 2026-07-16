from __future__ import annotations

import json
from pathlib import Path

from cli.status_snapshot import main as snapshot_main


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_status_snapshot_reports_preference_blocker(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    write_json(Path("reports/p5hr_gate_report.json"), {"overall_pass": False, "p6_training_release": False})
    write_json(Path("reports/p5hr_pref_eval.json"), {"pass": False, "preference_rate": 0.0, "pair_preference_rate": 0.0, "pair_majority_pass": False})
    write_json(Path("reports/p5hr_blind_pref/vote_status.json"), {"status": "WAITING_FOR_REVIEWERS", "covered_pairs": 0, "key_pairs": 30})
    write_json(Path("reports/p5hr_coordinator_handoff.json"), {"status": "WAITING_FOR_REVIEWERS", "ready_to_finalize": False, "ready_to_release_p6": False})
    write_json(Path("reports/p6_release_guard.json"), {"release_allowed": False, "blocking_items": ["pref missing"]})
    write_json(Path("reports/p6_readiness_report.json"), {"ready_for_training": False, "release_allowed": False, "deterministic_data_ready": True})
    write_json(Path("reports/p6_train_preflight.json"), {"ready_to_launch": False, "dry_run_only": True, "blocking_items": ["not ready"]})
    write_json(Path("reports/p6_train_config_validation.json"), {"valid_for_launch": False})
    write_json(Path("reports/p6_train_action_transformer_blocked.json"), {"launch_allowed": False, "training_started": False, "reason": "preflight_not_ready"})
    write_json(Path("reports/p6_artifact_manifest.json"), {"pass": True, "artifact_count": 10, "missing_count": 0})
    assert snapshot_main(["--out-json", "reports/status_snapshot.json", "--out-md", "reports/status_snapshot.md"]) == 1
    payload = json.loads(Path("reports/status_snapshot.json").read_text(encoding="utf-8"))
    assert payload["overall_status"] == "BLOCKED_WAITING_FOR_PREFERENCE"
    assert payload["p6"]["deterministic_data_ready"] is True
    assert payload["p6"]["artifacts"] == {"artifact_count": 10, "missing_count": 0, "pass": True}
    assert payload["p6"]["training_started"] is False
    assert any("Vote collection" in item for item in payload["blocking_summary"])
    assert "process_returned_votes" in payload["next_commands"]
