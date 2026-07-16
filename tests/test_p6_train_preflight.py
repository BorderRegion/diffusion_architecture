from __future__ import annotations

import json
from pathlib import Path

from cli.p6_train_preflight import main as preflight_main


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_preflight_blocks_when_readiness_blocks(tmp_path: Path) -> None:
    readiness = tmp_path / "readiness.json"
    tokens = tmp_path / "tokens.jsonl"
    length = tmp_path / "length.json"
    out_json = tmp_path / "preflight.json"
    out_md = tmp_path / "preflight.md"
    write_json(readiness, {"ready_for_training": False, "release_allowed": False, "deterministic_data_ready": True, "blocking_items": ["pref missing"]})
    tokens.write_text("{}\n", encoding="utf-8")
    write_json(length, {"coverage": {"4096": {"covered_ratio": 1.0, "truncated": 0}}})
    assert (
        preflight_main(
            [
                "--readiness",
                str(readiness),
                "--tokens",
                str(tokens),
                "--length-report",
                str(length),
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
            ]
        )
        == 1
    )
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["ready_to_launch"] is False
    assert payload["checks"][0]["name"] == "readiness_ready_for_training"
    assert payload["checks"][0]["pass"] is False


def test_preflight_passes_when_readiness_and_data_pass(tmp_path: Path) -> None:
    readiness = tmp_path / "readiness.json"
    tokens = tmp_path / "tokens.jsonl"
    length = tmp_path / "length.json"
    out_json = tmp_path / "preflight.json"
    out_md = tmp_path / "preflight.md"
    write_json(readiness, {"ready_for_training": True, "release_allowed": True, "deterministic_data_ready": True})
    tokens.write_text("{}\n", encoding="utf-8")
    write_json(length, {"coverage": {"4096": {"covered_ratio": 1.0, "truncated": 0}}})
    assert (
        preflight_main(
            [
                "--readiness",
                str(readiness),
                "--tokens",
                str(tokens),
                "--length-report",
                str(length),
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
            ]
        )
        == 0
    )
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["ready_to_launch"] is True
    assert "p6_train_action_transformer" in payload["future_train_command"]
