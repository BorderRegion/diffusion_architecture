from __future__ import annotations

import json
from pathlib import Path

from cli.p6_train_action_transformer import main as launcher_main


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_launcher_blocks_when_preflight_not_ready(tmp_path: Path) -> None:
    preflight = tmp_path / "preflight.json"
    out = tmp_path / "out.json"
    write_json(
        preflight,
        {
            "ready_to_launch": False,
            "tokens": "tokens.jsonl",
            "max_length": 4096,
            "batch_size": 4,
            "blocking_items": ["pref missing"],
        },
    )
    assert (
        launcher_main(
            [
                "--tokens",
                "tokens.jsonl",
                "--max-length",
                "4096",
                "--batch-size",
                "4",
                "--preflight",
                str(preflight),
                "--out-json",
                str(out),
                "--out-md",
                str(tmp_path / "out.md"),
            ]
        )
        == 1
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["reason"] == "preflight_not_ready"
    assert payload["training_started"] is False


def test_launcher_requires_acknowledgement_even_after_preflight(tmp_path: Path) -> None:
    preflight = tmp_path / "preflight.json"
    out = tmp_path / "out.json"
    write_json(
        preflight,
        {
            "ready_to_launch": True,
            "tokens": "tokens.jsonl",
            "max_length": 4096,
            "batch_size": 4,
            "blocking_items": [],
        },
    )
    assert (
        launcher_main(
            [
                "--tokens",
                "tokens.jsonl",
                "--max-length",
                "4096",
                "--batch-size",
                "4",
                "--preflight",
                str(preflight),
                "--out-json",
                str(out),
                "--out-md",
                str(tmp_path / "out.md"),
            ]
        )
        == 1
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["reason"] == "release_not_acknowledged"
    assert payload["training_started"] is False
