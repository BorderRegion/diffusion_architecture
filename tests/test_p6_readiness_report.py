from __future__ import annotations

import json
from pathlib import Path

from cli.p6_readiness_report import main as readiness_main


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def write_inputs(tmp_path: Path, *, release_allowed: bool) -> dict[str, Path]:
    paths = {
        "guard": tmp_path / "guard.json",
        "smoke": tmp_path / "smoke.json",
        "validation": tmp_path / "validation.json",
        "dataset": tmp_path / "dataset.json",
        "length": tmp_path / "length.json",
        "replay": tmp_path / "replay.json",
    }
    write_json(paths["guard"], {"release_allowed": release_allowed, "blocking_items": [] if release_allowed else ["pref missing"]})
    write_json(paths["smoke"], {"pass": True})
    write_json(paths["validation"], {"pass": True})
    write_json(paths["dataset"], {"pass": True})
    write_json(paths["length"], {"coverage": {"4096": {"covered_ratio": 1.0, "truncated": 0}}})
    write_json(
        paths["replay"],
        {
            "rows": [
                {
                    "token_source_exact": True,
                    "schematic_roundtrip_match": True,
                    "score": {"score": 0.9},
                }
            ]
        },
    )
    return paths


def run_readiness(tmp_path: Path, paths: dict[str, Path]) -> int:
    return readiness_main(
        [
            "--release-guard",
            str(paths["guard"]),
            "--deterministic-smoke",
            str(paths["smoke"]),
            "--token-validation",
            str(paths["validation"]),
            "--dataset-smoke",
            str(paths["dataset"]),
            "--length-report",
            str(paths["length"]),
            "--token-replay",
            str(paths["replay"]),
            "--out-json",
            str(tmp_path / "readiness.json"),
            "--out-md",
            str(tmp_path / "readiness.md"),
        ]
    )


def test_readiness_blocks_when_release_guard_blocks(tmp_path: Path) -> None:
    paths = write_inputs(tmp_path, release_allowed=False)
    assert run_readiness(tmp_path, paths) == 1
    payload = json.loads((tmp_path / "readiness.json").read_text(encoding="utf-8"))
    assert payload["deterministic_data_ready"] is True
    assert payload["ready_for_training"] is False
    assert payload["blocking_items"] == ["pref missing"]


def test_readiness_passes_when_release_and_data_ready(tmp_path: Path) -> None:
    paths = write_inputs(tmp_path, release_allowed=True)
    assert run_readiness(tmp_path, paths) == 0
    payload = json.loads((tmp_path / "readiness.json").read_text(encoding="utf-8"))
    assert payload["ready_for_training"] is True
    assert payload["blocking_items"] == []
