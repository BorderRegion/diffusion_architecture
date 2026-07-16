from __future__ import annotations

import json
from pathlib import Path

from cli.p6_release_guard import main as release_guard_main


def write_gate(path: Path, *, overall: bool, release: bool) -> None:
    payload = {
        "overall_pass": overall,
        "p6_training_release": release,
        "gates": {
            "G5' paired preference": {
                "pass": overall,
                "blocker": "paired human preference votes are missing or below threshold",
            }
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_p6_release_guard_blocks_failed_gate(tmp_path: Path) -> None:
    gate = tmp_path / "gate.json"
    out_json = tmp_path / "guard.json"
    out_md = tmp_path / "guard.md"
    write_gate(gate, overall=False, release=False)
    assert release_guard_main(["--gate", str(gate), "--out-json", str(out_json), "--out-md", str(out_md)]) == 1
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["release_allowed"] is False
    assert "G5' paired preference" in payload["blocking_items"][0]


def test_p6_release_guard_allows_passed_gate(tmp_path: Path) -> None:
    gate = tmp_path / "gate.json"
    out_json = tmp_path / "guard.json"
    out_md = tmp_path / "guard.md"
    write_gate(gate, overall=True, release=True)
    assert release_guard_main(["--gate", str(gate), "--out-json", str(out_json), "--out-md", str(out_md)]) == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["release_allowed"] is True
    assert payload["blocking_items"] == []
