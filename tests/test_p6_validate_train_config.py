from __future__ import annotations

import json
from pathlib import Path

from cli.p6_validate_train_config import main as validate_config_main, read_simple_yaml


def test_read_simple_yaml_nested(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("seed: 1\ndata:\n  max_length: 4096\n  amp: false\n", encoding="utf-8")
    payload = read_simple_yaml(path)
    assert payload["seed"] == 1
    assert payload["data"]["max_length"] == 4096
    assert payload["data"]["amp"] is False


def test_validate_train_config_blocks_when_readiness_blocks(tmp_path: Path) -> None:
    tokens = tmp_path / "tokens.jsonl"
    tokens.write_text("{}\n", encoding="utf-8")
    readiness = tmp_path / "readiness.json"
    release = tmp_path / "release.json"
    length = tmp_path / "length.json"
    readiness.write_text(json.dumps({"ready_for_training": False}), encoding="utf-8")
    release.write_text(json.dumps({"release_allowed": False}), encoding="utf-8")
    length.write_text(json.dumps({"coverage": {"4096": {"truncated": 0, "covered_ratio": 1.0}}}), encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(
        f"""seed: 1
data:
  tokens: {tokens}
  max_length: 4096
  batch_size: 4
model:
  type: action_transformer
train:
  max_steps: 1
guards:
  readiness: {readiness}
  release_guard: {release}
  length_report: {length}
""",
        encoding="utf-8",
    )
    out = tmp_path / "out.json"
    assert validate_config_main(["--config", str(config), "--out-json", str(out), "--out-md", str(tmp_path / "out.md")]) == 1
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["valid_for_launch"] is False
    assert any(item.startswith("readiness_ready_for_training") for item in payload["blocking_items"])
