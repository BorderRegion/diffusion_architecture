from __future__ import annotations

import json
from pathlib import Path

from cli.process_returned_votes import run_step


def test_run_step_reports_exception() -> None:
    def raises(_args):
        raise ValueError("bad")

    result = run_step("bad", raises, [])
    assert result["ok"] is False
    assert result["code"] == 99
    assert "ValueError" in result["error"]


def test_run_step_allows_blocked_code() -> None:
    result = run_step("blocked", lambda _args: 1, [], allow_blocked=True)
    assert result["ok"] is True
    assert result["code"] == 1
