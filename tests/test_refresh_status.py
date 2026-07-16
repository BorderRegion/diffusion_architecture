from __future__ import annotations

from cli.refresh_status import run_step


def test_run_step_treats_blocked_code_as_ok_when_allowed() -> None:
    result = run_step("blocked", lambda _args: 1, [], allow_blocked=True)
    assert result["code"] == 1
    assert result["ok"] is True


def test_run_step_can_require_zero() -> None:
    result = run_step("blocked", lambda _args: 1, [], allow_blocked=False)
    assert result["code"] == 1
    assert result["ok"] is False
