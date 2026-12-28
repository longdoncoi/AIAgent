"""Regression tests for strict validation of policies.yaml."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agentic.core.errors import ConfigurationError
from src.agentic.safety.policy import PolicyManager

_VALID_POLICY = """
version: "1.0"
tools:
  repo_read_file:
    risk_level: low
    description: "Read a file"
    require_approval: false
    timeout_seconds: 10
agent_allowlist:
  coding_agent: [repo_read_file]
guardrails:
  max_output_tokens: 2048
  block_prompt_injection: true
  mask_pii: true
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "policies.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_policy_is_loaded_and_normalized(tmp_path: Path) -> None:
    manager = PolicyManager(policy_path=_write(tmp_path, _VALID_POLICY))
    assert manager.get_tool_risk("repo_read_file") == "low"
    assert manager.is_approval_required("repo_read_file") is False
    assert manager.get_tool_timeout("repo_read_file") == 10
    assert manager.get_agent_tools("coding") == ["repo_read_file"]
    assert manager.get_guardrails_config()["max_output_tokens"] == 2048


@pytest.mark.parametrize(
    "mutation",
    [
        # Unknown risk level must never silently become a low-risk tool.
        'risk_level: critical\n    require_approval: false',
        # String booleans are config bugs, not approvals.
        'risk_level: high\n    require_approval: "false"',
        # Unknown tool fields are rejected instead of being ignored.
        'risk_level: high\n    require_approval: true\n    sandbox: none',
        # Timeouts must be positive and bounded.
        'risk_level: low\n    require_approval: false\n    timeout_seconds: -5',
    ],
)
def test_invalid_tool_policy_is_rejected(tmp_path: Path, mutation: str) -> None:
    text = (
        "tools:\n"
        "  repo_read_file:\n"
        f"    {mutation}\n"
        "agent_allowlist:\n"
        "  coding_agent: [repo_read_file]\n"
        "guardrails:\n"
        "  max_output_tokens: 2048\n"
    )
    with pytest.raises(ConfigurationError, match="validate policy file"):
        PolicyManager(policy_path=_write(tmp_path, text))


def test_unknown_top_level_section_is_rejected(tmp_path: Path) -> None:
    text = _VALID_POLICY + "\ntoolz:\n  typo_tool:\n    risk_level: low\n"
    with pytest.raises(ConfigurationError, match="validate policy file"):
        PolicyManager(policy_path=_write(tmp_path, text))


def test_hot_reload_keeps_last_known_good_on_invalid_schema(tmp_path: Path) -> None:
    path = _write(tmp_path, _VALID_POLICY)
    manager = PolicyManager(policy_path=path)
    path.write_text(
        "tools:\n  repo_read_file:\n    risk_level: super-critical\n",
        encoding="utf-8",
    )
    # Force mtime visibility even on coarse filesystem clocks.
    manager._mtime_ns -= 1
    assert manager.get_tool_risk("repo_read_file") == "low"
    assert manager.policy_data["tools"]["repo_read_file"]["risk_level"] == "low"
