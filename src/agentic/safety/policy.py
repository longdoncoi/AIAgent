"""Policy Manager reading configs/policies.yaml."""

from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.errors import ConfigurationError


class ToolPolicy(BaseModel):
    """Validated per-tool risk, approval and timeout settings."""

    model_config = ConfigDict(extra="forbid", strict=True)

    risk_level: Literal["low", "medium", "high"] = "high"
    description: str = ""
    require_approval: StrictBool = True
    timeout_seconds: StrictInt = Field(default=30, ge=1, le=86400)


class GuardrailsPolicy(BaseModel):
    """Validated guardrail limits declared in ``policies.yaml``."""

    model_config = ConfigDict(extra="allow", strict=True)

    max_output_tokens: StrictInt = Field(default=4096, ge=1, le=1_000_000)
    block_prompt_injection: StrictBool = True
    mask_pii: StrictBool = True
    sensitive_keywords: list[str] = Field(default_factory=list)


class PoliciesConfig(BaseModel):
    """Top-level policy document schema (unknown sections are rejected)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    version: str = "1.0"
    tools: dict[str, ToolPolicy] = Field(default_factory=dict)
    agent_allowlist: dict[str, list[str]] = Field(default_factory=dict)
    guardrails: GuardrailsPolicy = Field(default_factory=GuardrailsPolicy)


class PolicyManager:
    """Manages system policies, risk levels, and tool allowlists."""

    def __init__(self, policy_path: Path | None = None) -> None:
        self.settings = get_settings()
        self.policy_path = policy_path or self.settings.policies_path
        self._lock = RLock()
        self._mtime_ns = 0
        self.policy_data: dict[str, Any] = self._load_policy()

    def _load_policy(self) -> dict[str, Any]:
        if not self.policy_path.exists():
            if is_strict_env(self.settings):
                raise ConfigurationError(
                    f"Required policy configuration file is missing in production: {self.policy_path}"
                )
            # Return safe default policy if file not found outside production
            return {
                "tools": {},
                "agent_allowlist": {
                    "chat_agent": ["web_search"],
                    "rag_agent": ["search_policy"],
                    "coding_agent": [
                        "repo_list_files",
                        "repo_read_file",
                        "repo_search_symbol",
                        "code_exec_python",
                    ],
                },
                "guardrails": {
                    "max_output_tokens": 4096,
                    "block_prompt_injection": True,
                    "mask_pii": True,
                },
            }
        try:
            with open(self.policy_path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
            validated = PoliciesConfig.model_validate(data or {})
            # Only advance the observed mtime after validation succeeds so a
            # corrupt file is retried (and, in strict envs, keeps failing closed)
            # instead of being treated as already processed.
            self._mtime_ns = self.policy_path.stat().st_mtime_ns
            return validated.model_dump(mode="python")
        except Exception as e:
            raise ConfigurationError(
                f"Failed to parse or validate policy file at {self.policy_path}: {e}"
            ) from e

    def get_tool_risk(self, tool_name: str) -> str:
        """Returns risk level: low, medium, or high (default-deny: unknown tools are high)."""
        self._reload_if_changed()
        tools_cfg = self.policy_data.get("tools", {})
        if tool_name not in tools_cfg:
            return "high"
        tool_cfg = tools_cfg.get(tool_name, {})
        return str(tool_cfg.get("risk_level", "high"))

    def is_approval_required(self, tool_name: str) -> bool:
        """Checks if a tool requires HITL approval (default-deny: unknown tools require approval)."""
        self._reload_if_changed()
        tools_cfg = self.policy_data.get("tools", {})
        if tool_name not in tools_cfg:
            return True
        tool_cfg = tools_cfg.get(tool_name, {})
        return bool(tool_cfg.get("require_approval", True))

    def get_tool_timeout(self, tool_name: str) -> int:
        """Returns configured per-tool timeout in seconds from policies.yaml."""
        self._reload_if_changed()
        tools_cfg = self.policy_data.get("tools", {})
        tool_cfg = tools_cfg.get(tool_name, {}) if isinstance(tools_cfg, dict) else {}
        raw = tool_cfg.get("timeout_seconds", self.settings.max_execution_timeout_seconds)
        try:
            return max(1, min(int(raw), self.settings.max_execution_timeout_seconds))
        except (TypeError, ValueError):
            return int(self.settings.max_execution_timeout_seconds)

    def is_tool_allowed(self, agent_name: str, tool_name: str) -> bool:
        """Checks if an agent is authorized to use a given tool."""
        return tool_name in self.get_agent_tools(agent_name)

    def find_agent_key(self, service_name: str) -> str | None:
        """Map an authenticated service identity to an ``agent_allowlist`` key.

        Hyphens and underscores are interchangeable (Kubernetes service names
        use hyphens; policy keys use underscores), and the optional ``_agent``
        suffix is ignored. ``None`` means the caller has no agent allowlist
        (for example the supervisor), so per-agent checks do not apply.
        """
        self._reload_if_changed()
        allowlists = self.policy_data.get("agent_allowlist", {})
        if not isinstance(allowlists, dict):
            return None
        normalized = str(service_name).strip().lower().replace("-", "_")
        if not normalized:
            return None
        for key in allowlists:
            candidate = str(key).strip().lower().replace("-", "_")
            if candidate in {normalized, f"{normalized}_agent"}:
                return str(key)
            if f"{candidate}_agent" == normalized:
                return str(key)
        return None

    def agent_requires_approval(self, agent_name: str) -> bool:
        """Conservatively flag agents that can invoke any approval-gated tool."""
        return any(self.is_approval_required(name) for name in self.get_agent_tools(agent_name))

    def get_agent_tools(self, agent_name: str) -> list[str]:
        """Returns the list of allowed tool names for a specific sub-agent (supports 'rag' and 'rag_agent')."""
        self._reload_if_changed()
        allowlists = self.policy_data.get("agent_allowlist", {})
        if agent_name in allowlists:
            return list(allowlists[agent_name])
        norm_key = (
            f"{agent_name}_agent"
            if not agent_name.endswith("_agent")
            else agent_name.replace("_agent", "")
        )
        return list(allowlists.get(norm_key, []))

    def reload(self) -> dict[str, Any]:
        """Dynamically reloads policies from disk without restarting the process."""
        with self._lock:
            try:
                self.policy_data = self._load_policy()
            except ConfigurationError:
                # Strict environments fail closed: an unreadable/invalid policy
                # file must never leave revoked permissions active just because
                # an earlier version was valid.
                if is_strict_env(self.settings):
                    raise
                if not hasattr(self, "policy_data") or not self.policy_data:
                    raise
                # Keep last-known-good policy on transient/corrupt hot-reload
                # outside production/staging, where availability matters more.
                import logging

                logging.getLogger(__name__).error(
                    "Policy hot-reload failed; retaining last-known-good policy.", exc_info=True
                )
        return self.policy_data

    def _reload_if_changed(self) -> None:
        """Make revocations effective in every process sharing the policy mount."""
        try:
            current = self.policy_path.stat().st_mtime_ns
        except OSError:
            return
        if current != self._mtime_ns:
            self.reload()

    def get_guardrails_config(self) -> dict[str, Any]:
        """Returns the guardrails configuration section."""
        self._reload_if_changed()
        value = self.policy_data.get("guardrails", {})
        return dict(value) if isinstance(value, dict) else {}


@lru_cache
def get_policy_manager() -> PolicyManager:
    """Singleton getter for PolicyManager."""
    return PolicyManager()


def reload_policy_manager() -> PolicyManager:
    """Reload the cached object so existing authorization wrappers see revocations."""
    manager = get_policy_manager()
    manager.reload()
    return manager
