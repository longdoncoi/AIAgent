"""Default-deny PolicyManager with strict schema validation and mtime hot-reload."""

from __future__ import annotations

import logging
from pathlib import Path
from threading import RLock
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from src.agentic.domain.errors import ConfigurationError

logger = logging.getLogger(__name__)


class ToolPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    risk_level: Literal["low", "medium", "high"] = "high"
    description: str = ""
    require_approval: StrictBool = True
    timeout_seconds: StrictInt = Field(default=30, ge=1, le=86400)


class GuardrailsPolicy(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    max_output_tokens: StrictInt = Field(default=4096, ge=1, le=1_000_000)
    block_prompt_injection: StrictBool = True
    mask_pii: StrictBool = True
    sensitive_keywords: list[str] = Field(default_factory=list)


class PoliciesDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: str = "1.0"
    tools: dict[str, ToolPolicy] = Field(default_factory=dict)
    agent_allowlist: dict[str, list[str]] = Field(default_factory=dict)
    guardrails: GuardrailsPolicy = Field(default_factory=GuardrailsPolicy)


class PolicyManager:
    """Thread-safe, fail-closed tool authorization manager (no global singleton)."""

    def __init__(self, policy_path: Path, *, strict: bool, max_timeout_seconds: int = 60) -> None:
        self._path = policy_path
        self._strict = strict
        self._max_timeout = max(1, max_timeout_seconds)
        self._lock = RLock()
        self._mtime_ns = 0
        self._doc = self._load()

    def _load(self) -> PoliciesDocument:
        if not self._path.exists():
            if self._strict:
                raise ConfigurationError(f"Required policies.yaml missing in strict mode: {self._path}")
            return PoliciesDocument(
                tools={
                    "web_search": ToolPolicy(risk_level="low", require_approval=False, timeout_seconds=15),
                    "search_policy": ToolPolicy(risk_level="low", require_approval=False, timeout_seconds=20),
                    "repo_read_file": ToolPolicy(risk_level="low", require_approval=False, timeout_seconds=10),
                    "repo_list_files": ToolPolicy(risk_level="low", require_approval=False, timeout_seconds=10),
                    "repo_search_symbol": ToolPolicy(risk_level="low", require_approval=False, timeout_seconds=15),
                    "repo_write_file": ToolPolicy(risk_level="high", require_approval=True, timeout_seconds=10),
                    "code_exec_python": ToolPolicy(risk_level="high", require_approval=True, timeout_seconds=30),
                    "code_exec_bash": ToolPolicy(risk_level="high", require_approval=True, timeout_seconds=30),
                },
                agent_allowlist={
                    "chat_agent": ["web_search"],
                    "rag_agent": ["search_policy"],
                    "coding_agent": [
                        "repo_list_files",
                        "repo_read_file",
                        "repo_search_symbol",
                        "repo_write_file",
                        "code_exec_python",
                        "code_exec_bash",
                    ],
                },
            )
        try:
            data = yaml.safe_load(self._path.read_text(encoding="utf-8")) or {}
            doc = PoliciesDocument.model_validate(data)
            self._mtime_ns = self._path.stat().st_mtime_ns
            return doc
        except Exception as exc:
            raise ConfigurationError(f"Invalid policy document at {self._path}: {exc}") from exc

    def _maybe_reload(self) -> None:
        try:
            current = self._path.stat().st_mtime_ns
        except OSError:
            return
        if current != self._mtime_ns:
            self.reload()

    def reload(self) -> None:
        with self._lock:
            try:
                self._doc = self._load()
            except ConfigurationError:
                if self._strict:
                    raise
                logger.error("Policy reload failed; keeping last-known-good policy.", exc_info=True)

    def get_tool_risk(self, tool_name: str) -> str:
        self._maybe_reload()
        policy = self._doc.tools.get(tool_name)
        return policy.risk_level if policy else "high"

    def is_approval_required(self, tool_name: str) -> bool:
        self._maybe_reload()
        policy = self._doc.tools.get(tool_name)
        return bool(policy.require_approval) if policy else True

    def get_tool_timeout(self, tool_name: str) -> int:
        self._maybe_reload()
        policy = self._doc.tools.get(tool_name)
        raw = policy.timeout_seconds if policy else self._max_timeout
        return max(1, min(raw, self._max_timeout))

    def get_agent_tools(self, agent_name: str) -> list[str]:
        self._maybe_reload()
        if agent_name in self._doc.agent_allowlist:
            return list(self._doc.agent_allowlist[agent_name])
        alt = agent_name.removesuffix("_agent") if agent_name.endswith("_agent") else f"{agent_name}_agent"
        return list(self._doc.agent_allowlist.get(alt, []))

    def is_tool_allowed(self, agent_name: str, tool_name: str) -> bool:
        return tool_name in self.get_agent_tools(agent_name)

    def find_agent_key(self, service_name: str) -> str | None:
        self._maybe_reload()
        norm = service_name.strip().lower().replace("-", "_")
        for key in self._doc.agent_allowlist:
            cand = key.strip().lower().replace("-", "_")
            if cand in {norm, f"{norm}_agent"} or f"{cand}_agent" == norm:
                return key
        return None
