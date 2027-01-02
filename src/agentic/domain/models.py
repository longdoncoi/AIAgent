"""Core domain models: plans, DAG validation, HITL state machine DTOs, and events."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

AgentName = Literal["chat", "rag", "coding"]
RiskLevel = Literal["low", "medium", "high"]
StepStatus = Literal["pending", "running", "waiting_approval", "completed", "failed", "skipped"]
Verdict = Literal["pass", "retry", "replan", "manual_review"]
HITLPhase = Literal["idle", "pending", "approved", "rejected", "expired", "consumed"]
SSEEventType = Literal[
    "start",
    "queued",
    "plan",
    "step_progress",
    "step_complete",
    "token",
    "safety_flag",
    "hitl_required",
    "final",
    "error",
]


def canonical_args_digest(tool_name: str, args: dict[str, object]) -> str:
    """Deterministic SHA-256 binding between tool name and canonical JSON arguments."""
    payload = json.dumps({"tool": tool_name, "args": args}, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def step_fingerprint(step_id: str, agent: str, instruction: str, depends_on: list[str]) -> str:
    """Deterministic SHA-256 fingerprint preventing HITL plan-substitution attacks."""
    payload = json.dumps(
        {
            "id": step_id,
            "agent": agent,
            "instruction": instruction,
            "depends_on": sorted(depends_on),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class PlannerStep(BaseModel):
    """Narrow DTO exposing only LLM-writable fields (server owns risk/status/output)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    agent: AgentName
    instruction: str = Field(min_length=1, max_length=4000)
    depends_on: list[str] = Field(default_factory=list)
    tool_hint: str | None = None


class PlannerPlan(BaseModel):
    """Validated LLM-produced execution plan with acyclicity check."""

    model_config = ConfigDict(extra="forbid")

    goal: str = Field(min_length=1, max_length=2000)
    steps: list[PlannerStep] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def validate_dag(self) -> PlannerPlan:
        ids = [step.id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("Plan contains duplicate step IDs")
        known = set(ids)
        deps: dict[str, list[str]] = {}
        for step in self.steps:
            missing = set(step.depends_on) - known
            if missing:
                raise ValueError(f"Step '{step.id}' depends on unknown steps: {sorted(missing)}")
            if step.id in step.depends_on:
                raise ValueError(f"Step '{step.id}' cannot depend on itself")
            deps[step.id] = list(step.depends_on)

        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(node: str) -> None:
            if node in visiting:
                raise ValueError(f"Cycle detected in plan DAG at step '{node}'")
            if node in visited:
                return
            visiting.add(node)
            for nxt in deps[node]:
                dfs(nxt)
            visiting.remove(node)
            visited.add(node)

        for node in ids:
            dfs(node)
        return self


class Step(BaseModel):
    """Server-owned runtime step state."""

    id: str
    agent: AgentName
    instruction: str
    depends_on: list[str] = Field(default_factory=list)
    tool_hint: str | None = None
    risk_level: RiskLevel = "high"
    status: StepStatus = "pending"
    output: str = ""
    error: str | None = None
    completed_tool_calls: list[str] = Field(default_factory=list)
    fingerprint: str = ""

    @model_validator(mode="after")
    def ensure_fingerprint(self) -> Step:
        if not self.fingerprint:
            self.fingerprint = step_fingerprint(self.id, self.agent, self.instruction, self.depends_on)
        return self

    @classmethod
    def from_planner(cls, item: PlannerStep, *, risk_level: RiskLevel) -> Step:
        return cls(
            id=item.id,
            agent=item.agent,
            instruction=item.instruction,
            depends_on=list(item.depends_on),
            tool_hint=item.tool_hint,
            risk_level=risk_level,
        )


class Plan(BaseModel):
    """Full server-owned plan stored in orchestration state."""

    goal: str
    steps: list[Step]

    def ready_steps(self) -> list[Step]:
        completed = {step.id for step in self.steps if step.status == "completed"}
        return [
            step
            for step in self.steps
            if step.status == "pending" and all(dep in completed for dep in step.depends_on)
        ]

    def all_done(self) -> bool:
        return all(step.status in {"completed", "skipped"} for step in self.steps)

    def has_failure(self) -> bool:
        return any(step.status == "failed" for step in self.steps)


class ToolCallRequest(BaseModel):
    """Normalized high-risk tool call awaiting human approval."""

    call_id: str
    tool_name: str
    args: dict[str, object] = Field(default_factory=dict)
    args_digest: str = ""
    risk_level: RiskLevel = "high"
    reason: str = ""

    @model_validator(mode="after")
    def ensure_digest(self) -> ToolCallRequest:
        if not self.args_digest:
            self.args_digest = canonical_args_digest(self.tool_name, self.args)
        return self


class HITLState(BaseModel):
    """Single authoritative HITL state embedded inside AgentState (no flat-field split)."""

    phase: HITLPhase = "idle"
    approval_id: str | None = None
    turn_id: str | None = None
    requester_id: str | None = None
    step_id: str | None = None
    step_fingerprint: str | None = None
    tool_call: ToolCallRequest | None = None
    decision: Literal["approve", "reject"] | None = None
    approver_id: str | None = None
    modified_input: str | None = None
    comment: str | None = None
    grant_token: str | None = None
    decided_at: datetime | None = None
    expires_at: datetime | None = None


class ApprovalDecision(BaseModel):
    """API request payload for human-in-the-loop approval resolution."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject"]
    comment: str = Field(default="", max_length=2000)
    modified_input: str | None = Field(default=None, max_length=8000)
    expected_args_digest: str | None = None
    expected_step_fingerprint: str | None = None


class SafetyFlag(BaseModel):
    """Structured guardrail signal emitted during input/output/streaming checks."""

    category: str
    severity: Literal["info", "warning", "critical"] = "warning"
    message: str
    blocked: bool = False


class ChatEvent(BaseModel):
    """Canonical event emitted by Orchestration -> HTTP SSE."""

    event: SSEEventType
    data: dict[str, object] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MemoryEntry(BaseModel):
    """Long-term memory record (semantic, episodic, or procedural)."""

    id: str
    tenant_id: str
    owner_id: str
    category: Literal["semantic", "episodic", "procedural"]
    content: str
    metadata: dict[str, object] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
