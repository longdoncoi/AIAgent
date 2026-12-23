"""State Schema definitions for LangGraph Supervisor."""

import uuid
from typing import Annotated, Any, Literal

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Bounded self-correction budget shared by the Reflector node and the graph router.
MAX_REFLECTION_ATTEMPTS = 2
# Hard cap on planner fan-out. A model must never be able to create an
# unbounded number of paid sub-agent calls from one user request.
MAX_PLAN_STEPS = 12
# Bound step outputs persisted into checkpoints and forwarded to sub-agents.
MAX_STEP_OUTPUT_CHARS = 8_000
_TRUNCATION_MARKER = "\n...[truncated]"


def truncate_with_marker(text: str, limit: int = MAX_STEP_OUTPUT_CHARS) -> str:
    """Truncate text to ``limit`` characters, preserving an explicit marker."""
    if len(text) <= limit:
        return text
    marker = _TRUNCATION_MARKER
    if limit <= len(marker):
        return text[:limit]
    return text[: limit - len(marker)] + marker


class PlannerStep(BaseModel):
    """LLM-facing DTO: only fields a planner is allowed to decide.

    ``status``, ``output`` and ``risk_level`` are deliberately absent. Letting
    the planner fill them allowed it to return a step already marked
    ``completed`` with fabricated output, and let it downgrade its own risk.
    """

    id: str = Field(..., description="Unique step identifier (e.g. step_1)")
    description: str = Field(..., description="Summary of the action to perform")
    agent: Literal["chat", "rag", "coding"] = Field(..., description="Sub-agent responsible")
    input_query: str = Field(..., description="Instruction prompt for the sub-agent")
    depends_on: list[str] = Field(
        default_factory=list, description="IDs of prerequisite steps before this step can run"
    )


class PlannerPlan(BaseModel):
    """Bounded planner output schema handed to ``with_structured_output``."""

    goal: str = Field(..., description="High-level goal derived from user query")
    steps: list[PlannerStep] = Field(
        default_factory=list,
        max_length=MAX_PLAN_STEPS,
        description="Ordered or DAG steps",
    )


class Step(BaseModel):
    """Represents a single granular task in the execution plan."""

    model_config = ConfigDict(validate_assignment=True)

    id: str = Field(..., description="Unique step identifier (e.g. step_1)")
    description: str = Field(..., description="Summary of the action to perform")
    agent: Literal["chat", "rag", "coding"] = Field(..., description="Sub-agent responsible")
    input_query: str = Field(..., description="Instruction prompt for the sub-agent")
    # NOTE: "running" is an internal, transient status used by dispatch while a
    # step is in flight. It is never a valid final/DTO status — use
    # ``public_status`` when emitting StepResult to the API layer.
    status: Literal["pending", "running", "completed", "failed", "interrupted"] = Field(
        default="pending"
    )
    output: str | None = Field(default=None, description="Result output from sub-agent")
    risk_level: Literal["low", "medium", "high"] = Field(default="low")
    depends_on: list[str] = Field(
        default_factory=list, description="IDs of prerequisite steps before this step can run"
    )

    @field_validator("output")
    @classmethod
    def _bound_output(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return truncate_with_marker(value)

    @property
    def public_status(self) -> Literal["pending", "completed", "failed", "interrupted"]:
        """DTO-safe status: collapse the transient 'running' state to 'pending'."""
        return "pending" if self.status == "running" else self.status


class Plan(BaseModel):
    """Execution plan formulated by the Planner node."""

    goal: str = Field(..., description="High-level goal derived from user query")
    steps: list[Step] = Field(
        default_factory=list,
        max_length=MAX_PLAN_STEPS,
        description="Ordered or DAG steps",
    )

    @model_validator(mode="after")
    def validate_dag(self) -> "Plan":
        """Reject ambiguous IDs, unknown dependencies, self edges, and cycles."""
        ids = [step.id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("Plan step IDs must be unique.")
        known = set(ids)
        graph: dict[str, list[str]] = {}
        for step in self.steps:
            unknown = set(step.depends_on) - known
            if unknown:
                raise ValueError(f"Step '{step.id}' has unknown dependencies: {sorted(unknown)}")
            if step.id in step.depends_on:
                raise ValueError(f"Step '{step.id}' cannot depend on itself.")
            graph[step.id] = step.depends_on

        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node: str) -> None:
            if node in visiting:
                raise ValueError("Plan dependency graph contains a cycle.")
            if node in visited:
                return
            visiting.add(node)
            for dependency in graph[node]:
                visit(dependency)
            visiting.remove(node)
            visited.add(node)

        for step_id in ids:
            visit(step_id)
        return self


class AgentState(BaseModel):
    """Global execution state for the LangGraph Supervisor Orchestrator."""

    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    plan: Plan | None = None
    # Retained for checkpoint/back-compatibility. No current node uses this to
    # decide routing — dispatch tracks executable steps via plan step statuses.
    current_step_index: int = 0
    reflection_notes: list[str] = Field(default_factory=list)
    reflection_count: int = 0
    # Typed routing decision set by the Reflector. Routing must never depend on
    # substrings of LLM-generated notes (prompt-injected text could redirect it).
    reflection_action: Literal["", "retry", "replan", "finalize"] = ""
    # Fail-closed signal: set by the Reflector when the LLM judge is unavailable.
    # A degraded run must never be finalized as if outputs were verified.
    degraded: bool = False
    degraded_reason: str | None = None
    # Typed finalization gate set by the Reflector. Finalize must never infer
    # "needs human review" from substrings of LLM-generated reflection notes:
    # those notes are untrusted text and may contain words like "degraded".
    # A later PASSED reflection clears this flag for the same turn.
    review_required: bool = False
    hitl_phase: str = "idle"
    requires_approval: bool = False
    pending_approval_step_id: str | None = None
    approval_granted: bool | None = None
    approved_step_ids: list[str] = Field(default_factory=list)
    approved_step_fingerprints: dict[str, str] = Field(default_factory=dict)
    pending_tool_approval: dict[str, Any] | None = None
    # Fan-out can surface several exact-call approval requests in one dispatch
    # pass; none may be silently discarded when only the first is acted on.
    pending_tool_approvals: list[dict[str, Any]] = Field(default_factory=list)
    approved_tool_call_digests: dict[str, list[str]] = Field(default_factory=dict)
    approved_tool_calls: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Completed approved tool calls (with outputs) for steps that require
    # multiple sequential approvals, so earlier tool results survive HITL.
    approved_tool_results: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Human rejections are terminal for the current plan revision: a reflector
    # retry must never reset a rejected step to pending and re-ask for approval.
    rejected_step_ids: list[str] = Field(default_factory=list)
    final_answer: str | None = None
    last_turn_human_message_id: str | None = None
    thread_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("final_answer")
    @classmethod
    def _bound_final_answer(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return truncate_with_marker(value)


def build_turn_input(
    *,
    user_query: str,
    thread_id: str,
    metadata: dict[str, Any],
    turn_id: str | None = None,
) -> dict[str, Any]:
    """Constructs initial LangGraph turn state, resetting all turn-scoped fields."""
    effective_turn_id = turn_id or uuid.uuid4().hex
    msg = HumanMessage(content=user_query, id=effective_turn_id)
    turn_metadata = {**metadata, "turn_id": effective_turn_id, "thread_id": thread_id}
    return {
        "messages": [msg],
        "plan": None,
        "current_step_index": 0,
        "reflection_notes": [],
        "reflection_count": 0,
        "reflection_action": "",
        "degraded": False,
        "degraded_reason": None,
        "review_required": False,
        "hitl_phase": "idle",
        "requires_approval": False,
        "pending_approval_step_id": None,
        "approval_granted": None,
        "approved_step_ids": [],
        "approved_step_fingerprints": {},
        "pending_tool_approval": None,
        "pending_tool_approvals": [],
        "approved_tool_call_digests": {},
        "approved_tool_calls": {},
        "approved_tool_results": {},
        "rejected_step_ids": [],
        "final_answer": None,
        "last_turn_human_message_id": effective_turn_id,
        "thread_id": thread_id,
        "metadata": turn_metadata,
    }
