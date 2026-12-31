"""Slim AgentState with a single embedded HITLState (eliminates 12 flat fields)."""

from __future__ import annotations

from typing import Annotated, TypedDict
from uuid import uuid4

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from src.agentic.domain.models import HITLState, Plan, Verdict


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    turn_id: str
    user_query: str
    plan: Plan | None
    step_outputs: dict[str, str]
    tool_outputs: list[str]
    completed_tool_calls: list[str]
    reflection_verdict: Verdict | None
    reflection_notes: str
    reflection_attempts: int
    degraded: bool
    review_required: bool
    hitl: HITLState
    final_answer: str


def reset_turn_state(user_query: str, *, turn_id: str | None = None) -> dict[str, object]:
    """Single authoritative per-turn reset helper (replaces 4 duplicated reset dicts)."""
    return {
        "turn_id": turn_id or uuid4().hex,
        "user_query": user_query,
        "plan": None,
        "step_outputs": {},
        "tool_outputs": [],
        "completed_tool_calls": [],
        "reflection_verdict": None,
        "reflection_notes": "",
        "reflection_attempts": 0,
        "degraded": False,
        "review_required": False,
        "hitl": HITLState(),
        "final_answer": "",
    }
