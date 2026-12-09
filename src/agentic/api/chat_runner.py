"""Shared graph-turn preparation and response construction for chat API and async worker."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

from src.agentic.core.execution_context import ToolExecutionContext
from src.agentic.core.schemas import ChatResponse, StepResult
from src.agentic.orchestrator.state import build_turn_input
from src.agentic.safety.guardrails import GuardrailManager


def build_turn_execution_payload(
    *,
    clean_query: str,
    thread_id: str,
    owner_id: str,
    tenant_id: str,
    safe_metadata: Mapping[str, object],
    user: Mapping[str, object],
) -> tuple[dict[str, object], ToolExecutionContext]:
    """Build the initial LangGraph turn input and matching ToolExecutionContext."""
    raw_roles = user.get("roles")
    roles_list = (
        list(raw_roles)
        if isinstance(raw_roles, (list, tuple))
        else [str(user.get("role") or "guest")]
    )
    department = str(user.get("department") or "public")
    client_id = str(user.get("client_id") or "unattributed")
    initial_input: dict[str, object] = dict(
        build_turn_input(
            user_query=clean_query,
            thread_id=thread_id,
            metadata={
                **safe_metadata,
                "user_id": owner_id,
                "public_thread_id": thread_id,
                "user_roles": roles_list,
                "department": department,
                "client_id": client_id,
                "tenant_id": tenant_id,
            },
        )
    )
    exec_ctx = ToolExecutionContext(
        agent_name="supervisor",
        step_id="orchestration",
        owner_id=owner_id,
        client_id=client_id,
        department=department,
        tenant_id=tenant_id,
    )
    return initial_input, exec_ctx


async def build_chat_response(
    *,
    thread_id: str,
    owner_id: str,
    final_state: Mapping[str, Any],
    state_snapshot: Any,
    guardrails: GuardrailManager,
) -> ChatResponse:
    """Convert final LangGraph state and snapshot into a sanitized ChatResponse."""
    step_results: list[StepResult] = []
    plan_obj = final_state.get("plan")
    steps_list = getattr(plan_obj, "steps", None)
    if steps_list:
        for step in steps_list:
            step_results.append(
                StepResult(
                    step_id=step.id,
                    agent=step.agent,
                    output=await asyncio.to_thread(
                        guardrails.sanitize_output, step.output or ""
                    ),
                    status=step.public_status,
                )
            )

    requires_approval = False
    pending_step: str | None = None
    if getattr(state_snapshot, "next", None):
        requires_approval = True
        tasks = getattr(state_snapshot, "tasks", None)
        if tasks and tasks[0].interrupts:
            interrupt_val = tasks[0].interrupts[0].value
            pending_step = (
                str(interrupt_val.get("step_id"))
                if isinstance(interrupt_val, dict) and interrupt_val.get("step_id")
                else str(interrupt_val)
            )

    raw_answer = final_state.get("final_answer")
    final_answer: str | None = None
    if raw_answer:
        final_answer = await asyncio.to_thread(
            guardrails.sanitize_output, str(raw_answer)
        )

    return ChatResponse(
        thread_id=thread_id,
        answer=final_answer
        or (
            "Execution paused waiting for Human-In-The-Loop approval."
            if requires_approval
            else "Completed."
        ),
        steps=step_results,
        requires_approval=requires_approval,
        pending_approval_step=pending_step,
        metadata={
            "user_id": owner_id,
            "ai_generated": True,
            "disclaimer": "AI-generated response. Verify critical decisions and cited sources.",
        },
    )
