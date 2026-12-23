"""Dispatch Node executing plan steps via A2A Sub-Agents with Fan-out parallelism."""

import asyncio
import contextlib
import logging
import time
import uuid
from datetime import timedelta
from typing import Any

from langchain_core.callbacks.manager import adispatch_custom_event

from src.agentic.a2a.client import get_a2a_client
from src.agentic.a2a.identity import sign_auth_metadata
from src.agentic.core.config import get_settings
from src.agentic.core.tool_approval import extract_tool_approval_payload
from src.agentic.observability.metrics import NODE_DURATION
from src.agentic.observability.tracing import traced_operation
from src.agentic.orchestrator.state import AgentState, Step, truncate_with_marker
from src.agentic.safety.approvals import canonical_args_digest, issue_approval_grant
from src.agentic.safety.policy import get_policy_manager

logger = logging.getLogger(__name__)


def _step_timeout_seconds(settings: Any, step: Step) -> float:
    """Return the per-agent call budget, falling back to the global value."""
    overrides = settings.a2a_step_timeout_overrides or {}
    override = overrides.get(step.agent)
    if override is not None and float(override) > 0:
        return float(override)
    return float(settings.a2a_call_timeout_seconds)


@traced_operation("orchestrator.dispatch")
async def dispatch_node(state: AgentState) -> dict[str, Any]:
    """Dispatches ready steps (fan-out in parallel) to designated A2A sub-agents."""
    start_t = time.time()
    try:
        plan = state.plan
        if not plan or not plan.steps:
            return {"current_step_index": 0}

        steps = [s.model_copy() for s in plan.steps]
        completed_ids = {s.id for s in steps if s.status == "completed"}
        failed_ids = {s.id for s in steps if s.status == "failed"}

        from src.agentic.orchestrator.nodes.hitl import (
            compute_idempotency_key,
            compute_step_fingerprint,
        )

        def is_step_approved(s: Step) -> bool:
            if s.risk_level != "high":
                return True
            if s.id not in state.approved_step_ids:
                return False
            # A high-risk step is approved only if the recorded fingerprint
            # matches exactly. An empty fingerprint map is NEVER a pass.
            return state.approved_step_fingerprints.get(s.id) == compute_step_fingerprint(s)

        # Find pending steps that are ready to run
        ready_steps = [
            s
            for s in steps
            if s.status == "pending" and all(dep in completed_ids for dep in s.depends_on)
            and is_step_approved(s)
        ]

        # If no steps are ready because a prerequisite failed, mark blocked steps as failed
        if not ready_steps:
            changed = False
            for s in steps:
                if s.status == "pending" and any(dep in failed_ids for dep in s.depends_on):
                    s.status = "failed"
                    s.output = "Dependency step failed; aborted."
                    changed = True
            if not changed and not any(
                s.status == "pending" and s.risk_level == "high" for s in steps
            ):
                for s in steps:
                    if s.status == "pending":
                        s.status = "failed"
                        s.output = "Invalid dependency graph; no executable step remains."
            completed_count = sum(1 for s in steps if s.status in ["completed", "failed"])
            return {
                "plan": plan.model_copy(update={"steps": steps}),
                "current_step_index": completed_count,
                "approval_granted": None,
            }

        a2a_client = get_a2a_client()
        policy = get_policy_manager()
        settings = get_settings()
        owner_id = str(state.metadata.get("user_id") or "anonymous_user")
        tenant_id = str(state.metadata.get("tenant_id") or settings.rag_default_tenant_id)
        thread_id = str(state.thread_id or state.metadata.get("thread_id") or "")
        turn_id = str(state.metadata.get("turn_id") or state.last_turn_human_message_id or "")
        pending_approvals: list[dict[str, Any]] = []

        async def _execute_step(step: Step) -> None:
            logger.info(f"Dispatching step '{step.id}' to agent '{step.agent}'...")
            step.status = "running"
            dependency_ids = set(step.depends_on)
            prior_context: dict[str, str] = {}
            remaining_context_chars = 8_000
            for dependency in steps:
                if (
                    not dependency.output
                    or dependency.id not in dependency_ids
                    or dependency.id == step.id
                ):
                    continue
                overhead = len(dependency.id) + 8
                if remaining_context_chars <= overhead + 64:
                    prior_context[dependency.id] = "[omitted: prior_steps budget exceeded]"
                    continue
                value_limit = min(4_000, remaining_context_chars - overhead)
                bounded_output = truncate_with_marker(dependency.output, value_limit)
                prior_context[dependency.id] = bounded_output
                remaining_context_chars -= overhead + len(bounded_output)
            # This exact object is the A2A payload context: it must be the one
            # covered by the Ed25519 envelope. Signing context={} and sending
            # prior_steps later makes every Temporal-dispatched step fail
            # signature verification at the sub-agent.
            a2a_context: dict[str, Any] = {
                "prior_steps": prior_context,
                # Preserve only the identity provenance required by the
                # sub-agent contract. Never forward the complete, caller-
                # controlled AgentState metadata into prompts or spend tags.
                "request_metadata": {
                    "user_id": owner_id,
                    "tenant_id": tenant_id,
                    "turn_id": turn_id,
                },
            }
            # Deny-all by default: a missing HITL digest must never widen the
            # step grant to "any arguments". Only an exact approved digest set
            # may authorize an approval-gated tool at the MCP boundary.
            step_fp = compute_step_fingerprint(step)
            # A replanned step can reuse its id with different contents. Only
            # an exact-call approval bound to this revision is replayable.
            approved_tool_call = state.approved_tool_calls.get(step.id)
            step_revision_approved = (
                step.id in state.approved_step_ids
                and state.approved_step_fingerprints.get(step.id) == step_fp
            )
            if (
                isinstance(approved_tool_call, dict)
                and approved_tool_call.get("step_fingerprint") == step_fp
            ) or (approved_tool_call is None and step_revision_approved):
                approved_digests = list(
                    state.approved_tool_call_digests.get(step.id) or []
                )
            else:
                approved_tool_call = None
                approved_digests = []
            approved_results_entry = (
                getattr(state, "approved_tool_results", {}) or {}
            ).get(step.id)
            if (
                isinstance(approved_results_entry, dict)
                and approved_results_entry.get("step_fingerprint") == step_fp
                and isinstance(approved_results_entry.get("results"), list)
            ):
                a2a_context["prior_tool_results"] = list(
                    approved_results_entry["results"]
                )
            idem_key = compute_idempotency_key(
                step,
                tenant_id=tenant_id,
                owner_id=owner_id,
                thread_id=thread_id,
                turn_id=turn_id,
                step_fingerprint=step_fp,
                reflection_count=state.reflection_count,
            )
            step_timeout = _step_timeout_seconds(settings, step)
            step_metadata = {
                # Signed, step-scoped capability: the sub-agent verifies
                # it at the tool boundary. No caller-controlled boolean.
                "approval_token": issue_approval_grant(
                    step_id=step.id,
                    fingerprint=step_fp,
                    owner_id=owner_id,
                    tenant_id=tenant_id,
                    agent_name=step.agent,
                    # ``None`` means no exact tool call was approved. Strict
                    # call-grant issuance/verification rejects that state, so
                    # an agent cannot widen a plain step grant into arbitrary
                    # arguments while legacy step-grant callers remain valid.
                    approved_args_digests=approved_digests or None,
                    approved_tool_call_digest=(
                        canonical_args_digest(
                            str(approved_tool_call.get("tool_name") or ""),
                            dict(approved_tool_call.get("arguments") or {}),
                        )
                        if isinstance(approved_tool_call, dict)
                        and approved_tool_call.get("tool_name")
                        else None
                    ),
                    tools=[
                        tool
                        for tool in policy.get_agent_tools(step.agent)
                        # Approval-gated tools are only granted after a
                        # genuine HITL decision on a high-risk step.
                        if not policy.is_approval_required(tool)
                        or (step.risk_level == "high" and is_step_approved(step))
                    ],
                    settings=settings,
                ),
                "owner_id": owner_id,
                "step_fingerprint": step_fp,
                "idempotency_key": idem_key,
                "thread_id": thread_id,
                "turn_id": turn_id,
                "user_roles": list(state.metadata.get("user_roles") or []),
                "department": str(state.metadata.get("department") or "public"),
                # Exact command captured before HITL. The sub-agent executes this
                # immutable call directly instead of asking the LLM to regenerate
                # arguments after resume.
                "approved_tool_call": approved_tool_call,
                "client_id": str(state.metadata.get("client_id") or "unattributed"),
                "tenant_id": tenant_id,
                "deadline_at": time.time() + step_timeout,
            }
            try:
                if settings.use_temporal_dispatch:
                    from src.agentic.workflows.agent_workflow import AgentExecutionWorkflow
                    from src.agentic.workflows.client import (
                        get_temporal_client,
                        temporal_search_attributes,
                    )

                    # The Temporal worker signs a fresh envelope on every
                    # network retry with its narrowly scoped delegated key.
                    # Pre-signing here would freeze one nonce into workflow
                    # history and make any retry after the first attempt an
                    # automatic replay.
                    temporal_metadata = sign_auth_metadata(
                        dict(step_metadata),
                        settings,
                        ttl_seconds=min(900, max(120, int(step_timeout))),
                    )
                    temporal_client = await get_temporal_client(settings)
                    try:
                        deadline_value = temporal_metadata.get("deadline_at")
                        if not isinstance(deadline_value, (int, float)):
                            raise ValueError("missing numeric Temporal deadline")
                        temporal_deadline = max(
                            1,
                            int(deadline_value - time.time()),
                        )
                    except (TypeError, ValueError):
                        temporal_deadline = max(
                            1, int(step_timeout)
                        )
                    wf_id = (
                        f"agent-step-{state.thread_id or 'anon'}-{step.id}-"
                        f"r{state.reflection_count}-{uuid.uuid4().hex[:8]}"
                    )
                    try:
                        outputs = await temporal_client.execute_workflow(
                            AgentExecutionWorkflow.run,
                            [
                                {
                                    "id": step.id,
                                    "agent": step.agent,
                                    "instruction": step.input_query,
                                    "metadata": temporal_metadata,
                                    "context": a2a_context,
                                }
                            ],
                            id=wf_id,
                            task_queue=settings.temporal_task_queue,
                            execution_timeout=timedelta(seconds=temporal_deadline),
                            memo={
                                "tenant_id": tenant_id,
                                "owner_id": owner_id,
                                "thread_id": str(state.thread_id or ""),
                            },
                            search_attributes=temporal_search_attributes(
                                tenant_id=tenant_id,
                                owner_id=owner_id,
                                thread_id=str(state.thread_id or ""),
                            ),
                        )
                    except Exception as wf_exc:
                        err_payload = extract_tool_approval_payload(wf_exc)
                        if err_payload is not None:
                            raw_arguments = err_payload.get("arguments")
                            raw_completed = err_payload.get("completed_tool_calls")
                            approval_entry: dict[str, Any] = {
                                "step_id": step.id,
                                "tool_name": str(err_payload.get("tool_name") or ""),
                                "arguments": (
                                    dict(raw_arguments)
                                    if isinstance(raw_arguments, dict)
                                    else {}
                                ),
                                "args_digest": str(err_payload.get("args_digest") or ""),
                            }
                            if isinstance(raw_completed, list) and raw_completed:
                                approval_entry["completed_tool_calls"] = list(raw_completed)
                            pending_approvals.append(approval_entry)
                            step.status = "pending"
                            step.risk_level = "high"
                            return
                        raise
                    step.output = str(outputs[0]) if outputs else "Completed with empty response."
                    step.status = "completed"
                    return

                tokens: list[str] = []
                # Live subagent tokens are only safe when this turn is
                # guaranteed to take the verified fast-path.  A coding step
                # (or any reflected/replanned step) must wait for Reflector
                # and Finalize before reaching the user.
                can_stream_live = (
                    settings.enable_chat_fast_path
                    and not state.degraded
                    and state.reflection_count == 0
                    and len(steps) == 1
                    and step.agent == "chat"
                    and step.risk_level == "low"
                )
                async for event in a2a_client.call_agent_stream(
                    target_agent=step.agent,
                    step_id=step.id,
                    instruction=step.input_query,
                    context=a2a_context,
                    metadata=step_metadata,
                    timeout=step_timeout,
                ):
                    ev_type = event.get("event")
                    if ev_type == "token":
                        t = str(event.get("token", ""))
                        tokens.append(t)
                        if can_stream_live and t:
                            with contextlib.suppress(RuntimeError):
                                await adispatch_custom_event(
                                    "subagent_token",
                                    {
                                        "token": t,
                                        "node": step.agent,
                                        "step_id": step.id,
                                    },
                                )
                    elif ev_type == "completed":
                        final_out = str(event.get("output", ""))
                        if final_out:
                            step.output = final_out
                    elif ev_type == "approval_required":
                        approval_entry = {
                            "step_id": step.id,
                            "tool_name": str(event.get("tool_name") or ""),
                            "arguments": dict(event.get("arguments") or {}),
                            "args_digest": str(event.get("args_digest") or ""),
                        }
                        completed_calls = list(event.get("completed_tool_calls") or [])
                        if completed_calls:
                            approval_entry["completed_tool_calls"] = completed_calls
                        pending_approvals.append(approval_entry)
                        step.status = "pending"
                        step.risk_level = "high"
                        return
                    elif ev_type == "error":
                        step.status = "failed"
                        step.output = f"Sub-agent error: {event.get('error')}"

                if not step.output and tokens:
                    step.output = "".join(tokens)

                if step.status != "failed":
                    step.status = "completed"
                    if not step.output:
                        step.output = "Completed with empty response."
            except Exception as e:
                logger.error(f"Dispatch error for step {step.id}: {e}", exc_info=True)
                step.status = "failed"
                step.output = f"Execution error: {e!s}"

        # Fan-out: execute ready steps concurrently
        await asyncio.gather(*[_execute_step(s) for s in ready_steps])

        pending_approvals.sort(key=lambda item: str(item.get("step_id", "")))
        pending_tool_approval = pending_approvals[0] if pending_approvals else None
        completed_count = sum(1 for s in steps if s.status in ["completed", "failed"])

        return {
            "plan": plan.model_copy(update={"steps": steps}),
            "current_step_index": completed_count,
            "approval_granted": None,  # Reset for next steps
            "pending_tool_approval": pending_tool_approval,
            "pending_tool_approvals": pending_approvals,
        }
    finally:
        NODE_DURATION.labels(node_name="dispatch").observe(time.time() - start_t)
