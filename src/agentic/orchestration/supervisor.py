"""Pure orchestration supervisor graph: Plan -> FastPath | HITL -> Dispatch -> Reflect -> Finalize."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.agentic.domain.citations import NO_CONTEXT_MARKER, preserve_citations, validate_citations
from src.agentic.domain.config import SafetyConfig
from src.agentic.domain.context import ExecutionContext, get_execution_context
from src.agentic.domain.models import (
    HITLState,
    Plan,
    PlannerPlan,
    PlannerStep,
    RiskLevel,
    Step,
    Verdict,
)
from src.agentic.orchestration.hitl_sm import mark_consumed, request_approval
from src.agentic.orchestration.state import AgentState
from src.agentic.ports.agents import AgentResult, AgentRunnerProtocol
from src.agentic.ports.llm import ModelGatewayProtocol
from src.agentic.ports.tools import PolicyProtocol

_PLANNER_PROMPT = (
    "You are an enterprise multi-agent planner. Produce ONLY valid JSON matching:\n"
    '{"goal": "...", "steps": [{"id": "s1", "agent": "chat|rag|coding", '
    '"instruction": "...", "depends_on": [], "tool_hint": null}]}\n'
    "Use 'rag' for company policy/docs, 'coding' for repo/code execution, 'chat' for general Q&A."
)

_REFLECTOR_PROMPT = (
    "Evaluate the execution outputs against the user goal. Respond ONLY with JSON:\n"
    '{"verdict": "pass|retry|replan|manual_review", "notes": "concise reason"}'
)


@dataclass(frozen=True)
class SupervisorDeps:
    llm: ModelGatewayProtocol
    runner: AgentRunnerProtocol
    policy: PolicyProtocol
    safety: SafetyConfig
    reasoning_model: str = "reasoning-llm"
    fast_model: str = "fast-llm"
    on_node_duration: Callable[[str, float], None] | None = None
    on_reflection_fallback: Callable[[str], None] | None = None
    on_manual_review: Callable[[str], None] | None = None


def is_simple_chat_fast_path(state: AgentState, safety: SafetyConfig) -> bool:
    """Single canonical fast-path predicate (replaces 3 duplicated copies in v1)."""
    if not safety.enable_chat_fast_path:
        return False
    if state.get("degraded") or state.get("review_required"):
        return False
    if int(state.get("reflection_attempts", 0)) > 0:
        return False
    plan = state.get("plan")
    if plan is None or len(plan.steps) != 1:
        return False
    step = plan.steps[0]
    return step.agent == "chat" and step.risk_level == "low" and step.status == "completed"


def _heuristic_plan(query: str) -> PlannerPlan:
    lower = query.casefold()
    if any(k in lower for k in ("policy", "chính sách", "quy định", "tài liệu", "rag")):
        return PlannerPlan(goal=query[:200], steps=[PlannerStep(id="s1", agent="rag", instruction=query, tool_hint="search_policy")])
    if any(k in lower for k in ("exec", "execute", "run script", "run command", "chạy lệnh", "chạy script", "terminal", "bash", "shell")):
        return PlannerPlan(goal=query[:200], steps=[PlannerStep(id="s1", agent="coding", instruction=query, tool_hint="code_exec_python")])
    if any(k in lower for k in ("write file", "overwrite", "ghi file", "tạo file", "sửa file", "modify file", "patch")):
        return PlannerPlan(goal=query[:200], steps=[PlannerStep(id="s1", agent="coding", instruction=query, tool_hint="repo_write_file")])
    if any(k in lower for k in ("code", "python", "repo", "bug", "file", "hàm", "function", "refactor", "test", "debug", "sql", "script", "source", "repository", "git")):
        return PlannerPlan(goal=query[:200], steps=[PlannerStep(id="s1", agent="coding", instruction=query, tool_hint="repo_read_file")])
    return PlannerPlan(goal=query[:200], steps=[PlannerStep(id="s1", agent="chat", instruction=query)])


def _step_context_with_grant(ctx: ExecutionContext, hitl: HITLState) -> ExecutionContext:
    if hitl.phase != "approved" or not hitl.grant_token:
        return ctx
    approved_digests = set(ctx.approved_args_digests)
    if hitl.tool_call is not None and hitl.tool_call.args_digest:
        approved_digests.add(hitl.tool_call.args_digest)
    return ExecutionContext(
        principal=ctx.principal,
        request_id=ctx.request_id,
        turn_id=ctx.turn_id,
        thread_id=ctx.thread_id,
        agent_name=ctx.agent_name,
        deadline_monotonic=ctx.deadline_monotonic,
        retry_budget=ctx.retry_budget,
        approved_args_digests=frozenset(approved_digests),
        approval_grant_token=hitl.grant_token,
    )


def build_supervisor_graph(
    deps: SupervisorDeps,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> Any:
    """Compile the pure LangGraph supervisor graph using injected ports only."""

    def _observe(node_name: str, started: float) -> None:
        if deps.on_node_duration is not None:
            deps.on_node_duration(node_name, max(0.0, time.monotonic() - started))

    def _risk_for(step: PlannerStep) -> RiskLevel:
        if step.tool_hint:
            raw = deps.policy.get_tool_risk(step.tool_hint)
            if raw in {"low", "medium", "high"}:
                return raw  # type: ignore[return-value]
        if step.agent == "coding" and any(
            deps.policy.is_approval_required(t) for t in deps.policy.get_agent_tools("coding")
        ):
            return "high" if any(k in step.instruction.casefold() for k in ("exec", "write", "run", "chạy", "ghi")) else "low"
        return "low"

    async def planner_node(state: AgentState) -> dict[str, object]:
        started = time.monotonic()
        try:
            query = str(state.get("user_query", "")).strip()
            degraded = bool(state.get("degraded", False))
            if deps.safety.fast_heuristic_planner:
                raw_plan = _heuristic_plan(query)
            else:
                try:
                    raw_text = await deps.llm.complete_text(
                        deps.reasoning_model,
                        [{"role": "system", "content": _PLANNER_PROMPT}, {"role": "user", "content": query}],
                        temperature=0.0,
                    )
                    stripped = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                    raw_plan = PlannerPlan.model_validate(json.loads(stripped))
                except Exception:
                    degraded = True
                    raw_plan = _heuristic_plan(query)

            steps = [Step.from_planner(s, risk_level=_risk_for(s)) for s in raw_plan.steps]
            return {"plan": Plan(goal=raw_plan.goal, steps=steps), "degraded": degraded, "hitl": HITLState()}
        finally:
            _observe("planner", started)

    async def dispatch_node(state: AgentState) -> dict[str, object]:
        started = time.monotonic()
        try:
            plan = state.get("plan")
            if plan is None:
                return {"degraded": True}
            ready = plan.ready_steps()
            if not ready:
                return {}
            ctx = get_execution_context()
            if ctx is None:
                raise RuntimeError("ExecutionContext must be bound before running supervisor graph.")

            hitl_state = state.get("hitl") or HITLState()
            step_outputs = dict(state.get("step_outputs") or {})
            tool_outputs = list(state.get("tool_outputs") or [])
            completed_calls = list(state.get("completed_tool_calls") or [])
            updated_steps = list(plan.steps)
            idx_map = {s.id: i for i, s in enumerate(updated_steps)}
            exec_ctx = _step_context_with_grant(ctx, hitl_state)
            approved_step_id = hitl_state.step_id if hitl_state.phase == "approved" else None

            async def _exec(step: Step) -> tuple[Step, HITLState | AgentResult]:
                is_approved_step = hitl_state.phase == "approved" and (
                    approved_step_id is None or step.id == approved_step_id
                )
                if deps.safety.require_tool_approval and step.risk_level == "high" and not is_approved_step:
                    pending = request_approval(
                        step=step,
                        turn_id=str(state.get("turn_id", ctx.turn_id)),
                        requester_id=ctx.owner_id,
                        tool_name=step.tool_hint or "code_exec_python",
                        tool_args={"instruction": step.instruction},
                        reason="high_risk_step",
                    )
                    return step, pending
                instruction = (
                    hitl_state.modified_input
                    if (is_approved_step and hitl_state.modified_input)
                    else step.instruction
                )
                step_ctx = exec_ctx if is_approved_step else ctx
                result = await deps.runner.run_step(
                    step.agent,
                    instruction,
                    context=step_ctx,
                    idempotency_key=f"{ctx.turn_id}:{step.id}:{step.fingerprint[:12]}",
                    timeout_seconds=float(deps.safety.max_execution_timeout_seconds),
                )
                return step, result

            outcomes = await asyncio.gather(*(_exec(s) for s in ready), return_exceptions=True)
            pending_hitl: HITLState | None = None
            approved_consumed = False

            # Process ALL outcomes first so completed sibling steps are NEVER discarded
            # when another parallel step requests HITL approval.
            for step, outcome in zip(ready, outcomes, strict=True):
                pos = idx_map[step.id]
                if isinstance(outcome, BaseException):
                    updated_steps[pos] = step.model_copy(update={"status": "failed", "error": str(outcome)})
                    continue
                _, payload = outcome
                if isinstance(payload, HITLState):
                    updated_steps[pos] = step.model_copy(update={"status": "waiting_approval"})
                    if pending_hitl is None:
                        pending_hitl = payload
                    continue
                res: AgentResult = payload
                if res.approval_required:
                    req = dict(res.approval_required)
                    raw_args = req.get("args")
                    tool_args = dict(raw_args) if isinstance(raw_args, dict) else {}
                    pending = request_approval(
                        step=step,
                        turn_id=str(state.get("turn_id", ctx.turn_id)),
                        requester_id=ctx.owner_id,
                        tool_name=str(req.get("tool_name", "unknown")),
                        tool_args=tool_args,
                        reason=str(req.get("reason", "tool_approval_required")),
                    )
                    updated_steps[pos] = step.model_copy(update={"status": "waiting_approval"})
                    if pending_hitl is None:
                        pending_hitl = pending
                    continue
                output_text = res.output
                step_outputs[step.id] = output_text
                tool_outputs.extend(res.tool_outputs)
                completed_calls.extend(res.completed_tool_calls)
                updated_steps[pos] = step.model_copy(
                    update={
                        "status": "completed",
                        "output": output_text,
                        "completed_tool_calls": list(res.completed_tool_calls),
                    }
                )
                if hitl_state.phase == "approved" and (
                    approved_step_id is None or step.id == approved_step_id
                ):
                    approved_consumed = True

            if pending_hitl is not None:
                return {
                    "plan": Plan(goal=plan.goal, steps=updated_steps),
                    "step_outputs": step_outputs,
                    "tool_outputs": tool_outputs,
                    "completed_tool_calls": completed_calls,
                    "hitl": pending_hitl,
                }

            next_hitl = mark_consumed(hitl_state) if (approved_consumed and hitl_state.phase == "approved") else hitl_state
            return {
                "plan": Plan(goal=plan.goal, steps=updated_steps),
                "step_outputs": step_outputs,
                "tool_outputs": tool_outputs,
                "completed_tool_calls": completed_calls,
                "hitl": next_hitl,
            }
        finally:
            _observe("dispatch", started)

    def _plan_with_hitl_step(
        plan: Plan | None,
        step_id: str | None,
        *,
        status: Literal["pending", "failed"],
        error: str | None = None,
    ) -> Plan | None:
        if plan is None or not step_id:
            return None
        changed = False
        steps: list[Step] = []
        for s in plan.steps:
            if s.id == step_id and s.status == "waiting_approval":
                updates: dict[str, object] = {"status": status}
                if error is not None:
                    updates["error"] = error
                steps.append(s.model_copy(update=updates))
                changed = True
            else:
                steps.append(s)
        return Plan(goal=plan.goal, steps=steps) if changed else None

    async def hitl_gate_node(state: AgentState) -> dict[str, object]:
        hitl = state.get("hitl") or HITLState()
        plan = state.get("plan")
        if hitl.phase == "approved":
            updated_plan = _plan_with_hitl_step(plan, hitl.step_id, status="pending")
            return {"plan": updated_plan} if updated_plan is not None else {}
        if hitl.phase == "rejected":
            updated_plan = _plan_with_hitl_step(
                plan, hitl.step_id, status="failed", error="Rejected by human reviewer."
            )
            return {"plan": updated_plan} if updated_plan is not None else {}
        if hitl.phase != "pending":
            return {}
        decision = interrupt(
            {
                "approval_id": hitl.approval_id,
                "step_id": hitl.step_id,
                "step_fingerprint": hitl.step_fingerprint,
                "tool_call": hitl.tool_call.model_dump() if hitl.tool_call else None,
            }
        )
        rejected = (isinstance(decision, dict) and decision.get("decision") == "reject") or (
            isinstance(decision, HITLState) and decision.phase == "rejected"
        )
        if rejected:
            updated_hitl = decision if isinstance(decision, HITLState) else hitl.model_copy(update={"phase": "rejected"})
            updated_plan = _plan_with_hitl_step(
                plan, hitl.step_id, status="failed", error="Rejected by human reviewer."
            )
            return {"plan": updated_plan, "hitl": updated_hitl} if updated_plan is not None else {"hitl": updated_hitl}
        next_hitl = decision if isinstance(decision, HITLState) else hitl.model_copy(update={"phase": "approved"})
        updated_plan = _plan_with_hitl_step(plan, next_hitl.step_id or hitl.step_id, status="pending")
        return {"plan": updated_plan, "hitl": next_hitl} if updated_plan is not None else {"hitl": next_hitl}

    async def reflector_node(state: AgentState) -> dict[str, object]:
        started = time.monotonic()
        try:
            attempts = int(state.get("reflection_attempts", 0)) + 1
            plan = state.get("plan")
            degraded = bool(state.get("degraded", False))
            if plan is None or plan.has_failure():
                review_req = attempts >= 2
                if review_req and deps.on_manual_review is not None:
                    deps.on_manual_review("step_failed")
                return {
                    "reflection_verdict": "manual_review" if review_req else "retry",
                    "reflection_notes": "One or more plan steps failed.",
                    "reflection_attempts": attempts,
                    "degraded": degraded,
                    "review_required": review_req,
                }
            summary = json.dumps(state.get("step_outputs") or {}, ensure_ascii=False)[:4000]
            try:
                raw = await deps.llm.complete_text(
                    deps.fast_model,
                    [
                        {"role": "system", "content": _REFLECTOR_PROMPT},
                        {"role": "user", "content": f"Goal: {plan.goal}\nOutputs: {summary}"},
                    ],
                    temperature=0.0,
                    max_tokens=160,
                )
                parsed = json.loads(raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip())
                verdict_raw = str(parsed.get("verdict", "pass")).lower()
                verdict: Verdict = (
                    verdict_raw if verdict_raw in {"pass", "retry", "replan", "manual_review"} else "manual_review"  # type: ignore[assignment]
                )
                notes = str(parsed.get("notes", ""))
            except Exception:
                verdict = "manual_review"
                notes = "Reflector unavailable; escalating safely."
                degraded = True
                if deps.on_reflection_fallback is not None:
                    deps.on_reflection_fallback("reflector_error")
            review_req = degraded or verdict == "manual_review"
            if review_req and deps.on_manual_review is not None:
                deps.on_manual_review("degraded" if degraded else "manual_review_verdict")
            return {
                "reflection_verdict": verdict,
                "reflection_notes": notes,
                "reflection_attempts": attempts,
                "degraded": degraded,
                "review_required": review_req,
            }
        finally:
            _observe("reflector", started)

    async def finalize_node(state: AgentState) -> dict[str, object]:
        started = time.monotonic()
        try:
            outputs = state.get("step_outputs") or {}
            tool_outputs = list(state.get("tool_outputs") or [])
            plan = state.get("plan")
            joined = "\n\n".join(outputs.values()).strip()

            if not joined:
                if plan and plan.has_failure():
                    return {"final_answer": "Task could not be completed due to a failed or rejected step."}
                return {"final_answer": NO_CONTEXT_MARKER}

            has_rag_step = plan is not None and any(s.agent == "rag" for s in plan.steps)
            final_text = preserve_citations(joined, tool_outputs) if has_rag_step else joined
            if has_rag_step and NO_CONTEXT_MARKER not in final_text and not validate_citations(final_text):
                if deps.on_manual_review is not None:
                    deps.on_manual_review("missing_citations")
                return {
                    "final_answer": f"{NO_CONTEXT_MARKER}. Refusing to publish uncited policy answer.",
                    "review_required": True,
                }
            return {"final_answer": final_text}
        finally:
            _observe("finalize", started)

    def route_after_dispatch(state: AgentState) -> Literal["hitl_gate", "dispatch", "finalize", "reflector"]:
        hitl = state.get("hitl") or HITLState()
        if hitl.phase == "pending":
            return "hitl_gate"
        plan = state.get("plan")
        if plan is not None and plan.ready_steps():
            return "dispatch"
        if is_simple_chat_fast_path(state, deps.safety):
            return "finalize"
        return "reflector"

    def route_after_reflect(state: AgentState) -> Literal["planner", "dispatch", "finalize"]:
        verdict = state.get("reflection_verdict")
        attempts = int(state.get("reflection_attempts", 0))
        if verdict == "replan" and attempts < 2:
            return "planner"
        if verdict == "retry" and attempts < 2:
            return "dispatch"
        return "finalize"

    def route_after_hitl(state: AgentState) -> Literal["dispatch", "finalize"]:
        hitl = state.get("hitl") or HITLState()
        return "finalize" if hitl.phase == "rejected" else "dispatch"

    graph: StateGraph[Any] = StateGraph(AgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("dispatch", dispatch_node)
    graph.add_node("hitl_gate", hitl_gate_node)
    graph.add_node("reflector", reflector_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "dispatch")
    graph.add_conditional_edges("dispatch", route_after_dispatch)
    graph.add_conditional_edges("hitl_gate", route_after_hitl)
    graph.add_conditional_edges("reflector", route_after_reflect)
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer)
