"""Chat API endpoints supporting standard JSON and SSE Streaming."""

import asyncio
import json
import logging
import time
import typing
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import suppress
from contextvars import Token
from typing import NamedTuple

from fastapi import APIRouter, Depends, HTTPException
from sse_starlette.sse import EventSourceResponse
from starlette.background import BackgroundTask

from src.agentic.api.chat_runner import (
    build_chat_response,
    build_crisis_response,
    build_crisis_sse_events,
    build_turn_execution_payload,
    crisis_answer_for,
)
from src.agentic.api.deps import get_graph, get_guardrails_dep, require_scope
from src.agentic.api.queue import (
    ChatExecutionQueue,
    QueueFullError,
    QueueTicket,
    QueueTimeoutError,
    QueueUnavailableError,
    get_chat_queue,
)
from src.agentic.core.config import get_settings
from src.agentic.core.deadline import (
    ExecutionDeadlineExceeded,
    ExecutionLeaseLost,
    run_with_deadline,
)
from src.agentic.core.errors import GuardrailUnavailable, GuardrailViolation
from src.agentic.core.execution_context import (
    ToolExecutionContext,
    reset_tool_execution_context,
    set_tool_execution_context,
)
from src.agentic.core.retry_budget import (
    _RETRY_BUDGET_VAR,
    RetryBudget,
    retry_budget_scope,
)
from src.agentic.core.schemas import (
    ChatRequest,
    ChatResponse,
)
from src.agentic.memory.thread_registry import (
    ThreadBusyError,
    ThreadOwnershipError,
    ThreadRegistry,
    ThreadRegistryUnavailable,
    get_thread_registry,
)
from src.agentic.observability.metrics import TTFT_DURATION
from src.agentic.orchestrator.state import build_turn_input
from src.agentic.safety.audit import record_audit_event
from src.agentic.safety.guardrails import GuardrailManager, StreamingOutputGuard

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])


async def _audit_chat_security_event(
    *,
    event_type: str,
    user: Mapping[str, object],
    thread_id: str,
    decision: str,
    details: Mapping[str, object] | None = None,
) -> None:
    """Best-effort audit for rejected chat requests without exposing raw input."""
    try:
        await asyncio.to_thread(
            record_audit_event,
            event_type=event_type,
            actor_id=str(user.get("user_id") or "anonymous_user"),
            thread_id=thread_id,
            decision=decision,
            details={
                "tenant_id": str(user.get("tenant_id") or ""),
                **dict(details or {}),
            },
        )
    except (OSError, RuntimeError, TypeError, ValueError):
        logger.exception("Failed to persist %s audit event for thread %s", event_type, thread_id)


async def _graph_state(graph: typing.Any, config: dict[str, object]) -> typing.Any:
    """Retrieve async graph state."""
    return await graph.aget_state(config)


def _reset_execution_context(token: Token[ToolExecutionContext | None]) -> None:
    """Reset request context without raising across SSE task boundaries."""
    try:
        reset_tool_execution_context(token)
    except (ValueError, RuntimeError):
        logger.debug("Skipped cross-context execution-context reset.")


def build_runtime_config(
    *,
    checkpoint_thread_id: str,
    owner_id: str,
    tenant_id: str,
    public_thread_id: str,
) -> dict[str, object]:
    """Build the LangGraph run config shared by invoke, stream, and resume.

    ``metadata`` is persisted by LangGraph checkpointers into the checkpoint's
    metadata column. RTBF enumeration queries that column, so owner and tenant
    must be attached here rather than only inside graph state (which is not
    queryable by ``data_lifecycle``).
    """
    return {
        "configurable": {"thread_id": checkpoint_thread_id},
        "metadata": {
            "user_id": owner_id,
            "tenant_id": tenant_id,
            "public_thread_id": public_thread_id,
        },
        "recursion_limit": get_settings().graph_recursion_limit,
    }


@router.get("/threads/{thread_id}", response_model=ChatResponse)
async def get_chat_thread_endpoint(
    thread_id: str,
    graph: typing.Any = Depends(get_graph),
    guardrails: GuardrailManager = Depends(get_guardrails_dep),
    user: dict[str, typing.Any] = Depends(require_scope("chat:invoke")),
) -> ChatResponse:
    """Read a thread for its owner; pending HITL state is never approver-owned."""
    owner_id = str(user.get("user_id") or "anonymous_user")
    tenant_id = str(user.get("tenant_id") or get_settings().rag_default_tenant_id)
    registry = get_thread_registry()
    try:
        registered_owner = await registry.owner(thread_id, tenant_id)
        if registered_owner is None or registered_owner != owner_id:
            raise HTTPException(status_code=404, detail="Thread was not found.")
        checkpoint_thread_id = await registry.checkpoint_thread_id(
            thread_id, owner_id, tenant_id
        )
        config = build_runtime_config(
            checkpoint_thread_id=checkpoint_thread_id,
            owner_id=owner_id,
            tenant_id=tenant_id,
            public_thread_id=thread_id,
        )
        snapshot = await _graph_state(graph, config)
    except HTTPException:
        raise
    except ThreadRegistryUnavailable as exc:
        raise HTTPException(status_code=503, detail="Thread registry is unavailable.") from exc
    except Exception as exc:
        logger.warning("Thread %s could not be read: %s", thread_id, exc)
        raise HTTPException(status_code=404, detail="Thread was not found.") from exc
    values = getattr(snapshot, "values", None)
    if not isinstance(values, Mapping):
        raise HTTPException(status_code=404, detail="Thread was not found.")
    return await build_chat_response(
        thread_id=thread_id,
        owner_id=owner_id,
        final_state=values,
        state_snapshot=snapshot,
        guardrails=guardrails,
    )


@router.post("", response_model=ChatResponse)
async def chat_endpoint(
    req: ChatRequest,
    graph: typing.Any = Depends(get_graph),
    guardrails: GuardrailManager = Depends(get_guardrails_dep),
    user: dict[str, typing.Any] = Depends(require_scope("chat:invoke")),
) -> ChatResponse:
    """Standard non-streaming chat endpoint."""
    thread_id = req.thread_id or str(uuid.uuid4())
    owner_id = str(user.get("user_id") or "anonymous_user")
    default_tenant = get_settings().rag_default_tenant_id
    tenant_id = str(user.get("tenant_id") or default_tenant)
    registry = get_thread_registry()
    try:
        checkpoint_thread_id = await registry.claim(thread_id, owner_id, tenant_id)
    except ThreadOwnershipError as exc:
        await _audit_chat_security_event(
            event_type="thread_access_denied",
            user=user,
            thread_id=thread_id,
            decision="denied",
            details={"reason": "owned_by_another_principal"},
        )
        raise HTTPException(status_code=403, detail="Thread is owned by another principal.") from exc
    except ThreadRegistryUnavailable as exc:
        raise HTTPException(status_code=503, detail="Thread registry is unavailable.") from exc

    try:
        # Full guardrail (regex + semantic) plus structured metadata sanitization.
        clean_query = await guardrails.asanitize_input(req.query, tenant_id=tenant_id)
        safe_metadata = await asyncio.to_thread(
            guardrails.sanitize_context, req.metadata, tenant_id=tenant_id
        )
    except GuardrailUnavailable as gu:
        logger.error("Guardrail infrastructure unavailable: %s", gu)
        raise HTTPException(
            status_code=503,
            detail="Safety guardrail is temporarily unavailable.",
        ) from gu
    except GuardrailViolation as gv:
        await _audit_chat_security_event(
            event_type="guardrail_violation",
            user=user,
            thread_id=thread_id,
            decision="blocked",
            details={"rule": gv.rule, "stage": "input"},
        )
        raise HTTPException(
            status_code=400,
            detail=f"{gv.message} (rule: {gv.rule})",
        ) from gv

    crisis_answer = crisis_answer_for(guardrails, clean_query)
    if crisis_answer:
        return build_crisis_response(thread_id=thread_id, owner_id=owner_id, answer=crisis_answer)

    settings = get_settings()
    chat_queue = get_chat_queue()
    slot_ticket: QueueTicket | None = None
    if settings.chat_queue_enabled:
        try:
            slot_ticket = await chat_queue.acquire_slot()
        except (QueueFullError, QueueTimeoutError, QueueUnavailableError) as exc:
            raise HTTPException(
                status_code=503,
                detail=str(exc),
                headers={"Retry-After": "5"},
            ) from exc

    lease_token = ""
    lease_heartbeat: asyncio.Task[None] | None = None
    lease_lost = asyncio.Event()
    try:
        try:
            lease_token = await registry.acquire_lease(thread_id, owner_id, tenant_id)
            lease_heartbeat = registry.start_lease_heartbeat(
                thread_id, lease_token, tenant_id, lost_event=lease_lost
            )
        except ThreadBusyError as exc:
            raise HTTPException(
                status_code=409,
                detail="Thread is already processing another request.",
            ) from exc
        except ThreadRegistryUnavailable as exc:
            raise HTTPException(status_code=503, detail="Thread lease registry is unavailable.") from exc

        config = build_runtime_config(
            checkpoint_thread_id=checkpoint_thread_id,
            owner_id=owner_id,
            tenant_id=tenant_id,
            public_thread_id=thread_id,
        )
        initial_input, exec_ctx = build_turn_execution_payload(
            clean_query=clean_query,
            thread_id=thread_id,
            owner_id=owner_id,
            tenant_id=tenant_id,
            safe_metadata=safe_metadata,
            user=user,
        )
        allocation_token = set_tool_execution_context(exec_ctx)
        try:
            with retry_budget_scope():
                final_state = await run_with_deadline(
                    graph.ainvoke(initial_input, config=config),
                    timeout=float(settings.graph_execution_timeout_seconds),
                    lease_lost=lease_lost,
                    label=f"chat thread {thread_id}",
                )
                # Read the interrupt snapshot while the lease is still held: a concurrent
                # request must not advance the same checkpoint between invoke and read.
                state_snapshot = await _graph_state(graph, config)
        except ExecutionLeaseLost as exc:
            raise HTTPException(
                status_code=409,
                detail="Thread ownership was lost during execution; the result was discarded.",
            ) from exc
        except ExecutionDeadlineExceeded as exc:
            raise HTTPException(
                status_code=504,
                detail="Agent execution timed out.",
            ) from exc
        except Exception as e:
            logger.error(f"Execution error on thread {thread_id}: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail="Agent execution failed.") from e
        finally:
            reset_tool_execution_context(allocation_token)
            await registry.stop_lease_heartbeat(lease_heartbeat)
            if lease_token:
                await registry.release_lease(thread_id, lease_token, tenant_id)
    finally:
        if slot_ticket is not None:
            await chat_queue.release_slot(slot_ticket)

    return await build_chat_response(
        thread_id=thread_id,
        owner_id=str(user.get("user_id") or owner_id),
        final_state=final_state,
        state_snapshot=state_snapshot,
        guardrails=guardrails,
    )


class _StreamSetup(NamedTuple):
    """Validated request state shared by the SSE endpoint and event generator."""

    registry: ThreadRegistry
    thread_id: str
    owner_id: str
    tenant_id: str
    checkpoint_thread_id: str
    clean_query: str
    safe_metadata: dict[str, object]
    ownership_error: str


async def _prepare_chat_stream(
    req: ChatRequest,
    guardrails: GuardrailManager,
    user: Mapping[str, object],
) -> _StreamSetup | EventSourceResponse:
    """Claim the thread and sanitize input, returning an SSE error on rejection."""
    thread_id = req.thread_id or str(uuid.uuid4())
    owner_id = str(user.get("user_id") or "anonymous_user")
    default_tenant = get_settings().rag_default_tenant_id
    tenant_id = str(user.get("tenant_id") or default_tenant)
    registry = get_thread_registry()
    try:
        checkpoint_thread_id = await registry.claim(thread_id, owner_id, tenant_id)
    except ThreadOwnershipError:
        checkpoint_thread_id = ""
        ownership_error = "Thread is owned by another principal."
        await _audit_chat_security_event(
            event_type="thread_access_denied",
            user=user,
            thread_id=thread_id,
            decision="denied",
            details={"reason": "owned_by_another_principal"},
        )
    except ThreadRegistryUnavailable:
        checkpoint_thread_id = ""
        ownership_error = "Thread registry is unavailable."
    else:
        ownership_error = ""

    try:
        clean_query = await guardrails.asanitize_input(req.query, tenant_id=tenant_id)
        safe_metadata = await asyncio.to_thread(
            guardrails.sanitize_context, req.metadata, tenant_id=tenant_id
        )
    except GuardrailUnavailable as gu:
        logger.error("Guardrail infrastructure unavailable: %s", gu)
        raise HTTPException(
            status_code=503,
            detail="Safety guardrail is temporarily unavailable.",
        ) from gu
    except GuardrailViolation as gv:
        gv_msg = str(gv)
        await _audit_chat_security_event(
            event_type="guardrail_violation",
            user=user,
            thread_id=thread_id,
            decision="blocked",
            details={"rule": gv.rule, "stage": "input"},
        )

        async def err_gen() -> AsyncIterator[dict[str, typing.Any]]:
            yield {
                "event": "error",
                "data": json.dumps({"error": gv_msg, "type": "GuardrailViolation"}),
            }

        return EventSourceResponse(err_gen())

    crisis_answer = crisis_answer_for(guardrails, clean_query)
    if not ownership_error and crisis_answer:
        return EventSourceResponse(build_crisis_sse_events(thread_id=thread_id, answer=crisis_answer))

    return _StreamSetup(
        registry=registry,
        thread_id=thread_id,
        owner_id=owner_id,
        tenant_id=tenant_id,
        checkpoint_thread_id=checkpoint_thread_id,
        clean_query=clean_query,
        safe_metadata=safe_metadata,
        ownership_error=ownership_error,
    )


@router.post("/stream")
async def chat_stream_endpoint(
    req: ChatRequest,
    graph: typing.Any = Depends(get_graph),
    guardrails: GuardrailManager = Depends(get_guardrails_dep),
    user: dict[str, typing.Any] = Depends(require_scope("chat:invoke")),
) -> EventSourceResponse:
    """Server-Sent Events (SSE) streaming endpoint."""
    request_start_time = time.perf_counter()
    setup = await _prepare_chat_stream(req, guardrails, user)
    if isinstance(setup, EventSourceResponse):
        return setup
    registry = setup.registry
    thread_id, owner_id, tenant_id = setup.thread_id, setup.owner_id, setup.tenant_id
    checkpoint_thread_id, clean_query = setup.checkpoint_thread_id, setup.clean_query
    safe_metadata, ownership_error = setup.safe_metadata, setup.ownership_error

    settings = get_settings()
    chat_queue = get_chat_queue()
    if settings.chat_queue_enabled:
        try:
            q_stats = await chat_queue.get_stats()
            if q_stats["waiting"] >= q_stats["max_queue_depth"]:
                raise HTTPException(
                    status_code=503,
                    detail="Chat execution queue is full; please retry shortly.",
                    headers={"Retry-After": "5"},
                )
        except QueueUnavailableError as exc:
            raise HTTPException(
                status_code=503,
                detail=str(exc),
                headers={"Retry-After": "5"},
            ) from exc

    lease_token = ""
    lease_heartbeat: asyncio.Task[None] | None = None
    lease_lost = asyncio.Event()
    slot_ticket: QueueTicket | None = None
    if not ownership_error:
        try:
            lease_token = await registry.acquire_lease(thread_id, owner_id, tenant_id)
            lease_heartbeat = registry.start_lease_heartbeat(
                thread_id, lease_token, tenant_id, lost_event=lease_lost
            )
        except ThreadBusyError:
            async def busy_gen() -> AsyncIterator[dict[str, typing.Any]]:
                yield {
                    "event": "error",
                    "data": json.dumps(
                        {"error": "Thread is already processing another request."}
                    ),
                }

            return EventSourceResponse(busy_gen())
        except ThreadRegistryUnavailable as exc:
            raise HTTPException(
                status_code=503, detail="Thread lease registry is unavailable."
            ) from exc

    config = build_runtime_config(
        checkpoint_thread_id=checkpoint_thread_id,
        owner_id=owner_id,
        tenant_id=tenant_id,
        public_thread_id=thread_id,
    )
    initial_input = build_turn_input(
        user_query=clean_query,
        thread_id=thread_id,
        metadata={
            **safe_metadata,
            "user_id": owner_id,
            "public_thread_id": thread_id,
            "user_roles": list(user.get("roles") or [user.get("role", "guest")]),
            "department": str(user.get("department") or "public"),
            "client_id": str(user.get("client_id") or "unattributed"),
            "tenant_id": tenant_id,
        },
    )

    slot_state: dict[str, object] = {
        "lease_token": lease_token,
        "lease_heartbeat": lease_heartbeat,
        "lease_lost": lease_lost,
        "slot_ticket": slot_ticket,
    }

    async def _release_lease_background() -> None:
        heartbeat = slot_state.get("lease_heartbeat")
        if isinstance(heartbeat, asyncio.Task):
            await registry.stop_lease_heartbeat(heartbeat)
            slot_state["lease_heartbeat"] = None
        if slot_state["lease_token"]:
            await registry.release_lease(thread_id, str(slot_state["lease_token"]), tenant_id)
            slot_state["lease_token"] = ""
        if isinstance(slot_state["slot_ticket"], QueueTicket):
            await chat_queue.release_slot(slot_state["slot_ticket"])
            slot_state["slot_ticket"] = None

    return EventSourceResponse(
        _stream_event_generator(
            graph=graph,
            guardrails=guardrails,
            user=user,
            registry=registry,
            chat_queue=chat_queue,
            queue_enabled=settings.chat_queue_enabled,
            thread_id=thread_id,
            owner_id=owner_id,
            tenant_id=tenant_id,
            clean_query=clean_query,
            ownership_error=ownership_error,
            config=config,
            initial_input=initial_input,
            slot_state=slot_state,
            request_start_time=request_start_time,
        ),
        background=BackgroundTask(_release_lease_background),
    )


async def _finalize_stream_output(
    *,
    chain_name: str,
    output: dict[str, object],
    guardrails: GuardrailManager,
    stream_guard: StreamingOutputGuard,
    buffered_rag_tokens: list[tuple[str, str]],
    saw_rag_step: bool,
    first_token_emitted: bool,
    stream_start_time: float,
    active_trace_id: str,
    active_span_id: str,
    thread_id: str,
    streamed_subagent_tokens: bool = False,
) -> tuple[list[dict[str, object]], bool]:
    """Validate and turn a graph finalize event into SSE events."""
    emitted: list[dict[str, object]] = []

    def emit_token(token: str, node: str) -> None:
        nonlocal first_token_emitted
        if not first_token_emitted:
            first_token_emitted = True
            TTFT_DURATION.labels(endpoint="chat_stream").observe(
                time.perf_counter() - stream_start_time
            )
        emitted.append(
            {
                "event": "token",
                "data": json.dumps(
                    {
                        "token": token,
                        "node": node,
                        "trace_id": active_trace_id,
                        "span_id": active_span_id,
                    }
                ),
            }
        )

    flushed = stream_guard.flush()
    final_ans = output.get("final_answer")
    sanitized_final = (
        await asyncio.to_thread(guardrails.sanitize_output, str(final_ans))
        if final_ans
        else None
    )
    if chain_name == "fast_finalize" and sanitized_final:
        if streamed_subagent_tokens:
            if flushed:
                emit_token(flushed, "fast_finalize")
        else:
            emit_token(sanitized_final, "fast_finalize")
    elif saw_rag_step and sanitized_final and sanitized_final.startswith("**Manual Review Required**"):
        buffered_rag_tokens.clear()
        emit_token(sanitized_final, "finalize")
    else:
        for token, node in buffered_rag_tokens:
            emit_token(token, node)
        buffered_rag_tokens.clear()
        if flushed:
            emit_token(flushed, "llm")
    if sanitized_final:
        emitted.append(
            {
                "event": "final",
                "data": json.dumps(
                    {
                        "final_answer": sanitized_final,
                        "thread_id": thread_id,
                        "trace_id": active_trace_id,
                        "span_id": active_span_id,
                        "metadata": {
                            "ai_generated": True,
                            "disclaimer": "AI-generated response. Verify critical decisions and cited sources.",
                        },
                    }
                ),
            }
        )
    return emitted, first_token_emitted


_STREAM_LEASE_LOST_ERROR = "Thread ownership was lost during execution; the result was discarded."


async def _bounded_graph_events(
    graph: typing.Any,
    initial_input: dict[str, object],
    *,
    config: dict[str, object],
    lease_lost: asyncio.Event | None,
) -> AsyncGenerator[dict[str, typing.Any], None]:
    """Yield graph events under a total deadline and the live thread lease.

    The deadline is enforced around graph pulls rather than around ``yield``:
    wrapping a yield in ``asyncio.timeout`` lets the timeout fire while the
    consumer is executing outside the generator, leaking cancellation into
    unrelated request work. Every exit path explicitly closes the upstream
    event stream so its ``finally`` blocks run deterministically.
    """
    timeout = float(get_settings().graph_execution_timeout_seconds)
    deadline = time.monotonic() + timeout
    stream = graph.astream_events(initial_input, config=config, version="v2").__aiter__()
    aclose = getattr(stream, "aclose", None)
    try:
        while True:
            if lease_lost is not None and lease_lost.is_set():
                raise ExecutionLeaseLost(_STREAM_LEASE_LOST_ERROR)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            try:
                async with asyncio.timeout(remaining):
                    event = await stream.__anext__()
            except StopAsyncIteration:
                break
            if lease_lost is not None and lease_lost.is_set():
                raise ExecutionLeaseLost(_STREAM_LEASE_LOST_ERROR)
            yield event
    except ExecutionLeaseLost:
        yield {"__stream_error__": _STREAM_LEASE_LOST_ERROR}
    except TimeoutError:
        yield {"__stream_error__": "Agent execution timed out."}
    finally:
        if callable(aclose):
            with suppress(Exception):
                await aclose()


async def _stream_event_generator(
    *,
    graph: typing.Any,
    guardrails: GuardrailManager,
    user: Mapping[str, object],
    registry: ThreadRegistry,
    chat_queue: ChatExecutionQueue,
    queue_enabled: bool,
    thread_id: str,
    owner_id: str,
    tenant_id: str,
    clean_query: str,
    ownership_error: str,
    config: dict[str, object],
    initial_input: dict[str, object],
    slot_state: dict[str, object],
    request_start_time: float | None = None,
) -> AsyncIterator[dict[str, object]]:
    """Stream SSE events for a queued chat execution."""
    allocation_token = set_tool_execution_context(
        ToolExecutionContext(
            agent_name="supervisor",
            step_id="orchestration",
            owner_id=owner_id,
            client_id=str(user.get("client_id") or "unattributed"),
            department=str(user.get("department") or "public"),
            tenant_id=tenant_id,
        )
    )
    stream_guard = StreamingOutputGuard(manager=guardrails)
    bounded_events: AsyncGenerator[dict[str, typing.Any], None] | None = None
    stream_start_time = request_start_time if request_start_time is not None else time.perf_counter()
    first_token_emitted = False
    saw_rag_step = False
    saw_reflection = False
    fast_path_plan = False
    streamed_subagent_tokens = False
    buffered_rag_tokens: list[tuple[str, str]] = []
    announced_model_runs: set[str] = set()
    from opentelemetry import trace as otel_trace
    current_span = otel_trace.get_current_span()
    span_ctx = current_span.get_span_context() if current_span else None
    active_trace_id = (
        format(span_ctx.trace_id, "032x")
        if span_ctx and span_ctx.is_valid
        else uuid.uuid4().hex
    )
    active_span_id = (
        format(span_ctx.span_id, "016x")
        if span_ctx and span_ctx.is_valid
        else uuid.uuid4().hex[:16]
    )
    try:
        if ownership_error:
            yield {
                "event": "error",
                "data": json.dumps({"error": ownership_error, "trace_id": active_trace_id}),
            }
            return
        if queue_enabled:
            try:
                async for sse_ev in chat_queue.stream_wait_sse_events(
                    thread_id=thread_id, trace_id=active_trace_id, slot_state=slot_state
                ):
                    yield sse_ev
            except (QueueFullError, QueueTimeoutError, QueueUnavailableError) as exc:
                yield {
                    "event": "error",
                    "data": json.dumps(
                        {"error": str(exc), "type": exc.__class__.__name__, "trace_id": active_trace_id}
                    ),
                }
                return
        if not ownership_error and not slot_state["lease_token"]:
            try:
                slot_state["lease_token"] = await registry.acquire_lease(
                    thread_id, owner_id, tenant_id
                )
                fallback_lost = slot_state.get("lease_lost")
                slot_state["lease_heartbeat"] = registry.start_lease_heartbeat(
                    thread_id,
                    str(slot_state["lease_token"]),
                    tenant_id,
                    lost_event=fallback_lost if isinstance(fallback_lost, asyncio.Event) else None,
                )
            except ThreadBusyError:
                yield {
                    "event": "error",
                    "data": json.dumps(
                        {"error": "Thread is already processing another request."}
                    ),
                }
                return
            except ThreadRegistryUnavailable:
                yield {
                    "event": "error",
                    "data": json.dumps({"error": "Thread lease registry is unavailable."}),
                }
                return

        yield {
            "event": "start",
            "data": json.dumps(
                {"thread_id": thread_id, "query": clean_query, "trace_id": active_trace_id}
            ),
        }

        _RETRY_BUDGET_VAR.set(RetryBudget())
        lease_lost = slot_state.get("lease_lost")
        if not isinstance(lease_lost, asyncio.Event):
            lease_lost = None
        bounded_events = _bounded_graph_events(
            graph, initial_input, config=config, lease_lost=lease_lost
        )
        async for event in bounded_events:
            stream_error = event.get("__stream_error__")
            if stream_error:
                yield {
                    "event": "error",
                    "data": json.dumps(
                        {"error": str(stream_error), "trace_id": active_trace_id}
                    ),
                }
                return
            kind = event.get("event")
            event_name = str(event.get("name") or "")
            node_name = event.get("metadata", {}).get("langgraph_node") or event_name
            chain_name = event_name or str(node_name or "")
            output = event.get("data", {}).get("output")

            if (
                kind == "on_chain_end"
                and chain_name == "planner"
                and isinstance(output, dict)
            ):
                plan = output.get("plan")
                if plan:
                    plan_steps = list(getattr(plan, "steps", []) or [])
                    if any(getattr(s, "agent", None) == "rag" for s in plan_steps):
                        saw_rag_step = True
                    fast_path_plan = (
                        get_settings().enable_chat_fast_path
                        and not bool(output.get("degraded"))
                        and not saw_reflection
                        and len(plan_steps) == 1
                        and getattr(plan_steps[0], "agent", None) == "chat"
                        and getattr(plan_steps[0], "risk_level", None) == "low"
                    )
                    yield {
                        "event": "plan",
                        "data": json.dumps(
                            {
                                "plan": plan.model_dump()
                                if hasattr(plan, "model_dump")
                                else plan,
                                "trace_id": active_trace_id,
                            }
                        ),
                    }

            elif (
                kind == "on_chain_end"
                and chain_name == "reflector"
                and isinstance(output, dict)
            ):
                saw_reflection = True
                fast_path_plan = False

            elif (
                kind == "on_chain_end"
                and chain_name == "dispatch"
                and isinstance(output, dict)
            ):
                yield {
                    "event": "step_complete",
                    "data": json.dumps(
                        {
                            "step_index": output.get("current_step_index"),
                            "trace_id": active_trace_id,
                        }
                    ),
                }

            elif kind == "on_custom_event" and event_name == "subagent_token":
                custom_data = event.get("data") or {}
                if isinstance(custom_data, dict):
                    token_content = str(custom_data.get("token") or "")
                    token_node = str(custom_data.get("node") or "agent")
                    if token_content and fast_path_plan:
                        clean_token = stream_guard.feed(token_content)
                        if clean_token:
                            streamed_subagent_tokens = True
                            if not first_token_emitted:
                                first_token_emitted = True
                                TTFT_DURATION.labels(endpoint="chat_stream").observe(
                                    time.perf_counter() - stream_start_time
                                )
                            yield {
                                "event": "token",
                                "data": json.dumps(
                                    {
                                        "token": clean_token,
                                        "node": token_node,
                                        "trace_id": active_trace_id,
                                        "span_id": active_span_id,
                                    }
                                ),
                            }
                        if stream_guard.safety_flags:
                            flag = stream_guard.safety_flags.pop(0)
                            yield {
                                "event": "safety_flag",
                                "data": json.dumps({**flag, "trace_id": active_trace_id}),
                            }

            elif kind == "on_chat_model_stream" and node_name == "finalize":
                chunk = event.get("data", {}).get("chunk")
                if chunk and hasattr(chunk, "content") and chunk.content:
                    token_content = str(chunk.content)
                    clean_token = stream_guard.feed(token_content)
                    if clean_token:
                        if saw_rag_step:
                            # Buffer RAG synthesis tokens until finalize validates citations.
                            buffered_rag_tokens.append((clean_token, node_name or "llm"))
                        else:
                            if not first_token_emitted:
                                first_token_emitted = True
                                TTFT_DURATION.labels(endpoint="chat_stream").observe(
                                    time.perf_counter() - stream_start_time
                                )
                            yield {
                                "event": "token",
                                "data": json.dumps(
                                    {
                                        "token": clean_token,
                                        "node": node_name or "llm",
                                        "trace_id": active_trace_id,
                                        "span_id": active_span_id,
                                    }
                                ),
                            }
                    if stream_guard.safety_flags:
                        flag = stream_guard.safety_flags.pop(0)
                        yield {
                            "event": "safety_flag",
                            "data": json.dumps({**flag, "trace_id": active_trace_id}),
                        }

            elif kind == "on_chat_model_stream":
                progress_key = str(
                    event.get("run_id") or f"{node_name or 'agent'}:anonymous"
                )
                if progress_key not in announced_model_runs:
                    announced_model_runs.add(progress_key)
                    yield {
                        "event": "step_progress",
                        "data": json.dumps(
                            {"node": node_name or "agent", "trace_id": active_trace_id}
                        ),
                    }

            elif (
                kind == "on_chain_end"
                and chain_name in {"finalize", "fast_finalize"}
                and isinstance(output, dict)
            ):
                events, first_token_emitted = await _finalize_stream_output(
                    chain_name=chain_name,
                    output=output,
                    guardrails=guardrails,
                    stream_guard=stream_guard,
                    buffered_rag_tokens=buffered_rag_tokens,
                    saw_rag_step=saw_rag_step,
                    streamed_subagent_tokens=streamed_subagent_tokens,
                    first_token_emitted=first_token_emitted,
                    stream_start_time=stream_start_time,
                    active_trace_id=active_trace_id,
                    active_span_id=active_span_id,
                    thread_id=thread_id,
                )
                for emitted_event in events:
                    yield emitted_event

        final_flushed = stream_guard.flush()
        if final_flushed:
            yield {
                "event": "token",
                "data": json.dumps(
                    {
                        "token": final_flushed,
                        "node": "llm",
                        "trace_id": active_trace_id,
                        "span_id": active_span_id,
                    }
                ),
            }

        state_snapshot = await _graph_state(graph, config)
        if state_snapshot.next:
            tasks = state_snapshot.tasks
            interrupt_val = (
                tasks[0].interrupts[0].value
                if tasks and tasks[0].interrupts
                else "High-risk action"
            )
            safe_interrupt = await asyncio.to_thread(
                guardrails.sanitize_output, json.dumps(interrupt_val, default=str)
            )
            yield {
                "event": "hitl_required",
                "data": json.dumps(
                    {
                        "thread_id": thread_id,
                        "interrupt": safe_interrupt,
                        "resume_url": f"/api/v1/approvals/{thread_id}/resume",
                        "trace_id": active_trace_id,
                    }
                ),
            }

    except (asyncio.CancelledError, GeneratorExit):
        logger.info(f"SSE stream cancelled or closed by client on thread {thread_id}.")
        raise
    except Exception as e:
        logger.error(f"SSE stream error: {e}", exc_info=True)
        yield {
            "event": "error",
            "data": json.dumps(
                {"error": "Agent stream failed.", "trace_id": active_trace_id}
            ),
        }
    finally:
        if bounded_events is not None:
            await bounded_events.aclose()
        _reset_execution_context(allocation_token)
        heartbeat = slot_state.get("lease_heartbeat")
        if isinstance(heartbeat, asyncio.Task):
            await registry.stop_lease_heartbeat(heartbeat)
            slot_state["lease_heartbeat"] = None
        if slot_state["lease_token"]:
            await registry.release_lease(
                thread_id, str(slot_state["lease_token"]), tenant_id
            )
            slot_state["lease_token"] = ""
        if isinstance(slot_state["slot_ticket"], QueueTicket):
            await chat_queue.release_slot(slot_state["slot_ticket"])
            slot_state["slot_ticket"] = None
