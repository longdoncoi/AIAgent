"""A2A AgentExecutor, DefaultRequestHandler & A2AStarletteApplication server."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import socket
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Literal
from urllib.parse import urlparse

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.context import ServerCallContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskStore, TaskUpdater
from a2a.types import DataPart, InvalidParamsError, Part, Task, TextPart
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
from a2a.utils.errors import ServerError
from langchain_core.messages import HumanMessage, ToolMessage
from opentelemetry import trace
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, ValidationError
from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from src.agentic.a2a.cards import AgentCard
from src.agentic.a2a.identity import verify_request
from src.agentic.a2a.tenant import normalize_tenant_id
from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.errors import ToolCallApprovalRequired
from src.agentic.core.execution_context import (
    ToolExecutionContext,
    reset_tool_execution_context,
    set_tool_execution_context,
)
from src.agentic.observability.metrics_auth import authorize_metrics_request
from src.agentic.rag.tools import preserve_rag_citations
from src.agentic.safety.guardrails import get_guardrails
from src.agentic.tools.mcp_client import get_mcp_client_manager

logger = logging.getLogger(__name__)

_A2A_PROTECTED_POST_PATHS = frozenset({"/", "/a2a", "/a2a/tasks", "/a2a/tasks/stream"})


def _message_has_tool_calls(message: Any) -> bool:
    """Detect tool-call intent in a chat-model end event.

    Model calls that end in tool calls are intermediate ReAct steps; their
    streamed text is preamble/reasoning and must never become an A2A artifact.
    """
    if message is None:
        return False
    if getattr(message, "tool_calls", None) or getattr(message, "tool_call_chunks", None):
        return True
    generations = getattr(message, "generations", None)
    if not generations:
        return False
    for generation_group in generations:
        group = (
            generation_group
            if isinstance(generation_group, (list, tuple))
            else [generation_group]
        )
        for generation in group:
            inner = getattr(generation, "message", None)
            if inner is not None and _message_has_tool_calls(inner):
                return True
    return False


class RedisTaskStore(TaskStore):
    """Multi-pod A2A ``TaskStore`` backed by Redis with local in-memory fallback.

    Keys and fallback records are namespaced by the caller's tenant. The tenant
    is carried on the authenticated request as ``X-Tenant-ID`` and exposed via
    ``ServerCallContext.state["headers"]``. Missing tenant context fails closed
    in staging/production instead of falling back to a global namespace.
    """

    _UNSCOPED = "__unscoped__"

    def __init__(
        self,
        *,
        key_prefix: str = "agentic:a2a:task",
        ttl_seconds: int = 86400,
    ) -> None:
        self._key_prefix = key_prefix
        self._ttl_seconds = ttl_seconds
        self._fallback = InMemoryTaskStore()

    @staticmethod
    def _tenant_from_context(context: ServerCallContext | None) -> str:
        if context is None:
            return ""
        state = getattr(context, "state", None)
        if not isinstance(state, dict):
            return ""
        direct = normalize_tenant_id(state.get("tenant_id"))
        if direct:
            return direct
        headers = state.get("headers")
        if isinstance(headers, dict):
            for key, value in headers.items():
                if str(key).lower() == "x-tenant-id":
                    return normalize_tenant_id(value)
        return ""

    def _tenant(self, context: ServerCallContext | None) -> str | None:
        tenant = self._tenant_from_context(context)
        if tenant:
            return tenant
        if is_strict_env(get_settings()):
            logger.error(
                "A2A task store called without tenant context; refusing unscoped access."
            )
            return None
        return self._UNSCOPED

    def _redis_key(self, task_id: str, tenant_id: str) -> str:
        return f"{self._key_prefix}:tenant:{tenant_id}:{task_id}"

    @staticmethod
    def _fallback_id(task_id: str, tenant_id: str) -> str:
        return f"{tenant_id}:{task_id}"

    @staticmethod
    def _client() -> Any | None:
        settings = get_settings()
        target_url = settings.redis_state_url or settings.redis_url
        if not target_url:
            return None
        try:
            from src.agentic.core.redis import get_async_redis_client

            return get_async_redis_client(target_url, decode_responses=True)
        except Exception:
            return None

    async def save(self, task: Task, context: ServerCallContext | None = None) -> None:
        tenant_id = self._tenant(context)
        if tenant_id is None:
            return
        metadata = dict(task.metadata or {})
        existing_tenant = str(metadata.get("tenant_id") or "")
        if existing_tenant and existing_tenant != tenant_id:
            logger.error(
                "Refusing to persist A2A task '%s' across tenants (%s -> %s).",
                task.id,
                existing_tenant,
                tenant_id,
            )
            return
        metadata["tenant_id"] = tenant_id
        stored_task = task.model_copy(update={"metadata": metadata})
        await self._fallback.save(
            stored_task.model_copy(update={"id": self._fallback_id(task.id, tenant_id)}),
            context,
        )
        client = self._client()
        if client is not None:
            try:
                await client.set(
                    self._redis_key(task.id, tenant_id),
                    stored_task.model_dump_json(),
                    ex=self._ttl_seconds,
                )
            except Exception as exc:
                logger.warning("RedisTaskStore save failed for '%s': %s", task.id, exc)

    async def get(self, task_id: str, context: ServerCallContext | None = None) -> Task | None:
        tenant_id = self._tenant(context)
        if tenant_id is None:
            return None
        client = self._client()
        if client is not None:
            try:
                raw = await client.get(self._redis_key(task_id, tenant_id))
                if raw:
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8")
                    task = Task.model_validate_json(raw)
                    stored_tenant = str((task.metadata or {}).get("tenant_id") or "")
                    if stored_tenant and stored_tenant != tenant_id:
                        logger.error(
                            "Refusing cross-tenant A2A task read for '%s'.", task_id
                        )
                        return None
                    return task
            except Exception as exc:
                logger.warning("RedisTaskStore get failed for '%s': %s", task_id, exc)
        fallback = await self._fallback.get(
            self._fallback_id(task_id, tenant_id), context
        )
        if fallback is not None and fallback.id != task_id:
            return fallback.model_copy(update={"id": task_id})
        return fallback

    async def delete(self, task_id: str, context: ServerCallContext | None = None) -> None:
        tenant_id = self._tenant(context)
        if tenant_id is None:
            return
        await self._fallback.delete(self._fallback_id(task_id, tenant_id), context)
        client = self._client()
        if client is not None:
            try:
                await client.delete(self._redis_key(task_id, tenant_id))
                if tenant_id == self._UNSCOPED:
                    # Remove pre-migration flat keys in non-strict environments.
                    await client.delete(f"{self._key_prefix}:{task_id}")
            except Exception as exc:
                logger.warning("RedisTaskStore delete failed for '%s': %s", task_id, exc)


class A2ATaskPayload(BaseModel):
    instruction: str = Field(..., description="Actionable prompt instruction for the sub-agent")
    context: dict[str, Any] = Field(
        default_factory=dict, description="Contextual inputs (e.g. repo path, prior outputs)"
    )


class A2ATaskRequest(BaseModel):
    task_id: str = Field(..., description="Unique step or task identifier")
    caller: str = Field(default="supervisor", description="Calling agent or supervisor")
    target_agent: str = Field(..., description="Name of the targeted agent")
    payload: A2ATaskPayload
    metadata: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = Field(
        default=None,
        description="Optional idempotency key to deduplicate retried step executions",
    )


class A2ATaskResponse(BaseModel):
    task_id: str
    status: Literal["completed", "failed"]
    output: str
    error: str | None = None


def _valid_s2s_token(service_token: str | None) -> bool:
    if not service_token:
        return False
    settings = get_settings()
    valid_tokens = [settings.s2s_internal_token, *settings.s2s_accepted_tokens]
    return any(tok and hmac.compare_digest(service_token, tok) for tok in valid_tokens)


class _A2AServiceAuthMiddleware:
    """ASGI S2S authentication middleware protecting A2A JSON-RPC & task endpoints."""

    def __init__(self, app: Any) -> None:
        self.app = app

    @staticmethod
    async def _send_401(send: Any) -> None:
        body = json.dumps(
            {"detail": "Unauthorized: Invalid internal service-to-service authentication token."}
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            path = str(scope.get("path") or "/")
            method = str(scope.get("method") or "").upper()
            if method == "POST" and path in _A2A_PROTECTED_POST_PATHS:
                settings = get_settings()
                if settings.require_authentication:
                    headers = {k.lower(): v for k, v in scope.get("headers", [])}
                    supplied = headers.get(b"x-internal-service-token", b"").decode("utf-8")
                    if not _valid_s2s_token(supplied):
                        await self._send_401(send)
                        return
        await self.app(scope, receive, send)


class A2AAgentExecutor(AgentExecutor):
    """Official ``a2a-sdk`` ``AgentExecutor`` wrapping a compiled LangGraph agent."""

    def __init__(self, card: AgentCard, graph: Any) -> None:
        self.card = card
        self.graph = graph
        self._idempotency_cache: dict[str, tuple[float, A2ATaskResponse]] = {}
        self._idempotency_locks: dict[str, asyncio.Lock] = {}
        self._running_tasks: dict[str, asyncio.Task[Any]] = {}

    def _get_idempotency_lock(self, key: str) -> asyncio.Lock:
        lock = self._idempotency_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._idempotency_locks[key] = lock
        return lock

    def _evict_expired_idempotency(self, now: float) -> None:
        expired = [k for k, (exp, _) in self._idempotency_cache.items() if exp <= now]
        for k in expired:
            self._idempotency_cache.pop(k, None)
            self._idempotency_locks.pop(k, None)
        while len(self._idempotency_cache) > 1024:
            oldest = next(iter(self._idempotency_cache))
            self._idempotency_cache.pop(oldest, None)

    def _execution_context(self, request: A2ATaskRequest) -> ToolExecutionContext:
        """Derive authorization from a signed grant, never from caller booleans."""
        metadata = request.metadata
        if "hitl_approved" in metadata:
            logger.warning("Ignoring caller-supplied 'hitl_approved' flag in A2A metadata")
        return ToolExecutionContext(
            agent_name=self.card.name,
            step_id=request.task_id,
            approval_token=str(metadata["approval_token"]) if metadata.get("approval_token") else None,
            owner_id=str(metadata["owner_id"]) if metadata.get("owner_id") else None,
            step_fingerprint=str(metadata["step_fingerprint"])
            if metadata.get("step_fingerprint")
            else None,
            user_roles=tuple(str(role).lower() for role in (metadata.get("user_roles") or [])),
            department=str(metadata["department"]).lower()
            if metadata.get("department")
            else None,
            client_id=str(metadata["client_id"]) if metadata.get("client_id") else None,
            tenant_id=str(metadata["tenant_id"]) if metadata.get("tenant_id") else None,
        )

    def _safe_message(self, request: A2ATaskRequest) -> HumanMessage:
        """Sanitize every untrusted field before it enters the sub-agent prompt."""
        guardrails = get_guardrails()
        parts = [guardrails.sanitize_input(request.payload.instruction)]
        if request.payload.context:
            safe_context = guardrails.sanitize_context(request.payload.context)
            if safe_context:
                parts.append(
                    "\nAdditional Context: "
                    + json.dumps(safe_context, ensure_ascii=False, default=str)
                )
        return HumanMessage(content="".join(parts))

    def _shared_idempotency_client(self) -> Any | None:
        settings = get_settings()
        if settings.environment == "test":
            return None
        target_url = settings.redis_state_url or settings.redis_url
        if not target_url:
            return None
        try:
            from src.agentic.core.redis import get_redis_client

            return get_redis_client(target_url)
        except Exception:
            return None

    async def _get_cached_idempotent_response(self, cache_key: str) -> A2ATaskResponse | None:
        import time

        now = time.monotonic()
        self._evict_expired_idempotency(now)
        cached = self._idempotency_cache.get(cache_key)
        if cached and cached[0] > now:
            return cached[1]
        client = self._shared_idempotency_client()
        if client is not None:
            try:
                raw = await asyncio.to_thread(client.get, f"agentic:a2a:idem:{cache_key}")
                if raw:
                    data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
                    resp = A2ATaskResponse(**data)
                    self._idempotency_cache[cache_key] = (now + 300.0, resp)
                    return resp
            except Exception as exc:
                logger.debug("Shared idempotency read skipped: %s", exc)
        return None

    async def _store_idempotent_response(self, cache_key: str, response: A2ATaskResponse) -> None:
        import time

        if response.status != "completed":
            return
        now = time.monotonic()
        self._idempotency_cache[cache_key] = (now + 300.0, response)
        client = self._shared_idempotency_client()
        if client is not None:
            try:
                await asyncio.to_thread(
                    client.set,
                    f"agentic:a2a:idem:{cache_key}",
                    response.model_dump_json(),
                    ex=300,
                )
            except Exception as exc:
                logger.debug("Shared idempotency write skipped: %s", exc)

    def _scoped_idempotency_key(self, request: A2ATaskRequest) -> str | None:
        """Scopes request idempotency keys server-side by tenant, owner, thread, and turn."""
        idem_key = request.idempotency_key
        if not idem_key:
            return None
        meta = request.metadata or {}
        tenant_id = str(meta.get("tenant_id") or "")
        owner_id = str(meta.get("owner_id") or "")
        thread_id = str(meta.get("thread_id") or "")
        turn_id = str(meta.get("turn_id") or "")
        raw = f"{self.card.name}:{tenant_id}:{owner_id}:{thread_id}:{turn_id}:{idem_key}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _validate_target_agent(self, target_agent: str) -> None:
        if target_agent != self.card.name and target_agent != self.card.name.replace("_agent", ""):
            raise ServerError(
                error=InvalidParamsError(
                    message=f"Target agent mismatch: expected '{self.card.name}', got '{target_agent}'"
                )
            )

    def _request_from_sdk_context(self, context: RequestContext) -> A2ATaskRequest:
        """Translate an official ``a2a.server.agent_execution.RequestContext`` into ``A2ATaskRequest``."""
        raw_meta = dict(context.metadata or {})
        instruction = context.get_user_input()
        context_data: dict[str, Any] = {}
        if context.message and context.message.parts:
            for part in context.message.parts:
                part_root = getattr(part, "root", part)
                if isinstance(part_root, DataPart) and isinstance(part_root.data, dict):
                    if isinstance(part_root.data.get("context"), dict):
                        context_data.update(part_root.data["context"])
                    else:
                        context_data.update(part_root.data)

        step_id = str(raw_meta.get("step_id") or context.task_id or uuid.uuid4().hex)
        caller = str(raw_meta.get("caller") or "supervisor")
        target_agent = str(raw_meta.get("target_agent") or self.card.name)
        idem_key = str(raw_meta["idempotency_key"]) if raw_meta.get("idempotency_key") else None

        self._validate_target_agent(target_agent)
        req = A2ATaskRequest(
            task_id=step_id,
            caller=caller,
            target_agent=target_agent,
            payload=A2ATaskPayload(instruction=instruction, context=context_data),
            metadata=raw_meta,
            idempotency_key=idem_key,
        )
        try:
            verify_request(req, get_settings())
        except Exception as exc:
            raise ServerError(
                error=InvalidParamsError(message=f"A2A identity verification failed: {exc}")
            ) from exc
        return req

    async def execute(  # type: ignore[override]
        self,
        context: RequestContext | A2ATaskRequest,
        event_queue: EventQueue | None = None,
    ) -> A2ATaskResponse | None:
        """Execute either an official SDK ``RequestContext`` or an in-process ``A2ATaskRequest``."""
        if isinstance(context, A2ATaskRequest):
            return await self._execute_task_request(context)
        if event_queue is None:
            raise ValueError("event_queue is required when executing an A2A RequestContext")
        await self._execute_sdk(context, event_queue)
        return None

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Cancel an ongoing task and publish ``TaskState.canceled`` via ``TaskUpdater``."""
        task_id = context.task_id or uuid.uuid4().hex
        context_id = context.context_id or uuid.uuid4().hex
        running = self._running_tasks.get(task_id)
        if running is not None and not running.done():
            running.cancel()
        updater = TaskUpdater(event_queue, task_id, context_id)
        await updater.cancel(
            message=updater.new_agent_message([Part(root=TextPart(text="Task canceled by caller."))])
        )

    async def _execute_sdk(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Official ``DefaultRequestHandler`` / ``TaskUpdater`` execution path."""
        task_id = context.task_id or uuid.uuid4().hex
        context_id = context.context_id or uuid.uuid4().hex
        updater = TaskUpdater(event_queue, task_id, context_id)

        headers: dict[str, str] = {}
        if context.call_context and isinstance(context.call_context.state, dict):
            raw_headers = context.call_context.state.get("headers")
            if isinstance(raw_headers, dict):
                headers = {str(k): str(v) for k, v in raw_headers.items()}
        extracted_context = TraceContextTextMapPropagator().extract(carrier=headers)
        tracer = trace.get_tracer("agentic-a2a")

        req = self._request_from_sdk_context(context)
        current_task = asyncio.current_task()
        if current_task is not None:
            self._running_tasks[task_id] = current_task

        try:
            with tracer.start_as_current_span(
                f"a2a.agent.{self.card.name}", context=extracted_context
            ) as span:
                span.set_attribute("a2a.caller", req.caller)
                span.set_attribute("a2a.task_id", req.task_id)
                span.set_attribute("a2a.sdk_task_id", task_id)

                cache_key = self._scoped_idempotency_key(req)
                if cache_key is not None:
                    cached_resp = await self._get_cached_idempotent_response(cache_key)
                    if cached_resp is not None:
                        await updater.start_work()
                        await updater.add_artifact(
                            [Part(root=TextPart(text=cached_resp.output))],
                            name="response",
                            last_chunk=True,
                        )
                        await updater.complete(
                            message=updater.new_agent_message(
                                [Part(root=TextPart(text=cached_resp.output))]
                            )
                        )
                        return

                await updater.start_work()
                artifact_id = f"art-{uuid.uuid4().hex[:12]}"
                final_output = ""
                async for ev in self.execute_stream(
                    req, _verified=True, _skip_idempotency_lookup=True
                ):
                    ev_type = ev.get("event")
                    if ev_type == "token":
                        token = str(ev.get("token") or "")
                        if token:
                            await updater.add_artifact(
                                [Part(root=TextPart(text=token))],
                                artifact_id=artifact_id,
                                name="response",
                                append=bool(final_output),
                                last_chunk=False,
                            )
                            final_output += token
                    elif ev_type == "approval_required":
                        approval_payload = {
                            "type": "tool_call_approval_required",
                            "tool_name": str(ev.get("tool_name") or ""),
                            "arguments": dict(ev.get("arguments") or {}),
                            "args_digest": str(ev.get("args_digest") or ""),
                        }
                        await updater.requires_input(
                            message=updater.new_agent_message(
                                [Part(root=DataPart(data=approval_payload))]
                            ),
                            final=True,
                        )
                        return
                    elif ev_type == "completed":
                        final_output = str(ev.get("output") or final_output)
                    elif ev_type == "error":
                        await updater.failed(
                            message=updater.new_agent_message(
                                [Part(root=TextPart(text=str(ev.get("error") or "execution_failed")))]
                            )
                        )
                        return

                await updater.add_artifact(
                    [Part(root=TextPart(text=""))],
                    artifact_id=artifact_id,
                    name="response",
                    append=bool(final_output),
                    last_chunk=True,
                )
                await updater.complete(
                    message=updater.new_agent_message(
                        [Part(root=TextPart(text=final_output or "Task finished with empty response."))]
                    )
                )
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await updater.cancel(
                    message=updater.new_agent_message(
                        [Part(root=TextPart(text="Task execution cancelled."))]
                    )
                )
            raise
        except Exception as exc:
            error_id = uuid.uuid4().hex[:12]
            logger.error(
                "Error executing SDK A2A task in %s [error_id=%s]: %s",
                self.card.name,
                error_id,
                exc,
                exc_info=True,
            )
            await updater.failed(
                message=updater.new_agent_message(
                    [Part(root=TextPart(text=f"execution_failed (error_id={error_id})"))]
                )
            )
        finally:
            self._running_tasks.pop(task_id, None)

    async def _execute_task_request(self, request: A2ATaskRequest) -> A2ATaskResponse:
        """Executes a single step via the agent's internal LangGraph graph (idempotent when keyed)."""
        verify_request(request, get_settings())
        cache_key = self._scoped_idempotency_key(request)
        if cache_key is not None:
            cached_resp = await self._get_cached_idempotent_response(cache_key)
            if cached_resp is not None:
                return cached_resp
            lock = self._get_idempotency_lock(cache_key)
            try:
                async with lock:
                    cached_resp = await self._get_cached_idempotent_response(cache_key)
                    if cached_resp is not None:
                        return cached_resp
                    response = await self._execute_uncached(request)
                    await self._store_idempotent_response(cache_key, response)
                    return response
            finally:
                # Cancellation or an unexpected storage failure must not retain
                # one lock per attacker-controlled idempotency key forever.
                if cache_key not in self._idempotency_cache:
                    self._idempotency_locks.pop(cache_key, None)
        return await self._execute_uncached(request)

    async def _execute_uncached(self, request: A2ATaskRequest) -> A2ATaskResponse:
        """Executes a single step via the agent's internal LangGraph graph."""
        context_token = set_tool_execution_context(self._execution_context(request))
        try:
            approved_call = request.metadata.get("approved_tool_call")
            if isinstance(approved_call, dict) and approved_call.get("tool_name"):
                tool_name = str(approved_call["tool_name"])
                arguments = dict(approved_call.get("arguments") or {})
                output = await get_mcp_client_manager()._invoke(
                    self.card.name, tool_name, **arguments
                )
                return A2ATaskResponse(
                    task_id=request.task_id,
                    status="completed",
                    output=output,
                )
            initial_state = {"messages": [self._safe_message(request)]}

            result_state = await self.graph.ainvoke(initial_state)

            # Extract the last AI response and preserve structured RAG citations
            messages = result_state.get("messages", [])
            tool_outputs = [
                str(msg.content)
                for msg in messages
                if isinstance(msg, ToolMessage) and getattr(msg, "content", None)
            ]
            output = ""
            for msg in reversed(messages):
                if (
                    hasattr(msg, "content")
                    and msg.content
                    and not isinstance(msg, (HumanMessage, ToolMessage))
                ):
                    output = str(msg.content)
                    break

            if not output and messages:
                output = str(messages[-1].content)

            if tool_outputs:
                output = preserve_rag_citations(output, tool_outputs)

            return A2ATaskResponse(
                task_id=request.task_id,
                status="completed",
                output=output or "Task finished with empty response.",
            )
        except ToolCallApprovalRequired as req_exc:
            return A2ATaskResponse(
                task_id=request.task_id,
                status="failed",
                output="",
                error=json.dumps(
                    {
                        "type": "tool_call_approval_required",
                        "tool_name": req_exc.tool_name,
                        "arguments": req_exc.arguments,
                        "args_digest": req_exc.args_digest,
                    },
                    default=str,
                ),
            )
        except Exception as e:
            error_id = uuid.uuid4().hex[:12]
            logger.error(
                "Error executing A2A task in %s [error_id=%s]: %s",
                self.card.name,
                error_id,
                e,
                exc_info=True,
            )
            return A2ATaskResponse(
                task_id=request.task_id,
                status="failed",
                output="",
                error=f"execution_failed (error_id={error_id})",
            )
        finally:
            reset_tool_execution_context(context_token)

    async def execute_stream(
        self,
        request: A2ATaskRequest,
        *,
        _verified: bool = False,
        _skip_idempotency_lookup: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Streams tokens and execution lifecycle events from the sub-agent graph."""
        if not _verified:
            verify_request(request, get_settings())
        if isinstance(request.metadata.get("approved_tool_call"), dict):
            response = await self.execute(request)
            assert response is not None
            yield {"event": "start", "task_id": request.task_id, "agent": self.card.name}
            yield {
                "event": "completed" if response.status == "completed" else "error",
                "task_id": request.task_id,
                "output": response.output,
                "error": response.error,
            }
            return
        cache_key = self._scoped_idempotency_key(request)
        if cache_key is not None and not _skip_idempotency_lookup:
            cached_resp = await self._get_cached_idempotent_response(cache_key)
            if cached_resp is not None:
                yield {"event": "start", "task_id": request.task_id, "agent": self.card.name}
                yield {
                    "event": "token",
                    "task_id": request.task_id,
                    "agent": self.card.name,
                    "token": cached_resp.output,
                }
                yield {
                    "event": "completed",
                    "task_id": request.task_id,
                    "agent": self.card.name,
                    "output": cached_resp.output,
                }
                return

        accumulated_output: list[str] = []
        tool_outputs: list[str] = []
        context_token = set_tool_execution_context(self._execution_context(request))
        try:
            initial_state = {"messages": [self._safe_message(request)]}
            yield {
                "event": "start",
                "task_id": request.task_id,
                "agent": self.card.name,
            }
            if hasattr(self.graph, "astream_events"):
                # Buffer tokens per model run. A ReAct model call that ends in
                # tool calls may contain preamble/reasoning text; publishing it
                # would leak chain-of-thought and pollute the final artifact.
                # Only the terminal model run (no tool calls) is user-visible.
                model_buffers: dict[str, list[str]] = {}
                async for event in self.graph.astream_events(initial_state, version="v2"):
                    kind = event.get("event")
                    run_id = str(event.get("run_id") or "")
                    if kind == "on_chat_model_start":
                        model_buffers[run_id] = []
                    elif kind == "on_chat_model_stream":
                        chunk = event.get("data", {}).get("chunk")
                        if chunk and hasattr(chunk, "content") and chunk.content:
                            token = str(chunk.content)
                            if token:
                                model_buffers.setdefault(run_id, []).append(token)
                    elif kind == "on_chat_model_end":
                        pending = model_buffers.pop(run_id, [])
                        output = event.get("data", {}).get("output")
                        if not _message_has_tool_calls(output):
                            for token in pending:
                                accumulated_output.append(token)
                                yield {
                                    "event": "token",
                                    "task_id": request.task_id,
                                    "agent": self.card.name,
                                    "token": token,
                                }
                    elif kind == "on_tool_end":
                        tool_result = event.get("data", {}).get("output")
                        if tool_result is not None:
                            text = (
                                str(tool_result.content)
                                if hasattr(tool_result, "content")
                                else str(tool_result)
                            )
                            if text:
                                tool_outputs.append(text)
            else:
                res = await self._execute_task_request(request)
                if res.status == "failed":
                    try:
                        err_payload = json.loads(res.error or "{}")
                    except Exception:
                        err_payload = {}
                    if (
                        isinstance(err_payload, dict)
                        and err_payload.get("type") == "tool_call_approval_required"
                    ):
                        yield {
                            "event": "approval_required",
                            "task_id": request.task_id,
                            "agent": self.card.name,
                            "tool_name": str(err_payload.get("tool_name") or ""),
                            "arguments": dict(err_payload.get("arguments") or {}),
                            "args_digest": str(err_payload.get("args_digest") or ""),
                        }
                        return
                    yield {
                        "event": "error",
                        "task_id": request.task_id,
                        "agent": self.card.name,
                        "error": res.error or "execution_failed",
                    }
                    return
                yield {
                    "event": "token",
                    "task_id": request.task_id,
                    "agent": self.card.name,
                    "token": res.output,
                }
                accumulated_output.append(res.output)

            joined_output = "".join(accumulated_output)
            final_output = (
                preserve_rag_citations(joined_output, tool_outputs)
                if tool_outputs
                else joined_output
            )
            if len(final_output) > len(joined_output) and final_output.startswith(joined_output):
                yield {
                    "event": "token",
                    "task_id": request.task_id,
                    "agent": self.card.name,
                    "token": final_output[len(joined_output) :],
                }

            if cache_key is not None:
                await self._store_idempotent_response(
                    cache_key,
                    A2ATaskResponse(
                        task_id=request.task_id,
                        status="completed",
                        output=final_output,
                    ),
                )

            yield {
                "event": "completed",
                "task_id": request.task_id,
                "agent": self.card.name,
                "output": final_output,
            }
        except ToolCallApprovalRequired as req_exc:
            yield {
                "event": "approval_required",
                "task_id": request.task_id,
                "agent": self.card.name,
                "tool_name": req_exc.tool_name,
                "arguments": req_exc.arguments,
                "args_digest": req_exc.args_digest,
            }
            return
        except Exception as e:
            error_id = uuid.uuid4().hex[:12]
            logger.error(
                "Error in streaming A2A task in %s [error_id=%s]: %s",
                self.card.name,
                error_id,
                e,
                exc_info=True,
            )
            yield {
                "event": "error",
                "task_id": request.task_id,
                "agent": self.card.name,
                "error": f"execution_failed (error_id={error_id})",
            }
        finally:
            reset_tool_execution_context(context_token)


def _tcp_reachable(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def create_a2a_server(
    card: AgentCard,
    graph: Any,
    readiness_check: Callable[[], Awaitable[tuple[bool, dict[str, str]]]] | None = None,
    lifespan: Any | None = None,
    task_store: TaskStore | None = None,
) -> Starlette:
    """Build an official ``A2AStarletteApplication`` server backed by ``DefaultRequestHandler``."""
    executor = A2AAgentExecutor(card=card, graph=graph)
    settings = get_settings()
    if task_store is not None:
        effective_task_store = task_store
    elif settings.environment != "test" and (settings.redis_state_url or settings.redis_url):
        effective_task_store = RedisTaskStore()
    else:
        effective_task_store = InMemoryTaskStore()
    request_handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=effective_task_store,
    )
    a2a_app = A2AStarletteApplication(
        agent_card=card,
        http_handler=request_handler,
    )
    app = a2a_app.build(
        agent_card_url=AGENT_CARD_WELL_KNOWN_PATH,
        rpc_url="/a2a",
        lifespan=lifespan,
    )
    app.state.a2a_app = a2a_app
    app.state.a2a_handler = request_handler
    app.state.a2a_executor = executor
    app.state.task_store = effective_task_store

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "agent": card.name})

    async def ready(_request: Request) -> Response:
        """Readiness probe verifying downstream agent dependencies."""
        settings = get_settings()
        checks: dict[str, str] = {}
        is_ready = True
        if settings.require_model_gateway_ready:
            parsed = urlparse(settings.litellm_base_url)
            gw_ok = await asyncio.to_thread(
                _tcp_reachable,
                parsed.hostname or "localhost",
                parsed.port or (443 if parsed.scheme == "https" else 80),
            )
            checks["model_gateway"] = "ok" if gw_ok else "offline"
            if not gw_ok:
                is_ready = False
        if readiness_check is not None:
            dep_ok, dep_checks = await readiness_check()
            checks.update(dep_checks)
            if not dep_ok:
                is_ready = False
        return JSONResponse(
            status_code=200 if is_ready else 503,
            content={
                "status": "ready" if is_ready else "unhealthy",
                "agent": card.name,
                "checks": checks,
            },
        )

    async def metrics(request: Request) -> Response:
        """Expose the process registry scraped by the agent ServiceMonitor."""
        decision = authorize_metrics_request(
            request.headers.get("authorization"), get_settings()
        )
        if not decision.allowed:
            return JSONResponse(
                status_code=decision.status_code,
                content={"detail": decision.detail},
                headers=decision.headers,
            )
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    def _validate_target(target_agent: str) -> JSONResponse | None:
        if target_agent != card.name and target_agent != card.name.replace("_agent", ""):
            return JSONResponse(
                status_code=400,
                content={
                    "detail": f"Target agent mismatch: expected '{card.name}', got '{target_agent}'"
                },
            )
        return None

    async def run_task(raw_request: Request) -> Response:
        """Compatibility REST task endpoint delegating to the A2A executor."""
        try:
            body = await raw_request.json()
            task_req = A2ATaskRequest.model_validate(body)
        except ValidationError as exc:
            return JSONResponse(status_code=422, content={"detail": json.loads(exc.json())})
        except Exception:
            return JSONResponse(status_code=400, content={"detail": "Invalid JSON payload."})

        mismatch = _validate_target(task_req.target_agent)
        if mismatch is not None:
            return mismatch

        tracer = trace.get_tracer("agentic-a2a")
        extracted_context = TraceContextTextMapPropagator().extract(carrier=raw_request.headers)
        with tracer.start_as_current_span(
            f"a2a.agent.{card.name}", context=extracted_context
        ) as span:
            span.set_attribute("a2a.caller", task_req.caller)
            span.set_attribute("a2a.task_id", task_req.task_id)
            resp = await executor.execute(task_req)
            assert resp is not None
            return JSONResponse(resp.model_dump(mode="json"))

    async def run_task_stream(raw_request: Request) -> Response:
        """Compatibility SSE streaming endpoint delegating to the A2A executor."""
        try:
            body = await raw_request.json()
            task_req = A2ATaskRequest.model_validate(body)
        except ValidationError as exc:
            return JSONResponse(status_code=422, content={"detail": json.loads(exc.json())})
        except Exception:
            return JSONResponse(status_code=400, content={"detail": "Invalid JSON payload."})

        mismatch = _validate_target(task_req.target_agent)
        if mismatch is not None:
            return mismatch

        tracer = trace.get_tracer("agentic-a2a")
        extracted_context = TraceContextTextMapPropagator().extract(carrier=raw_request.headers)

        async def _stream_generator() -> AsyncIterator[dict[str, str]]:
            with tracer.start_as_current_span(
                f"a2a.agent.{card.name}.stream", context=extracted_context
            ) as span:
                span.set_attribute("a2a.caller", task_req.caller)
                span.set_attribute("a2a.task_id", task_req.task_id)
                span.set_attribute("a2a.stream", True)
                async for ev in executor.execute_stream(task_req):
                    yield {
                        "event": str(ev.get("event", "message")),
                        "data": json.dumps(ev, ensure_ascii=False),
                    }

        return EventSourceResponse(_stream_generator())

    sdk_extra_routes = [
        route
        for route in a2a_app.routes(agent_card_url="/a2a/card", rpc_url="/")
        if getattr(route, "path", None) in {"/", "/a2a/card"}
    ]
    app.routes.extend(
        [
            *sdk_extra_routes,
            Route("/health", health, methods=["GET"], name="health"),
            Route("/ready", ready, methods=["GET"], name="ready"),
            Route("/metrics", metrics, methods=["GET"], name="metrics"),
            Route("/a2a/tasks", run_task, methods=["POST"], name="a2a_tasks"),
            Route("/a2a/tasks/stream", run_task_stream, methods=["POST"], name="a2a_tasks_stream"),
        ]
    )
    app.add_middleware(_A2AServiceAuthMiddleware)
    return app
