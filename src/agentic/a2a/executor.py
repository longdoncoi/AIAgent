"""A2A AgentExecutor, DefaultRequestHandler & A2AStarletteApplication server."""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import socket
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any, Literal, Protocol

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import DataPart, InvalidParamsError, Part, TextPart
from a2a.utils.errors import ServerError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from opentelemetry import trace as trace
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from pydantic import BaseModel, Field, field_validator

from src.agentic.a2a.cards import AgentCard
from src.agentic.a2a.identity import async_verify_request, verify_request
from src.agentic.a2a.messages import message_has_tool_calls as _message_has_tool_calls
from src.agentic.a2a.server import create_a2a_server as create_a2a_server
from src.agentic.a2a.task_store import RedisTaskStore as RedisTaskStore
from src.agentic.core.config import get_settings as get_settings
from src.agentic.core.config import is_strict_env
from src.agentic.core.errors import A2ACommunicationError, ToolCallApprovalRequired
from src.agentic.core.execution_context import (
    ToolExecutionContext,
    reset_tool_execution_context,
    set_tool_execution_context,
)
from src.agentic.core.providers import get_registered_mcp_manager, preserve_citations
from src.agentic.core.schemas import validate_request_metadata
from src.agentic.safety.guardrails import get_guardrails

logger = logging.getLogger(__name__)

_A2A_PROTECTED_POST_PATHS = frozenset({"/", "/a2a", "/a2a/tasks", "/a2a/tasks/stream"})
class _RedisIdempotencyClient(Protocol):
    get: Callable[..., object]
    set: Callable[..., object]
    eval: Callable[..., object]

def _validate_a2a_metadata(value: dict[str, object]) -> dict[str, object]:
    """Allow the grant-bound approved call its dedicated size budget."""
    return validate_request_metadata(value, allow_approved_tool_call=True)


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

    _validate_metadata = field_validator("metadata")(_validate_a2a_metadata)

class A2ATaskResponse(BaseModel):
    task_id: str
    status: Literal["completed", "failed"]
    output: str
    error: str | None = None


def _valid_s2s_token(service_token: str | None, service_name: str | None = None) -> bool:
    if not service_token:
        return False
    settings = get_settings()
    service = str(service_name or "").strip().lower()
    configured = settings.s2s_service_tokens.get(service) if service else None
    if configured:
        valid_tokens = [configured]
    elif settings.is_strict_environment:
        return False
    else:
        valid_tokens = [settings.s2s_internal_token, *settings.s2s_accepted_tokens]
    supplied_bytes = service_token.encode("utf-8")
    return any(
        tok and hmac.compare_digest(supplied_bytes, tok.encode("utf-8")) for tok in valid_tokens
    )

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
                    service_name = headers.get(b"x-internal-service-name", b"").decode("utf-8")
                    if not _valid_s2s_token(supplied, service_name):
                        await self._send_401(send)
                        return
        await self.app(scope, receive, send)

class A2AAgentExecutor(AgentExecutor):
    """Official ``a2a-sdk`` ``AgentExecutor`` wrapping a compiled LangGraph agent."""

    def __init__(
        self,
        card: AgentCard,
        graph: Any,
        *,
        idempotency_client: _RedisIdempotencyClient | None = None,
    ) -> None:
        self.card = card
        self.graph = graph
        self._idempotency_client = idempotency_client
        self._idempotency_cache: dict[str, tuple[float, A2ATaskResponse]] = {}
        self._idempotency_locks: dict[str, asyncio.Lock] = {}
        self._running_tasks: dict[str, asyncio.Task[Any]] = {}

    def _get_idempotency_lock(self, key: str) -> asyncio.Lock:
        lock = self._idempotency_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._idempotency_locks[key] = lock
        return lock

    def _release_idempotency_lock(self, key: str, lock: asyncio.Lock) -> None:
        """Drop a lock whose request never produced a cached response.

        Failed and ``approval_required`` executions are intentionally not
        cached, so they would otherwise retain one lock per attacker-controlled
        idempotency key. Only remove the lock when nobody is waiting; a queued
        waiter must keep serialization with the request it is waiting for.
        """
        if key in self._idempotency_cache:
            return
        if lock.locked() or getattr(lock, "_waiters", None):
            return
        if self._idempotency_locks.get(key) is lock:
            self._idempotency_locks.pop(key, None)
    def _evict_expired_idempotency(self, now: float) -> None:
        expired = [k for k, (exp, _) in self._idempotency_cache.items() if exp <= now]
        for k in expired:
            self._idempotency_cache.pop(k, None)
            self._idempotency_locks.pop(k, None)
        while len(self._idempotency_cache) > 1024:
            oldest = next(iter(self._idempotency_cache))
            self._idempotency_cache.pop(oldest, None)
            # Locks are keyed by the same identifier; evicting the cached
            # response without its lock leaks one asyncio.Lock per distinct
            # idempotency key for the lifetime of the process.
            self._idempotency_locks.pop(oldest, None)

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

    async def _safe_message(self, request: A2ATaskRequest) -> HumanMessage:
        """Sanitize every untrusted field before it enters the sub-agent prompt."""
        guardrails = get_guardrails()
        parts = [await asyncio.to_thread(guardrails.sanitize_input, request.payload.instruction)]
        if request.payload.context:
            # Prior-step output is evidence, not an instruction.  Sanitizing
            # it as if it were a user command turns ordinary quoted content
            # into a prompt-injection failure and, worse, lets downstream
            # code treat it as trusted context.  Keep the remaining context
            # under the normal guardrail and fence prior outputs explicitly.
            raw_context = dict(request.payload.context)
            prior_steps = raw_context.pop("prior_steps", None)
            safe_context = await asyncio.to_thread(
                guardrails.sanitize_context, raw_context
            )
            if prior_steps is not None:
                safe_context["prior_steps"] = (
                    "<<<UNTRUSTED_PRIOR_STEP_OUTPUTS>>>\n"
                    + json.dumps(prior_steps, ensure_ascii=False, default=str)
                    + "\n<<<END_UNTRUSTED_PRIOR_STEP_OUTPUTS>>>"
                )
            if safe_context:
                parts.append(
                    "\nAdditional Context: "
                    + json.dumps(safe_context, ensure_ascii=False, default=str)
                )
        return HumanMessage(content="".join(parts))
    def _shared_idempotency_client(self) -> _RedisIdempotencyClient | None:
        if self._idempotency_client is not None:
            return self._idempotency_client
        settings = get_settings()
        # Shared idempotency requires a Redis backend that the deployment has
        # explicitly enabled; otherwise the process-local cache is authoritative.
        if not (
            settings.enable_redis_cache
            or settings.enable_redis_rate_limit
            or settings.use_redis_checkpoint
        ):
            return None
        target_url = settings.redis_state_url or settings.redis_url
        if not target_url:
            return None
        try:
            from src.agentic.core.redis import get_redis_client

            return get_redis_client(target_url)
        except Exception:
            return None

    def _shared_idempotency_required(self) -> bool:
        return is_strict_env(get_settings())

    def _raise_shared_idempotency_unavailable(self, detail: str) -> None:
        if self._shared_idempotency_required():
            raise A2ACommunicationError(
                target_agent=self.card.name,
                message=(
                    "Shared A2A idempotency store is unavailable; refusing to "
                    f"execute without cross-replica deduplication ({detail})."
                ),
            )

    async def _get_cached_idempotent_response(self, cache_key: str) -> A2ATaskResponse | None:
        import time
        now = time.monotonic()
        self._evict_expired_idempotency(now)
        cached = self._idempotency_cache.get(cache_key)
        if cached and cached[0] > now:
            return cached[1]
        client = self._shared_idempotency_client()
        if client is None:
            # A process-local cache cannot prevent duplicate side effects when
            # the identical request lands on another replica.
            self._raise_shared_idempotency_unavailable("no client")
            return None
        try:
            raw = await asyncio.to_thread(client.get, f"agentic:a2a:idem:{cache_key}")
            if raw:
                data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
                resp = A2ATaskResponse(**data)
                self._idempotency_cache[cache_key] = (now + 300.0, resp)
                return resp
        except Exception as exc:
            self._raise_shared_idempotency_unavailable(str(exc))
            logger.debug("Shared idempotency read skipped: %s", exc)
        return None

    async def _store_idempotent_response(self, cache_key: str, response: A2ATaskResponse) -> None:
        import time

        if response.status != "completed":
            return
        now = time.monotonic()
        self._idempotency_cache[cache_key] = (now + 300.0, response)
        client = self._shared_idempotency_client()
        if client is None:
            self._raise_shared_idempotency_unavailable("no client on write")
            return
        try:
            await asyncio.to_thread(
                client.set,
                f"agentic:a2a:idem:{cache_key}",
                response.model_dump_json(),
                ex=300,
            )
        except Exception as exc:
            self._raise_shared_idempotency_unavailable(str(exc))
            logger.debug("Shared idempotency write skipped: %s", exc)

    async def _acquire_shared_idempotency_lock(
        self, cache_key: str
    ) -> tuple[_RedisIdempotencyClient | None, str | None]:
        client = self._shared_idempotency_client()
        if client is None:
            self._raise_shared_idempotency_unavailable("no client on lock")
            return None, None
        typed_client: _RedisIdempotencyClient = client
        lock_key = f"agentic:a2a:idem-lock:{cache_key}"
        token = uuid.uuid4().hex
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            acquired = await asyncio.to_thread(
                typed_client.set, lock_key, token, nx=True, ex=180
            )
            if acquired:
                return client, token
            cached = await self._get_cached_idempotent_response(cache_key)
            if cached is not None:
                return client, None
            await asyncio.sleep(0.05)
        raise A2ACommunicationError(
            target_agent=self.card.name,
            message="A2A idempotency key is already executing on another replica.",
        )

    async def _release_shared_idempotency_lock(
        self, client: _RedisIdempotencyClient | None, cache_key: str, token: str | None
    ) -> None:
        if client is None or token is None:
            return
        typed_client: _RedisIdempotencyClient = client
        lock_key = f"agentic:a2a:idem-lock:{cache_key}"
        script = (
            "if redis.call('get', KEYS[1]) == ARGV[1] "
            "then return redis.call('del', KEYS[1]) else return 0 end"
        )
        try:
            await asyncio.to_thread(typed_client.eval, script, 1, lock_key, token)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Shared idempotency lock release skipped: %s", exc)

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
        tenant_digest = hashlib.sha256(tenant_id.encode("utf-8")).hexdigest()[:16]
        owner_digest = hashlib.sha256(owner_id.encode("utf-8")).hexdigest()[:16]
        request_digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"{tenant_digest}:{owner_digest}:{request_digest}"

    async def _verify_execution_envelope(
        self, request: A2ATaskRequest, cache_key: str | None
    ) -> None:
        """Consume an envelope nonce after idempotency lookup.

        A replay is valid only when the completed response was returned from
        the idempotency store before this method is reached.  A key by itself
        is not proof that an earlier execution completed, so nonce replay
        errors must never be swallowed here.
        """
        await async_verify_request(request, get_settings())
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
        # Reject malformed/stale envelopes before the official SDK creates a
        # task result. This validation intentionally does not consume the
        # nonce; idempotency lookup must happen before the one-time consume.
        verify_request(req, get_settings(), consume_nonce=False)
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
        """Serialize the official SDK path with the same idempotency lock as in-process calls."""
        req = self._request_from_sdk_context(context)
        cache_key = self._scoped_idempotency_key(req)
        if cache_key is None:
            await self._execute_sdk_once(context, event_queue)
            return
        lock = self._get_idempotency_lock(cache_key)
        try:
            async with lock:
                shared_client, shared_token = await self._acquire_shared_idempotency_lock(cache_key)
                try:
                    cached_resp = await self._get_cached_idempotent_response(cache_key)
                    if cached_resp is not None:
                        await self._replay_sdk_response(context, event_queue, cached_resp)
                        return
                    await self._execute_sdk_once(context, event_queue)
                finally:
                    await self._release_shared_idempotency_lock(
                        shared_client, cache_key, shared_token
                    )
        finally:
            self._release_idempotency_lock(cache_key, lock)

    async def _replay_sdk_response(
        self, context: RequestContext, event_queue: EventQueue, response: A2ATaskResponse
    ) -> None:
        task_id = context.task_id or uuid.uuid4().hex
        context_id = context.context_id or uuid.uuid4().hex
        updater = TaskUpdater(event_queue, task_id, context_id)
        await updater.start_work()
        await updater.add_artifact(
            [Part(root=TextPart(text=response.output))], name="response", last_chunk=True
        )
        await updater.complete(
            message=updater.new_agent_message([Part(root=TextPart(text=response.output))])
        )

    async def _execute_sdk_once(self, context: RequestContext, event_queue: EventQueue) -> None:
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
        cache_key = self._scoped_idempotency_key(req)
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

                await updater.start_work()
                artifact_id = f"art-{uuid.uuid4().hex[:12]}"
                final_output = ""
                async for ev in self.execute_stream(
                    req, _verified=False, _skip_idempotency_lookup=True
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
                            "completed_tool_calls": list(
                                ev.get("completed_tool_calls") or []
                            ),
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
                if cache_key is not None:
                    await self._store_idempotent_response(
                        cache_key,
                        A2ATaskResponse(
                            task_id=req.task_id,
                            status="completed",
                            output=final_output or "Task finished with empty response.",
                        ),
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

    async def _execute_task_request(
        self,
        request: A2ATaskRequest,
        *,
        _verified: bool = False,
        _skip_idempotency_lock: bool = False,
    ) -> A2ATaskResponse:
        """Executes a single step via the agent's internal LangGraph graph (idempotent when keyed)."""
        if not _verified:
            await async_verify_request(request, get_settings(), consume_nonce=False)
        cache_key = self._scoped_idempotency_key(request)
        if cache_key is not None:
            if _skip_idempotency_lock:
                response = await self._execute_uncached(request)
                return response
            cached_resp = await self._get_cached_idempotent_response(cache_key)
            if cached_resp is not None:
                return cached_resp
            lock = self._get_idempotency_lock(cache_key)
            try:
                async with lock:
                    cached_resp = await self._get_cached_idempotent_response(cache_key)
                    if cached_resp is not None:
                        return cached_resp
                    shared_client, shared_token = await self._acquire_shared_idempotency_lock(
                        cache_key
                    )
                    try:
                        cached_resp = await self._get_cached_idempotent_response(cache_key)
                        if cached_resp is not None:
                            return cached_resp
                        await self._verify_execution_envelope(request, cache_key)
                        response = await self._execute_uncached_as_response(request)
                        await self._store_idempotent_response(cache_key, response)
                        return response
                    finally:
                        await self._release_shared_idempotency_lock(
                            shared_client, cache_key, shared_token
                        )
            finally:
                # Cancellation or an unexpected storage failure must not retain
                # one lock per attacker-controlled idempotency key forever.
                self._release_idempotency_lock(cache_key, lock)
        await self._verify_execution_envelope(request, None)
        return await self._execute_uncached_as_response(request)

    @staticmethod
    def _approval_required_response(
        task_id: str, req_exc: ToolCallApprovalRequired
    ) -> A2ATaskResponse:
        return A2ATaskResponse(
            task_id=task_id,
            status="failed",
            output="",
            error=json.dumps(
                {
                    "type": "tool_call_approval_required",
                    "tool_name": req_exc.tool_name,
                    "arguments": req_exc.arguments,
                    "args_digest": req_exc.args_digest,
                    "completed_tool_calls": list(
                        getattr(req_exc, "completed_tool_calls", []) or []
                    ),
                },
                default=str,
            ),
        )

    async def _execute_uncached_as_response(
        self, request: A2ATaskRequest
    ) -> A2ATaskResponse:
        try:
            return await self._execute_uncached(request)
        except ToolCallApprovalRequired as req_exc:
            return self._approval_required_response(request.task_id, req_exc)

    @staticmethod
    def _final_output(result_state: dict[str, Any]) -> str:
        """Extract the last assistant response, preserving structured citations."""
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
            output = preserve_citations(output, tool_outputs)
        return output or "Task finished with empty response."
    async def _execute_uncached(self, request: A2ATaskRequest) -> A2ATaskResponse:
        """Executes a single step via the agent's internal LangGraph graph."""
        context_token = set_tool_execution_context(self._execution_context(request))
        try:
            approved_call = request.metadata.get("approved_tool_call")
            if isinstance(approved_call, dict) and approved_call.get("tool_name"):
                tool_name = str(approved_call["tool_name"])
                arguments = dict(approved_call.get("arguments") or {})
                raw_prior = request.payload.context.get("prior_tool_results")
                prior_tool_results: list[dict[str, Any]] = [
                    dict(item)
                    for item in (raw_prior if isinstance(raw_prior, list) else [])
                    if isinstance(item, dict) and item.get("tool_name")
                ]
                output = await get_registered_mcp_manager()._invoke(
                    self.card.name, tool_name, **arguments
                )
                # The human approved one exact call, not "answer with the tool
                # output". Re-enter the ReAct loop with any prior approved tool
                # results from this step plus the new result so the agent can
                # interpret them without losing earlier outputs.
                continuation_messages: list[Any] = [await self._safe_message(request)]
                for prev in prior_tool_results:
                    prev_call_id = f"approved-{uuid.uuid4().hex[:12]}"
                    prev_name = str(prev.get("tool_name") or "")
                    prev_args = dict(prev.get("arguments") or {})
                    prev_out = str(prev.get("output") or "")
                    continuation_messages.extend(
                        [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": prev_name,
                                        "args": prev_args,
                                        "id": prev_call_id,
                                    }
                                ],
                            ),
                            ToolMessage(
                                content=prev_out,
                                tool_call_id=prev_call_id,
                                name=prev_name,
                            ),
                        ]
                    )
                call_id = f"approved-{uuid.uuid4().hex[:12]}"
                continuation_messages.extend(
                    [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": tool_name,
                                    "args": arguments,
                                    "id": call_id,
                                }
                            ],
                        ),
                        ToolMessage(
                            content=output,
                            tool_call_id=call_id,
                            name=tool_name,
                        ),
                    ]
                )
                try:
                    result_state = await self.graph.ainvoke(
                        {"messages": continuation_messages}
                    )
                    final_output = self._final_output(dict(result_state))
                except ToolCallApprovalRequired as req_exc:
                    current_completed = {
                        "tool_name": tool_name,
                        "arguments": arguments,
                        "args_digest": str(approved_call.get("args_digest") or ""),
                        "output": output,
                    }
                    req_exc.completed_tool_calls = [
                        *prior_tool_results,
                        current_completed,
                    ]
                    raise
                except Exception as exc:
                    logger.warning(
                        "ReAct continuation after approved tool call failed; "
                        "returning raw tool output: %s",
                        exc,
                    )
                    final_output = output
                return A2ATaskResponse(
                    task_id=request.task_id,
                    status="completed",
                    output=final_output,
                )
            initial_state = {"messages": [await self._safe_message(request)]}

            result_state = await self.graph.ainvoke(initial_state)
            return A2ATaskResponse(
                task_id=request.task_id,
                status="completed",
                output=self._final_output(dict(result_state)),
            )
        except ToolCallApprovalRequired as req_exc:
            # A continuation after an already-approved call must re-enter
            # approval control flow rather than silently executing a second
            # tool. Initial requests retain the structured compatibility
            # response consumed by both the REST and official SDK adapters.
            if isinstance(request.metadata.get("approved_tool_call"), dict):
                raise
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
            await async_verify_request(request, get_settings(), consume_nonce=False)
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
        await self._verify_execution_envelope(request, cache_key)
        if isinstance(request.metadata.get("approved_tool_call"), dict):
            try:
                response = await self._execute_uncached(request)
            except ToolCallApprovalRequired as exc:
                yield {
                    "event": "approval_required",
                    "task_id": request.task_id,
                    "tool_name": exc.tool_name,
                    "arguments": exc.arguments,
                    "args_digest": exc.args_digest,
                    "completed_tool_calls": list(
                        getattr(exc, "completed_tool_calls", []) or []
                    ),
                }
                return
            yield {"event": "start", "task_id": request.task_id, "agent": self.card.name}
            yield {
                "event": "completed" if response.status == "completed" else "error",
                "task_id": request.task_id,
                "output": response.output,
                "error": response.error,
            }
            return
        accumulated_output: list[str] = []
        tool_outputs: list[str] = []
        context_token = set_tool_execution_context(self._execution_context(request))
        try:
            initial_state = {"messages": [await self._safe_message(request)]}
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
                res = await self._execute_task_request(
                    request,
                    _verified=True,
                    _skip_idempotency_lock=_skip_idempotency_lookup,
                )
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
                            "completed_tool_calls": list(
                                err_payload.get("completed_tool_calls") or []
                            ),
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
                preserve_citations(joined_output, tool_outputs)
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
