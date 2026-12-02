"""A2A Client using official ``a2a-sdk`` JSON-RPC 2.0, CardResolver, and ClientFactory."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import re
import uuid
from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Any, ClassVar
from urllib.parse import urlsplit

import httpx
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.client.middleware import ClientCallContext, ClientCallInterceptor
from a2a.types import (
    CancelTaskRequest,
    DataPart,
    GetTaskRequest,
    Message,
    MessageSendParams,
    Part,
    Role,
    SendMessageRequest,
    SendStreamingMessageRequest,
    TaskIdParams,
    TaskQueryParams,
    TextPart,
)
from opentelemetry import trace
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from prometheus_client import Counter

from src.agentic.a2a.cards import AgentCard, get_agent_card
from src.agentic.a2a.executor import (
    A2AAgentExecutor,
    A2ATaskPayload,
    A2ATaskRequest,
    A2ATaskResponse,
)
from src.agentic.a2a.identity import sign_request
from src.agentic.a2a.tenant import normalize_tenant_id
from src.agentic.core.config import get_settings
from src.agentic.core.context import get_request_id
from src.agentic.core.errors import A2ACommunicationError
from src.agentic.observability.metrics import A2A_REQUESTS_TOTAL

logger = logging.getLogger(__name__)

# Dedicated metric for malformed SSE frames. A2A_REQUESTS_TOTAL keeps the
# request outcome (success/error) while this counter isolates parser failures.
A2A_SSE_PARSE_ERRORS_TOTAL = Counter(
    "agent_a2a_sse_parse_errors_total",
    "Malformed SSE data frames received from A2A sub-agent streams",
    ["caller", "target_agent"],
)

_LIFECYCLE_EVENT_RE = re.compile(
    r'"(?:event|state)"\s*:\s*"(completed|error|failed|canceled|rejected|input-required)"',
    re.IGNORECASE,
)


def _derive_idempotency_key(
    target_agent: str,
    step_id: str,
    metadata: dict[str, Any] | None,
) -> str:
    """Derives an idempotency key isolated by tenant, owner, thread, turn, and step."""
    meta = metadata or {}
    tenant_id = str(meta.get("tenant_id") or "")
    owner_id = str(meta.get("owner_id") or "")
    thread_id = str(meta.get("thread_id") or "")
    turn_id = str(meta.get("turn_id") or "")
    base_key = str(
        meta.get("idempotency_key")
        or meta.get("step_fingerprint")
        or f"{target_agent}:{step_id}"
    )
    raw = f"{target_agent}:{tenant_id}:{owner_id}:{thread_id}:{turn_id}:{base_key}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _extract_parts_text(parts: list[Any]) -> str:
    texts: list[str] = []
    for part in parts:
        part_obj = part.get("root", part) if isinstance(part, dict) else getattr(part, "root", part)
        if isinstance(part_obj, dict):
            if part_obj.get("kind") == "text" and part_obj.get("text"):
                texts.append(str(part_obj["text"]))
        elif hasattr(part_obj, "text") and getattr(part_obj, "text", None):
            texts.append(str(part_obj.text))
    return "".join(texts)


def _extract_parts_data(parts: list[Any]) -> dict[str, Any] | None:
    for part in parts:
        part_obj = part.get("root", part) if isinstance(part, dict) else getattr(part, "root", part)
        if isinstance(part_obj, dict):
            if part_obj.get("kind") == "data" and isinstance(part_obj.get("data"), dict):
                return dict(part_obj["data"])
        elif hasattr(part_obj, "data") and isinstance(part_obj.data, dict):
            return dict(part_obj.data)
    return None


def _find_tenant_id(value: Any) -> str:
    """Find ``tenant_id`` inside A2A JSON-RPC message metadata."""
    if isinstance(value, dict):
        metadata = value.get("metadata")
        if isinstance(metadata, dict) and metadata.get("tenant_id"):
            return str(metadata["tenant_id"])
        for nested in value.values():
            found = _find_tenant_id(nested)
            if found:
                return found
    elif isinstance(value, (list, tuple)):
        for item in value:
            found = _find_tenant_id(item)
            if found:
                return found
    return ""


class A2AAuthAndTraceInterceptor(ClientCallInterceptor):
    """Injects internal S2S token, tenant, W3C trace context, and idempotency headers."""

    def __init__(self, client_owner: A2AClient) -> None:
        self._owner = client_owner

    async def intercept(
        self,
        method_name: str,
        request_payload: dict[str, Any],
        http_kwargs: dict[str, Any],
        agent_card: Any,
        context: ClientCallContext | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        merged_kwargs = dict(http_kwargs)
        headers = dict(merged_kwargs.get("headers") or {})
        headers.update(self._owner._build_headers(_find_tenant_id(request_payload)))
        if context and isinstance(context.state, dict) and context.state.get("idempotency_key"):
            headers["X-Idempotency-Key"] = str(context.state["idempotency_key"])
        merged_kwargs["headers"] = headers
        return request_payload, merged_kwargs


class A2AClient:
    """Client for calling sub-agents over A2A JSON-RPC 2.0 with optional local fallback."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._endpoints: dict[str, str] = {
            "chat": self.settings.a2a_chat_agent_url,
            "chat_agent": self.settings.a2a_chat_agent_url,
            "rag": self.settings.a2a_rag_agent_url,
            "rag_agent": self.settings.a2a_rag_agent_url,
            "coding": self.settings.a2a_coding_agent_url,
            "coding_agent": self.settings.a2a_coding_agent_url,
        }
        self._local_executors: dict[str, Any] = {}
        self._http_client: httpx.AsyncClient | None = None
        self._http_client_loop: Any | None = None
        self._owns_http_client: bool = False
        self._sdk_clients: dict[str, Any] = {}
        self._concurrency_semaphore = asyncio.Semaphore(self.settings.a2a_max_concurrent_requests)

    def _get_http_client(self, timeout: float = 60.0) -> httpx.AsyncClient:
        """Returns or creates the pooled, persistent HTTP client with optional mTLS support."""
        try:
            running_loop: Any = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        loop_changed = (
            self._owns_http_client
            and self._http_client_loop is not None
            and running_loop is not None
            and (self._http_client_loop.is_closed() or self._http_client_loop is not running_loop)
        )
        if self._http_client is None or self._http_client.is_closed or loop_changed:
            limits = httpx.Limits(
                max_keepalive_connections=50, max_connections=200, keepalive_expiry=30.0
            )
            kwargs: dict[str, Any] = {"limits": limits, "timeout": timeout}
            if (
                self.settings.enable_mtls
                and self.settings.mtls_cert_path
                and self.settings.mtls_key_path
            ):
                kwargs["cert"] = (self.settings.mtls_cert_path, self.settings.mtls_key_path)
                if self.settings.mtls_ca_cert_path:
                    kwargs["verify"] = self.settings.mtls_ca_cert_path
            self._http_client = httpx.AsyncClient(**kwargs)
            self._http_client_loop = running_loop
            self._owns_http_client = True
            self._sdk_clients.clear()
        return self._http_client

    async def aclose(self) -> None:
        """Gracefully closes persistent HTTP client connection pool."""
        self._sdk_clients.clear()
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
            self._http_client = None
        self._http_client_loop = None
        self._owns_http_client = False

    def _build_headers(self, tenant_id: str | None = None) -> dict[str, str]:
        """Build outbound headers: service token, tenant, trace context and request id."""
        headers: dict[str, str] = {
            "X-Internal-Service-Token": self.settings.s2s_internal_token,
        }
        if tenant_id:
            clean_tenant = normalize_tenant_id(tenant_id)
            if clean_tenant:
                headers["X-Tenant-ID"] = clean_tenant
        current_span = trace.get_current_span()
        if current_span.is_recording():
            TraceContextTextMapPropagator().inject(headers)

        request_id = get_request_id()
        if request_id and request_id != "-":
            headers["X-Request-ID"] = request_id
        return headers

    def _record_request(self, target_agent: str, status: str) -> None:
        """Increment the A2A request counter exactly once per dispatch."""
        A2A_REQUESTS_TOTAL.labels(
            caller="supervisor", target_agent=target_agent, status=status
        ).inc()

    _LOCAL_GRAPH_LOADERS: ClassVar[dict[str, tuple[str, str]]] = {
        "chat": ("src.agentic.agents.chat.graph", "get_chat_graph"),
        "rag": ("src.agentic.agents.rag.graph", "get_rag_graph"),
        "coding": ("src.agentic.agents.coding.graph", "get_coding_graph"),
    }

    def _get_local_graph(self, agent_name: str) -> Any:
        """Lazy-loads sub-agent graph for in-process fallback (synchronous)."""
        norm_name = agent_name.replace("_agent", "")
        if norm_name not in self._local_executors:
            loader = self._LOCAL_GRAPH_LOADERS.get(norm_name)
            if loader is not None:
                import importlib

                module_path, attr_name = loader
                module = importlib.import_module(module_path)
                factory = getattr(module, attr_name)
                self._local_executors[norm_name] = factory()
        return self._local_executors.get(norm_name)

    async def _get_local_graph_async(self, agent_name: str) -> Any:
        """Offload the import-heavy graph factory so it never blocks the event loop."""
        return await asyncio.to_thread(self._get_local_graph, agent_name)

    def _build_signed_request(
        self,
        *,
        target_agent: str,
        step_id: str,
        instruction: str,
        context: dict[str, Any] | None,
        metadata: dict[str, Any] | None,
        ttl_seconds: int | None = None,
    ) -> tuple[A2ATaskRequest, str]:
        signed_meta = dict(metadata or {})
        has_presigned = isinstance(signed_meta.get("_identity"), dict)
        if (
            not self.settings.approval_private_key
            and has_presigned
            and signed_meta.get("idempotency_key")
        ):
            idem_key = str(signed_meta["idempotency_key"])
        else:
            idem_key = _derive_idempotency_key(target_agent, step_id, metadata)
        signed_meta["step_id"] = step_id
        signed_meta["caller"] = "supervisor"
        signed_meta["target_agent"] = target_agent
        signed_meta["idempotency_key"] = idem_key
        req = A2ATaskRequest(
            task_id=step_id,
            caller="supervisor",
            target_agent=target_agent,
            payload=A2ATaskPayload(instruction=instruction, context=context or {}),
            metadata=signed_meta,
            idempotency_key=idem_key,
        )
        # Delegated maintenance workers (e.g. Temporal worker) do not hold the
        # private signing key and instead forward the pre-signed envelope from API.
        if self.settings.approval_private_key or not has_presigned:
            sign_request(req, self.settings, ttl_seconds=ttl_seconds)
        elif self.settings.approval_public_key or self.settings.approval_previous_public_keys:
            from src.agentic.a2a.identity import verify_request

            verify_request(req, self.settings)
        return req, idem_key

    def prepare_signed_metadata(
        self,
        *,
        target_agent: str,
        step_id: str,
        instruction: str,
        context: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        ttl_seconds: int = 600,
    ) -> dict[str, Any]:
        """Pre-sign A2A envelope metadata before handing work to a delegated worker."""
        req, _ = self._build_signed_request(
            target_agent=target_agent,
            step_id=step_id,
            instruction=instruction,
            context=context,
            metadata=metadata,
            ttl_seconds=ttl_seconds,
        )
        return dict(req.metadata)

    @staticmethod
    def _build_message_params(req: A2ATaskRequest) -> MessageSendParams:
        parts: list[Part] = [Part(root=TextPart(text=req.payload.instruction))]
        if req.payload.context:
            parts.append(Part(root=DataPart(data={"context": req.payload.context})))
        thread_id = str(req.metadata.get("thread_id") or "") or None
        message = Message(
            role=Role.user,
            message_id=uuid.uuid4().hex,
            context_id=thread_id,
            parts=parts,
        )
        return MessageSendParams(message=message, metadata=dict(req.metadata))

    def _parse_rpc_or_legacy_response(
        self, raw: dict[str, Any], step_id: str
    ) -> A2ATaskResponse:
        if "jsonrpc" not in raw:
            return A2ATaskResponse(**raw)
        if raw.get("error"):
            err = raw["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            return A2ATaskResponse(
                task_id=step_id,
                status="failed",
                output="",
                error=str(msg or "jsonrpc_error"),
            )
        result = raw.get("result")
        if not isinstance(result, dict):
            return A2ATaskResponse(
                task_id=step_id,
                status="failed",
                output="",
                error="Malformed JSON-RPC result",
            )
        if result.get("kind") == "message":
            text = _extract_parts_text(result.get("parts") or [])
            return A2ATaskResponse(task_id=step_id, status="completed", output=text)

        status_obj = result.get("status") or {}
        state = str(status_obj.get("state") or "completed")
        status_msg = status_obj.get("message") or {}
        status_parts = status_msg.get("parts") or []

        if state == "input-required":
            data_payload = _extract_parts_data(status_parts) or {}
            return A2ATaskResponse(
                task_id=step_id,
                status="failed",
                output="",
                error=json.dumps(data_payload, default=str),
            )
        if state in {"failed", "canceled", "rejected"}:
            err_text = _extract_parts_text(status_parts) or f"Task ended with state '{state}'"
            return A2ATaskResponse(task_id=step_id, status="failed", output="", error=err_text)

        output_text = _extract_parts_text(status_parts)
        if not output_text:
            artifact_texts = [
                _extract_parts_text(art.get("parts") or [])
                for art in (result.get("artifacts") or [])
                if isinstance(art, dict)
            ]
            output_text = "".join(artifact_texts)
        return A2ATaskResponse(task_id=step_id, status="completed", output=output_text)

    def _normalize_sse_payload(
        self,
        obj: dict[str, Any],
        target_agent: str,
        step_id: str,
        stream_state: dict[str, Any],
    ) -> list[dict[str, Any]]:
        if "jsonrpc" not in obj:
            return [obj]
        if obj.get("error"):
            err = obj["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            return [
                {
                    "event": "error",
                    "task_id": step_id,
                    "agent": target_agent,
                    "error": str(msg or "jsonrpc_error"),
                }
            ]
        result = obj.get("result")
        if not isinstance(result, dict):
            return []
        kind = result.get("kind")
        if kind == "task":
            events: list[dict[str, Any]] = []
            if not stream_state["started"]:
                stream_state["started"] = True
                events.append(
                    {
                        "event": "start",
                        "task_id": step_id,
                        "agent": target_agent,
                        "a2a_task_id": result.get("id"),
                    }
                )
            status_obj = result.get("status") or {}
            if status_obj.get("state") == "completed":
                out = _extract_parts_text((status_obj.get("message") or {}).get("parts") or [])
                events.append(
                    {
                        "event": "completed",
                        "task_id": step_id,
                        "agent": target_agent,
                        "output": out or "".join(stream_state["tokens"]),
                    }
                )
            return events
        if kind == "artifact-update":
            artifact = result.get("artifact") or {}
            token = _extract_parts_text(artifact.get("parts") or [])
            if token:
                stream_state["tokens"].append(token)
                return [
                    {
                        "event": "token",
                        "task_id": step_id,
                        "agent": target_agent,
                        "token": token,
                    }
                ]
            return []
        if kind == "status-update":
            status_obj = result.get("status") or {}
            state = str(status_obj.get("state") or "")
            parts = (status_obj.get("message") or {}).get("parts") or []
            if state in {"submitted", "working"}:
                if not stream_state["started"]:
                    stream_state["started"] = True
                    event_obj: dict[str, Any] = {
                        "event": "start",
                        "task_id": step_id,
                        "agent": target_agent,
                    }
                    if result.get("taskId") or result.get("id"):
                        event_obj["a2a_task_id"] = result.get("taskId") or result.get("id")
                    return [event_obj]
                return []
            if state == "input-required":
                data_payload = _extract_parts_data(parts) or {}
                return [
                    {
                        "event": "approval_required",
                        "task_id": step_id,
                        "agent": target_agent,
                        "tool_name": str(data_payload.get("tool_name") or ""),
                        "arguments": dict(data_payload.get("arguments") or {}),
                        "args_digest": str(data_payload.get("args_digest") or ""),
                    }
                ]
            if state == "completed":
                out = _extract_parts_text(parts) or "".join(stream_state["tokens"])
                return [
                    {
                        "event": "completed",
                        "task_id": step_id,
                        "agent": target_agent,
                        "output": out,
                    }
                ]
            if state in {"failed", "canceled", "rejected"}:
                err_text = _extract_parts_text(parts) or f"Task ended with state '{state}'"
                return [
                    {
                        "event": "error",
                        "task_id": step_id,
                        "agent": target_agent,
                        "error": err_text,
                    }
                ]
            return []
        if kind == "message":
            text = _extract_parts_text(result.get("parts") or [])
            out_events: list[dict[str, Any]] = []
            if not stream_state["started"]:
                stream_state["started"] = True
                out_events.append({"event": "start", "task_id": step_id, "agent": target_agent})
            if text:
                out_events.append(
                    {"event": "token", "task_id": step_id, "agent": target_agent, "token": text}
                )
            out_events.append(
                {
                    "event": "completed",
                    "task_id": step_id,
                    "agent": target_agent,
                    "output": text,
                }
            )
            return out_events
        return []

    def _record_sse_parse_error(self, target_agent: str, payload: str, exc: Exception) -> None:
        """Surface a malformed SSE frame instead of silently swallowing it."""
        A2A_SSE_PARSE_ERRORS_TOTAL.labels(
            caller="supervisor", target_agent=target_agent
        ).inc()
        logger.warning(
            "Dropping malformed A2A SSE data frame from '%s': %s (payload=%.160s)",
            target_agent,
            exc,
            payload,
        )

    @staticmethod
    def _raise_if_broken_lifecycle(payload: str, target_agent: str, step_id: str) -> None:
        """A corrupt completed/error event must never look like an empty success."""
        if _LIFECYCLE_EVENT_RE.search(payload):
            raise A2ACommunicationError(
                target_agent=target_agent,
                message=(
                    f"Malformed A2A lifecycle event for step '{step_id}'; refusing to "
                    "treat an empty stream as completed."
                ),
            )

    def _decode_sse_frames(
        self, buffered: list[str], target_agent: str, step_id: str
    ) -> list[dict[str, Any]]:
        """Decode one SSE event, joining consecutive ``data:`` lines per spec."""
        joined = "\n".join(buffered)
        if joined.strip() == "[DONE]":
            return []
        try:
            obj = json.loads(joined)
        except json.JSONDecodeError as exc:
            if len(buffered) == 1:
                self._record_sse_parse_error(target_agent, joined, exc)
                self._raise_if_broken_lifecycle(joined, target_agent, step_id)
                return []
            decoded: list[dict[str, Any]] = []
            for line in buffered:
                if line.strip() == "[DONE]":
                    continue
                try:
                    line_obj = json.loads(line)
                except json.JSONDecodeError as line_exc:
                    self._record_sse_parse_error(target_agent, line, line_exc)
                    self._raise_if_broken_lifecycle(line, target_agent, step_id)
                    continue
                if isinstance(line_obj, dict):
                    decoded.append(line_obj)
                else:
                    self._record_sse_parse_error(
                        target_agent, line, ValueError("SSE payload is not a JSON object")
                    )
            return decoded

        if isinstance(obj, dict):
            return [obj]
        self._record_sse_parse_error(
            target_agent, joined, ValueError("SSE payload is not a JSON object")
        )
        return []

    async def fetch_agent_card(
        self, target_agent: str, timeout: float = 10.0
    ) -> AgentCard:
        """Discover a remote sub-agent's ``AgentCard`` via ``a2a.client.A2ACardResolver``."""
        base_url = self._endpoints.get(target_agent)
        if not base_url:
            raise A2ACommunicationError(
                target_agent=target_agent,
                message=f"Sub-agent '{target_agent}' has no configured endpoint.",
            )
        parsed = urlsplit(base_url)
        origin = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else base_url
        resolver = A2ACardResolver(self._get_http_client(timeout=timeout), origin)
        sdk_card = await resolver.get_agent_card(http_kwargs={"headers": self._build_headers()})
        return AgentCard.model_validate(sdk_card.model_dump())

    async def create_sdk_client(self, target_agent: str, timeout: float = 60.0) -> Any:
        """Create (or reuse) an official ``a2a.client.Client`` via ``ClientFactory``."""
        cached = self._sdk_clients.get(target_agent)
        if cached is not None and self._http_client is not None and not self._http_client.is_closed:
            return cached
        card = await self.fetch_agent_card(target_agent, timeout=min(timeout, 10.0))
        config = ClientConfig(
            httpx_client=self._get_http_client(timeout=timeout),
            streaming=True,
        )
        client = ClientFactory(config=config).create(
            card, interceptors=[A2AAuthAndTraceInterceptor(self)]
        )
        self._sdk_clients[target_agent] = client
        return client

    async def get_task(
        self,
        target_agent: str,
        task_id: str,
        timeout: float = 15.0,
        *,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """Fetch an A2A task state via JSON-RPC ``tasks/get``."""
        endpoint = self._endpoints.get(target_agent)
        if not endpoint:
            raise A2ACommunicationError(
                target_agent=target_agent,
                message=f"Sub-agent '{target_agent}' is not registered.",
            )
        rpc_req = GetTaskRequest(id=uuid.uuid4().hex, params=TaskQueryParams(id=task_id))
        resp = await self._get_http_client(timeout=timeout).post(
            endpoint,
            json=rpc_req.model_dump(mode="json", exclude_none=True),
            headers=self._build_headers(tenant_id),
            timeout=timeout,
        )
        resp.raise_for_status()
        return dict(resp.json())

    async def cancel_task(
        self,
        target_agent: str,
        task_id: str,
        timeout: float = 15.0,
        *,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """Cancel a running A2A task via JSON-RPC ``tasks/cancel``."""
        endpoint = self._endpoints.get(target_agent)
        if not endpoint:
            raise A2ACommunicationError(
                target_agent=target_agent,
                message=f"Sub-agent '{target_agent}' is not registered.",
            )
        rpc_req = CancelTaskRequest(id=uuid.uuid4().hex, params=TaskIdParams(id=task_id))
        resp = await self._get_http_client(timeout=timeout).post(
            endpoint,
            json=rpc_req.model_dump(mode="json", exclude_none=True),
            headers=self._build_headers(tenant_id),
            timeout=timeout,
        )
        resp.raise_for_status()
        return dict(resp.json())

    async def call_agent(
        self,
        target_agent: str,
        step_id: str,
        instruction: str,
        context: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        timeout: float = 60.0,
    ) -> A2ATaskResponse:
        """Calls a sub-agent over A2A JSON-RPC ``message/send``, falling back locally if allowed."""
        status = "error"
        try:
            endpoint = self._endpoints.get(target_agent)
            req, idem_key = self._build_signed_request(
                target_agent=target_agent,
                step_id=step_id,
                instruction=instruction,
                context=context,
                metadata=metadata,
            )
            rpc_req = SendMessageRequest(
                id=uuid.uuid4().hex,
                params=self._build_message_params(req),
            )
            payload_json = rpc_req.model_dump(mode="json", exclude_none=True)

            headers = self._build_headers(str(req.metadata.get("tenant_id") or ""))
            headers["X-Idempotency-Key"] = idem_key

            if endpoint:
                max_attempts = max(1, self.settings.a2a_max_retries)
                for attempt in range(max_attempts):
                    try:
                        async with self._concurrency_semaphore:
                            client = self._get_http_client(timeout=timeout)
                            resp = await client.post(
                                endpoint, json=payload_json, headers=headers, timeout=timeout
                            )
                        if resp.status_code == 200:
                            response = self._parse_rpc_or_legacy_response(resp.json(), step_id)
                            status = "success" if response.status == "completed" else "error"
                            return response
                        if (
                            resp.status_code in {429, 502, 503, 504}
                            and attempt < max_attempts - 1
                        ):
                            backoff = min(
                                self.settings.a2a_retry_backoff_max_seconds,
                                self.settings.a2a_retry_backoff_base_seconds * (2**attempt),
                            ) * random.uniform(0.5, 1.0)
                            logger.warning(
                                "A2A call to '%s' returned %s; retrying in %.2fs (attempt %s/%s).",
                                target_agent,
                                resp.status_code,
                                backoff,
                                attempt + 1,
                                max_attempts,
                            )
                            await asyncio.sleep(backoff)
                            continue

                        if not self.settings.allow_local_agent_fallback:
                            raise A2ACommunicationError(
                                target_agent=target_agent,
                                message=f"A2A endpoint rejected the request with HTTP {resp.status_code}.",
                            )
                        logger.warning("A2A HTTP error; using development-only local fallback.")
                        break
                    except A2ACommunicationError:
                        raise
                    except (httpx.TransportError, httpx.TimeoutException) as exc:
                        if attempt < max_attempts - 1:
                            backoff = min(
                                self.settings.a2a_retry_backoff_max_seconds,
                                self.settings.a2a_retry_backoff_base_seconds * (2**attempt),
                            ) * random.uniform(0.5, 1.0)
                            logger.warning(
                                "A2A transport error connecting to '%s': %s; retrying in %.2fs (attempt %s/%s).",
                                target_agent,
                                exc,
                                backoff,
                                attempt + 1,
                                max_attempts,
                            )
                            await asyncio.sleep(backoff)
                            continue
                        if not self.settings.allow_local_agent_fallback:
                            raise A2ACommunicationError(
                                target_agent=target_agent,
                                message="A2A transport is unavailable.",
                            ) from exc
                        logger.info("A2A transport unavailable; using development fallback.")
                        break

            # Local fallback execution (forbidden unless explicitly allowed)
            if not self.settings.allow_local_agent_fallback:
                raise A2ACommunicationError(
                    target_agent=target_agent,
                    message=f"A2A endpoint unavailable and local fallback is disabled for '{target_agent}'.",
                )
            local_graph = await self._get_local_graph_async(target_agent)
            if not local_graph:
                raise A2ACommunicationError(
                    target_agent=target_agent,
                    message=f"Sub-agent '{target_agent}' is not registered and local fallback failed.",
                )

            card = get_agent_card(target_agent)
            if not card:
                raise A2ACommunicationError(
                    target_agent=target_agent,
                    message=f"AgentCard for '{target_agent}' not found.",
                )

            executor = A2AAgentExecutor(card=card, graph=local_graph)
            res = await executor.execute(req)
            assert res is not None
            status = "success" if res.status == "completed" else "error"
            return res
        finally:
            self._record_request(target_agent, status)

    async def call_agent_stream(
        self,
        target_agent: str,
        step_id: str,
        instruction: str,
        context: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        timeout: float = 60.0,
    ) -> AsyncIterator[dict[str, Any]]:
        """Streams sub-agent tokens & lifecycle events over A2A JSON-RPC ``message/stream``."""
        status = "error"
        try:
            endpoint = self._endpoints.get(target_agent)
            req, idem_key = self._build_signed_request(
                target_agent=target_agent,
                step_id=step_id,
                instruction=instruction,
                context=context,
                metadata=metadata,
            )
            rpc_req = SendStreamingMessageRequest(
                id=uuid.uuid4().hex,
                params=self._build_message_params(req),
            )
            payload_json = rpc_req.model_dump(mode="json", exclude_none=True)

            headers = self._build_headers(str(req.metadata.get("tenant_id") or ""))
            headers["X-Idempotency-Key"] = idem_key

            if endpoint:
                max_attempts = max(1, self.settings.a2a_max_retries)
                for attempt in range(max_attempts):
                    stream_started = False
                    stream_state: dict[str, Any] = {"started": False, "tokens": []}
                    try:
                        async with self._concurrency_semaphore:
                            client = self._get_http_client(timeout=timeout)
                            async with client.stream(
                                "POST", endpoint, json=payload_json, headers=headers, timeout=timeout
                            ) as resp:
                                if resp.status_code == 200:
                                    buffered: list[str] = []
                                    lifecycle_seen = False
                                    async for line in resp.aiter_lines():
                                        if line == "":
                                            if buffered:
                                                frames = buffered
                                                buffered = []
                                                for raw_frame in self._decode_sse_frames(
                                                    frames, target_agent, step_id
                                                ):
                                                    for frame in self._normalize_sse_payload(
                                                        raw_frame, target_agent, step_id, stream_state
                                                    ):
                                                        stream_started = True
                                                        status = "success"
                                                        if frame.get("event") in {
                                                            "completed",
                                                            "error",
                                                            "approval_required",
                                                        }:
                                                            lifecycle_seen = True
                                                        yield frame
                                            continue
                                        if line.startswith("data:"):
                                            buffered.append(line[5:].lstrip(" "))
                                    if buffered:
                                        for raw_frame in self._decode_sse_frames(
                                            buffered, target_agent, step_id
                                        ):
                                            for frame in self._normalize_sse_payload(
                                                raw_frame, target_agent, step_id, stream_state
                                            ):
                                                stream_started = True
                                                status = "success"
                                                if frame.get("event") in {
                                                    "completed",
                                                    "error",
                                                    "approval_required",
                                                }:
                                                    lifecycle_seen = True
                                                yield frame
                                    if not lifecycle_seen:
                                        raise A2ACommunicationError(
                                            target_agent=target_agent,
                                            message=(
                                                f"A2A stream for step '{step_id}' ended with HTTP 200 "
                                                "but no completed/error lifecycle event; refusing "
                                                "to treat a dead sub-agent as success."
                                            ),
                                        )
                                    return
                                if (
                                    resp.status_code in {429, 502, 503, 504}
                                    and attempt < max_attempts - 1
                                ):
                                    backoff = min(
                                        self.settings.a2a_retry_backoff_max_seconds,
                                        self.settings.a2a_retry_backoff_base_seconds * (2**attempt),
                                    ) * random.uniform(0.5, 1.0)
                                    logger.warning(
                                        "A2A streaming to '%s' returned %s; retrying in %.2fs (attempt %s/%s).",
                                        target_agent,
                                        resp.status_code,
                                        backoff,
                                        attempt + 1,
                                        max_attempts,
                                    )
                                    await asyncio.sleep(backoff)
                                    continue

                                if not self.settings.allow_local_agent_fallback:
                                    raise A2ACommunicationError(
                                        target_agent=target_agent,
                                        message=f"A2A streaming endpoint returned HTTP {resp.status_code}.",
                                    )
                                logger.warning(
                                    "A2A stream HTTP error; using development-only local fallback."
                                )
                                break
                    except A2ACommunicationError:
                        raise
                    except (httpx.TransportError, httpx.TimeoutException) as exc:
                        if stream_started:
                            raise A2ACommunicationError(
                                target_agent=target_agent,
                                message=(
                                    f"A2A stream for step '{step_id}' failed mid-stream after "
                                    "first frame; refusing non-idempotent retry."
                                ),
                            ) from exc
                        if attempt < max_attempts - 1:
                            backoff = min(
                                self.settings.a2a_retry_backoff_max_seconds,
                                self.settings.a2a_retry_backoff_base_seconds * (2**attempt),
                            ) * random.uniform(0.5, 1.0)
                            logger.warning(
                                "A2A streaming transport error for '%s': %s; retrying in %.2fs (attempt %s/%s).",
                                target_agent,
                                exc,
                                backoff,
                                attempt + 1,
                                max_attempts,
                            )
                            await asyncio.sleep(backoff)
                            continue
                        if not self.settings.allow_local_agent_fallback:
                            raise A2ACommunicationError(
                                target_agent=target_agent,
                                message="A2A streaming transport is unavailable.",
                            ) from exc
                        logger.info("A2A streaming transport unavailable; using development fallback.")
                        break

            if not self.settings.allow_local_agent_fallback:
                raise A2ACommunicationError(
                    target_agent=target_agent,
                    message=f"A2A streaming endpoint unavailable and local fallback is disabled for '{target_agent}'.",
                )
            local_graph = await self._get_local_graph_async(target_agent)
            card = get_agent_card(target_agent)
            if not local_graph or not card:
                raise A2ACommunicationError(
                    target_agent=target_agent,
                    message=f"Sub-agent '{target_agent}' local streaming fallback unavailable.",
                )

            executor = A2AAgentExecutor(card=card, graph=local_graph)
            async for ev in executor.execute_stream(req):
                if isinstance(ev, dict) and ev.get("event") in {"token", "completed"}:
                    status = "success"
                yield ev
        finally:
            self._record_request(target_agent, status)


@lru_cache
def get_a2a_client() -> A2AClient:
    """Singleton getter for A2AClient."""
    return A2AClient()
