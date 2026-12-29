"""Extracted schemas, auth middleware, and pure helpers for ``A2AAgentExecutor``."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import socket
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Literal

from langchain_core.messages import HumanMessage, ToolMessage
from opentelemetry import trace
from opentelemetry.context import Context
from pydantic import BaseModel, Field, field_validator

from src.agentic.core.config import Settings, get_settings
from src.agentic.core.errors import ToolCallApprovalRequired
from src.agentic.core.execution_context import ToolExecutionContext
from src.agentic.core.providers import preserve_citations
from src.agentic.core.schemas import validate_request_metadata
from src.agentic.observability.genai_conventions import langfuse_trace_context
from src.agentic.safety.guardrails import get_guardrails

logger = logging.getLogger(__name__)

_A2A_PROTECTED_POST_PATHS = frozenset({"/", "/a2a", "/a2a/tasks", "/a2a/tasks/stream"})
_MAX_SAFE_MESSAGE_INSTRUCTION_CHARS = 8_000
_MAX_SAFE_MESSAGE_CONTEXT_CHARS = 4_000
_MAX_SAFE_MESSAGE_PRIOR_STEPS_CHARS = 4_000


def _truncate_section(text: str, limit: int) -> str:
    """Bound one untrusted prompt section while leaving an explicit marker."""
    if len(text) <= limit:
        return text
    marker = "\n...[truncated]"
    if limit <= len(marker):
        return text[:limit]
    return text[: limit - len(marker)] + marker

ASGIApp = Callable[[dict[str, object], Callable[..., Awaitable[object]], Callable[[dict[str, object]], Awaitable[None]]], Awaitable[None]]
ASGISend = Callable[[dict[str, object]], Awaitable[None]]
ASGIReceive = Callable[..., Awaitable[object]]


def _validate_a2a_metadata(value: dict[str, object]) -> dict[str, object]:
    """Allow the grant-bound approved call its dedicated size budget."""
    return validate_request_metadata(value, allow_approved_tool_call=True)


class A2ATaskPayload(BaseModel):
    instruction: str = Field(..., description="Actionable prompt instruction for the sub-agent")
    context: dict[str, object] = Field(
        default_factory=dict, description="Contextual inputs (e.g. repo path, prior outputs)"
    )


class A2ATaskRequest(BaseModel):
    task_id: str = Field(..., description="Unique step or task identifier")
    caller: str = Field(default="supervisor", description="Calling agent or supervisor")
    target_agent: str = Field(..., description="Name of the targeted agent")
    payload: A2ATaskPayload
    metadata: dict[str, object] = Field(default_factory=dict)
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


def _valid_s2s_token(
    service_token: str | None,
    service_name: str | None = None,
    *,
    settings: Settings | None = None,
) -> bool:
    if not service_token:
        return False
    settings = settings or get_settings()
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

    def __init__(
        self,
        app: ASGIApp,
        settings_provider: Callable[[], Settings] | None = None,
    ) -> None:
        self.app = app
        self._settings_provider = settings_provider or get_settings

    @staticmethod
    async def _send_401(send: ASGISend) -> None:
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

    async def __call__(
        self, scope: dict[str, object], receive: ASGIReceive, send: ASGISend
    ) -> None:
        if scope.get("type") == "http":
            path = str(scope.get("path") or "/")
            method = str(scope.get("method") or "").upper()
            if method == "POST" and path in _A2A_PROTECTED_POST_PATHS:
                settings = self._settings_provider()
                if settings.require_authentication:
                    raw_headers = scope.get("headers")
                    header_pairs = raw_headers if isinstance(raw_headers, Sequence) else ()
                    headers = {
                        bytes(k).lower(): bytes(v)
                        for k, v in header_pairs
                        if isinstance(k, (bytes, bytearray)) and isinstance(v, (bytes, bytearray))
                    }
                    supplied = headers.get(b"x-internal-service-token", b"").decode("utf-8")
                    service_name = headers.get(b"x-internal-service-name", b"").decode("utf-8")
                    if not _valid_s2s_token(
                        supplied, service_name, settings=settings
                    ):
                        await self._send_401(send)
                        return
        await self.app(scope, receive, send)


def build_execution_context(
    agent_name: str, request: A2ATaskRequest
) -> ToolExecutionContext:
    """Derive authorization from a signed grant, never from caller booleans."""
    metadata = request.metadata
    if "hitl_approved" in metadata:
        logger.warning("Ignoring caller-supplied 'hitl_approved' flag in A2A metadata")
    raw_roles = metadata.get("user_roles")
    roles = raw_roles if isinstance(raw_roles, Sequence) and not isinstance(raw_roles, (str, bytes)) else ()
    return ToolExecutionContext(
        agent_name=agent_name,
        step_id=request.task_id,
        approval_token=str(metadata["approval_token"]) if metadata.get("approval_token") else None,
        owner_id=str(metadata["owner_id"]) if metadata.get("owner_id") else None,
        step_fingerprint=str(metadata["step_fingerprint"])
        if metadata.get("step_fingerprint")
        else None,
        user_roles=tuple(str(role).lower() for role in roles),
        department=str(metadata["department"]).lower()
        if metadata.get("department")
        else None,
        client_id=str(metadata["client_id"]) if metadata.get("client_id") else None,
        tenant_id=str(metadata["tenant_id"]) if metadata.get("tenant_id") else None,
    )


async def build_safe_message(request: A2ATaskRequest) -> HumanMessage:
    """Sanitize and bound every untrusted field before it enters the prompt."""
    guardrails = get_guardrails()
    metadata = getattr(request, "metadata", None)
    raw_tenant = metadata.get("tenant_id") if isinstance(metadata, Mapping) else None
    tenant_id = str(raw_tenant).strip() if raw_tenant else None
    bounded_instruction = _truncate_section(
        request.payload.instruction, _MAX_SAFE_MESSAGE_INSTRUCTION_CHARS
    )
    parts = [
        await asyncio.to_thread(
            guardrails.sanitize_input,
            bounded_instruction,
            tenant_id=tenant_id,
        )
    ]
    if request.payload.context:
        raw_context = dict(request.payload.context)
        prior_steps = raw_context.pop("prior_steps", None)
        safe_context = await asyncio.to_thread(
            guardrails.sanitize_context, raw_context, tenant_id=tenant_id
        )
        if safe_context:
            serialized_context = _truncate_section(
                json.dumps(safe_context, ensure_ascii=False, default=str),
                _MAX_SAFE_MESSAGE_CONTEXT_CHARS,
            )
            parts.append("\nAdditional Context: " + serialized_context)
        if prior_steps is not None:
            serialized_steps = json.dumps(prior_steps, ensure_ascii=False, default=str)
            safe_serialized = serialized_steps.replace(
                "<<<UNTRUSTED_PRIOR_STEP_OUTPUTS>>>",
                "[[UNTRUSTED_PRIOR_STEP_OUTPUTS]]",
            ).replace(
                "<<<END_UNTRUSTED_PRIOR_STEP_OUTPUTS>>>",
                "[[END_UNTRUSTED_PRIOR_STEP_OUTPUTS]]",
            )
            safe_serialized = _truncate_section(
                safe_serialized, _MAX_SAFE_MESSAGE_PRIOR_STEPS_CHARS
            )
            parts.append(
                "\nPrior Step Outputs:\n<<<UNTRUSTED_PRIOR_STEP_OUTPUTS>>>\n"
                + safe_serialized
                + "\n<<<END_UNTRUSTED_PRIOR_STEP_OUTPUTS>>>"
            )
    return HumanMessage(content="".join(parts))


def approval_required_response(
    task_id: str, req_exc: ToolCallApprovalRequired
) -> A2ATaskResponse:
    """Build the A2ATaskResponse carrying a serialized ToolCallApprovalRequired payload."""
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


def extract_final_output(result_state: Mapping[str, object]) -> str:
    """Extract the last assistant response, preserving structured citations."""
    raw_messages = result_state.get("messages", [])
    messages = list(raw_messages) if isinstance(raw_messages, Sequence) else []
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


def _tcp_reachable(host: str, port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@contextmanager
def a2a_agent_span(
    tracer: trace.Tracer,
    agent_name: str,
    req: A2ATaskRequest,
    sdk_task_id: str,
    extracted_context: Context,
) -> Iterator[trace.Span]:
    """Open an A2A agent span with Langfuse v4 context propagation and tags."""
    with (
        langfuse_trace_context(
            user_id=str(req.metadata.get("owner_id") or "") or None,
            session_id=str(req.metadata.get("thread_id") or "") or None,
            tenant_id=str(req.metadata.get("tenant_id") or "") or None,
            department=str(req.metadata.get("department") or "") or None,
            agent_name=agent_name,
            trace_name=f"a2a.agent.{agent_name}",
            stamp_current_span=False,
        ),
        tracer.start_as_current_span(
            f"a2a.agent.{agent_name}", context=extracted_context
        ) as span,
    ):
        span.set_attribute("a2a.caller", req.caller)
        span.set_attribute("a2a.task_id", req.task_id)
        span.set_attribute("a2a.sdk_task_id", sdk_task_id)
        span.set_attribute("langfuse.observation.type", "agent")
        span.set_attribute("gen_ai.operation.name", "invoke_agent")
        span.set_attribute("gen_ai.agent.name", agent_name)
        span.set_attribute("agent.name", agent_name)
        span.set_attribute("langfuse.observation.metadata.agent_name", agent_name)
        yield span
