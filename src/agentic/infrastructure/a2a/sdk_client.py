"""Remote A2A SDK JSON-RPC 2.0 + live SSE streaming client (sign ONCE, zero buffering)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

from src.agentic.domain.config import ProtocolsConfig
from src.agentic.domain.context import ExecutionContext
from src.agentic.domain.models import AgentName
from src.agentic.infrastructure.a2a.identity import A2AEnvelopeSigner
from src.agentic.infrastructure.observability.metrics import (
    A2A_SSE_PARSE_ERRORS_TOTAL,
    AGENT_REQUESTS_TOTAL,
    CIRCUIT_OPEN_GAUGE,
)
from src.agentic.infrastructure.resilience import CircuitBreaker, retry_async
from src.agentic.ports.agents import AgentChunk, AgentResult


class A2ARemoteAgentRunner:
    """Clean JSON-RPC 2.0 + SSE client matching official A2A v0.3+ protocol.

    Fixes v1 defects:
    - Signs Ed25519 envelope EXACTLY ONCE per attempt (not twice!).
    - Streams tokens live from SSE lines (zero model_buffers buffering!).
    - Uses a single canonical endpoint per agent URL (no 4 redundant routes).
    """

    def __init__(
        self,
        config: ProtocolsConfig,
        *,
        signer: A2AEnvelopeSigner | None = None,
    ) -> None:
        self._urls: dict[AgentName, str] = {
            "chat": config.a2a_chat_url.rstrip("/"),
            "rag": config.a2a_rag_url.rstrip("/"),
            "coding": config.a2a_coding_url.rstrip("/"),
        }
        self._signer = signer
        self._max_retries = max(0, config.a2a_max_retries)
        self._breaker = CircuitBreaker(
            failure_threshold=3,
            cooldown_seconds=30.0,
            on_state_change=lambda target, opened: CIRCUIT_OPEN_GAUGE.labels(
                subsystem="a2a", target=target
            ).set(1 if opened else 0),
        )
        self._http = httpx.AsyncClient(timeout=config.a2a_coding_timeout_seconds)

    def _headers(self, context: ExecutionContext, idempotency_key: str) -> dict[str, str]:
        headers = {
            "Accept": "text/event-stream",
            "X-Tenant-Id": context.tenant_id,
            "X-Owner-Id": context.owner_id,
            "X-Request-Id": context.request_id,
            "Idempotency-Key": idempotency_key,
        }
        if self._signer is not None:
            headers["X-A2A-Identity"] = self._signer.sign(
                tenant_id=context.tenant_id,
                owner_id=context.owner_id,
                thread_id=context.thread_id,
                turn_id=context.turn_id,
                idempotency_key=idempotency_key,
            )
        if context.approval_grant_token:
            headers["X-Approval-Grant"] = context.approval_grant_token
        return headers

    async def stream_step(
        self,
        agent: AgentName,
        instruction: str,
        *,
        context: ExecutionContext,
        idempotency_key: str,
        timeout_seconds: float,
    ) -> AsyncIterator[AgentChunk]:
        payload = {
            "jsonrpc": "2.0",
            "id": context.request_id,
            "method": "message/stream",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{"kind": "text", "text": instruction}],
                },
                "metadata": {
                    "thread_id": context.thread_id,
                    "turn_id": context.turn_id,
                    "idempotency_key": idempotency_key,
                },
            },
        }
        url = self._urls[agent]
        if not self._breaker.allow(agent):
            AGENT_REQUESTS_TOTAL.labels(agent=agent, mode="a2a", status="circuit_open").inc()
            raise RuntimeError(f"A2A circuit breaker open for agent '{agent}'.")
        collected: list[str] = []
        completed_tools: list[str] = []
        tool_outputs: list[str] = []
        try:
            async def _open_and_stream() -> httpx.Response:
                req = self._http.build_request(
                    "POST",
                    url,
                    json=payload,
                    headers=self._headers(context, idempotency_key),
                    timeout=timeout_seconds,
                )
                return await self._http.send(req, stream=True)

            resp = await retry_async(
                _open_and_stream,
                max_attempts=self._max_retries + 1,
                retryable=(httpx.ConnectError, httpx.ReadTimeout, httpx.PoolTimeout, TimeoutError, ConnectionError),
            )
            try:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line.removeprefix("data:").strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        event = json.loads(raw)
                    except json.JSONDecodeError:
                        A2A_SSE_PARSE_ERRORS_TOTAL.labels(agent=agent).inc()
                        continue
                    ev_kind = str(event.get("kind", "token"))
                    if ev_kind == "token":
                        piece = str(event.get("text", ""))
                        collected.append(piece)
                        yield AgentChunk(kind="token", text=piece)
                    elif ev_kind == "tool_end":
                        name = str(event.get("text", ""))
                        completed_tools.append(name)
                        meta = event.get("metadata") or {}
                        if isinstance(meta, dict) and meta.get("output"):
                            tool_outputs.append(str(meta["output"]))
                        yield AgentChunk(kind="tool_end", text=name, metadata=dict(meta) if isinstance(meta, dict) else {})
                    elif ev_kind == "approval_required":
                        self._breaker.record_success(agent)
                        AGENT_REQUESTS_TOTAL.labels(agent=agent, mode="a2a", status="hitl").inc()
                        meta = event.get("metadata") or {}
                        yield AgentChunk(
                            kind="approval_required",
                            text=str(event.get("text", "")),
                            metadata={
                                **(dict(meta) if isinstance(meta, dict) else {}),
                                "completed_tool_calls": completed_tools,
                            },
                        )
                        return
                    elif ev_kind == "final":
                        self._breaker.record_success(agent)
                        text = str(event.get("text", "")) or "".join(collected)
                        AGENT_REQUESTS_TOTAL.labels(agent=agent, mode="a2a", status="ok").inc()
                        yield AgentChunk(
                            kind="final",
                            text=text,
                            metadata={"completed_tool_calls": completed_tools, "tool_outputs": tool_outputs},
                        )
                        return
            finally:
                await resp.aclose()
            self._breaker.record_success(agent)
            AGENT_REQUESTS_TOTAL.labels(agent=agent, mode="a2a", status="ok").inc()
            yield AgentChunk(
                kind="final",
                text="".join(collected),
                metadata={"completed_tool_calls": completed_tools, "tool_outputs": tool_outputs},
            )
        except Exception:
            self._breaker.record_failure(agent)
            AGENT_REQUESTS_TOTAL.labels(agent=agent, mode="a2a", status="error").inc()
            raise

    async def run_step(
        self,
        agent: AgentName,
        instruction: str,
        *,
        context: ExecutionContext,
        idempotency_key: str,
        timeout_seconds: float,
    ) -> AgentResult:
        output = ""
        completed_tools: list[str] = []
        tool_outputs: list[str] = []
        approval_req: dict[str, object] | None = None
        async for chunk in self.stream_step(
            agent,
            instruction,
            context=context,
            idempotency_key=idempotency_key,
            timeout_seconds=timeout_seconds,
        ):
            if chunk.kind == "final":
                output = chunk.text
                raw_t = chunk.metadata.get("completed_tool_calls")
                raw_o = chunk.metadata.get("tool_outputs")
                if isinstance(raw_t, list):
                    completed_tools = [str(x) for x in raw_t]
                if isinstance(raw_o, list):
                    tool_outputs = [str(x) for x in raw_o]
            elif chunk.kind == "approval_required":
                approval_req = dict(chunk.metadata)
        return AgentResult(
            agent=agent,
            output=output,
            completed_tool_calls=completed_tools,
            tool_outputs=tool_outputs,
            approval_required=approval_req,
        )

    async def aclose(self) -> None:
        await self._http.aclose()
