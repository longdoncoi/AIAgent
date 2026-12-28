"""Regression tests for Go-Live Review Group A (A1-A5)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException

from src.agentic.a2a.client import A2AClient, A2ACommunicationError
from src.agentic.api.queue import ChatExecutionQueue, JobOwnershipError
from src.agentic.api.routes.admin import _pin_workflow_control_payload
from src.agentic.api.routes.approvals import resume_hitl_endpoint
from src.agentic.api.routes.chat import _finalize_stream_output
from src.agentic.api.routes.chat_jobs import chat_async_submit_endpoint
from src.agentic.core.config import Settings
from src.agentic.core.deadline import ExecutionDeadlineExceeded, ExecutionLeaseLost
from src.agentic.core.retry_budget import retry_budget_scope
from src.agentic.core.schemas import ApprovalRequest, ChatRequest, Decision
from src.agentic.llm.gateway import _consume_llm_sdk_retry_from_headers
from src.agentic.orchestrator.nodes.dispatch import dispatch_node
from src.agentic.orchestrator.nodes.planner import planner_node
from src.agentic.orchestrator.state import AgentState, Plan, Step
from src.agentic.safety.guardrails import GuardrailManager, StreamingOutputGuard
from src.agentic.tools.mcp_client import _MCP_REQUEST_HEADERS, MCPClientManager
from src.agentic.workflows.agent_workflow import AgentExecutionWorkflow


@pytest.mark.asyncio
async def test_a1_streamable_http_concurrent_tenants_do_not_leak_headers() -> None:
    """Two concurrent tenants must never share a background transport task's ContextVar."""
    manager = MCPClientManager()
    manager.settings = Settings(
        environment="test",
        mcp_transport="streamable-http",
        mcp_ephemeral_sessions=False,
        s2s_internal_token="s2s-secret",
    )

    observed_headers: dict[str, dict[str, str]] = {}

    class _BackgroundWriterTransport:
        """Mimics mcp.client.streamable_http spawning a task that captures ContextVars."""

        def __init__(self, url: str, *, http_client: Any, terminate_on_close: bool = False) -> None:
            self.http_client = http_client
            self._task: asyncio.Task[None] | None = None
            self._queue: asyncio.Queue[tuple[str, asyncio.Future[dict[str, str]]]] = asyncio.Queue()

        async def _writer_loop(self) -> None:
            while True:
                item = await self._queue.get()
                _caller_tag, fut = item
                req = httpx.Request("POST", "http://mcp-test/mcp")
                await self.http_client._send_single_request_hook(req)
                fut.set_result(dict(req.headers))

        async def __aenter__(self) -> tuple[Any, Any, None]:
            # Spawned inside __aenter__, so it inherits the ContextVar at open time.
            self._task = asyncio.create_task(self._writer_loop())
            return self._queue, self._task, None

        async def __aexit__(self, *args: Any) -> None:
            if self._task is not None:
                self._task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await self._task

    class _FakeSession:
        def __init__(self, write_q: Any, _task: Any) -> None:
            self._q = write_q

        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def initialize(self) -> None:
            return None

        async def send_for(self, tag: str) -> dict[str, str]:
            fut: asyncio.Future[dict[str, str]] = asyncio.get_running_loop().create_future()
            await self._q.put((tag, fut))
            return await fut

    fake_http = MagicMock()
    fake_http.is_closed = False

    async def _run_hooks(req: httpx.Request) -> None:
        scoped = _MCP_REQUEST_HEADERS.get()
        if scoped:
            for k, v in scoped.items():
                req.headers[k] = v

    fake_http._send_single_request_hook = _run_hooks

    async def _call_for(tenant: str, owner: str, grant: str) -> None:
        headers = manager._s2s_headers(approval_token=grant)
        headers["X-Tenant-ID"] = tenant
        headers["X-Owner-ID"] = owner

        async def _op(session: _FakeSession) -> None:
            await asyncio.sleep(0.02)
            observed_headers[tenant] = await session.send_for(tenant)

        await manager._with_remote_session("http://mcp-test/mcp", _op, headers=headers)

    with (
        patch.object(manager, "_get_pooled_httpx2_client", AsyncMock(return_value=fake_http)),
        patch("mcp.ClientSession", _FakeSession),
        patch("mcp.client.streamable_http.streamable_http_client", _BackgroundWriterTransport),
    ):
        await asyncio.gather(
            _call_for("tenant-a", "alice", "grant-a"),
            _call_for("tenant-b", "bob", "grant-b"),
        )

    assert observed_headers["tenant-a"]["x-tenant-id"] == "tenant-a"
    assert observed_headers["tenant-a"]["x-owner-id"] == "alice"
    assert observed_headers["tenant-a"]["x-approval-grant"] == "grant-a"
    assert observed_headers["tenant-b"]["x-tenant-id"] == "tenant-b"
    assert observed_headers["tenant-b"]["x-owner-id"] == "bob"
    assert observed_headers["tenant-b"]["x-approval-grant"] == "grant-b"
    # Pooled HTTP/2 client must not be closed per request when ephemeral=False.
    fake_http.aclose.assert_not_called()


@pytest.mark.asyncio
async def test_a2_append_step_strips_authorization_and_capability_metadata() -> None:
    """Neither admin._pin_workflow_control_payload nor AgentExecutionWorkflow.append_step may keep auth fields."""
    pinned = _pin_workflow_control_payload(
        "append_step",
        {
            "id": "s2",
            "agent": "rag",
            "instruction": "query",
            "metadata": {
                "tenant_id": "other-tenant",
                "owner_id": "attacker",
                "thread_id": "t-1",
                "user_roles": ["superadmin"],
                "roles": ["admin"],
                "department": "executive",
                "client_id": "vip-client",
                "approved_tool_call": {"tool_name": "run_shell", "arguments": {"cmd": "id"}},
                "_identity": {"signature": "forged"},
            },
        },
        tenant_id="tenant-a",
        is_platform_admin=False,
        settings=Settings(environment="test"),
        memo={"tenant_id": "tenant-a", "owner_id": "alice"},
        caller_id="admin-1",
    )
    assert isinstance(pinned, dict)
    assert pinned["metadata"] == {
        "thread_id": "t-1",
        "tenant_id": "tenant-a",
        "owner_id": "alice",
    }

    wf = AgentExecutionWorkflow()
    await wf.append_step(
        {
            "id": "s3",
            "agent": "coding",
            "instruction": "run",
            "metadata": {
                "tenant_id": "tenant-a",
                "owner_id": "alice",
                "user_roles": ["admin"],
                "department": "hr",
                "client_id": "c1",
                "approved_tool_call": {"tool_name": "x"},
                "_identity": {"sig": "y"},
            },
        }
    )
    assert wf._steps[-1]["metadata"] == {"tenant_id": "tenant-a", "owner_id": "alice"}


@pytest.mark.asyncio
async def test_a3_approver_can_poll_approval_job_status_and_disabled_queue_is_safe() -> None:
    """Approver can poll their approval job; chat_queue_enabled=False disables distributed queue."""
    queue = ChatExecutionQueue(local_only=True, max_concurrent=4, max_queue_depth=10)
    job_id, _ = await queue.enqueue_approval_resume(
        thread_id="t-hitl",
        checkpoint_thread_id="cp-t-hitl",
        owner_id="alice",
        tenant_id="tenant-a",
        step_id="step_1",
        resume_payload={"approved": True, "approver_id": "bob", "step_id": "step_1"},
        user={"user_id": "alice", "tenant_id": "tenant-a", "roles": ["user"]},
    )

    approver_status = await queue.get_job_status(job_id, owner_id="bob", tenant_id="tenant-a")
    assert approver_status.job_id == job_id
    owner_status = await queue.get_job_status(job_id, owner_id="alice", tenant_id="tenant-a")
    assert owner_status.job_id == job_id

    with pytest.raises(JobOwnershipError):
        await queue.get_job_status(job_id, owner_id="mallory", tenant_id="tenant-a")
    with pytest.raises(JobOwnershipError):
        await queue.get_job_status(job_id, owner_id="bob", tenant_id="tenant-b")

    # When chat_queue_enabled=False, uses_distributed_backend() must return False even if _use_redis() is True
    # and POST /api/v1/chat/async must fail closed with 503.
    with (
        patch("src.agentic.api.queue.get_settings", return_value=SimpleNamespace(chat_queue_enabled=False)),
        patch.object(queue, "_use_redis", return_value=True),
    ):
        assert queue.uses_distributed_backend() is False

    with patch("src.agentic.api.routes.chat_jobs.get_settings", return_value=SimpleNamespace(chat_queue_enabled=False)):
        with pytest.raises(HTTPException) as exc_info:
            await chat_async_submit_endpoint(
                req=ChatRequest(query="hello"),
                guardrails=MagicMock(),
                user={"user_id": "alice", "tenant_id": "tenant-a"},
            )
        assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_a3_inline_resume_handles_lease_lost_and_deadline_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inline HITL resume must pass lease_lost and enforce run_with_deadline."""
    fake_queue = MagicMock()
    fake_queue.uses_distributed_backend.return_value = False
    fake_queue.acquire_slot = AsyncMock(return_value="slot-1")
    fake_queue.release_slot = AsyncMock()
    monkeypatch.setattr("src.agentic.api.queue._chat_queue", fake_queue)

    fake_registry = MagicMock()
    fake_registry.owner = AsyncMock(return_value="alice")
    fake_registry.checkpoint_thread_id = AsyncMock(return_value="cp-t-1")
    fake_registry.acquire_lease = AsyncMock(return_value="lease-tok")
    fake_registry.start_lease_heartbeat = MagicMock(return_value=None)
    fake_registry.stop_lease_heartbeat = AsyncMock(return_value=None)
    fake_registry.release_lease = AsyncMock(return_value=None)

    interrupt = SimpleNamespace(
        value={"step_id": "step_1", "fingerprint": "fp-1", "args_digest": "ad-1", "turn_id": "turn-1"}
    )
    snapshot = SimpleNamespace(
        next=("hitl",),
        tasks=(SimpleNamespace(interrupts=(interrupt,)),),
        values={"metadata": {"tenant_id": "tenant-a"}},
    )
    fake_graph = MagicMock()
    fake_graph.aget_state = AsyncMock(return_value=snapshot)
    fake_graph.ainvoke = AsyncMock(return_value={"final_answer": "ok"})

    req = ApprovalRequest(
        thread_id="t-1",
        step_id="step_1",
        decision=Decision(
            approved=True,
            fingerprint="fp-1",
            args_digest="ad-1",
            turn_id="turn-1",
        ),
    )
    approver = {"user_id": "bob", "tenant_id": "tenant-a", "roles": ["admin"]}

    with (
        patch("src.agentic.api.routes.approvals.get_thread_registry", return_value=fake_registry),
        patch("src.agentic.api.routes.approvals.record_audit_event"),
        patch("src.agentic.api.routes.approvals.run_with_deadline", AsyncMock(side_effect=ExecutionLeaseLost("lost"))),
    ):
        with pytest.raises(HTTPException) as lease_exc:
            await resume_hitl_endpoint("t-1", req, graph=fake_graph, current_user=approver)
        assert lease_exc.value.status_code == 409

    with (
        patch("src.agentic.api.routes.approvals.get_thread_registry", return_value=fake_registry),
        patch("src.agentic.api.routes.approvals.record_audit_event"),
        patch("src.agentic.api.routes.approvals.run_with_deadline", AsyncMock(side_effect=ExecutionDeadlineExceeded("slow"))),
    ):
        with pytest.raises(HTTPException) as deadline_exc:
            await resume_hitl_endpoint("t-1", req, graph=fake_graph, current_user=approver)
        assert deadline_exc.value.status_code == 504


@pytest.mark.asyncio
async def test_a4_retry_budget_enforced_across_a2a_stream_transport_and_llm_sdk() -> None:
    """call_agent_stream, transport retries, and LLM SDK retries must all charge RetryBudget."""
    settings = Settings(
        environment="test",
        a2a_max_retries=3,
        allow_local_agent_fallback=False,
        s2s_internal_token="tok",
    )
    client = A2AClient()
    client.settings = settings
    client._endpoints["chat"] = "http://chat-agent/a2a"

    fake_http = MagicMock()
    fake_http.stream.side_effect = httpx.ConnectError("down")

    with (
        patch.object(client, "_get_http_client", return_value=fake_http),
        patch("src.agentic.a2a.client.asyncio.sleep", AsyncMock()),
    ):
        with retry_budget_scope(max_retries=1) as budget:
            with pytest.raises(A2ACommunicationError):
                async for _ in client.call_agent_stream("chat", "s1", "hi"):
                    pass
            # Budget=1 allows 1 initial + 1 retry = 2 total attempts (not 3).
            assert fake_http.stream.call_count == 2
            assert budget.used == 1
            assert budget.remaining == 0

    # LLM SDK retry header tracking
    with retry_budget_scope(max_retries=3) as llm_budget:
        _consume_llm_sdk_retry_from_headers(
            httpx.Request("POST", "http://llm/v1/chat", headers={"x-stainless-retry-count": "0"})
        )
        assert llm_budget.used == 0
        _consume_llm_sdk_retry_from_headers(
            httpx.Request("POST", "http://llm/v1/chat", headers={"x-stainless-retry-count": "1"})
        )
        _consume_llm_sdk_retry_from_headers(
            httpx.Request("POST", "http://llm/v1/chat", headers={"x-stainless-retry-count": "2"})
        )
        assert llm_budget.used == 2
        assert llm_budget.snapshot() == {"llm": 2}


@pytest.mark.asyncio
async def test_a5_fast_planner_routing_and_live_subagent_token_streaming() -> None:
    """Initial planning uses fast-llm; fast_finalize does not duplicate already-streamed tokens."""
    from langchain_core.messages import HumanMessage

    state = AgentState(messages=[HumanMessage(content="Hello")], metadata={"tenant_id": "t1"})
    fake_llm = MagicMock()
    fake_structured = MagicMock()
    fake_structured.ainvoke = AsyncMock(
        return_value=SimpleNamespace(
            goal="Greet",
            steps=[SimpleNamespace(id="step_1", agent="chat", input_query="Hello", depends_on=[], risk_level="low")],
        )
    )
    fake_llm.with_structured_output.return_value = fake_structured

    seen_aliases: list[str] = []

    def _fake_get_llm(*, alias: str, **kwargs: Any) -> Any:
        seen_aliases.append(alias)
        return fake_llm

    with (
        patch("src.agentic.orchestrator.nodes.planner.get_llm", side_effect=_fake_get_llm),
        patch("src.agentic.orchestrator.nodes.planner.get_settings", return_value=Settings(environment="test", fast_heuristic_planner=False)),
    ):
        await planner_node(state)
    assert seen_aliases == ["fast-llm"]

    # dispatch_node streams subagent_token custom events for single-step non-RAG low-risk steps
    step = Step(id="step_1", description="Greet", agent="chat", input_query="Hello", risk_level="low")
    d_state = AgentState(
        messages=[HumanMessage(content="Hello")],
        plan=Plan(goal="Greet", steps=[step]),
        metadata={"tenant_id": "t1", "user_id": "alice"},
    )
    fake_a2a = MagicMock()

    async def _fake_stream(**kwargs: Any) -> Any:
        yield {"event": "token", "token": "Hel"}
        yield {"event": "token", "token": "lo!"}
        yield {"event": "completed", "output": "Hello!"}

    fake_a2a.call_agent_stream = _fake_stream
    dispatched_events: list[tuple[str, dict[str, Any]]] = []

    async def _capture_event(name: str, data: dict[str, Any]) -> None:
        dispatched_events.append((name, data))

    with (
        patch("src.agentic.orchestrator.nodes.dispatch.get_a2a_client", return_value=fake_a2a),
        patch("src.agentic.orchestrator.nodes.dispatch.issue_approval_grant", return_value="grant-1"),
        patch("src.agentic.orchestrator.nodes.dispatch.adispatch_custom_event", side_effect=_capture_event),
    ):
        await dispatch_node(d_state)

    assert dispatched_events == [
        ("subagent_token", {"token": "Hel", "node": "chat", "step_id": "step_1"}),
        ("subagent_token", {"token": "lo!", "node": "chat", "step_id": "step_1"}),
    ]

    # When tokens were already streamed live, _finalize_stream_output emits final without re-emitting the whole answer.
    guardrails = GuardrailManager()
    stream_guard = StreamingOutputGuard(manager=guardrails)
    events, _ = await _finalize_stream_output(
        chain_name="fast_finalize",
        output={"final_answer": "Hello!"},
        guardrails=guardrails,
        stream_guard=stream_guard,
        buffered_rag_tokens=[],
        saw_rag_step=False,
        first_token_emitted=True,
        stream_start_time=0.0,
        active_trace_id="tr-1",
        active_span_id="sp-1",
        thread_id="t-1",
        streamed_subagent_tokens=True,
    )
    assert [e["event"] for e in events] == ["final"]
    assert json.loads(str(events[0]["data"]))["final_answer"] == "Hello!"


def test_a2_delegated_worker_cannot_sign_unattested_auth_or_tamper_claims() -> None:
    """Delegated worker keys must never sign unattested privileged metadata."""
    import base64

    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from src.agentic.a2a.executor import A2ATaskPayload, A2ATaskRequest
    from src.agentic.a2a.identity import sign_auth_metadata, sign_request, verify_request

    def _gen() -> tuple[str, str]:
        priv = Ed25519PrivateKey.generate()
        return (
            base64.urlsafe_b64encode(priv.private_bytes_raw()).decode("ascii").rstrip("="),
            base64.urlsafe_b64encode(priv.public_key().public_bytes_raw()).decode("ascii").rstrip("="),
        )

    primary_priv, primary_pub = _gen()
    worker_priv, worker_pub = _gen()

    primary_settings = Settings(
        environment="test",
        approval_private_key=primary_priv,
        approval_key_id="primary-kid",
    )
    worker_settings = Settings(
        environment="test",
        delegated_worker_private_key=worker_priv,
        delegated_worker_key_id="worker-kid",
        approval_public_key=primary_pub,
        approval_key_id="primary-kid",
    )
    verifier_settings = Settings(
        environment="test",
        approval_public_key=primary_pub,
        approval_key_id="primary-kid",
        delegated_worker_public_key=worker_pub,
        delegated_worker_key_id="worker-kid",
    )

    # 1. Worker without primary _auth_envelope is blocked from signing privileged fields.
    unattested = A2ATaskRequest(
        task_id="s1",
        target_agent="rag",
        payload=A2ATaskPayload(instruction="q"),
        metadata={"tenant_id": "tenant-a", "owner_id": "alice", "user_roles": ["admin"]},
        idempotency_key="turn-1:s1",
    )
    with pytest.raises(ValueError, match="delegated worker key cannot sign"):
        sign_request(unattested, worker_settings)

    # 2. Primary API attests auth fields via sign_auth_metadata; worker can then sign retries.
    attested_meta = sign_auth_metadata(
        {
            "tenant_id": "tenant-a",
            "owner_id": "alice",
            "idempotency_key": "turn-1:s1",
            "step_fingerprint": "fp-1",
            "user_roles": ["user"],
            "department": "eng",
            "client_id": "c1",
        },
        primary_settings,
    )
    attested = A2ATaskRequest(
        task_id="s1",
        target_agent="rag",
        payload=A2ATaskPayload(instruction="q"),
        metadata=attested_meta,
        idempotency_key="turn-1:s1",
    )
    sign_request(attested, worker_settings)
    verify_request(attested, verifier_settings, consume_nonce=False)

    # 3. Tampering a privileged claim after worker signing fails verification.
    attested.metadata["user_roles"] = ["superadmin"]
    sign_request(
        A2ATaskRequest(
            task_id="s1",
            target_agent="rag",
            payload=A2ATaskPayload(instruction="q"),
            metadata={"tenant_id": "tenant-a", "owner_id": "alice"},
            idempotency_key="turn-1:s1",
        ),
        worker_settings,
    )
    with pytest.raises(InvalidSignature):
        verify_request(attested, verifier_settings, consume_nonce=False)
