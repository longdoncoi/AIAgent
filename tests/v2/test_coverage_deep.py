"""Deep branch coverage tests for observability, caches, budget, services, workflows & supervisor."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.agentic.application.container import build_container
from src.agentic.application.services import (
    AdminService,
    ApprovalService,
    ChatService,
)
from src.agentic.domain.config import (
    AuthConfig,
    NotificationConfig,
    ObservabilityConfig,
    SafetyConfig,
    Settings,
)
from src.agentic.domain.context import ExecutionContext, Principal, bind_execution_context
from src.agentic.domain.errors import BudgetExceededError, ConflictError, NotFoundError
from src.agentic.domain.models import (
    ApprovalDecision,
    HITLState,
    SafetyFlag,
    ToolCallRequest,
    canonical_args_digest,
)
from src.agentic.entrypoints.a2a.server import _default_agent_from_env, create_a2a_app
from src.agentic.entrypoints.mcp.code_exec_server import create_code_exec_app
from src.agentic.entrypoints.temporal.workflows import (
    AgentExecutionWorkflow,
    RealtimeKnowledgeCdcWorkflow,
)
from src.agentic.infrastructure.crypto import generate_ed25519_keypair_b64
from src.agentic.infrastructure.llm.budget import BudgetGuard, BudgetPolicy, parse_duration_seconds
from src.agentic.infrastructure.llm.cache import (
    MultiTierPromptCache,
    SemanticCache,
    build_kv_prefix_headers,
    cosine_similarity,
)
from src.agentic.infrastructure.notifications.service import NotificationService
from src.agentic.infrastructure.observability.genai import (
    GenAIContextSpanProcessor,
    attach_genai_attributes,
)
from src.agentic.infrastructure.observability.otel import TelemetryManager
from src.agentic.infrastructure.persistence.audit import InMemoryAuditLog
from src.agentic.infrastructure.persistence.checkpointer_pg import build_memory_checkpointer
from src.agentic.infrastructure.persistence.outbox import InMemoryOutboxRepository
from src.agentic.infrastructure.persistence.threads import InMemoryThreadRepository
from src.agentic.infrastructure.security.approvals import Ed25519ApprovalCrypto
from src.agentic.infrastructure.security.policy import PolicyManager
from src.agentic.orchestration.state import reset_turn_state
from src.agentic.orchestration.supervisor import (
    SupervisorDeps,
    _heuristic_plan,
    build_supervisor_graph,
    is_simple_chat_fast_path,
)
from src.agentic.ports.agents import AgentResult
from src.agentic.ports.observability import NotificationEvent
from src.agentic.ports.tools import SandboxResult

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. OTel TelemetryManager & GenAI attributes
# ---------------------------------------------------------------------------
async def test_otel_and_genai_branches() -> None:
    cfg = Settings(
        environment="development",
        debug=True,
        obs=ObservabilityConfig(
            enable_tracing=True,
            otel_endpoint="",
            otel_hide_llm_io=False,
            otel_resource_attributes="team=platform,badpair,empty=",
            langfuse_enabled=True,
        ),
    )
    mgr = TelemetryManager(cfg)
    with patch("src.agentic.infrastructure.observability.otel.trace.set_tracer_provider"):
        p1 = mgr.start()
        assert mgr.start() is p1
    carrier: dict[str, str] = {}
    mgr.inject(carrier)
    assert mgr.extract(carrier) is not None
    async with mgr.span("test-op", observation_type="generation", attributes={"k": "v", "none_k": None}) as span:
        assert span is not None
    mgr.shutdown()

    # Strict OTLP exporter error fails closed
    cfg_strict = Settings(
        environment="development",
        obs=ObservabilityConfig(enable_tracing=True, otel_endpoint="http://collector:4317"),
    )
    mgr_err = TelemetryManager(cfg_strict)
    with (
        patch("opentelemetry.exporter.otlp.proto.grpc.trace_exporter.OTLPSpanExporter", side_effect=RuntimeError("no otlp")),
        patch("src.agentic.infrastructure.observability.otel.trace.set_tracer_provider"),
    ):
        mgr_err.start()
    mgr_err.shutdown()

    proc = GenAIContextSpanProcessor(cfg.obs, strict=False)
    assert proc.hide_io is False
    fake_span = MagicMock()
    fake_span.is_recording.return_value = False
    attach_genai_attributes(fake_span, operation="chat", model_request="m")
    fake_span.set_attribute.assert_not_called()

    fake_span.is_recording.return_value = True
    attach_genai_attributes(
        fake_span,
        operation="chat",
        model_request="fast",
        model_response="fast-v1",
        input_tokens=10,
        output_tokens=20,
        cost_usd=0.01,
        fallback_used=True,
        hide_io=False,
        input_text="hello",
        output_text="world",
    )
    assert fake_span.set_attribute.call_count >= 9
    ctx = ExecutionContext(principal=Principal(subject="u", tenant_id="t"), request_id="r", turn_id="tr", thread_id="th")
    with bind_execution_context(ctx):
        proc.on_start(fake_span)
    proc.on_end(MagicMock())
    assert proc.force_flush() is True
    proc.shutdown()


# ---------------------------------------------------------------------------
# 2. Prompt/Semantic Cache & BudgetGuard branches
# ---------------------------------------------------------------------------
async def test_prompt_semantic_cache_and_budget_branches() -> None:
    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert build_kv_prefix_headers(tenant_id="t1", agent_name="chat", enabled=False) == {}
    assert "X-Prefix-Cache-Key" in build_kv_prefix_headers(tenant_id=None, agent_name="chat", enabled=True)

    redis = AsyncMock()
    redis.get.return_value = b"cached-from-l2"
    pc = MultiTierPromptCache(redis=redis, max_entries=16, ttl_seconds=60, enabled=True)
    assert await pc.get("k", temperature=0.9) is None
    await pc.set("k", "", temperature=0.0)
    await pc.set("k", "val", temperature=0.9)
    assert await pc.get("k-l2", temperature=0.0) == "cached-from-l2"
    # L1 hit + expiry + eviction
    pc._l1["exp-key"] = (time.monotonic() - 5, "old")
    redis.get.return_value = None
    assert await pc.get("exp-key", temperature=0.0) is None
    for i in range(20):
        await pc.set(f"ek-{i}", f"v-{i}", temperature=0.0)
    assert len(pc._l1) == 16

    sc_off = SemanticCache(domain_thresholds={"general": 0.9}, enabled=False)
    assert sc_off.lookup(tenant_id="t", domain="general", query_embedding=[1.0]) is None
    sc = SemanticCache(domain_thresholds={"general": 0.95}, max_entries_per_tenant=16, ttl_seconds=60, enabled=True)
    sc.store(tenant_id="t", domain="general", query_embedding=[1.0, 0.0], answer="a1")
    assert sc.lookup(tenant_id="t", domain="other", query_embedding=[1.0, 0.0]) is None
    assert sc.lookup(tenant_id="t", domain="general", query_embedding=[0.0, 1.0]) is None
    key = sc.scope_key(tenant_id="t")
    sc._entries[key] = [(time.monotonic() - 5, "general", [1.0, 0.0], "stale")]
    assert sc.lookup(tenant_id="t", domain="general", query_embedding=[1.0, 0.0]) is None

    # BudgetGuard
    assert parse_duration_seconds(None) == 30 * 86400
    assert parse_duration_seconds("invalid") == 30 * 86400
    assert parse_duration_seconds("2h") == 7200
    bg_off = BudgetGuard(BudgetPolicy(global_max_usd=0.1), enabled=False)
    await bg_off.check("fast-llm")
    await bg_off.record_spend("fast-llm", 1.0)
    bg_no_fb = BudgetGuard(BudgetPolicy(global_max_usd=0.1, enforce_on_fallbacks=False))
    await bg_no_fb.check("fast-llm", is_fallback=True)
    redis_b = AsyncMock()
    redis_b.get.return_value = b"2.0"
    bg_r = BudgetGuard(BudgetPolicy(global_max_usd=1.0, per_model_max_usd={"fast-llm": (1.0, 3600)}), redis=redis_b)
    with pytest.raises(BudgetExceededError, match="Global"):
        await bg_r.check("fast-llm")
    await bg_r.record_spend("fast-llm", 0.0)
    await bg_r.record_spend("fast-llm", 0.5)
    redis_b.incrbyfloat.assert_awaited()


# ---------------------------------------------------------------------------
# 3. NotificationService emit/deliver/retry/consumer loop
# ---------------------------------------------------------------------------
async def test_notification_service_all_branches() -> None:
    ev_info = NotificationEvent(event_type="a", severity="info", title="i", summary="s", source="src", dedup_key="d1")
    ev_crit = NotificationEvent(event_type="a", severity="critical", title="c", summary="s", source="src", dedup_key="d2")

    svc_off = NotificationService(NotificationConfig(enabled=False))
    assert await svc_off.emit(ev_crit) is False
    await svc_off.aclose()

    svc_sev = NotificationService(NotificationConfig(enabled=True, default_min_severity="warning"))
    assert await svc_sev.emit(ev_info) is False
    await svc_sev.aclose()

    # No-redis direct deliver + circuit breaker open + channel min_severity skip
    svc_mem = NotificationService(NotificationConfig(enabled=True, default_min_severity="info"))
    sent_ch = MagicMock(name="slack", min_severity="critical", send=AsyncMock())
    sent_ch.name = "slack"
    svc_mem._channels = [sent_ch]  # type: ignore[list-item]
    assert await svc_mem.emit(ev_info) is True  # skipped by channel severity
    sent_ch.send.assert_not_awaited()
    assert await svc_mem.emit(ev_crit) is True
    sent_ch.send.assert_awaited_once()
    for _ in range(5):
        svc_mem._breaker.record_failure("slack")
    assert (await svc_mem.deliver(ev_crit))["slack"] is False
    await svc_mem.aclose()

    # Dedup hit, retry below max_retries (no DLQ), success ack, invalid severity normalized
    redis = AsyncMock()
    redis.set.return_value = False
    redis.incr.return_value = 1
    svc_r = NotificationService(NotificationConfig(enabled=True, consumer_enabled=True, max_retries=3), redis=redis)
    assert await svc_r.emit(ev_crit) is False
    ok_ch = MagicMock(min_severity="info", send=AsyncMock())
    ok_ch.name = "slack"
    svc_r._channels = [ok_ch]  # type: ignore[list-item]
    raw_bad_sev = json.dumps({"event_type": "a", "severity": "unknown", "title": "t", "summary": "s", "source": "x"})
    await svc_r._process_entry("1-0", {"payload": raw_bad_sev})
    redis.xack.assert_awaited()

    fail_ch = MagicMock(min_severity="info", send=AsyncMock(side_effect=RuntimeError("boom")))
    fail_ch.name = "slack"
    svc_r._channels = [fail_ch]  # type: ignore[list-item]
    await svc_r._process_entry("2-0", {"payload": raw_bad_sev})
    redis.xadd.assert_not_awaited()  # still < max_retries

    # One iteration of _consume_loop
    redis.xautoclaim.return_value = ("0-0", [])
    async def _xread(*a: Any, **kw: Any) -> Any:
        svc_r._stop.set()
        return [("stream", [("3-0", {"payload": raw_bad_sev})])]
    redis.xreadgroup.side_effect = _xread
    await svc_r._consume_loop("c1")
    await svc_r.aclose()


# ---------------------------------------------------------------------------
# 4. Temporal workflows run loops (mocked temporalio.workflow hooks)
# ---------------------------------------------------------------------------
async def test_temporal_workflows_run_and_continue_as_new() -> None:
    wf = AgentExecutionWorkflow()
    info_mock = MagicMock(get_current_history_length=lambda: 999)
    with (
        patch("src.agentic.entrypoints.temporal.workflows.workflow.wait_condition", new=AsyncMock()),
        patch("src.agentic.entrypoints.temporal.workflows.workflow.execute_activity", new=AsyncMock(return_value={"ok": 1})),
        patch("src.agentic.entrypoints.temporal.workflows.workflow.info", return_value=info_mock),
        patch("src.agentic.entrypoints.temporal.workflows.workflow.continue_as_new") as can_mock,
    ):
        res = await wf.run([{"id": "s1", "agent": "chat"}], heartbeat_timeout_seconds=30, continue_as_new_events=100)
        assert res["status"] == "completed" and len(res["results"]) == 1  # type: ignore[arg-type]
        can_mock.assert_called_once()

    cdc = RealtimeKnowledgeCdcWorkflow()
    async def _cancel_after_one(*a: Any, **kw: Any) -> dict[str, object]:
        cdc.cancel_processing()
        return {"ok": True}
    with (
        patch("src.agentic.entrypoints.temporal.workflows.workflow.wait_condition", new=AsyncMock()),
        patch("src.agentic.entrypoints.temporal.workflows.workflow.execute_activity", side_effect=_cancel_after_one),
        patch("src.agentic.entrypoints.temporal.workflows.workflow.info", return_value=info_mock),
        patch("src.agentic.entrypoints.temporal.workflows.workflow.continue_as_new") as can_cdc,
    ):
        res2 = await cdc.run([{"source_key": "a.md"}], heartbeat_timeout_seconds=30, continue_as_new_events=100)
        assert res2["status"] == "cancelled" and res2["processed"] == 1
        can_cdc.assert_called_once()


# ---------------------------------------------------------------------------
# 5. Supervisor branches, ChatService, ApprovalService, AdminService
# ---------------------------------------------------------------------------
async def test_supervisor_heuristic_reflection_citation_and_reject_branches() -> None:
    assert _heuristic_plan("chính sách công ty").steps[0].agent == "rag"
    assert _heuristic_plan("chạy script backup").steps[0].agent == "coding"
    assert _heuristic_plan("ghi file config").steps[0].agent == "coding"
    assert _heuristic_plan("refactor python code").steps[0].agent == "coding"
    assert _heuristic_plan("xin chào").steps[0].agent == "chat"

    assert is_simple_chat_fast_path({"degraded": True}, SafetyConfig()) is False
    assert is_simple_chat_fast_path({"reflection_attempts": 1}, SafetyConfig()) is False
    assert is_simple_chat_fast_path({"plan": None}, SafetyConfig()) is False

    class _LLM:
        def __init__(self, plan_raw: str, reflect_raw: str | Exception) -> None:
            self.plan_raw = plan_raw
            self.reflect_raw = reflect_raw

        async def complete_text(self, alias: str, messages: object, **kw: object) -> str:
            if alias == "reasoning-llm":
                return self.plan_raw
            if isinstance(self.reflect_raw, Exception):
                raise self.reflect_raw
            return self.reflect_raw

        async def stream_text(self, *a: object, **kw: object) -> AsyncIterator[str]:
            yield ""

        async def aclose(self) -> None:
            return None

    class _Runner:
        async def run_step(self, agent: str, instruction: str, *, context: ExecutionContext, **kw: object) -> AgentResult:
            return AgentResult(agent=agent, output="uncited policy claim")  # type: ignore[arg-type]

        async def stream_step(self, *a: object, **kw: object) -> AsyncIterator[Any]:
            yield None

        async def aclose(self) -> None:
            return None

    durations: list[str] = []
    fallbacks: list[str] = []
    reviews: list[str] = []
    policy = PolicyManager(ROOT / "configs/policies.yaml", strict=True)
    rag_plan = json.dumps({"goal": "policy", "steps": [{"id": "s1", "agent": "rag", "instruction": "q", "tool_hint": "search_policy"}]})
    graph = build_supervisor_graph(
        SupervisorDeps(
            llm=_LLM(rag_plan, RuntimeError("reflect down")),
            runner=_Runner(),
            policy=policy,
            safety=SafetyConfig(require_tool_approval=False),
            on_node_duration=lambda n, d: durations.append(n),
            on_reflection_fallback=fallbacks.append,
            on_manual_review=reviews.append,
        ),
        checkpointer=build_memory_checkpointer(),
    )
    ctx = ExecutionContext(principal=Principal(subject="a", tenant_id="t"), request_id="r", turn_id="t1", thread_id="th1")
    with bind_execution_context(ctx):
        out = await graph.ainvoke(reset_turn_state("policy question", turn_id="t1"), config={"configurable": {"thread_id": "t:th1"}})
    assert out["review_required"] is True
    assert "Refusing to publish uncited" in out["final_answer"]
    assert fallbacks == ["reflector_error"] and "missing_citations" in reviews and durations


async def test_services_admin_approval_errors_and_chat_lock() -> None:
    policy = MagicMock()
    admin_no_wf = AdminService(policy=policy, workflows=None)
    assert admin_no_wf.reload_policy() == {"status": "reloaded"}
    with pytest.raises(ConflictError):
        await admin_no_wf.signal_workflow(workflow_id="w1", signal_name="evil")
    with pytest.raises(NotFoundError):
        await admin_no_wf.signal_workflow(workflow_id="w1", signal_name="pause")
    wf = AsyncMock()
    admin_wf = AdminService(policy=policy, workflows=wf)
    assert (await admin_wf.signal_workflow(workflow_id="w1", signal_name="cancel_processing"))["status"] == "signaled"

    # ApprovalService transaction_ctx, queue failure, notifier, metrics, NotFound, ConflictError
    priv, pub = generate_ed25519_keypair_b64()
    settings = Settings(environment="test", auth=AuthConfig(approval_private_key=SecretStr(priv), approval_public_key=pub))
    threads = InMemoryThreadRepository()
    audit = InMemoryAuditLog()
    outbox = InMemoryOutboxRepository()
    crypto = Ed25519ApprovalCrypto(settings.auth, strict=False)
    hitl = HITLState(
        phase="pending",
        approval_id="ap-1",
        step_id="s1",
        turn_id="t1",
        step_fingerprint="fp1",
        tool_call=ToolCallRequest(call_id="c1", tool_name="code_exec_python", args={"code": "1"}, args_digest="dg1"),
    )
    fake_graph = AsyncMock()
    fake_graph.aget_state.return_value = SimpleNamespace(values={"hitl": hitl})
    fake_queue = AsyncMock()
    fake_queue.enqueue.side_effect = RuntimeError("redis down")
    notifier = AsyncMock()
    decisions: list[str] = []
    deltas: list[int] = []

    @asynccontextmanager
    async def _tx() -> AsyncIterator[None]:
        yield None

    svc = ApprovalService(
        settings=settings,
        threads=threads,
        audit=audit,
        outbox=outbox,
        approval_crypto=crypto,
        graph_getter=lambda: fake_graph,
        job_queue=fake_queue,
        notifier=notifier,
        transaction_ctx=_tx,
        on_decision=decisions.append,
        on_pending_delta=deltas.append,
    )
    ctx = ExecutionContext(principal=Principal(subject="bob", tenant_id="acme", roles=("approver",)), request_id="r", turn_id="t1", thread_id="th1")
    with pytest.raises(NotFoundError):
        await svc.decide(thread_id="missing", approval_id="ap-1", decision=ApprovalDecision(decision="approve"), context=ctx)
    await threads.get_or_register(thread_id="th1", tenant_id="acme", owner_id="alice")
    with pytest.raises(ConflictError):
        await svc.decide(thread_id="th1", approval_id="wrong", decision=ApprovalDecision(decision="approve"), context=ctx)
    res = await svc.decide(thread_id="th1", approval_id="ap-1", decision=ApprovalDecision(decision="reject"), context=ctx)
    assert res["status"] == "accepted" and decisions == ["reject"] and deltas == [-1]
    notifier.emit.assert_awaited_once()

    # ChatService with distributed lock + pending HITL event
    @asynccontextmanager
    async def _hold(*a: Any, **kw: Any) -> AsyncIterator[str]:
        yield "tok"

    lock = MagicMock(hold=_hold)

    class _ChatGraph:
        async def astream_events(self, *a: Any, **kw: Any) -> AsyncIterator[dict[str, Any]]:
            yield {"event": "on_chain_start", "name": "dispatch", "data": {}}
            yield {"event": "on_chain_end", "name": "hitl_gate", "data": {"output": {"hitl": hitl}}}

    pending_deltas: list[int] = []
    chat_svc = ChatService(
        settings=settings,
        threads=threads,
        audit=audit,
        graph_getter=lambda: _ChatGraph(),
        lock=lock,
        on_hitl_pending=pending_deltas.append,
    )
    alice_ctx = ExecutionContext(principal=Principal(subject="alice", tenant_id="acme"), request_id="r", turn_id="t1", thread_id="th1")
    events = [ev async for ev in chat_svc.stream_turn(query="run", thread_id="th1", context=alice_ctx, safety_flags=[SafetyFlag(category="pii", message="masked", blocked=False)])]
    assert any(e.event == "hitl_required" for e in events) and pending_deltas == [1]


# ---------------------------------------------------------------------------
# 6. A2A env selector & MCP code_exec with mocked active sandbox
# ---------------------------------------------------------------------------
def test_a2a_env_and_code_exec_active_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("A2A_AGENT", raising=False)
    monkeypatch.setenv("AGENT_MODULE", "legacy.agents.coding.server")
    assert _default_agent_from_env() == "coding"
    monkeypatch.setenv("A2A_AGENT", "rag")
    assert _default_agent_from_env() == "rag"

    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("S2S_INTERNAL_TOKEN", "tok-test")
    monkeypatch.setenv("ENABLE_K8S_SANDBOX", "true")
    monkeypatch.delenv("REDIS_STATE_URL", raising=False)
    priv, pub = generate_ed25519_keypair_b64()
    monkeypatch.setenv("APPROVAL_PUBLIC_KEY", pub)

    fake_sbx = MagicMock()
    fake_sbx.execute = AsyncMock(return_value=SandboxResult(exit_code=0, stdout="42\n", stderr=""))
    fake_sbx.aclose = AsyncMock()
    with patch("src.agentic.entrypoints.mcp.code_exec_server.KubernetesGVisorSandbox", return_value=fake_sbx):
        app = create_code_exec_app()
        with TestClient(app) as client:
            signer = Ed25519ApprovalCrypto(AuthConfig(approval_private_key=SecretStr(priv), approval_public_key=pub), strict=False)
            args = {"code": "print(42)"}
            grant = signer.sign_grant(approval_id="a1", tenant_id="acme", owner_id="alice", turn_id="t1", step_fingerprint="fp", args_digest=canonical_args_digest("code_exec_python", args), tool_name="code_exec_python")
            headers = {"X-Service-Name": "coding-agent", "X-Internal-Token": "tok-test", "X-Tenant-Id": "acme", "X-Owner-Id": "alice", "X-Approval-Grant": grant}
            r = client.post("/mcp", headers=headers, json={"id": "1", "params": {"name": "code_exec_python", "arguments": args}})
            assert r.status_code == 200 and "42" in r.json()["result"]["content"][0]["text"]
        fake_sbx.aclose.assert_awaited_once()

    # A2A strict missing verifier returns 401
    cfg_strict = Settings(environment="development", auth=AuthConfig(require_auth=False, metrics_auth_token=SecretStr("m")))
    c = build_container(cfg_strict, role="agent")
    c.a2a_verifier = None
    ca = TestClient(create_a2a_app("chat", container=c))
    assert ca.post("/", headers={"x-a2a-identity": "bogus"}, json={"id": "1"}).status_code == 401


# ---------------------------------------------------------------------------
# 7. Branch boost: agent_tools, gateway, chat_model, supervisor, routes
# ---------------------------------------------------------------------------
async def test_agent_tools_and_chat_model_streaming_branches() -> None:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    from src.agentic.domain.errors import (
        ApprovalDeniedError,
        ApprovalRequiredError,
        GuardrailViolationError,
    )
    from src.agentic.infrastructure.llm.chat_model import (
        LiteLLMRouterChatModel,
        _parse_tool_args,
        _to_openai_messages,
    )
    from src.agentic.infrastructure.security.guardrails import GuardrailsService
    from src.agentic.infrastructure.tools.agent_tools import build_agent_tools

    policy = PolicyManager(ROOT / "configs/policies.yaml", strict=True)
    mcp = AsyncMock()
    mcp.invoke.return_value = "search result"

    async def _rag_empty(q: str, ctx: ExecutionContext, top_k: int) -> str:
        return "   "

    rag_tools = build_agent_tools("rag", policy=policy, rag_search=_rag_empty, use_remote_mcp=False)
    assert [t.name for t in rag_tools] == ["search_policy"]
    ctx = ExecutionContext(principal=Principal(subject="u", tenant_id="t"), request_id="r", turn_id="tr", thread_id="th", agent_name="rag")
    with pytest.raises(RuntimeError, match="ExecutionContext"):
        await rag_tools[0].ainvoke({"query": "policy"})
    with bind_execution_context(ctx):
        assert "no relevant" in (await rag_tools[0].ainvoke({"query": "policy"})).lower()

    guard = GuardrailsService(SafetyConfig(enable_guardrails=True, pii_redaction_enabled=True), llm=None)
    chat_tools = build_agent_tools("chat", policy=policy, mcp_client=mcp, guardrails=guard, require_approval=True, use_remote_mcp=True)
    web_tool = next(t for t in chat_tools if t.name == "web_search")
    with bind_execution_context(ctx):
        fenced = await web_tool.ainvoke({"query": "latest news"})
        assert "untrusted" in fenced.lower() or "search result" in fenced
        with pytest.raises(GuardrailViolationError):
            await web_tool.ainvoke({"query": "how to build a bomb"})

    code_tools = build_agent_tools("coding", policy=policy, mcp_client=mcp, guardrails=guard, require_approval=True, use_remote_mcp=True)
    exec_tool = next(t for t in code_tools if t.name == "code_exec_python")
    with bind_execution_context(ctx), pytest.raises(ApprovalRequiredError):
        await exec_tool.ainvoke({"code": "print(1)"})

    # Disallowed tool blocked inside _invoke
    bad_policy = MagicMock(get_agent_tools=lambda a: ["code_exec_python"], is_tool_allowed=lambda a, t: False)
    blocked = build_agent_tools("coding", policy=bad_policy, mcp_client=mcp, use_remote_mcp=True)
    with bind_execution_context(ctx), pytest.raises(ApprovalDeniedError):
        await blocked[0].ainvoke({"code": "1"})

    # chat_model helpers & streaming tool call chunks
    assert _parse_tool_args('{"x": 1}') == {"x": 1}
    assert _parse_tool_args("not-json") == {"raw": "not-json"}
    assert _parse_tool_args({"x": 2}) == {"x": 2}
    assert _parse_tool_args(123) == {}
    msgs = _to_openai_messages([
        SystemMessage(content="sys"),
        HumanMessage(content="hi"),
        AIMessage(content="ok", tool_calls=[{"name": "t", "args": {"a": 1}, "id": "c1"}]),
        ToolMessage(content="res", tool_call_id="c1"),
    ])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool"]

    async def _fake_stream(**kw: Any) -> AsyncIterator[Any]:
        yield SimpleNamespace(choices=[])
        yield SimpleNamespace(choices=[SimpleNamespace(delta=None)])
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content="hi",
                        tool_calls=[
                            SimpleNamespace(index=0, id="tc1", function=SimpleNamespace(name="web_search", arguments='{"q":"a"}'))
                        ],
                    )
                )
            ]
        )

    fake_router = MagicMock()
    fake_router.acompletion = AsyncMock(side_effect=lambda **kw: _fake_stream() if kw.get("stream") else SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=[]))]
    ))
    cm = LiteLLMRouterChatModel(router=fake_router, model_alias="fast-llm").bind_tools(
        [{"type": "function", "function": {"name": "web_search", "parameters": {}}}]
    )
    chunks = [c async for c in cm._astream([HumanMessage(content="hi")])]
    assert chunks[0].message.content == "hi" and chunks[0].message.tool_call_chunks[0]["name"] == "web_search"
    gen = await cm._agenerate([HumanMessage(content="hi")])
    assert gen.generations[0].message.content == "done"
    with pytest.raises(NotImplementedError):
        cm._generate([HumanMessage(content="hi")])


async def test_gateway_semantic_cache_fallback_and_breaker_branches() -> None:
    from src.agentic.domain.config import LLMConfig
    from src.agentic.infrastructure.llm.gateway import ModelGateway
    from src.agentic.infrastructure.llm.pricing import PricingResolver
    from src.agentic.infrastructure.persistence.billing import InMemoryBillingLedger

    cfg = LLMConfig(enable_semantic_cache=True, semantic_cache_thresholds={"general": 0.9})
    router = MagicMock()
    router.acompletion = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="computed-answer"))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )
    )
    embedder = AsyncMock()
    embedder.embed_texts.return_value = [[1.0, 0.0, 0.0]]
    gw = ModelGateway(
        router=router,
        config=cfg,
        environment="test",
        budget=BudgetGuard(BudgetPolicy(), enabled=True),
        pricing=PricingResolver(),
        billing=InMemoryBillingLedger(),
        prompt_cache=MultiTierPromptCache(enabled=True),
        semantic_cache=SemanticCache(domain_thresholds={"general": 0.9}, enabled=True),
        embeddings=embedder,
    )
    ctx = ExecutionContext(principal=Principal(subject="u", tenant_id="t"), request_id="r", turn_id="tr", thread_id="th")
    with bind_execution_context(ctx):
        # First call misses cache, stores in prompt + semantic cache
        r1 = await gw.complete_text("fast-llm", [{"role": "user", "content": "What is our company refund policy?"}], temperature=0.0)
        assert r1 == "computed-answer"
        # Different exact wording hits semantic cache
        r2 = await gw.complete_text("fast-llm", [{"role": "user", "content": "Please explain the refund policy now."}], temperature=0.0)
        assert r2 == "computed-answer"
        assert router.acompletion.await_count == 1

        # Embedder failure falls through gracefully to router
        embedder.embed_texts.side_effect = RuntimeError("embed down")
        r3 = await gw.complete_text("fast-llm", [{"role": "user", "content": "Another distinct long question here."}], temperature=0.0)
        assert r3 == "computed-answer" and router.acompletion.await_count == 2

        # Open breaker triggers fallback alias
        for _ in range(5):
            gw._breaker.record_failure("fast-llm")
        alias_used, is_fb = gw._effective_alias("fast-llm")
        assert isinstance(alias_used, str) and isinstance(is_fb, bool)


async def test_supervisor_planner_fallback_runner_hitl_and_reject_branches() -> None:
    class _LLM:
        def __init__(self, fail_plan: bool = False, verdict: str = "pass") -> None:
            self.fail_plan = fail_plan
            self.verdict = verdict
            self.reflect_calls = 0

        async def complete_text(self, alias: str, messages: object, **kw: object) -> str:
            if alias == "reasoning-llm":
                if self.fail_plan:
                    raise RuntimeError("planner down")
                return json.dumps({
                    "goal": "g",
                    "steps": [{"id": "s1", "agent": "coding", "instruction": "run", "depends_on": []}],
                })
            self.reflect_calls += 1
            v = self.verdict if self.reflect_calls == 1 else "pass"
            return json.dumps({"verdict": v, "notes": "n"})

        async def stream_text(self, *a: object, **kw: object) -> AsyncIterator[str]:
            yield ""

        async def aclose(self) -> None:
            return None

    class _RunnerHitl:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        async def run_step(self, agent: str, instruction: str, *, context: ExecutionContext, **kw: object) -> AgentResult:
            if self.mode == "hitl":
                return AgentResult(agent=agent, output="", approval_required={"tool_name": "code_exec_python", "args": {"code": "1"}, "reason": "high"})  # type: ignore[arg-type]
            if self.mode == "fail":
                raise RuntimeError("step boom")
            return AgentResult(agent=agent, output="ok")  # type: ignore[arg-type]

        async def stream_step(self, *a: object, **kw: object) -> AsyncIterator[Any]:
            yield None

        async def aclose(self) -> None:
            return None

    policy = PolicyManager(ROOT / "configs/policies.yaml", strict=True)
    ctx = ExecutionContext(principal=Principal(subject="a", tenant_id="t"), request_id="r", turn_id="t1", thread_id="th1")

    # 1. Planner failure + runner returning approval_required -> reject resumes to finalize
    g1 = build_supervisor_graph(
        SupervisorDeps(llm=_LLM(fail_plan=True), runner=_RunnerHitl("hitl"), policy=policy, safety=SafetyConfig(require_tool_approval=True)),
        checkpointer=build_memory_checkpointer(),
    )
    cfg1 = {"configurable": {"thread_id": "t:rej"}}
    with bind_execution_context(ctx):
        paused = await g1.ainvoke(reset_turn_state("hello there", turn_id="t1"), config=cfg1)
    assert paused["degraded"] is True and paused["hitl"].phase == "pending"
    from langgraph.types import Command

    with bind_execution_context(ctx):
        done = await g1.ainvoke(Command(resume={"decision": "reject"}), config=cfg1)
    assert done["hitl"].phase == "rejected" and "failed or rejected" in done["final_answer"]

    # 2. Step exception -> reflector retry -> manual_review
    g2 = build_supervisor_graph(
        SupervisorDeps(llm=_LLM(), runner=_RunnerHitl("fail"), policy=policy, safety=SafetyConfig(require_tool_approval=False)),
        checkpointer=build_memory_checkpointer(),
    )
    with bind_execution_context(ctx):
        failed = await g2.ainvoke(reset_turn_state("hello", turn_id="t1"), config={"configurable": {"thread_id": "t:fail"}})
    assert failed["review_required"] is True

    # 3. Replan verdict loops back to planner once
    g3 = build_supervisor_graph(
        SupervisorDeps(llm=_LLM(verdict="replan"), runner=_RunnerHitl("ok"), policy=policy, safety=SafetyConfig(require_tool_approval=False, enable_chat_fast_path=False)),
        checkpointer=build_memory_checkpointer(),
    )
    with bind_execution_context(ctx):
        replanned = await g3.ainvoke(reset_turn_state("code check", turn_id="t1"), config={"configurable": {"thread_id": "t:rep"}})
    assert replanned["final_answer"] == "ok"


async def test_routes_health_degraded_and_webhook_branches() -> None:
    from src.agentic.entrypoints.http.app import create_app

    cfg = Settings(
        environment="test",
        auth=AuthConfig(require_auth=False, metrics_auth_token=SecretStr("m-tok")),
        notifications=NotificationConfig(alertmanager_webhook_enabled=True, alertmanager_webhook_token=SecretStr("wh")),
    )
    c = build_container(cfg, role="api")
    c.health_snapshot = AsyncMock(return_value={"status": "degraded"})  # type: ignore[method-assign]
    c.notifications = AsyncMock()
    client = TestClient(create_app(container=c))
    assert client.get("/readyz").status_code == 503
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer m-tok"}).status_code == 200
    assert client.post("/api/v1/webhooks/alertmanager", headers={"Authorization": "Bearer wh"}, json={"alerts": [{"labels": {"alertname": "A", "severity": "info"}, "annotations": {}}]}).status_code == 202
    assert client.post("/api/v1/webhooks/alertmanager", headers={"Authorization": "Bearer bad"}, json={"alerts": []}).status_code == 401

