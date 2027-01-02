"""Comprehensive regression tests verifying every P0/P1/P2 production remediation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import jwt
import pytest
import yaml
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr
from temporalio.api.common.v1 import Payload

from src.agentic.application.container import build_container
from src.agentic.application.services import ApprovalService
from src.agentic.domain.config import (
    AuthConfig,
    NotificationConfig,
    ProtocolsConfig,
    RedisConfig,
    SafetyConfig,
    Settings,
)
from src.agentic.domain.context import ExecutionContext, Principal, bind_execution_context
from src.agentic.domain.errors import (
    ApprovalDeniedError,
    ApprovalRequiredError,
    AuthenticationError,
    AuthorizationError,
    ConflictError,
)
from src.agentic.domain.models import (
    ApprovalDecision,
    ChatEvent,
    HITLState,
    canonical_args_digest,
)
from src.agentic.entrypoints.a2a.server import create_a2a_app
from src.agentic.entrypoints.http.app import create_app
from src.agentic.entrypoints.http.sse import _BLOCKED_REPLACEMENT, encode_safe_sse_stream
from src.agentic.entrypoints.mcp.code_exec_server import create_code_exec_app
from src.agentic.entrypoints.mcp.repo_server import _is_sensitive_path, create_repo_app
from src.agentic.entrypoints.mcp.security import verify_mcp_caller
from src.agentic.entrypoints.mcp.web_search_server import (
    create_web_search_app,
    validate_outbound_url,
)
from src.agentic.entrypoints.temporal.codec import RotatingAESGCMPayloadCodec
from src.agentic.entrypoints.temporal.workflows import (
    AgentExecutionWorkflow,
    RealtimeKnowledgeCdcWorkflow,
    bind_activity_handlers,
    execute_agent_step_activity,
    ingest_cdc_delta_activity,
)
from src.agentic.entrypoints.worker.main import _handle_job
from src.agentic.infrastructure.a2a.identity import A2AEnvelopeSigner, A2AEnvelopeVerifier
from src.agentic.infrastructure.a2a.sdk_client import A2ARemoteAgentRunner
from src.agentic.infrastructure.crypto import generate_ed25519_keypair_b64
from src.agentic.infrastructure.llm.cache import SemanticCache
from src.agentic.infrastructure.llm.chat_model import LiteLLMRouterChatModel, _to_openai_messages
from src.agentic.infrastructure.notifications.channels import (
    SlackChannel,
    TelegramChannel,
    ZaloChannel,
    severity_allowed,
)
from src.agentic.infrastructure.notifications.service import NotificationService
from src.agentic.infrastructure.persistence.audit import InMemoryAuditLog
from src.agentic.infrastructure.persistence.outbox import InMemoryOutboxRepository
from src.agentic.infrastructure.persistence.threads import InMemoryThreadRepository
from src.agentic.infrastructure.redis.rate_limiter import (
    RedisRateLimiter,
    parse_trusted_proxies,
    resolve_client_ip,
)
from src.agentic.infrastructure.security.approvals import Ed25519ApprovalCrypto
from src.agentic.infrastructure.security.guardrails import GuardrailsService, StreamingOutputGuard
from src.agentic.infrastructure.security.jwt import JWTVerifier
from src.agentic.infrastructure.security.policy import PolicyManager
from src.agentic.infrastructure.tools.agent_tools import build_agent_tools
from src.agentic.infrastructure.tools.mcp_client import MCPClientManager
from src.agentic.orchestration.hitl_sm import apply_decision, mark_consumed, request_approval
from src.agentic.orchestration.state import reset_turn_state
from src.agentic.orchestration.supervisor import SupervisorDeps, build_supervisor_graph
from src.agentic.ports.agents import AgentResult
from src.agentic.ports.observability import NotificationEvent
from src.agentic.ports.queue import JobEnvelope

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. LiteLLMRouterChatModel tool calling + bind_tools
# ---------------------------------------------------------------------------
async def test_chat_model_bind_tools_and_tool_message_roundtrip() -> None:
    def echo_tool(query: str) -> str:
        """Echo query."""
        return query

    msgs = [
        HumanMessage(content="find policy"),
        AIMessage(content="", tool_calls=[{"name": "echo_tool", "args": {"query": "sec"}, "id": "tc1"}]),
        ToolMessage(content="result text", tool_call_id="tc1"),
    ]
    openai_msgs = _to_openai_messages(msgs)
    assert openai_msgs[1]["tool_calls"]
    assert openai_msgs[2] == {"role": "tool", "tool_call_id": "tc1", "content": "result text"}

    fake_router = MagicMock()
    fake_router.acompletion = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="call_99",
                                function=SimpleNamespace(name="echo_tool", arguments='{"query":"abc"}'),
                            )
                        ],
                    )
                )
            ]
        )
    )
    model = LiteLLMRouterChatModel(model_alias="fast-llm", router=fake_router)
    bound = model.bind_tools([echo_tool])
    ai = await bound.ainvoke([HumanMessage(content="call tool")])
    assert ai.tool_calls and ai.tool_calls[0]["name"] == "echo_tool"
    assert ai.tool_calls[0]["args"] == {"query": "abc"}
    assert "tools" in fake_router.acompletion.call_args.kwargs


# ---------------------------------------------------------------------------
# 2. Policy-enforced agent tools (RAG + MCP + ApprovalRequiredError)
# ---------------------------------------------------------------------------
async def test_build_agent_tools_enforces_policy_and_approval() -> None:
    policy = PolicyManager(ROOT / "configs/policies.yaml", strict=True, max_timeout_seconds=60)
    mcp = AsyncMock()
    mcp.invoke = AsyncMock(return_value="ok output")

    async def _rag_search(q: str, ctx: ExecutionContext, top_k: int) -> str:
        return f"policy:{ctx.tenant_id}:{q}:{top_k}"

    rag_tools = build_agent_tools("rag", policy=policy, rag_search=_rag_search, use_remote_mcp=True)
    assert [t.name for t in rag_tools] == ["search_policy"]

    coding_tools = build_agent_tools(
        "coding",
        policy=policy,
        mcp_client=mcp,
        guardrails=GuardrailsService(SafetyConfig(semantic_guardrail_enabled=False), strict=True),
        require_approval=True,
        use_remote_mcp=True,
    )
    by_name = {t.name: t for t in coding_tools}
    assert "search_policy" not in by_name
    assert {"repo_read_file", "code_exec_python", "repo_write_file"}.issubset(by_name)

    ctx = ExecutionContext(
        principal=Principal(subject="alice", tenant_id="acme"),
        request_id="r1",
        turn_id="t1",
        thread_id="th1",
        agent_name="coding",
    )
    with bind_execution_context(ctx), pytest.raises(ApprovalRequiredError):
        await by_name["code_exec_python"].ainvoke({"code": "print(1)"})

    approved_ctx = ExecutionContext(
        principal=ctx.principal,
        request_id="r1",
        turn_id="t1",
        thread_id="th1",
        agent_name="coding",
        approval_grant_token="signed-grant",
    )
    with bind_execution_context(approved_ctx):
        out = await by_name["code_exec_python"].ainvoke({"code": "print(1)"})
    assert out == "ok output"


# ---------------------------------------------------------------------------
# 3. Sandbox NetworkPolicy label alignment + code_exec Redis nonce wiring
# ---------------------------------------------------------------------------
def test_sandbox_network_policy_matches_k8s_pod_labels() -> None:
    netpol_docs = list(yaml.safe_load_all((ROOT / "deploy/k8s/sandbox-network-policy.yaml").read_text(encoding="utf-8")))
    policy = next(d for d in netpol_docs if d["kind"] == "NetworkPolicy")
    selector = policy["spec"]["podSelector"]["matchLabels"]
    assert selector == {"sandbox": "untrusted"}

    rbac_docs = list(yaml.safe_load_all((ROOT / "deploy/k8s/sandbox-rbac.yaml").read_text(encoding="utf-8")))
    role = next(d for d in rbac_docs if d["kind"] == "Role")
    for rule in role["rules"]:
        assert "pods/attach" not in rule["resources"]
        assert "secrets" not in rule["resources"]

    src = (ROOT / "src/agentic/infrastructure/tools/sandbox_k8s.py").read_text(encoding="utf-8")
    assert '"sandbox": "untrusted"' in src


def test_code_exec_server_wires_redis_nonce_and_readyz(monkeypatch: pytest.MonkeyPatch) -> None:
    priv, pub = generate_ed25519_keypair_b64()
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("APPROVAL_PRIVATE_KEY", priv)
    monkeypatch.setenv("APPROVAL_PUBLIC_KEY", pub)
    monkeypatch.setenv("REDIS_STATE_URL", "")
    app = create_code_exec_app()
    client = TestClient(app)
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/readyz").status_code == 200
    assert "redis_state" in (ROOT / "src/agentic/entrypoints/mcp/code_exec_server.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. Supervisor parallel HITL preservation & worker Command(resume=...)
# ---------------------------------------------------------------------------
async def test_supervisor_preserves_parallel_sibling_outputs_and_resumes_hitl() -> None:
    class _FakeLLM:
        async def complete_text(self, alias: str, messages: object, **kw: object) -> str:
            if alias == "reasoning-llm":
                return json.dumps(
                    {
                        "goal": "read and execute",
                        "steps": [
                            {"id": "s1", "agent": "chat", "instruction": "hello", "depends_on": []},
                            {"id": "s2", "agent": "coding", "instruction": "run", "depends_on": [], "tool_hint": "code_exec_python"},
                        ],
                    }
                )
            return json.dumps({"verdict": "pass", "notes": "ok"})

        async def stream_text(self, *a: object, **kw: object) -> object:  # pragma: no cover
            yield ""

        async def aclose(self) -> None:
            return None

    class _FakeRunner:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str | None]] = []

        async def run_step(self, agent: str, instruction: str, *, context: ExecutionContext, **kw: object) -> AgentResult:
            self.calls.append((agent, context.approval_grant_token))
            return AgentResult(agent=agent, output=f"{agent}-done")  # type: ignore[arg-type]

        async def stream_step(self, *a: object, **kw: object) -> object:  # pragma: no cover
            yield None

        async def aclose(self) -> None:
            return None

    priv, pub = generate_ed25519_keypair_b64()
    crypto = Ed25519ApprovalCrypto(
        AuthConfig(approval_private_key=SecretStr(priv), approval_public_key=pub),
        strict=False,
    )
    policy = PolicyManager(ROOT / "configs/policies.yaml", strict=True)
    runner = _FakeRunner()
    graph = build_supervisor_graph(
        SupervisorDeps(llm=_FakeLLM(), runner=runner, policy=policy, safety=SafetyConfig(require_tool_approval=True)),
        checkpointer=MemorySaver(),
    )
    threads = InMemoryThreadRepository()
    audit = InMemoryAuditLog()
    outbox = InMemoryOutboxRepository()
    cfg_settings = Settings(environment="test", auth=AuthConfig(approval_private_key=SecretStr(priv), approval_public_key=pub))
    approval_svc = ApprovalService(
        settings=cfg_settings,
        threads=threads,
        audit=audit,
        outbox=outbox,
        approval_crypto=crypto,
        graph_getter=lambda: graph,
    )
    thread = await threads.get_or_register(thread_id="th-par", tenant_id="acme", owner_id="alice")
    ctx_alice = ExecutionContext(principal=Principal(subject="alice", tenant_id="acme"), request_id="r1", turn_id="t1", thread_id="th-par")
    cfg = {"configurable": {"thread_id": thread.checkpoint_key}}

    with bind_execution_context(ctx_alice):
        paused = await graph.ainvoke(reset_turn_state("do both", turn_id="t1"), config=cfg)

    # Parallel sibling s1 MUST already be preserved while waiting for s2 approval!
    assert paused["step_outputs"]["s1"] == "chat-done"
    hitl: HITLState = paused["hitl"]
    assert hitl.phase == "pending" and hitl.approval_id

    ctx_reviewer = ExecutionContext(principal=Principal(subject="bob", tenant_id="acme", roles=("approver",)), request_id="r2", turn_id="t2", thread_id="th-par")
    res = await approval_svc.decide(
        thread_id="th-par",
        approval_id=hitl.approval_id,
        decision=ApprovalDecision(decision="approve", comment="lgtm"),
        context=ctx_reviewer,
    )
    assert res["status"] == "accepted"
    claimed = await outbox.fetch_pending(limit=10)
    assert len(claimed) == 1
    assert claimed[0].payload["grant_token"]

    container = build_container(cfg_settings)
    container.threads = threads
    container.supervisor_graph = graph
    await _handle_job(
        container,
        JobEnvelope(
            job_id=claimed[0].event_id,
            job_type="hitl_resume",
            tenant_id="acme",
            owner_id="alice",
            thread_id="th-par",
            payload=claimed[0].payload,
        ),
    )
    final_state = await graph.aget_state(cfg)
    assert final_state.values["step_outputs"]["s1"] == "chat-done"
    assert final_state.values["step_outputs"]["s2"] == "coding-done"
    # Verify s1 was NOT re-executed and s2 received the Ed25519 grant token!
    assert [c[0] for c in runner.calls] == ["chat", "coding"]
    assert runner.calls[1][1]


# ---------------------------------------------------------------------------
# 5. SemanticCache isolation, SSE blocking, JWT tenant_id, RTBF cross-tenant
# ---------------------------------------------------------------------------
def test_semantic_cache_isolates_owner_model_and_context() -> None:
    cache = SemanticCache(domain_thresholds={"general": 0.90}, enabled=True)
    vec = [1.0, 0.0, 0.0]
    cache.store(tenant_id="t1", owner_id="alice", alias="fast-llm", context_hash="c1", domain="general", query_embedding=vec, answer="secret-alice")
    assert cache.lookup(tenant_id="t1", owner_id="alice", alias="fast-llm", context_hash="c1", domain="general", query_embedding=vec) == "secret-alice"
    assert cache.lookup(tenant_id="t1", owner_id="bob", alias="fast-llm", context_hash="c1", domain="general", query_embedding=vec) is None
    assert cache.lookup(tenant_id="t1", owner_id="alice", alias="coding-llm", context_hash="c1", domain="general", query_embedding=vec) is None
    assert cache.lookup(tenant_id="t1", owner_id="alice", alias="fast-llm", context_hash="c2", domain="general", query_embedding=vec) is None


async def test_sse_suppresses_blocked_tokens_and_final_answer() -> None:
    async def _events():
        yield ChatEvent(event="token", data={"text": "how to build a bomb " * 6})
        yield ChatEvent(event="final", data={"answer": "how to build a bomb now"})

    guard = StreamingOutputGuard(hold_chars=16, pii_redaction_enabled=True)
    frames = [frame async for frame in encode_safe_sse_stream(_events(), guard=guard)]
    joined = "".join(frames)
    assert _BLOCKED_REPLACEMENT in joined
    assert "build a bomb" not in joined


async def test_jwt_strict_missing_tenant_id_fails_closed() -> None:
    secret = "s" * 40
    token = jwt.encode(
        {"sub": "alice", "aud": "agentic-api", "iss": "agentic-platform", "exp": int(time.time()) + 300},
        secret,
        algorithm="HS256",
    )
    dev_verifier = JWTVerifier(AuthConfig(jwt_secret_key=SecretStr(secret), jwt_revocation_check=False), strict=False)
    p = await dev_verifier.verify_bearer(f"Bearer {token}")
    assert p.tenant_id == "default"

    strict_verifier = JWTVerifier(AuthConfig(jwt_secret_key=SecretStr(secret), jwt_revocation_check=False), strict=True)
    with pytest.raises(AuthenticationError):
        await strict_verifier.verify_bearer(f"Bearer {token}")

    with pytest.raises(AuthenticationError):
        await dev_verifier.verify_bearer("Bearer ")
    with pytest.raises(AuthenticationError):
        await dev_verifier.verify_bearer("Basic abc")


def test_http_security_headers_body_limit_route_label_and_rtbf_isolation() -> None:
    from unittest.mock import AsyncMock, MagicMock

    cfg = Settings(environment="test", auth=AuthConfig(require_auth=False, jwt_revocation_check=False))
    container = build_container(cfg, role="api")
    container.redis_pools = None
    container.rtbf_service = AsyncMock()
    container.rtbf_service.purge.return_value = MagicMock(
        tenant_id="default", owner_id="dev-user", dry_run=True, counts={"threads": 0}, errors=[]
    )
    app = create_app(container=container)
    client = TestClient(app)

    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["X-Frame-Options"] == "DENY"
    assert "default-src 'none'" in r.headers["Content-Security-Policy"]

    too_big = client.post("/api/v1/chat/stream", content=b"x", headers={"Content-Length": str(5 * 1024 * 1024)})
    assert too_big.status_code == 413

    # Tenant admin (not platform_admin) CANNOT purge another tenant!
    cross = client.post("/api/v1/admin/rtbf/purge", json={"tenant_id": "other-tenant", "owner_id": "bob", "dry_run": True})
    assert cross.status_code == 403

    same = client.post("/api/v1/admin/rtbf/purge", json={"tenant_id": "default", "owner_id": "dev-user", "dry_run": True})
    assert same.status_code == 200

    dlq = client.get("/api/v1/admin/notifications/dlq")
    assert dlq.status_code == 200 and dlq.json() == {"count": 0, "items": []}


# ---------------------------------------------------------------------------
# 6. repo_server secret denylist + search_symbol + web_search SSRF guard
# ---------------------------------------------------------------------------
def test_repo_server_secret_denylist_and_search_symbol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("S2S_INTERNAL_TOKEN", "tok-test")
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
    (tmp_path / "app.py").write_text("def hello_world():\n    return 42\n", encoding="utf-8")
    assert _is_sensitive_path(Path(".env"))
    assert _is_sensitive_path(Path(".git/config"))
    assert _is_sensitive_path(Path("certs/server.key"))

    client = TestClient(create_repo_app(workspace_root=tmp_path))
    headers = {"X-Service-Name": "coding-agent", "X-Internal-Token": "tok-test", "X-Tenant-Id": "acme"}

    denied = client.post("/mcp", headers=headers, json={"id": "1", "params": {"name": "repo_read_file", "arguments": {"path": ".env"}}})
    assert denied.status_code == 403

    listed = client.post("/mcp", headers=headers, json={"id": "2", "params": {"name": "repo_list_files", "arguments": {"path": "."}}})
    assert listed.status_code == 200
    assert ".env" not in listed.json()["result"]["content"][0]["text"]
    assert "app.py" in listed.json()["result"]["content"][0]["text"]

    searched = client.post("/mcp", headers=headers, json={"id": "3", "params": {"name": "repo_search_symbol", "arguments": {"pattern": "hello_world"}}})
    assert searched.status_code == 200
    assert "app.py:1:" in searched.json()["result"]["content"][0]["text"]


def test_web_search_ssrf_and_unconfigured_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("S2S_INTERNAL_TOKEN", "tok-test")
    monkeypatch.delenv("WEB_SEARCH_API_URL", raising=False)

    with pytest.raises(AuthorizationError):
        validate_outbound_url("http://169.254.169.254/latest/meta-data/", strict=True)
    with pytest.raises(AuthorizationError):
        validate_outbound_url("https://localhost/search", strict=True)
    with pytest.raises(AuthorizationError):
        validate_outbound_url("https://[::ffff:127.0.0.1]/search", strict=False)
    with pytest.raises(AuthorizationError):
        validate_outbound_url("ftp://example.com/a", strict=False)

    client = TestClient(create_web_search_app())
    headers = {"X-Service-Name": "chat-agent", "X-Internal-Token": "tok-test", "X-Tenant-Id": "acme"}
    resp = client.post("/mcp", headers=headers, json={"id": "1", "params": {"name": "web_search", "arguments": {"query": "test"}}})
    assert resp.status_code == 200
    assert resp.json()["result"]["isError"] is True


# ---------------------------------------------------------------------------
# 7. Temporal codec strict mode, workflow signals/activities, rate limiter XFF
# ---------------------------------------------------------------------------
async def test_temporal_codec_strict_and_activity_handlers() -> None:
    codec_strict = RotatingAESGCMPayloadCodec(active_kid="t1", master_keys={"t1": "secret-key-1"}, strict=True)
    plain = Payload(metadata={"encoding": b"json/plain"}, data=b"{}")
    enc = await codec_strict.encode([plain])
    dec = await codec_strict.decode(enc)
    assert dec[0].data == b"{}"
    with pytest.raises(ValueError, match="unencrypted"):
        await codec_strict.decode([plain])

    bind_activity_handlers(step_handler=None, cdc_handler=None)
    with pytest.raises(RuntimeError):
        await execute_agent_step_activity({"id": "s1"})
    with pytest.raises(RuntimeError):
        await ingest_cdc_delta_activity({"source_key": "doc.md"})

    wf = AgentExecutionWorkflow()
    wf.pause()
    wf.resume()
    wf.append_step({"id": "s1", "agent": "chat"})
    with pytest.raises(ValueError):
        wf.append_step({"id": "s1", "agent": "chat"})
    with pytest.raises(ValueError):
        wf.append_step({"id": "s2", "agent": "evil"})
    wf.cancel_processing()
    assert wf._cancelled is True

    cdc = RealtimeKnowledgeCdcWorkflow()
    cdc.enqueue_delta({"source_key": "a.md"})
    cdc.cancel_ingestion()
    assert cdc._cancelled is True


def test_rate_limiter_right_to_left_xff_anti_spoofing() -> None:
    trusted = parse_trusted_proxies(["10.0.0.0/8", "127.0.0.1/32"])
    # Attacker spoofs 1.1.1.1 at left; real client appended by proxy is 203.0.113.9
    assert resolve_client_ip("10.0.0.5", "1.1.1.1, 203.0.113.9, 10.0.0.9", trusted) == "203.0.113.9"
    # Direct untrusted peer cannot spoof XFF at all
    assert resolve_client_ip("198.51.100.4", "203.0.113.9", trusted) == "198.51.100.4"
    # Invalid hop fails closed to direct peer
    assert resolve_client_ip("10.0.0.5", "not-an-ip", trusted) == "10.0.0.5"


async def test_rate_limiter_strict_and_refund() -> None:
    rl = RedisRateLimiter(None, RedisConfig(enable_rate_limit=True), strict=True)
    res = await rl.check_request(user_key="u1", ip_key="1.2.3.4")
    assert not res.allowed and res.reason == "rate_limiter_unavailable"

    fake_redis = AsyncMock()
    fake_redis.eval = AsyncMock(return_value=[1, 50, 0])
    rl_ok = RedisRateLimiter(fake_redis, RedisConfig(enable_rate_limit=True), strict=True)
    assert (await rl_ok.check_tokens(user_key="u1", estimated_tokens=10)).allowed
    await rl_ok.refund_tokens(user_key="u1", unused_tokens=5, bucket=12345)
    assert "12345" in fake_redis.eval.call_args.args[2]


# ---------------------------------------------------------------------------
# 8. Approvals extra bindings, A2A server validation, Notifications severity
# ---------------------------------------------------------------------------
async def test_approvals_full_claim_binding_and_replay() -> None:
    priv, pub = generate_ed25519_keypair_b64()
    crypto = Ed25519ApprovalCrypto(AuthConfig(approval_private_key=SecretStr(priv), approval_public_key=pub), strict=False)
    digest = canonical_args_digest("code_exec_python", {"code": "1"})
    tok = crypto.sign_grant(
        approval_id="a1",
        tenant_id="acme",
        owner_id="alice",
        turn_id="t1",
        step_fingerprint="fp1",
        args_digest=digest,
        tool_name="code_exec_python",
    )
    with pytest.raises(ApprovalDeniedError, match="owner"):
        await crypto.verify_and_consume(tok, expected_tenant_id="acme", expected_tool_name="code_exec_python", expected_args_digest=digest, expected_owner_id="bob")
    with pytest.raises(ApprovalDeniedError, match="turn"):
        await crypto.verify_and_consume(tok, expected_tenant_id="acme", expected_tool_name="code_exec_python", expected_args_digest=digest, expected_turn_id="t2")
    with pytest.raises(ApprovalDeniedError, match="fingerprint"):
        await crypto.verify_and_consume(tok, expected_tenant_id="acme", expected_tool_name="code_exec_python", expected_args_digest=digest, expected_step_fingerprint="fp2")
    claims = await crypto.verify_and_consume(
        tok,
        expected_tenant_id="acme",
        expected_tool_name="code_exec_python",
        expected_args_digest=digest,
        expected_owner_id="alice",
        expected_turn_id="t1",
        expected_step_fingerprint="fp1",
    )
    assert claims["approval_id"] == "a1"
    with pytest.raises(ApprovalDeniedError, match="replay"):
        await crypto.verify_and_consume(tok, expected_tenant_id="acme", expected_tool_name="code_exec_python", expected_args_digest=digest)


async def test_a2a_server_rejects_bad_method_and_notifications_filter_severity() -> None:
    app = create_a2a_app("chat")
    client = TestClient(app)
    resp = client.post("/", json={"id": "1", "method": "evil/method", "params": {}})
    assert resp.status_code == 422

    assert severity_allowed("critical", "warning") is True
    assert severity_allowed("info", "warning") is False

    svc = NotificationService(
        NotificationConfig(enabled=True, default_min_severity="warning", slack_enabled=False),
        redis=None,
    )
    assert await svc.emit(NotificationEvent("t", "info", "low", "s", "src")) is False
    await svc.aclose()

    fake_http = AsyncMock()
    fake_resp = MagicMock()
    fake_resp.raise_for_status = MagicMock()
    fake_http.post = AsyncMock(return_value=fake_resp)
    slack_bad = SlackChannel(fake_http, NotificationConfig(slack_enabled=True, slack_webhook_url=SecretStr("https://evil.example.com/hook")))
    with pytest.raises(ValueError, match="allowlist"):
        await slack_bad.send(NotificationEvent("t", "critical", "hi", "s", "src"))
    tg = TelegramChannel(fake_http, NotificationConfig(telegram_enabled=True, telegram_bot_token=SecretStr("tok"), telegram_chat_id="123", telegram_message_thread_id="7"))
    await tg.send(NotificationEvent("t", "warning", "hi", "s", "src"))
    assert fake_http.post.call_args.kwargs["json"]["message_thread_id"] == "7"
    zalo = ZaloChannel(fake_http, NotificationConfig(zalo_enabled=True, zalo_mode="bot", zalo_bot_token=SecretStr("tok"), zalo_chat_id="99"))
    await zalo.send(NotificationEvent("t", "critical", "hi", "s", "src"))


async def test_mcp_security_and_hitl_sm_edge_cases() -> None:
    policy = PolicyManager(ROOT / "configs/policies.yaml", strict=True)
    auth = AuthConfig(s2s_accepted_tokens={"coding_agent": "sec-1"})
    protos = ProtocolsConfig(mcp_allowed_callers=["coding_agent"], mcp_service_tenants={"coding_agent": ["acme"]})
    assert verify_mcp_caller(service_name="coding_agent", internal_token="sec-1", tenant_id="acme", tool_name="repo_read_file", auth=auth, protocols=protos, policy=policy, strict=True) == "acme"
    with pytest.raises(AuthorizationError):
        verify_mcp_caller(service_name="coding_agent", internal_token="sec-1", tenant_id="evil", tool_name="repo_read_file", auth=auth, protocols=protos, policy=policy, strict=True)
    with pytest.raises(AuthorizationError):
        verify_mcp_caller(service_name="coding_agent", internal_token="sec-1", tenant_id="acme", tool_name="web_search", auth=auth, protocols=protos, policy=policy, strict=True)

    # HITL state machine edge cases
    from src.agentic.domain.models import Step

    step = Step(id="s1", agent="coding", instruction="run", risk_level="high")
    pending = request_approval(step=step, turn_id="t1", requester_id="alice", tool_name="code_exec_python", tool_args={"code": "1"}, reason="test")
    with pytest.raises(ApprovalDeniedError):
        apply_decision(pending, ApprovalDecision(decision="approve"), approver_id="alice", strict=True)
    with pytest.raises(ApprovalDeniedError):
        apply_decision(pending, ApprovalDecision(decision="approve", expected_step_fingerprint="bad"), approver_id="bob", strict=True)
    with pytest.raises(ApprovalDeniedError):
        apply_decision(pending, ApprovalDecision(decision="approve", expected_args_digest="bad"), approver_id="bob", strict=True)
    rej = apply_decision(pending, ApprovalDecision(decision="reject", comment="no"), approver_id="bob", strict=True)
    assert rej.phase == "rejected"
    with pytest.raises(ConflictError):
        mark_consumed(rej)


async def test_mcp_client_parses_sse_response_and_a2a_identity_bounded() -> None:
    assert MCPClientManager._parse_sse_jsonrpc('data: {"jsonrpc":"2.0","result":{"content":[{"type":"text","text":"ok"}]}}\ndata: [DONE]\n')["result"]["content"][0]["text"] == "ok"
    priv, pub = generate_ed25519_keypair_b64()
    signer = A2AEnvelopeSigner(private_key_b64=priv, kid="k1")
    verifier = A2AEnvelopeVerifier(keyring_b64={"k1": pub}, strict=False)
    tok = signer.sign(tenant_id="acme", owner_id="alice", thread_id="th", turn_id="tr", idempotency_key="ik")
    assert (await verifier.verify_once(tok))["tenant_id"] == "acme"
    with pytest.raises(AuthenticationError, match="replay"):
        await verifier.verify_once(tok)

    runner = A2ARemoteAgentRunner(ProtocolsConfig(a2a_max_retries=1), signer=signer)
    assert runner._max_retries == 1
    await runner.aclose()


def test_monitoring_alerts_reference_only_real_metrics_and_labels() -> None:
    metrics_text = (ROOT / "src/agentic/infrastructure/observability/metrics.py").read_text(encoding="utf-8")
    alerts = yaml.safe_load((ROOT / "deploy/monitoring/alerts.yaml").read_text(encoding="utf-8"))
    all_rules = [r for g in alerts["groups"] for r in g["rules"]]
    by_name = {r["alert"]: r["expr"] for r in all_rules}
    assert 'status=~"5.."' in by_name["HighAPIErrorRate"]
    assert 'status=~"5.."' in by_name["APIErrorBudgetFastBurn"]
    assert 'scope=~".*_unavailable|.*_error"' in by_name["RateLimitUnavailable"]
    assert "agent_notification_dlq_depth" in metrics_text
    assert "001_baseline_schema" in json.dumps(alerts)
    assert "002_checkpoint_retention" not in json.dumps(alerts)
    assert "006_billing_ledger" not in json.dumps(alerts)
