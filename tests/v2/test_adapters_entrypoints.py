"""Hermetic unit tests for supervisor, runtime, container, and all entrypoints."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.agentic.application.container import build_container
from src.agentic.application.runtime import (
    run_outbox_relay,
    run_retention_loop,
    serve_worker_health,
)
from src.agentic.domain.config import (
    LLMConfig,
    NotificationConfig,
    ObservabilityConfig,
    SafetyConfig,
    Settings,
)
from src.agentic.domain.context import ExecutionContext, Principal, bind_execution_context
from src.agentic.domain.models import ApprovalDecision, HITLState, Plan, Step
from src.agentic.entrypoints import launcher
from src.agentic.entrypoints.a2a.server import create_a2a_app
from src.agentic.entrypoints.cli import main as cli_main
from src.agentic.entrypoints.http.app import create_app
from src.agentic.entrypoints.mcp.code_exec_server import create_code_exec_app
from src.agentic.entrypoints.mcp.repo_server import create_repo_app
from src.agentic.entrypoints.mcp.web_search_server import create_web_search_app
from src.agentic.entrypoints.temporal import worker as temporal_worker
from src.agentic.entrypoints.temporal.workflows import (
    AgentExecutionWorkflow,
    RealtimeKnowledgeCdcWorkflow,
)
from src.agentic.entrypoints.worker import main as worker_main
from src.agentic.infrastructure.a2a.cards import build_agent_card
from src.agentic.infrastructure.security.policy import PolicyManager
from src.agentic.orchestration.supervisor import (
    SupervisorDeps,
    _heuristic_plan,
    build_supervisor_graph,
)
from src.agentic.ports.agents import AgentChunk, AgentResult
from src.agentic.ports.storage import OutboxEvent

ROOT = Path(__file__).resolve().parents[2]


def _ctx() -> ExecutionContext:
    return ExecutionContext(
        principal=Principal(subject="admin-1", tenant_id="t1", roles=("admin", "approver")),
        request_id="req-1",
        turn_id="turn-1",
        thread_id="th-1",
    )


# ---------------------------------------------------------------------------
# Supervisor orchestration branches
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_supervisor_heuristic_and_branches() -> None:
    assert _heuristic_plan("chính sách bảo mật").steps[0].agent == "rag"
    assert _heuristic_plan("run script test.py").steps[0].tool_hint == "code_exec_python"
    assert _heuristic_plan("write file foo.py").steps[0].tool_hint == "repo_write_file"
    assert _heuristic_plan("refactor function").steps[0].tool_hint == "repo_read_file"
    assert _heuristic_plan("hello world").steps[0].agent == "chat"

    policy = PolicyManager(ROOT / "config" / "policies.yaml", strict=False)
    llm = AsyncMock()
    llm.complete_text.side_effect = [
        "not-json",  # triggers degraded fallback in planner
        json.dumps({"verdict": "manual_review", "notes": "check"}),
    ]
    runner = AsyncMock()
    runner.run_step.return_value = AgentResult(
        agent="rag", output="Uncited policy answer", tool_outputs=["raw doc"], completed_tool_calls=[]
    )
    graph = build_supervisor_graph(
        SupervisorDeps(
            llm=llm,
            runner=runner,
            policy=policy,
            safety=SafetyConfig(fast_heuristic_planner=False, enable_chat_fast_path=False),
        )
    )
    with bind_execution_context(_ctx()):
        out = await graph.ainvoke({"user_query": "policy leave?", "turn_id": "turn-1"})
    assert out["degraded"] is True
    assert out["review_required"] is True
    assert "Refusing to publish uncited" in out["final_answer"]

    # Reflector failure preserves degraded=True and retry path handles step failure
    runner_fail = AsyncMock()
    runner_fail.run_step.side_effect = RuntimeError("agent boom")
    graph_fail = build_supervisor_graph(
        SupervisorDeps(
            llm=llm,
            runner=runner_fail,
            policy=policy,
            safety=SafetyConfig(fast_heuristic_planner=True, enable_chat_fast_path=False),
        )
    )
    with bind_execution_context(_ctx()):
        out_f = await graph_fail.ainvoke({"user_query": "hello", "turn_id": "turn-2"})
    assert "failed or rejected" in out_f["final_answer"]


# ---------------------------------------------------------------------------
# Runtime helpers & AppContainer lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_runtime_helpers_and_container(tmp_path: Path) -> None:
    container = build_container(
        Settings(
            environment="development",
            data_root=tmp_path,
            llm=LLMConfig(enable_prompt_cache=False),
            obs=ObservabilityConfig(enable_tracing=False),
        ),
        role="api",
    )
    # Retention loop stops immediately when stop_event is set
    stop = asyncio.Event()
    stop.set()
    await run_retention_loop(container, stop)

    # Outbox relay publishes pending event & marks failure on error
    stop2 = asyncio.Event()
    fake_container = MagicMock()
    fake_container.job_queue = AsyncMock()
    fake_container.job_queue.enqueue.side_effect = ["1-0", RuntimeError("queue down")]
    fake_container.outbox = AsyncMock()
    fake_container.outbox.fetch_pending.side_effect = [
        [
            OutboxEvent("e1", "chat", {"tenant_id": "t1", "owner_id": "u1"}, 0),
            OutboxEvent("e2", "chat", {"tenant_id": "t1", "owner_id": "u1"}, 0),
        ],
    ]

    async def _stop_soon() -> None:
        await asyncio.sleep(0.05)
        stop2.set()

    stopper = asyncio.create_task(_stop_soon())
    await run_outbox_relay(fake_container, stop2)
    await stopper
    fake_container.outbox.mark_published.assert_awaited_once_with("e1")
    fake_container.outbox.mark_failed.assert_awaited_once()

    # Worker health server separates liveness (/healthz) from readiness (/readyz)
    async def _probe(port: int, path: str) -> bytes:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(f"GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode("ascii"))
        await writer.drain()
        data = await reader.read(1024)
        writer.close()
        await writer.wait_closed()
        return data

    fake_container.health_snapshot = AsyncMock(return_value={"status": "degraded"})
    server = await serve_worker_health(fake_container, port=0)
    port = server.sockets[0].getsockname()[1]
    assert b"200 OK" in await _probe(port, "/healthz")
    assert b"503 Service Unavailable" in await _probe(port, "/readyz")
    fake_container.health_snapshot = AsyncMock(return_value={"status": "ok"})
    assert b"200 OK" in await _probe(port, "/readyz?verbose=1")
    assert b"404 Not Found" in await _probe(port, "/unknown")
    server.close()
    await server.wait_closed()

    # Container start -> health_snapshot -> close in pure offline dev mode
    cfg = Settings(
        environment="development",
        data_root=tmp_path,
        obs=ObservabilityConfig(enable_tracing=False),
        db={"checkpointer_backend": "memory"},  # type: ignore[arg-type]
        redis={"cache_url": "redis://localhost:6379/0"},  # type: ignore[arg-type]
    )
    c = build_container(cfg, role="maintenance")
    with (
        patch("src.agentic.application.container.build_litellm_router", side_effect=RuntimeError("no router")),
        patch("src.agentic.application.container.RedisPoolManager") as mock_pools,
    ):
        mp = MagicMock()
        mp.cache_client.return_value = AsyncMock()
        mp.state_client.return_value = AsyncMock()
        mp.ping_all = AsyncMock(return_value={"cache": True, "state": True})
        mp.aclose = AsyncMock()
        mock_pools.return_value = mp
        await c.start()
        snap = await c.health_snapshot()
        assert snap["status"] == "ok"
        await c.close()


# ---------------------------------------------------------------------------
# Launcher, CLI, Worker, Temporal, Workflows
# ---------------------------------------------------------------------------


def test_launcher_allowlist_and_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit, match="usage"):
        launcher.main([])
    monkeypatch.setenv("API_MODULE", "os")
    with pytest.raises(SystemExit, match="not allowlisted"):
        launcher.main(["api"])

    fake_mod = types.ModuleType("src.agentic.entrypoints.http.app")
    called = []
    fake_mod.main = lambda: called.append("ran")  # type: ignore[attr-defined]
    monkeypatch.setenv("API_MODULE", "src.agentic.entrypoints.http.app")
    with patch("src.agentic.entrypoints.launcher.importlib.import_module", return_value=fake_mod):
        launcher.main(["api"])
    assert called == ["ran"]

    # CLI commands with mocked container
    fake_c = MagicMock()
    fake_c.start = AsyncMock()
    fake_c.close = AsyncMock()
    fake_c.audit.verify_chain = AsyncMock(return_value=(True, 3, None))
    fake_c.rtbf_service.purge = AsyncMock(return_value=MagicMock(counts={"threads": 1}, dry_run=True))
    fake_c.rag_service.ingest_text = AsyncMock(return_value=2)
    with patch("src.agentic.entrypoints.cli.main.build_container", return_value=fake_c):
        monkeypatch.setattr(sys, "argv", ["agentic-cli", "verify-audit", "--tenant-id", "t1"])
        with pytest.raises(SystemExit) as exc:
            cli_main.main()
        assert exc.value.code == 0
        assert '"ok": true' in capsys.readouterr().out

        monkeypatch.setattr(sys, "argv", ["agentic-cli", "rtbf-purge", "--tenant-id", "t1", "--owner-id", "u1", "--dry-run"])
        with pytest.raises(SystemExit) as exc2:
            cli_main.main()
        assert exc2.value.code == 0


@pytest.mark.asyncio
async def test_worker_and_temporal_entrypoints() -> None:
    fake_c = MagicMock()
    fake_c.start = AsyncMock()
    fake_c.close = AsyncMock()
    fake_c.job_queue = AsyncMock()
    fake_c.chat_service = MagicMock()
    fake_c.threads = AsyncMock()
    fake_c.supervisor_graph = AsyncMock()

    async def _stream(*args: Any, **kwargs: Any):
        yield MagicMock()

    fake_c.chat_service.stream_turn = _stream
    job_chat = MagicMock(job_id="j1", job_type="chat", owner_id="u1", tenant_id="t1", thread_id="th1", payload={"query": "hi"}, attempt=1)
    job_fail = MagicMock(job_id="j2", job_type="hitl_resume", owner_id="u1", tenant_id="t1", thread_id="th1", payload={}, attempt=1)
    fake_c.threads.get.side_effect = RuntimeError("db err")
    calls = 0

    async def _claim(**kwargs: Any) -> list[Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return [job_chat, job_fail]
        await asyncio.sleep(0.05)
        return []

    fake_c.job_queue.claim.side_effect = _claim
    fake_server = MagicMock()
    fake_server.close = MagicMock()
    fake_server.wait_closed = AsyncMock()

    with (
        patch("src.agentic.entrypoints.worker.main.build_container", return_value=fake_c),
        patch("src.agentic.entrypoints.worker.main.serve_worker_health", new=AsyncMock(return_value=fake_server)),
        patch("src.agentic.entrypoints.worker.main.run_outbox_relay", new=AsyncMock()),
        patch("src.agentic.entrypoints.worker.main.run_retention_loop", new=AsyncMock()),
    ):
        task = asyncio.create_task(worker_main.run_worker())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    fake_c.job_queue.ack.assert_awaited_once_with(job_chat)
    fake_c.job_queue.nack.assert_awaited_once()

    # Temporal workflow signals & validation
    wf = AgentExecutionWorkflow()
    wf.append_step({"id": "s1", "agent": "chat"})
    with pytest.raises(ValueError, match="Duplicate"):
        wf.append_step({"id": "s1", "agent": "chat"})
    with pytest.raises(ValueError, match="not allowlisted"):
        wf.append_step({"id": "s2", "agent": "evil"})
    wf.pause()
    wf.resume()
    wf.cancel_execution()

    cdc = RealtimeKnowledgeCdcWorkflow()
    cdc.enqueue_delta({"source_key": "a.md"})
    cdc.cancel_processing()

    # Temporal worker lifecycle
    fake_worker = MagicMock()
    fake_worker.run = AsyncMock(return_value=None)
    with (
        patch("src.agentic.entrypoints.temporal.worker.build_container", return_value=fake_c),
        patch("src.agentic.entrypoints.temporal.worker.serve_worker_health", new=AsyncMock(return_value=fake_server)),
        patch("src.agentic.entrypoints.temporal.worker.Client.connect", new=AsyncMock(return_value=MagicMock())),
        patch("src.agentic.entrypoints.temporal.worker.Worker", return_value=fake_worker),
    ):
        tw = asyncio.create_task(temporal_worker.run_temporal_worker())
        await asyncio.sleep(0.05)
        tw.cancel()
        with pytest.raises(asyncio.CancelledError):
            await tw


# ---------------------------------------------------------------------------
# HTTP routes, A2A server, MCP servers
# ---------------------------------------------------------------------------


def test_http_a2a_and_mcp_apps(tmp_path: Path) -> None:
    cfg = Settings(
        environment="development",
        data_root=tmp_path,
        auth={"require_auth": False},  # type: ignore[arg-type]
        obs=ObservabilityConfig(enable_tracing=False),
        notifications=NotificationConfig(alertmanager_webhook_enabled=True, alertmanager_webhook_token="wh-tok"),  # type: ignore[arg-type]
    )
    container = build_container(cfg, role="api")
    container.guardrails = MagicMock()
    container.guardrails.check_input = AsyncMock(return_value=MagicMock(text="hi", flags=[]))
    container.guardrails.new_streaming_guard = MagicMock(
        return_value=MagicMock(feed=lambda t: (t, []), flush=lambda: ("", []))
    )

    async def _turn(**kwargs: Any):
        yield MagicMock(event="token", data={"text": "hello"})

    container.chat_service = MagicMock(stream_turn=_turn)
    container.approval_service = AsyncMock()
    container.approval_service.decide.return_value = {"status": "accepted"}
    container.admin_service = AsyncMock()
    container.admin_service.reload_policy = MagicMock(return_value={"status": "reloaded"})
    container.admin_service.signal_workflow.return_value = {"status": "signaled"}
    container.rtbf_service = AsyncMock()
    container.rtbf_service.purge.return_value = MagicMock(
        tenant_id="t1", owner_id="u1", dry_run=True, counts={"threads": 0}, errors=[]
    )
    container.notifications = AsyncMock()

    app = create_app(container=container)
    client = TestClient(app)
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200
    assert client.get("/metrics").status_code == 200
    assert client.post("/api/v1/chat/stream", json={"query": "hi"}).status_code == 200
    dec = ApprovalDecision(decision="approve", expected_step_fingerprint="fp1")
    assert client.post("/api/v1/approvals/th1/ap1/decision", json=dec.model_dump()).status_code == 202
    assert client.post("/api/v1/admin/policy/reload").status_code == 200
    assert client.post("/api/v1/admin/workflows/wf1/signal", json={"signal_name": "pause"}).status_code == 200
    assert client.post("/api/v1/admin/rtbf/purge", json={"tenant_id": "t1", "owner_id": "u1", "dry_run": True}).status_code == 403
    assert client.post("/api/v1/admin/rtbf/purge", json={"tenant_id": "default", "owner_id": "u1", "dry_run": True}).status_code == 200
    assert client.post("/api/v1/webhooks/alertmanager", json={"alerts": []}, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post(
        "/api/v1/webhooks/alertmanager",
        json={"alerts": [{"labels": {"alertname": "A", "severity": "critical"}, "annotations": {"summary": "s"}, "fingerprint": "fp"}]},
        headers={"Authorization": "Bearer wh-tok"},
    ).status_code == 202

    # A2A server
    a2a_c = build_container(cfg, role="agent")
    a2a_c.a2a_cards = {"chat": build_agent_card("chat", url="http://localhost:9100")}

    async def _a2a_stream(*args: Any, **kwargs: Any):
        yield AgentChunk(kind="token", text="yo")
        yield AgentChunk(kind="final", text="yo")

    a2a_c.agent_runner = MagicMock(stream_step=_a2a_stream)
    a2a_client = TestClient(create_a2a_app("chat", container=a2a_c))
    assert a2a_client.get("/healthz").status_code == 200
    assert a2a_client.get("/.well-known/agent-card.json").status_code == 200
    assert a2a_client.post("/", json={"id": "1", "params": {"message": {"parts": [{"text": "hi"}]}}}).status_code == 200

    # Strict /metrics must fail closed on both API and A2A if token is missing or invalid
    strict_cfg = cfg.model_copy(
        update={
            "environment": "production",
            "auth": cfg.auth.model_copy(update={"metrics_auth_token": None}),
        }
    )
    strict_api_c = build_container(strict_cfg, role="api")
    strict_a2a_c = build_container(strict_cfg, role="agent")
    assert TestClient(create_app(container=strict_api_c)).get("/metrics").status_code == 401
    assert TestClient(create_a2a_app("chat", container=strict_a2a_c)).get("/metrics").status_code == 401

    strict_tok_cfg = strict_cfg.model_copy(
        update={"auth": strict_cfg.auth.model_copy(update={"metrics_auth_token": SecretStr("sec-tok")})}
    )
    strict_tok_a2a = TestClient(create_a2a_app("chat", container=build_container(strict_tok_cfg, role="agent")))
    assert strict_tok_a2a.get("/metrics").status_code == 401
    assert strict_tok_a2a.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert strict_tok_a2a.get("/metrics", headers={"Authorization": "Bearer sec-tok"}).status_code == 200

    # Agent role MUST never construct A2ARemoteAgentRunner even if a2a_mode == "remote"
    remote_agent_cfg = cfg.model_copy(
        update={"protocols": cfg.protocols.model_copy(update={"a2a_mode": "remote"})}
    )
    remote_agent_c = build_container(remote_agent_cfg, role="agent")
    mp = MagicMock()
    mp.cache_client.return_value = AsyncMock()
    mp.state_client.return_value = AsyncMock()
    mp.ping_all = AsyncMock(return_value={"cache": True, "state": True})
    mp.aclose = AsyncMock()
    with (
        patch("src.agentic.application.container.build_litellm_router", side_effect=RuntimeError("offline")),
        patch("src.agentic.application.container.RedisPoolManager", return_value=mp),
    ):
        async def _check_agent_runner() -> None:
            await remote_agent_c.start()
            try:
                assert not type(remote_agent_c.agent_runner).__name__.endswith("RemoteAgentRunner")
            finally:
                await remote_agent_c.close()

        asyncio.run(_check_agent_runner())

    # MCP servers (code_exec, repo, web_search) with deterministic S2S config
    mcp_cfg = Settings(
        environment="development",
        service_role="mcp",
        data_root=tmp_path,
        auth={"s2s_service_token": "mcp-test-tok"},  # type: ignore[arg-type]
    )
    mcp_headers = {
        "x-service-name": "supervisor",
        "x-internal-token": "mcp-test-tok",
        "x-tenant-id": "t1",
    }
    with (
        patch("src.agentic.entrypoints.mcp.code_exec_server.load_settings", return_value=mcp_cfg),
        patch("src.agentic.entrypoints.mcp.repo_server.load_settings", return_value=mcp_cfg),
        patch("src.agentic.entrypoints.mcp.web_search_server.load_settings", return_value=mcp_cfg),
    ):
        ce_client = TestClient(create_code_exec_app())
        assert ce_client.get("/healthz").status_code == 200

        sample = tmp_path / "hello.txt"
        sample.write_text("hello world", encoding="utf-8")
        repo_client = TestClient(create_repo_app(workspace_root=tmp_path))
        assert repo_client.get("/healthz").status_code == 200
        assert repo_client.post("/mcp", json={"id": "0", "params": {"name": "repo_list_files", "arguments": {}}}).status_code == 401
        assert repo_client.post("/mcp", json={"id": "1", "params": {"name": "repo_list_files", "arguments": {}}}, headers=mcp_headers).status_code == 200
        assert repo_client.post("/mcp", json={"id": "2", "params": {"name": "repo_read_file", "arguments": {"path": "hello.txt"}}}, headers=mcp_headers).status_code == 200
        assert repo_client.post("/mcp", json={"id": "3", "params": {"name": "repo_write_file", "arguments": {"path": "out.txt", "content": "abc"}}}, headers=mcp_headers).status_code == 200
        assert repo_client.post("/mcp", json={"id": "4", "params": {"name": "repo_read_file", "arguments": {"path": "../secret"}}}, headers=mcp_headers).status_code == 403

        ws_client = TestClient(create_web_search_app())
        assert ws_client.get("/healthz").status_code == 200
        assert ws_client.post("/mcp", json={"id": "1", "params": {"name": "web_search", "arguments": {"query": "test"}}}, headers=mcp_headers).status_code == 200


def test_hitl_state_and_plan_unused_import_guard() -> None:
    p = Plan(goal="g", steps=[Step(id="s1", agent="chat", instruction="hi")])
    assert p.has_failure() is False
    assert HITLState().phase == "idle"
