"""Tests for SDK-standard MCP resources/prompts, A2A SDK server/client, and Temporal signals/queries."""

from __future__ import annotations

import asyncio
import base64
import json
import socket
import threading
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import uvicorn
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCard as SDKAgentCard
from a2a.types import DataPart, Part, TextPart
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk
from mcp.server.mcpserver.exceptions import ResourceError
from starlette.applications import Starlette
from temporalio import workflow as temporal_workflow
from temporalio.exceptions import ApplicationError

from src.agentic.a2a.cards import (
    CHAT_AGENT_CARD,
    AgentCard,
    SkillCard,
    add_agent_card_discovery_route,
)
from src.agentic.a2a.client import (
    A2AClient,
    _extract_parts_data,
    _extract_parts_text,
)
from src.agentic.a2a.executor import create_a2a_server
from src.agentic.api.main import app as api_app
from src.agentic.core.config import Settings, get_settings
from src.agentic.core.errors import A2ACommunicationError, ToolCallApprovalRequired
from src.agentic.tools.mcp_client import MCPClientManager
from src.agentic.tools.servers import repo_server
from src.agentic.tools.servers.security import MCPServiceAuthMiddleware, secure_mcp_app
from src.agentic.workflows.agent_workflow import AgentExecutionWorkflow
from src.agentic.workflows.rag_workflow import (
    RagIngestionWorkflow,
    RealtimeKnowledgeCdcWorkflow,
)


def _ed25519_pair() -> tuple[str, str]:
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    return (
        base64.urlsafe_b64encode(priv.private_bytes_raw()).decode("ascii").rstrip("="),
        base64.urlsafe_b64encode(pub.public_bytes_raw()).decode("ascii").rstrip("="),
    )


# ---------------------------------------------------------------------------
# 1. MCP @mcp.resource & @mcp.prompt (Local + Real Streamable-HTTP + Security)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_mcp_resources_and_prompts_local_and_security() -> None:
    mgr = MCPClientManager()
    mgr.settings = Settings(environment="test", use_remote_mcp=False)

    repo_res = await mgr.list_resources("repo")
    assert {r["uri"] for r in repo_res} == {"repo://workspace/tree", "repo://config/policies"}

    repo_tmpls = await mgr.list_resource_templates("repo")
    assert {t["uri_template"] for t in repo_tmpls} == {"repo://files/{+file_path}"}

    tree = await mgr.read_resource("repo://workspace/tree")
    assert "pyproject.toml" in tree or "[FILE]" in tree

    policies = await mgr.read_resource("repo://config/policies")
    assert "agent_allowlist" in policies

    file_content = await mgr.read_resource("repo://files/pyproject.toml")
    assert "agentic-platform" in file_content

    # Secret files & traversal attempts fail closed on @mcp.resource.
    with pytest.raises(ResourceError, match="Security Violation"):
        await mgr.read_resource("repo://files/.env")
    with pytest.raises(ResourceError, match="Security Violation"):
        await mgr.read_resource("repo://files/configs/litellm_config.yaml")

    # The CI test job disables real Docker execution. Exercise the capability
    # contract with an isolated backend explicitly enabled instead of relying
    # on the runner's host configuration.
    with patch(
        "src.agentic.tools.servers.code_exec_server._is_docker_available",
        return_value=True,
    ):
        sandbox_caps = json.loads(await mgr.read_resource("sandbox://environment/capabilities"))
    assert sandbox_caps["server"] == "code_exec_server"
    assert sandbox_caps["network_isolated"] is True

    prohibited = json.loads(await mgr.read_resource("sandbox://policies/prohibited-patterns"))
    assert "rm -rf /" in prohibited["prohibited_patterns"]

    web_status = json.loads(await mgr.read_resource("websearch://provider/status"))
    assert web_status["server"] == "web_search_server"
    assert "api_key" not in web_status

    repo_prompts = await mgr.list_prompts("repo")
    assert {p["name"] for p in repo_prompts} == {"code_review", "bug_triage"}

    review_msgs = await mgr.get_prompt(
        "code_review", {"file_path": "pyproject.toml", "focus": "dependencies"}, server="repo"
    )
    assert review_msgs[0]["role"] == "user"
    assert "agentic-platform" in review_msgs[0]["content"]

    triage_msgs = await mgr.get_prompt(
        "bug_triage", {"symptom": "503 on A2A", "symbol": "create_a2a_server"}, server="repo"
    )
    assert "503 on A2A" in triage_msgs[0]["content"]

    debug_msgs = await mgr.get_prompt(
        "debug_execution_failure",
        {"code": "print(1/0)", "stderr": "ZeroDivisionError", "exit_code": "1"},
        server="code_exec",
    )
    assert "ZeroDivisionError" in debug_msgs[0]["content"]

    test_msgs = await mgr.get_prompt(
        "write_unit_test",
        {"target_module": "src.agentic.a2a.client", "behavior": "retry"},
        server="code_exec",
    )
    assert "src.agentic.a2a.client" in test_msgs[0]["content"]

    synth_msgs = await mgr.get_prompt(
        "research_synthesis", {"topic": "A2A protocol", "max_sources": "3"}, server="web_search"
    )
    assert "A2A protocol" in synth_msgs[0]["content"]

    fact_msgs = await mgr.get_prompt(
        "fact_check_claim", {"claim": "MCP supports resources and prompts"}, server="web_search"
    )
    assert "MCP supports resources and prompts" in fact_msgs[0]["content"]

    with pytest.raises(ValueError, match="Unsupported MCP resource URI scheme"):
        await mgr.read_resource("file:///etc/passwd")
    with pytest.raises(ValueError, match="Unknown MCP server"):
        await mgr.list_resources("unknown")


@pytest.mark.asyncio
async def test_mcp_resources_and_prompts_real_streamable_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    monkeypatch.setenv("REQUIRE_AUTHENTICATION", "true")
    monkeypatch.setenv("S2S_INTERNAL_TOKEN", "mcp-res-token")
    get_settings.cache_clear()

    try:
        authenticated_app = secure_mcp_app(
            repo_server.mcp.streamable_http_app(stateless_http=True, json_response=True)
        )
        observed_headers: list[dict[str, str]] = []

        class _CaptureHeaders:
            async def __call__(self, scope, receive, send) -> None:
                if scope.get("type") == "http" and scope.get("method") == "POST":
                    observed_headers.append(
                        {
                            key.decode("latin-1").lower(): value.decode("latin-1")
                            for key, value in scope.get("headers", [])
                        }
                    )
                await authenticated_app(scope, receive, send)

        mcp_app = _CaptureHeaders()
        server = uvicorn.Server(uvicorn.Config(mcp_app, host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        for _ in range(100):
            if server.started:
                break
            await asyncio.sleep(0.05)
        assert server.started

        mgr = MCPClientManager()
        mgr.settings = Settings(
            environment="test",
            require_authentication=True,
            s2s_internal_token="mcp-res-token",
            mcp_repo_url=f"http://127.0.0.1:{port}/mcp",
            mcp_transport="streamable-http",
            use_remote_mcp=True,
        )

        resources = await mgr.list_resources("repo")
        assert any(r["uri"] == "repo://workspace/tree" for r in resources)
        templates = await mgr.list_resource_templates("repo")
        assert any(t["uri_template"] == "repo://files/{+file_path}" for t in templates)
        policy_yaml = await mgr.read_resource("repo://files/configs/policies.yaml")
        assert "code_exec_python" in policy_yaml

        prompts = await mgr.list_prompts("repo")
        assert any(p["name"] == "code_review" for p in prompts)
        rendered = await mgr.get_prompt(
            "code_review", {"file_path": "pyproject.toml"}, server="repo"
        )
        assert "agentic-platform" in rendered[0]["content"]

        observed_headers.clear()
        async def _list_resources(session):
            return await session.list_resources()

        url = f"http://127.0.0.1:{port}/mcp"
        await asyncio.gather(
            mgr._with_remote_session(
                url,
                _list_resources,
                headers={
                    "X-Internal-Service-Token": "mcp-res-token",
                    "X-Internal-Service-Name": "supervisor",
                    "X-Tenant-ID": "tenant-a",
                    "X-Approval-Grant": "grant-a",
                },
            ),
            mgr._with_remote_session(
                url,
                _list_resources,
                headers={
                    "X-Internal-Service-Token": "mcp-res-token",
                    "X-Internal-Service-Name": "supervisor",
                    "X-Tenant-ID": "tenant-b",
                    "X-Approval-Grant": "grant-b",
                },
            ),
        )
        assert observed_headers
        assert all(
            (headers.get("x-tenant-id"), headers.get("x-approval-grant"))
            in {("tenant-a", "grant-a"), ("tenant-b", "grant-b")}
            for headers in observed_headers
        )
        assert {headers.get("x-tenant-id") for headers in observed_headers} >= {
            "tenant-a",
            "tenant-b",
        }
    finally:
        if "server" in locals():
            server.should_exit = True
            thread.join(timeout=3.0)
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_mcp_concurrent_tenants_keep_request_headers_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real streamable-HTTP transport tasks preserve each caller's identity."""
    from mcp.server.mcpserver import MCPServer

    from src.agentic.tools.servers.security import current_mcp_tenant

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    monkeypatch.setenv("REQUIRE_AUTHENTICATION", "true")
    monkeypatch.setenv("S2S_INTERNAL_TOKEN", "mcp-tenant-isolation-token")
    get_settings.cache_clear()

    observed_headers: list[dict[str, str]] = []
    mcp_server = MCPServer("tenant_echo")

    @mcp_server.resource(
        "repo://tenant/current",
        name="tenant_current",
        title="Authenticated tenant",
        description="Returns the tenant authenticated for this MCP request.",
        mime_type="text/plain",
    )
    async def echo_tenant() -> str:
        return current_mcp_tenant() or "missing-tenant"

    class _CaptureHeaders:
        def __init__(self, app: Any) -> None:
            self.app = app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") == "http" and scope.get("method") == "POST":
                observed_headers.append(
                    {
                        key.decode("latin-1").lower(): value.decode("latin-1")
                        for key, value in scope.get("headers", [])
                    }
                )
            await self.app(scope, receive, send)

    app = _CaptureHeaders(
        secure_mcp_app(
            mcp_server.streamable_http_app(stateless_http=True, json_response=True)
        )
    )
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    manager = MCPClientManager()
    manager.settings = Settings(
        environment="test",
        require_authentication=True,
        s2s_internal_token="mcp-tenant-isolation-token",
        mcp_transport="streamable-http",
        use_remote_mcp=True,
    )
    url = f"http://127.0.0.1:{port}/mcp"

    async def _call(tenant: str, grant: str) -> str:
        async def _invoke(session: Any) -> str:
            result = await session.read_resource("repo://tenant/current")
            return str(result.contents[0].text)

        return await manager._with_remote_session(
            url,
            _invoke,
            headers={
                "X-Internal-Service-Token": "mcp-tenant-isolation-token",
                "X-Internal-Service-Name": "supervisor",
                "X-Tenant-ID": tenant,
                "X-Approval-Grant": grant,
            },
        )

    try:
        for _ in range(100):
            if server.started:
                break
            await asyncio.sleep(0.05)
        assert server.started
        result_a, result_b = await asyncio.gather(
            _call("tenant-a", "grant-a"), _call("tenant-b", "grant-b")
        )
        assert result_a == "tenant-a"
        assert result_b == "tenant-b"
        assert observed_headers
        assert all(
            (headers.get("x-tenant-id"), headers.get("x-approval-grant"))
            in {("tenant-a", "grant-a"), ("tenant-b", "grant-b")}
            for headers in observed_headers
        )
        assert {headers.get("x-tenant-id") for headers in observed_headers} == {
            "tenant-a",
            "tenant-b",
        }
    finally:
        await manager.aclose()
        server.should_exit = True
        thread.join(timeout=3.0)
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_mcp_middleware_rejects_disallowed_resource_read_uri() -> None:
    downstream = AsyncMock()
    mw = MCPServiceAuthMiddleware(downstream)
    mw.settings = Settings(environment="test", require_authentication=False)
    sent: list[dict] = []
    chunks = [
        {
            "type": "http.request",
            "body": json.dumps(
                {"method": "resources/read", "params": {"uri": "file:///etc/passwd"}}
            ).encode("utf-8"),
            "more_body": False,
        }
    ]

    async def receive() -> dict:
        return chunks.pop(0) if chunks else {"type": "http.disconnect"}

    async def send(msg: dict) -> None:
        sent.append(msg)

    await mw({"type": "http", "path": "/mcp", "method": "POST", "headers": []}, receive, send)
    start_msg = next(m for m in sent if m["type"] == "http.response.start")
    assert start_msg["status"] == 403
    downstream.assert_not_awaited()


# ---------------------------------------------------------------------------
# 2. Official A2A SDK (DefaultRequestHandler, A2AStarletteApplication, Client)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_a2a_sdk_starlette_app_default_handler_and_jsonrpc_lifecycle() -> None:
    assert isinstance(CHAT_AGENT_CARD, SDKAgentCard)
    compat_card = AgentCard(
        name="compat",
        description="compat",
        endpoint="http://localhost:9199/a2a",
        skills=[SkillCard(name="summarize", description="Summarize text")],
    )
    assert compat_card.url == "http://localhost:9199/a2a"
    assert "summarize" in compat_card.skills

    class _StreamingGraph:
        def __init__(self) -> None:
            self.calls = 0

        async def astream_events(self, state: dict, version: str = "v2"):
            self.calls += 1
            yield {
                "event": "on_chat_model_start",
                "run_id": "sdk-stream",
                "data": {"input": {}},
            }
            yield {
                "event": "on_chat_model_stream",
                "run_id": "sdk-stream",
                "data": {"chunk": AIMessageChunk(content="SDK ")},
            }
            yield {
                "event": "on_chat_model_stream",
                "run_id": "sdk-stream",
                "data": {"chunk": AIMessageChunk(content="OK")},
            }
            yield {
                "event": "on_chat_model_end",
                "run_id": "sdk-stream",
                "data": {"output": AIMessage(content="SDK OK")},
            }

    graph = _StreamingGraph()
    starlette_app = create_a2a_server(CHAT_AGENT_CARD, graph)
    assert isinstance(starlette_app, Starlette)
    assert isinstance(starlette_app.state.a2a_app, A2AStarletteApplication)
    assert isinstance(starlette_app.state.a2a_handler, DefaultRequestHandler)
    assert isinstance(starlette_app.state.a2a_executor, AgentExecutor)
    assert isinstance(starlette_app.state.task_store, InMemoryTaskStore)

    add_agent_card_discovery_route(starlette_app, CHAT_AGENT_CARD)

    priv, pub = _ed25519_pair()
    client = A2AClient()
    client.settings = Settings(
        environment="test",
        require_authentication=False,
        approval_private_key=priv,
        approval_public_key=pub,
        allow_local_agent_fallback=False,
    )
    client._http_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=starlette_app), base_url="http://test"
    )
    client._endpoints["chat"] = "http://test/a2a"

    with patch("src.agentic.a2a.executor.get_settings", return_value=client.settings):
        # 1. Standard A2ACardResolver discovery + ClientFactory creation
        discovered = await client.fetch_agent_card("chat")
        assert discovered.name == "chat_agent"
        sdk_client = await client.create_sdk_client("chat")
        assert sdk_client is not None

        # 2. JSON-RPC message/send round-trip with Ed25519 envelope verification
        resp = await client.call_agent(
            "chat",
            "step-rpc-1",
            "Say SDK OK",
            context={"repo": "agentic"},
            metadata={"tenant_id": "t1", "owner_id": "alice", "thread_id": "thr-1", "turn_id": "1"},
        )
        assert resp.status == "completed"
        assert resp.output == "SDK OK"

        # 3. JSON-RPC message/stream round-trip
        stream_events = [
            ev
            async for ev in client.call_agent_stream(
                "chat",
                "step-rpc-2",
                "Stream SDK OK",
                metadata={"tenant_id": "t1", "owner_id": "alice", "thread_id": "thr-1", "turn_id": "2"},
            )
        ]
        assert [e["event"] for e in stream_events] == ["start", "token", "token", "completed"]
        assert stream_events[-1]["output"] == "SDK OK"

        # 4. Standard JSON-RPC tasks/get & tasks/cancel against stored task
        a2a_task_id = stream_events[0]["a2a_task_id"]
        got = await client.get_task("chat", a2a_task_id)
        assert got["result"]["id"] == a2a_task_id
        assert got["result"]["status"]["state"] == "completed"

    await client.aclose()


@pytest.mark.asyncio
async def test_a2a_sdk_hitl_input_required_auth_and_error_states() -> None:
    class _ApprovalGraph:
        async def ainvoke(self, state: dict, config: object = None) -> dict:
            raise ToolCallApprovalRequired(
                "code_exec_bash", {"command": "ls"}, "digest-123"
            )

    app = create_a2a_server(CHAT_AGENT_CARD, _ApprovalGraph())
    client = A2AClient()
    client.settings = Settings(
        environment="test",
        require_authentication=True,
        s2s_internal_token="sdk-s2s-secret",
        allow_local_agent_fallback=False,
    )
    client._http_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    client._endpoints["chat"] = "http://test/a2a"

    with patch("src.agentic.a2a.executor.get_settings", return_value=client.settings):
        # 1. Missing S2S token fails closed at ASGI middleware on JSON-RPC /a2a.
        unauth = await client._http_client.post(
            "http://test/a2a",
            json={"jsonrpc": "2.0", "id": "1", "method": "message/send", "params": {}},
        )
        assert unauth.status_code == 401

        # 2. ToolCallApprovalRequired over JSON-RPC message/stream emits approval_required.
        events = [
            ev
            async for ev in client.call_agent_stream(
                "chat", "step-hitl-1", "Run ls"
            )
        ]
        assert any(
            ev["event"] == "approval_required" and ev["tool_name"] == "code_exec_bash"
            for ev in events
        )

        # 3. Non-streaming message/send maps input-required to structured error payload.
        res = await client.call_agent("chat", "step-hitl-2", "Run ls")
        assert res.status == "failed"
        parsed = json.loads(res.error or "{}")
        assert parsed["type"] == "tool_call_approval_required"
        assert parsed["args_digest"] == "digest-123"

        # 4. Target mismatch in JSON-RPC metadata fails cleanly.
        bad_res = await client.call_agent("rag", "step-mismatch", "hi")
        assert bad_res.status == "failed"

    await client.aclose()


# ---------------------------------------------------------------------------
# 3. Temporal @workflow.signal & @workflow.query + Admin Control Routes
# ---------------------------------------------------------------------------
def test_temporal_workflow_definitions_register_signals_and_queries() -> None:
    agent_defn = temporal_workflow._Definition.must_from_class(AgentExecutionWorkflow)
    assert {"pause", "resume", "cancel_execution"}.issubset(agent_defn.signals.keys())
    assert {"get_status", "get_results"}.issubset(agent_defn.queries.keys())
    assert "append_step" in agent_defn.updates

    rag_defn = temporal_workflow._Definition.must_from_class(RagIngestionWorkflow)
    assert {"pause", "resume", "cancel_ingestion"}.issubset(rag_defn.signals.keys())
    assert "get_progress" in rag_defn.queries
    assert "update_ingestion_paths" in rag_defn.updates

    cdc_defn = temporal_workflow._Definition.must_from_class(RealtimeKnowledgeCdcWorkflow)
    assert {"enqueue_delta_event", "cancel_processing"}.issubset(cdc_defn.signals.keys())
    assert "get_status" in cdc_defn.queries
    assert "enqueue_delta_event_sync" in cdc_defn.updates


@pytest.mark.asyncio
async def test_temporal_agent_workflow_signals_queries_and_failure_handling() -> None:
    wf = AgentExecutionWorkflow()
    assert wf.get_status()["status"] == "pending"
    assert wf.get_results() == []

    async def fake_wait_condition(predicate) -> None:
        if wf.get_status()["paused"] and not predicate():
            await wf.resume()
        assert predicate()

    async def fake_execute_activity(fn, args, **_kwargs):
        return f"ran:{args[2]}"

    with (
        patch("temporalio.workflow.in_workflow", return_value=True),
        patch("temporalio.workflow.wait_condition", side_effect=fake_wait_condition),
        patch("temporalio.workflow.execute_activity", side_effect=fake_execute_activity),
    ):
        await wf.pause()
        assert wf.get_status()["paused"] is True
        outputs = await wf.run(
            [{"id": "s1", "agent": "coding", "instruction": "original-cmd", "metadata": {}}]
        )

    assert outputs == ["ran:original-cmd"]
    assert wf.get_status()["status"] == "completed"
    assert wf.get_results() == outputs

    # A tool-approval requirement must surface to the LangGraph dispatcher; the
    # workflow never parks on a signal that has no producer.
    wf_fail = AgentExecutionWorkflow()

    async def failing_activity(fn, args, **_kwargs):
        raise ApplicationError(
            json.dumps(
                {
                    "type": "tool_call_approval_required",
                    "tool_name": "code_exec_bash",
                    "arguments": {"command": "pytest"},
                    "args_digest": "dig-1",
                }
            ),
            type="ToolCallApprovalRequired",
            non_retryable=True,
        )

    with (
        patch("temporalio.workflow.execute_activity", side_effect=failing_activity),
        pytest.raises(ApplicationError, match="tool_call_approval_required"),
    ):
        await wf_fail.run(
            [{"id": "s2", "agent": "coding", "instruction": "run pytest", "metadata": {}}]
        )
    assert wf_fail.get_status()["status"] == "failed"

    wf_cancel = AgentExecutionWorkflow()
    await wf_cancel.cancel_execution("Operator aborted")
    with pytest.raises(ApplicationError, match="Operator aborted"):
        await wf_cancel.run([{"id": "s4", "agent": "chat", "instruction": "hi"}])
    assert wf_cancel.get_status()["status"] == "cancelled"


@pytest.mark.asyncio
async def test_temporal_rag_workflows_signals_and_queries() -> None:
    rag_wf = RagIngestionWorkflow()
    await rag_wf.pause()
    assert rag_wf.get_progress()["paused"] is True
    activity_args: list[list[str | None]] = []

    async def fake_rag_wait(predicate) -> None:
        await rag_wf.update_ingestion_paths(
            {"data_dir": "data/paused-raw", "index_dir": "data/paused-index"}
        )
        await rag_wf.resume()

    async def fake_ingest_activity(_activity, *, args, **_kwargs):
        activity_args.append(args)
        await rag_wf.pause()
        assert rag_wf.get_progress()["status"] == "running"
        with pytest.raises(ValueError, match="only be updated while pending or paused"):
            rag_wf.validate_update_ingestion_paths({"data_dir": "data/too-late"})
        return {"status": "completed", "nodes_indexed": 42}

    with (
        patch("temporalio.workflow.in_workflow", return_value=True),
        patch("temporalio.workflow.wait_condition", side_effect=fake_rag_wait),
        patch("temporalio.workflow.execute_activity", side_effect=fake_ingest_activity),
    ):
        res = await rag_wf.run("data/raw", "data/index")
    assert res["nodes_indexed"] == 42
    assert activity_args == [["data/paused-raw", "data/paused-index"]]
    progress = rag_wf.get_progress()
    assert progress["status"] == "completed"
    assert progress["nodes_indexed"] == 42

    pending_update_wf = RagIngestionWorkflow()
    await pending_update_wf.update_ingestion_paths({"data_dir": "data/pending-raw"})
    pending_activity_args: list[list[str | None]] = []

    async def fake_pending_activity(_activity, *, args, **_kwargs):
        pending_activity_args.append(args)
        return {"status": "completed", "nodes_indexed": 1}

    with (
        patch("temporalio.workflow.in_workflow", return_value=False),
        patch("temporalio.workflow.execute_activity", side_effect=fake_pending_activity),
    ):
        await pending_update_wf.run("data/initial-raw", "data/initial-index")
    assert pending_activity_args == [["data/pending-raw", "data/initial-index"]]

    rag_cancel = RagIngestionWorkflow()
    await rag_cancel.cancel_ingestion("Stop ingest")
    with pytest.raises(ApplicationError, match="Stop ingest"):
        await rag_cancel.run()
    assert rag_cancel.get_progress()["status"] == "cancelled"

    cdc_wf = RealtimeKnowledgeCdcWorkflow()
    await cdc_wf.enqueue_delta_event({"doc_id": "doc-2", "action": "upsert"})
    with patch(
        "temporalio.workflow.execute_activity",
        new_callable=AsyncMock,
        side_effect=[
            {"status": "completed", "doc_id": "doc-1"},
            {"status": "completed", "doc_id": "doc-2"},
        ],
    ):
        cdc_res = await cdc_wf.run({"doc_id": "doc-1", "action": "upsert"})
    assert cdc_res["doc_id"] == "doc-2"
    cdc_status = cdc_wf.get_status()
    assert cdc_status["processed_count"] == 2
    assert cdc_status["processed_docs"] == ["doc-1", "doc-2"]

    cdc_cancel = RealtimeKnowledgeCdcWorkflow()
    await cdc_cancel.cancel_processing("Stop CDC")
    with pytest.raises(ApplicationError, match="Stop CDC"):
        await cdc_cancel.run({"doc_id": "doc-x"})
    assert cdc_cancel.get_status()["status"] == "cancelled"


@pytest.mark.asyncio
async def test_temporal_workflow_update_handlers_and_validators() -> None:
    # 1. AgentExecutionWorkflow @workflow.update: append_step + validator
    wf = AgentExecutionWorkflow()
    with pytest.raises(ValueError, match="missing required field"):
        wf.validate_append_step({"id": "s2", "agent": "chat"})

    append_res = await wf.append_step({"id": "s2", "agent": "chat", "instruction": "follow up"})
    assert append_res == {"accepted": True, "step_id": "s2", "total_steps": 1}

    async def _run_with_dynamic_append() -> list[str]:
        seen: list[str] = []

        async def _fake_act(fn, args, **_kwargs):
            seen.append(args[1])
            if args[1] == "s1":
                wf.validate_append_step({"id": "s2", "agent": "chat", "instruction": "dynamic"})
                res = await wf.append_step({"id": "s2", "agent": "chat", "instruction": "dynamic"})
                assert res["total_steps"] == 2
            return f"out:{args[1]}"

        with patch("temporalio.workflow.execute_activity", side_effect=_fake_act):
            out = await wf.run([{"id": "s1", "agent": "rag", "instruction": "lookup"}])
        assert seen == ["s1", "s2"]
        return out

    assert await _run_with_dynamic_append() == ["out:s1", "out:s2"]
    with pytest.raises(ValueError, match="terminal workflow"):
        wf.validate_append_step({"id": "s3", "agent": "chat", "instruction": "late"})

    # 2. RagIngestionWorkflow @workflow.update: update_ingestion_paths + validator
    rag_wf = RagIngestionWorkflow()
    with pytest.raises(ValueError, match="must include"):
        rag_wf.validate_update_ingestion_paths({})
    rag_wf.validate_update_ingestion_paths({"data_dir": "data/custom", "index_dir": "data/idx2"})
    path_res = await rag_wf.update_ingestion_paths(
        {"data_dir": "data/custom", "index_dir": "data/idx2"}
    )
    assert path_res == {"accepted": True, "data_dir": "data/custom", "index_dir": "data/idx2"}

    # 3. RealtimeKnowledgeCdcWorkflow @workflow.update: enqueue_delta_event_sync + validator
    cdc_wf = RealtimeKnowledgeCdcWorkflow()
    with pytest.raises(ValueError, match="non-empty 'doc_id'"):
        cdc_wf.validate_enqueue_delta_event_sync({"action": "upsert"})
    with pytest.raises(ValueError, match="Invalid CDC action"):
        cdc_wf.validate_enqueue_delta_event_sync({"doc_id": "d1", "action": "truncate"})
    cdc_wf.validate_enqueue_delta_event_sync({"doc_id": "d1", "action": "upsert"})
    cdc_upd = await cdc_wf.enqueue_delta_event_sync({"doc_id": "d1", "action": "upsert"})
    assert cdc_upd == {"accepted": True, "doc_id": "d1", "pending_queue_size": 1}


def test_admin_temporal_signal_and_query_endpoints() -> None:
    mock_handle = MagicMock()
    mock_handle.query = AsyncMock(return_value={"status": "waiting_approval", "current_step_index": 0})
    mock_handle.signal = AsyncMock()
    mock_handle.execute_update = AsyncMock(
        return_value={"accepted": True, "step_id": "s1", "approved": True}
    )
    mock_client = MagicMock()
    mock_client.get_workflow_handle.return_value = mock_handle

    headers = {"Authorization": "Bearer admin_token"}
    with (
        TestClient(api_app) as client,
        patch("temporalio.client.Client.connect", new_callable=AsyncMock, return_value=mock_client),
    ):
        q_resp = client.get(
            "/api/v1/admin/workflows/wf-123/status?query_name=get_status", headers=headers
        )
        assert q_resp.status_code == 200
        assert q_resp.json()["result"]["status"] == "waiting_approval"
        mock_handle.query.assert_awaited_once_with("get_status")

        u_resp = client.post(
            "/api/v1/admin/workflows/wf-123/update",
            json={
                "update_name": "append_step",
                "payload": {"id": "s2", "agent": "chat", "instruction": "follow up"},
            },
            headers=headers,
        )
        assert u_resp.status_code == 200
        assert u_resp.json()["update"] == "append_step"
        assert u_resp.json()["result"]["accepted"] is True
        update_name, update_payload = mock_handle.execute_update.await_args.args
        assert update_name == "append_step"
        assert update_payload["id"] == "s2"
        assert update_payload["instruction"] == "follow up"
        # The payload is pinned to the verified workflow/caller identity so a
        # caller cannot route the appended step into another tenant namespace.
        assert update_payload["metadata"]["tenant_id"] == "public"
        assert update_payload["metadata"]["owner_id"] == "test_admin"

        p_resp = client.post(
            "/api/v1/admin/workflows/wf-123/signal",
            json={"signal_name": "pause"},
            headers=headers,
        )
        assert p_resp.status_code == 200
        mock_handle.signal.assert_awaited_with("pause")

        # Reject non-allowlisted signal/update name (422)
        bad_sig = client.post(
            "/api/v1/admin/workflows/wf-123/signal",
            json={"signal_name": "arbitrary_method"},
            headers=headers,
        )
        assert bad_sig.status_code == 422
        bad_upd = client.post(
            "/api/v1/admin/workflows/wf-123/update",
            json={"update_name": "arbitrary_update", "payload": {}},
            headers=headers,
        )
        assert bad_upd.status_code == 422

    # Temporal unreachable returns 503 fail-closed
    with (
        TestClient(api_app) as client,
        patch(
            "temporalio.client.Client.connect",
            new_callable=AsyncMock,
            side_effect=ConnectionError("temporal down"),
        ),
    ):
        err_q = client.get("/api/v1/admin/workflows/wf-123/status", headers=headers)
        assert err_q.status_code == 503
        err_s = client.post(
            "/api/v1/admin/workflows/wf-123/signal",
            json={"signal_name": "resume"},
            headers=headers,
        )
        assert err_s.status_code == 503
        err_u = client.post(
            "/api/v1/admin/workflows/wf-123/update",
            json={"update_name": "append_step", "payload": {"id": "s2"}},
            headers=headers,
        )
        assert err_u.status_code == 503


@pytest.mark.asyncio
async def test_a2a_client_sdk_parsing_sse_and_task_cancel_controls() -> None:
    part_text = Part(root=TextPart(text="hello"))
    part_data = Part(root=DataPart(data={"k": "v"}))
    assert _extract_parts_text([part_text]) == "hello"
    assert _extract_parts_data([part_data]) == {"k": "v"}
    assert _extract_parts_data([{"kind": "text", "text": "x"}]) is None

    client = A2AClient()
    client.settings = Settings(environment="test", allow_local_agent_fallback=False)

    # JSON-RPC error, malformed result, direct message, and terminal states
    err_resp = client._parse_rpc_or_legacy_response(
        {"jsonrpc": "2.0", "id": "1", "error": {"code": -32602, "message": "bad params"}},
        "s1",
    )
    assert err_resp.status == "failed" and err_resp.error == "bad params"

    bad_res = client._parse_rpc_or_legacy_response(
        {"jsonrpc": "2.0", "id": "1", "result": "unexpected"},
        "s2",
    )
    assert bad_res.status == "failed" and bad_res.error == "Malformed JSON-RPC result"

    msg_res = client._parse_rpc_or_legacy_response(
        {"jsonrpc": "2.0", "id": "1", "result": {"kind": "message", "parts": [{"kind": "text", "text": "ok"}]}},
        "s3",
    )
    assert msg_res.status == "completed" and msg_res.output == "ok"

    failed_res = client._parse_rpc_or_legacy_response(
        {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {"kind": "task", "status": {"state": "canceled"}},
        },
        "s4",
    )
    assert failed_res.status == "failed" and "canceled" in (failed_res.error or "")

    # _normalize_sse_payload across JSON-RPC error, task completed, status-update failed, and message
    state = {"started": False, "tokens": []}
    assert client._normalize_sse_payload(
        {"jsonrpc": "2.0", "id": "1", "error": {"message": "rpc fail"}}, "chat", "s1", state
    )[0]["event"] == "error"

    task_evs = client._normalize_sse_payload(
        {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {"kind": "task", "id": "t1", "status": {"state": "completed", "message": {"parts": [{"kind": "text", "text": "done"}]}}},
        },
        "chat",
        "s1",
        {"started": False, "tokens": []},
    )
    assert [e["event"] for e in task_evs] == ["start", "completed"]

    status_err = client._normalize_sse_payload(
        {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {"kind": "status-update", "status": {"state": "failed", "message": {"parts": [{"kind": "text", "text": "boom"}]}}},
        },
        "chat",
        "s1",
        {"started": True, "tokens": []},
    )
    assert status_err == [{"event": "error", "task_id": "s1", "agent": "chat", "error": "boom"}]

    msg_evs = client._normalize_sse_payload(
        {
            "jsonrpc": "2.0",
            "id": "1",
            "result": {"kind": "message", "parts": [{"kind": "text", "text": "direct"}]},
        },
        "chat",
        "s1",
        {"started": False, "tokens": []},
    )
    assert [e["event"] for e in msg_evs] == ["start", "token", "completed"]

    assert client._decode_sse_frames(["not-json"], "chat", "s1") == []
    with pytest.raises(A2ACommunicationError):
        client._decode_sse_frames(['{"event":"completed"'], "chat", "s1")

    # Unregistered endpoints raise A2ACommunicationError across discovery/get/cancel
    for coro in (
        client.fetch_agent_card("unknown_agent"),
        client.get_task("unknown_agent", "tid"),
        client.cancel_task("unknown_agent", "tid"),
    ):
        with pytest.raises(A2ACommunicationError):
            await coro

    # Registered endpoint sends tasks/cancel JSON-RPC payload
    seen_payloads: list[dict] = []

    def _cancel_handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"jsonrpc": "2.0", "id": "1", "result": {"id": "tid", "status": {"state": "canceled"}}},
        )

    client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(_cancel_handler))
    canceled = await client.cancel_task("chat", "tid")
    assert canceled["result"]["status"]["state"] == "canceled"
    assert seen_payloads[0]["method"] == "tasks/cancel"
    assert seen_payloads[0]["params"]["id"] == "tid"
    await client.aclose()


@pytest.mark.asyncio
async def test_a2a_executor_idempotency_error_cancel_and_signature_paths() -> None:
    class _CountingGraph:
        def __init__(self) -> None:
            self.calls = 0

        async def astream_events(self, state: dict, version: str = "v2"):
            self.calls += 1
            yield {
                "event": "on_chat_model_start",
                "run_id": "counting-run",
                "data": {"input": {}},
            }
            yield {
                "event": "on_chat_model_stream",
                "run_id": "counting-run",
                "data": {"chunk": AIMessageChunk(content="once")},
            }
            yield {
                "event": "on_chat_model_end",
                "run_id": "counting-run",
                "data": {"output": AIMessage(content="once")},
            }

    graph = _CountingGraph()
    app = create_a2a_server(CHAT_AGENT_CARD, graph)
    priv, pub = _ed25519_pair()
    client = A2AClient()
    client.settings = Settings(
        environment="test",
        require_authentication=False,
        approval_private_key=priv,
        approval_public_key=pub,
        allow_local_agent_fallback=False,
    )
    client._http_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )
    client._endpoints["chat"] = "http://test/a2a"

    with patch("src.agentic.a2a.executor.get_settings", return_value=client.settings):
        meta = {
            "tenant_id": "t1",
            "owner_id": "u1",
            "thread_id": "thr-1",
            "turn_id": "turn-1",
            "idempotency_key": "same-key-1",
        }
        r1 = await client.call_agent("chat", "step-1", "hi", metadata=dict(meta))
        r2 = await client.call_agent("chat", "step-1", "hi", metadata=dict(meta))
        assert r1.status == "completed" and r1.output == "once"
        assert r2.status == "completed" and r2.output == "once"
        assert graph.calls == 1

        # Flat DataPart (without nested "context" dict) & tampered signature rejection
        bad_rpc = {
            "jsonrpc": "2.0",
            "id": "bad-sig",
            "method": "message/send",
            "params": {
                "message": {
                    "kind": "message",
                    "role": "user",
                    "messageId": "m1",
                    "parts": [
                        {"kind": "text", "text": "hello"},
                        {"kind": "data", "data": {"extra": "value"}},
                    ],
                },
                "metadata": {
                    "target_agent": "chat",
                    "caller": "supervisor",
                    "_identity": {"issued_at": 9999999999, "kid": "bad", "signature": "bad"},
                },
            },
        }
        bad_sig_resp = await client._http_client.post("http://test/a2a", json=bad_rpc)
        assert bad_sig_resp.status_code == 200
        assert "error" in bad_sig_resp.json()

        # Direct executor cancel() cancels active running task & publishes TaskState.canceled
        executor = app.state.a2a_executor
        with pytest.raises(ValueError, match="event_queue is required"):
            await executor.execute(RequestContext(task_id="missing-q", context_id="c1"))

        dummy_task = asyncio.create_task(asyncio.sleep(10))
        executor._running_tasks["cancel-tid"] = dummy_task
        queue = EventQueue()
        cancel_ctx = RequestContext(task_id="cancel-tid", context_id="cancel-cid")
        await executor.cancel(cancel_ctx, queue)
        await asyncio.sleep(0)
        assert dummy_task.cancelled()
        ev = await queue.dequeue_event(no_wait=True)
        assert ev.status.state.value == "canceled"

    # Unhandled exception in graph -> TaskState.failed with sanitized error_id / error event
    class _InvokeBoomGraph:
        async def ainvoke(self, state: dict, config: object = None) -> dict:
            raise RuntimeError("invoke failed")

    class _StreamBoomGraph:
        async def astream_events(self, state: dict, version: str = "v2"):
            if False:
                yield {}
            raise RuntimeError("stream boom internal error")

    for boom_graph in (_InvokeBoomGraph(), _StreamBoomGraph()):
        await client._http_client.aclose()
        boom_app = create_a2a_server(CHAT_AGENT_CARD, boom_graph)
        client._http_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=boom_app), base_url="http://test"
        )
        with patch("src.agentic.a2a.executor.get_settings", return_value=client.settings):
            boom_res = await client.call_agent("chat", "step-boom", "trigger failure")
            assert boom_res.status == "failed"
            assert "error_id=" in (boom_res.error or "")

    await client.aclose()


# ---------------------------------------------------------------------------
# 4. Official MCP v2 Symbols, SSE Compatibility & OpenAI-Compatible LiteLLM Proxy
# ---------------------------------------------------------------------------
def test_mcp_v2_official_symbols_stateless_wiring_and_sse_compatibility() -> None:
    from types import SimpleNamespace

    from mcp.server.mcpserver import MCPServer

    from src.agentic.tools.servers import code_exec_server, web_search_server
    from src.agentic.tools.servers.security import run_mcp_server

    # 1. All MCP tool servers instantiate official mcp>=2.0.0 MCPServer (not v1 fastmcp).
    for srv in (code_exec_server, repo_server, web_search_server):
        assert isinstance(srv.mcp, MCPServer)
        assert callable(getattr(srv.mcp, "streamable_http_app", None))
        assert callable(getattr(srv.mcp, "sse_app", None))

    # 2. run_mcp_server enforces stateless_http=True & json_response=True + auth middleware.
    built_app = object()
    streamable_factory = MagicMock(return_value=built_app)
    mcp_double = SimpleNamespace(streamable_http_app=streamable_factory)
    with patch("uvicorn.run") as mock_uvicorn:
        run_mcp_server(mcp_double, transport="streamable-http", port=9002)
    streamable_factory.assert_called_once()
    factory_kwargs = streamable_factory.call_args.kwargs
    assert factory_kwargs["stateless_http"] is True
    assert factory_kwargs["json_response"] is True
    assert factory_kwargs["host"] == "0.0.0.0"
    transport_security = factory_kwargs["transport_security"]
    assert transport_security.enable_dns_rebinding_protection is True
    assert f"localhost:{9002}" in transport_security.allowed_hosts
    wrapped_app = mock_uvicorn.call_args.args[0]
    assert isinstance(wrapped_app, MCPServiceAuthMiddleware)
    assert wrapped_app.app is built_app

    # 3. MCPClientManager defaults to streamable-http under real Settings and keeps SSE compat.
    mgr = MCPClientManager()
    mgr.settings = Settings(environment="test")
    assert mgr.settings.mcp_transport == "streamable-http"
    assert mgr._resolve_streamable_transport(mgr.settings.mcp_repo_url) is True
    assert mgr._resolve_streamable_transport("http://localhost:9002/sse") is False
    mgr.settings = Settings(environment="test", mcp_transport="sse")
    assert mgr._resolve_streamable_transport("http://localhost:9002/custom") is False


def test_litellm_openai_compatible_proxy_pattern_without_litellm_sdk() -> None:
    import sys
    from pathlib import Path

    import yaml
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_openai import ChatOpenAI

    from src.agentic.llm.gateway import _FALLBACK_ALIAS, get_llm

    root = Path(__file__).resolve().parents[2]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert '"litellm' not in pyproject and "'litellm" not in pyproject

    settings = get_settings()
    llm = get_llm(alias="reasoning-llm")
    assert isinstance(llm, ChatOpenAI)
    assert isinstance(llm, BaseChatModel)
    assert llm.openai_api_base == settings.litellm_base_url
    assert llm.openai_api_key is not None
    assert llm.openai_api_key.get_secret_value() == settings.litellm_api_key
    assert "litellm" not in sys.modules

    cfg = yaml.safe_load((root / "configs" / "litellm_config.yaml").read_text(encoding="utf-8"))
    by_name = {entry["model_name"]: entry["litellm_params"] for entry in cfg["model_list"]}
    for alias in (
        "reasoning-llm",
        "fast-llm",
        "coding-llm",
        _FALLBACK_ALIAS,
        "text-embedding-bge",
    ):
        assert alias in by_name
        assert str(by_name[alias]["model"]).startswith("openai/")
