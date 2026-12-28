"""Integration tests for A2A Sub-Agents and protocol execution."""

import asyncio
import json
from collections.abc import AsyncIterator
from unittest.mock import patch

import httpx
import pytest
from a2a.types import (
    AgentCard as SDKAgentCard,
)
from a2a.types import (
    Message,
    MessageSendParams,
    Part,
    Role,
    SendMessageRequest,
    Task,
    TaskState,
    TaskStatus,
    TextPart,
)
from a2a.utils.constants import (
    AGENT_CARD_WELL_KNOWN_PATH,
    PREV_AGENT_CARD_WELL_KNOWN_PATH,
)
from langchain_core.messages import AIMessage, AIMessageChunk

from src.agentic.a2a.cards import get_agent_card
from src.agentic.a2a.client import A2AClient, get_a2a_client
from src.agentic.a2a.executor import create_a2a_server
from src.agentic.core.config import Settings, get_settings
from src.agentic.tools.servers.repo_server import list_files_core, read_file_core


class _DeterministicChatGraph:
    async def ainvoke(self, state, config=None):
        msg = state["messages"][0].content if state.get("messages") else ""
        return {"messages": [AIMessage(content=f"2 (echo: {msg[:20]})")]}

    async def astream_events(self, state, version: str = "v2") -> AsyncIterator[dict]:
        msg = state["messages"][0].content if state.get("messages") else ""
        yield {
            "event": "on_chat_model_start",
            "run_id": "det-run",
            "data": {"input": {}},
        }
        yield {
            "event": "on_chat_model_stream",
            "run_id": "det-run",
            "data": {"chunk": AIMessageChunk(content=f"2 (echo: {msg[:20]})")},
        }
        yield {
            "event": "on_chat_model_end",
            "run_id": "det-run",
            "data": {"output": AIMessage(content=f"2 (echo: {msg[:20]})")},
        }


def test_agent_cards_registry():
    chat_card = get_agent_card("chat_agent")
    assert chat_card is not None
    assert chat_card.name == "chat_agent"
    assert "general_chit_chat" in chat_card.skills

    rag_card = get_agent_card("rag")
    assert rag_card is not None
    assert "policy_lookup" in rag_card.skills

    coding_card = get_agent_card("coding_agent")
    assert coding_card is not None
    assert "code_generation" in coding_card.skills


def test_mcp_repo_tools():
    # Test file listing
    listing = list_files_core(".", max_depth=1)
    assert "pyproject.toml" in listing or "[FILE]" in listing

    # Test file reading
    content = read_file_core("pyproject.toml", start_line=1, end_line=5)
    assert "project" in content


@pytest.mark.asyncio
async def test_a2a_client_local_dispatch(monkeypatch: pytest.MonkeyPatch):
    client = get_a2a_client()
    monkeypatch.setitem(client._local_executors, "chat", _DeterministicChatGraph())
    resp = await client.call_agent(
        target_agent="chat",
        step_id="step_test_1",
        instruction="Hãy trả lời ngắn gọn: 1 + 1 bằng mấy?",
    )
    assert resp.status == "completed"
    assert resp.task_id == "step_test_1"
    assert "2" in resp.output


@pytest.mark.asyncio
async def test_a2a_http_server_roundtrip():
    card = get_agent_card("chat_agent")
    assert card is not None
    app = create_a2a_server(card, _DeterministicChatGraph())

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://agentic-chat-svc:9100",
    ) as http:
        health = await http.get("/health")
        assert health.status_code == 200

        settings = get_settings()
        res = await http.post(
            "/a2a/tasks",
            headers={"X-Internal-Service-Token": settings.s2s_internal_token},
            json={
                "task_id": "step_http_1",
                "caller": "supervisor",
                "target_agent": "chat_agent",
                "payload": {"instruction": "1 + 1?"},
                "metadata": {"tenant_id": "default"},
            },
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["task_id"] == "step_http_1"
        assert payload["status"] == "completed"
        assert "2" in payload["output"]


@pytest.mark.asyncio
async def test_a2a_official_sdk_jsonrpc_endpoints_discovery_and_lifecycle():
    base_card = get_agent_card("chat_agent")
    assert base_card is not None
    card = base_card.model_copy(update={"url": "http://agentic-chat-svc:9100/a2a"})
    app = create_a2a_server(card, _DeterministicChatGraph())
    test_settings = Settings(
        environment="test",
        require_authentication=True,
        s2s_internal_token="integration-s2s-secret",
        allow_local_agent_fallback=False,
    )

    client = A2AClient()
    client.settings = test_settings
    client._http_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://agentic-chat-svc:9100",
    )
    client._endpoints["chat"] = "http://agentic-chat-svc:9100/a2a"

    with patch("src.agentic.a2a.executor.get_settings", return_value=test_settings):
        # 1. Official A2A discovery routes (standard + legacy well-known + /a2a/card)
        for discovery_path in (
            AGENT_CARD_WELL_KNOWN_PATH,
            PREV_AGENT_CARD_WELL_KNOWN_PATH,
            "/a2a/card",
        ):
            card_resp = await client._http_client.get(discovery_path)
            assert card_resp.status_code == 200
            parsed_card = SDKAgentCard.model_validate(card_resp.json())
            assert parsed_card.name == "chat_agent"
            assert parsed_card.capabilities.streaming is True

        # 2. Both official JSON-RPC endpoints (/a2a and /) enforce S2S auth
        for rpc_path in ("/a2a", "/"):
            unauth = await client._http_client.post(
                rpc_path,
                json={"jsonrpc": "2.0", "id": "u1", "method": "message/send", "params": {}},
            )
            assert unauth.status_code == 401

            rpc_req = SendMessageRequest(
                id=f"rpc-{rpc_path}",
                params=MessageSendParams(
                    message=Message(
                        role=Role.user,
                        message_id="msg-1",
                        parts=[Part(root=TextPart(text="1 + 1?"))],
                    ),
                    metadata={"caller": "supervisor", "target_agent": "chat_agent"},
                ),
            )
            authed = await client._http_client.post(
                rpc_path,
                headers={"X-Internal-Service-Token": test_settings.s2s_internal_token},
                json=rpc_req.model_dump(mode="json", exclude_none=True),
            )
            assert authed.status_code == 200
            rpc_body = authed.json()
            assert rpc_body["jsonrpc"] == "2.0"
            assert rpc_body["result"]["status"]["state"] == "completed"

        # 3. Official ClientFactory + A2ACardResolver + A2AAuthAndTraceInterceptor send_message
        sdk_client = await client.create_sdk_client("chat")
        sdk_events = [
            ev
            async for ev in sdk_client.send_message(
                Message(role=Role.user, message_id="sdk-msg-1", parts=[Part(root=TextPart(text="1 + 1?"))]),
                request_metadata={"caller": "supervisor", "target_agent": "chat_agent"},
            )
        ]
        assert sdk_events
        final_task = sdk_events[-1][0] if isinstance(sdk_events[-1], tuple) else sdk_events[-1]
        assert final_task.status.state == TaskState.completed

        # 4. Real JSON-RPC tasks/cancel -> DefaultRequestHandler -> A2AAgentExecutor.cancel -> tasks/get
        working_task = Task(
            id="task-cancel-http-1",
            context_id="ctx-cancel-1",
            status=TaskStatus(state=TaskState.working),
        )
        await app.state.task_store.save(working_task)
        running_bg = asyncio.create_task(asyncio.sleep(10))
        app.state.a2a_executor._running_tasks["task-cancel-http-1"] = running_bg

        canceled = await client.cancel_task("chat", "task-cancel-http-1")
        assert canceled["result"]["status"]["state"] == "canceled"
        await asyncio.sleep(0)
        assert running_bg.cancelled()

        fetched = await client.get_task("chat", "task-cancel-http-1")
        assert fetched["result"]["status"]["state"] == "canceled"

        # Re-canceling a terminal task returns JSON-RPC error (TaskNotCancelableError)
        second_cancel = await client.cancel_task("chat", "task-cancel-http-1")
        assert "error" in second_cancel
        assert "cannot be canceled" in json.dumps(second_cancel["error"]).lower()

    await client.aclose()
