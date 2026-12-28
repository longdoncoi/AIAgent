"""Regression tests for the 2026-12-23 P1 release-review findings."""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

from src.agentic.api.middleware import (
    RequestIDAndMetricsMiddleware,
    SlidingWindowRateLimiter,
)
from src.agentic.core.redaction import mask_pii
from src.agentic.orchestrator.state import build_turn_input


def test_email_redaction_is_linear_on_long_alphanumeric_run() -> None:
    payload = "a" * 50_000
    started = time.perf_counter()
    assert mask_pii(payload) == payload
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0
    assert mask_pii("contact alice@example.com now") == "contact [REDACTED_EMAIL] now"
    assert mask_pii("x(alice@example.com)") == "x([REDACTED_EMAIL])"


@pytest.mark.asyncio
async def test_async_chat_202_does_not_refund_reserved_output_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter = SlidingWindowRateLimiter(
        limit_per_minute=1000,
        token_limit_per_minute=5000,
        enable_redis=False,
        enable_token_limit=True,
    )
    monkeypatch.setattr("src.agentic.api.middleware.get_rate_limiter", lambda: limiter)

    async def _app(scope: Scope, receive: Receive, send: Send) -> None:
        resp = JSONResponse(
            {"job_id": "abc", "status": "queued"}, status_code=202
        )
        await resp(scope, receive, send)

    middleware = RequestIDAndMetricsMiddleware(_app)
    body = json.dumps({"message": "hi"}).encode("utf-8")
    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/chat/async",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
        "client": ("127.0.0.1", 12345),
    }

    async def _receive() -> dict[str, Any]:
        return {"type": "http.request", "body": body, "more_body": False}

    sent: list[dict[str, Any]] = []

    async def _send(message: dict[str, Any]) -> None:
        sent.append(message)

    await middleware(scope, _receive, _send)
    assert sent[0]["status"] == 202
    used = sum(
        tokens
        for entries in limiter.token_requests.values()
        for _, tokens in entries
    )
    assert used >= 4096

    sent.clear()
    await middleware(scope, _receive, _send)
    assert sent[0]["status"] == 429


@pytest.mark.asyncio
async def test_workflow_authorization_awaits_async_temporal_memo() -> None:
    from fastapi import HTTPException

    from src.agentic.api.routes.admin import _authorize_workflow_access

    class _AsyncMemoHandle:
        def __init__(self, memo: dict[str, str]) -> None:
            self._memo = memo

        async def describe(self) -> Any:
            memo = self._memo

            class _Description:
                async def memo(self) -> dict[str, str]:
                    return memo

            return _Description()

    strict = SimpleNamespace(environment="production")
    user = {"user_id": "alice", "roles": ["tenant_admin"], "tenant_id": "acme"}

    result = await _authorize_workflow_access(
        _AsyncMemoHandle({"tenant_id": "acme"}), user, strict
    )
    assert result["memo"]["tenant_id"] == "acme"

    with pytest.raises(HTTPException) as strict_exc:
        await _authorize_workflow_access(
            _AsyncMemoHandle({"tenant_id": "other"}), user, strict
        )
    assert strict_exc.value.status_code == 403

    dev = SimpleNamespace(environment="development")
    with pytest.raises(HTTPException) as dev_exc:
        await _authorize_workflow_access(
            _AsyncMemoHandle({"tenant_id": "other"}), user, dev
        )
    assert dev_exc.value.status_code == 403


@pytest.mark.asyncio
async def test_mcp_allowlist_enforced_for_resources_and_prompts() -> None:
    from src.agentic.tools.servers.security import MCPServiceAuthMiddleware

    middleware = MCPServiceAuthMiddleware(MagicMock())
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    def _body(method: str, params: dict[str, Any]) -> bytes:
        return json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        ).encode()

    async def _call(
        method: str, params: dict[str, Any], caller: str
    ) -> tuple[bool, int | None]:
        sent.clear()
        authorized = await middleware._authorize_tool_call(
            {}, _body(method, params), send, caller=caller
        )
        status = next(
            (
                int(message["status"])
                for message in sent
                if message.get("type") == "http.response.start"
            ),
            None,
        )
        return authorized, status

    assert await _call(
        "resources/read",
        {"uri": "repo://files/configs/policies.yaml"},
        "chat-agent",
    ) == (False, 403)
    assert await _call(
        "prompts/get",
        {"name": "code_review", "arguments": {"file_path": "pyproject.toml"}},
        "chat-agent",
    ) == (False, 403)
    assert await _call(
        "prompts/get", {"name": "unknown_prompt", "arguments": {}}, "chat-agent"
    ) == (False, 403)
    assert await _call(
        "resources/read",
        {"uri": "websearch://provider/status"},
        "chat-agent",
    ) == (True, None)
    assert await _call(
        "prompts/get",
        {"name": "research_synthesis", "arguments": {"topic": "x"}},
        "chat-agent",
    ) == (True, None)
    assert await _call(
        "resources/read",
        {"uri": "repo://files/configs/policies.yaml"},
        "coding_agent",
    ) == (True, None)
    assert await _call(
        "prompts/get",
        {"name": "code_review", "arguments": {"file_path": "pyproject.toml"}},
        "coding_agent",
    ) == (True, None)


def test_bm25_qdrant_corpus_preserves_deterministic_node_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llama_index.core.schema import NodeWithScore, TextNode
    from llama_index.core.storage.docstore import SimpleDocumentStore

    from src.agentic.rag import retriever as retriever_mod
    from src.agentic.rag.fusion import MultiRetrievalFusion

    deterministic_id = "11111111-1111-5111-8111-111111111111"

    class _Point:
        def __init__(self) -> None:
            self.id = deterministic_id
            self.payload = {
                "text": "alpha policy evidence",
                "tenant_id": "org-a",
                "_node_content": json.dumps(
                    {"id_": deterministic_id, "text": "alpha policy evidence"}
                ),
            }

    class _Client:
        def scroll(self, **kwargs: Any) -> tuple[list[_Point], None]:
            del kwargs
            return [_Point()], None

    monkeypatch.setattr(retriever_mod, "get_qdrant_client", lambda: _Client())
    retriever = object.__new__(retriever_mod.HybridRetriever)
    retriever.settings = SimpleNamespace(
        rag_bm25_max_nodes=100,
        rag_lexical_scan_max_points=100,
        enable_qdrant=True,
        enable_redis_cache=False,
        rag_bm25_max_tenant_cache_entries=2,
        qdrant_collection_name="test",
    )
    retriever._docstore = SimpleDocumentStore()
    retriever.index_dir = tmp_path
    retriever.raw_dir = tmp_path

    nodes, _tokenized, _bm25 = retriever._get_bm25_corpus(tenant_id="org-a")
    assert [node.node_id for node in nodes] == [deterministic_id]

    dense = NodeWithScore(
        node=TextNode(id_=deterministic_id, text="alpha policy evidence"), score=0.9
    )
    keyword = NodeWithScore(node=nodes[0], score=2.0)
    fused = MultiRetrievalFusion().fuse(
        {"vector": [dense], "keyword": [keyword]}, top_k=3
    )
    assert len(fused) == 1


def test_bm25_redis_corpus_preserves_node_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llama_index.core.storage.docstore import SimpleDocumentStore

    from src.agentic.rag import retriever as retriever_mod

    deterministic_id = "22222222-2222-5222-8222-222222222222"
    monkeypatch.setattr(
        retriever_mod,
        "load_docstore_entries",
        lambda *_args, **_kwargs: (
            [
                {
                    "node_id": deterministic_id,
                    "text": "beta policy",
                    "metadata": {"tenant_id": "org-a"},
                }
            ],
            False,
        ),
    )
    retriever = object.__new__(retriever_mod.HybridRetriever)
    retriever.settings = SimpleNamespace(
        rag_bm25_max_nodes=100,
        rag_lexical_scan_max_points=100,
        enable_qdrant=False,
        enable_redis_cache=True,
        rag_bm25_max_tenant_cache_entries=2,
    )
    retriever._docstore = SimpleDocumentStore()
    retriever.index_dir = tmp_path
    retriever.raw_dir = tmp_path

    nodes, _tokenized, _bm25 = retriever._get_bm25_corpus(tenant_id="org-a")
    assert [node.node_id for node in nodes] == [deterministic_id]


def test_build_turn_input_uses_explicit_turn_id() -> None:
    first = build_turn_input(
        user_query="q",
        thread_id="thread-1",
        metadata={},
        turn_id="job-123",
    )
    second = build_turn_input(
        user_query="q",
        thread_id="thread-1",
        metadata={},
        turn_id="job-123",
    )
    assert first["last_turn_human_message_id"] == "job-123"
    assert first["messages"][0].id == "job-123"
    assert first["metadata"]["turn_id"] == "job-123"
    assert second["last_turn_human_message_id"] == "job-123"
    assert first["messages"][0].id == second["messages"][0].id


@pytest.mark.asyncio
async def test_chat_worker_derives_turn_id_from_job_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.api import queue_worker as queue_worker_mod
    from src.agentic.api.queue import ChatExecutionQueue
    from src.agentic.api.queue_worker import ChatAsyncWorkerPool
    from src.agentic.core.schemas import ChatResponse

    monkeypatch.setattr(
        queue_worker_mod,
        "get_settings",
        lambda: SimpleNamespace(
            graph_recursion_limit=20,
            graph_execution_timeout_seconds=10.0,
        ),
    )
    monkeypatch.setattr(queue_worker_mod, "crisis_answer_for", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        queue_worker_mod,
        "build_chat_response",
        AsyncMock(return_value=ChatResponse(thread_id="thr-job", answer="ok")),
    )
    registry = SimpleNamespace()
    registry.acquire_lease = AsyncMock(return_value="lease-1")
    registry.start_lease_heartbeat = MagicMock(return_value=None)
    registry.stop_lease_heartbeat = AsyncMock()
    registry.release_lease = AsyncMock()
    monkeypatch.setattr(queue_worker_mod, "get_thread_registry", lambda: registry)

    captured: dict[str, Any] = {}
    graph = MagicMock()

    async def _ainvoke(
        input_data: dict[str, Any], *, config: dict[str, object]
    ) -> dict[str, object]:
        del config
        captured.update(input_data)
        return {"final_answer": "ok"}

    graph.ainvoke = AsyncMock(side_effect=_ainvoke)
    graph.aget_state = AsyncMock(return_value=SimpleNamespace(values={}))
    graph.get_state = MagicMock()

    queue = ChatExecutionQueue(
        local_only=True,
        max_concurrent=2,
        max_queue_depth=5,
        wait_timeout_seconds=1.0,
    )
    pool = ChatAsyncWorkerPool(
        queue=queue,
        graph_getter=lambda: graph,
        guardrails_getter=lambda: SimpleNamespace(),
        concurrency=1,
    )
    try:
        job_id, _position = await queue.enqueue_job(
            thread_id="thr-job",
            checkpoint_thread_id="cp-job",
            owner_id="u1",
            tenant_id="tenant-a",
            clean_query="hello",
            safe_metadata={},
            user={"user_id": "u1", "tenant_id": "tenant-a", "roles": ["user"]},
        )
        await pool._process_job(job_id)
        status = await queue.get_job_status(
            job_id, owner_id="u1", tenant_id="tenant-a"
        )
    finally:
        await queue.aclose()

    assert status.status == "completed"
    assert captured["metadata"]["turn_id"] == job_id
    assert captured["last_turn_human_message_id"] == job_id
    assert captured["messages"][0].id == job_id


def test_audit_postgres_conn_propagates_body_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    from src.agentic.safety import audit as audit_mod

    class _Pool:
        def connection(self) -> Any:
            @contextlib.contextmanager
            def _cm() -> Any:
                yield SimpleNamespace(name="pooled")

            return _cm()

    monkeypatch.setattr(
        "src.agentic.core.providers.get_registered_postgres_pool",
        lambda: _Pool(),
    )
    fallback_called: list[bool] = []

    @contextlib.contextmanager
    def _fallback_cm(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        fallback_called.append(True)
        yield SimpleNamespace(name="direct")

    monkeypatch.setattr(psycopg, "connect", _fallback_cm)
    settings = SimpleNamespace(postgres_uri="postgresql://u:p@localhost/db")

    with pytest.raises(ValueError, match="audit db failed"):
        with audit_mod._postgres_conn(settings) as conn:
            assert conn.name == "pooled"
            raise ValueError("audit db failed")
    assert fallback_called == []


def test_audit_postgres_conn_falls_back_when_pool_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    from src.agentic.safety import audit as audit_mod

    class _Pool:
        def connection(self) -> Any:
            raise RuntimeError("pool exhausted")

    monkeypatch.setattr(
        "src.agentic.core.providers.get_registered_postgres_pool",
        lambda: _Pool(),
    )

    @contextlib.contextmanager
    def _fallback_cm(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        yield SimpleNamespace(name="direct")

    monkeypatch.setattr(psycopg, "connect", _fallback_cm)
    settings = SimpleNamespace(postgres_uri="postgresql://u:p@localhost/db")

    with audit_mod._postgres_conn(settings) as conn:
        assert conn.name == "direct"


def test_data_lifecycle_pg_connection_propagates_body_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.memory import data_lifecycle as lifecycle_mod

    monkeypatch.setattr(lifecycle_mod, "get_postgres_pool", lambda: None)
    monkeypatch.setattr(
        lifecycle_mod,
        "get_settings",
        lambda: SimpleNamespace(postgres_uri="postgresql://u:p@localhost/db"),
    )

    class _Conn:
        def __enter__(self) -> _Conn:
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            del exc_type, exc, tb
            return False

    monkeypatch.setattr(
        lifecycle_mod.psycopg,
        "connect",
        lambda *_args, **_kwargs: _Conn(),
    )

    with pytest.raises(ValueError, match="purge db failed"):
        with lifecycle_mod._pg_connection(None) as conn:
            assert conn is not None
            raise ValueError("purge db failed")

    def _fail_connect(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("db down")

    monkeypatch.setattr(lifecycle_mod.psycopg, "connect", _fail_connect)
    with lifecycle_mod._pg_connection(None) as conn:
        assert conn is None
