"""Regression tests for remaining Sprint 1 and Sprint 2/3 architecture review fixes."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from llama_index.core.schema import TextNode
from llama_index.core.storage.docstore import SimpleDocumentStore
from temporalio.api.common.v1 import Payload

from src.agentic.a2a.executor import A2ATaskPayload, A2ATaskRequest
from src.agentic.a2a.identity import sign_request, verify_request
from src.agentic.api.queue import ChatExecutionQueue, QueueFullError
from src.agentic.api.queue_worker import ChatAsyncWorkerPool
from src.agentic.cache.rag_cache import RAGCache
from src.agentic.cache.rag_cache_support import source_matches
from src.agentic.core.architecture_contract import iter_layer_edges
from src.agentic.core.config import Settings
from src.agentic.core.retry_budget import retry_budget_scope, try_consume_retry
from src.agentic.observability.logging import JsonLogFormatter
from src.agentic.rag.retriever import HybridRetriever
from src.agentic.safety.audit import record_audit_event, verify_audit_chain
from src.agentic.safety.guardrails import GuardrailManager
from src.agentic.tools.servers.web_search_server import search_web_core
from src.agentic.workflows.payload_codec import AesGcmPayloadCodec


# ---------------------------------------------------------------------------
# Sprint 1: worker pool alive_workers metric
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_worker_pool_tracks_alive_workers() -> None:
    queue = ChatExecutionQueue(local_only=True)
    pool = ChatAsyncWorkerPool(
        queue=queue,
        graph_getter=lambda: object(),
        guardrails_getter=GuardrailManager,
        concurrency=2,
    )
    assert pool.alive_workers == 0
    await pool.start()
    try:
        assert pool.alive_workers == 2
    finally:
        await pool.stop()
    assert pool.alive_workers == 0


# ---------------------------------------------------------------------------
# Sprint 2: async queue backpressure & BLMOVE at-least-once
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_enqueue_job_checks_async_queue_depth_not_sync_wait_queue() -> None:
    queue = ChatExecutionQueue(local_only=True, max_queue_depth=1)
    await queue.enqueue_job(
        thread_id="t1",
        checkpoint_thread_id="cp1",
        owner_id="u1",
        tenant_id="acme",
        clean_query="hi",
        safe_metadata={},
        user={"user_id": "u1", "tenant_id": "acme"},
    )
    with pytest.raises(QueueFullError):
        await queue.enqueue_job(
            thread_id="t2",
            checkpoint_thread_id="cp2",
            owner_id="u1",
            tenant_id="acme",
            clean_query="hi2",
            safe_metadata={},
            user={"user_id": "u1", "tenant_id": "acme"},
        )


@pytest.mark.asyncio
async def test_pop_job_id_uses_blmove_and_ack_job_cleans_inflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(
        environment="test",
        chat_queue_backend="redis",
        redis_state_url="redis://localhost:6379/0",
    )
    monkeypatch.setattr("src.agentic.api.queue.get_settings", lambda: cfg)

    calls: list[tuple[str, Any]] = []

    class _FakeRedis:
        async def eval(self, *_args: Any, **_kwargs: Any) -> int:
            return 0

        async def blmove(
            self, src: str, dst: str, timeout: int, src_pos: str, dst_pos: str
        ) -> str:
            calls.append(("blmove", (src, dst, timeout, src_pos, dst_pos)))
            return "job-123"

        async def zadd(self, name: str, mapping: dict[str, float]) -> int:
            calls.append(("zadd", (name, list(mapping.keys()))))
            return 1

        async def zrem(self, name: str, *values: str) -> int:
            calls.append(("zrem", (name, values)))
            return 1

        async def lrem(self, name: str, count: int, value: str) -> int:
            calls.append(("lrem", (name, count, value)))
            return 1

    queue = ChatExecutionQueue(redis_client=_FakeRedis())  # type: ignore[arg-type]
    job_id = await queue.pop_job_id(timeout_seconds=1.0)
    assert job_id == "job-123"
    await queue.ack_job("job-123")

    assert any(op == "blmove" for op, _ in calls)
    assert any(op == "zadd" for op, _ in calls)
    assert any(op == "zrem" for op, _ in calls)
    assert any(op == "lrem" for op, _ in calls)


# ---------------------------------------------------------------------------
# Sprint 2: tenant-scoped cache invalidation & source_matches
# ---------------------------------------------------------------------------
def test_source_matches_does_not_match_arbitrary_query_or_result_text() -> None:
    assert not source_matches(
        "secret.pdf",
        metadata={"source": "public.pdf", "tenant_id": "acme"},
        result="This mentions secret.pdf in prose",
        query="tell me about secret.pdf",
    )
    assert source_matches(
        "secret.pdf",
        metadata={"source": "secret.pdf", "tenant_id": "acme"},
        result="ok",
    )


def test_rag_cache_forwards_tenant_id_on_invalidation() -> None:
    cache = RAGCache(enable_redis=False)
    cache.set_semantic(
        "policy",
        "tenant a answer",
        domain="general",
        scope="a",
        metadata={"tenant_id": "org-a", "source": "doc.md"},
    )
    cache.set_semantic(
        "policy",
        "tenant b answer",
        domain="general",
        scope="b",
        metadata={"tenant_id": "org-b", "source": "doc.md"},
    )

    removed = cache.invalidate_by_source("doc.md", tenant_id="org-a")
    assert removed >= 1
    assert cache.get_semantic("policy", domain="general", scope="a") is None
    assert cache.get_semantic("policy", domain="general", scope="b") == "tenant b answer"


# ---------------------------------------------------------------------------
# Sprint 2: audit HKDF subkey & Temporal kid
# ---------------------------------------------------------------------------
def test_audit_record_v3_uses_hkdf_subkey_and_verifies(tmp_path: Path) -> None:
    db = tmp_path / "audit.db"
    cfg = Settings(environment="test", checkpoint_hmac_secret="master-secret-for-test-123")
    record_audit_event(
        event_type="hitl_resume_authorized",
        actor_id="alice",
        thread_id="t1",
        step_id="s1",
        decision="approved",
        risk_level="high",
        details={"note": "ok"},
        settings=cfg,
        sqlite_path=db,
    )
    ok, count, errors = verify_audit_chain(settings=cfg, sqlite_path=db)
    assert ok, errors
    assert count == 1


@pytest.mark.asyncio
async def test_temporal_payload_codec_attaches_kid_and_rotates() -> None:
    old_key = b"1" * 32
    new_key = b"2" * 32
    old_codec = AesGcmPayloadCodec(old_key)
    encrypted = await old_codec.encode([Payload(data=b"hello")])
    assert b"kid" in encrypted[0].metadata

    rotated_codec = AesGcmPayloadCodec([new_key, old_key])
    decrypted = await rotated_codec.decode(encrypted)
    assert decrypted[0].data == b"hello"


# ---------------------------------------------------------------------------
# Sprint 2: unified retry budget & tenant-partitioned BM25
# ---------------------------------------------------------------------------
def test_retry_budget_caps_cross_layer_retries() -> None:
    with retry_budget_scope(max_retries=2) as budget:
        assert try_consume_retry("a2a") is True
        assert try_consume_retry("reflector") is True
        assert try_consume_retry("llm") is False
        assert budget.remaining == 0


def test_bm25_corpus_is_partitioned_by_tenant(tmp_path: Path) -> None:
    docstore = SimpleDocumentStore()
    docstore.add_documents(
        [
            TextNode(id_="a1", text="alpha secret", metadata={"tenant_id": "org-a"}),
            TextNode(id_="b1", text="beta secret", metadata={"tenant_id": "org-b"}),
        ]
    )
    retriever = HybridRetriever(index_dir=tmp_path)
    retriever._docstore = docstore

    nodes_a, _, _ = retriever._get_bm25_corpus(tenant_id="org-a")
    nodes_b, _, _ = retriever._get_bm25_corpus(tenant_id="org-b")
    assert [n.text for n in nodes_a] == ["alpha secret"]
    assert [n.text for n in nodes_b] == ["beta secret"]


# ---------------------------------------------------------------------------
# Sprint 3: JSON logging, untrusted web search, A2A nonce, arch importlib
# ---------------------------------------------------------------------------
def test_json_log_formatter_includes_request_and_trace_fields() -> None:
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="test.logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello %s",
        args=("world",),
        exc_info=None,
    )
    parsed = json.loads(formatter.format(record))
    assert parsed["level"] == "INFO"
    assert parsed["message"] == "hello world"
    assert "request_id" in parsed
    assert "trace_id" in parsed


@pytest.mark.asyncio
async def test_web_search_wraps_output_as_untrusted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    class _Resp:
        status_code = 200
        text = '<a class="result__snippet">LangGraph docs</a>'

    async def _ok(*_args: Any, **_kwargs: Any) -> Any:
        return _Resp()

    monkeypatch.setattr(httpx.AsyncClient, "post", _ok)
    monkeypatch.setattr(httpx.AsyncClient, "get", _ok)

    out = await search_web_core("langgraph")
    assert out.startswith("[UNTRUSTED_WEB_CONTENT")
    assert out.endswith("[/UNTRUSTED_WEB_CONTENT]")


def test_a2a_identity_rejects_replayed_nonce() -> None:
    import base64

    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    cfg = Settings(
        environment="test",
        approval_private_key=base64.urlsafe_b64encode(priv.private_bytes_raw())
        .decode("ascii")
        .rstrip("="),
        approval_public_key=base64.urlsafe_b64encode(pub.public_bytes_raw())
        .decode("ascii")
        .rstrip("="),
    )
    req = A2ATaskRequest(
        task_id="t1",
        target_agent="rag",
        payload=A2ATaskPayload(instruction="hi"),
        metadata={},
    )
    sign_request(req, cfg)
    assert "nonce" in req.metadata["_identity"]
    verify_request(req, cfg)
    with pytest.raises(ValueError, match="replayed"):
        verify_request(req, cfg)


def test_architecture_contract_detects_importlib_literal(tmp_path: Path) -> None:
    (tmp_path / "a2a").mkdir()
    (tmp_path / "agents").mkdir()
    (tmp_path / "a2a" / "sneaky.py").write_text(
        'import importlib\ndef f():\n    importlib.import_module("src.agentic.agents.rag_agent")\n',
        encoding="utf-8",
    )
    edges = iter_layer_edges(tmp_path)
    assert [(s, t) for s, t, _ in edges] == [("a2a", "agents")]


def test_architecture_contract_detects_importlib_variable(tmp_path: Path) -> None:
    (tmp_path / "a2a").mkdir()
    (tmp_path / "agents").mkdir()
    (tmp_path / "a2a" / "sneaky_var.py").write_text(
        'import importlib\n'
        'LOADERS = {"rag": "src.agentic.agents.rag.graph"}\n'
        'def f(name: str):\n'
        '    mod_path = LOADERS[name]\n'
        '    return importlib.import_module(mod_path)\n',
        encoding="utf-8",
    )
    edges = iter_layer_edges(tmp_path)
    assert [(s, t) for s, t, _ in edges] == [("a2a", "agents")]
