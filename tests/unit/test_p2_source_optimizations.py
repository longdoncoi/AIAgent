"""Regression tests for source-level P2 performance and maintainability fixes."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from llama_index.core.schema import TextNode
from llama_index.core.storage.docstore import SimpleDocumentStore

from src.agentic.cache.rag_cache import RAGCache
from src.agentic.cache.rag_cache_support import cache_index_keys, is_value_key
from src.agentic.cache.rag_invalidation import RAGInvalidationManager
from src.agentic.core.config import Settings
from src.agentic.core.tool_approval import extract_tool_approval_payload
from src.agentic.memory.thread_registry import ThreadRegistry
from src.agentic.rag.retriever import HybridRetriever
from src.agentic.safety.audit import _write_sqlite_audit, verify_audit_chain
from src.agentic.safety.guardrails import GuardrailManager


def test_rag_provenance_index_keys_are_hashed_and_not_value_keys() -> None:
    keys = cache_index_keys(
        {
            "tenant_id": "acme",
            "source": "policy.md",
            "owner_id": "alice",
        }
    )

    assert len(keys) == 2
    source_keys = [key for key in keys if ":source:" in key]
    assert len(source_keys) == 1
    assert "policy.md" not in source_keys[0]
    assert all(not is_value_key(key) for key in keys)


def test_rag_l2_candidates_use_sorted_set_index_without_scanning() -> None:
    class _Redis:
        def zremrangebyscore(self, *_args: Any) -> int:
            return 0

        def zrangebyscore(self, *_args: Any) -> list[bytes]:
            return [b"rag_cache:value-1"]

    cache = RAGCache(enable_redis=False)
    cache._redis_client = _Redis()  # type: ignore[assignment]
    cache._iter_redis_keys = lambda _pattern: (_ for _ in ()).throw(AssertionError("SCAN used"))  # type: ignore[method-assign]

    manager = RAGInvalidationManager(cache)
    cache._collect_targets = manager._collect_targets  # type: ignore[method-assign]
    candidates = cache._l2_index_candidates(
        cache_index_keys({"source": "policy.md"}), 100.0
    )

    assert candidates == {"rag_cache:value-1"}


def test_global_rag_invalidation_uses_generation_fence_without_l2_scan() -> None:
    class _Redis:
        def get(self, key: str) -> bytes | None:
            if key.endswith(":generation"):
                return b"2"
            return b'{"doc_id":"","file_path":"","generation":2}'

        def zadd(self, *_args: object, **_kwargs: object) -> int:
            return 0

        def zrangebyscore(self, *_args: object, **_kwargs: object) -> list[bytes]:
            return []

        def zremrangebyscore(self, *_args: object, **_kwargs: object) -> int:
            return 0

        def lrange(self, *_args: object, **_kwargs: object) -> list[bytes]:
            return []

    cache = RAGCache(enable_redis=False)
    cache._redis_client = _Redis()  # type: ignore[assignment]
    cache._invalidation_client = lambda: _Redis()  # type: ignore[method-assign]
    cache._iter_redis_keys = lambda _pattern: (_ for _ in ()).throw(AssertionError("SCAN used"))  # type: ignore[method-assign]

    assert cache.check_invalidation_generation() == 2


def test_audit_chain_is_partitioned_by_tenant_scope(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit.sqlite"
    common = {
        "event_type": "test",
        "actor_id": "system",
        "thread_id": None,
        "step_id": None,
        "trace_id": None,
        "decision": "ok",
        "risk_level": None,
        "signing_key": "audit-test-secret",
    }
    for event_id, tenant_id in (
        ("a1", "tenant-a"),
        ("b1", "tenant-b"),
        ("a2", "tenant-a"),
    ):
        _write_sqlite_audit(
            db_path=audit_path,
            event_id=event_id,
            details={"tenant_id": tenant_id},
            created_at=f"2026-12-11T00:00:0{event_id[-1]}+00:00",
            **common,
        )

    with sqlite3.connect(audit_path) as conn:
        rows = conn.execute("SELECT details FROM audit_logs ORDER BY rowid").fetchall()
    assert json.loads(rows[0][0])["prev_hash"] == "GENESIS"
    assert json.loads(rows[1][0])["prev_hash"] == "GENESIS"
    assert json.loads(rows[2][0])["prev_hash"] != "GENESIS"
    assert verify_audit_chain(
        settings=SimpleNamespace(
            checkpoint_signing_key="audit-test-secret",
            checkpoint_signing_keys=("audit-test-secret",),
        ),
        sqlite_path=audit_path,
    ) == (True, 3, [])


def test_bm25_corpus_is_bounded_per_tenant() -> None:
    retriever = object.__new__(HybridRetriever)
    retriever.settings = SimpleNamespace(
        environment="test",
        enable_qdrant=False,
        rag_bm25_max_nodes=2,
        rag_bm25_max_tenant_cache_entries=1,
    )
    retriever._docstore = SimpleDocumentStore()
    retriever._docstore.add_documents(
        [
            TextNode(text="one", metadata={"tenant_id": "acme"}),
            TextNode(text="two", metadata={"tenant_id": "acme"}),
            TextNode(text="three", metadata={"tenant_id": "acme"}),
        ]
    )
    retriever._bm25_lock = threading.Lock()
    retriever._bm25_cache = {}

    nodes, _tokens, _index = retriever._get_bm25_corpus(tenant_id="acme")

    assert len(nodes) == 2
    assert [node.text for node in nodes] == ["one", "two"]


@pytest.mark.asyncio
async def test_semantic_guardrail_verdict_cache_avoids_duplicate_llm_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    class _StructuredLLM:
        async def ainvoke(self, _messages: Any) -> Any:
            nonlocal calls
            calls += 1
            return {"verdict": "SAFE", "reason": ""}

    class _LLM:
        def with_structured_output(self, _schema: Any) -> _StructuredLLM:
            return _StructuredLLM()

    monkeypatch.setattr("src.agentic.llm.gateway.get_llm", lambda **_kwargs: _LLM())
    manager = GuardrailManager()
    manager.settings = Settings(
        environment="test",
        semantic_guardrail_suspicious_only=False,
        semantic_guardrail_cache_ttl_seconds=60,
        semantic_guardrail_cache_max_entries=64,
    )

    assert await manager.check_semantic_safety("is this safe?") == (True, "Safe")
    assert await manager.check_semantic_safety("is this safe?") == (True, "Safe")
    assert calls == 1


def test_tool_approval_payload_helper_walks_temporal_cause_chain() -> None:
    leaf = RuntimeError(
        '{"type":"tool_call_approval_required","tool_name":"code_exec_bash"}'
    )
    middle = RuntimeError("activity failed")
    middle.__cause__ = leaf
    outer = RuntimeError("workflow failed")
    outer.__cause__ = middle

    payload = extract_tool_approval_payload(outer)

    assert payload == {
        "type": "tool_call_approval_required",
        "tool_name": "code_exec_bash",
    }


def test_tool_approval_payload_helper_supports_temporal_details_and_no_match() -> None:
    class _TemporalError(Exception):
        def __init__(self) -> None:
            super().__init__("not-json")
            self.message = "not-json"
            self.details = [
                {"type": "other"},
                {"type": "tool_call_approval_required", "step_id": "s1"},
            ]

    assert extract_tool_approval_payload(_TemporalError()) == {
        "type": "tool_call_approval_required",
        "step_id": "s1",
    }
    assert extract_tool_approval_payload(RuntimeError("ordinary failure")) is None


def test_semantic_guardrail_cache_ttl_expiry_and_lru_bounds() -> None:
    manager = GuardrailManager()
    manager.settings = SimpleNamespace(
        semantic_guardrail_cache_ttl_seconds=0,
        semantic_guardrail_cache_max_entries=1,
    )
    manager._semantic_cache_put("disabled", True, "Safe")
    assert manager._semantic_cache_get("disabled") is None

    manager.settings.semantic_guardrail_cache_ttl_seconds = 60
    manager._semantic_cache_put("first", True, "Safe")
    manager._semantic_cache_put("second", True, "Safe")
    assert manager._semantic_cache_get("first") is None
    assert manager._semantic_cache_get("second") == (True, "Safe")

    key = next(iter(manager._semantic_cache))
    manager._semantic_cache[key] = (time.monotonic() - 1, True, "Safe")
    assert manager._semantic_cache_get("second") is None


@pytest.mark.asyncio
async def test_thread_registry_heartbeat_stop_accepts_missing_task() -> None:
    await ThreadRegistry.stop_lease_heartbeat(None)
