"""Regression tests for the 5 P0 release-blocker fixes."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk, Generation, LLMResult
from pydantic import PrivateAttr

from src.agentic.api.chat_runner import build_chat_response
from src.agentic.cache.rag_cache import RAGCache
from src.agentic.core.config import Settings
from src.agentic.llm import gateway
from src.agentic.llm.gateway import (
    ModelCircuitBreaker,
    TokenMetricsCallbackHandler,
    _PromptCachedChatOpenAI,
)
from src.agentic.memory import approval_store
from src.agentic.memory.data_lifecycle import purge_user_data
from src.agentic.memory.redis_clients import init_redis_clients
from src.agentic.memory.redis_saver import RedisSaver
from src.agentic.orchestrator.state import Plan, Step
from src.agentic.rag.docstore import docstore_redis_key, purge_docstore_for_partition
from src.agentic.rag.ingestion import _delete_point_ids, delete_source
from src.agentic.safety.guardrails import GuardrailManager


class _FakeStrictSettings(Settings):
    pass


# ---------------------------------------------------------------------------
# 1. Circuit breaker: single routing decision per request & HALF_OPEN exit
# ---------------------------------------------------------------------------


class _StreamingBreakerModel(_PromptCachedChatOpenAI):
    _calls: int = PrivateAttr(default=0)
    _seen_models: list[str | None] = PrivateAttr(default_factory=list)

    def _stream(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any):
        kwargs = self._apply_runtime_breaker(kwargs)
        self._calls += 1
        self._seen_models.append(kwargs.get("model"))
        yield ChatGenerationChunk(message=AIMessageChunk(content="ok"))

    async def _astream(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any):
        kwargs = await self._apply_runtime_breaker_async(kwargs)
        self._calls += 1
        self._seen_models.append(kwargs.get("model"))
        yield ChatGenerationChunk(message=AIMessageChunk(content="ok"))


@pytest.mark.asyncio
async def test_streaming_ainvoke_evaluates_breaker_once_for_half_open_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    breaker = ModelCircuitBreaker(failure_threshold=1, recovery_time_seconds=10.0)
    breaker.record_failure("reasoning-llm")
    breaker.last_failure_time["reasoning-llm"] = time.time() - 15.0
    monkeypatch.setattr(gateway, "_circuit_breaker", breaker)
    monkeypatch.setattr(gateway, "_validate_fallback_alias", lambda settings, alias: "fast-llm")

    model = _StreamingBreakerModel(
        model="reasoning-llm",
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
        streaming=True,
        temperature=0.0,
    )
    model._breaker_alias = "reasoning-llm"
    model._cache_alias = "reasoning-llm"
    model._cache_enabled = False

    # First request in HALF_OPEN must probe the primary in _astream rather than
    # consuming the probe in ainvoke and falling back in _astream.
    await model.ainvoke([HumanMessage(content="hello")])
    assert model._seen_models == [None]


def test_half_open_probe_proxy_fallback_trips_back_to_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    breaker = ModelCircuitBreaker(failure_threshold=1, recovery_time_seconds=10.0)
    breaker.state["fast-llm"] = "HALF_OPEN"
    breaker.probe_in_flight["fast-llm"] = True
    monkeypatch.setattr(gateway, "_circuit_breaker", breaker)

    handler = TokenMetricsCallbackHandler("fast-llm")
    fallback_result = LLMResult(
        generations=[[Generation(text="backup", generation_info={"model_name": "llama-chat-backup"})]]
    )
    handler._record_success(fallback_result)
    assert breaker.current_state("fast-llm") == "OPEN"
    assert breaker.probe_in_flight["fast-llm"] is False


# ---------------------------------------------------------------------------
# 2. RedisSaver: strict mode must raise; non-strict reconnects
# ---------------------------------------------------------------------------


def test_init_redis_clients_raises_in_strict_env_when_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "src.agentic.memory.redis_clients.get_settings",
        lambda: SimpleNamespace(environment="production", checkpoint_async_force_new=False),
    )
    with pytest.raises(RuntimeError, match="RedisSaver"):
        init_redis_clients("redis://127.0.0.1:59999/0", 60, strict=True)


def test_redis_saver_reconnects_when_redis_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = {"count": 0}
    fake_sync = MagicMock()
    fake_async = MagicMock()

    def _fake_init(url: str, ttl: int, *, strict: bool | None = None):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return None, None
        return fake_sync, fake_async

    monkeypatch.setattr("src.agentic.memory.redis_saver.init_redis_clients", _fake_init)
    saver = RedisSaver(redis_url="redis://localhost:6379/0", ttl_seconds=60)
    assert saver.is_redis_active is False

    saver._last_reconnect_attempt = 0.0
    saver._ensure_redis_clients()
    assert saver.is_redis_active is True
    assert saver._redis_client is fake_sync


# ---------------------------------------------------------------------------
# 3. Citation gate in ChatResponse.steps[].output
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_build_chat_response_blocks_uncited_rag_step_output() -> None:
    plan = Plan(
        goal="Check policy",
        steps=[
            Step(
                id="step-1",
                agent="rag",
                description="Retrieve policy",
                input_query="Check policy",
                status="completed",
                output="Uncited secret policy text without structured citations.",
            )
        ],
    )
    resp = await build_chat_response(
        thread_id="t-1",
        owner_id="u-1",
        final_state={"plan": plan, "final_answer": "**Manual Review Required**"},
        state_snapshot=SimpleNamespace(next=None, tasks=[]),
        guardrails=GuardrailManager(),
    )
    assert len(resp.steps) == 1
    assert "Uncited secret policy text" not in resp.steps[0].output
    assert "Manual Review Required" in resp.steps[0].output


# ---------------------------------------------------------------------------
# 4. Data purge: docstore.json, Redis mirror, approval_store, _delete_point_ids
# ---------------------------------------------------------------------------


def test_purge_docstore_for_partition_cleans_local_and_redis(tmp_path: Path) -> None:
    from llama_index.core.schema import TextNode
    from llama_index.core.storage.docstore import SimpleDocumentStore

    persist_dir = tmp_path / "index"
    persist_dir.mkdir(parents=True)
    docstore = SimpleDocumentStore()
    n1 = TextNode(id_="node-user-1", text="user secret", metadata={"owner_id": "u1", "tenant_id": "t1"})
    n2 = TextNode(id_="node-other", text="other doc", metadata={"owner_id": "u2", "tenant_id": "t1"})
    docstore.add_documents([n1, n2])
    docstore.persist(persist_path=str(persist_dir / "docstore.json"))

    redis_hash: dict[str, str] = {
        "node-user-1": json.dumps({"text": "user secret", "metadata": {"owner_id": "u1", "tenant_id": "t1"}}),
        "node-other": json.dumps({"text": "other doc", "metadata": {"owner_id": "u2", "tenant_id": "t1"}}),
    }

    class _FakeCacheRedis:
        def scan_iter(self, match: str, count: int = 100):
            return [docstore_redis_key(persist_dir)]

        def hscan_iter(self, key: str, count: int = 500):
            return list(redis_hash.items())

        def hdel(self, key: str, *fields: str) -> int:
            removed = 0
            for f in fields:
                if f in redis_hash:
                    del redis_hash[f]
                    removed += 1
            return removed

    settings = Settings(enable_redis_cache=True, redis_url="redis://localhost:6379/0")
    deleted = purge_docstore_for_partition(
        persist_dir=persist_dir,
        user_id="u1",
        tenant_id="t1",
        purge_tenant_corpus=False,
        dry_run=False,
        settings=settings,
        redis_client=_FakeCacheRedis(),
    )
    assert deleted == 1
    reloaded = SimpleDocumentStore.from_persist_dir(persist_dir=str(persist_dir))
    assert "node-user-1" not in reloaded.docs
    assert "node-other" in reloaded.docs
    assert "node-user-1" not in redis_hash
    assert "node-other" in redis_hash


@pytest.mark.asyncio
async def test_purge_user_data_removes_pending_approvals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.agentic.memory.approval_store._client", lambda: None)
    approval_store._LOCAL.clear()
    approval_store.save_pending_approval(
        {
            "tenant_id": "t1",
            "thread_id": "thread-1",
            "owner_id": "u1",
            "tool": "shell",
            "args": {"cmd": "secret"},
        }
    )
    approval_store.save_pending_approval(
        {
            "tenant_id": "t1",
            "thread_id": "thread-2",
            "owner_id": "u2",
            "tool": "shell",
            "args": {"cmd": "keep"},
        }
    )

    fake_registry = MagicMock()
    fake_registry.threads_for_owner = MagicMock(return_value=[])

    async def _threads_for_owner(*args: Any, **kwargs: Any) -> list[str]:
        return []

    fake_registry.threads_for_owner = _threads_for_owner
    fake_registry.forget_local = AsyncMock(return_value=None)
    monkeypatch.setattr("src.agentic.memory.data_lifecycle.get_thread_registry", lambda: fake_registry)

    fake_store = MagicMock()
    fake_store.list_by_user.return_value = []
    fake_store.delete_by_user.return_value = 0

    fake_redis = MagicMock()
    fake_redis.scan_iter.return_value = []

    report = await purge_user_data(
        "u1",
        tenant_id="t1",
        long_term_store=fake_store,
        redis_client=fake_redis,
    )
    assert report.redis_keys_deleted >= 1
    assert approval_store.get_pending_approval("t1", "thread-1") is None
    assert approval_store.get_pending_approval("t1", "thread-2") is not None
    monkeypatch.setattr("src.agentic.memory.approval_store._client", lambda: None)
    approval_store._LOCAL.clear()


def test_delete_point_ids_failure_retains_pending_ids_in_manifest(tmp_path: Path) -> None:
    persist_dir = tmp_path / "index"
    persist_dir.mkdir(parents=True)
    manifest_path = persist_dir / "ingestion_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "sources": {"doc.txt": ["id-1", "id-2"]},
                "source_hashes": {"doc.txt": "abc"},
            }
        ),
        encoding="utf-8",
    )

    failing_store = MagicMock()
    failing_store.delete_nodes.side_effect = RuntimeError("qdrant timeout")
    assert _delete_point_ids(failing_store, ["id-1"]) is False

    delete_source(
        "doc.txt",
        index_persist_dir=str(persist_dir),
        vector_store=failing_store,
    )
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(saved.get("pending_delete_ids", [])) == {"id-1", "id-2"}


# ---------------------------------------------------------------------------
# 5. RAG cache generation race
# ---------------------------------------------------------------------------


def test_rag_cache_skips_write_if_generation_advanced_during_compute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gen_store: dict[str, str] = {}

    class _FakeInvRedis:
        def get(self, key: str) -> str | None:
            return gen_store.get(key)

        def incr(self, key: str) -> int:
            val = int(gen_store.get(key, "0")) + 1
            gen_store[key] = str(val)
            return val

        def publish(self, channel: str, msg: str) -> int:
            return 1

    monkeypatch.setattr(
        "src.agentic.cache.rag_cache.get_settings",
        lambda: Settings(enable_rag_cache=True, enable_semantic_cache=True, enable_redis_cache=False),
    )
    cache = RAGCache()
    monkeypatch.setattr(cache, "_invalidation_client", lambda: _FakeInvRedis())
    cache.set_embed_fn(lambda text: [1.0, 0.0, 0.0])

    def _compute_and_mutate() -> str:
        # Simulate document ingestion/invalidation occurring mid-retrieval.
        cache.publish_invalidation("doc-1", "policy.pdf", tenant_id="t1")
        return "stale result"

    result = cache.get_or_compute(
        "what is the policy?",
        _compute_and_mutate,
        metadata={"tenant_id": "t1"},
        scope='{"tenant_id": "t1"}',
    )
    assert result == "stale result"
    assert cache.get("what is the policy?", scope='{"tenant_id": "t1"}') is None
    assert (
        cache.get_semantic("what is the policy?", scope='{"tenant_id": "t1"}')
        is None
    )
