"""Regression tests for the 2026-12 static review P0/P1 findings.

Covered:
* P0-1: finalization is gated by a typed review flag, never by stale notes.
* P0-2: RAG invalidation state uses the dedicated state Redis and reconnects.
* P0-3: Temporal dispatch signs the exact A2A context it sends.
* RTBF: cache entries written through get_or_compute carry owner/tenant tags.
* Per-request (non-sticky) RAG degradation reporting.
"""

from __future__ import annotations

import base64
import fnmatch
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from langchain_core.messages import AIMessage

from src.agentic.a2a.client import A2AClient
from src.agentic.a2a.executor import A2ATaskPayload, A2ATaskRequest
from src.agentic.a2a.identity import verify_request
from src.agentic.cache import rag_cache as rag_cache_mod
from src.agentic.cache.rag_cache import RAGCache
from src.agentic.cache.rag_cache_support import (
    RAG_INVALIDATION_GENERATION_KEY,
    RAG_INVALIDATION_LATEST_KEY,
)
from src.agentic.core.config import Settings
from src.agentic.orchestrator.nodes import dispatch as dispatch_mod
from src.agentic.orchestrator.nodes import finalize as finalize_mod
from src.agentic.orchestrator.nodes import reflector as refl_mod
from src.agentic.orchestrator.state import AgentState, Plan, Step
from src.agentic.rag.retriever import HybridRetriever


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


@pytest.fixture
def signing_settings() -> Settings:
    private_key = Ed25519PrivateKey.generate()
    return Settings(
        environment="test",
        approval_private_key=_b64(private_key.private_bytes_raw()),
        approval_public_key=_b64(private_key.public_key().public_bytes_raw()),
        use_temporal_dispatch=True,
        allow_local_agent_fallback=False,
    )


def _plan_with_output(output: str = "answer") -> Plan:
    return Plan(
        goal="answer the question",
        steps=[
            Step(
                id="step_1",
                agent="chat",
                description="answer",
                input_query="answer",
                status="completed",
                output=output,
            )
        ],
    )


# ---------------------------------------------------------------------------
# P0-1: typed finalization gate
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_finalize_does_not_veto_pass_after_historical_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = AgentState(
        plan=_plan_with_output("verified answer"),
        reflection_notes=[
            "RETRY_REQUIRED (score=0.30): first attempt was degraded and poor",
            "PASSED (score=0.95): verified on the retry",
        ],
        reflection_count=2,
        review_required=False,
    )
    fake_llm = SimpleNamespace(
        ainvoke=AsyncMock(return_value=AIMessage(content="Synthesized answer [step_1]."))
    )
    monkeypatch.setattr(finalize_mod, "get_llm", lambda **_kwargs: fake_llm)
    monkeypatch.setattr(finalize_mod, "consolidate_session_memory", AsyncMock(return_value=None))

    result = await finalize_mod.finalize_node(state)

    assert "Manual Review Required" not in result["final_answer"]
    assert result.get("degraded") is not True


@pytest.mark.asyncio
async def test_finalize_requires_review_when_typed_flag_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = AgentState(
        plan=_plan_with_output("unverified answer"),
        reflection_notes=["PASSED (score=0.99): looks fine"],
        review_required=True,
    )
    monkeypatch.setattr(finalize_mod, "consolidate_session_memory", AsyncMock(return_value=None))

    result = await finalize_mod.finalize_node(state)

    assert result["degraded"] is True
    assert "Manual Review Required" in result["final_answer"]


@pytest.mark.asyncio
async def test_reflector_pass_clears_previous_review_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeStructuredLLM:
        async def ainvoke(self, _prompt: Any) -> Any:
            return refl_mod.ReflectionEvaluation(
                passed=True, confidence_score=0.95, critique="verified", action="proceed"
            )

    class _FakeJudge:
        def with_structured_output(self, _cls: Any) -> _FakeStructuredLLM:
            return _FakeStructuredLLM()

    monkeypatch.setattr(refl_mod, "get_llm", lambda **_kwargs: _FakeJudge())
    state = AgentState(
        plan=_plan_with_output("verified answer"),
        reflection_notes=["REPLAN_REQUIRED (score=0.1): earlier attempt failed"],
        reflection_count=1,
        review_required=True,
    )

    delta = await refl_mod.reflector_node(state)

    assert delta["reflection_action"] == "finalize"
    assert delta["review_required"] is False
    assert delta["degraded"] is False


# ---------------------------------------------------------------------------
# P0-2: state Redis owns invalidation generation
# ---------------------------------------------------------------------------
class _FakePipeline:
    """Minimal pipeline supporting the delete-and-execute invalidation path."""

    def __init__(self, redis: _FakeRedis) -> None:
        self._redis = redis
        self._keys: list[str] = []

    def delete(self, key: str) -> None:
        self._keys.append(key)

    def execute(self) -> list[int]:
        return [self._redis.delete(key) for key in self._keys]


class _FakeRedis:
    """Minimal synchronous Redis double for cache/invalidation tests."""

    def __init__(self) -> None:
        self.store: dict[str, Any] = {}
        self.lists: dict[str, list[Any]] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.published: list[tuple[str, str]] = []

    def ping(self) -> bool:
        return True

    def get(self, key: str) -> Any:
        return self.store.get(key)

    def mget(self, keys: list[str]) -> list[Any]:
        return [self.store.get(key) for key in keys]

    def set(self, key: str, value: Any, ex: int | None = None, nx: bool = False) -> bool:
        if nx and key in self.store:
            return False
        self.store[key] = value
        return True

    def incr(self, key: str) -> int:
        self.store[key] = int(self.store.get(key) or 0) + 1
        return int(self.store[key])

    def delete(self, key: str) -> int:
        return 1 if self.store.pop(key, None) is not None else 0

    def ttl(self, key: str) -> int:
        return 60

    def publish(self, channel: str, message: str) -> int:
        self.published.append((channel, message))
        return 1

    def rpush(self, key: str, value: Any) -> int:
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    def ltrim(self, key: str, start: int, end: int) -> bool:
        items = self.lists.get(key, [])
        self.lists[key] = items[start:] if end == -1 else items[start : end + 1]
        return True

    def lrange(self, key: str, start: int, end: int) -> list[Any]:
        items = self.lists.get(key, [])
        return items[start:] if end == -1 else items[start : end + 1]

    def scan_iter(self, match: str | None = None, count: int | None = None) -> Any:
        for key in list(self.store):
            if match is None or fnmatch.fnmatch(str(key), match):
                yield key

    def zadd(self, key: str, mapping: dict[str, float]) -> int:
        bucket = self.zsets.setdefault(key, {})
        bucket.update({str(k): float(v) for k, v in mapping.items()})
        return len(mapping)

    def zremrangebyscore(self, key: str, min_score: float | str, max_score: float | str) -> int:
        bucket = self.zsets.get(key)
        if not bucket:
            return 0
        lo = float("-inf") if min_score == "-inf" else float(min_score)
        hi = float("inf") if max_score == "+inf" else float(max_score)
        to_remove = [m for m, s in bucket.items() if lo <= s <= hi]
        for m in to_remove:
            bucket.pop(m, None)
        return len(to_remove)

    def zrangebyscore(self, key: str, min_score: float | str, max_score: float | str) -> list[str]:
        bucket = self.zsets.get(key, {})
        lo = float("-inf") if min_score == "-inf" else float(min_score)
        hi = float("inf") if max_score == "+inf" else float(max_score)
        return [m for m, s in sorted(bucket.items(), key=lambda kv: kv[1]) if lo <= s <= hi]

    def zrem(self, key: str, *members: str) -> int:
        bucket = self.zsets.get(key, {})
        return sum(1 for m in members if bucket.pop(str(m), None) is not None)

    def pipeline(self) -> _FakePipeline:
        return _FakePipeline(self)


def test_rag_invalidation_generation_uses_state_redis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_client = _FakeRedis()
    state_client = _FakeRedis()
    clients = {
        "redis://cache:6379/0": cache_client,
        "redis://state:6379/0": state_client,
    }

    def _fake_get_redis_client(url: str) -> Any:
        return clients.get(url)

    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", _fake_get_redis_client)

    cache = RAGCache(
        max_entries=10,
        default_ttl=60,
        redis_url="redis://cache:6379/0",
        state_redis_url="redis://state:6379/0",
        enable_redis=True,
    )

    assert cache._invalidation_client() is state_client

    generation = cache.publish_invalidation("doc-1", "policy.md")
    assert generation == 1
    assert state_client.store["rag_cache:invalidation:generation"] == 1
    assert "rag_cache:invalidation:generation" not in cache_client.store

    # Cache values still live on the evictable cache instance.
    cache.set("some query", "some answer")
    assert any(key.startswith("rag_cache:") for key in cache_client.store)


def test_get_rag_cache_wires_dedicated_state_redis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_client = _FakeRedis()
    state_client = _FakeRedis()
    settings = Settings(
        environment="test",
        redis_url="redis://cache:6379/0",
        redis_state_url="redis://state:6379/0",
        enable_redis_cache=True,
    )

    def _fake_get_redis_client(url: str) -> Any:
        return {
            "redis://cache:6379/0": cache_client,
            "redis://state:6379/0": state_client,
        }.get(url)

    monkeypatch.setattr(rag_cache_mod, "get_settings", lambda: settings)
    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", _fake_get_redis_client)
    monkeypatch.setattr(rag_cache_mod, "_rag_cache_instance", None)

    cache = rag_cache_mod.get_rag_cache()

    assert cache._invalidation_client() is state_client


def test_rag_cache_reconnects_after_startup_ping_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recovered = _FakeRedis()
    attempts = {"count": 0}

    def _fake_get_redis_client(_url: str) -> Any:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise ConnectionError("redis starting up")
        return recovered

    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", _fake_get_redis_client)

    cache = RAGCache(redis_url="redis://cache:6379/0", enable_redis=True)
    assert cache._redis_client is None

    cache._redis_reconnect_interval = 0.0
    cache.set("recover me", "value")

    assert cache._redis_client is recovered
    assert attempts["count"] >= 2


def test_rag_cache_reconnects_state_redis_after_startup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_client = _FakeRedis()
    state_client = _FakeRedis()
    state_attempts = {"count": 0}

    def _fake_get_redis_client(url: str) -> Any:
        if url == "redis://state:6379/0":
            state_attempts["count"] += 1
            if state_attempts["count"] == 1:
                raise ConnectionError("state redis starting up")
            return state_client
        return cache_client

    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", _fake_get_redis_client)

    cache = RAGCache(
        redis_url="redis://cache:6379/0",
        state_redis_url="redis://state:6379/0",
        enable_redis=True,
    )
    # Startup ping failed; the state backend is retried on the next use.
    assert cache._invalidation_client() is None

    cache._redis_reconnect_interval = 0.0
    assert cache._invalidation_client() is state_client


def test_invalidation_manager_scopes_source_owner_and_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeRedis()
    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", lambda _url: client)
    cache = RAGCache(
        max_entries=10,
        default_ttl=60,
        redis_url="redis://cache:6379/0",
        enable_redis=True,
    )

    cache.set_semantic(
        "acme policy question",
        "acme answer",
        top_k=3,
        metadata={"source": "policy.md", "tenant_id": "acme", "owner_id": "alice"},
    )
    cache.set(
        "public policy question",
        "public answer",
        metadata={"source": "policy.md", "tenant_id": "public"},
    )

    # Tenant-scoped source invalidation must leave another tenant's entry warm.
    removed = cache._invalidation.invalidate_by_source("policy.md", tenant_id="acme")
    assert removed >= 1
    assert len(cache._cache) == 1

    cache.set_semantic(
        "alice secret question",
        "alice answer",
        top_k=3,
        metadata={"owner_id": "alice", "tenant_id": "acme"},
    )
    assert cache._invalidation.invalidate_by_owner("alice", "acme") >= 1
    assert cache._invalidation.invalidate_by_owner("", None) == 0
    assert cache.invalidate_or_noop("no-such-source") == 0
    assert cache.invalidate_document("no-such-doc") == 0

    callback_calls: list[tuple[str, str, int]] = []
    cache.register_invalidation_callback(
        lambda doc_id, file_path, generation: callback_calls.append((doc_id, file_path, generation))
    )

    def _boom(*_args: object) -> None:
        raise RuntimeError("callback boom")

    cache.register_invalidation_callback(_boom)

    assert cache._invalidation.publish_invalidation("doc-1", "policy.md", tenant_id="acme") == 1

    # A remote event for one tenant only evicts that tenant's entries.
    client.store[RAG_INVALIDATION_GENERATION_KEY] = 2
    client.store[RAG_INVALIDATION_LATEST_KEY] = json.dumps(
        {
            "doc_id": "doc-1",
            "file_path": "policy.md",
            "tenant_id": "acme",
            "generation": 2,
        }
    )
    assert cache.check_invalidation_generation() == 2

    # An untagged event clears local caches and purges older L2 values.
    client.store[RAG_INVALIDATION_GENERATION_KEY] = 3
    client.store[RAG_INVALIDATION_LATEST_KEY] = json.dumps(
        {"doc_id": "doc-2", "file_path": "other.md", "generation": 3}
    )
    assert cache.check_invalidation_generation() == 3
    assert callback_calls

    # No generation key: keep the last observed value.
    client.store.pop(RAG_INVALIDATION_GENERATION_KEY)
    assert cache.check_invalidation_generation() == 3
    # A generation at or below the local value is a no-op.
    client.store[RAG_INVALIDATION_GENERATION_KEY] = 3
    assert cache.check_invalidation_generation() == 3

    from redis.exceptions import RedisError

    client.incr = lambda _key: (_ for _ in ()).throw(RedisError("redis write failed"))
    assert cache._invalidation.publish_invalidation("doc-3", "other.md") is None
    client.get = lambda _key: (_ for _ in ()).throw(RedisError("redis read failed"))
    assert cache.check_invalidation_generation() is None


# ---------------------------------------------------------------------------
# P0-3: Temporal dispatch must sign the context it actually sends
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_temporal_dispatch_signs_exact_payload_context(
    signing_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _FakeTemporalClient:
        async def execute_workflow(self, _workflow: Any, args: Any, **_kwargs: Any) -> list[str]:
            captured["step"] = args[0]
            return ["sub-agent output"]

    monkeypatch.setattr(dispatch_mod, "get_settings", lambda: signing_settings)
    monkeypatch.setattr("src.agentic.safety.approvals.get_settings", lambda: signing_settings)
    monkeypatch.setattr("src.agentic.a2a.client.get_settings", lambda: signing_settings)
    a2a_client = A2AClient()
    monkeypatch.setattr(dispatch_mod, "get_a2a_client", lambda: a2a_client)

    async def _fake_temporal_client(_settings: Settings) -> _FakeTemporalClient:
        return _FakeTemporalClient()

    monkeypatch.setattr("src.agentic.workflows.client.get_temporal_client", _fake_temporal_client)

    state = AgentState(
        thread_id="thread-1",
        metadata={"tenant_id": "acme", "user_id": "alice", "turn_id": "turn-1"},
        plan=Plan(
            goal="g",
            steps=[
                Step(
                    id="step_1",
                    agent="chat",
                    description="d",
                    input_query="hello",
                    status="pending",
                )
            ],
        ),
    )

    await dispatch_mod.dispatch_node(state)

    step_payload = captured["step"]
    assert step_payload["context"]["request_metadata"]["user_id"] == "alice"

    metadata = dict(step_payload["metadata"])
    rebuilt = A2ATaskRequest(
        task_id=str(step_payload["id"]),
        caller="supervisor",
        target_agent=str(step_payload["agent"]),
        payload=A2ATaskPayload(
            instruction=str(step_payload["instruction"]),
            context=dict(step_payload["context"]),
        ),
        metadata=metadata,
        idempotency_key=str(metadata.get("idempotency_key") or ""),
    )

    # Raises ValueError("InvalidSignature") if the signed context differs from
    # the one the workflow hands to the activity.
    verify_request(rebuilt, signing_settings)


# ---------------------------------------------------------------------------
# RTBF: owner-scoped cache invalidation must find get_or_compute entries
# ---------------------------------------------------------------------------
def test_rtbf_owner_invalidation_matches_computed_entries() -> None:
    cache = RAGCache(max_entries=10, default_ttl=300, enable_redis=False)

    result = cache.get_or_compute(
        "what is alice@example.com entitled to?",
        lambda: "policy answer",
        top_k=3,
        metadata={"owner_id": "alice", "tenant_id": "acme"},
    )

    assert result == "policy answer"
    removed = cache._invalidation.invalidate_by_owner("alice", "acme")
    assert removed >= 1
    assert cache._cache == {}
    assert cache._semantic_entries == []


def test_semantic_entry_does_not_retain_raw_query_pii() -> None:
    cache = RAGCache(max_entries=10, default_ttl=300, enable_redis=False)

    cache.set_semantic(
        "email alice@example.com about the contract",
        "answer",
        domain="general",
        top_k=3,
    )

    stored_query = str(cache._semantic_entries[0]["query"])
    assert "alice@example.com" not in stored_query


# ---------------------------------------------------------------------------
# P2: transient degradation must not stick to every later result
# ---------------------------------------------------------------------------
def test_transient_degraded_reason_does_not_poison_later_retrievals() -> None:
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever._degraded_reasons = ["dense_query_failed"]
    retriever.settings = SimpleNamespace(enable_knowledge_graph=False)
    retriever.keyword_score = lambda *_args, **_kwargs: []  # type: ignore[method-assign]
    retriever._dense_search = (  # type: ignore[method-assign]
        lambda *_args, **_kwargs: []
    )

    result = retriever.retrieve("healthy query")

    assert result.degraded is False
    assert result.degraded_reasons == []
