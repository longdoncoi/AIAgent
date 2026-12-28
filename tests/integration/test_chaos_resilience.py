"""Chaos engineering and resilience integration tests: Failover, Graceful Degradation, and Concurrency."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

from src.agentic.api.middleware import RateLimiterUnavailable, SlidingWindowRateLimiter
from src.agentic.api.queue import _RECLAIM_EXPIRED_JOBS_SCRIPT, ChatExecutionQueue
from src.agentic.cache.prompt_cache import PromptCache
from src.agentic.cache.rag_cache import RAGCache
from src.agentic.core.config import get_settings
from src.agentic.llm.gateway import ModelCircuitBreaker, get_llm
from src.agentic.workflows.rag_workflow import ingest_documents_activity


def test_circuit_breaker_failover_routing():
    """An open breaker swaps only the LiteLLM model alias, never the gateway URL."""
    settings = get_settings()
    cb = ModelCircuitBreaker(failure_threshold=2, recovery_time_seconds=10.0)
    alias = "reasoning-llm"

    # Initially closed
    assert cb.should_fallback(alias) is False

    # Simulate 2 failures
    cb.record_failure(alias)
    cb.record_failure(alias)
    assert cb.should_fallback(alias) is True

    # Temporarily patch global circuit breaker to verify get_llm routing
    import src.agentic.llm.gateway as gw

    orig_cb = gw._circuit_breaker
    try:
        gw._circuit_breaker = cb
        llm = get_llm(alias=alias)
        # Failover still goes through LiteLLM with its credentials; only the
        # per-call router alias changes to the validated llama.cpp backup.
        assert llm.openai_api_base == settings.litellm_base_url
        assert llm.openai_api_key.get_secret_value() == settings.litellm_api_key
        assert llm.model_name == settings.default_reasoning_model
        routed = llm._apply_runtime_breaker({})
        assert routed["model"] == "llama-chat-backup"

        # Record success -> resets to closed on the same singleton instance
        cb.record_success(alias)
        assert cb.should_fallback(alias) is False
        restored = llm._apply_runtime_breaker({})
        assert "model" not in restored
        normal_llm = get_llm(alias=alias)
        assert normal_llm.openai_api_base == settings.litellm_base_url
        assert normal_llm.model_name == settings.default_reasoning_model
    finally:
        gw._circuit_breaker = orig_cb


def test_circuit_breaker_failover_requires_valid_config(tmp_path) -> None:
    """A missing/invalid LiteLLM fallback config must fail loudly, not bypass the router."""
    import src.agentic.llm.gateway as gw

    settings = get_settings()
    cb = ModelCircuitBreaker(failure_threshold=1, recovery_time_seconds=10.0)
    cb.record_failure("reasoning-llm")
    assert cb.should_fallback("reasoning-llm") is True

    # Point the config property at an empty project tree so the fallback entry
    # cannot be validated.
    broken_settings = settings.model_copy(update={"project_root": tmp_path})
    orig_cb = gw._circuit_breaker
    try:
        gw._circuit_breaker = cb
        llm = get_llm(alias="reasoning-llm")
        with (
            patch("src.agentic.llm.gateway.get_settings", return_value=broken_settings),
            pytest.raises(RuntimeError, match="refusing to fall back"),
        ):
            llm._apply_runtime_breaker({})
    finally:
        gw._circuit_breaker = orig_cb


def test_slow_llm_calls_are_bounded_by_timeout_and_retry_budget() -> None:
    """A slow provider must hit the configured timeout, not hang a chat turn."""
    settings = get_settings()
    llm = get_llm(alias="reasoning-llm")
    assert float(llm.request_timeout) == float(settings.llm_request_timeout_seconds)
    assert int(llm.max_retries) == int(settings.llm_max_retries)


class _CrashedWorkerRedis:
    """Simulates a worker that claimed a job then died before recording a deadline."""

    def __init__(self) -> None:
        self.scripts: list[str] = []
        self.deadlines: dict[str, float] = {}

    async def eval(self, script: str, _numkeys: int, *_args: object) -> int:
        self.scripts.append(script)
        return 1

    async def blmove(self, *_args: object) -> bytes:
        return b"job-after-crash"

    async def zadd(self, _key: str, mapping: dict[str, float]) -> int:
        self.deadlines.update(mapping)
        return 1


@pytest.mark.asyncio
async def test_worker_crash_reclaims_job_after_visibility_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crashed worker's in-flight job is reclaimed and re-leased by a new worker."""
    queue = ChatExecutionQueue(local_only=True)
    redis = _CrashedWorkerRedis()
    monkeypatch.setattr(queue, "_use_redis", lambda: True)
    monkeypatch.setattr(queue, "_get_redis", lambda: redis)
    try:
        job_id = await queue.pop_job_id(timeout_seconds=1.0)
        assert job_id == "job-after-crash"
        # The reclaim Lua runs before the blocking pop so an expired lease is
        # never lost, then the new worker records its own visibility deadline.
        assert _RECLAIM_EXPIRED_JOBS_SCRIPT in redis.scripts
        assert redis.deadlines[job_id] > 0
    finally:
        await queue.aclose()


def test_redis_outage_graceful_degradation():
    """Verifies system degrades gracefully to L1 in-memory when Redis is offline or throws errors."""
    # Point to a non-existent port (simulating down/crashed Redis)
    dead_redis_url = "redis://localhost:59999/0"

    # 1. Rate limiter is authoritative: an unreachable Redis fails closed
    # instead of silently degrading to a per-process counter.
    with pytest.raises(RateLimiterUnavailable):
        SlidingWindowRateLimiter(
            limit_per_minute=5, redis_url=dead_redis_url, enable_redis=True
        )

    # 2. Prompt Cache degradation
    pc = PromptCache(redis_url=dead_redis_url, enable_redis=True)
    pc.set_response(model_alias="test-llm", messages=["ping"], temperature=0.1, response="pong")
    res = pc.get_response(model_alias="test-llm", messages=["ping"], temperature=0.1)
    assert res == "pong"
    assert pc.stats["has_redis_backend"] is False

    # 3. RAG Cache degradation
    rc = RAGCache(redis_url=dead_redis_url, enable_redis=True)
    rc.set(query="what is our policy?", result="Company Security Policy v2", top_k=3)
    rag_hit = rc.get(query="what is our policy?", top_k=3)
    assert rag_hit == "Company Security Policy v2"


def test_multithreaded_cache_concurrency_race():
    """Verifies cache thread-safety and lack of deadlocks under high-concurrency contention."""
    cache = PromptCache(max_entries=500)

    def worker(worker_id: int) -> int:
        hits = 0
        for i in range(50):
            key_msg = [f"worker_{worker_id % 5}_msg_{i % 10}"]
            cache.set_response("concurrency-llm", key_msg, 0.2, f"response_{i}")
            val = cache.get_response("concurrency-llm", key_msg, 0.2)
            if val is not None:
                hits += 1
        return hits

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(worker, range(16)))

    assert sum(results) > 0
    assert cache.stats["size"] <= 500


@pytest.mark.asyncio
async def test_temporal_rag_ingest_activity(tmp_path: Path):
    """Verifies that durable RAG ingestion activity executes without unhandled errors."""
    res = await ingest_documents_activity(index_dir=str(tmp_path))
    assert res["status"] == "completed"
    assert "persist_dir" in res
