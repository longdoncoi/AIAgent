from threading import RLock
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from llama_index.core.schema import TextNode
from pydantic import ValidationError

from src.agentic.a2a.executor import A2ATaskPayload, A2ATaskRequest, _valid_s2s_token
from src.agentic.api.middleware import SlidingWindowRateLimiter
from src.agentic.cache.rag_invalidation import RAGInvalidationManager
from src.agentic.core.schemas import ChatRequest
from src.agentic.llm.gateway import (
    ModelCircuitBreaker,
    TokenMetricsCallbackHandler,
    _circuit_breaker,
)
from src.agentic.orchestrator.nodes.finalize import finalize_node
from src.agentic.orchestrator.nodes.planner import _format_recent_history
from src.agentic.orchestrator.state import AgentState, Plan, Step
from src.agentic.rag.ingestion import _attach_security_metadata
from src.agentic.rag.retriever import HybridRetriever


def test_half_open_probe_is_not_claimed_by_a_second_breaker_check() -> None:
    breaker = ModelCircuitBreaker(failure_threshold=1, recovery_time_seconds=60.0)
    breaker.record_failure("reasoning-llm")
    breaker.last_failure_time["reasoning-llm"] -= 61.0

    assert breaker.should_fallback("reasoning-llm") is False
    assert breaker.current_state("reasoning-llm") == "HALF_OPEN"
    assert breaker.should_fallback("reasoning-llm") is True

    breaker.record_success("reasoning-llm")
    assert breaker.current_state("reasoning-llm") == "CLOSED"


def test_quota_429_does_not_trip_shared_model_breaker() -> None:
    alias = "review-test-429"
    callback = TokenMetricsCallbackHandler(model_alias=alias)
    error = SimpleNamespace(status_code=429)

    for _ in range(_circuit_breaker.failure_threshold + 1):
        callback._record_error(error)

    assert _circuit_breaker.current_state(alias) == "CLOSED"


def test_planner_history_contains_recent_user_and_assistant_turns() -> None:
    history = _format_recent_history(
        [HumanMessage(content="first"), AIMessage(content="answer"), HumanMessage(content="follow-up")]
    )

    assert "User: first" in history
    assert "Assistant: answer" in history
    assert "User: follow-up" in history


def test_keyword_score_filters_before_top_k() -> None:
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.settings = SimpleNamespace(
        require_embedding_service=True,
        is_production=False,
        environment="staging",
        enforce_rag_rbac=False,
    )
    permitted = TextNode(text="MFA policy for tenant a", metadata={"tenant_id": "tenant-a"})
    foreign = TextNode(text="MFA policy for tenant b", metadata={"tenant_id": "tenant-b"})
    retriever._get_bm25_corpus = lambda tenant_id=None: (
        [permitted, foreign],
        [["mfa", "policy"], ["mfa", "policy"]],
        SimpleNamespace(get_scores=lambda _terms: [0.1, 10.0]),
    )

    results = retriever.keyword_score(
        "MFA policy", top_k=1, filters={"tenant_id": "tenant-a"}
    )

    assert len(results) == 1
    assert results[0].node is permitted


def test_ingestion_can_stamp_owner_id() -> None:
    from llama_index.core import Document

    document = Document(text="private", metadata={})
    _attach_security_metadata([document], "tenant-a", owner_id="alice")

    assert document.metadata["tenant_id"] == "tenant-a"
    assert document.metadata["owner_id"] == "alice"


def test_request_metadata_is_bounded_before_persistence() -> None:
    with pytest.raises(ValidationError):
        ChatRequest(metadata={f"k{index}": "x" for index in range(65)})
    with pytest.raises(ValidationError):
        A2ATaskRequest(
            task_id="t1",
            target_agent="rag",
            payload=A2ATaskPayload(instruction="q"),
            metadata={"bad key": "x"},
        )


def test_strict_s2s_auth_uses_service_specific_token(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = SimpleNamespace(
        s2s_internal_token="legacy",
        s2s_accepted_tokens=[],
        s2s_service_tokens={"supervisor": "supervisor-secret"},
        is_strict_environment=True,
    )
    monkeypatch.setattr("src.agentic.a2a.executor.get_settings", lambda: settings)

    assert _valid_s2s_token("supervisor-secret", "supervisor") is True
    assert _valid_s2s_token("legacy", "supervisor") is False
    assert _valid_s2s_token("supervisor-secret", "unknown") is False


def test_rag_invalidation_is_tenant_scoped() -> None:
    cache = SimpleNamespace(
        _lock=RLock(),
        _cache={
            "a": (1.0, "result", {"tenant_id": "tenant-a", "source": "doc"}),
            "b": (1.0, "result", {"tenant_id": "tenant-b", "source": "doc"}),
        },
        _semantic_entries=[],
        _redis_client=None,
        _source_matches=lambda source, metadata, result, *args: source in str(metadata.get("source")),
    )

    removed = RAGInvalidationManager(cache).invalidate_by_source("doc", tenant_id="tenant-a")

    assert removed == 1
    assert "a" not in cache._cache
    assert "b" in cache._cache


def test_ip_rate_limit_is_separate_from_authenticated_limit() -> None:
    limiter = SlidingWindowRateLimiter(limit_per_minute=1, ip_limit_per_minute=2)

    assert limiter.is_allowed("tenant:tenant-a:user-a")[0] is True
    assert limiter.is_allowed("tenant:tenant-a:user-a")[0] is False
    assert limiter.is_allowed("ip:203.0.113.1")[0] is True
    assert limiter.is_allowed("ip:203.0.113.1")[0] is True
    assert limiter.is_allowed("ip:203.0.113.1")[0] is False


@pytest.mark.asyncio
async def test_unresolved_reflection_forces_manual_review() -> None:
    state = AgentState(
        plan=Plan(
            goal="answer",
            steps=[
                Step(
                    id="step_1",
                    agent="chat",
                    description="answer",
                    input_query="answer",
                    status="completed",
                    output="unverified output",
                )
            ],
        ),
        reflection_notes=["UNRESOLVED (score=0.2, budget exhausted): insufficient evidence"],
        # The Reflector sets this typed flag on the same path that emits the
        # UNRESOLVED note; Finalize no longer infers review from note text.
        review_required=True,
    )

    result = await finalize_node(state)

    assert result["degraded"] is True
    assert "Manual Review Required" in result["final_answer"]
