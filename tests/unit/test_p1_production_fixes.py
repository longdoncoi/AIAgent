"""Regression tests for the nine P1 production fixes (December 2026)."""

from __future__ import annotations

import asyncio
import base64
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from src.agentic.a2a.executor import (
    A2AAgentExecutor,
    A2ATaskPayload,
    A2ATaskRequest,
)
from src.agentic.a2a.identity import sign_request, verify_request
from src.agentic.core import lexical
from src.agentic.core.config import get_settings
from src.agentic.llm import gateway
from src.agentic.llm.gateway import ModelCircuitBreaker, _PromptCachedChatOpenAI
from src.agentic.memory import approval_store, data_lifecycle
from src.agentic.memory.long_term import _validate_user_id
from src.agentic.orchestrator.nodes import planner
from src.agentic.orchestrator.nodes.planner import planner_node
from src.agentic.orchestrator.state import (
    AgentState,
    Plan,
    PlannerPlan,
    PlannerStep,
    Step,
)
from src.agentic.rag import reranker
from src.agentic.tools.servers import code_exec_server as sandbox
from src.agentic.workflows import agent_workflow

# ---------------------------------------------------------------------------
# P1-1: prompt cache is wired to the call sites that can actually use it.
# ---------------------------------------------------------------------------


class _CountingPromptModel(_PromptCachedChatOpenAI):
    """ChatOpenAI test double whose generation count proves cache behaviour."""

    _calls: int = PrivateAttr(default=0)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        self._calls += 1
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=f"answer-{self._calls}"))]
        )


def test_prompt_cache_hits_only_for_plain_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.agentic.cache.prompt_cache import get_prompt_cache

    cache = get_prompt_cache()
    cache.clear()
    model = _CountingPromptModel(
        model="reasoning-llm",
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
        temperature=0.2,
        max_retries=0,
    )
    model._cache_alias = "p1-prompt-cache-alias"
    model._breaker_alias = "p1-prompt-cache-breaker"
    model._cache_enabled = True

    first = model.invoke([HumanMessage(content="deterministic question")])
    second = model.invoke([HumanMessage(content="deterministic question")])
    assert first.content == second.content == "answer-1"
    assert model._calls == 1, "plain invoke/ainvoke must reuse the completion cache"

    # Tool/structured-output calls pass invocation kwargs. Their responses are
    # not plain strings, so they must never be replayed from the cache.
    third = model.invoke([HumanMessage(content="deterministic question")], stop=["\n"])
    assert third.content == "answer-2"
    assert model._calls == 2
    cache.clear()


def test_streaming_flag_no_longer_disables_plain_completion_cache() -> None:
    llm = gateway.get_llm(alias="reasoning-llm", temperature=0.2, streaming=True)
    # ``invoke``/``ainvoke`` still return a complete message even when the
    # instance is configured for streaming; only streamed token delivery and
    # extra invocation kwargs bypass caching now.
    assert llm._should_use_cache({}) is True
    assert llm._should_use_cache({"tools": []}) is False


# ---------------------------------------------------------------------------
# P1-2: breaker state is re-evaluated per call and alias namespaces are raw.
# ---------------------------------------------------------------------------


def test_breaker_half_open_probe_is_released() -> None:
    breaker = ModelCircuitBreaker(failure_threshold=1, recovery_time_seconds=30.0)
    breaker.record_failure("reasoning-llm")
    breaker.last_failure_time["reasoning-llm"] -= 31.0

    assert breaker.should_fallback("reasoning-llm") is False, "first caller owns the probe"
    assert breaker.should_fallback("reasoning-llm") is True, "concurrent callers use fallback"
    breaker.record_success("reasoning-llm")
    assert breaker.current_state("reasoning-llm") == "CLOSED"
    assert breaker.should_fallback("reasoning-llm") is False
    assert breaker.probe_in_flight["reasoning-llm"] is False


def test_get_llm_does_not_freeze_breaker_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    breaker = ModelCircuitBreaker(failure_threshold=1, recovery_time_seconds=300.0)
    monkeypatch.setattr(gateway, "_circuit_breaker", breaker)
    monkeypatch.setattr(
        gateway, "_validate_fallback_alias", lambda settings, alias: "fast-llm"
    )
    settings = get_settings()

    # Graph factories call get_llm once per process. Building the model while
    # the breaker is OPEN must still bind the primary alias.
    breaker.record_failure("reasoning-llm")
    llm = gateway.get_llm(alias="reasoning-llm", temperature=0.1)
    assert llm.model_name == settings.default_reasoning_model

    routed = llm._apply_runtime_breaker({})
    assert routed["model"] == "fast-llm"

    breaker.record_success("reasoning-llm")
    restored = llm._apply_runtime_breaker({})
    assert "model" not in restored
    assert llm.model_name == settings.default_reasoning_model


def test_custom_aliases_keep_separate_cache_and_breaker_namespaces() -> None:
    llm = gateway.get_llm(alias="guardrail-llm", temperature=0.0)
    assert llm._cache_alias == "guardrail-llm"
    assert llm._breaker_alias == "guardrail-llm"
    # Prometheus cardinality stays bounded, but that bucket must not be used
    # as the cache/breaker identity.
    assert gateway._bounded_alias("guardrail-llm") == "other"

    custom = gateway.get_llm(alias="tenant-safety-judge", temperature=0.0)
    assert custom._cache_alias == "tenant-safety-judge"
    assert custom._breaker_alias == "tenant-safety-judge"


# ---------------------------------------------------------------------------
# P1-3: Temporal step budget and Redis idempotency lease cover the real step.
# ---------------------------------------------------------------------------


def test_step_timeout_uses_deadline_and_configured_override() -> None:
    assert agent_workflow._step_timeout_from_metadata({}, "coding") == 300.0
    assert agent_workflow._step_timeout_from_metadata({}, "chat") == 60.0
    remaining = agent_workflow._step_timeout_from_metadata(
        {"deadline_at": time.time() + 45.0}, "coding"
    )
    assert 40.0 <= remaining <= 45.0


@pytest.mark.asyncio
async def test_execute_plan_step_forwards_remaining_budget() -> None:
    client = MagicMock()
    client.call_agent = AsyncMock(
        return_value=SimpleNamespace(status="completed", output="done", error=None)
    )
    with patch.object(agent_workflow, "get_a2a_client", return_value=client):
        out = await agent_workflow.execute_plan_step(
            "coding",
            "step-1",
            "run the suite",
            {"deadline_at": time.time() + 300.0},
        )
    assert out == "done"
    timeout = client.call_agent.await_args.kwargs["timeout"]
    assert 290.0 <= timeout <= 300.0


class _FakeLockRedis:
    def __init__(self) -> None:
        self.set_calls: list[dict[str, object]] = []
        self.eval_calls: list[tuple[str, str, str]] = []

    def set(self, key: str, token: str, nx: bool = False, ex: int | None = None) -> bool:
        self.set_calls.append({"key": key, "token": token, "nx": nx, "ex": ex})
        return True

    def eval(self, script: str, numkeys: int, key: str, token: str, *args: object) -> int:
        self.eval_calls.append((script, key, token))
        return 1


class _TestExecutor(A2AAgentExecutor):
    """Minimal concrete executor used to exercise idempotency helpers in isolation."""

    async def execute(self, context, event_queue) -> None:  # pragma: no cover - not used
        return None

    async def cancel(self, context, event_queue) -> None:  # pragma: no cover - not used
        return None


@pytest.mark.asyncio
async def test_idempotency_lease_outlives_step_budget_and_renews() -> None:
    request = A2ATaskRequest(
        task_id="step-1",
        target_agent="coding",
        payload=A2ATaskPayload(instruction="run"),
        metadata={"deadline_at": time.time() + 300.0},
        idempotency_key="turn-1:step-1",
    )
    executor = _TestExecutor.__new__(_TestExecutor)
    executor._idempotency_lock_renewals = {}
    redis = _FakeLockRedis()
    executor._shared_idempotency_client = lambda: redis  # type: ignore[method-assign]
    executor._get_cached_idempotent_response = AsyncMock(return_value=None)  # type: ignore[method-assign]

    ttl = executor._idempotency_lock_ttl_seconds(request)
    assert ttl >= 355, "lease must outlive the 300s coding budget plus margin"

    no_deadline = request.model_copy(update={"metadata": {}})
    assert executor._idempotency_lock_ttl_seconds(no_deadline) >= 360

    client, token = await executor._acquire_shared_idempotency_lock(
        "cache-key", ttl_seconds=ttl
    )
    assert client is redis and token is not None
    assert redis.set_calls[0]["ex"] == ttl
    assert len(executor._idempotency_lock_renewals) == 1

    await executor._release_shared_idempotency_lock(client, "cache-key", token)
    assert not executor._idempotency_lock_renewals
    assert redis.eval_calls, "release must delete the lease with an owner check"


# ---------------------------------------------------------------------------
# P1-4: delegated capability fields are bound by the envelope signature.
# ---------------------------------------------------------------------------


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _signing_settings() -> SimpleNamespace:
    private = Ed25519PrivateKey.generate()
    return SimpleNamespace(
        approval_private_key=_b64(private.private_bytes_raw()),
        approval_public_key=_b64(private.public_key().public_bytes_raw()),
        approval_key_id="test-kid",
        approval_previous_public_keys={},
        delegated_worker_private_key=None,
        delegated_worker_public_key=None,
        delegated_worker_key_id=None,
    )


def _signed_request() -> tuple[A2ATaskRequest, SimpleNamespace]:
    request = A2ATaskRequest(
        task_id="step-1",
        target_agent="coding",
        payload=A2ATaskPayload(instruction="inspect"),
        metadata={
            "tenant_id": "tenant-a",
            "owner_id": "alice",
            "approved_tool_call": {
                "tool_name": "repo_read_file",
                "arguments": {"path": "src/agentic/core/config.py"},
            },
            "approved_args_digests": ["d" * 64],
        },
        idempotency_key="turn-1:step-1",
    )
    settings = _signing_settings()
    sign_request(request, settings, ttl_seconds=300)
    return request, settings


def test_capability_fields_are_signed_and_tamper_evident() -> None:
    request, settings = _signed_request()
    verify_request(request, settings, consume_nonce=False)

    request.metadata["approved_tool_call"] = {
        "tool_name": "repo_read_file",
        "arguments": {"path": "../../etc/passwd"},
    }
    with pytest.raises(InvalidSignature):
        verify_request(request, settings, consume_nonce=False)


def test_approval_token_and_digests_are_signed() -> None:
    request, settings = _signed_request()
    request.metadata["approved_args_digests"] = ["e" * 64]
    with pytest.raises(InvalidSignature):
        verify_request(request, settings, consume_nonce=False)

    request, settings = _signed_request()
    request.metadata["approval_token"] = "forged"
    with pytest.raises(InvalidSignature):
        verify_request(request, settings, consume_nonce=False)


def test_approval_grant_rejects_invalid_tenant_id() -> None:
    from src.agentic.safety.approvals import issue_approval_grant

    with pytest.raises(ValueError, match="Invalid tenant_id"):
        issue_approval_grant(
            step_id="step-1",
            fingerprint="f" * 64,
            owner_id="alice",
            agent_name="coding",
            tenant_id="tenant/invalid",
        )


# ---------------------------------------------------------------------------
# P1-5: Auth0/federated subjects remain valid LTM/RTBF identifiers.
# ---------------------------------------------------------------------------


def test_federated_user_ids_are_accepted_everywhere() -> None:
    for user_id in ("auth0|123", "google-oauth2|456", "user@example.com"):
        _validate_user_id(user_id)
        assert data_lifecycle._validate_identifier(user_id, "user_id") == user_id

    for invalid in ("", "a b", "a'; DROP TABLE users", "../escape"):
        with pytest.raises(ValueError):
            _validate_user_id(invalid)
        with pytest.raises(ValueError):
            data_lifecycle._validate_identifier(invalid, "user_id")


# ---------------------------------------------------------------------------
# P1-6: pending approvals live as long as their checkpoints.
# ---------------------------------------------------------------------------


def test_pending_approval_ttl_aligned_with_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    assert settings.approval_pending_ttl_seconds >= 7 * 24 * 3600

    class _Redis:
        def __init__(self) -> None:
            self.ex: int | None = None

        def set(self, key: str, value: str, ex: int | None = None) -> bool:
            self.ex = ex
            return True

    redis = _Redis()
    monkeypatch.setattr(approval_store, "_client", lambda: redis)
    approval_store.save_pending_approval({"tenant_id": "acme", "thread_id": "thread-1"})
    assert redis.ex == settings.approval_pending_ttl_seconds


# ---------------------------------------------------------------------------
# P1-7: Vietnamese short words survive lexical filtering; multilingual model.
# ---------------------------------------------------------------------------


def test_short_vietnamese_terms_are_not_dropped() -> None:
    terms = lexical.lexical_terms("xử lý tỷ lệ lỗi")
    assert {"xử", "lý", "tỷ", "lệ", "lỗi"} <= set(terms)
    assert lexical.lexical_terms("a b c") == []


def test_default_reranker_is_multilingual() -> None:
    assert reranker.DEFAULT_MODEL == "BAAI/bge-reranker-v2-m3"
    assert (
        reranker._MODEL_REVISIONS["BAAI/bge-reranker-v2-m3"]
        == "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    )
    instance = reranker.CrossEncoderReranker(use_neural=False)
    assert instance.model_name == "BAAI/bge-reranker-v2-m3"


# ---------------------------------------------------------------------------
# P1-8: a critiqued plan is not replayed verbatim on replan.
# ---------------------------------------------------------------------------


def _replan_state() -> AgentState:
    return AgentState(
        messages=[HumanMessage(content="hello there", id="m1")],
        last_turn_human_message_id="m1",
        reflection_notes=["the previous answer was wrong"],
        plan=Plan(
            goal="hello there",
            steps=[
                Step(
                    id="step_1",
                    description="Handle conversational query",
                    agent="chat",
                    input_query="hello there",
                    status="completed",
                    output="rejected answer",
                )
            ],
        ),
    )


@pytest.mark.asyncio
async def test_replan_does_not_reuse_critiqued_output() -> None:
    llm = MagicMock()
    llm.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value=PlannerPlan(
            goal="hello there",
            steps=[
                PlannerStep(
                    id="step_1",
                    description="Handle conversational query",
                    agent="chat",
                    input_query="hello there",
                )
            ],
        )
    )
    with patch.object(planner, "get_llm", return_value=llm):
        result = await planner_node(_replan_state())

    step = result["plan"].steps[0]
    assert step.status == "pending"
    assert step.output is None


@pytest.mark.asyncio
async def test_heuristic_replan_does_not_reuse_critiqued_output() -> None:
    with patch.object(planner, "get_llm", side_effect=RuntimeError("model down")):
        result = await planner_node(_replan_state())

    step = result["plan"].steps[0]
    assert result["degraded"] is True
    assert step.status == "pending"
    assert step.output is None


# ---------------------------------------------------------------------------
# P1-9: sandbox output is bounded while reading, not after buffering.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_limited_reports_overflow_without_buffering_more() -> None:
    reader = asyncio.StreamReader()
    reader.feed_data(b"x" * (sandbox._MAX_SANDBOX_LOG_BYTES + 10))
    reader.feed_eof()
    data, truncated = await sandbox._read_limited(
        reader, sandbox._MAX_SANDBOX_LOG_BYTES
    )
    assert len(data) == sandbox._MAX_SANDBOX_LOG_BYTES
    assert truncated is True


class _FakeStreamProcess:
    def __init__(self, stdout: bytes) -> None:
        self.stdout = asyncio.StreamReader()
        self.stdout.feed_data(stdout)
        self.stdout.feed_eof()
        self.stderr = asyncio.StreamReader()
        self.stderr.feed_eof()
        self.returncode = 0
        self.killed = False

    def kill(self) -> None:
        self.killed = True

    async def wait(self) -> int:
        return self.returncode


@pytest.mark.asyncio
async def test_read_limited_collects_multiple_chunks_until_eof() -> None:
    reader = asyncio.StreamReader()

    async def _feed() -> None:
        reader.feed_data(b"hello ")
        await asyncio.sleep(0)
        reader.feed_data(b"world")
        reader.feed_eof()

    feeder = asyncio.create_task(_feed())
    data, truncated = await sandbox._read_limited(reader, 100)
    await feeder
    assert data == b"hello world"
    assert truncated is False


@pytest.mark.asyncio
async def test_communicate_bounded_kills_process_on_log_overflow() -> None:
    process = _FakeStreamProcess(b"y" * (sandbox._MAX_SANDBOX_LOG_BYTES + 1))
    returncode, stdout, stderr = await sandbox._communicate_bounded(
        process, None, timeout=5.0
    )
    assert returncode == 0
    assert len(stdout) == sandbox._MAX_SANDBOX_LOG_BYTES
    assert stderr == b""
    assert process.killed is True
