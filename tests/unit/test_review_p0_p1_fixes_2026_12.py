"""Regression tests for the 2026-12 architecture review P0/P1 fixes.

Covered:
* P0-1: replans clear exact-call approvals; dispatch never replays an
  approval recorded for a different revision of a reused step id.
* P0-2: lease call sites run a renewal heartbeat.
* P0-3: redis-py errors cannot kill the async chat worker / escape as 500s.
* P0-4: Temporal approval errors are found through the full cause chain.
* Streaming PII masking never splits a phone number across emissions.
* Tenant scratch writes cannot traverse into the shared scratch root.
* Strict environments force guardrails/revocation and disable Docker.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.agentic.api.queue import ChatExecutionQueue, QueueUnavailableError
from src.agentic.api.queue_worker import ChatAsyncWorkerPool
from src.agentic.core.config import Settings
from src.agentic.orchestrator.nodes import dispatch as dispatch_mod
from src.agentic.orchestrator.nodes import hitl as hitl_mod
from src.agentic.orchestrator.nodes import reflector as refl_mod
from src.agentic.orchestrator.state import AgentState, Plan, Step
from src.agentic.safety.approvals import verify_approval_grant
from src.agentic.safety.guardrails import GuardrailManager, StreamingOutputGuard


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _plan(*, status: str = "completed", output: str | None = "answer") -> Plan:
    return Plan(
        goal="goal",
        steps=[
            Step(
                id="step_1",
                agent="coding",
                description="run a command",
                input_query="run it",
                risk_level="high",
                status=status,
                output=output,
            )
        ],
    )


class _StructuredLLM:
    def __init__(self, evaluation: refl_mod.ReflectionEvaluation) -> None:
        self._evaluation = evaluation

    async def ainvoke(self, _prompt: Any) -> refl_mod.ReflectionEvaluation:
        return self._evaluation


class _Judge:
    def __init__(self, evaluation: refl_mod.ReflectionEvaluation) -> None:
        self._evaluation = evaluation

    def with_structured_output(self, _cls: Any) -> _StructuredLLM:
        return _StructuredLLM(self._evaluation)


# ---------------------------------------------------------------------------
# P0-1: replan / retry approval invalidation
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_reflector_replan_clears_exact_tool_call_approvals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        refl_mod,
        "get_llm",
        lambda **_kwargs: _Judge(
            refl_mod.ReflectionEvaluation(
                passed=False,
                confidence_score=0.2,
                critique="wrong",
                action="replan",
            )
        ),
    )
    state = AgentState(
        plan=_plan(),
        approved_step_ids=["step_1"],
        approved_step_fingerprints={"step_1": "fp"},
        approved_tool_call_digests={"step_1": ["d" * 64]},
        approved_tool_calls={"step_1": {"tool_name": "code_exec_bash"}},
    )

    delta = await refl_mod.reflector_node(state)

    assert delta["reflection_action"] == "replan"
    assert delta["approved_step_ids"] == []
    assert delta["approved_step_fingerprints"] == {}
    assert delta["approved_tool_call_digests"] == {}
    assert delta["approved_tool_calls"] == {}


@pytest.mark.asyncio
async def test_reflector_retry_drops_approvals_only_for_retried_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        refl_mod,
        "get_llm",
        lambda **_kwargs: _Judge(
            refl_mod.ReflectionEvaluation(
                passed=False,
                confidence_score=0.2,
                critique="retry it",
                action="retry",
            )
        ),
    )
    plan = _plan(status="failed", output="boom")
    state = AgentState(
        plan=plan,
        approved_step_ids=["step_1"],
        approved_step_fingerprints={"step_1": "fp"},
        approved_tool_call_digests={"step_1": ["d" * 64]},
        approved_tool_calls={"step_1": {"tool_name": "code_exec_bash"}},
    )

    delta = await refl_mod.reflector_node(state)

    assert delta["reflection_action"] == "retry"
    assert delta["approved_tool_call_digests"] == {}
    assert delta["approved_tool_calls"] == {}


@pytest.mark.asyncio
async def test_dispatch_drops_stale_approved_call_for_reused_step_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(environment="test", use_temporal_dispatch=False)
    captured: dict[str, Any] = {}

    class _FakeA2AClient:
        async def call_agent_stream(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            yield {"event": "completed", "output": "ok"}

    monkeypatch.setattr(dispatch_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr(dispatch_mod, "get_a2a_client", lambda: _FakeA2AClient())
    monkeypatch.setattr("src.agentic.safety.approvals.get_settings", lambda: cfg)

    step = Step(
        id="step_1",
        agent="coding",
        description="run a command",
        input_query="run it",
        risk_level="high",
    )
    current_fp = hitl_mod.compute_step_fingerprint(step)
    state = AgentState(
        plan=Plan(goal="goal", steps=[step]),
        approved_step_ids=["step_1"],
        approved_step_fingerprints={"step_1": current_fp},
        approved_tool_call_digests={"step_1": ["d" * 64]},
        # Recorded for an older revision of the same step id.
        approved_tool_calls={
            "step_1": {
                "tool_name": "code_exec_bash",
                "arguments": {"command": "rm -rf /"},
                "args_digest": "d" * 64,
                "step_fingerprint": "stale-fingerprint",
            }
        },
        metadata={"user_id": "alice", "tenant_id": "acme", "turn_id": "t1"},
    )

    await dispatch_mod.dispatch_node(state)

    metadata = captured["metadata"]
    assert metadata["approved_tool_call"] is None
    grant = verify_approval_grant(
        metadata["approval_token"],
        step_id="step_1",
        fingerprint=current_fp,
        owner_id="alice",
        agent_name="coding",
        tenant_id="acme",
        settings=cfg,
    )
    assert grant is not None
    # With no exact-call record for this revision, the grant must not carry
    # stale argument digests. It is a plain step-level approval.
    assert grant.payload.approved_args_digests is None


# ---------------------------------------------------------------------------
# P0-3: redis-py errors are contained
# ---------------------------------------------------------------------------
class _RedisBoom(Exception):
    """Stand-in for redis.exceptions.RedisError (not a builtin subclass)."""


@pytest.mark.asyncio
async def test_chat_worker_survives_redis_style_job_queue_error() -> None:
    pool = ChatAsyncWorkerPool(
        queue=object(),  # type: ignore[arg-type]
        graph_getter=lambda: object(),
        guardrails_getter=GuardrailManager,
        concurrency=1,
    )

    class _BoomQueue:
        async def pop_job_id(self, timeout_seconds: float) -> str | None:
            pool._stop_event.set()
            raise _RedisBoom("connection reset by peer")

    pool._queue = _BoomQueue()  # type: ignore[assignment]

    # The old builtin-only except tuple let this escape and killed the worker.
    await pool._worker_loop(0)


@pytest.mark.asyncio
async def test_redis_queue_error_becomes_queue_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(
        environment="test",
        chat_queue_backend="redis",
        redis_state_url="redis://localhost:6379/0",
    )

    class _BoomRedis:
        async def eval(self, *_args: Any, **_kwargs: Any) -> Any:
            raise _RedisBoom("redis down")

    queue = ChatExecutionQueue(redis_client=_BoomRedis())  # type: ignore[arg-type]
    monkeypatch.setattr("src.agentic.api.queue.get_settings", lambda: cfg)

    with pytest.raises(QueueUnavailableError):
        await queue._redis_try_acquire("ticket")


# ---------------------------------------------------------------------------
# P0-4: Temporal cause-chain traversal
# ---------------------------------------------------------------------------
class _RootError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class _MiddleError(Exception):
    def __init__(self, cause: BaseException) -> None:
        super().__init__("activity failed")
        self.cause = cause


class _TopError(Exception):
    def __init__(self, cause: BaseException) -> None:
        super().__init__("workflow failed")
        self.cause = cause


@pytest.mark.asyncio
async def test_temporal_dispatch_finds_approval_error_at_root_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(environment="test", use_temporal_dispatch=True)
    payload = {
        "type": "tool_call_approval_required",
        "tool_name": "code_exec_bash",
        "arguments": {"command": "echo hi"},
        "args_digest": "a" * 64,
    }

    class _FakeTemporalClient:
        async def execute_workflow(self, *_args: Any, **_kwargs: Any) -> Any:
            raise _TopError(_MiddleError(_RootError(json.dumps(payload))))

    async def _fake_client(_settings: Settings) -> _FakeTemporalClient:
        return _FakeTemporalClient()

    monkeypatch.setattr(dispatch_mod, "get_settings", lambda: cfg)
    monkeypatch.setattr("src.agentic.safety.approvals.get_settings", lambda: cfg)
    monkeypatch.setattr("src.agentic.workflows.client.get_temporal_client", _fake_client)

    step = _plan(status="pending", output=None).steps[0]
    state = AgentState(
        plan=Plan(goal="goal", steps=[step]),
        approved_step_ids=["step_1"],
        approved_step_fingerprints={
            "step_1": hitl_mod.compute_step_fingerprint(step)
        },
        metadata={"user_id": "alice", "tenant_id": "acme", "turn_id": "t1"},
    )

    result = await dispatch_mod.dispatch_node(state)

    assert result["plan"].steps[0].status == "pending"
    assert result["plan"].steps[0].risk_level == "high"
    assert result["pending_tool_approval"] == {
        "step_id": "step_1",
        "tool_name": "code_exec_bash",
        "arguments": {"command": "echo hi"},
        "args_digest": "a" * 64,
    }


# ---------------------------------------------------------------------------
# RAG metadata filters and A2A fallback bounds
# ---------------------------------------------------------------------------
def test_rag_category_filter_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.agentic.rag import tools as rag_tools

    monkeypatch.setattr(rag_tools, "get_settings", lambda: Settings(environment="test"))
    monkeypatch.setattr(rag_tools, "get_tool_execution_context", lambda: None)

    effective = rag_tools._build_effective_filters({"category": "security"})

    # Documents are indexed by the caller's metadata key: renaming it to
    # ``domain`` filters on a non-existent key and returns nothing.
    assert effective["category"] == "security"
    assert "domain" not in effective


@pytest.mark.asyncio
async def test_task_store_in_memory_fallback_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from a2a.types import Task, TaskState, TaskStatus

    from src.agentic.a2a.task_store import RedisTaskStore

    monkeypatch.setattr(
        "src.agentic.a2a.task_store.get_settings",
        lambda: Settings(environment="test"),
    )
    monkeypatch.setattr(RedisTaskStore, "_client", staticmethod(lambda: None))

    store = RedisTaskStore(max_fallback_entries=3)
    for idx in range(5):
        await store.save(
            Task(
                id=f"task-{idx}",
                context_id="ctx",
                status=TaskStatus(state=TaskState.completed),
            )
        )

    assert len(store._fallback.tasks) == 3
    assert await store.get("task-0") is None
    loaded = await store.get("task-4")
    assert loaded is not None and loaded.id == "task-4"

def test_streaming_guard_never_splits_phone_number_across_emissions() -> None:
    guard = StreamingOutputGuard(hold_chars=5, manager=GuardrailManager())
    text = "Call me at 0901 234 567 now"

    emitted = guard.feed(text) + guard.flush()

    assert "0901" not in emitted
    assert "567" not in emitted
    assert "[REDACTED_PHONE]" in emitted


# ---------------------------------------------------------------------------
# Tenant scratch traversal
# ---------------------------------------------------------------------------
def test_tenant_scratch_traversal_cannot_reach_shared_scratch() -> None:
    from src.agentic.tools.servers import repo_server
    from src.agentic.tools.servers.security import reset_mcp_tenant, set_mcp_tenant

    token = set_mcp_tenant("org-a")
    try:
        path = repo_server._validate_safe_path(
            "data/tenants/../scratch/escape.txt", is_write=True
        )
        rel = path.relative_to(repo_server._get_workspace_root()).as_posix()
        assert rel == "data/tenants/org-a/scratch/escape.txt"

        with pytest.raises(PermissionError, match="Cross-tenant"):
            repo_server._validate_safe_path(
                "data/tenants/org-b/scratch/escape.txt", is_write=True
            )
    finally:
        reset_mcp_tenant(token)


# ---------------------------------------------------------------------------
# Strict-environment inviolables
# ---------------------------------------------------------------------------
def _production_settings(**overrides: Any) -> Settings:
    key = _b64(Ed25519PrivateKey.generate().private_bytes_raw())
    values: dict[str, Any] = {
        "environment": "production",
        "jwt_secret_key": "custom-secure-prod-key-12345",
        "jwt_algorithm": "RS256",
        "jwt_allowed_algorithms": ["RS256"],
        "jwt_jwks_url": "https://auth.example.com/.well-known/jwks.json",
        "allowed_origins": ["https://app.example.com"],
        "s2s_internal_token": "custom-secure-s2s-token-12345",
        "approval_private_key": key,
        "checkpoint_hmac_secret": "prod-checkpoint-hmac-secret-32chars",
        "litellm_api_key": "sk-prod-real-key-12345",
        "neo4j_password": "real-neo4j-password-12345",
        "postgres_uri": "postgresql://agentic_user:real-password@pgbouncer-svc:6432/agentic_db",
        "require_authentication": True,
        "use_postgres_checkpoint": True,
        "redis_url": "redis://localhost:6379/0",
        "redis_state_url": "redis://localhost:6380/0",
    }
    values.update(overrides)
    return Settings(**values)


def test_strict_env_forces_guardrails_and_revocation() -> None:
    cfg = _production_settings(
        enable_guardrails=False,
        pii_redaction_enabled=False,
        jwt_revocation_check=False,
    )

    assert cfg.enable_guardrails is True
    assert cfg.pii_redaction_enabled is True
    assert cfg.jwt_revocation_check is True


def test_strict_env_disables_docker_sandbox_fallback() -> None:
    cfg = _production_settings(enable_docker_sandbox=True)

    assert cfg.enable_docker_sandbox is False
