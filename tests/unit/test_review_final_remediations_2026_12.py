"""Regression tests for the final review remediation pass (2026-12).

Covers:
1. HITL double-submit idempotency at the queue boundary.
2. Atomic job claim + visibility-deadline reclaim path.
3. Cross-pod resume binding re-verification under lease.
4. Tampered/stale HITL resume rejection inside ``hitl_node``.
5. Unknown-thread approval rejection (removed test-runtime bypass).
6. Semantic judge fallback alias and fail-fast circuit breaker.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException
from langchain_core.messages import HumanMessage

from src.agentic.api.queue import (
    _RECLAIM_EXPIRED_JOBS_SCRIPT,
    ChatExecutionQueue,
)
from src.agentic.api.queue_worker import ChatAsyncWorkerPool
from src.agentic.api.routes.approvals import resume_hitl_endpoint
from src.agentic.core.config import Settings
from src.agentic.core.schemas import ApprovalRequest, Decision
from src.agentic.orchestrator.nodes.hitl import hitl_node
from src.agentic.orchestrator.state import AgentState, Plan, Step
from src.agentic.safety.guardrails import GuardrailManager


def _approval_payload() -> tuple[dict[str, object], dict[str, object]]:
    resume_payload: dict[str, object] = {
        "approved": True,
        "reason": "reviewed",
        "step_id": "step-1",
        "fingerprint": "fp-1",
        "args_digest": "digest-1",
        "turn_id": "turn-1",
    }
    user = {
        "user_id": "supervisor-1",
        "tenant_id": "tenant-a",
        "roles": ["supervisor"],
    }
    return resume_payload, user


@pytest.mark.asyncio
async def test_enqueue_approval_resume_deduplicates_double_submit() -> None:
    queue = ChatExecutionQueue(
        local_only=True,
        max_concurrent=1,
        max_queue_depth=10,
        wait_timeout_seconds=1.0,
    )
    resume_payload, user = _approval_payload()
    kwargs = {
        "thread_id": "thread-1",
        "checkpoint_thread_id": "tenant-a::owner-1::thread-1",
        "owner_id": "owner-1",
        "tenant_id": "tenant-a",
        "step_id": "step-1",
        "resume_payload": resume_payload,
        "user": user,
    }
    try:
        first_id, first_depth = await queue.enqueue_approval_resume(**kwargs)
        second_id, second_depth = await queue.enqueue_approval_resume(**kwargs)
    finally:
        await queue.aclose()

    assert first_id == second_id
    assert first_depth == 1
    assert second_depth == 0
    assert queue._local_job_queue.qsize() == 1


class _ClaimRedis:
    def __init__(self, claimed: bool) -> None:
        self.claimed = claimed
        self.keys: list[str] = []

    async def set(self, key: str, value: str, **kwargs: object) -> bool:
        self.keys.append(key)
        accepted = self.claimed
        # NX semantics: only the first reservation succeeds.
        self.claimed = False
        return accepted


@pytest.mark.asyncio
async def test_claim_job_uses_single_set_nx_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = ChatExecutionQueue(local_only=True)
    redis = _ClaimRedis(claimed=True)
    monkeypatch.setattr(queue, "_use_redis", lambda: True)
    monkeypatch.setattr(queue, "_get_redis", lambda: redis)
    monkeypatch.setattr(
        queue,
        "_load_job_record",
        AsyncMock(return_value={"job_id": "job-1", "status": "queued"}),
    )

    claimed = await queue.claim_job("job-1", "worker-1")
    duplicate = await queue.claim_job("job-1", "worker-2")

    assert claimed is not None
    assert duplicate is None
    assert redis.keys == [
        "agentic:chat:job-claim:job-1",
        "agentic:chat:job-claim:job-1",
    ]
    await queue.aclose()


class _InflightRedis:
    """Minimal async Redis double for the pop/reclaim flow."""

    def __init__(self) -> None:
        self.eval_calls: list[tuple[str, int, tuple[object, ...]]] = []
        self.deadlines: dict[str, float] = {}
        self.blmove_calls = 0

    async def eval(self, script: str, numkeys: int, *args: object) -> int:
        self.eval_calls.append((script, numkeys, args))
        return 1

    async def blmove(self, *args: object) -> bytes:
        self.blmove_calls += 1
        return b"job-expired"

    async def zadd(self, _key: str, mapping: dict[str, float]) -> int:
        self.deadlines.update(mapping)
        return 1


@pytest.mark.asyncio
async def test_pop_job_reclaims_expired_visibility_deadlines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = ChatExecutionQueue(local_only=True)
    redis = _InflightRedis()
    monkeypatch.setattr(queue, "_use_redis", lambda: True)
    monkeypatch.setattr(queue, "_get_redis", lambda: redis)

    job_id = await queue.pop_job_id(timeout_seconds=1.0)

    assert job_id == "job-expired"
    assert redis.blmove_calls == 1
    assert any(script == _RECLAIM_EXPIRED_JOBS_SCRIPT for script, _, _ in redis.eval_calls)
    assert redis.deadlines["job-expired"] > 0
    await queue.aclose()


@pytest.mark.asyncio
async def test_worker_rejects_resume_when_checkpoint_binding_changed() -> None:
    queue = MagicMock()
    worker = ChatAsyncWorkerPool(
        queue=queue,
        graph_getter=lambda: MagicMock(),
        guardrails_getter=lambda: MagicMock(),
        concurrency=1,
    )
    snapshot = SimpleNamespace(
        next=("hitl",),
        tasks=(
            SimpleNamespace(
                interrupts=(
                    SimpleNamespace(
                        value={
                            "step_id": "step-1",
                            "fingerprint": "new-fingerprint",
                            "args_digest": "digest-1",
                            "turn_id": "turn-1",
                        }
                    ),
                )
            ),
        ),
    )
    graph = MagicMock()
    graph.aget_state = AsyncMock(return_value=snapshot)
    record = {
        "step_id": "step-1",
        "resume_payload": {
            "step_id": "step-1",
            "fingerprint": "old-fingerprint",
            "args_digest": "digest-1",
            "turn_id": "turn-1",
        },
    }

    with pytest.raises(RuntimeError, match="fingerprint"):
        await worker._verify_resume_bindings(graph, {}, record)


@pytest.mark.asyncio
async def test_hitl_node_rejects_tampered_resume_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = Step(
        id="step-1",
        description="Write config",
        agent="coding",
        input_query="Write a safe config",
        risk_level="high",
    )
    state = AgentState(
        messages=[HumanMessage(content="Write config")],
        plan=Plan(goal="Write config", steps=[step]),
        thread_id="thread-tamper",
        metadata={"user_id": "requester-1"},
    )
    monkeypatch.setattr(
        "src.agentic.orchestrator.nodes.hitl._record_pending_delta",
        lambda _delta: None,
    )
    monkeypatch.setattr(
        "src.agentic.orchestrator.nodes.hitl.interrupt",
        lambda payload: {
            "approved": True,
            "step_id": payload["step_id"],
            "fingerprint": "tampered",
            "turn_id": payload["turn_id"],
        },
    )

    with pytest.raises(ValueError, match="fingerprint"):
        await hitl_node(state)


@pytest.mark.asyncio
async def test_approvals_endpoint_rejects_unknown_thread_without_test_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_registry = MagicMock()
    fake_registry.owner = AsyncMock(return_value=None)
    monkeypatch.setattr(
        "src.agentic.api.routes.approvals.get_thread_registry",
        lambda: fake_registry,
    )
    monkeypatch.setattr(
        "src.agentic.api.routes.approvals.get_chat_queue",
        lambda: MagicMock(),
    )
    request = ApprovalRequest(
        thread_id="missing-thread",
        step_id="step-1",
        decision=Decision(approved=True),
    )

    with pytest.raises(HTTPException) as exc_info:
        await resume_hitl_endpoint(
            "missing-thread",
            request,
            graph=MagicMock(),
            current_user={"user_id": "supervisor-1", "role": "supervisor"},
        )
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_semantic_guardrail_uses_fallback_and_opens_circuit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        environment="test",
        semantic_guardrail_suspicious_only=False,
        semantic_guardrail_failure_threshold=2,
        semantic_guardrail_circuit_cooldown_seconds=60.0,
        semantic_guardrail_fallback_alias="backup-llm",
    )
    manager = GuardrailManager()
    manager.settings = settings
    calls: list[str] = []

    def _fail(alias: str, **_kwargs: object) -> object:
        calls.append(alias)
        raise RuntimeError("judge unavailable")

    monkeypatch.setattr("src.agentic.llm.gateway.get_llm", _fail)
    text = f"summarize a harmless document {uuid4().hex}"

    first = await manager.check_semantic_safety(text)
    second = await manager.check_semantic_safety(text + " again")
    third = await manager.check_semantic_safety(text + " third")

    assert first[0] is False and "unavailable" in first[1].lower()
    assert second[0] is False
    # First two calls try both the dedicated judge and fallback alias; the
    # third is short-circuited by the open circuit without touching the LLM.
    assert calls == [
        "guardrail-llm",
        "backup-llm",
        "guardrail-llm",
        "backup-llm",
    ]
    assert third[0] is False and "circuit" in third[1].lower()

@pytest.mark.asyncio
async def test_transient_approval_resume_is_requeued_with_backoff() -> None:
    from src.agentic.api.queue_worker import ChatAsyncWorkerPool

    queue = MagicMock()
    queue.requeue_job = AsyncMock()
    queue._save_job_record = AsyncMock()
    pool = ChatAsyncWorkerPool(
        queue=queue,
        graph_getter=lambda: None,
        guardrails_getter=lambda: None,
    )
    record: dict[str, object] = {
        "job_type": "approval_resume",
        "resume_attempts": 0,
    }
    requeued = await pool._retry_transient_resume(
        record, "job-1", RuntimeError("thread busy")
    )
    assert requeued is True
    queue.requeue_job.assert_awaited_once()
    assert record["resume_attempts"] == 1
    assert record["status"] == "queued"
    queue._save_job_record.assert_awaited_once()


@pytest.mark.asyncio
async def test_idempotency_lock_is_released_when_result_is_not_cached() -> None:
    from src.agentic.a2a.executor import A2AAgentExecutor

    executor = object.__new__(A2AAgentExecutor)
    executor._idempotency_cache = {}
    executor._idempotency_locks = {}
    lock = asyncio.Lock()
    executor._idempotency_locks["key-1"] = lock
    executor._release_idempotency_lock("key-1", lock)
    assert "key-1" not in executor._idempotency_locks

    cached_lock = asyncio.Lock()
    executor._idempotency_locks["key-2"] = cached_lock
    executor._idempotency_cache["key-2"] = (0.0, MagicMock())
    executor._release_idempotency_lock("key-2", cached_lock)
    assert "key-2" in executor._idempotency_locks


def test_coding_step_uses_per_agent_deadline_override() -> None:
    from src.agentic.orchestrator.nodes.dispatch import _step_timeout_seconds

    settings = Settings(
        environment="test",
        a2a_call_timeout_seconds=60.0,
        a2a_step_timeout_overrides={"coding": 450.0},
    )
    coding = Step(
        id="s1",
        description="run",
        agent="coding",
        input_query="print(1)",
    )
    chat = Step(
        id="s2",
        description="chat",
        agent="chat",
        input_query="hello",
    )
    assert _step_timeout_seconds(settings, coding) == 450.0
    assert _step_timeout_seconds(settings, chat) == 60.0


def test_knowledge_graph_query_uses_trigram_candidates(tmp_path) -> None:
    from src.agentic.rag.kg import KnowledgeGraphStore

    store = KnowledgeGraphStore(persist_path=tmp_path / "kg.json")
    store.add_triple(
        "Alpha Service",
        "depends_on",
        "Beta Database",
        {"tenant_id": "tenant-a"},
    )
    assert store.query_graph("alpha")
    assert store._name_trigrams is not None
    store.add_triple(
        "Gamma Worker",
        "publishes_to",
        "Alpha Service",
        {"tenant_id": "tenant-a"},
    )
    assert store.query_graph("gamma")
    assert store.query_graph("missing") == []


def test_sqlite_audit_uses_same_chained_hmac_as_postgres(tmp_path) -> None:
    from src.agentic.safety import audit

    cfg = Settings(environment="test", checkpoint_hmac_secret="a" * 32)
    db_path = tmp_path / "audit.db"
    audit.record_audit_event(
        event_type="approval",
        actor_id="reviewer",
        details={"tenant_id": "tenant-a", "sequence": 1},
        settings=cfg,
        sqlite_path=db_path,
    )
    audit.record_audit_event(
        event_type="approval",
        actor_id="reviewer",
        details={"tenant_id": "tenant-a", "sequence": 2},
        settings=cfg,
        sqlite_path=db_path,
    )
    valid, count, errors = audit.verify_audit_chain(settings=cfg, sqlite_path=db_path)
    assert valid is True, errors
    assert count == 2


def test_redis_saver_inlines_only_changed_channel_versions() -> None:
    from src.agentic.memory.redis_saver import RedisSaver

    saver = RedisSaver(redis_url="")
    cfg = {"configurable": {"thread_id": "thr-compact", "checkpoint_ns": ""}}
    cp1 = {
        "v": 1,
        "id": "c1",
        "ts": "2026-12-13T00:00:00Z",
        "channel_values": {"a": 1},
        "channel_versions": {"a": 1},
        "versions_seen": {},
    }
    saver.put(cfg, cp1, {}, {"a": 1})
    payload, blobs = saver._checkpoint_payload("thr-compact", "", "c1", {"a": 1}, cp1)
    assert payload is not None
    assert set(blobs) == {("a", 1)}

    cp2 = {
        "v": 1,
        "id": "c2",
        "ts": "2026-12-13T00:00:01Z",
        "channel_values": {"a": 1, "b": 2},
        "channel_versions": {"a": 1, "b": 2},
        "versions_seen": {},
    }
    saver.put(cfg, cp2, {}, {"b": 2})
    payload2, blobs2 = saver._checkpoint_payload("thr-compact", "", "c2", {"b": 2}, cp2)
    assert payload2 is not None
    # Unchanged channel "a" is not duplicated into every later checkpoint.
    assert set(blobs2) == {("b", 2)}


def test_redis_saver_hydrates_blobs_from_per_thread_hash() -> None:
    import base64
    import json as _json

    from src.agentic.memory.redis_saver import RedisSaver

    saver = RedisSaver(redis_url="")

    def _blob(payload: bytes) -> bytes:
        return saver._sign_serde(
            {"__blob__": ["msgpack", base64.b64encode(payload).decode("ascii")]}
        )

    class _BlobRedis:
        def hgetall(self, _key: str) -> dict[str, object]:
            return {
                _json.dumps(["a", 1]): _blob(b"blob-a1"),
                _json.dumps(["b", 2]): _blob(b"blob-b2"),
            }

    saver._redis_client = _BlobRedis()
    saver._restore_payload(
        "thr-hydrate",
        "",
        "c1",
        {"storage_entry": None, "blobs": {}, "writes": {}},
    )
    saver._hydrate_blobs_sync(saver._redis_client, "thr-hydrate", "")
    assert saver.blobs[("thr-hydrate", "", "a", 1)] == ("msgpack", b"blob-a1")
    assert saver.blobs[("thr-hydrate", "", "b", 2)] == ("msgpack", b"blob-b2")


def test_redis_saver_rejects_unsigned_blob_hash_values() -> None:
    from src.agentic.memory.redis_saver import RedisSaver

    class _TamperedRedis:
        def hgetall(self, _key: str) -> dict[str, bytes]:
            return {b'["a",1]': b'("msgpack", b"injected")'}

    saver = RedisSaver(redis_url="")
    saver._hydrate_blobs_sync(_TamperedRedis(), "thr-tampered", "")
    assert saver.blobs == {}


def test_approval_store_never_falls_back_to_cache_redis(monkeypatch) -> None:
    from src.agentic.memory import approval_store

    calls: list[str] = []
    monkeypatch.setattr(
        approval_store,
        "get_redis_client",
        lambda url: calls.append(str(url)) or object(),
    )
    monkeypatch.setattr(
        approval_store,
        "get_settings",
        lambda: SimpleNamespace(redis_url="redis://cache", redis_state_url=None),
    )
    assert approval_store._client() is None
    assert calls == []

    monkeypatch.setattr(
        approval_store,
        "get_settings",
        lambda: SimpleNamespace(
            redis_url="redis://cache", redis_state_url="redis://state"
        ),
    )
    assert approval_store._client() is not None
    assert calls == ["redis://state"]


@pytest.mark.asyncio
async def test_mcp_server_enforces_agent_allowlist_server_side() -> None:
    from src.agentic.tools.servers.security import MCPServiceAuthMiddleware

    middleware = MCPServiceAuthMiddleware(MagicMock())
    sent: list[dict[str, object]] = []

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    def _body(tool: str) -> bytes:
        return json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": tool, "arguments": {}},
            }
        ).encode()

    # chat_agent is allowlisted only for web_search, so a repo tool must be
    # denied by the MCP server even though the caller is authenticated.
    assert (
        await middleware._authorize_tool_call(
            {}, _body("repo_read_file"), send, caller="chat-agent"
        )
        is False
    )
    assert sent[0]["status"] == 403

    # coding_agent is allowlisted for repo_read_file (no approval required).
    assert (
        await middleware._authorize_tool_call(
            {}, _body("repo_read_file"), send, caller="coding_agent"
        )
        is True
    )


def test_redis_saver_put_requires_a_real_pipeline() -> None:
    from src.agentic.memory.redis_saver import RedisSaver

    class _WithoutPipeline:
        pass

    saver = RedisSaver(redis_url="")
    saver._redis_client = _WithoutPipeline()
    cfg = {"configurable": {"thread_id": "t-no-pipe", "checkpoint_ns": ""}}
    with pytest.raises(AttributeError):
        saver.put(
            cfg,
            {
                "v": 1,
                "id": "001",
                "ts": "2026-12-21T00:00:00Z",
                "channel_values": {"messages": ["hi"]},
                "channel_versions": {"messages": 1},
                "versions_seen": {},
            },
            {"step": 1},
            {"messages": 1},
        )
