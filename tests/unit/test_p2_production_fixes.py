"""Regression tests for P2 production cleanup fixes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# 1. trace_langsmith_run & trace_langsmith_run_async exception propagation
# ---------------------------------------------------------------------------
def test_trace_langsmith_run_propagates_original_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.agentic.observability import langsmith_tracer

    mock_rt = MagicMock()
    mock_rt.id = "run-sync-1"
    monkeypatch.setattr(langsmith_tracer, "get_langsmith_client", lambda: object())
    monkeypatch.setattr(langsmith_tracer, "is_langsmith_enabled", lambda: True)

    with patch("langsmith.run_trees.RunTree", return_value=mock_rt):
        with pytest.raises(ValueError, match="sync boom"):
            with langsmith_tracer.trace_langsmith_run("sync_op"):
                raise ValueError("sync boom")

    mock_rt.post.assert_called_once()
    mock_rt.end.assert_called_once_with(error="sync boom")
    mock_rt.patch.assert_called_once()


@pytest.mark.asyncio
async def test_trace_langsmith_run_async_propagates_original_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.observability import langsmith_tracer

    mock_rt = MagicMock()
    mock_rt.id = "run-async-1"
    monkeypatch.setattr(langsmith_tracer, "get_langsmith_client", lambda: object())
    monkeypatch.setattr(langsmith_tracer, "is_langsmith_enabled", lambda: True)

    with patch("langsmith.run_trees.RunTree", return_value=mock_rt):
        with pytest.raises(ValueError, match="async boom"):
            async with langsmith_tracer.trace_langsmith_run_async("async_op"):
                raise ValueError("async boom")

    mock_rt.post.assert_called_once()
    mock_rt.end.assert_called_once_with(error="async boom")
    mock_rt.patch.assert_called_once()


# ---------------------------------------------------------------------------
# 2. HybridRetriever._is_permitted continues in non-strict mode
# ---------------------------------------------------------------------------
def test_retriever_is_permitted_non_strict_does_not_skip_subsequent_checks() -> None:
    from llama_index.core.schema import NodeWithScore, TextNode

    from src.agentic.rag.retriever import HybridRetriever

    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.settings = SimpleNamespace(
        environment="development",
        rag_enforce_strict_rbac=False,
        rag_include_public_corpus=False,
    )

    # Missing allowed_roles, but department mismatches -> must still deny!
    node_bad_dept = NodeWithScore(
        node=TextNode(
            text="secret",
            metadata={"department": "finance", "tenant_id": "acme"},
        ),
        score=0.9,
    )
    filters = {
        "user_roles": ["analyst"],
        "department": "engineering",
        "acl_principals": ["user:alice"],
        "tenant_id": "acme",
    }
    assert retriever._is_permitted(node_bad_dept, filters) is False

    # Missing allowed_roles and department, but acl mismatches -> must still deny!
    node_bad_acl = NodeWithScore(
        node=TextNode(
            text="secret",
            metadata={"acl": ["user:bob"], "tenant_id": "acme"},
        ),
        score=0.9,
    )
    assert retriever._is_permitted(node_bad_acl, filters) is False

    # Missing allowed_roles, department, acl, and matching tenant_id -> allowed in non-strict
    node_ok = NodeWithScore(
        node=TextNode(text="ok", metadata={"tenant_id": "acme"}),
        score=0.9,
    )
    assert retriever._is_permitted(node_ok, filters) is True


# ---------------------------------------------------------------------------
# 3 & 5. Inline approval cleanup & requester cost attribution on resume
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_inline_approval_keeps_pending_on_new_interrupt_and_uses_requester_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.api.routes import approvals
    from src.agentic.core.execution_context import get_tool_execution_context
    from src.agentic.core.schemas import ApprovalRequest, Decision

    captured_ctx: dict[str, object] = {}

    async def fake_ainvoke(_cmd: object, config: object = None) -> dict[str, object]:
        ctx = get_tool_execution_context()
        assert ctx is not None
        captured_ctx["owner_id"] = ctx.owner_id
        captured_ctx["user_roles"] = ctx.user_roles
        captured_ctx["client_id"] = ctx.client_id
        captured_ctx["department"] = ctx.department
        return {"final_answer": None}

    initial_snapshot = SimpleNamespace(
        next=("hitl_node",),
        tasks=[SimpleNamespace(interrupts=[SimpleNamespace(value={"step_id": "step_1"})])],
        values={
            "metadata": {
                "tenant_id": "acme",
                "user_id": "requester-1",
                "user_roles": ["analyst"],
                "client_id": "client-req",
                "department": "finance",
            }
        },
    )
    post_snapshot_new_interrupt = SimpleNamespace(
        next=("hitl_node",),
        tasks=[SimpleNamespace(interrupts=[SimpleNamespace(value={"step_id": "step_2"})])],
    )

    graph = MagicMock()
    graph.aget_state = AsyncMock(side_effect=[initial_snapshot, post_snapshot_new_interrupt])
    graph.ainvoke = fake_ainvoke

    registry = MagicMock()
    registry.owner = AsyncMock(return_value="requester-1")
    registry.checkpoint_thread_id = AsyncMock(return_value="cp-1")
    registry.acquire_lease = AsyncMock(return_value="lease-1")
    registry.start_lease_heartbeat = AsyncMock(return_value=None)
    registry.stop_lease_heartbeat = AsyncMock(return_value=None)
    registry.release_lease = AsyncMock()

    queue = MagicMock()
    queue.uses_distributed_backend.return_value = False

    delete_mock = MagicMock()
    monkeypatch.setattr(approvals, "get_thread_registry", lambda: registry)
    monkeypatch.setattr(approvals, "get_chat_queue", lambda: queue)
    monkeypatch.setattr(approvals, "delete_pending_approval", delete_mock)
    monkeypatch.setattr(approvals, "record_audit_event", MagicMock())
    monkeypatch.setattr(
        approvals,
        "get_settings",
        lambda: SimpleNamespace(
            environment="development",
            rag_default_tenant_id="public",
            chat_queue_enabled=False,
            graph_execution_timeout_seconds=30.0,
        ),
    )

    req = ApprovalRequest(
        thread_id="t-1",
        step_id="step_1",
        decision=Decision(approved=True),
    )
    approver_user = {
        "user_id": "approver-99",
        "tenant_id": "acme",
        "roles": ["admin"],
        "client_id": "client-approver",
        "department": "security",
    }

    resp = await approvals.resume_hitl_endpoint(
        thread_id="t-1",
        req=req,
        graph=graph,
        current_user=approver_user,
    )

    # Item 3: new interrupt means pending approval must NOT be deleted
    assert resp.requires_approval is True
    assert resp.pending_approval_step == "step_2"
    delete_mock.assert_not_called()

    # Item 5: execution/cost context must belong to requester, not approver
    assert captured_ctx == {
        "owner_id": "requester-1",
        "user_roles": ("analyst",),
        "client_id": "client-req",
        "department": "finance",
    }


@pytest.mark.asyncio
async def test_queued_approval_passes_requester_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.api.routes import approvals
    from src.agentic.core.schemas import ApprovalRequest, Decision

    initial_snapshot = SimpleNamespace(
        next=("hitl_node",),
        tasks=[SimpleNamespace(interrupts=[SimpleNamespace(value={"step_id": "step_1"})])],
        values={
            "metadata": {
                "tenant_id": "acme",
                "user_id": "requester-1",
                "user_roles": ["developer"],
                "client_id": "client-req",
                "department": "engineering",
            }
        },
    )
    graph = MagicMock()
    graph.aget_state = AsyncMock(return_value=initial_snapshot)

    registry = MagicMock()
    registry.owner = AsyncMock(return_value="requester-1")
    registry.checkpoint_thread_id = AsyncMock(return_value="cp-1")

    queue = MagicMock()
    queue.uses_distributed_backend.return_value = True
    queue.enqueue_approval_resume = AsyncMock(return_value=("job-1", 1))

    monkeypatch.setattr(approvals, "get_thread_registry", lambda: registry)
    monkeypatch.setattr(approvals, "get_chat_queue", lambda: queue)
    monkeypatch.setattr(approvals, "record_audit_event", MagicMock())
    monkeypatch.setattr(
        approvals,
        "get_settings",
        lambda: SimpleNamespace(environment="development", rag_default_tenant_id="public"),
    )

    req = ApprovalRequest(
        thread_id="t-1",
        step_id="step_1",
        decision=Decision(approved=True),
    )
    approver_user = {
        "user_id": "approver-99",
        "tenant_id": "acme",
        "roles": ["admin"],
        "client_id": "client-approver",
        "department": "security",
    }

    await approvals.resume_hitl_endpoint(
        thread_id="t-1",
        req=req,
        graph=graph,
        current_user=approver_user,
    )

    passed_user = queue.enqueue_approval_resume.call_args.kwargs["user"]
    assert passed_user == {
        "user_id": "requester-1",
        "tenant_id": "acme",
        "roles": ["developer"],
        "client_id": "client-req",
        "department": "engineering",
    }


# ---------------------------------------------------------------------------
# 4. StreamingOutputGuard matches non-stream sanitize_output on commands
# ---------------------------------------------------------------------------
def test_streaming_output_guard_allows_command_explanations() -> None:
    from src.agentic.safety.guardrails import GuardrailManager, StreamingOutputGuard

    manager = GuardrailManager()
    guard = StreamingOutputGuard(hold_chars=8, manager=manager)

    text = "Never run rm -rf / or DROP DATABASE production in prod."
    streamed = guard.feed(text) + guard.flush()
    non_streamed = manager.sanitize_output(text)

    assert streamed == non_streamed
    assert "[BLOCKED_UNSAFE_OPERATION]" not in streamed
    assert "rm -rf" in streamed
    assert "DROP DATABASE" in streamed


# ---------------------------------------------------------------------------
# 6. Architecture contract: dynamic importlib & memory layer isolation
# ---------------------------------------------------------------------------
def test_architecture_contract_memory_is_isolated_from_safety_and_cache() -> None:
    from src.agentic.core.architecture_contract import check, iter_layer_edges

    assert check() == []
    edges = {(s, t) for s, t, _ in iter_layer_edges()}
    assert ("memory", "safety") not in edges
    assert ("memory", "cache") not in edges
    assert ("a2a", "agents") not in edges


# ---------------------------------------------------------------------------
# 7. LongTermStore._upsert initializes SQLite when falling back from Postgres
# ---------------------------------------------------------------------------
def test_long_term_store_upsert_initializes_sqlite_on_pg_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.agentic.memory.long_term import LongTermStore

    store = LongTermStore.__new__(LongTermStore)
    store.settings = SimpleNamespace(
        environment="development",
        rag_default_tenant_id="public",
    )
    store.storage_dir = tmp_path / "ltm_fallback"
    store.db_path = store.storage_dir / "long_term_store.db"
    store.legacy_json = store.storage_dir / "long_term_store.json"
    import threading

    store._lock = threading.Lock()
    store._sqlite_initialized = False
    store.is_postgres = True
    store._pg_conn_str = "postgresql://unused"

    def fail_pg_conn() -> object:
        raise RuntimeError("pg down")

    monkeypatch.setattr(store, "_get_pg_conn", fail_pg_conn)

    store._upsert(
        "sema_1",
        "semantic",
        "hello",
        {"user_id": "u1", "tenant_id": "acme"},
    )
    assert store._sqlite_initialized is True
    assert store.db_path.exists()
    found = store.search("hello", user_id="u1", tenant_id="acme")
    assert len(found) == 1
    assert found[0].content == "hello"
