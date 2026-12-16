"""Regression tests for the 2026-12-14 P0/P1/P2 review findings.

Covered:
* Admin workflow signal/update payloads are pinned to the caller's tenant.
* Qdrant source deletion matches exact paths, not same-named sibling files.
* CDC ingestion fails closed when Qdrant is enabled but unavailable.
* HITL approval dedupe identity includes the decision content.
* Modifying a step instruction invalidates the captured exact tool call.
* Human-rejected steps cannot be reset by a reflector retry.
* Citation gating ignores failed RAG steps.
* BM25 falls back to stateless corpora for an empty docstore.
* Redis blob hashes use a signed scalar wire format and RTBF purges blobs.
* MCP initialization sends tenant headers and remote ``is_error`` is honored.
* Production web search never scrapes DuckDuckGo.
* A2A idempotency fails closed when the shared store is unavailable.
* Graph runs have a wall-clock deadline and abort when the lease is lost.
* A2A calls forward ``X-Owner-ID`` so task-store records are RTBF-purgeable.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from src.agentic.a2a.executor import A2ATaskPayload, A2ATaskRequest
from src.agentic.api.queue import ChatExecutionQueue
from src.agentic.api.routes.admin import _pin_workflow_control_payload
from src.agentic.core.config import Settings
from src.agentic.orchestrator.nodes.hitl import hitl_node
from src.agentic.orchestrator.nodes.reflector import _reset_failed_steps
from src.agentic.orchestrator.state import AgentState, Plan, Step
from src.agentic.safety.approvals import canonical_args_digest


def _settings(**overrides: Any) -> Settings:
    return Settings(environment="test", **overrides)


def test_admin_cdc_payload_is_pinned_to_caller_tenant(tmp_path: Path) -> None:
    cfg = _settings()
    pinned = _pin_workflow_control_payload(
        "enqueue_delta_event",
        {
            "doc_id": "doc-1",
            "file_path": "tenants/tenant-a/runbook.md",
            "metadata": {"tenant_id": "tenant-b", "owner_id": "attacker"},
        },
        tenant_id="tenant-a",
        is_platform_admin=False,
        settings=cfg,
    )
    assert isinstance(pinned, dict)
    assert pinned["metadata"]["tenant_id"] == "tenant-a"
    assert pinned["file_path"] == "tenants/tenant-a/runbook.md"


def test_tenant_identifier_validation_is_shared_and_strict() -> None:
    from src.agentic.a2a.tenant import normalize_tenant_id as a2a_normalize
    from src.agentic.core.tenant import normalize_tenant_id

    assert a2a_normalize is normalize_tenant_id
    assert normalize_tenant_id(" Tenant_A-1 ") == "tenant_a-1"
    assert normalize_tenant_id("-tenant") == ""
    assert normalize_tenant_id("tenant/other") == ""


def test_admin_cdc_payload_rejects_other_tenant_path() -> None:
    with pytest.raises(HTTPException) as excinfo:
        _pin_workflow_control_payload(
            "enqueue_delta_event_sync",
            {"doc_id": "doc-1", "file_path": "tenants/tenant-b/runbook.md"},
            tenant_id="tenant-a",
            is_platform_admin=False,
            settings=_settings(),
        )
    assert excinfo.value.status_code == 403


def test_admin_ingestion_paths_must_stay_under_tenant_root() -> None:
    cfg = _settings()
    with pytest.raises(HTTPException) as excinfo:
        _pin_workflow_control_payload(
            "update_ingestion_paths",
            {"data_dir": str(cfg.data_dir / "raw")},
            tenant_id="tenant-a",
            is_platform_admin=False,
            settings=cfg,
        )
    assert excinfo.value.status_code == 403

    allowed = cfg.data_dir / "raw" / "tenants" / "tenant-a" / "docs"
    pinned = _pin_workflow_control_payload(
        "update_ingestion_paths",
        {"data_dir": str(allowed)},
        tenant_id="tenant-a",
        is_platform_admin=False,
        settings=cfg,
    )
    assert isinstance(pinned, dict)
    assert Path(pinned["data_dir"]) == allowed.resolve()


def test_admin_cdc_default_path_sanitizes_doc_id() -> None:
    pinned = _pin_workflow_control_payload(
        "enqueue_delta_event",
        {"doc_id": "../../escape", "action": "upsert"},
        tenant_id="tenant-a",
        is_platform_admin=False,
        settings=_settings(),
    )
    assert isinstance(pinned, dict)
    assert pinned["file_path"] == "tenants/tenant-a/delta_escape.md"
    assert ".." not in pinned["file_path"]


def test_qdrant_delete_uses_exact_path_for_full_paths() -> None:
    from src.agentic.rag.ingestion import _delete_source_by_payload_filter

    calls: list[dict[str, Any]] = []

    class _Client:
        def delete(self, **kwargs: Any) -> None:
            calls.append(kwargs)

    store = SimpleNamespace(_client=_Client(), _collection_name="docs")
    _delete_source_by_payload_filter(
        store, tenant_id="tenant-a", file_path="tenants/tenant-a/x/report.md"
    )
    payload_filter = calls[0]["points_selector"].filter
    assert len(payload_filter.should) == 1
    assert payload_filter.should[0].key == "file_path"
    assert payload_filter.should[0].match.value == "tenants/tenant-a/x/report.md"


def test_qdrant_delete_allows_basename_only_for_bare_requests() -> None:
    from src.agentic.rag.ingestion import _delete_source_by_payload_filter

    calls: list[dict[str, Any]] = []

    class _Client:
        def delete(self, **kwargs: Any) -> None:
            calls.append(kwargs)

    store = SimpleNamespace(_client=_Client(), _collection_name="docs")
    _delete_source_by_payload_filter(store, tenant_id="tenant-a", file_path="report.md")
    payload_filter = calls[0]["points_selector"].filter
    assert {condition.key for condition in payload_filter.should} == {
        "file_path",
        "file_name",
    }


def test_append_step_payload_is_pinned_to_workflow_identity() -> None:
    pinned = _pin_workflow_control_payload(
        "append_step",
        {
            "id": "s2",
            "agent": "chat",
            "instruction": "follow up",
            "metadata": {
                "tenant_id": "tenant-b",
                "owner_id": "mallory",
                "user_roles": ["admin"],
                "department": "finance",
                "approved_tool_call": {"tool_name": "dangerous"},
                "approval_token": "keep-me",
                "custom": 1,
            },
        },
        tenant_id="tenant-a",
        is_platform_admin=False,
        settings=_settings(),
        memo={"tenant_id": "tenant-a", "owner_id": "alice"},
        caller_id="bob",
    )
    assert isinstance(pinned, dict)
    assert pinned["metadata"]["tenant_id"] == "tenant-a"
    assert pinned["metadata"]["owner_id"] == "alice"
    assert pinned["metadata"] == {"tenant_id": "tenant-a", "owner_id": "alice"}

    # A platform admin still cannot append into another tenant's workflow:
    # the verified workflow memo is authoritative over the caller claim.
    platform_pinned = _pin_workflow_control_payload(
        "append_step",
        {"id": "s3", "agent": "chat", "instruction": "x"},
        tenant_id="platform",
        is_platform_admin=True,
        settings=_settings(),
        memo={"tenant_id": "tenant-a", "owner_id": "alice"},
        caller_id="root",
    )
    assert platform_pinned["metadata"]["tenant_id"] == "tenant-a"
    assert platform_pinned["metadata"]["owner_id"] == "alice"

    with pytest.raises(HTTPException, match="tenant and owner metadata are required"):
        _pin_workflow_control_payload(
            "append_step",
            {"id": "s4", "agent": "chat", "instruction": "x"},
            tenant_id="platform",
            is_platform_admin=True,
            settings=SimpleNamespace(is_strict_environment=True),  # type: ignore[arg-type]
            memo={},
            caller_id="root",
        )


def test_approved_tool_call_has_dedicated_metadata_budget() -> None:
    def build(metadata: dict[str, Any]) -> A2ATaskRequest:
        return A2ATaskRequest(
            task_id="step-1",
            target_agent="coding",
            payload=A2ATaskPayload(instruction="run"),
            metadata=metadata,
        )

    large_call = {
        "tool_name": "code_exec_python",
        "arguments": {"code": "print('x')\n" * 4096},
    }
    request = build({"tenant_id": "tenant-a", "approved_tool_call": large_call})
    assert request.metadata["approved_tool_call"] == large_call

    # Regular metadata still has the tight 16 KiB ceiling.
    with pytest.raises(ValidationError, match="metadata cannot exceed"):
        build({"tenant_id": "tenant-a", "blob": "x" * (20 * 1024)})

    # Chat metadata does not inherit the A2A-only exemption.
    from src.agentic.core.schemas import ChatRequest

    with pytest.raises(ValidationError, match="metadata cannot exceed"):
        ChatRequest(query="run", metadata={"approved_tool_call": large_call})

    # The grant-bound field itself remains bounded by its dedicated cap.
    with pytest.raises(ValidationError, match="approved_tool_call cannot exceed"):
        build(
            {
                "tenant_id": "tenant-a",
                "approved_tool_call": {
                    "tool_name": "code_exec_python",
                    "arguments": {"code": "x" * (513 * 1024)},
                },
            }
        )


def test_local_ingestion_merges_documents_and_delete_preserves_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llama_index.core import Settings as LlamaSettings
    from llama_index.core import StorageContext
    from llama_index.core.embeddings import MockEmbedding

    from src.agentic.rag import ingestion

    monkeypatch.setattr(LlamaSettings, "_embed_model", MockEmbedding(embed_dim=32))
    monkeypatch.setattr(
        ingestion,
        "get_settings",
        lambda: _settings(enable_qdrant=False, ingestion_batch_size=64),
    )
    index_dir = tmp_path / "index"
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("# First\n\nfirst document body", encoding="utf-8")
    second.write_text("# Second\n\nsecond document body", encoding="utf-8")

    with (
        patch("src.agentic.rag.embedding.configure_embedding_model"),
        patch(
            "src.agentic.rag.retriever.get_qdrant_vector_store",
            return_value=None,
        ),
    ):
        ingestion.ingest_single_document(first, index_persist_dir=index_dir)
        ingestion.ingest_single_document(second, index_persist_dir=index_dir)
        sources = ingestion._load_manifest(index_dir)["sources"]
        first_ids = set(sources[str(first)])
        second_ids = set(sources[str(second)])
        assert first_ids and second_ids and first_ids.isdisjoint(second_ids)

        context = StorageContext.from_defaults(persist_dir=str(index_dir))
        vectors = context.vector_stores["default"]
        assert first_ids <= set(vectors.data.embedding_dict)
        assert second_ids <= set(vectors.data.embedding_dict)

        ingestion.delete_source(first, index_persist_dir=index_dir)

    context = StorageContext.from_defaults(persist_dir=str(index_dir))
    vectors = context.vector_stores["default"]
    remaining = set(vectors.data.embedding_dict)
    assert remaining.isdisjoint(first_ids)
    assert second_ids <= remaining


@pytest.mark.asyncio
async def test_mcp_session_operations_are_concurrent() -> None:
    from src.agentic.tools.mcp_client import MCPClientManager

    manager = MCPClientManager()
    manager.settings = SimpleNamespace(
        mcp_transport="streamable-http",
        mcp_ephemeral_sessions=False,
        mcp_code_exec_url="http://code-exec:9001",
        mcp_repo_url="http://repo:9002",
        mcp_web_search_url="http://web-search:9003",
        s2s_internal_token="s2s-secret",
    )

    class _FakeTransport:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> tuple[Any, Any, None]:
            return MagicMock(), MagicMock(), None

        async def __aexit__(self, *args: Any) -> None:
            return None

    class _FakeSession:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def initialize(self) -> None:
            return None

    started = 0
    both_started = asyncio.Event()

    async def operation(session: Any) -> int:
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        # The per-session lock used to serialize the second operation until
        # the first returned, so this barrier could never be reached.
        await asyncio.wait_for(both_started.wait(), timeout=2.0)
        return started

    with (
        patch("mcp.ClientSession", _FakeSession),
        patch(
            "mcp.client.streamable_http.streamable_http_client",
            _FakeTransport,
        ),
        patch.object(
            manager,
            "_get_pooled_httpx2_client",
            AsyncMock(return_value=object()),
        ),
    ):
        results = await asyncio.gather(
            manager._with_remote_session(
                "http://code-exec:9001/mcp", operation, headers={}
            ),
            manager._with_remote_session(
                "http://code-exec:9001/mcp", operation, headers={}
            ),
        )
    assert started == 2
    assert results == [2, 2]
    await manager.aclose()


def test_cdc_ingestion_fails_closed_without_qdrant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.agentic.rag import ingestion

    target = tmp_path / "delta.md"
    target.write_text("# Delta\n\ncontent", encoding="utf-8")
    monkeypatch.setattr(
        ingestion, "get_settings", lambda: _settings(enable_qdrant=True)
    )
    monkeypatch.setattr(
        ingestion, "configure_embedding_model", lambda: None, raising=False
    )
    with (
        patch(
            "src.agentic.rag.embedding.configure_embedding_model", lambda: None
        ),
        patch(
            "src.agentic.rag.retriever.get_qdrant_vector_store", lambda: None
        ),
        pytest.raises(RuntimeError, match="refusing to ingest without dense vectors"),
    ):
        ingestion._ingest_single_document_locked(target, tmp_path / "index")


@pytest.mark.asyncio
async def test_approval_dedupe_distinguishes_decision_content() -> None:
    queue = ChatExecutionQueue(local_only=True, max_concurrent=10, max_queue_depth=10)
    base: dict[str, object] = {
        "thread_id": "thr-1",
        "checkpoint_thread_id": "ckpt-1",
        "owner_id": "alice",
        "tenant_id": "tenant-a",
        "step_id": "step-1",
        "user": {"user_id": "alice", "role": "admin"},
    }
    common = {"fingerprint": "fp", "turn_id": "turn"}
    approve_job, _ = await queue.enqueue_approval_resume(
        **base,
        resume_payload={"approved": True, "reason": "ok", **common},
    )
    duplicate_job, _ = await queue.enqueue_approval_resume(
        **base,
        resume_payload={"approved": True, "reason": "ok", **common},
    )
    reject_job, _ = await queue.enqueue_approval_resume(
        **base,
        resume_payload={"approved": False, "reason": "no", **common},
    )
    assert duplicate_job == approve_job
    assert reject_job != approve_job


@pytest.mark.asyncio
async def test_modified_input_drops_captured_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = Step(
        id="step-1",
        description="Run a risky command",
        agent="coding",
        input_query="run cleanup",
        risk_level="high",
        status="pending",
    )
    arguments = {"command": "rm -rf /tmp/old"}
    digest = canonical_args_digest("code_exec_bash", arguments)
    state = AgentState(
        thread_id="thr-hitl",
        plan=Plan(goal="cleanup", steps=[step]),
        metadata={"turn_id": "turn-1"},
        pending_tool_approval={
            "step_id": "step-1",
            "tool_name": "code_exec_bash",
            "arguments": arguments,
            "args_digest": digest,
        },
    )
    monkeypatch.setattr(
        "src.agentic.orchestrator.nodes.hitl.interrupt",
        lambda payload: {
            "approved": True,
            "modified_input": "run safe cleanup",
            "step_id": payload["step_id"],
            "fingerprint": payload["fingerprint"],
            "turn_id": payload["turn_id"],
            "args_digest": payload["args_digest"],
        },
    )
    delta = await hitl_node(state)
    assert delta["approved_tool_calls"] == {}
    assert delta["approved_tool_call_digests"] == {}
    assert delta["plan"].steps[0].input_query == "run safe cleanup"


def test_rejected_step_is_not_retried() -> None:
    plan = Plan(
        goal="g",
        steps=[
            Step(
                id="rejected",
                description="d",
                agent="coding",
                input_query="q",
                risk_level="high",
                status="failed",
                output="Action rejected by Human-in-the-Loop supervisor.",
            ),
            Step(
                id="retryable",
                description="d",
                agent="chat",
                input_query="q",
                risk_level="low",
                status="failed",
                output="boom",
            ),
        ],
    )
    state = AgentState(plan=plan, rejected_step_ids=["rejected"])
    reset = _reset_failed_steps(state)
    assert reset is not None
    steps, failed_ids = reset
    assert failed_ids == {"retryable"}
    assert [s.status for s in steps] == ["failed", "pending"]


@pytest.mark.asyncio
async def test_planner_fallback_does_not_repeat_completed_or_rejected_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.messages import HumanMessage

    from src.agentic.orchestrator.nodes import planner as planner_module

    completed = Step(
        id="completed-1",
        description="Write the release marker",
        agent="coding",
        input_query="write release marker to output.txt",
        risk_level="high",
        status="completed",
        output="written",
    )
    rejected = Step(
        id="rejected-1",
        description="Delete the temporary database",
        agent="coding",
        input_query="delete temporary database temp.db",
        risk_level="high",
        status="failed",
        output="Action rejected by Human-in-the-Loop supervisor.",
    )
    state = AgentState(
        messages=[HumanMessage(content="continue", id="turn-1")],
        plan=Plan(goal="g", steps=[completed, rejected]),
        reflection_notes=["REPLAN_REQUIRED"],
        rejected_step_ids=["rejected-1"],
        last_turn_human_message_id="turn-1",
    )
    proposed = Plan(
        goal="revised",
        steps=[
            Step(
                id="new-completed-id",
                description="Repeat the release marker write",
                agent="coding",
                input_query="write release marker to output.txt",
                risk_level="high",
            ),
            Step(
                id="new-rejected-id",
                description="Remove the temporary database",
                agent="coding",
                input_query="remove temporary database temp.db",
                risk_level="high",
            ),
            Step(
                id="new-safe-id",
                description="Summarize what remains",
                agent="chat",
                input_query="summarize remaining tasks",
            ),
        ],
    )
    monkeypatch.setattr(planner_module, "trim_messages_window", lambda messages: messages)
    monkeypatch.setattr(
        planner_module,
        "get_settings",
        lambda: _settings(fast_heuristic_planner=False),
    )
    monkeypatch.setattr(planner_module, "load_cached_planner_prompt", lambda _path: "")
    monkeypatch.setattr(planner_module, "get_llm", lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(planner_module, "_heuristic_planner", lambda _query: proposed)

    result = await planner_module.planner_node(state)
    revised = result["plan"]
    assert [step.id for step in revised.steps] == [
        "completed-1",
        "new-rejected-id",
        "new-safe-id",
    ]
    assert revised.steps[0].status == "completed"
    assert revised.steps[0].output == "written"
    assert revised.steps[1].status == "failed"
    assert "not re-executed" in str(revised.steps[1].output)
    assert result["rejected_step_ids"] == ["rejected-1", "new-rejected-id"]


@pytest.mark.asyncio
async def test_finalize_ignores_failed_rag_step_for_citation_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.orchestrator.nodes import finalize as finalize_mod

    plan = Plan(
        goal="answer",
        steps=[
            Step(
                id="rag-1",
                description="retrieve",
                agent="rag",
                input_query="q",
                risk_level="low",
                status="failed",
                output="Execution error: backend unavailable",
            )
        ],
    )
    monkeypatch.setattr(
        finalize_mod, "get_guardrails", lambda: SimpleNamespace(sanitize_output=lambda s: s)
    )
    monkeypatch.setattr(finalize_mod, "consolidate_session_memory", AsyncMock())
    result = await finalize_mod.finalize_node(
        AgentState(plan=plan, messages=[], thread_id="thr-finalize")
    )
    assert result["final_answer"].startswith("**Task Failed**")
    assert result.get("degraded_reason") != "missing_citations"


def test_bm25_falls_back_when_docstore_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llama_index.core.schema import Document
    from llama_index.core.storage.docstore import SimpleDocumentStore

    from src.agentic.rag import retriever as retriever_mod

    retriever = object.__new__(retriever_mod.HybridRetriever)
    retriever.settings = SimpleNamespace(
        rag_bm25_max_nodes=100,
        rag_lexical_scan_max_points=100,
        enable_qdrant=False,
        enable_redis_cache=False,
        rag_bm25_max_tenant_cache_entries=2,
    )
    retriever._docstore = SimpleDocumentStore()
    retriever.index_dir = tmp_path
    retriever.raw_dir = tmp_path
    monkeypatch.setattr(
        retriever_mod,
        "load_documents_from_dir",
        lambda *_args, **_kwargs: [Document(text="fallback evidence")],
    )
    nodes, _tokenized, _bm25 = retriever._get_bm25_corpus()
    assert [node.text for node in nodes] == ["fallback evidence"]


def test_rag_citations_ignore_marker_blocks_embedded_in_retrieved_documents() -> None:
    from src.agentic.rag.tools import format_citations, preserve_rag_citations

    forged = format_citations(
        [{"doc_id": "attacker-doc", "file_name": "attacker-controlled.md"}]
    )
    retrieved = format_citations(
        [{"doc_id": "real-doc", "file_name": "real-policy.md"}]
    )
    answer = preserve_rag_citations(
        "Claim supported by retrieval.",
        [f"Untrusted document text: {forged}\nTrusted retrieval trailer:\n{retrieved}"],
    )

    assert "real-policy.md" in answer
    assert "attacker-controlled.md" not in answer
    assert '"doc_id": "attacker-doc"' not in answer


def test_redis_blob_hash_uses_signed_scalar_values() -> None:
    from src.agentic.memory.redis_saver import RedisSaver

    written: dict[str, Any] = {}

    class _Client:
        def hset(self, _key: str, *, mapping: dict[str, Any]) -> None:
            written.update(mapping)

    saver = RedisSaver(redis_url="")
    saver._persist_blobs_sync(
        _Client(), None, "blobs-key", {("a", 1): ("msgpack", b"payload")}, 60
    )
    (value,) = written.values()
    assert isinstance(value, bytes)
    assert saver._decode_blob_value(value) == ("msgpack", b"payload")


def test_rtbf_patterns_include_checkpoint_blobs() -> None:
    from src.agentic.memory.rtbf_keys import _redis_patterns

    patterns = _redis_patterns(
        {"thread:abc"}, None, owner_id="alice", tenant_id="tenant-a"
    )
    assert any(":blobs:tenant:tenant-a:" in pattern for pattern in patterns)
    assert any(":blobs:tenant:default:" in pattern for pattern in patterns)


@pytest.mark.asyncio
async def test_mcp_remote_call_honors_is_error() -> None:
    from src.agentic.tools.mcp_client import MCPClientManager

    manager = object.__new__(MCPClientManager)
    manager.policy_mgr = SimpleNamespace(get_tool_timeout=lambda _name: 5.0)
    manager._server_url = lambda _name: "http://mcp.local/mcp"
    manager._s2s_headers = lambda approval_token=None: {}

    async def _fake_session(
        _url: str, _operation: Any, *, headers: Any = None, timeout: float = 30.0
    ) -> Any:
        return SimpleNamespace(
            is_error=True, content=[SimpleNamespace(text="remote boom")]
        )

    manager._with_remote_session = _fake_session  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="remote boom"):
        await manager._remote_call("code_exec_bash", {"command": "true"})


def test_mcp_transport_security_allows_service_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.tools.servers import security

    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: SimpleNamespace(
            mcp_code_exec_url="http://agentic-mcp-code-exec-svc:9001/mcp",
            mcp_repo_url="http://agentic-mcp-repo-svc:9002/mcp",
            mcp_web_search_url="http://agentic-mcp-web-search-svc:9003/mcp",
            mcp_allowed_hosts=[],
        ),
    )
    transport = security._mcp_transport_security(9002)
    assert transport.enable_dns_rebinding_protection is True
    assert "agentic-mcp-repo-svc:9002" in transport.allowed_hosts
    assert "agentic-mcp-code-exec-svc:9001" in transport.allowed_hosts

    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: SimpleNamespace(
            mcp_code_exec_url="/relative/mcp",
            mcp_repo_url="http://:9002/mcp",
            mcp_web_search_url="",
            mcp_allowed_hosts=["  ingress.example:9443  ", "", "   "],
        ),
    )
    configured = security._mcp_transport_security(9002)
    assert "ingress.example:9443" in configured.allowed_hosts
    assert "localhost:9002" in configured.allowed_hosts


@pytest.mark.asyncio
async def test_strict_web_search_never_scrapes_duckduckgo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.tools.servers import web_search_server

    monkeypatch.setattr(
        "src.agentic.core.config.get_settings",
        lambda: SimpleNamespace(web_search_api_url="", web_search_api_key=None),
    )
    monkeypatch.setattr(
        "src.agentic.core.config.is_strict_env", lambda _settings: True
    )
    with patch.object(
        web_search_server,
        "_acquire_search_client",
        side_effect=AssertionError("DuckDuckGo must not be contacted"),
    ):
        with pytest.raises(RuntimeError, match="unavailable in production"):
            await web_search_server.search_web_core("query")


@pytest.mark.asyncio
async def test_a2a_idempotency_fails_closed_without_shared_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.a2a import executor as executor_mod
    from src.agentic.core.errors import A2ACommunicationError

    monkeypatch.setattr(
        executor_mod,
        "get_settings",
        lambda: SimpleNamespace(environment="production"),
    )
    executor = object.__new__(executor_mod.A2AAgentExecutor)
    executor.card = SimpleNamespace(name="chat_agent")
    executor._idempotency_cache = {}
    executor._idempotency_client = None
    monkeypatch.setattr(executor, "_shared_idempotency_client", lambda: None)
    with pytest.raises(A2ACommunicationError, match="Shared A2A idempotency"):
        await executor._get_cached_idempotent_response("tenant:owner:key")


@pytest.mark.asyncio
async def test_run_with_deadline_times_out_and_cancels_work() -> None:
    import asyncio

    from src.agentic.core.deadline import (
        ExecutionDeadlineExceeded,
        run_with_deadline,
    )

    cancelled = asyncio.Event()

    async def _hang() -> None:
        try:
            await asyncio.sleep(30)
        finally:
            cancelled.set()

    with pytest.raises(ExecutionDeadlineExceeded, match="wall-clock deadline"):
        await run_with_deadline(_hang(), timeout=0.05, label="unit test")
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_run_with_deadline_aborts_when_lease_is_lost() -> None:
    import asyncio

    from src.agentic.core.deadline import ExecutionLeaseLost, run_with_deadline

    lease_lost = asyncio.Event()

    async def _hang() -> None:
        await asyncio.sleep(30)

    async def _lose() -> None:
        await asyncio.sleep(0.01)
        lease_lost.set()

    loser = asyncio.create_task(_lose())
    with pytest.raises(ExecutionLeaseLost, match="lease was lost"):
        await run_with_deadline(_hang(), timeout=5.0, lease_lost=lease_lost)
    await loser


@pytest.mark.asyncio
async def test_run_with_deadline_propagates_caller_cancel() -> None:
    import asyncio

    from src.agentic.core.deadline import run_with_deadline

    cancelled = asyncio.Event()

    async def _hang() -> None:
        try:
            await asyncio.sleep(30)
        finally:
            cancelled.set()

    runner = asyncio.create_task(run_with_deadline(_hang(), timeout=30.0))
    await asyncio.sleep(0.01)
    runner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await runner
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_run_with_deadline_returns_completed_work() -> None:
    import asyncio

    from src.agentic.core.deadline import run_with_deadline

    assert await run_with_deadline(asyncio.sleep(0, result="ok"), timeout=5.0) == "ok"
    unawaited = asyncio.sleep(0)
    try:
        with pytest.raises(ValueError, match="timeout must be positive"):
            await run_with_deadline(unawaited, timeout=0)
    finally:
        unawaited.close()


@pytest.mark.asyncio
async def test_lease_heartbeat_sets_lost_event_on_failed_renewal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from src.agentic.memory.thread_registry import ThreadRegistry

    registry = ThreadRegistry(local_only=True)

    async def _not_renewed(*_args: object, **_kwargs: object) -> bool:
        return False

    monkeypatch.setattr(registry, "renew_lease", _not_renewed)
    lease_lost = asyncio.Event()
    await registry._renew_lease_loop("thr", "token", "tenant-a", 0.0, lease_lost)
    assert lease_lost.is_set()


@pytest.mark.asyncio
async def test_bounded_graph_events_aborts_after_lease_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from collections.abc import AsyncIterator

    from src.agentic.api.routes import chat as chat_module

    monkeypatch.setattr(
        chat_module,
        "get_settings",
        lambda: SimpleNamespace(graph_execution_timeout_seconds=30),
    )
    lease_lost = asyncio.Event()

    async def _events() -> AsyncIterator[dict[str, object]]:
        yield {"event": "on_chain_start"}
        lease_lost.set()
        yield {"event": "on_chain_end"}

    graph = SimpleNamespace(astream_events=lambda *_args, **_kwargs: _events())
    events = [
        event
        async for event in chat_module._bounded_graph_events(
            graph, {}, config={}, lease_lost=lease_lost
        )
    ]
    assert events == [
        {"event": "on_chain_start"},
        {
            "__stream_error__": (
                "Thread ownership was lost during execution; the result was discarded."
            )
        },
    ]


@pytest.mark.asyncio
async def test_bounded_graph_events_enforces_wall_clock_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from collections.abc import AsyncIterator

    from src.agentic.api.routes import chat as chat_module

    monkeypatch.setattr(
        chat_module,
        "get_settings",
        lambda: SimpleNamespace(graph_execution_timeout_seconds=0.05),
    )

    async def _events() -> AsyncIterator[dict[str, object]]:
        await asyncio.sleep(30)
        yield {"event": "never"}

    graph = SimpleNamespace(astream_events=lambda *_args, **_kwargs: _events())
    events = [
        event
        async for event in chat_module._bounded_graph_events(
            graph, {}, config={}, lease_lost=None
        )
    ]
    assert events == [{"__stream_error__": "Agent execution timed out."}]


@pytest.mark.asyncio
async def test_bounded_graph_events_cancels_pending_read_on_consumer_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import AsyncIterator

    from src.agentic.api.routes import chat as chat_module

    monkeypatch.setattr(
        chat_module,
        "get_settings",
        lambda: SimpleNamespace(graph_execution_timeout_seconds=30),
    )
    started = asyncio.Event()
    closed = asyncio.Event()

    async def _events() -> AsyncIterator[dict[str, object]]:
        started.set()
        try:
            await asyncio.Event().wait()
            yield {"event": "unreachable"}
        finally:
            closed.set()

    graph = SimpleNamespace(astream_events=lambda *_args, **_kwargs: _events())
    stream = chat_module._bounded_graph_events(graph, {}, config={}, lease_lost=None)

    async def _consume() -> None:
        async for _event in stream:
            pass

    consumer = asyncio.create_task(_consume())
    await asyncio.wait_for(started.wait(), timeout=2.0)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert closed.is_set()


def test_a2a_headers_forward_owner_for_rtbf_purges() -> None:
    from src.agentic.a2a.client import A2AClient

    client = object.__new__(A2AClient)
    client.settings = _settings()
    headers = client._build_headers("tenant-a", owner_id="alice")
    assert headers["X-Tenant-ID"] == "tenant-a"
    assert headers["X-Owner-ID"] == "alice"


def test_a2a_task_store_reads_owner_from_context_headers() -> None:
    from a2a.server.context import ServerCallContext

    from src.agentic.a2a.task_store import RedisTaskStore

    store = RedisTaskStore()
    context = ServerCallContext(
        state={"headers": {"X-Tenant-ID": "tenant-a", "X-Owner-ID": "alice"}}
    )
    assert store._owner_from_context(context) == "alice"
    assert store._tenant_from_context(context) == "tenant-a"


def test_strict_guardrail_timeout_default_allows_gateway_latency() -> None:
    settings = _settings()
    assert settings.semantic_guardrail_timeout_seconds >= 5.0
    assert settings.graph_execution_timeout_seconds >= 300


@pytest.mark.asyncio
async def test_qdrant_dense_retrieval_binds_aclient_when_initialized_in_worker_thread() -> None:
    from src.agentic.rag.retriever import HybridRetriever

    retriever = object.__new__(HybridRetriever)
    retriever.settings = _settings()
    retriever._storage_context = None

    vector_store = SimpleNamespace(_client=object(), _aclient=None)
    aretrieve_calls: list[str] = []
    sync_calls: list[str] = []

    async def _aretrieve(query: str) -> list[str]:
        if vector_store._aclient is None:
            raise ValueError("Async client is not initialized!")
        aretrieve_calls.append(query)
        return ["dense-hit"]

    def _retrieve(query: str) -> list[str]:
        sync_calls.append(query)
        return ["sync-hit"]

    fake_base_retriever = SimpleNamespace(aretrieve=_aretrieve, retrieve=_retrieve)
    retriever._index = SimpleNamespace(
        vector_store=vector_store,
        as_retriever=lambda **_kwargs: fake_base_retriever,
    )

    fake_aclient = object()
    with patch(
        "src.agentic.rag.retriever.get_async_qdrant_client", return_value=fake_aclient
    ):
        result = await retriever._adense_search("policy", top_k=3)

    assert result == ["dense-hit"]
    assert vector_store._aclient is fake_aclient
    assert aretrieve_calls == ["policy"]
    assert sync_calls == []

    # When no async client can be constructed, fall back to sync retrieve instead of failing.
    vector_store._aclient = None
    with patch("src.agentic.rag.retriever.get_async_qdrant_client", return_value=None):
        fallback_result = await retriever._adense_search("policy", top_k=3)

    assert fallback_result == ["sync-hit"]
    assert sync_calls == ["policy"]


@pytest.mark.asyncio
async def test_multi_tool_approval_preserves_prior_tool_results_across_hitl() -> None:
    from langchain_core.messages import AIMessage, ToolMessage

    from src.agentic.a2a.executor import A2AAgentExecutor
    from src.agentic.core.errors import ToolCallApprovalRequired
    from src.agentic.orchestrator.nodes.hitl import compute_step_fingerprint

    step = Step(
        id="s1",
        agent="coding",
        description="Write file A then run check B",
        input_query="Write file A then run check B",
        risk_level="high",
    )
    step_fp = compute_step_fingerprint(step)
    digest_a = canonical_args_digest("repo_write_file", {"path": "a.txt"})
    digest_b = canonical_args_digest("code_exec_python", {"code": "print(1)"})

    # 1. Sub-agent executes approved tool A, then requests approval for tool B.
    seen_messages_per_invoke: list[list[Any]] = []
    invoke_count = 0

    async def _fake_ainvoke(state_dict: dict[str, Any]) -> dict[str, Any]:
        nonlocal invoke_count
        invoke_count += 1
        seen_messages_per_invoke.append(list(state_dict["messages"]))
        if invoke_count == 1:
            raise ToolCallApprovalRequired(
                "code_exec_python", {"code": "print(1)"}, digest_b
            )
        return {"messages": [AIMessage(content="Both A and B finished.")]}

    executor = object.__new__(A2AAgentExecutor)
    executor.card = SimpleNamespace(name="coding")
    executor.graph = SimpleNamespace(ainvoke=_fake_ainvoke)
    executor._execution_context = lambda _req: None  # type: ignore[assignment]
    executor._safe_message = AsyncMock(return_value="user-msg")  # type: ignore[method-assign]

    mcp_mgr = SimpleNamespace(
        _invoke=AsyncMock(side_effect=["wrote a.txt", "ran check B"])
    )
    req1 = A2ATaskRequest(
        task_id="t1",
        target_agent="coding",
        payload=A2ATaskPayload(instruction="Write file A then run check B", context={}),
        metadata={
            "approved_tool_call": {
                "tool_name": "repo_write_file",
                "arguments": {"path": "a.txt"},
                "args_digest": digest_a,
                "step_fingerprint": step_fp,
            }
        },
    )
    with patch(
        "src.agentic.a2a.executor.get_registered_mcp_manager", return_value=mcp_mgr
    ):
        resp1 = await executor._execute_uncached_as_response(req1)

    assert resp1.status == "failed"
    err_payload = __import__("json").loads(resp1.error or "{}")
    assert err_payload["type"] == "tool_call_approval_required"
    assert err_payload["tool_name"] == "code_exec_python"
    assert len(err_payload["completed_tool_calls"]) == 1
    assert err_payload["completed_tool_calls"][0]["tool_name"] == "repo_write_file"
    assert err_payload["completed_tool_calls"][0]["output"] == "wrote a.txt"

    # 2. HITL approves tool B and persists completed_tool_calls into approved_tool_results.
    state = AgentState(
        user_query="Write file A then run check B",
        plan=Plan(goal="g", steps=[step]),
        requires_approval=True,
        pending_approval_step_id="s1",
        pending_tool_approval={
            "step_id": "s1",
            "tool_name": "code_exec_python",
            "arguments": {"code": "print(1)"},
            "args_digest": digest_b,
            "completed_tool_calls": err_payload["completed_tool_calls"],
        },
        approved_tool_call_digests={"s1": [digest_a]},
    )
    with (
        patch(
            "src.agentic.orchestrator.nodes.hitl.interrupt",
            return_value={
                "approved": True,
                "approver_id": "admin",
                "step_id": "s1",
                "fingerprint": step_fp,
                "args_digest": digest_b,
            },
        ),
        patch("src.agentic.orchestrator.nodes.hitl.record_audit_event"),
    ):
        hitl_delta = await hitl_node(state)

    assert hitl_delta["approved_tool_call_digests"]["s1"] == [digest_a, digest_b]
    assert hitl_delta["approved_tool_results"]["s1"]["step_fingerprint"] == step_fp
    assert hitl_delta["approved_tool_results"]["s1"]["results"][0]["output"] == "wrote a.txt"

    # 3. Second continuation receives prior_tool_results and replays both ToolMessages.
    req2 = A2ATaskRequest(
        task_id="t2",
        target_agent="coding",
        payload=A2ATaskPayload(
            instruction="Write file A then run check B",
            context={"prior_tool_results": hitl_delta["approved_tool_results"]["s1"]["results"]},
        ),
        metadata={
            "approved_tool_call": {
                "tool_name": "code_exec_python",
                "arguments": {"code": "print(1)"},
                "args_digest": digest_b,
                "step_fingerprint": step_fp,
            }
        },
    )
    with patch(
        "src.agentic.a2a.executor.get_registered_mcp_manager", return_value=mcp_mgr
    ):
        resp2 = await executor._execute_uncached_as_response(req2)

    assert resp2.status == "completed"
    assert resp2.output == "Both A and B finished."
    tool_msgs = [m for m in seen_messages_per_invoke[1] if isinstance(m, ToolMessage)]
    assert [m.name for m in tool_msgs] == ["repo_write_file", "code_exec_python"]
    assert [m.content for m in tool_msgs] == ["wrote a.txt", "ran check B"]


@pytest.mark.asyncio
@pytest.mark.parametrize("job_type", ["chat", "approval_resume"])
async def test_worker_cancellation_leaves_job_for_visibility_reclaim(
    monkeypatch: pytest.MonkeyPatch, job_type: str
) -> None:
    from src.agentic.api import queue_worker as worker_module
    from src.agentic.api.queue_worker import ChatAsyncWorkerPool
    from src.agentic.core.execution_context import ToolExecutionContext

    graph_started = asyncio.Event()

    class _Graph:
        async def ainvoke(self, _payload: Any, *, config: dict[str, Any]) -> dict[str, Any]:
            graph_started.set()
            await asyncio.Event().wait()
            return {}

        async def aget_state(self, _config: dict[str, Any]) -> Any:
            raise AssertionError("Cancelled graph must not read state")

        def get_state(self, _config: dict[str, Any]) -> Any:
            raise AssertionError("Cancelled graph must not read state")

    record: dict[str, Any] = {
        "job_id": "cancelled-job",
        "job_type": job_type,
        "thread_id": "public-thread",
        "checkpoint_thread_id": "tenant-a:alice:public-thread",
        "owner_id": "alice",
        "tenant_id": "tenant-a",
        "step_id": "step-1",
        "resume_payload": {"approved": True},
        "approval_dedupe_token": "dedupe-token" if job_type == "approval_resume" else "",
        "user": {"user_id": "alice", "tenant_id": "tenant-a", "roles": ["user"]},
        "safe_metadata": {},
        "clean_query": "hello",
        "status": "queued",
    }

    class _Queue:
        def __init__(self) -> None:
            self.ack_calls = 0
            self.stop_heartbeat_calls = 0
            self.release_dedupe_calls = 0
            self.saved_statuses: list[str] = []

        async def claim_job(self, _job_id: str, _worker_id: str) -> dict[str, Any]:
            return record

        def start_job_heartbeat(self, _job_id: str, _worker_id: str) -> object:
            return object()

        async def stop_job_heartbeat(self, _job_id: str) -> None:
            self.stop_heartbeat_calls += 1

        async def acquire_slot(self) -> object:
            return object()

        async def release_slot(self, _ticket: object) -> None:
            return None

        async def _save_job_record(self, _job_id: str, current: dict[str, Any]) -> None:
            self.saved_statuses.append(str(current["status"]))

        async def ack_job(self, _job_id: str) -> None:
            self.ack_calls += 1

        async def release_approval_dedupe(self, _token: str, _job_id: str) -> None:
            self.release_dedupe_calls += 1

    class _Registry:
        async def acquire_lease(self, *_args: Any) -> str:
            return "lease-token"

        def start_lease_heartbeat(self, *_args: Any, **_kwargs: Any) -> object:
            return object()

        async def stop_lease_heartbeat(self, _task: object) -> None:
            return None

        async def release_lease(self, *_args: Any) -> None:
            return None

    queue = _Queue()
    pool = ChatAsyncWorkerPool(
        queue=queue,  # type: ignore[arg-type]
        graph_getter=lambda: _Graph(),
        guardrails_getter=lambda: SimpleNamespace(),
        concurrency=1,
    )
    if job_type == "approval_resume":
        monkeypatch.setattr(pool, "_verify_resume_bindings", AsyncMock())
    registry = _Registry()
    monkeypatch.setattr(worker_module, "get_thread_registry", lambda: registry)
    monkeypatch.setattr(
        worker_module,
        "get_settings",
        lambda: SimpleNamespace(
            graph_recursion_limit=30, graph_execution_timeout_seconds=60
        ),
    )
    monkeypatch.setattr(
        worker_module,
        "build_turn_execution_payload",
        lambda **_kwargs: (
            {},
            ToolExecutionContext(
                agent_name="supervisor",
                step_id="orchestration",
                owner_id="alice",
                tenant_id="tenant-a",
            ),
        ),
    )

    task = asyncio.create_task(pool._process_job("cancelled-job"))
    await asyncio.wait_for(graph_started.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert queue.ack_calls == 0
    assert queue.stop_heartbeat_calls == 1
    assert "running" in queue.saved_statuses
    if job_type == "approval_resume":
        assert queue.release_dedupe_calls == 0


@pytest.mark.asyncio
async def test_open_breaker_fallback_response_never_enters_primary_prompt_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from src.agentic.llm import gateway

    cached: list[tuple[str, str]] = []

    class _Cache:
        def get_response(self, *_args: Any) -> None:
            return None

        def set_response(self, alias: str, _messages: Any, _temperature: float, answer: str) -> None:
            cached.append((alias, answer))

    class _OpenBreaker:
        def should_fallback(self, _alias: str) -> bool:
            return True

    calls: list[str] = []

    class _ResponseModel(gateway._PromptCachedChatOpenAI):
        async def _agenerate(self, _messages: Any, **_kwargs: Any) -> ChatResult:
            calls.append("fallback-response")
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="fallback-answer"))]
            )

    monkeypatch.setattr(gateway, "_circuit_breaker", _OpenBreaker())
    monkeypatch.setattr(gateway, "_validate_fallback_alias", lambda *_args: gateway._FALLBACK_ALIAS)
    monkeypatch.setattr(gateway, "get_prompt_cache", lambda: _Cache())
    model = _ResponseModel(
        model="reasoning-llm",
        api_key="test-key",
        base_url="http://127.0.0.1:9/v1",
        temperature=0.2,
        max_retries=0,
    )
    model._cache_alias = "reasoning-primary-cache"
    model._breaker_alias = "reasoning-llm"
    model._cache_enabled = True

    response = await model.ainvoke([HumanMessage(content="question")])
    assert response.content == "fallback-answer"
    assert calls == ["fallback-response"]
    assert cached == []
