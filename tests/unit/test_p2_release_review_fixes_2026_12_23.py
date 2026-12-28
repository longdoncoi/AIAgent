"""Regression tests for the 2026-12-23 P2 technical-debt review findings."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langgraph.errors import GraphInterrupt
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from src.agentic.a2a import executor_helpers
from src.agentic.a2a.executor_helpers import build_safe_message
from src.agentic.core.config import Settings
from src.agentic.memory import approval_store
from src.agentic.memory.rtbf_keys import _redis_patterns
from src.agentic.observability import tracing
from src.agentic.observability.tracing import traced_operation
from src.agentic.orchestrator.nodes import hitl
from src.agentic.rag.kg import EntityRelationTriple, KnowledgeGraphStore
from src.agentic.safety.guardrails import GuardrailManager


def _kg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> KnowledgeGraphStore:
    monkeypatch.setattr(
        "src.agentic.rag.kg.get_settings",
        lambda: Settings(
            environment="test",
            data_root=tmp_path,
            enable_redis_cache=False,
        ),
    )
    return KnowledgeGraphStore(persist_path=tmp_path / "kg.json")


def test_kg_networkx_query_unions_terms_and_ranks_by_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kg = _kg(tmp_path, monkeypatch)
    security = {
        "tenant_id": "t1",
        "acl": ["public"],
        "department": "*",
        "allowed_roles": ["*"],
    }
    kg.add_triples_batch(
        [
            EntityRelationTriple("VPN Gateway", "requires", "MFA Token", security),
            EntityRelationTriple("VPN Gateway", "protects", "Remote Access", security),
            EntityRelationTriple("Payroll Policy", "requires", "Approval", security),
        ]
    )

    # No single node contains all three words. The previous intersection-based
    # candidate selection returned [] for this multi-word question.
    results = kg.query_graph(
        "VPN gateway policy",
        top_k=3,
        filters={
            "tenant_id": "t1",
            "user_roles": ["user"],
            "department": "engineering",
            "acl_principals": ["public"],
        },
    )

    entities = [result.node.metadata.get("entity") for result in results]
    assert entities == ["VPN Gateway", "Payroll Policy"]
    assert results[0].score == 2.0
    assert results[1].score == 1.0


def test_kg_neo4j_persists_acl_properties_and_reads_user_roles_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kg = _kg(tmp_path, monkeypatch)
    fake_session = MagicMock()
    fake_session.__enter__.return_value = fake_session
    fake_session.__exit__.return_value = None
    fake_session.run.return_value = []
    fake_driver = MagicMock()
    fake_driver.session.return_value = fake_session
    kg._neo4j_driver = fake_driver

    kg.add_triple(
        "ProjectX",
        "requires",
        "Budget",
        {
            "tenant_id": "t1",
            "acl": ["user:alice", "public"],
            "department": "Finance",
            "allowed_roles": ["analyst"],
            "source": "policy.md",
        },
    )
    write_cypher = fake_session.run.call_args.args[0]
    write_params = fake_session.run.call_args.kwargs
    assert "s.acl" in write_cypher
    assert "o.department" in write_cypher
    assert "s.allowed_roles" in write_cypher
    assert write_params["acl"] == ["user:alice", "public"]
    assert write_params["department"] == "finance"
    assert write_params["allowed_roles"] == ["analyst"]
    assert write_params["tenant_id"] == "t1"

    kg.add_triples_batch(
        [
            EntityRelationTriple(
                "Alpha",
                "owns",
                "Beta",
                {
                    "tenant_id": "t1",
                    "acl": ["t1"],
                    "department": "Engineering",
                    "allowed_roles": ["user"],
                    "source": "doc.md",
                },
            )
        ]
    )
    batch_cypher = fake_session.run.call_args.args[0]
    batch_row = fake_session.run.call_args.kwargs["batch"][0]
    assert "row.acl" in batch_cypher
    assert "row.department" in batch_cypher
    assert "row.allowed_roles" in batch_cypher
    assert batch_row["acl"] == ["t1"]
    assert batch_row["department"] == "engineering"
    assert batch_row["allowed_roles"] == ["user"]

    kg._query_neo4j(
        ["projectx"],
        5,
        {
            "tenant_id": "t1",
            "user_roles": ("analyst",),
            "department": "finance",
            "acl_principals": ("user:alice",),
        },
    )
    query_cypher = fake_session.run.call_args.args[0]
    query_params = fake_session.run.call_args.kwargs
    assert "n.allowed_roles" in query_cypher
    assert "n.department" in query_cypher
    assert "n.acl" in query_cypher
    assert query_params["roles"] == ["analyst"]
    assert query_params["tenant_id"] == "t1"


def test_kg_filters_are_normalized_and_consistent_across_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kg = _kg(tmp_path, monkeypatch)
    kg.add_triples_batch(
        [
            EntityRelationTriple(
                "ProjectX",
                "requires",
                "Budget",
                {
                    "tenant_id": "T1",
                    "acl": ["user:alice"],
                    "department": "Finance",
                    "allowed_roles": ["analyst"],
                    "source": "policy.md",
                },
            )
        ]
    )
    node_attrs = kg.graph.nodes["T1::ProjectX"]
    assert node_attrs["department"] == "finance"
    assert node_attrs["allowed_roles"] == ["analyst"]
    assert node_attrs["acl"] == ["user:alice"]

    scope = {
        "tenant_id": "t1",
        "roles": ("analyst",),
        "department": "FINANCE",
        "acl_principals": ("user:alice",),
    }
    results = kg.query_graph("ProjectX", top_k=5, filters=scope)
    assert [result.node.metadata.get("entity") for result in results] == ["ProjectX"]
    assert results[0].node.metadata["department"] == "finance"

    # user_roles wins over legacy roles; mismatches fail closed.
    assert kg.query_graph("ProjectX", filters={**scope, "user_roles": ["guest"]}) == []
    assert kg.query_graph("ProjectX", filters={**scope, "department": "engineering"}) == []
    assert kg.query_graph(
        "ProjectX", filters={**scope, "acl_principals": ("user:bob",)}
    ) == []

    # Partial filters apply the same optional-key semantics as Neo4j Cypher.
    assert len(kg.query_graph("ProjectX", filters={"tenant_id": "T1"})) == 1
    assert kg.query_graph("ProjectX", filters={"tenant_id": "other"}) == []

    fake_session = MagicMock()
    fake_session.run.return_value = []
    fake_driver = MagicMock()
    fake_driver.session.return_value.__enter__.return_value = fake_session
    kg._neo4j_driver = fake_driver
    kg._query_neo4j(["projectx"], 5, scope)
    params = fake_session.run.call_args.kwargs
    assert params["tenant_id"] == "t1"
    assert params["roles"] == ["analyst"]
    assert params["department"] == "finance"
    assert params["acl_principals"] == ["user:alice"]


@pytest.mark.asyncio
async def test_subagent_build_safe_message_applies_tenant_pii_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = GuardrailManager()
    manager.settings = Settings(
        environment="test",
        pii_redaction_enabled=True,
        tenant_input_pii_masking_disabled=["crm-tenant"],
    )
    monkeypatch.setattr(executor_helpers, "get_guardrails", lambda: manager)

    def _request(metadata: dict[str, object]) -> SimpleNamespace:
        return SimpleNamespace(
            metadata=metadata,
            payload=SimpleNamespace(
                instruction="lookup alice@example.com",
                context={
                    "contact": "bob@example.com",
                    "nested": {"email": "carol@example.com"},
                },
            ),
        )

    opted_out = await build_safe_message(
        _request({"tenant_id": "crm-tenant"})  # type: ignore[arg-type]
    )
    opted_out_text = str(opted_out.content)
    assert "alice@example.com" in opted_out_text
    assert "bob@example.com" in opted_out_text
    assert "carol@example.com" in opted_out_text

    nested_context = manager.sanitize_context(
        {"deep": {"email": "dave@example.com"}}, tenant_id="crm-tenant"
    )
    assert nested_context["deep"]["email"] == "dave@example.com"

    masked = await build_safe_message(
        _request({"tenant_id": "other-tenant"})  # type: ignore[arg-type]
    )
    masked_text = str(masked.content)
    assert "alice@example.com" not in masked_text
    assert "bob@example.com" not in masked_text
    assert "carol@example.com" not in masked_text
    assert "[REDACTED_EMAIL]" in masked_text

    default_masked = await build_safe_message(
        _request({})  # type: ignore[arg-type]
    )
    assert "alice@example.com" not in str(default_masked.content)


@pytest.mark.asyncio
async def test_traced_operation_treats_graph_interrupt_as_expected_control_flow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(
        tracing,
        "get_tracer",
        lambda name="agentic-platform": provider.get_tracer(name),
    )
    try:

        @traced_operation("test.hitl_pause")
        async def _pause() -> None:
            raise GraphInterrupt()

        with pytest.raises(GraphInterrupt):
            await _pause()

        @traced_operation("test.real_error")
        async def _fail() -> None:
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            await _fail()
    finally:
        provider.shutdown()

    spans = {span.name: span for span in exporter.get_finished_spans()}
    pause_span = spans["test.hitl_pause"]
    assert pause_span.status.status_code == StatusCode.UNSET
    assert (pause_span.attributes or {}).get("graph.interrupt") is True
    assert not [event for event in pause_span.events if event.name == "exception"]

    error_span = spans["test.real_error"]
    assert error_span.status.status_code == StatusCode.ERROR
    assert any(event.name == "exception" for event in error_span.events)


class _IndexedFakeRedis:
    """Redis double with sorted-set expiry index support and SCAN tracking."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.scan_calls = 0
        self.scan_results: list[str] = []

    def set(
        self,
        key: str,
        value: str,
        nx: bool = False,
        ex: int | None = None,
    ) -> bool | None:
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    def get(self, key: str) -> str | None:
        return self.store.get(key)

    def delete(self, key: str) -> int:
        return 1 if self.store.pop(key, None) is not None else 0

    def zadd(self, name: str, mapping: dict[str, float]) -> int:
        bucket = self.zsets.setdefault(name, {})
        added = sum(1 for member in mapping if member not in bucket)
        bucket.update(mapping)
        return added

    def zrem(self, name: str, member: str) -> int:
        bucket = self.zsets.get(name, {})
        return 1 if bucket.pop(member, None) is not None else 0

    def zremrangebyscore(self, name: str, minimum: float, maximum: float) -> int:
        bucket = self.zsets.get(name, {})
        expired = [
            member
            for member, score in bucket.items()
            if minimum <= score <= maximum
        ]
        for member in expired:
            bucket.pop(member, None)
        return len(expired)

    def zcard(self, name: str) -> int:
        return len(self.zsets.get(name, {}))

    def ttl(self, key: str) -> int:
        return 3600 if key in self.store else -2

    def scan_iter(self, match: str = "*", count: int = 200) -> Iterator[str]:
        self.scan_calls += 1
        yield from self.scan_results


def test_hitl_pending_gauge_uses_indexed_count_without_keyspace_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _IndexedFakeRedis()
    fake.store[approval_store._INDEX_READY_KEY] = "1"
    monkeypatch.setattr(approval_store, "_client", lambda: fake)

    approval_store.save_pending_approval(
        {"tenant_id": "t1", "thread_id": "thr-1", "owner_id": "u1"}
    )
    approval_store.save_pending_approval(
        {"tenant_id": "t1", "thread_id": "thr-2", "owner_id": "u2"}
    )
    assert hitl._read_shared_pending_approvals() == 2.0
    assert fake.scan_calls == 0

    approval_store.delete_pending_approval("t1", "thr-1")
    assert hitl._read_shared_pending_approvals() == 1.0
    assert fake.scan_calls == 0

    # Expired index entries are dropped without walking the Redis keyspace.
    fake.zsets[approval_store._INDEX_KEY]["agentic:approval:pending:t1:thr-2"] = 0.0
    assert hitl._read_shared_pending_approvals() == 0.0
    assert fake.scan_calls == 0


def test_hitl_pending_count_backfills_legacy_records_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _IndexedFakeRedis()
    legacy_key = "agentic:approval:pending:t1:legacy"
    fake.store[legacy_key] = json.dumps(
        {"tenant_id": "t1", "thread_id": "legacy"}
    )
    fake.scan_results = [legacy_key]
    monkeypatch.setattr(approval_store, "_client", lambda: fake)

    assert hitl._read_shared_pending_approvals() == 1.0
    assert fake.scan_calls == 1
    # Subsequent scrapes use the index and never scan the keyspace again.
    assert hitl._read_shared_pending_approvals() == 1.0
    assert fake.scan_calls == 1


def test_architecture_docs_list_actual_sse_events() -> None:
    arch = Path("Architecture.md").read_text(encoding="utf-8")
    for obsolete in (
        "`tool_call` (tên và tham số công cụ)",
        "`tool_result`",
        "`done`",
        "phát sự kiện `interrupt` qua SSE",
    ):
        assert obsolete not in arch
    for event in (
        "start",
        "queued",
        "plan",
        "step_progress",
        "step_complete",
        "token",
        "safety_flag",
        "hitl_required",
        "final",
        "error",
    ):
        assert f"`{event}`" in arch


def test_rtbf_does_not_bypass_pending_approval_index_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patterns = _redis_patterns(
        {"thread:abc"}, "public-1", owner_id="alice", tenant_id="t1"
    )
    assert not any(
        pattern.startswith("agentic:approval:pending:") for pattern in patterns
    )

    fake = _IndexedFakeRedis()
    fake.store[approval_store._INDEX_READY_KEY] = "1"
    monkeypatch.setattr(approval_store, "_client", lambda: fake)
    approval_store.save_pending_approval(
        {"tenant_id": "t1", "thread_id": "thr-1", "owner_id": "u1"}
    )
    approval_store.save_pending_approval(
        {"tenant_id": "t1", "thread_id": "thr-2", "owner_id": "u2"}
    )
    fake.scan_results = [
        key for key in fake.store if key.startswith(approval_store._PREFIX)
    ]
    deleted = approval_store.purge_pending_approvals_for_user(
        "u1", "t1", {"thr-1"}, client=fake
    )
    assert deleted == 1
    assert hitl._read_shared_pending_approvals() == 1.0
    assert set(fake.zsets[approval_store._INDEX_KEY]) == {
        "agentic:approval:pending:t1:thr-2"
    }
