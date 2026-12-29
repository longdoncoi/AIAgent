"""Regression tests for the P1 findings of the 2026-12-20 go-live review.

Covers:
1. Billing ledger durability (postgres_uri + pool + Alembic table + batching)
   and billing-grade cost separation (estimate vs provider/tariff).
2. Full RAG ingest in local mode preserving vectors of unchanged files and
   strict environments refusing the pod-local index.
3. HITL pending gauge idempotency across pods/TTL and durable-count reads.
4. Checkpoint retention query shape, explicit schema errors and observability.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import psycopg
import pytest

from src.agentic.core.config import Settings
from src.agentic.llm.gateway import _extract_provider_cost, _record_cost
from src.agentic.observability.billing_ledger import (
    flush_billing_ledger,
    get_local_billing_ledger,
    record_billing_usage,
    reset_billing_ledger_state,
)
from src.agentic.observability.metrics import COST_BILLING_TOTAL


class _FakeCursor:
    def __init__(self, log: list[tuple[str, Any, Any]]) -> None:
        self._log = log

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def executemany(self, sql: str, rows: list[tuple[object, ...]]) -> None:
        self._log.append(("executemany", sql, list(rows)))


class _FakeConnection:
    def __init__(self, log: list[tuple[str, Any, Any]]) -> None:
        self._log = log

    def __enter__(self) -> _FakeConnection:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._log)

    def commit(self) -> None:
        self._log.append(("commit", None, None))


class _FakePool:
    def __init__(self) -> None:
        self.log: list[tuple[str, Any, Any]] = []

    def connection(self) -> _FakeConnection:
        return _FakeConnection(self.log)


# ---------------------------------------------------------------------------
# 1. Billing ledger
# ---------------------------------------------------------------------------


def test_billing_ledger_flushes_batches_through_pool_without_runtime_ddl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.observability import billing_ledger as bl

    bl.reset_billing_ledger_state()
    settings = Settings(
        environment="test",
        use_postgres_checkpoint=True,
        billing_ledger_batch_size=2,
        billing_ledger_flush_interval_seconds=60,
    )
    monkeypatch.setattr(bl, "get_settings", lambda: settings)
    pool = _FakePool()
    monkeypatch.setattr(bl, "get_registered_postgres_pool", lambda: pool)

    record_billing_usage(
        client_id="Client-A",
        department="Finance",
        environment="staging",
        model_alias="fast-llm",
        prompt_tokens=100,
        completion_tokens=50,
        total_cost_usd=0.123,
        cost_source="tariff",
    )
    record_billing_usage(
        client_id="client-b",
        department="eng",
        environment="staging",
        model_alias="fast-llm",
        prompt_tokens=10,
        completion_tokens=5,
        total_cost_usd=0.01,
    )
    # Postgres backend must queue rows, not write to the local dev buffer.
    assert get_local_billing_ledger() == []

    written = flush_billing_ledger()
    assert written == 2
    assert len(pool.log) == 2
    kind, sql, rows = pool.log[0]
    assert kind == "executemany"
    assert "INSERT INTO agent_billing_ledger" in sql
    assert "CREATE TABLE" not in sql.upper()
    assert "recorded_at" in sql and "cost_source" in sql
    assert len(rows) == 2
    assert rows[0][1] == "client-a"  # normalized
    assert rows[0][8] == "tariff"
    assert rows[1][8] == "estimate"  # default when source is omitted
    assert pool.log[1][0] == "commit"
    assert flush_billing_ledger() == 0
    bl.reset_billing_ledger_state()


def test_billing_ledger_uses_postgres_uri_and_requeues_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    from src.agentic.observability import billing_ledger as bl

    bl.reset_billing_ledger_state()
    settings = Settings(
        environment="test",
        billing_ledger_backend="postgres",
        postgres_uri="postgresql://app:secret@pgbouncer-svc:6432/agentic_db",
        billing_ledger_flush_interval_seconds=60,
    )
    monkeypatch.setattr(bl, "get_settings", lambda: settings)
    monkeypatch.setattr(bl, "get_registered_postgres_pool", lambda: None)

    captured: dict[str, Any] = {}

    def _fake_connect(uri: str, **kwargs: Any) -> Any:
        captured["uri"] = uri
        captured["kwargs"] = kwargs
        raise OSError("postgres down")

    monkeypatch.setattr(psycopg, "connect", _fake_connect)

    record_billing_usage(
        client_id="c",
        department="d",
        environment="production",
        model_alias="fast-llm",
        prompt_tokens=1,
        completion_tokens=1,
        total_cost_usd=0.01,
    )
    assert flush_billing_ledger() == 0
    assert captured["uri"] == "postgresql://app:secret@pgbouncer-svc:6432/agentic_db"
    assert captured["kwargs"].get("prepare_threshold") is None
    # Failed rows stay queued for the next flush instead of being dropped.
    assert len(bl._queued_billing_rows()) == 1
    bl.reset_billing_ledger_state()


def test_billing_ledger_skips_postgres_on_non_db_agent_role_without_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.observability import billing_ledger as bl

    bl.reset_billing_ledger_state()
    settings = SimpleNamespace(
        environment="production",
        is_production=True,
        is_strict_environment=True,
        service_role="agent",
        billing_ledger_backend="auto",
        use_postgres_checkpoint=True,
    )
    monkeypatch.setattr(bl, "get_settings", lambda: settings)
    monkeypatch.setattr(bl, "get_registered_postgres_pool", lambda: None)

    record_billing_usage(
        client_id="client-x",
        department="eng",
        environment="production",
        model_alias="fast-llm",
        prompt_tokens=10,
        completion_tokens=5,
        total_cost_usd=0.05,
        cost_source="provider",
    )
    # Non-DB sub-agent role must not queue rows for a non-existent Postgres pool.
    assert bl._queued_billing_rows() == []
    assert len(get_local_billing_ledger()) == 1
    bl.reset_billing_ledger_state()


def test_api_and_worker_flush_billing_ledger_before_closing_checkpointer() -> None:
    import asyncio

    from src.agentic.api import main as main_mod
    from src.agentic.api import worker_main

    with patch("src.agentic.observability.billing_ledger.flush_billing_ledger", return_value=3) as mock_flush:
        asyncio.run(main_mod._flush_billing_ledger())
        asyncio.run(worker_main._flush_billing_ledger())
    assert mock_flush.call_count == 2

    worker_labels = [label for label, _closer in worker_main._CLOSERS]
    assert "billing ledger" in worker_labels
    assert worker_labels.index("billing ledger") < worker_labels.index("checkpointer")


def test_gateway_estimate_is_not_exported_as_billing_grade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.llm import gateway

    reset_billing_ledger_state()
    settings = Settings(environment="test", billing_ledger_backend="local")
    monkeypatch.setattr(gateway, "get_settings", lambda: settings)

    def _billing_value() -> float:
        tags = gateway.cost_allocation_tags("test")
        return COST_BILLING_TOTAL.labels(
            client_id=tags["client_id"],
            department=gateway.bound_metric_label("department", tags["department"]),
            env=tags["env"],
        )._value.get()

    before = _billing_value()
    _record_cost("fast-llm", prompt_tokens=1000, completion_tokens=500)
    after = _billing_value()
    assert after == before
    ledger = get_local_billing_ledger()
    assert ledger[-1]["cost_source"] == "estimate"

    # Provider-reported cost (same value LiteLLM writes to spend logs) is billed.
    _record_cost("fast-llm", 1000, 500, provider_cost_usd=0.42)
    after_provider = _billing_value()
    assert after_provider == pytest.approx(after + 0.42)
    assert get_local_billing_ledger()[-1]["cost_source"] == "provider"
    assert get_local_billing_ledger()[-1]["total_cost_usd"] == pytest.approx(0.42)
    reset_billing_ledger_state()


def test_gateway_operator_tariff_is_billing_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.agentic.llm import gateway

    reset_billing_ledger_state()
    tariff_file = tmp_path / "billing_tariff.json"
    tariff_file.write_text(
        '{"fast-llm": {"prompt": 1.0, "completion": 2.0}}', encoding="utf-8"
    )
    settings = Settings(
        environment="test",
        billing_ledger_backend="local",
        llm_billing_price_table_path=tariff_file,
    )
    monkeypatch.setattr(gateway, "get_settings", lambda: settings)

    def _billing_value() -> float:
        tags = gateway.cost_allocation_tags("test")
        return COST_BILLING_TOTAL.labels(
            client_id=tags["client_id"],
            department=gateway.bound_metric_label("department", tags["department"]),
            env=tags["env"],
        )._value.get()

    before = _billing_value()
    _record_cost("fast-llm", prompt_tokens=1000, completion_tokens=500)
    after = _billing_value()
    # 1.0 * 1000/1000 + 2.0 * 500/1000 = 2.0
    assert after == pytest.approx(before + 2.0)
    assert get_local_billing_ledger()[-1]["cost_source"] == "tariff"
    reset_billing_ledger_state()


def test_extract_provider_cost_reads_litellm_response_cost() -> None:
    from langchain_core.outputs import LLMResult

    assert (
        _extract_provider_cost(
            LLMResult(generations=[], llm_output={"response_cost": 0.25})
        )
        == 0.25
    )
    assert _extract_provider_cost(LLMResult(generations=[], llm_output={})) is None
    assert (
        _extract_provider_cost(
            LLMResult(generations=[], llm_output={"response_cost": "not-a-number"})
        )
        is None
    )


# ---------------------------------------------------------------------------
# 2. Full RAG ingest in local mode
# ---------------------------------------------------------------------------


def test_full_ingest_preserves_unchanged_vectors_in_local_mode(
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
        lambda: Settings(
            environment="test",
            enable_qdrant=False,
            ingestion_batch_size=64,
            data_root=tmp_path,
        ),
    )
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    index_dir = tmp_path / "index"
    first = raw_dir / "first.md"
    second = raw_dir / "second.md"
    first.write_text("# First\n\nfirst document body", encoding="utf-8")
    second.write_text("# Second\n\nsecond document body", encoding="utf-8")

    def _vectors() -> dict[str, Any]:
        context = StorageContext.from_defaults(persist_dir=str(index_dir))
        return dict(context.vector_stores["default"].data.embedding_dict)

    with (
        patch("src.agentic.rag.embedding.configure_embedding_model"),
        patch("src.agentic.rag.retriever.get_qdrant_vector_store", return_value=None),
    ):
        ingestion.ingest_documents(raw_data_dir=raw_dir, index_persist_dir=index_dir)
        manifest = ingestion._load_manifest(index_dir)
        first_ids = set(manifest["sources"][str(first.resolve())])
        second_ids = set(manifest["sources"][str(second.resolve())])
        assert first_ids and second_ids
        vectors = _vectors()
        assert first_ids <= set(vectors) and second_ids <= set(vectors)

        # Second full ingest with zero changed files must keep every vector.
        ingestion.ingest_documents(raw_data_dir=raw_dir, index_persist_dir=index_dir)
        vectors_after = _vectors()
        assert first_ids <= set(vectors_after)
        assert second_ids <= set(vectors_after)

        # Removing one source prunes only its vectors.
        second.unlink()
        ingestion.ingest_documents(raw_data_dir=raw_dir, index_persist_dir=index_dir)
        vectors_pruned = _vectors()
        assert first_ids <= set(vectors_pruned)
        assert set(vectors_pruned).isdisjoint(second_ids)


def test_full_ingest_preserves_external_cdc_docstore_nodes_in_local_mode(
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
        lambda: Settings(
            environment="test",
            enable_qdrant=False,
            ingestion_batch_size=64,
            data_root=tmp_path,
        ),
    )
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    external_dir = tmp_path / "external_cdc"
    external_dir.mkdir()
    index_dir = tmp_path / "index"

    main_doc = raw_dir / "main.md"
    ext_doc = external_dir / "ext.md"
    main_doc.write_text("# Main\n\nmain corpus body", encoding="utf-8")
    ext_doc.write_text("# External\n\nexternal cdc document body", encoding="utf-8")

    with (
        patch("src.agentic.rag.embedding.configure_embedding_model"),
        patch("src.agentic.rag.retriever.get_qdrant_vector_store", return_value=None),
    ):
        ingestion.ingest_single_document(ext_doc, index_persist_dir=index_dir)
        manifest_before = ingestion._load_manifest(index_dir)
        ext_ids = set(manifest_before["sources"][str(ext_doc)])
        assert ext_ids

        ingestion.ingest_documents(raw_data_dir=raw_dir, index_persist_dir=index_dir)
        context = StorageContext.from_defaults(persist_dir=str(index_dir))
        vectors = dict(context.vector_stores["default"].data.embedding_dict)
        docstore_docs = context.docstore.docs
        assert ext_ids <= set(vectors)
        assert ext_ids <= set(docstore_docs)


def test_strict_environment_with_qdrant_key_forces_qdrant_on() -> None:
    settings = Settings(
        environment="production",
        service_role="all",
        jwt_secret_key=("strict-jwt-" + "secret-key-unique-32chars"),
        jwt_algorithm="RS256",
        jwt_allowed_algorithms=["RS256"],
        jwt_jwks_url="https://auth.example.com/.well-known/jwks.json",
        allowed_origins=["https://app.example.com"],
        s2s_internal_token="strict-s2s-internal-token-32-chars",
        checkpoint_hmac_secret="strict-checkpoint-hmac-secret-32-ch",
        approval_private_key=("AAECAwQFBgcICQoLDA0ODxAR" + "EhMUFRYXGBkaGxwdHh8"),
        litellm_api_key="sk-strict-real-key",
        neo4j_password="strict-neo4j-password",
        postgres_uri="postgresql://app:real@pgbouncer-svc:6432/agentic_db",
        require_authentication=True,
        use_postgres_checkpoint=True,
        enable_qdrant=False,
        qdrant_api_key="strict-qdrant-key",
        fast_heuristic_planner=False,
        redis_url="redis://redis-cache:6379/0",
        redis_state_url="redis://redis-state:6379/0",
    )
    assert settings.enable_qdrant is True


def test_strict_environment_rejects_non_durable_billing_local_backend() -> None:
    with pytest.raises(ValueError, match="billing_ledger_backend"):
        Settings(
            environment="production",
            service_role="all",
            jwt_secret_key=("strict-jwt-" + "secret-key-unique-32chars"),
            jwt_algorithm="RS256",
            jwt_allowed_algorithms=["RS256"],
            jwt_jwks_url="https://auth.example.com/.well-known/jwks.json",
            allowed_origins=["https://app.example.com"],
            s2s_internal_token="strict-s2s-internal-token-32-chars",
            checkpoint_hmac_secret="strict-checkpoint-hmac-secret-32-ch",
            approval_private_key=("AAECAwQFBgcICQoLDA0ODxAR" + "EhMUFRYXGBkaGxwdHh8"),
            litellm_api_key="sk-strict-real-key",
            neo4j_password="strict-neo4j-password",
            postgres_uri="postgresql://app:real@pgbouncer-svc:6432/agentic_db",
            require_authentication=True,
            use_postgres_checkpoint=True,
            qdrant_api_key="strict-qdrant-key",
            fast_heuristic_planner=False,
            billing_ledger_backend="local",
            redis_url="redis://redis-cache:6379/0",
            redis_state_url="redis://redis-state:6379/0",
        )


def test_full_ingest_refuses_pod_local_index_in_strict_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.agentic.rag import ingestion

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "doc.md").write_text("# Doc\n\nbody", encoding="utf-8")
    monkeypatch.setattr(
        ingestion,
        "get_settings",
        lambda: Settings(
            environment="test",
            enable_qdrant=False,
            ingestion_batch_size=64,
            data_root=tmp_path,
        ),
    )
    monkeypatch.setattr(
        "src.agentic.rag.ingest_persist.is_strict_env", lambda _s: True
    )
    with (
        patch("src.agentic.rag.embedding.configure_embedding_model"),
        patch("src.agentic.rag.retriever.get_qdrant_vector_store", return_value=None),
        pytest.raises(RuntimeError, match="pod-local vector index"),
    ):
        ingestion.ingest_documents(
            raw_data_dir=raw_dir, index_persist_dir=tmp_path / "index"
        )


# ---------------------------------------------------------------------------
# 3. HITL pending gauge
# ---------------------------------------------------------------------------


class _FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}

    def set(
        self, key: str, value: bytes, nx: bool = False, ex: int | None = None
    ) -> bool | None:
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    def delete(self, key: str) -> int:
        return 1 if self.store.pop(key, None) is not None else 0

    def get(self, key: str) -> bytes | None:
        return self.store.get(key)


def test_hitl_pending_slot_claim_is_idempotent_across_pods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.orchestrator.nodes import hitl

    fake = _FakeRedis()
    monkeypatch.setattr(hitl, "_slot_redis_client", lambda: fake)
    hitl._PENDING_APPROVAL_KEYS.clear()
    pending_key = "thr-1:turn-1:step-1:fp:digest"

    assert hitl._claim_pending_slot(pending_key) is True
    # A resume replay on a different pod has an empty local cache but the same
    # durable marker, so it must not claim (and increment) a second time.
    hitl._PENDING_APPROVAL_KEYS.clear()
    assert hitl._claim_pending_slot(pending_key) is False
    assert len(fake.store) == 1

    hitl._release_pending_slot(pending_key)
    assert fake.store == {}


def test_pending_gauge_prefers_durable_count_over_legacy_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.orchestrator.nodes import hitl

    monkeypatch.setattr(hitl, "count_pending_approvals", lambda: 3)
    fake = _FakeRedis()
    fake.store[hitl._PENDING_REDIS_KEY] = b"99"
    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", lambda _url: fake)
    monkeypatch.setattr(
        "src.agentic.core.config.get_settings",
        lambda: SimpleNamespace(redis_state_url="redis://state:6379/0", redis_url=""),
    )
    assert hitl._read_shared_pending_approvals() == 3.0


def test_pending_gauge_falls_back_to_counter_when_durable_count_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.orchestrator.nodes import hitl

    def _boom() -> int:
        raise RuntimeError("approval store unavailable")

    monkeypatch.setattr(hitl, "count_pending_approvals", _boom)
    fake = _FakeRedis()
    fake.store[hitl._PENDING_REDIS_KEY] = b"7"
    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", lambda _url: fake)
    monkeypatch.setattr(
        "src.agentic.core.config.get_settings",
        lambda: SimpleNamespace(redis_state_url="redis://state:6379/0", redis_url=""),
    )
    assert hitl._read_shared_pending_approvals() == 7.0


# ---------------------------------------------------------------------------
# 4. Checkpoint retention
# ---------------------------------------------------------------------------


class _UndefinedColumn(psycopg.Error):
    sqlstate = "42703"


class _RaisingCursor:
    def __enter__(self) -> _RaisingCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        raise _UndefinedColumn("column created_at does not exist")


class _RaisingConn:
    def __enter__(self) -> _RaisingConn:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def cursor(self) -> _RaisingCursor:
        return _RaisingCursor()


class _RaisingPool:
    def connection(self) -> _RaisingConn:
        return _RaisingConn()


def test_checkpoint_retention_missing_created_at_fails_with_actionable_error() -> None:
    from src.agentic.memory.data_lifecycle import (
        PurgeBackendUnavailable,
        cleanup_stale_postgres_checkpoints,
    )

    with pytest.raises(PurgeBackendUnavailable, match="002_checkpoint_retention"):
        cleanup_stale_postgres_checkpoints(86400 * 30, pool=_RaisingPool())


def test_checkpoint_retention_sql_uses_index_friendly_anti_join() -> None:
    from src.agentic.memory import data_lifecycle

    assert "GROUP BY" not in data_lifecycle._COUNT_STALE_THREADS_SQL
    assert "HAVING" not in data_lifecycle._COUNT_STALE_THREADS_SQL
    assert "EXCEPT" in data_lifecycle._COUNT_STALE_THREADS_SQL
    for sql in data_lifecycle._DELETE_STALE_SQL.values():
        assert "GROUP BY" not in sql
        assert "EXCEPT" in sql
    assert "created_at" in data_lifecycle._COUNT_STALE_THREADS_SQL


def test_scheduled_retention_failure_is_logged_as_warning_and_counted(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import asyncio
    import logging

    from src.agentic.api import main as main_mod
    from src.agentic.observability.metrics import OBSERVABILITY_ERRORS_TOTAL

    stop = asyncio.Event()

    async def _fake_wait_for(awaitable: Any, timeout: float) -> None:
        awaitable.close()
        stop.set()
        raise TimeoutError

    class _LTM:
        def delete_older_than(self, days: int) -> int:
            return 0

    monkeypatch.setattr(main_mod.asyncio, "wait_for", _fake_wait_for)
    monkeypatch.setattr(
        main_mod,
        "get_settings",
        lambda: SimpleNamespace(
            use_postgres_checkpoint=True,
            data_retention_interval_seconds=60,
            ltm_retention_days=90,
            checkpoint_retention_seconds=3600,
        ),
    )
    monkeypatch.setattr(
        "src.agentic.memory.long_term.get_long_term_store", lambda: _LTM()
    )

    def _missing_column(*args: Any, **kwargs: Any) -> int:
        raise RuntimeError("checkpoints.created_at is missing")

    monkeypatch.setattr(
        "src.agentic.memory.data_lifecycle.cleanup_stale_postgres_checkpoints",
        _missing_column,
    )
    metric = OBSERVABILITY_ERRORS_TOTAL.labels(component="checkpoint_retention")
    before = metric._value.get()
    with caplog.at_level(logging.WARNING, logger="agentic-platform"):
        asyncio.run(main_mod._run_retention_cleanup(stop))
    assert metric._value.get() == before + 1
    assert any(
        "Scheduled Postgres checkpoint cleanup failed" in record.getMessage()
        for record in caplog.records
    )


def test_alembic_file_config_preserves_existing_loggers() -> None:
    env_text = Path("migrations/env.py").read_text(encoding="utf-8")
    assert "disable_existing_loggers=False" in env_text
