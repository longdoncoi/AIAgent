"""Data-lifecycle operations for privacy compliance (Right To Be Forgotten).
The purge service deliberately fans out to *every* store that can hold
personal data for a principal:
1. PostgreSQL LangGraph checkpoint tables (``checkpoints``,
   ``checkpoint_blobs``, ``checkpoint_writes``).
2. Redis checkpoint / writes / index / thread-owner keys (SCAN only, never
   ``KEYS``).
3. Long-term memory (semantic / episodic / procedural records).
4. RAG cache entries (best-effort, via the public invalidation API).
Every SQL statement is fully parameterised; all Redis glob patterns are built
from validated, escaped identifiers. The operation is idempotent: a second
purge reports zero deletions.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import psycopg

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.execution_context import cost_allocation_tags
from src.agentic.memory.long_term import MemoryEntry, get_long_term_store
from src.agentic.memory.rtbf_keys import (
    _OWNER_THREADS_PREFIX,
    _add_scoped_candidates,
    _purge_qdrant_partition,
    _purge_tenant_raw_files,
    _redis_patterns,
)
from src.agentic.memory.short_term import get_postgres_pool
from src.agentic.memory.thread_registry import get_thread_registry

logger = logging.getLogger(__name__)
_AUDIT_LOGGER = logging.getLogger("agentic.audit.data_lifecycle")
# Hardcoded table names keep the SQL text free of any caller-controlled data.
# Every value is supplied through DB-API parameters. Ordered child-before-parent
# so foreign-key or dependent rows are removed cleanly before parent checkpoints.
_CHECKPOINT_SQL: dict[str, tuple[str, str]] = {
    "checkpoint_writes": (
        "DELETE FROM checkpoint_writes WHERE thread_id = %s",
        "SELECT COUNT(*) FROM checkpoint_writes WHERE thread_id = %s",
    ),
    "checkpoint_blobs": (
        "DELETE FROM checkpoint_blobs WHERE thread_id = %s",
        "SELECT COUNT(*) FROM checkpoint_blobs WHERE thread_id = %s",
    ),
    "checkpoints": (
        "DELETE FROM checkpoints WHERE thread_id = %s",
        "SELECT COUNT(*) FROM checkpoints WHERE thread_id = %s",
    ),
}
_THREAD_ENUMERATION_SQL = (
    "SELECT DISTINCT thread_id FROM checkpoints "
    "WHERE (metadata->>'user_id' = %s OR metadata->>'owner_id' = %s)"
)
# A thread is stale when none of its checkpoints is newer than the retention
# cutoff. Expressed as an anti-join over the created_at and thread_id indexes
# instead of GROUP BY/HAVING MAX(created_at), which had to aggregate every row
# of the checkpoints table on each retention run.
_STALE_THREADS_SUBQUERY = (
    "(SELECT thread_id FROM checkpoints "
    "EXCEPT "
    "SELECT thread_id FROM checkpoints "
    "WHERE created_at >= NOW() - (%s * INTERVAL '1 second'))"
)
_COUNT_STALE_THREADS_SQL = (
    "SELECT COUNT(*) FROM " + _STALE_THREADS_SUBQUERY + " AS stale_threads"
)
_DELETE_STALE_SQL: dict[str, str] = {
    table: f"DELETE FROM {table} WHERE thread_id IN " + _STALE_THREADS_SUBQUERY
    for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints")
}
# Keep RTBF identifier validation aligned with the auth layer: federated
# subjects such as ``auth0|123`` contain ``|`` and must remain erasable.
_IDENTIFIER = re.compile(r"^[A-Za-z0-9_.:@\-|]{1,255}$")
class PurgePermissionError(PermissionError):
    """Raised when the requested thread is owned by a different principal."""
class PurgeBackendUnavailable(RuntimeError):
    """Raised when ownership cannot be proven before destructive deletion."""
@dataclass
class PurgeReport:
    """Structured, auditable result of a ``purge_user_data`` invocation."""
    user_id: str
    thread_id: str | None = None
    dry_run: bool = False
    checkpoint_thread_ids: list[str] = field(default_factory=list)
    postgres_rows_deleted: dict[str, int] = field(default_factory=dict)
    redis_keys_deleted: int = 0
    redis_keys: list[str] = field(default_factory=list)
    a2a_task_keys_deleted: int = 0
    a2a_idempotency_keys_deleted: int = 0
    chat_job_keys_deleted: int = 0
    long_term_entries_deleted: int = 0
    long_term_entry_ids: list[str] = field(default_factory=list)
    rag_cache_entries_invalidated: int = 0
    qdrant_points_deleted: int = 0
    knowledge_graph_nodes_deleted: int = 0
    raw_files_deleted: int = 0
    errors: list[str] = field(default_factory=list)
    @property
    def status(self) -> str:
        """``partial`` on error, ``dry_run`` for previews, otherwise ``ok``."""
        if self.errors:
            return "partial"
        if self.dry_run:
            return "dry_run"
        return "ok"
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation for the API/CLI."""
        return {
            "user_id": self.user_id,
            "thread_id": self.thread_id,
            "status": self.status,
            "dry_run": self.dry_run,
            "checkpoint_thread_ids": list(self.checkpoint_thread_ids),
            "postgres_rows_deleted": dict(self.postgres_rows_deleted),
            "redis_keys_deleted": self.redis_keys_deleted,
            "redis_keys": list(self.redis_keys),
            "a2a_task_keys_deleted": self.a2a_task_keys_deleted,
            "a2a_idempotency_keys_deleted": self.a2a_idempotency_keys_deleted,
            "chat_job_keys_deleted": self.chat_job_keys_deleted,
            "long_term_entries_deleted": self.long_term_entries_deleted,
            "long_term_entry_ids": list(self.long_term_entry_ids),
            "rag_cache_entries_invalidated": self.rag_cache_entries_invalidated,
            "qdrant_points_deleted": self.qdrant_points_deleted,
            "knowledge_graph_nodes_deleted": self.knowledge_graph_nodes_deleted,
            "raw_files_deleted": self.raw_files_deleted,
            "errors": list(self.errors),
        }
def _validate_identifier(value: str, label: str) -> str:
    """Reject empty/malformed identifiers before they reach any backend."""
    if not isinstance(value, str) or not value or not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"Invalid {label}: must be 1-255 safe identifier characters.")
    return value
def _is_missing_created_at_error(exc: BaseException) -> bool:
    """Return True for PostgreSQL undefined-column (42703) errors."""
    if getattr(exc, "sqlstate", None) == "42703":
        return True
    return type(exc).__name__ == "UndefinedColumn"


def cleanup_stale_postgres_checkpoints(
    max_idle_seconds: int,
    *,
    pool: Any | None = None,
    dry_run: bool = False,
) -> int:
    """Delete all checkpoint rows for threads inactive beyond the retention window.
    The stale set is derived exclusively from the server-managed ``created_at``
    column (added by Alembic migration ``002_checkpoint_retention``). Table
    names and SQL are static; only the bounded retention value is parameterised.
    If PostgreSQL is unavailable or the schema is missing the column the
    operation fails closed with an explicit error instead of silently skipping.
    """
    if not 3600 <= max_idle_seconds <= 86400 * 365:
        raise ValueError("max_idle_seconds must be between 3600 and 31536000")
    active_pool = pool or get_postgres_pool()
    if active_pool is None:
        raise PurgeBackendUnavailable("PostgreSQL checkpoint backend is unavailable")
    with active_pool.connection() as conn, conn.cursor() as cur:
        try:
            cur.execute(_COUNT_STALE_THREADS_SQL, (max_idle_seconds,))
        except psycopg.Error as exc:
            if _is_missing_created_at_error(exc):
                raise PurgeBackendUnavailable(
                    "checkpoints.created_at is missing; apply Alembic migration "
                    "002_checkpoint_retention before enabling checkpoint retention."
                ) from exc
            raise
        row = cur.fetchone()
        stale_threads = int(row[0] if row else 0)
        if dry_run or stale_threads == 0:
            return stale_threads
        # Dependants first. LangGraph's checkpoint tables intentionally do not
        # rely on cascade constraints across every supported schema version.
        for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
            cur.execute(_DELETE_STALE_SQL[table], (max_idle_seconds,))
    _AUDIT_LOGGER.info(
        "CHECKPOINT_RETENTION_PURGE stale_threads=%s max_idle_seconds=%s",
        stale_threads,
        max_idle_seconds,
    )
    record_audit_event(
        event_type="checkpoint_retention",
        actor_id="system",
        decision="ok",
        details={
            "stale_threads": stale_threads,
            "max_idle_seconds": max_idle_seconds,
        },
    )
    return stale_threads
@contextmanager
def _pg_connection(provided: Any | None) -> Iterator[Any | None]:
    """Yield an injected connection, a pooled connection, or a direct one."""
    if provided is not None:
        yield provided
        return
    pool = get_postgres_pool()
    if pool is not None:
        with pool.connection() as conn:
            yield conn
        return
    try:
        direct_cm = psycopg.connect(get_settings().postgres_uri, connect_timeout=3)
    except Exception as exc:  # pragma: no cover - depends on environment
        logger.warning("Purge could not open a PostgreSQL connection: %s", exc)
        yield None
        return
    # Yield outside the connection-acquisition try/except so real DB errors
    # from the purge body propagate rather than triggering a second yield.
    with direct_cm as conn:
        yield conn
def _pg_is_expected() -> bool:
    settings = get_settings()
    return bool(settings.use_postgres_checkpoint or is_strict_env(settings))
def _postgres_thread_ids(
    conn: Any, user_id: str, tenant_id: str | None = None
) -> set[str]:
    """Enumerate checkpoint threads owned by the user using bound parameters."""
    with conn.cursor() as cur:
        if tenant_id is None:
            cur.execute(_THREAD_ENUMERATION_SQL, (user_id, user_id))
        else:
            cur.execute(
                _THREAD_ENUMERATION_SQL
                + " AND metadata->>'tenant_id' = %s",
                (user_id, user_id, tenant_id),
            )
        rows = cur.fetchall()
    return {str(row[0]) for row in rows if row and row[0]}
def _purge_postgres(
    conn: Any,
    thread_ids: set[str],
    report: PurgeReport,
    *,
    dry_run: bool,
) -> None:
    """Delete (or count in dry-run mode) checkpoint rows for the target threads."""
    with conn.cursor() as cur:
        for table, (delete_sql, count_sql) in _CHECKPOINT_SQL.items():
            deleted = 0
            for thread_id in sorted(thread_ids):
                if dry_run:
                    cur.execute(count_sql, (thread_id,))
                    row = cur.fetchone()
                    deleted += int(row[0]) if row else 0
                else:
                    cur.execute(delete_sql, (thread_id,))
                    deleted += int(cur.rowcount or 0)
            report.postgres_rows_deleted[table] = deleted
        if not dry_run:
            conn.commit()
def _purge_postgres_for_user(
    user_id: str,
    target_threads: set[str],
    report: PurgeReport,
    *,
    pg_conn: Any | None,
    dry_run: bool,
    tenant_id: str | None = None,
) -> set[str]:
    """Run the complete synchronous PostgreSQL purge in a worker thread."""
    with _pg_connection(pg_conn) as conn:
        if conn is None:
            raise RuntimeError("PostgreSQL connection is unavailable.")
        # Always enumerate PostgreSQL in addition to the ownership registry.
        # The registry index is Redis-backed and can be rebuilt/evicted, while
        # old checkpoints may predate it. Tenant-scoped purges only include
        # rows explicitly tagged with the caller's tenant.
        target_threads.update(_postgres_thread_ids(conn, user_id, tenant_id))
        _purge_postgres(conn, target_threads, report, dry_run=dry_run)
    return target_threads
def _purge_redis(
    client: Any,
    patterns: Sequence[str],
    report: PurgeReport,
    *,
    dry_run: bool,
) -> None:
    """SCAN explicit namespace patterns and delete only matching keys."""
    seen: set[str] = set()
    for pattern in patterns:
        for raw_key in client.scan_iter(match=pattern, count=200):
            key = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else str(raw_key)
            if key in seen:
                continue
            seen.add(key)
            if not dry_run:
                # Delete the *original* key object: Redis checkpoint keys may be
                # binary bytes and must not be re-encoded before deletion.
                client.delete(raw_key)
            report.redis_keys.append(key)
    report.redis_keys_deleted = len(report.redis_keys)
def _purge_a2a_redis_records(
    client: Any,
    user_id: str,
    tenant_id: str | None,
    report: PurgeReport,
    *,
    dry_run: bool,
) -> None:
    """Remove owner-bound A2A tasks and idempotency records from state Redis."""
    owner_digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]
    tenant_digest = (
        hashlib.sha256(tenant_id.encode("utf-8")).hexdigest()[:16]
        if tenant_id
        else "*"
    )
    patterns = [
        "agentic:a2a:task:tenant:*:*",
        f"agentic:a2a:idem:{tenant_digest}:{owner_digest}:*",
    ]
    for pattern in patterns:
        for raw_key in client.scan_iter(match=pattern, count=200):
            key = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else str(raw_key)
            if key.startswith("agentic:a2a:idem:"):
                if not dry_run:
                    client.delete(raw_key)
                report.a2a_idempotency_keys_deleted += 1
                continue
            try:
                raw_value = client.get(raw_key)
                if isinstance(raw_value, bytes):
                    raw_value = raw_value.decode("utf-8")
                payload = json.loads(str(raw_value or "{}"))
                metadata = payload.get("metadata") if isinstance(payload, dict) else {}
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if not isinstance(metadata, dict):
                continue
            record_owner = str(metadata.get("owner_id") or metadata.get("user_id") or "")
            record_tenant = str(metadata.get("tenant_id") or "").strip().lower()
            if record_owner != user_id or (tenant_id is not None and record_tenant != tenant_id):
                continue
            if not dry_run:
                client.delete(raw_key)
            report.a2a_task_keys_deleted += 1


def _purge_chat_job_records(
    client: Any,
    user_id: str,
    tenant_id: str | None,
    report: PurgeReport,
    *,
    dry_run: bool,
) -> None:
    """Remove owner/tenant-bound async chat jobs and their claim keys."""
    for raw_key in client.scan_iter(match="agentic:chat:job:*", count=200):
        key = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else str(raw_key)
        if key.endswith(":claim"):
            continue
        try:
            raw_value = client.get(raw_key)
            if isinstance(raw_value, bytes):
                raw_value = raw_value.decode("utf-8")
            payload = json.loads(str(raw_value or "{}"))
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        if str(payload.get("owner_id") or "") != user_id:
            continue
        record_tenant = str(payload.get("tenant_id") or "").strip().lower()
        if tenant_id is not None and record_tenant != tenant_id:
            continue
        if not dry_run:
            client.delete(raw_key)
            job_id = key.removeprefix("agentic:chat:job:")
            if job_id:
                client.delete(f"agentic:chat:job-claim:{job_id}")
            client.delete(f"{key}:claim")
        report.chat_job_keys_deleted += 1


def _temporal_scope_query(
    *,
    tenant_id: str | None,
    owner_id: str,
    thread_id: str | None = None,
    running_only: bool = False,
) -> str:
    """Build a fail-closed Temporal visibility query for RTBF."""
    if not tenant_id:
        raise ValueError("Temporal RTBF requires an explicit tenant_id")

    def quote(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')

    parts = [
        f'TenantId = "{quote(tenant_id)}"',
        f'OwnerId = "{quote(owner_id)}"',
    ]
    if running_only:
        parts.append('ExecutionStatus = "Running"')
    if thread_id:
        parts.append(
            f'WorkflowId STARTS_WITH "agent-step-{quote(thread_id)}-"'
        )
    return " AND ".join(parts)
def _default_redis_client() -> Any | None:
    from src.agentic.core.redis import get_redis_client
    settings = get_settings()
    # Binary-safe client targeting authoritative state Redis (falling back to cache Redis).
    target_url = settings.redis_state_url or settings.redis_url
    return get_redis_client(target_url, decode_responses=False)
def _default_cache_redis_client() -> Any | None:
    from src.agentic.core.redis import get_redis_client
    settings = get_settings()
    if settings.redis_state_url and settings.redis_url and settings.redis_state_url != settings.redis_url:
        return get_redis_client(settings.redis_url, decode_responses=False)
    return None
async def _resolve_target_threads(
    user_id: str,
    thread_id: str | None,
    entries: Sequence[MemoryEntry],
    tenant_id: str | None = None,
) -> tuple[set[str], str | None]:
    """Resolve checkpoint thread ids owned by ``user_id`` from every source."""
    registry = get_thread_registry()
    targets: set[str] = set()
    if thread_id is not None:
        validated_thread_id = _validate_identifier(thread_id, "thread_id")
        public_thread_id: str | None = validated_thread_id
        try:
            owner = (
                await registry.owner(validated_thread_id)
                if tenant_id is None
                else await registry.owner(validated_thread_id, tenant_id)
            )
        except Exception as exc:  # registry outage must not delete foreign data
            logger.warning("Could not verify thread owner during purge: %s", exc)
            raise PurgeBackendUnavailable(
                "Thread ownership registry is unavailable; purge refused."
            ) from exc
        if owner is None:
            raise PurgePermissionError("Thread ownership is unclaimed; purge refused.")
        if str(owner) != user_id:
            raise PurgePermissionError("Thread is owned by another principal.")
        _add_scoped_candidates(
            targets, registry, validated_thread_id, user_id, tenant_id
        )
        # Legacy checkpoints were written with the unscoped public id. Never
        # include that shared namespace in a tenant-scoped purge.
        if tenant_id is None:
            targets.add(validated_thread_id)
    else:
        public_thread_id = None
        # Enumerate every thread owned by this principal so a user-wide purge
        # does not depend on checkpoint metadata being present.
        try:
            owned = (
                await registry.threads_for_owner(user_id)
                if tenant_id is None
                else await registry.threads_for_owner(user_id, tenant_id)
            )
        except Exception as exc:
            logger.warning("Could not enumerate owned threads for purge: %s", exc)
            raise PurgeBackendUnavailable(
                "Thread ownership registry is unavailable; purge refused."
            ) from exc
        for public_id in owned:
            if public_id:
                _add_scoped_candidates(targets, registry, public_id, user_id, tenant_id)
                if tenant_id is None:
                    targets.add(public_id)
    for entry in entries:
        metadata = entry.metadata if isinstance(entry.metadata, dict) else {}
        if tenant_id is not None and metadata.get("tenant_id") not in (None, tenant_id):
            continue
        for key in ("public_thread_id", "thread_id"):
            candidate = metadata.get(key)
            if isinstance(candidate, str) and candidate:
                _add_scoped_candidates(targets, registry, candidate, user_id, tenant_id)
                if tenant_id is None:
                    targets.add(candidate)
    return {target for target in targets if target}, public_thread_id


async def _purge_redis_phase(
    *,
    user_id: str,
    thread_id: str | None,
    tenant_id: str | None,
    target_threads: set[str],
    public_thread_id: str | None,
    report: PurgeReport,
    dry_run: bool,
    redis_client: Any | None,
) -> None:
    """Purge checkpoint, task, job, and ownership records from Redis."""
    clients: list[Any] = []
    primary_redis = (
        redis_client
        if redis_client is not None
        else await asyncio.to_thread(_default_redis_client)
    )
    if primary_redis is not None:
        clients.append(primary_redis)
    if redis_client is None:
        secondary_cache_redis = await asyncio.to_thread(_default_cache_redis_client)
        if secondary_cache_redis is not None and secondary_cache_redis is not primary_redis:
            clients.append(secondary_cache_redis)

    try:
        from src.agentic.core.providers import purge_registered_chat_jobs

        report.chat_job_keys_deleted += await purge_registered_chat_jobs(
            user_id, tenant_id, dry_run
        )
    except Exception as exc:
        report.errors.append(f"chat_jobs: {exc}")
        logger.debug("Local async chat job purge was best-effort and failed: %s", exc)

    patterns = _redis_patterns(
        target_threads,
        public_thread_id,
        owner_id=user_id,
        tenant_id=tenant_id,
        include_owner_index=thread_id is None and tenant_id is None,
    )
    for client in clients:
        try:
            await asyncio.to_thread(_purge_redis, client, patterns, report, dry_run=dry_run)
            await asyncio.to_thread(
                _purge_a2a_redis_records,
                client,
                user_id,
                tenant_id,
                report,
                dry_run=dry_run,
            )
            await asyncio.to_thread(
                _purge_chat_job_records,
                client,
                user_id,
                tenant_id,
                report,
                dry_run=dry_run,
            )
            if not dry_run and hasattr(client, "srem"):
                owner_digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
                owner_idx_key = f"{_OWNER_THREADS_PREFIX}{owner_digest}"
                to_remove = sorted(
                    {
                        *(str(t) for t in target_threads if t),
                        *([public_thread_id] if public_thread_id else []),
                    }
                )
                for tid in to_remove:
                    await asyncio.to_thread(client.srem, owner_idx_key, tid)
                if (
                    to_remove
                    and hasattr(client, "scard")
                    and hasattr(client, "delete")
                    and int(await asyncio.to_thread(client.scard, owner_idx_key)) == 0
                ):
                    await asyncio.to_thread(client.delete, owner_idx_key)
        except Exception as exc:
            report.errors.append(f"redis: {exc}")
            logger.exception("Data purge failed for Redis store.")

    try:
        from src.agentic.memory.approval_store import purge_pending_approvals_for_user

        approval_threads = set(target_threads)
        if public_thread_id:
            approval_threads.add(public_thread_id)
        report.redis_keys_deleted += await asyncio.to_thread(
            purge_pending_approvals_for_user,
            user_id,
            tenant_id,
            approval_threads,
            match_by_owner=thread_id is None,
            client=primary_redis,
            dry_run=dry_run,
        )
    except Exception as exc:
        report.errors.append(f"approval_store: {exc}")
        logger.exception("Data purge failed for pending approval store.")

    if not dry_run:
        registry = get_thread_registry()
        forget_fn = getattr(registry, "forget_local", None)
        if callable(forget_fn):
            public_ids = {t for t in target_threads if not t.startswith("thread:")}
            if public_thread_id:
                public_ids.add(public_thread_id)
            await forget_fn(
                owner_id=user_id if thread_id is None and tenant_id is None else None,
                thread_ids=public_ids or None,
                tenant_id=tenant_id,
            )


async def _purge_long_term_and_auxiliary(
    *,
    user_id: str,
    thread_id: str | None,
    tenant_id: str | None,
    entries: list[MemoryEntry],
    store: Any,
    report: PurgeReport,
    dry_run: bool,
    rag_cache: Any | None,
) -> None:
    """Purge long-term memory, response caches, and Temporal histories."""
    try:
        report.long_term_entry_ids = [entry.id for entry in entries]
        if dry_run:
            report.long_term_entries_deleted = len(entries)
        else:
            report.long_term_entries_deleted = int(
                await asyncio.to_thread(
                    store.delete_by_user,
                    user_id,
                    *(() if tenant_id is None else (tenant_id,)),
                )
            )
    except Exception as exc:
        report.errors.append(f"long_term: {exc}")
        logger.exception("Data purge failed for LongTermStore.")

    if dry_run:
        return

    try:
        cache = rag_cache if rag_cache is not None else get_rag_cache()
        invalidate_owner = getattr(
            getattr(cache, "_invalidation", cache), "invalidate_by_owner", None
        )
        if callable(invalidate_owner):
            report.rag_cache_entries_invalidated = int(
                await asyncio.to_thread(invalidate_owner, user_id, tenant_id) or 0
            )
        else:
            report.rag_cache_entries_invalidated = int(
                await asyncio.to_thread(cache.invalidate_by_source, user_id) or 0
            )
        publisher = getattr(cache, "publish_invalidation", None)
        if callable(publisher):
            await asyncio.to_thread(
                publisher, "", "", tenant_id=tenant_id, owner_id=user_id
            )
    except Exception as exc:
        report.errors.append(f"rag_cache: {exc}")
        logger.warning("RAG cache purge was best-effort and failed: %s", exc)

    try:
        from src.agentic.core.providers import get_registered_prompt_cache

        prompt_cache = get_registered_prompt_cache()
        if prompt_cache is not None:
            await asyncio.to_thread(
                prompt_cache.clear, tenant_id=tenant_id, owner_id=user_id
            )
    except Exception as exc:
        logger.debug("Prompt cache purge was best-effort and failed: %s", exc)

    settings = get_settings()
    if not settings.use_temporal_dispatch:
        return
    try:
        running_query = _temporal_scope_query(
            tenant_id=tenant_id,
            owner_id=user_id,
            thread_id=thread_id,
            running_only=True,
        )
        from src.agentic.core.providers import get_registered_temporal_client

        t_client = await get_registered_temporal_client(settings)
        if t_client is None:
            return
        async for wf in t_client.list_workflows(running_query):
            try:
                handle = t_client.get_workflow_handle(wf.id, run_id=wf.run_id)
                await handle.terminate(reason="RTBF data purge")
            except Exception:
                continue
        closed_q = _temporal_scope_query(
            tenant_id=tenant_id,
            owner_id=user_id,
            thread_id=thread_id,
        )
        async for wf in t_client.list_workflows(closed_q):
            try:
                from temporalio.api.common.v1 import WorkflowExecution
                from temporalio.api.workflowservice.v1 import DeleteWorkflowExecutionRequest

                await t_client.workflow_service.delete_workflow_execution(
                    DeleteWorkflowExecutionRequest(
                        namespace=settings.temporal_namespace,
                        workflow_execution=WorkflowExecution(
                            workflow_id=wf.id,
                            run_id=wf.run_id,
                        ),
                    )
                )
            except Exception:
                continue
    except Exception as exc:
        logger.debug("Temporal RTBF purge was best-effort and failed: %s", exc)


async def _purge_vectors_and_graph(
    *,
    user_id: str,
    thread_id: str | None,
    tenant_id: str | None,
    purge_tenant_corpus: bool,
    dry_run: bool,
    qdrant_client: Any | None,
    knowledge_graph_store: Any | None,
    report: PurgeReport,
) -> None:
    """Purge user-owned vectors and explicitly requested tenant partitions."""
    if thread_id is not None:
        return
    settings = get_settings()
    if settings.enable_qdrant or qdrant_client is not None:
        try:
            report.qdrant_points_deleted = await asyncio.to_thread(
                _purge_qdrant_partition,
                settings=settings,
                user_id=user_id,
                tenant_id=tenant_id,
                purge_tenant_corpus=purge_tenant_corpus,
                dry_run=dry_run,
                qdrant_client=qdrant_client,
            )
        except Exception as exc:
            report.errors.append(f"qdrant: {exc}")
            logger.exception("Data purge failed for Qdrant partition.")

    try:
        from src.agentic.core.providers import purge_registered_docstore

        base_dir = settings.data_dir if settings.data_root is not None else settings.project_root / "data"
        await asyncio.to_thread(
            purge_registered_docstore,
            persist_dir=base_dir / "index",
            user_id=user_id,
            tenant_id=tenant_id,
            purge_tenant_corpus=purge_tenant_corpus,
            dry_run=dry_run,
            settings=settings,
        )
    except Exception as exc:
        report.errors.append(f"docstore: {exc}")
        logger.exception("Data purge failed for RAG docstore.")

    if not purge_tenant_corpus or tenant_id is None:
        return
    if settings.enable_knowledge_graph or knowledge_graph_store is not None:
        try:
            if knowledge_graph_store is None:
                raise PurgeBackendUnavailable(
                    "Knowledge-graph store must be injected by the calling layer."
                )
            operation = (
                knowledge_graph_store.count_tenant
                if dry_run
                else knowledge_graph_store.delete_tenant
            )
            report.knowledge_graph_nodes_deleted = int(
                await asyncio.to_thread(operation, tenant_id)
            )
        except Exception as exc:
            report.errors.append(f"knowledge_graph: {exc}")
            logger.exception("Data purge failed for knowledge graph tenant partition.")

    try:
        report.raw_files_deleted = await asyncio.to_thread(
            _purge_tenant_raw_files,
            settings.project_root,
            tenant_id,
            dry_run=dry_run,
        )
    except Exception as exc:
        report.errors.append(f"raw_data: {exc}")
        logger.exception("Data purge failed for tenant raw files.")
async def purge_user_data(
    user_id: str,
    thread_id: str | None = None,
    *,
    actor_id: str | None = None,
    tenant_id: str | None = None,
    purge_tenant_corpus: bool = False,
    dry_run: bool = False,
    pg_conn: Any | None = None,
    redis_client: Any | None = None,
    long_term_store: Any | None = None,
    rag_cache: Any | None = None,
    qdrant_client: Any | None = None,
    knowledge_graph_store: Any | None = None,
) -> PurgeReport:
    """Delete every persistable trace of ``user_id`` (optionally one thread).
    Args:
        user_id: Principal whose data must be erased.
        thread_id: Optional *public* thread id to narrow the purge.
        tenant_id: Optional explicit tenant identifier for org-level corpus purge.
        purge_tenant_corpus: When True (with explicit ``tenant_id``), delete
            the whole tenant RAG/KG partition. User-level RTBF (False) only
            deletes user-owned vectors (``owner_id == user_id``) so an individual
            user erasure never wipes shared organizational documents.
        dry_run: When true, compute the report without mutating any store.
        pg_conn: Optional injected PostgreSQL connection (testing/CLI).
        redis_client: Optional injected Redis client (testing/CLI).
        long_term_store: Optional injected ``LongTermStore``.
        rag_cache: Optional injected RAG cache exposing ``invalidate_by_source``.
    Returns:
        A :class:`PurgeReport` describing exactly what was (or would be) erased.
        Re-running the same purge is safe and reports zero deletions.
    """
    _validate_identifier(user_id, "user_id")
    if tenant_id is not None:
        _validate_identifier(tenant_id, "tenant_id")
        # Tenant identifiers are canonicalized to lowercase at every storage
        # boundary (LTM metadata, ownership registry, checkpoint mapping).
        tenant_id = tenant_id.strip().lower()
    if purge_tenant_corpus and not tenant_id:
        raise ValueError("Explicit tenant_id is required when purge_tenant_corpus=True.")
    report = PurgeReport(user_id=user_id, thread_id=thread_id, dry_run=dry_run)
    store = long_term_store if long_term_store is not None else get_long_term_store()
    # Fetch the user's long-term entries once: they are used both to discover
    # thread ids and to report what was erased.
    entries: list[MemoryEntry] = []
    try:
        entries = list(
            await asyncio.to_thread(
                store.list_by_user,
                user_id,
                *(() if tenant_id is None else (tenant_id,)),
            )
        )
    except Exception as exc:
        report.errors.append(f"long_term_list: {exc}")
        logger.exception("Could not enumerate long-term memory for purge.")

    try:
        target_threads, public_thread_id = await _resolve_target_threads(
            user_id, thread_id, entries, tenant_id
        )
    except (PurgePermissionError, PurgeBackendUnavailable):
        raise
    except Exception as exc:
        report.errors.append(f"thread_resolution: {exc}")
        logger.exception("Could not resolve thread ids for purge.")
        target_threads, public_thread_id = set(), thread_id

    # 1. PostgreSQL LangGraph checkpoints -------------------------------------
    postgres_expected = _pg_is_expected() or pg_conn is not None
    if postgres_expected:
        try:
            target_threads = await asyncio.to_thread(
                _purge_postgres_for_user,
                user_id,
                target_threads,
                report,
                pg_conn=pg_conn,
                dry_run=dry_run,
                tenant_id=tenant_id,
            )
        except Exception as exc:
            report.errors.append(f"postgres: {exc}")
            logger.exception("Data purge failed for PostgreSQL store.")
    report.checkpoint_thread_ids = sorted(target_threads)

    await _purge_redis_phase(
        user_id=user_id,
        thread_id=thread_id,
        tenant_id=tenant_id,
        target_threads=target_threads,
        public_thread_id=public_thread_id,
        report=report,
        dry_run=dry_run,
        redis_client=redis_client,
    )
    await _purge_long_term_and_auxiliary(
        user_id=user_id,
        thread_id=thread_id,
        tenant_id=tenant_id,
        entries=entries,
        store=store,
        report=report,
        dry_run=dry_run,
        rag_cache=rag_cache,
    )
    await _purge_vectors_and_graph(
        user_id=user_id,
        thread_id=thread_id,
        tenant_id=tenant_id,
        purge_tenant_corpus=purge_tenant_corpus,
        dry_run=dry_run,
        qdrant_client=qdrant_client,
        knowledge_graph_store=knowledge_graph_store,
        report=report,
    )

    audit_actor = str(actor_id or "system")
    _AUDIT_LOGGER.info(
        "DATA_PURGE actor_id=%s target_user_id=%s tenant_id=%s thread_id=%s dry_run=%s status=%s report=%s",
        audit_actor,
        user_id,
        tenant_id,
        thread_id,
        dry_run,
        report.status,
        report.to_dict(),
    )
    if not dry_run:
        audit_details = {
            **report.to_dict(),
            "target_user_id": user_id,
            "tenant_id": tenant_id,
        }
        await asyncio.to_thread(
            record_audit_event,
            event_type="data_purge",
            actor_id=audit_actor,
            thread_id=thread_id,
            decision=report.status,
            details=audit_details,
        )
    return report


def record_audit_event(**kwargs: object) -> str:
    """Invoke the registered safety audit recorder without a memory -> safety edge."""
    from src.agentic.core.providers import record_registered_audit_event

    return record_registered_audit_event(**kwargs)


def get_rag_cache() -> Any:
    """Late provider wrapper so the cache module can evolve independently."""
    from src.agentic.core.providers import get_registered_rag_cache

    return get_registered_rag_cache()


def cost_tags_from_context() -> dict[str, str]:
    """Return bounded cost-allocation tags for the active tool execution.

    The model gateway may call this helper to attach ``client_id``,
    ``department`` and ``env`` metadata to its cost metrics. The helper is
    defensive: new context fields are read via ``getattr`` so the execution
    context can be extended without a coordinated change here.
    """
    return cost_allocation_tags(str(get_settings().environment))
