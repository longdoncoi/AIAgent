"""Durable SQLite (WAL) & in-memory registry for jobs, events, audit logs, and adapters."""

from __future__ import annotations

import asyncio
import hashlib
import shutil
import sqlite3
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.agentic.PEFT.config import PEFTServiceSettings
from src.agentic.PEFT.errors import (
    PEFTConflictError,
    PEFTNotFoundError,
    PEFTQueueFullError,
    PEFTSecurityError,
)
from src.agentic.PEFT.registry_sqlite import (
    ACTIVE_STATUSES,
    TERMINAL_STATUSES,
    PEFTRegistrySQLMixin,
    _iso_now,
)
from src.agentic.PEFT.schemas import (
    AdapterRecord,
    AdapterStage,
    JobEvent,
    JobRecord,
    JobStatus,
)
from src.agentic.PEFT.security import safe_resolve_under

__all__ = [
    "ACTIVE_STATUSES",
    "TERMINAL_STATUSES",
    "PEFTRegistry",
    "compute_directory_manifest",
    "safe_remove_dir",
]


def compute_directory_manifest(artifact_dir: Path) -> tuple[dict[str, str], str, int]:
    """Compute per-file SHA-256 checksums, overall bundle digest, and total size.

    Refuses symlinks to prevent escaping authorized artifact roots during hashing.
    """
    if not artifact_dir.exists():
        return {}, hashlib.sha256(b"").hexdigest(), 0
    if artifact_dir.is_symlink():
        raise PEFTSecurityError("Symlink artifact directories are forbidden.")
    manifest: dict[str, str] = {}
    total_size = 0
    bundle_hasher = hashlib.sha256()
    for path in sorted(artifact_dir.rglob("*")):
        if path.is_symlink():
            raise PEFTSecurityError(
                "Symlink detected inside artifact directory.",
                entry=path.name,
            )
        if not path.is_file():
            continue
        rel = path.relative_to(artifact_dir).as_posix()
        file_hasher = hashlib.sha256()
        with path.open("rb") as fh:
            while chunk := fh.read(1024 * 1024):
                file_hasher.update(chunk)
        digest = file_hasher.hexdigest()
        size = path.stat().st_size
        manifest[rel] = digest
        total_size += size
        bundle_hasher.update(f"{rel}:{digest}\n".encode())
    return manifest, bundle_hasher.hexdigest(), total_size


def safe_remove_dir(root: Path, candidate_str: str) -> None:
    try:
        resolved = safe_resolve_under(root, candidate_str)
    except PEFTSecurityError:
        return
    if resolved != root.resolve() and resolved.exists() and resolved.is_dir() and not resolved.is_symlink():
        shutil.rmtree(resolved, ignore_errors=True)


class PEFTRegistry(PEFTRegistrySQLMixin):
    """Tenant-isolated repository for PEFT jobs, live events, audit logs, and adapters."""

    def __init__(self, settings: PEFTServiceSettings) -> None:
        self._settings = settings
        self._backend = settings.storage.backend
        self._lock = asyncio.Lock()
        self._conn: sqlite3.Connection | None = None

        # In-memory fallback stores (dev/test only; strict mode forbids backend='memory').
        self._mem_jobs: dict[str, JobRecord] = {}
        self._mem_events: dict[str, list[JobEvent]] = {}
        self._mem_adapters: dict[str, AdapterRecord] = {}
        self._mem_idemp: dict[tuple[str, str], str] = {}
        self._mem_audit: list[dict[str, Any]] = []

    async def start(self) -> int:
        """Initialize schema and recover orphan active jobs left behind after crashes."""
        async with self._lock:
            if self._backend == "sqlite":
                self._settings.ensure_directories()
                return await asyncio.to_thread(self._init_sqlite)
            return 0

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                conn = self._conn
                self._conn = None
                await asyncio.to_thread(conn.close)

    async def ping(self) -> None:
        async with self._lock:
            if self._backend == "memory":
                return
            await asyncio.to_thread(self._sql_ping)

    async def count_active_jobs(self, tenant_id: str) -> int:
        async with self._lock:
            if self._backend == "memory":
                active = set(ACTIVE_STATUSES)
                return sum(
                    1
                    for j in self._mem_jobs.values()
                    if j.tenant_id == tenant_id and j.status.value in active
                )
            return await asyncio.to_thread(self._sql_count_active_jobs, tenant_id)

    async def get_job_by_idempotency_key(self, tenant_id: str, key: str) -> JobRecord | None:
        async with self._lock:
            if self._backend == "memory":
                job_id = self._mem_idemp.get((tenant_id, key))
                return (
                    self._mem_jobs[job_id].model_copy(deep=True)
                    if job_id and job_id in self._mem_jobs
                    else None
                )
            return await asyncio.to_thread(self._sql_get_job_idemp, tenant_id, key)

    async def create_job_idempotent(
        self,
        job: JobRecord,
        *,
        max_active_for_tenant: int | None = None,
    ) -> tuple[JobRecord, bool]:
        """Atomically check idempotency, enforce per-tenant active quota, and insert job."""
        job.updated_at = datetime.now(UTC)
        async with self._lock:
            if self._backend == "memory":
                if job.idempotency_key:
                    existing_id = self._mem_idemp.get((job.tenant_id, job.idempotency_key))
                    if existing_id is not None and existing_id in self._mem_jobs:
                        return self._mem_jobs[existing_id].model_copy(deep=True), False
                if max_active_for_tenant is not None and job.status.value in ACTIVE_STATUSES:
                    active_set = set(ACTIVE_STATUSES)
                    active_count = sum(
                        1
                        for j in self._mem_jobs.values()
                        if j.tenant_id == job.tenant_id and j.status.value in active_set
                    )
                    if active_count >= max_active_for_tenant:
                        raise PEFTQueueFullError(
                            f"Tenant '{job.tenant_id}' reached active job quota ({max_active_for_tenant})."
                        )
                if job.idempotency_key:
                    self._mem_idemp[(job.tenant_id, job.idempotency_key)] = job.job_id
                self._mem_jobs[job.job_id] = job.model_copy(deep=True)
                return job.model_copy(deep=True), True
            return await asyncio.to_thread(
                self._sql_create_job_idempotent, job, max_active_for_tenant
            )

    async def delete_job(self, job_id: str, *, tenant_id: str) -> None:
        """Delete a job record (used to roll back failed enqueue and free Idempotency-Key)."""
        async with self._lock:
            if self._backend == "memory":
                removed = self._mem_jobs.pop(job_id, None)
                if removed is not None and removed.tenant_id == tenant_id and removed.idempotency_key:
                    self._mem_idemp.pop((tenant_id, removed.idempotency_key), None)
                return
            await asyncio.to_thread(self._sql_delete_job, job_id, tenant_id)

    async def save_job(self, job: JobRecord) -> JobRecord:
        job.updated_at = datetime.now(UTC)
        async with self._lock:
            if self._backend == "memory":
                prev = self._mem_jobs.get(job.job_id)
                if prev is not None and prev.idempotency_key and prev.idempotency_key != job.idempotency_key:
                    self._mem_idemp.pop((prev.tenant_id, prev.idempotency_key), None)
                self._mem_jobs[job.job_id] = job.model_copy(deep=True)
                if job.idempotency_key:
                    self._mem_idemp[(job.tenant_id, job.idempotency_key)] = job.job_id
                return job.model_copy(deep=True)
            await asyncio.to_thread(self._sql_upsert_job, job)
            return job.model_copy(deep=True)

    async def transition_job(
        self,
        job_id: str,
        *,
        tenant_id: str | None = None,
        forbidden_statuses: frozenset[JobStatus] = frozenset(),
        updater: Callable[[JobRecord], bool],
    ) -> tuple[JobRecord, bool]:
        """Atomically load, check status guard, mutate, and persist a job inside one lock."""
        async with self._lock:
            if self._backend == "memory":
                job = self._mem_jobs.get(job_id)
                if job is None or (tenant_id is not None and job.tenant_id != tenant_id):
                    raise PEFTNotFoundError(f"Training job '{job_id}' not found.")
                if job.status in forbidden_statuses:
                    return job.model_copy(deep=True), False
                working = job.model_copy(deep=True)
                changed = updater(working)
                if changed:
                    working.updated_at = datetime.now(UTC)
                    self._mem_jobs[job_id] = working
                return working.model_copy(deep=True), changed
            return await asyncio.to_thread(
                self._sql_transition_job, job_id, tenant_id, forbidden_statuses, updater
            )

    async def complete_job_with_adapter(
        self,
        job_id: str,
        *,
        tenant_id: str,
        forbidden_statuses: frozenset[JobStatus],
        adapter: AdapterRecord,
        updater: Callable[[JobRecord], bool],
    ) -> tuple[JobRecord, bool]:
        """Atomically register an adapter and mark its job terminal inside one transaction."""
        async with self._lock:
            if self._backend == "memory":
                job = self._mem_jobs.get(job_id)
                if job is None or job.tenant_id != tenant_id:
                    raise PEFTNotFoundError(f"Training job '{job_id}' not found.")
                if job.status in forbidden_statuses:
                    return job.model_copy(deep=True), False
                working = job.model_copy(deep=True)
                changed = updater(working)
                if not changed:
                    return working.model_copy(deep=True), False
                now = datetime.now(UTC)
                working.updated_at = now
                adapter_copy = adapter.model_copy(deep=True)
                adapter_copy.updated_at = now
                self._mem_adapters[adapter_copy.adapter_id] = adapter_copy
                self._mem_jobs[job_id] = working
                return working.model_copy(deep=True), True
            return await asyncio.to_thread(
                self._sql_complete_job_with_adapter,
                job_id,
                tenant_id,
                forbidden_statuses,
                adapter,
                updater,
            )

    async def get_job(self, job_id: str, *, tenant_id: str | None = None) -> JobRecord:
        async with self._lock:
            if self._backend == "memory":
                job = self._mem_jobs.get(job_id)
                if job is None or (tenant_id is not None and job.tenant_id != tenant_id):
                    raise PEFTNotFoundError(f"Training job '{job_id}' not found.")
                return job.model_copy(deep=True)
            return await asyncio.to_thread(self._sql_get_job, job_id, tenant_id)

    async def list_jobs(
        self,
        *,
        tenant_id: str,
        status: JobStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[JobRecord]:
        async with self._lock:
            if self._backend == "memory":
                items = [j for j in self._mem_jobs.values() if j.tenant_id == tenant_id]
                if status is not None:
                    items = [j for j in items if j.status == status]
                items.sort(key=lambda j: j.created_at, reverse=True)
                return [j.model_copy(deep=True) for j in items[offset : offset + limit]]
            return await asyncio.to_thread(self._sql_list_jobs, tenant_id, status, limit, offset)

    async def append_event(
        self,
        job_id: str,
        event_type: str,
        message: str,
        *,
        metrics: dict[str, Any] | None = None,
    ) -> JobEvent:
        async with self._lock:
            if self._backend == "memory":
                events = self._mem_events.setdefault(job_id, [])
                event = JobEvent(
                    seq=len(events) + 1,
                    job_id=job_id,
                    event_type=event_type,
                    message=message,
                    metrics=dict(metrics or {}),
                )
                events.append(event)
                return event
            return await asyncio.to_thread(
                self._sql_append_event, job_id, event_type, message, dict(metrics or {})
            )

    async def list_events(
        self, job_id: str, *, after_seq: int = 0, limit: int = 500
    ) -> list[JobEvent]:
        async with self._lock:
            if self._backend == "memory":
                return [e for e in self._mem_events.get(job_id, []) if e.seq > after_seq][:limit]
            return await asyncio.to_thread(self._sql_list_events, job_id, after_seq, limit)

    async def record_audit(
        self,
        *,
        tenant_id: str,
        actor: str,
        action: str,
        target_id: str,
        reason: str = "",
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "event_id": f"aud_{uuid.uuid4().hex[:16]}",
            "tenant_id": tenant_id,
            "actor": actor,
            "action": action,
            "target_id": target_id,
            "reason": reason,
            "meta": dict(meta or {}),
            "timestamp": _iso_now(),
        }
        async with self._lock:
            if self._backend == "memory":
                self._mem_audit.append(entry)
                return dict(entry)
            await asyncio.to_thread(self._sql_insert_audit, entry)
            return dict(entry)

    async def list_audit_events(self, *, tenant_id: str, limit: int = 100) -> list[dict[str, Any]]:
        async with self._lock:
            if self._backend == "memory":
                items = [e for e in self._mem_audit if e["tenant_id"] == tenant_id]
                items.sort(key=lambda e: str(e["timestamp"]), reverse=True)
                return [dict(e) for e in items[:limit]]
            return await asyncio.to_thread(self._sql_list_audit, tenant_id, limit)

    async def save_adapter(
        self,
        adapter: AdapterRecord,
        *,
        require_unique_export_path: bool = False,
    ) -> AdapterRecord:
        adapter.updated_at = datetime.now(UTC)
        async with self._lock:
            if self._backend == "memory":
                if require_unique_export_path and adapter.merged_export_path and any(
                    a.merged_export_path == adapter.merged_export_path
                    and a.adapter_id != adapter.adapter_id
                    for a in self._mem_adapters.values()
                ):
                    raise PEFTConflictError(
                        "Export output_name is already in use; choose a unique output_name."
                    )
                self._mem_adapters[adapter.adapter_id] = adapter.model_copy(deep=True)
                return adapter.model_copy(deep=True)
            await asyncio.to_thread(
                self._sql_save_adapter_checked, adapter, require_unique_export_path
            )
            return adapter.model_copy(deep=True)

    async def update_adapter_export_path(
        self,
        adapter_id: str,
        *,
        tenant_id: str,
        export_path: str,
    ) -> tuple[AdapterRecord, str | None]:
        """Atomically persist a unique merged_export_path and return (updated_adapter, previous_path)."""
        async with self._lock:
            if self._backend == "memory":
                rec = self._mem_adapters.get(adapter_id)
                if rec is None or rec.tenant_id != tenant_id:
                    raise PEFTNotFoundError(f"Adapter '{adapter_id}' not found.")
                if any(
                    a.merged_export_path == export_path and a.adapter_id != adapter_id
                    for a in self._mem_adapters.values()
                ):
                    raise PEFTConflictError(
                        "Export output_name is already in use; choose a unique output_name."
                    )
                prev_path = rec.merged_export_path
                updated = rec.model_copy(deep=True)
                updated.merged_export_path = export_path
                updated.updated_at = datetime.now(UTC)
                self._mem_adapters[adapter_id] = updated
                return updated.model_copy(deep=True), prev_path
            return await asyncio.to_thread(
                self._sql_update_adapter_export_path, adapter_id, tenant_id, export_path
            )

    async def get_adapter(self, adapter_id: str, *, tenant_id: str | None = None) -> AdapterRecord:
        async with self._lock:
            if self._backend == "memory":
                rec = self._mem_adapters.get(adapter_id)
                if rec is None or (tenant_id is not None and rec.tenant_id != tenant_id):
                    raise PEFTNotFoundError(f"Adapter '{adapter_id}' not found.")
                return rec.model_copy(deep=True)
            return await asyncio.to_thread(self._sql_get_adapter, adapter_id, tenant_id)

    async def list_adapters(
        self,
        *,
        tenant_id: str,
        stage: AdapterStage | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[AdapterRecord]:
        async with self._lock:
            if self._backend == "memory":
                items = [a for a in self._mem_adapters.values() if a.tenant_id == tenant_id]
                if stage is not None:
                    items = [a for a in items if a.stage == stage]
                items.sort(key=lambda a: a.created_at, reverse=True)
                return [a.model_copy(deep=True) for a in items[offset : offset + limit]]
            return await asyncio.to_thread(self._sql_list_adapters, tenant_id, stage, limit, offset)

    async def promote_adapter(
        self,
        adapter_id: str,
        *,
        tenant_id: str,
        target_stage: AdapterStage,
        actor: str = "system",
        reason: str = "",
    ) -> AdapterRecord:
        """Atomically promote adapter across lifecycle stages and write an audit event."""
        allowed_transitions: dict[AdapterStage, set[AdapterStage]] = {
            AdapterStage.DRAFT: {AdapterStage.STAGING, AdapterStage.ARCHIVED},
            AdapterStage.STAGING: {AdapterStage.PRODUCTION, AdapterStage.DRAFT, AdapterStage.ARCHIVED},
            AdapterStage.PRODUCTION: {AdapterStage.ARCHIVED, AdapterStage.STAGING},
            AdapterStage.ARCHIVED: {AdapterStage.DRAFT},
        }
        async with self._lock:
            if self._backend == "memory":
                rec = self._mem_adapters.get(adapter_id)
                if rec is None or rec.tenant_id != tenant_id:
                    raise PEFTNotFoundError(f"Adapter '{adapter_id}' not found.")
                prev = rec.stage
                if prev == target_stage:
                    return rec.model_copy(deep=True)
                if target_stage not in allowed_transitions[prev]:
                    raise PEFTConflictError(
                        f"Cannot transition adapter from '{prev.value}' to '{target_stage.value}'."
                    )
                updated = rec.model_copy(deep=True)
                updated.stage = target_stage
                updated.updated_at = datetime.now(UTC)
                self._mem_adapters[adapter_id] = updated
                self._mem_audit.append(
                    {
                        "event_id": f"aud_{uuid.uuid4().hex[:16]}",
                        "tenant_id": tenant_id,
                        "actor": actor,
                        "action": "adapter.promote",
                        "target_id": adapter_id,
                        "reason": reason,
                        "meta": {"from_stage": prev.value, "to_stage": target_stage.value},
                        "timestamp": _iso_now(),
                    }
                )
                return updated.model_copy(deep=True)
            return await asyncio.to_thread(
                self._sql_promote_adapter, adapter_id, tenant_id, target_stage, allowed_transitions, actor, reason
            )

    def _check_adapter_unreferenced_mem(
        self, adapter_id: str, tenant_id: str, merged_export_path: str | None
    ) -> bool:
        active_set = set(ACTIVE_STATUSES)
        for job in self._mem_jobs.values():
            if job.tenant_id != tenant_id or job.status.value not in active_set:
                continue
            adapters_map = job.peft_config.get("adapters")
            if isinstance(adapters_map, dict) and adapter_id in {str(v) for v in adapters_map.values()}:
                raise PEFTConflictError(
                    f"Adapter '{adapter_id}' is referenced by active job '{job.job_id}'."
                )
        export_shared = False
        if merged_export_path:
            for other in self._mem_adapters.values():
                if (
                    other.adapter_id != adapter_id
                    and other.merged_export_path == merged_export_path
                ):
                    export_shared = True
                    break
        return export_shared

    async def is_export_path_in_use(self, export_path: str, *, exclude_adapter_id: str | None = None) -> bool:
        async with self._lock:
            if self._backend == "memory":
                return any(
                    a.merged_export_path == export_path and a.adapter_id != exclude_adapter_id
                    for a in self._mem_adapters.values()
                )
            return await asyncio.to_thread(self._sql_export_path_in_use, export_path, exclude_adapter_id)

    async def delete_adapter(
        self,
        adapter_id: str,
        *,
        tenant_id: str,
        actor: str = "system",
    ) -> None:
        """Delete a non-production unreferenced adapter record, reclaim disk files, and audit."""
        artifact_path: str | None = None
        merged_export_path: str | None = None
        export_shared = False
        async with self._lock:
            if self._backend == "memory":
                rec = self._mem_adapters.get(adapter_id)
                if rec is None or rec.tenant_id != tenant_id:
                    raise PEFTNotFoundError(f"Adapter '{adapter_id}' not found.")
                if rec.stage == AdapterStage.PRODUCTION:
                    raise PEFTConflictError(
                        "Cannot delete a production adapter; demote or archive it first."
                    )
                self._check_adapter_unreferenced_mem(adapter_id, tenant_id, rec.merged_export_path)
                self._mem_adapters.pop(adapter_id, None)
                self._mem_audit.append(
                    {
                        "event_id": f"aud_{uuid.uuid4().hex[:16]}",
                        "tenant_id": tenant_id,
                        "actor": actor,
                        "action": "adapter.delete",
                        "target_id": adapter_id,
                        "reason": "",
                        "meta": {"stage": rec.stage.value},
                        "timestamp": _iso_now(),
                    }
                )
                return
            artifact_path, merged_export_path, export_shared = await asyncio.to_thread(
                self._sql_delete_adapter, adapter_id, tenant_id, actor
            )

        if artifact_path:
            await asyncio.to_thread(safe_remove_dir, self._settings.adapters_dir, artifact_path)
            if not export_shared:
                await asyncio.to_thread(safe_remove_dir, self._settings.exports_dir, artifact_path)
        if merged_export_path and not export_shared:
            await asyncio.to_thread(safe_remove_dir, self._settings.exports_dir, merged_export_path)
