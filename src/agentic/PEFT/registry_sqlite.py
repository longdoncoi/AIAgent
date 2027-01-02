"""SQLite WAL persistence mixin powering the standalone PEFT registry."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from src.agentic.PEFT.config import PEFTServiceSettings
from src.agentic.PEFT.errors import (
    PEFTConflictError,
    PEFTNotFoundError,
    PEFTQueueFullError,
)
from src.agentic.PEFT.schemas import (
    AdapterRecord,
    AdapterStage,
    JobEvent,
    JobRecord,
    JobStatus,
)

ACTIVE_STATUSES: tuple[str, str, str, str, str] = (
    JobStatus.QUEUED.value,
    JobStatus.PREPARING.value,
    JobStatus.RUNNING.value,
    JobStatus.EVALUATING.value,
    JobStatus.SAVING.value,
)

TERMINAL_STATUSES: frozenset[JobStatus] = frozenset(
    {
        JobStatus.SUCCEEDED,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
        JobStatus.INTERRUPTED,
    }
)


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()


class PEFTRegistrySQLMixin:
    """Synchronous SQLite (WAL) operations invoked under PEFTRegistry's async lock via to_thread."""

    _settings: PEFTServiceSettings
    _conn: sqlite3.Connection | None

    def _sql_ping(self) -> None:
        if self._conn is None:
            raise RuntimeError("SQLite connection is not initialized.")
        self._conn.execute("SELECT 1").fetchone()

    def _init_sqlite(self) -> int:
        conn = sqlite3.connect(str(self._settings.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                status TEXT NOT NULL,
                idempotency_key TEXT,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_jobs_tenant_created ON jobs(tenant_id, created_at DESC);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_tenant_idemp
                ON jobs(tenant_id, idempotency_key) WHERE idempotency_key IS NOT NULL;

            CREATE TABLE IF NOT EXISTS job_events (
                job_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                message TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                PRIMARY KEY (job_id, seq),
                FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS adapters (
                adapter_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                name TEXT NOT NULL,
                stage TEXT NOT NULL,
                base_model TEXT NOT NULL,
                method TEXT NOT NULL,
                merged_export_path TEXT,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_adapters_tenant_created ON adapters(tenant_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_adapters_tenant_stage ON adapters(tenant_id, stage);

            CREATE TABLE IF NOT EXISTS audit_events (
                event_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                target_id TEXT NOT NULL,
                reason TEXT NOT NULL,
                meta_json TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_audit_tenant_ts ON audit_events(tenant_id, timestamp DESC);
            """
        )
        # Migrate pre-existing SQLite databases lacking the indexed merged_export_path column.
        adapter_cols = {
            str(r["name"]) for r in conn.execute("PRAGMA table_info(adapters)").fetchall()
        }
        if "merged_export_path" not in adapter_cols:
            conn.execute("ALTER TABLE adapters ADD COLUMN merged_export_path TEXT")
            null_export_rows = conn.execute(
                "SELECT adapter_id, payload_json FROM adapters WHERE merged_export_path IS NULL"
            ).fetchall()
            for row in null_export_rows:
                payload_obj = json.loads(row["payload_json"])
                export_val = payload_obj.get("merged_export_path")
                if isinstance(export_val, str) and export_val:
                    conn.execute(
                        "UPDATE adapters SET merged_export_path=? WHERE adapter_id=?",
                        (export_val, str(row["adapter_id"])),
                    )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_adapters_export_path "
            "ON adapters(merged_export_path) WHERE merged_export_path IS NOT NULL"
        )
        # Parameterized literal tuple query (no string interpolation).
        rows = conn.execute(
            "SELECT job_id, payload_json FROM jobs WHERE status IN (?, ?, ?, ?, ?)",
            ACTIVE_STATUSES,
        ).fetchall()
        now_iso = _iso_now()
        for row in rows:
            rec = JobRecord.model_validate_json(row["payload_json"])
            rec.status = JobStatus.INTERRUPTED
            rec.error_message = "Job interrupted by service restart before completion."
            rec.updated_at = datetime.now(UTC)
            rec.finished_at = datetime.now(UTC)
            conn.execute(
                "UPDATE jobs SET status=?, payload_json=?, updated_at=? WHERE job_id=?",
                (rec.status.value, rec.model_dump_json(), now_iso, rec.job_id),
            )
        conn.commit()
        self._conn = conn
        return len(rows)

    def _sql_count_active_jobs(self, tenant_id: str) -> int:
        assert self._conn is not None
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM jobs WHERE tenant_id=? AND status IN (?, ?, ?, ?, ?)",
            (tenant_id, *ACTIVE_STATUSES),
        ).fetchone()
        return int(row["cnt"]) if row else 0

    def _sql_get_job_idemp(self, tenant_id: str, key: str) -> JobRecord | None:
        assert self._conn is not None
        row = self._conn.execute(
            "SELECT payload_json FROM jobs WHERE tenant_id=? AND idempotency_key=?",
            (tenant_id, key),
        ).fetchone()
        return JobRecord.model_validate_json(row["payload_json"]) if row else None

    def _sql_create_job_idempotent(
        self,
        job: JobRecord,
        max_active_for_tenant: int | None,
    ) -> tuple[JobRecord, bool]:
        assert self._conn is not None
        if job.idempotency_key:
            existing = self._sql_get_job_idemp(job.tenant_id, job.idempotency_key)
            if existing is not None:
                return existing, False
        if max_active_for_tenant is not None and job.status.value in ACTIVE_STATUSES:
            active_count = self._sql_count_active_jobs(job.tenant_id)
            if active_count >= max_active_for_tenant:
                raise PEFTQueueFullError(
                    f"Tenant '{job.tenant_id}' reached active job quota ({max_active_for_tenant})."
                )
        try:
            self._conn.execute(
                """
                INSERT INTO jobs (job_id, tenant_id, status, idempotency_key, payload_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.job_id,
                    job.tenant_id,
                    job.status.value,
                    job.idempotency_key,
                    job.model_dump_json(),
                    job.created_at.isoformat(),
                    job.updated_at.isoformat(),
                ),
            )
            self._conn.commit()
            return job.model_copy(deep=True), True
        except sqlite3.IntegrityError:
            if job.idempotency_key:
                existing = self._sql_get_job_idemp(job.tenant_id, job.idempotency_key)
                if existing is not None:
                    return existing, False
            raise

    def _sql_delete_job(self, job_id: str, tenant_id: str) -> None:
        assert self._conn is not None
        self._conn.execute(
            "DELETE FROM jobs WHERE job_id=? AND tenant_id=?",
            (job_id, tenant_id),
        )
        self._conn.commit()

    def _sql_transition_job(
        self,
        job_id: str,
        tenant_id: str | None,
        forbidden_statuses: frozenset[JobStatus],
        updater: Callable[[JobRecord], bool],
    ) -> tuple[JobRecord, bool]:
        job = self._sql_get_job(job_id, tenant_id)
        if job.status in forbidden_statuses:
            return job, False
        changed = updater(job)
        if changed:
            job.updated_at = datetime.now(UTC)
            self._sql_upsert_job(job)
        return job.model_copy(deep=True), changed

    def _sql_upsert_job(self, job: JobRecord, *, commit: bool = True) -> None:
        assert self._conn is not None
        self._conn.execute(
            """
            INSERT INTO jobs (job_id, tenant_id, status, idempotency_key, payload_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                status=excluded.status,
                idempotency_key=excluded.idempotency_key,
                payload_json=excluded.payload_json,
                updated_at=excluded.updated_at
            """,
            (
                job.job_id,
                job.tenant_id,
                job.status.value,
                job.idempotency_key,
                job.model_dump_json(),
                job.created_at.isoformat(),
                job.updated_at.isoformat(),
            ),
        )
        if commit:
            self._conn.commit()

    def _sql_complete_job_with_adapter(
        self,
        job_id: str,
        tenant_id: str,
        forbidden_statuses: frozenset[JobStatus],
        adapter: AdapterRecord,
        updater: Callable[[JobRecord], bool],
    ) -> tuple[JobRecord, bool]:
        assert self._conn is not None
        job = self._sql_get_job(job_id, tenant_id)
        if job.status in forbidden_statuses:
            return job, False
        changed = updater(job)
        if not changed:
            return job.model_copy(deep=True), False
        now = datetime.now(UTC)
        job.updated_at = now
        adapter.updated_at = now
        try:
            self._sql_upsert_adapter(adapter, commit=False)
            self._sql_upsert_job(job, commit=False)
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return job.model_copy(deep=True), True

    def _sql_get_job(self, job_id: str, tenant_id: str | None) -> JobRecord:
        assert self._conn is not None
        if tenant_id is None:
            row = self._conn.execute(
                "SELECT payload_json FROM jobs WHERE job_id=?",
                (job_id,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT payload_json FROM jobs WHERE job_id=? AND tenant_id=?",
                (job_id, tenant_id),
            ).fetchone()
        if row is None:
            raise PEFTNotFoundError(f"Training job '{job_id}' not found.")
        return JobRecord.model_validate_json(row["payload_json"])

    def _sql_list_jobs(
        self, tenant_id: str, status: JobStatus | None, limit: int, offset: int
    ) -> list[JobRecord]:
        assert self._conn is not None
        if status is None:
            rows = self._conn.execute(
                "SELECT payload_json FROM jobs WHERE tenant_id=? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (tenant_id, limit, offset),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT payload_json FROM jobs WHERE tenant_id=? AND status=? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (tenant_id, status.value, limit, offset),
            ).fetchall()
        return [JobRecord.model_validate_json(r["payload_json"]) for r in rows]

    def _sql_append_event(
        self, job_id: str, event_type: str, message: str, metrics: dict[str, Any]
    ) -> JobEvent:
        assert self._conn is not None
        row = self._conn.execute(
            "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM job_events WHERE job_id=?",
            (job_id,),
        ).fetchone()
        seq = int(row["max_seq"]) + 1
        now = datetime.now(UTC)
        self._conn.execute(
            """
            INSERT INTO job_events (job_id, seq, event_type, message, metrics_json, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (job_id, seq, event_type, message, json.dumps(metrics, ensure_ascii=False), now.isoformat()),
        )
        self._conn.commit()
        return JobEvent(
            seq=seq,
            job_id=job_id,
            event_type=event_type,
            message=message,
            metrics=metrics,
            timestamp=now,
        )

    def _sql_list_events(self, job_id: str, after_seq: int, limit: int) -> list[JobEvent]:
        assert self._conn is not None
        rows = self._conn.execute(
            """
            SELECT job_id, seq, event_type, message, metrics_json, timestamp
            FROM job_events WHERE job_id=? AND seq>? ORDER BY seq ASC LIMIT ?
            """,
            (job_id, after_seq, limit),
        ).fetchall()
        return [
            JobEvent(
                seq=int(r["seq"]),
                job_id=str(r["job_id"]),
                event_type=str(r["event_type"]),
                message=str(r["message"]),
                metrics=json.loads(r["metrics_json"]),
                timestamp=datetime.fromisoformat(r["timestamp"]),
            )
            for r in rows
        ]

    def _sql_insert_audit(self, entry: dict[str, Any], *, commit: bool = True) -> None:
        assert self._conn is not None
        self._conn.execute(
            """
            INSERT INTO audit_events (event_id, tenant_id, actor, action, target_id, reason, meta_json, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry["event_id"],
                entry["tenant_id"],
                entry["actor"],
                entry["action"],
                entry["target_id"],
                entry["reason"],
                json.dumps(entry["meta"], ensure_ascii=False),
                entry["timestamp"],
            ),
        )
        if commit:
            self._conn.commit()

    def _sql_list_audit(self, tenant_id: str, limit: int) -> list[dict[str, Any]]:
        assert self._conn is not None
        rows = self._conn.execute(
            """
            SELECT event_id, tenant_id, actor, action, target_id, reason, meta_json, timestamp
            FROM audit_events WHERE tenant_id=? ORDER BY timestamp DESC LIMIT ?
            """,
            (tenant_id, limit),
        ).fetchall()
        return [
            {
                "event_id": str(r["event_id"]),
                "tenant_id": str(r["tenant_id"]),
                "actor": str(r["actor"]),
                "action": str(r["action"]),
                "target_id": str(r["target_id"]),
                "reason": str(r["reason"]),
                "meta": json.loads(r["meta_json"]),
                "timestamp": str(r["timestamp"]),
            }
            for r in rows
        ]

    def _sql_save_adapter_checked(
        self, adapter: AdapterRecord, require_unique_export_path: bool
    ) -> None:
        if (
            require_unique_export_path
            and adapter.merged_export_path
            and self._sql_export_path_in_use(adapter.merged_export_path, adapter.adapter_id)
        ):
            raise PEFTConflictError(
                "Export output_name is already in use; choose a unique output_name."
            )
        self._sql_upsert_adapter(adapter)

    def _sql_update_adapter_export_path(
        self, adapter_id: str, tenant_id: str, export_path: str
    ) -> tuple[AdapterRecord, str | None]:
        assert self._conn is not None
        adapter = self._sql_get_adapter(adapter_id, tenant_id)
        if self._sql_export_path_in_use(export_path, adapter_id):
            raise PEFTConflictError(
                "Export output_name is already in use; choose a unique output_name."
            )
        prev_path = adapter.merged_export_path
        adapter.merged_export_path = export_path
        adapter.updated_at = datetime.now(UTC)
        self._sql_upsert_adapter(adapter)
        return adapter.model_copy(deep=True), prev_path

    def _sql_upsert_adapter(self, adapter: AdapterRecord, *, commit: bool = True) -> None:
        assert self._conn is not None
        self._conn.execute(
            """
            INSERT INTO adapters (
                adapter_id, tenant_id, name, stage, base_model, method,
                merged_export_path, payload_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(adapter_id) DO UPDATE SET
                stage=excluded.stage,
                merged_export_path=excluded.merged_export_path,
                payload_json=excluded.payload_json,
                updated_at=excluded.updated_at
            """,
            (
                adapter.adapter_id,
                adapter.tenant_id,
                adapter.name,
                adapter.stage.value,
                adapter.base_model,
                adapter.method.value,
                adapter.merged_export_path,
                adapter.model_dump_json(),
                adapter.created_at.isoformat(),
                adapter.updated_at.isoformat(),
            ),
        )
        if commit:
            self._conn.commit()

    def _sql_get_adapter(self, adapter_id: str, tenant_id: str | None) -> AdapterRecord:
        assert self._conn is not None
        if tenant_id is None:
            row = self._conn.execute(
                "SELECT payload_json FROM adapters WHERE adapter_id=?",
                (adapter_id,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT payload_json FROM adapters WHERE adapter_id=? AND tenant_id=?",
                (adapter_id, tenant_id),
            ).fetchone()
        if row is None:
            raise PEFTNotFoundError(f"Adapter '{adapter_id}' not found.")
        return AdapterRecord.model_validate_json(row["payload_json"])

    def _sql_list_adapters(
        self, tenant_id: str, stage: AdapterStage | None, limit: int, offset: int
    ) -> list[AdapterRecord]:
        assert self._conn is not None
        if stage is None:
            rows = self._conn.execute(
                "SELECT payload_json FROM adapters WHERE tenant_id=? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (tenant_id, limit, offset),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT payload_json FROM adapters WHERE tenant_id=? AND stage=? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (tenant_id, stage.value, limit, offset),
            ).fetchall()
        return [AdapterRecord.model_validate_json(r["payload_json"]) for r in rows]

    def _sql_promote_adapter(
        self,
        adapter_id: str,
        tenant_id: str,
        target_stage: AdapterStage,
        allowed_transitions: dict[AdapterStage, set[AdapterStage]],
        actor: str,
        reason: str,
    ) -> AdapterRecord:
        assert self._conn is not None
        adapter = self._sql_get_adapter(adapter_id, tenant_id)
        prev = adapter.stage
        if prev == target_stage:
            return adapter
        if target_stage not in allowed_transitions[prev]:
            raise PEFTConflictError(
                f"Cannot transition adapter from '{prev.value}' to '{target_stage.value}'."
            )
        adapter.stage = target_stage
        adapter.updated_at = datetime.now(UTC)
        try:
            self._sql_upsert_adapter(adapter, commit=False)
            self._sql_insert_audit(
                {
                    "event_id": f"aud_{uuid.uuid4().hex[:16]}",
                    "tenant_id": tenant_id,
                    "actor": actor,
                    "action": "adapter.promote",
                    "target_id": adapter_id,
                    "reason": reason,
                    "meta": {"from_stage": prev.value, "to_stage": target_stage.value},
                    "timestamp": _iso_now(),
                },
                commit=False,
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return adapter

    def _check_adapter_unreferenced_sql(
        self, adapter_id: str, tenant_id: str, merged_export_path: str | None
    ) -> bool:
        assert self._conn is not None
        active_rows = self._conn.execute(
            "SELECT job_id, payload_json FROM jobs WHERE tenant_id=? AND status IN (?, ?, ?, ?, ?)",
            (tenant_id, *ACTIVE_STATUSES),
        ).fetchall()
        for row in active_rows:
            job = JobRecord.model_validate_json(row["payload_json"])
            adapters_map = job.peft_config.get("adapters")
            if isinstance(adapters_map, dict) and adapter_id in {str(v) for v in adapters_map.values()}:
                raise PEFTConflictError(
                    f"Adapter '{adapter_id}' is referenced by active job '{job.job_id}'."
                )
        export_shared = False
        if merged_export_path:
            row = self._conn.execute(
                "SELECT 1 FROM adapters WHERE adapter_id!=? AND merged_export_path=? LIMIT 1",
                (adapter_id, merged_export_path),
            ).fetchone()
            export_shared = row is not None
        return export_shared

    def _sql_export_path_in_use(self, export_path: str, exclude_adapter_id: str | None) -> bool:
        assert self._conn is not None
        if exclude_adapter_id:
            row = self._conn.execute(
                "SELECT 1 FROM adapters WHERE merged_export_path=? AND adapter_id!=? LIMIT 1",
                (export_path, exclude_adapter_id),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT 1 FROM adapters WHERE merged_export_path=? LIMIT 1",
                (export_path,),
            ).fetchone()
        return row is not None

    def _sql_delete_adapter(
        self, adapter_id: str, tenant_id: str, actor: str
    ) -> tuple[str | None, str | None, bool]:
        assert self._conn is not None
        adapter = self._sql_get_adapter(adapter_id, tenant_id)
        if adapter.stage == AdapterStage.PRODUCTION:
            raise PEFTConflictError("Cannot delete a production adapter; demote or archive it first.")
        export_shared = self._check_adapter_unreferenced_sql(
            adapter_id, tenant_id, adapter.merged_export_path
        )
        try:
            self._conn.execute(
                "DELETE FROM adapters WHERE adapter_id=? AND tenant_id=?",
                (adapter_id, tenant_id),
            )
            self._sql_insert_audit(
                {
                    "event_id": f"aud_{uuid.uuid4().hex[:16]}",
                    "tenant_id": tenant_id,
                    "actor": actor,
                    "action": "adapter.delete",
                    "target_id": adapter_id,
                    "reason": "",
                    "meta": {"stage": adapter.stage.value},
                    "timestamp": _iso_now(),
                },
                commit=False,
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return adapter.artifact_path, adapter.merged_export_path, export_shared
