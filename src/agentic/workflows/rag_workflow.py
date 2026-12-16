"""Temporal Workflow and Activities for Durable, Asynchronous RAG Ingestion."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError

with workflow.unsafe.imports_passed_through():
    from src.agentic.core.config import get_settings
    from src.agentic.core.tenant import normalize_tenant_id
    from src.agentic.rag.ingestion import delete_source, ingest_documents, ingest_single_document


class DeltaDocumentEvent(BaseModel):
    doc_id: str = Field(..., description="Unique document ID")
    file_path: str = Field(..., description="File path relative to data/raw")
    action: str = Field(default="upsert", description="upsert | delete")
    content: str = Field(default="", description="Text content for delta indexing")
    metadata: dict[str, Any] = Field(default_factory=dict)


@activity.defn
async def ingest_delta_document_activity(event_data: dict[str, Any]) -> dict[str, Any]:
    """Incremental delta document ingestion with post-rebuild RAG cache invalidation."""
    from src.agentic.cache.rag_cache import get_rag_cache
    from src.agentic.rag.retriever import reset_hybrid_retriever

    if activity.in_activity():
        activity.heartbeat({"phase": "starting", "doc_id": str(event_data.get("doc_id", ""))})
    settings = get_settings()
    doc_id = str(event_data.get("doc_id", "doc_delta"))
    action = str(event_data.get("action", "upsert"))
    content = str(event_data.get("content", ""))

    file_path = str(event_data.get("file_path", f"delta_{doc_id}.md"))
    configured_data_dir = getattr(settings, "data_dir", None)
    if configured_data_dir is None:
        configured_data_dir = Path(settings.project_root) / "data"
    data_dir = Path(configured_data_dir)
    raw_root = (data_dir / "raw").resolve()
    index_dir = data_dir / "index"
    target = (raw_root / file_path).resolve()
    try:
        target.relative_to(raw_root)
    except ValueError as exc:
        raise ValueError("Delta document path escapes the configured raw-data root.") from exc

    if action not in {"upsert", "delete"}:
        raise ValueError("Delta action must be either 'upsert' or 'delete'.")

    event_meta = event_data.get("metadata")
    meta_dict = event_meta if isinstance(event_meta, dict) else {}
    raw_tenant_id = meta_dict.get("tenant_id")
    tenant_id = normalize_tenant_id(raw_tenant_id) if raw_tenant_id else None
    if raw_tenant_id and not tenant_id:
        raise ValueError("Delta metadata contains an invalid tenant_id.")
    owner_id = str(meta_dict.get("owner_id")).strip() if meta_dict.get("owner_id") else None
    acl = [str(x) for x in meta_dict["acl"]] if isinstance(meta_dict.get("acl"), list) else None
    department = str(meta_dict.get("department")).strip() if meta_dict.get("department") else None
    allowed_roles = [str(x) for x in meta_dict["allowed_roles"]] if isinstance(meta_dict.get("allowed_roles"), list) else None

    # Mutate corpus and vector/docstore state BEFORE invalidating caches so
    # concurrent readers cannot refill the cache with pre-CDC stale data.
    if action == "upsert" and content:
        await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(target.write_text, content, encoding="utf-8")
    elif action == "delete":
        if target.exists() and target.is_file():
            await asyncio.to_thread(target.unlink)
        await asyncio.to_thread(
            delete_source,
            file_path,
            index_persist_dir=index_dir,
            tenant_id=tenant_id,
        )
        await asyncio.to_thread(
            delete_source,
            str(target),
            index_persist_dir=index_dir,
            tenant_id=tenant_id,
        )

    if action == "upsert" and target.is_file():
        await asyncio.to_thread(
            ingest_single_document,
            target,
            index_persist_dir=index_dir,
            tenant_id=tenant_id,
            acl=acl,
            department=department,
            allowed_roles=allowed_roles,
            owner_id=owner_id,
        )
    reset_hybrid_retriever()

    # Selective invalidation + cross-process generation bump AFTER new index is live.
    rag_cache = get_rag_cache()
    if tenant_id is None:
        invalidated_count = await asyncio.to_thread(rag_cache.invalidate_document, doc_id)
    else:
        invalidated_count = await asyncio.to_thread(
            rag_cache.invalidate_document, doc_id, tenant_id=tenant_id
        )
    if file_path:
        if tenant_id is None:
            invalidated_count += await asyncio.to_thread(
                rag_cache.invalidate_by_source, file_path
            )
        else:
            invalidated_count += await asyncio.to_thread(
                rag_cache.invalidate_by_source, file_path, tenant_id=tenant_id
            )

    publisher = getattr(rag_cache, "publish_invalidation", None)
    if publisher is not None:
        if tenant_id is None:
            await asyncio.to_thread(publisher, doc_id, file_path)
        else:
            await asyncio.to_thread(publisher, doc_id, file_path, tenant_id=tenant_id)

    if activity.in_activity():
        activity.heartbeat({"phase": "completed", "doc_id": doc_id})
    return {
        "status": "completed",
        "action": action,
        "doc_id": doc_id,
        "cache_invalidated": True,
        "invalidated_entries": invalidated_count,
    }


@workflow.defn
class RealtimeKnowledgeCdcWorkflow:
    """Durable Temporal workflow processing CDC document stream with signals and queries."""

    def __init__(self) -> None:
        self._status: str = "pending"
        self._pending_queue: list[dict[str, Any]] = []
        self._processed_docs: list[str] = []
        self._cancel_requested: bool = False
        self._cancel_reason: str | None = None
        self._last_result: dict[str, Any] | None = None
        self._last_error: str | None = None

    @workflow.signal
    async def enqueue_delta_event(self, event_data: dict[str, Any]) -> None:
        """Append another delta document event while this CDC workflow is running."""
        self._pending_queue.append(dict(event_data))

    @workflow.update
    async def enqueue_delta_event_sync(self, event_data: dict[str, Any]) -> dict[str, Any]:
        """Validate and enqueue a CDC delta event, returning the updated queue depth."""
        self._pending_queue.append(dict(event_data))
        return {
            "accepted": True,
            "doc_id": str(event_data["doc_id"]),
            "pending_queue_size": len(self._pending_queue),
        }

    @enqueue_delta_event_sync.validator
    def validate_enqueue_delta_event_sync(self, event_data: dict[str, Any]) -> None:
        """Validate CDC delta payload and ensure the workflow is still active."""
        if self._status in {"completed", "failed", "cancelled"} or self._cancel_requested:
            raise ValueError(f"CDC workflow is no longer accepting events (status={self._status!r}).")
        if not isinstance(event_data, dict) or not str(event_data.get("doc_id") or "").strip():
            raise ValueError("CDC event payload must include a non-empty 'doc_id'.")
        action = str(event_data.get("action", "upsert"))
        if action not in {"upsert", "delete"}:
            raise ValueError(f"Invalid CDC action {action!r}; expected 'upsert' or 'delete'.")

    @workflow.signal
    async def cancel_processing(self, reason: str = "Cancelled by operator") -> None:
        """Stop draining remaining queued CDC events cleanly."""
        self._cancel_requested = True
        self._cancel_reason = str(reason or "Cancelled by operator")

    @workflow.query
    def get_status(self) -> dict[str, Any]:
        """Return CDC processing progress and queued event count."""
        return {
            "status": self._status,
            "processed_count": len(self._processed_docs),
            "processed_docs": list(self._processed_docs),
            "pending_queue_size": len(self._pending_queue),
            "cancel_requested": self._cancel_requested,
            "cancel_reason": self._cancel_reason,
            "last_result": dict(self._last_result) if self._last_result else None,
            "last_error": self._last_error,
        }

    @workflow.run
    async def run(self, event_data: dict[str, Any]) -> dict[str, Any]:
        retry_policy = RetryPolicy(
            initial_interval=timedelta(seconds=2),
            backoff_coefficient=2.0,
            maximum_interval=timedelta(seconds=30),
            maximum_attempts=3,
        )
        self._status = "running"
        self._last_error = None
        self._pending_queue.insert(0, dict(event_data))

        while self._pending_queue:
            if self._cancel_requested:
                self._status = "cancelled"
                raise ApplicationError(
                    self._cancel_reason or "CDC workflow cancelled by signal",
                    type="WorkflowCancelled",
                    non_retryable=True,
                )
            current = self._pending_queue.pop(0)
            try:
                result = await workflow.execute_activity(
                    ingest_delta_document_activity,
                    args=[current],
                    start_to_close_timeout=timedelta(minutes=5),
                    retry_policy=retry_policy,
                )
            except Exception as exc:
                self._status = "failed"
                self._last_error = str(exc)
                raise
            self._last_result = dict(result)
            self._processed_docs.append(str(current.get("doc_id", result.get("doc_id", ""))))

        self._status = "completed"
        return dict(self._last_result or {"status": "completed"})


@activity.defn
async def ingest_documents_activity(
    data_dir: str | None = None, index_dir: str | None = None
) -> dict[str, Any]:
    """Activity performing parsing, hierarchical chunking, and index persistence."""
    settings = get_settings()
    raw_path = Path(data_dir) if data_dir else (settings.data_dir / "raw")
    index_path = Path(index_dir) if index_dir else (settings.data_dir / "index")

    stop_hb = asyncio.Event()

    async def _heartbeat_loop() -> None:
        while not stop_hb.is_set():
            if activity.in_activity():
                activity.heartbeat({"phase": "ingesting", "data_dir": str(raw_path)})
            try:
                await asyncio.wait_for(stop_hb.wait(), timeout=15.0)
            except TimeoutError:
                continue

    hb_task = asyncio.create_task(_heartbeat_loop())
    try:
        leaf_count = await asyncio.to_thread(
            ingest_documents, raw_data_dir=raw_path, index_persist_dir=index_path
        )
    finally:
        stop_hb.set()
        await hb_task
    return {
        "status": "completed",
        "persist_dir": str(index_path),
        "nodes_indexed": leaf_count,
    }


@workflow.defn
class RagIngestionWorkflow:
    """Durable Temporal workflow managing asynchronous ingestion with signals and queries."""

    def __init__(self) -> None:
        self._status: str = "pending"
        self._data_dir: str | None = None
        self._index_dir: str | None = None
        self._data_dir_updated = False
        self._index_dir_updated = False
        self._activity_scheduled = False
        self._nodes_indexed: int = 0
        self._paused: bool = False
        self._cancel_requested: bool = False
        self._cancel_reason: str | None = None
        self._last_error: str | None = None

    @workflow.signal
    async def pause(self) -> None:
        """Pause ingestion prior to starting activity execution."""
        if self._activity_scheduled:
            return
        self._paused = True
        if self._status == "running":
            self._status = "paused"

    @workflow.signal
    async def resume(self) -> None:
        """Resume a paused ingestion workflow."""
        self._paused = False
        if self._status == "paused":
            self._status = "running"

    @workflow.signal
    async def cancel_ingestion(self, reason: str = "Cancelled by operator") -> None:
        """Cancel ingestion cooperatively."""
        self._cancel_requested = True
        self._cancel_reason = str(reason or "Cancelled by operator")
        self._paused = False

    @workflow.update
    async def update_ingestion_paths(self, config: dict[str, Any]) -> dict[str, Any]:
        """Validate and update target directories while ingestion is pending or paused."""
        if "data_dir" in config:
            self._data_dir = str(config["data_dir"]) if config["data_dir"] else None
            self._data_dir_updated = True
        if "index_dir" in config:
            self._index_dir = str(config["index_dir"]) if config["index_dir"] else None
            self._index_dir_updated = True
        return {
            "accepted": True,
            "data_dir": self._data_dir,
            "index_dir": self._index_dir,
        }

    @update_ingestion_paths.validator
    def validate_update_ingestion_paths(self, config: dict[str, Any]) -> None:
        """Reject ingestion path updates once execution has reached a terminal state."""
        if (
            self._status not in {"pending", "paused"}
            or self._activity_scheduled
            or self._cancel_requested
        ):
            raise ValueError(
                "Ingestion paths can only be updated while pending or paused; "
                f"current state is {self._status!r}."
            )
        if not isinstance(config, dict) or (
            "data_dir" not in config and "index_dir" not in config
        ):
            raise ValueError("Ingestion config update must include 'data_dir' or 'index_dir'.")

    @workflow.query
    def get_progress(self) -> dict[str, Any]:
        """Return ingestion state, target directories, and indexed node count."""
        return {
            "status": self._status,
            "data_dir": self._data_dir,
            "index_dir": self._index_dir,
            "nodes_indexed": self._nodes_indexed,
            "paused": self._paused,
            "cancel_requested": self._cancel_requested,
            "cancel_reason": self._cancel_reason,
            "last_error": self._last_error,
        }

    @workflow.run
    async def run(
        self, data_dir: str | None = None, index_dir: str | None = None
    ) -> dict[str, Any]:
        if not self._data_dir_updated:
            self._data_dir = data_dir
        if not self._index_dir_updated:
            self._index_dir = index_dir
        self._status = "running"
        self._last_error = None

        if self._paused and workflow.in_workflow():
            self._status = "paused"
            await workflow.wait_condition(lambda: not self._paused or self._cancel_requested)
        if self._cancel_requested:
            self._status = "cancelled"
            raise ApplicationError(
                self._cancel_reason or "RAG ingestion workflow cancelled by signal",
                type="WorkflowCancelled",
                non_retryable=True,
            )

        self._status = "running"
        # Updates may arrive while the workflow is paused. Capture the current
        # workflow state only when scheduling the activity, not at run start.
        data_dir = self._data_dir
        index_dir = self._index_dir
        retry_policy = RetryPolicy(
            initial_interval=timedelta(seconds=5),
            backoff_coefficient=2.0,
            maximum_interval=timedelta(minutes=1),
            maximum_attempts=3,
        )
        try:
            self._activity_scheduled = True
            result = await workflow.execute_activity(
                ingest_documents_activity,
                args=[data_dir, index_dir],
                start_to_close_timeout=timedelta(minutes=15),
                retry_policy=retry_policy,
            )
        except Exception as exc:
            self._status = "failed"
            self._last_error = str(exc)
            raise

        self._nodes_indexed = int(result.get("nodes_indexed", 0))
        self._status = "completed"
        return dict(result)
