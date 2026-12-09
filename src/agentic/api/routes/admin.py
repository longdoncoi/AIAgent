"""Admin endpoints for dynamic configuration hot-reload and checkpoint maintenance."""

import asyncio
import inspect
import logging
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, model_validator

from src.agentic.api.deps import (
    require_platform_admin,
    require_tenant_admin,
)
from src.agentic.cache.rag_cache import get_rag_cache
from src.agentic.core.config import Settings, get_settings, is_strict_env
from src.agentic.llm.gateway import reload_gateway_config
from src.agentic.memory.data_lifecycle import (
    PurgeBackendUnavailable,
    PurgePermissionError,
    cleanup_stale_postgres_checkpoints,
    purge_user_data,
)
from src.agentic.memory.redis_saver import RedisSaver
from src.agentic.memory.short_term import get_checkpointer
from src.agentic.safety.policy import reload_policy_manager
from src.agentic.tools.mcp_client import get_mcp_client_manager, reload_mcp_client_manager
from src.agentic.workflows.client import get_temporal_client
from src.agentic.workflows.rag_workflow import (
    DeltaDocumentEvent,
    RealtimeKnowledgeCdcWorkflow,
)

logger = logging.getLogger(__name__)
_AUDIT_LOGGER = logging.getLogger("agentic.audit.data_lifecycle")
router = APIRouter(prefix="/api/v1/admin", tags=["Admin"])


class PurgeRequest(BaseModel):
    """Explicit confirmation body for destructive user-data purges."""

    confirm: bool = Field(default=False, description="Must be true to perform a real purge.")
    thread_id: str | None = Field(default=None, description="Optional public thread identifier.")
    tenant_id: str | None = Field(
        default=None,
        description="Must match the admin's JWT tenant; cross-tenant purges are rejected.",
    )
    dry_run: bool = Field(default=False, description="Preview deletions without mutating data.")


def _user_roles(user: Mapping[str, object]) -> set[str]:
    roles = {str(user.get("role") or "").strip().lower()}
    raw = user.get("roles")
    if isinstance(raw, (list, tuple, set)):
        roles.update(str(role).strip().lower() for role in raw if role)
    roles.discard("")
    return roles


def _is_platform_admin(user: Mapping[str, object]) -> bool:
    return "platform_admin" in _user_roles(user)


def _require_tenant_claim(user: Mapping[str, object]) -> str:
    tenant_id = str(user.get("tenant_id") or "").strip().lower()
    if not tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="An authenticated tenant claim is required for this operation.",
        )
    return tenant_id


async def _authorize_workflow_access(
    handle: object,
    current_user: Mapping[str, object],
    settings: Settings,
) -> dict[str, object]:
    """Bind a Temporal workflow handle to the caller's tenant via its memo.

    Workflow IDs are guessable, so role membership alone is insufficient for
    platform-wide signal/update/query endpoints. Workflows started by dispatch
    and CDC carry ``tenant_id``/``owner_id`` in their Temporal memo; strict
    environments refuse un-tagged workflows rather than falling back to a
    global-admin trust assumption.
    """
    tenant_id = _require_tenant_claim(current_user)
    memo: dict[str, object] = {}
    describe = getattr(handle, "describe", None)
    if callable(describe):
        try:
            description = describe()
            if inspect.isawaitable(description):
                description = await description
            raw_memo = getattr(description, "memo", None)
            if callable(raw_memo):
                raw_memo = raw_memo()
                if inspect.isawaitable(raw_memo):
                    raw_memo = await raw_memo
            if isinstance(raw_memo, Mapping):
                memo = dict(raw_memo)
            if not memo:
                raw_attributes = getattr(description, "search_attributes", None)
                if isinstance(raw_attributes, Mapping):
                    for key, value in raw_attributes.items():
                        if isinstance(value, (list, tuple)):
                            memo[str(key)] = value[0] if value else ""
                        else:
                            memo[str(key)] = value
        except Exception as exc:
            if is_strict_env(settings):
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"Workflow metadata unavailable: {exc}",
                ) from exc
            logger.debug("Workflow describe unavailable: %s", exc)
    memo_tenant = str(memo.get("tenant_id") or "").strip().lower()
    if _is_platform_admin(current_user):
        return {"tenant_id": tenant_id, "memo": memo}
    if memo_tenant and memo_tenant != tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Workflow belongs to a different tenant.",
        )
    if is_strict_env(settings) and not memo_tenant:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Workflow is not tenant-tagged; access denied.",
        )
    return {"tenant_id": tenant_id, "memo": memo}


async def _bind_approval_identity(
    handle: object,
    payload: dict[str, object],
    current_user: Mapping[str, object],
    settings: Settings,
) -> dict[str, object]:
    """Stamp JWT identity onto an approval and enforce four-eyes separation.

    ``approver_id`` is always overwritten from the verified token; a caller
    cannot approve on behalf of someone else. The requester recorded by the
    workflow must differ from the approver in strict environments.
    """
    tenant_id = _require_tenant_claim(current_user)
    approver_id = str(current_user.get("user_id") or "").strip()
    if not approver_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="An authenticated user_id is required to approve.",
        )
    bound = dict(payload)
    bound["approver_id"] = approver_id
    bound["tenant_id"] = tenant_id
    bound["approver_roles"] = sorted(_user_roles(current_user))
    query = getattr(handle, "query", None)
    try:
        if not callable(query):
            raise RuntimeError("workflow handle does not support queries")
        pending = query("get_pending_approval")
        if inspect.isawaitable(pending):
            pending = await pending
    except Exception as exc:
        if is_strict_env(settings):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Cannot verify pending approval owner: {exc}",
            ) from exc
        pending = None
    if isinstance(pending, dict):
        pending_tenant = str(pending.get("tenant_id") or "").strip().lower()
        if pending_tenant and pending_tenant != tenant_id and not _is_platform_admin(current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Pending approval belongs to a different tenant.",
            )
        requester_id = str(pending.get("requester_id") or "").strip()
        if requester_id and requester_id == approver_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Four-eyes violation: the requester cannot approve their own action.",
            )
        if is_strict_env(settings) and not requester_id and not _is_platform_admin(current_user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Pending approval has no attributable requester; access denied.",
            )
    elif is_strict_env(settings) and not _is_platform_admin(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot verify pending approval ownership; access denied.",
        )
    return bound


@router.post("/reload-configs")
async def reload_configs_endpoint(
    current_user: dict[str, Any] = Depends(require_platform_admin()),
) -> dict[str, str]:
    """Dynamically reloads policies, model gateway parameters, and cache without downtime."""
    user_id = current_user.get("user_id", "admin")
    logger.info(f"Admin '{user_id}' requested system configuration hot-reload.")

    # 1. Reload policies & invalidate compiled sub-agent graphs so refreshed tools apply
    reload_policy_manager()
    try:
        await get_mcp_client_manager().aclose()
    except Exception:
        logger.debug("Ignoring MCP client close during reload", exc_info=True)
    reload_mcp_client_manager()
    from src.agentic.a2a.client import get_a2a_client
    from src.agentic.agents.chat.graph import reset_chat_graph
    from src.agentic.agents.coding.graph import reset_coding_graph
    from src.agentic.agents.rag.graph import reset_rag_graph

    reset_chat_graph()
    reset_coding_graph()
    reset_rag_graph()
    a2a_cli = get_a2a_client()
    if hasattr(a2a_cli, "_local_executors"):
        a2a_cli._local_executors.clear()

    # 2. Reset gateway circuit breaker & models
    reload_gateway_config()

    # 3. Clear transient RAG cache (blocking Redis I/O off the event loop)
    await asyncio.to_thread(get_rag_cache().clear)

    return {
        "status": "ok",
        "message": "Policies, Model Gateway routing, and RAG cache reloaded successfully.",
    }


@router.post("/cleanup-checkpoints")
async def cleanup_checkpoints_endpoint(
    max_idle_seconds: int = Query(86400 * 30, ge=3600, le=86400 * 365),
    current_user: dict[str, Any] = Depends(require_platform_admin()),
) -> dict[str, Any]:
    """Evicts expired or inactive thread checkpoints from persistent stores."""
    user_id = current_user.get("user_id", "admin")
    logger.info(f"Admin '{user_id}' requested checkpoint cleanup (max_idle={max_idle_seconds}s).")

    checkpointer = get_checkpointer()
    settings = get_settings()
    cleaned = 0
    if isinstance(checkpointer, RedisSaver):
        cleaned = await checkpointer.acleanup_inactive_threads(
            max_idle_seconds=max_idle_seconds
        )
    elif settings.use_postgres_checkpoint or is_strict_env(settings):
        try:
            cleaned = await asyncio.to_thread(
                cleanup_stale_postgres_checkpoints, max_idle_seconds
            )
        except PurgeBackendUnavailable as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    return {
        "status": "ok",
        "cleaned_threads": cleaned,
        "max_idle_seconds": max_idle_seconds,
    }


@router.post("/users/{user_id}/purge")
async def purge_user_data_endpoint(
    user_id: str,
    payload: PurgeRequest | None = None,
    confirm: bool = Query(
        False, description="Explicit confirmation; required when no body is provided."
    ),
    dry_run: bool = Query(False, description="Preview deletions without mutating data."),
    current_user: dict[str, Any] = Depends(require_tenant_admin()),
) -> dict[str, Any]:
    """Right-to-be-Forgotten: erase all persisted data for a principal.

    Destructive purges require explicit confirmation via the request body
    (``confirm: true``) or the ``?confirm=true`` query parameter. The caller's
    identity is recorded in the audit log for compliance traceability.
    """
    requested = payload or PurgeRequest()
    is_confirmed = requested.confirm or confirm
    preview = requested.dry_run or dry_run
    if not preview and not is_confirmed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Purge requires explicit confirmation: set 'confirm=true' in the body "
                "or as a query parameter, or use 'dry_run=true' to preview."
            ),
        )

    admin_id = str(current_user.get("user_id", "admin"))
    tenant_id = str(current_user.get("tenant_id") or "").strip()
    if not tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="An authenticated tenant claim is required for data purges.",
        )
    if requested.tenant_id is not None and requested.tenant_id != tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-tenant data purges are forbidden.",
        )
    _AUDIT_LOGGER.info(
        "DATA_PURGE_REQUEST admin=%s tenant=%s target=%s thread_id=%s dry_run=%s",
        admin_id,
        tenant_id,
        user_id,
        requested.thread_id,
        preview,
    )
    logger.info(
        "Admin '%s' requested data purge for '%s' in tenant '%s' (dry_run=%s).",
        admin_id,
        user_id,
        tenant_id,
        preview,
    )
    try:
        report = await purge_user_data(
            user_id,
            requested.thread_id,
            actor_id=admin_id,
            tenant_id=tenant_id,
            dry_run=preview,
        )
    except PurgePermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except PurgeBackendUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return report.to_dict()


@router.post("/rag/cdc")
async def trigger_rag_cdc_endpoint(
    payload: DeltaDocumentEvent,
    current_user: dict[str, Any] = Depends(require_tenant_admin()),
) -> dict[str, Any]:
    """Trigger durable CDC delta RAG ingestion via Temporal (or direct activity fallback)."""
    settings = get_settings()
    tenant_id = _require_tenant_claim(current_user)
    user_id = str(current_user.get("user_id") or "admin")
    event = payload.model_copy(deep=True)
    # The JWT tenant is authoritative; client-supplied metadata cannot write
    # into another tenant's namespace.
    event.metadata = {**event.metadata, "tenant_id": tenant_id}
    if is_strict_env(settings) and not _is_platform_admin(current_user):
        relative = Path(event.file_path)
        parts = relative.parts
        if (
            relative.is_absolute()
            or ".." in parts
            or len(parts) < 3
            or parts[0].lower() != "tenants"
            or parts[1].lower() != tenant_id
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "CDC file_path must stay under "
                    f"'tenants/{tenant_id}/' for tenant administrators."
                ),
            )
    try:
        client = await get_temporal_client(settings)
        from src.agentic.workflows.client import temporal_search_attributes
        handle = await client.start_workflow(
            RealtimeKnowledgeCdcWorkflow.run,
            event.model_dump(),
            id=f"rag-cdc-{event.doc_id}-{uuid.uuid4().hex[:8]}",
            task_queue=settings.temporal_task_queue,
            memo={"tenant_id": tenant_id, "owner_id": user_id},
            search_attributes=temporal_search_attributes(
                tenant_id=tenant_id,
                owner_id=user_id,
            ),
        )
        return {"status": "dispatched", "workflow_id": handle.id, "doc_id": event.doc_id}
    except HTTPException:
        raise
    except Exception as exc:
        if is_strict_env(settings) and settings.use_temporal_dispatch:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Temporal CDC dispatch unavailable: {exc}",
            ) from exc
        from src.agentic.workflows.rag_workflow import ingest_delta_document_activity

        result = await ingest_delta_document_activity(event.model_dump())
        return {**result, "status": "completed_inline"}


class WorkflowSignalRequest(BaseModel):
    """Allowlisted Temporal signal request payload."""

    signal_name: Literal[
        "pause",
        "resume",
        "cancel_execution",
        "submit_approval",
        "cancel_ingestion",
        "enqueue_delta_event",
    ]
    payload: dict[str, Any] | str | None = None

    @model_validator(mode="after")
    def _require_step_bound_approval(self) -> Self:
        """HITL signals must name the exact pending step they approve."""
        if self.signal_name != "submit_approval":
            return self
        payload = self.payload
        if not isinstance(payload, dict) or "approved" not in payload:
            raise ValueError(
                "submit_approval payload must be an object containing 'approved'."
            )
        if not str(payload.get("step_id") or "").strip():
            raise ValueError(
                "submit_approval payload must include the pending 'step_id'."
            )
        return self


class WorkflowUpdateRequest(BaseModel):
    """Allowlisted Temporal synchronous update request payload."""

    update_name: Literal[
        "approve_and_continue",
        "append_step",
        "enqueue_delta_event_sync",
        "update_ingestion_paths",
    ]
    payload: dict[str, Any]

    @model_validator(mode="after")
    def _require_step_bound_approval(self) -> Self:
        """HITL updates must name the exact pending step they approve."""
        if self.update_name != "approve_and_continue":
            return self
        if "approved" not in self.payload:
            raise ValueError(
                "approve_and_continue payload must contain 'approved'."
            )
        if not str(self.payload.get("step_id") or "").strip():
            raise ValueError(
                "approve_and_continue payload must include the pending 'step_id'."
            )
        return self


@router.get("/workflows/{workflow_id}/status")
async def query_workflow_status_endpoint(
    workflow_id: str,
    query_name: Literal[
        "get_status", "get_progress", "get_results", "get_pending_approval"
    ] = Query(default="get_status"),
    current_user: dict[str, Any] = Depends(require_tenant_admin()),
) -> dict[str, Any]:
    """Query live deterministic state from a running or completed Temporal workflow."""
    settings = get_settings()
    try:
        client = await get_temporal_client(settings)
        handle = client.get_workflow_handle(workflow_id)
        await _authorize_workflow_access(handle, current_user, settings)
        result = await handle.query(query_name)
        return {"workflow_id": workflow_id, "query": query_name, "result": result}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Temporal workflow query failed: {exc}",
        ) from exc


@router.post("/workflows/{workflow_id}/signal")
async def signal_workflow_endpoint(
    workflow_id: str,
    req: WorkflowSignalRequest,
    current_user: dict[str, Any] = Depends(require_tenant_admin()),
) -> dict[str, Any]:
    """Send an allowlisted control or HITL approval signal to a Temporal workflow."""
    settings = get_settings()
    try:
        client = await get_temporal_client(settings)
        handle = client.get_workflow_handle(workflow_id)
        await _authorize_workflow_access(handle, current_user, settings)
        payload: dict[str, object] | str | None = req.payload
        if req.signal_name == "submit_approval" and isinstance(payload, dict):
            payload = await _bind_approval_identity(
                handle, payload, current_user, settings
            )
        if payload is not None:
            await handle.signal(req.signal_name, payload)
        else:
            await handle.signal(req.signal_name)
        return {
            "status": "signaled",
            "workflow_id": workflow_id,
            "signal": req.signal_name,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Temporal workflow signal failed: {exc}",
        ) from exc


@router.post("/workflows/{workflow_id}/update")
async def update_workflow_endpoint(
    workflow_id: str,
    req: WorkflowUpdateRequest,
    current_user: dict[str, Any] = Depends(require_tenant_admin()),
) -> dict[str, Any]:
    """Execute a validated, synchronous Temporal ``@workflow.update`` handler."""
    settings = get_settings()
    try:
        client = await get_temporal_client(settings)
        handle = client.get_workflow_handle(workflow_id)
        await _authorize_workflow_access(handle, current_user, settings)
        payload = req.payload
        if req.update_name == "approve_and_continue":
            payload = await _bind_approval_identity(
                handle, payload, current_user, settings
            )
        result = await handle.execute_update(req.update_name, payload)
        return {
            "status": "updated",
            "workflow_id": workflow_id,
            "update": req.update_name,
            "result": result,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Temporal workflow update failed: {exc}",
        ) from exc
