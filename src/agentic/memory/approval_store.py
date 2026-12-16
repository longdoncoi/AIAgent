"""Durable, tenant-scoped records for executions paused by HITL."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.redis import get_redis_client
from src.agentic.core.tenant import normalize_tenant_id

_PREFIX = "agentic:approval:pending:"
_LOCAL_LOCK = threading.Lock()
_LOCAL: dict[str, dict[str, Any]] = {}


def _key(tenant_id: str, thread_id: str) -> str:
    tenant = normalize_tenant_id(tenant_id)
    if not tenant:
        raise ValueError("Pending approvals require a valid tenant_id")
    return f"{_PREFIX}{tenant}:{thread_id}"


def _client() -> Any | None:
    settings = get_settings()
    # Pending approvals are durable state. They must never land on the
    # evictable cache Redis, and a test/development process without an
    # explicit state URL uses the in-process fallback instead.
    state_url = settings.redis_state_url
    if not state_url:
        return None
    return get_redis_client(state_url)


def save_pending_approval(record: dict[str, Any]) -> None:
    """Upsert one pending approval in durable state Redis."""
    tenant_id = normalize_tenant_id(record.get("tenant_id"))
    thread_id = str(record.get("thread_id") or "").strip()
    if not tenant_id or not thread_id:
        raise ValueError("Pending approvals require tenant_id and thread_id")
    payload = {**record, "updated_at": time.time()}
    settings = get_settings()
    client = _client()
    if client is not None:
        try:
            client.set(
                _key(tenant_id, thread_id),
                json.dumps(payload, ensure_ascii=False, default=str),
                ex=max(300, int(settings.approval_pending_ttl_seconds)),
            )
            return
        except Exception as exc:
            if is_strict_env(settings):
                raise RuntimeError("Durable approval state Redis is unavailable") from exc
    if is_strict_env(settings):
        raise RuntimeError("Durable approval state Redis is unavailable")
    with _LOCAL_LOCK:
        _LOCAL[_key(tenant_id, thread_id)] = payload


def get_pending_approval(tenant_id: str, thread_id: str) -> dict[str, Any] | None:
    settings = get_settings()
    client = _client()
    key = _key(tenant_id, thread_id)
    if client is not None:
        try:
            raw = client.get(key)
            if not raw:
                return None
            value = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
            return value if isinstance(value, dict) else None
        except Exception as exc:
            if is_strict_env(settings):
                raise RuntimeError("Durable approval state Redis is unavailable") from exc
    if is_strict_env(settings):
        raise RuntimeError("Durable approval state Redis is unavailable")
    with _LOCAL_LOCK:
        value = _LOCAL.get(key)
        return dict(value) if value is not None else None


def list_pending_approvals(tenant_id: str) -> list[dict[str, Any]]:
    tenant = normalize_tenant_id(tenant_id)
    if not tenant:
        raise ValueError("Pending approvals require a valid tenant_id")
    pattern = f"{_PREFIX}{tenant}:*"
    settings = get_settings()
    client = _client()
    records: list[dict[str, Any]] = []
    if client is not None:
        try:
            for key in client.scan_iter(match=pattern, count=100):
                raw = client.get(key)
                if raw:
                    value = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
                    if isinstance(value, dict):
                        records.append(value)
        except Exception as exc:
            if is_strict_env(settings):
                raise RuntimeError("Durable approval state Redis is unavailable") from exc
            client = None
    if client is None:
        if is_strict_env(settings):
            raise RuntimeError("Durable approval state Redis is unavailable")
        with _LOCAL_LOCK:
            local_records = [dict(value) for key, value in _LOCAL.items() if key.startswith(pattern[:-1])]
        records = local_records
    return sorted(records, key=lambda item: float(item.get("created_at") or 0.0))


def delete_pending_approval(tenant_id: str, thread_id: str) -> None:
    settings = get_settings()
    key = _key(tenant_id, thread_id)
    client = _client()
    if client is not None:
        try:
            client.delete(key)
            return
        except Exception as exc:
            if is_strict_env(settings):
                raise RuntimeError("Durable approval state Redis is unavailable") from exc
    if is_strict_env(settings):
        raise RuntimeError("Durable approval state Redis is unavailable")
    with _LOCAL_LOCK:
        _LOCAL.pop(key, None)
