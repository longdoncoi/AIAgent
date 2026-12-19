"""Durable, tenant-scoped records for executions paused by HITL."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from redis.exceptions import RedisError

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.redis import get_redis_client

_PREFIX = "agentic:approval:pending:"
_LOCAL_LOCK = threading.Lock()
_LOCAL: dict[str, dict[str, Any]] = {}


def _key(tenant_id: str, thread_id: str) -> str:
    return f"{_PREFIX}{tenant_id}:{thread_id}"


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
    tenant_id = str(record.get("tenant_id") or "").strip().lower()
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
    key = _key(tenant_id.strip().lower(), thread_id)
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
    tenant = tenant_id.strip().lower()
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


def count_pending_approvals() -> int:
    """Count durable pending approvals across all tenants."""
    pattern = f"{_PREFIX}*"
    settings = get_settings()
    client = _client()
    if client is not None:
        try:
            return sum(1 for _ in client.scan_iter(match=pattern, count=200))
        except (RedisError, OSError, RuntimeError, ValueError, TypeError) as exc:
            if is_strict_env(settings):
                raise RuntimeError("Durable approval state Redis is unavailable") from exc
    with _LOCAL_LOCK:
        return len(_LOCAL)


def delete_pending_approval(tenant_id: str, thread_id: str) -> None:
    settings = get_settings()
    key = _key(tenant_id.strip().lower(), thread_id)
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


def purge_pending_approvals_for_user(
    user_id: str,
    tenant_id: str | None,
    target_threads: set[str],
    *,
    match_by_owner: bool = True,
    client: Any | None = None,
    dry_run: bool = False,
) -> int:
    """Delete pending HITL approval records belonging to ``user_id`` / ``target_threads``."""
    norm_tenant = tenant_id.strip().lower() if tenant_id is not None else None
    pattern = f"{_PREFIX}{norm_tenant}:*" if norm_tenant is not None else f"{_PREFIX}*"
    redis_client = client if client is not None else _client()
    deleted_keys: set[str] = set()

    def _matches(key_str: str, payload: dict[str, Any]) -> bool:
        payload_tenant = str(payload.get("tenant_id") or "").strip().lower()
        if norm_tenant is not None and payload_tenant and payload_tenant != norm_tenant:
            return False
        payload_thread = str(payload.get("thread_id") or "")
        key_thread = key_str.split(":", 4)[-1] if key_str.startswith(_PREFIX) else ""
        if payload_thread in target_threads or key_thread in target_threads:
            return True
        if match_by_owner:
            payload_owner = str(payload.get("owner_id") or payload.get("user_id") or "")
            if payload_owner == user_id:
                return True
        return False

    if redis_client is not None and hasattr(redis_client, "scan_iter"):
        try:
            for raw_key in redis_client.scan_iter(match=pattern, count=200):
                key_str = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else str(raw_key)
                try:
                    raw_val = redis_client.get(raw_key)
                    if isinstance(raw_val, bytes):
                        raw_val = raw_val.decode("utf-8")
                    payload = json.loads(str(raw_val or "{}"))
                except (TypeError, ValueError, json.JSONDecodeError):
                    payload = {}
                if not isinstance(payload, dict):
                    payload = {}
                if _matches(key_str, payload):
                    deleted_keys.add(key_str)
                    if not dry_run:
                        redis_client.delete(raw_key)
        except Exception as exc:
            if is_strict_env(get_settings()):
                raise RuntimeError("Durable approval state Redis is unavailable") from exc

    prefix_filter = f"{_PREFIX}{norm_tenant}:" if norm_tenant is not None else _PREFIX
    with _LOCAL_LOCK:
        for key_str, payload in list(_LOCAL.items()):
            if not key_str.startswith(prefix_filter):
                continue
            if _matches(key_str, payload):
                deleted_keys.add(key_str)
                if not dry_run:
                    _LOCAL.pop(key_str, None)

    return len(deleted_keys)
