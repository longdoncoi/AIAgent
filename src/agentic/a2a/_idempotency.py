"""Shared Redis idempotency lease and key-scoping helpers for A2A executors."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from typing import Protocol

from src.agentic.a2a.executor_helpers import A2ATaskRequest
from src.agentic.core.config import get_settings

logger = logging.getLogger(__name__)


class RedisIdempotencyClient(Protocol):
    """Minimal synchronous Redis client contract for A2A idempotency."""

    def get(self, key: str) -> object: ...
    def set(self, key: str, value: object, **kwargs: object) -> object: ...
    def eval(self, script: str, numkeys: int, *keys_and_args: object) -> object: ...


def compute_idempotency_lock_ttl(request: A2ATaskRequest) -> int:
    """Lease long enough for the step budget plus cleanup margin.

    The previous fixed 180s lease was shorter than the configured coding step
    budget (300s), so a replica could steal the lock while the first execution
    was still running and repeat side effects.
    """
    settings = get_settings()
    deadline = request.metadata.get("deadline_at") if isinstance(request.metadata, dict) else None
    remaining = float(deadline) - time.time() if isinstance(deadline, (int, float)) else 0.0
    budget = max(remaining, float(settings.a2a_call_timeout_seconds))
    overrides = getattr(settings, "a2a_step_timeout_overrides", None) or {}
    override = overrides.get(request.target_agent)
    if override is not None:
        budget = max(budget, float(override))
    return max(180, int(budget) + 60)


async def renew_shared_idempotency_lock(
    client: RedisIdempotencyClient,
    lock_key: str,
    token: str,
    ttl_seconds: int,
) -> None:
    """Keep the Redis lease alive while the step is still executing."""
    interval = max(5.0, ttl_seconds / 3.0)
    script = (
        "if redis.call('get', KEYS[1]) == ARGV[1] "
        "then return redis.call('pexpire', KEYS[1], ARGV[2]) else return 0 end"
    )
    try:
        while True:
            await asyncio.sleep(interval)
            renewed = await asyncio.to_thread(
                client.eval, script, 1, lock_key, token, ttl_seconds * 1000
            )
            if not renewed:
                logger.warning(
                    "A2A idempotency lease for %s was lost before completion.",
                    lock_key,
                )
                return
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # pragma: no cover - Redis outage path
        logger.warning("A2A idempotency lease renewal failed: %s", exc)


async def delete_shared_idempotency_lock(
    client: RedisIdempotencyClient,
    lock_key: str,
    token: str,
) -> None:
    """Release a Redis idempotency lock only when still owned by ``token``."""
    script = (
        "if redis.call('get', KEYS[1]) == ARGV[1] "
        "then return redis.call('del', KEYS[1]) else return 0 end"
    )
    try:
        await asyncio.to_thread(client.eval, script, 1, lock_key, token)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Shared idempotency lock release skipped: %s", exc)


def build_scoped_idempotency_key(agent_name: str, request: A2ATaskRequest) -> str | None:
    """Scope request idempotency keys server-side by tenant, owner, thread, and turn."""
    idem_key = request.idempotency_key
    if not idem_key:
        return None
    meta = request.metadata or {}
    tenant_id = str(meta.get("tenant_id") or "")
    owner_id = str(meta.get("owner_id") or "")
    thread_id = str(meta.get("thread_id") or "")
    turn_id = str(meta.get("turn_id") or "")
    raw = f"{agent_name}:{tenant_id}:{owner_id}:{thread_id}:{turn_id}:{idem_key}"
    tenant_digest = hashlib.sha256(tenant_id.encode("utf-8")).hexdigest()[:16]
    owner_digest = hashlib.sha256(owner_id.encode("utf-8")).hexdigest()[:16]
    request_digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"{tenant_digest}:{owner_digest}:{request_digest}"
