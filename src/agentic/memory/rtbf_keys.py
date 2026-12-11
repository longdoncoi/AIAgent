"""Redis key patterns for Right-to-be-Forgotten (RTBF) checkpoint purges.

Kept separate from :mod:`src.agentic.memory.data_lifecycle` so the destructive
orchestration module stays within the repository's source-size budget.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any

_CHECKPOINT_KEY_PREFIX = "agentic:checkpoint"
_THREAD_OWNER_PREFIX = "agentic:thread-owner:"
_OWNER_THREADS_PREFIX = "agentic:owner-threads:"
_THREAD_CHECKPOINT_PREFIX = "agentic:thread-checkpoint:"
_GLOB_SPECIAL = re.compile(r"([*?\[\]{}])")


def _escape_redis_glob(value: str) -> str:
    """Escape glob metacharacters so a thread id cannot widen a SCAN pattern."""
    return _GLOB_SPECIAL.sub(r"\\\1", value)


def _add_scoped_candidates(
    targets: set[str],
    registry: Any,
    public_id: str,
    owner_id: str,
    tenant_id: str | None = None,
) -> None:
    candidate_fn = getattr(registry, "candidate_scoped_thread_ids", None)
    args: tuple[str, ...] = (
        (public_id, owner_id) if tenant_id is None else (public_id, owner_id, tenant_id)
    )
    if callable(candidate_fn):
        for cid in candidate_fn(*args):
            targets.add(str(cid))
    else:
        targets.add(str(registry.scoped_thread_id(*args)))


def _redis_patterns(
    target_threads: Sequence[str] | set[str],
    public_thread_id: str | None,
    *,
    owner_id: str | None = None,
    tenant_id: str | None = None,
    include_owner_index: bool = True,
) -> list[str]:
    patterns: list[str] = []
    public_ids: set[str] = set()
    tenant_component = _escape_redis_glob(tenant_id) if tenant_id is not None else None
    for thread_id in sorted(target_threads):
        escaped = _escape_redis_glob(thread_id)
        if tenant_component is not None:
            # Tenant-scoped deployments only touch keys inside this tenant's
            # explicit namespace; legacy flat keys are never purged here.
            patterns.extend(
                (
                    f"{_CHECKPOINT_KEY_PREFIX}:tenant:{tenant_component}:{escaped}:*",
                    f"{_CHECKPOINT_KEY_PREFIX}:writes:tenant:{tenant_component}:{escaped}:*",
                    f"{_CHECKPOINT_KEY_PREFIX}:blobs:tenant:{tenant_component}:{escaped}:*",
                    f"{_CHECKPOINT_KEY_PREFIX}:index:tenant:{tenant_component}:{escaped}",
                    f"{_CHECKPOINT_KEY_PREFIX}:index:tenant:{tenant_component}:{escaped}:*",
                )
            )
            # RedisSaver is constructed without a per-request tenant scope and
            # therefore writes into ``tenant:default`` while the HMAC-scoped
            # thread id already binds tenant+owner. Target that exact fallback
            # namespace (never a wildcard) so another tenant's keys are never
            # touched even when public thread ids collide.
            if thread_id.startswith("thread:"):
                patterns.extend(
                    (
                        f"{_CHECKPOINT_KEY_PREFIX}:tenant:default:{escaped}:*",
                        f"{_CHECKPOINT_KEY_PREFIX}:writes:tenant:default:{escaped}:*",
                        f"{_CHECKPOINT_KEY_PREFIX}:blobs:tenant:default:{escaped}:*",
                        f"{_CHECKPOINT_KEY_PREFIX}:index:tenant:default:{escaped}",
                        f"{_CHECKPOINT_KEY_PREFIX}:index:tenant:default:{escaped}:*",
                    )
                )
        else:
            # Cover both the legacy flat layout and the tenant-namespaced layout
            # emitted by RedisSaver. The thread id is itself owner-scoped (HMAC),
            # so the wildcard tenant component cannot match another principal.
            patterns.extend(
                (
                    f"{_CHECKPOINT_KEY_PREFIX}:{escaped}:*",
                    f"{_CHECKPOINT_KEY_PREFIX}:writes:{escaped}:*",
                    f"{_CHECKPOINT_KEY_PREFIX}:blobs:{escaped}:*",
                    f"{_CHECKPOINT_KEY_PREFIX}:index:{escaped}",
                    f"{_CHECKPOINT_KEY_PREFIX}:index:{escaped}:*",
                    f"{_CHECKPOINT_KEY_PREFIX}:tenant:*:{escaped}:*",
                    f"{_CHECKPOINT_KEY_PREFIX}:writes:tenant:*:{escaped}:*",
                    f"{_CHECKPOINT_KEY_PREFIX}:blobs:tenant:*:{escaped}:*",
                    # Index keys have no trailing checkpoint id.
                    f"{_CHECKPOINT_KEY_PREFIX}:index:tenant:*:{escaped}",
                    f"{_CHECKPOINT_KEY_PREFIX}:index:tenant:*:{escaped}:*",
                )
            )
        if not thread_id.startswith("thread:"):
            public_ids.add(thread_id)
    if public_thread_id:
        public_ids.add(public_thread_id)
    if tenant_component is not None:
        # Ownership keys bind tenant + public thread, so deleting this exact
        # key cannot affect the same public id in another tenant.
        tenant_prefix = (tenant_id or "").strip().lower() or "default"
        for pub_id in sorted(public_ids):
            digest = hashlib.sha256(
                f"{tenant_prefix}\x00{pub_id}".encode()
            ).hexdigest()
            patterns.append(f"{_THREAD_OWNER_PREFIX}{digest}")
    else:
        for pub_id in sorted(public_ids):
            # Cover the legacy tenant-agnostic layout and the default-tenant
            # layout used when the caller does not specify a tenant.
            for material in (pub_id, f"default\x00{pub_id}"):
                digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
                patterns.append(f"{_THREAD_OWNER_PREFIX}{digest}")
    if owner_id:
        owner_digest = hashlib.sha256(owner_id.encode("utf-8")).hexdigest()
        if include_owner_index:
            patterns.append(f"{_OWNER_THREADS_PREFIX}{owner_digest}")
        # Immutable public->checkpoint id mappings (rotation-safe thread ids).
        tenant_digest = hashlib.sha256(
            (tenant_id or "").strip().lower().encode("utf-8")
        ).hexdigest()
        if public_thread_id is not None:
            thread_digest = hashlib.sha256(
                public_thread_id.encode("utf-8")
            ).hexdigest()
            prefix = (
                f"{_THREAD_CHECKPOINT_PREFIX}{owner_digest}:"
                f"{tenant_digest}:{thread_digest}"
                if tenant_component is not None
                else f"{_THREAD_CHECKPOINT_PREFIX}{owner_digest}:*:{thread_digest}"
            )
            patterns.append(prefix)
        elif tenant_component is not None:
            patterns.append(
                f"{_THREAD_CHECKPOINT_PREFIX}{owner_digest}:{tenant_digest}:*"
            )
        else:
            patterns.append(f"{_THREAD_CHECKPOINT_PREFIX}{owner_digest}:*")
    return patterns
