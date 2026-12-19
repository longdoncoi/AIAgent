"""Redis key patterns for Right-to-be-Forgotten (RTBF) checkpoint purges.

Kept separate from :mod:`src.agentic.memory.data_lifecycle` so the destructive
orchestration module stays within the repository's source-size budget.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.agentic.core.config import get_settings

_CHECKPOINT_KEY_PREFIX = "agentic:checkpoint"
_THREAD_OWNER_PREFIX = "agentic:thread-owner:"
_OWNER_THREADS_PREFIX = "agentic:owner-threads:"
_THREAD_CHECKPOINT_PREFIX = "agentic:thread-checkpoint:"
_APPROVAL_PENDING_PREFIX = "agentic:approval:pending:"
_GLOB_SPECIAL = re.compile(r"([*?\[\]{}])")


def _escape_redis_glob(value: str) -> str:
    """Escape glob metacharacters so a thread id cannot widen a SCAN pattern."""
    return _GLOB_SPECIAL.sub(r"\\\1", value)


def _add_scoped_candidates(
    targets: set[str],
    registry: object,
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
        scoped_fn = getattr(registry, "scoped_thread_id", None)
        if callable(scoped_fn):
            targets.add(str(scoped_fn(*args)))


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
    for pub_id in sorted(public_ids):
        escaped_pub = _escape_redis_glob(pub_id)
        if tenant_component is not None:
            patterns.append(f"{_APPROVAL_PENDING_PREFIX}{tenant_component}:{escaped_pub}")
        else:
            patterns.append(f"{_APPROVAL_PENDING_PREFIX}*:{escaped_pub}")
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


def _purge_qdrant_partition(
    *,
    settings: Any,
    user_id: str,
    tenant_id: str | None,
    purge_tenant_corpus: bool,
    dry_run: bool,
    qdrant_client: Any | None,
) -> int:
    """Count and optionally delete a Qdrant partition synchronously."""
    from qdrant_client import models

    from src.agentic.core.qdrant import get_qdrant_client

    client = qdrant_client if qdrant_client is not None else get_qdrant_client(settings)
    if purge_tenant_corpus and tenant_id is not None:
        match_key = "tenant_id"
        match_value = tenant_id
    else:
        match_key = "owner_id"
        match_value = user_id
    conditions: list[models.Condition] = [
        models.FieldCondition(
            key=match_key,
            match=models.MatchValue(value=match_value),
        )
    ]
    if tenant_id is not None and not purge_tenant_corpus:
        conditions.append(
            models.FieldCondition(
                key="tenant_id",
                match=models.MatchValue(value=tenant_id),
            )
        )
    qdrant_filter = models.Filter(must=conditions)
    count_result = client.count(
        collection_name=settings.qdrant_collection_name,
        count_filter=qdrant_filter,
        exact=True,
    )
    count = int(getattr(count_result, "count", 0))
    if not dry_run and count:
        client.delete(
            collection_name=settings.qdrant_collection_name,
            points_selector=models.FilterSelector(filter=qdrant_filter),
            wait=True,
        )
    return count


def _purge_tenant_raw_files(project_root: Path, tenant_id: str, *, dry_run: bool) -> int:
    """Count and optionally remove a tenant raw-data tree synchronously."""
    settings = get_settings()
    base_dir = settings.data_dir if settings.data_root is not None else project_root / "data"
    tenant_root = (base_dir / "raw" / "tenants").resolve()
    tenant_dir = (tenant_root / tenant_id).resolve()
    if tenant_dir.parent != tenant_root:
        raise RuntimeError("Unsafe tenant raw-data path.")
    if not tenant_dir.exists():
        return 0
    count = sum(1 for item in tenant_dir.rglob("*") if item.is_file())
    if not dry_run:
        shutil.rmtree(tenant_dir)
    return count
