"""Shared Redis mirror for the rebuildable LlamaIndex docstore.

The docstore is not durable state: it is a projection of the corpus that any
pod can rebuild. It therefore lives on the evictable cache Redis, never on the
``noeviction`` state instance that stores checkpoints and approvals. Both the
ingestion writer and the stateless retriever use these helpers so the key
layout, tenant data shape, and truncation behaviour cannot drift apart.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from src.agentic.core.config import Settings

logger = logging.getLogger(__name__)


def docstore_redis_key(persist_dir: Path) -> str:
    """Return the cache-Redis hash key for one index directory."""
    digest = hashlib.sha256(str(persist_dir.resolve()).encode()).hexdigest()[:16]
    return f"agentic:rag:docstore:v1:{digest}"


def _cache_client(settings: Settings) -> Any | None:
    if not settings.enable_redis_cache:
        return None
    redis_url = settings.redis_url
    if not redis_url:
        if settings.is_strict_environment:
            raise RuntimeError("Strict RAG docstore requires cache Redis")
        return None
    from src.agentic.core.redis import get_redis_client

    client = get_redis_client(redis_url)
    if client is None and settings.is_strict_environment:
        raise RuntimeError("Strict RAG docstore requires cache Redis")
    return client


def sync_docstore_to_redis(
    storage_context: object, persist_dir: Path, settings: Settings
) -> None:
    """Publish the authoritative docstore mirror used by stateless pods."""
    if not settings.enable_redis_cache:
        # Without an explicitly enabled cache Redis there is no shared
        # docstore mirror to maintain; the local storage context is authoritative.
        return
    try:
        client = _cache_client(settings)
        if client is None:
            return
        docstore = getattr(storage_context, "docstore", None)
        docs = getattr(docstore, "docs", None)
        if not isinstance(docs, dict):
            return
        redis_key = docstore_redis_key(persist_dir)
        mapping = {
            str(nid): json.dumps(
                {
                    "text": getattr(node, "text", ""),
                    "metadata": getattr(node, "metadata", {}) or {},
                },
                ensure_ascii=False,
                default=str,
            )
            for nid, node in docs.items()
        }
        existing_raw: dict[object, object] = {}
        hgetall = getattr(client, "hgetall", None)
        if callable(hgetall):
            existing_raw = hgetall(redis_key) or {}
        existing_ids = {
            key.decode("utf-8") if isinstance(key, bytes) else str(key)
            for key in existing_raw
        }
        stale_ids = existing_ids - set(mapping)
        hdel = getattr(client, "hdel", None)
        if stale_ids and callable(hdel):
            hdel(redis_key, *sorted(stale_ids))
        if mapping:
            client.hset(redis_key, mapping=mapping)
        elif hasattr(client, "delete"):
            client.delete(redis_key)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        if settings.is_strict_environment:
            raise
        logger.debug("Shared Redis docstore sync skipped: %s", exc)


def delete_docstore_nodes_from_redis(
    persist_dir: Path, point_ids: list[str], settings: Settings
) -> None:
    """Remove deleted nodes from the shared docstore when this pod lacks files."""
    if not settings.enable_redis_cache or not point_ids:
        return
    try:
        client = _cache_client(settings)
        if client is None:
            return
        client.hdel(docstore_redis_key(persist_dir), *sorted(set(point_ids)))
    except (OSError, RuntimeError, ValueError, TypeError):
        if settings.is_strict_environment:
            raise
        logger.debug("Shared Redis docstore deletion skipped", exc_info=True)


def load_docstore_entries(
    persist_dir: Path,
    max_entries: int,
    settings: Settings,
) -> tuple[list[dict[str, Any]], bool]:
    """Read up to ``max_entries`` docstore records and report truncation.

    Redis clients use ``HSCAN`` so a large corpus is never materialized in one
    response. Minimal test doubles without ``hscan_iter`` fall back to
    ``HGETALL`` with the same bounded slice.
    """
    client = _cache_client(settings)
    if client is None:
        return [], False
    redis_key = docstore_redis_key(persist_dir)
    raw_items: list[tuple[object, object]] = []
    if hasattr(client, "hscan_iter"):
        for item in client.hscan_iter(
            redis_key, count=min(max_entries + 1, 500)
        ):
            raw_items.append(item)
            if len(raw_items) > max_entries:
                break
    else:
        raw_map = client.hgetall(redis_key) or {}
        raw_items = list(raw_map.items())[: max_entries + 1]
    entries: list[dict[str, Any]] = []
    for _, raw_val in raw_items[:max_entries]:
        text_val = raw_val.decode("utf-8") if isinstance(raw_val, bytes) else str(raw_val)
        item = json.loads(text_val)
        if isinstance(item, dict):
            entries.append(item)
    return entries, len(raw_items) > max_entries


def _node_matches_partition(
    metadata: dict[str, Any],
    *,
    user_id: str,
    tenant_id: str | None,
    purge_tenant_corpus: bool,
) -> bool:
    if purge_tenant_corpus and tenant_id is not None:
        return str(metadata.get("tenant_id") or "").strip().lower() == tenant_id.strip().lower()
    if str(metadata.get("owner_id") or "") != user_id:
        return False
    if tenant_id is not None:
        return str(metadata.get("tenant_id") or "").strip().lower() == tenant_id.strip().lower()
    return True


def purge_docstore_for_partition(
    *,
    persist_dir: Path,
    user_id: str,
    tenant_id: str | None,
    purge_tenant_corpus: bool,
    dry_run: bool,
    settings: Settings,
    redis_client: Any | None = None,
) -> int:
    """Count and optionally delete matching nodes from ``docstore.json`` and Redis mirror."""
    deleted_ids: set[str] = set()

    docstore_path = persist_dir / "docstore.json"
    if docstore_path.exists():
        from llama_index.core.storage.docstore import SimpleDocumentStore

        from src.agentic.rag.local_store import prune_docstore_nodes

        docstore = SimpleDocumentStore.from_persist_dir(persist_dir=str(persist_dir))
        docs = getattr(docstore, "docs", None)
        if isinstance(docs, dict):
            matching = [
                str(nid)
                for nid, node in docs.items()
                if _node_matches_partition(
                    getattr(node, "metadata", {}) or {},
                    user_id=user_id,
                    tenant_id=tenant_id,
                    purge_tenant_corpus=purge_tenant_corpus,
                )
            ]
            deleted_ids.update(matching)
            if matching and not dry_run:
                prune_docstore_nodes(docstore, matching)
                docstore.persist(persist_path=str(docstore_path))

    client = redis_client
    if client is None and settings.enable_redis_cache and settings.redis_url:
        try:
            client = _cache_client(settings)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("Redis docstore mirror purge client unavailable: %s", exc)
            client = None

    if client is not None:
        hash_keys: list[str] = []
        if hasattr(client, "scan_iter"):
            hash_keys = [
                k.decode("utf-8") if isinstance(k, bytes) else str(k)
                for k in client.scan_iter(match="agentic:rag:docstore:v1:*", count=100)
            ]
        default_key = docstore_redis_key(persist_dir)
        if default_key not in hash_keys:
            hash_keys.append(default_key)
        for hkey in hash_keys:
            raw_items: list[tuple[object, object]] = []
            if hasattr(client, "hscan_iter"):
                raw_items = list(client.hscan_iter(hkey, count=500))
            elif hasattr(client, "hgetall"):
                raw_items = list((client.hgetall(hkey) or {}).items())
            matching_fields: list[str] = []
            for raw_field, raw_val in raw_items:
                field_id = raw_field.decode("utf-8") if isinstance(raw_field, bytes) else str(raw_field)
                try:
                    val_str = raw_val.decode("utf-8") if isinstance(raw_val, bytes) else str(raw_val)
                    item = json.loads(val_str)
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                meta = item.get("metadata") if isinstance(item, dict) else None
                if isinstance(meta, dict) and _node_matches_partition(
                    meta,
                    user_id=user_id,
                    tenant_id=tenant_id,
                    purge_tenant_corpus=purge_tenant_corpus,
                ):
                    matching_fields.append(field_id)
                    deleted_ids.add(field_id)
            if matching_fields and not dry_run and hasattr(client, "hdel"):
                client.hdel(hkey, *matching_fields)

    if deleted_ids and not dry_run:
        try:
            from src.agentic.rag.retriever import reset_hybrid_retriever

            reset_hybrid_retriever()
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("Hybrid retriever reset after docstore purge skipped: %s", exc)

    return len(deleted_ids)


from src.agentic.core.providers import (  # noqa: E402
    register_docstore_purger as _register_docstore_purger,
)

_register_docstore_purger(purge_docstore_for_partition)
