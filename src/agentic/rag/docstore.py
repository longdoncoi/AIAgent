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
    storage_context: Any, persist_dir: Path, settings: Settings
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
    except Exception as exc:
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
    except Exception:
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
