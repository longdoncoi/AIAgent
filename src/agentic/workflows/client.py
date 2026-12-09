"""Shared, loop-aware Temporal Client manager with optional TLS."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from src.agentic.core.config import Settings, get_settings
from src.agentic.workflows.payload_codec import get_temporal_data_converter

logger = logging.getLogger(__name__)

_client_lock: asyncio.Lock | None = None
_client_lock_loop: asyncio.AbstractEventLoop | None = None
_temporal_clients: dict[tuple[str, str, bool, int, int], tuple[Any, Any]] = {}


def temporal_search_attributes(
    *, tenant_id: str, owner_id: str, thread_id: str | None = None
) -> Any:
    """Build SDK-typed visibility attributes registered as Keyword fields."""
    from temporalio.common import SearchAttributeKey, SearchAttributePair, TypedSearchAttributes

    pairs = [
        SearchAttributePair(SearchAttributeKey.for_keyword("TenantId"), tenant_id),
        SearchAttributePair(SearchAttributeKey.for_keyword("OwnerId"), owner_id),
    ]
    if thread_id:
        pairs.append(SearchAttributePair(SearchAttributeKey.for_keyword("ThreadId"), thread_id))
    return TypedSearchAttributes(pairs)


def _get_lock() -> asyncio.Lock:
    global _client_lock, _client_lock_loop
    loop = asyncio.get_running_loop()
    if _client_lock is None or _client_lock_loop is not loop:
        _client_lock = asyncio.Lock()
        _client_lock_loop = loop
    return _client_lock


async def get_temporal_client(settings: Settings | None = None) -> Any:
    """Return a shared ``temporalio.client.Client`` for the current event loop."""
    from temporalio.client import Client

    cfg = settings or get_settings()
    tls_enabled = bool(getattr(cfg, "temporal_tls_enabled", False))
    connect_kwargs: dict[str, Any] = {
        "namespace": cfg.temporal_namespace,
        "data_converter": get_temporal_data_converter(cfg),
    }
    if tls_enabled:
        connect_kwargs["tls"] = True

    loop = asyncio.get_running_loop()
    # The factory identity is part of the cache key so explicit test or runtime
    # dependency injection cannot reuse a client created by another factory.
    key = (cfg.temporal_host, cfg.temporal_namespace, tls_enabled, id(loop), id(Client.connect))
    async with _get_lock():
        stale = [k for k, (stored_loop, _cli) in _temporal_clients.items() if stored_loop.is_closed()]
        for k in stale:
            _temporal_clients.pop(k, None)

        entry = _temporal_clients.get(key)
        if entry is not None and entry[0] is loop:
            return entry[1]
        client = await Client.connect(cfg.temporal_host, **connect_kwargs)
        _temporal_clients[key] = (loop, client)
        return client


async def close_temporal_clients() -> None:
    """Close/clear cached Temporal clients cleanly on shutdown."""
    _temporal_clients.clear()
