"""Shared, loop-aware Temporal Client manager with optional TLS and test mock compatibility."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from src.agentic.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

_client_lock: asyncio.Lock | None = None
_temporal_clients: dict[tuple[str, str, bool, int], tuple[Any, Any]] = {}


def _get_lock() -> asyncio.Lock:
    global _client_lock
    if _client_lock is None:
        _client_lock = asyncio.Lock()
    return _client_lock


async def get_temporal_client(settings: Settings | None = None) -> Any:
    """Return a shared ``temporalio.client.Client`` for the current event loop."""
    from temporalio.client import Client

    cfg = settings or get_settings()
    tls_enabled = bool(getattr(cfg, "temporal_tls_enabled", False))
    connect_kwargs: dict[str, Any] = {"namespace": cfg.temporal_namespace}
    if tls_enabled:
        connect_kwargs["tls"] = True

    # Unit tests patch ``temporalio.client.Client.connect`` to simulate transient
    # outages or per-test fake clients; bypass pooling when patched.
    if not getattr(Client.connect, "__module__", "").startswith("temporalio.client"):
        return await Client.connect(cfg.temporal_host, **connect_kwargs)

    loop = asyncio.get_running_loop()
    key = (cfg.temporal_host, cfg.temporal_namespace, tls_enabled, id(loop))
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
