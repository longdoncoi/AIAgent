"""Shared Qdrant synchronous and loop-scoped asynchronous client singletons."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

from src.agentic.core.config import get_settings

logger = logging.getLogger(__name__)

_qdrant_lock = threading.Lock()
_qdrant_clients: dict[tuple[str, int, str, int], Any] = {}
_async_qdrant_clients: dict[tuple[str, int, str, int, int], tuple[Any, Any]] = {}


def get_qdrant_client(settings: Any | None = None, *, cache: bool = True) -> Any:
    """Return a shared synchronous Qdrant client.

    ``cache=False`` is an explicit dependency-injection seam for isolated tests
    and short-lived maintenance jobs; production callers keep the shared client.
    """
    from qdrant_client import QdrantClient

    cfg = settings or get_settings()
    def create() -> Any:
        return QdrantClient(
            host=cfg.qdrant_host,
            port=cfg.qdrant_port,
            api_key=cfg.qdrant_api_key,
            timeout=5,
        )

    if not cache:
        return create()
    key = (
        str(cfg.qdrant_host),
        int(cfg.qdrant_port),
        str(cfg.qdrant_api_key or ""),
        id(QdrantClient),
    )
    with _qdrant_lock:
        cli = _qdrant_clients.get(key)
        if cli is None:
            cli = create()
            _qdrant_clients[key] = cli
        return cli


def get_async_qdrant_client(
    settings: Any | None = None, *, cache: bool = True
) -> Any | None:
    """Return a loop-scoped async Qdrant client in an active event loop."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    from qdrant_client import AsyncQdrantClient

    cfg = settings or get_settings()
    def create() -> Any:
        return AsyncQdrantClient(
            host=cfg.qdrant_host,
            port=cfg.qdrant_port,
            api_key=cfg.qdrant_api_key,
            timeout=5,
        )

    if not cache:
        return create()
    key = (
        str(cfg.qdrant_host),
        int(cfg.qdrant_port),
        str(cfg.qdrant_api_key or ""),
        id(loop),
        id(AsyncQdrantClient),
    )
    with _qdrant_lock:
        stale = [
            k
            for k, (stored_loop, _c) in _async_qdrant_clients.items()
            if stored_loop.is_closed()
        ]
        for k in stale:
            _async_qdrant_clients.pop(k, None)
        entry = _async_qdrant_clients.get(key)
        if entry is None or entry[0] is not loop:
            cli = create()
            _async_qdrant_clients[key] = (loop, cli)
            return cli
        return entry[1]


def close_qdrant_clients() -> None:
    """Close cached synchronous Qdrant clients on shutdown."""
    with _qdrant_lock:
        clients = list(_qdrant_clients.values())
        _qdrant_clients.clear()
    for cli in clients:
        try:
            close_fn = getattr(cli, "close", None)
            if callable(close_fn):
                close_fn()
        except Exception:
            logger.debug("Error closing QdrantClient", exc_info=True)


async def aclose_qdrant_clients() -> None:
    """Close cached async and sync Qdrant clients on shutdown."""
    with _qdrant_lock:
        async_entries = list(_async_qdrant_clients.values())
        _async_qdrant_clients.clear()
    for loop_ref, cli in async_entries:
        if not loop_ref.is_closed():
            try:
                close_fn = getattr(cli, "close", None)
                if callable(close_fn):
                    res = close_fn()
                    if asyncio.iscoroutine(res):
                        await res
            except Exception:
                logger.debug("Error closing AsyncQdrantClient", exc_info=True)
    close_qdrant_clients()
