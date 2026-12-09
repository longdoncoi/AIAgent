"""Lightweight cross-layer provider hooks registered at startup to avoid layer cycles."""

from __future__ import annotations

import typing
from collections.abc import Awaitable, Callable

_postgres_pool_provider: Callable[[], typing.Any] | None = None
_temporal_client_provider: Callable[[typing.Any], Awaitable[typing.Any]] | None = None
_citation_preserver: Callable[[str, list[str]], str] | None = None
_mcp_manager_provider: Callable[[], typing.Any] | None = None
_chat_job_purger: Callable[[str, str | None, bool], Awaitable[int]] | None = None
_embedding_provider: Callable[[], str | None] | None = None


def register_postgres_pool_provider(provider: Callable[[], typing.Any]) -> None:
    """Register a callback returning the active Postgres connection pool."""
    global _postgres_pool_provider
    _postgres_pool_provider = provider


def get_registered_postgres_pool() -> typing.Any | None:
    """Return the registered Postgres pool, or None if not initialized."""
    if _postgres_pool_provider is None:
        return None
    return _postgres_pool_provider()


def register_temporal_client_provider(
    provider: Callable[[typing.Any], Awaitable[typing.Any]],
) -> None:
    """Register an async callback returning the Temporal client."""
    global _temporal_client_provider
    _temporal_client_provider = provider


async def get_registered_temporal_client(settings: typing.Any) -> typing.Any | None:
    """Return the registered Temporal client, or None if not initialized."""
    if _temporal_client_provider is None:
        return None
    return await _temporal_client_provider(settings)


def register_citation_preserver(fn: Callable[[str, list[str]], str]) -> None:
    """Register the RAG citation preservation helper without coupling a2a -> rag."""
    global _citation_preserver
    _citation_preserver = fn


def preserve_citations(output: str, tool_outputs: list[str]) -> str:
    """Invoke the registered citation preserver, or return output unchanged."""
    if _citation_preserver is None:
        return output
    return _citation_preserver(output, tool_outputs)


def register_mcp_manager_provider(provider: Callable[[], typing.Any]) -> None:
    """Register the MCP client manager factory without coupling a2a -> tools."""
    global _mcp_manager_provider
    _mcp_manager_provider = provider


def get_registered_mcp_manager() -> typing.Any:
    """Return the registered MCP client manager."""
    if _mcp_manager_provider is None:
        raise RuntimeError("MCP client manager provider is not registered.")
    return _mcp_manager_provider()


def register_chat_job_purger(
    provider: Callable[[str, str | None, bool], Awaitable[int]],
) -> None:
    """Register the API-owned async chat-job purge callback."""
    global _chat_job_purger
    _chat_job_purger = provider


async def purge_registered_chat_jobs(
    owner_id: str,
    tenant_id: str | None,
    dry_run: bool = False,
) -> int:
    """Purge owned chat jobs when the API queue provider is initialized."""
    if _chat_job_purger is None:
        return 0
    return await _chat_job_purger(owner_id, tenant_id, dry_run)


def register_embedding_provider(provider: Callable[[], str | None]) -> None:
    """Register the active RAG embedding provider without a cache -> RAG edge."""
    global _embedding_provider
    _embedding_provider = provider


def get_registered_embedding_provider() -> str | None:
    """Return the active embedding provider label, if RAG has initialized it."""
    if _embedding_provider is None:
        return None
    return _embedding_provider()
