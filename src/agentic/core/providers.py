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
_local_agent_graph_providers: dict[str, Callable[[], typing.Any]] = {}
_audit_event_recorder: Callable[..., str] | None = None
_rag_cache_provider: Callable[[], typing.Any] | None = None
_prompt_cache_provider: Callable[[], typing.Any] | None = None
_docstore_purger: Callable[..., int] | None = None
_notification_emitter: Callable[..., Awaitable[bool]] | None = None
_model_endpoints_provider: Callable[[typing.Any], tuple[typing.Any, ...]] | None = None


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


def _fail_if_strict(message: str) -> None:
    """Fail closed in strict environments when a lifecycle provider is missing."""
    from src.agentic.core.config import get_settings, is_strict_env

    if is_strict_env(get_settings()):
        raise RuntimeError(message)


async def purge_registered_chat_jobs(
    owner_id: str,
    tenant_id: str | None,
    dry_run: bool = False,
) -> int:
    """Purge owned chat jobs when the API queue provider is initialized."""
    if _chat_job_purger is None:
        _fail_if_strict("Chat job purge provider is not registered.")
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


def register_local_agent_graph_provider(
    agent_name: str,
    provider: Callable[[], typing.Any],
) -> None:
    """Register an in-process agent graph factory without an a2a -> agents edge."""
    _local_agent_graph_providers[agent_name] = provider


def get_registered_local_agent_graph(agent_name: str) -> typing.Any | None:
    """Invoke and return the registered local agent graph, or None if unregistered."""
    provider = _local_agent_graph_providers.get(agent_name)
    if provider is None:
        return None
    return provider()


def register_audit_event_recorder(recorder: Callable[..., str]) -> None:
    """Register the safety audit recorder without a memory -> safety edge."""
    global _audit_event_recorder
    _audit_event_recorder = recorder


def record_registered_audit_event(**kwargs: typing.Any) -> str:
    """Record an audit event via the registered safety recorder, or return ''."""
    if _audit_event_recorder is None:
        _fail_if_strict("Audit event recorder provider is not registered.")
        return ""
    return _audit_event_recorder(**kwargs)


def register_rag_cache_provider(provider: Callable[[], typing.Any]) -> None:
    """Register the RAG cache getter without a memory -> cache edge."""
    global _rag_cache_provider
    _rag_cache_provider = provider


def get_registered_rag_cache() -> typing.Any | None:
    """Return the registered RAG cache instance, or None if unregistered."""
    if _rag_cache_provider is None:
        return None
    return _rag_cache_provider()


def register_prompt_cache_provider(provider: Callable[[], typing.Any]) -> None:
    """Register the prompt cache getter without a memory -> cache edge."""
    global _prompt_cache_provider
    _prompt_cache_provider = provider


def get_registered_prompt_cache() -> typing.Any | None:
    """Return the registered prompt cache instance, or None if unregistered."""
    if _prompt_cache_provider is None:
        return None
    return _prompt_cache_provider()


def register_docstore_purger(purger: Callable[..., int]) -> None:
    """Register the RAG docstore partition purger without a memory -> rag edge."""
    global _docstore_purger
    _docstore_purger = purger


def purge_registered_docstore(**kwargs: typing.Any) -> int:
    """Purge the RAG docstore partition via the registered purger, or return 0."""
    if _docstore_purger is None:
        _fail_if_strict("RAG docstore purge provider is not registered.")
        return 0
    return _docstore_purger(**kwargs)


def register_notification_emitter(emitter: Callable[..., Awaitable[bool]]) -> None:
    """Register the async notification emitter without coupling core/orchestrator."""
    global _notification_emitter
    _notification_emitter = emitter


async def emit_registered_notification(**kwargs: typing.Any) -> bool:
    """Emit a notification via the registered emitter; never raises when unregistered."""
    if _notification_emitter is None:
        return False
    return await _notification_emitter(**kwargs)


def register_model_endpoints_provider(
    provider: Callable[[typing.Any], tuple[typing.Any, ...]],
) -> None:
    """Register the LiteLLM Router endpoint resolver without coupling a2a -> llm."""
    global _model_endpoints_provider
    _model_endpoints_provider = provider


def get_registered_model_endpoints(settings: typing.Any = None) -> tuple[typing.Any, ...]:
    """Return resolved model endpoints from the registered router provider, if any."""
    if _model_endpoints_provider is None:
        return ()
    return _model_endpoints_provider(settings)
