"""Ports for LLM routing, embeddings, and cross-encoder reranking."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Protocol


class ModelGatewayProtocol(Protocol):
    """Alias-based LLM gateway backed by LiteLLM Router."""

    async def complete_text(
        self,
        alias: str,
        messages: Sequence[dict[str, object]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tenant_id: str | None = None,
        owner_id: str | None = None,
        domain: str = "general",
    ) -> str: ...

    def stream_text(
        self,
        alias: str,
        messages: Sequence[dict[str, object]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tenant_id: str | None = None,
        owner_id: str | None = None,
    ) -> AsyncIterator[str]: ...

    async def aclose(self) -> None: ...


class EmbeddingProtocol(Protocol):
    """Text embedding generator with explicit dimensionality."""

    @property
    def dimension(self) -> int: ...

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


class RerankerProtocol(Protocol):
    """Cross-encoder or lexical reranker scoring (query, document) pairs."""

    @property
    def mode(self) -> str: ...

    async def score(self, query: str, documents: Sequence[str]) -> list[float]: ...
