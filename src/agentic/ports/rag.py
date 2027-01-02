"""Ports for RAG chunking, Qdrant vector search, Knowledge Graph, and caching."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class ChunkRecord:
    """Normalized hierarchical document chunk ready for indexing."""

    node_id: str
    text: str
    metadata: dict[str, object] = field(default_factory=dict)
    parent_id: str | None = None
    is_parent: bool = False


@dataclass(frozen=True)
class RetrievedChunk:
    """Scored retrieval hit with provenance metadata."""

    node_id: str
    text: str
    score: float
    source: str
    doc_id: str
    metadata: dict[str, object] = field(default_factory=dict)


class ChunkerProtocol(Protocol):
    """Splits raw documents into deterministic hierarchical chunks."""

    def chunk_document(
        self,
        text: str,
        *,
        source_key: str,
        tenant_id: str,
        metadata: dict[str, object],
    ) -> list[ChunkRecord]: ...


class VectorStoreProtocol(Protocol):
    """Hybrid dense + sparse vector store enforcing strict tenant/ACL filters."""

    async def upsert(
        self,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[list[float]],
    ) -> int: ...

    async def search_hybrid(
        self,
        *,
        query_text: str,
        query_embedding: Sequence[float],
        tenant_id: str,
        acl_principals: Sequence[str],
        department: str = "",
        roles: Sequence[str] = (),
        top_k: int = 8,
    ) -> list[RetrievedChunk]: ...

    async def delete_by_source(self, *, tenant_id: str, source_key: str) -> int: ...

    async def delete_by_tenant(self, tenant_id: str, *, owner_id: str | None = None) -> int: ...

    async def aclose(self) -> None: ...


class KnowledgeGraphProtocol(Protocol):
    """GraphRAG interface implemented by Neo4j and NetworkX adapters."""

    async def ingest_chunks(self, chunks: Sequence[ChunkRecord]) -> int: ...

    async def query(
        self,
        query_text: str,
        *,
        tenant_id: str,
        acl_principals: Sequence[str],
        top_k: int = 5,
    ) -> list[RetrievedChunk]: ...

    async def delete_by_source(self, *, tenant_id: str, source_key: str) -> int: ...

    async def delete_by_tenant(self, tenant_id: str, *, owner_id: str | None = None) -> int: ...

    async def aclose(self) -> None: ...


class RetrievalCacheProtocol(Protocol):
    """Tenant-generation-aware multi-tier retrieval cache."""

    async def get(self, key: str, *, tenant_id: str) -> list[RetrievedChunk] | None: ...

    async def set(self, key: str, *, tenant_id: str, chunks: Sequence[RetrievedChunk]) -> None: ...

    async def invalidate_tenant(self, tenant_id: str, *, source_key: str = "") -> int: ...

    async def aclose(self) -> None: ...
