"""Single authoritative Qdrant hybrid store (dense + sparse BM25 RRF + strict ACL)."""

from __future__ import annotations

import asyncio
import hashlib
from collections import Counter
from collections.abc import Sequence
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from src.agentic.domain.citations import lexical_terms
from src.agentic.domain.config import RAGConfig
from src.agentic.infrastructure.observability.metrics import (
    RAG_DENSE_RETRIEVAL_ERRORS_TOTAL,
    RAG_RETRIEVAL_DEGRADED_TOTAL,
)
from src.agentic.ports.rag import ChunkRecord, RetrievedChunk

_DENSE_NAME = "dense"
_SPARSE_NAME = "lexical"
_DEFAULT_AVG_DOC_TERMS = 128.0


def _sparse_bm25_vector(text: str, *, k1: float = 1.2, b: float = 0.75) -> models.SparseVector:
    """Deterministic hashed sparse term vector with BM25 length normalization for Qdrant RRF."""
    terms = lexical_terms(text)
    if not terms:
        return models.SparseVector(indices=[], values=[])
    counts: Counter[int] = Counter()
    for term in terms:
        bucket = int.from_bytes(hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest(), "big")
        counts[bucket] += 1
    indices = sorted(counts)
    dl_norm = 1.0 - b + b * (len(terms) / _DEFAULT_AVG_DOC_TERMS)
    values = [float((counts[i] * (k1 + 1.0)) / (counts[i] + k1 * dl_norm)) for i in indices]
    return models.SparseVector(indices=indices, values=values)


class QdrantHybridStore:
    """Authoritative distributed vector store enforcing tenant_id & ACL on every query."""

    def __init__(self, config: RAGConfig, *, embedding_dim: int = 1024) -> None:
        self._config = config
        self._collection = config.qdrant_collection
        self._dim = embedding_dim
        self._ready = False
        self._lock = asyncio.Lock()
        self._is_memory = config.qdrant_use_memory or not config.enable_qdrant
        if self._is_memory:
            self._client = AsyncQdrantClient(location=":memory:")
        else:
            api_key = config.qdrant_api_key.get_secret_value() if config.qdrant_api_key else None
            self._client = AsyncQdrantClient(
                host=config.qdrant_host,
                port=config.qdrant_port,
                api_key=api_key,
            )

    async def ensure_collection(self) -> None:
        if self._ready:
            return
        async with self._lock:
            if self._ready:
                return
            exists = await self._client.collection_exists(self._collection)
            if not exists:
                create_kwargs: dict[str, Any] = {
                    "collection_name": self._collection,
                    "vectors_config": {
                        _DENSE_NAME: models.VectorParams(size=self._dim, distance=models.Distance.COSINE)
                    },
                    "sparse_vectors_config": {
                        _SPARSE_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)
                    },
                }
                if not self._is_memory:
                    create_kwargs["shard_number"] = self._config.qdrant_shard_number
                    create_kwargs["replication_factor"] = self._config.qdrant_replication_factor
                    create_kwargs["write_consistency_factor"] = self._config.qdrant_write_consistency_factor
                await self._client.create_collection(**create_kwargs)
            self._ready = True

    def _build_acl_filter(
        self,
        *,
        tenant_id: str,
        acl_principals: Sequence[str],
        department: str,
        roles: Sequence[str],
    ) -> models.Filter:
        # Fixed v1 bug: ALWAYS include tenant_id inside effective ACL principals!
        effective_principals = list(dict.fromkeys([tenant_id, *acl_principals]))
        must: list[models.Condition] = [
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
            models.FieldCondition(key="is_parent", match=models.MatchValue(value=False)),
            models.FieldCondition(key="acl", match=models.MatchAny(any=effective_principals)),
        ]
        if self._config.enforce_rbac:
            dept_values = ["*", department.lower()] if department else ["*"]
            must.append(
                models.FieldCondition(key="department", match=models.MatchAny(any=dept_values))
            )
            role_values = ["*", *{r.lower() for r in roles if r}]
            must.append(
                models.FieldCondition(key="allowed_roles", match=models.MatchAny(any=role_values))
            )
        return models.Filter(must=must)

    async def upsert(
        self,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[list[float]],
    ) -> int:
        if not chunks:
            return 0
        await self.ensure_collection()
        points: list[models.PointStruct] = []
        for chunk, vec in zip(chunks, embeddings, strict=True):
            payload: dict[str, Any] = {**chunk.metadata, "text": chunk.text, "is_parent": chunk.is_parent}
            points.append(
                models.PointStruct(
                    id=chunk.node_id,
                    vector={_DENSE_NAME: vec, _SPARSE_NAME: _sparse_bm25_vector(chunk.text)},
                    payload=payload,
                )
            )
        await self._client.upsert(collection_name=self._collection, points=points)
        return len(points)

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
    ) -> list[RetrievedChunk]:
        await self.ensure_collection()
        flt = self._build_acl_filter(
            tenant_id=tenant_id, acl_principals=acl_principals, department=department, roles=roles
        )
        sparse_q = _sparse_bm25_vector(query_text)
        prefetch: list[models.Prefetch] = [
            models.Prefetch(query=list(query_embedding), using=_DENSE_NAME, filter=flt, limit=top_k * 2)
        ]
        if sparse_q.indices:
            prefetch.append(
                models.Prefetch(query=sparse_q, using=_SPARSE_NAME, filter=flt, limit=top_k * 2)
            )
        try:
            response = await self._client.query_points(
                collection_name=self._collection,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )
        except Exception:
            RAG_DENSE_RETRIEVAL_ERRORS_TOTAL.inc()
            RAG_RETRIEVAL_DEGRADED_TOTAL.labels(reason="qdrant_query_error").inc()
            raise
        results: list[RetrievedChunk] = []
        for pt in response.points:
            score = float(pt.score)
            if score < self._config.min_score_threshold:
                continue
            payload = dict(pt.payload or {})
            results.append(
                RetrievedChunk(
                    node_id=str(pt.id),
                    text=str(payload.get("text", "")),
                    score=score,
                    source=str(payload.get("source") or payload.get("file_name") or "unknown"),
                    doc_id=str(payload.get("doc_id") or pt.id),
                    metadata=payload,
                )
            )
        return results

    async def delete_by_source(self, *, tenant_id: str, source_key: str) -> int:
        await self.ensure_collection()
        flt = models.Filter(
            must=[
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
                models.FieldCondition(key="source", match=models.MatchValue(value=source_key)),
            ]
        )
        counted = await self._client.count(collection_name=self._collection, count_filter=flt, exact=True)
        await self._client.delete(collection_name=self._collection, points_selector=flt)
        return int(counted.count)

    async def delete_by_tenant(self, tenant_id: str, *, owner_id: str | None = None) -> int:
        await self.ensure_collection()
        must: list[models.Condition] = [
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))
        ]
        if owner_id:
            must.append(models.FieldCondition(key="owner_id", match=models.MatchValue(value=owner_id)))
        flt = models.Filter(must=must)
        counted = await self._client.count(collection_name=self._collection, count_filter=flt, exact=True)
        await self._client.delete(collection_name=self._collection, points_selector=flt)
        return int(counted.count)

    async def aclose(self) -> None:
        await self._client.close()
