"""Clean NetworkX + optional state-Redis Knowledge Graph (GraphRAG) adapter."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

import networkx as nx
from redis.asyncio import Redis

from src.agentic.domain.citations import lexical_terms
from src.agentic.ports.rag import ChunkRecord, RetrievedChunk

_ENTITY_RE = re.compile(r"\b([A-Z][a-zA-Z0-9_\-]{2,}(?:\s+[A-Z][a-zA-Z0-9_\-]{2,})?)\b")


def extract_entities(text: str) -> list[str]:
    """Lightweight deterministic entity extractor shared by NetworkX and Neo4j KG adapters."""
    seen: list[str] = []
    for match in _ENTITY_RE.findall(text):
        cleaned = match.strip()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
        if len(seen) >= 16:
            break
    return seen


class NetworkXKnowledgeGraph:
    """Tenant-scoped in-process GraphRAG with optional state-Redis JSON snapshot sync."""

    def __init__(self, *, redis: Redis | None = None, redis_prefix: str = "agentic:kg:") -> None:
        self._graph: nx.Graph[str] = nx.Graph()
        self._redis = redis
        self._prefix = redis_prefix

    async def ingest_chunks(self, chunks: Sequence[ChunkRecord]) -> int:
        added = 0
        touched_tenants: set[str] = set()
        for chunk in chunks:
            if chunk.is_parent:
                continue
            tenant_id = str(chunk.metadata.get("tenant_id", "default"))
            source = str(chunk.metadata.get("source") or chunk.metadata.get("file_name") or "unknown")
            owner = str(chunk.metadata.get("owner_id", ""))
            raw_acl = chunk.metadata.get("acl")
            acl = [str(x) for x in raw_acl] if isinstance(raw_acl, (list, tuple, set)) else [tenant_id]
            entities = extract_entities(chunk.text)
            if not entities:
                continue
            touched_tenants.add(tenant_id)
            doc_node = f"{tenant_id}::chunk::{chunk.node_id}"
            self._graph.add_node(
                doc_node,
                kind="chunk",
                tenant_id=tenant_id,
                owner_id=owner,
                source=source,
                doc_id=chunk.node_id,
                text=chunk.text,
                acl=acl,
            )
            added += 1
            for entity in entities:
                ent_node = f"{tenant_id}::ent::{entity.casefold()}"
                self._graph.add_node(ent_node, kind="entity", tenant_id=tenant_id, label=entity)
                self._graph.add_edge(doc_node, ent_node, relation="MENTIONS")
        for tenant_id in touched_tenants:
            await self._save_snapshot(tenant_id)
        return added

    async def query(
        self,
        query_text: str,
        *,
        tenant_id: str,
        acl_principals: Sequence[str],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        effective = {tenant_id, *acl_principals}
        q_terms = set(lexical_terms(query_text))
        if not q_terms:
            return []
        scores: dict[str, float] = {}
        for node, attrs in self._graph.nodes(data=True):
            if attrs.get("kind") != "entity" or attrs.get("tenant_id") != tenant_id:
                continue
            e_terms = set(lexical_terms(str(attrs.get("label", ""))))
            overlap = len(q_terms & e_terms)
            if overlap <= 0:
                continue
            for neighbor in self._graph.neighbors(node):
                n_attrs = self._graph.nodes[neighbor]
                if n_attrs.get("kind") != "chunk" or n_attrs.get("tenant_id") != tenant_id:
                    continue
                n_acl = set(n_attrs.get("acl") or [])
                if not (n_acl & effective):
                    continue
                scores[neighbor] = scores.get(neighbor, 0.0) + float(overlap)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [
            RetrievedChunk(
                node_id=str(self._graph.nodes[n]["doc_id"]),
                text=str(self._graph.nodes[n]["text"]),
                score=score,
                source=str(self._graph.nodes[n]["source"]),
                doc_id=str(self._graph.nodes[n]["doc_id"]),
                metadata={"tenant_id": tenant_id, "via": "kg_networkx"},
            )
            for n, score in ranked
        ]

    async def delete_by_source(self, *, tenant_id: str, source_key: str) -> int:
        to_drop = [
            n
            for n, attrs in self._graph.nodes(data=True)
            if attrs.get("kind") == "chunk"
            and attrs.get("tenant_id") == tenant_id
            and attrs.get("source") == source_key
        ]
        self._graph.remove_nodes_from(to_drop)
        await self._save_snapshot(tenant_id)
        return len(to_drop)

    async def delete_by_tenant(self, tenant_id: str, *, owner_id: str | None = None) -> int:
        to_drop = [
            n
            for n, attrs in self._graph.nodes(data=True)
            if attrs.get("tenant_id") == tenant_id
            and (owner_id is None or attrs.get("owner_id") == owner_id)
        ]
        self._graph.remove_nodes_from(to_drop)
        await self._save_snapshot(tenant_id)
        return len(to_drop)

    async def _save_snapshot(self, tenant_id: str) -> None:
        if self._redis is None:
            return
        nodes = [
            {"id": n, **attrs}
            for n, attrs in self._graph.nodes(data=True)
            if attrs.get("tenant_id") == tenant_id
        ]
        await self._redis.set(f"{self._prefix}{tenant_id}", json.dumps({"nodes": nodes}, ensure_ascii=False))

    async def aclose(self) -> None:
        return None
