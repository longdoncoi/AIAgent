"""Clean Neo4j Cypher GraphRAG adapter (tenant-scoped, ACL-enforced, RTBF erasable)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from src.agentic.domain.citations import lexical_terms
from src.agentic.infrastructure.rag.kg_networkx import extract_entities
from src.agentic.ports.rag import ChunkRecord, RetrievedChunk


class Neo4jKnowledgeGraph:
    """Async wrapper over the Neo4j Python driver for enterprise GraphRAG study."""

    def __init__(self, *, url: str, user: str, password: str) -> None:
        self._url = url
        self._user = user
        self._password = password
        self._driver: Any | None = None

    def _ensure_driver(self) -> Any:
        if self._driver is None:
            from neo4j import GraphDatabase

            self._driver = GraphDatabase.driver(self._url, auth=(self._user, self._password))
        return self._driver

    async def ingest_chunks(self, chunks: Sequence[ChunkRecord]) -> int:
        def _run() -> int:
            driver = self._ensure_driver()
            count = 0
            with driver.session() as session:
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
                    session.run(
                        """
                        MERGE (c:Chunk {node_id: $node_id, tenant_id: $tenant_id})
                        SET c.text = $text, c.source = $source, c.owner_id = $owner_id, c.acl = $acl
                        WITH c
                        UNWIND $entities AS ent_name
                        MERGE (e:Entity {key: $tenant_id + '::' + toLower(ent_name), tenant_id: $tenant_id})
                        SET e.label = ent_name
                        MERGE (c)-[:MENTIONS]->(e)
                        """,
                        node_id=chunk.node_id,
                        tenant_id=tenant_id,
                        text=chunk.text,
                        source=source,
                        owner_id=owner,
                        acl=acl,
                        entities=entities,
                    )
                    count += 1
            return count

        return await asyncio.to_thread(_run)

    async def query(
        self,
        query_text: str,
        *,
        tenant_id: str,
        acl_principals: Sequence[str],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        terms = lexical_terms(query_text)
        if not terms:
            return []
        effective = list(dict.fromkeys([tenant_id, *acl_principals]))

        def _run() -> list[RetrievedChunk]:
            driver = self._ensure_driver()
            with driver.session() as session:
                result = session.run(
                    """
                    MATCH (c:Chunk {tenant_id: $tenant_id})-[:MENTIONS]->(e:Entity {tenant_id: $tenant_id})
                    WHERE any(p IN c.acl WHERE p IN $principals)
                      AND any(t IN $terms WHERE toLower(e.label) CONTAINS t)
                    RETURN c.node_id AS id, c.text AS text, c.source AS source, count(e) AS score
                    ORDER BY score DESC LIMIT $limit
                    """,
                    tenant_id=tenant_id,
                    principals=effective,
                    terms=terms,
                    limit=top_k,
                )
                return [
                    RetrievedChunk(
                        node_id=str(rec["id"]),
                        text=str(rec["text"]),
                        score=float(rec["score"]),
                        source=str(rec["source"]),
                        doc_id=str(rec["id"]),
                        metadata={"tenant_id": tenant_id, "via": "kg_neo4j"},
                    )
                    for rec in result
                ]

        return await asyncio.to_thread(_run)

    async def delete_by_source(self, *, tenant_id: str, source_key: str) -> int:
        def _run() -> int:
            driver = self._ensure_driver()
            with driver.session() as session:
                res = session.run(
                    "MATCH (c:Chunk {tenant_id: $t, source: $s}) DETACH DELETE c RETURN count(c) AS n",
                    t=tenant_id,
                    s=source_key,
                )
                rec = res.single()
                return int(rec["n"]) if rec else 0

        return await asyncio.to_thread(_run)

    async def delete_by_tenant(self, tenant_id: str, *, owner_id: str | None = None) -> int:
        def _run() -> int:
            driver = self._ensure_driver()
            with driver.session() as session:
                if owner_id:
                    res = session.run(
                        "MATCH (c:Chunk {tenant_id: $t, owner_id: $o}) DETACH DELETE c RETURN count(c) AS n",
                        t=tenant_id,
                        o=owner_id,
                    )
                else:
                    res = session.run(
                        "MATCH (n {tenant_id: $t}) DETACH DELETE n RETURN count(n) AS n",
                        t=tenant_id,
                    )
                rec = res.single()
                return int(rec["n"]) if rec else 0

        return await asyncio.to_thread(_run)

    async def aclose(self) -> None:
        if self._driver is not None:
            await asyncio.to_thread(self._driver.close)
            self._driver = None
