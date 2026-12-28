"""Knowledge Graph Store and Entity-Relation Extractor supporting Neo4j and NetworkX."""

import hashlib
import json
import logging
import re
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
from llama_index.core.schema import NodeWithScore, TextNode
from redis.exceptions import RedisError

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.lexical import lexical_terms
from src.agentic.core.redis import get_redis_client

logger = logging.getLogger(__name__)


@dataclass
class EntityRelationTriple:
    """Represents a Knowledge Graph triple: Subject -> Predicate -> Object."""

    subject: str
    predicate: str
    object_: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_text(self) -> str:
        return f"{self.subject} --[{self.predicate}]--> {self.object_}"


def _security_node_props(security: Mapping[str, object]) -> dict[str, object]:
    """Extract normalized ACL properties persisted on Neo4j Entity nodes."""
    raw_acl = security.get("acl")
    if isinstance(raw_acl, (list, tuple, set)):
        acl: list[str] | None = [str(item) for item in raw_acl if str(item).strip()]
    elif raw_acl is not None and str(raw_acl).strip():
        acl = [str(raw_acl)]
    else:
        acl = None

    raw_roles = security.get("allowed_roles")
    if isinstance(raw_roles, (list, tuple, set)):
        allowed_roles: list[str] | None = sorted(
            {str(item) for item in raw_roles if str(item).strip()}
        )
    elif raw_roles is not None and str(raw_roles).strip():
        allowed_roles = [str(raw_roles)]
    else:
        allowed_roles = None

    raw_department = security.get("department")
    department = (
        str(raw_department).strip().lower() if raw_department is not None else ""
    ) or None
    return {
        "acl": acl,
        "department": department,
        "allowed_roles": allowed_roles,
    }


def _normalized_security(security: Mapping[str, object]) -> dict[str, object]:
    """Return security metadata normalized identically for both KG backends."""
    normalized = dict(security)
    props = _security_node_props(security)
    for key in ("acl", "department", "allowed_roles"):
        if key in security and props[key] is not None:
            normalized[key] = props[key]
    return normalized


def _filter_roles(filters: Mapping[str, object] | None) -> list[str]:
    """Read ``user_roles`` with legacy ``roles`` fallback, matching Cypher params."""
    if not filters:
        return []
    role_source = filters.get("user_roles")
    if role_source is None:
        role_source = filters.get("roles")
    if isinstance(role_source, (str, bytes)):
        role_source = [role_source]
    if not isinstance(role_source, (list, tuple, set, frozenset)):
        return []
    return [str(role).strip() for role in role_source if str(role).strip()]


def _filter_department(filters: Mapping[str, object] | None) -> str | None:
    """Normalize the department filter so Neo4j/NetworkX compare lowercase values."""
    if not filters:
        return None
    value = str(filters.get("department") or "").strip().lower()
    return value or None


def _filter_acl_principals(filters: Mapping[str, object] | None) -> list[str]:
    """Read ACL principals as a list so both backends evaluate the same values."""
    if not filters:
        return []
    source = filters.get("acl_principals") or ()
    if isinstance(source, (str, bytes)):
        source = [source]
    if not isinstance(source, (list, tuple, set, frozenset)):
        return []
    return [str(principal) for principal in source if str(principal).strip()]


class KnowledgeGraphStore:
    """Enterprise Knowledge Graph Store combining Neo4j with resilient in-memory NetworkX Graph."""

    def __init__(
        self,
        persist_path: Path | None = None,
        *,
        redis_client: Any | None = None,
    ) -> None:
        self.settings = get_settings()
        self.persist_path = persist_path or (
            self.settings.data_dir / "index" / "kg_graph.json"
        )
        self._lock = threading.RLock()
        self.graph = nx.DiGraph()
        # Query terms are whitespace-delimited (>= 3 chars). A trigram posting
        # list keeps ``query_graph`` off the O(N) full-graph scan without
        # changing substring-match semantics. It is rebuilt lazily after any
        # graph mutation.
        self._name_trigrams: dict[str, set[str]] | None = None
        self._name_index_node_count = -1
        self._neo4j_driver: Any = None
        self._redis = self._init_redis(redis_client)
        self._last_remote_snapshot: str | None = None
        digest = hashlib.sha256(str(self.persist_path.resolve()).encode()).hexdigest()[:16]
        self._redis_key = f"agentic:rag:kg:v1:{digest}"
        self._redis_version_key = f"{self._redis_key}:version"
        self._remote_version: int | None = None
        self._init_neo4j()
        self._load_graph()

    def _init_redis(self, injected: Any | None) -> Any | None:
        """Use an injected client, or state Redis, instead of pod-local disk."""
        if injected is not None:
            return injected
        backend = self.settings.rag_kg_persist_backend
        if backend == "local":
            return None
        # Durable KG state belongs on state Redis. Without an explicit state
        # URL (local development and hermetic unit tests) stay on local disk.
        state_url = self.settings.redis_state_url
        if not state_url:
            if is_strict_env(self.settings):
                raise RuntimeError(
                    "RAG knowledge graph persistence requires state Redis in strict environments."
                )
            return None
        client = get_redis_client(state_url)
        if client is None:
            if is_strict_env(self.settings):
                raise RuntimeError(
                    "RAG knowledge graph persistence requires state Redis in strict environments."
                )
            return None
        try:
            client.ping()
            return client
        except (OSError, RedisError, RuntimeError) as exc:
            if is_strict_env(self.settings):
                raise RuntimeError(
                    f"RAG knowledge graph state Redis is unavailable: {exc}"
                ) from exc
            logger.warning("Knowledge graph Redis unavailable; using local persistence: %s", exc)
            return None

    def _load_graph(self) -> None:
        """Load the graph from Redis, falling back to the legacy local file."""
        if self._redis is not None:
            try:
                raw = self._redis.get(self._redis_key)
                raw_version = self._redis.get(self._redis_version_key)
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                if raw:
                    self.graph.clear()
                    self._decode_into_graph(json.loads(raw))
                    self._last_remote_snapshot = str(raw)
                    self._remote_version = int(raw_version or 0)
                    return
            except (OSError, RedisError, ValueError, TypeError, KeyError, AttributeError) as exc:
                if is_strict_env(self.settings):
                    raise RuntimeError(
                        f"Failed to load knowledge graph from state Redis: {exc}"
                    ) from exc
                logger.warning("Could not load knowledge graph from Redis: %s", exc)
        self._load_local_graph()
        if self._redis is not None and self.graph.number_of_nodes() > 0:
            # Migrate an existing pod-local graph into shared state on first use.
            self.persist()

    def _decode_into_graph(self, data: dict[str, Any]) -> None:
        self._name_trigrams = None
        for node_data in data.get("nodes", []):
            self.graph.add_node(node_data["id"], **node_data.get("attrs", {}))
        for edge in data.get("edges", []):
            attrs = dict(edge.get("attrs") or {})
            attrs.setdefault("relation", edge.get("relation", "related_to"))
            self.graph.add_edge(edge["u"], edge["v"], **attrs)
        logger.info(
            "Loaded %s nodes and %s edges into Knowledge Graph.",
            self.graph.number_of_nodes(),
            self.graph.number_of_edges(),
        )

    def _init_neo4j(self) -> None:
        """Attempts connection to Neo4j database."""
        try:
            import neo4j

            driver = neo4j.GraphDatabase.driver(
                self.settings.neo4j_url,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
            )
            driver.verify_connectivity()
            self._neo4j_driver = driver
            logger.info(f"Connected to Neo4j Knowledge Graph at {self.settings.neo4j_url}")
        except Exception as e:
            logger.debug(f"Neo4j not reachable ({e}). Operating in resilient NetworkX graph mode.")
            self._neo4j_driver = None

    def _load_local_graph(self) -> None:
        """Loads serialized graph from disk if available (legacy/migration path)."""
        with self._lock:
            if self.persist_path.exists():
                try:
                    with open(self.persist_path, encoding="utf-8") as f:
                        data = json.load(f)
                    self.graph.clear()
                    self._decode_into_graph(data)
                except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
                    logger.warning(f"Could not load graph from {self.persist_path}: {e}")

    def _serialize(self) -> str:
        nodes = [{"id": n, "attrs": dict(self.graph.nodes[n])} for n in self.graph.nodes()]
        edges = [
            {"u": u, "v": v, "attrs": dict(self.graph.edges[u, v])}
            for u, v in self.graph.edges()
        ]
        return json.dumps(
            {"nodes": nodes, "edges": edges}, ensure_ascii=False, sort_keys=True
        )

    def refresh_from_store(self) -> None:
        """Reload graph state from Redis so multi-pod updates are visible."""
        if self._redis is None:
            return
        with self._lock:
            try:
                raw_version = self._redis.get(self._redis_version_key)
                version_text = raw_version.decode("utf-8") if isinstance(raw_version, bytes) else raw_version
                if (
                    version_text is not None
                    and self._remote_version is not None
                    and int(version_text) == self._remote_version
                ):
                    return
                raw = self._redis.get(self._redis_key)
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                if raw:
                    self.graph.clear()
                    self._decode_into_graph(json.loads(raw))
                    self._last_remote_snapshot = str(raw)
                    self._remote_version = int(version_text or 0)
                else:
                    self.graph.clear()
                    self._last_remote_snapshot = None
                    self._remote_version = None
            except (OSError, RedisError, ValueError, TypeError, KeyError, AttributeError) as exc:
                logger.debug("KG refresh from Redis failed: %s", exc)

    def persist(self) -> None:
        """Persist the complete local graph without resurrecting deleted nodes."""
        with self._lock:
            serialized = self._serialize()
            if self._redis is not None:
                try:
                    # Optimistic compare-and-set prevents a stale replica from
                    # overwriting a newer remote snapshot. Crucially, there is
                    # no remote merge here: local deletions remain deletions.
                    pipeline_factory = getattr(self._redis, "pipeline", None)
                    if callable(pipeline_factory):
                        pipe = pipeline_factory()
                        try:
                            pipe.watch(self._redis_key)
                            existing = pipe.get(self._redis_key)
                            if isinstance(existing, bytes):
                                existing = existing.decode("utf-8")
                            if (
                                self._last_remote_snapshot is not None
                                and str(existing or "") != self._last_remote_snapshot
                            ):
                                raise RuntimeError(
                                    "Concurrent knowledge graph update detected; refresh and retry"
                                )
                            pipe.multi()
                            pipe.set(self._redis_key, serialized)
                            pipe.incr(self._redis_version_key)
                            results = pipe.execute()
                            if results and isinstance(results[-1], int):
                                self._remote_version = int(results[-1])
                        finally:
                            close = getattr(pipe, "reset", None)
                            if callable(close):
                                close()
                    else:
                        existing = self._redis.get(self._redis_key)
                        if isinstance(existing, bytes):
                            existing = existing.decode("utf-8")
                        if (
                            self._last_remote_snapshot is not None
                            and str(existing or "") != self._last_remote_snapshot
                        ):
                            raise RuntimeError(
                                "Concurrent knowledge graph update detected; refresh and retry"
                            )
                        self._redis.set(self._redis_key, serialized)
                        incr = getattr(self._redis, "incr", None)
                        if callable(incr):
                            self._remote_version = int(incr(self._redis_version_key))
                    self._last_remote_snapshot = serialized
                    return
                except (OSError, RedisError, TypeError, ValueError) as e:
                    if is_strict_env(self.settings):
                        raise RuntimeError(
                            f"Failed to persist knowledge graph to state Redis: {e}"
                        ) from e
                    logger.warning(
                        "Failed to persist Knowledge Graph to Redis; using local disk: %s", e
                    )
            try:
                self.persist_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = self.persist_path.with_suffix(".tmp")
                tmp_path.write_text(self._serialize(), encoding="utf-8")
                tmp_path.replace(self.persist_path)
            except (OSError, TypeError, ValueError) as e:
                logger.warning(f"Failed to persist Knowledge Graph: {e}")

    def add_triple(
        self, subject: str, predicate: str, object_: str, metadata: dict[str, Any] | None = None
    ) -> None:
        """Adds an entity-relation-entity triple to both in-memory graph and Neo4j if available."""
        sub = subject.strip()
        obj = object_.strip()
        pred = predicate.strip().lower()

        if not sub or not obj:
            return

        security = _normalized_security(dict(metadata or {}))
        tenant_id = str(security.get("tenant_id") or "")
        sub_key = f"{tenant_id}::{sub}" if tenant_id else sub
        obj_key = f"{tenant_id}::{obj}" if tenant_id else obj
        # Tenant-qualified node ids prevent cross-organization edge merging.
        with self._lock:
            self._name_trigrams = None
            for node_key, name in ((sub_key, sub), (obj_key, obj)):
                existing = dict(self.graph.nodes.get(node_key, {}))
                sources = set(existing.get("sources") or [])
                if security.get("source"):
                    sources.add(str(security["source"]))
                self.graph.add_node(
                    node_key,
                    **{**existing, "type": "Entity", "name": name, **security,
                       "sources": sorted(sources)},
                )
            edge_attrs = dict(self.graph.get_edge_data(sub_key, obj_key) or {})
            edge_sources = set(edge_attrs.get("sources") or [])
            if security.get("source"):
                edge_sources.add(str(security["source"]))
            self.graph.add_edge(
                sub_key,
                obj_key,
                **{**edge_attrs, "relation": pred, **security, "sources": sorted(edge_sources)},
            )

        # 2. Update Neo4j if active
        if self._neo4j_driver is not None:
            try:
                security_props = _security_node_props(security)
                with self._neo4j_driver.session() as session:
                    session.run(
                        """
                        MERGE (s:Entity {name: $sub, tenant_id: $tenant_id})
                        SET s.acl = coalesce($acl, s.acl),
                            s.department = coalesce($department, s.department),
                            s.allowed_roles = coalesce($allowed_roles, s.allowed_roles)
                        MERGE (o:Entity {name: $obj, tenant_id: $tenant_id})
                        SET o.acl = coalesce($acl, o.acl),
                            o.department = coalesce($department, o.department),
                            o.allowed_roles = coalesce($allowed_roles, o.allowed_roles)
                        MERGE (s)-[r:RELATION {type: $pred, tenant_id: $tenant_id}]->(o)
                        SET r.source = $source
                        """,
                        sub=sub,
                        obj=obj,
                        pred=pred,
                        tenant_id=tenant_id,
                        source=str(security.get("source") or ""),
                        acl=security_props["acl"],
                        department=security_props["department"],
                        allowed_roles=security_props["allowed_roles"],
                    )
            except Exception as e:
                logger.debug(f"Neo4j write exception: {e}")

    def add_triples_batch(self, triples: list[EntityRelationTriple], batch_size: int = 100) -> None:
        """Batch-inserts entity-relation triples into in-memory NetworkX and Neo4j via UNWIND."""
        if not triples:
            return

        batch_rows: list[dict[str, Any]] = []
        with self._lock:
            self._name_trigrams = None
            for t in triples:
                sub = t.subject.strip()
                obj = t.object_.strip()
                pred = t.predicate.strip().lower()
                if not sub or not obj:
                    continue
                security = _normalized_security(dict(t.metadata))
                tenant_id = str(security.get("tenant_id") or "")
                sub_key = f"{tenant_id}::{sub}" if tenant_id else sub
                obj_key = f"{tenant_id}::{obj}" if tenant_id else obj
                for node_key, name in ((sub_key, sub), (obj_key, obj)):
                    existing = dict(self.graph.nodes.get(node_key, {}))
                    sources = set(existing.get("sources") or [])
                    if security.get("source"):
                        sources.add(str(security["source"]))
                    self.graph.add_node(
                        node_key,
                        **{**existing, "type": "Entity", "name": name, **security,
                           "sources": sorted(sources)},
                    )
                edge_attrs = dict(self.graph.get_edge_data(sub_key, obj_key) or {})
                edge_sources = set(edge_attrs.get("sources") or [])
                if security.get("source"):
                    edge_sources.add(str(security["source"]))
                self.graph.add_edge(
                    sub_key,
                    obj_key,
                    **{**edge_attrs, "relation": pred, **security, "sources": sorted(edge_sources)},
                )
                security_props = _security_node_props(security)
                batch_rows.append(
                    {
                        "sub": sub,
                        "obj": obj,
                        "pred": pred,
                        "tenant_id": tenant_id,
                        "source": str(security.get("source") or ""),
                        "acl": security_props["acl"],
                        "department": security_props["department"],
                        "allowed_roles": security_props["allowed_roles"],
                    }
                )

        if self._neo4j_driver is not None and batch_rows:
            try:
                with self._neo4j_driver.session() as session:
                    for i in range(0, len(batch_rows), batch_size):
                        chunk = batch_rows[i : i + batch_size]
                        session.run(
                            """
                            UNWIND $batch AS row
                            MERGE (s:Entity {name: row.sub, tenant_id: row.tenant_id})
                            SET s.acl = coalesce(row.acl, s.acl),
                                s.department = coalesce(row.department, s.department),
                                s.allowed_roles = coalesce(row.allowed_roles, s.allowed_roles)
                            MERGE (o:Entity {name: row.obj, tenant_id: row.tenant_id})
                            SET o.acl = coalesce(row.acl, o.acl),
                                o.department = coalesce(row.department, o.department),
                                o.allowed_roles = coalesce(row.allowed_roles, o.allowed_roles)
                            MERGE (s)-[r:RELATION {type: row.pred, tenant_id: row.tenant_id}]->(o)
                            SET r.source = row.source
                            """,
                            batch=chunk,
                        )
            except Exception as e:
                logger.debug(f"Neo4j batch write exception: {e}")

    def extract_triples_from_text(self, text: str) -> list[EntityRelationTriple]:
        """Heuristic rule-based extractor for enterprise entity relations."""
        triples: list[EntityRelationTriple] = []
        lines = text.split("\n")

        # Patterns for policy/rules: X yêu cầu Y, X requires Y, X quy định Y
        rule_patterns = [
            re.compile(
                r"([^.,;\n]+)\s+(yêu cầu|requires|phải có|bắt buộc)\s+([^.,;\n]+)", re.IGNORECASE
            ),
            re.compile(
                r"([^.,;\n]+)\s+(áp dụng cho|applies to|dành cho)\s+([^.,;\n]+)", re.IGNORECASE
            ),
            re.compile(
                r"([^.,;\n]+)\s+(thuộc về|belongs to|là một phần của)\s+([^.,;\n]+)", re.IGNORECASE
            ),
            re.compile(
                r"([^.,;\n]+)\s+(có quyền|has permission|được phép)\s+([^.,;\n]+)", re.IGNORECASE
            ),
        ]

        for line in lines:
            line = line.strip()
            if not line or len(line) < 10:
                continue

            for pattern in rule_patterns:
                match = pattern.search(line)
                if match:
                    s, p, o = match.group(1).strip(), match.group(2).strip(), match.group(3).strip()
                    if 2 < len(s) < 50 and 2 < len(o) < 50:
                        triples.append(EntityRelationTriple(subject=s, predicate=p, object_=o))

        return triples

    def index_text(
        self,
        text: str,
        source_doc: str = "document",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Extracts and adds triples from text to the Knowledge Graph using batch insertion."""
        triples = self.extract_triples_from_text(text)
        for t in triples:
            t.metadata["source"] = source_doc
            t.metadata.update(metadata or {})
        self.add_triples_batch(triples)
        if triples:
            self.persist()
        return len(triples)

    async def aindex_text(
        self,
        text: str,
        source_doc: str = "document",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Asynchronously extracts and adds triples to Knowledge Graph without blocking loop."""
        import asyncio

        return await asyncio.to_thread(self.index_text, text, source_doc, metadata)

    async def aquery_graph(
        self, query: str, top_k: int = 5, filters: dict[str, Any] | None = None
    ) -> list[NodeWithScore]:
        """Asynchronously queries the Knowledge Graph."""
        import asyncio

        return await asyncio.to_thread(self.query_graph, query, top_k, filters)

    @staticmethod
    def _permitted(attrs: dict[str, Any], filters: dict[str, Any]) -> bool:
        """Mirror the Neo4j Cypher predicate for identical filter semantics.

        Authorization scope is assembled fail-closed by ``rag/tools.py``. Each
        key present in ``filters`` is applied with the same normalization on
        both backends: tenant/department are case-insensitive, ``user_roles``
        falls back to legacy ``roles``, and ``*`` grants role/department access.
        """
        if not filters:
            return True
        tenant_filter = str(filters.get("tenant_id") or "").strip().lower()
        if (
            tenant_filter
            and str(attrs.get("tenant_id") or "").strip().lower() != tenant_filter
        ):
            return False
        roles = _filter_roles(filters)
        if roles:
            allowed_roles = attrs.get("allowed_roles")
            if not isinstance(allowed_roles, (list, tuple, set)):
                return False
            allowed = {str(role) for role in allowed_roles}
            if "*" not in allowed and not set(roles).intersection(allowed):
                return False
        department_filter = _filter_department(filters)
        if department_filter is not None:
            department = str(attrs.get("department") or "").strip().lower()
            if department not in {"*", department_filter}:
                return False
        principals = _filter_acl_principals(filters)
        if principals:
            acl = attrs.get("acl")
            if not isinstance(acl, (list, tuple, set)):
                return False
            if not set(principals).intersection(map(str, acl)):
                return False
        return True

    def _trigram_index(self) -> dict[str, set[str]]:
        """Return the lazily built trigram -> node-id posting list."""
        node_count = self.graph.number_of_nodes()
        if (
            self._name_trigrams is not None
            and self._name_index_node_count == node_count
        ):
            return self._name_trigrams
        index: dict[str, set[str]] = {}
        for node, attrs in self.graph.nodes(data=True):
            name = str(attrs.get("name") or node).lower()
            for trigram in {name[i : i + 3] for i in range(max(0, len(name) - 2))}:
                index.setdefault(trigram, set()).add(node)
        self._name_trigrams = index
        self._name_index_node_count = node_count
        return index

    def _candidate_nodes(self, query_terms: list[str]) -> set[str]:
        """Return the union of trigram postings for each query term.

        Neo4j matches any query term (``any(term CONTAINS)``) and ranks by how
        many terms matched. NetworkX must mirror that union semantics: an
        intersection required every question word to appear inside one entity
        name, so multi-word questions silently returned no graph context.
        """
        if not query_terms:
            return set()
        index = self._trigram_index()
        candidates: set[str] = set()
        for term in query_terms:
            if len(term) < 3:
                candidates.update(self.graph.nodes)
                continue
            term_candidates: set[str] = set()
            for trigram in {term[i : i + 3] for i in range(len(term) - 2)}:
                hits = index.get(trigram)
                if not hits:
                    term_candidates.clear()
                    break
                if term_candidates:
                    term_candidates.intersection_update(hits)
                else:
                    term_candidates = set(hits)
            candidates.update(term_candidates)
        return candidates

    def _query_neo4j(
        self, query_terms: list[str], top_k: int, filters: dict[str, Any] | None
    ) -> list[NodeWithScore] | None:
        """Query Neo4j when active; returns None if Neo4j is unavailable."""
        if self._neo4j_driver is None or not query_terms:
            return None
        tenant_filter = (
            str(filters.get("tenant_id") or "").strip().lower() or None
            if filters
            else None
        )
        roles_filter = _filter_roles(filters)
        department_filter = _filter_department(filters)
        acl_filter = _filter_acl_principals(filters)
        try:
            with self._neo4j_driver.session() as session:
                records = session.run(
                    """
                    MATCH (n:Entity)
                    WHERE ($tenant_id IS NULL OR toLower(coalesce(n.tenant_id, '')) = $tenant_id)
                      AND (size($roles) = 0 OR '*' IN coalesce(n.allowed_roles, []) OR any(r IN $roles WHERE r IN coalesce(n.allowed_roles, [])))
                      AND ($department IS NULL OR coalesce(n.department, '') IN ['*', $department])
                      AND (size($acl_principals) = 0 OR any(p IN $acl_principals WHERE p IN coalesce(n.acl, [])))
                      AND any(term IN $terms WHERE toLower(coalesce(n.name, '')) CONTAINS term)
                    OPTIONAL MATCH (n)-[r_out:RELATION]->(t:Entity)
                    WHERE ($tenant_id IS NULL OR toLower(coalesce(r_out.tenant_id, '')) = $tenant_id)
                    OPTIONAL MATCH (s:Entity)-[r_in:RELATION]->(n)
                    WHERE ($tenant_id IS NULL OR toLower(coalesce(r_in.tenant_id, '')) = $tenant_id)
                    RETURN n.name AS name,
                           n.tenant_id AS tenant_id,
                           n.allowed_roles AS allowed_roles,
                           n.department AS department,
                           n.acl AS acl,
                           collect(DISTINCT {rel: coalesce(r_out.type, 'related_to'), target: t.name})[0..5] AS out_rels,
                           collect(DISTINCT {rel: coalesce(r_in.type, 'related_to'), source: s.name})[0..5] AS in_rels
                    LIMIT $limit
                    """,
                    terms=query_terms,
                    tenant_id=tenant_filter,
                    roles=roles_filter,
                    department=department_filter,
                    acl_principals=acl_filter,
                    limit=top_k,
                )
                results: list[NodeWithScore] = []
                for rec in records:
                    display_name = str(rec.get("name") or "")
                    if not display_name:
                        continue
                    rec_tenant = str(rec.get("tenant_id") or "")
                    rec_roles = rec.get("allowed_roles")
                    rec_department = rec.get("department")
                    rec_acl = rec.get("acl")
                    rel_descriptions: list[str] = []
                    for item in rec.get("out_rels") or []:
                        if isinstance(item, dict) and item.get("target"):
                            rel_descriptions.append(
                                f"• {display_name} -> [{item.get('rel', 'related_to')}] -> {item['target']}"
                            )
                    for item in rec.get("in_rels") or []:
                        if isinstance(item, dict) and item.get("source"):
                            rel_descriptions.append(
                                f"• {item['source']} -> [{item.get('rel', 'related_to')}] -> {display_name}"
                            )
                    if not rel_descriptions:
                        continue
                    node_lower = display_name.lower()
                    score = float(sum(1.0 for term in query_terms if term in node_lower))
                    if score <= 0:
                        score = 1.0
                    node_meta: dict[str, object] = {
                        "name": display_name,
                        "tenant_id": rec_tenant,
                        "type": "knowledge_graph",
                        "entity": display_name,
                    }
                    if rec_roles is not None:
                        node_meta["allowed_roles"] = list(rec_roles)
                    if rec_department is not None:
                        node_meta["department"] = str(rec_department)
                    if rec_acl is not None:
                        node_meta["acl"] = list(rec_acl)
                    results.append(
                        NodeWithScore(
                            node=TextNode(
                                text=f"Knowledge Graph Entity [{display_name}]:\n" + "\n".join(rel_descriptions),
                                metadata=node_meta,
                            ),
                            score=score,
                        )
                    )
                results.sort(key=lambda item: float(item.score or 0.0), reverse=True)
                return results[:top_k]
        except Exception as exc:
            logger.warning("Neo4j query_graph failed; falling back to local graph: %s", exc)
            return None

    def query_graph(
        self, query: str, top_k: int = 5, filters: dict[str, Any] | None = None
    ) -> list[NodeWithScore]:
        """Queries the graph for entities matching the query and returns connected knowledge subgraphs."""
        query_terms = lexical_terms(query)
        neo4j_results = self._query_neo4j(query_terms, top_k, filters)
        if neo4j_results is not None:
            return neo4j_results
        matched_nodes: list[tuple[str, float]] = []
        results: list[NodeWithScore] = []

        with self._lock:
            for node in self._candidate_nodes(query_terms):
                attrs = dict(self.graph.nodes[node])
                if filters and not self._permitted(attrs, filters):
                    continue
                node_lower = str(attrs.get("name") or node).lower()
                score = sum(1.0 for term in query_terms if term in node_lower)
                if score > 0:
                    matched_nodes.append((node, score))

            matched_nodes.sort(key=lambda x: x[1], reverse=True)

            for node_id, match_score in matched_nodes[:top_k]:
                node_attrs = dict(self.graph.nodes[node_id])
                display_name = str(node_attrs.get("name") or node_id)
                # Collect 1-hop subgraph relationships
                out_edges = list(self.graph.out_edges(node_id, data=True))
                in_edges = list(self.graph.in_edges(node_id, data=True))

                rel_descriptions: list[str] = []
                for _, target, data in out_edges[:5]:
                    if filters and not self._permitted(dict(data), filters):
                        continue
                    target_name = str(self.graph.nodes[target].get("name") or target)
                    rel_descriptions.append(
                        f"• {display_name} -> [{data.get('relation', 'related_to')}] -> {target_name}"
                    )
                for source, _, data in in_edges[:5]:
                    if filters and not self._permitted(dict(data), filters):
                        continue
                    source_name = str(self.graph.nodes[source].get("name") or source)
                    rel_descriptions.append(
                        f"• {source_name} -> [{data.get('relation', 'related_to')}] -> {display_name}"
                    )

                if rel_descriptions:
                    graph_text = (
                        f"Knowledge Graph Entity [{display_name}]:\n"
                        + "\n".join(rel_descriptions)
                    )
                    results.append(
                        NodeWithScore(
                            node=TextNode(
                                text=graph_text,
                                metadata={
                                    **node_attrs,
                                    "type": "knowledge_graph",
                                    "entity": display_name,
                                },
                            ),
                            score=match_score,
                        )
                    )

        return results

    def delete_source(self, source_key: str, *, tenant_id: str | None = None) -> int:
        """Delete graph nodes attributed to one exact document source path."""
        source = str(source_key)
        norm_source = Path(source).as_posix()
        normalized_tenant = str(tenant_id or "").strip().lower() or None

        def _matches(value: str) -> bool:
            return value == source or Path(value).as_posix() == norm_source

        with self._lock:
            self._name_trigrams = None
            removed_sources: set[str] = set()
            removed_edges = 0
            for left, right, attrs in list(self.graph.edges(data=True)):
                attrs_tenant = str(attrs.get("tenant_id") or "").strip().lower()
                sources = {str(value) for value in (attrs.get("sources") or [])}
                if normalized_tenant is not None and attrs_tenant != normalized_tenant:
                    continue
                matching = {value for value in sources if _matches(value)}
                if matching:
                    removed_sources.update(matching)
                    remaining = sorted(sources - matching)
                    if remaining:
                        self.graph.edges[left, right]["sources"] = remaining
                    else:
                        self.graph.remove_edge(left, right)
                    removed_edges += 1
            doomed = []
            for node, attrs in self.graph.nodes(data=True):
                attrs_tenant = str(attrs.get("tenant_id") or "").strip().lower()
                sources = {str(value) for value in (attrs.get("sources") or [])}
                if normalized_tenant is not None and attrs_tenant != normalized_tenant:
                    continue
                matching = {value for value in sources if _matches(value)}
                if matching:
                    removed_sources.update(matching)
                    remaining = sorted(sources - matching)
                    if remaining:
                        self.graph.nodes[node]["sources"] = remaining
                    elif self.graph.degree(node) == 0:
                        doomed.append(node)
            self.graph.remove_nodes_from(doomed)
            if self._neo4j_driver is not None:
                with self._neo4j_driver.session() as session:
                    session.run(
                        "MATCH ()-[r:RELATION]->() "
                        "WHERE r.source IN $sources AND "
                        "($tenant_id IS NULL OR r.tenant_id = $tenant_id) DELETE r",
                        sources=sorted(removed_sources or {source}),
                        tenant_id=normalized_tenant,
                    )
            self.persist()
            return removed_edges + len(doomed)

    def delete_tenant(self, tenant_id: str) -> int:
        """Delete all local and Neo4j graph data for one tenant."""
        with self._lock:
            self._name_trigrams = None
            doomed = [
                node
                for node, attrs in self.graph.nodes(data=True)
                if str(attrs.get("tenant_id") or "") == tenant_id
            ]
            self.graph.remove_nodes_from(doomed)
            if self._neo4j_driver is not None:
                with self._neo4j_driver.session() as session:
                    session.run(
                        "MATCH (n:Entity {tenant_id: $tenant_id}) DETACH DELETE n",
                        tenant_id=tenant_id,
                    )
            self.persist()
            return len(doomed)

    def count_tenant(self, tenant_id: str) -> int:
        """Count local tenant nodes for an RTBF dry run."""
        with self._lock:
            return sum(
                1
                for _, attrs in self.graph.nodes(data=True)
                if str(attrs.get("tenant_id") or "") == tenant_id
            )


_kg_instance: KnowledgeGraphStore | None = None


def get_knowledge_graph_store() -> KnowledgeGraphStore:
    """Singleton getter for KnowledgeGraphStore."""
    global _kg_instance
    if _kg_instance is None:
        _kg_instance = KnowledgeGraphStore()
    return _kg_instance
