"""Hybrid Retriever combining BM25, dense embeddings, and auto-merging."""
import asyncio
import logging
import re
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)

from src.agentic.core.config import get_settings
from src.agentic.core.qdrant import (
    aclose_qdrant_clients as aclose_qdrant_clients,
)
from src.agentic.core.qdrant import (
    close_qdrant_clients as close_qdrant_clients,
)
from src.agentic.core.qdrant import (
    get_async_qdrant_client,
    get_qdrant_client,
)
from src.agentic.rag.docstore import load_docstore_entries
from src.agentic.rag.embedding import configure_embedding_model, invalidate_embedding_provider_cache
from src.agentic.rag.ingestion import load_documents_from_dir
from src.agentic.rag.metrics import (
    RAG_BM25_TRUNCATIONS_TOTAL,
    RAG_DENSE_RETRIEVAL_ERRORS_TOTAL,
    RAG_RETRIEVAL_DEGRADED_TOTAL,
)

logger = logging.getLogger(__name__)


class RetrievalResult(list[NodeWithScore]):
    """A list of nodes that also carries a fail-closed degradation signal.
    It remains a plain ``list`` subclass so all existing callers behave
    identically, while callers that care about quality can check
    ``result.degraded`` instead of mistaking an empty/fallback result for a
    healthy one.
    """

    def __init__(
        self,
        nodes: list[NodeWithScore] | None = None,
        *,
        degraded: bool = False,
        degraded_reasons: list[str] | None = None,
    ) -> None:
        super().__init__(nodes or [])
        self.degraded = degraded
        self.degraded_reasons: list[str] = degraded_reasons or []


class HybridRetriever:
    """Performs hybrid retrieval (keyword + dense embedding) with Reciprocal Rank Fusion."""

    def __init__(self, index_dir: Path | None = None) -> None:
        self.settings = get_settings()
        self.index_dir = index_dir or (self.settings.data_dir / "index")
        self.raw_dir = self.settings.data_dir / "raw"
        self._index: Any = None
        self._docstore: Any = None
        self._storage_context: StorageContext | None = None
        self._invalidate_lock = threading.Lock()
        self._hierarchy_cache: tuple[int, int, float, bool] | None = None
        self._bm25_lock = threading.Lock()
        self._bm25_cache_key: tuple[int, int] | None = None
        self._degraded_reasons: list[str] = []
        self._load_storage()

    @property
    def degraded(self) -> bool:
        """True when any retrieval backend failed to load or respond."""
        return bool(self._degraded_reasons)
    def _mark_degraded(self, reason: str, *, metric: Any = None) -> None:
        """Record a degradation signal (never a silent fallback)."""
        if reason not in self._degraded_reasons:
            self._degraded_reasons.append(reason)
        if metric is not None:
            metric.inc()

    def _load_storage(self) -> None:
        """Attempts to load persisted index from Qdrant vector store or disk.

        Embedding configuration is delegated to the shared, fail-closed resolver;
        a required-but-unreachable embedding service raises RuntimeError here.
        """
        configure_embedding_model()

        # 1. Try Qdrant if enabled
        qdrant_store = get_qdrant_vector_store()
        if qdrant_store is not None:
            try:
                from llama_index.core import VectorStoreIndex

                if self.index_dir.exists() and (self.index_dir / "docstore.json").exists():
                    storage_context = StorageContext.from_defaults(
                        vector_store=qdrant_store,
                        persist_dir=str(self.index_dir),
                    )
                else:
                    storage_context = StorageContext.from_defaults(vector_store=qdrant_store)

                self._storage_context = storage_context
                self._index = VectorStoreIndex.from_vector_store(
                    qdrant_store, storage_context=storage_context
                )
                self._docstore = storage_context.docstore
                logger.info(
                    "Successfully loaded VectorStoreIndex and StorageContext backed by Qdrant (HNSW mmap + Scalar Quantization)."
                )
                return
            except Exception as e:
                # ERROR (not debug/warning): a broken Qdrant load means the
                # service may serve stale local data without anyone noticing.
                logger.error(
                    "Could not load index from Qdrant (%s). Falling back to local storage; "
                    "results may be STALE.",
                    e,
                )
                self._mark_degraded(
                    "qdrant_load_failed",
                    metric=RAG_DENSE_RETRIEVAL_ERRORS_TOTAL.labels(reason="qdrant_load_failed"),
                )
        # 2. Local disk fallback
        if self.index_dir.exists() and (self.index_dir / "docstore.json").exists():
            try:
                storage_context = StorageContext.from_defaults(persist_dir=str(self.index_dir))
                self._storage_context = storage_context
                self._index = load_index_from_storage(storage_context)
                self._docstore = storage_context.docstore
                logger.info(
                    "Successfully loaded VectorStoreIndex and StorageContext from persist directory."
                )
            except Exception as e:
                logger.error("Could not load index from %s: %s", self.index_dir, e)
                self._mark_degraded(
                    "local_index_load_failed",
                    metric=RAG_DENSE_RETRIEVAL_ERRORS_TOTAL.labels(
                        reason="local_index_load_failed"
                    ),
                )
        elif qdrant_store is None:
            self._mark_degraded(
                "no_vector_store",
                metric=RAG_DENSE_RETRIEVAL_ERRORS_TOTAL.labels(reason="no_vector_store"),
            )

    def _get_bm25_corpus(
        self, tenant_id: str | None = None
    ) -> tuple[list[TextNode], list[list[str]], Any]:
        """Return a bounded BM25 corpus/index partitioned by ``tenant_id``."""
        lock = getattr(self, "_bm25_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._bm25_lock = lock
            self._bm25_cache: dict[
                str | None, tuple[tuple[int, int], list[TextNode], list[list[str]], Any]
            ] = {}
        cache_dict = getattr(self, "_bm25_cache", None)
        if cache_dict is None:
            cache_dict = {}
            self._bm25_cache = cache_dict

        norm_tenant = str(tenant_id).strip().lower() if tenant_id else None
        docstore = self._docstore
        # ``SimpleDocumentStore`` has no ``__len__``: an empty store is truthy,
        # so truthiness checks silently disabled every stateless fallback.
        has_docstore_entries = bool(getattr(docstore, "docs", None))
        doc_count = len(docstore.docs) if docstore is not None else -1
        cache_key = (id(docstore), doc_count)
        with lock:
            cached = cache_dict.get(norm_tenant)
            if cached is not None and cached[0] == cache_key:
                return cached[1], cached[2], cached[3]

            nodes: list[TextNode] = []
            max_nodes = int(getattr(self.settings, "rag_bm25_max_nodes", 10_000))
            truncated = False
            if has_docstore_entries:
                all_text_nodes: list[TextNode] = []
                leaf_nodes: list[TextNode] = []
                for candidate in docstore.docs.values():
                    if not isinstance(candidate, TextNode):
                        continue
                    metadata = getattr(candidate, "metadata", None) or {}
                    if norm_tenant is not None and str(metadata.get("tenant_id") or "").strip().lower() not in {
                        norm_tenant,
                        "public",
                        "",
                    }:
                        continue
                    if len(all_text_nodes) < max_nodes:
                        all_text_nodes.append(candidate)
                    else:
                        truncated = True
                    is_leaf = not (
                        metadata.get("chunk_type") == "parent"
                        or metadata.get("is_parent") is True
                        or getattr(candidate, "child_nodes", None)
                    )
                    if is_leaf and len(leaf_nodes) < max_nodes:
                        leaf_nodes.append(candidate)
                nodes = leaf_nodes if leaf_nodes else all_text_nodes
            elif getattr(self.settings, "enable_qdrant", False):
                try:
                    q_client = get_qdrant_client()
                    scroll_filter = None
                    if norm_tenant is not None:
                        from qdrant_client.models import FieldCondition, Filter, MatchValue

                        scroll_filter = Filter(
                            must=[
                                FieldCondition(
                                    key="tenant_id", match=MatchValue(value=norm_tenant)
                                )
                            ]
                        )
                    next_offset: Any = None
                    scan_cap = int(
                        getattr(self.settings, "rag_lexical_scan_max_points", 10_000)
                    )
                    scanned = 0
                    while True:
                        scroll_kwargs: dict[str, Any] = {
                            "collection_name": self.settings.qdrant_collection_name,
                            "scroll_filter": scroll_filter,
                            "limit": 500,
                            "with_payload": True,
                            "with_vectors": False,
                        }
                        if next_offset is not None:
                            scroll_kwargs["offset"] = next_offset
                        points, next_offset = q_client.scroll(**scroll_kwargs)
                        scanned += len(points)
                        for pt in points:
                            payload = dict(getattr(pt, "payload", None) or {})
                            text = str(payload.pop("text", "") or "")
                            if text:
                                nodes.append(TextNode(text=text, metadata=payload))
                                if len(nodes) >= max_nodes:
                                    truncated = next_offset is not None
                                    break
                        if not points or next_offset is None:
                            break
                        if len(nodes) >= max_nodes:
                            break
                        if scanned >= scan_cap:
                            logger.warning(
                                "Qdrant lexical fallback scan capped at %s points; "
                                "returning partial lexical candidates.",
                                scanned,
                            )
                            break
                except Exception as exc:
                    logger.debug("Qdrant stateless lexical scroll failed: %s", exc)
            if (
                not nodes
                and not has_docstore_entries
                and getattr(self.settings, "enable_redis_cache", False)
            ):
                try:
                    # Must match the writer: the rebuildable docstore lives on
                    # the evictable cache Redis, not durable state Redis.
                    entries, truncated = load_docstore_entries(
                        self.index_dir, max_nodes, self.settings
                    )
                    for item in entries:
                        meta = item.get("metadata") or {}
                        if norm_tenant is not None:
                            doc_tenant = str(meta.get("tenant_id") or "").strip().lower()
                            if doc_tenant not in {norm_tenant, "public", ""}:
                                continue
                        if item.get("text"):
                            nodes.append(TextNode(text=str(item["text"]), metadata=meta))
                except Exception as exc:
                    logger.debug("Redis shared docstore fallback failed: %s", exc)
            if not nodes and not has_docstore_entries:
                for doc in load_documents_from_dir(
                    self.raw_dir,
                    max_documents=max_nodes + 1,
                )[:max_nodes]:
                    if norm_tenant is not None:
                        doc_tenant = str((doc.metadata or {}).get("tenant_id") or "").strip().lower()
                        if doc_tenant not in {norm_tenant, "public", ""}:
                            continue
                    nodes.append(TextNode(text=doc.text, metadata=doc.metadata))

            if len(nodes) > max_nodes:
                nodes = nodes[:max_nodes]
                truncated = True
            if truncated:
                RAG_BM25_TRUNCATIONS_TOTAL.labels(reason="max_nodes").inc()
                logger.warning(
                    "BM25 corpus for tenant '%s' exceeded rag_bm25_max_nodes=%s; "
                    "lexical retrieval is bounded while dense retrieval remains authoritative.",
                    norm_tenant or "all",
                    max_nodes,
                )

            tokenized = [re.findall(r"\w+", node.text.lower()) for node in nodes]
            bm25_index: Any = None
            if nodes:
                try:
                    from rank_bm25 import BM25Okapi

                    bm25_index = BM25Okapi(tokenized)
                except ImportError:
                    bm25_index = None

            cache_dict[norm_tenant] = (cache_key, nodes, tokenized, bm25_index)
            max_cached = int(
                getattr(self.settings, "rag_bm25_max_tenant_cache_entries", 8)
            )
            while len(cache_dict) > max_cached:
                cache_dict.pop(next(iter(cache_dict)))
            return nodes, tokenized, bm25_index

    def keyword_score(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[NodeWithScore]:
        """Rank permitted documents with BM25Okapi before applying top-k."""
        query_terms = [term for term in re.findall(r"\w+", query.lower()) if len(term) > 2]
        if not query_terms:
            return []
        tenant_scope = (filters or {}).get("tenant_id")
        tenant_id = str(tenant_scope) if tenant_scope else None
        try:
            nodes, tokenized, bm25_index = self._get_bm25_corpus(tenant_id=tenant_id)
        except TypeError as exc:
            if "unexpected keyword argument 'tenant_id'" not in str(exc):
                raise
            nodes, tokenized, bm25_index = self._get_bm25_corpus()
        if not nodes:
            return []

        if bm25_index is not None:
            scores = bm25_index.get_scores(query_terms)
        else:
            if self.settings.require_neural_reranker:
                raise RuntimeError("rank-bm25 is required in production")
            # Development-only compatibility path for lightweight installs.
            scores = [
                float(sum(tokens.count(term) for term in query_terms))
                for tokens in tokenized
            ]
        scored_nodes = [
            NodeWithScore(node=node, score=float(score))
            for node, score in zip(nodes, scores, strict=True)
            if float(score) > 0
            and (
                not filters
                or self._is_permitted(NodeWithScore(node=node, score=float(score)), filters)
            )
        ]

        scored_nodes.sort(key=lambda x: x.score or 0.0, reverse=True)
        return scored_nodes[:top_k]

    def _keyword_search(
        self, query: str, top_k: int = 5, filters: dict[str, Any] | None = None
    ) -> list[NodeWithScore]:
        """Backward-compatible alias for :meth:`keyword_score`."""
        return self.keyword_score(query, top_k=top_k, filters=filters)

    @property
    def _strict_rbac_enabled(self) -> bool:
        """Enforce tenant/role/department/ACL fail-closed rules in staging/prod or strict mode."""
        return (getattr(self.settings, "rag_rbac_strict", False)

            or getattr(self.settings, "is_production", False)

            or getattr(self.settings, "environment", None) == "staging"
            or getattr(self.settings, "require_embedding_service", False)

            or getattr(self.settings, "enforce_rag_rbac", False))

    def _build_metadata_filters(self, filters: dict[str, Any]) -> MetadataFilters | None:
        """Translate metadata filters into Qdrant/LlamaIndex pushdown filters.

        Tenant filters are pushed down in staging/production (fail-closed); in
        development, untagged legacy documents stay visible via the post-filter.
        """
        filter_list: list[MetadataFilter | MetadataFilters] = []
        for key, expected in filters.items():
            if key == "user_roles":
                values = sorted({str(value) for value in expected} | {"*"})
                filter_list.append(
                    MetadataFilter(
                        key="allowed_roles", value=values, operator=FilterOperator.ANY
                    )
                )
                continue
            if key == "department":
                filter_list.append(
                    MetadataFilter(
                        key="department",
                        value=[str(expected), "*"],
                        operator=FilterOperator.IN,
                    )
                )
                continue
            if key == "acl_principals":
                values = sorted({str(value) for value in expected} | {"public"})
                filter_list.append(
                    MetadataFilter(key="acl", value=values, operator=FilterOperator.ANY)
                )
                continue
            if key == "tenant_id" and not self._strict_rbac_enabled:
                continue
            if key == "tenant_id" and getattr(self.settings, "rag_include_public_corpus", False):
                allowed_tenants = (
                    list(expected)
                    if isinstance(expected, (list, tuple, set))
                    else [expected]
                )
                if "public" not in allowed_tenants:
                    allowed_tenants.append("public")
                filter_list.append(
                    MetadataFilter(key="tenant_id", value=allowed_tenants, operator=FilterOperator.IN)
                )
                continue
            if isinstance(expected, (list, tuple, set)):
                filter_list.append(
                    MetadataFilter(key=key, value=list(expected), operator=FilterOperator.IN)
                )
            else:
                filter_list.append(
                    MetadataFilter(key=key, value=expected, operator=FilterOperator.EQ)
                )
        return (
            MetadataFilters(filters=filter_list, condition=FilterCondition.AND)
            if filter_list
            else None
        )

    def _is_permitted(self, item: NodeWithScore, filters: dict[str, Any]) -> bool:
        """Fail-closed metadata check: documents without a tenant tag are dropped in production."""
        metadata = getattr(item.node, "metadata", {}) or {}
        strict = self._strict_rbac_enabled
        for key, expected in filters.items():
            if key == "user_roles":
                allowed = metadata.get("allowed_roles")
                if not isinstance(allowed, (list, tuple, set)):
                    return not strict
                if "*" not in allowed and not set(map(str, expected)).intersection(map(str, allowed)):
                    return False
                continue
            if key == "department":
                actual_department = metadata.get("department")
                if actual_department is None:
                    return not strict
                if str(actual_department) not in {"*", str(expected)}:
                    return False
                continue
            if key == "acl_principals":
                acl = metadata.get("acl")
                if not isinstance(acl, (list, tuple, set)):
                    return not strict
                if not set(map(str, expected)).intersection(map(str, acl)):
                    return False
                continue
            actual = metadata.get(key)
            if key == "tenant_id" and actual is None:
                # Legacy/shared documents must not be visible to any tenant in production.
                if strict:
                    return False
                continue
            if (
                key == "tenant_id"
                and getattr(self.settings, "rag_include_public_corpus", False)
                and str(actual) == "public"
            ):
                continue
            if isinstance(expected, (list, tuple, set)):
                if actual not in expected:
                    return False
            elif actual != expected:
                return False
        return True

    def _hierarchy_is_complete(self) -> bool:
        """Return whether persisted parent references can be resolved locally.

        LlamaIndex's ``AutoMergingRetriever`` assumes every parent reference is
        present in the docstore. Persisted indexes created by an interrupted or
        older ingestion can violate that assumption; the upstream retriever can
        then loop while repeatedly trying to fill/merge the same nodes. A base
        vector result is safer than blocking the RAG request in that case.
        """
        if self._storage_context is None:
            return True
        docs = getattr(getattr(self._storage_context, "docstore", None), "docs", None)
        if not isinstance(docs, Mapping):
            # Test doubles and custom docstores do not expose a concrete mapping;
            # let the normal constructor/retrieval exception path handle them.
            return True
        # This check is O(corpus) and used to run on every retrieval. Cache the
        # verdict for a short window keyed by the docstore generation so normal
        # traffic does not rescan the whole corpus per query.
        cache_key = (id(docs), len(docs))
        now = time.monotonic()
        with self._invalidate_lock:
            cached = self._hierarchy_cache
            if (
                cached is not None
                and cached[0] == cache_key[0]
                and cached[1] == cache_key[1]
                and now < cached[2]
            ):
                return cached[3]
        doc_ids = {str(node_id) for node_id in docs}
        complete = True
        for node in docs.values():
            parent = getattr(node, "parent_node", None)
            parent_id = getattr(parent, "node_id", None) if parent is not None else None
            if parent_id is not None and str(parent_id) not in doc_ids:
                complete = False
                break
        with self._invalidate_lock:
            self._hierarchy_cache = (
                cache_key[0],
                cache_key[1],
                now + 60.0,
                complete,
            )
        return complete

    @staticmethod
    def _bounded_auto_merge(
        auto_retriever: Any, initial_nodes: list[NodeWithScore]
    ) -> list[NodeWithScore]:
        """Apply one upstream merge pass, never its unbounded merge loop.

        The upstream implementation repeats until no changes are reported. A
        stale ``prev_node``/``next_node`` chain can report a change forever, so
        one deterministic pass preserves useful parent merging without allowing
        a request to spin indefinitely.
        """
        merge_once = getattr(auto_retriever, "_try_merging", None)
        if not callable(merge_once):
            return initial_nodes
        merged_nodes, _changed = merge_once(initial_nodes)
        return cast(list[NodeWithScore], merged_nodes)

    def _dense_search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        degraded_reasons: list[str] | None = None,
    ) -> list[NodeWithScore]:
        """Retrieves top_k nodes via AutoMergingRetriever over hierarchical leaf/parent nodes.
        Metadata filters are pushed into the vector-store query where supported
        (Qdrant), so tenant isolation is enforced at the storage boundary too.
        Failures are logged at ERROR, counted, and recorded in ``degraded_reasons``
        instead of being silently swallowed.
        """
        if not self._index:
            if degraded_reasons is not None:
                degraded_reasons.append("dense_index_unavailable")
            return []
        pushdown = self._build_metadata_filters(filters or {})
        extra_kwargs: dict[str, Any] = {"filters": pushdown} if pushdown is not None else {}
        try:
            if self._storage_context:
                from llama_index.core.retrievers import AutoMergingRetriever

                base_retriever = self._index.as_retriever(
                    similarity_top_k=top_k, **extra_kwargs
                )
                if not self._hierarchy_is_complete():
                    logger.warning(
                        "Persisted RAG hierarchy is incomplete; using the base retriever."
                    )
                    return cast(list[NodeWithScore], base_retriever.retrieve(query))
                retriever = AutoMergingRetriever(
                    base_retriever, storage_context=self._storage_context, verbose=False
                )
                initial_nodes = cast(list[NodeWithScore], base_retriever.retrieve(query))
                return self._bounded_auto_merge(retriever, initial_nodes)
            retriever = self._index.as_retriever(similarity_top_k=top_k, **extra_kwargs)
            return cast(list[NodeWithScore], retriever.retrieve(query))
        except Exception as e:
            logger.warning("AutoMergingRetriever not applicable (%s). Using standard retriever.", e)
            try:
                retriever = self._index.as_retriever(similarity_top_k=top_k, **extra_kwargs)
                return cast(list[NodeWithScore], retriever.retrieve(query))
            except Exception as exc:
                logger.error("Dense retrieval channel failed: %s", exc)
                RAG_DENSE_RETRIEVAL_ERRORS_TOTAL.labels(reason="dense_query_failed").inc()
                self._mark_degraded(
                    "dense_query_failed",
                    metric=RAG_RETRIEVAL_DEGRADED_TOTAL.labels(reason="dense_query_failed"),
                )
                if degraded_reasons is not None:
                    degraded_reasons.append("dense_query_failed")
                return []

    def _reciprocal_rank_fusion(
        self,
        retrieval_lists: list[list[NodeWithScore]],
        k: int = 60,
    ) -> list[NodeWithScore]:
        """Backward-compatible RRF wrapper around the single fusion engine.

        The former duplicate implementation here drifted from the weighted
        fusion used by :meth:`retrieve`; delegate instead of maintaining two.
        """
        from src.agentic.rag.fusion import MultiRetrievalFusion

        channels = {f"channel_{idx}": items for idx, items in enumerate(retrieval_lists)}
        total = sum(len(items) for items in retrieval_lists)
        return MultiRetrievalFusion(rrf_k=k).fuse(channels, top_k=total)

    def _fuse_channels(
        self,
        *,
        keyword_results: list[NodeWithScore],
        dense_results: list[NodeWithScore],
        kg_results: list[NodeWithScore],
        top_k: int,
        effective_filters: dict[str, Any],
        degraded_reasons: list[str],
    ) -> RetrievalResult:
        """Apply defense-in-depth ACL filtering and RRF fusion across channels."""
        if effective_filters:
            keyword_results = [
                item for item in keyword_results if self._is_permitted(item, effective_filters)
            ]
            dense_results = [
                item for item in dense_results if self._is_permitted(item, effective_filters)
            ]
            kg_results = [
                item for item in kg_results if self._is_permitted(item, effective_filters)
            ]
        from src.agentic.rag.fusion import get_fusion_engine

        channels: dict[str, list[NodeWithScore]] = {
            "keyword": keyword_results,
            "vector": dense_results,
        }
        if kg_results:
            channels["kg"] = kg_results

        fusion = get_fusion_engine()
        fused = fusion.fuse(channels, top_k=top_k * 2 if effective_filters else top_k)
        if effective_filters:
            fused = [item for item in fused if self._is_permitted(item, effective_filters)]
        return RetrievalResult(
            fused[:top_k],
            degraded=bool(degraded_reasons),
            degraded_reasons=degraded_reasons,
        )

    def retrieve(
        self, query: str, top_k: int = 5, filters: dict[str, Any] | None = None
    ) -> list[NodeWithScore]:
        """Main hybrid retrieval method combining Vector, keyword, and KG channels with RRF.

        When ``filters`` are supplied, every channel is post-filtered as well
        (defense in depth), and missing tenant tags are excluded in production.
        """
        effective_filters = filters or {}
        # Degradation is reported per request. Seeding from the instance would
        # mark every later retrieval degraded after one transient channel error.
        degraded_reasons: list[str] = []
        keyword_results = self.keyword_score(query, top_k=top_k * 2, filters=effective_filters)
        dense_results = self._dense_search(
            query, top_k=top_k * 2, filters=effective_filters, degraded_reasons=degraded_reasons
        )

        # Knowledge Graph Retrieval
        kg_results: list[NodeWithScore] = []
        if self.settings.enable_knowledge_graph:
            try:
                from src.agentic.rag.kg import get_knowledge_graph_store
                kg_store = get_knowledge_graph_store()
                kg_store.refresh_from_store()
                kg_results = kg_store.query_graph(
                    query, top_k=top_k, filters=effective_filters
                )
            except Exception as e:
                logger.debug(f"Knowledge Graph retrieval skipped ({e})")

        return self._fuse_channels(
            keyword_results=keyword_results,
            dense_results=dense_results,
            kg_results=kg_results,
            top_k=top_k,
            effective_filters=effective_filters,
            degraded_reasons=degraded_reasons,
        )

    async def _adense_search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        degraded_reasons: list[str] | None = None,
    ) -> list[NodeWithScore]:
        """Async dense retrieval leveraging ``AsyncQdrantClient`` when configured."""
        if not self._index:
            if degraded_reasons is not None:
                degraded_reasons.append("dense_index_unavailable")
            return []
        pushdown = self._build_metadata_filters(filters or {})
        extra_kwargs: dict[str, Any] = {"filters": pushdown} if pushdown is not None else {}
        vector_store = getattr(self._index, "vector_store", None)
        if (
            vector_store is not None
            and hasattr(vector_store, "_aclient")
            and getattr(vector_store, "_aclient", None) is None
            and getattr(vector_store, "_client", None) is not None
        ):
            # Retriever singletons initialized inside ``asyncio.to_thread`` have
            # ``_aclient=None`` because no event loop was running at init time.
            # Bind the loop-scoped async client here before calling ``aretrieve``.
            aq_client = get_async_qdrant_client(self.settings)
            if aq_client is not None:
                vector_store._aclient = aq_client
        can_aretrieve = not (
            vector_store is not None
            and hasattr(vector_store, "_aclient")
            and getattr(vector_store, "_aclient", None) is None
        )
        try:
            retriever = self._index.as_retriever(similarity_top_k=top_k, **extra_kwargs)
            if self._storage_context:
                from llama_index.core.retrievers import AutoMergingRetriever

                if not self._hierarchy_is_complete():
                    logger.warning(
                        "Persisted RAG hierarchy is incomplete; using the base retriever."
                    )
                    aretrieve_fn = getattr(retriever, "aretrieve", None)
                    if can_aretrieve and callable(aretrieve_fn):
                        return cast(list[NodeWithScore], await aretrieve_fn(query))
                    return await asyncio.to_thread(retriever.retrieve, query)
                auto_retriever = AutoMergingRetriever(
                    retriever, storage_context=self._storage_context, verbose=False
                )
                aretrieve_fn = getattr(retriever, "aretrieve", None)
                if can_aretrieve and callable(aretrieve_fn):
                    initial_nodes = cast(list[NodeWithScore], await aretrieve_fn(query))
                else:
                    initial_nodes = await asyncio.to_thread(retriever.retrieve, query)
                return await asyncio.to_thread(
                    self._bounded_auto_merge, auto_retriever, initial_nodes
                )
            aretrieve_fn = getattr(retriever, "aretrieve", None)
            if can_aretrieve and callable(aretrieve_fn):
                return cast(list[NodeWithScore], await aretrieve_fn(query))
            return await asyncio.to_thread(retriever.retrieve, query)
        except Exception as e:
            logger.warning("Async AutoMergingRetriever fallback (%s). Trying standard retriever.", e)
            try:
                retriever = self._index.as_retriever(similarity_top_k=top_k, **extra_kwargs)
                aretrieve_fn = getattr(retriever, "aretrieve", None)
                if can_aretrieve and callable(aretrieve_fn):
                    return cast(list[NodeWithScore], await aretrieve_fn(query))
                return await asyncio.to_thread(retriever.retrieve, query)
            except Exception as exc:
                logger.error("Async dense retrieval channel failed: %s", exc)
                RAG_DENSE_RETRIEVAL_ERRORS_TOTAL.labels(reason="dense_query_failed").inc()
                self._mark_degraded(
                    "dense_query_failed",
                    metric=RAG_RETRIEVAL_DEGRADED_TOTAL.labels(reason="dense_query_failed"),
                )
                if degraded_reasons is not None:
                    degraded_reasons.append("dense_query_failed")
                return []

    async def aretrieve(
        self, query: str, top_k: int = 5, filters: dict[str, Any] | None = None
    ) -> list[NodeWithScore]:
        """Async hybrid retrieval running dense vector search natively alongside keyword/KG."""
        effective_filters = filters or {}
        # See retrieve(): per-request degradation only.
        degraded_reasons: list[str] = []

        async def _query_kg() -> list[NodeWithScore]:
            if not self.settings.enable_knowledge_graph:
                return []
            try:
                from src.agentic.rag.kg import get_knowledge_graph_store
                kg_store = get_knowledge_graph_store()
                await asyncio.to_thread(kg_store.refresh_from_store)
                return await asyncio.to_thread(
                    kg_store.query_graph,
                    query,
                    top_k=top_k,
                    filters=effective_filters,
                )
            except Exception as exc:
                logger.debug("Async Knowledge Graph retrieval skipped (%s)", exc)
                return []

        keyword_results, dense_results, kg_results = await asyncio.gather(
            asyncio.to_thread(
                self.keyword_score, query, top_k=top_k * 2, filters=effective_filters
            ),
            self._adense_search(
                query, top_k=top_k * 2, filters=effective_filters, degraded_reasons=degraded_reasons
            ),
            _query_kg(),
        )
        return self._fuse_channels(
            keyword_results=keyword_results,
            dense_results=dense_results,
            kg_results=kg_results,
            top_k=top_k,
            effective_filters=effective_filters,
            degraded_reasons=degraded_reasons,
        )

    def invalidate(self) -> None:
        """Drop cached index/docstore/embedding state and reload fresh storage.

        Public API for callers that rebuild or atomically swap the index in
        another process -- notably ``workflows/rag_workflow.py``. Call this
        after ingestion so the next retrieval does not serve stale cross-process
        index state; it also resets the shared embedding-provider cache.
        """
        with self._invalidate_lock:
            self._index = None
            self._docstore = None
            self._storage_context = None
            self._hierarchy_cache = None
            self._degraded_reasons = []
            with self._bm25_lock:
                self._bm25_cache_key = None
            invalidate_embedding_provider_cache()
            self._load_storage()


_retriever_instance: HybridRetriever | None = None

def get_hybrid_retriever() -> HybridRetriever:
    """Returns singleton HybridRetriever instance.

    Invalidation wiring is intentionally lazy: importing this module must not
    construct a RAGCache/Redis client as a side effect in API or CLI processes
    that never serve RAG traffic.
    """
    global _retriever_instance
    if _retriever_instance is None:
        _register_invalidation_callback()
        _retriever_instance = HybridRetriever()
    return _retriever_instance


def reset_hybrid_retriever(
    doc_id: str = "", file_path: str = "", generation: int = 0
) -> None:
    """Discard stale in-memory index state after an atomic ingestion rebuild.

    The optional arguments let this function be registered directly as a
    ``RAGCache`` invalidation callback ``(doc_id, file_path, generation)`` so
    cross-replica invalidations rebuild this pod's process-local retriever.
    Prefer :meth:`HybridRetriever.invalidate` on a live instance when available;
    this also resets the embedding-provider cache so config reloads are honoured.
    """
    global _retriever_instance
    logger.info(
        "Resetting hybrid retriever singleton (doc_id=%s, file_path=%s, generation=%s).",
        doc_id,
        file_path,
        generation,
    )
    _retriever_instance = None
    invalidate_embedding_provider_cache()

def _register_invalidation_callback() -> None:
    """Wire cross-replica RAG cache invalidations to this process-local retriever."""
    try:
        from src.agentic.cache.rag_cache import get_rag_cache

        get_rag_cache().register_invalidation_callback(reset_hybrid_retriever)
    except Exception as exc:  # pragma: no cover - best-effort wiring
        logger.warning("Could not register RAG invalidation callback: %s", exc)


def get_qdrant_vector_store(
    collection_name: str | None = None,
    embed_dim: int | None = None,
    client: Any | None = None,
) -> Any | None:
    """Initializes QdrantVectorStore with HNSW on-disk mmap and INT8 Scalar Quantization.
    Optimizations for Production:
    - HNSW on_disk=True: Maps graph links into disk memory map, reducing RAM consumption by up to 70%.
    - Scalar Quantization (INT8): Quantizes 32-bit float vectors to 8-bit integers, reducing memory by 4x.
    """
    settings = get_settings()
    target_dim = embed_dim or settings.default_embedding_dim
    if not settings.enable_qdrant and client is None:
        return None

    replication_factor = int(settings.qdrant_replication_factor)
    write_consistency = int(settings.qdrant_write_consistency_factor)
    if write_consistency > replication_factor:
        raise ValueError(
            "qdrant_write_consistency_factor must be <= qdrant_replication_factor "
            f"(got {write_consistency} > {replication_factor})."
        )

    target_collection = collection_name or settings.qdrant_collection_name
    try:
        from llama_index.vector_stores.qdrant import QdrantVectorStore
        from qdrant_client.http import models as qmodels

        q_client = client or get_qdrant_client(settings)

        collections = [c.name for c in q_client.get_collections().collections]

        if target_collection not in collections:
            create_kwargs: dict[str, Any] = {
                "collection_name": target_collection,
                "vectors_config": qmodels.VectorParams(
                    size=target_dim,
                    distance=qmodels.Distance.COSINE,
                    on_disk=True,
                ),
                "hnsw_config": qmodels.HnswConfigDiff(
                    m=16,
                    ef_construct=100,
                    on_disk=True,
                ),
                "quantization_config": qmodels.ScalarQuantization(
                    scalar=qmodels.ScalarQuantizationConfig(
                        type=qmodels.ScalarType.INT8,
                        quantile=0.99,
                        always_ram=True,
                    )
                ),
            }
            if settings.qdrant_shard_number > 1:
                create_kwargs["shard_number"] = settings.qdrant_shard_number
            if settings.qdrant_replication_factor > 1:
                create_kwargs["replication_factor"] = settings.qdrant_replication_factor
            if settings.qdrant_write_consistency_factor > 1:
                create_kwargs["write_consistency_factor"] = settings.qdrant_write_consistency_factor

            q_client.create_collection(**create_kwargs)
            logger.info(
                f"Configured Qdrant collection '{target_collection}' with HNSW on-disk mmap, INT8 Scalar Quantization, "
                f"shards={settings.qdrant_shard_number}, replication={settings.qdrant_replication_factor}."
            )

        # Payload indexes make tenant/owner/file filters fast AND enforced at the
        # storage boundary. Safe to create repeatedly (Qdrant is idempotent).
        for field_name in ("tenant_id", "owner_id", "file_name", "department", "allowed_roles", "acl"):
            try:
                q_client.create_payload_index(
                    collection_name=target_collection,
                    field_name=field_name,
                    field_schema=qmodels.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
            except Exception as exc:
                logger.debug(
                    "Could not create Qdrant payload index for %s: %s", field_name, exc
                )

        aq_client = get_async_qdrant_client(settings) if client is None else None
        return QdrantVectorStore(
            client=q_client, aclient=aq_client, collection_name=target_collection
        )
    except Exception as e:
        logger.debug(f"QdrantVectorStore not available ({e}). Operating in local disk/memory mode.")
        return None
