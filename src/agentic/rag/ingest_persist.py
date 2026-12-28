"""Persistence helpers shared by full and delta RAG ingestion."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import BaseNode

from src.agentic.core.config import is_strict_env
from src.agentic.rag.local_store import (
    atomic_persist_storage_context,
    local_vector_store,
    prune_index_nodes,
    prune_index_struct,
)

logger = logging.getLogger(__name__)


def refuse_pod_local_index_in_strict(settings: object) -> None:
    """Fail closed when a strict environment would fall back to a pod-local index."""
    if is_strict_env(settings):
        raise RuntimeError(
            "Qdrant is disabled in a strict environment; refusing to use the "
            "pod-local vector index for ingestion. Enable Qdrant and configure "
            "qdrant_api_key."
        )


def delete_point_ids(vector_store: Any | None, point_ids: list[str]) -> bool:
    """Delete stale vector points by ID; returns False if deletion failed."""
    if vector_store is None or not point_ids:
        return True
    try:
        vector_store.delete_nodes(node_ids=point_ids)
        logger.info("Deleted %s stale vector points on re-ingest.", len(point_ids))
        return True
    except Exception as exc:
        logger.warning("Could not delete stale vector points: %s", exc)
        return False


def persist_ingest_index(
    *,
    storage_context: StorageContext,
    persist_dir: Path,
    qdrant_store: object | None,
    nodes_to_embed: list[BaseNode],
    stale_ids: list[str],
    batch_size: int,
    index_factory: Callable[..., Any] = VectorStoreIndex,
) -> bool:
    """Persist new/changed nodes and prune stale vectors.

    Returns False when stale vectors could not be deleted so the caller can
    record them in the manifest for retry.
    """
    if qdrant_store is not None:
        if nodes_to_embed:
            index_factory(
                nodes_to_embed,
                storage_context=storage_context,
                insert_batch_size=batch_size,
            )
        atomic_persist_storage_context(storage_context, persist_dir)
        # New vectors are durable before stale IDs are removed, avoiding a window
        # where a source disappears from the index during a re-ingest.
        return delete_point_ids(qdrant_store, stale_ids)
    # Local index: extend the persisted index so unchanged sources keep their
    # vectors. A fresh VectorStoreIndex would persist an empty vector store and
    # silently drop every unchanged file's embeddings.
    local_index: Any | None = None
    if nodes_to_embed:
        try:
            local_index = load_index_from_storage(storage_context)
        except (OSError, ValueError, KeyError, RuntimeError, TypeError):
            local_index = index_factory(
                nodes_to_embed,
                storage_context=storage_context,
                insert_batch_size=batch_size,
            )
        else:
            local_index.insert_nodes(nodes_to_embed)
    if local_index is not None:
        index_struct = getattr(local_index, "index_struct", None)
        if index_struct is not None and prune_index_struct(index_struct, stale_ids):
            storage_context.index_store.add_index_struct(index_struct)
    elif stale_ids:
        prune_index_nodes(storage_context, stale_ids)
    # The local vector store is persisted with the index, so stale vectors must
    # be removed before the atomic persist (unlike Qdrant, where the remote
    # delete happens after the docstore is durable).
    deleted = delete_point_ids(local_vector_store(storage_context), stale_ids)
    atomic_persist_storage_context(storage_context, persist_dir)
    return deleted


def delete_source_by_payload_filter(
    vector_store: object | None, *, tenant_id: str, file_path: str
) -> None:
    """Delete by authoritative Qdrant payload when a pod has no local manifest."""
    if vector_store is None or not tenant_id or not file_path:
        return
    try:
        from qdrant_client.http import models

        client = getattr(vector_store, "_client", None)
        collection = getattr(vector_store, "_collection_name", None)
        if client is None or not collection:
            return
        path_condition = models.FieldCondition(
            key="file_path", match=models.MatchValue(value=file_path)
        )
        # A basename alias is only safe when the caller itself requested a bare
        # filename. Expanding a full path to its basename would delete every
        # same-named file in other directories of the same tenant.
        should: list[models.Condition] = [path_condition]
        if Path(file_path).name == file_path:
            should.append(
                models.FieldCondition(
                    key="file_name", match=models.MatchValue(value=file_path)
                )
            )
        payload_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="tenant_id", match=models.MatchValue(value=tenant_id)
                ),
            ],
            should=should,
        )
        client.delete(
            collection_name=collection,
            points_selector=models.FilterSelector(filter=payload_filter),
            wait=True,
        )
    except Exception as exc:
        logger.warning("Could not delete Qdrant points by tenant/source filter: %s", exc)
