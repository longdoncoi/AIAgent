"""Pod-local LlamaIndex index storage helpers.

The local index directory is shared state: a ``StorageContext`` rebuilt from
only a docstore starts with an empty vector store, so persisting it silently
drops vectors written by an earlier CDC delta. These helpers load the complete
persisted context and persist it atomically.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

from llama_index.core import StorageContext
from llama_index.core.storage.docstore import BaseDocumentStore, SimpleDocumentStore
from llama_index.core.storage.index_store import SimpleIndexStore
from llama_index.core.vector_stores.simple import DEFAULT_VECTOR_STORE, SimpleVectorStore

from src.agentic.core.config import get_settings
from src.agentic.rag.docstore import sync_docstore_to_redis

logger = logging.getLogger(__name__)


def load_local_storage_context(
    persist_dir: Path, *, docstore: SimpleDocumentStore | None = None
) -> StorageContext:
    """Load the persisted local index, preserving any existing vector store.

    A missing or partially persisted directory falls back component by
    component so a corrupt index store cannot wipe a healthy vector store
    during the next read-modify-write cycle.
    """
    try:
        if docstore is None:
            return StorageContext.from_defaults(persist_dir=str(persist_dir))
        return StorageContext.from_defaults(
            docstore=docstore, persist_dir=str(persist_dir)
        )
    except Exception as exc:
        logger.warning("Could not load local RAG index at %s: %s", persist_dir, exc)

    try:
        vector_stores: dict[str, Any] = SimpleVectorStore.from_namespaced_persist_dir(
            str(persist_dir)
        )
    except (FileNotFoundError, OSError, ValueError, RuntimeError):
        vector_stores = {}
    context = StorageContext.from_defaults(
        docstore=docstore or SimpleDocumentStore(),
        vector_stores=vector_stores or None,
    )
    try:
        context.index_store = SimpleIndexStore.from_persist_dir(str(persist_dir))
    except (FileNotFoundError, OSError, ValueError, RuntimeError):
        logger.debug("Local RAG index store is unavailable at %s", persist_dir)
    return context


def local_vector_store(storage_context: StorageContext) -> Any | None:
    """Return the context's default (or only) vector store, if any."""
    stores = getattr(storage_context, "vector_stores", None) or {}
    return stores.get(DEFAULT_VECTOR_STORE) or next(iter(stores.values()), None)


def atomic_persist_storage_context(
    storage_context: StorageContext, persist_dir: Path
) -> None:
    """Persist LlamaIndex docstore/index files atomically via a staging directory."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=str(persist_dir.parent), prefix=".index_staging_"
    ) as tmp:
        staging_dir = Path(tmp)
        storage_context.persist(persist_dir=str(staging_dir))
        for item in staging_dir.iterdir():
            if item.is_file():
                target = persist_dir / item.name
                tmp_target = persist_dir / f".{item.name}.tmp"
                tmp_target.write_bytes(item.read_bytes())
                tmp_target.replace(target)
    sync_docstore_to_redis(storage_context, persist_dir, get_settings())


def prune_index_struct(index_struct: object, stale_ids: list[str]) -> bool:
    """Drop stale node references from an index struct's ``nodes_dict``."""
    nodes_dict = getattr(index_struct, "nodes_dict", None)
    stale_set = {str(node_id) for node_id in stale_ids if node_id}
    if not isinstance(nodes_dict, dict) or not stale_set:
        return False
    removed = False
    for text_id, node_id in list(nodes_dict.items()):
        if str(node_id) in stale_set:
            nodes_dict.pop(text_id, None)
            removed = True
    return removed


def prune_index_nodes(storage_context: StorageContext, stale_ids: list[str]) -> int:
    """Prune stale node references from every persisted index struct."""
    if not stale_ids:
        return 0
    try:
        structs = list(storage_context.index_store.index_structs())
    except Exception as exc:
        logger.debug("Local RAG index store could not be read: %s", exc)
        return 0
    removed = 0
    for struct in structs:
        if prune_index_struct(struct, stale_ids):
            storage_context.index_store.add_index_struct(struct)
            removed += 1
    return removed


def prune_docstore_nodes(docstore: BaseDocumentStore, stale_ids: list[str]) -> int:
    """Remove deleted or superseded node IDs (and orphaned parents) from docstore."""
    if not stale_ids:
        return 0
    docs = getattr(docstore, "docs", None)
    if not isinstance(docs, dict):
        return 0

    stale_set = {str(nid) for nid in stale_ids if nid}
    removed = 0
    for nid in list(stale_set):
        if nid in docs:
            try:
                docstore.delete_document(nid, raise_error=False)
            except Exception:
                docs.pop(nid, None)
            removed += 1

    # Prune parent/intermediate nodes whose child references are no longer in docstore.
    for pid, node in list(docs.items()):
        child_rels = getattr(node, "child_nodes", None) or []
        if not child_rels:
            continue
        child_ids = [
            str(getattr(rel, "node_id", ""))
            for rel in child_rels
            if getattr(rel, "node_id", None)
        ]
        if child_ids and all(cid not in docs for cid in child_ids):
            try:
                docstore.delete_document(pid, raise_error=False)
            except Exception:
                docs.pop(pid, None)
            removed += 1
    return removed
