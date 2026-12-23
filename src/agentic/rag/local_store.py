"""Pod-local LlamaIndex index storage helpers.

The local index directory is shared state: a ``StorageContext`` rebuilt from
only a docstore starts with an empty vector store, so persisting it silently
drops vectors written by an earlier CDC delta. These helpers load the complete
persisted context and persist it atomically.
"""

from __future__ import annotations

import logging
import shutil
import uuid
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
    storage_context: StorageContext,
    persist_dir: Path,
    *,
    prune_stale_docstore: bool = True,
) -> None:
    """Persist LlamaIndex docstore/index files atomically as a complete directory."""
    persist_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = persist_dir.parent / f".{persist_dir.name}.staging_{uuid.uuid4().hex[:8]}"
    backup_dir = persist_dir.parent / f".{persist_dir.name}.backup_{uuid.uuid4().hex[:8]}"
    try:
        staging_dir.mkdir(parents=True, exist_ok=True)
        storage_context.persist(persist_dir=str(staging_dir))
        # Preserve any non-index files (such as manifest.json) that live inside persist_dir.
        if persist_dir.exists():
            staged_names = {p.name for p in staging_dir.iterdir()}
            for existing in persist_dir.iterdir():
                if existing.name not in staged_names and not existing.name.startswith("."):
                    dest = staging_dir / existing.name
                    if existing.is_file():
                        shutil.copy2(existing, dest)
                    elif existing.is_dir():
                        shutil.copytree(existing, dest)
            try:
                persist_dir.replace(backup_dir)
                staging_dir.replace(persist_dir)
            except PermissionError:
                # Windows denies replacing a directory while a sibling lock file
                # inside it is open; fall back to per-file atomic replacement.
                for item in staging_dir.iterdir():
                    if item.is_file():
                        target = persist_dir / item.name
                        tmp_target = persist_dir / f".{item.name}.tmp"
                        tmp_target.write_bytes(item.read_bytes())
                        tmp_target.replace(target)
                shutil.rmtree(staging_dir, ignore_errors=True)
        else:
            staging_dir.replace(persist_dir)
    except BaseException:
        if backup_dir.exists() and not persist_dir.exists():
            backup_dir.replace(persist_dir)
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    else:
        shutil.rmtree(backup_dir, ignore_errors=True)
    sync_docstore_to_redis(
        storage_context,
        persist_dir,
        get_settings(),
        prune_stale=prune_stale_docstore,
    )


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
            except (KeyError, TypeError, ValueError):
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
            except (KeyError, TypeError, ValueError):
                docs.pop(pid, None)
            removed += 1
    return removed


def ensure_qdrant_collection(
    q_client: Any,
    *,
    target_collection: str,
    target_dim: int,
    settings: Any,
) -> None:
    """Create the Qdrant collection and payload indexes if missing."""
    from qdrant_client.http import models as qmodels

    collections = [c.name for c in q_client.get_collections().collections]
    if target_collection not in collections:
        create_kwargs: dict[str, object] = {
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
            "Configured Qdrant collection '%s' with HNSW on-disk mmap, INT8 Scalar Quantization, "
            "shards=%s, replication=%s.",
            target_collection,
            settings.qdrant_shard_number,
            settings.qdrant_replication_factor,
        )

    for field_name in ("tenant_id", "owner_id", "file_name", "department", "allowed_roles", "acl"):
        try:
            q_client.create_payload_index(
                collection_name=target_collection,
                field_name=field_name,
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
                wait=True,
            )
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.debug("Could not create Qdrant payload index for %s: %s", field_name, exc)
