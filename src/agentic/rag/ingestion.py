"""Document ingestion with Hierarchical Chunking (Parent 1024 / Child 256)."""

import contextlib
import hashlib
import importlib
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.schema import BaseNode
from llama_index.core.storage.docstore import SimpleDocumentStore

from src.agentic.core.config import get_settings

logger = logging.getLogger(__name__)

# Dedicated namespace keeps generated IDs stable across processes and ingestion
# runs. A bare sha256 hex string is NOT a valid Qdrant point ID (uint64/UUID).
_NODE_ID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")
_MANIFEST_NAME = "ingestion_manifest.json"
# Serializes read-modify-write updates of manifest/docstore state within this
# process; the OS advisory lock below extends the same guarantee across pods.
_INGESTION_THREAD_LOCK = threading.RLock()


@contextlib.contextmanager
def _ingestion_lock(persist_dir: Path) -> Iterator[None]:
    """Serialize shared manifest/docstore mutations within and across processes."""
    lock_path = persist_dir / ".ingestion.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    settings = get_settings()
    redis_client: Any | None = None
    redis_lock_key = ""
    redis_lock_token = uuid.uuid4().hex
    try:
        from src.agentic.core.redis import get_redis_client

        redis_client = get_redis_client(settings.redis_state_url or settings.redis_url)
        digest = hashlib.sha256(str(persist_dir.resolve()).encode()).hexdigest()[:24]
        redis_lock_key = f"agentic:rag:ingestion:lock:{digest}"
        if redis_client is not None and settings.environment != "test":
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                if redis_client.set(redis_lock_key, redis_lock_token, nx=True, ex=120):
                    break
                time.sleep(0.1)
            else:
                raise TimeoutError("Timed out acquiring the shared RAG ingestion lock")
        elif settings.is_strict_environment:
            raise RuntimeError("Strict RAG ingestion requires state Redis locking")
    except Exception:
        if settings.is_strict_environment:
            raise
        redis_client = None
    try:
        with _INGESTION_THREAD_LOCK, open(lock_path, "a+b") as handle:
            if os.name == "nt":  # pragma: no cover - Windows advisory lock
                # Imported dynamically so Linux type stubs do not need msvcrt.
                msvcrt = importlib.import_module("msvcrt")
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    handle.seek(0)
                    with contextlib.suppress(OSError):
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:  # pragma: no cover - POSIX advisory lock
                fcntl = importlib.import_module("fcntl")
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        if redis_client is not None and redis_lock_key:
            release_script = (
                "if redis.call('get', KEYS[1]) == ARGV[1] "
                "then return redis.call('del', KEYS[1]) else return 0 end"
            )
            with contextlib.suppress(Exception):
                redis_client.eval(release_script, 1, redis_lock_key, redis_lock_token)


def _setup_nltk() -> None:
    """Pre-configures NLTK data directory to avoid permissions and lookup errors in CI/CD."""
    try:
        import nltk

        nltk_dir = Path.home() / "nltk_data"
        nltk_dir.mkdir(parents=True, exist_ok=True)
        if str(nltk_dir) not in nltk.data.path:
            nltk.data.path.insert(0, str(nltk_dir))
        for res in ["stopwords", "punkt", "punkt_tab"]:
            with contextlib.suppress(Exception):
                nltk.download(res, download_dir=str(nltk_dir), quiet=True)
    except Exception as e:
        logger.debug("NLTK setup note: %s", e)


def _sample_data_allowed() -> bool:
    """Whether fabricating sample documents is permitted in this environment.

    Production/staging never get synthetic knowledge: an empty corpus must
    fail loudly instead of silently seeding a hardcoded policy document.
    """
    settings = get_settings()
    environment = str(getattr(settings, "environment", "development")).lower()
    explicit_flag = bool(getattr(settings, "allow_sample_rag_data", False))
    return environment in {"development", "test"} or explicit_flag


def _trusted_tenant_id(explicit_tenant_id: str | None = None) -> str:
    """Resolve the ingestion tenant from a trusted source only.

    ``explicit_tenant_id`` is an argument of the *ingestion pipeline* (called
    by trusted workflows), never an LLM tool argument. If absent, the config
    default is authoritative.
    """
    if explicit_tenant_id:
        return explicit_tenant_id
    return str(getattr(get_settings(), "rag_default_tenant_id", "public"))


def load_documents_from_dir(
    dir_path: Path,
    *,
    max_documents: int | None = None,
) -> list[Document]:
    """Load text/markdown documents, optionally stopping at a bounded count.

    The full-ingestion path leaves ``max_documents`` unset. Retrieval fallbacks
    pass a small bound so a lexical accelerator cannot materialize an
    unbounded tenant corpus just to answer one query.
    """
    docs: list[Document] = []
    if not dir_path.exists():
        logger.warning("Data directory %s does not exist.", dir_path)
        return docs

    base_resolved = dir_path.resolve()
    for file_path in sorted(dir_path.rglob("*")):
        if max_documents is not None and len(docs) >= max_documents:
            break
        if file_path.suffix.lower() in [".txt", ".md", ".json"]:
            try:
                rel_parts = file_path.resolve().relative_to(base_resolved).parts
                inferred_tenant: str | None = None
                if len(rel_parts) >= 3 and rel_parts[0] == "tenants" and rel_parts[1]:
                    inferred_tenant = rel_parts[1]
                with open(file_path, encoding="utf-8", errors="replace") as f:
                    text = f.read()
                    if text.strip():
                        meta: dict[str, Any] = {
                            "file_name": file_path.name,
                            "file_path": str(file_path),
                            "file_type": file_path.suffix,
                        }
                        if inferred_tenant is not None:
                            meta["inferred_tenant_id"] = inferred_tenant
                        doc = Document(
                            text=text,
                            metadata=meta,
                        )
                        docs.append(doc)
            except Exception as e:
                logger.error("Error reading %s: %s", file_path, e)
    return docs


def _attach_security_metadata(
    documents: list[Document],
    tenant_id: str,
    acl: list[str] | None = None,
    department: str | None = None,
    allowed_roles: list[str] | None = None,
    owner_id: str | None = None,
) -> None:
    """Stamp authoritative tenant/ACL/owner metadata onto documents (in place)."""
    for doc in documents:
        metadata = dict(getattr(doc, "metadata", {}) or {})
        doc_tenant = str(metadata.pop("inferred_tenant_id", None) or tenant_id)
        metadata["tenant_id"] = doc_tenant
        metadata["acl"] = list(acl) if acl else [doc_tenant]
        metadata["department"] = str(department or "*").lower()
        metadata["allowed_roles"] = sorted(set(allowed_roles or ["*"]))
        if owner_id is not None:
            metadata["owner_id"] = owner_id
        doc.metadata = metadata


def _assign_deterministic_node_ids(nodes: list[BaseNode], tenant_id: str) -> None:
    """Assign stable UUIDv5 IDs and rewrite parent/child relationships."""
    id_map: dict[str, str] = {}
    for node in nodes:
        file_key = str(
            node.metadata.get("file_path") or node.metadata.get("file_name") or ""
        )
        node_tenant = str(node.metadata.get("tenant_id") or tenant_id)
        node_content = " ".join(node.get_content().split())
        content_digest = hashlib.sha256(node_content.encode("utf-8")).hexdigest()
        old_id = str(node.id_)
        new_id = str(
            uuid.uuid5(
                _NODE_ID_NAMESPACE,
                f"{node_tenant}:{file_key}:{content_digest}",
            )
        )
        id_map[old_id] = new_id
        node.id_ = new_id

    # RelatedNodeInfo.node_id is mutable; repoint every relationship that
    # referenced an old generated ID so auto-merging still works.
    for node in nodes:
        for related_value in node.relationships.values():
            related_items = (
                related_value if isinstance(related_value, list) else [related_value]
            )
            for related in related_items:
                related_id = getattr(related, "node_id", None)
                if related_id is not None and str(related_id) in id_map:
                    related.node_id = id_map[str(related_id)]



def deduplicate_leaf_nodes(nodes: list[BaseNode], tenant_id: str) -> list[BaseNode]:
    """Remove duplicate leaf chunks within each node's tenant scope using SHA-256 content hashes."""
    seen_hashes: set[str] = set()
    unique_nodes: list[BaseNode] = []
    skipped = 0
    for node in nodes:
        normalized = " ".join(node.get_content().split())
        node_tenant = str((getattr(node, "metadata", {}) or {}).get("tenant_id") or tenant_id)
        digest = hashlib.sha256(f"{node_tenant}\x00{normalized}".encode()).hexdigest()
        if digest in seen_hashes:
            skipped += 1
            continue
        seen_hashes.add(digest)
        metadata = dict(getattr(node, "metadata", {}) or {})
        metadata["content_sha256"] = digest
        node.metadata = metadata
        unique_nodes.append(node)
    if skipped:
        logger.info("Deduplicated %s duplicate chunk(s) during RAG ingestion.", skipped)
    return unique_nodes


def _load_manifest(persist_dir: Path) -> dict[str, Any]:
    """Load the source-file -> point-ID manifest, tolerating legacy/corrupt files."""
    settings = get_settings()
    redis_key = "agentic:rag:manifest:v1:" + hashlib.sha256(
        str(persist_dir.resolve()).encode("utf-8")
    ).hexdigest()[:24]
    if settings.environment != "test":
        try:
            from src.agentic.core.redis import get_redis_client

            client = get_redis_client(settings.redis_state_url or settings.redis_url)
            raw = client.get(redis_key) if client is not None else None
            if raw:
                data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
                if isinstance(data, dict) and isinstance(data.get("sources"), dict):
                    return data
            elif settings.is_strict_environment and client is None:
                raise RuntimeError("Strict RAG manifest requires state Redis")
        except Exception as exc:
            if settings.is_strict_environment:
                raise
            logger.warning("Shared ingestion manifest unavailable: %s", exc)
    path = persist_dir / _MANIFEST_NAME
    if not path.exists():
        return {"version": 1, "sources": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("sources"), dict):
            data.setdefault("version", 1)
            return data
    except (ValueError, OSError) as exc:
        logger.warning("Ignoring unreadable ingestion manifest at %s: %s", path, exc)
    return {"version": 1, "sources": {}}


def _sync_docstore_to_redis(storage_context: StorageContext, persist_dir: Path) -> None:
    """Publish the authoritative docstore mirror used by stateless pods."""
    settings = get_settings()
    if settings.environment == "test":
        return
    try:
        from src.agentic.core.redis import get_redis_client

        redis_url = settings.redis_state_url or settings.redis_url
        if not redis_url:
            if settings.is_strict_environment:
                raise RuntimeError("Strict RAG docstore requires state Redis")
            return
        client = get_redis_client(redis_url)
        if client is None:
            if settings.is_strict_environment:
                raise RuntimeError("Strict RAG docstore requires state Redis")
            return
        docstore = getattr(storage_context, "docstore", None)
        docs = getattr(docstore, "docs", None)
        if not isinstance(docs, dict):
            return
        redis_key = _docstore_redis_key(persist_dir)
        mapping = {
            str(nid): json.dumps(
                {
                    "text": getattr(node, "text", ""),
                    "metadata": getattr(node, "metadata", {}) or {},
                },
                ensure_ascii=False,
                default=str,
            )
            for nid, node in docs.items()
        }
        existing_raw: dict[Any, Any] = {}
        hgetall = getattr(client, "hgetall", None)
        if callable(hgetall):
            existing_raw = hgetall(redis_key) or {}
        existing_ids = {
            key.decode("utf-8") if isinstance(key, bytes) else str(key)
            for key in existing_raw
        }
        stale_ids = existing_ids - set(mapping)
        hdel = getattr(client, "hdel", None)
        if stale_ids and callable(hdel):
            hdel(redis_key, *sorted(stale_ids))
        if mapping:
            client.hset(redis_key, mapping=mapping)
        elif hasattr(client, "delete"):
            client.delete(redis_key)
    except Exception as exc:
        if settings.is_strict_environment:
            raise
        logger.debug("Shared Redis docstore sync skipped: %s", exc)


def _docstore_redis_key(persist_dir: Path) -> str:
    digest = hashlib.sha256(str(persist_dir.resolve()).encode()).hexdigest()[:16]
    return f"agentic:rag:docstore:v1:{digest}"


def _delete_docstore_nodes_from_redis(persist_dir: Path, point_ids: list[str]) -> None:
    """Remove deleted nodes from the shared docstore when this pod lacks files."""
    settings = get_settings()
    if settings.environment == "test" or not point_ids:
        return
    try:
        from src.agentic.core.redis import get_redis_client

        client = get_redis_client(settings.redis_state_url or settings.redis_url)
        if client is None:
            if settings.is_strict_environment:
                raise RuntimeError("Strict RAG docstore requires state Redis")
            return
        client.hdel(_docstore_redis_key(persist_dir), *sorted(set(point_ids)))
    except Exception:
        if settings.is_strict_environment:
            raise
        logger.debug("Shared Redis docstore deletion skipped", exc_info=True)


def _atomic_persist_storage_context(storage_context: StorageContext, persist_dir: Path) -> None:
    """Persist LlamaIndex docstore/index files atomically via a staging directory."""
    import tempfile

    persist_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(persist_dir.parent), prefix=".index_staging_") as tmp:
        staging_dir = Path(tmp)
        storage_context.persist(persist_dir=str(staging_dir))
        for item in staging_dir.iterdir():
            if item.is_file():
                target = persist_dir / item.name
                tmp_target = persist_dir / f".{item.name}.tmp"
                tmp_target.write_bytes(item.read_bytes())
                tmp_target.replace(target)
    _sync_docstore_to_redis(storage_context, persist_dir)


def _save_manifest(persist_dir: Path, manifest: dict[str, Any]) -> None:
    """Persist the source-file -> point-ID manifest atomically."""
    settings = get_settings()
    if settings.environment != "test":
        try:
            from src.agentic.core.redis import get_redis_client

            client = get_redis_client(settings.redis_state_url or settings.redis_url)
            key = "agentic:rag:manifest:v1:" + hashlib.sha256(
                str(persist_dir.resolve()).encode("utf-8")
            ).hexdigest()[:24]
            if client is None:
                raise RuntimeError("state Redis unavailable")
            client.set(
                key,
                json.dumps(manifest, ensure_ascii=False, sort_keys=True),
                ex=max(3600, int(settings.chat_async_job_ttl_seconds)),
            )
        except Exception:
            if settings.is_strict_environment:
                raise
            logger.warning("Shared ingestion manifest write unavailable", exc_info=True)
    path = persist_dir / _MANIFEST_NAME
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    tmp_path.replace(path)


def _content_hash(
    text: str,
    *,
    tenant_id: str | None,
    owner_id: str | None,
    acl: list[str] | None,
    department: str | None,
    allowed_roles: list[str] | None,
) -> str:
    """Hash content and security scope so unchanged documents can be skipped."""
    scope = json.dumps(
        {
            "tenant_id": tenant_id,
            "owner_id": owner_id,
            "acl": sorted(acl or []),
            "department": department,
            "allowed_roles": sorted(allowed_roles or []),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(f"{scope}\x00{text}".encode()).hexdigest()


def _delete_point_ids(vector_store: Any | None, point_ids: list[str]) -> None:
    """Delete stale Qdrant points by ID; no-op when no store is configured."""
    if vector_store is None or not point_ids:
        return
    try:
        vector_store.delete_nodes(node_ids=point_ids)
        logger.info("Deleted %s stale vector points on re-ingest.", len(point_ids))
    except Exception as exc:
        logger.warning("Could not delete stale vector points: %s", exc)


def _delete_source_by_payload_filter(
    vector_store: Any | None, *, tenant_id: str, file_path: str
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
        payload_filter = models.Filter(
            must=[
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
                models.FieldCondition(key="file_path", match=models.MatchValue(value=file_path)),
            ]
        )
        client.delete(
            collection_name=collection,
            points_selector=models.FilterSelector(filter=payload_filter),
            wait=True,
        )
    except Exception as exc:
        logger.warning("Could not delete Qdrant points by tenant/source filter: %s", exc)


def _prune_docstore_nodes(docstore: SimpleDocumentStore, stale_ids: list[str]) -> int:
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


def delete_source(
    source_key: str,
    index_persist_dir: Path | str | None = None,
    vector_store: Any | None = None,
    *,
    tenant_id: str | None = None,
) -> int:
    """Delete all tracked vector points and docstore nodes for one source file."""
    settings = get_settings()
    persist_dir = (
        Path(index_persist_dir) if index_persist_dir else settings.data_dir / "index"
    )
    with _ingestion_lock(persist_dir):
        return _delete_source_locked(source_key, persist_dir, vector_store, tenant_id=tenant_id)


def _delete_source_locked(
    source_key: str,
    persist_dir: Path,
    vector_store: Any | None,
    *,
    tenant_id: str | None = None,
) -> int:
    """Unlocked implementation; callers must hold :func:`_ingestion_lock`."""
    manifest = _load_manifest(persist_dir)
    point_ids = [str(pid) for pid in manifest.get("sources", {}).pop(source_key, [])]
    manifest.get("source_hashes", {}).pop(source_key, None)
    store = vector_store
    if store is None:
        from src.agentic.rag.retriever import get_qdrant_vector_store

        store = get_qdrant_vector_store()
    _delete_point_ids(store, point_ids)
    if tenant_id:
        _delete_source_by_payload_filter(
            store,
            tenant_id=tenant_id.strip().lower(),
            file_path=str(source_key),
        )

    docstore_path = persist_dir / "docstore.json"
    if point_ids and docstore_path.exists():
        try:
            docstore = SimpleDocumentStore.from_persist_dir(persist_dir=str(persist_dir))
            if _prune_docstore_nodes(docstore, point_ids) > 0:
                storage_ctx = StorageContext.from_defaults(docstore=docstore)
                _atomic_persist_storage_context(storage_ctx, persist_dir)
        except Exception as exc:
            logger.warning("Could not prune docstore during delete_source: %s", exc)
    _delete_docstore_nodes_from_redis(persist_dir, point_ids)

    _save_manifest(persist_dir, manifest)
    try:
        from src.agentic.rag.kg import get_knowledge_graph_store

        get_knowledge_graph_store().delete_source(source_key, tenant_id=tenant_id)
    except Exception as exc:
        logger.debug("Knowledge graph source cleanup skipped: %s", exc)
    return len(point_ids)


def ingest_single_document(
    file_path: Path | str,
    index_persist_dir: Path | str | None = None,
    *,
    tenant_id: str | None = None,
    acl: list[str] | None = None,
    department: str | None = None,
    allowed_roles: list[str] | None = None,
    owner_id: str | None = None,
) -> int:
    """Incrementally ingest a single document (CDC delta) without re-embedding the whole corpus."""
    settings = get_settings()
    persist_dir = (
        Path(index_persist_dir) if index_persist_dir else settings.data_dir / "index"
    )
    with _ingestion_lock(persist_dir):
        return _ingest_single_document_locked(
            file_path,
            persist_dir,
            tenant_id=tenant_id,
            acl=acl,
            department=department,
            allowed_roles=allowed_roles,
            owner_id=owner_id,
        )


def _ingest_single_document_locked(
    file_path: Path | str,
    persist_dir: Path,
    *,
    tenant_id: str | None = None,
    acl: list[str] | None = None,
    department: str | None = None,
    allowed_roles: list[str] | None = None,
    owner_id: str | None = None,
) -> int:
    """Unlocked implementation; callers must hold :func:`_ingestion_lock`."""
    target = Path(file_path)
    persist_dir.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        return 0

    text = target.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return 0

    effective_tenant = _trusted_tenant_id(tenant_id)
    manifest = _load_manifest(persist_dir)
    source_key = str(target)
    content_hash = _content_hash(
        text,
        tenant_id=effective_tenant,
        owner_id=owner_id,
        acl=acl,
        department=department,
        allowed_roles=allowed_roles,
    )
    if manifest.get("source_hashes", {}).get(source_key) == content_hash:
        return len(manifest.get("sources", {}).get(source_key, []))
    doc = Document(
        text=text,
        metadata={
            "file_name": target.name,
            "file_path": str(target),
            "file_type": target.suffix,
        },
    )
    _attach_security_metadata(
        [doc], effective_tenant, acl, department, allowed_roles, owner_id
    )

    node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=[1024, 256], chunk_overlap=32)
    nodes = node_parser.get_nodes_from_documents([doc])
    _assign_deterministic_node_ids(nodes, effective_tenant)
    leaf_nodes = deduplicate_leaf_nodes(get_leaf_nodes(nodes), effective_tenant)

    docstore_path = persist_dir / "docstore.json"
    if docstore_path.exists():
        try:
            docstore = SimpleDocumentStore.from_persist_dir(persist_dir=str(persist_dir))
        except Exception:
            docstore = SimpleDocumentStore()
    else:
        docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)

    from src.agentic.rag.embedding import configure_embedding_model
    from src.agentic.rag.retriever import get_qdrant_vector_store

    qdrant_store = get_qdrant_vector_store()
    storage_context = (
        StorageContext.from_defaults(docstore=docstore, vector_store=qdrant_store)
        if qdrant_store is not None
        else StorageContext.from_defaults(docstore=docstore)
    )
    configure_embedding_model()

    sources = manifest.setdefault("sources", {})
    previous = {str(pid) for pid in sources.get(source_key, [])}
    new_ids = {str(node.id_) for node in leaf_nodes}
    stale_ids = sorted(previous - new_ids)
    sources[source_key] = sorted(new_ids)
    manifest.setdefault("source_hashes", {})[source_key] = content_hash
    _prune_docstore_nodes(docstore, stale_ids)
    _ = VectorStoreIndex(
        leaf_nodes,
        storage_context=storage_context,
        insert_batch_size=get_settings().ingestion_batch_size,
    )
    _atomic_persist_storage_context(storage_context, persist_dir)
    # Write the replacement vectors/docstore first; only then remove stale
    # points. This keeps a re-ingest queryable if deletion fails transiently.
    _delete_point_ids(qdrant_store, stale_ids)
    _save_manifest(persist_dir, manifest)
    return len(leaf_nodes)


def ingest_documents(
    raw_data_dir: Path | str | None = None,
    index_persist_dir: Path | str | None = None,
    *,
    tenant_id: str | None = None,
    acl: list[str] | None = None,
    department: str | None = None,
    allowed_roles: list[str] | None = None,
    owner_id: str | None = None,
) -> int:
    """Ingests documents, builds hierarchical chunks, and persists index.

    Security metadata comes only from trusted configuration (or an explicit
    pipeline argument), never from user-supplied tool data. Re-ingesting a
    source deletes its previously tracked -- now stale -- vector points.
    """
    settings = get_settings()
    persist_dir = (
        Path(index_persist_dir) if index_persist_dir else settings.data_dir / "index"
    )
    # Validate the immutable input set before acquiring the distributed write
    # lock. This keeps the deterministic empty-corpus failure observable even
    # when a production Redis lock backend is temporarily unavailable; no
    # mutation occurs in this preflight.
    if settings.is_strict_environment:
        preflight_dir = Path(raw_data_dir) if raw_data_dir else settings.data_dir / "raw"
        if not load_documents_from_dir(preflight_dir):
            raise RuntimeError(
                f"No ingestion documents found in {preflight_dir}. Refusing to seed fabricated "
                "sample knowledge outside development/test."
            )
    with _ingestion_lock(persist_dir):
        return _ingest_documents_locked(
            raw_data_dir,
            persist_dir,
            tenant_id=tenant_id,
            acl=acl,
            department=department,
            allowed_roles=allowed_roles,
            owner_id=owner_id,
        )


def _ingest_documents_locked(
    raw_data_dir: Path | str | None,
    persist_dir: Path,
    *,
    tenant_id: str | None = None,
    acl: list[str] | None = None,
    department: str | None = None,
    allowed_roles: list[str] | None = None,
    owner_id: str | None = None,
) -> int:
    """Unlocked implementation; callers must hold :func:`_ingestion_lock`."""
    settings = get_settings()
    data_dir = Path(raw_data_dir) if raw_data_dir else settings.data_dir / "raw"
    persist_dir.mkdir(parents=True, exist_ok=True)

    effective_tenant = _trusted_tenant_id(tenant_id)
    documents = load_documents_from_dir(data_dir)
    if not documents:
        if not _sample_data_allowed():
            raise RuntimeError(
                f"No ingestion documents found in {data_dir}. Refusing to seed fabricated "
                "sample knowledge outside development/test."
            )
        logger.info("No documents found in %s. Writing development-only sample knowledge.", data_dir)
        sample_doc = Document(
            text=(
                "# Enterprise Security & Execution Policy\n\n"
                "## 1. Code Execution Policy\n"
                "All Python execution must run within isolated sandboxes with a 30-second timeout.\n"
                "Bash execution is classified as high-risk and requires explicit Human-In-The-Loop approval.\n\n"
                "## 2. Data Protection\n"
                "Customer PII including email addresses, phone numbers, and API tokens must never be logged or sent "
                "to external non-approved APIs. All outputs must be sanitized before presentation."
            ),
            metadata={"file_name": "sample_security_policy.md"},
        )
        documents = [sample_doc]

    _attach_security_metadata(
        documents, effective_tenant, acl, department, allowed_roles, owner_id
    )

    # Hierarchical Node Parser: 1024 parent chunk, 256 child chunk
    node_parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[1024, 256],
        chunk_overlap=32,
    )
    nodes = node_parser.get_nodes_from_documents(documents)
    _assign_deterministic_node_ids(nodes, effective_tenant)

    leaf_nodes = deduplicate_leaf_nodes(get_leaf_nodes(nodes), effective_tenant)

    # Setup docstore and storage context
    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)

    from src.agentic.rag.retriever import get_qdrant_vector_store

    qdrant_store = get_qdrant_vector_store()
    if qdrant_store is not None:
        storage_context = StorageContext.from_defaults(
            docstore=docstore, vector_store=qdrant_store
        )
        logger.info(
            "Using QdrantVectorStore with HNSW on-disk mmap and INT8 Scalar Quantization for ingestion."
        )
    else:
        storage_context = StorageContext.from_defaults(docstore=docstore)

    # Embedding model configuration -- shared with retrieval, fail-closed in production.
    from src.agentic.rag.embedding import configure_embedding_model

    configure_embedding_model()

    # Delete stale vectors for every source being re-ingested. New IDs replace
    # the manifest entry; IDs that disappeared from the source are removed.
    manifest = _load_manifest(persist_dir)
    sources = manifest.setdefault("sources", {})
    source_hashes = manifest.setdefault("source_hashes", {})
    new_ids_by_source: dict[str, set[str]] = {}
    for node in leaf_nodes:
        source_key = str(
            node.metadata.get("file_path") or node.metadata.get("file_name") or "unknown"
        )
        new_ids_by_source.setdefault(source_key, set()).add(str(node.id_))
    for document in documents:
        source_key = str(
            document.metadata.get("file_path") or document.metadata.get("file_name") or "unknown"
        )
        source_hashes[source_key] = _content_hash(
            document.text,
            tenant_id=effective_tenant,
            owner_id=owner_id,
            acl=acl,
            department=department,
            allowed_roles=allowed_roles,
        )

    stale_ids: list[str] = []
    for source_key, new_ids in new_ids_by_source.items():
        previous = {str(pid) for pid in sources.get(source_key, [])}
        stale_ids.extend(sorted(previous - new_ids))
        sources[source_key] = sorted(new_ids)

    # A full rescan is authoritative for every source under the scanned root:
    # files deleted (or emptied) since the previous run disappear from
    # ``new_ids_by_source`` but their manifest entry and vectors would
    # otherwise survive forever.
    scanned_root = data_dir.resolve()
    removed_sources: list[str] = []
    for source_key in list(sources):
        if source_key in new_ids_by_source:
            continue
        try:
            source_path = Path(source_key).resolve()
            source_path.relative_to(scanned_root)
        except (OSError, ValueError, RuntimeError):
            continue
        removed_sources.append(source_key)
        stale_ids.extend(str(pid) for pid in sources.pop(source_key, []))
        source_hashes.pop(source_key, None)
    if removed_sources:
        try:
            from src.agentic.rag.kg import get_knowledge_graph_store

            kg_store = get_knowledge_graph_store()
            for source_key in removed_sources:
                kg_store.delete_source(source_key)
        except Exception as exc:
            logger.debug("Knowledge graph stale-source cleanup skipped: %s", exc)

    # Build Vector Store Index over leaf nodes
    _ = VectorStoreIndex(
        leaf_nodes,
        storage_context=storage_context,
        insert_batch_size=settings.ingestion_batch_size,
    )

    _atomic_persist_storage_context(storage_context, persist_dir)
    # New vectors are durable before stale IDs are removed, avoiding a window
    # where a source disappears from the index during a re-ingest.
    _delete_point_ids(qdrant_store, stale_ids)
    _save_manifest(persist_dir, manifest)

    # Index Knowledge Graph triples from documents
    if settings.enable_knowledge_graph:
        try:
            from src.agentic.rag.kg import get_knowledge_graph_store

            kg = get_knowledge_graph_store()
            total_triples = 0
            for doc in documents:
                file_name = (
                    doc.metadata.get("file_name", "doc") if hasattr(doc, "metadata") else "doc"
                )
                total_triples += kg.index_text(
                    doc.text,
                    source_doc=file_name,
                    metadata={
                        "tenant_id": doc.metadata.get("tenant_id"),
                        "department": doc.metadata.get("department"),
                        "allowed_roles": doc.metadata.get("allowed_roles"),
                        "acl": doc.metadata.get("acl"),
                    },
                )
            logger.info(
                "Successfully extracted and indexed %s triples into Knowledge Graph.",
                total_triples,
            )
        except Exception as e:
            logger.debug("Knowledge graph indexing note: %s", e)

    logger.info(
        "Successfully ingested %s documents, %s total nodes (%s leaf nodes).",
        len(documents),
        len(nodes),
        len(leaf_nodes),
    )
    return len(leaf_nodes)
