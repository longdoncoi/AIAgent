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

from llama_index.core import (
    Document,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.indices.base import BaseIndex
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.schema import BaseNode
from llama_index.core.storage.docstore import SimpleDocumentStore

from src.agentic.core.config import get_settings
from src.agentic.rag.docstore import delete_docstore_nodes_from_redis
from src.agentic.rag.ingest_persist import (
    delete_point_ids as _delete_point_ids,
)
from src.agentic.rag.ingest_persist import (
    persist_ingest_index,
)
from src.agentic.rag.ingest_persist import (
    refuse_pod_local_index_in_strict as _refuse_pod_local_index_in_strict,
)
from src.agentic.rag.local_store import (
    atomic_persist_storage_context as _atomic_persist_storage_context,
)
from src.agentic.rag.local_store import (
    load_local_storage_context,
    local_vector_store,
    prune_index_nodes,
    prune_index_struct,
)
from src.agentic.rag.local_store import (
    prune_docstore_nodes as _prune_docstore_nodes,
)
from src.agentic.rag.security_metadata import (
    _store_document_security,
)
from src.agentic.rag.security_metadata import (
    assign_deterministic_node_ids as _assign_deterministic_node_ids,
)
from src.agentic.rag.security_metadata import (
    attach_security_metadata as _attach_security_metadata,
)
from src.agentic.rag.security_metadata import (
    document_source_key as _document_source_key,
)

logger = logging.getLogger(__name__)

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
    heartbeat_stop = threading.Event()
    heartbeat_thread: threading.Thread | None = None
    lock_ttl = int(settings.rag_ingestion_lock_ttl_seconds)
    try:
        from src.agentic.core.redis import get_redis_client

        redis_client = (
            get_redis_client(settings.redis_state_url)
            if settings.redis_state_url
            else None
        )
        digest = hashlib.sha256(str(persist_dir.resolve()).encode()).hexdigest()[:24]
        redis_lock_key = f"agentic:rag:ingestion:lock:{digest}"
        if redis_client is not None:
            lock_timeout = float(settings.rag_ingestion_lock_timeout_seconds)
            deadline = time.monotonic() + lock_timeout
            while time.monotonic() < deadline:
                if redis_client.set(redis_lock_key, redis_lock_token, nx=True, ex=lock_ttl):
                    break
                time.sleep(0.1)
            else:
                raise TimeoutError("Timed out acquiring the shared RAG ingestion lock")
        elif settings.is_strict_environment:
            raise RuntimeError("Strict RAG ingestion requires state Redis locking")
        if redis_client is not None and redis_lock_key:
            # The lock TTL is deliberately short so a dead pod cannot block
            # ingestion forever. A heartbeat keeps a long re-embedding run
            # from losing the lock mid-write.
            lock_client: Any = redis_client
            heartbeat_script = (
                "if redis.call('get', KEYS[1]) == ARGV[1] "
                "then return redis.call('pexpire', KEYS[1], ARGV[2]) else return 0 end"
            )
            heartbeat_interval = max(1.0, lock_ttl / 3.0)

            def _renew_ingestion_lock() -> None:
                while not heartbeat_stop.wait(heartbeat_interval):
                    try:
                        renewed = lock_client.eval(
                            heartbeat_script,
                            1,
                            redis_lock_key,
                            redis_lock_token,
                            lock_ttl * 1000,
                        )
                    except Exception:
                        logger.warning(
                            "RAG ingestion lock heartbeat failed", exc_info=True
                        )
                        continue
                    if not renewed:
                        logger.warning(
                            "RAG ingestion lock was lost; stopping heartbeat."
                        )
                        return

            heartbeat_thread = threading.Thread(
                target=_renew_ingestion_lock,
                name="rag-ingestion-lock-heartbeat",
                daemon=True,
            )
            heartbeat_thread.start()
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
        heartbeat_stop.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=5.0)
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
    fail loudly instead of silently seeding a hardcoded policy document. The
    flag is resolved by ``Settings`` (default true only for non-strict
    profiles), so this function has no environment-specific branch.
    """
    return bool(getattr(get_settings(), "allow_sample_rag_data", False))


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
    if settings.redis_state_url:
        try:
            from src.agentic.core.redis import get_redis_client

            client = get_redis_client(settings.redis_state_url)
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


def _delete_docstore_nodes_from_redis(persist_dir: Path, point_ids: list[str]) -> None:
    """Remove deleted nodes from the shared docstore when this pod lacks files."""
    delete_docstore_nodes_from_redis(persist_dir, point_ids, get_settings())


def _save_manifest(persist_dir: Path, manifest: dict[str, Any]) -> None:
    """Persist the source-file -> point-ID manifest atomically."""
    settings = get_settings()
    if settings.redis_state_url:
        try:
            from src.agentic.core.redis import get_redis_client

            client = get_redis_client(settings.redis_state_url)
            key = "agentic:rag:manifest:v1:" + hashlib.sha256(
                str(persist_dir.resolve()).encode("utf-8")
            ).hexdigest()[:24]
            if client is None:
                raise RuntimeError("state Redis unavailable")
            # The manifest is authoritative provenance: expiring it while
            # vectors survive turns every source into an orphan that can no
            # longer be re-ingested or deleted. Persist it without a TTL.
            client.set(
                key,
                json.dumps(manifest, ensure_ascii=False, sort_keys=True),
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


def _drain_pending_delete_ids(manifest: dict[str, Any], current_ids: list[str]) -> list[str]:
    """Combine current stale IDs with any prior failed deletions from manifest."""
    raw_pending = manifest.pop("pending_delete_ids", [])
    pending = [str(pid) for pid in raw_pending] if isinstance(raw_pending, list) else []
    return list(dict.fromkeys([*pending, *current_ids]))


def _record_pending_delete_ids(manifest: dict[str, Any], failed_ids: list[str]) -> None:
    """Persist failed point deletions so manifest never forgets orphan vectors."""
    if not failed_ids:
        return
    existing = manifest.get("pending_delete_ids")
    merged = list(dict.fromkeys([*(existing if isinstance(existing, list) else []), *failed_ids]))
    manifest["pending_delete_ids"] = merged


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
    sources = manifest.get("sources", {})
    source_hashes = manifest.get("source_hashes", {})
    document_security = manifest.get("document_security")
    # Historical manifests recorded bare file names while callers pass the
    # full path. Only that direction is aliased: expanding a requested full
    # path to its basename would delete same-named files from sibling dirs.
    requested = str(source_key)
    base_name = Path(requested).name
    if base_name == requested:
        aliases = [
            key
            for key in sources
            if key == requested or Path(str(key)).name == base_name == str(key)
        ]
    else:
        aliases = [key for key in sources if key == requested]
    if requested not in aliases:
        aliases.append(requested)
    removed_sources = [key for key in aliases if key in sources]
    point_ids: list[str] = []
    for key in removed_sources:
        point_ids.extend(str(pid) for pid in sources.pop(key, []))
        source_hashes.pop(key, None)
        if isinstance(document_security, dict):
            document_security.pop(key, None)
    if isinstance(document_security, dict):
        for key in [requested, *aliases]:
            document_security.pop(key, None)
    store = vector_store
    if store is None:
        from src.agentic.rag.retriever import get_qdrant_vector_store

        store = get_qdrant_vector_store()
    local_context: StorageContext | None = None
    all_delete_ids = _drain_pending_delete_ids(manifest, point_ids)
    if store is None and all_delete_ids:
        local_context = load_local_storage_context(persist_dir)
        store = local_vector_store(local_context)
    if not _delete_point_ids(store, all_delete_ids):
        _record_pending_delete_ids(manifest, all_delete_ids)
    if tenant_id:
        _delete_source_by_payload_filter(
            store,
            tenant_id=tenant_id.strip().lower(),
            file_path=requested,
        )

    docstore_path = persist_dir / "docstore.json"
    if point_ids and (local_context is not None or docstore_path.exists()):
        try:
            if local_context is None:
                docstore = SimpleDocumentStore.from_persist_dir(
                    persist_dir=str(persist_dir)
                )
                local_context = load_local_storage_context(
                    persist_dir, docstore=docstore
                )
            _prune_docstore_nodes(local_context.docstore, point_ids)
            prune_index_nodes(local_context, point_ids)
            _atomic_persist_storage_context(local_context, persist_dir)
        except Exception as exc:
            logger.warning("Could not prune docstore during delete_source: %s", exc)
    _delete_docstore_nodes_from_redis(persist_dir, point_ids)

    _save_manifest(persist_dir, manifest)
    try:
        from src.agentic.rag.kg import get_knowledge_graph_store

        kg = get_knowledge_graph_store()
        for key in removed_sources or [requested]:
            kg.delete_source(key, tenant_id=tenant_id)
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
    doc = Document(
        text=text,
        metadata={
            "file_name": target.name,
            "file_path": str(target),
            "file_type": target.suffix,
        },
    )
    _attach_security_metadata(
        [doc],
        effective_tenant,
        acl,
        department,
        allowed_roles,
        owner_id,
        stored_security=manifest.get("document_security"),
        stored_precedence=False,
    )
    content_hash = _content_hash(
        text,
        tenant_id=str(doc.metadata.get("tenant_id") or effective_tenant),
        owner_id=doc.metadata.get("owner_id"),
        acl=doc.metadata.get("acl"),
        department=doc.metadata.get("department"),
        allowed_roles=doc.metadata.get("allowed_roles"),
    )
    if manifest.get("source_hashes", {}).get(source_key) == content_hash:
        return len(manifest.get("sources", {}).get(source_key, []))
    _store_document_security(manifest, doc.metadata)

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

    settings = get_settings()
    qdrant_store = get_qdrant_vector_store()
    if settings.enable_qdrant and qdrant_store is None:
        # Persisting an in-memory StorageContext here would silently drop every
        # dense vector for this delta while claiming the ingestion succeeded.
        raise RuntimeError(
            "Qdrant is enabled but the vector store is unavailable; refusing to "
            "ingest without dense vectors."
        )
    if qdrant_store is None:
        _refuse_pod_local_index_in_strict(settings)
    storage_context = (
        StorageContext.from_defaults(docstore=docstore, vector_store=qdrant_store)
        if qdrant_store is not None
        else load_local_storage_context(persist_dir, docstore=docstore)
    )
    configure_embedding_model()

    sources = manifest.setdefault("sources", {})
    previous = {str(pid) for pid in sources.get(source_key, [])}
    new_ids = {str(node.id_) for node in leaf_nodes}
    stale_ids = sorted(previous - new_ids)
    delete_ids = [pid for pid in _drain_pending_delete_ids(manifest, stale_ids) if pid not in new_ids]
    sources[source_key] = sorted(new_ids)
    manifest.setdefault("source_hashes", {})[source_key] = content_hash
    _prune_docstore_nodes(docstore, stale_ids)
    index: BaseIndex[Any]
    if qdrant_store is not None:
        index = VectorStoreIndex(
            leaf_nodes,
            storage_context=storage_context,
            insert_batch_size=get_settings().ingestion_batch_size,
        )
        index_struct = getattr(index, "index_struct", None)
        if index_struct is not None and prune_index_struct(index_struct, stale_ids):
            storage_context.index_store.add_index_struct(index_struct)
        _atomic_persist_storage_context(storage_context, persist_dir)
        # Write the replacement vectors/docstore first; only then remove stale
        # remote points. This keeps a re-ingest queryable if deletion fails
        # transiently.
        if not _delete_point_ids(qdrant_store, delete_ids):
            _record_pending_delete_ids(manifest, delete_ids)
    else:
        # Reuse the persisted local index instead of persisting a fresh vector
        # store that contains only this delta document.
        try:
            index = load_index_from_storage(storage_context)
        except Exception:
            index = VectorStoreIndex(
                leaf_nodes,
                storage_context=storage_context,
                insert_batch_size=get_settings().ingestion_batch_size,
            )
        else:
            index.insert_nodes(leaf_nodes)
        index_struct = getattr(index, "index_struct", None)
        if index_struct is not None and prune_index_struct(index_struct, stale_ids):
            storage_context.index_store.add_index_struct(index_struct)
        # The local vector store is part of the persisted files, so stale
        # vectors must be removed before the atomic persist (unlike Qdrant,
        # where the remote delete happens after the docstore is durable).
        if not _delete_point_ids(local_vector_store(storage_context), delete_ids):
            _record_pending_delete_ids(manifest, delete_ids)
        _atomic_persist_storage_context(storage_context, persist_dir)
    _save_manifest(persist_dir, manifest)

    if get_settings().enable_knowledge_graph:
        try:
            from src.agentic.rag.kg import get_knowledge_graph_store

            kg = get_knowledge_graph_store()
            # Remove triples that the edited document no longer supports before
            # adding the new ones, otherwise stale facts survive the CDC update.
            kg.delete_source(source_key, tenant_id=effective_tenant)
            kg.index_text(
                text,
                source_doc=source_key,
                metadata={
                    "tenant_id": doc.metadata.get("tenant_id"),
                    "department": doc.metadata.get("department"),
                    "allowed_roles": doc.metadata.get("allowed_roles"),
                    "acl": doc.metadata.get("acl"),
                },
            )
        except Exception as exc:
            logger.debug("Knowledge graph CDC indexing skipped: %s", exc)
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

    manifest = _load_manifest(persist_dir)
    _attach_security_metadata(
        documents,
        effective_tenant,
        acl,
        department,
        allowed_roles,
        owner_id,
        stored_security=manifest.get("document_security"),
    )

    # Hierarchical Node Parser: 1024 parent chunk, 256 child chunk
    node_parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[1024, 256],
        chunk_overlap=32,
    )
    nodes = node_parser.get_nodes_from_documents(documents)
    _assign_deterministic_node_ids(nodes, effective_tenant)

    leaf_nodes = deduplicate_leaf_nodes(get_leaf_nodes(nodes), effective_tenant)

    from src.agentic.rag.retriever import get_qdrant_vector_store

    qdrant_store = get_qdrant_vector_store()
    if settings.enable_qdrant and qdrant_store is None:
        raise RuntimeError(
            "Qdrant is enabled but the vector store is unavailable; refusing to "
            "ingest without dense vectors."
        )

    # Setup docstore and storage context. In local mode, load any existing
    # docstore first so documents previously CDC-ingested from outside
    # data_dir keep their parent/docstore nodes across full rescans.
    docstore_path = persist_dir / "docstore.json"
    if qdrant_store is None and docstore_path.exists():
        try:
            docstore = SimpleDocumentStore.from_persist_dir(
                persist_dir=str(persist_dir)
            )
        except (OSError, ValueError, KeyError, RuntimeError, TypeError):
            docstore = SimpleDocumentStore()
    else:
        docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)

    if qdrant_store is not None:
        storage_context = StorageContext.from_defaults(
            docstore=docstore, vector_store=qdrant_store
        )
        logger.info(
            "Using QdrantVectorStore with HNSW on-disk mmap and INT8 Scalar Quantization for ingestion."
        )
    else:
        _refuse_pod_local_index_in_strict(settings)
        # Reuse the persisted local index (vectors + index store) instead of a
        # fresh StorageContext: a fresh context starts with an empty vector
        # store, so persisting it would erase every unchanged file's vectors.
        storage_context = load_local_storage_context(persist_dir, docstore=docstore)

    # Embedding model configuration -- shared with retrieval, fail-closed in production.
    from src.agentic.rag.embedding import configure_embedding_model

    configure_embedding_model()

    # Delete stale vectors for every source being re-ingested. New IDs replace
    # the manifest entry; IDs that disappeared from the source are removed.
    sources = manifest.setdefault("sources", {})
    source_hashes = manifest.setdefault("source_hashes", {})
    previous_hashes = dict(source_hashes)
    new_ids_by_source: dict[str, set[str]] = {}
    for node in leaf_nodes:
        source_key = _document_source_key(node.metadata)
        new_ids_by_source.setdefault(source_key, set()).add(str(node.id_))
    unchanged_sources: set[str] = set()
    for document in documents:
        source_key = _document_source_key(document.metadata)
        doc_metadata = document.metadata
        _store_document_security(manifest, doc_metadata)
        new_hash = _content_hash(
            document.text,
            tenant_id=str(doc_metadata.get("tenant_id") or effective_tenant),
            owner_id=doc_metadata.get("owner_id"),
            acl=doc_metadata.get("acl"),
            department=doc_metadata.get("department"),
            allowed_roles=doc_metadata.get("allowed_roles"),
        )
        if previous_hashes.get(source_key) == new_hash and sources.get(source_key):
            unchanged_sources.add(source_key)
        source_hashes[source_key] = new_hash

    stale_ids: list[str] = []
    for source_key, new_ids in new_ids_by_source.items():
        if source_key in unchanged_sources:
            continue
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
        stored_security = manifest.get("document_security")
        if isinstance(stored_security, dict):
            stored_security.pop(source_key, None)
    if removed_sources:
        try:
            from src.agentic.rag.kg import get_knowledge_graph_store

            kg_store = get_knowledge_graph_store()
            for source_key in removed_sources:
                kg_store.delete_source(source_key, tenant_id=effective_tenant)
        except Exception as exc:
            logger.debug("Knowledge graph stale-source cleanup skipped: %s", exc)

    # Build Vector Store Index only over changed/new leaf nodes to avoid
    # re-embedding unchanged files on full rescans.
    nodes_to_embed = [
        node
        for node in leaf_nodes
        if _document_source_key(node.metadata) not in unchanged_sources
    ]
    all_stale_ids = _drain_pending_delete_ids(manifest, stale_ids)
    if qdrant_store is None and stale_ids:
        _prune_docstore_nodes(docstore, stale_ids)
    if not persist_ingest_index(
        storage_context=storage_context,
        persist_dir=persist_dir,
        qdrant_store=qdrant_store,
        nodes_to_embed=nodes_to_embed,
        stale_ids=all_stale_ids,
        batch_size=settings.ingestion_batch_size,
        index_factory=VectorStoreIndex,
    ):
        _record_pending_delete_ids(manifest, all_stale_ids)
    _save_manifest(persist_dir, manifest)

    # Index Knowledge Graph triples from documents
    if settings.enable_knowledge_graph:
        try:
            from src.agentic.rag.kg import get_knowledge_graph_store

            kg = get_knowledge_graph_store()
            total_triples = 0
            for doc in documents:
                source_key = _document_source_key(
                    doc.metadata if hasattr(doc, "metadata") else {}
                )
                # A re-ingested source may have dropped facts; clear its old
                # provenance before adding the current triples.
                kg.delete_source(source_key, tenant_id=effective_tenant)
                total_triples += kg.index_text(
                    doc.text,
                    source_doc=source_key,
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
