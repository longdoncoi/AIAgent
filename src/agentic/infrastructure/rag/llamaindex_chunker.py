"""LlamaIndex HierarchicalNodeParser + deterministic UUIDv5 IDs + ACL non-widening."""

from __future__ import annotations

import hashlib
import uuid

from llama_index.core import Document
from llama_index.core.node_parser import HierarchicalNodeParser
from llama_index.core.schema import NodeRelationship

from src.agentic.ports.rag import ChunkRecord

_NODE_ID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def deterministic_node_id(
    *,
    tenant_id: str,
    source_key: str,
    level: str,
    position: int,
    text: str,
) -> str:
    """Stable UUIDv5 point ID safe for Qdrant (discriminates parent vs leaf & position)."""
    normalized = " ".join(text.split())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    seed = f"{tenant_id}\x00{source_key}\x00{level}\x00{position}\x00{digest}"
    return str(uuid.uuid5(_NODE_ID_NAMESPACE, seed))


def apply_acl_non_widening(
    *,
    tenant_id: str,
    explicit_acl: list[str] | None,
    stored_acl: list[str] | None,
    explicit_department: str | None,
    stored_department: str | None,
    explicit_roles: list[str] | None,
    stored_roles: list[str] | None,
    explicit_owner: str | None,
    stored_owner: str | None,
    stored_precedence: bool = True,
) -> dict[str, object]:
    """Preserve narrower stored CDC ACLs during full rescans (never widen silently)."""
    if stored_precedence:
        acl = list(stored_acl or explicit_acl or [tenant_id])
        dept = str(stored_department or explicit_department or "*").lower()
        roles = sorted(set(stored_roles or explicit_roles or ["*"]))
        owner = stored_owner if stored_owner is not None else explicit_owner
    else:
        acl = list(explicit_acl or stored_acl or [tenant_id])
        dept = str(explicit_department or stored_department or "*").lower()
        roles = sorted(set(explicit_roles or stored_roles or ["*"]))
        owner = explicit_owner if explicit_owner is not None else stored_owner
    result: dict[str, object] = {
        "tenant_id": tenant_id,
        "acl": acl,
        "department": dept,
        "allowed_roles": roles,
    }
    if owner is not None:
        result["owner_id"] = owner
    return result


class LlamaIndexHierarchicalChunker:
    """Clean wrapper over LlamaIndex's public HierarchicalNodeParser API."""

    def __init__(self, *, parent_size: int = 1024, child_size: int = 256, overlap: int = 32) -> None:
        self._parser = HierarchicalNodeParser.from_defaults(
            chunk_sizes=[parent_size, child_size],
            chunk_overlap=overlap,
        )

    def chunk_document(
        self,
        text: str,
        *,
        source_key: str,
        tenant_id: str,
        metadata: dict[str, object],
    ) -> list[ChunkRecord]:
        doc_meta = {**metadata, "tenant_id": tenant_id, "source": source_key, "file_name": source_key}
        doc = Document(text=text, metadata=doc_meta)
        nodes = self._parser.get_nodes_from_documents([doc])

        referenced_parents: set[str] = set()
        for node in nodes:
            parent_rel = node.relationships.get(NodeRelationship.PARENT)
            if parent_rel is not None:
                items = parent_rel if isinstance(parent_rel, list) else [parent_rel]
                for rel in items:
                    referenced_parents.add(str(rel.node_id))

        id_map: dict[str, str] = {}
        meta_flags: list[tuple[bool, str]] = []
        for idx, node in enumerate(nodes):
            is_parent = bool(node.relationships.get(NodeRelationship.CHILD)) or str(node.node_id) in referenced_parents
            level = "parent" if is_parent else "leaf"
            stable_id = deterministic_node_id(
                tenant_id=tenant_id,
                source_key=source_key,
                level=level,
                position=idx,
                text=node.get_content(),
            )
            id_map[str(node.node_id)] = stable_id
            meta_flags.append((is_parent, stable_id))

        records: list[ChunkRecord] = []
        for node, (is_parent, stable_id) in zip(nodes, meta_flags, strict=True):
            parent_rel = node.relationships.get(NodeRelationship.PARENT)
            mapped_parent: str | None = None
            if parent_rel is not None and not isinstance(parent_rel, list):
                mapped_parent = id_map.get(str(parent_rel.node_id))
            chunk_meta = {**doc_meta, "doc_id": stable_id, "is_parent": is_parent}
            if mapped_parent:
                chunk_meta["parent_id"] = mapped_parent
            records.append(
                ChunkRecord(
                    node_id=stable_id,
                    text=node.get_content(),
                    metadata=chunk_meta,
                    parent_id=mapped_parent,
                    is_parent=is_parent,
                )
            )
        return records
