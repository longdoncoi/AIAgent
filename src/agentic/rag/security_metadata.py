"""Per-document security metadata and deterministic node identifiers.

These helpers live outside the ingestion orchestration module so the ACL
manifest and node-ID invariants stay independently testable. The manifest
records each document's effective ACL fields and full re-ingests reuse them,
which prevents a tenant-wide rescan from widening a narrow CDC ACL.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

from llama_index.core import Document
from llama_index.core.schema import BaseNode, NodeRelationship

# Dedicated namespace keeps generated IDs stable across processes and ingestion
# runs. A bare sha256 hex string is NOT a valid Qdrant point ID (uint64/UUID).
_NODE_ID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def document_source_key(metadata: object) -> str:
    """Canonical provenance key shared by vectors, docstore, manifest, and KG."""
    if not isinstance(metadata, dict):
        return "unknown"
    return str(metadata.get("file_path") or metadata.get("file_name") or "unknown")


def _security_record_from_metadata(metadata: object) -> dict[str, object]:
    """Capture a document's effective ACL fields for manifest persistence."""
    if not isinstance(metadata, dict):
        return {}
    acl = metadata.get("acl")
    roles = metadata.get("allowed_roles")
    record: dict[str, object] = {
        "acl": [str(item) for item in acl]
        if isinstance(acl, (list, tuple, set))
        else ([str(acl)] if acl is not None else []),
        "department": str(metadata.get("department") or "*").lower(),
        "allowed_roles": sorted(
            {str(item) for item in roles}
            if isinstance(roles, (list, tuple, set))
            else ({str(roles)} if roles is not None else {"*"})
        ),
    }
    if metadata.get("owner_id") is not None:
        record["owner_id"] = str(metadata["owner_id"])
    return record


def _normalized_source_path(value: str) -> str:
    try:
        resolved = str(Path(value).resolve())
    except (OSError, RuntimeError, ValueError):
        resolved = value
    return os.path.normcase(resolved)


def _find_stored_security(
    stored_security: object, metadata: object
) -> dict[str, object] | None:
    """Look up per-document security metadata by exact or resolved source path."""
    if not isinstance(stored_security, dict):
        return None
    source_key = document_source_key(metadata)
    direct = stored_security.get(source_key)
    if isinstance(direct, dict):
        return direct
    wanted = _normalized_source_path(source_key)
    for key, value in stored_security.items():
        if isinstance(value, dict) and _normalized_source_path(str(key)) == wanted:
            return value
    return None


def _store_document_security(manifest: dict[str, object], metadata: object) -> None:
    """Persist one document's effective ACL metadata into the manifest."""
    source_key = document_source_key(metadata)
    if not source_key or source_key == "unknown":
        return
    security_map = manifest.setdefault("document_security", {})
    if isinstance(security_map, dict):
        security_map[source_key] = _security_record_from_metadata(metadata)


def attach_security_metadata(
    documents: list[Document],
    tenant_id: str,
    acl: list[str] | None = None,
    department: str | None = None,
    allowed_roles: list[str] | None = None,
    owner_id: str | None = None,
    *,
    stored_security: object = None,
    stored_precedence: bool = True,
) -> None:
    """Stamp authoritative tenant/ACL/owner metadata onto documents (in place).

    When ``stored_security`` (the manifest's per-source ACL map) contains an
    entry for a document, that per-document ACL is authoritative for full
    re-ingests. A full re-ingest must never silently widen a narrow CDC ACL
    back to tenant-wide defaults. Incremental ingestion instead treats saved
    fields as fallbacks for values omitted from the CDC event while keeping
    explicit event values authoritative.
    """
    for doc in documents:
        metadata = dict(getattr(doc, "metadata", {}) or {})
        doc_tenant = str(metadata.pop("inferred_tenant_id", None) or tenant_id)
        saved = _find_stored_security(stored_security, metadata)
        saved_acl = saved.get("acl") if isinstance(saved, dict) else None
        saved_department = saved.get("department") if isinstance(saved, dict) else None
        saved_roles = saved.get("allowed_roles") if isinstance(saved, dict) else None
        saved_owner = saved.get("owner_id") if isinstance(saved, dict) else None
        valid_saved_acl = (
            list(saved_acl)
            if isinstance(saved_acl, (list, tuple)) and saved_acl
            else None
        )
        valid_saved_roles = (
            list(saved_roles)
            if isinstance(saved_roles, (list, tuple)) and saved_roles
            else None
        )
        explicit_acl = list(acl) if acl else None
        explicit_roles = list(allowed_roles) if allowed_roles else None
        if stored_precedence:
            metadata["acl"] = valid_saved_acl or explicit_acl or [doc_tenant]
            metadata["department"] = str(
                saved_department or department or "*"
            ).lower()
            metadata["allowed_roles"] = sorted(
                set(valid_saved_roles or explicit_roles or ["*"])
            )
            effective_owner = saved_owner if saved_owner is not None else owner_id
        else:
            metadata["acl"] = explicit_acl or valid_saved_acl or [doc_tenant]
            metadata["department"] = str(
                department or saved_department or "*"
            ).lower()
            metadata["allowed_roles"] = sorted(
                set(explicit_roles or valid_saved_roles or ["*"])
            )
            effective_owner = owner_id if owner_id is not None else saved_owner
        metadata["tenant_id"] = doc_tenant
        if effective_owner is not None:
            metadata["owner_id"] = effective_owner
        doc.metadata = metadata


def assign_deterministic_node_ids(nodes: list[BaseNode], tenant_id: str) -> None:
    """Assign stable UUIDv5 IDs and rewrite parent/child relationships.

    The hash key includes the node level (parent vs leaf) and the chunk
    position. Short documents produce parent and leaf nodes with identical
    text; without these discriminators both nodes collapsed to one UUID and
    the leaf became its own parent.
    """
    referenced_parent_ids: set[str] = set()
    for node in nodes:
        parent_rel = node.relationships.get(NodeRelationship.PARENT)
        parent_items = parent_rel if isinstance(parent_rel, list) else [parent_rel]
        for related in parent_items:
            parent_id = getattr(related, "node_id", None)
            if parent_id is not None:
                referenced_parent_ids.add(str(parent_id))

    id_map: dict[str, str] = {}
    for position, node in enumerate(nodes):
        file_key = str(
            node.metadata.get("file_path") or node.metadata.get("file_name") or ""
        )
        node_tenant = str(node.metadata.get("tenant_id") or tenant_id)
        node_content = " ".join(node.get_content().split())
        content_digest = hashlib.sha256(node_content.encode("utf-8")).hexdigest()
        is_parent = bool(
            node.relationships.get(NodeRelationship.CHILD)
        ) or str(node.id_) in referenced_parent_ids
        node_level = "parent" if is_parent else "leaf"
        start_idx = getattr(node, "start_char_idx", None)
        end_idx = getattr(node, "end_char_idx", None)
        if start_idx is not None and end_idx is not None:
            position_key = f"{start_idx}:{end_idx}"
        else:
            position_key = f"idx{position}"
        old_id = str(node.id_)
        new_id = str(
            uuid.uuid5(
                _NODE_ID_NAMESPACE,
                f"{node_tenant}:{file_key}:{node_level}:{position_key}:{content_digest}",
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


__all__ = [
    "assign_deterministic_node_ids",
    "attach_security_metadata",
    "document_source_key",
]
