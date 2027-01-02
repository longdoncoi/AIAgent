"""Per-tenant tamper-evident HMAC-SHA256 chained audit log."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from typing import Any

from src.agentic.infrastructure.crypto import derive_subkey, hmac_sha256_hex, verify_hmac_hex
from src.agentic.infrastructure.persistence.postgres import PostgresManager

logger = logging.getLogger("agentic.audit")

GENESIS_HASH = "0" * 64


def _canonical_entry(
    *,
    tenant_id: str,
    chain_seq: int,
    actor_id: str,
    event_type: str,
    request_id: str,
    payload: dict[str, object],
    prev_hash: str,
) -> str:
    return json.dumps(
        {
            "tenant_id": tenant_id,
            "chain_seq": chain_seq,
            "actor_id": actor_id,
            "event_type": event_type,
            "request_id": request_id,
            "payload": payload,
            "prev_hash": prev_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _advisory_lock_id(tenant_id: str) -> int:
    digest = hashlib.sha256(f"audit:{tenant_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


class PostgresAuditLog:
    """Append-only per-tenant chained audit log serialized by pg_advisory_xact_lock."""

    def __init__(
        self,
        manager: PostgresManager,
        *,
        hmac_secret: str,
        key_id: str = "k1",
        previous_keys: dict[str, str] | None = None,
    ) -> None:
        self._pg = manager
        self._key_id = key_id
        self._keys: dict[str, bytes] = {
            key_id: derive_subkey(hmac_secret, "agentic.audit.chain.v3")
        }
        for old_kid, old_secret in (previous_keys or {}).items():
            self._keys[old_kid] = derive_subkey(old_secret, "agentic.audit.chain.v3")
        self._active_key = self._keys[key_id]

    async def record(
        self,
        *,
        tenant_id: str,
        actor_id: str,
        event_type: str,
        payload: dict[str, object],
        request_id: str = "",
        conn: Any | None = None,
    ) -> str:
        async def _write(active_conn: Any) -> tuple[int, str]:
            await active_conn.execute("SELECT pg_advisory_xact_lock(%s)", (_advisory_lock_id(tenant_id),))
            cur = await active_conn.execute(
                "SELECT chain_seq, entry_hash FROM audit_logs WHERE tenant_id = %s "
                "ORDER BY chain_seq DESC LIMIT 1",
                (tenant_id,),
            )
            prev = await cur.fetchone()
            next_seq = (int(prev["chain_seq"]) + 1) if prev else 1
            prev_hash = str(prev["entry_hash"]) if prev else GENESIS_HASH
            canonical = _canonical_entry(
                tenant_id=tenant_id,
                chain_seq=next_seq,
                actor_id=actor_id,
                event_type=event_type,
                request_id=request_id,
                payload=payload,
                prev_hash=prev_hash,
            )
            entry_hash = hmac_sha256_hex(self._active_key, canonical)
            await active_conn.execute(
                """
                INSERT INTO audit_logs (
                    tenant_id, chain_seq, actor_id, event_type, request_id,
                    payload, prev_hash, entry_hash, key_id
                ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)
                """,
                (
                    tenant_id,
                    next_seq,
                    actor_id,
                    event_type,
                    request_id,
                    json.dumps(payload, ensure_ascii=False),
                    prev_hash,
                    entry_hash,
                    self._key_id,
                ),
            )
            return next_seq, entry_hash

        if conn is not None:
            next_seq, entry_hash = await _write(conn)
        else:
            async with self._pg.pool.connection() as managed_conn, managed_conn.transaction():
                next_seq, entry_hash = await _write(managed_conn)
        # Log the ACTUAL chained DB hash (fixes v1 logging unchained hash).
        logger.info("audit event=%s tenant=%s seq=%s hash=%s", event_type, tenant_id, next_seq, entry_hash[:16])
        return entry_hash

    async def verify_chain(self, *, tenant_id: str, page_size: int = 500) -> tuple[bool, int, str | None]:
        """Verify tenant audit chain via bounded keyset pagination (no full-table fetchall OOM)."""
        expected_prev = GENESIS_HASH
        checked = 0
        last_seq = 0
        batch_limit = max(1, min(page_size, 5000))
        async with self._pg.pool.connection() as conn:
            while True:
                cur = await conn.execute(
                    "SELECT chain_seq, actor_id, event_type, request_id, payload, prev_hash, entry_hash, key_id "
                    "FROM audit_logs WHERE tenant_id = %s AND chain_seq > %s "
                    "ORDER BY chain_seq ASC LIMIT %s",
                    (tenant_id, last_seq, batch_limit),
                )
                rows = await cur.fetchall()
                if not rows:
                    break
                for row in rows:
                    checked += 1
                    row_seq = int(row["chain_seq"])
                    last_seq = row_seq
                    if row_seq != checked:
                        return False, checked, f"sequence gap at seq={row_seq} expected={checked}"
                    if str(row["prev_hash"]) != expected_prev:
                        return False, checked, f"broken prev_hash link at seq={checked}"
                    key = self._keys.get(str(row["key_id"]))
                    if key is None:
                        return False, checked, f"unknown key_id={row['key_id']!r} at seq={checked}"
                    canonical = _canonical_entry(
                        tenant_id=tenant_id,
                        chain_seq=checked,
                        actor_id=str(row["actor_id"]),
                        event_type=str(row["event_type"]),
                        request_id=str(row["request_id"]),
                        payload=dict(row["payload"] or {}),
                        prev_hash=expected_prev,
                    )
                    if not verify_hmac_hex(key, canonical, str(row["entry_hash"])):
                        return False, checked, f"HMAC mismatch at seq={checked}"
                    expected_prev = str(row["entry_hash"])
                if len(rows) < batch_limit:
                    break
        return True, checked, None


class InMemoryAuditLog:
    """Hermetic unit-test/local-dev chained audit log with identical HMAC format."""

    def __init__(self, *, hmac_secret: str = "dev-audit-secret", key_id: str = "k1") -> None:
        self._key_id = key_id
        self._key = derive_subkey(hmac_secret, "agentic.audit.chain.v3")
        self._rows: dict[str, list[dict[str, object]]] = {}

    async def record(
        self,
        *,
        tenant_id: str,
        actor_id: str,
        event_type: str,
        payload: dict[str, object],
        request_id: str = "",
        conn: Any | None = None,
    ) -> str:
        del conn
        chain = self._rows.setdefault(tenant_id, [])
        seq = len(chain) + 1
        prev_hash = str(chain[-1]["entry_hash"]) if chain else GENESIS_HASH
        canonical = _canonical_entry(
            tenant_id=tenant_id,
            chain_seq=seq,
            actor_id=actor_id,
            event_type=event_type,
            request_id=request_id,
            payload=payload,
            prev_hash=prev_hash,
        )
        entry_hash = hmac_sha256_hex(self._key, canonical)
        chain.append(
            {
                "chain_seq": seq,
                "actor_id": actor_id,
                "event_type": event_type,
                "request_id": request_id,
                "payload": dict(payload),
                "prev_hash": prev_hash,
                "entry_hash": entry_hash,
                "key_id": self._key_id,
            }
        )
        return entry_hash

    async def verify_chain(self, *, tenant_id: str) -> tuple[bool, int, str | None]:
        chain = self._rows.get(tenant_id, [])
        expected_prev = GENESIS_HASH
        for idx, row in enumerate(chain, start=1):
            if row["chain_seq"] != idx or row["prev_hash"] != expected_prev:
                return False, idx, f"broken link at seq={idx}"
            payload = row["payload"]
            canonical = _canonical_entry(
                tenant_id=tenant_id,
                chain_seq=idx,
                actor_id=str(row["actor_id"]),
                event_type=str(row["event_type"]),
                request_id=str(row["request_id"]),
                payload=dict(payload) if isinstance(payload, dict) else {},
                prev_hash=expected_prev,
            )
            if not verify_hmac_hex(self._key, canonical, str(row["entry_hash"])):
                return False, idx, f"HMAC mismatch at seq={idx}"
            expected_prev = str(row["entry_hash"])
        return True, len(chain), None

    def rows(self, tenant_id: str) -> Sequence[dict[str, object]]:
        return list(self._rows.get(tenant_id, ()))
