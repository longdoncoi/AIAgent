"""Automated Disaster Recovery Restore & Integrity Verification Drill (AIAgent v2).

Supports:
- ``--smoke``: hermetic backup, SHA-256 sidecar verification, gzip restore into a
  scratch SQLite database, and HMAC-SHA256 audit-chain verification via v2
  ``InMemoryAuditLog``.
- ``--pg-dump`` + ``--target-db-uri``: verify SHA-256 sidecar and execute
  ``pg_restore --clean --if-exists`` against an isolated PostgreSQL target.
- ``--qdrant-snapshot``: verify SHA-256 sidecar for a Qdrant snapshot archive.
- ``--live`` (default when invoked with only ``--tenant-id``): verify the live
  PostgreSQL audit chain through the v2 maintenance container.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gzip
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agentic.application.container import build_container  # noqa: E402
from src.agentic.domain.config import load_settings  # noqa: E402
from src.agentic.infrastructure.persistence.audit import InMemoryAuditLog  # noqa: E402


def verify_sha256_sidecar(artifact_path: Path) -> bool:
    """Verify ``<artifact>.sha256`` matches actual artifact bytes."""
    sidecar = Path(f"{artifact_path}.sha256")
    if not artifact_path.exists() or not sidecar.exists():
        return False
    expected = sidecar.read_text(encoding="utf-8").strip().split()[0].lower()
    actual = hashlib.sha256(artifact_path.read_bytes()).hexdigest().lower()
    return actual == expected


async def _record_smoke_rows(tenant_id: str, secret: str) -> list[dict[str, object]]:
    audit = InMemoryAuditLog(hmac_secret=secret)
    await audit.record(
        tenant_id=tenant_id,
        actor_id="restore-drill",
        event_type="restore_drill_probe",
        payload={"status": "verified"},
    )
    return list(audit.rows(tenant_id))


async def _verify_smoke_rows(
    tenant_id: str, secret: str, rows: list[dict[str, object]]
) -> tuple[bool, int, str | None]:
    verifier = InMemoryAuditLog(hmac_secret=secret)
    verifier._rows[tenant_id] = rows
    return await verifier.verify_chain(tenant_id=tenant_id)


def run_sqlite_restore_smoke(tenant_id: str = "default") -> dict[str, object]:
    """Run a hermetic v2 backup/checksum/restore/audit-verify drill locally."""
    secret = "drill-secret-key-32-chars-minimum"
    rows = asyncio.run(_record_smoke_rows(tenant_id, secret))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        live_db = tmp_dir / "live_audit.db"
        with contextlib.closing(sqlite3.connect(live_db)) as conn:
            conn.execute(
                """
                CREATE TABLE audit_logs (
                    tenant_id TEXT NOT NULL,
                    chain_seq INTEGER NOT NULL,
                    actor_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL,
                    key_id TEXT NOT NULL
                )
                """
            )
            for row in rows:
                conn.execute(
                    "INSERT INTO audit_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        tenant_id,
                        int(str(row["chain_seq"])),
                        str(row["actor_id"]),
                        str(row["event_type"]),
                        str(row["request_id"]),
                        json.dumps(row["payload"], ensure_ascii=False),
                        str(row["prev_hash"]),
                        str(row["entry_hash"]),
                        str(row["key_id"]),
                    ),
                )
            conn.commit()

        gz_backup = tmp_dir / "audit.db.gz"
        gz_backup.write_bytes(gzip.compress(live_db.read_bytes()))
        digest = hashlib.sha256(gz_backup.read_bytes()).hexdigest()
        Path(f"{gz_backup}.sha256").write_text(f"{digest}  {gz_backup.name}\n", encoding="utf-8")

        if not verify_sha256_sidecar(gz_backup):
            raise RuntimeError("Backup SHA-256 verification failed during restore drill.")

        restored_db = tmp_dir / "restored_audit.db"
        restored_db.write_bytes(gzip.decompress(gz_backup.read_bytes()))
        restored_rows: list[dict[str, object]] = []
        with contextlib.closing(sqlite3.connect(restored_db)) as conn:
            cur = conn.execute(
                "SELECT chain_seq, actor_id, event_type, request_id, payload, prev_hash, entry_hash, key_id "
                "FROM audit_logs WHERE tenant_id = ? ORDER BY chain_seq ASC",
                (tenant_id,),
            )
            for rec in cur.fetchall():
                restored_rows.append(
                    {
                        "chain_seq": int(rec[0]),
                        "actor_id": str(rec[1]),
                        "event_type": str(rec[2]),
                        "request_id": str(rec[3]),
                        "payload": json.loads(str(rec[4])),
                        "prev_hash": str(rec[5]),
                        "entry_hash": str(rec[6]),
                        "key_id": str(rec[7]),
                    }
                )

    ok, count, err = asyncio.run(_verify_smoke_rows(tenant_id, secret, restored_rows))
    if not ok or count != 1:
        raise RuntimeError(f"Restored audit chain verification failed: count={count}, error={err}")
    return {"mode": "smoke", "checksum_verified": True, "audit_valid": ok, "records": count}


def run_pg_restore_drill(dump_path: Path, target_db_uri: str) -> dict[str, object]:
    """Verify PostgreSQL ``.dump.gz`` checksum and execute ``pg_restore`` against target URI."""
    if not verify_sha256_sidecar(dump_path):
        raise RuntimeError(f"Checksum sidecar missing or mismatch for {dump_path}")
    pg_restore_bin = shutil.which("pg_restore")
    if not pg_restore_bin:
        raise RuntimeError("pg_restore executable not found in PATH")
    with tempfile.TemporaryDirectory() as tmp:
        raw_dump = Path(tmp) / "restore.dump"
        raw_dump.write_bytes(gzip.decompress(dump_path.read_bytes()))
        subprocess.run(
            [
                pg_restore_bin,
                "--clean",
                "--if-exists",
                "--no-owner",
                "--no-privileges",
                "--dbname",
                target_db_uri,
                str(raw_dump),
            ],
            check=True,
        )
    return {"mode": "postgres", "dump": str(dump_path), "checksum_verified": True, "restored": True}


async def _run_live(tenant_id: str) -> int:
    settings = load_settings(service_role="maintenance")
    container = build_container(settings, role="maintenance")
    await container.start()
    try:
        await container.audit.record(
            tenant_id=tenant_id,
            actor_id="restore-drill",
            event_type="restore_drill_probe",
            payload={"status": "verified"},
        )
        ok, count, err = await container.audit.verify_chain(tenant_id=tenant_id)
        print(json.dumps({"mode": "live", "ok": ok, "entries_checked": count, "error": err}))
        return 0 if ok else 1
    finally:
        await container.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run disaster-recovery restore and audit-chain verification.")
    parser.add_argument("--smoke", action="store_true", help="Run hermetic SQLite + audit chain drill.")
    parser.add_argument("--live", action="store_true", help="Verify live Postgres audit chain via v2 container.")
    parser.add_argument("--pg-dump", type=Path, default=None, help="Path to .dump.gz backup archive.")
    parser.add_argument("--target-db-uri", default=None, help="Isolated target PostgreSQL URI for restore.")
    parser.add_argument("--qdrant-snapshot", type=Path, default=None, help="Path to Qdrant snapshot.")
    parser.add_argument("--tenant-id", default="default", help="Tenant ID for smoke/live audit verification.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.pg_dump and args.target_db_uri:
        print(json.dumps(run_pg_restore_drill(args.pg_dump, args.target_db_uri), indent=2))
        return 0
    if args.qdrant_snapshot:
        ok = verify_sha256_sidecar(args.qdrant_snapshot)
        print(json.dumps({"mode": "qdrant_verify", "checksum_verified": ok}, indent=2))
        return 0 if ok else 1
    if args.smoke:
        print(json.dumps(run_sqlite_restore_smoke(args.tenant_id), indent=2))
        return 0
    return asyncio.run(_run_live(args.tenant_id))


if __name__ == "__main__":
    raise SystemExit(main())
