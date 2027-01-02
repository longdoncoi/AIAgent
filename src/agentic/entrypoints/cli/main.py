"""Unified CLI entrypoint: verify-audit, rtbf-purge, ingest."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from src.agentic.application.container import build_container
from src.agentic.domain.config import load_settings


async def _run(args: argparse.Namespace) -> int:
    settings = load_settings(service_role="maintenance")
    container = build_container(settings, role="maintenance")
    await container.start()
    try:
        if args.command == "verify-audit":
            ok, count, error = await container.audit.verify_chain(tenant_id=args.tenant_id)
            print(json.dumps({"ok": ok, "entries_checked": count, "error": error}))
            return 0 if ok else 1
        if args.command == "rtbf-purge":
            assert container.rtbf_service is not None
            report = await container.rtbf_service.purge(
                tenant_id=args.tenant_id, owner_id=args.owner_id, dry_run=args.dry_run
            )
            print(json.dumps({"counts": report.counts, "dry_run": report.dry_run}))
            return 0
        if args.command == "ingest":
            assert container.rag_service is not None
            root = Path(args.data_dir)
            paths = await asyncio.to_thread(
                lambda: [
                    p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in {".md", ".txt"}
                ]
            )
            total = 0
            for path in paths:
                text = await asyncio.to_thread(path.read_text, encoding="utf-8")
                total += await container.rag_service.ingest_text(
                    text=text, source_key=path.name, tenant_id=args.tenant_id
                )
            print(json.dumps({"indexed_chunks": total, "tenant_id": args.tenant_id}))
            return 0
        return 1
    finally:
        await container.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="agentic-cli")
    sub = parser.add_subparsers(dest="command", required=True)

    va = sub.add_parser("verify-audit")
    va.add_argument("--tenant-id", required=True)

    rp = sub.add_parser("rtbf-purge")
    rp.add_argument("--tenant-id", required=True)
    rp.add_argument("--owner-id", required=True)
    rp.add_argument("--dry-run", action="store_true")

    ig = sub.add_parser("ingest")
    ig.add_argument("--data-dir", default="data/raw")
    ig.add_argument("--tenant-id", default="default")

    raise SystemExit(asyncio.run(_run(parser.parse_args())))


if __name__ == "__main__":
    main()
