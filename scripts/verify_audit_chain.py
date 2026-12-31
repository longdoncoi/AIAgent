"""CLI script verifying the per-tenant HMAC-SHA256 chained audit log (v2)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agentic.application.container import build_container
from src.agentic.domain.config import load_settings


async def _run(tenant_id: str) -> int:
    settings = load_settings(service_role="maintenance")
    container = build_container(settings, role="maintenance")
    await container.start()
    try:
        ok, count, error = await container.audit.verify_chain(tenant_id=tenant_id)
        print(json.dumps({"ok": ok, "entries_checked": count, "error": error}))
        return 0 if ok else 1
    finally:
        await container.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify HMAC-SHA256 chained audit logs.")
    parser.add_argument("--tenant-id", default="default")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args.tenant_id)))


if __name__ == "__main__":
    main()
