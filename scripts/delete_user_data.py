"""CLI script running idempotent RTBF erasure via AIAgent v2 RTBFService."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agentic.application.container import build_container
from src.agentic.domain.config import load_settings


async def _run(tenant_id: str, owner_id: str, dry_run: bool) -> dict[str, object]:
    settings = load_settings(service_role="maintenance")
    container = build_container(settings, role="maintenance")
    await container.start()
    try:
        assert container.rtbf_service is not None
        report = await container.rtbf_service.purge(
            tenant_id=tenant_id, owner_id=owner_id, dry_run=dry_run
        )
        return {"tenant_id": report.tenant_id, "owner_id": report.owner_id, "dry_run": report.dry_run, "counts": report.counts}
    finally:
        await container.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Purge all persisted user data (RTBF).")
    parser.add_argument("--tenant-id", required=True)
    parser.add_argument("--owner-id", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(_run(args.tenant_id, args.owner_id, args.dry_run)), indent=2))


if __name__ == "__main__":
    main()
