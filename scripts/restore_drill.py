"""Restore drill helper verifying v2 audit chain integrity after DB restore."""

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
        await container.audit.record(
            tenant_id=tenant_id,
            actor_id="restore-drill",
            event_type="restore_drill_probe",
            payload={"status": "verified"},
        )
        ok, count, err = await container.audit.verify_chain(tenant_id=tenant_id)
        print(json.dumps({"ok": ok, "entries_checked": count, "error": err}))
        return 0 if ok else 1
    finally:
        await container.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run restore drill audit-chain verification.")
    parser.add_argument("--tenant-id", default="default")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args.tenant_id)))


if __name__ == "__main__":
    main()
