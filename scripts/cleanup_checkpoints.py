"""CLI script pruning expired LTM entries using AIAgent v2 AppContainer."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agentic.application.container import build_container
from src.agentic.domain.config import load_settings


async def _run(ltm_days: int) -> int:
    settings = load_settings(service_role="maintenance")
    container = build_container(settings, role="maintenance")
    await container.start()
    try:
        assert container.ltm is not None
        return await container.ltm.prune_older_than(ltm_days)
    finally:
        await container.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prune expired long-term memory records.")
    parser.add_argument("--ltm-days", type=int, default=90)
    args = parser.parse_args()
    deleted = asyncio.run(_run(args.ltm_days))
    print(f"Pruned {deleted} expired LTM entries.")


if __name__ == "__main__":
    main()
