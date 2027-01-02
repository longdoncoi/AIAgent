"""CLI script to ingest documents from data/raw/ using AIAgent v2 RAGService."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agentic.application.container import build_container
from src.agentic.domain.config import load_settings


async def _run(data_dir: str, tenant_id: str) -> int:
    settings = load_settings(service_role="maintenance")
    container = build_container(settings, role="maintenance")
    await container.start()
    try:
        assert container.rag_service is not None
        root = Path(data_dir)
        paths = await asyncio.to_thread(
            lambda: [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in {".md", ".txt"}]
        )
        total = 0
        for path in paths:
            text = await asyncio.to_thread(path.read_text, encoding="utf-8")
            total += await container.rag_service.ingest_text(
                text=text, source_key=path.name, tenant_id=tenant_id
            )
        return total
    finally:
        await container.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into v2 hybrid RAG (LlamaIndex + Qdrant)")
    parser.add_argument("--data-dir", type=str, default="data/raw")
    parser.add_argument("--index-dir", type=str, default="data/index")
    parser.add_argument("--tenant-id", type=str, default="public")
    args = parser.parse_args()
    count = asyncio.run(_run(args.data_dir, args.tenant_id))
    print(f"Ingestion completed successfully. {count} chunks indexed.")


if __name__ == "__main__":
    main()
