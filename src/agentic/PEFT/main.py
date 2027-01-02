"""Uvicorn entrypoint for the standalone PEFT microservice."""

from __future__ import annotations

import uvicorn

from src.agentic.PEFT.app import create_app
from src.agentic.PEFT.config import load_settings


def main() -> None:
    cfg = load_settings()
    uvicorn.run(
        create_app(cfg),
        host=cfg.host,
        port=cfg.port,
        log_config=None,
    )


if __name__ == "__main__":
    main()
