"""L1 Interface FastAPI application package."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import FastAPI

    app: FastAPI

__all__ = ["app"]


def __getattr__(name: str) -> object:
    if name == "app":
        from src.agentic.api.main import app

        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
