"""CLI script to run or verify Alembic migrations (v2 pure SQLAlchemy baseline)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402

from src.agentic.domain.config import load_settings  # noqa: E402


def _alembic_cfg() -> Config:
    return Config(str(ROOT / "alembic.ini"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run or verify database migrations.")
    parser.add_argument("--check", action="store_true", help="Check Alembic head without modifying state.")
    args = parser.parse_args(argv)
    settings = load_settings()

    try:
        cfg = _alembic_cfg()
        if args.check:
            command.current(cfg, verbose=True)
            sys.exit(0)
        command.upgrade(cfg, "head")
        print("Database migration completed successfully.")
        sys.exit(0)
    except Exception as exc:
        print(f"ERROR: Database migrations failed: {exc}")
        if settings.is_strict or os.environ.get("STRICT_MIGRATION") == "true":
            sys.exit(1)
        print("[Dev/Test Mode] Non-production environment; migration check logged without hard exit.")
        sys.exit(0)


if __name__ == "__main__":
    main()
