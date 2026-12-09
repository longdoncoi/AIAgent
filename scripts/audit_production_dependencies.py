"""Audit the frozen production dependency graph without scanning optional extras."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path


def main() -> None:
    """Export the production lock graph and audit its exact pinned artifacts."""
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="agentic-production-audit-") as temp_dir:
        requirements = Path(temp_dir) / "requirements.txt"
        subprocess.run(
            [
                "uv",
                "export",
                "--frozen",
                "--no-dev",
                "--no-emit-project",
                "--format",
                "requirements-txt",
                "--output-file",
                str(requirements),
            ],
            cwd=root,
            check=True,
        )
        subprocess.run(
            [
                "uv",
                "run",
                "--no-sync",
                "pip-audit",
                "--desc",
                "on",
                "--no-deps",
                "--disable-pip",
                "--requirement",
                str(requirements),
            ],
            cwd=root,
            check=True,
        )


if __name__ == "__main__":
    main()
