"""Audit the frozen production + neural dependency graphs shipped in container images."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

# Single source of truth for temporary pip-audit exceptions.
# Keep aligned with .github/workflows/ci.yml pip-audit step (enforced by tests).
# Temporary exception: CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9 (MODERATE,
# published 2026-12-22T00:26Z) affects Pillow <= 13.0.0 (latest PyPI release).
# This repo never imports PIL/ImageMath (transitive via llama-index-core).
# Remove once Pillow > 13.0.0 ships.
PIP_AUDIT_IGNORES: tuple[str, ...] = ("CVE-2026-137940",)


def build_export_command(output_file: Path, *, include_neural: bool = True) -> list[str]:
    """Return the exact ``uv export`` command matching the runtime Docker images."""
    cmd = ["uv", "export", "--frozen", "--no-dev"]
    if include_neural:
        # Dockerfile.agent ships `--extra neural` (e.g. transformers, sentence-transformers).
        cmd.extend(["--extra", "neural"])
    cmd.extend(["--no-emit-project", "--format", "requirements-txt", "--output-file", str(output_file)])
    return cmd


def build_audit_command(requirements_file: Path, ignores: tuple[str, ...] = PIP_AUDIT_IGNORES) -> list[str]:
    """Return the exact ``pip-audit`` command with pinned-graph and exception flags."""
    cmd = ["uv", "run", "--no-sync", "pip-audit", "--desc", "on", "--no-deps", "--disable-pip"]
    for vuln in ignores:
        cmd.extend(["--ignore-vuln", vuln])
    cmd.extend(["--requirement", str(requirements_file)])
    return cmd


def main(argv: list[str] | None = None) -> int:
    """Export the production (+ neural) lock graph and audit its exact pinned artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-neural",
        action="store_true",
        help="Skip scanning the optional neural extra shipped in Dockerfile.agent.",
    )
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="agentic-production-audit-") as temp_dir:
        requirements = Path(temp_dir) / "requirements.txt"
        subprocess.run(
            build_export_command(requirements, include_neural=not args.no_neural),
            cwd=root,
            check=True,
        )
        subprocess.run(build_audit_command(requirements), cwd=root, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
