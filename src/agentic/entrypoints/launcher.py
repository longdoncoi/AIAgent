"""Fail-closed shell-less process launcher for production containers."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Sequence
from typing import NoReturn

_ALLOWLIST: dict[str, frozenset[str]] = {
    "api": frozenset({"src.agentic.entrypoints.http.app"}),
    "worker": frozenset({"src.agentic.entrypoints.worker.main"}),
    "temporal": frozenset({"src.agentic.entrypoints.temporal.worker"}),
    "a2a": frozenset({"src.agentic.entrypoints.a2a.server"}),
    "mcp": frozenset(
        {
            "src.agentic.entrypoints.mcp.code_exec_server",
            "src.agentic.entrypoints.mcp.repo_server",
            "src.agentic.entrypoints.mcp.web_search_server",
        }
    ),
}

_DEFAULTS: dict[str, tuple[str, str]] = {
    "api": ("API_MODULE", "src.agentic.entrypoints.http.app"),
    "worker": ("CHAT_WORKER_MODULE", "src.agentic.entrypoints.worker.main"),
    "temporal": ("TEMPORAL_WORKER_MODULE", "src.agentic.entrypoints.temporal.worker"),
    "a2a": ("A2A_SERVER_MODULE", "src.agentic.entrypoints.a2a.server"),
    "mcp": ("MCP_SERVER_MODULE", "src.agentic.entrypoints.mcp.code_exec_server"),
}


def _abort(msg: str) -> NoReturn:
    raise SystemExit(msg)


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0] not in _ALLOWLIST:
        _abort("usage: python -m src.agentic.entrypoints.launcher {api|worker|temporal|a2a|mcp}")
    mode = args[0]
    env_var, default_mod = _DEFAULTS[mode]
    module_name = os.environ.get(env_var, default_mod).strip()
    if module_name not in _ALLOWLIST[mode]:
        _abort(f"module is not allowlisted for {mode}: {module_name}")
    module = importlib.import_module(module_name)
    entry = getattr(module, "main", None)
    if not callable(entry):
        _abort(f"module has no callable main(): {module_name}")
    entry()


if __name__ == "__main__":
    main()
