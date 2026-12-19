"""FastMCP / MCPServer for Repository and File Operations (Port 9002)."""

import argparse
import asyncio
import contextlib
import os
import re
import time
from pathlib import Path
from typing import Any

import regex as safe_regex

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.execution_context import get_tool_execution_context
from src.agentic.tools.servers.security import current_mcp_tenant

# mcp>=2.0.0 exposes MCPServer; retain FastMCP import compatibility for legacy v1 deployments.
try:
    from mcp.server.mcpserver import MCPServer as FastMCP
    from mcp.server.mcpserver.exceptions import ResourceError
except ImportError:
    from mcp.server.fastmcp import FastMCP  # type: ignore

    ResourceError = PermissionError  # type: ignore[misc,assignment]

mcp = FastMCP(
    "repo_server",
    instructions="Provides tools to inspect, read, search, and edit files in the repository.",
)

IGNORED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    ".ruff_cache",
    "dist",
    "build",
}

# Writes are allowed ONLY in a dedicated scratch root; denylists cannot cover
# every sensitive path (.github/workflows, pyproject, agent instructions...).
WRITABLE_ROOTS = {"data/scratch"}
DENIED_READ_PATTERNS = {
    ".git", ".env", "data/memory", "data/index", "data/raw", "deploy",
    "configs/litellm_config.yaml", ".context", "evidence", "uv.lock",
}


_TENANT_PATH_RE = re.compile(r"^[a-z0-9_.-]{1,128}$")


def _current_tenant() -> str | None:
    """Resolve the authenticated tenant for this tool invocation."""
    tenant = current_mcp_tenant()
    if not tenant:
        context = get_tool_execution_context()
        tenant = context.tenant_id if context is not None else None
    cleaned = str(tenant or "").strip().lower()
    return cleaned if _TENANT_PATH_RE.fullmatch(cleaned) else None


def _is_strict() -> bool:
    return is_strict_env(get_settings())


def _get_workspace_root() -> Path:
    """Retrieves the canonical root directory of the workspace."""
    custom_root = os.environ.get("WORKSPACE_ROOT")
    if custom_root:
        return Path(custom_root).resolve()
    try:
        from src.agentic.core.config import get_settings

        return get_settings().project_root.resolve()
    except (ImportError, OSError, RuntimeError):
        return Path.cwd().resolve()


def _validate_safe_path(target_path: str, is_write: bool = False) -> Path:
    """Validates that a path stays strictly within workspace boundary (prevents Path Traversal)
    and enforces strict access control policies against system configuration tampering.
    """
    root = _get_workspace_root()
    tenant = _current_tenant()
    raw_path = Path(target_path)

    # Tenant scratch sandbox: keep the public tool contract (data/scratch) but
    # physically separate each tenant's writable tree. Rewrite on the *resolved*
    # candidate so ``data/tenants/../scratch`` (or an absolute shared-scratch
    # path) cannot escape into the cross-tenant shared directory.
    if tenant:
        resolved_candidate = (
            raw_path.resolve()
            if raw_path.is_absolute()
            else (root / raw_path).resolve()
        )
        scratch_root = (root / "data" / "scratch").resolve()
        if resolved_candidate == scratch_root or resolved_candidate.is_relative_to(
            scratch_root
        ):
            absolute_suffix = resolved_candidate.relative_to(scratch_root)
            raw_path = (
                Path("data") / "tenants" / tenant / "scratch" / absolute_suffix
            )

    path = (root / raw_path).resolve() if not raw_path.is_absolute() else raw_path.resolve()

    if not path.is_relative_to(root):
        raise PermissionError(
            f"Security Violation: Target path '{target_path}' escapes workspace boundary ('{root}')."
        )

    rel_posix = path.relative_to(root).as_posix()

    if rel_posix == "data/tenants" or rel_posix.startswith("data/tenants/"):
        if not tenant:
            raise PermissionError(
                "Security Violation: Tenant data access requires an authenticated tenant context."
            )
        expected_prefix = f"data/tenants/{tenant}/"
        if not rel_posix.startswith(expected_prefix):
            raise PermissionError(
                "Security Violation: Cross-tenant data access is forbidden."
            )

    if is_write:
        # A tenant-scoped caller may only write its own scratch tree. The
        # shared ``data/scratch`` root is for tenant-less local development;
        # allowing it alongside a tenant context would let one tenant write
        # into another tenant's view of the shared directory.
        allowed_roots = set() if tenant else set(WRITABLE_ROOTS)
        if tenant:
            allowed_roots.add(f"data/tenants/{tenant}/scratch")
        if _is_strict() and not tenant:
            raise PermissionError(
                "Security Violation: Tenant context is required for writes."
            )
        if not any(
            rel_posix == allowed or rel_posix.startswith(f"{allowed}/")
            for allowed in allowed_roots
        ):
            raise PermissionError(
                f"Security Violation: Writing to '{rel_posix}' is forbidden. "
                f"Writes are only allowed under {sorted(allowed_roots)}."
            )

    if any(
        rel_posix == denied or rel_posix.startswith(f"{denied}/")
        for denied in DENIED_READ_PATTERNS
    ) or (
        path.name != ".env.example"
        and (path.name == ".env" or path.name.startswith(".env.") or path.name == ".envrc")
    ):
        raise PermissionError(
            f"Security Violation: Direct access to secret file '{rel_posix}' is forbidden."
        )

    return path


def _validate_discovered_path(path: Path) -> Path:
    """Validate a directory entry before traversal or opening it.

    Validating only the caller-supplied root is insufficient: a symlink or
    junction below that root can resolve to a sensitive path outside the
    workspace.  Resolve every discovered entry and apply the same boundary and
    deny-list policy before using it.
    """
    return _validate_safe_path(str(path))


def list_files_core(directory: str = ".", max_depth: int = 3) -> str:
    """Lists repository directory tree up to max_depth."""
    try:
        base_path = _validate_safe_path(directory)
    except PermissionError as pe:
        return str(pe)

    if not base_path.exists():
        return f"Directory '{directory}' does not exist."

    results: list[str] = []

    def _walk(current: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            for item in sorted(current.iterdir()):
                if item.name in IGNORED_DIRS:
                    continue
                try:
                    safe_item = _validate_discovered_path(item)
                except (OSError, PermissionError):
                    # Do not disclose the target or descend into an unsafe
                    # symlink/junction.
                    continue
                rel_path = item.relative_to(base_path)
                prefix = "  " * (depth - 1)
                if safe_item.is_dir():
                    results.append(f"{prefix}[DIR]  {rel_path.as_posix()}/")
                    _walk(safe_item, depth + 1)
                else:
                    results.append(f"{prefix}[FILE] {rel_path.as_posix()}")
        except PermissionError:
            results.append(f"{'  ' * depth}[PERMISSION DENIED]")

    _walk(base_path, 1)
    return "\n".join(results) if results else "Directory is empty."


_MAX_READ_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB upper bound prevents pod OOM


def read_file_core(file_path: str, start_line: int = 1, end_line: int = 200) -> str:
    """Reads lines from a file with line numbers and bounded memory usage."""
    try:
        path = _validate_safe_path(file_path)
    except PermissionError as pe:
        return str(pe)

    if not path.is_file():
        return f"File '{file_path}' not found."

    try:
        if path.stat().st_size > _MAX_READ_FILE_BYTES:
            return (
                f"File '{file_path}' exceeds the {_MAX_READ_FILE_BYTES // (1024 * 1024)} MiB "
                "read size limit."
            )
        start_idx = max(0, start_line - 1)
        end_idx = max(start_idx, end_line)
        selected: list[str] = []
        total_lines = 0
        with open(path, encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f):
                total_lines = idx + 1
                if start_idx <= idx < end_idx:
                    selected.append(line.rstrip())
        numbered = [f"{start_idx + 1 + i:4d} | {line}" for i, line in enumerate(selected)]
        shown_end = min(total_lines, end_idx)
        header = f"File: {path.name} (Lines {start_line}-{shown_end} of {total_lines})\n"
        return header + "\n".join(numbered)
    except Exception as e:
        return f"Error reading file '{file_path}': {e}"


_NESTED_QUANTIFIER = re.compile(r"\([^)]*(?:[+*]|\|[^)]*)[^)]*\)[+*{]")
_MAX_MATCH_LINE_CHARS = 4000
_MAX_SEARCH_SECONDS = 10.0
_MAX_SEARCH_FILES = 5000
_MAX_SCRATCH_WRITE_BYTES = 1 * 1024 * 1024  # 1 MiB per file
_MAX_SCRATCH_QUOTA_BYTES = 50 * 1024 * 1024  # 50 MiB per scratch root


def _scratch_root_for(path: Path) -> Path | None:
    root = _get_workspace_root()
    tenant = current_mcp_tenant()
    candidate = (
        (root / "data" / "tenants" / tenant / "scratch").resolve()
        if tenant
        else (root / "data" / "scratch").resolve()
    )
    if path == candidate or path.is_relative_to(candidate):
        return candidate
    return None


def _dir_size_bytes(directory: Path) -> int:
    if not directory.exists():
        return 0
    total = 0
    for entry in directory.rglob("*"):
        if entry.is_file():
            with contextlib.suppress(OSError):
                total += entry.stat().st_size
    return total


def search_symbol_core(query: str, directory: str = ".") -> str:
    """Searches for regex/symbol across text files in directory with ReDoS protection."""
    if len(query) > 200:
        return "Search query rejected: exceeds maximum length of 200 characters."
    # Catastrophic-backtracking constructs (e.g. ``(a+)+$``) can hang the whole
    # MCP server. Reject them up front instead of relying on a length check.
    if _NESTED_QUANTIFIER.search(query) or query.count("|") > 32:
        return "Search query rejected: potentially catastrophic regular expression."

    try:
        base_path = _validate_safe_path(directory)
    except PermissionError as pe:
        return str(pe)

    if not base_path.exists():
        return f"Directory '{directory}' not found."

    try:
        pattern = safe_regex.compile(query, safe_regex.IGNORECASE)
    except safe_regex.error:
        # Fall back to escaped literal pattern if regex is malformed
        pattern = safe_regex.compile(safe_regex.escape(query), safe_regex.IGNORECASE)

    matches: list[str] = []
    deadline = time.monotonic() + _MAX_SEARCH_SECONDS
    scanned_files = 0

    for root, dirs, files in os.walk(base_path, followlinks=False):
        if time.monotonic() >= deadline or scanned_files >= _MAX_SEARCH_FILES:
            matches.append("... [Output truncated: search time/file budget reached]")
            return "\n".join(matches)
        safe_dirs: list[str] = []
        for directory_name in dirs:
            if directory_name in IGNORED_DIRS:
                continue
            try:
                _validate_discovered_path(Path(root) / directory_name)
            except (OSError, PermissionError):
                continue
            safe_dirs.append(directory_name)
        dirs[:] = safe_dirs
        for file in files:
            if time.monotonic() >= deadline or scanned_files >= _MAX_SEARCH_FILES:
                matches.append("... [Output truncated: search time/file budget reached]")
                return "\n".join(matches)
            scanned_files += 1
            file_path = Path(root) / file
            try:
                safe_file = _validate_discovered_path(file_path)
                if safe_file.stat().st_size > _MAX_READ_FILE_BYTES:
                    continue
                with open(safe_file, encoding="utf-8", errors="ignore") as f:
                    for line_num, line in enumerate(f, start=1):
                        if len(line) > _MAX_MATCH_LINE_CHARS:
                            continue
                        try:
                            matched = pattern.search(line, timeout=0.02)
                        except TimeoutError:
                            return "Search query rejected: regular expression exceeded the safe timeout."
                        if matched:
                            rel_path = file_path.relative_to(base_path)
                            matches.append(f"{rel_path.as_posix()}:{line_num}: {line.strip()}")
                            if len(matches) >= 50:
                                matches.append("... [Output truncated: match limit reached]")
                                return "\n".join(matches)
            except (OSError, TimeoutError, UnicodeError, ValueError):
                continue

    return "\n".join(matches) if matches else f"No matches found for '{query}'."


def write_file_core(file_path: str, content: str) -> str:
    """Writes content to a file, creating parent directories if needed, blocking protected paths."""
    try:
        path = _validate_safe_path(file_path, is_write=True)
    except PermissionError as pe:
        return str(pe)

    encoded_bytes = content.encode("utf-8")
    if len(encoded_bytes) > _MAX_SCRATCH_WRITE_BYTES:
        return (
            f"Permission Denied: write payload ({len(encoded_bytes)} bytes) exceeds "
            f"the {_MAX_SCRATCH_WRITE_BYTES} byte per-file limit."
        )
    scratch_root = _scratch_root_for(path)
    if scratch_root is not None:
        existing_size = path.stat().st_size if path.is_file() else 0
        used_bytes = _dir_size_bytes(scratch_root) - existing_size
        if used_bytes + len(encoded_bytes) > _MAX_SCRATCH_QUOTA_BYTES:
            return (
                f"Permission Denied: scratch quota exceeded "
                f"({_MAX_SCRATCH_QUOTA_BYTES // (1024 * 1024)} MiB limit)."
            )

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote {len(content)} bytes to '{file_path}'."
    except Exception as e:
        return f"Failed to write to '{file_path}': {e}"


@mcp.tool()
async def repo_list_files(directory: str = ".", max_depth: int = 3) -> str:
    """List directory tree up to max_depth."""
    return await asyncio.to_thread(list_files_core, directory, max_depth)


@mcp.tool()
async def repo_read_file(file_path: str, start_line: int = 1, end_line: int = 200) -> str:
    """Read a slice of lines from a file."""
    return await asyncio.to_thread(read_file_core, file_path, start_line, end_line)


@mcp.tool()
async def repo_search_symbol(query: str, directory: str = ".") -> str:
    """Search for a symbol or text pattern in files."""
    return await asyncio.to_thread(search_symbol_core, query, directory)


@mcp.tool()
async def repo_write_file(file_path: str, content: str) -> str:
    """Write or overwrite a file with given content."""
    return await asyncio.to_thread(write_file_core, file_path, content)


def read_repository_resource_core(file_path: str) -> str:
    """Validate workspace and policy boundaries before exposing a file as an MCP resource."""
    try:
        _validate_safe_path(file_path)
    except PermissionError as exc:
        raise ResourceError(str(exc)) from exc
    return read_file_core(file_path, start_line=1, end_line=2000)


def build_code_review_prompt_core(
    file_path: str, focus: str = "security and correctness"
) -> list[dict[str, str]]:
    """Build a structured code-review prompt grounded in a policy-checked file snippet."""
    snippet = read_file_core(file_path, start_line=1, end_line=400)
    return [
        {
            "role": "user",
            "content": (
                f"Review repository file '{file_path}' focusing on: {focus}.\n"
                "Verify correctness, path/RBAC enforcement, input validation, error handling, "
                "and concurrency safety.\n\n"
                f"{snippet}"
            ),
        }
    ]


def build_bug_triage_prompt_core(symptom: str, symbol: str = "") -> list[dict[str, str]]:
    """Build a structured bug-triage prompt optionally enriched by symbol search results."""
    sections = [
        f"Diagnose the reported symptom:\n{symptom.strip()}",
        "Identify root cause, affected call sites, and minimal safe remediation steps.",
    ]
    if symbol.strip():
        matches = search_symbol_core(symbol.strip(), directory="src")
        sections.append(f"Symbol matches for '{symbol.strip()}':\n{matches}")
    return [{"role": "user", "content": "\n\n".join(sections)}]


@mcp.resource(
    "repo://workspace/tree",
    name="workspace_tree",
    title="Repository Workspace Tree",
    description="Top-level directory structure of the workspace.",
    mime_type="text/plain",
)
async def repo_workspace_tree_resource() -> str:
    """Expose the top-level repository tree as an MCP resource."""
    return await asyncio.to_thread(list_files_core, ".", 2)


@mcp.resource(
    "repo://files/{+file_path}",
    name="repository_file",
    title="Repository File",
    description="Read-only repository file resource enforcing workspace and secret deny-list rules.",
    mime_type="text/plain",
)
async def repo_file_resource(file_path: str) -> str:
    """Expose a bounded, policy-checked repository file as an MCP resource template."""
    return await asyncio.to_thread(read_repository_resource_core, file_path)


@mcp.resource(
    "repo://config/policies",
    name="workspace_policies",
    title="Workspace Security Policies",
    description="Configured MCP tool risk classifications and agent allowlists.",
    mime_type="text/yaml",
)
async def repo_policies_resource() -> str:
    """Expose tool risk policies and allowlist configuration as an MCP resource."""
    return await asyncio.to_thread(read_repository_resource_core, "configs/policies.yaml")


@mcp.prompt(
    name="code_review",
    title="Code Review Prompt",
    description="Structured prompt for security and correctness review of a repository file.",
)
async def repo_code_review_prompt(
    file_path: str, focus: str = "security and correctness"
) -> list[dict[str, Any]]:
    """Prompt template for reviewing a repository file."""
    return await asyncio.to_thread(build_code_review_prompt_core, file_path, focus)


@mcp.prompt(
    name="bug_triage",
    title="Bug Triage Prompt",
    description="Structured prompt for triaging a defect using optional symbol lookup.",
)
async def repo_bug_triage_prompt(symptom: str, symbol: str = "") -> list[dict[str, Any]]:
    """Prompt template for diagnosing a bug across the repository."""
    return await asyncio.to_thread(build_bug_triage_prompt_core, symptom, symbol)


def main() -> None:
    from src.agentic.tools.servers.security import run_mcp_server

    parser = argparse.ArgumentParser(description="Repository MCP Server")
    parser.add_argument("--port", type=int, default=9002, help="Port to listen on")
    parser.add_argument(
        "--transport",
        type=str,
        default="stdio",
        choices=["stdio", "sse", "streamable-http"],
    )
    args = parser.parse_args()
    run_mcp_server(mcp, transport=args.transport, port=args.port)


if __name__ == "__main__":
    main()
