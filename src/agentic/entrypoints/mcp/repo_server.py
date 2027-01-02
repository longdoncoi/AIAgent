"""MCP v2 repo server (secret denylist, symlink guard, regex timeout search, scratch quota)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

import regex
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

from src.agentic.domain.config import load_settings
from src.agentic.domain.errors import AuthorizationError, DomainError, ValidationDomainError
from src.agentic.entrypoints.mcp.security import verify_mcp_caller
from src.agentic.infrastructure.security.policy import PolicyManager

_LIST_CAP = 5000
_MAX_MATCHES = 200
_MAX_FILE_READ_BYTES = 64_000
_MAX_SEARCH_FILE_BYTES = 512_000
_MAX_SCRATCH_FILE_BYTES = 1_048_576
_MAX_TENANT_SCRATCH_BYTES = 10 * 1_048_576
_DENIED_DIR_PARTS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", ".aws", ".ssh"})
_DENIED_FILENAMES = frozenset({".env", ".netrc", ".pypirc", "credentials", "secrets.json"})
_DENIED_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".kdbx", ".keystore"})


def _is_sensitive_path(rel_path: Path) -> bool:
    parts_lower = [part.lower() for part in rel_path.parts]
    if any(part in _DENIED_DIR_PARTS for part in parts_lower):
        return True
    name = rel_path.name.lower()
    if name in _DENIED_FILENAMES or name.startswith(".env.") or name.startswith("id_rsa") or name.startswith("id_ed25519"):
        return True
    return rel_path.suffix.lower() in _DENIED_SUFFIXES


def _safe_child(root: Path, relative_path: str, *, block_sensitive: bool = True) -> Path:
    if "\x00" in relative_path:
        raise AuthorizationError("Null byte in path is forbidden.")
    resolved_root = root.resolve()
    target = (resolved_root / relative_path).resolve()
    if not target.is_relative_to(resolved_root):
        raise AuthorizationError("Path traversal outside workspace root is forbidden.")
    rel = target.relative_to(resolved_root)
    if block_sensitive and _is_sensitive_path(rel):
        raise AuthorizationError(f"Access to sensitive path '{rel.as_posix()}' is forbidden.")
    return target


def _dir_size_bytes(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file() and not p.is_symlink())


def _search_files_sync(root: Path, target_dir: Path, raw_pattern: str) -> list[str]:
    try:
        compiled = regex.compile(raw_pattern, regex.IGNORECASE)
    except regex.error as exc:
        raise ValidationDomainError(f"Invalid search pattern: {exc}") from exc

    resolved_root = root.resolve()
    hits: list[str] = []
    for candidate in sorted(target_dir.rglob("*")):
        if candidate.is_symlink() or not candidate.is_file():
            continue
        resolved = candidate.resolve()
        if not resolved.is_relative_to(resolved_root):
            continue
        rel = resolved.relative_to(resolved_root)
        if _is_sensitive_path(rel):
            continue
        try:
            if resolved.stat().st_size > _MAX_SEARCH_FILE_BYTES:
                continue
            content = resolved.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(content.splitlines(), start=1):
            try:
                if compiled.search(line, timeout=0.05):
                    hits.append(f"{rel.as_posix()}:{lineno}: {line[:200]}")
                    if len(hits) >= _MAX_MATCHES:
                        return hits
            except TimeoutError:
                hits.append(f"{rel.as_posix()}:{lineno}: [search timed out]")
                return hits
    return hits


def create_repo_app(workspace_root: Path | None = None) -> FastAPI:
    cfg = load_settings(service_role="mcp")
    policy = PolicyManager(cfg.policies_path, strict=cfg.is_strict)
    root = (workspace_root or cfg.project_root).resolve()
    scratch_base = (cfg.data_dir / "scratch").resolve()
    quota_lock = asyncio.Lock()

    app = FastAPI(title="MCP v2 Repo Server", version="2.0.0")

    @app.exception_handler(DomainError)
    async def _err(request: Request, exc: DomainError) -> JSONResponse:
        del request
        return JSONResponse(status_code=exc.status_code, content=exc.to_problem(), media_type="application/problem+json")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "server": "repo"}

    @app.post("/mcp")
    async def mcp_call(
        body: dict[str, Any],
        x_service_name: str = Header(default=""),
        x_internal_token: str = Header(default=""),
        x_tenant_id: str = Header(default=""),
    ) -> dict[str, Any]:
        params = body.get("params") or {}
        tool_name = str(params.get("name", ""))
        args = dict(params.get("arguments") or {})
        tenant = verify_mcp_caller(
            service_name=x_service_name,
            internal_token=x_internal_token,
            tenant_id=x_tenant_id,
            tool_name=tool_name,
            auth=cfg.auth,
            protocols=cfg.protocols,
            policy=policy,
            strict=cfg.is_strict,
        )
        if tool_name == "repo_list_files":
            target = _safe_child(root, str(args.get("path", ".")))
            def _list() -> list[str]:
                items: list[str] = []
                for p in sorted(target.rglob("*")):
                    if p.is_symlink() or not p.is_file():
                        continue
                    resolved = p.resolve()
                    if not resolved.is_relative_to(root):
                        continue
                    rel = resolved.relative_to(root)
                    if _is_sensitive_path(rel):
                        continue
                    items.append(rel.as_posix())
                    if len(items) >= _LIST_CAP:
                        break
                return items
            items = await asyncio.to_thread(_list)
            return {"jsonrpc": "2.0", "id": body.get("id"), "result": {"content": [{"type": "text", "text": "\n".join(items)}]}}
        if tool_name == "repo_read_file":
            target = _safe_child(root, str(args["path"]))
            text = await asyncio.to_thread(target.read_text, encoding="utf-8")
            return {"jsonrpc": "2.0", "id": body.get("id"), "result": {"content": [{"type": "text", "text": text[:_MAX_FILE_READ_BYTES]}]}}
        if tool_name == "repo_search_symbol":
            pattern = str(args.get("pattern") or args.get("query") or "").strip()
            if not pattern:
                raise ValidationDomainError("Search pattern must not be empty.")
            target_dir = _safe_child(root, str(args.get("path", ".")))
            hits = await asyncio.to_thread(_search_files_sync, root, target_dir, pattern)
            return {"jsonrpc": "2.0", "id": body.get("id"), "result": {"content": [{"type": "text", "text": "\n".join(hits)}]}}
        if tool_name == "repo_write_file":
            async with quota_lock:
                tenant_dir = _safe_child(scratch_base, tenant, block_sensitive=False)
                await asyncio.to_thread(tenant_dir.mkdir, parents=True, exist_ok=True)
                target = _safe_child(tenant_dir, str(args["path"]))
                content = str(args.get("content", ""))
                encoded = content.encode("utf-8")
                if len(encoded) > _MAX_SCRATCH_FILE_BYTES:
                    raise AuthorizationError("Write exceeds 1 MiB scratch file quota.")
                existing_size = await asyncio.to_thread(lambda: target.stat().st_size if target.exists() else 0)
                total_size = await asyncio.to_thread(_dir_size_bytes, tenant_dir)
                if total_size - existing_size + len(encoded) > _MAX_TENANT_SCRATCH_BYTES:
                    raise AuthorizationError("Tenant scratch workspace quota (10 MiB) exceeded.")
                await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)
                await asyncio.to_thread(target.write_text, content, encoding="utf-8")
            return {"jsonrpc": "2.0", "id": body.get("id"), "result": {"content": [{"type": "text", "text": f"Wrote {args['path']}"}]}}
        return {"jsonrpc": "2.0", "id": body.get("id"), "result": {"isError": True, "content": [{"type": "text", "text": f"Unsupported tool: {tool_name}"}]}}

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=9002)
    parser.add_argument("--transport", default="streamable-http")
    args = parser.parse_args()
    uvicorn.run(create_repo_app(), host="0.0.0.0", port=args.port)
