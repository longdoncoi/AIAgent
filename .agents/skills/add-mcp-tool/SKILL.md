---
name: add-mcp-tool
description: Use when adding a new L4 MCP tool, resource, prompt, or MCP server under src/agentic/tools/servers/ and registering policies and client schemas.
---

# Add L4 MCP Tool

Reference implementations: `src/agentic/tools/servers/repo_server.py`, `src/agentic/tools/mcp_client.py`, `configs/policies.yaml`.

1. **Implement on `MCPServer`** (`src/agentic/tools/servers/<server>_server.py`):
   - Import `from mcp.server.mcpserver import MCPServer as FastMCP` (with `fastmcp` fallback for test compat).
   - Define `@mcp.tool()`, and `@mcp.resource()` / `@mcp.prompt()` where useful.
   - Use `run_mcp_server(mcp, transport=args.transport, port=args.port)` from `src/agentic/tools/servers/security.py` (default `streamable-http` on `/mcp`, `stateless_http=True, json_response=True`, auth middleware fail-closed).
   - Offload blocking/sync work via `asyncio.to_thread()`; bound output sizes and guard paths with `target.resolve().relative_to(root.resolve())`.
2. **Declare Policy (`configs/policies.yaml`)**:
   - Under `tools:`, set `risk_level: low|medium|high`, `require_approval: true|false`, `timeout_seconds`, `description`. (Undeclared tools are default-deny / high risk).
   - Under `agent_allowlist:`, grant the tool only to authorized sub-agents.
3. **Register Client & Runtime**:
   - Add Pydantic v2 input schema, description, local binding, and `_server_url` mapping in `MCPClientManager` (`src/agentic/tools/mcp_client.py`).
   - If adding a new server port (`900x`), register it in `runtime_entrypoint.py` (`_MCP_MODULES`), `Settings` (`config.py`), and `Makefile` (`serve-mcp`).
4. **Verify**: Add unit tests in `tests/unit/test_<tool>.py` for schema validation, path/security boundaries, and error handling; run `pytest tests/unit/test_<tool>.py -q --no-cov` and `make lint`.
