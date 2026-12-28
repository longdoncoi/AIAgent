---
name: add-mcp-tool
description: Add an MCP tool, resource, prompt or server under src/agentic/tools.
---

# MCP registration

1. Find one peer in `tools/servers/` and a matching test. Capture the missing capability and an unauthorized request before implementation.
2. Use the existing MCPServer decorator for the capability. Bound outputs, offload blocking I/O and constrain resolved paths to the allowed root, including symlinks.
3. For tools, align the Pydantic input, description, local binding and `_server_url` in `tools/mcp_client.py`. In `configs/policies.yaml` set risk_level, require_approval, timeout_seconds and description. Grant only intended callers in agent_allowlist. Preserve default deny and exact-argument approval.
4. New server only — use `run_mcp_server` in `servers/security.py` with stateless Streamable HTTP at `/mcp`. Check Settings, `_MCP_MODULES`, `serve-mcp` and deployed routes for the new endpoint.
5. Repeat discovery and invocation checks. Count valid, invalid, denied and timeout cases. For gated calls also test changed arguments and replay. For file access test root escape.
