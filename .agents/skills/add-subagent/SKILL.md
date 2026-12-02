---
name: add-subagent
description: Use when adding a new L3 A2A sub-agent under src/agentic/agents/ and wiring it into Supervisor, A2A cards, and runtime allowlists.
---

# Add L3 Sub-Agent

Reference implementations: `src/agentic/agents/chat/{graph,server}.py`, `src/agentic/a2a/cards.py`.

1. **Create package** `src/agentic/agents/<name>/` (`__init__.py`, `graph.py`, `server.py`):
   - `graph.py`: thread-safe singleton using `build_react_graph(model=get_llm(...), tools=get_mcp_client_manager().get_tools_for_agent("<name>_agent"), prompt=settings.prompts_dir / "<name>_agent.md")` from `src/agentic/agents/base.py` (do not swallow `ToolCallApprovalRequired` / `PermissionError` / `GuardrailViolation`).
   - `server.py`: expose `app = create_a2a_server(card=..., graph=...)` from `src/agentic/a2a/executor.py` on next unused `910x` port.
2. **Register A2A & Settings**:
   - Define `AgentCard` and register in `AGENT_CARDS` (`src/agentic/a2a/cards.py`).
   - Add `a2a_<name>_agent_url` in `src/agentic/core/config.py` and endpoint mapping in `src/agentic/a2a/client.py`.
3. **Wire Orchestrator & Policy**:
   - Add agent literal to `Step.agent` in `src/agentic/orchestrator/state.py`.
   - Document agent in `configs/prompts/planner.md` and create `configs/prompts/<name>_agent.md`.
   - Add `<name>_agent` tool allowlist in `configs/policies.yaml` (`agent_allowlist`).
4. **Runtime & Startup**:
   - Add `src.agentic.agents.<name>.server` to `_AGENT_MODULES` in `src/agentic/runtime_entrypoint.py`.
   - Update `Makefile` (`serve-agents`) and K8s manifests if deployed separately.
5. **Verify**: Add integration test in `tests/integration/test_<name>.py` covering A2A discovery and `message/send`; run `uv run --no-sync pytest tests/integration/test_<name>.py -q --no-cov` and `make lint`.
