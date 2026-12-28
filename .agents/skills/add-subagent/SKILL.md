---
name: add-subagent
description: Add a runtime A2A agent and connect planner routing, discovery and permissions.
---

# Runtime agent under src/agentic

1. Test the new route and an existing route before implementation. Trace the nearest peer by name, e.g. `chat_agent`.
2. In `agents/<name>/` follow the lazy graph factory and `DeferredGraph` server pattern. Use `build_react_graph`, `get_tools_for_agent` and `create_a2a_server`. Propagate approval, permission and guardrail exceptions.
3. Register the AgentCard in `a2a/cards.py` (`_CARDS`) and endpoint in `a2a/client.py` with both short and `_agent` aliases. Add the URL setting and an unused port.
4. Align `PlannerStep.agent` and `Step.agent` in `orchestrator/state.py`, `configs/prompts/planner.md`, the agent prompt and `agent_allowlist` in `configs/policies.yaml`.
5. Check `_AGENT_MODULES` in `runtime_entrypoint.py` and `serve-agents`. Update manifests only for affected services.
6. Compare routing results. Verify card discovery, signed `message/send`, streaming if supported, tenant isolation and denied tool calls. Report case counts and routing eval delta.
