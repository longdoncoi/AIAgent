# AIAgent

- Check `git status --short`. Questions/reviews are read-only. Search with scoped `rg -n`. Read matches and the nearest test. Expand only for a missing fact. Stop once the contract and check are clear.
- Load the relevant `.agents/skills/<name>/SKILL.md` or use `.workflows/README.md`. Never preload .memory, .workflows or Architecture.md.
- Measure before each code change. Resolve evidence gaps first. Repeat the same probe. Report each symbol, command/input, criterion, before → after with units/counts, test ID or redacted output, failures/skips. See `.workflows/coding-workflow.md`.
- Preserve user edits. Limit hunks to scope. Check `git diff --check` and status. Guidance ≤200 lines/file. Check links and affected doc tests.
- Python 3.12, Pydantic v2, async I/O, asyncio.to_thread for blocking work. `uv run --no-sync pytest <node> -q --no-cov` + `make lint` (Ruff, strict mypy, architecture). Full `make test` at handoff/PR.
- Isolate core. api → orchestrator → agents → tools/rag → memory/llm/workflows.
- A2A SDK JSON-RPC 2.0 + Ed25519 + tenant_id. MCP ≥2 MCPServer /mcp, default deny, two-phase HITL. Pinned `litellm` SDK Router (`src/agentic/llm/router.py`, no `1.82.7`/`1.82.8`/`1.107.0`, `LITELLM_LOCAL_MODEL_COST_MAP=True`, `telemetry=False`).
- Staging/production fail closed on auth/RBAC/rate limits. AUTO_RUN_MIGRATIONS=false, prepare_threshold=None, redis-state (noeviction) separate from redis-cache.
- Never fake eval-release or release-board.json. Update .memory/activeContext.md only at milestones.
