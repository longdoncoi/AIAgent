# AGENTS.md
- **Deps** (unidirectional; `src/agentic/core/` isolated): `api -> orchestrator -> agents -> tools / rag -> memory / llm / workflows`.
- **Code**: Py3.12 (`uv run --no-sync`), `ruff`, `mypy --strict`, Pydantic v2, async I/O (`asyncio.to_thread()` for CPU/sync).
- **Protocols**: A2A `a2a-sdk` JSON-RPC 2.0 + Ed25519 + `tenant_id`; MCP `mcp>=2.0` `MCPServer` `/mcp` (`configs/policies.yaml` default-deny + 2-phase HITL); LLM `ChatOpenAI`/`OpenAIEmbedding`/`AsyncOpenAI` -> LiteLLM Proxy (no `litellm` SDK).
- **Strict envs** (`staging`/`production`): fail-closed auth/RBAC/rate-limit, `AUTO_RUN_MIGRATIONS=false`, `prepare_threshold=None`, split `redis-state` (`noeviction`) / `redis-cache`.
- **Loop**: Search/read targeted lines only; **never** preload `.memory/`, `.workflows/`, or `Architecture.md` unless needed. Iterate with `uv run --no-sync pytest <file> -q --no-cov` + `make lint`; run full `make test` (~20m Win) only before final handoff/PR. Never forge `eval-release` or `release-board.json`. Sync `.memory/activeContext.md` only on milestones.
- **Docs** (on-demand): `.agents/skills/` · `.workflows/specifications/` · `.memory/{activeContext,troubleshooting,systemPatterns,techStack}.md` · `.workflows/reviews/REVIEW.md`
