# architectureDecisions.md — ADRs

- **ADR-001 (Hierarchical Multi-Agent)**: L2 LangGraph Supervisor coordinates specialized L3 A2A sub-agents (`chat`, `rag`, `coding`) for deterministic checkpoints, reflection, and HITL rather than flat swarms.
- **ADR-002 (Standardized MCP Tools)**: Isolate tools (`code_exec`, `repo`, `web_search`) behind `mcp>=2.0.0` `MCPServer` (`/mcp`) with `configs/policies.yaml` allowlists and HITL argument-bound grants.
- **ADR-003 (Dual-Tier Memory & Fail-Closed DB)**: `AsyncPostgresSaver` (`prepare_threshold=None`, `AUTO_RUN_MIGRATIONS=false`, Alembic) + HMAC-signed `RedisSaver` on `redis-state` (`noeviction`) separate from `redis-cache`.
- **ADR-004 (Two-Commit Release Attestation)**: Source commit `C` reviewed/signed into commit `A` (`evidence/signoff/release-board.json`), tagged at `A` to avoid self-referential SHA cycles.
- **ADR-005 (Progressive Agent Instructions)**: Keep root `AGENTS.md` < 1.5 KB (always-on invariants only), use `.agents/skills/*/SKILL.md` for on-demand runbooks, cap `activeContext.md` to current state/blockers, and avoid mandatory session-boot reads.
