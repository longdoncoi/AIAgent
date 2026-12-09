# activeContext.md — Current State & Blockers

> Keep `< 50 lines`. Archive resolved items to `.memory/archive/`. Read only when checking project status or blockers.

## Snapshot (2026-12-09)
- **Local Gates (last measured)**: `make lint` PASS (`ruff`, `mypy` 128 files, architecture contract); `pytest tests/` PASS `788 passed, 5 skipped`; coverage: total `90.06%`, line `92.27%`, branch `83.05%`, core line `98.37%`; all critical floors PASS.
- **Deferred Review Remediation (2026-12-09)**: Distributed thread leases (`SET NX EX` + Lua renew/release, `THREAD_REGISTRY_BACKEND` explicit, strict envs fail closed) wired into chat/stream/HITL resume; AES-GCM Temporal `PayloadCodec` shared by client + worker (`workflows/payload_codec.py`); RAG knowledge graph persisted to state Redis with strict fail-closed + local migration (`rag/kg.py`); removed all `is_pytest_runtime()` seams in favor of DI (`set_checkpointer`, `idempotency_client`); untrusted-document fencing in `rag/tools.py`; audit events for thread denial/guardrail/HITL resume; Docker sandbox hardening assertions. Regression suite: `tests/unit/test_deferred_review_remediations_2026_12.py`.
- **Static Review P0 Remediation (2026-12-08)**: Added typed `review_required` finalization gate (no reflection-note substring veto), dedicated state-Redis invalidation backend with lazy reconnect (`cache/rag_redis_backend.py`), and Temporal A2A dispatch signing the exact payload context. Also RTBF owner/tenant cache tags, per-request RAG degradation, `websearch_to_tsquery`, HITL gauge cleanup, and SSE context-reset helper. Regression suite: `tests/unit/test_review_p0_logic_fixes_2026_12.py`.
- **Security Review Remediation (2026-12-06)**: Hardened MCP call-grant args binding, byte-safe HMAC compares, PII/redaction precision, circuit-breaker fallback/probe, cold-replica RedisSaver snapshots, planner DTO bounds, platform/tenant admin scoping + workflow memo four-eyes, tenant-scoped CDC, strict policy reload fail-closed, explicit tracing setup, and serialized RAG ingestion. Regression suite: `tests/unit/test_security_review_fixes_2026.py`.
- **Roadmap 10/10 (2026-12-05)**: Refactored god classes into `a2a/{sse,task_store,server}.py`, `cache/{rag_cache_support,rag_invalidation,semantic_index}.py`, `memory/{checkpoint_codec,checkpoint_maintenance,redis_clients}.py`, `core/{redaction,architecture_contract}.py`; added architecture + quality-budget gates; base `c965f5d`. Local gates PASS; production release evidence still external.
- **Release Evidence**: `evidence/prr/latest.json` regenerated at `288bb34` (`AUTO-EVIDENCE PENDING REVIEW BOARD`, all 10 checks PASS); `evidence/prr/release-gate.json` (`verdict: NO-GO`, `production_ready: false`). Never claim production readiness from local gates.
- **Instruction Optimization (2026-12-02)**: Migrated skills to `.agents/skills/` (progressive disclosure), compressed `AGENTS.md` (<1.5 KB), `.memory/`, `.context/`, and `.workflows/` (>10x instruction token reduction).

## Go-Live Blockers (External Infra / Governance)
1. Provision live `staging`/`production` stack (LiteLLM + `reasoning-llm` 72B+ + `BAAI/bge-m3`, Qdrant, Redis, Postgres/PgBouncer, OTel/Tempo) and pass `make eval-release` (`ragas` + `deepeval`).
2. Execute live E2E, soak (100 users >= 5m), chaos drills, cross-tenant/pod probing, and RTBF cross-backend verification (`evidence/{e2e,load,chaos}/`).
3. Execute live CNPG WAL/PITR restore drill (`RPO=0`).
4. Validate ExternalSecrets/Vault, managed multi-AZ Redis, Alertmanager/Slack, and LiteLLM budget enforcement.
5. Run `scripts/setup_github_governance.py --apply` with admin token (`--verify-only` PASS) and collect 9 Release Board signatures (`C -> A -> tag`; never forge `release-board.json`).

History: [history-2026-12.md](archive/history-2026-12.md)
