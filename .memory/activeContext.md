# activeContext.md — Current State & Blockers

> Keep `< 50 lines`. Archive resolved items to `.memory/archive/`. Read only when checking project status or blockers.

## Snapshot (2026-12-05)
- **Local Gates (last measured)**: `make lint` PASS (`ruff`, `mypy` 123 files, architecture contract); `make test` PASS `712 passed, 5 skipped` (live E2E skipped without `E2E_BASE_URL`); coverage: total `91.32%`, line `93.43%`, branch `84.55%`, core line `98.64%`; all critical floors PASS.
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
